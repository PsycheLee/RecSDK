# EXEC_NPU_CMD 宏展开与 ACLNN 算子开发详解

## 1. 宏定义结构

```cpp
#define EXEC_NPU_CMD(aclnn_api, ...) do { ... } while (false)
```

这是一个典型的 do-while(false) 宏，用于确保宏展开后是一个完整的语句块。

## 2. 以 `aclnnHstuDenseForward` 为例的展开过程

假设调用：
```cpp
EXEC_NPU_CMD(aclnnHstuDenseForward, denseQ, denseK, denseV, ..., attnOutput);
```

展开后：

```cpp
do {
    // ========== 第一步：获取函数地址 ==========
    // 从 libcust_opapi.so 或 libopapi.so 动态加载函数
    static const auto getWorkspaceSizeFuncAddr = GetOpApiFuncAddr("aclnnHstuDenseForwardGetWorkspaceSize");
    static const auto opApiFuncAddr = GetOpApiFuncAddr("aclnnHstuDenseForward");
    static const auto initMemAddr = GetOpApiFuncAddr("InitHugeMemThreadLocal");
    static const auto unInitMemAddr = GetOpApiFuncAddr("UnInitHugeMemThreadLocal");
    static const auto releaseMemAddr = GetOpApiFuncAddr("ReleaseHugeMem");

    // 检查函数是否存在
    TORCH_CHECK(getWorkspaceSizeFuncAddr != nullptr && opApiFuncAddr != nullptr, ...);

    // ========== 第二步：准备参数 ==========
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    uint64_t workspace_size = 0;
    uint64_t* workspace_size_addr = &workspace_size;
    aclOpExecutor* executor = nullptr;
    aclOpExecutor** executor_addr = &executor;

    // 初始化大内存
    InitHugeMemThreadLocal initMemFunc = reinterpret_cast<InitHugeMemThreadLocal>(initMemAddr);
    if (initMemFunc) {
        initMemFunc(nullptr, false);
    }

    // ========== 第三步：类型转换（关键！）==========
    // 将 PyTorch tensor 转换为 ACL tensor
    auto converted_params = ConvertTypes(
        denseQ, denseK, denseV, ..., attnOutput,  // 用户传入的参数
        workspace_size_addr,                       // 追加的 workspace_size 指针
        executor_addr                              // 追加的 executor 指针
    );
    // 结果是一个 tuple: (aclTensor*, aclTensor*, ..., uint64_t*, aclOpExecutor**)

    // ========== 第四步：调用 GetWorkspaceSize（第一阶段）==========
    static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);
    auto workspace_status = call(getWorkspaceSizeFunc, converted_params);
    // 这里调用: aclnnHstuDenseForwardGetWorkspaceSize(aclTensor* q, aclTensor* k, ...,
    //                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
    TORCH_CHECK(workspace_status == 0, ...);

    // ========== 第五步：分配 workspace ==========
    void* workspace_addr = nullptr;
    if (workspace_size != 0) {
        at::TensorOptions options = at::TensorOptions(torch_npu::utils::get_npu_device_type());
        auto workspace_tensor = at::empty({workspace_size}, options.dtype(kByte));
        workspace_addr = const_cast<void*>(workspace_tensor.storage().data());
    }

    // ========== 第六步：调用执行函数（第二阶段）==========
    auto acl_call = [converted_params, workspace_addr, workspace_size, acl_stream, executor]() -> int {
        typedef int (*OpApiFunc)(void*, uint64_t, aclOpExecutor*, const aclrtStream);
        OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr);
        // 调用: aclnnHstuDenseForward(workspace_addr, workspace_size, executor, stream)
        auto api_ret = opApiFunc(workspace_addr, workspace_size, executor, acl_stream);
        TORCH_CHECK(api_ret == 0, ...);
        ReleaseConvertTypes(converted_params);  // 释放 aclTensor* 等资源
        ReleaseHugeMem releaseMemFunc = reinterpret_cast<ReleaseHugeMem>(releaseMemAddr);
        if (releaseMemFunc) {
            releaseMemFunc(nullptr, false);
        }
        return api_ret;
    };

    // ========== 第七步：通过 OpCommand 执行 ==========
    at_npu::native::OpCommand cmd;
    cmd.Name("aclnnHstuDenseForward");
    cmd.SetCustomHandler(acl_call);
    cmd.Run();  // 这里会调度到 NPU 执行

    // 清理
    UnInitHugeMemThreadLocal unInitMemFunc = reinterpret_cast<UnInitHugeMemThreadLocal>(unInitMemAddr);
    if (unInitMemFunc) {
        unInitMemFunc(nullptr, false);
    }

} while (false)
```

## 3. ACLNN 两阶段接口模式

ACLNN 采用两阶段调用：

```
┌─────────────────────────────────────────────────────────────────┐
│                    第一阶段: GetWorkspaceSize                    │
├─────────────────────────────────────────────────────────────────┤
│  aclnnXxxGetWorkspaceSize(                                      │
│      input1, input2, ..., inputN,    // 所有输入 tensor         │
│      attr1, attr2, ..., attrM,       // 所有属性 (scalar)       │
│      output1, output2, ...,          // 所有输出 tensor         │
│      &workspaceSize,                 // [out] workspace 大小    │
│      &executor                       // [out] 执行器句柄        │
│  )                                                              │
│  → 内部调用 TilingFunc 计算 tiling 参数                          │
│  → 返回需要的 workspace 大小，创建 executor                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    第二阶段: Execute                             │
├─────────────────────────────────────────────────────────────────┤
│  aclnnXxx(                                                      │
│      workspaceAddr,                  // workspace 内存地址      │
│      workspaceSize,                  // workspace 大小          │
│      executor,                       // 第一阶段返回的执行器     │
│      stream                          // NPU stream              │
│  )                                                              │
│  → 将 tiling 数据和 tensor 地址传给 kernel                       │
│  → 调度 kernel 到 NPU 执行                                      │
└─────────────────────────────────────────────────────────────────┘
```

## 4. 代码生成机制

### 4.1 自动生成 vs 手写

| 部分 | 位置 | 手写/自动生成 |
|------|------|--------------|
| OpDef 定义 | `op_host/hstu_dense_forward.cpp` | 手写 |
| Tiling 逻辑 | `op_host/tiling_policy_*.cpp` | 手写 |
| ACLNN 接口 | `libcust_opapi.so` | **自动生成** |
| Kernel 入口 | `op_kernel/hstu_dense_forward.cpp` | 手写 |
| Kernel 实现 | `op_kernel/*_kernel.h` | 手写 |

### 4.2 编译流程

```
OpDef 定义 (op_host/hstu_dense_forward.cpp)
    │
    ├── class HstuDenseForward : public OpDef
    │       ├── this->Input("q")...
    │       ├── this->Input("k")...
    │       ├── this->Output("attn_output")...
    │       ├── this->Attr("mask_type")...
    │       └── this->AICore().SetTiling(TilingFunc)
    │
    ↓ CANN 编译器
    │
libcust_opapi.so (自动生成)
    ├── aclnnHstuDenseForwardGetWorkspaceSize()
    │       → 解析输入 tensor shape/dtype
    │       → 调用 TilingFunc() 计算 tiling
    │       → 返回 workspace_size
    │
    └── aclnnHstuDenseForward()
            → 调度 kernel 执行
```

## 5. Host 端 Tiling 代码位置

```
op_host/
├── hstu_dense_forward.cpp      # OpDef 定义 + TilingFunc 入口
├── tiling_policy_factory.cpp   # 策略工厂
├── tiling_policy.cpp           # 基类
├── tiling_policy_normal.cpp    # normal 模式 tiling
├── tiling_policy_jagged.cpp    # jagged 模式 tiling
└── tiling_policy_paged.cpp     # paged 模式 tiling
```

关键代码：
```cpp
// hstu_dense_forward.cpp
namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto layout = GetLayoutHelpFunc<gert::TilingContext>(context);
    auto tilingPolicy = TilingPolicyFactory::CreatePolicy(layout);
    return tilingPolicy->TilingProcess(context);  // 调用具体策略
}
}

// 在 OpDef 中注册:
this->AICore().SetTiling(optiling::TilingFunc);
```

## 6. Kernel 计算代码位置

```
op_kernel/
├── hstu_dense_forward.cpp              # kernel 入口函数
├── hstu_dense_forward_kernel.h         # normal 模式 kernel
├── hstu_dense_forward_jagged_kernel.h  # jagged 模式 kernel
└── hstu_paged_forward_kernel.h         # paged 模式 kernel
```

关键代码：
```cpp
// kernel 入口函数
extern "C" __global__ __aicore__ void hstu_dense_forward(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, ..., GM_ADDR workspace, GM_ADDR tiling)
{
    HstuDenseForward::Args args{q, k, v, ..., workspace, tiling};

    // 读取 tiling 数据
    GET_TILING_DATA(tilingData, args.tiling);

    // 根据 tiling_key 选择不同的 kernel 实现
    if (TILING_KEY_IS(0)) {
        InvokeHstuOpImpl<HstuDenseForwardKernel<...>>(args);
    } else if (TILING_KEY_IS(1)) {
        InvokeHstuOpImpl<HstuDenseForwardJaggedKernel<...>>(args);
    } else if (TILING_KEY_IS(2)) {
        InvokeHstuOpImpl<HstuDenseForwardPagedKernel<...>>(args);
    }
}
```

## 7. ConvertTypes 的作用

```cpp
template <typename... Ts> constexpr auto ConvertTypes(Ts&... args)
{
    return std::make_tuple(ConvertType(args)...);
}
```

对每个参数调用 `ConvertType`：
- `at::Tensor` → `aclTensor*` (通过 `aclCreateTensor`)
- `at::Scalar` → `aclScalar*` (通过 `aclCreateScalar`)
- `at::IntArrayRef` → `aclIntArray*` (通过 `aclCreateIntArray`)
- `int64_t` → `int64_t` (直接传递)
- `const char*` → `const char*` (直接传递)
- `uint64_t*` → `uint64_t*` (直接传递)

## 8. 完整调用链

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PyTorch 侧                                        │
│  EXEC_NPU_CMD(aclnnHstuDenseForward, denseQ, denseK, ...)                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    libcust_opapi.so (自动生成)                              │
│  aclnnHstuDenseForwardGetWorkspaceSize()                                   │
│    → 调用 TilingFunc() [op_host/hstu_dense_forward.cpp]                    │
│    → 调用 TilingPolicyPaged::TilingProcess() [op_host/tiling_policy_paged] │
│    → 返回 workspace_size, 创建 executor                                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    libcust_opapi.so (自动生成)                              │
│  aclnnHstuDenseForward(workspace, workspace_size, executor, stream)        │
│    → 将 tiling 数据传给 kernel                                             │
│    → 调度 kernel 到 NPU 执行                                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                         NPU AICORE                                          │
│  hstu_dense_forward(q, k, v, ..., workspace, tiling)                       │
│    [op_kernel/hstu_dense_forward.cpp]                                      │
│    → GET_TILING_DATA(tilingData, args.tiling)  // 读取 tiling 数据         │
│    → HstuDenseForwardPagedKernel::Compute()    // 执行计算                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 9. 参数传递流程图

```
PyTorch 侧                    ACLNN 侧                      Kernel 侧
─────────────────────────────────────────────────────────────────────
at::Tensor denseQ      →    aclTensor* q         →    GM_ADDR q
at::Tensor denseK      →    aclTensor* k         →    GM_ADDR k
at::Tensor denseV      →    aclTensor* v         →    GM_ADDR v
...                         ...                        ...
at::Tensor attnOutput  →    aclTensor* out       →    GM_ADDR attnOutput
                            uint64_t* wsSize     →    (内部处理)
                            aclOpExecutor** exec →    (内部处理)
                                                      GM_ADDR workspace  ← 框架分配
                                                      GM_ADDR tiling     ← TilingFunc 生成
```

## 10. 关键点

1. **参数顺序一致性**：
   - EXEC_NPU_CMD 传入的参数顺序
   - OpDef 中 Input/Output 定义顺序
   - Kernel 函数签名参数顺序
   - **三者必须完全一致！**

2. **workspace 和 executor**：由宏自动追加到 GetWorkspaceSize 参数末尾

3. **workspace 和 tiling**：由框架自动追加到 kernel 参数末尾

4. **Tiling 数据传递**：Host 端 TilingFunc 计算的 tiling 数据通过 `GM_ADDR tiling` 传给 kernel

## 11. 源码位置

- 宏定义: `cust_op/framework/torch_plugin/torch_library/common/pytorch_npu_helper.hpp:512-561`
- ConvertType 函数: `pytorch_npu_helper.hpp:207-262`
- ConvertTypes 模板: `pytorch_npu_helper.hpp:463-466`
- OpDef 定义: `op_host/hstu_dense_forward.cpp:88-170`
- Tiling 策略: `op_host/tiling_policy_*.cpp`
- Kernel 入口: `op_kernel/hstu_dense_forward.cpp:58-92`

## 12. op_host 目录文件职责详解

### 12.1 目录结构

```
op_host/
├── hstu_dense_forward.cpp          # 算子定义入口
├── hstu_dense_forward_tiling.h     # Tiling 数据结构定义
├── tiling_policy_define.h          # 常量和索引定义
│
├── tiling_policy.h                 # 策略基类接口
├── tiling_policy.cpp               # 策略基类实现（通用逻辑）
│
├── tiling_policy_factory.h         # 策略工厂（创建策略）
├── tiling_policy_factory.cpp       # 策略工厂实现
│
├── tiling_policy_normal.h          # Normal 模式策略
├── tiling_policy_normal.cpp        # Normal 模式实现
│
├── tiling_policy_normal_v200.h     # Normal V200 模式策略
├── tiling_policy_normal_v200.cpp   # Normal V200 模式实现
│
├── tiling_policy_jagged.h          # Jagged 模式策略
├── tiling_policy_jagged.cpp        # Jagged 模式实现
│
├── tiling_policy_paged.h           # Paged 模式策略
└── tiling_policy_paged.cpp         # Paged 模式实现
```

### 12.2 各文件详细职责

| 文件 | 职责 |
|------|------|
| **hstu_dense_forward.cpp** | OpDef 定义（Input/Output/Attr）、注册 TilingFunc、InferShape、InferDtype |
| **hstu_dense_forward_tiling.h** | 定义 `HstuDenseForwardTilingData` 结构体，包含传给 kernel 的所有 tiling 参数 |
| **tiling_policy_define.h** | 定义常量（MAX_BATCH_SIZE, BLOCK_HEIGHT 等）、Input/Attr 索引枚举 |
| **tiling_policy.h/cpp** | 策略基类，定义 `TilingProcess` 流程和通用方法 |
| **tiling_policy_factory.h/cpp** | 工厂模式，根据 layout 字符串创建对应策略实例 |
| **tiling_policy_normal.h/cpp** | Normal 模式（固定 batch）的 tiling 逻辑 |
| **tiling_policy_jagged.h/cpp** | Jagged 模式（变长序列）的 tiling 逻辑 |
| **tiling_policy_paged.h/cpp** | **Paged 模式（KV Cache 分页）的 tiling 逻辑** |

### 12.3 策略继承关系

```
TilingPolicy (基类)
    ├── TilingPolicyNormal      (layout="normal")
    ├── TilingPolicyNormalV200  (layout="normalv200")
    ├── TilingPolicyJagged      (layout="jagged")
    │       └── TilingPolicyPaged  (layout="paged", 继承自 Jagged)
```

### 12.4 Layout 类型枚举

```cpp
enum class LAYOUT_TYPE {
    NORMAL = 0,      // 固定 batch 模式
    NORMALV200 = 1,  // V200 芯片专用
    JAGGED = 2,      // 变长序列模式
    PAGED = 3,       // KV Cache 分页模式
    INVALID = 4
};
```

### 12.5 Tiling 流程（TilingProcess）

```cpp
// tiling_policy.cpp
ge::graphStatus TilingPolicy::TilingProcess(gert::TilingContext* context)
{
    // step0: 平台支持检查
    CheckIsSupport(context);

    // step1: 获取属性 (maskType, maxSeqLen, siluScale, alpha 等)
    TilingAttribute(context, tiling);

    // step2: 获取 shape 并检查 (Q/K/V shape, batchSize 等)
    TilingShape(context, tiling);  // 各子类重写

    // step3: 计算核心 tiling 参数 (baseM, baseN 等)
    TilingCore(context, tiling);

    // step4: 高阶 API tiling (MatMul tiling)
    TilingHighLevelApi(context, tiling);

    // step5: 设置 tiling key (选择哪个 kernel)
    TilingKeySet(context, tiling);  // 各子类重写

    // step6: 保存 tiling 数据到 buffer
    TilingSaveToBuffer(context, tiling);

    // step7: 计算 workspace 大小
    TilingWorkSpace(context, tiling);  // 各子类重写
}
```

### 12.6 Paged 模式特有逻辑

`tiling_policy_paged.cpp` 重写了以下方法：

| 方法 | 职责 |
|------|------|
| `TilingShape()` | 额外检查 pageIds, pageOffsets, lastPageLen, kvCache |
| `TilingShapePaged()` | 检查 pageSize 有效值 (32/64/128/256) |
| `TilingWorkSpace()` | 计算 paged 模式的 workspace 大小 |
| `TilingKeySet()` | 设置 `PAGED_TILING_KEY = 2` |

## 13. 入参检查代码位置

### 13.1 检查层次

入参检查主要在 Host 端 Tiling 层进行：

```
EXEC_NPU_CMD(aclnnHstuDenseForward, ...)
        ↓
aclnnHstuDenseForwardGetWorkspaceSize() [自动生成]
        ↓
TilingFunc() [op_host/hstu_dense_forward.cpp]
        ↓
TilingPolicyPaged::TilingProcess() [op_host/tiling_policy.cpp]
        ├── CheckIsSupport()      → 平台检查
        ├── TilingAttribute()     → 属性非空检查
        ├── TilingShape()         → Shape 检查 ← 主要入参检查
        │       ├── batchSize 范围
        │       ├── Q/K/V 维度和 shape
        │       ├── num_context/num_target shape
        │       └── TilingShapePaged()
        │               ├── pagedIds/pagedOffset/lastPageLen 非空
        │               ├── kvCache 非空
        │               └── pageSize 有效值
        ├── TilingCore()          → 核心 tiling 计算
        └── TilingWorkSpace()     → workspace 计算
```

### 13.2 Paged 模式入参检查（tiling_policy_paged.cpp）

| 行号 | 检查内容 |
|------|---------|
| 61-62 | `batchSize` 范围检查 `(0, MAX_BATCH_SIZE]` |
| 68-69 | Q/K/V 维度数检查（必须是 3 维） |
| 87 | K/V shape 一致性检查 |
| 88 | Q/K seqlen 关系检查 |
| 89 | headNum 一致性检查 |
| 90 | headDim 一致性检查 |
| 91-94 | 通用 shape 范围检查 |
| 99 | Q/K shape 一致性（非 delta 模式） |
| 106-112 | num_context shape 检查 |
| 119-125 | num_target shape 检查 |
| 136-138 | **pagedIds, pagedOffset, lastPageLen 非空检查** |
| 141-143 | **kvCache 非空检查** |
| 145-148 | 各 offset shape 非空检查 |
| 156-158 | offset 长度一致性检查 |
| 160-162 | pageSize 有效值检查 (32/64/128/256) |

### 13.3 OPS_CHECK 宏用法

```cpp
// 条件为 true 时触发错误（与 assert 相反！）
OPS_CHECK(condition, error_log, return_statement);

// 指针为空时触发错误
OPS_CHECK_PTR_NULL(ptr, return_statement);

// 示例
OPS_CHECK(batchSize > MAX_BATCH_SIZE,
    OPS_LOG_E("", "batchSize limit (0, %d], but get %lld", MAX_BATCH_SIZE, batchSize),
    return false);
```

## 14. 参考资料

- [如何在c++侧编译运行一个aclnn（AOL）算子？](https://segmentfault.com/a/1190000045617460)
- [昇腾社区 CANN 文档](https://www.hiascend.com/document)
