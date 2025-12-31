# EXEC_NPU_CMD 宏展开详解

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
    // 结果是一个 tuple: (aclTensor*, aclTensor*, ..., uint64_t**, aclOpExecutor**)

    // ========== 第四步：调用 GetWorkspaceSize（第一阶段）==========
    static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);
    auto workspace_status = call(getWorkspaceSizeFunc, converted_params);
    // 这里调用: aclnnHstuDenseForwardGetWorkspaceSize(aclTensor* q, aclTensor* k, ...,
    //                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
    TORCH_CHECK(workspace_status == 0, ...);

    // ========== 第五步：分配 workspace ==========
    void* workspace_addr = nullptr;
    if (workspace_size != 0) {
        auto workspace_tensor = at::empty({workspace_size}, options.dtype(kByte));
        workspace_addr = const_cast<void*>(workspace_tensor.storage().data());
    }

    // ========== 第六步：调用执行函数（第二阶段）==========
    auto acl_call = [...]() -> int {
        typedef int (*OpApiFunc)(void*, uint64_t, aclOpExecutor*, const aclrtStream);
        OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr);
        // 调用: aclnnHstuDenseForward(workspace_addr, workspace_size, executor, stream)
        auto api_ret = opApiFunc(workspace_addr, workspace_size, executor, acl_stream);
        ...
        return api_ret;
    };

    // ========== 第七步：通过 OpCommand 执行 ==========
    at_npu::native::OpCommand cmd;
    cmd.Name("aclnnHstuDenseForward");
    cmd.SetCustomHandler(acl_call);
    cmd.Run();  // 这里会调度到 NPU 执行

} while (false)
```

## 3. ACLNN 两阶段接口模式

根据[昇腾社区文档](https://segmentfault.com/a/1190000045617460)，ACLNN 采用两阶段调用：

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
│  → 实际执行算子                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 4. ConvertTypes 的作用

```cpp
template <typename... Ts> constexpr auto ConvertTypes(Ts&... args)
{
    return std::make_tuple(ConvertType(args)...);
}
```

对每个参数调用 `ConvertType`：
- `at::Tensor` → `aclTensor*` (通过 `aclCreateTensor`)
- `at::Scalar` → `aclScalar*` (通过 `aclCreateScalar`)
- `int64_t` → `int64_t` (直接传递)
- `const char*` → `const char*` (直接传递)
- `uint64_t*` → `uint64_t*` (直接传递)

## 5. 参数传递流程图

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
                                                      GM_ADDR workspace
                                                      GM_ADDR tiling
```

## 6. 关键点

1. **参数顺序**：EXEC_NPU_CMD 传入的参数顺序必须与 `aclnnXxxGetWorkspaceSize` 函数签名一致
2. **workspace 和 executor**：由宏自动追加到参数末尾
3. **kernel 参数**：由 ACLNN 框架根据 OpDef 定义自动映射到 kernel 函数参数

这就是为什么 op_host 中的 Input/Output 定义顺序必须与 kernel 函数签名一致的原因！

## 7. 源码位置

- 宏定义: `cust_op/framework/torch_plugin/torch_library/common/pytorch_npu_helper.hpp:512-561`
- ConvertType 函数: `pytorch_npu_helper.hpp:207-262`
- ConvertTypes 模板: `pytorch_npu_helper.hpp:463-466`

## 8. 参考资料

- [如何在c++侧编译运行一个aclnn（AOL）算子？](https://segmentfault.com/a/1190000045617460)
- [昇腾社区 CANN 文档](https://www.hiascend.com/document)
