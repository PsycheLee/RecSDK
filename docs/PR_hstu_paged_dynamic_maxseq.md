# PR: hstu_paged 算子支持动态 MaxSeq 参数

## Summary

为 `hstu_paged` 算子新增 `jagged_config` 可选 Tensor 输入，支持在运行时动态传入 `max_seq_q` 和 `max_seq_k` 参数，替代原有的静态 Attribute 方式。

**主要变更：**
- 新增可选输入 `jagged_config: Tensor[2]`，包含 `[max_seq_q, max_seq_k]`
- 保持向后兼容：不传 `jagged_config` 时使用原有 Attribute 路径
- 新增测试用例覆盖 legacy 和 dynamic 两种路径

## Motivation

原有实现中 `max_seq_q` 和 `max_seq_k` 作为 Attribute（编译时常量）传入，存在以下限制：

1. **灵活性不足**：Attribute 在图编译时固定，无法根据运行时数据动态调整
2. **vLLM 集成需求**：vLLM 等推理框架需要根据实际 batch 动态设置序列长度上限
3. **内存优化**：动态 maxseq 允许更精确的内存分配，避免过度预留

## Design

### 架构概览

```
Python API (torch.ops.mxrec.hstu_paged)
    │
    ▼ jagged_config: Optional[Tensor]
PyTorch Binding (hstu_paged.cpp)
    │
    ▼ Input[14]: jagged_config
Operator Definition (hstu_dense_forward.cpp)
    │
    ▼ useJaggedConfig flag
Host Tiling (tiling_policy_paged.cpp)
    │
    ▼ Args.jaggedConfig
AI Core Kernel (hstu_dense_forward_kernel_patten_bsnd.h)
    │
    ▼ GlobalTensor<int64_t> read
maxSeqLenQ / maxSeqLenK
```

### 数据流

| 路径 | jagged_config | maxSeq 来源 |
|------|---------------|-------------|
| Legacy | `None` | TilingData (from Attr) |
| Dynamic | `[max_seq_q, max_seq_k]` | GlobalTensor (from Input) |

### 关键设计决策

1. **Tiling 层不读取 Tensor 值**：动态 Tensor 的值只能在 Kernel 侧读取，Tiling 层仅做 Shape 校验
2. **分支读取逻辑**：Kernel 根据 `useJaggedConfig` 标志决定从 TilingData 还是 GlobalTensor 读取
3. **类型强制转换**：Binding 层强制 `.to(torch::kInt64)` 确保类型一致性

## Changes

### 文件修改清单

| 文件 | 修改类型 | 说明 |
|------|----------|------|
| `hstu_paged.cpp` | Modified | 添加 `jaggedConfig` 可选参数 |
| `tiling_policy_define.h` | Modified | 添加 `JAGGED_CONFIG_INDEX = 14` |
| `hstu_dense_forward.cpp` (host) | Modified | 添加 Input 定义 |
| `hstu_dense_forward_tiling.h` | Modified | 添加 `useJaggedConfig` 字段 |
| `tiling_policy_paged.cpp` | Modified | 添加 jagged_config 检测和校验 |
| `hstu_dense_forward_kernel_patten_bsnd.h` | Modified | Args 添加 `jaggedConfig`，InitArgs 添加分支读取 |
| `hstu_dense_forward_kernel_patten_bsnd_v200.h` | Modified | Args 添加 `jaggedConfig` |
| `hstu_dense_forward.cpp` (kernel) | Modified | 入口函数添加 `jagged_config` 参数 |
| `test_hstu_paged_forward.py` | Modified | 添加 dynamic maxseq 测试用例 |

### 详细修改

#### 1. PyTorch Binding (`hstu_paged.cpp`)

```cpp
// 函数签名
at::Tensor hstu_paged_forward_impl_npu(
    ...
    const c10::optional<at::Tensor>& jaggedConfig)  // 新增

// 处理逻辑
at::Tensor acJaggedConfig;
if (jaggedConfig.has_value()) {
    acJaggedConfig = jaggedConfig.value().to(torch::kInt64);
    TORCH_CHECK(acJaggedConfig.dim() == 1 && acJaggedConfig.size(0) == 2,
                "jagged_config must be 1D tensor with 2 elements [max_seq_q, max_seq_k]");
} else {
    acJaggedConfig = at::Tensor();
}

// TORCH_LIBRARY 定义
"Tensor? jagged_config=None) -> Tensor"
```

#### 2. Input Index (`tiling_policy_define.h`)

```cpp
namespace INPUT_INDEX_T {
    ...
    constexpr int NUM_TARGET_INDEX = 13;
    constexpr int JAGGED_CONFIG_INDEX = 14;  // 新增
}
```

#### 3. Operator Definition (`hstu_dense_forward.cpp`)

```cpp
this->Input("jagged_config")
    .ParamType(OPTIONAL)
    .DataType({ge::DT_INT64})
    .FormatList({ge::FORMAT_ND});
```

#### 4. Tiling Data (`hstu_dense_forward_tiling.h`)

```cpp
TILING_DATA_FIELD_DEF(int32_t, useJaggedConfig);  // 新增
```

#### 5. Tiling Logic (`tiling_policy_paged.cpp`)

```cpp
auto jaggedConfig = context->GetOptionalInputTensor(INPUT_INDEX_T::JAGGED_CONFIG_INDEX);
bool hasJaggedConfig = (jaggedConfig != nullptr);

if (hasJaggedConfig) {
    tiling.set_useJaggedConfig(1);
    // Shape 校验: 必须为 [2]
    auto jaggedConfigShape = context->GetInputShape(INPUT_INDEX_T::JAGGED_CONFIG_INDEX)->GetStorageShape();
    OPS_CHECK(jaggedConfigShape.GetDimNum() != 1 || jaggedConfigShape.GetDim(0) != 2,
        OPS_LOG_E("Tiling Debug", "jagged_config must be [2]"),
        return false);
} else {
    tiling.set_useJaggedConfig(0);
}
```

#### 6. Kernel Args (`hstu_dense_forward_kernel_patten_bsnd.h`)

```cpp
struct Args {
    ...
    GM_ADDR numTarget;
    GM_ADDR jaggedConfig;  // 新增
    GM_ADDR attnOutput;
    ...
};
```

#### 7. Kernel Read Logic (`hstu_dense_forward_kernel_patten_bsnd.h`)

```cpp
// InitArgs 中
if (tilingDataPtr->useJaggedConfig && args.jaggedConfig != nullptr) {
    GlobalTensor<int64_t> jaggedConfigGt;
    jaggedConfigGt.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.jaggedConfig), 2);
    this->maxSeqLenQ = jaggedConfigGt.GetValue(0);
    this->maxSeqLenK = jaggedConfigGt.GetValue(1);
} else {
    this->maxSeqLenQ = tilingDataPtr->maxSeqLenq;
    this->maxSeqLenK = tilingDataPtr->maxSeqLenk;
}
```

#### 8. Kernel Entry (`hstu_dense_forward.cpp`)

```cpp
extern "C" __global__ __aicore__ void hstu_dense_forward(
    ...
    GM_ADDR num_target,
    GM_ADDR jagged_config,  // 新增
    GM_ADDR attnOutput,
    ...
)
{
    HstuDenseForward::Args args{..., jagged_config, ...};
    ...
}
```

## API

### Python 接口

```python
torch.ops.mxrec.hstu_paged(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    kv_cache: Tensor,
    mask: Optional[Tensor] = None,
    attn_bias: Optional[Tensor] = None,
    mask_type: int = 0,
    max_seq_len: int = 0,        # Legacy: 仍需传入（向后兼容）
    max_seq_len_k: int = 0,      # Legacy: 仍需传入（向后兼容）
    silu_scale: float = 0.0,
    seq_offset: Tensor,
    seq_offset_k: Tensor,
    seq_offset_t: Tensor,
    page_offsets: Tensor,
    page_ids: Tensor,
    last_page_len: Tensor,
    num_target: Tensor,
    target_group_size: int = 0,
    alpha: Optional[float] = 1.0,
    jagged_config: Optional[Tensor] = None,  # 新增：动态 maxseq
) -> Tensor
```

### 使用示例

```python
# Legacy 方式（向后兼容）
output = torch.ops.mxrec.hstu_paged(
    q=query, k=key, v=value,
    max_seq_len=1024,
    max_seq_len_k=2048,
    ...
)

# Dynamic 方式（新增）
jagged_config = torch.tensor([max_seq_q, max_seq_k], dtype=torch.int64, device="npu")
output = torch.ops.mxrec.hstu_paged(
    q=query, k=key, v=value,
    max_seq_len=1024,      # 仍需传入，但会被 jagged_config 覆盖
    max_seq_len_k=2048,
    jagged_config=jagged_config,
    ...
)
```

## Test Plan

### 新增测试用例

```python
@pytest.mark.parametrize("use_jagged_config", [False, True], ids=["legacy", "dynamic"])
def test_paged_hstu_attn_kernel_dynamic_maxseq(
    ...
    use_jagged_config,
):
    """Test hstu_paged with both legacy (attr) and dynamic (jagged_config tensor) maxseq paths."""

    jagged_config = None
    if use_jagged_config:
        jagged_config = torch.tensor([max_seq_len_q, max_seq_len_k], dtype=torch.int64, device=device)

    attn_out = torch.ops.mxrec.hstu_paged(
        ...,
        jagged_config=jagged_config,
    )
```

### 测试命令

```bash
# 运行 dynamic maxseq 测试
pytest test_hstu_paged_forward.py -v -k "dynamic_maxseq"

# 分别运行 legacy 和 dynamic 路径
pytest test_hstu_paged_forward.py -v -k "legacy"
pytest test_hstu_paged_forward.py -v -k "dynamic"

# 全量测试
pytest test_hstu_paged_forward.py -v --hstu-accuracy
```

### 测试覆盖

| 测试场景 | 用例 |
|----------|------|
| Legacy 路径 | `test_paged_hstu_attn_kernel_dynamic_maxseq[...-legacy]` |
| Dynamic 路径 | `test_paged_hstu_attn_kernel_dynamic_maxseq[...-dynamic]` |
| 原有用例回归 | `test_paged_hstu_attn_kernel[...]` |

## Compatibility

### 向后兼容性

- **完全兼容**：不传 `jagged_config` 时行为与原有实现完全一致
- **API 兼容**：原有调用方式无需修改
- **精度一致**：两种路径计算结果一致

### 注意事项

1. `jagged_config` 必须为 `int64` 类型
2. `jagged_config` 必须为 1D Tensor，shape 为 `[2]`
3. 当同时传入 `max_seq_len` Attr 和 `jagged_config` Tensor 时，Tensor 优先

## Checklist

- [x] Phase 1: Host 侧接口打通
  - [x] hstu_paged.cpp 添加参数
  - [x] tiling_policy_define.h 添加 Index
  - [x] hstu_dense_forward.cpp 添加 Input 定义
  - [x] hstu_dense_forward_tiling.h 添加字段
  - [x] tiling_policy_paged.cpp 添加检测逻辑
- [x] Phase 2: Kernel 侧实现
  - [x] Args 结构体添加 jaggedConfig
  - [x] Kernel 入口函数添加参数
  - [x] InitArgs 添加分支读取逻辑
- [x] 测试用例
  - [x] Legacy 路径测试
  - [x] Dynamic 路径测试
  - [x] 精度验证

---

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>
