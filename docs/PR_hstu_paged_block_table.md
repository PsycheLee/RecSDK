# Pull Request: hstu_paged 算子新增 vLLM 风格 2D block_table 输入格式

## 问题/功能描述

### 背景

原 `hstu_paged` 算子的入参设计参考了 TensorRT 的实现方式，使用 CSR 风格三元组表示 page 映射：

```python
page_offsets: Tensor[batch_size + 1]  # 每个样本的 page 起始偏移
page_ids: Tensor[total_pages]          # 所有样本的物理 page id 拼接
last_page_len: Tensor[batch_size]      # 每个样本最后一个 page 的有效长度
```

### 现有问题

这种设计导致上层框架需要在 Python 层进行预处理，将 vLLM 的 `block_table` 转换为 CSR 格式：

1. 预处理耗时长：需要在 CPU 上计算 `page_offsets`、拼接 `page_ids`、计算 `last_page_len`
2. 额外数据传输：预处理后的数据需要从 CPU 传输到 NPU
3. 接口不兼容：与 vLLM PagedAttention 的原生数据结构不一致，需要维护 3 个张量

### 功能目标

将 `page_offsets`、`page_ids`、`last_page_len` 三个参数融合到一个 `block_table` 参数中：

- `block_table` 是 vLLM 中已经维护好的 KV cache 映射表
- 每个 batch 对应 `block_table` 的一行，结合 `seq_offset_k` 可以定位到每个 batch 需要用到哪些 KV cache
- 将预处理逻辑内化到算子内部，避免 Python 层的额外计算

block_table 结构：
```python
block_table: Tensor[batch_size, max_blocks_per_seq]
# 每行对应一个 batch 样本
# 每列存储该样本第 i 个逻辑 block 对应的物理 block 索引
# 无效位置填充 -1
```

寻址示例：
```
batch_size = 2, max_blocks = 4, page_size = 64

block_table = [
    [3, 7, 2, -1],   # 样本0: 逻辑block 0→物理3, 1→7, 2→2
    [1, 5, -1, -1],  # 样本1: 逻辑block 0→物理1, 1→5
]

对于样本0的第130个token (130 = 2*64 + 2):
  物理block = block_table[0][130 // 64] = block_table[0][2] = 2
  物理地址 = kv_cache[2, :, 130 % 64, :, :]
```

### 性能收益

| 对比项 | CSR 三元组 | 2D block_table |
|--------|-----------|----------------|
| 输入张量数 | 3 个 | 1 个 |
| Python 预处理 | 需要计算 offsets/拼接 ids | 无需预处理 |
| 与 vLLM 兼容性 | 需要格式转换 | 原生兼容 |
| Kernel 寻址复杂度 | 间接索引 | O(1) 直接索引 |

---

## 修改方案描述

### 整体架构

- PyTorch 接口层: hstu_paged.cpp
  - 新增 block_table 参数，互斥校验

- Host Tiling 层: tiling_policy_paged.cpp
  - 路径选择，设置 useBlockTable/maxBlocks

- TilingData: hstu_dense_forward_tiling.h
  - 新增 useBlockTable, maxBlocks 字段

- Kernel 层: hstu_paged_forward_kernel.h
  - 双路径寻址实现

### 关键修改

#### 1. TilingData 新增字段

```cpp
// hstu_dense_forward_tiling.h
TILING_DATA_FIELD_DEF(int32_t, useBlockTable);  // 路径选择标志
TILING_DATA_FIELD_DEF(int64_t, maxBlocks);      // block_table 第二维大小
```

#### 2. Host Tiling 路径选择

```cpp
// tiling_policy_paged.cpp
bool hasBlockTablePath = (blockTable != nullptr);
bool hasCsrPath = (pagedIds != nullptr && pagedOffset != nullptr && lastPageLen != nullptr);

// 互斥校验：必须提供其一，不能同时提供
OPS_CHECK(!hasBlockTablePath && !hasCsrPath, ...);
OPS_CHECK(hasBlockTablePath && hasCsrPath, ...);

if (hasBlockTablePath) {
    tiling.set_useBlockTable(1);
    tiling.set_maxBlocks(blockTableShape.GetDim(1));
} else {
    tiling.set_useBlockTable(0);
    tiling.set_maxBlocks(0);
}
```

#### 3. Kernel 双路径寻址

```cpp
// hstu_paged_forward_kernel.h
__aicore__ inline int64_t GetPageId(uint32_t batchId, uint32_t pageIdx) {
    if (useBlockTable) {
        // 2D block_table: O(1) 直接索引
        return blockTableGt.GetValue(batchId * maxBlocks + pageIdx);
    } else {
        // CSR: 通过 offsets 索引
        int64_t pageStart = pageOffsetGt.GetValue(batchId);
        return pageIdsGt.GetValue(pageStart + pageIdx);
    }
}
```

### 接口使用

```python
import mxrec

# 方式一：2D block_table（推荐，与 vLLM 兼容）
output = mxrec.hstu_paged(
    q=query, k=key, v=value,
    kv_cache=kv_cache,
    seq_offset=seq_offset_q,
    seq_offset_k=seq_offset_k,
    seq_offset_t=seq_offset_t,
    block_table=block_table,    # [batch_size, max_blocks] ← 新增
    num_target=num_target,
    max_seq_len=max_seq_len,
    max_seq_len_k=max_seq_len_k,
)

# 方式二：CSR 三元组（向后兼容）
output = mxrec.hstu_paged(
    ...,
    page_offsets=page_offsets,
    page_ids=page_ids,
    last_page_len=last_page_len,
)
```

互斥约束：必须提供 `block_table` 或 CSR 三元组之一，不能同时提供。

### 变更文件

| 文件 | 说明 |
|------|------|
| `hstu_dense_forward_tiling.h` | 新增 `useBlockTable`, `maxBlocks` 字段 |
| `tiling_policy_paged.cpp` | 路径选择逻辑，互斥校验 |
| `hstu_paged.cpp` | PyTorch 接口新增 `block_table` 参数 |
| `hstu_paged_forward_kernel.h` | 双路径寻址实现 |
| `test_hstu_paged_forward.py` | 新增 2D block_table 测试用例 |
