# HSTU Paged Attention 重构文档

## 1. 目标

将 HSTU Paged Attention 从 "Host-side pre-computed Offset" 模式迁移到 vLLM 标准的 "Block Table + 动态推导" 模式。

**核心变更**：
- Python 侧不再传入 `page_offsets` 和 `last_page_len` 参数
- C++ 侧（torch_plugin）自动计算这两个兼容性参数
- Kernel 侧已改为动态计算，不依赖这两个输入

---

## 2. 当前问题

### 2.1 错误现象
```
Fatal Python error: Segmentation fault
ExecutorAddAttr][202207] OpName:[HstuDenseForward_0] Add Float attr index 3, attrLen 4
```

Segfault 发生在调用 `torch.ops.mxrec.hstu_paged()` 时。

### 2.2 可能原因

| 原因 | 说明 | 状态 |
|------|------|------|
| `pageIdx < 0` | block_table 中 padding 值为 -1，直接用于内存偏移计算导致崩溃 | 已添加边界保护 |
| `pageOffsets` 计算错误 | 2D block_table 的 offset 应为 `[0, MaxBlocks, 2*MaxBlocks, ...]` | 待验证 |
| Tiling `maxBlocksPerBatch` 不匹配 | 必须等于 `block_table.shape[1]` | 待验证 |
| Kernel 已重新编译 | 修改后的 kernel 代码已生效 | 已确认 |

---

## 3. 编译链条

### 3.1 组件关系

```
┌─────────────────────────────────────────────────────────────────┐
│                        Python 测试代码                           │
│  test_hstu_paged_forward.py                                     │
│  调用: torch.ops.mxrec.hstu_paged(...)                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Torch Plugin 层                               │
│  libfbgemm_npu_api.so (包含所有算子适配层)                        │
│  源码: hstu_paged.cpp                                            │
│  功能: 计算 page_offsets/last_page_len，调用 aclnn API           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    AscendC 算子层                                │
│  custom_opp_hce_aarch64.run (算子安装包)                         │
│  包含: op_host (tiling) + op_kernel (计算)                       │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 编译步骤

#### Step 1: 编译 AscendC 算子 (op_host + op_kernel)
```bash
cd /data2/RecSDK/cust_op/ascendc_op/ai_core_op/hstu_dense_forward/v220
bash run.sh
```
**输出**: `custom_opp_hce_aarch64.run` 安装到 CANN opp vendors 目录

#### Step 2: 编译 Torch Plugin
```bash
cd /data2/RecSDK/cust_op/framework/torch_plugin/torch_library/common
bash build_ops.sh
```
**输出**: `libfbgemm_npu_api.so` 安装到 Python site-packages

#### Step 3: 运行测试
```bash
cd /data2/RecSDK/cust_op/test/hstu_dense/torch
python3 -m pytest -s -x test_hstu_paged_forward.py --hstu-accuracy
```

---

## 4. 受影响文件

### 4.1 Torch Plugin 层

| 文件 | 路径 | 修改内容 |
|------|------|----------|
| hstu_paged.cpp | `cust_op/framework/torch_plugin/torch_library/hstu/` | NPU 向量化计算 page_offsets/last_page_len |

**关键代码**:
```cpp
// 版本: v2.0-npu-vectorized
// 计算 page_offsets 和 last_page_len
int64_t pageSize = denseKvCache.size(2);
auto seqLenK = acSeqOffsetK.slice(0, 1) - acSeqOffsetK.slice(0, 0, -1);
auto histLen = seqLenK - acNumTarget;
// ... 计算逻辑
```

### 4.2 AscendC 算子层

| 文件 | 路径 | 修改内容 |
|------|------|----------|
| hstu_paged_forward_kernel.h | `op_kernel/` | 添加 pageIdx 边界保护 |
| tiling_policy_paged.cpp | `op_host/` | maxBlocksPerBatch 从 block_table.shape[1] 获取 |
| hstu_dense_forward.cpp | `op_host/` | page_offsets/last_page_len 定义为 OPTIONAL |

**Kernel 边界保护**:
```cpp
int64_t pageIdx = pageIdsGt.GetValue(tableIdx);
// 边界保护：跳过无效的 pageIdx
if (pageIdx < 0) {
    continue;
}
```

### 4.3 测试文件

| 文件 | 路径 | 说明 |
|------|------|------|
| test_hstu_paged_forward.py | `cust_op/test/hstu_dense/torch/` | PR 合并用测试 |
| test.py | `op_host/` | 实机调试用测试 |

---

## 5. 数据流

```
Python 调用:
  torch.ops.mxrec.hstu_paged(
      q, k, v, kv_cache, mask, ...,
      page_ids=block_table,  # 2D [Batch, MaxBlocks]
      num_target=num_candidates,
      # 不传 page_offsets, last_page_len
  )
       │
       ▼
hstu_paged.cpp (torch_plugin):
  1. 计算 pageOffsets = cumsum([0, numPages])  或  [0, MaxBlocks, 2*MaxBlocks, ...]
  2. 计算 lastPageLen = histLen % pageSize
  3. 调用 EXEC_NPU_CMD(aclnnHstuDenseForward, ..., pageOffsets, ..., lastPageLen, ...)
       │
       ▼
op_host/hstu_dense_forward.cpp:
  - page_offsets: OPTIONAL 输入
  - last_page_len: OPTIONAL 输入
  - 从 page_ids.shape[1] 获取 maxBlocksPerBatch
       │
       ▼
op_kernel/hstu_paged_forward_kernel.h:
  - 使用 batchId * maxBlocksPerBatch + relativeBlockIdx 索引 block_table
  - 动态计算 pageNum 和 lastPageLen
  - 不使用传入的 page_offsets/last_page_len
```

---

## 6. 调试方法

### 6.1 同步模式
```bash
export ASCEND_LAUNCH_BLOCKING=1
```

### 6.2 详细日志
```bash
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
```

### 6.3 版本确认
运行测试时应看到:
```
[HSTU_PAGED] Version: v2.0-npu-vectorized
```

---

## 7. 待解决问题

1. **验证 pageOffsets 计算逻辑**
   - 2D block_table 时应为 `[0, MaxBlocks, 2*MaxBlocks, ...]`
   - 而非基于实际 page 数量的 cumsum

2. **检查 tiling 一致性**
   - `maxBlocksPerBatch` 必须等于 `block_table.shape[1]`

3. **添加更多调试信息**
   - 在 kernel 中打印 `tableIdx`, `pageIdx` 值
   - 确认是否有越界访问

---

## 8. 参考资料

- vLLM Paged Attention: Block Table 2D 寻址方式
- AscendC 算子开发手册
- RecSDK 自定义算子说明: `cust_op/README.md`
