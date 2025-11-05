# 使用PyTorch框架调用split_embedding_codegen_forward_unweighted和backward_codegen_adagrad_unweighted_exact算子

该样例基于 PyTorch 2.6.0 和 Python 3.11.0 运行。

### PyTorch框架对外接口原型

```python
torch.ops.fbgemm.split_embedding_codegen_forward_unweighted_cuda(Tensor dev_weights, Tensor uvm_weights,
    Tensor lxu_cache_weights, Tensor weights_placements, Tensor weights_offsets, Tensor D_offsets, SymInt total_D,
    SymInt max_D, Tensor indices, Tensor offsets, int pooling_mode, Tensor lxu_cache_locations,
    Tensor uvm_cache_stats, int output_dtype, bool is_experimental, Tensor hash_indices = None,
    Tensor offset_per_key = None) -> Tensor

torch.ops.fbgemm.split_embedding_codegen_lookup_adagrad_function(Tensor placeholder_autograd_tensor,
    Tensor(a!) dev_weights, Tensor(b!) uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements,
    Tensor weights_offsets, Tensor D_offsets, SymInt total_D, SymInt max_D, Tensor hash_size_cumsum,
    int total_hash_size_bits, Tensor indices, Tensor offsets, int pooling_mode, Tensor? indice_weights,
    Tensor? feature_requires_grad, Tensor lxu_cache_locations, bool gradient_clipping, float max_gradient,
    bool stochastic_rounding, Tensor momentum1_dev, Tensor momentum1_uvm, Tensor momentum1_placements,
    Tensor momentum1_offsets, Tensor? hash_indices = None, Tensor? unique_ids = None, Tensor? unique_offsets = None,
    Tensor? unique_inverse = None, float eps = 0, float learning_rate = 0, int output_dtype=0,
    Tensor? B_offsets=None, Tensor? vbe_output_offsets_feature_rank=None, Tensor? vbe_B_offsets_rank_per_feature=None,
    SymInt max_B=-1, SymInt max_B_feature_rank=-1, SymInt vbe_output_size=-1, bool is_experimental=False, bool use_uniq_cache_locations_bwd=False, bool use_homogeneous_placements=False, Tensor? uvm_cache_stats=None,
    Tensor? prev_iter_dev=None, int iter=0, bool apply_global_weight_decay=False, float gwd_lower_bound=0) -> Tensor

torch.ops.fbgemm.split_embedding_backward_codegen_adagrad_unweighted_exact_cuda(Tensor grad_output,
    Tensor(a!) dev_weights, Tensor(b!) uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements,
    Tensor weights_offsets, Tensor D_offsets, SymInt max_D, Tensor hash_size_cumsum, int total_hash_size_bits,
    Tensor indices, Tensor offsets, int pooling_mode, Tensor lxu_cache_locations, int unused_,
    int max_segment_length_per_warp, bool stochastic_rounding, int info_B_num_bits, int info_B_mask_int64,
    bool use_uniq_cache_locations, bool use_homogeneous_placements, Tensor momentum1_dev, Tensor momentum1_uvm,
    Tensor momentum1_placements, Tensor momentum1_offsets, Tensor hash_indices = None, Tensor unique_ids = None,
    Tensor unique_offsets = None, Tensor unique_inverse = None, Tensor offset_per_key = None, float eps = 0,
    float learning_rate = 0) -> Tensor

torch.ops.fbgemm.split_embedding_codegen_lookup_adam_function(Tensor placeholder_autograd_tensor,
    Tensor(a!) dev_weights, Tensor(b!) uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements,
    Tensor weights_offsets, Tensor D_offsets, SymInt total_D, SymInt max_D, Tensor hash_size_cumsum,
    int total_hash_size_bits, Tensor indices, Tensor offsets, int pooling_mode, Tensor? indice_weights,
    Tensor? feature_requires_grad, Tensor lxu_cache_locations, bool gradient_clipping, float max_gradient,
    bool stochastic_rounding, Tensor momentum1_dev, Tensor momentum1_uvm, Tensor momentum1_placements,
    Tensor momentum1_offsets, Tensor momentum2_dev, Tensor momentum2_uvm, Tensor momentum2_placements,
    Tensor momentum2_offsets, Tensor? hash_indices = None, Tensor? unique_ids = None, Tensor? unique_offsets = None,
    Tensor? unique_inverse = None, float eps = 0, float learning_rate = 0, float beta1 = 0, float beta2 = 0, 
    float weight_decay = 0, int iter = 0, int output_dtype=0, Tensor? B_offsets=None,
    Tensor? vbe_output_offsets_feature_rank=None, Tensor? vbe_B_offsets_rank_per_feature=None,
    SymInt max_B=-1, SymInt max_B_feature_rank=-1, SymInt vbe_output_size=-1, bool is_experimental=False,
    bool use_uniq_cache_locations_bwd=False, bool use_homogeneous_placements=False, Tensor? uvm_cache_stats=None,
    Tensor? prev_iter_dev=None, bool apply_global_weight_decay=False, float gwd_lower_bound=0)-> Tensor

torch.ops.fbgemm.split_embedding_backward_codegen_adam_unweighted_exact_cuda(Tensor grad_output, 
    Tensor(a!) dev_weights, Tensor(b!) uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements,
    Tensor weights_offsets, Tensor D_offsets, SymInt max_D, Tensor hash_size_cumsum, int total_hash_size_bits,
    Tensor indices, Tensor offsets, int pooling_mode, Tensor lxu_cache_locations, int unused_,
    int max_segment_length_per_warp, bool stochastic_rounding, int info_B_num_bits, int info_B_mask_int64,
    bool use_uniq_cache_locations, bool use_homogeneous_placements, Tensor momentum1_dev, Tensor momentum1_uvm,
    Tensor momentum1_placements, Tensor momentum1_offsets, Tensor momentum2_dev, Tensor momentum2_uvm,
    Tensor momentum2_placements, Tensor momentum2_offsets, Tensor hash_indices = None, Tensor unique_ids = None,
    Tensor unique_offsets = None, Tensor unique_inverse = None, Tensor offset_per_key = None, float eps = 0,
    float learning_rate = 0, float beta1 = 0, float beta2 = 0, int iter = 0) -> Tensor

torch.ops.fbgemm.split_embedding_codegen_lookup_sgd_function(Tensor placeholder_autograd_tensor, 
    Tensor(a!) dev_weights, Tensor(b!) uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements,
    Tensor weights_offsets, Tensor D_offsets, SymInt total_D, SymInt max_D, Tensor hash_size_cumsum,
    int total_hash_size_bits, Tensor indices, Tensor offsets, int pooling_mode, Tensor? indice_weights,
    Tensor? feature_requires_grad, Tensor lxu_cache_locations, bool gradient_clipping, float max_gradient,
    bool stochastic_rounding, Tensor? hash_indices = None, Tensor? unique_ids = None, Tensor? unique_offsets = None,
    Tensor? unique_inverse = None, float learning_rate = 0, int output_dtype=0, Tensor? B_offsets=None,
    Tensor? vbe_output_offsets_feature_rank=None, Tensor? vbe_B_offsets_rank_per_feature=None, SymInt max_B=-1,
    SymInt max_B_feature_rank=-1, SymInt vbe_output_size=-1, bool is_experimental=False, 
    bool use_uniq_cache_locations_bwd=False, bool use_homogeneous_placements=False, Tensor? uvm_cache_stats=None,
    Tensor? prev_iter_dev=None, int iter=0, bool apply_global_weight_decay=False, float gwd_lower_bound=0) -> Tensor

torch.ops.fbgemm.split_embedding_backward_codegen_sgd_unweighted_exact_cuda(Tensor grad_output,
    Tensor(a!) dev_weights, Tensor(b!) uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements,
    Tensor weights_offsets, Tensor D_offsets, SymInt max_D, Tensor hash_size_cumsum, int total_hash_size_bits,
    Tensor indices, Tensor offsets, int pooling_mode, Tensor lxu_cache_locations, int unused_, 
    int max_segment_length_per_warp, bool stochastic_rounding, int info_B_num_bits, int info_B_mask_int64,
    bool use_uniq_cache_locations, bool use_homogeneous_placements, Tensor hash_indices = None,
    Tensor unique_ids = None, Tensor unique_offsets = None, Tensor unique_inverse = None, Tensor offset_per_key = None,
    float learning_rate = 0) -> Tensor

```

### 参数说明
|  名称  |  输入/输出  |  数据类型  |  数据格式  |  范围  |  说明  |
|  ---- |  ---- |  ----  |  ----  |  ----  |  ----  |
|  grad_output | 输入 | float32 | poolingSum/poolingMean: [batch_size, total_D] poolingNone:[len(indices), maxD] | NA |查询向量的反向的梯度 |
|  dev_weights | 输入 | float32 | [total_table_size] | NA | 一维数组,所有表的权重，表的embedding_dim必须为8的整数倍 |
|  uvm_weights | 输入 | float32 | NA | NA | 预留参数不支持配置 |
|  lxu_cache_weights | 输入 | float32 | NA | NA | 预留参数不支持配置 |
|  weights_placements | 输入 | int32 | NA | NA | 一维数组, 每个特征对应的表偏移起始 |
|  weights_offsets | 输入 | int64 | [feat_cnt] | feat_cnt >= table_num | 一维数组, 每个特征对应的表偏移起始 |
|  D_offsets | 输入 | int32 | [feat_cnt + 1] | 数值必须从0开始依次递增 | 每个特征的embedding_dim的累加和 |
|  hash_size_cumsum | 输入 | int64 | [feat_cnt] | 数值必须从0开始依次递增 | 每个特征的num_embedding累加和 |
|  indices | 输入 | int64 | NA | 每张表的索引[0, num_embedding] | 查表索引,一维数组 len(indices) = offset[-1], 由用户保证输入数据正确性 |
|  offsets | 输入 | int64 | [feat_cnt * batch_size + 1] | 数值必须从0开始依次递增 | 查表索引对应的偏移, 由用户保证输入数据正确性 |
|  lxu_cache_weights | 输入 | int32 | NA | NA | 预留参数不支持配置 |
|  offset_per_key  | 输入  | int64  | NA | NA | 每张表的查表索引量对应的偏移 |
|  momentum1_dev | 输入 | float32 | [total_table_size] | NA |一阶动量，用于adagrad和adam优化器 |
|  momentum1_uvm | 输入 | float32 | [total_table_size] | NA |保留参数 |
|  momentum1_placements | 输入 | int32 | NA | NA |保留参数 |
|  momentum1_offsets | 输入 | int64 | NA | NA |保留参数 |
|  momentum2_dev | 输入 | float32 | NA | NA |二阶动量，用于adam优化器 |
|  momentum2_uvm | 输入 | float32 | NA | NA |保留参数 |
|  momentum2_placements | 输入 | int32 | NA | NA |保留参数 |
|  momentum2_offsets | 输入 | int32 | NA | NA |保留参数 |
|  hash_indices | 可选输入 | int64 | NA | [0, num_embedding] | 映射后的查表索引, 一维数组 len(indices) = offset[-1] |
|  unique_id | 可选输入 | float32 | NA | [0, num_embedding] | 去重后查表索引, 一维数组 len(unique_id) = offset[-1] |
|  unique_hash_size | 可选输入 | int64 | NA | NA | 查表索引对应的偏移 |
|  unique_inverse | 可选输入 | int64 | NA | [0, num_embedding] | 去重后的索引和原始索引的对应关系 |
|  table_indice_offsets | 可选输入 | float32 | [feat_cnt + 1] | NA | 每个特征的查表下标数累加和 |
|  max_D | 属性 | int64 | NA | NA | 最大的embedding_dim |
|  total_hash_size_bits | 属性 | bool | NA | NA | hash表size和的int值用多少位bit表示 |
|  pooling_mode | 属性 | int64 | NA | NA | poolingSum:0, poolingMean:1, poolingNone:2 |
|  BT_block_size | 属性 | int64 | NA | NA | 保留参数 |
|  max_segment_length_per_warp | 属性 | int64 | NA | NA | 保留参数 |
|  stochastic_rounding | 属性 | int64 | NA | NA | 保留参数 |
|  info_B_num_bits | 属性 | int64 | NA | NA | 保留参数 |
|  info_B_mask_int64 | 属性 | int64 | NA | NA | 保留参数 |
|  use_uniq_cache_locations | 属性 | int64 | NA | NA | 保留参数 |
|  use_homogeneous_placements | 属性 | int64 | NA | NA | 保留参数 |
|  optim_type | 属性 | int64 | NA | NA | 优化器类型，adagrad:1, adam:2, sgd:3 |
|  eps | 属性 | float32 | NA | NA | 一个非常小的常数，防止分母为0，用于adam和adagrad优化器 |
|  learning_rate | 属性 | float32 | NA | NA | 学习率 |
|  beta1 | 属性 | float32 | NA | NA | 衰减率，通常为0.9 |
|  beta2 | 属性 | float32 | NA | NA | 衰减率，通常为0.999 |
|  iter | 属性 | float32 | NA | NA | 迭代次数用于adam优化器 |
|  output_dtype | 属性 | int64 | NA | NA |保留参数 |
|  is_experimental | 属性 | bool |  NA | NA | 保留参数 |
|  out | 输出 | float32 | [len(unique_id), maxD] | NA | 查表索引的梯度累加和 |
|  momentum1_dev_out | 输出 | float32 | [total_table_size] | NA | 更新后的一阶动量 |
|  momentum2_dev_out | 输出 | float32 | [total_table_size] | NA | 更新后的二阶动量 |
|  weights_dev_out | 输出 | float32 | [total_table_size] | NA | 更新后的表的权重 |

### 算子调用示例

注意：该算子为内部查表接口，不建议直接调用
```python
import sysconfig
from collections import defaultdict

import torch
from fbgemm_gpu.split_table_batched_embeddings_ops_training import SplitTableBatchedEmbeddingBagsCodegen
from hybrid_torchrec.distributed.batched_embedding_kernel import HybridSplitTableBatchedEmbeddingBagsCodegen
from torch.optim import SGD

import torchrec
from torchrec import JaggedTensor, KeyedJaggedTensor, PoolingType, ComputeDevice

torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")
DEVICEID = "npu:0"

def test_lookup_multi_tables(unique=True)
    tables = [(98, 16), (14, 16), (20, 16)]
    optim = SGD
    pooling_mode = PoolingType.SUM
    batch_size = 64
    max_len = 20
    lengths = torch.randint(0, max_len, (batch_size * len(tables),))
    offsets = torch.zeros((lengths.shape[0] + 1,), dtype=lengths.dtype)
    torch.cumsum(lengths, 0, out=offsets[1:])
    indices_test = []
    for ind, table in enumerate(tables):
        num = torch.sum(lengths[batch_size * ind: batch_size * (ind + 1)])
        indices = torch.randint(0, table[0], (num.item(),)).to(torch.int64)
        indices_test.append(indices)
    indices = torch.cat(indices_test).to(DEVICEID).to(torch.int64)
    offsets = offsets.to(DEVICEID).to(torch.int64)
    embedding_specs = [
        (num_embeddings, embedding_dim, EmbeddingLocation.DEVICE, ComputeDevice.NPU)
        for (num_embeddings, embedding_dim) in tables
    ]
    if unique:
        ebc_class = HybridSplitTableBatchedEmbeddingBagsCodegen
    else:
        ebc_class = SplitTableBatchedEmbeddingBagsCodegen
        kwargs = dict()

    tbe = ebc_class(
        embedding_specs,
        optimizer=TORCH_OPTIMIZER_TO_FBGEMM[optim],
        device=torch.device(DEVICEID),
        pooling_mode=TORCH_POOLING_MODE_TO_FBGEMM[pooling_mode],
        feature_table_map=params.feature_map,
    )

    if params.unique:   
        unique_indices, unique_inverse, unique_offset = generate_unique(jt_lst[i], params.feature_map)
        unique_indices = torch.cat(unique_indices).to(DEVICEID).to(torch.int64)
        unique_inverse = torch.cat(unique_inverse).to(DEVICEID).to(torch.int64)
        unique_offset = torch.Tensor(unique_offset).to(DEVICEID).to(torch.int64)
        kwargs = dict(unique_indices=unique_indices, unique_offset=unique_offset, unique_inverse=unique_inverse)
    output = tbe(indices, offsets, **kwargs)
    loss = torch.sum(output ** 2 / 2)
    loss.backward()
```

## 编译与部署

算子编译与部署请参考 [RecSDK\cust_op\README.md](../../../../../README.md) 中 "单算子使用说明" 章节：
- [算子编译](../../../../../README.md#1算子编译)
- [算子适配层编译](../../../../../README.md#2算子适配层编译)

> **提示**
> 以上示例仅展示基本用法，如需更全面的精度测试与边界用例，请参考完整测试文件：  
> - [`RecSDK/cust_op\test\split_embedding_codegen_lookup_adagrad_function_test\torch\test_split_embedding_codegen_lookup_function.py`](../../../../../test/split_embedding_codegen_lookup_adagrad_function_test/torch/test_split_embedding_codegen_lookup_function.py)
