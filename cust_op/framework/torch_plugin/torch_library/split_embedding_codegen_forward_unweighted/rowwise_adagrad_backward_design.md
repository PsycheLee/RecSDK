# Rowwise Adagrad反向实现设计文档

## 1. 概述

本文档描述了在RecSDK中实现`split_embedding_nobag_backward_codegen_rowwise_adagrad_unweighted_exact_npu`算子的详细设计方案。该算子是Rowwise Adagrad优化器的反向传播实现，用于处理稀疏嵌入表的梯度更新。

### 1.1 背景
Rowwise Adagrad是一种优化的Adagrad变体，它在计算梯度累积时按行进行操作，而不是按元素进行。这种方法减少了内存消耗，并且在某些情况下能够提供更好的收敛性能。

### 1.2 目标
1. 实现Rowwise Adagrad优化器的反向传播逻辑
2. 与现有的Adagrad实现保持一致的架构和接口设计
3. 充分利用Ascend C算子的高性能计算能力
4. 与PyTorch自动微分系统无缝集成

## 2. 参考实现

### 2.1 CUDA参考实现
- 文件路径: `/mnt/c/zengxiong/FBGEMM/fbgemm_gpu/codegen/genscript/gen_embedding_backward_rowwise_adagrad_split_unweighted_nobag_cuda.cu`
- 特点: 实现了Rowwise Adagrad的核心算法逻辑

### 2.2 Adagrad参考实现
1. Ascend C算子实现:
   - 路径: `/home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220`
   - 包含完整的算子定义、host端实现和kernel端实现

2. PTA实现:
   - 路径: `/home/RecSDK/cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/backward_codegen_adagrad_unweighted_exact.cpp`
   - 包含PyTorch自动微分函数和NPU算子调用接口

## 3. 算法原理

### 3.1 Rowwise Adagrad算法
Rowwise Adagrad的核心思想是在计算梯度累积时按嵌入向量的整行进行计算，而不是为每个元素单独计算。这可以表示为：

```
g_{i,:} = ∇L(w_{i,:})  // 第i行的梯度
v_i = v_i + ||g_{i,:}||²  // 按行累积梯度平方和
w_{i,:} = w_{i,:} - η / (√v_i + ε) * g_{i,:}  // 更新权重
```

其中：
- `g_{i,:}` 是第i个嵌入向量的梯度
- `v_i` 是第i个嵌入向量的历史梯度平方和
- `η` 是学习率
- `ε` 是平滑项，防止除零

### 3.2 与普通Adagrad的区别
1. 普通Adagrad为每个参数维护一个累积梯度平方值
2. Rowwise Adagrad为每个嵌入向量（行）维护一个累积梯度平方值
3. 这种简化减少了内存使用并可能改善收敛性能

## 4. 系统架构设计

### 4.1 整体架构
```
PyTorch Layer (Python)
        ↓
PTA Layer (C++)
        ↓
NPU Operator Dispatcher
        ↓
Ascend C Operator (v220)
   ↙        ↘
Host        Kernel
```

### 4.2 组件交互
1. PyTorch层通过自定义Function调用PTA层
2. PTA层进行参数验证和预处理，然后调用NPU算子
3. NPU算子分发器根据参数选择合适的Ascend C算子(v220版本)
4. Host端进行Tiling计算和资源分配
5. Kernel端执行实际的计算逻辑
 
### 4.2 PTA层实现

PTA层的主要作用是在PyTorch环境中封装Ascend C算子，提供Python接口。对于Rowwise Adagrad，我们需要在现有Adagrad实现的基础上进行扩展。

#### 4.2.1 注册机制

目前PTA层通过`EXEC_NPU_CMD`宏调用Ascend C算子，通过[optim_type](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/embedding_backward_split_async/op_host/embedding_backward_split_async_tiling.h#L34-L34)参数区分不同的优化器类型。我们需要添加一个新的优化器类型枚举值`ROWWISE_ADAGRAD`。

在PTA层代码中，我们将创建一个新的函数`split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda`，该函数与FBGEMM CUDA版本的同名函数具有相同的函数签名，但在内部调用Ascend C算子时传递`ROWWISE_ADAGRAD`作为[optim_type](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/embedding_backward_split_async/op_host/embedding_backward_split_async_tiling.h#L34-L34)参数。

具体修改如下：
1. 在[OptimizerType](file:///home/RecSDK/cust_op/framework/torch_plugin/torch_library/split_embedding_ops_backward_cpu.cpp#L35-L45)枚举中添加`ROWWISE_ADAGRAD`值
2. 创建新的函数`split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda`，与FBGEMM CUDA版本具有相同签名
3. 在`SplitEmbeddingCodegenRowwiseAdagradUnweightedExactFunction::backward`函数中调用新的`split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda`算子

这种方式可以保持接口的一致性，同时明确区分不同的优化器类型。

#### 4.2.2 函数签名设计

通过对比Adagrad和CUDA版本的函数签名，我们可以看出Rowwise Adagrad的函数签名应包含所有必要的参数，与CUDA版本完全一致：

``cpp
Tensor split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda(
    const Tensor& grad_output, 
    const Tensor& dev_weights, 
    const Tensor& uvm_weights, 
    const Tensor& lxu_cache_weights,
    const Tensor& weights_placements, 
    const Tensor& weights_offsets, 
    const Tensor& D_offsets, 
    const c10::SymInt max_D,
    const Tensor& hash_size_cumsum, 
    const int64_t total_hash_size_bits, 
    const Tensor& indices, 
    const Tensor& offsets,
    const int64_t pooling_mode, 
    const Tensor& lxu_cache_locations, 
    const int64_t BT_block_size,
    const int64_t max_segment_length_per_warp, 
    const bool stochastic_rounding, 
    const int64_t info_B_num_bits,
    const int64_t info_B_mask_int64, 
    const bool use_uniq_cache_locations, 
    const bool use_homogeneous_placements,
    Tensor momentum1_dev, 
    Tensor momentum1_uvm, 
    Tensor momentum1_placements, 
    Tensor momentum1_offsets,
    const tensor_list& grad_accumulate, 
    const Tensor& grad_accumulate_offsets, 
    const Tensor& hash_indices,
    const Tensor& unique_ids, 
    const Tensor& unique_offsets, 
    const Tensor& unique_inverse,
    const Tensor& offset_per_key, 
    const Tensor& table_grad_accumulate_offsets, 
    double eps = 0, 
    double learning_rate = 0,
    bool use_optimize = true);
```

这个签名与FBGEMM CUDA版本完全一致，确保了接口的统一性和兼容性。所有参数都是必需的，以保证与上游CUDA实现的完全兼容。

#### 4.2.3 自定义Function实现

需要创建一个新的自定义Function类`SplitLookupRowwiseAdagrad`，类似于`SplitLookupAdagrad`，但在backward方法中调用`split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda`函数。

```
class SplitLookupRowwiseAdagrad : public torch::autograd::Function<SplitLookupRowwiseAdagrad> {
public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx, /* 参数列表与SplitLookupAdagrad相同 */)
    {
        // forward实现与SplitLookupAdagrad基本相同
        // 保存上下文等操作保持一致
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs)
    {
        // 从上下文中恢复变量
        // ... 与SplitLookupAdagrad类似 ...
        
        // 调用Rowwise Adagrad的反向实现
        static auto embedding_codegen_unweighted_backward_op =
            torch::Dispatcher::singleton()
                .findSchemaOrThrow("fbgemm::split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda", "")
                .typed<decltype(split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda)>();

        const auto grad_dev_weights = embedding_codegen_unweighted_backward_op.call(
            grad_output, dev_weights, uvm_weights, lxu_cache_weights, weights_placements, weights_offsets, D_offsets,
            max_D, hash_size_cumsum, total_hash_size_bits, indices, offsets, pooling_mode, lxu_cache_locations,
            BT_block_size, max_segment_length_per_warp, stochastic_rounding, info_B_num_bits, info_B_mask_int64,
            use_uniq_cache_locations_bwd, use_homogeneous_placements, momentum1_dev, momentum1_uvm,
            momentum1_placements, momentum1_offsets, grad_accumulate, grad_accumulate_offsets, hash_indices, unique_ids,
            unique_offsets, unique_inverse, offset_per_key, table_grad_accumulate_offsets, eps, learning_rate,
            use_optimize);
            
        // 返回梯度
        return {/* 梯度列表 */};
    }
};
```

## 5. 参数分析

### 5.1 FBGEMM前向传播参数

函数名: `split_embedding_codegen_lookup_rowwise_adagrad_function`

完整参数列表:
1. [placeholder_autograd_tensor](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L19-L19) - 占位符自动梯度张量
2. [dev_weights](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L20-L20) - 设备上的权重
3. [uvm_weights](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L22-L22) - UVM存储的权重
4. [lxu_cache_weights](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L23-L23) - LxU缓存权重
5. [weights_placements](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L24-L24) - 权重放置策略
6. [weights_offsets](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L25-L25) - 权重偏移量
7. [D_offsets](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L26-L26) - D维度偏移量
8. [total_D](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L27-L27) - 总D维度
9. [max_D](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L28-L28) - 最大D维度
10. [hash_size_cumsum](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L29-L29) - 哈希大小累积和
11. [total_hash_size_bits](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L30-L30) - 总哈希大小位数
12. [indices](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L31-L31) - 索引
13. [offsets](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L32-L32) - 偏移量
14. [pooling_mode](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L38-L38) - 池化模式
15. [indice_weights](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L39-L39) - 索引权重（可选）
16. [feature_requires_grad](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L40-L40) - 特征梯度需求（可选）
17. [lxu_cache_locations](file:///home/RecSDK/torchrec/hybrid_torchrec/hybrid_torchrec/hybrid_lookup_invoke/hybrid_lookup_args.py#L41-L41) - LxU缓存位置
18. `gradient_clipping` - 梯度裁剪标志
19. `max_gradient` - 最大梯度值
20. `stochastic_rounding` - 随机舍入标志

### 5.2 反向传播参数

函数名: `split_embedding_nobag_backward_codegen_rowwise_adagrad_unweighted_exact_npu`

参数列表:
1. ctx - 上下文对象，用于保存前向传播的信息
2. grad_output - 输出梯度
3. placeholder_autograd_tensor - 占位符自动梯度张量
4. dev_weights - 设备上的权重
5. uvm_weights - UVM存储的权重
6. lxu_cache_weights - LxU缓存权重
7. weights_placements - 权重放置策略
8. weights_offsets - 权重偏移量
9. D_offsets - D维度偏移量
10. total_D - 总D维度
11. max_D - 最大D维度
12. hash_size_cumsum - 哈希大小累积和
13. total_hash_size_bits - 总哈希大小位数
14. indices - 索引
15. offsets - 偏移量
16. pooling_mode - 池化模式
17. indice_weights - 索引权重（可选）
18. feature_requires_grad - 特征梯度需求（可选）
19. lxu_cache_locations - LxU缓存位置
20. gradient_clipping - 梯度裁剪标志
21. max_gradient - 最大梯度值
22. stochastic_rounding - 随机舍入标志
23. eps - 平滑项
24. learning_rate - 学习率
25. weight_decay - 权重衰减
26. momentum1_dev - 一阶动量
27. momentum1_uvm - UVM一阶动量
28. momentum1_placements - 一阶动量放置策略
29. momentum1_offsets - 一阶动量偏移量

## 6. PTA层实现

### 6.1 PyTorch自动微分函数

创建一个新的PyTorch自动微分函数类 `SplitLookupRowwiseAdagrad`，继承自 `torch::autograd::Function<SplitLookupRowwiseAdagrad>`。

#### 6.1.1 前向传播函数
``cpp
static torch::autograd::variable_list forward(
    torch::autograd::AutogradContext* ctx,
    const at::Tensor& placeholder_autograd_tensor,
    const at::Tensor& dev_weights,
    const c10::optional<at::Tensor>& uvm_weights,
    const c10::optional<at::Tensor>& lxu_cache_weights,
    const at::Tensor& weights_placements,
    const at::Tensor& weights_offsets,
    const at::Tensor& D_offsets,
    int64_t total_D,
    int64_t max_D,
    const at::Tensor& hash_size_cumsum,
    int64_t total_hash_size_bits,
    const at::Tensor& indices,
    const at::Tensor& offsets,
    int64_t pooling_mode,
    const c10::optional<at::Tensor>& indice_weights,
    const c10::optional<at::Tensor>& feature_requires_grad,
    const at::Tensor& lxu_cache_locations,
    bool gradient_clipping,
    double max_gradient,
    bool stochastic_rounding);
```

#### 6.1.2 反向传播函数
``cpp
static torch::autograd::variable_list backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs);
```

### 6.2 NPU算子接口函数

实现NPU算子接口函数 `split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_npu`，负责调用Ascend C算子。

``cpp
at::Tensor split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_npu(
    const at::Tensor& grad_output,
    const at::Tensor& dev_weights,
    const at::Tensor& uvm_weights,
    const at::Tensor& lxu_cache_weights,
    const at::Tensor& weights_placements,
    const at::Tensor& weights_offsets,
    const at::Tensor& D_offsets,
    const c10::SymInt max_D,
    const at::Tensor& hash_size_cumsum,
    const int64_t total_hash_size_bits,
    const at::Tensor& indices,
    const at::Tensor& offsets,
    const int64_t pooling_mode,
    const at::Tensor& lxu_cache_locations,
    const int64_t BT_block_size,
    const int64_t max_segment_length_per_warp,
    const bool stochastic_rounding,
    const int64_t info_B_num_bits,
    const int64_t info_B_mask_int64,
    const bool use_uniq_cache_locations,
    const bool use_homogeneous_placements,
    at::Tensor& momentum1_dev,
    at::Tensor& momentum1_uvm,
    const at::Tensor& momentum1_placements,
    const at::Tensor& momentum1_offsets,
    const tensor_list& grad_accumulate,
    const at::Tensor& grad_accumulate_offsets,
    const at::Tensor& hash_indices,
    const at::Tensor& unique_ids,
    const at::Tensor& unique_offsets,
    const at::Tensor& unique_inverse,
    const at::Tensor& offset_per_key,
    const at::Tensor& table_grad_accumulate_offsets,
    double eps,
    double learning_rate,
    bool use_optimize);
```

### 6.3 参数说明

Rowwise Adagrad反向传播函数的参数与普通Adagrad基本一致，确保了接口的一致性：

| 参数 | 类型 | 描述 |
|------|------|------|
| `grad_output` | Tensor | 输出梯度 |
| `dev_weights`, `uvm_weights`, `lxu_cache_weights` | Tensor | 不同存储介质的权重 |
| `weights_placements`, `weights_offsets`, `D_offsets` | Tensor | 权重布局参数 |
| `max_D` | SymInt | 最大D维度 |
| `hash_size_cumsum` | Tensor | 哈希大小累积和 |
| `total_hash_size_bits` | int64_t | 总哈希大小位数 |
| `indices`, `offsets` | Tensor | 索引和偏移量 |
| `pooling_mode` | int64_t | 池化模式 |
| `lxu_cache_locations` | Tensor | LxU缓存位置 |
| `BT_block_size`, `max_segment_length_per_warp` | int64_t | 性能调优参数 |
| `stochastic_rounding` | bool | 随机舍入开关 |
| `info_B_num_bits`, `info_B_mask_int64` | int64_t | B相关信息 |
| `use_uniq_cache_locations`, `use_homogeneous_placements` | bool | 缓存和放置选项 |
| `momentum1_*` | Tensor | 一阶动量相关参数 |
| `grad_accumulate`, `grad_accumulate_offsets` | tensor_list, Tensor | 梯度累积参数 |
| `hash_indices`, `unique_ids`, `unique_offsets`, `unique_inverse` | Tensor | 哈希和去重参数 |
| `offset_per_key`, `table_grad_accumulate_offsets` | Tensor | 表级偏移量信息 |
| `eps` | double | 平滑项epsilon |
| `learning_rate` | double | 学习率 |
| `use_optimize` | bool | 是否启用优化 |

### 6.4 注册机制

PTA层通过`EXEC_NPU_CMD`宏调用Ascend C算子，通过`optim_type`参数区分不同的优化器类型。我们需要在现有的`OptimizerType`枚举中添加`ROWWISE_ADAGRAD`值：

``cpp
enum class OptimizerType {
    EXACT_SGD = 0,
    ADAGRAD = 1,
    ADAM = 2,
    SGD = 3,
    UNIQUE_ADAM = 5,
    ROWWISE_ADAGRAD = 6
};
```

在`SplitEmbeddingCodegenRowwiseAdagradUnweightedExactFunction::backward`函数中，调用新的`split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_npu`算子，并传递`ROWWISE_ADAGRAD`作为优化器类型：

```
int optim_type = static_cast<int>(OptimizerType::ROWWISE_ADAGRAD);

std::vector<IValue> inputs = {
    // ... 输入参数 ...
    static_cast<int64_t>(optim_type),
    static_cast<double>(eps),
    static_cast<double>(learning_rate),
    // ... 其他参数 ...
};

std::vector<at::Tensor> outputs = {
    at::zeros_like(grad_output),
    momentum1_dev,
    dev_weights
};

EXEC_NPU_CMD(aclnnBackwardCodegenAdagradUnweightedExact, inputs, outputs);
```

这种设计可以保持接口的一致性，同时明确区分不同的优化器类型。

### 6.5 自定义Function实现

`SplitLookupRowwiseAdagrad`类需要完整实现前向和反向传播逻辑：

``cpp
class SplitLookupRowwiseAdagrad : public torch::autograd::Function<SplitLookupRowwiseAdagrad> {
public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const at::Tensor& placeholder_autograd_tensor,
        const at::Tensor& dev_weights,
        const c10::optional<at::Tensor>& uvm_weights,
        const c10::optional<at::Tensor>& lxu_cache_weights,
        const at::Tensor& weights_placements,
        const at::Tensor& weights_offsets,
        const at::Tensor& D_offsets,
        int64_t total_D,
        int64_t max_D,
        const at::Tensor& hash_size_cumsum,
        int64_t total_hash_size_bits,
        const at::Tensor& indices,
        const at::Tensor& offsets,
        int64_t pooling_mode,
        const c10::optional<at::Tensor>& indice_weights,
        const c10::optional<at::Tensor>& feature_requires_grad,
        const at::Tensor& lxu_cache_locations,
        bool gradient_clipping,
        double max_gradient,
        bool stochastic_rounding) {
        
        // 保存上下文信息用于反向传播
        ctx->saved_data["total_D"] = total_D;
        ctx->saved_data["max_D"] = max_D;
        ctx->saved_data["hash_size_cumsum"] = hash_size_cumsum;
        ctx->saved_data["total_hash_size_bits"] = total_hash_size_bits;
        ctx->saved_data["indices"] = indices;
        ctx->saved_data["offsets"] = offsets;
        ctx->saved_data["pooling_mode"] = pooling_mode;
        ctx->saved_data["gradient_clipping"] = gradient_clipping;
        ctx->saved_data["max_gradient"] = max_gradient;
        ctx->saved_data["stochastic_rounding"] = stochastic_rounding;
        
        // 调用前向传播算子
        auto output = split_embedding_codegen_lookup_rowwise_adagrad_function(
            placeholder_autograd_tensor, dev_weights, uvm_weights, lxu_cache_weights,
            weights_placements, weights_offsets, D_offsets, total_D, max_D,
            hash_size_cumsum, total_hash_size_bits, indices, offsets, pooling_mode,
            indice_weights, feature_requires_grad, lxu_cache_locations,
            gradient_clipping, max_gradient, stochastic_rounding);
            
        return {output};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs) {
        
        // 获取保存的上下文信息
        const auto& saved_data = ctx->saved_data;
        auto total_D = saved_data["total_D"].toInt();
        auto max_D = saved_data["max_D"].toInt();
        auto hash_size_cumsum = saved_data["hash_size_cumsum"].toTensor();
        auto total_hash_size_bits = saved_data["total_hash_size_bits"].toInt();
        auto indices = saved_data["indices"].toTensor();
        auto offsets = saved_data["offsets"].toTensor();
        auto pooling_mode = saved_data["pooling_mode"].toInt();
        auto gradient_clipping = saved_data["gradient_clipping"].toBool();
        auto max_gradient = saved_data["max_gradient"].toDouble();
        auto stochastic_rounding = saved_data["stochastic_rounding"].toBool();
        
        // 获取输入张量
        auto grad_output = grad_outputs[0];
        auto placeholder_autograd_tensor = ctx->get_materialized_args()[0].toTensor();
        auto dev_weights = ctx->get_materialized_args()[1].toTensor();
        auto uvm_weights = ctx->get_materialized_args()[2].toOptional<at::Tensor>();
        auto lxu_cache_weights = ctx->get_materialized_args()[3].toOptional<at::Tensor>();
        auto weights_placements = ctx->get_materialized_args()[4].toTensor();
        auto weights_offsets = ctx->get_materialized_args()[5].toTensor();
        auto D_offsets = ctx->get_materialized_args()[6].toTensor();
        auto hash_size_cumsum = ctx->get_materialized_args()[9].toTensor();
        auto indices = ctx->get_materialized_args()[12].toTensor();
        auto offsets = ctx->get_materialized_args()[13].toTensor();
        auto lxu_cache_locations = ctx->get_materialized_args()[16].toTensor();
        
        // 调用反向传播算子
        auto result = split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_npu(
            grad_output, dev_weights, uvm_weights.value_or(at::Tensor()),
            lxu_cache_weights.value_or(at::Tensor()), weights_placements, weights_offsets,
            D_offsets, max_D, hash_size_cumsum, total_hash_size_bits, indices, offsets,
            pooling_mode, lxu_cache_locations, /*BT_block_size*/ 0,
            /*max_segment_length_per_warp*/ 0, stochastic_rounding,
            /*info_B_num_bits*/ 0, /*info_B_mask_int64*/ 0, /*use_uniq_cache_locations*/ false,
            /*use_homogeneous_placements*/ false, momentum1_dev, momentum1_uvm,
            momentum1_placements, momentum1_offsets, grad_accumulate,
            grad_accumulate_offsets, hash_indices, unique_ids, unique_offsets,
            unique_inverse, offset_per_key, table_grad_accumulate_offsets, eps,
            learning_rate, use_optimize);
            
        // 返回梯度
        torch::autograd::variable_list grads(27);
        grads[0] = Variable(); // placeholder_autograd_tensor梯度
        grads[1] = result; // dev_weights梯度
        
        return grads;
    }
};
```

## 7. Ascend C算子实现 (v220)

基于现有的`backward_codegen_adagrad_unweighted_exact`算子(v220版本)进行扩展，添加对Rowwise Adagrad的支持。

### 7.1 算子配置

在JSON配置文件中添加新的优化器类型:
``json
{
  "name": "optim_type",
  "type": "Attr",
  "param_type": "optional",
  "value": {
    "type": "int",
    "value": "1"
  },
  "description": "优化器类型，adagrad:1, adam:2, sgd:3, rowwise_adagrad:6"
}
```

### 7.2 Host端实现

在Host端代码中添加对Rowwise Adagrad的支持:

#### 7.2.1 添加Tiling Key
``cpp
// tilling key index
constexpr int NORMAL_ADAGRAD = 1;
constexpr int UNIQUE_ADAGRAD = 4;
constexpr int NORMAL_ADAM = 2;
constexpr int UNIQUE_ADAM = 5;
constexpr int NORMAL_SGD = 3;
constexpr int ROWWISE_ADAGRAD = 6;  // Rowwise Adagrad Tiling Key
```

#### 7.2.2 注册算子
``cpp
// 注册算子
REGISTER_CUSTOM_ASCENDC_OP(backward_codegen_adagrad_unweighted_exact, BackwardCodegenAdagradUnweightedExact)
    .FrameworkType(PROTO_TYPE_TENSORFLOW)              
    .OriginOpType("BackwardCodegenAdagradUnweightedExact")  
    .ParseParamsFn(AutoMappingByKv)                    
    .TilingFunc({{NORMAL_ADAGRAD, ShapeTilingFunc},
                 {UNIQUE_ADAGRAD, UniqueTilingFunc},
                 {NORMAL_ADAM, ShapeTilingFunc},
                 {UNIQUE_ADAM, UniqueTilingFunc},
                 {NORMAL_SGD, ShapeTilingFunc},
                 {ROWWISE_ADAGRAD, ShapeTilingFunc}})  // 添加Rowwise Adagrad的Tiling Func
    .ImplyType(::ge::ImplyType::IMPLY_ASYNC)           
    .ComputeCost(100000)                               
    .InferShapeAndType(NoInferShapeAndType)            
    .Format({DATA_TYPE_FP32});
```

### 7.3 Kernel端实现

#### 7.3.1 新增头文件
需要创建专门的Rowwise Adagrad Kernel头文件：
- `backward_codegen_rowwise_adagrad_unweighted_exact_kernel.h`

#### 7.3.2 核心算法实现
在Kernel中需要实现按行进行梯度累积的算法逻辑：

``cpp
template <typename T>
__aicore__ inline void RowwiseAdagradCompute(__local_mem__ T* dstGrad, __local_mem__ T* dstMoment,
                                            __local_mem__ T* srcGrad, __local_mem__ T* srcMoment,
                                            uint32_t calCount, uint16_t repeatCount, uint32_t oneRepeat,
                                            float eps, float learning_rate)
{
    // 计算整行的梯度平方和
    AscendC::MicroAPI::RegTensor<T> rowSumSquares;
    AscendC::MicroAPI::Duplicate(rowSumSquares, (T)0.0, mask);
    
    // 计算行的平方和
    for (uint16_t i = 0; i < repeatCount; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);
        AscendC::MicroAPI::DataCopy(srcVregG, srcGrad + i * oneRepeat);
        AscendC::MicroAPI::Mul(dstVregG, srcVregG, srcVregG, mask);
        AscendC::MicroAPI::Add(rowSumSquares, rowSumSquares, dstVregG, mask);
    }

    // 计算行均方值
    AscendC::MicroAPI::Muls(rowSumSquares, rowSumSquares, (T)(1.0 / calCount), mask);
    
    // 计算基于行的自适应学习率
    AscendC::MicroAPI::Sqrt(dstVregG, rowSumSquares, mask);
    AscendC::MicroAPI::Adds(dstVregG, dstVregG, eps, mask);
    AscendC::MicroAPI::Duplicate(dstVregM, learning_rate, mask);
    AscendC::MicroAPI::Div(dstVregG, dstVregM, dstVregG, mask);
    
    // 将相同的自适应学习率应用于行的所有元素
    for (uint16_t i = 0; i < repeatCount; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);
        AscendC::MicroAPI::DataCopy(srcVregG, srcGrad + i * oneRepeat);
        AscendC::MicroAPI::Mul(dstVregM, srcVregG, srcVregG, mask);
        
        AscendC::MicroAPI::Mul(dstVregG, dstVregG, srcVregG, mask);
        AscendC::MicroAPI::Muls(dstVregG, dstVregG, -1, mask);
        
        AscendC::MicroAPI::DataCopy(dstGrad + i * oneRepeat, dstVregG, mask);
        AscendC::MicroAPI::DataCopy(dstMoment + i * oneRepeat, dstVregM, mask);
    }
}
```

#### 7.3.3 主Kernel文件修改
在主Kernel文件中添加对Rowwise Adagrad的分支处理：
``cpp
extern "C" __global__ __aicore__ void backward_codegen_adagrad_unweighted_exact(/* 参数 */)
{
    GET_TILING_DATA(tiling_data, tiling);
    // ... 其他初始化代码 ...
    
    if (TILING_KEY_IS(1)) {  // NORMAL_ADAGRAD
        // ... 普通Adagrad处理 ...
    } else if (TILING_KEY_IS(6)) {  // ROWWISE_ADAGRAD
        BackwardCodegenRowwiseAdagradUnweightedExact::BackwardCodegenRowwiseAdagradUnweightedExactKernel kernel;
        if (tiling_data.useOptimize) {
            kernel.Compute(args);
            kernel.UpdateEmbedRowwiseAda();  // Rowwise Adagrad更新函数
        } else {
            kernel.Compute(args);
        }
    }
    // ... 其他分支保持不变 ...
}
```

## 8. 测试验证

### 8.1 单元测试
1. 验证Rowwise Adagrad算法正确性
2. 验证与标准Adagrad在特定条件下的等价性
3. 验证边界条件处理

### 8.2 性能测试
1. 与标准Adagrad性能对比
2. 内存占用测试
3. 大规模稀疏表处理能力测试

## 9. 部署说明

### 9.1 编译部署
使用现有的编译脚本进行编译部署:
``bash
cd /home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220
bash run.sh
```

### 9.2 注意事项
1. 保持与原有Adagrad优化器代码的隔离性
2. 确保新增代码不影响原有功能
3. 严格按照v220版本的接口规范实现

        +int64_t inputOffset
        +int64_t indWeightOffset
    }
    
    class UpdateArgs {
        +int64_t inputOffset
        +int64_t embedDim
        +int64_t thisOutOffset
    }
    
    BackwardCodegenUnweightedExactKernel --> Args
    BackwardCodegenUnweightedExactKernel --> ComputeArgs
    BackwardCodegenUnweightedExactKernel --> UpdateArgs
```

### 6.3 代码共享情况

#### 6.3.1 共享的基础功能

所有优化器都共享以下基础功能，这些功能实现在 [backward_codegen_unweighted_exact_kernel.h](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h) 中：

1. **内存管理**：包括全局内存和局部内存的操作
2. **数据搬运**：GM到LM的数据拷贝，以及LM到GM的数据拷贝
3. **梯度计算**：通用的梯度计算逻辑
4. **流水线操作**：使用TPipe和TQue进行流水线处理
5. **原子操作**：原子加、原子最大值等操作
6. **Tiling处理**：数据分块处理逻辑

#### 6.3.2 共享的数据结构

所有优化器共享以下数据结构：
- [Args](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h#L39-L63) 结构体：包含所有输入输出参数
- [ComputeArgs](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h#L65-L70) 结构体：计算参数
- [UpdateArgs](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h#L72-L76) 结构体：更新参数

#### 6.3.3 共享的成员变量

所有优化器都继承自 [BackwardCodegenUnweightedExactKernel](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h#L110-L502)，因此共享了大量成员变量：
- 全局地址指针（如 gradOutput, devWeights 等）
- 形状信息（如 gradOutputDim0, gradOutputDim1 等）
- Tiling参数（如 offsetsSplitLen, offsetsSplitIndex 等）
- UB参数（如 ubCanUsed, blockLen 等）
- 功能参数（如 poolMode, maxD, eps, learning_rate 等）

### 6.4 各优化器实现特点

#### 6.4.1 Adagrad ([backward_codegen_adagrad_unweighted_exact_kernel.h](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h))

Adagrad 实现了经典的Adagrad算法：
1. 计算梯度的平方：`g^2`
2. 累积历史梯度：`v = v + g^2`
3. 计算自适应学习率：`η / (√v + ε)`
4. 更新参数：`w = w - (η / (√v + ε)) * g`

#### 6.4.2 Adam ([backward_codegen_adam_unweighted_exact_kernel.h](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_adam_unweighted_exact_kernel.h))

Adam 实现了Adam优化算法：
1. 计算一阶矩估计：`m = β1 * m + (1 - β1) * g`
2. 计算二阶矩估计：`v = β2 * v + (1 - β2) * g^2`
3. 修正偏差：`m_corrected = m / (1 - β1^t)`, `v_corrected = v / (1 - β2^t)`
4. 更新参数：`w = w - η * m_corrected / (√v_corrected + ε)`

#### 6.4.3 SGD ([backward_codegen_sgd_unweighted_exact_kernel.h](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_sgd_unweighted_exact_kernel.h))

SGD 实现了随机梯度下降算法：
1. 直接使用梯度更新参数：`w = w - η * g`

### 6.5 优化器选择机制

在主入口文件 [backward_codegen_adagrad_unweighted_exact.cpp](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_adagrad_unweighted_exact.cpp) 中，通过Tiling Key来选择不同的优化器：

```
if (TILING_KEY_IS(1)) {  // NORMAL_ADAGRAD
    // 使用Adagrad
} else if (TILING_KEY_IS(2)) {  // NORMAL_ADAM
    // 使用Adam
} else if (TILING_KEY_IS(3)) {  // NORMAL_SGD
    // 使用SGD
}
```

### 6.6 Host端实现

Host端 ([backward_codegen_adagrad_unweighted_exact.cpp](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_host/backward_codegen_adagrad_unweighted_exact.cpp)) 负责：
1. 参数解析和验证
2. Tiling计算
3. 根据优化器类型设置相应的Tiling Key
4. 注册算子

Host端也共享了很多常量定义和辅助函数，根据不同优化器类型设置不同的Tiling Key。

### 6.7 设计优势

这种设计的优势包括：
1. **高度复用**：基础功能和数据结构被所有优化器共享
2. **易于扩展**：添加新优化器只需实现特定的更新逻辑
3. **清晰分离**：通用逻辑与特定算法逻辑分离
4. **性能优化**：充分利用AscendC的流水线和并行处理能力

### 6.8 PTA调用参数差异

目前不同优化器在PTA层的调用参数存在一定的差异：

#### 6.8.1 Adagrad参数
Adagrad在PTA层的调用参数主要包括：
- `grad_output`: 梯度输出
- `dev_weights`, `uvm_weights`, `lxu_cache_weights`: 不同存储介质的权重
- `weights_placements`, `weights_offsets`, `D_offsets`: 权重布局参数
- `hash_size_cumsum`: 哈希大小累积和
- `indices`, `offsets`: 索引和偏移量
- `lxu_cache_locations`: LxU缓存位置
- `momentum1_dev`, `momentum1_uvm`, `momentum1_placements`, `momentum1_offsets`: 一阶动量相关参数
- `eps`: 平滑项epsilon
- `learning_rate`: 学习率
- `use_optimize`: 是否启用优化

#### 6.8.2 Adam参数
Adam相比Adagrad额外增加了以下参数：
- `momentum2_dev`, `momentum2_uvm`, `momentum2_placements`, `momentum2_offsets`: 二阶动量相关参数
- `beta1`, `beta2`: Adam算法的衰减率参数
- `iter`: 迭代次数

#### 6.8.3 Rowwise Adagrad参数
Rowwise Adagrad与普通Adagrad在参数上基本一致，但在算法实现上有本质区别：
- 使用相同的参数列表
- 在Host端通过设置不同的`optim_type`(优化器类型)来区分
- 在Kernel端通过不同的Tiling Key来选择Rowwise Adagrad的实现路径

## 7. 代码复用分析

### 7.1 可复用的Adagrad相关代码

在实现Rowwise Adagrad时，可以从现有的Adagrad实现中复用大量代码：

1. **Host端代码**：
   - 大部分参数解析和验证逻辑可以复用
   - Tiling计算逻辑可以复用
   - 算子注册逻辑可以复用
   - 需要添加新的优化器类型判断和Tiling Key设置

2. **Kernel端代码**：
   - 基础类[BackwardCodegenUnweightedExactKernel](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_unweighted_exact_kernel.h#L110-L502)完全可复用
   - 通用的梯度计算、数据搬运、内存管理等功能可复用
   - 需要实现Rowwise Adagrad特有的更新逻辑

3. **PTA层代码**：
   - 参数传递和验证逻辑可复用
   - `EXEC_NPU_CMD`调用方式可复用
   - 需要添加新的优化器类型标识

### 7.2 是否可以直接加分支

可以在现有代码基础上通过添加分支的方式来实现Rowwise Adagrad：

1. **Host端**：
   - 在[backward_codegen_adagrad_unweighted_exact.cpp](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_host/backward_codegen_adagrad_unweighted_exact.cpp)中添加新的优化器类型常量
   - 在Tiling Key设置函数中添加对Rowwise Adagrad的支持

2. **Kernel端**：
   - 在主入口函数中添加新的Tiling Key分支判断
   - 创建新的Rowwise Adagrad Kernel类，继承自基础类
   - 实现Rowwise Adagrad特有的更新逻辑

3. **PTA端**：
   - 在调用`EXEC_NPU_CMD`时传递新的优化器类型标识
   - 其他逻辑保持不变

这种方式的优点是可以最大化复用现有代码，只需要实现Rowwise Adagrad特有的核心算法逻辑。

## 8. 验证方法分析

### 8.1 现有测试框架分析

根据[/home/RecSDK/cust_op/test/split_embedding_codegen_lookup_adagrad_function_test/torch/test_split_embedding_codegen_lookup_function.py](file:///home/RecSDK/cust_op/test/split_embedding_codegen_lookup_adagrad_function_test/torch/test_split_embedding_codegen_lookup_function.py)中的测试用例，我们可以看到现有的测试框架已经具备验证Rowwise Adagrad前向传播的能力。

该测试框架的工作原理如下：
1. 创建CPU版本的测试模型，使用PyTorch内置的优化器（包括RowWiseAdagrad）
2. 创建NPU版本的测试模型，使用FBGEMM的SplitTableBatchedEmbeddingBagsCodegen
3. 使用相同的输入数据分别运行两个模型
4. 比较前向传播输出和反向传播后权重的差异

### 8.2 Rowwise Adagrad反向传播验证难点

从测试代码中可以看到，第161行和第211行有如下代码：
```
if params.optim == RowWiseAdagrad:
    continue
```

这表明当前测试框架在处理RowWiseAdagrad时跳过了反向传播的验证过程。结合第315行的注释：
```
if params.optim == RowWiseAdagrad:
    return
```

这说明CPU版本的PyTorch nn.Embedding/EmbeddingBag不支持RowWiseAdagrad优化器，导致无法进行直接的数值比较验证。

### 8.3 TorchRec RowWiseAdagrad验证方法分析

通过对[/mnt/c/zengxiong/RecSDK/training/torch_rec_v1/torchrec_npu/torchrec1.2/torchrec/optim/rowwise_adagrad.py](file:///home/RecSDK/mnt/c/zengxiong/RecSDK/training/torch_rec_v1/torchrec_npu/torchrec1.2/torchrec/optim/rowwise_adagrad.py)和[/mnt/c/zengxiong/RecSDK/training/torch_rec_v1/torchrec_npu/torchrec1.2/torchrec/optim/tests/test_rowwise_adagrad.py](file:///home/RecSDK/mnt/c/zengxiong/RecSDK/training/torch_rec_v1/torchrec_npu/torchrec1.2/torchrec/optim/tests/test_rowwise_adagrad.py)的分析，发现TorchRec提供了RowWiseAdagrad的实现和验证方法。

#### 8.3.1 TorchRec RowWiseAdagrad实现特点

1. **算法实现**：
   - RowWiseAdagrad继承自PyTorch的Optimizer基类
   - 为每个嵌入行维护一个累积梯度平方值，而非每个参数
   - 通过`grad.pow(2).mean(axis=1).view(-1, 1)`计算每行的平均梯度平方

2. **内存优化**：
   - 由于只存储每行的状态，而非每个参数的状态，内存使用量减少因子为embedding_dim

3. **限制**：
   - 不支持稀疏梯度

#### 8.3.2 TorchRec验证方法

TorchRec通过两种方式验证RowWiseAdagrad的正确性：

1. **基本功能测试**（test_optim）：
   - 创建一个EmbeddingBag实例
   - 使用RowWiseAdagrad优化器
   - 执行一次前向传播、反向传播和优化步骤
   - 验证整个流程可以正常运行

2. **等效性测试**（test_optim_equivalence）：
   - 初始化两个具有相同权重的EmbeddingBag（一个Rowwise，一个普通）
   - Rowwise版本使用RowWiseAdagrad优化器
   - 普通版本使用标准的Adagrad优化器
   - 当所有行初始化为相同值且均匀分布时，两种优化器应该产生相同的结果
   - 多次迭代后比较两个模型的权重是否一致

### 8.4 可行的验证方法

针对Rowwise Adagrad反向传播的验证，我们可以通过以下几种方式进行：

#### 8.4.1 修改测试框架以支持Rowwise Adagrad验证

1. 移除测试代码中对RowWiseAdagrad的特殊处理（即移除continue和return语句）
2. 在CPU版本模型中使用torchrec.optim.rowwise_adagrad.RowWiseAdagrad优化器
3. 确保两个模型使用完全相同的超参数（学习率等）
4. 比较更新后的权重值

#### 8.4.2 基于CUDA参考实现的间接验证

1. 获取CUDA参考实现的输出结果作为基准
2. 在相同输入条件下运行我们的NPU实现
3. 比较两者输出的一致性

#### 8.4.3 数学验证

1. 实现一个纯Python版本的Rowwise Adagrad算法
2. 使用该实现验证NPU版本的正确性
3. 重点关注算法核心部分的数值一致性

#### 8.4.4 单元测试验证

1. 构造简单的测试用例（小规模矩阵运算）
2. 手工计算期望结果
3. 验证NPU实现的输出是否与手工计算结果一致

### 8.5 推荐的验证策略

建议采用以下组合验证策略：

1. **主要验证方法**：修改现有的测试框架，使用torchrec的RowWiseAdagrad优化器替换nn.Embedding的验证方式
2. **辅助验证方法**：构造简单测试用例进行单元测试
3. **性能验证**：与CUDA参考实现进行性能对比测试

## 9. Ascend C算子实现

### 9.1 算子目录结构

根据已有Adagrad的实现方式，Rowwise Adagrad算子应复用现有的Adagrad算子目录结构，并在其基础上增加对Rowwise Adagrad的支持。具体路径为：
```
/home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/
└── v220/
    ├── op_host/
    │   ├── backward_codegen_adagrad_unweighted_exact.cpp
    │   └── backward_codegen_adagrad_unweighted_exact_tiling.h
    ├── op_kernel/
    │   ├── backward_codegen_adagrad_unweighted_exact.cpp
    │   ├── backward_codegen_adagrad_unweighted_exact_kernel.h
    │   ├── backward_codegen_adagrad_unweighted_exact_kernel_unique.h
    │   ├── backward_codegen_adam_unweighted_exact_kernel.h
    │   ├── backward_codegen_adam_unweighted_exact_kernel_unique.h
    │   ├── backward_codegen_sgd_unweighted_exact_kernel.h
    │   ├── backward_codegen_unweighted_exact_kernel.h
    │   └── backward_codegen_unweighted_exact_kernel_unique.h
    ├── backward_codegen_adagrad_unweighted_exact.json
    ├── README.md
    └── run.sh
```

### 9.2 算子配置文件

需要在JSON配置文件中添加Rowwise Adagrad特有的参数。由于Rowwise Adagrad与普通Adagrad的主要区别在于梯度累积方式，因此需要在原有Adagrad配置的基础上增加相关属性。

#### 9.2.1 输入参数
- `grad_output`: 反向传播的梯度输出
- `dev_weights`: 设备上的权重
- `uvm_weights`: UVM存储的权重
- `lxu_cache_weights`: LxU缓存权重
- `weights_placements`: 权重放置策略
- `weights_offsets`: 权重偏移量
- `D_offsets`: D维度偏移量
- `hash_size_cumsum`: 哈希大小累积和
- `indices`: 索引
- `offsets`: 偏移量
- `lxu_cache_locations`: LxU缓存位置
- `momentum1_dev`: 一阶动量（设备）
- `momentum1_uvm`: 一阶动量（UVM）
- `momentum1_placements`: 一阶动量放置策略
- `momentum1_offsets`: 一阶动量偏移量

#### 9.2.2 输出参数
- `out`: 输出梯度
- `momentum1_dev_out`: 更新后的一阶动量（设备）
- `weights_dev_out`: 更新后的权重（设备）

#### 9.2.3 属性参数
- `max_D`: 最大D维度
- `total_hash_size_bits`: 总哈希大小位数
- `pool_mode`: 池化模式
- `BT_block_size`: BT块大小
- `max_segment_length_per_warp`: 每个warp的最大段长度
- `stochastic_rounding`: 随机舍入
- `info_B_num_bits`: B信息位数
- `info_B_mask_int64`: B信息掩码
- `use_uniq_cache_locations`: 使用唯一缓存位置
- `use_homogeneous_placements`: 使用同质化放置
- `optim_type`: 优化器类型（新增ROWWISE_ADAGRAD类型）
- `eps`: 平滑项epsilon
- `learning_rate`: 学习率

### 9.3 Host端实现

Host端负责算子的注册、Tiling策略配置等工作。需要在Host端添加Rowwise Adagrad相关的枚举值和Tiling Key。

#### 9.3.1 枚举值定义

在Host端代码中添加以下枚举值：

```cpp
// tilling key index
constexpr int ROWWISE_ADAGRAD = 6;  // Rowwise Adagrad Tiling Key

// optimize type
constexpr int ROWWISE_ADAGRAD_OPT = 6;  // Rowwise Adagrad优化器类型标识
```

#### 9.3.2 NormalTilingKey函数修改

修改[NormalTilingKey](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/c310/op_host/backward_codegen_adagrad_unweighted_exact.cpp#L126-L137)函数，增加对Rowwise Adagrad的支持：

```cpp
static ge::graphStatus NormalTilingKey(gert::TilingContext* context, const int &optimType)
{
    if (optimType == ADAM) {
        context->SetTilingKey(NORMAL_ADAM);
    } else if (optimType == ADAGRAD || optimType == ROWWISE_ADAGRAD_OPT) {
        context->SetTilingKey(NORMAL_ADAGRAD);
    } else if (optimType == SGD) {
        context->SetTilingKey(NORMAL_SGD);
    } else if (optimType == ROWWISE_ADAGRAD_OPT) {
        context->SetTilingKey(ROWWISE_ADAGRAD);
    }
    return ge::GRAPH_SUCCESS;
}
```

#### 9.3.2 优化器类型处理
在Host端需要能够识别Rowwise Adagrad优化器类型，并为其分配正确的Tiling Key：
``cpp
static ge::graphStatus UniqueTilingKey(gert::TilingContext* context, const int &optimType)
{
    if (optimType == ADAM) {
        context->SetTilingKey(UNIQUE_ADAM);
    } else if (optimType == ADAGRAD || optimType == ROWWISE_ADAGRAD_OPT) {
        context->SetTilingKey(UNIQUE_ADAGRAD);
    } else {
        OPS_LOG_E("Tiling Debug", "Unsupported optimtype!");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NormalTilingKey(gert::TilingContext* context, const int &optimType)
{
    if (optimType == ADAM) {
        context->SetTilingKey(NORMAL_ADAM);
    } else if (optimType == ADAGRAD) {
        context->SetTilingKey(NORMAL_ADAGRAD);
    } else if (optimType == SGD) {
        context->SetTilingKey(NORMAL_SGD);
    } else if (optimType == ROWWISE_ADAGRAD_OPT) {
        context->SetTilingKey(ROWWISE_ADAGRAD);
    }
    return ge::GRAPH_SUCCESS;
}
```

### 9.4 Kernel端实现

Kernel端需要实现Rowwise Adagrad的核心算法逻辑：

#### 9.4.1 新增头文件
需要创建专门的Rowwise Adagrad Kernel头文件：
- `backward_codegen_rowwise_adagrad_unweighted_exact_kernel.h`
- `backward_codegen_rowwise_adagrad_unweighted_exact_kernel_unique.h`

#### 9.4.2 核心算法实现
在Kernel中需要实现按行进行梯度累积的算法逻辑：

``cpp
template <typename T>
__aicore__ inline void RowwiseAdagradCompute(__local_mem__ T* dstGrad, __local_mem__ T* dstMoment,
                                            __local_mem__ T* srcGrad, __local_mem__ T* srcMoment,
                                            uint32_t calCount, uint16_t repeatCount, uint32_t oneRepeat,
                                            float eps, float learning_rate)
{
    // 计算整行的梯度平方和
    AscendC::MicroAPI::RegTensor<T> rowSumSquares;
    AscendC::MicroAPI::Duplicate(rowSumSquares, (T)0.0, mask);
    
    // 计算行的平方和
    for (uint16_t i = 0; i < repeatCount; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);
        AscendC::MicroAPI::DataCopy(srcVregG, srcGrad + i * oneRepeat);
        AscendC::MicroAPI::Mul(dstVregG, srcVregG, srcVregG, mask);
        AscendC::MicroAPI::Add(rowSumSquares, rowSumSquares, dstVregG, mask);
    }

    // 计算行均方值
    AscendC::MicroAPI::Muls(rowSumSquares, rowSumSquares, (T)(1.0 / calCount), mask);
    
    // 计算基于行的自适应学习率
    AscendC::MicroAPI::Sqrt(dstVregG, rowSumSquares, mask);
    AscendC::MicroAPI::Adds(dstVregG, dstVregG, eps, mask);
    AscendC::MicroAPI::Duplicate(dstVregM, learning_rate, mask);
    AscendC::MicroAPI::Div(dstVregG, dstVregM, dstVregG, mask);
    
    // 将相同的自适应学习率应用于行的所有元素
    for (uint16_t i = 0; i < repeatCount; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);
        AscendC::MicroAPI::DataCopy(srcVregG, srcGrad + i * oneRepeat);
        AscendC::MicroAPI::Mul(dstVregM, srcVregG, srcVregG, mask);
        
        AscendC::MicroAPI::Mul(dstVregG, dstVregG, srcVregG, mask);
        AscendC::MicroAPI::Muls(dstVregG, dstVregG, -1, mask);
        
        AscendC::MicroAPI::DataCopy(dstGrad + i * oneRepeat, dstVregG, mask);
        AscendC::MicroAPI::DataCopy(dstMoment + i * oneRepeat, dstVregM, mask);
    }
}
```

#### 9.4.3 主Kernel文件修改
在主Kernel文件中添加对Rowwise Adagrad的分支处理：
``cpp
extern "C" __global__ __aicore__ void backward_codegen_adagrad_unweighted_exact(/* 参数 */)
{
    GET_TILING_DATA(tiling_data, tiling);
    // ... 其他初始化代码 ...
    
    if (TILING_KEY_IS(1)) {  // NORMAL_ADAGRAD
        // ... 普通Adagrad处理 ...
    } else if (TILING_KEY_IS(6)) {  // ROWWISE_ADAGRAD
        BackwardCodegenRowwiseAdagradUnweightedExact::BackwardCodegenRowwiseAdagradUnweightedExactKernel kernel;
        if (tiling_data.useOptimize) {
            kernel.Compute(args);
            kernel.UpdateEmbedRowwiseAda();  // Rowwise Adagrad更新函数
        } else {
            kernel.Compute(args);
        }
    }
    // ... 其他分支 ...
}
```

## 10. PTA实现

### 10.1 反向传播函数接口

在`backward_codegen_rowwise_adagrad_unweighted_exact.cpp`中添加反向传播函数:

``cpp
at::Tensor split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_npu(
    const Tensor& grad_output,
    const Tensor& dev_weights,
    const Tensor& uvm_weights,
    const Tensor& lxu_cache_weights,
    const Tensor& weights_placements,
    const Tensor& weights_offsets,
    const Tensor& D_offsets,
    const c10::SymInt max_D,
    const Tensor& hash_size_cumsum,
    const int64_t total_hash_size_bits,
    const Tensor& indices,
    const Tensor& offsets,
    const int64_t pooling_mode,
    const Tensor& lxu_cache_locations,
    const int64_t BT_block_size,
    const int64_t max_segment_length_per_warp,
    const bool stochastic_rounding,
    const int64_t info_B_num_bits,
    const int64_t info_B_mask_int64,
    const bool use_uniq_cache_locations,
    const bool use_homogeneous_placements,
    Tensor momentum1_dev,
    Tensor momentum1_uvm,
    Tensor momentum1_placements,
    Tensor momentum1_offsets,
    const tensor_list& grad_accumulate,
    const Tensor& grad_accumulate_offsets,
    const Tensor& hash_indices,
    const at::Tensor& unique_ids,
    const at::Tensor& unique_offsets,
    const at::Tensor& unique_inverse,
    const at::Tensor& offset_per_key,
    const at::Tensor& table_grad_accumulate_offsets,
    double eps,
    double learning_rate,
    bool use_optimize)
```

### 10.2 参数说明
- `grad_output`: 梯度输出
- `dev_weights`, `uvm_weights`, `lxu_cache_weights`: 不同存储介质的权重
- `weights_placements`, `weights_offsets`, `D_offsets`: 权重布局参数
- `max_D`: 最大D维度
- `hash_size_cumsum`: 哈希大小累积和
- `total_hash_size_bits`: 总哈希大小位数
- `indices`, `offsets`: 索引和偏移量
- `pooling_mode`: 池化模式
- `lxu_cache_locations`: LxU缓存位置
- `BT_block_size`, `max_segment_length_per_warp`: 性能调优参数
- `stochastic_rounding`: 随机舍入开关
- `info_B_num_bits`, `info_B_mask_int64`: B相关信息
- `use_uniq_cache_locations`, `use_homogeneous_placements`: 缓存和放置选项
- `momentum1_*`: 一阶动量相关参数
- `grad_accumulate`, `grad_accumulate_offsets`: 梯度累积参数
- `hash_indices`, `unique_ids`, `unique_offsets`, `unique_inverse`: 哈希和去重参数
- `offset_per_key`: 每键偏移量
- `table_grad_accumulate_offsets`: 表梯度累积偏移量
- `eps`: 平滑项epsilon
- `learning_rate`: 学习率
- `use_optimize`: 是否启用优化

### 10.3 调用Ascend C算子
``cpp
int optim_type = static_cast<int>(OptimizerType::ROWWISE_ADAGRAD);

EXEC_NPU_CMD(aclnnBackwardCodegenAdagradUnweightedExact, 
             grad_output, dev_weights, uvm_weights, lxu_cache_weights,
             weights_placements, weights_offsets, D_offsets, hash_size_cumsum, indices, offsets,
             lxu_cache_locations, momentum1_dev, momentum1_uvm, momentum1_placements, momentum1_offsets,
             _unused, _unused, _unused, _unused,
             hash_indices, unique_ids, unique_offsets, unique_inverse, offset_per_key, t_max_D,
             total_hash_size_bits, pooling_mode, BT_block_size, max_segment_length_per_warp, stochastic_rounding,
             info_B_num_bits, info_B_mask_int64, use_uniq_cache_locations, use_homogeneous_placements, optim_type,
             eps, learning_rate, beta, beta, iter, use_optimize, output, momentum1_dev, _unused, dev_weights);
```

### 10.4 PyTorch自动微分类

扩展现有的`SplitLookupRowwiseAdagrad`类，添加`backward`方法实现反向传播逻辑。

## 11. 测试验证

### 11.1 功能测试
1. 验证Rowwise Adagrad算法的正确性
2. 验证与普通Adagrad的行为差异
3. 验证边界条件处理

### 11.2 性能测试
1. 对比CUDA实现和NPU实现的性能
2. 验证在不同数据规模下的性能表现
3. 内存使用情况分析

### 11.3 精度测试
1. 确保计算精度满足要求
2. 与参考实现进行数值比较
3. 验证数值稳定性

## 12. 性能测试验收标准

为了确保Rowwise Adagrad反向传播算子的性能达到预期，制定了以下性能测试验收标准：

### 12.1 测试配置

测试将使用7个表，按照1:1:1:1:2:2:2的比例划分大小，总表大小分别为：
- 10,000 (1W)
- 30,000 (3W)
- 50,000 (5W)
- 100,000 (10W)
- 200,000 (20W)
- 500,000 (50W)
- 1,000,000 (100W)

### 12.2 性能指标

性能测试将关注以下几个关键指标：
1. **平均性能**：在不同数据规模下的平均处理时间
2. **分布性能**：处理时间的分布情况，包括最小值、最大值、中位数等
3. **底线性能**：最差情况下的性能表现，确保不会出现严重的性能退化

### 12.3 验收标准

性能验收将基于以下标准进行评估：
1. 与A00 GPU上的CUDA实现相比，NPU实现在A2芯片上的性能至少达到其1.0倍
2. 在各种数据规模下保持稳定的性能表现
3. 内存使用效率高，不会出现内存瓶颈

### 12.4 测试方法

性能测试将通过以下方式进行：
1. 构造符合规格的测试数据集
2. 在A2 NPU和A00 GPU上分别运行测试
3. 记录每次运行的时间和资源消耗
4. 统计分析性能数据，生成性能报告
5. 对比NPU和GPU的性能表现，验证是否满足验收标准

## 13. 编译和部署

### 13.1 编译脚本
实现`run.sh`脚本用于算子编译:
```
#!/bin/bash
# 编译Ascend C算子
# 设置环境变量
# 调用cmake和make
```

### 13.2 构建系统集成
1. 更新相关的CMakeLists.txt文件
2. 确保与整个RecSDK构建系统集成
3. 验证依赖关系正确性

### 13.3 部署流程
1. 算子编译
2. 库文件安装
3. Python绑定更新
4. 集成测试验证

## 14. 注意事项

1. 保持与Adagrad实现的一致性
2. 充分利用现有的公共函数和工具
3. 遵循项目的编码规范和架构设计
4. 确保良好的错误处理和参数验证
5. 严格遵守Tiling机制和流水线编程范式
6. 注意内存对齐和数据搬移优化
<!--
 Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 Description: Rowwise Adagrad反向算子详细设计文档
-->
# Rowwise Adagrad反向算子详细设计文档

## 1. 方案概述

### 1.1 背景
在推荐系统训练场景中，稀疏Embedding是核心算子之一，其性能直接影响整体训练效率。Rowwise Adagrad是一种针对稀疏场景优化的Adagrad变体，通过在嵌入行级别共享动量值，减少内存占用并提升训练效率。

### 1.2 目标
基于现有的Adagrad实现，为[split_embedding_codegen_lookup_rowwise_adagrad_function](file:///home/RecSDK/cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/backward_codegen_rowwise_adagrad_unweighted_exact.cpp#L32-L97)添加反向实现，参考CUDA标杆代码及Ascend C结构，实现高性能NPU版本。

### 1.3 架构设计
采用分层架构，继承[BackwardCodegenUnweightedExactKernel](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/v220/op_kernel/backward_codegen_adagrad_unweighted_exact.cpp#L39-L274)基类，复用内存管理、数据搬运等基础设施，仅重写RowwiseAdagrad特有的计算逻辑。通过Tiling Key实现运行时分支选择。

## 2. 核心设计

### 2.1 参数规格

#### 2.1.1 前向传播函数
函数签名：
```cpp
Tensor split_embedding_codegen_lookup_rowwise_adagrad_function(
    const Tensor& placeholder_autograd_tensor,
    const Tensor& dev_weights,
    const Tensor& uvm_weights,
    const Tensor& lxu_cache_weights,
    const Tensor& weights_placements,
    const Tensor& weights_offsets,
    const Tensor& D_offsets,
    const c10::SymInt total_D,
    const c10::SymInt max_D,
    const Tensor& hash_size_cumsum,
    const int64_t total_hash_size_bits,
    const Tensor& indices,
    const Tensor& offsets,
    const int64_t pooling_mode,
    const std::optional<Tensor>& indice_weights,
    const std::optional<Tensor>& feature_requires_grad,
    const Tensor& lxu_cache_locations,
    const bool gradient_clipping,
    const double max_gradient,
    const bool stochastic_rounding,
    Tensor momentum1_dev, 
    Tensor momentum1_uvm, 
    Tensor momentum1_placements, 
    Tensor momentum1_offsets, 
    double eps,
    double learning_rate,
    double weight_decay,
    int64_t weight_decay_mode,
    double max_norm,
    const int64_t output_dtype,
    const std::optional<Tensor>& B_offsets,
    const std::optional<Tensor>& vbe_output_offsets_feature_rank,
    const std::optional<Tensor>& vbe_B_offsets_rank_per_feature,
    const c10::SymInt max_B,
    const c10::SymInt max_B_feature_rank,
    const c10::SymInt vbe_output_size,
    const bool is_experimental_tbe,
    const bool use_uniq_cache_locations_bwd,
    const bool use_homogeneous_placements,
    const std::optional<Tensor>& uvm_cache_stats,
    const std::optional<Tensor>& prev_iter_dev,
    const int64_t iter,
    const bool apply_global_weight_decay,
    const double gwd_lower_bound,
    const bool mixed_D,
    const std::optional<tensor_list>& grad_accumulate,
    const std::optional<at::Tensor>& grad_accumulate_offsets,
    const std::optional<Tensor>& hash_indices,
    const std::optional<at::Tensor>& unique_ids,
    const std::optional<at::Tensor>& unique_offsets,
    const std::optional<at::Tensor>& unique_inverse,
    const std::optional<at::Tensor>& table_grad_accumulate_offsets,
    const std::optional<Tensor>& rows_per_table)
```

函数签名（FBGEMM 1.2.0接口）：
```cpp
Tensor split_embedding_codegen_lookup_rowwise_adagrad_function_pt2(
    const Tensor& placeholder_autograd_tensor,
    const at::TensorList weights,
    const Tensor& D_offsets,
    const c10::SymInt total_D,
    const c10::SymInt max_D,
    const Tensor& hash_size_cumsum,
    const int64_t total_hash_size_bits,
    const Tensor& indices,
    const Tensor& offsets,
    const int64_t pooling_mode,
    const std::optional<Tensor>& indice_weights,
    const std::optional<Tensor>& feature_requires_grad,
    const int64_t output_dtype,
    const std::vector<std::optional<at::Tensor>>& aux_tensor,
    const std::vector<int64_t>& aux_int,
    const std::vector<double>& aux_float,
    c10::List<bool> aux_bool,
    at::TensorList momentum1,
    Tensor learning_rate_tensor,
    std::vector<int64_t> optim_int,
    std::vector<double> optim_float,
    const c10::SymInt max_B = -1,
    const c10::SymInt max_B_feature_rank = -1,
    const c10::SymInt vbe_output_size = -1)
```

#### 2.1.2 反向传播函数
函数签名：
```cpp
Tensor split_embedding_backward_codegen_rowwise_adagrad_unweighted_exact_cuda(
    Tensor grad_output,
    Tensor(a!) dev_weights,
    Tensor(b!) uvm_weights,
    Tensor lxu_cache_weights,
    Tensor weights_placements,
    Tensor weights_offsets,
    Tensor D_offsets,
    SymInt max_D,
    Tensor hash_size_cumsum,
    int total_hash_size_bits,
    Tensor indices,
    Tensor offsets,
    int pooling_mode,
    Tensor lxu_cache_locations,
    int BT_block_size,
    int max_segment_length_per_warp,
    bool stochastic_rounding,
    int info_B_num_bits,
    int info_B_mask_int64,
    bool use_uniq_cache_locations,
    bool use_homogeneous_placements,
    Tensor momentum1_dev, 
    Tensor momentum1_uvm, 
    Tensor momentum1_placements, 
    Tensor momentum1_offsets,
    Tensor[] grad_accumulate,
    Tensor grad_accumulate_offsets,
    Tensor hash_indices = None,
    Tensor unique_ids = None,
    Tensor unique_offsets = None,
    Tensor unique_inverse = None,
    Tensor offset_per_key = None,
    Tensor table_grad_accumulate_offsets = None,
    float eps = 0, 
    float learning_rate = 0,
    bool use_optimize = True) -> Tensor
```

### 2.2 共享机制
Rowwise优化器在同一嵌入行内共享动量值，通过行级梯度统计量计算聚合值并广播更新整行参数。

### 2.3 代码复用原则
设计文档仅展示核心差异代码，实际实现应优先通过继承复用通用功能，禁止复制粘贴。

## 3. 关键参数处理

### 3.1 offset_per_key计算
`offset_per_key`必须动态计算并传递非空张量，计算逻辑为：
```cpp
int64_t batchs = (offsets.numel() - 1) / weights_offsets.numel();
at::Tensor table_offsets = torch::arange(D_offsets.size(0), offsets.device()) * batchs;
at::Tensor offset_per_key = offsets.index_select(0, table_offsets.to(at::kLong));
```

计算逻辑已封装为公共内联函数，统一放置在[split_embedding_codegen_common_utils.h](file:///home/RecSDK/cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/split_embedding_codegen_common_utils.h)中，所有实现文件调用该函数，禁止重复实现。

## 4. PyTorch自定义Function开发规范

### 4.1 采用CRTP模式
```cpp
class CustomFunction : public torch::autograd::Function<CustomFunction>
```

### 4.2 实现静态forward和backward方法
通过apply触发前向计算

### 4.3 禁止使用brace-enclosed initializer list
在[save_for_backward](file:///home/RecSDK/cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/backward_codegen_adagrad_unweighted_exact.cpp#L74-L83)中应显式构造[torch::autograd::variable_list](file:///usr/local/python3.11.0/lib/python3.11/site-packages/torch/include/torch/csrc/autograd/variable.h#L25-L25)

### 4.4 处理可能为None的参数
使用[tensor_list{}](file:///usr/local/python3.11.0/lib/python3.11/site-packages/torch/include/ATen/core/List.h#L40-L41)或[at::empty({0}, options)](file:///usr/local/python3.11.0/lib/python3.11/site-packages/torch/include/ATen/Functions.h#L5178-L5183)创建已定义空张量，保持设备和dtype一致，禁止使用未定义张量或虚假有效数据绕过校验

## 5. 构建与依赖管理规范

### 5.1 编译顺序
Ascend C算子必须先于PyTorch插件编译，确保符号链接正确

### 5.2 依赖路径
依赖第三方库需正确设置ASCEND_TOOLKIT_PATH和链接路径

### 5.3 Python版本
构建时指定PYTHON_EXECUTABLE指向Python 3.11，建议设置环境变量：
```bash
export PYTHON_EXECUTABLE=/usr/local/python3.11.0/bin/python3.11
```

### 5.4 C++17特性
[C++17](file:///usr/local/python3.11.0/lib/python3.11/site-packages/torch/include/ATen/core/ivalue.h#L25-L25)特性（如std::optional）需显式包含头文件（#include <optional>），禁止修改源码修复编译问题

## 6. HOST端实现要点

### 6.1 枚举值定义
在Host端代码中，[ROWWISE_ADAGRAD](file:///home/RecSDK/cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/split_embedding_codegen_forward_unweighted.h#L21-L21)优化器类型枚举值定义为6：
```cpp
enum class OptimizerType {
    ADAGRAD = 1,
    ADAM = 2,
    SGD = 3,
    ROWWISE_ADAGRAD = 6
};
```

### 6.2 Tiling Key常量
定义对应的Tiling Key常量：
```cpp
static const int32_t ROWWISE_ADAGRAD_OPTIM_NUM = 6;
```

### 6.3 NormalTilingKey函数
更新[NormalTilingKey](file:///home/RecSDK/cust_op/ascendc_op/ai_core_op/backward_codegen_adagrad_unweighted_exact/c310/op_host/backward_codegen_adagrad_unweighted_exact.cpp#L140-L162)等分支选择函数以支持新类型：
```cpp
int32_t NormalTilingKey(const std::string &socVersion, aclrtStream stream) {
    uint32_t blockDim = 1;
    int32_t optimType = static_cast<int32_t>(OptimizerType::ROWWISE_ADAGRAD);

7. 确保与PyTorch自动微分系统的无缝集成