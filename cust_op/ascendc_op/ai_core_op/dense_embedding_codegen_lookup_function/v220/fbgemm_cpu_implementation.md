 # FBGEMM中dense_embedding_codegen_lookup_function的CPU实现

## 概述

`dense_embedding_codegen_lookup_function` 是FBGEMM库中用于嵌入查找操作的函数，主要用于推荐系统中的稀疏特征处理。该函数在NPU上的实现是基于CPU版本的功能进行优化的。

## CPU实现分析

虽然在我们的代码库中没有直接的CPU实现代码，但从相关文档和调用接口可以推断出其核心逻辑。

### 核心功能

该函数的主要功能是从嵌入表中查找指定索引对应的嵌入向量。其核心操作可以概括为：

1. 根据索引从权重表中提取嵌入向量
2. 支持批处理操作
3. 支持多表查询

### 伪代码实现

根据文档中的描述，该函数的核心逻辑可以用以下伪代码表示：

```python
def dense_embedding_codegen_lookup_function(dev_weights, weights_offsets, indices, offsets, max_D):
    """
    CPU版本的dense_embedding_codegen_lookup_function实现
    
    参数:
    - dev_weights: 嵌入权重表
    - weights_offsets: 每个嵌入表在dev_weights中的偏移量
    - indices: 需要查找的索引列表
    - offsets: 每个批次/表在indices中的起始位置
    - max_D: 所有嵌入表中的最大维度
    
    返回:
    - result: 查询结果
    """
    result = []
    offset = 0
    batch_size = (len(offsets) - 1) // len(weights_offsets)
    
    # 遍历每个嵌入表
    for i in range(len(weights_offsets)):
        # 确定当前表在indices中的范围
        indices_start = offsets[i * batch_size]
        indices_end = offsets[(i + 1) * batch_size]
        weight_offset = weights_offsets[i]
        
        # 遍历当前表需要查询的索引
        for j in range(indices_start, indices_end):
            index = indices[j]
            # 从dev_weights中提取max_D维的嵌入向量
            for k in range(max_D):
                result.append(dev_weights[(index + weight_offset) * max_D + k])
    
    return result
```

## 实际示例

为了更好地理解该函数的工作原理，我们通过一个具体示例来说明。

### 示例场景

假设我们有一个推荐系统，需要处理两个特征表（例如用户ID表和物品ID表）：

1. **用户ID表**：
   - 包含1000个用户，每个用户的嵌入向量维度为4
   - 用户ID范围：0-999

2. **物品ID表**：
   - 包含500个物品，每个物品的嵌入向量维度为4
   - 物品ID范围：0-499

由于两个表的维度相同，我们可以将它们存储在一个连续的权重表中。

### 数据结构设置

```python
# 嵌入权重表 (dev_weights)
# 假设我们将用户表(1000个用户，每个4维)和物品表(500个物品，每个4维)连接在一起
# 用户表存储在前1000*4=4000个位置，物品表存储在后500*4=2000个位置
dev_weights = [
    # 用户表部分 (索引 0-999)
    0.1, 0.2, 0.3, 0.4,     # 用户0的嵌入向量
    0.5, 0.6, 0.7, 0.8,     # 用户1的嵌入向量
    # ... 更多用户嵌入向量 ...
    0.9, 0.8, 0.7, 0.6,     # 用户999的嵌入向量
    
    # 物品表部分 (索引 0-499，但实际在整体中的索引是1000-1499)
    0.2, 0.4, 0.6, 0.8,     # 物品0的嵌入向量
    0.1, 0.3, 0.5, 0.7,     # 物品1的嵌入向量
    # ... 更多物品嵌入向量 ...
    0.5, 0.4, 0.3, 0.2      # 物品499的嵌入向量
]

# 权重偏移量 (weights_offsets)
# 用户表从索引0开始，物品表从索引1000开始（因为用户表占用了1000*4个位置）
weights_offsets = [0, 1000]

# 查询索引 (indices)
# 假设我们要查询用户[1, 5]和物品[10, 20]
indices = [1, 5, 10, 20]

# 偏移量 (offsets)
# 对于2个表，每个表查询2个索引，batch_size=2
# 格式为: [表0起始索引, 表1起始索引, 结束索引]
offsets = [0, 2, 4]

# 最大维度 (max_D)
max_D = 4
```

### 计算过程

根据我们的伪代码，计算过程如下：

1. **计算batch_size**：
   ```python
   batch_size = (len(offsets) - 1) // len(weights_offsets)
   batch_size = (3 - 1) // 2 = 1
   ```

2. **遍历嵌入表**：
   - 对于表0（用户表）：
     - indices_start = offsets[0 * 1] = offsets[0] = 0
     - indices_end = offsets[(0 + 1) * 1] = offsets[1] = 2
     - weight_offset = weights_offsets[0] = 0
     
     - 遍历索引[0, 2)即索引0和1：
       - 对于索引1（用户1）：
         - 从dev_weights[(1 + 0) * 4 + k]提取k=0,1,2,3的值
         - 即dev_weights[4]到dev_weights[7]：[0.5, 0.6, 0.7, 0.8]
         
       - 对于索引5（用户5）：
         - 从dev_weights[(5 + 0) * 4 + k]提取k=0,1,2,3的值
         - 即dev_weights[20]到dev_weights[23]：[对应用户5的嵌入向量]

   - 对于表1（物品表）：
     - indices_start = offsets[1 * 1] = offsets[1] = 2
     - indices_end = offsets[(1 + 1) * 1] = offsets[2] = 4
     - weight_offset = weights_offsets[1] = 1000
     
     - 遍历索引[2, 4)即索引2和3：
       - 对于索引10（物品10）：
         - 从dev_weights[(10 + 1000) * 4 + k]提取k=0,1,2,3的值
         - 即dev_weights[4040]到dev_weights[4043]：[对应物品10的嵌入向量]
         
       - 对于索引20（物品20）：
         - 从dev_weights[(20 + 1000) * 4 + k]提取k=0,1,2,3的值
         - 即dev_weights[4080]到dev_weights[4083]：[对应物品20的嵌入向量]

### 结果输出

最终输出将是一个包含所有查询结果的数组：
```python
result = [
    # 用户1的嵌入向量
    0.5, 0.6, 0.7, 0.8,
    # 用户5的嵌入向量
    ..., ..., ..., ...,
    # 物品10的嵌入向量
    ..., ..., ..., ...,
    # 物品20的嵌入向量
    ..., ..., ..., ...
]
```

## 与NPU实现的关系

NPU实现遵循相同的逻辑，但进行了以下优化：

1. **并行化处理**: 利用多个AI Core并行处理不同的indices段
2. **内存优化**: 使用分块策略处理大型权重表
3. **流水线优化**: 通过CopyIn-Compute-CopyOut流水线提高效率
4. **数据对齐**: 使用专门的数据拷贝函数优化内存访问

## 参数详解

### 输入参数

1. **dev_weights (float32类型)**
   - 存储嵌入表权重的张量
   - 维度: [num_embeddings, embedding_dim]
   - 数据排布: 连续内存存储，按行优先排列

2. **weights_offsets (int32/int64类型)**
   - 每个嵌入表在dev_weights中的起始偏移量
   - 维度: [num_tables]
   - 数据排布: 一维数组，第i个元素表示第i个表在dev_weights中的起始位置

3. **indices (int32/int64类型)**
   - 查询索引
   - 维度: [total_indices]
   - 数据排布: 一维数组，存储需要查询的嵌入向量索引

4. **offsets (int32/int64类型)**
   - indices数组中每个批次/表的起始位置
   - 维度: [num_tables * batch_size + 1]
   - 数据排布: 一维数组，长度为num_tables * batch_size + 1，最后一位等于indices的总长度

### 输出参数

1. **out (float32类型)**
   - 查询结果
   - 维度: [total_indices, max_D]
   - 数据排布: 二维数组，按行优先存储

## 实现细节

### 处理流程

1. 根据offsets和weights_offsets计算batch_size
2. 遍历每个嵌入表(weights_offsets)
3. 对每个表，根据offsets确定其对应的indices范围
4. 对每个索引，从dev_weights中提取max_D维的嵌入向量
5. 将结果存储到输出张量中

### 优化考虑

为了在CPU上高效实现该功能，需要考虑以下优化点：

1. **缓存友好性**: 优化内存访问模式以提高缓存命中率
2. **向量化**: 使用SIMD指令加速计算
3. **并行化**: 利用多线程处理不同的索引段
4. **内存预取**: 预先加载将要访问的数据到缓存中

## 性能对比

与NPU实现相比，CPU实现可能在以下方面存在差异：

1. **吞吐量**: NPU实现通过并行处理可以实现更高的吞吐量
2. **延迟**: CPU实现可能具有更低的延迟，特别是在小批量处理时
3. **内存带宽**: NPU实现通过优化的数据搬运策略可以更高效地利用内存带宽
4. **功耗**: CPU实现在功耗方面可能不如NPU实现优化

## 总结

`dense_embedding_codegen_lookup_function` 的CPU实现是FBGEMM库中嵌入查找功能的基础实现，NPU版本在此基础上进行了大量优化以适应AI处理器的架构特点。理解CPU实现的逻辑有助于更好地理解NPU实现的设计思路和优化策略。