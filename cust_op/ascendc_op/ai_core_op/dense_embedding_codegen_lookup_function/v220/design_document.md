# DenseEmbeddingCodegenLookupFunction 算子详细设计文档

## 1. 算子简介

DenseEmbeddingCodegenLookupFunction 是一个用于实现密集嵌入查找功能的自定义算子，主要应用于推荐系统中的嵌入表查询操作。该算子基于Ascend C开发，支持在昇腾AI处理器上高效执行。

## 2. 输入参数详解与数据排布

### 2.1 dev_weights (float32类型)
- **含义**: 存储嵌入表权重的张量
- **维度**: [num_embeddings, embedding_dim]
- **数据排布**: 连续内存存储，按行优先排列
- **示意图**:
  ```
  [w00, w01, ..., w0(embedding_dim-1),
   w10, w11, ..., w1(embedding_dim-1),
   ...
   w(num_embeddings-1)0, ..., w(num_embeddings-1)(embedding_dim-1)]
  ```

### 2.2 weights_offsets (int32/int64类型)
- **含义**: 每个嵌入表在dev_weights中的起始偏移量
- **维度**: [num_tables]
- **数据排布**: 一维数组，第i个元素表示第i个表在dev_weights中的起始位置
- **示意图**:
  ```
  [offset_0, offset_1, ..., offset_(num_tables-1)]
  ```

### 2.3 D_offsets (int32/int64类型)
- **含义**: 每个表的维度偏移量（预留参数）
- **维度**: [num_tables + 1]
- **数据排布**: 一维数组

### 2.4 hash_size_cumsum (int32/int64类型)
- **含义**: 哈希表大小的累积和（预留参数）
- **维度**: [num_tables + 1]
- **数据排布**: 一维数组

### 2.5 indices (int32/int64类型)
- **含义**: 查询索引
- **维度**: [total_indices]
- **数据排布**: 一维数组，存储需要查询的嵌入向量索引
- **示意图**:
  ```
  [idx_0, idx_1, ..., idx_(total_indices-1)]
  ```

### 2.6 offsets (int32/int64类型)
- **含义**: indices数组中每个批次/表的起始位置
- **维度**: [num_tables * batch_size + 1]
- **数据排布**: 一维数组，长度为num_tables * batch_size + 1，最后一位等于indices的总长度
- **示意图**:
  ```
  [0, off_1, off_2, ..., off_(num_tables*batch_size), total_indices]
  ```

### 2.7 indice_weights (int32/int64类型)
- **含义**: 索引权重（可选参数）
- **维度**: []
- **数据排布**: 未使用

### 2.8 B_offset (int32/int64类型)
- **含义**: 批次偏移量（可选参数）
- **维度**: []
- **数据排布**: 未使用

### 2.9 vbe_output_offsets_feature_rank (int32/int64类型)
- **含义**: VBE输出偏移量（可选参数）
- **维度**: []
- **数据排布**: 未使用

### 2.10 vbe_B_offsets_rank_per_feature (int32/int64类型)
- **含义**: VBE批次偏移量（可选参数）
- **维度**: []
- **数据排布**: 未使用

## 3. 输出参数详解与数据排布

### 3.1 out (float32类型)
- **含义**: 查询结果
- **维度**: [total_indices, max_D]
- **数据排布**: 二维数组，按行优先存储
- **示意图**:
  ```
  [res_00, res_01, ..., res_0(max_D-1),
   res_10, res_11, ..., res_1(max_D-1),
   ...
   res_(total_indices-1)0, ..., res_(total_indices-1)(max_D-1)]
  ```

## 4. 属性参数

### 4.1 total_D (int)
- **含义**: 所有表的维度总和

### 4.2 max_D (int)
- **含义**: 所有表中的最大维度

### 4.3 total_hash_size_bits (int)
- **含义**: 哈希表大小的位数（预留参数）

### 4.4 pooling_mode (int)
- **含义**: 池化模式（预留参数）

### 4.5 feature_requires_grad (bool)
- **含义**: 特征是否需要梯度（可选参数）

### 4.6 output_dtype (string)
- **含义**: 输出数据类型（可选参数）

### 4.7 max_B (int)
- **含义**: 最大批次大小（可选参数）

### 4.8 max_B_feature_rank (int)
- **含义**: 最大批次特征排名（可选参数）

### 4.9 vbe_output_size (int)
- **含义**: VBE输出大小（可选参数）

## 5. 数据排布图例与内存分布详解

为了更好地理解DenseEmbeddingCodegenLookupFunction算子的工作原理，我们将所有相关数据结构整合在一个统一的视图中，从内存分布、Tensor维度和参数关系的角度全面分析它们是如何协同工作的。

### 5.1 统一数据结构关系与内存布局图
 
```mermaid
flowchart TD
    subgraph 输入参数
        A["dev_weights [num_embeddings, embedding_dim]"]
        B["weights_offsets [num_tables]"]
        C["indices [total_indices]"]
        D["offsets [num_tables*batch_size+1]"]
    end
    
    subgraph 内存组织结构
        A1["表0: 用户嵌入向量 [w0,w1,...,w999] 偏移量:0"]
        A2["表1: 物品嵌入向量 [w1000,w1001,...,w1499] 偏移量:1000"]
        A3["...更多表..."]
        
        B1["weights_offsets[0]=0 表0起始位置"]
        B2["weights_offsets[1]=1000 表1起始位置"]
        B3["..."]  
        
        C1["indices=[1,5,10,20] 查询索引"]
        
        D1["offsets=[0,2,4] 索引分组偏移"]
    end
    
    subgraph 内存定位过程
        F1["1.确定表索引 表0: indices[0,2) 表1: indices[2,4)"]
        F2["2.获取表偏移 表0偏移: weights_offsets[0]=0 表1偏移: weights_offsets[1]=1000"]
        F3["3.计算内存位置 用户1: (1+0)*4+k 物品10: (10+1000)*4+k"]
        F4["4.访问dev_weights 用户1: dev_weights[4+k] 物品10: dev_weights[4040+k]"]
    end
    
    subgraph 输出结果
        E1["out [total_indices, max_D] 按索引顺序排列"]
        E2["indices[0]=1 → [0.5,0.6,0.7,0.8] indices[1]=5 → [用户5嵌入向量] indices[2]=10 → [物品10嵌入向量] indices[3]=20 → [物品20嵌入向量]"]
    end
    
    A --> A1
    A --> A2
    A --> A3
    
    B --> B1
    B --> B2
    B --> B3
    
    C --> C1
    
    D --> D1
    
    C1 --> F1
    D1 --> F1
    F1 --> F2
    B1 --> F2
    B2 --> F2
    F2 --> F3
    F3 --> F4
    A1 --> F4
    A2 --> F4
    F4 --> E1
    E1 --> E2
```

### 5.2 offsets与indices的详细配合机制

offsets和indices的配合使用是实现多表查询的关键机制。它们共同定义了如何将indices数组中的查询索引分配到不同的嵌入表中。

#### 5.2.1 offsets数组的结构

offsets数组的长度为`num_tables * batch_size + 1`，其中：
- `num_tables`是嵌入表的数量
- `batch_size`是批次大小
- 最后一个元素等于`total_indices`，即indices数组的总长度

对于一个包含2个表和2个批次的示例，offsets结构如下：
```
offsets = [0, n1, n2, n3, total_indices]
```
其中：
- [0, n1): 第0个表在第0个批次中的索引范围
- [n1, n2): 第1个表在第0个批次中的索引范围
- [n2, n3): 第0个表在第1个批次中的索引范围
- [n3, total_indices): 第1个表在第1个批次中的索引范围

#### 5.2.2 表索引定位规则

给定一个表索引`table_idx`和批次索引`batch_idx`，可以通过以下公式计算在offsets数组中的位置：
```
offsets_index = table_idx * batch_size + batch_idx
start_index = offsets[offsets_index]
end_index = offsets[offsets_index + 1]
```

因此，对于第`table_idx`个表在第`batch_idx`个批次中的查询，对应的indices范围是：
```
indices[start_index:end_index]
```

#### 5.2.3 实际查询过程

1. 遍历所有表和批次的组合
2. 对于每个组合，使用上述公式确定indices中的范围
3. 获取该范围内的所有索引值
4. 使用weights_offsets获取表的起始偏移量
5. 对每个索引值加上表偏移量，计算在dev_weights中的实际位置
6. 从dev_weights中读取嵌入向量并写入输出结果

### 5.3 最简单调试用例

为了方便调试和验证算子功能，以下是一个最简单的用例：

```mermaid
flowchart TD
    subgraph 简单调试用例输入
        SA["dev_weights [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]] [2, 4]"]
        SB["weights_offsets [0] [1]"]
        SC["indices [0, 1] [2]"]
        SD["offsets [0, 2] [2]"]
    end
    
    subgraph 简单调试用例处理过程
        SF1["1.查找索引0: dev_weights[0] = [1.0, 2.0, 3.0, 4.0]"]
        SF2["2.查找索引1: dev_weights[1] = [5.0, 6.0, 7.0, 8.0]"]
    end
    
    subgraph 简单调试用例输出
        SE["out [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]] [2, 4]"]
    end
    
    SA --> SF1
    SC --> SF1
    SF1 --> SF2
    SF2 --> SE
```

参数说明：
- `dev_weights`: 2个嵌入向量，每个维度为4
- `weights_offsets`: 单表偏移量为0
- `indices`: 查找索引0和1
- `offsets`: 索引范围为[0,2]
- `max_D`: 最大维度为4

预期输出：
- 索引0对应输出: [1.0, 2.0, 3.0, 4.0]
- 索引1对应输出: [5.0, 6.0, 7.0, 8.0]

### 5.4 Tensor维度与参数关系详解

所有输入参数的维度和关系如下：

1. **dev_weights (float32类型)**:
   - **维度**: [num_embeddings, embedding_dim]
   - **含义**: 存储所有嵌入表权重的张量
   - **内存排布**: 连续内存存储，按行优先排列
   - **组织方式**: 不同表的数据按顺序连接存储

2. **weights_offsets (int32/int64类型)**:
   - **维度**: [num_tables]
   - **含义**: 每个嵌入表在dev_weights中的起始偏移量
   - **内存排布**: 一维数组
   - **关系**: weights_offsets[i]表示第i个表在dev_weights中的起始行索引

3. **indices (int32/int64类型)**:
   - **维度**: [total_indices]
   - **含义**: 查询索引列表
   - **内存排布**: 一维数组
   - **组织方式**: 按表分组存储，通过offsets确定每组范围

4. **offsets (int32/int64类型)**:
   - **维度**: [num_tables * batch_size + 1]
   - **含义**: indices数组中每个批次/表的起始位置
   - **内存排布**: 一维数组
   - **组织方式**: 长度为num_tables * batch_size + 1，最后一位等于indices的总长度

### 5.5 核心内存访问机制

算子的核心内存访问公式为：
```
memory_position = (index + weight_offset) * embedding_dim + k
```

其中：
- `index`: 来自indices数组的查询索引
- `weight_offset`: 来自weights_offsets数组的表偏移量
- `embedding_dim`: 嵌入向量维度（使用max_D作为统一维度）
- `k`: 嵌入向量中的维度索引(0到max_D-1)

## 6. 算子逻辑原理详解

### 6.1 核心计算逻辑

DenseEmbeddingCodegenLookupFunction算子的核心逻辑是根据索引从权重表中查找对应的嵌入向量。通过CPU版本的伪代码可以清晰地理解其原理：

```
def dense_embedding_codegen_lookup_function(dev_weights, weights_offsets, indices, offsets, max_D):
    """
    正向传播: 根据索引从权重表中提取嵌入向量
    
    参数:
    - dev_weights: 嵌入权重表，形状为[num_embeddings, embedding_dim]
    - weights_offsets: 每个嵌入表在dev_weights中的起始偏移量，形状为[num_tables]
    - indices: 需要查找的索引列表，形状为[total_indices]
    - offsets: 每个批次/表在indices中的起始位置，形状为[num_tables * batch_size + 1]
    - max_D: 所有嵌入表中的最大维度
    
    返回:
    - result: 查询结果，形状为[total_indices, max_D]
    """
    result = []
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
                # 核心内存访问公式
                weight_index = (index + weight_offset) * max_D + k
                result.append(dev_weights[weight_index])
    
    return result
```

### 6.2 工作流程示例

假设我们有一个推荐系统，包含两个特征表：

1. **用户ID表**：
   - 包含1000个用户，每个用户的嵌入向量维度为4
   - 用户ID范围：0-999

2. **物品ID表**：
   - 包含500个物品，每个物品的嵌入向量维度为4
   - 物品ID范围：0-499

内存数据结构如下：
```
# 嵌入权重表 (dev_weights) - 连续内存存储，按行优先排列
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
weights_offsets = [0, 1000]  # 用户表从索引0开始，物品表从索引1000开始

# 查询索引 (indices)
indices = [1, 5, 10, 20]  # 查询用户[1, 5]和物品[10, 20]

# 偏移量 (offsets)
offsets = [0, 2, 4]  # 表0(用户):索引[0,2), 表1(物品):索引[2,4)
```

执行过程：
1. 表0（用户表）：
   - 查询索引1（用户1）：访问dev_weights[(1+0)*4+k] = dev_weights[4+k] (k=0,1,2,3) => [0.5, 0.6, 0.7, 0.8]
   - 查询索引5（用户5）：访问dev_weights[(5+0)*4+k] = dev_weights[20+k] (k=0,1,2,3) => 用户5的嵌入向量

2. 表1（物品表）：
   - 查询索引10（物品10）：访问dev_weights[(10+1000)*4+k] = dev_weights[4040+k] (k=0,1,2,3) => 物品10的嵌入向量
   - 查询索引20（物品20）：访问dev_weights[(20+1000)*4+k] = dev_weights[4080+k] (k=0,1,2,3) => 物品20的嵌入向量

### 6.3 关键特性总结

1. **统一的内存访问模型**：
   - 所有表的数据在dev_weights中连续存储
   - 通过weights_offsets定位各表起始位置
   - 使用统一公式计算内存访问位置

2. **灵活的索引分组机制**：
   - 通过indices和offsets实现索引的逻辑分组
   - 支持多表查询和批处理操作

3. **维度对齐处理**：
   - 使用max_D作为统一维度处理不同大小的嵌入表
   - 保证输出结果的一致性

这种设计使得算子能够高效地处理复杂的嵌入查找操作，同时保持良好的扩展性和内存访问效率。

## 7. 算子整体架构

DenseEmbeddingCodegenLookupFunction算子采用典型的三段式设计：

```
graph LR
    A[算子整体架构] --> B[Host端]
    A --> C[Kernel端]
    
    B --> B1[算子注册]
    B --> B2[形状推导]
    B --> B3[分块策略计算]
    B --> B4[Tiling机制]
    
    C --> C1[初始化阶段]
    C --> C2[数据处理流程]
    C --> C3[内存管理]
    
    B4 --> B41[分块参数计算]
    B4 --> B42[资源分配]
    B4 --> B43[并行策略]
```

## 8. Kernel计算逻辑详解

### 8.1 初始化阶段
Kernel初始化时会设置以下关键参数：
- 核心索引（blockIdx）
- 分块策略参数（former/tail core相关参数）
- 数据维度信息（embedDimLength、batchSize等）
- 各队列缓冲区初始化

### 8.2 数据处理流程
Kernel处理流程分为三个主要阶段：

#### 8.2.1 CopyIn阶段
将indices数据从Global Memory拷贝到Unified Buffer：
```cpp
__aicore__ inline void CopyIn(int32_t progress, int32_t length)
{
    LocalTensor<T> indicesLocal = inQueueIndices.AllocTensor<T>();
    DataCopy(indicesLocal, indicesGlobal[progress * this->tileLength], 
             (length + this->intBlockDim - 1) / this->intBlockDim * this->intBlockDim);
    inQueueIndices.EnQue(indicesLocal);
}
```

#### 8.2.2 Compute阶段
核心计算阶段，完成嵌入查找操作：
1. 解析indices数组中各表的范围
2. 分块加载dev_weights数据
3. 根据indices查找对应嵌入向量
4. 将结果写入输出缓冲区

```
__aicore__ inline void Compute(int32_t progress, int32_t length, 
                               LocalTensor<T> weightsOffsetsLocal, 
                               LocalTensor<T> offsetsLocal)
{
    // 解析indices_arr数组，确定各表的indices范围
    int indices_arr[TABLE_MAX_NUM][MES_LENGTH] = {0};
    
    // 分块处理weights数据
    for (int32_t weightsNum = 0; weightsNum < weightsTileNum; weightsNum++) {
        // 加载weights数据块
        LocalTensor<float32_t> devWeightsLocal = inQueueDevWeights.AllocTensor<float32_t>();
        gm2ub_datacopy_aligned(...);
        
        // 根据indices查找嵌入向量
        for (int32_t i = 0; i < this->weightsOffsetsLength; i++) {
            for (int32_t j = indicesStart; j < indicesEnd; j++) {
                int32_t indicesNum = indicesLocal.GetValue(j) + weightsOffset;
                // 执行实际的数据拷贝操作
                DataCopy(outLocal[j * this->alignedEmbedDimLength], 
                         devWeightsProcessLocal[(indicesNum - devWeightsCopyInStart) * this->alignedEmbedDimLength], 
                         this->alignedEmbedDimLength);
            }
        }
    }
}
```

#### 8.2.3 CopyOut阶段
将计算结果从Unified Buffer写回Global Memory：
```cpp
__aicore__ inline void CopyOut(int32_t progress, int32_t length)
{
    LocalTensor<float32_t> outLocal = outQueue.DeQue<float32_t>();
    ub2gm_datacopy_aligned(length, this->embedDimLength, this->alignedEmbedDimLength, 
                           this->embedDimLength, outLocal, 
                           outGlobal[(this->indicesCoreOffset + progress * this->tileLength) * this->embedDimLength]);
    outQueue.FreeTensor(outLocal);
}
```

### 8.3 Kernel处理流程图

Kernel处理流程分为三个主要阶段：

```
flowchart LR
    A[Kernel处理流程] --> B[CopyIn阶段]
    A --> C[Compute阶段]
    A --> D[CopyOut阶段]
    
    B --> B1[从Global Memory拷贝indices数据到Unified Buffer]
    B --> B2[使用DataCopy函数进行数据传输]
    B --> B3[将数据放入inQueueIndices队列]
    
    C --> C1[解析indices数组中各表的范围]
    C --> C2[分块加载dev_weights数据]
    C --> C3[根据indices查找嵌入向量]
    C --> C4[将结果写入输出缓冲区]
    
    D --> D1[将计算结果从Unified Buffer写回Global Memory]
    D --> D2[使用ub2gm_datacopy_aligned函数进行数据传输]
    D --> D3[从outQueue队列中获取输出数据]
    
    style A fill:#f9f,stroke:#333
    style B fill:#ff9,stroke:#333
    style C fill:#ff9,stroke:#333
    style D fill:#ff9,stroke:#333
```

这三个阶段通过队列机制进行数据传递，形成流水线处理结构，提高了整体计算效率。

## 9. 流水线设计

### 9.1 双缓冲流水线
算子采用双缓冲设计来隐藏内存访问延迟：

```
gantt
    title 双缓冲流水线执行时序图
    dateFormat  X
    axisFormat %s
    
    section Stage1
    CopyIn      :active, des1, 0, 1
    Compute     :active, des2, 1, 1
    CopyOut     :active, des3, 2, 1
    
    section Stage2
    CopyIn      :active, des4, 1, 1
    Compute     :active, des5, 2, 1
    CopyOut     :active, des6, 3, 1
    
    section Stage3
    CopyIn      :active, des7, 2, 1
    Compute     :active, des8, 3, 1
    CopyOut     :active, des9, 4, 1
```

### 9.2 队列设计
Kernel中使用多个队列来管理数据流：
- `inQueueDevWeights`: 存储嵌入权重数据
- `inQueueIndices`: 存储索引数据
- `inQueueWeightsOffset`: 存储权重偏移量
- `inQueueOffsets`: 存储偏移数据
- `outQueue`: 存储输出数据

```
graph LR
    A[Global Memory] --> B[inQueueDevWeights]
    C[Global Memory] --> D[inQueueIndices]
    E[Global Memory] --> F[inQueueWeightsOffset]
    G[Global Memory] --> H[inQueueOffsets]
    I[outQueue] --> J[Global Memory]
    
    B --> K[Kernel Compute]
    D --> K
    F --> K
    H --> K
    K --> I
```

### 9.3 内存访问优化
算子实现了专门的数据拷贝函数来优化内存访问：
1. `gm2ub_datacopy_aligned`: Global Memory到Unified Buffer的对齐数据拷贝
2. `ub2gm_datacopy_aligned`: Unified Buffer到Global Memory的对齐数据拷贝

这些函数会根据数据是否对齐来选择最优的数据拷贝策略。

## 10. 并行处理设计

### 10.1 多核并行
算子根据indices长度和AI Core数量进行任务划分：
- 当indices长度小于AI Core数时，只使用部分核心
- 当indices长度大于AI Core数时，采用负载均衡策略分配任务

### 10.2 分块处理
对于大型权重表，算子采用分块处理策略：
- 将dev_weights按行分块
- 逐块加载和处理，避免超出Unified Buffer容量限制

```
flowchart TD
    A[TilingFunc分块策略] --> B[权重数据分块]
    A --> C[索引数据分块]
    
    subgraph 权重数据分块
        B1[计算weightsTileLength]
        B2[计算weightsTileNum]
        B3[计算weightsTileLastLength]
    end
    
    subgraph 索引数据分块
        C1{indices_length <= aivNum?}
        C1 -->|是| C2[每个索引一个Core]
        C1 -->|否| C3[负载均衡分配]
        C3 --> C4[前半部分Core]
        C3 --> C5[后半部分Core]
    end
```

## 11. Tiling分块策略详解

Host端通过TilingFunc计算分块策略：

```
flowchart LR
    A[TilingFunc开始] --> B[获取平台信息]
    B --> C[计算输入参数]
    C --> D[初始化分块变量]
    D --> E[计算权重数据分块]
    E --> F[计算索引数据分块]
    F --> G{indices_length <= aivNum?}
    G -->|是| H[简单分块策略]
    G -->|否| I[负载均衡分块策略]
    H --> J[设置tiling数据]
    I --> J
    J --> K[TilingFunc结束]
```

## 12. 性能优化策略

### 12.1 内存访问优化
- 使用对齐的数据拷贝函数提高内存带宽利用率
- 采用分块策略处理大型权重表，减少内存占用

### 12.2 计算优化
- 使用局部性原理，将频繁访问的数据保留在Unified Buffer中
- 通过indices_arr数组预处理，减少重复计算

### 12.3 并行优化
- 多核并行处理不同indices段
- 流水线执行提高硬件资源利用率

## 13. 关键数据结构

### 13.1 Tiling数据结构
Host端通过TilingFunc计算分块策略：
- formerCore系列参数：前半部分核心的分块策略
- tailCore系列参数：后半部分核心的分块策略
- weightsTile系列参数：权重表的分块策略

### 13.2 indices_arr数组
在Compute阶段用于存储各表的indices范围信息：
```cpp
int indices_arr[TABLE_MAX_NUM][MES_LENGTH] = {0};
// indices_arr[i][0]: 起始位置
// indices_arr[i][1]: 结束位置
// indices_arr[i][2]: 权重偏移量
```

## 14. 错误处理与边界情况

算子通过以下方式处理边界情况：
- 对输入数据进行边界检查
- 处理空indices情况
- 确保内存访问不越界
- 处理不同数据类型（int32/int64）的兼容性

## 15. CPU参考实现

为了更好地理解DenseEmbeddingCodegenLookupFunction算子的功能，我们可以参考FBGEMM库中类似的CPU实现。虽然项目中没有直接提供该算子的CPU实现，但可以通过分析相关代码推断其逻辑。

### 15.1 核心逻辑
从文档中的伪代码可以看出，算子的核心逻辑如下：
```python
def dense_embedding_codegen_lookup_function(dev_weights, weights_offsets, indices, offsets, max_D):
    result = []
    offset = 0
    batch_size = (len(offsets) - 1) // len(weights_offsets)
    for i in range(len(weights_offsets)):
        indices_start = offsets[i * batch_size]
        indices_end = offsets[(i + 1) * batch_size]
        weight_offset = weights_offsets[i]
        for j in range(indices_start, indices_end):
            index = indices[j]
            for k in range(max_D):
                result.append(dev_weights[(index + weight_offset) * max_D + k])
    return result
```

### 15.2 逻辑解释
1. **输入参数解析**:
   - `dev_weights`: 存储所有嵌入表的权重数据，按表连接存储
   - `weights_offsets`: 每个嵌入表在dev_weights中的起始位置
   - `indices`: 需要查找的索引列表
   - `offsets`: 每个批次/表在indices中的起始位置
   - `max_D`: 所有嵌入表中的最大维度

2. **处理流程**:
   - 根据offsets和weights_offsets计算batch_size
   - 遍历每个嵌入表(weights_offsets)
   - 对每个表，根据offsets确定其对应的indices范围
   - 对每个索引，从dev_weights中提取max_D维的嵌入向量
   - 将结果存储到输出张量中

3. **内存访问模式**:
   - 根据索引计算dev_weights中的位置: `(index + weight_offset) * max_D + k`
   - 这表明权重数据按行优先存储，每行大小为max_D

### 15.3 与NPU实现的关系
NPU实现遵循相同的逻辑，但进行了以下优化：
1. **并行化处理**: 利用多个AI Core并行处理不同的indices段
2. **内存优化**: 使用分块策略处理大型权重表
3. **流水线优化**: 通过CopyIn-Compute-CopyOut流水线提高效率
4. **数据对齐**: 使用专门的数据拷贝函数优化内存访问

通过CPU参考实现的逻辑，我们可以更好地理解NPU实现中各参数的作用和处理流程.