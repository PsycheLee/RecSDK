# DenseEmbeddingCodegenLookupFunctionGrad 算子详细设计文档

## 1. 算子简介

DenseEmbeddingCodegenLookupFunctionGrad 是 DenseEmbeddingCodegenLookupFunction 算子的反向传播版本，用于计算嵌入查找操作的梯度。在推荐系统中，当进行反向传播时，需要将输出梯度累积到对应的嵌入表权重上。该算子基于Ascend C开发，支持在昇腾AI处理器上高效执行。

## 2. 输入参数详解与数据排布

### 2.1 dev_weights (float32类型)
- **含义**: 存储嵌入表权重的张量
- **维度**: [num_embeddings, embedding_dim]
- **数据排布**: 连续内存存储，按行优先排列

### 2.2 weights_grad (float32类型)
- **含义**: 权重梯度，即前一层传递过来的梯度
- **维度**: [total_indices, max_D]
- **数据排布**: 二维数组，按行优先存储

### 2.3 weights_offsets (int32/int64类型)
- **含义**: 每个嵌入表在dev_weights中的起始偏移量
- **维度**: [num_tables]
- **数据排布**: 一维数组，第i个元素表示第i个表在dev_weights中的起始位置

### 2.4 D_offsets (int32/int64类型)
- **含义**: 每个表的维度偏移量（预留参数）
- **维度**: [num_tables + 1]
- **数据排布**: 一维数组

### 2.5 hash_size_cumsum (int32/int64类型)
- **含义**: 哈希表大小的累积和（预留参数）
- **维度**: [num_tables + 1]
- **数据排布**: 一维数组

### 2.6 indices (int32/int64类型)
- **含义**: 查询索引
- **维度**: [total_indices]
- **数据排布**: 一维数组，存储需要查询的嵌入向量索引

### 2.7 offsets (int32/int64类型)
- **含义**: indices数组中每个批次/表的起始位置
- **维度**: [num_tables * batch_size + 1]
- **数据排布**: 一维数组，长度为num_tables * batch_size + 1，最后一位等于indices的总长度

### 2.8 indice_weights (int32/int64类型)
- **含义**: 索引权重（可选参数）
- **维度**: []
- **数据排布**: 未使用

### 2.9 B_offset (int32/int64类型)
- **含义**: 批次偏移量（可选参数）
- **维度**: []
- **数据排布**: 未使用

### 2.10 vbe_output_offsets_feature_rank (int32/int64类型)
- **含义**: VBE输出偏移量（可选参数）
- **维度**: []
- **数据排布**: 未使用

### 2.11 vbe_B_offsets_rank_per_feature (int32/int64类型)
- **含义**: VBE批次偏移量（可选参数）
- **维度**: []
- **数据排布**: 未使用

## 3. 输出参数详解与数据排布

### 3.1 out (float32类型)
- **含义**: 梯度累积结果，即更新后的权重梯度
- **维度**: [num_embeddings, embedding_dim]
- **数据排布**: 连续内存存储，按行优先排列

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

## 5. 数据排布图例

### 5.1 整体数据流图
``mermaid
flowchart LR
    A[输入参数] --> B{DenseEmbeddingCodegenLookupFunctionGrad算子}
    B --> C[输出结果]
    
    subgraph 输入参数
        A1[dev_weights]
        A2[weights_grad]
        A3[weights_offsets]
        A4[indices]
        A5[offsets]
    end
    
    subgraph 输出结果
        C1[out]
    end
    
    subgraph 算子内部处理
        B1[Host端处理]
        B2[Kernel计算]
        
        B1 --> B2
    end
```

### 5.2 梯度累积过程图
``mermaid
flowchart LR
    A[weights_grad] --> B[梯度累积]
    C[indices] --> B
    D[weights_offsets] --> B
    B --> E[out]
    
    style B fill:#f9f,stroke:#333
```

## 6. 算子整体架构

DenseEmbeddingCodegenLookupFunctionGrad算子采用典型的三段式设计：

``mermaid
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

## 7. Kernel计算逻辑详解

### 7.1 初始化阶段
Kernel初始化时会设置以下关键参数：
- 核心索引（blockIdx）
- 分块策略参数（former/tail core相关参数）
- 数据维度信息（embedDimLength、batchSize等）
- 各队列缓冲区初始化

### 7.2 数据处理流程
Kernel处理流程分为三个主要阶段：

#### 7.2.1 CopyIn阶段
将indices和weights_grad数据从Global Memory拷贝到Unified Buffer：
```cpp
__aicore__ inline void CopyIn(int32_t progress, int32_t length)
{
    LocalTensor<T> indicesLocal = inQueueIndices.AllocTensor<T>();
    DataCopy(indicesLocal, indicesGlobal[progress * this->tileLength], 
             (length + this->intBlockDim - 1) / this->intBlockDim * this->intBlockDim);
    inQueueIndices.EnQue(indicesLocal);
    
    LocalTensor<float32_t> weightsGradLocal = inQueueWeightsGrad.AllocTensor<float32_t>();
    DataCopy(weightsGradLocal, weightsGradGlobal[progress * this->tileLength * this->maxD], 
             length * this->maxD);
    inQueueWeightsGrad.EnQue(weightsGradLocal);
}
```

#### 7.2.2 Compute阶段
核心计算阶段，完成梯度累积操作：
1. 解析indices数组中各表的范围
2. 分块加载dev_weights数据
3. 根据indices将weights_grad累积到对应位置的dev_weights上

``cpp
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
        
        // 根据indices将梯度累积到对应位置
        for (int32_t i = 0; i < this->weightsOffsetsLength; i++) {
            for (int32_t j = indicesStart; j < indicesEnd; j++) {
                int32_t indicesNum = indicesLocal.GetValue(j) + weightsOffset;
                // 执行梯度累积操作
                for (int32_t k = 0; k < this->maxD; k++) {
                    float32_t gradValue = weightsGradLocal.GetValue((j - indicesStart) * this->maxD + k);
                    float32_t weightValue = devWeightsProcessLocal.GetValue((indicesNum - devWeightsCopyInStart) * this->maxD + k);
                    devWeightsProcessLocal.SetValue((indicesNum - devWeightsCopyInStart) * this->maxD + k, weightValue + gradValue);
                }
            }
        }
    }
}
```

#### 7.2.3 CopyOut阶段
将累积结果从Unified Buffer写回Global Memory：
```cpp
__aicore__ inline void CopyOut(int32_t progress, int32_t length)
{
    LocalTensor<float32_t> outLocal = outQueue.DeQue<float32_t>();
    ub2gm_datacopy_aligned(length * this->maxD, outLocal, 
                           outGlobal[(this->indicesCoreOffset + progress * this->tileLength) * this->maxD]);
    outQueue.FreeTensor(outLocal);
}
```

## 8. 流水线设计

### 8.1 双缓冲流水线
算子采用双缓冲设计来隐藏内存访问延迟：

``mermaid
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

### 8.2 队列设计
Kernel中使用多个队列来管理数据流：
- `inQueueDevWeights`: 存储嵌入权重数据
- `inQueueIndices`: 存储索引数据
- `inQueueWeightsGrad`: 存储权重梯度数据
- `inQueueWeightsOffset`: 存储权重偏移量
- `inQueueOffsets`: 存储偏移数据
- `outQueue`: 存储输出数据

``mermaid
graph LR
    A[Global Memory] --> B[inQueueDevWeights]
    C[Global Memory] --> D[inQueueIndices]
    E[Global Memory] --> F[inQueueWeightsGrad]
    G[Global Memory] --> H[inQueueWeightsOffset]
    I[Global Memory] --> J[inQueueOffsets]
    K[outQueue] --> L[Global Memory]
    
    B --> M[Kernel Compute]
    D --> M
    F --> M
    H --> M
    J --> M
    M --> K
```

## 9. 并行处理设计

### 9.1 多核并行
算子根据indices长度和AI Core数量进行任务划分：
- 当indices长度小于AI Core数时，只使用部分核心
- 当indices长度大于AI Core数时，采用负载均衡策略分配任务

### 9.2 分块处理
对于大型权重表，算子采用分块处理策略：
- 将dev_weights按行分块
- 逐块加载和处理，避免超出Unified Buffer容量限制

``mermaid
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

## 10. Tiling分块策略详解

Host端通过TilingFunc计算分块策略：

``mermaid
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

## 11. 性能优化策略

### 11.1 内存访问优化
- 使用对齐的数据拷贝函数提高内存带宽利用率
- 采用分块策略处理大型权重表，减少内存占用

### 11.2 计算优化
- 使用局部性原理，将频繁访问的数据保留在Unified Buffer中
- 通过indices_arr数组预处理，减少重复计算

### 11.3 并行优化
- 多核并行处理不同indices段
- 流水线执行提高硬件资源利用率

## 12. 关键数据结构

### 12.1 Tiling数据结构
Host端通过TilingFunc计算分块策略：
- formerCore系列参数：前半部分核心的分块策略
- tailCore系列参数：后半部分核心的分块策略
- weightsTile系列参数：权重表的分块策略

### 12.2 indices_arr数组
在Compute阶段用于存储各表的indices范围信息：
```cpp
int indices_arr[TABLE_MAX_NUM][MES_LENGTH] = {0};
// indices_arr[i][0]: 起始位置
// indices_arr[i][1]: 结束位置
// indices_arr[i][2]: 权重偏移量
```

## 13. 错误处理与边界情况

算子通过以下方式处理边界情况：
- 对输入数据进行边界检查
- 处理空indices情况
- 确保内存访问不越界
- 处理不同数据类型（int32/int64）的兼容性

## 14. CPU参考实现

为了更好地理解DenseEmbeddingCodegenLookupFunctionGrad算子的功能，我们可以参考类似操作的CPU实现逻辑。

### 14.1 核心逻辑
从README中的伪代码可以看出，算子的核心逻辑如下：
```python
def dense_embedding_codegen_lookup_function_grad(weights_grad, weights_offsets, indices, offsets, max_D):
    """
    DenseEmbeddingCodegenLookupFunctionGrad的CPU版本实现
    
    参数:
    - weights_grad: 权重梯度
    - weights_offsets: 每个嵌入表在dev_weights中的偏移量
    - indices: 需要查找的索引列表
    - offsets: 每个批次/表在indices中的起始位置
    - max_D: 所有嵌入表中的最大维度
    
    返回:
    - result: 梯度累积结果
    """
    result = [0.0] * (num_embeddings * max_D)  # 初始化为0
    batch_size = (len(offsets) - 1) // len(weights_offsets)
    
    # 遍历每个嵌入表
    for i in range(len(weights_offsets)):
        # 确定当前表在indices中的范围
        indices_start = offsets[i * batch_size]
        indices_end = offsets[(i + 1) * batch_size]
        weight_offset = weights_offsets[i]
        
        # 遍历当前表需要处理的索引
        for j in range(indices_start, indices_end):
            index = indices[j]
            # 将weights_grad中的梯度累积到对应位置
            for k in range(max_D):
                grad_idx = j * max_D + k
                weight_idx = (index + weight_offset) * max_D + k
                result[weight_idx] += weights_grad[grad_idx]
    
    return result
```

### 14.2 逻辑解释
1. **输入参数解析**:
   - `weights_grad`: 前一层传递过来的梯度数据
   - `weights_offsets`: 每个嵌入表在dev_weights中的起始位置
   - `indices`: 需要查找的索引列表
   - `offsets`: 每个批次/表在indices中的起始位置
   - `max_D`: 所有嵌入表中的最大维度

2. **处理流程**:
   - 初始化输出结果数组，全部置为0
   - 根据offsets和weights_offsets计算batch_size
   - 遍历每个嵌入表(weights_offsets)
   - 对每个表，根据offsets确定其对应的indices范围
   - 对每个索引，将weights_grad中对应的梯度值累积到result数组的相应位置

3. **内存访问模式**:
   - 根据索引计算dev_weights中的位置: `(index + weight_offset) * max_D + k`
   - 这与正向传播中读取数据的位置一致，但这里是进行梯度累加操作

### 14.3 与NPU实现的关系
NPU实现遵循相同的逻辑，但进行了以下优化：
1. **并行化处理**: 利用多个AI Core并行处理不同的indices段
2. **内存优化**: 使用分块策略处理大型权重表
3. **流水线优化**: 通过CopyIn-Compute-CopyOut流水线提高效率
4. **数据对齐**: 使用专门的数据拷贝函数优化内存访问
5. **原子操作**: 在梯度累积时可能需要使用原子加操作确保数据一致性

## 15. 反向传播过程示意图

为了更直观地理解DenseEmbeddingCodegenLookupFunctionGrad算子的反向传播过程，以下是一个简单的示意图：

``mermaid
graph TD
    A[前向传播输入] --> B[DenseEmbeddingCodegenLookupFunction]
    B --> C[前向传播输出]
    
    subgraph 前向传播过程
        A -->|indices, weights| B
        B -->|lookup results| C
    end
    
    subgraph 反向传播过程
        D[Loss梯度] --> E[DenseEmbeddingCodegenLookupFunctionGrad]
        A --> E
        E --> F[权重梯度]
    end
    
    C -->|计算Loss| D
    D -->|反向传播| E
    F -->|更新权重| A
    
    style A fill:#ffe4c4,stroke:#333
    style B fill:#87ceeb,stroke:#333
    style C fill:#98fb98,stroke:#333
    style D fill:#ffa07a,stroke:#333
    style E fill:#dda0dd,stroke:#333
    style F fill:#ffe4b5,stroke:#333
```

该示意图展示了推荐系统训练中嵌入层的完整前向和反向传播流程：
1. **前向传播**: 使用索引从嵌入表中查找对应的嵌入向量
2. **损失计算**: 基于前向传播结果计算损失值
3. **反向传播**: 将损失梯度通过DenseEmbeddingCodegenLookupFunctionGrad算子累积到嵌入表权重上
4. **权重更新**: 使用累积的梯度更新嵌入表权重

这种设计使得推荐系统能够高效地训练包含大规模稀疏特征的深度学习模型。

## 16. 简单调试用例

为了方便调试和验证算子功能，以下是一个最简单的用例：

``mermaid
flowchart TD
    subgraph 简单调试用例输入
        SA["weights_grad [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]] [3, 2]"]
        SB["weights_offsets [0] [1]"]
        SC["indices [1, 2, 0] [3]"]
        SD["offsets [0, 3] [2]"]
    end
    
    subgraph 简单调试用例处理过程
        SF1["1.处理索引1: weights_grad[0] = [0.1, 0.2] 累积到 out[1]"]
        SF2["2.处理索引2: weights_grad[1] = [0.3, 0.4] 累积到 out[2]"]
        SF3["3.处理索引0: weights_grad[2] = [0.5, 0.6] 累积到 out[0]"]
    end
    
    subgraph 简单调试用例输出
        SE["out [[0.5, 0.6], [0.1, 0.2], [0.3, 0.4]] [3, 2]"]
    end
    
    SA --> SF1
    SB --> SF1
    SC --> SF1
    SD --> SF1
    SF1 --> SF2
    SF2 --> SF3
    SF3 --> SE
```

在这个简单示例中（单表情况）：
1. `weights_grad`包含了前一层传递过来的梯度数据，形状为[3, 2]
2. `weights_offsets`指定了一个嵌入表的起始位置，从位置0开始
3. `indices`指定了需要更新的嵌入表索引位置，共3个索引
4. `offsets`定义了表处理的索引范围：处理indices[0:3]，即所有索引
5. 算子将`weights_grad`中的梯度值根据`indices`和`weights_offsets`累积到输出`out`的对应位置
6. 最终输出的`out`形状为[3, 2]，包含了累积后的梯度结果，可以用于更新原始的嵌入表权重

```
flowchart TD
    subgraph 简单调试用例输入
        SA["weights_grad [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]] [3, 3]"]
        SB["weights_offsets [0, 2] [2]"]
        SC["indices [1, 3, 0] [3]"]
        SD["offsets [0, 2, 3] [3]"]
    end
    
    subgraph 简单调试用例处理过程
        SF1["1.处理表0: indices[0]=1, weights_grad[0]累加到out[1]"]
        SF2["2.处理表0: indices[1]=3, weights_grad[1]累加到out[3]"]
        SF3["3.处理表1: indices[2]=0, weights_grad[2]累加到out[2+0]=out[2]"]
    end
    
    subgraph 简单调试用例输出
        SE["out [[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [0.7, 0.8, 0.9], [0.4, 0.5, 0.6]] [4, 3]"]
    end
    
    SA --> SF1
    SB --> SF1
    SC --> SF1
    SD --> SF1
    SF1 --> SF2
    SF2 --> SF3
    SF3 --> SE
```

在这个简单示例中：
1. `weights_grad`包含了前一层传递过来的梯度数据，形状为[3, 3]
2. `weights_offsets`指定了两个嵌入表的起始位置，表0从位置0开始，表1从位置2开始
3. `indices`指定了需要更新的嵌入表索引位置
4. `offsets`定义了每个表处理的索引范围：表0处理indices[0:2]，表1处理indices[2:3]
5. 算子将`weights_grad`中的梯度值根据`indices`和`weights_offsets`累积到输出`out`的对应位置
6. 最终输出的`out`形状为[4, 3]，包含了累积后的梯度结果，可以用于更新原始的嵌入表权重

```
flowchart TD
    subgraph 简单调试用例输入
        SA["weights_grad [[0.5, 1.2, -0.3], [2.1, -1.0, 0.7]] [2, 3]"]
        SB["weights_offsets [0] [1]"]
        SC["indices [2, 0] [2]"]
        SD["offsets [0, 2] [2]"]
    end
    
    subgraph 简单调试用例处理过程
        SF1["1.处理索引2: weights_grad[0] = [0.5, 1.2, -0.3] 累积到 out[2]"]
        SF2["2.处理索引0: weights_grad[1] = [2.1, -1.0, 0.7] 累积到 out[0]"]
    end
    
    subgraph 简单调试用例输出
        SE["out [[2.1, -1.0, 0.7], [0.0, 0.0, 0.0], [0.5, 1.2, -0.3]] [3, 3]"]
    end
    
    SA --> SF1
    SB --> SF1
    SC --> SF1
    SD --> SF1
    SF1 --> SF2
    SF2 --> SE
```

在这个简单示例中（单表情况）：
1. `weights_grad`包含了前一层传递过来的梯度数据，形状为[2, 3]，包含正数、负数和小数
2. `weights_offsets`指定了一个嵌入表的起始位置，从位置0开始
3. `indices`指定了需要更新的嵌入表索引位置，共2个索引（索引2和0）
4. `offsets`定义了表处理的索引范围：处理indices[0:2]，即所有索引
5. 算子将`weights_grad`中的梯度值根据`indices`和`weights_offsets`累积到输出`out`的对应位置
6. 最终输出的`out`形状为[3, 3]，包含了累积后的梯度结果，其中未被更新的位置保持为0，可以用于更新原始的嵌入表权重

```
flowchart TD
    subgraph 简单调试用例输入
        SA["dev_weights [[0.1, 0.2, 0.3], [0.5, 0.6, 0.7], [0.8, 0.9, 1.0], [1.1, 1.2, 1.3]] [4, 3]"]
        SB["weights_grad [[0.5, 1.2, -0.3], [2.1, -1.0, 0.7]] [2, 3]"]
        SC["weights_offsets [0] [1]"]
        SD["indices [2, 0] [2]"]
        SE["offsets [0, 2] [2]"]
        SF["out [[2.1, -1.0, 0.7], [0.0, 0.0, 0.0], [0.5, 1.2, -0.3], [0.0, 0.0, 0.0]] [4, 3]"]
    end
    
    subgraph 简单调试用例处理过程
        SF1["1.处理索引2: weights_grad[0] = [0.5, 1.2, -0.3] 累积到 out[2]"]
        SF2["2.处理索引0: weights_grad[1] = [2.1, -1.0, 0.7] 累积到 out[0]"]
    end
    
    subgraph 简单调试用例输出
        SG["out [[2.1, -1.0, 0.7], [0.0, 0.0, 0.0], [0.5, 1.2, -0.3], [0.0, 0.0, 0.0]] [4, 3]"]
    end
    
    SA --> SF1
    SB --> SF1
    SC --> SF1
    SD --> SF1
    SE --> SF1
    SF1 --> SF2
    SF2 --> SG
```

在这个简单示例中（单表情况）：
1. `dev_weights`是原始的嵌入表权重，形状为[4, 3]，决定了输出`out`的形状
2. `weights_grad`包含了前一层传递过来的梯度数据，形状为[2, 3]，包含正数、负数和小数
3. `weights_offsets`指定了一个嵌入表的起始位置，从位置0开始
4. `indices`指定了需要更新的嵌入表索引位置，共2个索引（索引2和0）
5. `offsets`定义了表处理的索引范围：处理indices[0:2]，即所有索引
6. 算子将`weights_grad`中的梯度值根据`indices`和`weights_offsets`累积到输出`out`的对应位置
7. 最终输出的`out`形状与`dev_weights`相同，为[4, 3]，包含了累积后的梯度结果，其中未被更新的位置保持为0，可以用于更新原始的嵌入表权重

```mermaid
flowchart TD
    subgraph 简单调试用例输入
        SA["dev_weights [[1.0, 2.0, 3.0], [0.5, 1.5, 2.5], [0.1, 0.2, 0.3], [-1.0, -2.0, -3.0]] [4, 3]"]
        SB["weights_grad [[0.5, 1.2, -0.3], [2.1, -1.0, 0.7]] [2, 3]"]
        SC["weights_offsets [0] [1]"]
        SD["indices [2, 0] [2]"]
        SE["offsets [0, 2] [2]"]
        SF["out (输入时全为0) [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] [4, 3]"]
    end
    
    subgraph 简单调试用例处理过程
        SG1["1.处理索引2: weights_grad[0] = [0.5, 1.2, -0.3] 累积到 out[2]"]
        SG2["2.处理索引0: weights_grad[1] = [2.1, -1.0, 0.7] 累积到 out[0]"]
    end
    
    subgraph 简单调试用例输出
        SH["out (输出时) [[2.1, -1.0, 0.7], [0.0, 0.0, 0.0], [0.5, 1.2, -0.3], [0.0, 0.0, 0.0]] [4, 3]"]
    end
    
    SA --> SG1
    SB --> SG1
    SC --> SG1
    SD --> SG1
    SE --> SG1
    SF --> SG1
    SG1 --> SG2
    SG2 --> SH
```

在这个简单示例中（单表情况）：
1. `dev_weights`是原始的嵌入表权重，形状为[4, 3]，包含各种不同的初始值
2. `weights_grad`包含了前一层传递过来的梯度数据，形状为[2, 3]，包含正数、负数和小数
3. `weights_offsets`指定了一个嵌入表的起始位置，从位置0开始
4. `indices`指定了需要更新的嵌入表索引位置，共2个索引（索引2和0）
5. `offsets`定义了表处理的索引范围：处理indices[0:2]，即所有索引
6. `out`参数在输入时是一个全零张量，形状与`dev_weights`相同为[4, 3]，作为梯度累积的输出结果
7. 算子将`weights_grad`中的梯度值根据`indices`和`weights_offsets`累积到输出`out`的对应位置
8. 最终输出的`out`形状为[4, 3]，包含了累积后的梯度结果，其中未被更新的位置保持为0，可以用于更新原始的嵌入表权重
