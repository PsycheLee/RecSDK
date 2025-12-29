# 背景: A5查表算子反向性能不达标，包括新开发的rowwise_adagrad 功能未达标（平均1.6倍L20)，无其他优化手段。 
# 现状代码，第二阶段计算grad和momentum是基于一个weights大小的workspace标记表，需要全表扫描，浪费性能。
# 改进方案：基于atomicCas维护一个新的对indices全局去重的的表，第二阶段计算的过程中仅扫描 indices全局去重后的的表。
# 影响范围：workspace 扩容 u8->uint32  + [indices] * sizeof(uint64)。 现状的所有查表反向算子。


# 基于atomicCas的算子优化设计方案

## 1. atomicCas功能介绍

`T atomicCas(gm workspace, T value1, T value2)` 是V310版本引入的原子操作函数，用于比较并交换全局内存中的值：
- 比较 `workspace` 中的当前值是否等于 `value1`
- 若相等，则将其更新为 `value2`
- 返回 `workspace` 的原始值

T 支持 uint32_t/uint64_t  

这个功能主要应用于：
- 索引去重：确保相同索引仅被处理一次
- 状态管理：安全更新多核共享状态
- 无锁同步：避免传统锁机制带来的性能开销

# 索引去重逻辑
```
old_flag = atomicCas(workspace[total_index], 0, NEED_UPDATE)
if (old_flag == 0) {
    // 未处理,
} else {
    // 已处理
}
```
## 2. 优化方案概述

本方案将算子优化分为两个主要阶段：
- 第一阶段：预处理阶段（ClearGrad/SetFlag/ComputeGrad）
- 第二阶段：计算阶段momentum（基于去重索引的计算） U8 -> workspace + [indices]

## 3. 第一阶段：预处理阶段

### 3.1 三标志状态管理
采用三个状态标志来管理处理过程：
- `0 (CLEAR)`：初始状态，表示位置已清空
- `1 (NEED_UPDATE)`：需要更新状态，表示该索引需要处理
- `2 (COMPUTE_GRAD)`：计算梯度状态，表示正在计算梯度

### 3.2 原子操作设置标记
对于多核处理，对workspace指定位置使用atomicCas原子能力实现对indices对应workspace位置设置标记：
- 每个核对分配到的indices子集进行处理
- 使用atomicCas确保相同索引只被标记一次
- 保证多核并发访问的原子性

### 3.3 去重索引列表生成
在清理标志的过程中，在workspace中维护一个与indices相同大小的表：
- 每个核写入对应的位置，记录去重后的total_index_for_table
- 最终得到全局去重且局部均匀的indice_split_list

### 3.4 UB级别的有效列表长度维护
维护一个UB（Unified Buffer）级别的valid_list_len：
- 记录去重后有效索引的数量
- 为第二阶段的遍历提供长度信息

### 3.5 数据流图例

```
原始数据:
Indices: [10, 25, 30, 10, 45, 25, 60, 30, 75]  (存在重复)
Offsets: [0, 3, 6, 9]

workspace内存结构:
- 第一段 (size=weights表大小): 标记区域，记录每个weight索引的状态(0=CLEAR, 1=NEED_UPDATE, 2=COMPUTE_GRAD)
- 第二段 (size=indices大小): 去重索引列表，记录去重后的全表索引

分核处理:
Core 0: 处理 [10, 25, 30] -> 检查workspace第一段[10/25/30] -> atomicCas标记为NEED_UPDATE
Core 1: 处理 [10, 45, 25] -> 检查workspace第一段[10/45/25] -> [10/25]已标记，仅处理[45]
Core 2: 处理 [60, 30, 75] -> 检查workspace第一段[60/30/75] -> [30]已标记，仅处理[60, 75]

每个核在workspace第二段维护去重后的索引列表:
Core 0: 在workspace第二段记录 [10, 25, 30] -> valid_list_len: 3
Core 1: 在workspace第二段记录 [45] -> valid_list_len: 1  
Core 2: 在workspace第二段记录 [60, 75] -> valid_list_len: 2

全局去重结果:
Global Unique Indices: [10, 25, 30, 45, 60, 75]
每个核的valid_list_len: Core0=3, Core1=1, Core2=2
```

## 4. 第二阶段：计算阶段

### 4.1 基于去重索引的计算
使用第一阶段生成的去重后indices和valid_list_len进行分核计算：
- 避免重复计算相同索引
- 提高计算效率
- 减少内存访问次数

### 4.2 顺序执行保障
三个阶段顺序执行确保数据一致性：
1. CLEAR阶段：初始化workspace状态
2. NEED_UPDATE阶段：标记需要更新的索引
3. COMPUTE_GRAD阶段：执行梯度计算

## 5. 性能优化优势

### 5.1 减少重复计算
- 通过索引去重，避免对相同索引的重复处理
- 显著减少计算量，特别是在索引重复率高的情况下

### 5.2 提高缓存命中率
- 去重后的索引列表更紧凑
- 有利于数据局部性，提高缓存命中率

### 5.3 多核负载均衡
- 原子操作确保多核并发安全
- 均匀分布的去重索引列表实现负载均衡

### 5.4 内存访问优化
- 减少对全局内存的重复访问
- 通过UB缓存有效索引数，减少内存开销

## 6. 方案总结

本方案利用V310版本引入的atomicCas原子操作功能，实现了一个两阶段的优化方案：

第一阶段通过三标志状态管理和原子操作实现索引去重，生成全局去重且局部均匀的indice_split_list；

第二阶段基于去重后的索引列表进行高效计算，避免重复处理。

这种设计不仅提升了计算效率，还保证了多核并发处理的正确性，适用于处理大规模稀疏索引场景。