# assign_scores 接口设计文档

## 1. 概述

`assign_scores` 是 HKV (Hierarchical Key-Value) 哈希表的一个核心接口，用于批量更新哈希表中已存在键的分数(score)值。如果指定的键不存在于哈希表中，该键的操作将被忽略。此接口主要用于在不修改值(value)的情况下，单独更新键的分数信息，以支持各种淘汰策略(Eviction Strategy)。

## 2. 接口说明

### 2.1 函数签名

```cpp
void assign_scores(
    const size_type n,                    // 需要更新分数的键的数量
    const key_type* keys,                 // 键数组，形状为 (n)
    const score_type* scores = nullptr,   // 分数数组，形状为 (n)
    aclrtStream stream = 0,               // CANN 流
    bool unique_key = true                // 是否所有键唯一
);
```

### 2.2 参数说明

| 参数 | 类型 | 描述 |
|------|------|------|
| `n` | `size_type` | 需要更新分数的 key-score 对的数量 |
| `keys` | `const key_type*` | 存储在 NPU 可访问内存上的键数组，形状为 `(n)` |
| `scores` | `const score_type*` | 存储在 NPU 可访问内存上的分数数组，形状为 `(n)`。对于 LRU 策略应为 `nullptr` |
| `stream` | `aclrtStream` | 用于执行操作的 CANN 流，默认为 0 |
| `unique_key` | `bool` | 指示同一批次中的所有键是否唯一，默认为 `true` |

### 2.3 返回值

该函数无返回值（void）。

### 2.4 前置条件

1. 哈希表必须已初始化
2. `keys` 和 `scores` 必须位于 NPU 可访问的设备内存上
3. 当使用 LRU 淘汰策略时，`scores` 应为 `nullptr`
4. 当前仅支持 `unique_key = true` 且 `max_bucket_size >= MinBucketCapacityFilter` 的情况

### 2.5 行为特性

- 如果 `n == 0`，函数直接返回，不执行任何操作
- 如果键不存在于哈希表中，对该键的操作会被忽略
- 分数更新行为取决于淘汰策略：
  - **kLru**: 使用当前系统时钟更新分数
  - **kLfu**: 将输入分数累加到现有分数上
  - **kEpochLru**: 使用 `(epoch << 32) | timestamp` 格式更新分数
  - **kEpochLfu**: 使用 `(epoch << 32) | (累加频率)` 格式更新分数
  - **kCustomized**: 直接使用输入分数替换现有分数

### 2.6 别名

```cpp
void assign(const size_type n,
            const key_type* keys,
            const score_type* scores = nullptr,
            aclrtStream stream = 0,
            bool unique_key = true);
```

## 3. 类图

```mermaid
classDiagram
    class HashTableBase~K,V,S~ {
        <<abstract>>
        +size_type size_type
        +key_type K
        +value_type V
        +score_type S
        +init(HashTableOptions options)
        +insert_or_assign(n, keys, values, scores, stream, unique_key)
        +assign_scores(n, keys, scores, stream, unique_key)*
        +find(n, keys, values, founds, scores, stream)
        +size() size_type
    }

    class HashTable~K,V,S,Strategy~ {
        -Table~K,V,S~* table_
        -HashTableOptions options_
        -uint64_t global_epoch_
        -int evict_strategy
        -uint32_t block_dim_
        -size_t value_size_
        +init(HashTableOptions options)
        +assign_scores(n, keys, scores, stream, unique_key)
        +assign(n, keys, scores, stream, unique_key)
        +set_global_epoch(epoch)
        -check_evict_strategy(scores)
    }

    class HashTableOptions {
        +size_t init_capacity
        +size_t max_capacity
        +size_t max_hbm_for_vectors
        +size_t max_bucket_size
        +size_t dim
        +float max_load_factor
        +int block_size
        +bool io_by_cpu
    }

    class Table~K,V,S~ {
        +Bucket~K,V,S~* buckets
        +Mutex* locks
        +int* buckets_size
        +size_t capacity
        +size_t buckets_num
        +size_t bucket_max_size
        +uint32_t max_bucket_shift
        +uint64_t capacity_divisor_magic
        +uint64_t capacity_divisor_shift
    }

    class Bucket~K,V,S~ {
        +K* keys_
        +S* scores_
        +D* digests_
        +V* vectors
        +keys(index) K*
        +scores(index) S*
        +digests(bucket_capacity, offset) D*
    }

    class ScoreFunctor~K,V,S,Strategy~ {
        <<template>>
        +desired_when_missed(input_scores, key_idx, epoch, cur_cycle) S
        +update(bucket, key_pos, input_scores, key_idx, desired_score, new_insert)
        +update_without_missed(bucket_keys_ptr, bucket_capacity, key_pos, input_scores, key_idx, epoch, cur_cycle)
    }

    class EvictStrategy {
        <<enumeration>>
        kLru
        kLfu
        kEpochLru
        kEpochLfu
        kCustomized
    }

    HashTableBase <|-- HashTable : implements
    HashTable *-- HashTableOptions : uses
    HashTable *-- Table : contains
    Table *-- Bucket : contains
    HashTable ..> ScoreFunctor : uses
    HashTable ..> EvictStrategy : uses
    ScoreFunctor ..> Bucket : operates on
```

## 4. 流程图

```mermaid
flowchart TD
    A[开始: assign_scores] --> B{n == 0?}
    B -->|是| C[直接返回]
    B -->|否| D[check_evict_strategy: 检查淘汰策略]
    D --> E{scores为nullptr且策略不是kLru?}
    E -->|是| F[抛出异常]
    E -->|否| G[计算MinBucketCapacityFilter]
    G --> H{unique_key为true 且 max_bucket_size >= MinBucketCapacityFilter?}
    H -->|是| I[启动assign_scores_kernel_with_filter内核]
    H -->|否| J[抛出运行时异常: 不支持非唯一键或桶容量过小]
    I --> K[内核参数设置]
    K --> L[遍历所有输入的keys]
    L --> M{是否为保留键?}
    M -->|是| N[跳过该键]
    M -->|否| O[计算Murmur3Hash]
    O --> P[计算target_digests和桶索引]
    P --> Q[定位到目标Bucket]
    Q --> R[向量化比较digest]
    R --> S{找到匹配的digest?}
    S -->|是| T[原子操作锁定键]
    T --> U{键匹配成功?}
    U -->|是| V[调用ScoreFunctor::update_without_missed更新分数]
    V --> W[解锁键]
    W --> X[标记完成]
    U -->|否| R
    S -->|否| Y{遇到空槽位?}
    Y -->|是| Z[键不存在,跳过]
    Y -->|否| R
    N --> AA{还有更多键?}
    X --> AA
    Z --> AA
    AA -->|是| L
    AA -->|否| BB[NpuCheckError: 检查NPU错误]
    BB --> CC[结束]
    C --> CC
    F --> CC
    J --> CC
```

## 5. 序列图

```mermaid
sequenceDiagram
    participant Client as 调用方
    participant HT as HashTable
    participant Kernel as assign_scores_kernel_with_filter
    participant SF as ScoreFunctor
    participant Bucket as Bucket

    Client->>HT: assign_scores(n, keys, scores, stream, unique_key)
    
    alt n == 0
        HT-->>Client: 直接返回
    else n > 0
        HT->>HT: check_evict_strategy(scores)
        
        alt 淘汰策略检查失败
            HT-->>Client: 抛出异常
        else 检查通过
            HT->>HT: 计算MinBucketCapacityFilter
            
            alt unique_key && bucket_size >= MinBucketCapacityFilter
                HT->>Kernel: ACLRT_LAUNCH_KERNEL(assign_scores_kernel_with_filter)
                
                Note over Kernel: 内核参数: buckets, capacity, bucket_capacity,<br/>dim, keys, scores, n, global_epoch, evict_strategy
                
                loop 对每个线程处理的key
                    Kernel->>Kernel: 获取当前线程负责的kv_idx
                    
                    alt kv_idx >= n
                        Kernel->>Kernel: 返回
                    else kv_idx < n
                        Kernel->>Kernel: 读取keys[kv_idx]
                        
                        alt 是保留键
                            Kernel->>Kernel: continue跳过
                        else 普通键
                            Kernel->>Kernel: Murmur3HashDevice(key)
                            Kernel->>Kernel: 计算bucket索引和key位置
                            Kernel->>Bucket: 定位目标Bucket
                            
                            loop 在桶内搜索
                                Kernel->>Bucket: 读取digests进行向量化比较
                                
                                alt 找到匹配digest
                                    Kernel->>Bucket: AtomicCas锁定键
                                    
                                    alt 键匹配成功
                                        Kernel->>SF: update_without_missed(bucket_keys_ptr, bucket_capacity, key_pos, scores, kv_idx, epoch, cycle)
                                        SF->>Bucket: 根据策略更新score
                                        Bucket-->>SF: 更新完成
                                        SF-->>Kernel: 返回
                                        Kernel->>Bucket: AtomicExch解锁键
                                        Kernel->>Kernel: done = true
                                    end
                                else 遇到空槽位
                                    Kernel->>Kernel: 键不存在, done = true
                                end
                            end
                        end
                    end
                end
                
                Kernel-->>HT: 内核执行完成
                HT->>HT: NpuCheckError()
                HT-->>Client: 返回
            else 不满足条件
                HT-->>Client: 抛出runtime_error
            end
        end
    end
```

## 6. 内核实现详解

### 6.1 assign_scores_kernel_with_filter

该内核是 `assign_scores` 的核心实现，使用 SIMT 编程模型在 NPU 上并行执行。

#### 6.1.1 内核参数

| 参数 | 类型 | 描述 |
|------|------|------|
| `buckets_gm` | `GM_ADDR` | 全局内存中的桶数组地址 |
| `capacity` | `uint64_t` | 哈希表容量 |
| `bucket_capacity` | `uint32_t` | 每个桶的容量 |
| `dim` | `uint32_t` | 向量维度 |
| `keys_gm` | `GM_ADDR` | 输入键数组地址 |
| `scores_gm` | `GM_ADDR` | 输入分数数组地址 |
| `n` | `uint64_t` | 键值对数量 |
| `global_epoch` | `uint64_t` | 全局epoch值 |
| `total_thread_num` | `uint64_t` | 总线程数 |
| `system_cycle` | `uint64_t` | 系统时钟周期 |
| `block_id` | `uint32_t` | 线程块ID |
| `max_bucket_shift` | `uint32_t` | 桶最大值的位移量 |
| `capacity_divisor_magic` | `uint64_t` | 快速除法魔数 |
| `capacity_divisor_shift` | `uint64_t` | 快速除法位移 |

#### 6.1.2 执行流程

1. **线程索引计算**: 每个线程计算其负责的键值对索引
2. **键有效性检查**: 跳过保留键（EMPTY_KEY, RECLAIM_KEY, LOCKED_KEY）
3. **哈希计算**: 使用 Murmur3Hash 计算键的哈希值
4. **Digest生成**: 从哈希值提取 digest 用于快速过滤
5. **桶定位**: 计算目标桶索引和槽位位置
6. **向量化搜索**: 使用 `vcmpeq4` 进行 4 字节并行比较
7. **原子锁定**: 使用 `AtomicCas` 锁定匹配的键
8. **分数更新**: 调用 `ScoreFunctor::update_without_missed` 更新分数
9. **解锁**: 使用 `AtomicExch` 解锁键

### 6.2 ScoreFunctor 策略实现

不同淘汰策略下 `update_without_missed` 的行为：

| 策略 | 分数更新方式 |
|------|-------------|
| kLru | `score = cur_cycle` (当前系统时钟) |
| kLfu | `score += input_scores[key_idx]` (累加频率) |
| kEpochLru | `score = (epoch << 32) \| (cur_cycle >> 20)` |
| kEpochLfu | `score = (epoch << 32) \| min(old_freq + new_freq, 0xFFFFFFFF)` |
| kCustomized | `score = input_scores[key_idx]` (直接替换) |

## 7. 测试用例设计

基于 `test_assign_scores.cpp` 的测试用例设计：

### 7.1 测试用例总览

| 测试用例 | 测试目的 | 预期结果 |
|----------|----------|----------|
| basic_function | 基本功能测试 | 分数成功更新 |
| empty_table | 空表操作测试 | 不崩溃，表大小为0 |
| zero_keys | 边界条件 n=0 | 直接返回，不崩溃 |
| single_key | 单键操作 | 分数成功更新 |
| partial_keys_exist | 部分键存在 | 仅更新存在的键 |
| random_keys | 随机键测试 | 所有键分数正确更新 |
| large_scale | 大规模数据测试 | 性能和正确性验证 |

### 7.2 测试用例详细设计

#### 7.2.1 TC-001: 基本功能测试 (basic_function)

**测试目的**: 验证 `assign_scores` 能正确更新已插入数据的分数

**测试步骤**:
1. 初始化 HashTable，淘汰策略为 kLfu
2. 创建 1024 个连续键值对并插入
3. 生成新分数 = 原分数 + 1000
4. 调用 `assign_scores` 更新分数
5. 使用 `find` 接口查询并验证分数

**预期结果**:
- 所有键都能找到
- 分数已被更新（不等于原始分数）

**代码示例**:
```cpp
// 更新分数为新值
vector<S> new_scores(key_num);
for (size_t i = 0; i < key_num; i++) {
    new_scores[i] = host_scores[i] + 1000;
}
copy_to_device(device_scores, new_scores.data(), key_num);
table.assign_scores(key_num, device_keys, device_scores, stream_);
```

#### 7.2.2 TC-002: 空表测试 (empty_table)

**测试目的**: 验证对空表执行 `assign_scores` 不会导致崩溃

**测试步骤**:
1. 初始化空 HashTable
2. 准备键和分数数据
3. 调用 `assign_scores`
4. 验证表大小仍为 0

**预期结果**:
- 操作不崩溃
- 表大小保持为 0

#### 7.2.3 TC-003: 零键边界测试 (zero_keys)

**测试目的**: 验证 n=0 时的边界处理

**测试步骤**:
1. 初始化 HashTable
2. 调用 `assign_scores(0, nullptr, nullptr, stream_)`
3. 验证操作完成无异常

**预期结果**:
- 函数直接返回
- 无崩溃或异常

#### 7.2.4 TC-004: 单键测试 (single_key)

**测试目的**: 验证单个键的分数更新功能

**测试步骤**:
1. 初始化 HashTable，策略为 kEpochLfu
2. 设置 global_epoch = 1
3. 插入单个键值对 (key=12345, score=100)
4. 更新分数为 99999
5. 查询并验证

**预期结果**:
- 键能够找到
- 分数已更新

#### 7.2.5 TC-005: 部分键存在测试 (partial_keys_exist)

**测试目的**: 验证只有存在的键被更新，不存在的键被忽略

**测试步骤**:
1. 插入 500 个键 (1-500)
2. 尝试更新 1000 个键的分数 (1-1000)
3. 验证只有前 500 个键的分数被更新
4. 验证表大小不变

**预期结果**:
- 表大小保持 500
- 存在的键分数已更新
- 不存在的键被忽略

#### 7.2.6 TC-006: 随机键测试 (random_keys)

**测试目的**: 验证随机键场景下的正确性

**测试步骤**:
1. 生成 2048 个随机键值对
2. 插入所有数据
3. 更新分数为 `原分数 * 2 + 100`
4. 查询验证所有键

**预期结果**:
- 所有键都能找到
- 分数更新正确

#### 7.2.7 TC-007: 大规模数据测试 (large_scale)

**测试目的**: 验证大规模数据场景下的性能和正确性

**测试配置**:
- dim = 32
- key_num = 64K

**测试步骤**:
1. 插入 64K 个键值对
2. 更新所有分数 = 原分数 + 10000
3. 查询验证

**预期结果**:
- 所有键能够找到
- 操作在合理时间内完成

### 7.3 测试夹具类设计

```cpp
class AssignScoresTest : public ::testing::Test {
protected:
    static constexpr size_t hbm_for_values = 1UL << 30;  // 1GB HBM
    static constexpr size_t init_capacity = 128UL * 1024; // 128K 容量
    
    void SetUp() override;    // 初始化环境和流
    void TearDown() override; // 清理流资源
    
    // 辅助方法
    template<typename T> T* alloc_device_mem(size_t count);
    template<typename T> void free_device_mem(T* ptr);
    template<typename T> void copy_to_device(T* dst, const T* src, size_t count);
    template<typename T> void copy_to_host(T* dst, const T* src, size_t count);
    
    aclrtStream stream_ = nullptr;
};
```

### 7.4 测试数据生成

测试使用两种数据生成方式：

1. **连续键生成** (`create_continuous_keys`):
   - 键值从指定起始值连续递增
   - 分数和值按规则生成

2. **随机键生成** (`create_random_keys`):
   - 使用随机数生成器产生键
   - 确保键的唯一性

## 8. 异常处理

### 8.1 支持的异常

| 异常类型 | 触发条件 | 异常信息 |
|----------|----------|----------|
| `std::runtime_error` | `unique_key=false` 或桶容量过小 | "Not support update score when keys are not unique or bucket capacity is smaller than X." |
| 淘汰策略检查失败 | LRU策略时scores非空，或非LRU策略时scores为空 | 由 `check_evict_strategy` 抛出 |

### 8.2 错误检查

- 每次内核执行后调用 `NpuCheckError()` 检查 NPU 错误
- 使用 `aclrtSynchronizeStream` 确保操作完成

## 9. 性能考虑

1. **向量化操作**: 使用 `vcmpeq4` 实现 4 字节并行比较
2. **快速除法**: 预计算除法魔数避免运行时除法
3. **L2缓存优化**: 使用 `__stg` 指令控制缓存行为
4. **原子操作**: 使用 CAS 和 Exchange 保证线程安全

## 10. 限制与约束

1. 当前仅支持 `unique_key = true` 的场景
2. 桶容量必须 >= `sizeof(VecD_Load) / sizeof(D)` (通常为16)
3. 键和分数必须位于 NPU 可访问内存
4. 保留键 (EMPTY_KEY, RECLAIM_KEY, LOCKED_KEY) 不能作为用户键

## 11. 版本历史

| 版本 | 日期 | 描述 |
|------|------|------|
| 1.0 | 2026-01-05 | 初始版本 |
