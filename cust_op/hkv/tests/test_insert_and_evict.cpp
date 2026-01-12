/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "acl/acl.h"
#include "hkv_hashtable.h"
#include "test_util.h"

using namespace std;
using namespace npu::hkv;
using namespace test_util;

using K = uint64_t;
using V = float;
using S = uint64_t;

// 使用Customized淘汰策略，手动控制分数
constexpr int EVICT_STRATEGY = EvictStrategy::kCustomized;

class InsertAndEvictTest : public ::testing::Test {
 public:
  static constexpr size_t DEFAULT_DIM = 8;
  static constexpr size_t DEFAULT_INIT_CAPACITY = 128UL * 1024;
  static constexpr size_t DEFAULT_MAX_BUCKET_SIZE = 128;
  static constexpr size_t DEFAULT_HBM_FOR_VALUES = 1UL << 30;

  void SetUp() override {
    init_env();

    size_t total_mem = 0;
    size_t free_mem = 0;
    ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
              ACL_ERROR_NONE);
    ASSERT_GT(free_mem, DEFAULT_HBM_FOR_VALUES);
  }

  void TearDown() override {}

  // ======== 辅助函数：创建和初始化哈希表 ========
  template <typename TableType>
  void InitTable(TableType& table, size_t dim, size_t init_capacity,
                 size_t hbm_for_values, size_t max_bucket_size = DEFAULT_MAX_BUCKET_SIZE) {
    HashTableOptions options{
        .init_capacity = init_capacity,
        .max_capacity = init_capacity,
        .max_hbm_for_vectors = hbm_for_values,
        .max_bucket_size = max_bucket_size,
        .dim = dim,
        .io_by_cpu = false,
    };
    table.init(options);
  }

  // ======== 辅助函数：设备内存管理 ========
  struct DeviceMemory {
    K* keys = nullptr;
    V* values = nullptr;
    S* scores = nullptr;
    K* evicted_keys = nullptr;
    V* evicted_values = nullptr;
    S* evicted_scores = nullptr;
    uint64_t* evicted_counter = nullptr;
    V** values_ptr = nullptr;
    bool* found = nullptr;
    aclrtStream stream = nullptr;

    void AllocateForInsert(size_t key_num, size_t dim) {
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&keys),
                            key_num * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&values),
                            key_num * dim * sizeof(V), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&scores),
                            key_num * sizeof(S), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&evicted_keys),
                            key_num * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&evicted_values),
                            key_num * dim * sizeof(V), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&evicted_scores),
                            key_num * sizeof(S), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&evicted_counter),
                            sizeof(uint64_t), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);

      // 初始化 evicted_counter 为 0
      ASSERT_EQ(aclrtMemset(evicted_counter, sizeof(uint64_t), 0, sizeof(uint64_t)),
                ACL_ERROR_NONE);

      ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);
    }

    void AllocateForFind(size_t key_num, size_t dim) {
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&keys),
                            key_num * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&values_ptr),
                            key_num * sizeof(V*), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&found),
                            key_num * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&scores),
                            key_num * sizeof(S), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);
      ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&values),
                            key_num * dim * sizeof(V), ACL_MEM_MALLOC_HUGE_FIRST),
                ACL_ERROR_NONE);

      ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);
    }

    ~DeviceMemory() {
      if (keys) aclrtFree(keys);
      if (values) aclrtFree(values);
      if (scores) aclrtFree(scores);
      if (evicted_keys) aclrtFree(evicted_keys);
      if (evicted_values) aclrtFree(evicted_values);
      if (evicted_scores) aclrtFree(evicted_scores);
      if (evicted_counter) aclrtFree(evicted_counter);
      if (values_ptr) aclrtFree(values_ptr);
      if (found) aclrtFree(found);
      if (stream) {
        aclrtSynchronizeStream(stream);
        aclrtDestroyStream(stream);
      }
    }
  };

  // ======== 辅助函数：拷贝数据到设备 ========
  void CopyToDevice(const vector<K>& host_keys,
                    const vector<V>& host_values,
                    const vector<S>& host_scores,
                    DeviceMemory& device_mem,
                    size_t key_num, size_t dim) {
    ASSERT_EQ(aclrtMemcpy(device_mem.keys, key_num * sizeof(K),
                          host_keys.data(), key_num * sizeof(K),
                          ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(device_mem.values, key_num * dim * sizeof(V),
                          host_values.data(), key_num * dim * sizeof(V),
                          ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_ERROR_NONE);
    if (!host_scores.empty()) {
      ASSERT_EQ(aclrtMemcpy(device_mem.scores, key_num * sizeof(S),
                            host_scores.data(), key_num * sizeof(S),
                            ACL_MEMCPY_HOST_TO_DEVICE),
                ACL_ERROR_NONE);
    }
  }

  // ======== 辅助函数：验证插入结果（通过find） ========
  template <typename TableType>
  void VerifyInsertByFind(TableType& table,
                          const vector<K>& host_keys,
                          const vector<V>& expected_values,
                          const vector<S>& expected_scores,
                          size_t key_num, size_t dim,
                          size_t expected_found_num = SIZE_MAX) {
    if (expected_found_num == SIZE_MAX) {
      expected_found_num = key_num;
    }

    DeviceMemory find_mem;
    find_mem.AllocateForFind(key_num, dim);

    // 拷贝keys到设备
    ASSERT_EQ(aclrtMemcpy(find_mem.keys, key_num * sizeof(K),
                          host_keys.data(), key_num * sizeof(K),
                          ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_ERROR_NONE);

    // 调用find
    table.find(key_num, find_mem.keys, find_mem.values_ptr, find_mem.found,
               find_mem.scores, find_mem.stream, true);
    ASSERT_EQ(aclrtSynchronizeStream(find_mem.stream), ACL_ERROR_NONE);

    // 读取结果
    vector<uint8_t> host_found(key_num);
    vector<void*> host_values_ptr(key_num);
    vector<S> host_scores(key_num);

    ASSERT_EQ(aclrtMemcpy(host_found.data(), key_num * sizeof(bool),
                          find_mem.found, key_num * sizeof(bool),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(host_values_ptr.data(), key_num * sizeof(V*),
                          find_mem.values_ptr, key_num * sizeof(V*),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(host_scores.data(), key_num * sizeof(S),
                          find_mem.scores, key_num * sizeof(S),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);

    // 验证找到的数量
    size_t found_num = 0;
    for (size_t i = 0; i < key_num; i++) {
      if (host_found[i]) {
        found_num++;
        ASSERT_NE(host_values_ptr[i], nullptr);

        // 验证values
        vector<V> real_values(dim);
        ASSERT_EQ(aclrtMemcpy(real_values.data(), dim * sizeof(V),
                              host_values_ptr[i], dim * sizeof(V),
                              ACL_MEMCPY_DEVICE_TO_HOST),
                  ACL_ERROR_NONE);

        vector<V> expect_values(expected_values.begin() + i * dim,
                                expected_values.begin() + (i + 1) * dim);
        EXPECT_EQ(expect_values, real_values)
            << "Key " << host_keys[i] << " values mismatch";

        // 验证scores
        if (!expected_scores.empty()) {
          EXPECT_EQ(expected_scores[i], host_scores[i])
              << "Key " << host_keys[i] << " score mismatch";
        }
      }
    }
    EXPECT_EQ(found_num, expected_found_num);
  }

  // ======== 辅助函数：验证淘汰结果 ========
  struct EvictResult {
    vector<K> keys;
    vector<V> values;
    vector<S> scores;
    uint64_t counter;
  };

  EvictResult GetEvictResult(DeviceMemory& device_mem,
                              size_t max_key_num, size_t dim) {
    EvictResult result;

    // 读取淘汰计数器
    EXPECT_EQ(aclrtMemcpy(&result.counter, sizeof(uint64_t),
                          device_mem.evicted_counter, sizeof(uint64_t),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);

    if (result.counter == 0) {
      return result;
    }

    EXPECT_LE(result.counter, max_key_num)
        << "Evicted counter exceeds max";

    // 读取淘汰的keys
    result.keys.resize(result.counter);
    EXPECT_EQ(aclrtMemcpy(result.keys.data(), result.counter * sizeof(K),
                          device_mem.evicted_keys, result.counter * sizeof(K),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);

    // 读取淘汰的values
    result.values.resize(result.counter * dim);
    EXPECT_EQ(aclrtMemcpy(result.values.data(),
                          result.counter * dim * sizeof(V),
                          device_mem.evicted_values,
                          result.counter * dim * sizeof(V),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);

    // 读取淘汰的scores
    result.scores.resize(result.counter);
    EXPECT_EQ(aclrtMemcpy(result.scores.data(), result.counter * sizeof(S),
                          device_mem.evicted_scores, result.counter * sizeof(S),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);

    return result;
  }
};

// 测试用例1: 插入场景 - 正常插入新key
TEST_F(InsertAndEvictTest, BasicInsert_SmallScale) {
  constexpr size_t dim = DEFAULT_DIM;
  constexpr size_t key_num = 1024;
  constexpr size_t init_capacity = DEFAULT_INIT_CAPACITY;

  HashTable<K, V, S, EVICT_STRATEGY> table;
  InitTable(table, dim, init_capacity, DEFAULT_HBM_FOR_VALUES);

  // 准备测试数据
  vector<K> host_keys(key_num);
  vector<V> host_values(key_num * dim);
  vector<S> host_scores(key_num);
  create_random_keys<K, S, V>(dim, host_keys.data(), host_scores.data(),
                              host_values.data(), key_num);

  // 分配设备内存
  DeviceMemory device_mem;
  device_mem.AllocateForInsert(key_num, dim);

  // 拷贝数据到设备
  CopyToDevice(host_keys, host_values, host_scores, device_mem, key_num, dim);

  // 调用 insert_and_evict
  table.insert_and_evict(key_num, device_mem.keys, device_mem.values,
                         device_mem.scores, device_mem.evicted_keys,
                         device_mem.evicted_values, device_mem.evicted_scores,
                         device_mem.evicted_counter, device_mem.stream,
                         true, false);
  ASSERT_EQ(aclrtSynchronizeStream(device_mem.stream), ACL_ERROR_NONE);

  // 验证：没有淘汰发生
  auto evict_result = GetEvictResult(device_mem, key_num, dim);
  EXPECT_EQ(evict_result.counter, 0) << "No eviction should happen";

  // 验证：通过find检查所有keys都正确插入
  VerifyInsertByFind(table, host_keys, host_values, host_scores,
                     key_num, dim, key_num);
}

// 测试用例2: Assign场景 - 更新已存在的key
TEST_F(InsertAndEvictTest, UpdateExisting_VerifyNewValues) {
  constexpr size_t dim = DEFAULT_DIM;
  constexpr size_t key_num = 512;
  constexpr size_t init_capacity = DEFAULT_INIT_CAPACITY;

  HashTable<K, V, S, EVICT_STRATEGY> table;
  InitTable(table, dim, init_capacity, DEFAULT_HBM_FOR_VALUES);

  // 第一次插入：原始数据
  vector<K> host_keys(key_num);
  vector<V> host_values_old(key_num * dim);
  vector<S> host_scores_old(key_num);
  create_random_keys<K, S, V>(dim, host_keys.data(), host_scores_old.data(),
                              host_values_old.data(), key_num);

  DeviceMemory device_mem1;
  device_mem1.AllocateForInsert(key_num, dim);
  CopyToDevice(host_keys, host_values_old, host_scores_old,
               device_mem1, key_num, dim);

  table.insert_and_evict(key_num, device_mem1.keys, device_mem1.values,
                         device_mem1.scores, device_mem1.evicted_keys,
                         device_mem1.evicted_values, device_mem1.evicted_scores,
                         device_mem1.evicted_counter, device_mem1.stream,
                         true, false);
  ASSERT_EQ(aclrtSynchronizeStream(device_mem1.stream), ACL_ERROR_NONE);

  // 验证第一次插入成功
  auto evict_result1 = GetEvictResult(device_mem1, key_num, dim);
  EXPECT_EQ(evict_result1.counter, 0);

  // 第二次插入：相同keys，新的values和scores
  vector<V> host_values_new(key_num * dim);
  vector<S> host_scores_new(key_num);
  for (size_t i = 0; i < key_num; i++) {
    host_scores_new[i] = host_scores_old[i] + 1000;  // 新分数
    for (size_t j = 0; j < dim; j++) {
      host_values_new[i * dim + j] = host_values_old[i * dim + j] + 100.0f;  // 新值
    }
  }

  DeviceMemory device_mem2;
  device_mem2.AllocateForInsert(key_num, dim);
  CopyToDevice(host_keys, host_values_new, host_scores_new,
               device_mem2, key_num, dim);

  table.insert_and_evict(key_num, device_mem2.keys, device_mem2.values,
                         device_mem2.scores, device_mem2.evicted_keys,
                         device_mem2.evicted_values, device_mem2.evicted_scores,
                         device_mem2.evicted_counter, device_mem2.stream,
                         true, false);
  ASSERT_EQ(aclrtSynchronizeStream(device_mem2.stream), ACL_ERROR_NONE);

  // 验证：没有淘汰（因为是更新已存在的key）
  auto evict_result2 = GetEvictResult(device_mem2, key_num, dim);
  EXPECT_EQ(evict_result2.counter, 0) << "Update should not evict";

  // 验证：通过find检查所有keys的values和scores都更新为新值
  VerifyInsertByFind(table, host_keys, host_values_new, host_scores_new,
                     key_num, dim, key_num);
}

// 测试用例3: 淘汰场景 - 满桶全部淘汰
TEST_F(InsertAndEvictTest, EvictAllLowScoreKeys) {
  constexpr size_t dim = DEFAULT_DIM;
  constexpr size_t bucket_size = 128;
  constexpr size_t bucket_idx = 0;
  constexpr size_t init_capacity = bucket_size * 4;  // 4个桶
  constexpr size_t freq_range = 1000;

  HashTable<K, V, S, EVICT_STRATEGY> table;
  InitTable(table, dim, init_capacity, DEFAULT_HBM_FOR_VALUES, bucket_size);

  // 第一步：填满一个桶（bucket_idx=0），使用低分数 [0, 127]
  vector<K> host_keys_low(bucket_size);
  vector<V> host_values_low(bucket_size * dim);
  vector<S> host_scores_low(bucket_size);
  K first_batch_min = 1;
  K first_batch_max = 10000000;
  
  create_keys_in_one_buckets_lfu<K, S, V, DEFAULT_DIM>(
      host_keys_low.data(), host_scores_low.data(), host_values_low.data(),
      bucket_size, init_capacity, bucket_size, bucket_idx,
      first_batch_min, first_batch_max, freq_range);

  // 手动设置第一批为低分数 [0, 127]
  for (size_t i = 0; i < bucket_size; i++) {
    host_scores_low[i] = i;  // 分数 [0, 1, 2, ..., 127]
  }

  DeviceMemory device_mem1;
  device_mem1.AllocateForInsert(bucket_size, dim);
  CopyToDevice(host_keys_low, host_values_low, host_scores_low,
               device_mem1, bucket_size, dim);

  table.insert_and_evict(bucket_size, device_mem1.keys, device_mem1.values,
                         device_mem1.scores, device_mem1.evicted_keys,
                         device_mem1.evicted_values, device_mem1.evicted_scores,
                         device_mem1.evicted_counter, device_mem1.stream,
                         true, false);
  ASSERT_EQ(aclrtSynchronizeStream(device_mem1.stream), ACL_ERROR_NONE);

  // 验证第一次插入无淘汰
  auto evict_result1 = GetEvictResult(device_mem1, bucket_size, dim);
  EXPECT_EQ(evict_result1.counter, 0) << "First insert should not evict";

  // 第二步：插入128个新的高分keys，替换掉全部低分keys
  size_t new_key_num = bucket_size;  // 与第一批相同数量
  vector<K> host_keys_high(new_key_num);
  vector<V> host_values_high(new_key_num * dim);
  vector<S> host_scores_high(new_key_num);

  // 生成新keys（key范围完全不重叠）
  K second_batch_min = 100000000;
  K second_batch_max = 200000000;
  
  create_keys_in_one_buckets_lfu<K, S, V, DEFAULT_DIM>(
      host_keys_high.data(), host_scores_high.data(), host_values_high.data(),
      new_key_num, init_capacity, bucket_size, bucket_idx,
      second_batch_min, second_batch_max, freq_range);

  // 手动设置高分数 [500, 627]，确保高于第一批
  for (size_t i = 0; i < new_key_num; i++) {
    host_scores_high[i] = 500 + i;  // [500, 501, ..., 627]
  }

  DeviceMemory device_mem2;
  device_mem2.AllocateForInsert(new_key_num, dim);
  CopyToDevice(host_keys_high, host_values_high, host_scores_high,
               device_mem2, new_key_num, dim);

  table.insert_and_evict(new_key_num, device_mem2.keys, device_mem2.values,
                         device_mem2.scores, device_mem2.evicted_keys,
                         device_mem2.evicted_values, device_mem2.evicted_scores,
                         device_mem2.evicted_counter, device_mem2.stream,
                         true, false);
  ASSERT_EQ(aclrtSynchronizeStream(device_mem2.stream), ACL_ERROR_NONE);

  // 验证：所有第一批的keys都被淘汰
  auto evict_result2 = GetEvictResult(device_mem2, new_key_num, dim);
  EXPECT_EQ(evict_result2.counter, bucket_size) 
      << "Should evict all " << bucket_size << " old keys";

  // 验证：所有被淘汰的keys都来自第一批
  unordered_set<K> first_batch_keys(host_keys_low.begin(), host_keys_low.end());
  for (size_t i = 0; i < evict_result2.counter; i++) {
    K evicted_key = evict_result2.keys[i];
    EXPECT_TRUE(first_batch_keys.find(evicted_key) != first_batch_keys.end())
        << "Evicted key " << evicted_key << " should be from first batch";
  }

  // 验证：所有被淘汰的分数都是低分 [0, 127]
  for (size_t i = 0; i < evict_result2.counter; i++) {
    EXPECT_LT(evict_result2.scores[i], 128)
        << "Evicted score " << evict_result2.scores[i] << " should be low";
  }

  // 验证：被淘汰的keys对应的values正确
  unordered_map<K, vector<V>> original_values_map;
  for (size_t i = 0; i < bucket_size; i++) {
    vector<V> values_vec(host_values_low.begin() + i * dim,
                         host_values_low.begin() + (i + 1) * dim);
    original_values_map[host_keys_low[i]] = values_vec;
  }

  for (size_t i = 0; i < evict_result2.counter; i++) {
    K evicted_key = evict_result2.keys[i];
    ASSERT_TRUE(original_values_map.find(evicted_key) != original_values_map.end())
        << "Evicted key " << evicted_key << " not found in original map";
    
    vector<V> expected_values = original_values_map[evicted_key];
    vector<V> actual_values(evict_result2.values.begin() + i * dim,
                            evict_result2.values.begin() + (i + 1) * dim);
    EXPECT_EQ(expected_values, actual_values)
        << "Evicted values for key " << evicted_key << " mismatch";
  }

  // 验证：新插入的所有高分keys都在表中
  VerifyInsertByFind(table, host_keys_high, host_values_high, host_scores_high,
                     new_key_num, dim, new_key_num);
}

// 测试用例4: 边界测试 - 空插入
TEST_F(InsertAndEvictTest, BoundaryTest_EmptyInsert) {
  constexpr size_t dim = DEFAULT_DIM;
  constexpr size_t key_num = 0;

  HashTable<K, V, S, EVICT_STRATEGY> table;
  InitTable(table, dim, DEFAULT_INIT_CAPACITY, DEFAULT_HBM_FOR_VALUES);

  K* device_keys = nullptr;
  V* device_values = nullptr;
  S* device_scores = nullptr;
  K* device_evicted_keys = nullptr;
  V* device_evicted_values = nullptr;
  S* device_evicted_scores = nullptr;
  uint64_t* device_evicted_counter = nullptr;

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 调用 insert_and_evict，n=0 应该直接返回
  table.insert_and_evict(key_num, device_keys, device_values, device_scores,
                         device_evicted_keys, device_evicted_values,
                         device_evicted_scores, device_evicted_counter,
                         stream, true, false);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  ASSERT_EQ(aclrtDestroyStream(stream), ACL_ERROR_NONE);

  // 验证：函数正常返回，无崩溃
  SUCCEED();
}

// 测试用例5: 大规模插入测试
TEST_F(InsertAndEvictTest, LargeScale_Insert) {
  constexpr size_t dim = DEFAULT_DIM;
  constexpr size_t key_num = 64 * 1024;
  constexpr size_t init_capacity = DEFAULT_INIT_CAPACITY;

  HashTable<K, V, S, EVICT_STRATEGY> table;
  InitTable(table, dim, init_capacity, DEFAULT_HBM_FOR_VALUES);

  vector<K> host_keys(key_num);
  vector<V> host_values(key_num * dim);
  vector<S> host_scores(key_num);
  create_random_keys<K, S, V>(dim, host_keys.data(), host_scores.data(),
                              host_values.data(), key_num);

  DeviceMemory device_mem;
  device_mem.AllocateForInsert(key_num, dim);
  CopyToDevice(host_keys, host_values, host_scores, device_mem, key_num, dim);

  table.insert_and_evict(key_num, device_mem.keys, device_mem.values,
                         device_mem.scores, device_mem.evicted_keys,
                         device_mem.evicted_values, device_mem.evicted_scores,
                         device_mem.evicted_counter, device_mem.stream,
                         true, false);
  ASSERT_EQ(aclrtSynchronizeStream(device_mem.stream), ACL_ERROR_NONE);

  // 验证：大规模插入成功
  auto evict_result = GetEvictResult(device_mem, key_num, dim);
  EXPECT_GE(evict_result.counter, 0);  // 可能有淘汰也可能没有

  // 验证所有 keys
  VerifyInsertByFind(table, host_keys, host_values, host_scores,
                     key_num, dim, key_num);
}

// 测试用例6: 用 size_type insert_and_evict
// 1) 首次插入：返回淘汰数为0，find验证(K,V,S)正确
// 2) 二次插入相同keys：返回淘汰数为0，find验证(V,S)已更新
TEST_F(InsertAndEvictTest, InsertAndEvict_ReturnSizeType_InsertAndUpdate) {
  constexpr size_t dim = DEFAULT_DIM;
  constexpr size_t key_num = 512;
  constexpr size_t init_capacity = DEFAULT_INIT_CAPACITY;

  HashTable<K, V, S, EVICT_STRATEGY> table;
  InitTable(table, dim, init_capacity, DEFAULT_HBM_FOR_VALUES);

  // 第一轮：插入新key
  vector<K> host_keys(key_num);
  vector<V> host_values_old(key_num * dim);
  vector<S> host_scores_old(key_num);
  create_random_keys<K, S, V>(dim, host_keys.data(), host_scores_old.data(),
                              host_values_old.data(), key_num);

  DeviceMemory device_mem;
  device_mem.AllocateForInsert(key_num, dim);
  CopyToDevice(host_keys, host_values_old, host_scores_old, device_mem, key_num, dim);

  // size_type 版本：直接返回淘汰数量（内部会做同步）
  size_t evicted_count1 = table.insert_and_evict(
      key_num, device_mem.keys, device_mem.values, device_mem.scores,
      device_mem.evicted_keys, device_mem.evicted_values, device_mem.evicted_scores,
      device_mem.stream, true, false);
  EXPECT_EQ(evicted_count1, 0) << "First insert should not evict";

  // find验证首轮插入(K,V,S)
  VerifyInsertByFind(table, host_keys, host_values_old, host_scores_old,
                     key_num, dim, key_num);

  // 第二轮：相同keys，更新values和scores
  vector<V> host_values_new(key_num * dim);
  vector<S> host_scores_new(key_num);
  for (size_t i = 0; i < key_num; i++) {
    host_scores_new[i] = host_scores_old[i] + 1000;
    for (size_t j = 0; j < dim; j++) {
      host_values_new[i * dim + j] = host_values_old[i * dim + j] + 100.0f;
    }
  }

  // 复用同一块设备输入buffer，写入第二轮数据
  ASSERT_EQ(aclrtMemcpy(device_mem.keys, key_num * sizeof(K),
                        host_keys.data(), key_num * sizeof(K),
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_mem.values, key_num * dim * sizeof(V),
                        host_values_new.data(), key_num * dim * sizeof(V),
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_mem.scores, key_num * sizeof(S),
                        host_scores_new.data(), key_num * sizeof(S),
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  size_t evicted_count2 = table.insert_and_evict(
      key_num, device_mem.keys, device_mem.values, device_mem.scores,
      device_mem.evicted_keys, device_mem.evicted_values, device_mem.evicted_scores,
      device_mem.stream, true, false);
  EXPECT_EQ(evicted_count2, 0) << "Update existing keys should not evict";

  // find验证二轮更新后的(V,S)
  VerifyInsertByFind(table, host_keys, host_values_new, host_scores_new,
                     key_num, dim, key_num);
}
