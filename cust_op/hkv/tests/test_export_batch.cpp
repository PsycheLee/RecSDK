/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
#include <memory>
#include <unordered_map>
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

template <typename K, typename V, typename S>
void test_export_batch_basic(int key_num_in = 1024) {
  // 1. 初始化
  init_env();

  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  constexpr size_t dim = 8;
  size_t key_num = 1UL * key_num_in;
  constexpr size_t init_capacity = 128UL * 1024;

  size_t each_key_size = sizeof(K);
  size_t each_score_size = sizeof(S);
  size_t each_value_size = sizeof(V);

  // 2. 建表
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = dim,
      .io_by_cpu = false,
  };
  using Table = HashTable<K, V>;

  Table table;
  table.init(options);

  vector<K> host_keys(key_num, 0);
  vector<V> host_values(key_num * dim, 0);

  // 3.2 申请hbm内存
  K* device_keys = nullptr;
  V* device_values = nullptr;
  V** device_values_ptr = nullptr;
  bool* device_found = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                        key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_values),
                  key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_values_ptr),
                        key_num * sizeof(V*), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_found),
                        key_num * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 4. 插值
  // 4.1 生产连续值
  create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr, host_values.data(),
                                       key_num);
  ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
                        key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
                        host_values.data(), key_num * each_value_size * dim,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  // 4.2 插值
  table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 4.3 导出
  //  注意: export_batch
  //  的第一个参数表示扫描的槽（slot）数量而不是预期导出条数。
  //  为保证能导出表中所有键，使用 table.capacity() 作为扫描长度 (scan_len)。
  const size_t scan_len = table.capacity();
  K* device_export_keys = nullptr;
  V* device_export_values = nullptr;
  S* device_export_scores = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                        scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                  scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
                        scan_len * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_keys, scan_len * each_key_size, 0,
                        scan_len * each_key_size),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_values, scan_len * each_value_size * dim,
                        0, scan_len * each_value_size * dim),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_scores, scan_len * each_score_size, 0,
                        scan_len * each_score_size),
            ACL_ERROR_NONE);
  size_t* device_export_count = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
                        sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
            ACL_ERROR_NONE);
  // 使用 scan_len 作为要扫描的槽数量，保证覆盖整个表
  table.export_batch(scan_len, 0, device_export_count, device_export_keys,
                     device_export_values, device_export_scores, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
  // 读取并验证 export_batch 的输出（先把设备数据拷回 host）
  size_t host_export_count = 0;
  ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
                        sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_ERROR_NONE);

  // 导出条目数应该等于我们请求的 key_num
  ASSERT_EQ(host_export_count, key_num);

  std::vector<K> host_export_keys(host_export_count);
  std::vector<V> host_export_values(host_export_count * dim);
  std::vector<S> host_export_scores(host_export_count);

  if (host_export_count > 0) {
    ASSERT_EQ(
        aclrtMemcpy(host_export_keys.data(), host_export_count * sizeof(K),
                    device_export_keys, host_export_count * sizeof(K),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);

    ASSERT_EQ(
        aclrtMemcpy(host_export_values.data(),
                    host_export_count * dim * sizeof(V), device_export_values,
                    host_export_count * dim * sizeof(V),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);

    ASSERT_EQ(
        aclrtMemcpy(host_export_scores.data(), host_export_count * sizeof(S),
                    device_export_scores, host_export_count * sizeof(S),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);
  }

  // 构建 map: key -> vector
  std::unordered_map<K, std::vector<V>> export_map;
  export_map.reserve(host_export_count * 2);
  for (size_t i = 0; i < host_export_count; ++i) {
    std::vector<V> vec(dim);
    std::copy(host_export_values.begin() + i * dim,
              host_export_values.begin() + (i + 1) * dim, vec.begin());
    export_map.emplace(host_export_keys[i], std::move(vec));
  }

  // 验证每个插入的 key 是否存在于导出结果中且向量相等
  size_t matched = 0;
  for (size_t i = 0; i < key_num; ++i) {
    K expect_k = host_keys[i];
    auto it = export_map.find(expect_k);
    if (it == export_map.end()) {
      ADD_FAILURE() << "Exported keys do not contain expected key: "
                    << expect_k;
      continue;
    }
    std::vector<V> expect_vec(host_values.begin() + i * dim,
                              host_values.begin() + i * dim + dim);
    EXPECT_EQ(it->second, expect_vec) << "Values mismatch for key " << expect_k;
    ++matched;
  }
  EXPECT_EQ(matched, host_export_count);

  // 释放设备导出缓冲
  ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);

  ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values_ptr), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_found), ACL_ERROR_NONE);
}

template <typename K, typename V, typename S>
void test_export_batch_basic_2(int key_num_in = 1024) {
  // 1. 初始化
  init_env();

  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  constexpr size_t dim = 16;
  size_t key_num = 1UL * key_num_in;
  constexpr size_t init_capacity = 128UL * 1024;

  size_t each_key_size = sizeof(K);
  size_t each_score_size = sizeof(S);
  size_t each_value_size = sizeof(V);

  // 2. 建表
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = dim,
      .io_by_cpu = false,
  };
  using Table = HashTable<K, V>;

  Table table;
  table.init(options);

  vector<K> host_keys(key_num, 0);
  vector<V> host_values(key_num * dim, 0);

  // 3.2 申请hbm内存
  K* device_keys = nullptr;
  V* device_values = nullptr;
  V** device_values_ptr = nullptr;
  bool* device_found = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                        key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_values),
                  key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_values_ptr),
                        key_num * sizeof(V*), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_found),
                        key_num * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 4. 插值
  // 4.1 生产连续值
  create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr, host_values.data(),
                                       key_num);
  ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
                        key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
                        host_values.data(), key_num * each_value_size * dim,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  // 4.2 插值
  table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 4.3 导出
  //  注意: export_batch
  //  的第一个参数表示扫描的槽（slot）数量而不是预期导出条数。
  //  为保证能导出表中所有键，使用 table.capacity() 作为扫描长度 (scan_len)。
  const size_t scan_len = table.capacity();
  K* device_export_keys = nullptr;
  V* device_export_values = nullptr;
  S* device_export_scores = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                        scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                  scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
                        scan_len * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_keys, scan_len * each_key_size, 0,
                        scan_len * each_key_size),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_values, scan_len * each_value_size * dim,
                        0, scan_len * each_value_size * dim),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_scores, scan_len * each_score_size, 0,
                        scan_len * each_score_size),
            ACL_ERROR_NONE);
  size_t* device_export_count = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
                        sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
            ACL_ERROR_NONE);
  // 使用 scan_len 作为要扫描的槽数量，保证覆盖整个表
  table.export_batch(scan_len, 0, device_export_count, device_export_keys,
                     device_export_values, device_export_scores, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
  // 读取并验证 export_batch 的输出（先把设备数据拷回 host）
  size_t host_export_count = 0;
  ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
                        sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_ERROR_NONE);

  // 导出条目数应该等于我们请求的 key_num
  ASSERT_EQ(host_export_count, key_num);

  std::vector<K> host_export_keys(host_export_count);
  std::vector<V> host_export_values(host_export_count * dim);
  std::vector<S> host_export_scores(host_export_count);

  if (host_export_count > 0) {
    ASSERT_EQ(
        aclrtMemcpy(host_export_keys.data(), host_export_count * sizeof(K),
                    device_export_keys, host_export_count * sizeof(K),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);

    ASSERT_EQ(
        aclrtMemcpy(host_export_values.data(),
                    host_export_count * dim * sizeof(V), device_export_values,
                    host_export_count * dim * sizeof(V),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);

    ASSERT_EQ(
        aclrtMemcpy(host_export_scores.data(), host_export_count * sizeof(S),
                    device_export_scores, host_export_count * sizeof(S),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);
  }

  // 构建 map: key -> vector
  std::unordered_map<K, std::vector<V>> export_map;
  export_map.reserve(host_export_count * 2);
  for (size_t i = 0; i < host_export_count; ++i) {
    std::vector<V> vec(dim);
    std::copy(host_export_values.begin() + i * dim,
              host_export_values.begin() + (i + 1) * dim, vec.begin());
    export_map.emplace(host_export_keys[i], std::move(vec));
  }

  // 验证每个插入的 key 是否存在于导出结果中且向量相等
  size_t matched = 0;
  for (size_t i = 0; i < key_num; ++i) {
    K expect_k = host_keys[i];
    auto it = export_map.find(expect_k);
    if (it == export_map.end()) {
      ADD_FAILURE() << "Exported keys do not contain expected key: "
                    << expect_k;
      continue;
    }
    std::vector<V> expect_vec(host_values.begin() + i * dim,
                              host_values.begin() + i * dim + dim);
    EXPECT_EQ(it->second, expect_vec) << "Values mismatch for key " << expect_k;
    ++matched;
  }
  EXPECT_EQ(matched, host_export_count);

  // 释放设备导出缓冲
  ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);

  ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values_ptr), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_found), ACL_ERROR_NONE);
}

// 测试从中间位置开始导出部分键值对
template <typename K, typename V, typename S>
void test_export_batch_partial(int key_num_in = 1024) {
  // 1. 初始化
  init_env();

  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  constexpr size_t dim = 8;
  size_t key_num = 1UL * key_num_in;
  constexpr size_t init_capacity = 128UL * 1024;

  size_t each_key_size = sizeof(K);
  size_t each_score_size = sizeof(S);
  size_t each_value_size = sizeof(V);

  // 2. 建表
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = dim,
      .io_by_cpu = false,
  };
  using Table = HashTable<K, V>;

  Table table;
  table.init(options);

  vector<K> host_keys(key_num, 0);
  vector<V> host_values(key_num * dim, 0);

  // 3. 申请hbm内存
  K* device_keys = nullptr;
  V* device_values = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                        key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_values),
                  key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 4. 插值
  create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr, host_values.data(),
                                       key_num);
  ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
                        key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
                        host_values.data(), key_num * each_value_size * dim,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 5. 部分导出测试
  const size_t export_size = key_num / 2;
  const size_t offset = key_num / 4;
  const size_t scan_len = export_size + offset;
  
  K* device_export_keys = nullptr;
  V* device_export_values = nullptr;
  S* device_export_scores = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                        scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                  scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
                        scan_len * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_keys, scan_len * each_key_size, 0,
                        scan_len * each_key_size),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_values, scan_len * each_value_size * dim,
                        0, scan_len * each_value_size * dim),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_scores, scan_len * each_score_size, 0,
                        scan_len * each_score_size),
            ACL_ERROR_NONE);
  size_t* device_export_count = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
                        sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
            ACL_ERROR_NONE);
  
  // 使用偏移量和部分导出大小
  table.export_batch(export_size, offset, device_export_count, device_export_keys,
                     device_export_values, device_export_scores, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
  
  // 验证导出结果
  size_t host_export_count = 0;
  ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
                        sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_ERROR_NONE);

  // 导出条目数应该等于请求的导出大小
  ASSERT_EQ(host_export_count, export_size);

  std::vector<K> host_export_keys(host_export_count);
  std::vector<V> host_export_values(host_export_count * dim);
  
  if (host_export_count > 0) {
    ASSERT_EQ(
        aclrtMemcpy(host_export_keys.data(), host_export_count * sizeof(K),
                    device_export_keys, host_export_count * sizeof(K),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);

    ASSERT_EQ(
        aclrtMemcpy(host_export_values.data(),
                    host_export_count * dim * sizeof(V), device_export_values,
                    host_export_count * dim * sizeof(V),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);
  }

  // 验证导出的键值对是否是从偏移量开始的连续键
  for (size_t i = 0; i < host_export_count; ++i) {
    K expected_key = host_keys[offset + i];
    ASSERT_EQ(host_export_keys[i], expected_key) << "Exported key mismatch at index " << i;
    
    std::vector<V> expected_values(host_values.begin() + (offset + i) * dim,
                                  host_values.begin() + (offset + i + 1) * dim);
    std::vector<V> actual_values(host_export_values.begin() + i * dim,
                                host_export_values.begin() + (i + 1) * dim);
    ASSERT_EQ(actual_values, expected_values) << "Exported values mismatch for key " << expected_key;
  }

  // 释放设备内存
  ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
}

// 测试不同偏移量的导出功能
template <typename K, typename V, typename S>
void test_export_batch_offset(int key_num_in = 1024) {
  // 1. 初始化
  init_env();

  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  constexpr size_t dim = 8;
  size_t key_num = 1UL * key_num_in;
  constexpr size_t init_capacity = 128UL * 1024;

  size_t each_key_size = sizeof(K);
  size_t each_score_size = sizeof(S);
  size_t each_value_size = sizeof(V);

  // 2. 建表
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = dim,
      .io_by_cpu = false,
  };
  using Table = HashTable<K, V>;

  Table table;
  table.init(options);

  vector<K> host_keys(key_num, 0);
  vector<V> host_values(key_num * dim, 0);

  // 3. 申请hbm内存
  K* device_keys = nullptr;
  V* device_values = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                        key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_values),
                  key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 4. 插值
  create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr, host_values.data(),
                                       key_num);
  ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
                        key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
                        host_values.data(), key_num * each_value_size * dim,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 5. 测试不同偏移量
  const size_t export_size = 100;
  const std::vector<size_t> offsets = {0, key_num / 4, key_num / 2, key_num - export_size};
  
  for (size_t offset : offsets) {
    K* device_export_keys = nullptr;
    V* device_export_values = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                          export_size * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
              ACL_ERROR_NONE);
    ASSERT_EQ(
        aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                    export_size * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
        ACL_ERROR_NONE);
    
    size_t* device_export_count = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
                          sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
              ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
              ACL_ERROR_NONE);
    
    // 执行导出
    table.export_batch(export_size, offset, device_export_count, device_export_keys,
                       device_export_values, nullptr, stream);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
    
    // 验证结果
    size_t host_export_count = 0;
    ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
                          sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);
    
    ASSERT_EQ(host_export_count, export_size);
    
    std::vector<K> host_export_keys(host_export_count);
    std::vector<V> host_export_values(host_export_count * dim);
    
    ASSERT_EQ(
        aclrtMemcpy(host_export_keys.data(), host_export_count * sizeof(K),
                    device_export_keys, host_export_count * sizeof(K),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);
    
    ASSERT_EQ(
        aclrtMemcpy(host_export_values.data(),
                    host_export_count * dim * sizeof(V), device_export_values,
                    host_export_count * dim * sizeof(V),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);
    
    // 验证导出的键值对是否正确
    for (size_t i = 0; i < host_export_count; ++i) {
      K expected_key = host_keys[offset + i];
      ASSERT_EQ(host_export_keys[i], expected_key) << "Exported key mismatch at offset " << offset << ", index " << i;
      
      std::vector<V> expected_values(host_values.begin() + (offset + i) * dim,
                                    host_values.begin() + (offset + i + 1) * dim);
      std::vector<V> actual_values(host_export_values.begin() + i * dim,
                                  host_export_values.begin() + (i + 1) * dim);
      ASSERT_EQ(actual_values, expected_values) << "Exported values mismatch for key " << expected_key;
    }
    
    // 释放设备内存
    ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
  }

  // 释放设备内存
  ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
}

// 测试空表导出
template <typename K, typename V, typename S>
void test_export_batch_empty() {
  // 1. 初始化
  init_env();

  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  constexpr size_t dim = 8;
  constexpr size_t init_capacity = 128UL * 1024;

  size_t each_key_size = sizeof(K);
  size_t each_score_size = sizeof(S);
  size_t each_value_size = sizeof(V);

  // 2. 建表（不插入任何数据）
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = dim,
      .io_by_cpu = false,
  };
  using Table = HashTable<K, V>;

  Table table;
  table.init(options);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 3. 尝试导出空表
  const size_t export_size = 100;
  K* device_export_keys = nullptr;
  V* device_export_values = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                        export_size * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                  export_size * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  
  size_t* device_export_count = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
                        sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
            ACL_ERROR_NONE);
  
  // 执行导出
  table.export_batch(export_size, 0, device_export_count, device_export_keys,
                     device_export_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
  
  // 验证结果：导出计数应为0
  size_t host_export_count = 0;
  ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
                        sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_ERROR_NONE);
  
  ASSERT_EQ(host_export_count, 0);
  
  // 释放设备内存
  ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
}

// 测试第二个重载版本的export_batch函数
template <typename K, typename V, typename S>
void test_export_batch_overload(int key_num_in = 1024) {
  // 1. 初始化
  init_env();

  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  constexpr size_t dim = 8;
  size_t key_num = 1UL * key_num_in;
  constexpr size_t init_capacity = 128UL * 1024;

  size_t each_key_size = sizeof(K);
  size_t each_score_size = sizeof(S);
  size_t each_value_size = sizeof(V);

  // 2. 建表
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = dim,
      .io_by_cpu = false,
  };
  using Table = HashTable<K, V>;

  Table table;
  table.init(options);

  vector<K> host_keys(key_num, 0);
  vector<V> host_values(key_num * dim, 0);

  // 3. 申请hbm内存
  K* device_keys = nullptr;
  V* device_values = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                        key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_values),
                  key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  // 4. 插值
  create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr, host_values.data(),
                                       key_num);
  ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
                        key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
                        host_values.data(), key_num * each_value_size * dim,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 5. 测试第二个重载版本（返回导出数量）
  const size_t export_size = key_num;
  const size_t scan_len = table.capacity();
  
  K* device_export_keys = nullptr;
  V* device_export_values = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                        scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                  scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  
  // 执行导出（使用第二个重载版本）
  size_t export_count = table.export_batch(scan_len, 0, device_export_keys,
                                         device_export_values, nullptr, stream);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
  
  // 验证结果
  ASSERT_EQ(export_count, key_num);
  
  std::vector<K> host_export_keys(export_count);
  std::vector<V> host_export_values(export_count * dim);
  
  ASSERT_EQ(
      aclrtMemcpy(host_export_keys.data(), export_count * sizeof(K),
                  device_export_keys, export_count * sizeof(K),
                  ACL_MEMCPY_DEVICE_TO_HOST),
      ACL_ERROR_NONE);
  
  ASSERT_EQ(
      aclrtMemcpy(host_export_values.data(),
                  export_count * dim * sizeof(V), device_export_values,
                  export_count * dim * sizeof(V),
                  ACL_MEMCPY_DEVICE_TO_HOST),
      ACL_ERROR_NONE);
  
  // 构建map以便快速查找
  std::unordered_map<K, std::vector<V>> export_map;
  export_map.reserve(export_count);
  for (size_t i = 0; i < export_count; ++i) {
    std::vector<V> vec(dim);
    std::copy(host_export_values.begin() + i * dim,
              host_export_values.begin() + (i + 1) * dim, vec.begin());
    export_map.emplace(host_export_keys[i], std::move(vec));
  }
  
  // 验证所有插入的键都被导出
  for (size_t i = 0; i < key_num; ++i) {
    K key = host_keys[i];
    auto it = export_map.find(key);
    ASSERT_NE(it, export_map.end()) << "Key " << key << " not found in export results";
    
    std::vector<V> expected_values(host_values.begin() + i * dim,
                                  host_values.begin() + (i + 1) * dim);
    ASSERT_EQ(it->second, expected_values) << "Values mismatch for key " << key;
  }

  // 释放设备内存
  ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
}

TEST(test_export_batch, test_export) {
  test_export_batch_basic<uint64_t, float, uint64_t>(1 * 1024);
  test_export_batch_basic<uint64_t, double, uint64_t>(1 * 1024);
  test_export_batch_basic<int64_t, uint16_t, uint64_t>(1 * 1024);
  test_export_batch_basic<int64_t, uint8_t, uint64_t>(1 * 1024);

  test_export_batch_basic<uint64_t, float, uint64_t>(32 * 1024);
  test_export_batch_basic<uint64_t, double, uint64_t>(32 * 1024);
  test_export_batch_basic<int64_t, uint16_t, uint64_t>(32 * 1024);
  test_export_batch_basic<int64_t, uint8_t, uint64_t>(32 * 1024);

  test_export_batch_basic<uint64_t, float, uint64_t>(64 * 1024);
  test_export_batch_basic<uint64_t, double, uint64_t>(64 * 1024);
  test_export_batch_basic<int64_t, uint16_t, uint64_t>(64 * 1024);
  test_export_batch_basic<int64_t, uint8_t, uint64_t>(64 * 1024);

  test_export_batch_basic_2<uint64_t, float, uint64_t>(1 * 1024);
  test_export_batch_basic_2<uint64_t, double, uint64_t>(1 * 1024);
  test_export_batch_basic_2<int64_t, uint16_t, uint64_t>(1 * 1024);
  test_export_batch_basic_2<int64_t, uint8_t, uint64_t>(1 * 1024);

  test_export_batch_basic_2<uint64_t, float, uint64_t>(32 * 1024);
  test_export_batch_basic_2<uint64_t, double, uint64_t>(32 * 1024);
  test_export_batch_basic_2<int64_t, uint16_t, uint64_t>(32 * 1024);
  test_export_batch_basic_2<int64_t, uint8_t, uint64_t>(32 * 1024);

  test_export_batch_basic_2<uint64_t, float, uint64_t>(64 * 1024);
  test_export_batch_basic_2<uint64_t, double, uint64_t>(64 * 1024);
  test_export_batch_basic_2<int64_t, uint16_t, uint64_t>(64 * 1024);
  test_export_batch_basic_2<int64_t, uint8_t, uint64_t>(64 * 1024);
}

TEST(test_export_batch, test_export_partial) {
  test_export_batch_partial<uint64_t, float, uint64_t>(1024);
  test_export_batch_partial<int64_t, double, uint64_t>(1024);
}

TEST(test_export_batch, test_export_offset) {
  test_export_batch_offset<uint64_t, float, uint64_t>(1024);
  test_export_batch_offset<int64_t, double, uint64_t>(1024);
}

TEST(test_export_batch, test_export_empty) {
  test_export_batch_empty<uint64_t, float, uint64_t>();
  test_export_batch_empty<int64_t, double, uint64_t>();
}

TEST(test_export_batch, test_export_overload) {
  test_export_batch_overload<uint64_t, float, uint64_t>(1024);
  test_export_batch_overload<int64_t, double, uint64_t>(1024);
}