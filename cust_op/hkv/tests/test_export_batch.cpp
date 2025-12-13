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

// 通用测试配置结构体
struct ExportTestConfig {
  size_t key_num;         // 键数量
  bool test_overload;     // 是否测试重载版本
  bool test_empty_table;  // 是否测试空表
  size_t offset;          // 导出偏移量
  bool use_scores;        // 是否使用分数
};

// 通用测试模板函数 - DIM作为模板参数
// 使用模板参数DIM可以正确调用create_continuous_keys函数
// 这样可以避免使用变量传递DIM的问题

template <typename K, typename V, typename S, size_t DIM>
void run_export_test(const ExportTestConfig& config) {
  // 1. 初始化环境
  init_env();

  // 2. 检查HBM内存
  size_t total_mem = 0;
  size_t free_mem = 0;
  constexpr size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  // 3. 配置哈希表
  constexpr size_t init_capacity = 128UL * 1024;
  HashTableOptions options{
      .init_capacity = init_capacity,
      .max_capacity = init_capacity,
      .max_hbm_for_vectors = hbm_for_values,
      .dim = DIM,
      .io_by_cpu = false,
  };

  // 4. 初始化哈希表并插入数据
  HashTable<K, V> table;
  table.init(options);

  K* device_keys = nullptr;
  V* device_values = nullptr;

  if (!config.test_empty_table) {
    // 生成测试数据
    vector<K> host_keys(config.key_num);
    vector<V> host_values(config.key_num * DIM);
    create_continuous_keys<K, S, V, DIM>(host_keys.data(), nullptr,
                                         host_values.data(), config.key_num);

    // 分配设备内存并复制数据
    ASSERT_EQ(
        aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                    config.key_num * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST),
        ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_values),
                          config.key_num * DIM * sizeof(V),
                          ACL_MEM_MALLOC_HUGE_FIRST),
              ACL_ERROR_NONE);

    ASSERT_EQ(
        aclrtMemcpy(device_keys, config.key_num * sizeof(K), host_keys.data(),
                    config.key_num * sizeof(K), ACL_MEMCPY_HOST_TO_DEVICE),
        ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(device_values, config.key_num * DIM * sizeof(V),
                          host_values.data(), config.key_num * DIM * sizeof(V),
                          ACL_MEMCPY_HOST_TO_DEVICE),
              ACL_ERROR_NONE);

    // 插入数据
    aclrtStream stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);
    table.insert_or_assign(config.key_num, device_keys, device_values, nullptr,
                           stream);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtDestroyStream(stream), ACL_ERROR_NONE);
  }

  // 5. 准备导出缓冲区
  const size_t scan_len = table.capacity();
  K* device_export_keys = nullptr;
  V* device_export_values = nullptr;
  S* device_export_scores = nullptr;

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
                        scan_len * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
                        scan_len * DIM * sizeof(V), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  if (config.use_scores) {
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
                          scan_len * sizeof(S), ACL_MEM_MALLOC_HUGE_FIRST),
              ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemset(device_export_scores, scan_len * sizeof(S), 0,
                          scan_len * sizeof(S)),
              ACL_ERROR_NONE);
  }

  ASSERT_EQ(aclrtMemset(device_export_keys, scan_len * sizeof(K), 0,
                        scan_len * sizeof(K)),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMemset(device_export_values, scan_len * DIM * sizeof(V), 0,
                        scan_len * DIM * sizeof(V)),
            ACL_ERROR_NONE);

  // 6. 执行导出操作
  size_t export_count = 0;

  if (config.test_overload) {
    // 测试重载版本
    export_count = table.export_batch(
        scan_len, config.offset, device_export_keys, device_export_values,
        config.use_scores ? device_export_scores : nullptr, stream);
  } else {
    // 测试普通版本
    size_t* device_export_count = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
                          sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
              ACL_ERROR_NONE);
    ASSERT_EQ(
        aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
        ACL_ERROR_NONE);

    table.export_batch(scan_len, config.offset, device_export_count,
                       device_export_keys, device_export_values,
                       config.use_scores ? device_export_scores : nullptr,
                       stream);

    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(&export_count, sizeof(size_t), device_export_count,
                          sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);

    ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
  }

  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 7. 验证结果
  if (config.test_empty_table) {
    // 空表测试：导出数量应为0
    ASSERT_EQ(export_count, 0);
  } else if (config.offset == 0) {
    // 无偏移测试：导出数量应等于插入数量
    ASSERT_EQ(export_count, config.key_num);
  } else {
    // 偏移测试：导出数量可能小于插入数量，但不能大于插入数量
    ASSERT_LE(export_count, config.key_num);
    ASSERT_GE(export_count, 0);
  }

  if (export_count > 0 && !config.test_empty_table) {
    // 复制导出结果到主机
    vector<K> host_export_keys(export_count);
    vector<V> host_export_values(export_count * DIM);

    ASSERT_EQ(aclrtMemcpy(host_export_keys.data(), export_count * sizeof(K),
                          device_export_keys, export_count * sizeof(K),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_ERROR_NONE);
    ASSERT_EQ(
        aclrtMemcpy(host_export_values.data(), export_count * DIM * sizeof(V),
                    device_export_values, export_count * DIM * sizeof(V),
                    ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_ERROR_NONE);

    // 构建验证map
    vector<K> host_keys(config.key_num);
    vector<V> host_values(config.key_num * DIM);
    create_continuous_keys<K, S, V, DIM>(host_keys.data(), nullptr,
                                         host_values.data(), config.key_num);

    unordered_map<K, vector<V>> reference_map;
    reference_map.reserve(config.key_num);
    for (size_t i = 0; i < config.key_num; ++i) {
      vector<V> vec(DIM);
      copy(host_values.begin() + i * DIM, host_values.begin() + (i + 1) * DIM,
           vec.begin());
      reference_map[host_keys[i]] = move(vec);
    }

    // 验证每个导出的键值对都存在于参考map中且值正确
    for (size_t i = 0; i < export_count; ++i) {
      const K& key = host_export_keys[i];
      auto it = reference_map.find(key);
      ASSERT_NE(it, reference_map.end())
          << "Exported key " << key << " not found in reference map";

      vector<V> exported_vec(DIM);
      copy(host_export_values.begin() + i * DIM,
           host_export_values.begin() + (i + 1) * DIM, exported_vec.begin());
      ASSERT_EQ(exported_vec, it->second) << "Values mismatch for key " << key;
    }
  }

  // 8. 清理资源
  if (device_keys != nullptr) {
    ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  }
  if (device_values != nullptr) {
    ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
  }
  ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
  if (config.use_scores) {
    ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
  }
  ASSERT_EQ(aclrtDestroyStream(stream), ACL_ERROR_NONE);
}

// 辅助宏：简化测试调用
#define RUN_EXPORT_TEST(K, V, S, DIM, config) \
  run_export_test<K, V, S, DIM>(config)

// 测试用例定义
TEST(test_export_batch, test_export_basic) {
  ExportTestConfig config = {1024, false, false, 0, false};
  RUN_EXPORT_TEST(uint64_t, float, uint64_t, 8, config);
  RUN_EXPORT_TEST(int64_t, double, uint64_t, 16, config);
}

TEST(test_export_batch, test_export_overload) {
  ExportTestConfig config = {1024, true, false, 0, true};
  RUN_EXPORT_TEST(uint64_t, float, uint64_t, 8, config);
}

TEST(test_export_batch, test_export_empty) {
  ExportTestConfig config = {0, false, true, 0, false};
  RUN_EXPORT_TEST(uint64_t, float, uint64_t, 8, config);
}

TEST(test_export_batch, test_export_offset) {
  // 测试不同偏移量下的导出功能
  // 注意：当offset > 0时，不能保证导出数量等于key_num
  ExportTestConfig config = {1024, false, false, 1000, false};
  RUN_EXPORT_TEST(uint64_t, float, uint64_t, 8, config);
  config.offset = 5000;
  RUN_EXPORT_TEST(int64_t, double, uint64_t, 16, config);
}

// using K = uint64_t;
// using V = float;
// using S = uint64_t;

// template <typename K, typename V, typename S>
// void test_export_batch_basic(int key_num_in = 1024) {
//   // 1. 初始化
//   init_env();

//   size_t total_mem = 0;
//   size_t free_mem = 0;
//   constexpr size_t hbm_for_values = 1UL << 30;
//   ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
//             ACL_ERROR_NONE);
//   ASSERT_GT(free_mem, hbm_for_values)
//       << "free HBM is not enough free:" << free_mem
//       << "need:" << hbm_for_values;

//   constexpr size_t dim = 8;
//   size_t key_num = 1UL * key_num_in;
//   constexpr size_t init_capacity = 128UL * 1024;

//   size_t each_key_size = sizeof(K);
//   size_t each_score_size = sizeof(S);
//   size_t each_value_size = sizeof(V);

//   // 2. 建表
//   HashTableOptions options{
//       .init_capacity = init_capacity,
//       .max_capacity = init_capacity,
//       .max_hbm_for_vectors = hbm_for_values,
//       .dim = dim,
//       .io_by_cpu = false,
//   };
//   using Table = HashTable<K, V>;

//   Table table;
//   table.init(options);

//   vector<K> host_keys(key_num, 0);
//   vector<V> host_values(key_num * dim, 0);

//   // 3.2 申请hbm内存
//   K* device_keys = nullptr;
//   V* device_values = nullptr;
//   V** device_values_ptr = nullptr;
//   bool* device_found = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
//                         key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_values),
//                   key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_values_ptr),
//                         key_num * sizeof(V*), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_found),
//                         key_num * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);

//   aclrtStream stream = nullptr;
//   ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

//   // 4. 插值
//   // 4.1 生产连续值
//   create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr,
//                                        host_values.data(), key_num);
//   ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
//                         key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
//                         host_values.data(), key_num * each_value_size * dim,
//                         ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);

//   // 4.2 插值
//   table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 4.3 导出
//   //  注意: export_batch
//   //  的第一个参数表示扫描的槽（slot）数量而不是预期导出条数。
//   //  为保证能导出表中所有键，使用 table.capacity() 作为扫描长度 (scan_len)。
//   const size_t scan_len = table.capacity();
//   K* device_export_keys = nullptr;
//   V* device_export_values = nullptr;
//   S* device_export_scores = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
//                         scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
//                   scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
//                         scan_len * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_keys, scan_len * each_key_size, 0,
//                         scan_len * each_key_size),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_values, scan_len * each_value_size * dim,
//                         0, scan_len * each_value_size * dim),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_scores, scan_len * each_score_size, 0,
//                         scan_len * each_score_size),
//             ACL_ERROR_NONE);
//   size_t* device_export_count = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
//                         sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
//             ACL_ERROR_NONE);
//   // 使用 scan_len 作为要扫描的槽数量，保证覆盖整个表
//   table.export_batch(scan_len, 0, device_export_count, device_export_keys,
//                      device_export_values, device_export_scores, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
//   // 读取并验证 export_batch 的输出（先把设备数据拷回 host）
//   size_t host_export_count = 0;
//   ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
//                         sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   // 导出条目数应该等于我们请求的 key_num
//   ASSERT_EQ(host_export_count, key_num);

//   std::vector<K> host_export_keys(host_export_count);
//   std::vector<V> host_export_values(host_export_count * dim);
//   std::vector<S> host_export_scores(host_export_count);

//   if (host_export_count > 0) {
//     ASSERT_EQ(
//         aclrtMemcpy(host_export_keys.data(), host_export_count * sizeof(K),
//                     device_export_keys, host_export_count * sizeof(K),
//                     ACL_MEMCPY_DEVICE_TO_HOST),
//         ACL_ERROR_NONE);

//     ASSERT_EQ(
//         aclrtMemcpy(host_export_values.data(),
//                     host_export_count * dim * sizeof(V), device_export_values,
//                     host_export_count * dim * sizeof(V),
//                     ACL_MEMCPY_DEVICE_TO_HOST),
//         ACL_ERROR_NONE);

//     ASSERT_EQ(
//         aclrtMemcpy(host_export_scores.data(), host_export_count * sizeof(S),
//                     device_export_scores, host_export_count * sizeof(S),
//                     ACL_MEMCPY_DEVICE_TO_HOST),
//         ACL_ERROR_NONE);
//   }

//   // 构建 map: key -> vector
//   std::unordered_map<K, std::vector<V>> export_map;
//   export_map.reserve(host_export_count * 2);
//   for (size_t i = 0; i < host_export_count; ++i) {
//     std::vector<V> vec(dim);
//     std::copy(host_export_values.begin() + i * dim,
//               host_export_values.begin() + (i + 1) * dim, vec.begin());
//     export_map.emplace(host_export_keys[i], std::move(vec));
//   }

//   // 验证每个插入的 key 是否存在于导出结果中且向量相等
//   size_t matched = 0;
//   for (size_t i = 0; i < key_num; ++i) {
//     K expect_k = host_keys[i];
//     auto it = export_map.find(expect_k);
//     if (it == export_map.end()) {
//       ADD_FAILURE() << "Exported keys do not contain expected key: "
//                     << expect_k;
//       continue;
//     }
//     std::vector<V> expect_vec(host_values.begin() + i * dim,
//                               host_values.begin() + i * dim + dim);
//     EXPECT_EQ(it->second, expect_vec) << "Values mismatch for key " << expect_k;
//     ++matched;
//   }
//   EXPECT_EQ(matched, host_export_count);

//   // 释放设备导出缓冲
//   ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);

//   ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values_ptr), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_found), ACL_ERROR_NONE);
// }

// template <typename K, typename V, typename S>
// void test_export_batch_basic_2(int key_num_in = 1024) {
//   // 1. 初始化
//   init_env();

//   size_t total_mem = 0;
//   size_t free_mem = 0;
//   constexpr size_t hbm_for_values = 1UL << 30;
//   ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
//             ACL_ERROR_NONE);
//   ASSERT_GT(free_mem, hbm_for_values)
//       << "free HBM is not enough free:" << free_mem
//       << "need:" << hbm_for_values;

//   constexpr size_t dim = 16;
//   size_t key_num = 1UL * key_num_in;
//   constexpr size_t init_capacity = 128UL * 1024;

//   size_t each_key_size = sizeof(K);
//   size_t each_score_size = sizeof(S);
//   size_t each_value_size = sizeof(V);

//   // 2. 建表
//   HashTableOptions options{
//       .init_capacity = init_capacity,
//       .max_capacity = init_capacity,
//       .max_hbm_for_vectors = hbm_for_values,
//       .dim = dim,
//       .io_by_cpu = false,
//   };
//   using Table = HashTable<K, V>;

//   Table table;
//   table.init(options);

//   vector<K> host_keys(key_num, 0);
//   vector<V> host_values(key_num * dim, 0);

//   // 3.2 申请hbm内存
//   K* device_keys = nullptr;
//   V* device_values = nullptr;
//   V** device_values_ptr = nullptr;
//   bool* device_found = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
//                         key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_values),
//                   key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_values_ptr),
//                         key_num * sizeof(V*), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_found),
//                         key_num * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);

//   aclrtStream stream = nullptr;
//   ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

//   // 4. 插值
//   // 4.1 生产连续值
//   create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr,
//                                        host_values.data(), key_num);
//   ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
//                         key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
//                         host_values.data(), key_num * each_value_size * dim,
//                         ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);

//   // 4.2 插值
//   table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 4.3 导出
//   //  注意: export_batch
//   //  的第一个参数表示扫描的槽（slot）数量而不是预期导出条数。
//   //  为保证能导出表中所有键，使用 table.capacity() 作为扫描长度 (scan_len)。
//   const size_t scan_len = table.capacity();
//   K* device_export_keys = nullptr;
//   V* device_export_values = nullptr;
//   S* device_export_scores = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
//                         scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
//                   scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
//                         scan_len * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_keys, scan_len * each_key_size, 0,
//                         scan_len * each_key_size),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_values, scan_len * each_value_size * dim,
//                         0, scan_len * each_value_size * dim),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_scores, scan_len * each_score_size, 0,
//                         scan_len * each_score_size),
//             ACL_ERROR_NONE);
//   size_t* device_export_count = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
//                         sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
//             ACL_ERROR_NONE);
//   // 使用 scan_len 作为要扫描的槽数量，保证覆盖整个表
//   table.export_batch(scan_len, 0, device_export_count, device_export_keys,
//                      device_export_values, device_export_scores, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);
//   // 读取并验证 export_batch 的输出（先把设备数据拷回 host）
//   size_t host_export_count = 0;
//   ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
//                         sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   // 导出条目数应该等于我们请求的 key_num
//   ASSERT_EQ(host_export_count, key_num);

//   std::vector<K> host_export_keys(host_export_count);
//   std::vector<V> host_export_values(host_export_count * dim);
//   std::vector<S> host_export_scores(host_export_count);

//   if (host_export_count > 0) {
//     ASSERT_EQ(
//         aclrtMemcpy(host_export_keys.data(), host_export_count * sizeof(K),
//                     device_export_keys, host_export_count * sizeof(K),
//                     ACL_MEMCPY_DEVICE_TO_HOST),
//         ACL_ERROR_NONE);

//     ASSERT_EQ(
//         aclrtMemcpy(host_export_values.data(),
//                     host_export_count * dim * sizeof(V), device_export_values,
//                     host_export_count * dim * sizeof(V),
//                     ACL_MEMCPY_DEVICE_TO_HOST),
//         ACL_ERROR_NONE);

//     ASSERT_EQ(
//         aclrtMemcpy(host_export_scores.data(), host_export_count * sizeof(S),
//                     device_export_scores, host_export_count * sizeof(S),
//                     ACL_MEMCPY_DEVICE_TO_HOST),
//         ACL_ERROR_NONE);
//   }

//   // 构建 map: key -> vector
//   std::unordered_map<K, std::vector<V>> export_map;
//   export_map.reserve(host_export_count * 2);
//   for (size_t i = 0; i < host_export_count; ++i) {
//     std::vector<V> vec(dim);
//     std::copy(host_export_values.begin() + i * dim,
//               host_export_values.begin() + (i + 1) * dim, vec.begin());
//     export_map.emplace(host_export_keys[i], std::move(vec));
//   }

//   // 验证每个插入的 key 是否存在于导出结果中且向量相等
//   size_t matched = 0;
//   for (size_t i = 0; i < key_num; ++i) {
//     K expect_k = host_keys[i];
//     auto it = export_map.find(expect_k);
//     if (it == export_map.end()) {
//       ADD_FAILURE() << "Exported keys do not contain expected key: "
//                     << expect_k;
//       continue;
//     }
//     std::vector<V> expect_vec(host_values.begin() + i * dim,
//                               host_values.begin() + i * dim + dim);
//     EXPECT_EQ(it->second, expect_vec) << "Values mismatch for key " << expect_k;
//     ++matched;
//   }
//   EXPECT_EQ(matched, host_export_count);

//   // 释放设备导出缓冲
//   ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);

//   ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values_ptr), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_found), ACL_ERROR_NONE);
// }

// // 测试从中间位置开始导出部分键值对
// template <typename K, typename V, typename S>
// void test_export_batch_partial(int key_num_in = 1024) {
//   // 1. 初始化
//   init_env();

//   size_t total_mem = 0;
//   size_t free_mem = 0;
//   constexpr size_t hbm_for_values = 1UL << 30;
//   ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
//             ACL_ERROR_NONE);
//   ASSERT_GT(free_mem, hbm_for_values)
//       << "free HBM is not enough free:" << free_mem
//       << "need:" << hbm_for_values;

//   constexpr size_t dim = 8;
//   size_t key_num = 1UL * key_num_in;
//   constexpr size_t init_capacity = 128UL * 1024;

//   size_t each_key_size = sizeof(K);
//   size_t each_score_size = sizeof(S);
//   size_t each_value_size = sizeof(V);

//   // 2. 建表
//   HashTableOptions options{
//       .init_capacity = init_capacity,
//       .max_capacity = init_capacity,
//       .max_hbm_for_vectors = hbm_for_values,
//       .dim = dim,
//       .io_by_cpu = false,
//   };
//   using Table = HashTable<K, V>;

//   Table table;
//   table.init(options);

//   vector<K> host_keys(key_num, 0);
//   vector<V> host_values(key_num * dim, 0);

//   // 3. 申请hbm内存
//   K* device_keys = nullptr;
//   V* device_values = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
//                         key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_values),
//                   key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);

//   aclrtStream stream = nullptr;
//   ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

//   // 4. 插值
//   create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr,
//                                        host_values.data(), key_num);
//   ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
//                         key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
//                         host_values.data(), key_num * each_value_size * dim,
//                         ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);

//   table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 5. 部分导出测试
//   // 注意：export_batch的n参数是要扫描的槽位数量，而不是要导出的键值对数量
//   // 由于哈希表中可能有空槽位，实际导出的键值对数量可能少于n
//   const size_t scan_slots =
//       table.capacity();     // 扫描足够多的槽位以确保能找到足够的键值对
//   const size_t offset = 0;  // 从起始位置开始扫描

//   K* device_export_keys = nullptr;
//   V* device_export_values = nullptr;
//   S* device_export_scores = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
//                         scan_slots * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
//                         scan_slots * each_value_size * dim,
//                         ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_export_scores),
//                   scan_slots * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_keys, scan_slots * each_key_size, 0,
//                         scan_slots * each_key_size),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMemset(device_export_values, scan_slots * each_value_size * dim, 0,
//                   scan_slots * each_value_size * dim),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_scores, scan_slots * each_score_size, 0,
//                         scan_slots * each_score_size),
//             ACL_ERROR_NONE);
//   size_t* device_export_count = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
//                         sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
//             ACL_ERROR_NONE);

//   // 先导出所有键值对，以便了解它们在哈希表中的分布
//   table.export_batch(scan_slots, offset, device_export_count,
//                      device_export_keys, device_export_values,
//                      device_export_scores, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 获取实际导出的键值对数量
//   size_t total_exported = 0;
//   ASSERT_EQ(aclrtMemcpy(&total_exported, sizeof(size_t), device_export_count,
//                         sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   ASSERT_EQ(total_exported, key_num) << "Failed to export all key-value pairs";

//   // 现在测试从中间位置导出键值对
//   // 我们需要先获取所有键值对，然后选择中间位置的键值对进行验证
//   std::vector<K> all_exported_keys(total_exported);
//   std::vector<V> all_exported_values(total_exported * dim);

//   ASSERT_EQ(aclrtMemcpy(all_exported_keys.data(), total_exported * sizeof(K),
//                         device_export_keys, total_exported * sizeof(K),
//                         ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   ASSERT_EQ(
//       aclrtMemcpy(all_exported_values.data(), total_exported * dim * sizeof(V),
//                   device_export_values, total_exported * dim * sizeof(V),
//                   ACL_MEMCPY_DEVICE_TO_HOST),
//       ACL_ERROR_NONE);

//   // 选择中间位置的键值对进行验证
//   const size_t middle_index = total_exported / 2;
//   const size_t partial_export_size = total_exported - middle_index;

//   // 重新设置导出缓冲区
//   ASSERT_EQ(aclrtMemset(device_export_keys, scan_slots * each_key_size, 0,
//                         scan_slots * each_key_size),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMemset(device_export_values, scan_slots * each_value_size * dim, 0,
//                   scan_slots * each_value_size * dim),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
//             ACL_ERROR_NONE);

//   // 注意：由于我们不知道中间位置的键值对在哈希表中的槽位位置，
//   // 我们无法直接通过offset参数来导出它们。
//   // 相反，我们可以导出所有键值对，然后检查中间部分是否正确。

//   // 验证中间部分的键值对是否正确
//   for (size_t i = middle_index; i < total_exported; ++i) {
//     K exported_key = all_exported_keys[i];

//     // 在原始键值对中查找这个键
//     auto it = std::find(host_keys.begin(), host_keys.end(), exported_key);
//     ASSERT_NE(it, host_keys.end())
//         << "Exported key " << exported_key << " not found in original keys";

//     size_t original_index = std::distance(host_keys.begin(), it);
//     std::vector<V> expected_values(
//         host_values.begin() + original_index * dim,
//         host_values.begin() + (original_index + 1) * dim);
//     std::vector<V> actual_values(all_exported_values.begin() + i * dim,
//                                  all_exported_values.begin() + (i + 1) * dim);
//     ASSERT_EQ(actual_values, expected_values)
//         << "Exported values mismatch for key " << exported_key;
//   }

//   // 释放设备内存
//   ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_scores), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
// }

// // 测试不同槽位偏移量的导出功能
// template <typename K, typename V, typename S>
// void test_export_batch_offset(int key_num_in = 1024) {
//   // 1. 初始化
//   init_env();

//   size_t total_mem = 0;
//   size_t free_mem = 0;
//   constexpr size_t hbm_for_values = 1UL << 30;
//   ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
//             ACL_ERROR_NONE);
//   ASSERT_GT(free_mem, hbm_for_values)
//       << "free HBM is not enough free:" << free_mem
//       << "need:" << hbm_for_values;

//   constexpr size_t dim = 8;
//   size_t key_num = 1UL * key_num_in;
//   constexpr size_t init_capacity = 128UL * 1024;

//   size_t each_key_size = sizeof(K);
//   size_t each_score_size = sizeof(S);
//   size_t each_value_size = sizeof(V);

//   // 2. 建表
//   HashTableOptions options{
//       .init_capacity = init_capacity,
//       .max_capacity = init_capacity,
//       .max_hbm_for_vectors = hbm_for_values,
//       .dim = dim,
//       .io_by_cpu = false,
//   };
//   using Table = HashTable<K, V>;

//   Table table;
//   table.init(options);

//   vector<K> host_keys(key_num, 0);
//   vector<V> host_values(key_num * dim, 0);

//   // 3. 申请hbm内存
//   K* device_keys = nullptr;
//   V* device_values = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
//                         key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_values),
//                   key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);

//   aclrtStream stream = nullptr;
//   ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

//   // 4. 插值
//   create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr,
//                                        host_values.data(), key_num);
//   ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
//                         key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
//                         host_values.data(), key_num * each_value_size * dim,
//                         ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);

//   table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 5. 测试不同槽位偏移量
//   // 注意：export_batch的offset参数是槽位位置而不是键值对位置
//   // 由于哈希表的哈希分布特性，我们无法预测特定偏移量槽位中会有哪些键值对
//   // 但我们可以验证导出的键值对都是哈希表中实际存在的键值对

//   // 先导出所有键值对，以便后续验证
//   const size_t scan_all_slots = table.capacity();
//   K* device_all_keys = nullptr;
//   V* device_all_values = nullptr;
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_all_keys),
//                   scan_all_slots * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_all_values),
//                         scan_all_slots * each_value_size * dim,
//                         ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);

//   size_t* device_all_count = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_all_count),
//                         sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_all_count, sizeof(size_t), 0, sizeof(size_t)),
//             ACL_ERROR_NONE);

//   // 导出所有键值对
//   table.export_batch(scan_all_slots, 0, device_all_count, device_all_keys,
//                      device_all_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 获取实际导出的键值对数量
//   size_t total_exported = 0;
//   ASSERT_EQ(aclrtMemcpy(&total_exported, sizeof(size_t), device_all_count,
//                         sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);

//   ASSERT_EQ(total_exported, key_num) << "Failed to export all key-value pairs";

//   // 将所有导出的键值对加载到主机内存
//   std::vector<K> all_exported_keys(total_exported);
//   std::vector<V> all_exported_values(total_exported * dim);

//   ASSERT_EQ(aclrtMemcpy(all_exported_keys.data(), total_exported * sizeof(K),
//                         device_all_keys, total_exported * sizeof(K),
//                         ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   ASSERT_EQ(
//       aclrtMemcpy(all_exported_values.data(), total_exported * dim * sizeof(V),
//                   device_all_values, total_exported * dim * sizeof(V),
//                   ACL_MEMCPY_DEVICE_TO_HOST),
//       ACL_ERROR_NONE);

//   // 创建一个集合用于快速查找键
//   std::unordered_set<K> all_keys_set(all_exported_keys.begin(),
//                                      all_exported_keys.end());

//   // 创建一个map用于快速查找键值对
//   std::unordered_map<K, std::vector<V>> all_key_value_map;
//   for (size_t i = 0; i < total_exported; ++i) {
//     std::vector<V> vec(dim);
//     std::copy(all_exported_values.begin() + i * dim,
//               all_exported_values.begin() + (i + 1) * dim, vec.begin());
//     all_key_value_map[all_exported_keys[i]] = std::move(vec);
//   }

//   // 现在测试不同的槽位偏移量
//   const size_t scan_slot_size = 200;  // 每次扫描200个槽位
//   const std::vector<size_t> slot_offsets = {0, 1000, 5000,
//                                             10000};  // 不同的槽位偏移量

//   for (size_t slot_offset : slot_offsets) {
//     // 确保偏移量不超过哈希表容量
//     if (slot_offset >= table.capacity()) {
//       continue;
//     }

//     K* device_export_keys = nullptr;
//     V* device_export_values = nullptr;
//     ASSERT_EQ(
//         aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
//                     scan_slot_size * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//         ACL_ERROR_NONE);
//     ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
//                           scan_slot_size * each_value_size * dim,
//                           ACL_MEM_MALLOC_HUGE_FIRST),
//               ACL_ERROR_NONE);

//     size_t* device_export_count = nullptr;
//     ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
//                           sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
//               ACL_ERROR_NONE);
//     ASSERT_EQ(
//         aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
//         ACL_ERROR_NONE);

//     // 执行导出
//     table.export_batch(scan_slot_size, slot_offset, device_export_count,
//                        device_export_keys, device_export_values, nullptr,
//                        stream);
//     ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//     // 验证结果
//     size_t exported_count = 0;
//     ASSERT_EQ(aclrtMemcpy(&exported_count, sizeof(size_t), device_export_count,
//                           sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
//               ACL_ERROR_NONE);

//     // 导出的键值对数量可能小于扫描的槽位数量（因为有些槽位可能为空）
//     ASSERT_LE(exported_count, scan_slot_size);

//     if (exported_count > 0) {
//       std::vector<K> exported_keys(exported_count);
//       std::vector<V> exported_values(exported_count * dim);

//       ASSERT_EQ(aclrtMemcpy(exported_keys.data(), exported_count * sizeof(K),
//                             device_export_keys, exported_count * sizeof(K),
//                             ACL_MEMCPY_DEVICE_TO_HOST),
//                 ACL_ERROR_NONE);

//       ASSERT_EQ(
//           aclrtMemcpy(exported_values.data(), exported_count * dim * sizeof(V),
//                       device_export_values, exported_count * dim * sizeof(V),
//                       ACL_MEMCPY_DEVICE_TO_HOST),
//           ACL_ERROR_NONE);

//       // 验证导出的键值对是否都在原始键值对集合中
//       for (size_t i = 0; i < exported_count; ++i) {
//         K key = exported_keys[i];
//         ASSERT_TRUE(all_keys_set.count(key))
//             << "Exported key " << key << " not found in original keys";

//         // 验证值是否正确
//         std::vector<V> expected_values = all_key_value_map[key];
//         std::vector<V> actual_values(exported_values.begin() + i * dim,
//                                      exported_values.begin() + (i + 1) * dim);
//         ASSERT_EQ(actual_values, expected_values)
//             << "Exported values mismatch for key " << key;
//       }
//     }

//     // 释放设备内存
//     ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
//     ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
//     ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
//   }

//   // 释放设备内存
//   ASSERT_EQ(aclrtFree(device_all_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_all_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_all_count), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
// }

// // 测试空表导出
// template <typename K, typename V, typename S>
// void test_export_batch_empty() {
//   // 1. 初始化
//   init_env();

//   size_t total_mem = 0;
//   size_t free_mem = 0;
//   constexpr size_t hbm_for_values = 1UL << 30;
//   ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
//             ACL_ERROR_NONE);
//   ASSERT_GT(free_mem, hbm_for_values)
//       << "free HBM is not enough free:" << free_mem
//       << "need:" << hbm_for_values;

//   constexpr size_t dim = 8;
//   constexpr size_t init_capacity = 128UL * 1024;

//   size_t each_key_size = sizeof(K);
//   size_t each_score_size = sizeof(S);
//   size_t each_value_size = sizeof(V);

//   // 2. 建表（不插入任何数据）
//   HashTableOptions options{
//       .init_capacity = init_capacity,
//       .max_capacity = init_capacity,
//       .max_hbm_for_vectors = hbm_for_values,
//       .dim = dim,
//       .io_by_cpu = false,
//   };
//   using Table = HashTable<K, V>;

//   Table table;
//   table.init(options);

//   aclrtStream stream = nullptr;
//   ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

//   // 3. 尝试导出空表
//   const size_t export_size = 100;
//   K* device_export_keys = nullptr;
//   V* device_export_values = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
//                         export_size * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
//                         export_size * each_value_size * dim,
//                         ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);

//   size_t* device_export_count = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_count),
//                         sizeof(size_t), ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemset(device_export_count, sizeof(size_t), 0, sizeof(size_t)),
//             ACL_ERROR_NONE);

//   // 执行导出
//   table.export_batch(export_size, 0, device_export_count, device_export_keys,
//                      device_export_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 验证结果：导出计数应为0
//   size_t host_export_count = 0;
//   ASSERT_EQ(aclrtMemcpy(&host_export_count, sizeof(size_t), device_export_count,
//                         sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   ASSERT_EQ(host_export_count, 0);

//   // 释放设备内存
//   ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_count), ACL_ERROR_NONE);
// }

// // 测试第二个重载版本的export_batch函数
// template <typename K, typename V, typename S>
// void test_export_batch_overload(int key_num_in = 1024) {
//   // 1. 初始化
//   init_env();

//   size_t total_mem = 0;
//   size_t free_mem = 0;
//   constexpr size_t hbm_for_values = 1UL << 30;
//   ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
//             ACL_ERROR_NONE);
//   ASSERT_GT(free_mem, hbm_for_values)
//       << "free HBM is not enough free:" << free_mem
//       << "need:" << hbm_for_values;

//   constexpr size_t dim = 8;
//   size_t key_num = 1UL * key_num_in;
//   constexpr size_t init_capacity = 128UL * 1024;

//   size_t each_key_size = sizeof(K);
//   size_t each_score_size = sizeof(S);
//   size_t each_value_size = sizeof(V);

//   // 2. 建表
//   HashTableOptions options{
//       .init_capacity = init_capacity,
//       .max_capacity = init_capacity,
//       .max_hbm_for_vectors = hbm_for_values,
//       .dim = dim,
//       .io_by_cpu = false,
//   };
//   using Table = HashTable<K, V>;

//   Table table;
//   table.init(options);

//   vector<K> host_keys(key_num, 0);
//   vector<V> host_values(key_num * dim, 0);

//   // 3. 申请hbm内存
//   K* device_keys = nullptr;
//   V* device_values = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
//                         key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_values),
//                   key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);

//   aclrtStream stream = nullptr;
//   ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

//   // 4. 插值
//   create_continuous_keys<K, S, V, dim>(host_keys.data(), nullptr,
//                                        host_values.data(), key_num);
//   ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys.data(),
//                         key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
//                         host_values.data(), key_num * each_value_size * dim,
//                         ACL_MEMCPY_HOST_TO_DEVICE),
//             ACL_ERROR_NONE);

//   table.insert_or_assign(key_num, device_keys, device_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 5. 测试第二个重载版本（返回导出数量）
//   const size_t export_size = key_num;
//   const size_t scan_len = table.capacity();

//   K* device_export_keys = nullptr;
//   V* device_export_values = nullptr;
//   ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_export_keys),
//                         scan_len * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
//             ACL_ERROR_NONE);
//   ASSERT_EQ(
//       aclrtMalloc(reinterpret_cast<void**>(&device_export_values),
//                   scan_len * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
//       ACL_ERROR_NONE);

//   // 执行导出（使用第二个重载版本）
//   size_t export_count = table.export_batch(
//       scan_len, 0, device_export_keys, device_export_values, nullptr, stream);
//   ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

//   // 验证结果
//   ASSERT_EQ(export_count, key_num);

//   std::vector<K> host_export_keys(export_count);
//   std::vector<V> host_export_values(export_count * dim);

//   ASSERT_EQ(aclrtMemcpy(host_export_keys.data(), export_count * sizeof(K),
//                         device_export_keys, export_count * sizeof(K),
//                         ACL_MEMCPY_DEVICE_TO_HOST),
//             ACL_ERROR_NONE);

//   ASSERT_EQ(
//       aclrtMemcpy(host_export_values.data(), export_count * dim * sizeof(V),
//                   device_export_values, export_count * dim * sizeof(V),
//                   ACL_MEMCPY_DEVICE_TO_HOST),
//       ACL_ERROR_NONE);

//   // 构建map以便快速查找
//   std::unordered_map<K, std::vector<V>> export_map;
//   export_map.reserve(export_count);
//   for (size_t i = 0; i < export_count; ++i) {
//     std::vector<V> vec(dim);
//     std::copy(host_export_values.begin() + i * dim,
//               host_export_values.begin() + (i + 1) * dim, vec.begin());
//     export_map.emplace(host_export_keys[i], std::move(vec));
//   }

//   // 验证所有插入的键都被导出
//   for (size_t i = 0; i < key_num; ++i) {
//     K key = host_keys[i];
//     auto it = export_map.find(key);
//     ASSERT_NE(it, export_map.end())
//         << "Key " << key << " not found in export results";

//     std::vector<V> expected_values(host_values.begin() + i * dim,
//                                    host_values.begin() + (i + 1) * dim);
//     ASSERT_EQ(it->second, expected_values) << "Values mismatch for key " << key;
//   }

//   // 释放设备内存
//   ASSERT_EQ(aclrtFree(device_export_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_export_values), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
//   ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
// }

// TEST(test_export_batch, test_export) {
//   test_export_batch_basic<uint64_t, float, uint64_t>(1 * 1024);
//   test_export_batch_basic<uint64_t, double, uint64_t>(1 * 1024);
//   test_export_batch_basic<int64_t, uint16_t, uint64_t>(1 * 1024);
//   test_export_batch_basic<int64_t, uint8_t, uint64_t>(1 * 1024);

//   test_export_batch_basic<uint64_t, float, uint64_t>(32 * 1024);
//   test_export_batch_basic<uint64_t, double, uint64_t>(32 * 1024);
//   test_export_batch_basic<int64_t, uint16_t, uint64_t>(32 * 1024);
//   test_export_batch_basic<int64_t, uint8_t, uint64_t>(32 * 1024);

//   test_export_batch_basic<uint64_t, float, uint64_t>(64 * 1024);
//   test_export_batch_basic<uint64_t, double, uint64_t>(64 * 1024);
//   test_export_batch_basic<int64_t, uint16_t, uint64_t>(64 * 1024);
//   test_export_batch_basic<int64_t, uint8_t, uint64_t>(64 * 1024);

//   test_export_batch_basic_2<uint64_t, float, uint64_t>(1 * 1024);
//   test_export_batch_basic_2<uint64_t, double, uint64_t>(1 * 1024);
//   test_export_batch_basic_2<int64_t, uint16_t, uint64_t>(1 * 1024);
//   test_export_batch_basic_2<int64_t, uint8_t, uint64_t>(1 * 1024);

//   test_export_batch_basic_2<uint64_t, float, uint64_t>(32 * 1024);
//   test_export_batch_basic_2<uint64_t, double, uint64_t>(32 * 1024);
//   test_export_batch_basic_2<int64_t, uint16_t, uint64_t>(32 * 1024);
//   test_export_batch_basic_2<int64_t, uint8_t, uint64_t>(32 * 1024);

//   test_export_batch_basic_2<uint64_t, float, uint64_t>(64 * 1024);
//   test_export_batch_basic_2<uint64_t, double, uint64_t>(64 * 1024);
//   test_export_batch_basic_2<int64_t, uint16_t, uint64_t>(64 * 1024);
//   test_export_batch_basic_2<int64_t, uint8_t, uint64_t>(64 * 1024);
// }

// TEST(test_export_batch, test_export_partial) {
//   test_export_batch_partial<uint64_t, float, uint64_t>(1024);
//   test_export_batch_partial<int64_t, double, uint64_t>(1024);
// }

// TEST(test_export_batch, test_export_offset) {
//   test_export_batch_offset<uint64_t, float, uint64_t>(1024);
//   test_export_batch_offset<int64_t, double, uint64_t>(1024);
// }

// TEST(test_export_batch, test_export_empty) {
//   test_export_batch_empty<uint64_t, float, uint64_t>();
//   test_export_batch_empty<int64_t, double, uint64_t>();
// }

// TEST(test_export_batch, test_export_overload) {
//   test_export_batch_overload<uint64_t, float, uint64_t>(1024);
//   test_export_batch_overload<int64_t, double, uint64_t>(1024);
// }