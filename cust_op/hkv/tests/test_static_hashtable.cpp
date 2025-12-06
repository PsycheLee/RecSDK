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
#include <vector>
#include "../static_hashtable/inc/hashtable_tiling.h"
#include "acl/acl.h"
#include "aclrtlaunch_embedding_hash_table_lookup_or_insert.h"
#include "test_util.h"
#include "tiling/platform/platform_ascendc.h"

using namespace std;
using namespace test_util;

TEST(test_static_table, lookup_or_insert) {
  // 1. 初始化
  init_env();
  auto ascendc_platform =
      platform_ascendc::PlatformAscendCManager::GetInstance();
  ASSERT_NE(ascendc_platform, nullptr);

  uint32_t block_dim = ascendc_platform->GetCoreNumAiv();
  size_t free_mem = 0;
  size_t total_mem = 0;
  size_t hbm_for_values = 1UL << 30;
  ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem),
            ACL_ERROR_NONE);
  ASSERT_GT(free_mem, hbm_for_values)
      << "free HBM is not enough free:" << free_mem
      << "need:" << hbm_for_values;

  // 2. 数据准备
  constexpr size_t dim = 8;
  constexpr size_t init_capacity = 128UL * 1024;
  constexpr size_t key_num = 1UL * 1024;

  using K = uint64_t;
  using V = float;
  using S = uint64_t;
  size_t each_key_size = sizeof(K);
  size_t each_value_size = sizeof(V);
  size_t each_score_size = sizeof(S);

  // 2.1 申请host内存
  K* host_keys = nullptr;
  V* host_values = nullptr;
  S* host_scores = nullptr;
  ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&host_keys),
                            key_num * each_key_size),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&host_values),
                            key_num * each_value_size * dim),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&host_scores),
                            key_num * each_score_size),
            ACL_ERROR_NONE);

  // 2.2 申请hbm内存
  K* device_keys = nullptr;
  V* device_values = nullptr;
  S* device_scores = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_keys),
                        key_num * each_key_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMalloc(reinterpret_cast<void**>(&device_values),
                  key_num * each_value_size * dim, ACL_MEM_MALLOC_HUGE_FIRST),
      ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_scores),
                        key_num * each_score_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  aclrtStream stream = nullptr;
  ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);
  void* workspace = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&workspace),
                        16UL * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  // 3. 建表
  constexpr int64_t value_offset = sizeof(int64_t) * 3;
  InitEmbeddingHashTableTilingData initTiling{
      .bucketSize = init_capacity,
      .embeddingDim = dim,
      .initializerMode = 1,
      .constantValue = 0.0f,
      .bucketLength = round_up8(value_offset + dim * each_value_size) / 8,
      .useThreadDim = 512,
  };

  uint8_t* host_table_handle = nullptr;
  uint8_t* device_table_handle = nullptr;
  size_t table_handle_size = sizeof(HashTableHandle);
  ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(&host_table_handle),
                            table_handle_size),
            ACL_ERROR_NONE);
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_table_handle),
                        table_handle_size, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  uint8_t* device_table = nullptr;
  size_t device_table_size = initTiling.bucketLength * initTiling.bucketSize * 8;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_table), device_table_size,
                        ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);
  int64_t* device_table_addr = nullptr;
  ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&device_table_addr),
                        sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_ERROR_NONE);

  // 3.1 记录table的addr，并且host和device同步
  int64_t device_table_addr_value = reinterpret_cast<int64_t>(device_table);
  ASSERT_EQ(aclrtMemcpy(device_table_addr, sizeof(int64_t), &device_table_addr_value,
                        sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  // 3.2 初始化hostHandle并同步
  HashTableHandle* host_table_handle_ptr =
      reinterpret_cast<HashTableHandle*>(host_table_handle);
  host_table_handle_ptr->table_addr = reinterpret_cast<int64_t>(device_table_addr);
  host_table_handle_ptr->size_all = 0;
  host_table_handle_ptr->size_all_noexport = 0;
  host_table_handle_ptr->size_filter = 0;
  host_table_handle_ptr->size_filter_noexport = 0;
  ASSERT_EQ(aclrtMemcpy(device_table_handle, table_handle_size, host_table_handle,
                        table_handle_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);

  void* sampled_values = nullptr;
  extern void init_embedding_hash_table_do(uint32_t, void*, uint8_t*, void*,
                                           void*, InitEmbeddingHashTableTilingData*);
  init_embedding_hash_table_do(block_dim, stream, device_table_handle,
                               sampled_values, workspace, &initTiling);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 4. 插值
  // 4.1 生产连续值并同步device
  K start = 0;
  create_continuous_keys<K, S, V, dim>(host_keys, host_scores, host_values,
                                       key_num, start);
  ASSERT_EQ(aclrtMemcpy(device_keys, key_num * each_key_size, host_keys,
                        key_num * each_key_size, ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ASSERT_EQ(
      aclrtMemcpy(device_values, key_num * each_value_size * dim, host_values,
                  key_num * each_value_size * dim, ACL_MEMCPY_HOST_TO_DEVICE),
      ACL_ERROR_NONE);

  // 4.2 下发算子
  LookupOtInsertTilingData lookupOrInsertTiling{
      .size = init_capacity,
      .embeddingDim = dim,
      .filterFreq = 0,
      .keyNum = key_num,
      .filterMode = 0,
      .defaultKeyOrValue = 0,
      .defaultKey = 0,
      .filterKeyFlag = 0,
      .filterKey = 0,
      .usedThread = 512,
  };
  ACLRT_LAUNCH_KERNEL(embedding_hash_table_lookup_or_insert)(
      block_dim, stream, device_table_handle, device_keys, device_values,
      workspace, &lookupOrInsertTiling);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  // 5. 校验结果
  vector<V> gtValues(key_num * dim, 0);
  ASSERT_EQ(aclrtMemcpy(gtValues.data(), key_num * each_value_size * dim,
                        device_values, key_num * each_value_size * dim,
                        ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_ERROR_NONE);

  vector<V> real_values(key_num * dim, 0);
  ASSERT_EQ(aclrtMemcpy(device_values, key_num * each_value_size * dim,
                        real_values.data(), key_num * each_value_size * dim,
                        ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_ERROR_NONE);
  ACLRT_LAUNCH_KERNEL(embedding_hash_table_lookup_or_insert)(
      block_dim, stream, device_table_handle, device_keys, device_values,
      workspace, &lookupOrInsertTiling);
  ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

  ASSERT_EQ(aclrtMemcpy(real_values.data(), key_num * each_value_size * dim,
                        device_values, key_num * each_value_size * dim,
                        ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_ERROR_NONE);

  // 6. 释放stream和内存
  ASSERT_EQ(aclrtDestroyStream(stream), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(workspace), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_table_handle), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_table), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFree(device_table_addr), ACL_ERROR_NONE);

  ASSERT_EQ(aclrtFreeHost(host_keys), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFreeHost(host_values), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFreeHost(host_scores), ACL_ERROR_NONE);
  ASSERT_EQ(aclrtFreeHost(host_table_handle), ACL_ERROR_NONE);
}
