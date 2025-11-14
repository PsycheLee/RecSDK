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

/* !
 * \file find_or_insert_ptr_kernel.h
 * \brief find_or_insert_ptr_kernel
 */

#ifndef ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_
#define ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_

#include <cstdint>
#include "../../../include/bucket_type.h"
#include "../../../include/utils.h"
#include "kernel_operator.h"

#define LAUNCH_BOUND(N) __attribute__((cce_launch_bounds(N)))

namespace npu {
namespace hkv {
using namespace AscendC;

template <typename K = uint64_t, typename V = float, typename S = uint64_t,
          uint32_t BLOCK_SIZE = 128, int Strategy = -1>
__simt_vf__ __aicore__
LAUNCH_BOUND(BLOCK_SIZE) inline void find_or_insert_ptr_kernel_vf(
    GM_ADDR buckets_gm, GM_ADDR buckets_size_gm, uint64_t buckets_num,
    uint32_t bucket_capacity, uint32_t dim, GM_ADDR keys_gm,
    GM_ADDR value_ptrs_gm, GM_ADDR scores, GM_ADDR key_ptrs_gm, uint64_t n,
    GM_ADDR founds_gm, uint64_t global_epoch, uint32_t blockIdx) {
  using BUCKET = Bucket<K, V, S>;
  uint32_t tx = threadIdx.x;
  uint32_t kv_idx = blockIdx * blockDim.x + tx;

  if (kv_idx >= n) return;
  if (!buckets_gm) return;
  if (!buckets_size_gm) return;
  if (!keys_gm) return;
  if (!value_ptrs_gm) return;
  // if (!key_ptrs_gm) return;
  if (!founds_gm) return;

  __gm__ Bucket<K, V, S>* __restrict__ buckets =
      (__gm__ Bucket<K, V, S>*)buckets_gm;
  __gm__ int32_t* __restrict__ buckets_size = (__gm__ int32_t*)buckets_size_gm;
  __gm__ const K* __restrict__ keys = (__gm__ const K*)keys_gm;
  __gm__ V* __gm__* __restrict__ value_ptrs = (__gm__ V * __gm__*)value_ptrs_gm;
  // __gm__ S* __restrict__ scores,
  __gm__ K* __gm__* __restrict__ key_ptrs = (__gm__ K * __gm__*)key_ptrs_gm;
  __gm__ bool* __restrict__ founds = (__gm__ bool*)founds_gm;

  K key = keys[kv_idx];
  // S score = scores[kv_idx]; // 简化评分计算

  if (IS_RESERVED_KEY<K>(key)) {
    // key_ptrs[kv_idx] = 0;//nullptr;
    return;
  }

  // 计算哈希和桶位置
  const K hashed_key = Murmur3HashDevice(key);
  uint64_t global_idx =
      static_cast<uint64_t>(hashed_key % (buckets_num * bucket_capacity));
  uint32_t key_pos = global_idx % bucket_capacity;
  uint64_t bkt_idx = global_idx / bucket_capacity;

  __gm__ int32_t* bucket_size_ptr = buckets_size + bkt_idx;
  __gm__ Bucket<K, V, S>* bucket = buckets + bkt_idx;
  // K* bucket_keys_ptr = reinterpret_cast<K*>(bucket->keys(0));
  // error: no matching member function for call to 'keys'
  __gm__ K* bucket_keys_ptr = (bucket->keys_ + 0);
  __gm__ V* bucket_values_ptr =
      bucket->vectors;  // reinterpret_cast<V*>(bucket->vectors);

  // 查找或插入逻辑（简化版）
  bool found = false;
  uint32_t target_pos = key_pos;

  for (int offset = 0; offset < bucket_capacity; offset++) {
    uint32_t current_pos = (key_pos + offset) % bucket_capacity;
    // auto current_key = Bucket<K, V, S>::keys(bucket_keys_ptr, current_pos);
    // error: no matching function for call to 'keys'
    auto current_key = bucket_keys_ptr + current_pos;

    // K key_val = current_key->load(cuda::std::memory_order_relaxed);
    K key_val = *current_key;

    if (key_val == key) {
      // 找到现有键
      found = true;
      target_pos = current_pos;
      break;
    } else if (key_val == EMPTY_KEY) {
      // 找到空位，尝试插入
      K expected = EMPTY_KEY;
      auto try_key = Simt::AtomicCas(reinterpret_cast<__gm__ K*>(current_key),
                                     expected, LOCKED_KEY);
      // if (current_key->compare_exchange_strong(expected, LOCKED_KEY)) {
      if (try_key == expected) {
        target_pos = current_pos;
        *current_key = key;
        atomicAdd(bucket_size_ptr, 1);
        found = true;
        break;
      }
    }
  }

  // 设置输出
  if (found) {
    value_ptrs[kv_idx] = bucket_values_ptr + target_pos * dim;
    // key_ptrs[kv_idx] = bucket_keys_ptr +
    // target_pos;//reinterpret_cast<K*>(Bucket<K, V, S>::keys(bucket_keys_ptr,
    // target_pos));
  } else {
    value_ptrs[kv_idx] = nullptr;
    // key_ptrs[kv_idx] = nullptr;
  }

  founds[kv_idx] = found;
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_
