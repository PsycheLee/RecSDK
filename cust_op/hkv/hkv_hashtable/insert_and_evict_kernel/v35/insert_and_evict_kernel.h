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

#ifndef ASCENDC_INSERT_AND_EVICT_KERNEL_H_
#define ASCENDC_INSERT_AND_EVICT_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"
#include "../../../include/types.h"
#include "../../../include/utils.h"
#include "../../../include/score_functor.h"

namespace npu {
namespace hkv {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;

template <typename K = uint64_t, typename V = float, typename S = uint64_t, int Strategy = -1>
__simt_vf__ __aicore__
LAUNCH_BOUND(THREAD_NUM) inline void insert_and_evict_kernel_vf(
    GM_ADDR buckets_addr_gm, GM_ADDR buckets_size_addr_gm, uint64_t capacity,
    uint32_t bucket_capacity, uint32_t dim, GM_ADDR keys_addr_gm, GM_ADDR values_addr_gm,
    GM_ADDR scores_gm, S cur_score, GM_ADDR evicted_keys_addr_gm, GM_ADDR evicted_values_addr_gm,
    GM_ADDR evicted_scores_addr_gm, GM_ADDR d_evicted_counter_addr_gm, uint64_t n, uint64_t thread_all,
    uint64_t global_epoch, uint32_t block_index, uint32_t max_bucket_shift, uint64_t capacity_divisor_magic,
    uint64_t capacity_divisor_shift) {
  if (buckets_addr_gm == nullptr || buckets_size_addr_gm == nullptr) {
    return;
  }
  using ScoreFunctor = ScoreFunctor<K, V, S, Strategy>;

  __gm__ Bucket<K, V, S>* __restrict__ buckets =
      reinterpret_cast<__gm__ Bucket<K, V, S>*>(buckets_addr_gm);
  __gm__ int32_t* __restrict__ buckets_size =
      reinterpret_cast<__gm__ int32_t*>(buckets_size_addr_gm);
  __gm__ const K* __restrict__ keys =
      reinterpret_cast<__gm__ const K*>(keys_addr_gm);
  __gm__ V* __restrict__ values = reinterpret_cast<__gm__ V*>(values_addr_gm);
  __gm__ S* __restrict__ scores = reinterpret_cast<__gm__ S*>(scores_gm);
  __gm__ K* __restrict__ evicted_keys = reinterpret_cast<__gm__ K*>(evicted_keys_addr_gm);
  __gm__ V* __restrict__ evicted_values = reinterpret_cast<__gm__ V*>(evicted_values_addr_gm);
  __gm__ S* __restrict__ evicted_scores = reinterpret_cast<__gm__ S*>(evicted_scores_addr_gm);
  __gm__ uint64_t* __restrict__ d_evicted_counter = reinterpret_cast<__gm__ uint64_t*>(d_evicted_counter_addr_gm);
  S score{static_cast<S>(EMPTY_SCORE)};

  for (uint64_t kv_idx = block_index * blockDim.x + threadIdx.x; kv_idx < n; kv_idx += thread_all) {
    // 1. 每个线程处理一个key
    K key = keys[kv_idx];
    if (IS_RESERVED_KEY<K>(key)) {
      continue;
    }
    score = ScoreFunctor::desired_when_missed(scores, kv_idx, global_epoch,
                                              cur_score);

    // 2. 计算key的hash值 && 定位key
    const K hashed_key = Murmur3HashDevice(key);
    uint64_t global_idx = get_global_idx(hashed_key, capacity_divisor_magic,
                                         capacity_divisor_shift, capacity);
    uint32_t key_pos = global_idx & (bucket_capacity - 1);
    uint64_t bkt_idx = global_idx >> max_bucket_shift;

    __gm__ int32_t* bucket_size = buckets_size + bkt_idx;
    __gm__ Bucket<K, V, S>* bucket = buckets + bkt_idx;
    __gm__ K* bucket_keys = bucket->keys_;
    __gm__ V* bucket_values = bucket->vectors;
    __gm__ S* bucket_scores = bucket->scores_;

    // 3. 遍历桶，找key
    uint32_t target_pos = INVALID_KEY_POS;
    for (uint32_t offset = 0; offset < bucket_capacity; offset++) {
      uint32_t current_pos = (key_pos + offset) % bucket_capacity;
      auto current_key_ptr = bucket_keys + current_pos;
      auto current_key = *current_key_ptr;
      // 3.1 找到key
      if (current_key == key) {
        auto try_key = Simt::AtomicCas(current_key_ptr, current_key, LOCKED_KEY);
        // 抢占成功
        if (try_key == current_key) {
          target_pos = current_pos;
          ScoreFunctor::update_score_only(bucket_keys, target_pos, scores,
                                          kv_idx, score, bucket_capacity,
                                          false);
          break;
        }
        // 3.2 找到空位
      } else if (current_key == EMPTY_KEY) {
        auto try_key = Simt::AtomicCas(current_key_ptr, EMPTY_KEY, LOCKED_KEY);
        // 抢占成功
        if (try_key == EMPTY_KEY) {
          target_pos = current_pos;
          ScoreFunctor::update_with_digest(bucket_keys, target_pos, scores,
                                           kv_idx, score, bucket_capacity,
                                           get_digest<K>(key), true);
          atomicAdd(bucket_size, 1);
          break;
        }
      }
    }

    // 4. 开始准入淘汰
    bool is_evicted = false;
    uint64_t evicted_idx = 0;
    while (target_pos == INVALID_KEY_POS) {
      S min_score = MAX_SCORE;
      uint32_t min_pos = target_pos;
      // 4.1 遍历桶，找最小值
      for (uint32_t current_pos = 0; current_pos < bucket_capacity;
           current_pos++) {
        auto current_score = __ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(bucket_scores + current_pos);
        auto current_key = __ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(bucket_keys + current_pos);
        if (current_score < min_score && current_key != LOCKED_KEY && current_key != EMPTY_KEY) {
          min_score = current_score;
          min_pos = current_pos;
        }
      }
      // 4.2 分数不足，无法准入，淘汰设置为待插入的key
      if (score < min_score) {
        evicted_idx = atomicAdd(d_evicted_counter, 1);
        evicted_keys[evicted_idx] = key;
        if (evicted_scores != nullptr) {
          evicted_scores[evicted_idx] = score;
        }
        break;
      }
      auto current_key_ptr = bucket_keys + min_pos;
      auto current_key = __ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(current_key_ptr);
      if (current_key != LOCKED_KEY && current_key != EMPTY_KEY) {
        auto try_key = Simt::AtomicCas(current_key_ptr, current_key, LOCKED_KEY);
        // 抢占成功
        if (try_key == current_key) {
          if (min_score >= __ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(bucket_scores + min_pos)) {
            target_pos = min_pos;
            ScoreFunctor::update_with_digest(bucket_keys, target_pos, scores,
                                             kv_idx, score, bucket_capacity,
                                             get_digest<K>(key), true);
            if (current_key == RECLAIM_KEY) {
              atomicAdd(bucket_size, 1);
            } else {
              evicted_idx = atomicAdd(d_evicted_counter, 1);
              evicted_keys[evicted_idx] = current_key;
              if (evicted_scores != nullptr) {
                evicted_scores[evicted_idx] = min_score;
              }
              is_evicted = true;
            }
          } else {
            (void)Simt::AtomicExch(current_key_ptr, current_key);
          }
        }
      }
    }

    // 5. 抢占成功，写入value，写入evicted_values
    if (target_pos != INVALID_KEY_POS) {
      if (is_evicted) {
        for (uint32_t i = 0; i < dim; i++) {
          __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(
            evicted_values + evicted_idx * dim + i, bucket_values[target_pos * dim + i]);
        }
      }
      size_t bucket_value_start = target_pos * dim;
      size_t value_start = kv_idx * dim;
      for (uint32_t i = 0; i < dim; i++) {
        __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(
            bucket_values + bucket_value_start + i, values[value_start + i]);
      }
      __threadfence();

      // key也是原子标记位，所有key的操作必须原子化
      (void)Simt::AtomicExch(bucket_keys + target_pos, key);
    } else {
      for (uint32_t i = 0; i < dim; i++) {
        __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
              L1CacheType::NON_CACHEABLE>(
            evicted_values + evicted_idx * dim + i, values[kv_idx * dim + i]);
      }
    }
  }
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_INSERT_AND_EVICT_KERNEL_H_
