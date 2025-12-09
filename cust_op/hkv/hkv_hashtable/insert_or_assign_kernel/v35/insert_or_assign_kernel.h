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

#ifndef ASCENDC_INSERT_OR_ASSIGN_KERNEL_H_
#define ASCENDC_INSERT_OR_ASSIGN_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"
#include "../../../include/types.h"
#include "../../../include/utils.h"
#include "../../../include/score_functor.h"

#define LAUNCH_BOUND(N) __attribute__((cce_launch_bounds(N)))

namespace npu {
namespace hkv {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;

template <typename K = uint64_t, typename V = float, typename S = uint64_t, int Strategy = -1>
__simt_vf__ __aicore__
LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void insert_or_assign_kernel_vf(
    GM_ADDR buckets_addr_gm, GM_ADDR buckets_size_addr_gm, uint64_t buckets_num,
    size_t bucket_max_size, size_t dim, GM_ADDR keys_addr_gm,
    GM_ADDR values_addr_gm, GM_ADDR scores_gm, S cur_score, uint64_t n, uint64_t thread_all,
    uint64_t global_epoch, uint32_t block_index) {
  if (buckets_addr_gm == nullptr) {
    return;
  }
  if (buckets_size_addr_gm == nullptr) {
    return;
  }
  if (keys_addr_gm == nullptr) {
    return;
  }
  if (values_addr_gm == nullptr) {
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
  S score{static_cast<S>(EMPTY_SCORE)};

  for (uint64_t kv_idx = block_index * blockDim.x + threadIdx.x; kv_idx < n; kv_idx += thread_all) {
    // 1. 每个线程处理一个key
    K key = keys[kv_idx];
    if (IS_RESERVED_KEY<K>(key)) {
      return;
    }
    score = ScoreFunctor::desired_when_missed(scores, kv_idx, global_epoch, cur_score);

    // 2. 计算key的hash值 && 定位key
    const K hashed_key = Murmur3HashDevice(key);
    uint64_t global_idx =
        static_cast<uint64_t>(hashed_key % (buckets_num * bucket_max_size));
    uint64_t key_pos = global_idx % bucket_max_size;
    uint64_t bkt_idx = global_idx / bucket_max_size;

    __gm__ int32_t* bucket_size = buckets_size + bkt_idx;
    __gm__ Bucket<K, V, S>* bucket = buckets + bkt_idx;
    __gm__ K* bucket_keys = bucket->keys_;
    __gm__ V* bucket_values = bucket->vectors;
    __gm__ S* bucket_scores = bucket->scores_;
    __gm__ D* bucket_digests = bucket->digests_;

    // 3. 遍历桶，找key
    size_t target_pos = INVALID_KEY_POS;
    for (size_t offset = 0; offset < bucket_max_size; offset++) {
      size_t current_pos = (key_pos + offset) % bucket_max_size;
      auto current_key_ptr = bucket_keys + current_pos;
      auto current_key = *current_key_ptr;
      // 3.1 找到key
      if (current_key == key) {
        auto try_key = Simt::AtomicCas(current_key_ptr, current_key, LOCKED_KEY);
        // 抢占成功
        if (try_key == current_key) {
          target_pos = current_pos;
          ScoreFunctor::update_with_digest(bucket_keys, target_pos, scores,
            kv_idx, score, bucket_max_size, get_digest<K>(key), false);
          break;
        }
        // 3.2 找到空位
      } else if (current_key == EMPTY_KEY) {
        auto try_key = Simt::AtomicCas(current_key_ptr, EMPTY_KEY, LOCKED_KEY);
        // 抢占成功
        if (try_key == EMPTY_KEY) {
          target_pos = current_pos;
          ScoreFunctor::update_with_digest(bucket_keys, target_pos, scores,
            kv_idx, score, bucket_max_size, get_digest<K>(key), true);
          atomicAdd(bucket_size, 1);
          break;
        }
      }
    }

    // 4. 开始准入淘汰
    if (target_pos == INVALID_KEY_POS) {
      S min_score = MAX_SCORE;
      size_t min_pos = target_pos;
      // 4.1 遍历桶，找最小值
      for (size_t current_pos = 0; current_pos < bucket_max_size;
           current_pos++) {
        auto current_score = bucket_scores[current_pos];
        if (current_score < min_score && bucket_keys[current_pos] != LOCKED_KEY) {
          min_score = current_score;
          min_pos = current_pos;
        }
      }
      // 4.2 分数不足，无法准入
      if (score > min_score) {
        auto current_key_ptr = bucket_keys + min_pos;
        auto current_key = *current_key_ptr;
        if (current_key != LOCKED_KEY) {
          auto try_key = Simt::AtomicCas(current_key_ptr, current_key, LOCKED_KEY);
          // 抢占成功
          if (try_key == current_key) {
            if (min_score >= bucket_scores[min_pos]) {
              target_pos = min_pos;
              ScoreFunctor::update_with_digest(bucket_keys, target_pos, scores,
                kv_idx, score, bucket_max_size, get_digest<K>(key), true);
            } else {
              (void)Simt::AtomicExch(current_key_ptr, current_key);
            }
          }
        }
      }
    }

    // 5. 抢占成功，写入value
    if (target_pos != INVALID_KEY_POS) {
      size_t bucket_value_start = target_pos * dim;
      size_t value_start = kv_idx * dim;
      for (size_t i = 0; i < dim; i++) {
        bucket_values[bucket_value_start + i] = values[value_start + i];
      }

      // key也是原子标记位，所有key的操作必须原子化
      (void)Simt::AtomicExch(bucket_keys + target_pos, key);
    }
  }
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_INSERT_OR_ASSIGN_KERNEL_H_
