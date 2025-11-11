/*
 * Copyright (c) 2022, NVIDIA CORPORATION.
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <stddef.h>
#include <cstdint>
#include "cuda2npu.h"

namespace npu {
namespace hkv {

/**
 * Shorthand for a Key-Value-score tuple.
 */
template <class K, class V, class S>
struct KVM {
  K key;
  V* value;
  S score;
};

// Storage size.
// using byte16 = uint4;
// using byte8 = uint2;
using byte4 = uint32_t;
using byte2 = uint16_t;
using byte = uint8_t;

// Digest.
using D = byte;
constexpr uint64_t DEFAULT_EMPTY_KEY = UINT64_C(0xFFFFFFFFFFFFFFFF);
constexpr uint64_t DEFAULT_RECLAIM_KEY = UINT64_C(0xFFFFFFFFFFFFFFFE);
constexpr uint64_t DEFAULT_LOCKED_KEY = UINT64_C(0xFFFFFFFFFFFFFFFD);

constexpr uint64_t DEFAULT_RESERVED_KEY_MASK = UINT64_C(0xFFFFFFFFFFFFFFFC);
constexpr uint64_t DEFAULT_VACANT_KEY_MASK = UINT64_C(0xFFFFFFFFFFFFFFFE);

constexpr uint64_t MAX_SCORE = UINT64_C(0xFFFFFFFFFFFFFFFF);
constexpr uint64_t EMPTY_SCORE = UINT64_C(0);
constexpr uint64_t IGNORED_GLOBAL_EPOCH = UINT64_C(0xFFFFFFFFFFFFFFFF);

static uint64_t EMPTY_KEY_CPU = DEFAULT_EMPTY_KEY;
constexpr uint64_t EMPTY_KEY = DEFAULT_EMPTY_KEY;
constexpr uint64_t RECLAIM_KEY = DEFAULT_RECLAIM_KEY;
constexpr uint64_t LOCKED_KEY = DEFAULT_LOCKED_KEY;

constexpr uint64_t RESERVED_KEY_MASK_1 = DEFAULT_RESERVED_KEY_MASK;
constexpr uint64_t RESERVED_KEY_MASK_2 = DEFAULT_RESERVED_KEY_MASK;
constexpr uint64_t VACANT_KEY_MASK_1 = DEFAULT_VACANT_KEY_MASK;
constexpr uint64_t VACANT_KEY_MASK_2 = DEFAULT_VACANT_KEY_MASK;

constexpr int MAX_RESERVED_KEY_BIT = 62;

#if defined(__CCE__)
template <class K>
__aicore__ inline bool IS_RESERVED_KEY(K key) {
  return (RESERVED_KEY_MASK_1 & key) == RESERVED_KEY_MASK_2;
}
#endif

// template <typename K>
// __aicore__ bool IS_RESERVED_KEY(K key) {
//   return (RESERVED_KEY_MASK_1 & key) == RESERVED_KEY_MASK_2;
// }

template <class K>
bool IS_VACANT_KEY(K key) {
  return (VACANT_KEY_MASK_1 & key) == VACANT_KEY_MASK_2;
}

#if !defined(__CCE__)
static aclError init_reserved_keys(int index) {
  if (index < 1 || index > MAX_RESERVED_KEY_BIT) {
    // index = 0 is the default,
    // index = 62 is the maximum index can be set for reserved keys.
    return ACL_SUCCESS;
  }
  uint64_t reservedKeyMask1 = ~(UINT64_C(3) << index);
  uint64_t reservedKeyMask2 = reservedKeyMask1 & ~UINT64_C(1);
  // uint64_t vacantKeyMask1 = ~(UINT64_C(1) << index);
  // uint64_t vacantKeyMask2 = vacantKeyMask1 & ~UINT64_C(1);

  uint64_t emptyKey = reservedKeyMask2 | (UINT64_C(3) << index);
  // uint64_t reclaimKey = vacantKeyMask2;
  // uint64_t lockedKey = emptyKey & ~(UINT64_C(2) << index);
  EMPTY_KEY_CPU = emptyKey;

  // CUDA_CHECK(cudaMemcpyToSymbol(EMPTY_KEY, &emptyKey, sizeof(uint64_t)));
  // CUDA_CHECK(cudaMemcpyToSymbol(RECLAIM_KEY, &reclaimKey, sizeof(uint64_t)));
  // CUDA_CHECK(cudaMemcpyToSymbol(LOCKED_KEY, &lockedKey, sizeof(uint64_t)));

  // CUDA_CHECK(cudaMemcpyToSymbol(RESERVED_KEY_MASK_1, &reservedKeyMask1,
  //                               sizeof(uint64_t)));
  // CUDA_CHECK(cudaMemcpyToSymbol(RESERVED_KEY_MASK_2, &reservedKeyMask2,
  //                               sizeof(uint64_t)));
  // CUDA_CHECK(
  //     cudaMemcpyToSymbol(VACANT_KEY_MASK_1, &vacantKeyMask1, sizeof(uint64_t)));
  // CUDA_CHECK(
  //     cudaMemcpyToSymbol(VACANT_KEY_MASK_2, &vacantKeyMask2, sizeof(uint64_t)));
  return ACL_SUCCESS;
}
#endif

template <class K>
using AtomicKey = K; //cuda::atomic<K, cuda::thread_scope_device>;

template <class S>
using AtomicScore = S; //cuda::atomic<S, cuda::thread_scope_device>;

template <class T>
using AtomicPos = T; //cuda::atomic<T, cuda::thread_scope_device>;

template <class K, class V, class S>
struct Bucket {
  //AtomicKey<K>* keys_;
  __gm__ K* keys_;
  /// TODO: compute the pointer of scores and digests using bucket_max_size
  // AtomicScore<S>* scores_;
  __gm__ S* scores_;
  /// @brief not visible to users
  D* digests_;
  __gm__ V* vectors;  // Pinned memory or HBM

  D* digests(int index) const {
    return digests_ + index;
  }

  // __forceinline__ __device__ AtomicKey<K>* keys(int index) const {
  //   return keys_ + index;
  // }
  __gm__  __forceinline__ __device__ K* keys(int index) const {
    return keys_ + index;
  }

  AtomicScore<S>* scores(int index) const {
    return scores_ + index;
  }

  K** keys_addr() {
    return reinterpret_cast<K**>(&keys_);
  }

  // static __forceinline__ __device__ AtomicKey<K>* keys(K* keys,
  //                                                      uint32_t offset) {
  //   return reinterpret_cast<AtomicKey<K>*>(keys) + offset;
  // }
  static __forceinline__ __device__ K* keys(K* keys,
                                                       uint32_t offset) {
    return reinterpret_cast<K*>(keys) + offset;
  }

  static D* digests(K* keys,
                                               uint32_t bucket_capacity,
                                               uint32_t offset) {
    //bucket_capacity = std::max(bucket_capacity, 128U);
    bucket_capacity = bucket_capacity > 128U ? bucket_capacity : 128U;
    return reinterpret_cast<D*>(keys) - bucket_capacity + offset;
  }

  static S* scores(K* keys, uint32_t bucket_capacity,
                                              uint32_t offset) {
    return reinterpret_cast<S*>(keys + bucket_capacity) + offset;
  }
};

template <class K, class V, class S>
struct Table {
  Bucket<K, V, S>* buckets;
  // Mutex* locks;                 // mutex for write buckets
  int* buckets_size;            // size of each buckets.
  V** slices;                   // Handles of the HBM/ HMEM slices.
  size_t dim;                   // Dimension of the `vectors`.
  size_t bytes_per_slice;       // Size by byte of one slice.
  size_t num_of_memory_slices;  // Number of vectors memory slices.
  size_t capacity = 134217728;  // Initial capacity.
  size_t max_size = 0xFFFFFFFFFFFFFFFF;
      // std::numeric_limits<uint64_t>::max();  // Up limit of the table capacity.
  size_t buckets_num;                        // Number of the buckets.
  size_t bucket_max_size = 128;              // Volume of each buckets.
  size_t max_hbm_for_vectors = 0;            // Max HBM allocated for vectors
  size_t remaining_hbm_for_vectors = 0;  // Remaining HBM allocated for vectors
  size_t num_of_buckets_per_alloc = 1;   // Number of buckets allocated in each
                                         // HBM allocation, must be power of 2.
  bool is_pure_hbm = true;               // unused
  bool primary = true;                   // unused
  int slots_offset = 0;                  // unused
  int slots_number = 0;                  // unused
  int device_id = 0;                     // Device id
  int tile_size;
};

enum class OccupyResult {
  INITIAL,         ///< Initial status
  CONTINUE,        ///< Insert did not succeed, continue trying to insert
  OCCUPIED_EMPTY,  ///< New pair inserted successfully
  OCCUPIED_RECLAIMED,
  DUPLICATE,  ///< Insert did not succeed, key is already present
  EVICT,      ///< Insert succeeded by evicting one key with minimum score.
  REFUSED,    ///< Insert did not succeed, insert score is too low.
  ILLEGAL,    ///< Illegal state, and don't need to do anything.
};

enum class OverrideResult {
  INITIAL,   ///< Initial status
  CONTINUE,  ///< Override did not succeed, continue trying to override
  SUCCESS,   ///< Override successfully
  REFUSED,   ///< Override is refused.
};

/* This struct is mainly for keeping the code readable, it should be strictly
 * consistent with `EvictStrategy::EvictStrategyEnum`.
 */
struct EvictStrategyInternal {
  constexpr static int kLru = 0;         ///< LRU mode.
  constexpr static int kLfu = 1;         ///< LFU mode.
  constexpr static int kEpochLru = 2;    ///< Epoch + LRU mode.
  constexpr static int kEpochLfu = 3;    ///< Epoch + LFU mode.
  constexpr static int kCustomized = 4;  ///< Customized mode.
};

}  // namespace hkv
}  // namespace npu
