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
#include <limits>
#include "cuda2npu.h"
#include "utils.h"
namespace npu {
namespace hkv {

/**
 * Shorthand for a Key-Value-score tuple.
 */
template <class K, class V, class S>
struct KVM {
  K key;
  __gm__ V* value;
  S score;
};

#if (!defined(__CCE__))
struct uint4 {
  uint32_t x, y, z, w;
};

struct uint2 {
  uint32_t x, y;
};
#endif

// Storage size.
using byte16 = uint4;
using byte8 = uint2;
using byte4 = uint32_t;
using byte2 = uint16_t;
using byte = uint8_t;

// Digest.
using D = byte;
// Vector Type of digests for memory access.
using VecD_Load = byte16;
// Vector Type of digests for computation.
using VecD_Comp = byte4;

constexpr uint64_t DEFAULT_EMPTY_KEY = UINT64_C(0xFFFFFFFFFFFFFFFF);
constexpr uint64_t DEFAULT_RECLAIM_KEY = UINT64_C(0xFFFFFFFFFFFFFFFE);
constexpr uint64_t DEFAULT_LOCKED_KEY = UINT64_C(0xFFFFFFFFFFFFFFFD);

constexpr uint64_t DEFAULT_RESERVED_KEY_MASK = UINT64_C(0xFFFFFFFFFFFFFFFC);
constexpr uint64_t DEFAULT_VACANT_KEY_MASK = UINT64_C(0xFFFFFFFFFFFFFFFE);

constexpr uint64_t MAX_SCORE = UINT64_C(0xFFFFFFFFFFFFFFFF);
constexpr uint64_t EMPTY_SCORE = UINT64_C(0);
constexpr uint64_t IGNORED_GLOBAL_EPOCH = UINT64_C(0xFFFFFFFFFFFFFFFF);

constexpr uint64_t EMPTY_KEY_CPU = DEFAULT_EMPTY_KEY;
constexpr uint64_t EMPTY_KEY = DEFAULT_EMPTY_KEY;
constexpr uint64_t RECLAIM_KEY = DEFAULT_RECLAIM_KEY;
constexpr uint64_t LOCKED_KEY = DEFAULT_LOCKED_KEY;

constexpr uint64_t RESERVED_KEY_MASK_1 = DEFAULT_RESERVED_KEY_MASK;
constexpr uint64_t RESERVED_KEY_MASK_2 = DEFAULT_RESERVED_KEY_MASK;
constexpr uint64_t VACANT_KEY_MASK_1 = DEFAULT_VACANT_KEY_MASK;
constexpr uint64_t VACANT_KEY_MASK_2 = DEFAULT_VACANT_KEY_MASK;

constexpr uint32_t INVALID_KEY_POS = std::numeric_limits<uint32_t>::max();

constexpr int MAX_RESERVED_KEY_BIT = 62;

template <typename K>
__forceinline__ __device__ D empty_digest() {
  const K hashed_key = Murmur3HashDevice(static_cast<K>(EMPTY_KEY));
  return static_cast<D>(hashed_key >> 32);
}

__forceinline__ __device__ uint32_t vcmpeq4(uint32_t a, uint32_t b) {
  uint32_t eq = ~(a ^ b);
  uint32_t mask0 = ((eq >> 0) & 0xFF) == 0xFF ? 0x000000FF : 0;
  uint32_t mask1 = ((eq >> 8) & 0xFF) == 0xFF ? 0x0000FF00 : 0;
  uint32_t mask2 = ((eq >> 16) & 0xFF) == 0xFF ? 0x00FF0000 : 0;
  uint32_t mask3 = ((eq >> 24) & 0xFF) == 0xFF ? 0xFF000000 : 0;

  return mask0 | mask1 | mask2 | mask3;
}

template <typename K>
__forceinline__ __device__ D get_digest(const K& key) {
  const K hashed_key = Murmur3HashDevice(key);
  return static_cast<D>(hashed_key >> 32);
}

template <typename K>
__forceinline__ __device__ VecD_Comp digests_from_hashed(const K& hashed_key) {
  D digest = static_cast<D>(hashed_key >> 32);
  // Set every byte in VecD_Comp to `digest`.
  return static_cast<VecD_Comp>(digest) * 0x01010101U;
}

template <typename K>
__forceinline__ __device__ VecD_Comp empty_digests() {
  D digest = empty_digest<K>();
  // Set every byte in VecD_Comp to `digest`.
  return static_cast<VecD_Comp>(digest) * 0x01010101U;
}

// Position alignment.
template <uint32_t ALIGN_SIZE>
__forceinline__ __device__ uint32_t align_to(uint32_t& pos) {
  constexpr uint32_t MASK = 0xffffffffU - (ALIGN_SIZE - 1);
  return pos & MASK;
}

__forceinline__ __device__ uint32_t get_start_position(
    const uint64_t& global_idx, const uint64_t& bucket_capacity) {
  uint32_t start_idx = global_idx & (bucket_capacity - 1);
  start_idx -= start_idx % 4;
  return start_idx;
}

#if defined(__CCE__)
template <class K>
__aicore__ inline bool IS_RESERVED_KEY(K key) {
  return (RESERVED_KEY_MASK_1 & key) == RESERVED_KEY_MASK_2;
}
#endif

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
  return ACL_SUCCESS;
}
#endif

template <class K, class V, class S>
struct Bucket {
  __gm__ K* keys_;
  __gm__ S* scores_;
  /// @brief not visible to users
  __gm__ D* digests_;
  __gm__ V* vectors;  // Pinned memory or HBM

  D* digests(int index) const { return digests_ + index; }

  __gm__ __forceinline__ __device__ K* keys(int index) const {
    return keys_ + index;
  }

  __gm__ __forceinline__ __device__ S* scores(int index) const {
    return scores_ + index;
  }

  K** keys_addr() { return reinterpret_cast<K**>(&keys_); }

  static __forceinline__ __device__ __gm__ K* keys(__gm__ K* keys,
                                                   uint32_t offset) {
    return reinterpret_cast<__gm__ K*>(keys) + offset;
  }

  static __forceinline__ __device__ __gm__ D* digests(__gm__ K* keys,
                                                      uint32_t bucket_capacity,
                                                      uint32_t offset) {
    bucket_capacity = bucket_capacity > 128U ? bucket_capacity : 128U;
    return reinterpret_cast<__gm__ D*>(keys) - bucket_capacity + offset;
  }

  static __forceinline__ __device__ __gm__ S* scores(__gm__ K* keys,
                                                     uint32_t bucket_capacity,
                                                     uint32_t offset) {
    return reinterpret_cast<__gm__ S*>(keys + bucket_capacity) + offset;
  }
};

template <class T = int>
class Lock {
  mutable T _lock;

 public:
  __device__ Lock() : _lock{1} {}
};

using Mutex = Lock<>;

template <class K, class V, class S>
struct Table {
  __gm__ Bucket<K, V, S>* buckets;
  __gm__ Mutex* locks;                   // mutex for write buckets
  __gm__ int* buckets_size;              // size of each buckets.
  __gm__ V** slices;                     // Handles of the HBM/ HMEM slices.
  size_t dim;                            // Dimension of the `vectors`.
  size_t bytes_per_slice;                // Size by byte of one slice.
  size_t num_of_memory_slices;           // Number of vectors memory slices.
  size_t capacity = 134217728;           // Initial capacity.
  size_t max_size = 0xFFFFFFFFFFFFFFFF;  // Up limit of the table capacity.
  size_t buckets_num;                    // Number of the buckets.
  size_t bucket_max_size = 128;          // Volume of each buckets.
  size_t max_hbm_for_vectors = 0;        // Max HBM allocated for vectors
  size_t remaining_hbm_for_vectors = 0;  // Remaining HBM allocated for vectors
  size_t num_of_buckets_per_alloc = 1;   // Number of buckets allocated in each
                                         // HBM allocation, must be power of 2.
  bool is_pure_hbm = true;               // unused
  bool primary = true;                   // unused
  int slots_offset = 0;                  // unused
  int slots_number = 0;                  // unused
  int device_id = 0;                     // Device id
  int tile_size;
  uint32_t max_bucket_shift = 0;         // log2(bucket_max_size) for kernel
  uint64_t capacity_divisor_magic = 0;   // quick div magic for kernel
  uint64_t capacity_divisor_shift = 0;   // quick div shift for kernel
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
