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
// #include <cuda/atomic>
// #include <cuda/std/semaphore>
#include "debug.h"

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

template <class K>
bool IS_RESERVED_KEY(K key) {
  return (RESERVED_KEY_MASK_1 & key) == RESERVED_KEY_MASK_2;
}

template <class K>
bool IS_VACANT_KEY(K key) {
  return (VACANT_KEY_MASK_1 & key) == VACANT_KEY_MASK_2;
}

}  // namespace hkv
}  // namespace npu
