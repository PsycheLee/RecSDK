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

#include <stdarg.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include "cuda2npu.h"

namespace npu {
namespace hkv {

inline void __npuCheckError(const char* file, const int line) {
#ifdef NPU_ERROR_CHECK
  char* err = aclGetRecentErrMsg();
  if (nullptr != err) {
    fprintf(stderr, "aclGetRecentErrMsg() failed at %s:%i : %s\n", file, line,
            (err));
    exit(-1);
  }

  // More careful checking. However, this will affect performance.
  // Comment away if needed.
  aclError val = aclrtSynchronizeDevice();
  if (ACL_SUCCESS != val) {
    fprintf(stderr, "aclGetRecentErrMsg() with sync failed at %s:%i : %s\n",
            file, line, aclGetRecentErrMsg());
    exit(-1);
  }
#endif

  return;
}
#define NpuCheckError() npu::hkv::__npuCheckError(__FILE__, __LINE__)

#if (!defined(__CCE__))  //&& (!defined (__DAV_VEC__))
static inline size_t SAFE_GET_GRID_SIZE(size_t N, int block_size) {
  return ((N) > std::numeric_limits<int>::max())
             ? (((1 << 30) - 1) / block_size + 1)
             : (((N)-1) / block_size + 1);
}
#endif

static inline int SAFE_GET_BLOCK_SIZE(int block_size, int device = -1) {
  return std::min(2048, block_size);
}

inline uint64_t Murmur3HashHost(const uint64_t& key) {
  uint64_t k = key;
  k ^= k >> 33;
  k *= UINT64_C(0xff51afd7ed558ccd);
  k ^= k >> 33;
  k *= UINT64_C(0xc4ceb9fe1a85ec53);
  k ^= k >> 33;
  return k;
}

#if defined(__CCE__)
__inline__ __device__ uint64_t Murmur3HashDevice(uint64_t const& key) {
  uint64_t k = key;
  k ^= k >> 33;
  k *= UINT64_C(0xff51afd7ed558ccd);
  k ^= k >> 33;
  k *= UINT64_C(0xc4ceb9fe1a85ec53);
  k ^= k >> 33;
  return k;
}
#endif

static inline size_t GB(size_t n) { return n << 30; }

static inline size_t MB(size_t n) { return n << 20; }

static inline size_t KB(size_t n) { return n << 10; }

constexpr inline bool ispow2(unsigned x) { return x && (!(x & (x - 1))); }

}  // namespace hkv
}  // namespace npu
