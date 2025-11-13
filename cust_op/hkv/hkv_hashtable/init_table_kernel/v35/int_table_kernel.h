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
 * \file init_table_kernel.h
 * \brief init_table_kernel
 */

#ifndef ASCENDC_INIT_TABLE_KERNEL_H_
#define ASCENDC_INIT_TABLE_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include "kernel_operator.h"
#include "../../../include/bucket_type.h"
#include "../../../include/utils.h"

#define LAUNCH_BOUND(N) __attribute__((cce_launch_bounds(N)))

namespace npu {
namespace hkv {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif

template <class K, class V, class S>
__simt_vf__ __aicore__ LAUNCH_BOUND(1) inline void allocate_bucket_vectors_vf(GM_ADDR buckets_gm,
                                        const size_t index, GM_ADDR address_gm) {
  __gm__ Bucket<K, V, S>* __restrict buckets = (__gm__ Bucket<K, V, S>*)buckets_gm;
  __gm__ V* address = (__gm__ V*)address_gm;
  buckets[index].vectors = address;
}

template <class K, class V, class S>
__simt_vf__ __aicore__ LAUNCH_BOUND(1) inline void allocate_bucket_others_vf(GM_ADDR buckets_gm,
                                       size_t total_size_per_bucket,
                                       size_t num_of_buckets,
                                       const int start_index, GM_ADDR address_gm,
                                       const uint32_t reserve_size,
                                       const size_t bucket_max_size) {
  __gm__ Bucket<K, V, S>* __restrict buckets = (__gm__ Bucket<K, V, S>*)buckets_gm;
  __gm__ K* address = (__gm__ K*)address_gm;
  for (size_t step = 0; step < num_of_buckets; step++) {
    size_t index = start_index + step;
    //buckets[index].digests_ = address;
    buckets[index].keys_ = address;
        //reinterpret_cast<AtomicKey<K>*>(buckets[index].digests_ + reserve_size);
    //buckets[index].scores_ = reinterpret_cast<AtomicScore<S>*>(
    buckets[index].scores_ = (__gm__ S*)(address_gm + bucket_max_size);
    address += total_size_per_bucket;
  }
}

template <class K, class V, class S>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void create_atomic_keys_vf(__gm__ Bucket<K, V, S>* __restrict buckets,
                                                                           const size_t start, const size_t end,
                                                                           const size_t bucket_max_size,
                                                                           uint32_t blockIdx)
{
  size_t tid = (blockIdx * blockDim.x) + threadIdx.x;
  if (start + tid < end) {
    for (size_t i = 0; i < bucket_max_size; i++)
      buckets[start + tid].keys_[i] = static_cast<K>(EMPTY_KEY);
  }
}

}  // namespace hkv
}  // namespace npu

#endif // ASCENDC_INIT_TABLE_KERNEL_H_
