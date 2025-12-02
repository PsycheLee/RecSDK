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

#ifndef ASCENDC_EXPORT_BATCH_KERNEL_H_
#define ASCENDC_EXPORT_BATCH_KERNEL_H_

#include <kernel_operator.h>
#include <cstdint>
#include "../../../include/types.h"
#include "../../../include/utils.h"

namespace npu {
namespace hkv {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;

template <class K, class V, class S>
__simt_vf__ __aicore__
LAUNCH_BOUND(THREAD_NUM) inline void dump_kernel_vf(GM_ADDR table_gm,
                            GM_ADDR buckets_gm, GM_ADDR key_gm,
                            GM_ADDR val_gm, GM_ADDR score_gm,
                            const size_t offset, const size_t search_length,
                            const uint64_t total_thread_num,
                            GM_ADDR dump_counter_gm,
                            __ubuf__ KVM<K, V, S>* block_tuples,
                            __ubuf__ uint32_t* block_acc,
                            __ubuf__ uint32_t* global_acc, uint32_t blockIdx) {
  __gm__ Table<K, V, S>* __restrict__ table = (__gm__ Table<K, V, S>*)table_gm;
  __gm__ Bucket<K, V, S>* __restrict__ buckets = (__gm__ Bucket<K, V, S>*)buckets_gm;
  __gm__ K* __restrict__ d_key = (__gm__ K *)key_gm;
  __gm__ V* __restrict__ d_val = (__gm__ V *)val_gm;
  __gm__ S* __restrict__ d_score = (__gm__ S *)score_gm;
  __gm__ size_t* __restrict__ d_dump_counter = (__gm__ size_t*)dump_counter_gm;
//   extern __shared__ unsigned char s[];
//   KVM<K, V, S>* const block_tuples{reinterpret_cast<KVM<K, V, S>*>(s)};

  const size_t bucket_max_size{table->bucket_max_size};
  const size_t dim{table->dim};

//   __shared__ size_t block_acc;
//   __shared__ size_t global_acc;
  size_t tid{blockIdx * blockDim.x + threadIdx.x};
  for (; tid < search_length; tid += total_thread_num) {
    
    if (threadIdx.x == 0) {
        block_acc[0] = 0;
    }
    AscendC::Simt::ThreadBarrier();
    // __syncthreads();

    // Bucket<K, V, S>* const bucket{&buckets[(tid + offset) / bucket_max_size]};
    __gm__ Bucket<K, V, S>* bucket = buckets + (tid + offset) / bucket_max_size;
    __gm__ K* bucket_keys_ptr = bucket->keys_;
    __gm__ V* bucket_values_ptr = bucket->vectors;
    __gm__ S* bucket_scores_ptr = bucket->scores_;

    const int key_idx{static_cast<int>((tid + offset) % bucket_max_size)};
    const K key{bucket_keys_ptr[key_idx]};//

    if (!IS_RESERVED_KEY<K>(key)) {
    size_t local_index{AscendC::Simt::AtomicAdd(block_acc, 1u)};
    block_tuples[local_index].key = key;
    for (int i{0}; i < static_cast<int>(dim); ++i) {
        block_tuples[local_index].value[i] = bucket_values_ptr[key_idx * dim + i];
    }
    block_tuples[local_index].score = bucket_scores_ptr[key_idx];
    // block_tuples[local_index] = {
    //     key, &bucket->vectors[key_idx * dim],
    //     *(bucket->scores(key_idx))};
    }
    // block_tuples[local_index] = {
    //     key, &bucket->vectors[key_idx * dim],
    //     bucket->scores(key_idx)->load(cuda::std::memory_order_relaxed)};
    // }
    AscendC::Simt::ThreadBarrier();
    // __syncthreads();

    if (threadIdx.x == 0) {
        global_acc[0] = AscendC::Simt::AtomicAdd(d_dump_counter, static_cast<size_t>(block_acc[0]));
    }
    AscendC::Simt::ThreadBarrier();
    // __syncthreads();

    if (threadIdx.x < block_acc[0]) {
        __ubuf__ const KVM<K, V, S>& tuple{block_tuples[threadIdx.x]};

        const size_t j{global_acc[0] + threadIdx.x};
        d_key[j] = tuple.key;
        for (int i{0}; i < dim; ++i) {
        d_val[j * dim + i] = tuple.value[i];
        }
        if (d_score != nullptr) {
        d_score[j] = tuple.score;
        }
    }
  }
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_