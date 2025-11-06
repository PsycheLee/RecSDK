/**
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

/*!
 * \file find_or_insert_ptr_kernel.cpp
 * \brief find_or_insert_ptr_kernel
 */

#include "kernel_operator.h"
//#include "../inc/hashtable_tiling.h"
#include "./v35/find_or_insert_ptr_kernel.h"
#include <cstdint>

using namespace npu::hkv;

// template <typename K = uint64_t, typename V = float, typename S = uint64_t,
//           uint32_t BLOCK_SIZE = 128, int Strategy = -1>
// extern "C" __global__ __aicore__ void find_or_insert_ptr_kernel(
//     __gm__ Bucket<uint64_t, float, uint64_t>* __restrict__ buckets, __gm__ int32_t* __restrict__ buckets_size, const uint64_t buckets_num,
//     uint32_t bucket_capacity, const uint32_t dim, __gm__ const K* __restrict__ keys, __gm__ V** __restrict__ value_ptrs,
//     __gm__ S* __restrict__ scores, __gm__ K** __restrict__ key_ptrs, uint64_t n, __gm__ bool* __restrict__ founds,
//     const S global_epoch)
// extern "C" __global__ __aicore__ void find_or_insert_ptr_kernel(
//     __gm__ Bucket<uint64_t, float, uint64_t>* __restrict__ buckets, __gm__ int32_t* __restrict__ buckets_size, const uint64_t buckets_num,
//     uint32_t bucket_capacity, const uint32_t dim, __gm__ const uint64_t* __restrict__ keys, __gm__ float*__gm__* __restrict__ value_ptrs,
//     __gm__ uint64_t* __restrict__ scores, __gm__ uint64_t*__gm__* __restrict__ key_ptrs, uint64_t n, __gm__ bool* __restrict__ founds,
//     const uint64_t global_epoch)

// const uint64_t* __restrict__ keys
// /home/HwHiAiUser/Downloads/pgo/RecSDK/cust_op/hkv/build/auto_gen/ascendc_kernels_npu/host_stub.cpp:215:27: error: invalid conversion from ‘const void*’ to ‘void*’ [-fpermissive]
//   215 |     __ascendc_args.keys = keys;

// extern "C" __global__ __aicore__ void find_or_insert_ptr_kernel(
//     GM_ADDR buckets, __gm__ int32_t* __restrict__ buckets_size, const uint64_t buckets_num,
//     uint32_t bucket_capacity, const uint32_t dim, __gm__ /*const*/ uint64_t* __restrict__ keys, GM_ADDR value_ptrs,
//     __gm__ uint64_t* __restrict__ scores, GM_ADDR key_ptrs, uint64_t n, __gm__ bool* __restrict__ founds,
//     const uint64_t global_epoch)
extern "C" __global__ __aicore__ void find_or_insert_ptr_kernel(
    GM_ADDR buckets, GM_ADDR buckets_size, uint64_t buckets_num,
    uint32_t bucket_capacity, uint32_t dim, GM_ADDR keys, GM_ADDR value_ptrs,
    GM_ADDR scores, GM_ADDR key_ptrs, uint64_t n, GM_ADDR founds,
    uint64_t global_epoch)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // AscendC::printf("buckets %d global_epoch %d", buckets, global_epoch); run aicore failed.


//     __gm__ Bucket<uint64_t, float, uint64_t>* __restrict__ buckets,
//     __gm__ int32_t* __restrict__ buckets_size, 
//     __gm__ const uint64_t* __restrict__ keys, 
//     __gm__ float*__gm__* __restrict__ value_ptrs,
//     __gm__ uint64_t* __restrict__ scores, 
//     __gm__ uint64_t*__gm__* __restrict__ key_ptrs, 
//     __gm__ bool* __restrict__ founds,

//     KernelFindOrInsertPtr<uint64_t, float, uint64_t> op;
//     op.Init1(buckets, buckets_size, buckets_num, bucket_capacity, dim, keys, value_ptrs, scores, key_ptrs, n, founds,
//             global_epoch);
//     KernelFindOrInsertPtr op;
//     op.Init1(buckets, buckets_size, buckets_num, bucket_capacity, dim, keys, value_ptrs, scores, key_ptrs, n, founds,
//             global_epoch);
//     op.Process();
    const uint32_t BLOCK_SIZE = 128;
    const int Strategy = npu::hkv::EvictStrategyInternal::kLru;

    Simt::VF_CALL<find_or_insert_ptr_kernel_vf<uint64_t, float, uint64_t, BLOCK_SIZE, Strategy>>(
        Simt::Dim3{static_cast<uint32_t>(THREAD_NUM)}, buckets, buckets_size, buckets_num,
              bucket_capacity, dim, keys, value_ptrs, scores,
              key_ptrs, n, founds, global_epoch, GetBlockIdx());
//     Simt::VF_CALL<find_or_insert_ptr_kernel_vf1<uint64_t, float, uint64_t, BLOCK_SIZE, Strategy>>(
//         Simt::Dim3{static_cast<uint32_t>(THREAD_NUM)}, buckets, buckets_size, buckets_num,
//               bucket_capacity, dim, keys, value_ptrs, scores,
//               key_ptrs, n, founds, global_epoch, GetBlockIdx());
//     Simt::VF_CALL<find_or_insert_ptr_kernel_vf2>(
//         Simt::Dim3{static_cast<uint32_t>(THREAD_NUM)}, buckets, buckets_size, buckets_num,
//               bucket_capacity, dim, keys, value_ptrs, scores,
//               key_ptrs, n, founds, global_epoch, GetBlockIdx());
}
