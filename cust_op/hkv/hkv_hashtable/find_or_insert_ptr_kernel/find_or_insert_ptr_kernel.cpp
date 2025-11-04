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

extern "C" __global__ __aicore__ void find_or_insert_ptr_kernel(GM_ADDR buckets, GM_ADDR buckets_size, const uint64_t buckets_num, uint32_t bucket_capacity, const uint32_t dim, GM_ADDR keys, GM_ADDR value_ptrs, GM_ADDR scores, GM_ADDR key_ptrs, uint64_t n, GM_ADDR founds,
                                                     const uint64_t global_epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

  AscendC::printf("buckets %d global_epoch %d", buckets, global_epoch);

  KernelFindOrInsertPtr<uint64_t, float, uint64_t> op;
  op.Init(buckets, buckets_size, buckets_num, bucket_capacity, dim, keys, value_ptrs, scores, key_ptrs, n, founds,
          global_epoch);
  op.Process();
}
