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
 * \file read_from_ptr_kernel.cpp
 * \brief read_from_ptr_kernel
 */

#include <kernel_operator.h>
#include <cstdint>
#include "./v35/utils_kernel.h"

using namespace npu::hkv;

extern "C" __global__ __aicore__ void read_from_ptr_kernel(__gm__ uint64_t* src,
                                                           __gm__ uint64_t* dst,
                                                           const size_t dim,
                                                           size_t n) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

  const size_t block_size = 1024;
  const size_t N = n * dim;
  __gm__ uint64_t* __gm__* __restrict__ src_ptrs =
      (__gm__ uint64_t * __gm__*)src;

  Simt::VF_CALL<read_from_ptr_kernel_vf<uint64_t>>(
      Simt::Dim3{static_cast<uint32_t>(block_size)}, src_ptrs, dst, dim, N,
      GetBlockIdx(), GetBlockNum());
}