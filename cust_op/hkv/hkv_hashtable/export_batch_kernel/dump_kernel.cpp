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
 * \file dump_kernel.cpp
 * \brief dump_kernel
 */

#include "./v35/export_batch_kernel.h"
#include <cstdint>
#include "kernel_operator.h"

using namespace npu::hkv;

extern "C" __global__ __aicore__ void dump_kernel(GM_ADDR table,
                            GM_ADDR buckets, GM_ADDR keys,
                            GM_ADDR vals, GM_ADDR scores,
                            const size_t offset, const size_t search_length,
                            GM_ADDR dump_counter) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

  const uint64_t total_thread_num = THREAD_NUM * GetBlockNum();

  Simt::VF_CALL<dump_kernel_vf<uint64_t, float, uint64_t>>(
      Simt::Dim3{static_cast<uint32_t>(THREAD_NUM)}, table, buckets, keys, vals, scores,
      offset, search_length, total_thread_num, dump_counter);
}