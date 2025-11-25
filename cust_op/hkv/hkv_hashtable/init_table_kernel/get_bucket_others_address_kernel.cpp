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
 * \file get_bucket_others_address_kernel.cpp
 * \brief get_bucket_others_address_kernel
 */

#include <kernel_operator.h>
#include <cstdint>
#include "./v35/int_table_kernel.h"

using namespace npu::hkv;

extern "C" __global__ __aicore__ void get_bucket_others_address_kernel(
    GM_ADDR buckets_gm, const int index, GM_ADDR address_gm) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

  __gm__ Bucket<uint64_t, float, uint64_t>* __restrict buckets =
      reinterpret_cast<__gm__ Bucket<uint64_t, float, uint64_t>*>(buckets_gm);
  __gm__ uint8_t* __gm__* address =
      reinterpret_cast<__gm__ uint8_t * __gm__*>(address_gm);
  Simt::VF_CALL<get_bucket_others_address_vf<uint64_t, float, uint64_t>>(
      Simt::Dim3{static_cast<uint32_t>(1)}, buckets, index, address);
}
