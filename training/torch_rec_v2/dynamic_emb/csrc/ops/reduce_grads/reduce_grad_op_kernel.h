/*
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

#ifndef REDUCE_GRAD_OP_KERNEL_H
#define REDUCE_GRAD_OP_KERNEL_H

#include "kernel_operator.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace DynamicEmbeddingReduceGradOPSimt {

constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;

__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void ReduceGradCompute(
    __gm__ const float* srcGrads, __gm__ const int32_t* uniqueSrcIndices, __gm__ const int64_t* uniqueCnts,
    const int len, const int gradDim, const int blockStart, const int blockCnt,
    __gm__ float* uniqueGrads)
{
    int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();

    #pragma unroll
    for (int i = 0; i < blockCnt, ++i) {
        int index = (blockStart + i) * MAX_THREADS_PER_BLOCK + threadIdx;
        int keyIdx = index / gradDim;
        if (keyIdx >= len) {
            continue;
        }

        int dimIdx = index % / gradDim;
        int dstIdx = keyIdx * gradDim + dimIdx;
        int srcIdx = uniqueSrcIndices[keyIdx] * gradDim + dimIdx;
        uniqueGrads[dstIdx] = srcGrads[srcIdx] * uniqueCnts[keyIdx];
    }
}

}

#endif