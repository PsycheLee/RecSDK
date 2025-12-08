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

#include "kernel_operator.h"
#include "reduce_grad_op_kernel.h"
#include <type_traits>

extern "C" __global__ __aicore__ void reduce_grad_op(
    GM_ADDR srcGrads, GM_ADDR uniqueSrcIndices, GM_ADDR uniqueCnts,
    const int len, const int dim, const int baseBlk, const int remainBlk,
    GM_ADDR uniqueGrads)
{
    int blockId = AscendC::GetBlockIdx();
    int blockCnt = (blockId < remainBlk) ? (baseBlk + 1) : baseBlk;
    int blockStart = blockId * baseBlk + ((blockId < remainBlk) ? blockId : remainBlk);

    __gm__ const float* pGrads = reinterpret_cast<__gm__ const float*>(srcGrads);
    __gm__ const int32_t* pUniqueSrcIndices = reinterpret_cast<__gm__ const int32_t*>(uniqueSrcIndices);
    __gm__ const int64_t* pUniqueCnts = reinterpret_cast<__gm__ const int64_t*>(uniqueCnts);
    __gm__ float* pUniqueGrads = reinterpret_cast<__gm__ float*>(uniqueGrads);

    AscendC::Simt::VF_CALL<DynamicEmbeddingReduceGradOPSimt::ReduceGradCompute>(
        AscendC::Simt::Dim3{DynamicEmbeddingReduceGradOPSimt::MAX_THREADS_PER_BLOCK, 1, 1},
        pGrads, pUniqueSrcIndices, pUniqueCnts,
        len, dim, blockStart, blockCnt, pUniqueGrads);

    AscendC::SyncAll();
}