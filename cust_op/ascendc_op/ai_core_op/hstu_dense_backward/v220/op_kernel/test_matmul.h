/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#ifndef MATMUL_TEST_H
#define MATMUL_TEST_H

#include <cstdint>
#include "matmul_f16_r0.h"
#include "kernel_operator.h"

constexpr int seqLen = 256;
constexpr int headNum = 16;
constexpr int headDim = 16;

using namespace AscendC;
__aicore__ inline void InitWorkSpace(GlobalTensor<half>& workspaceGt, int seqLen, int headNum, int headDim)
{
    for (int i = 0; i < seqLen; i++) {
        for (int j = 0; j < headNum; j++) {
            for (int k = 0; k < headDim; k++) {
                int64_t offset = i * headNum * headDim + j * headDim + k;
                float value = j / 100.0f;
                workspaceGt.SetValue(offset, value);
            }
        }
    }
    DataCacheCleanAndInvalid<half, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(workspaceGt[0]);
}

__aicore__ inline void matmulTest(GM_ADDR workspace)
{
    GlobalTensor<half> q;
    GlobalTensor<half> k;
    GlobalTensor<half> qkTemp;

    q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace), seqLen * headNum * headDim);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + seqLen * headNum * headDim,
                      seqLen * headNum * headDim);
    qkTemp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + 2 * seqLen * seqLen, seqLen * seqLen);

    InitWorkSpace(q, seqLen, headNum, headDim);
    InitWorkSpace(k, seqLen, headNum, headDim);

    // Matmul
    using QK_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
    using QK_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using QK_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, CopyQKA1<half, headNum, headDim>, CopyQKB1<half, headNum, headDim>>;

    static constexpr auto staticQkTilingCfg =
        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigQKOrGVFp16, MATMUL_L1_SIZE);
    matmul::Matmul<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T, staticQkTilingCfg, QK_MM_CB_T> qkMatmul;
    TPipe tPipe;
    REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), qkMatmul, (TCubeTiling*)nullptr);
    qkMatmul.SetTensorA(q);
    qkMatmul.SetTensorB(k, true);
    qkMatmul.template IterateAll<false>(qkTemp, 0, false, true);
    qkMatmul.WaitIterateAll();
    qkMatmul.End();

    DataCacheCleanAndInvalid<half, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(qkTemp);
    float result = qkTemp[0].GetValue(0);
    float gloden = 16.0f / 100.0f;
    PRINTF("result: %f, gloden: %f\n", result, gloden);
    assert(result == gloden, "QkMatmul ERROR \n");
    // 你们这些人真TM恶心，
}
#endif
