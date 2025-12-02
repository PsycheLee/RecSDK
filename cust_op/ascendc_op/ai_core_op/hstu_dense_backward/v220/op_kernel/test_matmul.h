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
#include "matmul_j_f16_r0_const.h"
#include "matmul_mgmt_j_f16_r0.h"
#include "kernel_operator.h"

constexpr int seqLen = 64;
constexpr int64_t headNum = 16;
constexpr int64_t headDim = 16;

using namespace AscendC;
using namespace HstuDenseBackward;

__aicore__ inline void InitWorkSpace(TQue<TPosition::VECIN, 1>& queue, GlobalTensor<half>& workspaceGt, int seqLen,
                                     int headNum, int headDim)
{
    LocalTensor<half> copyInLt = queue.AllocTensor<half>();
    for (int i = 0; i < seqLen; i++) {
        for (int j = 0; j < headNum; j++) {
            int64_t offset = i * headNum * headDim + j * headDim;
            Duplicate<half>(copyInLt[offset], j + 1, headDim);
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(workspaceGt, copyInLt, seqLen * headNum * headDim);
    PipeBarrier<PIPE_ALL>();
    queue.FreeTensor(copyInLt);
}

__aicore__ inline float GetValueFromQueue(TQue<TPosition::VECIN, 1>& queue, GlobalTensor<half>& workspaceGt, int offset)
{
    LocalTensor<half> copyInLt = queue.AllocTensor<half>();

    PipeBarrier<PIPE_ALL>();
    DataCopy(copyInLt, workspaceGt[offset], 32);
    PipeBarrier<PIPE_ALL>();
    float value = copyInLt.GetValue(0);
    queue.FreeTensor(copyInLt);
    return value;
}

__aicore__ inline void QkMatmulTest(GM_ADDR workspace)
{
    GlobalTensor<half> q;
    GlobalTensor<half> k;
    GlobalTensor<half> qkTemp;

    int64_t tensorSize = seqLen * headNum * headDim;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace), tensorSize);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + tensorSize, tensorSize);
    qkTemp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + 2 * tensorSize, tensorSize);

    TPipe tPipe;
    TQue<TPosition::VECIN, 1> queueTemp;
    tPipe.InitBuffer(queueTemp, 1, tensorSize* sizeof(half));

    InitWorkSpace(queueTemp, q, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, k, seqLen, headNum, headDim);
    SyncAll();

    // Matmul
    using QK_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
    using QK_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using QK_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, CopyQKA1_Strd<half, headNum, headDim>, CopyQKB1_Strd_Trans<half, headNum, headDim>>;

    static constexpr auto staticQkTilingCfg =
        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigQKOrGVFp16, MATMUL_L1_SIZE);
    matmul::Matmul<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T, staticQkTilingCfg, QK_MM_CB_T> qkMatmul;

    REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), qkMatmul, (TCubeTiling*)nullptr);
    qkMatmul.SetTail(seqLen, seqLen, headDim);
    qkMatmul.SetTensorA(q);
    qkMatmul.SetTensorB(k, true);
    qkMatmul.template IterateAll<false>(qkTemp, 0, false, true);
    qkMatmul.WaitIterateAll();
    qkMatmul.End();

    float result = GetValueFromQueue(queueTemp, qkTemp, 0);
    float gloden = 16.0f;
    printf("QkMatmulTest result: %f, gloden: %f\n", result, gloden);
    assert(result == gloden, "QkMatmul ERROR \n");

    qkMatmul.SetTail(seqLen, seqLen, headDim);
    qkMatmul.SetTensorA(q[headDim]);
    qkMatmul.SetTensorB(k[headDim], true);
    qkMatmul.template IterateAll<false>(qkTemp, 0, false, true);
    qkMatmul.WaitIterateAll();
    qkMatmul.End();

    result = GetValueFromQueue(queueTemp, qkTemp, 0);
    gloden = 64.0f;
    printf("QkMatmulTest result: %f, gloden: %f\n", result, gloden);
    assert(result == gloden, "QkMatmul ERROR \n");
}

__aicore__ inline void QGradMatmulTest(GM_ADDR workspace)
{
    GlobalTensor<half> score;
    GlobalTensor<half> k;
    GlobalTensor<half> qGradTemp;

    int64_t scoreTensorSize = seqLen * seqLen;
    int64_t tensorSize = seqLen * headNum * headDim;
    score.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace), scoreTensorSize);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + scoreTensorSize, tensorSize);
    qGradTemp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + scoreTensorSize + tensorSize, tensorSize);

    TPipe tPipe;
    TQue<TPosition::VECIN, 1> queueTemp;
    tPipe.InitBuffer(queueTemp, 1, tensorSize* sizeof(half));

    InitWorkSpace(queueTemp, score, 1, seqLen, seqLen);
    InitWorkSpace(queueTemp, k, seqLen, headNum, headDim);
    SyncAll();

    // Matmul
    using QK_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
    using QK_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using QK_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, nullptr, CopyVGradB1_Strd<half, headNum, headDim>>;

    static constexpr auto staticQGradTilingCfg =
        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigQGradFp16, MATMUL_L1_SIZE);
    matmul::Matmul<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T, staticQGradTilingCfg, QK_MM_CB_T> qGradMatmul;

    REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), qGradMatmul, (TCubeTiling*)nullptr);
    qGradMatmul.SetTail(seqLen, headDim, seqLen);
    qGradMatmul.SetTensorA(score);
    qGradMatmul.SetTensorB(k);
    qGradMatmul.template IterateAll<false>(qGradTemp, 0, false, true);
    qGradMatmul.WaitIterateAll();
    qGradMatmul.End();

    float result = GetValueFromQueue(queueTemp, qGradTemp, 0);
    float gloden = 64.0f;
    printf("QkMatmulTest result: %f, gloden: %f\n", result, gloden);
    assert(result == gloden, "QkMatmul ERROR \n");

    qGradMatmul.SetTail(seqLen, headDim, seqLen);
    qGradMatmul.SetTensorA(score);
    qGradMatmul.SetTensorB(k[headDim]);
    qGradMatmul.template IterateAll<false>(qGradTemp, 0, false, true);
    qGradMatmul.WaitIterateAll();
    qGradMatmul.End();

    result = GetValueFromQueue(queueTemp, qGradTemp, 0);
    gloden = 128.0f;
    printf("QkMatmulTest result: %f, gloden: %f\n", result, gloden);
    assert(result == gloden, "QkMatmul ERROR \n");
}

__aicore__ inline void MmMgmtTest(GM_ADDR baseAddr)
{
    GM_ADDR gradAddr = baseAddr;
    GM_ADDR qAddr = baseAddr + seqLen * headNum * headDim * sizeof(half);
    GM_ADDR kAddr = baseAddr + 2 * seqLen * headNum * headDim * sizeof(half);
    GM_ADDR vAddr = baseAddr + 3 * seqLen * headNum * headDim * sizeof(half);
    GM_ADDR qGradAddr = baseAddr + 4 * seqLen * headNum * headDim * sizeof(half);
    GM_ADDR kGradAddr = baseAddr + 5 * seqLen * headNum * headDim * sizeof(half);
    GM_ADDR vGradAddr = baseAddr + 6 * seqLen * headNum * headDim * sizeof(half);
    GM_ADDR workspaceAddr = baseAddr + 7 * seqLen * headNum * headDim * sizeof(half);

    const AddrArgs addrArgs = {gradAddr, qAddr, kAddr, vAddr, qGradAddr, kGradAddr, vGradAddr, workspaceAddr};
    const BaseShapeArgs baseShape = {1, headNum, headDim, seqLen};
    MmMgmtFp16R0Jagged<half, 256, 256, headNum, headDim> mgmt(&addrArgs, &baseShape);


    int64_t tensorSize = seqLen * headNum * headDim;
    TPipe tPipe;
    TQue<TPosition::VECIN, 1> queueTemp;
    tPipe.InitBuffer(queueTemp, 1, tensorSize* sizeof(half));

    InitWorkSpace(queueTemp, mgmt.q_, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, mgmt.k_, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, mgmt.v_, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, mgmt.qGrad_, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, mgmt.kGrad_, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, mgmt.vGrad_, seqLen, headNum, headDim);
    InitWorkSpace(queueTemp, mgmt.grad_, seqLen, headNum, headDim);
    SyncAll();
    
    REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), mgmt.qkOrGvMatmul_, 
    (TCubeTiling*)nullptr, mgmt.vGradMatmul_, (TCubeTiling*)nullptr, mgmt.qGradMatmul_, (TCubeTiling*)nullptr, mgmt.kGradMatmul_, (TCubeTiling*)nullptr);

    MatmulArgs matmulArgs = {0, 0, 0, seqLen, seqLen};
    mgmt.DoQkMatmul(matmulArgs);
    mgmt.QkOrGvMatmulWait();

    float result = GetValueFromQueue(queueTemp, mgmt.qkTemp, 0);
    float gloden = 16.0f;
    printf("QkMatmulTest result: %f, gloden: %f\n", result, gloden);
    assert(result == gloden, "QkMatmul ERROR \n");
}
#endif
