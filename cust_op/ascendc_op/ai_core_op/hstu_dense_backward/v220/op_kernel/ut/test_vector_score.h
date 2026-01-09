/* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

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

#ifndef VECTOR_SCORE_TEST_H
#define VECTOR_SCORE_TEST_H

#include <cstdint>
#include "hstu_common_const.h"
#include "vector_score.h"
#include "kernel_operator.h"

constexpr uint32_t batchSize = 1;
constexpr uint32_t seqLen = 64;
constexpr uint32_t headNum = 16;
constexpr uint32_t headDim = 16;
constexpr uint32_t blockHeightQ = 256;
constexpr uint32_t blockHeightK = 256;
constexpr uint32_t ubSize = 160 * 1024;
constexpr float valueScale = 0.1f;
constexpr float loss = 0.0001f;

using namespace AscendC;
using namespace HstuDenseBackward;

/**
 * @brief 初始化用于测试Matmul的矩阵输入。
 *
 * 生成【seqLen, headNum, headDim】的矩阵，并复制到workspaceGt中。矩阵的值为HeadId
 */
template <typename T>
__aicore__ inline void InitWorkSpace(LocalTensor<T>& copyInLt, GlobalTensor<T>& workspaceGt, int blockQ, int blockK,
                                     float scale = 1.0f)
{
    for (int i = 0; i < blockQ; i++) {
        Duplicate<T>(copyInLt, (i + 1) * scale, blockK);
        PipeBarrier<PIPE_ALL>();
        DataCopy(workspaceGt[blockQ * i], copyInLt, blockK);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline T GetValueFromQueue(LocalTensor<T>& copyInLt, const GlobalTensor<T>& workspaceGt, int offset)
{
    PipeBarrier<PIPE_ALL>();
    DataCopy(copyInLt, workspaceGt[offset], 32);
    PipeBarrier<PIPE_ALL>();
    float value = copyInLt.GetValue(0);
    return value;
}

template <typename T>
__aicore__ inline T AbsScalar(T a, T b)
{
    if (a > b) {
        return a - b;
    } else {
        return b - a;
    }
}

__aicore__ inline void VectorScoreTest(GM_ADDR baseAddr)
{
    if (g_coreType == AIC) {
        return;
    }
    if (GetBlockIdx() != 0) {
        return;
    }
    int64_t computePipeNum = 3;
    GM_ADDR qkTempAddr = baseAddr;
    GM_ADDR gvTempAddr = qkTempAddr + blockHeightQ * blockHeightK * computePipeNum * sizeof(half);
    GM_ADDR maskTempAddr = gvTempAddr + blockHeightQ * blockHeightK * computePipeNum * sizeof(half);
    GM_ADDR biasTempAddr = biasTempAddr + blockHeightQ * blockHeightK * computePipeNum * sizeof(half);
    GlobalTensor<half> qkTemp;
    GlobalTensor<half> gvTemp;
    qkTemp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkTempAddr));
    gvTemp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gvTempAddr));

    BlockMaskParams blockMaskParam = {0, 0, seqLen, blockHeightQ, 0, 0, 0, 1.0f};
    TPipe pipe;
    LocalTensor<half> tempLt = {TPosition::VECIN, 0, blockHeightK};
    VectorScoreAttrs attrs = {1.0f, 1.0f};
    VectorScoreGtInfo<half> gtInfo = {qkTemp, gvTemp};
    HstuF16R0VectorScore<half, blockHeightQ, blockHeightK> vectorScore;
    vectorScore.Init(&pipe, &attrs, &gtInfo);

    InitWorkSpace<half>(tempLt, vectorScore.qkTemp_, blockHeightQ, blockHeightK, valueScale);
    InitWorkSpace<half>(tempLt, vectorScore.gvTemp_, blockHeightQ, blockHeightK, valueScale);
    vectorScore.VecScoreJagged(0, 0, 0, 0, 0, seqLen, headNum, blockMaskParam);
    float qkResult00 = GetValueFromQueue<half>(tempLt, vectorScore.qkTemp_, 0);
    float gvResult00 = GetValueFromQueue<half>(tempLt, vectorScore.gvTemp_, 0);
    float qkResult01 = GetValueFromQueue<half>(tempLt, vectorScore.qkTemp_, 255);
    float gvResult01 = GetValueFromQueue<half>(tempLt, vectorScore.gvTemp_, 255);

    float qkGolden00 = 0.05249f;
    float gvGolden00 = 0.05497f;
    float qkGolden01 = 0.0f;
    float gvGolden01 = 0.0f;

    PRINTF("qkResult00: %f, gvResult00: %f, qkGolden00: %f, gvGolden00: %f\n", qkResult00, gvResult00, qkGolden00,
           gvGolden00);
    PRINTF("qkResult01: %f, gvResult01: %f, qkGolden01: %f, gvGolden01: %f\n", qkResult01, gvResult01, qkGolden01,
           gvGolden01);
    assert(AbsScalar(qkResult00, qkGolden00) < loss, "QkResult00 ERROR \n");
    assert(AbsScalar(gvResult00, gvGolden00) < loss, "GvResult00 ERROR \n");
    assert(AbsScalar(qkResult01, qkGolden01) < loss, "QkResult01 ERROR \n");
    assert(AbsScalar(gvResult01, gvGolden01) < loss, "GvResult01 ERROR \n");
}

// 不支持测试MaskNone
template <typename T>
__aicore__ inline void VectorScoreTestComm(GM_ADDR baseAddr, bool isRab = false,
                                           MaskType maskType = MaskType::MASK_TRIL)
{
    if (g_coreType == AIC) {
        return;
    }
    if (GetBlockIdx() != 0) {
        return;
    }
    int64_t computePipeNum = 3;
    GM_ADDR qkTempAddr = baseAddr;
    GM_ADDR gvTempAddr = qkTempAddr + blockHeightQ * blockHeightK * computePipeNum * sizeof(T);
    GM_ADDR maskTempAddr = gvTempAddr + blockHeightQ * blockHeightK * computePipeNum * sizeof(T);
    GM_ADDR biasTempAddr = maskTempAddr + headNum * seqLen * seqLen * sizeof(T);
    GM_ADDR biasGradTempAddr = biasTempAddr + headNum * seqLen * seqLen * sizeof(T);

    GlobalTensor<T> qkTemp;
    GlobalTensor<T> gvTemp;
    GlobalTensor<T> maskTemp;
    GlobalTensor<T> biasTemp;
    GlobalTensor<T> biasGradTemp;
    qkTemp.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qkTempAddr));
    gvTemp.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gvTempAddr));
    maskTemp.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskTempAddr));
    biasTemp.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(biasTempAddr));
    biasGradTemp.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(biasGradTempAddr));

    BlockMaskParams blockMaskParam = {0, 0, seqLen, blockHeightQ, 0, 0, 0, 1.0f};
    TPipe pipe;
    LocalTensor<T> tempLt = {TPosition::VECIN, 0, blockHeightK};
    VectorScoreAttrs attrs = {1.0f, 1.0f, isRab, maskType};
    VectorScoreGtInfo<T> gtInfo = {qkTemp, gvTemp, maskTemp, biasTemp, biasGradTemp};
    HstuVectorScoreCommon<T, blockHeightQ, blockHeightK> vectorScore;
    BNSSLayout bnssLayout = BNSSLayout(MakeShape(batchSize, headNum, seqLen, seqLen),
                                       MakeStride(headNum * seqLen * seqLen, seqLen * seqLen, seqLen, (uint32_t)0));
    vectorScore.Init(&pipe, bnssLayout, &attrs, &gtInfo);

    InitWorkSpace<T>(tempLt, vectorScore.qkTemp_, blockHeightQ, blockHeightK, valueScale);
    InitWorkSpace<T>(tempLt, vectorScore.gvTemp_, blockHeightQ, blockHeightK, valueScale);
    InitWorkSpace<T>(tempLt, maskTemp, seqLen * seqLen, seqLen, 0);
    InitWorkSpace<T>(tempLt, biasTemp, seqLen * seqLen, seqLen, valueScale);
    InitWorkSpace<T>(tempLt, biasGradTemp, seqLen * seqLen, seqLen, valueScale);

    vectorScore.VecScoreJagged(0, 0, 0, 0, 0, seqLen, headNum, blockMaskParam);
    float qkResult00 = GetValueFromQueue<T>(tempLt, vectorScore.qkTemp_, 0);
    float gvResult00 = GetValueFromQueue<T>(tempLt, vectorScore.gvTemp_, 0);
    float qkResult01 = GetValueFromQueue<T>(tempLt, vectorScore.qkTemp_, 255);
    float gvResult01 = GetValueFromQueue<T>(tempLt, vectorScore.gvTemp_, 255);

    float qkGolden00 = 0.05249f;
    float gvGolden00 = 0.05497f;
    float qkGolden01 = 0.0f;
    float gvGolden01 = 0.0f;
    if (isRab) {
        qkGolden00 = 0.1099f;
        gvGolden00 = 0.0599f;
    }
    if (maskType == MaskType::MASK_CUSTOM) {
        qkGolden00 = 0.0f;
        gvGolden00 = 0.0f;
    }

    pipe.Destroy();
    PRINTF("Base qkResult00: %f, gvResult00: %f, qkGolden00: %f, gvGolden00: %f\n", qkResult00, gvResult00, qkGolden00,
           gvGolden00);
    PRINTF("Base qkResult01: %f, gvResult01: %f, qkGolden01: %f, gvGolden01: %f\n", qkResult01, gvResult01, qkGolden01,
           gvGolden01);
    assert(AbsScalar(qkResult00, qkGolden00) < loss, "QkResult00 ERROR \n");
    assert(AbsScalar(gvResult00, gvGolden00) < loss, "GvResult00 ERROR \n");
    assert(AbsScalar(qkResult01, qkGolden01) < loss, "QkResult01 ERROR \n");
    assert(AbsScalar(gvResult01, gvGolden01) < loss, "GvResult01 ERROR \n");
}

#endif
