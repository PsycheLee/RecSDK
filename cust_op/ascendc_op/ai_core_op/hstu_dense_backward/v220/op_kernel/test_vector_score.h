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
#include "vector_score.h"
#include "kernel_operator.h"

constexpr int seqLen = 64;
constexpr int64_t headNum = 16;
constexpr int64_t headDim = 16;
constexpr int64_t blockHeightQ = 256;
constexpr int64_t blockHeightK = 256;
constexpr int64_t ubSize = 160 * 1024;
constexpr float valueScale = 100.0f;
constexpr float loss = 0.00001f;
using MMT = MatmulJF16R0Const<half, blockHeightQ, blockHeightK, headNum, headDim>;
using namespace AscendC;
using namespace HstuDenseBackward;

/**
 * @brief 初始化用于测试Matmul的矩阵输入。
 *
 * 生成【seqLen, headNum, headDim】的矩阵，并复制到workspaceGt中。矩阵的值为HeadId
 */
template<typename T>
__aicore__ inline void InitWorkSpace(TQue<TPosition::VECIN, 1>& queue, GlobalTensor<T>& workspaceGt, int blockQ,
                                     int blockK, float scale = 1.0f)
{
    LocalTensor<T> copyInLt = queue.AllocTensor<T>();
    for (int i = 0; i < blockQ; i++) {
        Duplicate<T>(copyInLt, (i + 1) / scale, blockK);
        PipeBarrier<PIPE_ALL>();
        DataCopy(workspaceGt[blockQ * i], copyInLt, blockK);
        PipeBarrier<PIPE_ALL>();
    }
    queue.FreeTensor(copyInLt);
}

template <typename T>
__aicore__ inline T GetValueFromQueue(TQue<TPosition::VECIN, 1>& queue, const GlobalTensor<T>& workspaceGt, int offset)
{
    LocalTensor<T> copyInLt = queue.AllocTensor<T>();

    PipeBarrier<PIPE_ALL>();
    DataCopy(copyInLt, workspaceGt[offset], 32);
    PipeBarrier<PIPE_ALL>();
    float value = copyInLt.GetValue(0);
    queue.FreeTensor(copyInLt);
    return value;
}

template <typename T>
__aicore__ inline void CopyGM2GM(TQue<TPosition::VECIN, 1>& queue, const GlobalTensor<T>& fromGt,
                                 const GlobalTensor<T>& toGt, int size)
{
    LocalTensor<T> copyInLt = queue.AllocTensor<T>();

    PipeBarrier<PIPE_ALL>();
    DataCopy(copyInLt, fromGt, size);
    PipeBarrier<PIPE_ALL>();
    DataCopy(toGt, copyInLt, size);
    PipeBarrier<PIPE_ALL>();
    queue.FreeTensor(copyInLt);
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
    if (GetBlockIdx() != 0) {
        return;
    }

    GM_ADDR gradAddr = baseAddr;
    GM_ADDR qkTempAddr = baseAddr + blockHeightQ * blockHeightK * headDim * sizeof(half);
    GM_ADDR gvTempAddr = qkTempAddr + blockHeightQ * blockHeightK * headDim * sizeof(half);
    GM_ADDR maskTempAddr = gvTempAddr + blockHeightQ * blockHeightK * headDim * sizeof(half);
    GM_ADDR biasTempAddr = biasTempAddr + blockHeightQ * blockHeightK * headDim * sizeof(half);

    BlockMaskParams blockMaskParam = {0, 0, seqLen, blockHeightQ, 0, 0, 0, 1.0f };
    TPipe pipe;
    TQue<TPosition::VECIN, 1> queueTemp;
    pipe.InitBuffer(queueTemp, 1, blockHeightK);
    LocalTensor<half> a;
    VectorScoreAttrs attrs = {1.0f, 1.0f};
    VectorScoreGtInfo gtInfo = {qkTempAddr, gvTempAddr, maskTempAddr, biasTempAddr};
    HstuF16R0VectorScore<half, half, blockHeightQ, blockHeightK, headDim> vectorScore;
    vectorScore.Init(&pipe, &attrs, &gtInfo);


    InitWorkSpace<half>(queueTemp, vectorScore.qkTemp_, blockHeightQ, blockHeightK, valueScale);
    InitWorkSpace<half>(queueTemp, vectorScore.gvTemp_, blockHeightQ, blockHeightK, valueScale);
    SyncAll();
    vectorScore.VecScoreJagged(0, 0, 0, 0, 0, seqLen, headNum, blockMaskParam);
    float qkResult = GetValueFromQueue<half>(queueTemp, vectorScore.qkTemp_, 0);
    float gvResult = GetValueFromQueue<half>(queueTemp, vectorScore.gvTemp_, 0);
    printf("qkResult: %f, gvResult: %f\n", qkResult, gvResult);
    // assert(AbsScalar(qkResult, valueScale) < loss, "QkResult ERROR \n");
    // assert(AbsScalar(gvResult, valueScale) < loss, "GvResult ERROR \n");
}
#endif
