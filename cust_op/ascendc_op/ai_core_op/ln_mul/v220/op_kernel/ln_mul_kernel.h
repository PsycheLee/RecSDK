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

#ifndef MXREC_LAYERNORM_MUL_H
#define MXREC_LAYERNORM_MUL_H

#include "kernel_operator.h"

namespace LnMulKernel {
constexpr uint32_t DATA_ALIGN_BYTES = 32;
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 16;
struct LnMulTilingData {
    LayerNormSeparateTiling layernormTilingData;
    uint32_t aLength;
    uint32_t rLength;
    uint32_t rLengthWithPadding;
    float epsilon = 0;
    uint32_t coreNum;          // 实际使用核数
    uint32_t perCoreComputeRows;  // 每核每次处理的行数
    uint32_t formerCoreRows;   // 前coreNum-1个核分配的行数
    uint32_t tailCoreRows;     // 最后一个核分配的行数
    uint32_t loopCountFormer;  // 前核完整迭代次数
    uint32_t formerRowLeft;    // 前核剩余行数
    uint32_t loopCountTail;    // 尾核完整迭代次数
    uint32_t tailRowLeft;      // 尾核剩余行数
};

template <bool isReuseSource = false> class KernelLayernorm {
public:
    __aicore__ inline KernelLayernorm() {}
    __aicore__ inline void Init(GM_ADDR inputXGm, GM_ADDR inputUGm, GM_ADDR gammGm, GM_ADDR betaGm, GM_ADDR outputGm,
                                GM_ADDR outputMeanGm, GM_ADDR outputRstdGm, LnMulTilingData tilingData)
    {
        this->epsilon = tilingData.epsilon;
        this->tiling_ = tilingData.layernormTilingData;
        this->aLength = tilingData.aLength;
        this->rLength = tilingData.rLength;
        this->rLengthWithPadding = tilingData.rLengthWithPadding;
        this->coreNum = tilingData.coreNum;
        this->perCoreComputeRows = tilingData.perCoreComputeRows;

        // 当前核的index
        int64_t blockIdx = AscendC::GetBlockIdx();
        // 判断当前核是前核还是尾核
        bool isTailCore = (blockIdx == coreNum - 1);

        // 获取当前核的行数和循环次数
        this->currentCoreRows = isTailCore ? tilingData.tailCoreRows : tilingData.formerCoreRows;
        this->currentLoopCount = isTailCore ? tilingData.loopCountTail : tilingData.loopCountFormer;
        this->currentRowLeft = isTailCore ? tilingData.tailRowLeft : tilingData.formerRowLeft;

        // 当前核的起始处理行号
        this->startRow = isTailCore ? (coreNum - 1) * tilingData.formerCoreRows : blockIdx * tilingData.formerCoreRows;
        // 地址偏移
        uint32_t offset = startRow * rLength;

        this->arLength = perCoreComputeRows * rLengthWithPadding;
        this->para_ = {perCoreComputeRows, rLength, rLengthWithPadding};

        inputXGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputXGm), aLength * rLength);
        inputUGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputUGm), aLength * rLength);
        gammGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gammGm), rLength);
        betaGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaGm), rLength);

        outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputGm), aLength * rLength);
        outputMeanGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputMeanGm), aLength);
        outputRstdGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputRstdGm), aLength);

        pipe.InitBuffer(inQueueX, 1, sizeof(float) * arLength);
        pipe.InitBuffer(inQueueU, 1, sizeof(float) * arLength);
        pipe.InitBuffer(inQueueGamma, 1, sizeof(float) * rLengthWithPadding);
        pipe.InitBuffer(inQueueBeta, 1, sizeof(float) * rLengthWithPadding);
        pipe.InitBuffer(outQueue, 1, sizeof(float) * arLength);
        pipe.InitBuffer(outQueueMean, 1, sizeof(float) * perCoreComputeRows);
        pipe.InitBuffer(outQueueRstd, 1, sizeof(float) * perCoreComputeRows);
        pipe.InitBuffer(tmpQueue, 1, sizeof(float) * arLength);
    }
    __aicore__ inline void Process()
    {
        if (currentCoreRows == 0) {
            return;
        }
        for (uint32_t i = 0; i < currentLoopCount; ++i) {
            CopyIn(i, perCoreComputeRows);
            Compute(i, perCoreComputeRows);
            CopyOut(i, perCoreComputeRows);
        }
        // 处理剩余行
        if (currentRowLeft > 0) {
            CopyIn(currentLoopCount, currentRowLeft);
            Compute(currentLoopCount, currentRowLeft);
            CopyOut(currentLoopCount, currentRowLeft);
        }
    }
    template <typename T>
    __aicore__ inline void CpGm2Local(const AscendC::LocalTensor<T>& lt, const AscendC::GlobalTensor<T>& gt, int64_t len)
    {
        uint32_t alignLen = len * sizeof(T) / DATA_ALIGN_BYTES * DATA_ALIGN_BYTES;
        uint32_t unAlignLen = len * sizeof(T) - alignLen;

        AscendC::GlobalTensor<uint16_t> uint16Gt;
        uint16Gt.SetGlobalBuffer((__gm__ uint16_t*)gt.GetPhyAddr(), len * sizeof(T) / 2);
        AscendC::LocalTensor<uint16_t> uint16Lt = lt.template ReinterpretCast<uint16_t>();

        if (alignLen != 0) {
            DataCopy(uint16Lt, uint16Gt, alignLen/2);
        }

        if (unAlignLen != 0) {
#ifdef SUPPORT_V200
            DataCopyPadGm2Local(uint16Lt[alignLen/2], uint16Gt[alignLen/2], unAlignLen/2);
#else
            const AscendC::DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
            const AscendC::DataCopyPadExtParams<uint16_t> dataCopyPadExtParams{false, 0, 0, 0};
            DataCopyPad(uint16Lt[alignLen/2], uint16Gt[alignLen/2], dataCopyExtParams, dataCopyPadExtParams);
#endif
        }
    }

    __aicore__ inline void DataCopyPadGm2Local(const AscendC::LocalTensor<uint16_t>& lt,
                                               const AscendC::GlobalTensor<uint16_t>& gt, int64_t len)
    {
        AscendC::DataCopy<uint16_t>(lt, gt, DATA_COPY_ALIGN_BYTES);
        uint64_t mask0 = (1uL << 16) - (1uL << len);
        uint64_t mask[2] = {mask0, 0};
        AscendC::Duplicate<uint16_t>(lt, 0, mask, 1, 1, 1);
    }

    template <typename T>
    __aicore__ inline void CpLocal2Gm(const AscendC::GlobalTensor<T>& gt, const AscendC::LocalTensor<T>& lt, int64_t len)
    {
        uint32_t alignLen = len * sizeof(T) / DATA_ALIGN_BYTES * DATA_ALIGN_BYTES;
        uint32_t unAlignLen = len * sizeof(T) - alignLen;

        AscendC::GlobalTensor<uint16_t> uint16Gt;
        uint16Gt.SetGlobalBuffer((__gm__ uint16_t*)gt.GetPhyAddr(), len * sizeof(T) / 2);
        AscendC::LocalTensor<uint16_t> uint16Lt = lt.template ReinterpretCast<uint16_t>();

        if (alignLen != 0) {
            DataCopy(uint16Gt, uint16Lt, alignLen/2);
        }
        if (unAlignLen != 0) {
#ifdef SUPPORT_V200
            DataCopyPadLocal2Gm(uint16Gt[alignLen/2], uint16Lt[alignLen/2], unAlignLen/2);
#else
            const AscendC::DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
            const AscendC::DataCopyPadExtParams<uint16_t> dataCopyPadExtParams{false, 0, 0, 0};
            DataCopyPad(uint16Gt[alignLen/2], uint16Lt[alignLen/2], dataCopyExtParams);
#endif
        }
    }

    __aicore__ inline void DataCopyPadLocal2Gm(const AscendC::GlobalTensor<uint16_t>& gt, const AscendC::LocalTensor<uint16_t>& lt,
                                               int64_t len)
    {
        AscendC::SetAtomicAdd<uint16_t>();
        uint64_t mask0 = (1uL << 16) - (1uL << len);
        uint64_t mask[2] = {mask0, 0};
        AscendC::Duplicate<uint16_t>(lt, 0, mask, 1, 1, 1);
        pipe_barrier(PIPE_ALL);
        AscendC::DataCopy(gt, lt, DATA_COPY_ALIGN_BYTES);
        AscendC::SetAtomicNone();
    }

private:
    __aicore__ inline void CopyIn(uint32_t iterIdx, uint32_t rowCount)
    {
        // 核内偏移
        uint32_t offsetInCore = iterIdx * rowCount * rLength;
        uint32_t copyLen = rowCount * rLength;

        AscendC::LocalTensor<float> inputXLocal = inQueueX.AllocTensor<float>();
        AscendC::LocalTensor<float> inputULocal = inQueueU.AllocTensor<float>();
        AscendC::LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
        AscendC::LocalTensor<float> betaLocal = inQueueBeta.AllocTensor<float>();

        //        AscendC::DataCopy(inputXLocal, inputXGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength], copyLen);
        //        AscendC::DataCopy(inputULocal, inputUGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength], copyLen);
        //        AscendC::DataCopy(gammaLocal, gammGlobal, rLength);
        //        AscendC::DataCopy(betaLocal, betaGlobal, rLength);
        if (rLength == rLengthWithPadding) {
            CpGm2Local(inputXLocal, inputXGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength], copyLen);
            CpGm2Local(inputULocal, inputUGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength], copyLen);
        } else {
            for (int i = 0; i < rowCount; ++i) {
                CpGm2Local(inputXLocal[i * rLengthWithPadding], inputXGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength + i * rLength], rLength);
                CpGm2Local(inputULocal[i * rLengthWithPadding], inputUGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength + i * rLength], rLength);
            }
        }
        //        CpGm2Local(inputXLocal, inputXGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength], copyLen);
        //        CpGm2Local(inputULocal, inputUGlobal[startRow * rLength + iterIdx * perCoreComputeRows * rLength], copyLen);
        CpGm2Local(gammaLocal, gammGlobal, rLength);
        CpGm2Local(betaLocal, betaGlobal, rLength);

        inQueueX.EnQue(inputXLocal);
        inQueueU.EnQue(inputULocal);
        inQueueGamma.EnQue(gammaLocal);
        inQueueBeta.EnQue(betaLocal);
    }
    __aicore__ inline void Compute(uint32_t iterIdx, uint32_t rowCount)
    {
        AscendC::LocalTensor<float> inputXLocal = inQueueX.DeQue<float>();
        AscendC::LocalTensor<float> inputULocal = inQueueU.DeQue<float>();
        AscendC::LocalTensor<float> gammaLocal = inQueueGamma.DeQue<float>();
        AscendC::LocalTensor<float> betaLocal = inQueueBeta.DeQue<float>();

        AscendC::LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();
        AscendC::LocalTensor<float> meanLocal = outQueueMean.AllocTensor<float>();
        AscendC::LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        AscendC::LocalTensor<float> layernormTemp = tmpQueue.AllocTensor<float>();

        static constexpr AscendC::LayerNormConfig config{
            .isNoBeta = true,   // true-计算时忽略公式中与beta相关的计算
            .isNoGamma = true,  // true-计算时忽略公式中与gamma相关的计算
            .isOnlyOutput = false
        };
        AscendC::LayerNorm<float, float, isReuseSource, config>(layernormTemp, meanLocal, rstdLocal, inputXLocal,
                                                                gammaLocal, betaLocal, (float)epsilon, para_, tiling_);

        AscendC::Mul<float>(outputLocal, layernormTemp, inputULocal, arLength);

        outQueue.EnQue<float>(outputLocal);
        outQueueMean.EnQue<float>(meanLocal);
        outQueueRstd.EnQue<float>(rstdLocal);

        inQueueX.FreeTensor(inputXLocal);
        inQueueU.FreeTensor(inputULocal);
        inQueueGamma.FreeTensor(gammaLocal);
        inQueueBeta.FreeTensor(betaLocal);
        tmpQueue.FreeTensor(layernormTemp);
    }
    __aicore__ inline void CopyOut(uint32_t iterIdx, uint32_t rowCount)
    {
        // 核内偏移
        uint32_t offsetInCore = startRow * rLength + iterIdx * perCoreComputeRows * rLength;
        uint32_t copyLen = rowCount * rLength;

        AscendC::LocalTensor<float> outputLocal = outQueue.DeQue<float>();
        AscendC::LocalTensor<float> meanLocal = outQueueMean.DeQue<float>();
        AscendC::LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();

        //        AscendC::DataCopy(outputGlobal[offsetInCore], outputLocal, copyLen);
        //        AscendC::DataCopy(outputMeanGlobal[startRow + iterIdx * perCoreComputeRows], meanLocal, rowCount);
        //        AscendC::DataCopy(outputRstdGlobal[startRow + iterIdx * perCoreComputeRows], rstdLocal, rowCount);
        if (rLength == rLengthWithPadding) {
            CpLocal2Gm(outputGlobal[offsetInCore], outputLocal, copyLen);
        } else {
            for (int i = 0; i < rowCount; ++i) {
                CpLocal2Gm(outputGlobal[offsetInCore + i * rLength], outputLocal[i * rLengthWithPadding], rLength);
            }
        }
        // CpLocal2Gm(outputGlobal[offsetInCore], outputLocal, copyLen);
        CpLocal2Gm(outputMeanGlobal[startRow + iterIdx * perCoreComputeRows], meanLocal, rowCount);
        CpLocal2Gm(outputRstdGlobal[startRow + iterIdx * perCoreComputeRows], rstdLocal, rowCount);

        outQueue.FreeTensor(outputLocal);
        outQueueMean.FreeTensor(meanLocal);
        outQueueRstd.FreeTensor(rstdLocal);
    }

private:
    AscendC::GlobalTensor<float> inputXGlobal;
    AscendC::GlobalTensor<float> inputUGlobal;
    AscendC::GlobalTensor<float> gammGlobal;
    AscendC::GlobalTensor<float> betaGlobal;
    AscendC::GlobalTensor<float> outputGlobal;
    AscendC::GlobalTensor<float> outputMeanGlobal;
    AscendC::GlobalTensor<float> outputRstdGlobal;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueU;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueGamma;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueBeta;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueueMean;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueueRstd;
    AscendC::TQue<AscendC::TPosition::VECCALC, 1> tmpQueue;

    uint32_t aLength;
    uint32_t rLength;
    uint32_t rLengthWithPadding;
    float epsilon;
    LayerNormSeparateTiling tiling_;
    uint32_t arLength;
    AscendC::LayerNormPara para_;
    uint32_t coreNum, perCoreComputeRows, currentCoreRows, currentLoopCount, currentRowLeft;
    uint32_t startRow;
};
}

#endif  // MXREC_LAYERNORM_MUL_H
