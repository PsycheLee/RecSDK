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
struct VecTiling {
    LayerNormSeparateTiling layernormTilingData;
    float epsilon = 0;
};

template <bool isReuseSource = false> class KernelLayernorm {
public:
    __aicore__ inline KernelLayernorm() {}
    __aicore__ inline void Init(GM_ADDR inputXGm, GM_ADDR inputUGm, GM_ADDR gammGm, GM_ADDR betaGm, GM_ADDR outputGm,
                                GM_ADDR outputMeanGm, GM_ADDR outputRstdGm, VecTiling tilingData)
    {
        this->epsilon = tilingData.epsilon;
        tiling_ = tilingData.layernormTilingData;
        this->aLength = tiling_.aLength;
        this->rLength = tiling_.rLength;
        this->rLengthWithPadding = tiling_.rLength;

        arLength = aLength * rLength;
        para_ = {aLength, rLength, rLengthWithPadding};

        inputXGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputXGm), arLength);
        inputUGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputUGm), arLength);
        gammGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gammGm), rLengthWithPadding);
        betaGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaGm), rLengthWithPadding);

        outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputGm), arLength);
        outputMeanGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputMeanGm), aLength);
        outputRstdGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputRstdGm), aLength);

        pipe.InitBuffer(inQueueX, 1, sizeof(float) * arLength);
        pipe.InitBuffer(inQueueU, 1, sizeof(float) * arLength);
        pipe.InitBuffer(inQueueGamma, 1, sizeof(float) * rLengthWithPadding);
        pipe.InitBuffer(inQueueBeta, 1, sizeof(float) * rLengthWithPadding);
        pipe.InitBuffer(outQueue, 1, sizeof(float) * arLength);
        pipe.InitBuffer(outQueueMean, 1, sizeof(float) * aLength);
        pipe.InitBuffer(outQueueRstd, 1, sizeof(float) * aLength);
    }
    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ inline void CopyIn()
    {
        AscendC::LocalTensor<float> inputXLocal = inQueueX.AllocTensor<float>();
        AscendC::LocalTensor<float> inputULocal = inQueueU.AllocTensor<float>();
        AscendC::LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
        AscendC::LocalTensor<float> betaLocal = inQueueBeta.AllocTensor<float>();

        AscendC::DataCopy(inputXLocal, inputXGlobal, arLength);
        AscendC::DataCopy(inputULocal, inputUGlobal, arLength);
        AscendC::DataCopy(gammaLocal, gammGlobal, rLengthWithPadding);
        AscendC::DataCopy(betaLocal, betaGlobal, rLengthWithPadding);

        inQueueX.EnQue(inputXLocal);
        inQueueU.EnQue(inputULocal);
        inQueueGamma.EnQue(gammaLocal);
        inQueueBeta.EnQue(betaLocal);
    }
    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<float> inputXLocal = inQueueX.DeQue<float>();
        AscendC::LocalTensor<float> inputULocal = inQueueU.DeQue<float>();
        AscendC::LocalTensor<float> gammaLocal = inQueueGamma.DeQue<float>();
        AscendC::LocalTensor<float> betaLocal = inQueueBeta.DeQue<float>();

        AscendC::LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();
        AscendC::LocalTensor<float> meanLocal = outQueueMean.AllocTensor<float>();
        AscendC::LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();

        static constexpr AscendC::LayerNormConfig config{
            .isNoBeta = true,   // true-计算时忽略公式中与beta相关的计算
            .isNoGamma = true,  // true-计算时忽略公式中与gamma相关的计算
            .isOnlyOutput = false
        };
        AscendC::LayerNorm<float, float, isReuseSource, config>(outputLocal, meanLocal, rstdLocal, inputXLocal,
                                                                gammaLocal, betaLocal, (float)epsilon, para_, tiling_);

        AscendC::Mul<float>(outputLocal, outputLocal, inputULocal, arLength);

        outQueue.EnQue<float>(outputLocal);
        outQueueMean.EnQue<float>(meanLocal);
        outQueueRstd.EnQue<float>(rstdLocal);

        inQueueX.FreeTensor(inputXLocal);
        inQueueU.FreeTensor(inputULocal);
        inQueueGamma.FreeTensor(gammaLocal);
        inQueueBeta.FreeTensor(betaLocal);
    }
    __aicore__ inline void CopyOut()
    {
        AscendC::LocalTensor<float> outputLocal = outQueue.DeQue<float>();
        AscendC::LocalTensor<float> meanLocal = outQueueMean.DeQue<float>();
        AscendC::LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();

        AscendC::DataCopy(outputGlobal, outputLocal, arLength);
        AscendC::DataCopy(outputMeanGlobal, meanLocal, aLength);
        AscendC::DataCopy(outputRstdGlobal, rstdLocal, aLength);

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

    uint32_t aLength;
    uint32_t rLength;
    uint32_t rLengthWithPadding;
    float epsilon;
    LayerNormSeparateTiling tiling_;
    uint32_t arLength;
    AscendC::LayerNormPara para_;
};
}

#endif  // MXREC_LAYERNORM_MUL_H
