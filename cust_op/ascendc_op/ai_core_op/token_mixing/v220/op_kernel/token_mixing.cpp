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

#include "kernel_operator.h"

using namespace AscendC;

namespace TokenMixing_Kernel {
constexpr int ALIGN_32 = 32;
struct TokenMixingArgs {
    GM_ADDR x;
    GM_ADDR gamma;
    GM_ADDR beta;
    GM_ADDR y;
    GM_ADDR mean;
    GM_ADDR rstd;
    float epsilon;
    uint32_t xDim0;
    uint32_t xDim1;
    uint32_t xDim2;
    uint32_t xDim2WithPadding;
};

template <typename T>
__aicore__ inline void CpGm2Local(const LocalTensor<T>& lt, const GlobalTensor<T>& gt, int64_t len)
{
    uint32_t alignLen = len * sizeof(T) / ALIGN_32 * ALIGN_32;
    uint32_t unAlignLen = len * sizeof(T) - alignLen;

    GlobalTensor<uint16_t> uint16Gt;
    uint16Gt.SetGlobalBuffer((__gm__ uint16_t*)gt.GetPhyAddr(), len * sizeof(T) / 2);
    LocalTensor<uint16_t> uint16Lt = lt.template ReinterpretCast<uint16_t>();

    if (alignLen != 0) {
        DataCopy(uint16Lt, uint16Gt, alignLen / 2);
    }
    if (unAlignLen != 0) {
        const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
        const DataCopyPadExtParams<uint16_t> dataCopyPadExtParams{false, 0, 0, 0};
        DataCopyPad(uint16Lt[alignLen / 2], uint16Gt[alignLen / 2], dataCopyExtParams, dataCopyPadExtParams);
    }
}

template <typename T>
__aicore__ inline void CpLocal2Gm(const GlobalTensor<T>& gt, const LocalTensor<T>& lt, int64_t len)
{
    uint32_t alignLen = len * sizeof(T) / ALIGN_32 * ALIGN_32;
    uint32_t unAlignLen = len * sizeof(T) - alignLen;

    GlobalTensor<uint16_t> uint16Gt;
    uint16Gt.SetGlobalBuffer((__gm__ uint16_t*)gt.GetPhyAddr(), len * sizeof(T) / 2);
    LocalTensor<uint16_t> uint16Lt = lt.template ReinterpretCast<uint16_t>();

    if (alignLen != 0) {
        DataCopy(uint16Gt, uint16Lt, alignLen / 2);
    }
    if (unAlignLen != 0) {
        const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
        const DataCopyPadExtParams<uint16_t> dataCopyPadExtParams{false, 0, 0, 0};
        DataCopyPad(uint16Gt[alignLen / 2], uint16Lt[alignLen / 2], dataCopyExtParams);
    }
}

template <typename T>
class TokenMixing {
public:
    __aicore__ inline TokenMixing(){};

    // 初始化函数，完成内存初始化相关操作
    __aicore__ inline void Init(TokenMixingArgs* args, LayerNormSeparateTiling tiling1, TPipe* pipe)
    {
        this->args = args;
        this->pipe = pipe;
        bshLength_ = (args->xDim0) * (args->xDim1) * (args->xDim2WithPadding);
        bsLength_ = (args->xDim0) * (args->xDim1);
        xGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->x), bshLength_);
        gammaGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->gamma), args->xDim2WithPadding);
        betaGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->beta), args->xDim2WithPadding);
        yGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->y), bshLength_);
        meanGT.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->mean), bsLength_);
        rstdGT.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->rstd), bsLength_);
        pipe->InitBuffer(inQueue, 1, bshLength_ * sizeof(T));
        pipe->InitBuffer(inQueueGamma, 1, (args->xDim2WithPadding) * sizeof(T));
        pipe->InitBuffer(inQueueBeta, 1, (args->xDim2WithPadding) * sizeof(T));
        pipe->InitBuffer(outQueue, 1, bshLength_ * sizeof(T));
        pipe->InitBuffer(outQueueMean, 1, bsLength_ * sizeof(float));
        pipe->InitBuffer(outQueueRstd, 1, bsLength_ * sizeof(float));
        pipe->InitBuffer(addTmpQueue, 1, bshLength_ * sizeof(T));
        pipe->InitBuffer(transposeTmpQueue, 1, bshLength_ * sizeof(T));
        tiling1_ = tiling1;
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
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        CpGm2Local(xLocal, xGT, bshLength_);
        inQueue.EnQue(xLocal);
        if (args->xDim2 == args->xDim2WithPadding) {
                CpGm2Local(xLocal, xGT, bshLength_);
        } else {
            for (uint32_t i = 0; i < bsLength_; ++i) {
                CpGm2Local(xLocal[i * args->xDim2WithPadding], xGT[i * args->xDim2], args->xDim2);
            }
        }

        LocalTensor<T> gammaLocal = inQueueGamma.AllocTensor<T>();
        CpGm2Local(gammaLocal, gammaGT, args->xDim2);
        inQueueGamma.EnQue(gammaLocal);
        LocalTensor<T> betaLocal = inQueueBeta.AllocTensor<T>();
        CpGm2Local(betaLocal, betaGT, args->xDim2);
        inQueueBeta.EnQue(betaLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<T> xLocal = inQueue.DeQue<T>();
        LocalTensor<T> gammaLocal = inQueueGamma.DeQue<T>();
        LocalTensor<T> betaLocal = inQueueBeta.DeQue<T>();
        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        LocalTensor<float> meanLocal = outQueueMean.AllocTensor<float>();
        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        LocalTensor<T> addTmpLocal = addTmpQueue.AllocTensor<T>();
        static constexpr AscendC::LayerNormConfig config{
            .isNoBeta = false,
            .isNoGamma = false,
            .isOnlyOutput = false
        };
        LayerNormPara para = {bsLength_, args->xDim2, args->xDim2WithPadding};
        // printf("local tensor yLocal, %f, %f\n", yLocal.GetValue(0), yLocal.GetValue(1));
        printf("local tensor xLocal, %f, %f, %f\n", xLocal.GetValue(0), xLocal.GetValue(1), xLocal.GetValue(2));
        printf("local tensor gammaLocal, %f, %f\n", gammaLocal.GetValue(0), gammaLocal.GetValue(1));
        printf("local tensor gammaLocal, %f, %f\n", betaLocal.GetValue(0), betaLocal.GetValue(1));
        Add(addTmpLocal, xLocal, xLocal, bshLength_);
        // Add(yLocal, xLocal, xLocal, bshLength_);
        LayerNorm<float, float, false, config>(yLocal, meanLocal, rstdLocal, addTmpLocal, gammaLocal, betaLocal, static_cast<T>(args->epsilon), para, tiling1_);
        // printf("local tensor yLocal, %f, %f\n", addTmpLocal.GetValue(0), addTmpLocal.GetValue(1));
        // printf("local tensor yLocal, %f, %f\n", yLocal.GetValue(0), yLocal.GetValue(1));
        outQueue.EnQue<T>(yLocal);
        outQueueMean.EnQue<float>(meanLocal);
        outQueueRstd.EnQue<float>(rstdLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<T> yLocal = outQueue.DeQue<T>();
        if (args->xDim2 == args->xDim2WithPadding) {
            CpLocal2Gm(yGT, yLocal, bshLength_);
        } else {
            for (int i = 0; i < bsLength_; ++i) {
                CpLocal2Gm(yGT[i * args->xDim2], yLocal[i * args->xDim2WithPadding], args->xDim2);
            }
        }
        LocalTensor<float> meanLocal = outQueueMean.DeQue<float>();
        CpLocal2Gm(meanGT, meanLocal, bsLength_);
        LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();
        CpLocal2Gm(rstdGT, rstdLocal, bsLength_);
        outQueue.FreeTensor(yLocal);
        outQueueMean.FreeTensor(meanLocal);
        outQueueRstd.FreeTensor(rstdLocal);
    }

    TPipe* pipe;
    GlobalTensor<T> xGT, gammaGT, betaGT, yGT;
    GlobalTensor<float> meanGT, rstdGT;
    TQue<TPosition::VECIN, 1> inQueue;
    TQue<TPosition::VECIN, 1> inQueueGamma;
    TQue<TPosition::VECIN, 1> inQueueBeta;
    TQue<TPosition::VECOUT, 1> outQueue;
    TQue<TPosition::VECOUT, 1> outQueueMean;
    TQue<TPosition::VECOUT, 1> outQueueRstd;
    TQue<TPosition::VECCALC, 1> addTmpQueue;
    TQue<TPosition::VECCALC, 1> transposeTmpQueue;

    TokenMixingArgs* args;
    uint32_t bshLength_;
    uint32_t bsLength_;
    LayerNormSeparateTiling tiling1_;

    static constexpr uint32_t T_DATA_BLOCK = AscendC::ONE_BLK_SIZE / sizeof(T);
};
}  // namespace TokenMixing_Kernel

extern "C" __global__ __aicore__ void token_mixing(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                   GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TokenMixing_Kernel::TokenMixingArgs args{x, gamma, beta, y, mean, rstd, tiling_data.epsilon, tiling_data.xDim0, tiling_data.xDim1, tiling_data.xDim2, tiling_data.xDim2WithPadding};
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        TokenMixing_Kernel::TokenMixing<float> kernel;
        kernel.Init(&args, tiling_data.layernormSeparateTilingData, &pipe);
        kernel.Process();
    }
    // else if (TILING_KEY_IS(1)) {
    //     TokenMixing_Kernel::TokenMixing<half> kernel;
    //     kernel.Init(&args, tiling_data.layernormTilingData, tiling_data.layernormSeparateTilingData, &pipe);
    //     kernel.Process();
    // }
    // else if (TILING_KEY_IS(2)) {
    //     TokenMixing_Kernel::TokenMixing<bfloat16_t> kernel;
    //     kernel.Init(&args, &pipe);
    //     kernel.Process();
    // }
}
