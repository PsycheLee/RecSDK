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
constexpr int32_t ALIGN_32 = 32;
struct TokenMixingArgs {
    GM_ADDR x;
    GM_ADDR gamma;
    GM_ADDR beta;
    GM_ADDR y;
    GM_ADDR mean;
    GM_ADDR vari;
    float epsilon;
    int32_t xDim0;
    int32_t xDim1;
    int32_t xDim2;
};

template <typename T>
__aicore__ inline void CpGm2Local(const LocalTensor<T>& lt, const GlobalTensor<T>& gt, int64_t len)
{
    // DataCopy(lt, gt, len);
    uint32_t alignLen = len * sizeof(T) / ALIGN_32 * ALIGN_32;
    uint32_t unAlignLen = len * sizeof(T) - alignLen;

    DataCopy(lt, gt, alignLen / sizeof(T));
    if (unAlignLen != 0) {
        const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
        const DataCopyPadExtParams<T> dataCopyPadExtParams{false, 0, 0, 0};
        DataCopyPad(lt[alignLen / sizeof(T)], gt[alignLen / sizeof(T)], dataCopyExtParams, dataCopyPadExtParams);
    }
}

template <typename T>
__aicore__ inline void CpLocal2Gm(const GlobalTensor<T>& gt, const LocalTensor<T>& lt, int64_t len)
{
    // DataCopy(gt, lt, len);
    uint32_t alignLen = len * sizeof(T) / ALIGN_32 * ALIGN_32;
    uint32_t unAlignLen = len * sizeof(T) - alignLen;

    GlobalTensor<uint8_t> uint8Gt;
    uint8Gt.SetGlobalBuffer((__gm__ uint8_t*)gt.GetPhyAddr(), len * sizeof(T));
    LocalTensor<uint8_t> uint8Lt = lt.template ReinterpretCast<uint8_t>();

    DataCopy(uint8Gt, uint8Lt, alignLen);
    if (unAlignLen != 0) {
        const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
        DataCopyPad(uint8Gt[alignLen], uint8Lt[alignLen], dataCopyExtParams);
    }
}
template <typename T>
class TokenMixing {
public:
    __aicore__ inline TokenMixing(){};

    // 初始化函数，完成内存初始化相关操作
    __aicore__ inline void Init(TokenMixingArgs* args, LayerNormTiling tiling, ConfusionTransposeTiling tTiling, TPipe* pipe)
    {
        this->args = args;
        this->pipe = pipe;
        bshLength_ = (args->xDim0) * (args->xDim1) * (args->xDim2);
        bsLength_ = (args->xDim0) * (args->xDim1);
        xGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->x), bshLength_);
        gammaGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->gamma), args->xDim2);
        betaGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->beta), args->xDim2);
        yGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->y), bshLength_);
        meanGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->mean), bsLength_);
        variGT.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args->vari), bsLength_);
        pipe->InitBuffer(inQueue, 1, bshLength_ * sizeof(T));
        pipe->InitBuffer(inQueueGamma, 1, (args->xDim2) * sizeof(T));
        pipe->InitBuffer(inQueueBeta, 1, (args->xDim2) * sizeof(T));
        pipe->InitBuffer(outQueue, 1, bshLength_ * sizeof(T));
        pipe->InitBuffer(outQueueMean, 1, bsLength_ * sizeof(T));
        pipe->InitBuffer(outQueueVari, 1, bsLength_ * sizeof(T));
        pipe->InitBuffer(tmpQueue, 1, (args->xDim1 + 2) * 16 * 16);
        pipe->InitBuffer(transposeTmpQueue, 1, bshLength_ * sizeof(T));
        pipe->InitBuffer(addTmpQueue, 1, bshLength_ * sizeof(T));
        tiling_ = tiling;
        transposeTiling_ = tTiling;
    }

    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
    }

private:
    __aicore__ inline void CopyIn()
    {
        // printf("global tensor xGT, %f, %f\n", xGT.GetValue(0), xGT.GetValue(1));
        // for (size_t i = 0; i < (args->xDim0) * (args->xDim1) * (args->xDim2); ++i) {
        //     printf("global tensor, idx: %zu, %d", i, printxGT.GetValue(i));
        // }

        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        CpGm2Local(xLocal, xGT, (args->xDim0) * (args->xDim1) * (args->xDim2));
        inQueue.EnQue(xLocal);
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
        LocalTensor<T> meanLocal = outQueueMean.AllocTensor<T>();
        LocalTensor<T> varianceLocal = outQueueVari.AllocTensor<T>();
        LocalTensor<T> transposeTmpLocal = transposeTmpQueue.AllocTensor<T>();
        LocalTensor<T> addTmpLocal = addTmpQueue.AllocTensor<T>();
        LocalTensor<uint8_t> stackBuffer = tmpQueue.AllocTensor<uint8_t>();
        TransposeParamsExt transposeParams;
        transposeParams.nSize = args->xDim0;
        transposeParams.cSize = args->xDim1;
        transposeParams.hSize = 1;
        transposeParams.wSize = args->xDim2;
        transposeParams.transposeType = TransposeType::TRANSPOSE_NCHW2NHWC;
        // Transpose(yLocal, xLocal, stackBuffer, transposeParams);
        // ConfusionTranspose(yLocal, xLocal, AscendC::TransposeType::TRANSPOSE_ND2ND_ONLY, this->transposeTiling_);
        // printf("local tensor yLocal, %f, %f\n", yLocal.GetValue(0), yLocal.GetValue(1));
        // printf("local tensor xLocal, %f, %f\n", xLocal.GetValue(0), xLocal.GetValue(1));
        // printf("local tensor transposeTmpLocal, %f, %f\n", transposeTmpLocal.GetValue(0), transposeTmpLocal.GetValue(1));
        Add(yLocal, xLocal, xLocal, bshLength_);
        // LayerNorm<T, false>(yLocal, meanLocal, varianceLocal, yLocal, gammaLocal, betaLocal, static_cast<T>(args->epsilon), tiling_);

        // printf("local tensor yLocal, %f, %f\n", yLocal.GetValue(0), yLocal.GetValue(1));
        outQueue.EnQue<T>(yLocal);
        outQueueMean.EnQue<T>(meanLocal);
        outQueueVari.EnQue<T>(varianceLocal);

        LocalTensor<T> yNewLocal = outQueue.DeQue<T>();
        CpLocal2Gm(yGT, yNewLocal, bshLength_);
        // printf("global tensor yGT, %f, %f\n", yGT.GetValue(0), yGT.GetValue(1));
        transposeTmpQueue.FreeTensor(transposeTmpLocal);
        addTmpQueue.FreeTensor(addTmpLocal);
        inQueue.FreeTensor(xLocal);
        outQueue.FreeTensor(yNewLocal);
        tmpQueue.FreeTensor(stackBuffer);
    }

    TPipe* pipe;
    GlobalTensor<T> xGT, gammaGT, betaGT, yGT, meanGT, variGT;
    TQue<TPosition::VECIN, 1> inQueue;
    TQue<TPosition::VECIN, 1> inQueueGamma;
    TQue<TPosition::VECIN, 1> inQueueBeta;
    TQue<TPosition::VECOUT, 1> outQueue;
    TQue<TPosition::VECOUT, 1> outQueueMean;
    TQue<TPosition::VECOUT, 1> outQueueVari;
    TQue<TPosition::VECCALC, 1> tmpQueue;
    TQue<TPosition::VECCALC, 1> transposeTmpQueue;
    TQue<TPosition::VECCALC, 1> addTmpQueue;

    TokenMixingArgs* args;
    uint32_t bshLength_;
    uint32_t bsLength_;
    LayerNormTiling tiling_;
    ConfusionTransposeTiling transposeTiling_;

    static constexpr uint32_t T_DATA_BLOCK = AscendC::ONE_BLK_SIZE / sizeof(T);
};
}  // namespace TokenMixing_Kernel

extern "C" __global__ __aicore__ void token_mixing(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                   GM_ADDR vari, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TokenMixing_Kernel::TokenMixingArgs args{x, gamma, beta, y, mean, vari, tiling_data.epsilon, tiling_data.xDim0, tiling_data.xDim1, tiling_data.xDim2};
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        TokenMixing_Kernel::TokenMixing<float> kernel;
        kernel.Init(&args, tiling_data.layernormTilingData, tiling_data.confusionTransposeTilingData, &pipe);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        TokenMixing_Kernel::TokenMixing<half> kernel;
        kernel.Init(&args, tiling_data.layernormTilingData, tiling_data.confusionTransposeTilingData, &pipe);
        kernel.Process();
    }
    // else if (TILING_KEY_IS(2)) {
    //     TokenMixing_Kernel::TokenMixing<bfloat16_t> kernel;
    //     kernel.Init(&args, &pipe);
    //     kernel.Process();
    // }
}
