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


#ifndef GT_JAGGED_FP16_R0_KERNEL_H
#define GT_JAGGED_FP16_R0_KERNEL_H
#include <cstdint>
#include "hstu_dense_backward_kernel_common.h"
#include "matmul_j_f16_r0_const.h"

struct MatmulArgs {
    const int64_t accumPipeId;
    const int64_t QOrGOffset; // Q和G的位置是一样的，所以可以复用
    const int64_t KOrVOffset; // K和V的位置是一样的，所以可以复用
    const int64_t ActureQLen;
    const int64_t ActureKLen;
};
namespace HstuDenseBackward {

template <typename qType, int64_t blockHeightQ, int64_t blockHeightK, int64_t headNum, int64_t headDim>
class MmMgmtFp16R0Jagged {
public:
    __aicore__ inline MmMgmtFp16R0Jagged(const AddrArgs* addrArgs, const BaseShapeArgs* baseShape) {
        this->addrArgs_ = addrArgs;
        this->baseShape_ = baseShape;
        this->Init();
    }

    __aicore__ inline void Init()
    {

        GM_ADDR workspace = addrArgs_->workspace;
        GM_ADDR curAICWorkspace;

        const int64_t batchSize = baseShape_->batchSize;
        const int64_t maxSeqLen = baseShape_->maxSeqLen;

        const uint32_t aivNum = GetBlockNum() * VCORE_NUM_IN_ONE_AIC;
        
        grad_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->grad));
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->q));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->k));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->v));

        qGrad_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->qGrad));
        kGrad_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->kGrad));
        vGrad_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(addrArgs_->vGrad));

        const int64_t qkMatmulTempSpace = blockHeightQ * blockHeightK;
        const int64_t gvMatmulTempSpace = blockHeightQ * blockHeightK;
        const int64_t vGradAccumTempSpace = blockHeightQ * headDim;
        const int64_t kGradAccumTempSpace = blockHeightQ * headDim;
        const int64_t scoreTempSpace = blockHeightQ * blockHeightK;
        const int64_t maskTempSpace = blockHeightQ * blockHeightK;
        const int64_t biasOrSGradTempSpace = blockHeightQ * blockHeightK;
        const int64_t qGradAccumTempSpace = batchSize * headNum * maxSeqLen * headDim;

        int64_t totalTempSpaceForOneVec =
            MID_USE_TIMES * ((vGradAccumTempSpace + kGradAccumTempSpace) * sizeof(float) +
                             (qkMatmulTempSpace + gvMatmulTempSpace + scoreTempSpace) * sizeof(qType)) +
            maskTempSpace * sizeof(qType);

        totalTempSpaceForOneVec += biasOrSGradTempSpace * sizeof(qType) * MID_USE_TIMES;


        curAICWorkspace = reinterpret_cast<__gm__ uint8_t*>(workspace) + GetBlockIdx() * totalTempSpaceForOneVec;

        qkTemp_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), qkMatmulTempSpace * MID_USE_TIMES);
        curAICWorkspace += qkMatmulTempSpace * sizeof(qType) * MID_USE_TIMES;

        gvTemp_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), gvMatmulTempSpace * MID_USE_TIMES);
        curAICWorkspace += gvMatmulTempSpace * sizeof(qType) * MID_USE_TIMES;

        scoreTemp_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), scoreTempSpace * MID_USE_TIMES);
        curAICWorkspace += scoreTempSpace * sizeof(qType) * MID_USE_TIMES;

        vGradAccumTemp_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(curAICWorkspace),
                                       vGradAccumTempSpace * MID_USE_TIMES);
        curAICWorkspace += vGradAccumTempSpace * sizeof(float) * MID_USE_TIMES;

        kGradAccumTemp_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(curAICWorkspace),
                                       kGradAccumTempSpace * MID_USE_TIMES);
        curAICWorkspace += kGradAccumTempSpace * sizeof(float) * MID_USE_TIMES;

        scoreGradTemp_.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), biasOrSGradTempSpace * MID_USE_TIMES);
        curAICWorkspace += biasOrSGradTempSpace * sizeof(qType) * MID_USE_TIMES;

        qGradAccumTemp_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(workspace) +
                                            aivNum * totalTempSpaceForOneVec),
            qGradAccumTempSpace);

        // 所有核共享一片globalMemory，且存在累加操作，每次执行需要清理内存防止上次执行结果残留数据影响本次结果
        // 多核执行后需要调用SyncAll保证多核间同步正常
        int64_t unitClear = qGradAccumTempSpace / aivNum;
        int64_t leftClear = qGradAccumTempSpace % aivNum;
        uint64_t globalOffset = GetBlockIdx() * unitClear;
        uint64_t clearLen = unitClear;
        if (GetBlockIdx() == aivNum - 1) {
            clearLen += leftClear;
        }
        GlobalTensor<float> thisBlockQGrad;
        thisBlockQGrad.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(workspace) +
                                            aivNum * totalTempSpaceForOneVec + globalOffset * sizeof(float)),
            clearLen);
        // InitGlobalMemory(thisBlockQGrad, clearLen, static_cast<float>(0));
        SyncAll();
    }


    __aicore__ inline void DoQkMatmul(const MatmulArgs& matmulArgs)
    {
        const int64_t actureOutOffset = matmulArgs.accumPipeId * blockHeightQ * blockHeightK;
        qkOrGvMatmul_.SetTail(matmulArgs.ActureQLen, matmulArgs.ActureKLen, headDim);
        qkOrGvMatmul_.SetTensorA(q_[matmulArgs.QOrGOffset]);
        qkOrGvMatmul_.SetTensorB(k_[matmulArgs.KOrVOffset], true);
        qkOrGvMatmul_.template IterateAll<false>(qkTemp_[actureOutOffset], 0, false, true);
    }

    __aicore__ inline void DoGvMatmul(const MatmulArgs& matmulArgs)
    {
        const int64_t actureOutOffset = matmulArgs.accumPipeId * blockHeightQ * blockHeightK;
        qkOrGvMatmul_.SetTail(matmulArgs.ActureQLen, matmulArgs.ActureKLen, headDim);
        qkOrGvMatmul_.SetTensorA(grad_[matmulArgs.QOrGOffset]);   
        qkOrGvMatmul_.SetTensorB(v_[matmulArgs.KOrVOffset], true);
        qkOrGvMatmul_.template IterateAll<false>(gvTemp_[actureOutOffset], 0, false, true);
    }

    __aicore__ inline void DoKGradMatmul(const MatmulArgs& matmulArgs, bool isFirstBlock)
    {
        const int64_t acScoreTempOffset = matmulArgs.accumPipeId * blockHeightQ * blockHeightK;
        const int64_t kOutOffset = matmulArgs.accumPipeId  * blockHeightK * headDim;
        kGradMatmul_.SetTail(matmulArgs.ActureKLen, headDim, matmulArgs.ActureQLen);
        kGradMatmul_.SetTensorA(scoreGradTemp_[acScoreTempOffset], true);
        kGradMatmul_.SetTensorB(q_[matmulArgs.QOrGOffset]);
        kGradMatmul_.template IterateAll<false>(kGradAccumTemp_[kOutOffset], isFirstBlock ? 0 : 1, false, true);
    }

    __aicore__ inline void DoVGradMatmul(const MatmulArgs& matmulArgs, bool isFirstBlock)
    {
        const int64_t acScoreTempOffset = matmulArgs.accumPipeId * blockHeightQ * blockHeightK;
        const int64_t vOutOffset = matmulArgs.accumPipeId  * blockHeightK * headDim;
        vGradMatmul_.SetTail(matmulArgs.ActureKLen, headDim, matmulArgs.ActureQLen);
        vGradMatmul_.SetTensorA(scoreTemp_[acScoreTempOffset], true);
        vGradMatmul_.SetTensorB(grad_[matmulArgs.QOrGOffset]);
        vGradMatmul_.template IterateAll<false>(vGradAccumTemp_[vOutOffset], isFirstBlock ? 0 : 1, false, true);
    }

    __aicore__ inline void DoQGradMatmul(const MatmulArgs& matmulArgs, int64_t qGradOutoffset, bool isFirstBlock)
    {
        const int64_t acScoreTempOffset = matmulArgs.accumPipeId * blockHeightQ * blockHeightK;
        const int64_t qOutOffset = matmulArgs.accumPipeId  * blockHeightQ * headDim;
        qGradMatmul_.SetTail(matmulArgs.ActureQLen, headDim, matmulArgs.ActureKLen);
        qGradMatmul_.SetTensorA(scoreGradTemp_[acScoreTempOffset]);
        qGradMatmul_.SetTensorB(k_[matmulArgs.QOrGOffset]);
        qGradMatmul_.template IterateAll<false>(qGradAccumTemp_[qGradOutoffset], isFirstBlock ? 0 : 1, false, true);
    }

    __aicore__ inline void QkOrGvMatmulWait()
    {
        qkOrGvMatmul_.WaitIterateAll();
        qkOrGvMatmul_.End();
    }

    __aicore__ inline void kGradMatmulWait()
    {
        kGradMatmul_.WaitIterateAll();
        kGradMatmul_.End();
    }

    __aicore__ inline void vGradMatmulWait()
    {
        vGradMatmul_.WaitIterateAll();
        vGradMatmul_.End();
    }

    __aicore__ inline void qGradMatmulWait()
    {
        qGradMatmul_.WaitIterateAll();
        qGradMatmul_.End();
    }

    const AddrArgs* __restrict addrArgs_;
    const BaseShapeArgs* __restrict baseShape_;

    // Gt
    GlobalTensor<qType> grad_;
    GlobalTensor<qType> q_;
    GlobalTensor<qType> k_;
    GlobalTensor<qType> v_;

    GlobalTensor<qType> qGrad_;
    GlobalTensor<qType> kGrad_;
    GlobalTensor<qType> vGrad_;
    GlobalTensor<qType> attnBiasGrad_;

    GlobalTensor<qType> qkTemp_;
    GlobalTensor<qType> gvTemp_;
    GlobalTensor<qType> scoreTemp_;
    GlobalTensor<float> kGradAccumTemp_;  // qGrad share temp space with kGrad
    GlobalTensor<float> vGradAccumTemp_;
    GlobalTensor<float> qGradAccumTemp_;
    GlobalTensor<qType> scoreGradTemp_;

    using MatmulJF16R0Const = MatmulJF16R0Const<qType, headNum, headDim>;
    // QkMatmul
    using QK_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using QK_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>;
    using QK_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using QK_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>;
    using QK_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, MatmulJF16R0Const::CopyQKA1_Strd, MatmulJF16R0Const::CopyQKB1_Strd_Trans>;
    
    static constexpr auto staticQkTilingCfg =
        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(MatmulJF16R0Const::mmStaticConfigQKOrGVFp16, MatmulJF16R0Const::MATMUL_L1_SIZE);
    matmul::Matmul<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T, staticQkTilingCfg, QK_MM_CB_T> qkOrGvMatmul_;

    // QkMatmul
    using KG_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>;
    using KG_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using KG_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
    using KG_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>;
    using KG_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, nullptr, MatmulJF16R0Const::CopyVGradB1_Strd>;

    static constexpr auto staticKGradTilingCfg =
        GetMatmulApiTiling<KG_MM_A_T, KG_MM_B_T, KG_MM_C_T, KG_MM_BIAS_T>(MatmulJF16R0Const::mmStaticConfigKGradFp16, MatmulJF16R0Const::MATMUL_L1_SIZE);
    matmul::Matmul<KG_MM_A_T, KG_MM_B_T, KG_MM_C_T, KG_MM_BIAS_T, staticKGradTilingCfg, KG_MM_CB_T> kGradMatmul_;

    // VGradMatmul
    using VG_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>;
    using VG_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using VG_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
    using VG_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>;
    using VG_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, nullptr, MatmulJF16R0Const::CopyVGradB1_Strd>;

    static constexpr auto staticVGradTilingCfg =
        GetMatmulApiTiling<VG_MM_A_T, VG_MM_B_T, VG_MM_C_T, VG_MM_BIAS_T>(MatmulJF16R0Const::mmStaticConfigVGradFp16, MatmulJF16R0Const::MATMUL_L1_SIZE);
    matmul::Matmul<VG_MM_A_T, VG_MM_B_T, VG_MM_C_T, VG_MM_BIAS_T, staticVGradTilingCfg, VG_MM_CB_T> vGradMatmul_;

    // QGradMatmul
    using QG_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using QG_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using QG_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
    using QG_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>;
    using QG_MM_CB_T =
        matmul::MatmulCallBackFunc<nullptr, nullptr, MatmulJF16R0Const::CopyVGradB1_Strd>;

    static constexpr auto staticQGradTilingCfg =
        GetMatmulApiTiling<QG_MM_A_T, QG_MM_B_T, QG_MM_C_T, QG_MM_BIAS_T>(MatmulJF16R0Const::mmStaticConfigQGradFp16, MatmulJF16R0Const::MATMUL_L1_SIZE);
    matmul::Matmul<QG_MM_A_T, QG_MM_B_T, QG_MM_C_T, QG_MM_BIAS_T, staticQGradTilingCfg, QG_MM_CB_T> qGradMatmul_;
};
} // namespace HstuDenseBackward

#endif