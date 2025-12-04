/* Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.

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

#ifndef HSTU_DENSE_FORWARD_KERNEL_PATTEN_BSND_H
#define HSTU_DENSE_FORWARD_KERNEL_PATTEN_BSND_H

#include <unistd.h>

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "hstu_dense_causal_mask.h"
#include "hstu_common_const.h"
#include "./matmul/matmul_constexpr.h"
#include "./vector/vector_constexpr.h"

using namespace AscendC;

namespace HstuDenseForward {

constexpr int SPLIT_CORE = 2;
constexpr int ALIGN_16 = 16;

constexpr int VCORE_NUM_IN_ONE_AIC = 2;
constexpr int COMPUTE_PIPE_NUM = 3;
constexpr int TRANS_PIPE_NUM = 4;
constexpr int INT_ALIGN_NUM = 8;

struct Args {
    // hstu normal
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR mask;
    GM_ADDR attnBias;
    // jagged
    GM_ADDR seqOffsetQ;
    GM_ADDR seqOffsetK;
    // page
    GM_ADDR seqOffsetT;
    GM_ADDR kvCache;
    GM_ADDR pageOffsets;
    GM_ADDR pageIds;
    GM_ADDR lastPageLen;
    // mask
    GM_ADDR numContext;
    GM_ADDR numTarget;

    GM_ADDR attnOutput;
    GM_ADDR workspace;
    GM_ADDR tiling;
};

template <typename qType>
__aicore__ inline void CopyQKA1(const LocalTensor<int8_t>& aMatrix, const __gm__ void* gm, int row, int col, int useM,
                                int useK, const uint64_t tilingPtr, const uint64_t dataPtr)
{
    GlobalTensor<qType> globalGt;
    globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)), useM * useK);
    int blockLen = useM * useK;

    //HstuDenseForwardTilingData* tilingP = reinterpret_cast<HstuDenseForwardTilingData*>(tilingPtr);
    int64_t dim = BLOCK_K;
    int64_t headNum = static_cast<int32_t>(dataPtr);
    int32_t baseM = mmStaticConfigQK.basicM;
    int32_t baseK = mmStaticConfigQK.basicK;

    auto alignOfM = AlignUp(useM, ALIGN_16);
    Nd2NzParams param = {
        1, (uint16_t)useM, (uint16_t)useK, 0, static_cast<uint16_t>(dim * headNum), (uint16_t)alignOfM, 1, 0
    };

    int64_t offsetOfGt = row * dim * headNum * baseM + col * baseK;
    DataCopy(aMatrix.ReinterpretCast<qType>(), globalGt[offsetOfGt], param);
};

template <typename qType>
__aicore__ inline void CopyQKB1(const LocalTensor<int8_t>& bMatrix, const __gm__ void* gm, int row, int col, int useK,
                                int useN, const uint64_t tilingPtr, const uint64_t dataPtr)
{
    GlobalTensor<qType> globalGt;
    globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)), useN * useK);

    //HstuDenseForwardTilingData* tilingP = reinterpret_cast<HstuDenseForwardTilingData*>(tilingPtr);
    int64_t dim = BLOCK_K;
    int32_t headNum = static_cast<int32_t>(dataPtr);
    int32_t baseN = mmStaticConfigQK.basicN;
    int32_t baseK = mmStaticConfigQK.basicK;

    //    printf("mmStaticConfigQK=\n");
    //    printf(" singleM %d\n", mmStaticConfigQK.singleCoreM);
    //    printf(" singleN %d\n", mmStaticConfigQK.singleCoreN);
    //    printf(" singlek %d\n", mmStaticConfigQK.singleCoreK);
    //    printf(" baseM %d\n", mmStaticConfigQK.basicM);
    //    printf(" baseN %d\n", mmStaticConfigQK.basicN);
    //    printf(" basek %d\n", mmStaticConfigQK.basicK);
    //////    printf(" get_depthA1 %d\n", mmStaticConfigQK.depthA1);
    //////    printf(" get_depthB1 %d\n", mmStaticConfigQK.depthB1);
    //    printf(" get_stepM %d\n", mmStaticConfigQK.stepM);
    //    printf(" get_stepN %d\n", mmStaticConfigQK.stepN);
    ////    printf(" get_stepKa %d\n", mmStaticConfigQK.stepKa);
    ////    printf(" get_stepKb %d\n", mmStaticConfigQK.stepKb);
    //    printf("===============================\n");

    auto alignOfN = AlignUp(useN, ALIGN_16);
    Nd2NzParams param = {
        1, (uint16_t)useN, (uint16_t)useK, 0, static_cast<uint16_t>(dim * headNum), (uint16_t)alignOfN, 1, 0
    };

    int64_t offsetOfGt = col * dim * headNum * baseN + row * baseK;
    DataCopy(bMatrix.ReinterpretCast<qType>(), globalGt[offsetOfGt], param);
};

template <typename qType>
__aicore__ inline void CopySVB1(const LocalTensor<int8_t>& bMatrix, const __gm__ void* gm, int row, int col, int useK,
                                int useN, const uint64_t tilingPtr, const uint64_t dataPtr)
{
    GlobalTensor<qType> globalGt;
    globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)), useN * useK);

    //HstuDenseForwardTilingData* tilingP = reinterpret_cast<HstuDenseForwardTilingData*>(tilingPtr);
    int64_t dim = BLOCK_K;
    int32_t headNum = static_cast<int32_t>(dataPtr);
    int32_t baseN = mmStaticConfigSV.basicN;
    int32_t baseK = mmStaticConfigSV.basicK;
    auto alignOfK = AlignUp(useK, ALIGN_16);

    //    printf("mmStaticConfigSV=\n");
    //    printf(" singleM %d\n", mmStaticConfigSV.singleCoreM);
    //    printf(" singleN %d\n", mmStaticConfigSV.singleCoreN);
    //    printf(" singlek %d\n", mmStaticConfigSV.singleCoreK);
    //    printf(" baseM %d\n", mmStaticConfigSV.basicM);
    //    printf(" baseN %d\n", mmStaticConfigSV.basicN);
    //    printf(" basek %d\n", mmStaticConfigSV.basicK);
    //////    printf(" get_depthA1 %d\n", mmStaticConfigSV.depthA1);
    //////    printf(" get_depthB1 %d\n", mmStaticConfigSV.depthB1);
    //    printf(" get_stepM %d\n", mmStaticConfigSV.stepM);
    //    printf(" get_stepN %d\n", mmStaticConfigSV.stepN);
    //////    printf(" get_stepKa %d\n", mmStaticConfigSV.stepKa);
    //////    printf(" get_stepKb %d\n", mmStaticConfigSV.stepKb);
    //    printf("===============================\n");


    Nd2NzParams param = {
        1, (uint16_t)useK, (uint16_t)useN, 0, static_cast<uint16_t>(dim * headNum), (uint16_t)alignOfK, 1, 0
    };

    int64_t offsetOfGt = row * dim * headNum * baseK + col * baseN;
    DataCopy(bMatrix.ReinterpretCast<qType>(), globalGt[offsetOfGt], param);
};

template <typename qType, int ElementOfBlock = DATA_ALIGN_BYTES / sizeof(qType)>
class HstuDenseForwardKernelPattenBsnd {
public:
    __aicore__ inline HstuDenseForwardKernelPattenBsnd() {}
    __aicore__ inline void Init(const Args& args, const HstuDenseForwardTilingData* __restrict tilingDataPtr,
                                TPipe* pipePtr)
    {
        PrintTilingStatic(1, staticQKTilingCfg);
        PrintTilingStatic(2, staticSVTilingCfg);
        InitArgs(args, tilingDataPtr);
        InitPipe(pipePtr);
    }

    __aicore__ inline void InitArgs(const Args& args, const HstuDenseForwardTilingData* __restrict tilingDataPtr)
    {
        q = args.q;
        k = args.k;
        v = args.v;
        attnBias = args.attnBias;
        mask = args.mask;
        seqOffsetQ = args.seqOffsetQ;
        seqOffsetK = args.seqOffsetK;

        attnOutput = args.attnOutput;
        workspace = args.workspace;

        numContext = args.numContext;
        numTarget = args.numTarget;
        // Batch Size
        xDim0 = tilingDataPtr->batchSize;
        // Seq Len
        xDim1 = tilingDataPtr->seqLen;
        this->maxSeqLenQ = tilingDataPtr->maxSeqLenq;
        this->maxSeqLenK = tilingDataPtr->maxSeqLenk;
        // Head Num
        xDim2 = tilingDataPtr->headNum;
        // Embedding Dim
        xDim3 = tilingDataPtr->dim;

        // Tiling
        blockHeight = tilingDataPtr->blockHeight;

        // attr
        siluScale = tilingDataPtr->siluScale;
        targetGroupSize = tilingDataPtr->targetGroupSize;
        maskType = static_cast<CausalMaskT>(tilingDataPtr->maskType);
        enableBias = (tilingDataPtr->enableBias == 1);

        // copyKV
        copyHeadNum = xDim2;
        qkMatmul.SetSelfDefineData(copyHeadNum);
        svMatmul.SetSelfDefineData(copyHeadNum);
    }

    __aicore__ inline void InitPipe(TPipe* pipePtr)
    {
        pipe = pipePtr;

        // Gt
        qGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(q));
        kGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(k));
        vGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(v));

        if (enableBias) {
            attnBiasGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(attnBias));
        }

        if (maskType == CausalMaskT::MASK_CUSTOME) {
            attnMaskGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(mask));
        }

        attnOutputGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(attnOutput));

        int64_t oneBlockMidElem = BLOCK_M * BLOCK_N * COMPUTE_PIPE_NUM;
        int64_t oneCoreMidElem = GetBlockNum() * GetTaskRation() * oneBlockMidElem;

        int64_t oneBlockMidTransElem = BLOCK_M * xDim3 * TRANS_PIPE_NUM;
        int64_t oneCoreTransMidElem = GetBlockNum() * GetTaskRation() * oneBlockMidTransElem;
        int64_t kvOffset = oneCoreMidElem + oneCoreTransMidElem * 3; // svResultGt midkGt midvGt

        attnScoreGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(workspace) + GetBlockIdx() * oneBlockMidElem);
        svResultGt.SetGlobalBuffer(
            reinterpret_cast<__gm__ qType*>(workspace) + oneCoreMidElem + GetBlockIdx() * oneBlockMidTransElem,
            oneBlockMidTransElem);
        // Ub
        vectorScoreUbBlockElem = VEC_PER_PROCESS * blockHeight / USE_QUEUE_NUM;

        // Init pipe total 42K * 4 = 168K
        pipe->InitBuffer(queIn, USE_QUEUE_NUM, vectorScoreUbBlockElem * sizeof(qType));
        pipe->InitBuffer(tmpBuff, USE_QUEUE_NUM, vectorScoreUbBlockElem * sizeof(float));
        pipe->InitBuffer(tmpBuffOut, USE_QUEUE_NUM, vectorScoreUbBlockElem * sizeof(float));
        pipe->InitBuffer(queOut, USE_QUEUE_NUM, vectorScoreUbBlockElem * sizeof(qType));
    }

    __aicore__ inline void WaitQkMatmul()
    {
        qkMatmul.WaitIterateAll();
        // 多个Matmul对象之间切换计算时，必须调用一次End函数，用于释放Matmul计算资源，防止多个Matmul对象的计算资源冲突
        qkMatmul.End();
    }

    __aicore__ inline void WaitSvMatmul()
    {
        svMatmul.WaitIterateAll();
        svMatmul.End();
    }

    __aicore__ inline void SiluProcess(
        LocalTensor<float> &tmpLt, LocalTensor<float> &tmpLtOut,
        int64_t offset, int64_t thisLen, uint16_t blkCnt, float scale,
        DataCopyParams &srcCopyParam, DataCopyParams &dstCopyParam)
    {
        auto inLt = queIn.AllocTensor<qType>();

        // copy in mte2
        srcCopyParam.blockCount = blkCnt;
        DataCopy(inLt, attnScoreGt[offset], srcCopyParam);

        queIn.EnQue(inLt);
        queIn.DeQue();

        // cast vector
        Cast(tmpLt, inLt, RoundMode::CAST_NONE, thisLen);
        queIn.FreeTensor(inLt);

        // silu + scale vector
        Silu<float>(tmpLtOut, tmpLt, thisLen);
        Muls<float>(tmpLtOut, tmpLtOut, scale, thisLen);

        auto outLt = queOut.AllocTensor<qType>();

        // cast vector
        Cast(outLt, tmpLtOut, RoundMode::CAST_RINT, thisLen);

        queOut.EnQue(outLt);
        queOut.DeQue();

        // copy out mte3
        dstCopyParam.blockCount = blkCnt;
        DataCopy(attnScoreGt[offset], outLt, dstCopyParam);
        queOut.FreeTensor(outLt);
    }

    template<typename MaskInfoType>
    __aicore__ inline void VecScoreImpl(
        int64_t taskId,
        int64_t biasOffset,
        int64_t maskOffset,
        float scale,
        MaskInfoType& maskinfo,
        uint32_t m,
        uint32_t n)
    {
        uint32_t alignN = AlignUp(n, static_cast<uint32_t>(ElementOfBlock));
        int64_t midResultIdx = taskId % COMPUTE_PIPE_NUM;
        int64_t offset = midResultIdx * BLOCK_M * BLOCK_N;

        uint16_t blockLens = static_cast<uint16_t>(alignN * sizeof(qType) / DATA_ALIGN_BYTES);
        uint16_t blockStride = static_cast<uint16_t>((BLOCK_N - alignN) * sizeof(qType) / DATA_ALIGN_BYTES);
        DataCopyParams srcCopyParam = { 0, blockLens, blockStride, 0 };
        DataCopyParams dstCopyParam = { 0, blockLens, 0, blockStride };

        int64_t totalBlk = m;
        int64_t perBlk = vectorScoreUbBlockElem / alignN;
        auto loopCnt = totalBlk / perBlk;
        auto tailBlk = totalBlk % perBlk;

        auto tmpLt = tmpBuff.AllocTensor<float>();
        auto tmpLtOut = tmpBuffOut.AllocTensor<float>();

        for (auto i = 0; i < loopCnt; i++) {
            int64_t thisLen = perBlk * alignN;
            int64_t thisOffset = offset + i * perBlk * BLOCK_N;
            this->SiluProcess(tmpLt, tmpLtOut, thisOffset, thisLen,
                              perBlk, scale, srcCopyParam, dstCopyParam);
        }

        if (tailBlk != 0) {
            int64_t thisLen = tailBlk * alignN;
            int64_t thisOffset = offset + loopCnt * perBlk * BLOCK_N;
            this->SiluProcess(tmpLt, tmpLtOut, thisOffset, thisLen,
                              tailBlk, scale, srcCopyParam, dstCopyParam);
        }

        tmpBuffOut.FreeTensor(tmpLtOut);
        tmpBuff.FreeTensor(tmpLt);
    }

    __aicore__ inline void DoQkMatmulImpl(int64_t qOffset, int64_t kOffset, uint32_t taskId, uint32_t m, uint32_t n,
                                          uint32_t k)
    {
        int64_t midResultIdx = taskId % COMPUTE_PIPE_NUM;
        int64_t outOffset = midResultIdx * BLOCK_M * BLOCK_N;

        qkMatmul.SetTensorA(qGt[qOffset]);
        qkMatmul.SetTensorB(kGt[kOffset], true);
        qkMatmul.SetTail(m, n, -1);

        qkMatmul.template IterateAll<false>(attnScoreGt[outOffset], 0, false, true);
    }

    __aicore__ inline void DoQkMatmulImpl(int64_t qOffset, int64_t kOffset, uint32_t taskId, uint32_t m, uint32_t n,
                                          uint32_t k, const GlobalTensor<qType>& midkGt)
    {
        int64_t midResultIdx = taskId % COMPUTE_PIPE_NUM;
        int64_t outOffset = midResultIdx * BLOCK_M * BLOCK_N;

        qkMatmul.SetTensorA(qGt[qOffset]);
        qkMatmul.SetTensorB(midkGt[kOffset], true);
        qkMatmul.SetTail(m, n, -1);

        qkMatmul.template IterateAll<false>(attnScoreGt[outOffset], 0, false, true);
    }

    __aicore__ inline void DoSvMatmulImpl(int64_t vOffset, uint32_t taskId, uint32_t transTaskId, int isAtomicAdd,
                                          uint32_t m, uint32_t n, uint32_t k)
    {
        int64_t midResultIdx = taskId % COMPUTE_PIPE_NUM;
        int64_t outMidIndex = transTaskId % TRANS_PIPE_NUM;
        int64_t outOffset = outMidIndex * BLOCK_M * xDim3;
        int64_t sOffset = midResultIdx * BLOCK_M * BLOCK_N;

        svMatmul.SetTensorA(attnScoreGt[sOffset]);
        svMatmul.SetTensorB(vGt[vOffset]);
        svMatmul.SetTail(m, -1, k);

        if (isAtomicAdd == 0) {
            // Override
            svMatmul.template IterateAll<false>(svResultGt[outOffset], 0, false, true);
        } else {
            // Automic Add
            svMatmul.template IterateAll<false>(svResultGt[outOffset], 1, false, true);
        }
    }

    __aicore__ inline void DoSvMatmulImpl(int64_t vOffset, uint32_t taskId, uint32_t transTaskId, int isAtomicAdd,
                                          uint32_t m, uint32_t n, uint32_t k, const GlobalTensor<qType>& midvGt)
    {
        int64_t midResultIdx = taskId % COMPUTE_PIPE_NUM;
        int64_t outMidIndex = transTaskId % TRANS_PIPE_NUM;
        int64_t outOffset = outMidIndex * BLOCK_M * xDim3;
        int64_t sOffset = midResultIdx * BLOCK_M * BLOCK_N;

        svMatmul.SetTensorA(attnScoreGt[sOffset]);
        svMatmul.SetTensorB(midvGt[vOffset]);
        svMatmul.SetTail(m, -1, k);

        if (isAtomicAdd == 0) {
            // Override
            svMatmul.template IterateAll<false>(svResultGt[outOffset], 0, false, true);
        } else {
            // Automic Add
            svMatmul.template IterateAll<false>(svResultGt[outOffset], 1, false, true);
        }
    }

    __aicore__ inline void DoTransSvImpl(int64_t transTaskId, int64_t outStartOffset, uint32_t m)
    {
        int64_t outMidIndex = transTaskId % TRANS_PIPE_NUM;
        int64_t inOffset = outMidIndex * BLOCK_M * xDim3;

        int64_t total = m * xDim3;
        int64_t remain = total;
        uint16_t copyLen = xDim3 * sizeof(qType) / DATA_ALIGN_BYTES;
        uint16_t distStride = (xDim2 * xDim3 - xDim3) * sizeof(qType) / DATA_ALIGN_BYTES;

        while (remain > 0) {
            int64_t thisLen = vectorScoreUbBlockElem;
            if (remain < thisLen) {
                thisLen = remain;
            }
            int64_t kThisOffset = inOffset + (total - remain);

            LocalTensor<qType> inLt = queIn.AllocTensor<qType>();
            DataCopy(inLt, svResultGt[kThisOffset], thisLen);

            queIn.EnQue(inLt);

            LocalTensor<qType> newInLt = queIn.DeQue<qType>();
            LocalTensor<qType> outLt = queOut.AllocTensor<qType>();

            DataCopy(outLt, newInLt, thisLen);

            queOut.EnQue(outLt);
            queIn.FreeTensor(newInLt);

            LocalTensor<qType> newOutLt = queOut.DeQue<qType>();

            DataCopyParams copyParms = {(uint16_t)(thisLen / xDim3), copyLen, 0, distStride};
            int64_t thisLineOffset = (total - remain) / xDim3;
            int64_t outOffset = outStartOffset + thisLineOffset * xDim2 * xDim3;
            DataCopy(attnOutputGt[outOffset], newOutLt, copyParms);

            queOut.FreeTensor(newOutLt);
            remain = remain - thisLen;
        }
    }

    // GM_ADDR
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR attnBias;
    GM_ADDR mask;
    GM_ADDR seqOffsetQ;
    GM_ADDR seqOffsetK;

    GM_ADDR numContext;
    GM_ADDR numTarget;

    GM_ADDR attnOutput;
    GM_ADDR workspace;
    GM_ADDR tiling;

    // Shape
    int64_t xDim0;
    int64_t xDim1;
    int64_t xDim2;
    int64_t xDim3;
    int64_t maxSeqLenQ;
    int64_t maxSeqLenK;

    // Tiling
    int64_t blockHeight;
    int64_t seqBlockNumQk;

    // Tiling-QK
    int64_t qkTotalBlock;

    // Ub
    int64_t vectorScoreUbBlockElem;

    // split
    int64_t blockSplitNum;

    // Attr
    float siluScale;
    CausalMaskT maskType;
    bool enableBias;
    int64_t targetGroupSize;

    // copyQKV
    uint64_t copyHeadNum;

    // Tpipe
    TPipe *pipe;
    TQue<TPosition::VECIN, USE_QUEUE_NUM> queIn;
    TQue<TPosition::VECCALC, USE_QUEUE_NUM> tmpBuffOut;
    TQue<TPosition::VECCALC, USE_QUEUE_NUM> tmpBuff;
    TQue<TPosition::VECOUT, USE_QUEUE_NUM> queOut;

    // Gt
    GlobalTensor<qType> qGt;
    GlobalTensor<qType> kGt;
    GlobalTensor<qType> vGt;
    GlobalTensor<qType> attnOutputGt;
    GlobalTensor<qType> attnScoreGt;
    GlobalTensor<qType> attnBiasGt;
    GlobalTensor<qType> attnMaskGt;
    GlobalTensor<qType> svResultGt;

    using QK_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using QK_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>;
    using QK_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using QK_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>;
    using QK_MM_CB_T = matmul::MatmulCallBackFunc<nullptr, CopyQKA1<qType>, CopyQKB1<qType>>;
    // 生成Tiling配置
    //    static constexpr auto staticQKTilingCfg = \
//        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigQK);

    __aicore__ inline static constexpr MatmulApiStaticTiling GetBMMLessCfg1()
    {
        auto mmTilingConfig = \
            GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigQK);

        mmTilingConfig.stepN = 2;
        return mmTilingConfig;
    }

    __aicore__ inline static constexpr MatmulApiStaticTiling GetBMMLessCfg2()
    {
        auto mmTilingConfig = \
            GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigSV);

        mmTilingConfig.stepKa = 2;
        mmTilingConfig.stepKb = 2;
        return mmTilingConfig;
    }

    using SV_MM_A_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using SV_MM_B_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using SV_MM_C_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>;
    using SV_MM_BIAS_T = matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>;
    using SV_MM_CB_T = matmul::MatmulCallBackFunc<nullptr, nullptr, CopySVB1<qType>>;
    // 实例化matmul,使能DB
    static constexpr MatmulApiStaticTiling staticSVTilingCfg = GetBMMLessCfg2();
    static constexpr MatmulApiStaticTiling staticQKTilingCfg = GetBMMLessCfg1();

    // 未使能DB
    //    static constexpr auto staticQKTilingCfg = \
//        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigQK);
    //    static constexpr auto staticSVTilingCfg = \
//        GetMatmulApiTiling<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T>(mmStaticConfigSV);


    __aicore__ inline void PrintTilingStatic(int name, const MatmulApiStaticTiling& mmTiling)
    {
        if (GetBlockIdx() == 0) {
            printf("%d singleCoreM:%d\n", name, mmTiling.singleCoreM);
            printf("%d singleCoreN:%d\n", name, mmTiling.singleCoreN);
            printf("%d singleCoreK:%d\n", name, mmTiling.singleCoreK);

            printf("%d baseM:%d\n", name, mmTiling.baseM);
            printf("%d baseN:%d\n", name, mmTiling.baseN);
            printf("%d baseK:%d\n", name, mmTiling.baseK);

            printf("%d depthA1:%d\n", name, mmTiling.depthA1);
            printf("%d depthB1:%d\n", name, mmTiling.depthB1);
            printf("%d stepM:%d\n", name, mmTiling.stepM);
            printf("%d stepN:%d\n", name, mmTiling.stepN);
            printf("%d stepKa:%d\n", name, mmTiling.stepKa);
            printf("%d stepKb:%d\n", name, mmTiling.stepKb);

            printf("%d iterateOrder:%d\n", name, mmTiling.iterateOrder);
            printf("%d dbL0A:%d\n", name, mmTiling.dbL0A);
            printf("%d dbL0B:%d\n", name, mmTiling.dbL0B);
            printf("%d dbL0C:%d\n", name, mmTiling.dbL0C);
        }
    }

    // 创建matmul对象1
    matmul::Matmul<QK_MM_A_T, QK_MM_B_T, QK_MM_C_T, QK_MM_BIAS_T, staticQKTilingCfg, QK_MM_CB_T> qkMatmul;
    matmul::Matmul<SV_MM_A_T, SV_MM_B_T, SV_MM_C_T, SV_MM_BIAS_T, staticSVTilingCfg, SV_MM_CB_T> svMatmul;
    /*matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
                matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>,
                matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
                matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>, CFG_MDL,
                matmul::MatmulCallBackFunc<nullptr, CopyQKA1<qType>, CopyQKB1<qType>>>
    qkMatmul;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>, CFG_MDL,
                   matmul::MatmulCallBackFunc<nullptr, nullptr, CopySVB1<qType>>>
    svMatmul;*/

    /*__aicore__ inline void PrintTilingStatic(int name, const MatmulApiStaticTiling& mmTiling)
    {
        if (GetBlockIdx() == 0) {
            printf("%d singleCoreM:%d\n", name, mmTiling.singleCoreM);
            printf("%d singleCoreN:%d\n", name, mmTiling.singleCoreN);
            printf("%d singleCoreK:%d\n", name, mmTiling.singleCoreK);

            printf("%d baseM:%d\n", name, mmTiling.baseM);
            printf("%d baseN:%d\n", name, mmTiling.baseN);
            printf("%d baseK:%d\n", name, mmTiling.baseK);

            printf("%d depthA1:%d\n", name, mmTiling.depthA1);
            printf("%d depthB1:%d\n", name, mmTiling.depthB1);
            printf("%d stepM:%d\n", name, mmTiling.stepM);
            printf("%d stepN:%d\n", name, mmTiling.stepN);
            printf("%d stepKa:%d\n", name, mmTiling.stepKa);
            printf("%d stepKb:%d\n", name, mmTiling.stepKb);

            printf("%d iterateOrder:%d\n", name, mmTiling.iterateOrder);
            printf("%d dbL0A:%d\n", name, mmTiling.dbL0A);
            printf("%d dbL0B:%d\n", name, mmTiling.dbL0B);
            printf("%d dbL0C:%d\n", name, mmTiling.dbL0C);
        }
    }*/
};
}  // namespace HstuDenseForward
#endif