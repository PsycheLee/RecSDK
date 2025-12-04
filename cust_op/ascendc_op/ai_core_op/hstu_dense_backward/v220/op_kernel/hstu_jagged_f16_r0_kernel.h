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

#ifndef HSTU_JAGGED_F16_R0_KERNEL_H
#define HSTU_JAGGED_F16_R0_KERNEL_H

#include "hstu_dense_backward_kernel_common.h"
#include "hstu_mask.h"
#include "hstu_split_core_policy.h"
#include "matmul_mgmt_j_f16_r0.h"

using HstuDenseBackward::BlockMaskParams;
using HstuDenseBackward::BlockMaskGenerator;


namespace HstuDenseBackward {

template <typename oType>
__aicore__ inline int64_t GetBatchSizeFromJaggedOffsetThis(GlobalTensor<oType>& seqOffsetData, int32_t seqOffsetLens)
{
    if (seqOffsetLens <= 0) {
        return 0;
    }

    // 二分法找出有效batch
    int64_t maxValue = seqOffsetData.GetValue(seqOffsetLens - 1);
    int64_t left = 0;
    int64_t right = seqOffsetLens - 1;
    int64_t firstMaxIdx = seqOffsetLens - 1;
    while (left <= right) {
        int64_t mid = left + (right - left) / 2;  // 二分法除以2找到剩余中间位置
        if (seqOffsetData.GetValue(mid) == maxValue) {
            firstMaxIdx = mid;
            right = mid - 1;
        } else if (seqOffsetData.GetValue(mid) < maxValue) {
            left = mid + 1;
        }
    }

    int64_t batchSize = static_cast<int64_t>(firstMaxIdx);
    return batchSize;
}

struct JaggedFp8R0TaskInfo {
    int64_t taskId;            // 基本块任务id，参与临时存储块的偏移计算
    int64_t batchId;           // 基本块batch id
    int64_t headId;            // 基本块head id
    int64_t rowId;             // 基本块在当前qk矩阵中的行id，基本单位为blockHeight
    int64_t colId;             // 基本块在当前qk矩阵中的列id，基本单位为blockHeight
    int64_t accumId;           // 基本块累加id，用来获取q/k/v梯度的累加位置
    int64_t blockLimit;        // 基本块在当前batch_head下的最大block偏移，超过后需要切换block
    int64_t curSeqLen;         // 当前计算块的序列长度
    int64_t qkLeftOffset;      // 基本块qk/gv乘法的左矩阵内存偏移
    int64_t qkRightOffset;     // 基本块qk/gv乘法的右矩阵内存偏移
    int64_t kGradLeftOffset;   // 基本块q/k梯度计算的左矩阵内存偏移，v的左矩阵在缓存中，单独计算
    int64_t vGradRightOffset;  // 基本块q/k/v梯度计算的右矩阵内存偏移
    int64_t qGradRightOffset;  // 不带bias场景下基本块q梯度计算的右矩阵内存偏移
    int64_t rowLine;           // 基本块需要计算的行数
    int64_t colLine;           // 基本块需要计算的列数
};

template <typename qType, typename oType, int64_t blockHeightQ, int64_t blockHeightK, int64_t headNum, int64_t headDim>
class HstuJaggedF16R0Kernel {
public:
    __aicore__ inline HstuJaggedF16R0Kernel() {}

    __aicore__ inline void Compute(Args& args)
    {
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm_mgmt_.qkOrGvMatmul_, (TCubeTiling*)nullptr,
                          mm_mgmt_.vGradMatmul_, (TCubeTiling*)nullptr, mm_mgmt_.qGradMatmul_, (TCubeTiling*)nullptr,
                          mm_mgmt_.kGradMatmul_, (TCubeTiling*)nullptr);

        backwardTilingData_ = args.tilingDataPtr;

        this->Init(args);
        this->PreInit(args);

        this->ComputeJaggedFirst();
        this->CopyQGradToOutput();
      
    }

    __aicore__ inline void Init(Args& args)
    {
        batchSize_ = backwardTilingData_->batchSize;
        maxSeqLen_ = backwardTilingData_->maxSeqLen;

        biasGradSeqLen_ = backwardTilingData_->biasGradSeqLen;
        siluScale_ = backwardTilingData_->siluScale;
        targetGroupSize_ = backwardTilingData_->targetGroupSize;
        alpha_ = backwardTilingData_->alpha;
        aivNum_ = GetBlockNum() * VCORE_NUM_IN_ONE_AIC;

        AddrArgs addrArgs = {args.grad, args.q, args.k, args.v, args.qGrad, args.kGrad, args.vGrad, args.workspace};
        BaseShapeArgs baseShape = {batchSize_, headNum, headDim, maxSeqLen_};
        mm_mgmt_.Init(&addrArgs, &baseShape);




        numContextGt_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.numContext), batchSize_);
        numTargetGt_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.numTarget), batchSize_);


        vecOnceDataNum_ = DATA_ALIGN_BYTES / sizeof(float) * blockHeightQ;
        pipe.InitBuffer(queueVecScoreQK_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(float));
        pipe.InitBuffer(queueVecScoreGV_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(float));
        pipe.InitBuffer(queueVecScoreMask_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(float));
        pipe.InitBuffer(queueVecScoreBias_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(float));

        pipe.InitBuffer(queueOutputScore_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(qType));
        pipe.InitBuffer(queueOutputBias_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(qType));
        pipe.InitBuffer(queueOutputTemp_, USE_BUFFER_NUM, vecOnceDataNum_ * sizeof(qType));
    }
    __aicore__ inline void PreInit(Args& args)
    {
        const int blockId = GetBlockIdx();
        seqOffsetsGt_.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(args.seqOffset), this->batchSize_ + 1);
        this->batchSize_ = GetBatchSizeFromJaggedOffsetThis(seqOffsetsGt_, this->batchSize_ + 1);


        int64_t bxn = this->batchSize_ * headNum;
        auto coreNum = backwardTilingData_->aivNum;

        auto taskAssigner = BlockTaskAssign(seqOffsetsGt_, coreNum, blockHeightQ, batchSize_, headNum);
        int colBlock[2] = {0};
        int rowBlock[2] = {0};

        taskAssigner.ComputeCausal(colBlock, blockId, true);
        taskAssigner.ComputeCausal(rowBlock, blockId, false);

        startColBlock_ = colBlock[0];
        endColBlock_ = colBlock[1];
        startRowBlock_ = rowBlock[0];
        endRowBlock_ = rowBlock[1];
    }

    __aicore__ inline void GenerateFirstTask(bool isCol = true)
    {
        int64_t batchId = 0;
        uint32_t curSeqLen = 0;
        uint32_t curBatchStartBlock = 0;
        int64_t startBlock = 0;
        if (isCol) {
            startBlock = startColBlock_;
        } else {
            startBlock = startRowBlock_;
        }

        while (batchId < MAX_BATCH_SIZE) {
            curSeqLen = seqOffsetsGt_.GetValue(batchId + 1) - seqOffsetsGt_.GetValue(batchId);
            auto curBatchBlock = headNum * ((curSeqLen + blockHeightQ - 1) / blockHeightQ);
            if (curBatchStartBlock + curBatchBlock > startBlock) {
                break;
            }
            curBatchStartBlock += curBatchBlock;
            batchId++;
        }

        int64_t curBlockIdInBatch = startBlock - curBatchStartBlock;
        auto curHeadBlock = (curSeqLen + blockHeightQ - 1) / blockHeightQ;

        int64_t headId = curBlockIdInBatch / curHeadBlock;

        if (isCol) {
            computeTaskInfo_[0].rowId = 0;
            computeTaskInfo_[0].colId = curBlockIdInBatch % curHeadBlock;
            computeTaskInfo_[0].colLine = curSeqLen - computeTaskInfo_[0].colId * blockHeightQ;
            if (computeTaskInfo_[0].colLine > blockHeightQ) {
                computeTaskInfo_[0].colLine = blockHeightQ;
            }
        } else {
            computeTaskInfo_[0].rowId = curBlockIdInBatch % curHeadBlock;
            computeTaskInfo_[0].colId = 0;
            computeTaskInfo_[0].rowLine = curSeqLen - computeTaskInfo_[0].rowId * blockHeightQ;
            if (computeTaskInfo_[0].rowLine > blockHeightQ) {
                computeTaskInfo_[0].rowLine = blockHeightQ;
            }
        }

        computeTaskInfo_[0].taskId = 0;
        computeTaskInfo_[0].batchId = batchId;
        computeTaskInfo_[0].headId = headId;
        computeTaskInfo_[0].accumId = 0;
        computeTaskInfo_[0].blockLimit = curHeadBlock;
        computeTaskInfo_[0].curSeqLen = curSeqLen;
    }

    __aicore__ inline void UpdateNextBlock(int64_t taskId, bool isCol = true)
    {
        int64_t lastTask = (taskId - 1) % COMPUTE_PIPE_NUM;
        int64_t curTask = taskId % COMPUTE_PIPE_NUM;

        if (isCol) {
            computeTaskInfo_[curTask].colId += 1;
            if (computeTaskInfo_[curTask].colId == computeTaskInfo_[lastTask].blockLimit) {
                computeTaskInfo_[curTask].colId = 0;
                computeTaskInfo_[curTask].headId += 1;
            }
            computeTaskInfo_[curTask].rowId = 0;
        } else {
            computeTaskInfo_[curTask].rowId += 1;
            if (computeTaskInfo_[curTask].rowId == computeTaskInfo_[lastTask].blockLimit) {
                computeTaskInfo_[curTask].rowId = 0;
                computeTaskInfo_[curTask].headId += 1;
            }
            computeTaskInfo_[curTask].colId = 0;
        }

        if (computeTaskInfo_[curTask].headId == headNum) {
            computeTaskInfo_[curTask].headId = 0;
            computeTaskInfo_[curTask].batchId += 1;

            uint32_t curSeqLen = seqOffsetsGt_.GetValue(computeTaskInfo_[curTask].batchId + 1) -
                                 seqOffsetsGt_.GetValue(computeTaskInfo_[curTask].batchId);
            auto curHeadBlock = (curSeqLen + blockHeightQ - 1) / blockHeightQ;

            computeTaskInfo_[curTask].blockLimit = curHeadBlock;
            computeTaskInfo_[curTask].curSeqLen = curSeqLen;
        }

        if (isCol) {
            computeTaskInfo_[curTask].colLine =
                computeTaskInfo_[curTask].curSeqLen - computeTaskInfo_[curTask].colId * blockHeightQ;
            if (computeTaskInfo_[curTask].colLine > blockHeightQ) {
                computeTaskInfo_[curTask].colLine = blockHeightQ;
            }
        } else {
            computeTaskInfo_[curTask].rowLine =
                computeTaskInfo_[curTask].curSeqLen - computeTaskInfo_[curTask].rowId * blockHeightQ;
            if (computeTaskInfo_[curTask].rowLine > blockHeightQ) {
                computeTaskInfo_[curTask].rowLine = blockHeightQ;
            }
        }

        computeTaskInfo_[curTask].accumId += 1;
    }

    __aicore__ inline void CalcBaseOffsetsJagged(int64_t taskId, bool isCol = true)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        computeTaskInfo_[curTaskId].qkLeftOffset =
            seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
            computeTaskInfo_[curTaskId].rowId * blockHeightQ * headNum * headDim +
            computeTaskInfo_[curTaskId].headId * headDim;

        computeTaskInfo_[curTaskId].qkRightOffset =
            seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
            computeTaskInfo_[curTaskId].colId * blockHeightQ * headNum * headDim +
            computeTaskInfo_[curTaskId].headId * headDim;

        computeTaskInfo_[curTaskId].kGradLeftOffset =
            (taskId % MID_USE_TIMES) * blockHeightQ * blockHeightQ;


        if (isCol) {
            computeTaskInfo_[curTaskId].vGradRightOffset =
                seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
                computeTaskInfo_[curTaskId].rowId * blockHeightQ * headNum * headDim +
                computeTaskInfo_[curTaskId].headId * headDim;


                computeTaskInfo_[curTaskId].qGradRightOffset =
                seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
                computeTaskInfo_[curTaskId].colId * blockHeightQ * headNum * headDim +
                computeTaskInfo_[curTaskId].headId * headDim;
            

            computeTaskInfo_[curTaskId].rowLine =
                computeTaskInfo_[curTaskId].curSeqLen - computeTaskInfo_[curTaskId].rowId * blockHeightQ;
            if (computeTaskInfo_[curTaskId].rowLine > blockHeightQ) {
                computeTaskInfo_[curTaskId].rowLine = blockHeightQ;
            }
        } else {
            computeTaskInfo_[curTaskId].vGradRightOffset =
                seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
                computeTaskInfo_[curTaskId].colId * blockHeightQ * headNum * headDim +
                computeTaskInfo_[curTaskId].headId * headDim;

            computeTaskInfo_[curTaskId].colLine =
                computeTaskInfo_[curTaskId].curSeqLen - computeTaskInfo_[curTaskId].colId * blockHeightQ;
            if (computeTaskInfo_[curTaskId].colLine > blockHeightQ) {
                computeTaskInfo_[curTaskId].colLine = blockHeightQ;
            }
        }
    }

    __aicore__ inline void DoJaggedQKMatmul(int64_t taskId)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midResultIdx = taskId % MID_USE_TIMES;
        MatmulArgs matmulArgs = {
            .scoreMidPipeId = midResultIdx,
            .accumPipeId = -1,
            .QOrGOffset = computeTaskInfo_[curTaskId].qkLeftOffset,
            .KOrVOffset = computeTaskInfo_[curTaskId].qkRightOffset,
            .ActureQLen = computeTaskInfo_[curTaskId].rowLine,
            .ActureKLen = computeTaskInfo_[curTaskId].colLine,
        };
        mm_mgmt_.DoQkMatmul(matmulArgs);
    }

    __aicore__ inline void DoJaggedGVMatmul(int64_t taskId)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midResultIdx = taskId % MID_USE_TIMES;
        int64_t outOffset = midResultIdx * blockHeightQ * blockHeightQ;

        MatmulArgs matmulArgs = {
            .scoreMidPipeId = midResultIdx,
            .accumPipeId = -1,
            .QOrGOffset = computeTaskInfo_[curTaskId].qkLeftOffset,
            .KOrVOffset = computeTaskInfo_[curTaskId].qkRightOffset,
            .ActureQLen = computeTaskInfo_[curTaskId].rowLine,
            .ActureKLen = computeTaskInfo_[curTaskId].colLine,
        };
        mm_mgmt_.DoGvMatmul(matmulArgs);
    }

    __aicore__ inline void DoJaggedQGradMatmul(int64_t taskId)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midAccumIdx = computeTaskInfo_[curTaskId].accumId % MID_USE_TIMES;
        int64_t scoreMidPipeId = computeTaskInfo_[curTaskId].taskId % MID_USE_TIMES;

        int64_t outOffset = seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
                    computeTaskInfo_[curTaskId].headId * computeTaskInfo_[curTaskId].curSeqLen * headDim +
                    computeTaskInfo_[curTaskId].rowId * blockHeightQ * headDim;

        bool isNew = computeTaskInfo_[curTaskId].colId == 0;

        MatmulArgs matmulArgs = {
            .scoreMidPipeId = scoreMidPipeId,
            .accumPipeId = midAccumIdx,
            .QOrGOffset = computeTaskInfo_[curTaskId].qkLeftOffset,
            .KOrVOffset = computeTaskInfo_[curTaskId].qkRightOffset,
            .ActureQLen = computeTaskInfo_[curTaskId].rowLine,
            .ActureKLen = computeTaskInfo_[curTaskId].colLine,
        };
        mm_mgmt_.DoQGradMatmul(matmulArgs, outOffset, false);
    }

    __aicore__ inline void DoJaggedKGradMatmul(int64_t taskId)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midAccumIdx = computeTaskInfo_[curTaskId].accumId % MID_USE_TIMES;
        int64_t scoreMidPipeId = computeTaskInfo_[curTaskId].taskId % MID_USE_TIMES;
        int64_t outOffset = midAccumIdx * blockHeightQ * headDim;

        bool isNew = false;
        // 注意：这里应该根据maskType判断，但当前实现只支持MASK_TRIL
        isNew = blockMaskParams_[curTaskId].IsFirstBlockNeedOverride();

        MatmulArgs matmulArgs = {
            .scoreMidPipeId = scoreMidPipeId,
            .accumPipeId = midAccumIdx,
            .QOrGOffset = computeTaskInfo_[curTaskId].qkLeftOffset,
            .KOrVOffset = computeTaskInfo_[curTaskId].qkRightOffset,
            .ActureQLen = computeTaskInfo_[curTaskId].colLine,
            .ActureKLen = computeTaskInfo_[curTaskId].rowLine,
        };
        mm_mgmt_.DoKGradMatmul(matmulArgs, isNew);
    }

    __aicore__ inline void DoJaggedVGradMatmul(int64_t taskId)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midResultIdx = taskId % MID_USE_TIMES;
        int64_t midAccumIdx = computeTaskInfo_[curTaskId].accumId % MID_USE_TIMES;
        int64_t scoreMidPipeId = computeTaskInfo_[curTaskId].taskId % MID_USE_TIMES;

        int64_t scoreTempOffset = midResultIdx * blockHeightQ * blockHeightQ;
        int64_t outOffset = midAccumIdx * blockHeightQ * headDim;

        bool isNew = false;
        // 注意：这里应该根据maskType判断，但当前实现只支持MASK_TRIL
        isNew = blockMaskParams_[curTaskId].IsFirstBlockNeedOverride();

        MatmulArgs matmulArgs = {
            .scoreMidPipeId = scoreMidPipeId,
            .accumPipeId = midAccumIdx,
            .QOrGOffset = computeTaskInfo_[curTaskId].qkLeftOffset,
            .KOrVOffset = computeTaskInfo_[curTaskId].qkRightOffset,
            .ActureQLen = computeTaskInfo_[curTaskId].colLine,
            .ActureKLen = computeTaskInfo_[curTaskId].rowLine,
        };
        mm_mgmt_.DoVGradMatmul(matmulArgs, isNew);
    }

    __aicore__ inline void VecScoreJagged(int64_t taskId)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t attnBiasOffset =
            computeTaskInfo_[curTaskId].batchId * headNum * biasGradSeqLen_ * biasGradSeqLen_ +
            computeTaskInfo_[curTaskId].headId * biasGradSeqLen_ * biasGradSeqLen_ +
            computeTaskInfo_[curTaskId].rowId * blockHeightQ * biasGradSeqLen_ +
            computeTaskInfo_[curTaskId].colId * blockHeightQ;
        int64_t attnBiasDiagonalOffset =
            computeTaskInfo_[curTaskId].batchId * headNum * biasGradSeqLen_ * biasGradSeqLen_ +
            computeTaskInfo_[curTaskId].headId * biasGradSeqLen_ * biasGradSeqLen_ +
            computeTaskInfo_[curTaskId].colId * blockHeightQ * biasGradSeqLen_ +
            computeTaskInfo_[curTaskId].rowId * blockHeightQ;

        int64_t maskOffset = 0;

        bool useMask = false;
        useMask = blockMaskParams_[curTaskId].NeedMask();


        this->VecScoreImpl(taskId, attnBiasOffset, attnBiasDiagonalOffset, maskOffset,
                           computeTaskInfo_[curTaskId].rowLine, computeTaskInfo_[curTaskId].colLine, useMask);    
    }

    __aicore__ inline void CopyInPadding(LocalTensor<qType> dstTensor, GlobalTensor<qType> srcTensor, int64_t rowNum,
                                         int64_t colNum, int64_t seqLen)
    {
        uint16_t blockCount = rowNum;
        uint32_t blockLen = colNum * sizeof(qType);
        uint32_t srcStride = (seqLen - colNum) * sizeof(qType);
        uint32_t dstStride = (blockHeightQ - colNum) / (DATA_ALIGN_BYTES / sizeof(qType));
        uint8_t rightPadding = (blockHeightQ - colNum) % (DATA_ALIGN_BYTES / sizeof(qType));

        DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstStride, 0};
        DataCopyPadExtParams<qType> padParams{true, 0, rightPadding, 0};
        DataCopyPad(dstTensor, srcTensor, copyParams, padParams);
    }

    __aicore__ inline void CopyOutPadding(GlobalTensor<qType> dstTensor, LocalTensor<qType> srcTensor, int64_t rowNum,
                                          int64_t colNum, int64_t seqLen)
    {
        uint16_t blockCount = rowNum;
        uint32_t blockLen = colNum * sizeof(qType);
        uint32_t srcStride = (blockHeightQ - colNum) / (DATA_ALIGN_BYTES / sizeof(qType));
        uint32_t dstStride = (seqLen - colNum) * sizeof(qType);

        DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstStride, 0};
        DataCopyPad(dstTensor, srcTensor, copyParams);
    }

    __aicore__ inline void VecScoreImpl(int64_t taskId, int64_t attnBiasOffset, int64_t attnBiasDiagonalOffset,
                                        int64_t maskOffset, int64_t totalRowNum, int64_t totalColNum, bool useMask)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midResultIdx = taskId % MID_USE_TIMES;

        int64_t total = blockHeightQ * blockHeightQ;
        int64_t remain = total;
        int64_t thisLen = vecOnceDataNum_;
        BlockMaskGenerator generator(&blockMaskParams_[curTaskId]);
        while (remain > 0) {
            if (remain < thisLen) {
                thisLen = remain;
            }

            int64_t baseOffset = total - remain;

            int64_t startRowNum = baseOffset / blockHeightQ;
            int64_t thisRowNum = thisLen / blockHeightQ;
            int64_t validRowNum = totalRowNum - startRowNum;
            validRowNum = validRowNum > thisRowNum ? thisRowNum : validRowNum;
            validRowNum = validRowNum < 0 ? 0 : validRowNum;

            int64_t qkOffset = midResultIdx * blockHeightQ * blockHeightQ + baseOffset;
            int64_t curAttnBiasOffset = attnBiasOffset + startRowNum * biasGradSeqLen_;
            int64_t curBiasGradOutOffset = midResultIdx * blockHeightQ * blockHeightQ + startRowNum * blockHeightQ;
            int64_t curMaskOffset = 0;
            curMaskOffset = maskOffset + baseOffset;


            if (validRowNum > 0) {
                ValidVecScore(thisLen, validRowNum, totalColNum, qkOffset, curMaskOffset, curAttnBiasOffset,
                              curBiasGradOutOffset, useMask, generator, startRowNum);
            }

            remain = remain - thisLen;
        }
    }
  __aicore__ inline void CastQType2Float(LocalTensor<float> dstTensor, LocalTensor<qType> srcTensor,
                                           LocalTensor<qType> midTensor, int64_t len)
    {
        DataCopy<qType>(midTensor, srcTensor, len);
        Cast(dstTensor, midTensor, RoundMode::CAST_NONE, len);
    }

    __aicore__ inline void CastInputData(LocalTensor<float>& inputQK, LocalTensor<float>& inputGV,
                                         LocalTensor<float>& inputMask, LocalTensor<float>& inputBias, int64_t thisLen,
                                         bool useMask)
    {
        LocalTensor<qType> outputMidTemp = queueOutputTemp_.AllocTensor<qType>();
        if (!std::is_same<qType, float>::value) {
            CastQType2Float(inputQK, inputQK.template ReinterpretCast<qType>(), outputMidTemp, thisLen);
            CastQType2Float(inputGV, inputGV.template ReinterpretCast<qType>(), outputMidTemp, thisLen);
        }
        queueOutputTemp_.FreeTensor(outputMidTemp);
    }

    __aicore__ inline void CalcuScoreWithFloat32(int64_t thisLen, bool useMask)
    {
        auto inputQK = queueVecScoreQK_.DeQue<float>();
        auto inputGV = queueVecScoreGV_.DeQue<float>();
        LocalTensor<float> inputMask =
            useMask ? queueVecScoreMask_.DeQue<float>() : queueVecScoreMask_.AllocTensor<float>();
        LocalTensor<float> inputBias = queueVecScoreBias_.AllocTensor<float>();

        CastInputData(inputQK, inputGV, inputMask, inputBias, thisLen, useMask);

        Muls<float>(inputQK, inputQK, alpha_, thisLen);
        Silu<float>(inputBias, inputQK, thisLen);
        Muls<float>(inputBias, inputBias, siluScale_, thisLen);
        if (useMask) {
            Mul<float>(inputBias, inputBias, inputMask, thisLen);
        }

        // score_grad = gv * siluScale * mask
        Muls<float>(inputGV, inputGV, siluScale_, thisLen);
        if (useMask) {
            Mul<float>(inputGV, inputGV, inputMask, thisLen);
        }

        // bias_grad = (F.sigmoid(qkb) * (1 + qkb * (1 - F.sigmoid(qkb)))) * score_grad
        //  F.sigmoid(qkb)
        LocalTensor<uint8_t> sigmoidBuffer = queueOutputTemp_.AllocTensor<uint8_t>();
        Sigmoid<float>(inputMask, inputQK, sigmoidBuffer, thisLen);
        //  qkb * F.sigmoid(qkb)
        LocalTensor<float> tmpBuffer = sigmoidBuffer.template ReinterpretCast<float>();
        Mul<float>(tmpBuffer, inputQK, inputMask, thisLen);
        //  qkb * (1 - F.sigmoid(qkb)) = qkb - qkb * F.sigmoid(qkb)
        Sub<float>(tmpBuffer, inputQK, tmpBuffer, thisLen);
        //  1 + qkb * (1 - F.sigmoid(qkb))
        Adds<float>(tmpBuffer, tmpBuffer, 1, thisLen);
        //  F.sigmoid(qkb) * (1 + qkb * (1 - F.sigmoid(qkb)))
        Mul<float>(inputQK, inputMask, tmpBuffer, thisLen);

        queueVecScoreMask_.FreeTensor(inputMask);
        queueOutputTemp_.FreeTensor(sigmoidBuffer);

        //  (F.sigmoid(qkb) * (1 + qkb * (1 - F.sigmoid(qkb)))) * score_grad
        Mul<float>(inputQK, inputQK, inputGV, thisLen);
        Muls<float>(inputQK, inputQK, alpha_, thisLen);

        queueVecScoreGV_.FreeTensor(inputGV);

        LocalTensor<qType> outputScore = queueOutputScore_.AllocTensor<qType>();
        LocalTensor<qType> outputBias = queueOutputBias_.AllocTensor<qType>();
        Cast(outputScore, inputBias, RoundMode::CAST_RINT, thisLen);
        Cast(outputBias, inputQK, RoundMode::CAST_RINT, thisLen);
  
        queueVecScoreQK_.FreeTensor(inputQK);
        queueVecScoreBias_.FreeTensor(inputBias);

        queueOutputScore_.EnQue(outputScore);
        queueOutputBias_.EnQue(outputBias);
    }
    __aicore__ inline void ValidVecScore(int64_t thisLen, int64_t validRowNum, int64_t totalColNum, int64_t qkOffset,
                                         int64_t curMaskOffset, int64_t curAttnBiasOffset, int64_t curBiasGradOutOffset,
                                         bool useMask, BlockMaskGenerator& generator, int64_t rowInBlock)
    {
        int64_t gvOffset = qkOffset;
        int64_t scoreTempOffset = qkOffset;
        LocalTensor<float> inputQK = queueVecScoreQK_.AllocTensor<float>();
        DataCopy<qType>(inputQK.template ReinterpretCast<qType>(), mm_mgmt_.qkTemp_[qkOffset], thisLen);
        queueVecScoreQK_.EnQue(inputQK);

        LocalTensor<float> inputGV = queueVecScoreGV_.AllocTensor<float>();
        DataCopy<qType>(inputGV.template ReinterpretCast<qType>(), mm_mgmt_.gvTemp_[gvOffset], thisLen);
        queueVecScoreGV_.EnQue(inputGV);
        if (useMask) {
            LocalTensor<float> inputMask = queueVecScoreMask_.AllocTensor<float>();
            generator.GenMask(inputMask, rowInBlock, thisLen / blockHeightQ, blockHeightQ);
            queueVecScoreMask_.EnQue(inputMask);
        }


        CalcuScoreWithFloat32(thisLen, useMask);

        LocalTensor<qType> outputScore = queueOutputScore_.DeQue<qType>();
        LocalTensor<qType> outputBias = queueOutputBias_.DeQue<qType>();
        DataCopy<qType>(mm_mgmt_.scoreTemp_[scoreTempOffset], outputScore, thisLen);

        CopyOutPadding(mm_mgmt_.scoreGradTemp_[curBiasGradOutOffset], outputBias, validRowNum, totalColNum, blockHeightQ);

        queueOutputScore_.FreeTensor(outputScore);
        queueOutputBias_.FreeTensor(outputBias);
    }

    __aicore__ inline void DoTransJagged(int64_t taskId, GlobalTensor<float> from, GlobalTensor<qType> to,
                                         bool isCol = true)
    {
        int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
        int64_t midResultIdx = computeTaskInfo_[curTaskId].accumId % MID_USE_TIMES;
        int64_t fromOffset = midResultIdx * blockHeightQ * headDim;
        int64_t toOffset = 0;
        int64_t total = 0;
        if (isCol) {
            toOffset = seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
                       computeTaskInfo_[curTaskId].colId * blockHeightQ * headNum * headDim +
                       computeTaskInfo_[curTaskId].headId * headDim;
            total = computeTaskInfo_[curTaskId].colLine * headDim;
        } else {
            toOffset = seqOffsetsGt_.GetValue(computeTaskInfo_[curTaskId].batchId) * headNum * headDim +
                       computeTaskInfo_[curTaskId].rowId * blockHeightQ * headNum * headDim +
                       computeTaskInfo_[curTaskId].headId * headDim;
            total = computeTaskInfo_[curTaskId].rowLine * headDim;
        }

        this->DoTransImpl(from, to, fromOffset, toOffset, total);
    }

    __aicore__ inline void DoTransImpl(GlobalTensor<float> from, GlobalTensor<qType> to, int64_t fromOffset,
                                       int64_t toOffset, int64_t total = 0)
    {
        int64_t remain = total;
        int64_t copyLenEachLoopAlignHeadDim = vecOnceDataNum_ / headDim * headDim;
        int64_t thisLen = copyLenEachLoopAlignHeadDim;
        while (remain > 0) {
            if (thisLen > remain) {
                thisLen = remain;
            }

            int64_t curFromOffset = total - remain;
            int64_t curToOffset = curFromOffset * headNum;

            LocalTensor<float> input = queueVecScoreQK_.AllocTensor<float>();
            DataCopy(input, from[fromOffset + curFromOffset], thisLen);
            queueVecScoreQK_.EnQue(input);

            LocalTensor<float> newInput = queueVecScoreQK_.DeQue<float>();
            LocalTensor<qType> output = queueOutputTemp_.AllocTensor<qType>();
            if (std::is_same<qType, float>::value) {
                DataCopy(output.template ReinterpretCast<float>(), newInput, thisLen);
            } else {
                Cast(output, newInput, RoundMode::CAST_RINT, thisLen);
            }
            queueOutputTemp_.EnQue(output);
            queueVecScoreQK_.FreeTensor(newInput);

            LocalTensor<qType> newOutput = queueOutputTemp_.DeQue<qType>();
            uint16_t blockCount = thisLen / headDim;
            uint16_t blockLen = headDim * sizeof(qType) / DATA_ALIGN_BYTES;
            uint16_t dstStride = (headNum * headDim - headDim) * sizeof(qType) / DATA_ALIGN_BYTES;
            DataCopyParams copyParams{blockCount, blockLen, 0, dstStride};
            DataCopy(to[toOffset + curToOffset], newOutput, copyParams);
            queueOutputTemp_.FreeTensor(newOutput);

            remain = remain - thisLen;
        }
    }
   
    __aicore__ inline void FirstJaggedStagePipeline(int64_t taskId)
    {
        DoJaggedQKMatmul(taskId);
        DoJaggedGVMatmul(taskId);
        if (taskId > 1) {
            DoJaggedVGradMatmul(taskId - TWO);
            DoJaggedKGradMatmul(taskId - TWO);
            DoJaggedQGradMatmul(taskId - TWO);
            
        }
        if (taskId > 0) {
            VecScoreJagged(taskId - 1);
        }
        mm_mgmt_.QkOrGvMatmulWait();
        mm_mgmt_.QkOrGvMatmulWait();
        if (taskId > 1) {
            mm_mgmt_.vGradMatmulWait();
            mm_mgmt_.kGradMatmulWait();
            mm_mgmt_.qGradMatmulWait();
            if (computeTaskInfo_[(taskId - TWO) % COMPUTE_PIPE_NUM].accumId !=
                computeTaskInfo_[(taskId - 1) % COMPUTE_PIPE_NUM].accumId) {
                DoTransJagged(taskId - TWO, mm_mgmt_.vGradAccumTemp_, mm_mgmt_.vGrad_);
                DoTransJagged(taskId - TWO, mm_mgmt_.kGradAccumTemp_, mm_mgmt_.kGrad_);
            }
        }
    }

    __aicore__ inline void FirstJaggedStageEnding(int64_t taskId)
    {
        if (taskId > 1) {
            DoJaggedVGradMatmul(taskId - TWO);
            DoJaggedKGradMatmul(taskId - TWO);
            DoJaggedQGradMatmul(taskId - TWO);
            VecScoreJagged(taskId - 1);
            mm_mgmt_.vGradMatmulWait();
            mm_mgmt_.kGradMatmulWait();
            mm_mgmt_.qGradMatmulWait();
            if (computeTaskInfo_[(taskId - TWO) % COMPUTE_PIPE_NUM].accumId !=
                computeTaskInfo_[(taskId - 1) % COMPUTE_PIPE_NUM].accumId) {
                DoTransJagged(taskId - TWO, mm_mgmt_.vGradAccumTemp_, mm_mgmt_.vGrad_);
                DoTransJagged(taskId - TWO, mm_mgmt_.kGradAccumTemp_, mm_mgmt_.kGrad_);
            }

            DoJaggedVGradMatmul(taskId - 1);
            DoJaggedKGradMatmul(taskId - 1);
            DoJaggedQGradMatmul(taskId - 1);

            mm_mgmt_.vGradMatmulWait();
            mm_mgmt_.kGradMatmulWait();
            mm_mgmt_.qGradMatmulWait();
            DoTransJagged(taskId - 1, mm_mgmt_.vGradAccumTemp_, mm_mgmt_.vGrad_);
            DoTransJagged(taskId - 1, mm_mgmt_.kGradAccumTemp_, mm_mgmt_.kGrad_);
        }

        if (taskId == 1) {
            VecScoreJagged(taskId - 1);
            DoJaggedVGradMatmul(taskId - 1);
            DoJaggedKGradMatmul(taskId - 1);
            DoJaggedQGradMatmul(taskId - 1);
            mm_mgmt_.vGradMatmulWait();
            mm_mgmt_.kGradMatmulWait();
            mm_mgmt_.qGradMatmulWait();
            DoTransJagged(taskId - 1, mm_mgmt_.vGradAccumTemp_, mm_mgmt_.vGrad_);
            DoTransJagged(taskId - 1, mm_mgmt_.kGradAccumTemp_, mm_mgmt_.kGrad_);
        }
    }
    __aicore__ inline int64_t GetNumContext(int64_t batchId)
    {
        return numContextGt_.GetValue(batchId);
    }

    __aicore__ inline int64_t GetNumTarget(int64_t batchId)
    {
        return numTargetGt_.GetValue(batchId);
    }

    __aicore__ inline void ComputeJaggedFirst()
    {
        int64_t taskId = 0;

        if (startColBlock_ >= endColBlock_) {
            return;
        }

        GenerateFirstTask();
        for (auto gColId = startColBlock_; gColId < endColBlock_; gColId += 1) {
            int64_t colId = computeTaskInfo_[taskId % COMPUTE_PIPE_NUM].colId;
            int64_t rowLimit = computeTaskInfo_[taskId % COMPUTE_PIPE_NUM].blockLimit;

            for (int64_t rowId = 0; rowId < rowLimit; rowId++) {
                auto& args = this->computeTaskInfo_[taskId % COMPUTE_PIPE_NUM];

                this->blockMaskParams_[taskId % COMPUTE_PIPE_NUM] = {static_cast<uint32_t>(rowId),
                                                                    static_cast<uint32_t>(colId),
                                                                    static_cast<uint32_t>(args.curSeqLen),
                                                                    blockHeightQ,
                                                                    this->GetNumContext(args.batchId),
                                                                    this->GetNumTarget(args.batchId),
                                                                    this->targetGroupSize_,
                                                                    1};

                BlockMaskParams& maskinfo = this->blockMaskParams_[taskId % COMPUTE_PIPE_NUM];
                if (maskinfo.NoComputation()) {
                    continue;
                }

                int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
                int64_t nextTaskId = (taskId + 1) % COMPUTE_PIPE_NUM;
                computeTaskInfo_[curTaskId].rowId = rowId;
                CalcBaseOffsetsJagged(taskId);

                FirstJaggedStagePipeline(taskId);

                taskId += 1;
                computeTaskInfo_[nextTaskId] = computeTaskInfo_[curTaskId];
                computeTaskInfo_[nextTaskId].taskId = taskId;
            }

            UpdateNextBlock(taskId);
        }

        FirstJaggedStageEnding(taskId);
    }

    __aicore__ inline void DoCopyQGrad(GlobalTensor<oType>& seqOffsets)
    {
        int64_t batchIdx = GetBlockIdx();
        int64_t taskNum = batchSize_ * headNum;
        int64_t coreTask = taskNum / aivNum_;
        int64_t coreSplitId = taskNum % aivNum_;

        int64_t taskNumOfThisCore = 0;
        int64_t offsetOfThisCore = 0;
        if (batchIdx >= coreSplitId) {
            taskNumOfThisCore = coreTask;
            offsetOfThisCore = coreSplitId * (coreTask + 1) + (batchIdx - coreSplitId) * coreTask;
        } else {
            taskNumOfThisCore = coreTask + 1;
            offsetOfThisCore = batchIdx * (coreTask + 1);
        }

        for (int64_t taskId = 0; taskId < taskNumOfThisCore; taskId++) {
            int64_t thisBatchIdx = (offsetOfThisCore + taskId) / headNum;
            int64_t headIdx = (offsetOfThisCore + taskId) % headNum;

            int64_t curSeqLen =
                static_cast<int64_t>(seqOffsets.GetValue(thisBatchIdx + 1) - seqOffsets.GetValue(thisBatchIdx));
            DoCopyBlockQGrad(thisBatchIdx, headIdx, curSeqLen, seqOffsets);
        }
    }
 

    __aicore__ inline void DoCopyBlockQGrad(int64_t thisBatchIdx, int64_t headIdx, int64_t curSeqLen,
                                            GlobalTensor<oType>& seqOffsets)
    {
        int64_t totalLen = curSeqLen * headDim;
        int64_t remain = totalLen;
        int64_t copyLenEachLoopAlignHeadDim = vecOnceDataNum_ / headDim * headDim;
        int64_t thisLen = copyLenEachLoopAlignHeadDim;
        while (remain > 0) {
            if (thisLen > remain) {
                thisLen = remain;
            }

            int64_t curOffset =
                (headNum * seqOffsets.GetValue(thisBatchIdx) * headDim) + (headIdx * totalLen) + (totalLen - remain);
            LocalTensor<float> input = queueVecScoreQK_.AllocTensor<float>();
            DataCopy<float>(input, mm_mgmt_.qGradAccumTemp_[curOffset], thisLen);
            queueVecScoreQK_.EnQue(input);

            LocalTensor<float> newInput = queueVecScoreQK_.DeQue<float>();
            LocalTensor<qType> output = queueOutputTemp_.AllocTensor<qType>();
            if (std::is_same<qType, float>::value) {
                DataCopy(output.template ReinterpretCast<float>(), newInput, thisLen);
            } else {
                Cast(output, newInput, RoundMode::CAST_RINT, thisLen);
            }
            queueOutputTemp_.EnQue(output);
            queueVecScoreQK_.FreeTensor(newInput);

            LocalTensor<qType> newOutput = queueOutputTemp_.DeQue<qType>();

            uint16_t blockCount = thisLen / headDim;
            uint16_t blockLen = headDim * sizeof(qType) / DATA_ALIGN_BYTES;
            uint16_t dstStride = (headNum - 1) * headDim * sizeof(qType) / DATA_ALIGN_BYTES;
            DataCopyParams copyParams{blockCount, blockLen, 0, dstStride};

            int64_t curOutOffset = seqOffsetsGt_.GetValue(thisBatchIdx) * headNum * headDim + headIdx * headDim +
                                   (totalLen - remain) * headNum;
            DataCopy<qType>(mm_mgmt_.qGrad_[curOutOffset], newOutput, copyParams);
            queueOutputTemp_.FreeTensor(newOutput);

            remain = remain - thisLen;
        }
    }
   

    __aicore__ inline void CopyQGradToOutput()
    {
        SyncAll();
        this->DoCopyQGrad(seqOffsetsGt_);
    }

    // Shape
    int64_t batchSize_ = 0;            // 初始化在Init中: batchSize_ = backwardTilingData_->batchSize;
    int64_t maxSeqLen_ = 0;            // 初始化在Init中: maxSeqLen_ = backwardTilingData_->maxSeqLen;
    int64_t biasGradSeqLen_ = 0;       // 初始化在Init中: biasGradSeqLen_ = backwardTilingData_->biasGradSeqLen;

    // Attr
    float siluScale_ = 1.0f;           // 初始化在Init中: siluScale_ = backwardTilingData_->siluScale;
    uint32_t aivNum_ = 1;              // 没有在Init看到明确赋值（通常由调度脚本/tiling时传入）

    // task
    BlockInfo taskInfo_[COMPUTE_PIPE_NUM]; // 没有看到构造初始化（结构体数组默认构造）

    // MaskType
    int64_t targetGroupSize_ = 0;      // 初始化在Init中: targetGroupSize_ = backwardTilingData_->targetGroupSize;
    float alpha_ = 1.0f;               // 初始化在Init中: alpha_ = backwardTilingData_->alpha;
    BlockMaskParams blockMaskParams_[COMPUTE_PIPE_NUM] = {}; // 局部赋值, 结构体数组，默认初始化

    // Tpipe
    TPipe pipe;                        // pipe.InitBuffer等初始化

    // vec score
    int64_t vecOnceDataNum_ = 0;       // Init中初始化: vecOnceDataNum_ = ...
    TQue<TPosition::VECIN, 1> queueVecScoreQK_;   // Init中 pipe.InitBuffer
    TQue<TPosition::VECIN, 1> queueVecScoreGV_;   // Init中 pipe.InitBuffer
    TQue<TPosition::VECIN, 1> queueVecScoreMask_; // Init中 pipe.InitBuffer
    TQue<TPosition::VECIN, 1> queueVecScoreBias_; // Init中 pipe.InitBuffer

    TQue<TPosition::VECOUT, 1> queueOutputScore_; // Init中 pipe.InitBuffer
    TQue<TPosition::VECOUT, 1> queueOutputBias_;  // Init中 pipe.InitBuffer
    TQue<TPosition::VECOUT, 1> queueOutputTemp_;  // Init中 pipe.InitBuffer

    // Gt
    GlobalTensor<int64_t> numContextGt_;    // PreInit中SetGlobalBuffer赋指针和长度
    GlobalTensor<int64_t> numTargetGt_;     // PreInit中SetGlobalBuffer赋指针和长度

    // Matmul
    MmMgmtFp16R0Jagged<qType, blockHeightQ, blockHeightK, headNum, headDim> mm_mgmt_; // Init中Init方法传入指针和shape

protected:
    uint32_t startColBlock_ = 0;   // PreInit中startColBlock_ = colBlock[0];
    uint32_t endColBlock_ = 0;     // PreInit中endColBlock_ = colBlock[1];
    uint32_t startRowBlock_ = 0;   // PreInit中startRowBlock_ = rowBlock[0];
    uint32_t endRowBlock_ = 0;     // PreInit中endRowBlock_ = rowBlock[1];
    JaggedFp8R0TaskInfo computeTaskInfo_[COMPUTE_PIPE_NUM] = {}; // 局部循环/函数内赋值, 默认初始化
    const HstuDenseBackwardTilingData* __restrict backwardTilingData_ {nullptr}; // Compute()赋值: backwardTilingData_ = args.tilingDataPtr
    GlobalTensor<oType> seqOffsetsGt_; // PreInit中SetGlobalBuffer
};
}  // namespace HstuDenseBackward
#endif