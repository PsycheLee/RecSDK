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
#ifndef HSTU_DENSE_FORWARD_JAGGED_KERNEL_FUN_H
#define HSTU_DENSE_FORWARD_JAGGED_KERNEL_FUN_H

#include "hstu_dense_forward_kernel_patten_bsnd.h"
#include "hstu_split_core_policy.h"
#include "hstu_dense_causal_mask.h"

using namespace AscendC;

namespace HstuDenseForward {

template <typename oType>
__aicore__ inline int64_t GetBatchSizeFromJaggedOffset(GlobalTensor<oType>& seqOffsetData, int32_t seqOffsetLens)
{
    if (seqOffsetLens <= 0) {
        return 0;
    }

    // 二分法找出有效batch
    int64_t maxValue = seqOffsetData.GetValue(seqOffsetLens - 1);
    int32_t left = 0;
    int32_t right = seqOffsetLens - 1;
    int32_t firstMaxIdx = seqOffsetLens - 1;
    while (left <= right) {
        int32_t mid = left + (right - left) / 2;  // 二分法除以2找到剩余中间位置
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

struct JaggedTaskArgs {
    uint32_t batchId = 0;         // 该基本块所属的batch//
    uint32_t headId = 0;          // 该基本块所属的head//
    uint32_t qSeqId = 0;          // 该基本块所属Query 输入的第几个seq block 一个block是256条seq//
    uint32_t kSeqId = 0;          // 该基本块所属Key 输入的第几个seq block 一个block是256条seq//
    uint32_t actualSeqLen = 0;    // Q序列的基本块实际的序列长度
    uint32_t actualSeqLenK = 0;    // K序列的基本块实际的序列长度
    uint32_t actualHistLen = 0;    // KV序列的历史序列长度
    uint32_t actualNewHistLen = 0; // Q序列的历史序列长度
    uint32_t qSeqNum = 0;         // 该Batch下Qblock数
    uint32_t kSeqNum = 0;         // 该基本块在K轴需要乘多少次
    uint32_t transTaskId = 0;     // 该基本块转置任务的id//
    uint32_t computeASeqLen = 0;  // 该基本块matmul计算左矩阵的序列长度//
    uint32_t computeBSeqLen = 0;  // 该基本块matmul计算右矩阵的序列长度//
    float scale = 0.0f;           // 该基本块的siluScale//
    int64_t numContext = 0;       // 该基本块所属序列的numContext
    int64_t numTarget = 0;        // 该基本块所属序列的numTarget
    int64_t seqGlobalOffset = 0;  // 该基本块的全局序列偏移
    int64_t batchOffset = 0;      // 该基本块的batch偏移
    int64_t batchOffsetK = 0;      // K序列的基本块的batch偏移
    int64_t headSeqLimit = 0;     // 该基本块的head offset最大长度, 超过则需要考虑切换head_id
    int64_t kvOffset = 0;         // 该基本块的key value计算偏移//
    int64_t ioOffset = 0;         // 该基本块的query attnOutput计算偏移//
    int32_t deltaQK = 0;         // QK序列长度差
    int64_t pageNum = 0;          // 该基本块存在kvcache中的page个数
};


struct JaggedTranskArgs {
    uint32_t computeASeqLen = 0;  // 该基本块matmul计算左矩阵的序列长度//
    int64_t ioOffset = 0;         // 该基本块的query attnOutput计算偏移//

    __aicore__ JaggedTranskArgs& operator=(const JaggedTaskArgs& other) {
        computeASeqLen = other.computeASeqLen;
        ioOffset = other.ioOffset;
        return *this;
    }
};

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
class HstuDenseForwardJaggedKernel : public HstuDenseForwardKernelPattenBsnd<qType, enableBias, isQkUseUb, maskType> {
public:
    __aicore__ inline HstuDenseForwardJaggedKernel() {}

    __aicore__ inline void Compute(const HstuDenseForwardTilingData* __restrict tilingDataPtr);

    __aicore__ inline void ComputeAllBlock();

    __aicore__ inline int PreInit(const HstuDenseForwardTilingData* __restrict tilingDataPtr);

    __aicore__ inline void GetTaskInfo(uint32_t sBlkId);

    template <bool is_first>
    __aicore__ inline void UpdateTaskInfo(uint32_t taskId);

    template <bool is_first>
    __aicore__ inline void FillTaskInfo(uint32_t taskId, uint32_t &blkId,uint32_t &kSeqId);

    __aicore__ inline void FillTaskDetail(uint32_t taskId);

    template <bool is_first>    
    __aicore__ inline void ComputeQkMatmul(uint32_t taskId);

    template <bool is_first>
    __aicore__ inline void ComputeVecScore(uint32_t taskId);

    template <bool is_first>
    __aicore__ inline void ComputeSvMatmul(uint32_t taskId);

    __aicore__ inline void TransResult(uint32_t taskId);

    template <bool is_first>
    __aicore__ inline uint32_t GetTaskId(uint32_t taskId);

    template <bool is_first>
    __aicore__ inline uint32_t PreTaskId(uint32_t taskId);

    __aicore__ inline void ProcessMultiBlk(uint32_t taskCnt,uint32_t &blkId,uint32_t &kSeqId);

    __aicore__ inline void ProcessSingleBlk(uint32_t startTask, uint32_t taskCnt,uint32_t &blkId,uint32_t &kSeqId);

    uint32_t seqOffsets[MAX_BATCH_SIZE + 1];
    uint32_t sBlkId{0};
    uint32_t eBlkId{0};
    uint32_t taskNum{0};
    uint32_t maxSeqLen{0};
    uint32_t startBatch{0};

    uint32_t batchSize{0};
    uint32_t seqLen{0};
    uint32_t headNum{0};
    uint32_t headDim{0};

    uint32_t batchId{0};
    uint32_t headId{0};
    uint32_t seqGlobalOffset{0};
    uint32_t kseqlen{0};
    uint32_t transTaskId{0};
    uint32_t qSeqId{0};

    uint32_t nextBatchSeqOffset{0};
    uint32_t currentBatchSeqOffset{0};

    uint32_t nextBatchSeqOffsetK{0};
    uint32_t currentBatchSeqOffsetK{0};

    int64_t numContextKernel{0};
    int64_t numTargetKernel{0}; 

    BlockMaskParams maskTaskInfo[COMPUTE_PIPE_NUM * BASIC_BLOCK_PATCH];
    JaggedTaskArgs computeTaskInfo[COMPUTE_PIPE_NUM * BASIC_BLOCK_PATCH];
    JaggedTranskArgs transTaskInfo[TRANS_PIPE_NUM];
    GlobalTensor<oType> seqOffsetsQGt;
    GlobalTensor<oType> seqOffsetsKGt;
    GlobalTensor<oType> numContextGt;
    GlobalTensor<oType> numTargetGt;
};

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template <bool is_first>
__aicore__ inline uint32_t HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::GetTaskId(uint32_t taskId) {
    uint32_t returnTaskId = 0;
    if constexpr (is_first) {
        returnTaskId = taskId % COMPUTE_PIPE_NUM;
    }
    else {
        returnTaskId = taskId % COMPUTE_PIPE_NUM + COMPUTE_PIPE_NUM;
    }
    return returnTaskId;
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template <bool is_first>
__aicore__ inline uint32_t HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::PreTaskId(uint32_t taskId) {
    const uint32_t preIdList[COMPUTE_PIPE_NUM * BASIC_BLOCK_PATCH] = {5,3,4,0,1,2};
    return preIdList[taskId];
}


template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::Compute(
    const HstuDenseForwardTilingData* __restrict tilingDataPtr)
{
    //AscendC::printf("in compute!!\n");
    // MetricsProfStart();
    int ret = PreInit(tilingDataPtr);
    if (ret == -1) {
        return; // no task
    }
    // MetricsProfStop();
    // MetricsProfStart();
    ComputeAllBlock();
    // MetricsProfStop();
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template <bool is_first>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::ComputeSvMatmul(uint32_t taskId)
{
    taskId = this->template GetTaskId<is_first>(taskId);
    int isAtomic = 1;
    if (computeTaskInfo[taskId].kSeqId == 0) { 
        isAtomic = 0;
    }

    this->template DoSvMatmulImpl<is_first>(computeTaskInfo[taskId].kvOffset, taskId, computeTaskInfo[taskId].transTaskId, isAtomic,
                         computeTaskInfo[taskId].computeASeqLen, this->headDim, computeTaskInfo[taskId].computeBSeqLen);
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template <bool is_first>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::ComputeQkMatmul(uint32_t taskId)
{
    //AscendC::printf("ComputeQkMatmul\n");
    ////AscendC::printf("0::headSeqLimit:%d seqGlobalOffset:%d computeASeqLen:%d\n",computeTaskInfo[0].headSeqLimit,seqGlobalOffset,computeTaskInfo[0].computeASeqLen);
    ////AscendC::printf("taskId:%d\n",taskId);
    taskId = this->template GetTaskId<is_first>(taskId);
    ////AscendC::printf("taskId:%d\n",taskId);
    ////AscendC::printf("0::headSeqLimit:%d seqGlobalOffset:%d computeASeqLen:%d\n",computeTaskInfo[0].headSeqLimit,seqGlobalOffset,computeTaskInfo[0].computeASeqLen);
    ////AscendC::printf("taskId::headSeqLimit:%d seqGlobalOffset:%d computeASeqLen:%d\n",computeTaskInfo[taskId].headSeqLimit,seqGlobalOffset,computeTaskInfo[taskId].computeASeqLen);
    this->template DoQkMatmulImpl<is_first>(computeTaskInfo[taskId].ioOffset, computeTaskInfo[taskId].kvOffset, taskId,
                         computeTaskInfo[taskId].computeASeqLen, computeTaskInfo[taskId].computeBSeqLen, this->headDim);
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template <bool is_first>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::ComputeVecScore(uint32_t taskId)
{
    taskId = this->template GetTaskId<is_first>(taskId);
    int64_t biasOffset = computeTaskInfo[taskId].batchId * this->headNum * this->maxSeqLenQ * this->maxSeqLenK +
                         computeTaskInfo[taskId].headId * this->maxSeqLenQ * this->maxSeqLenK +
                         computeTaskInfo[taskId].qSeqId * this->maxSeqLenK * this->blockHeight +
                         computeTaskInfo[taskId].kSeqId * this->blockHeight;

    int64_t maskOffset = biasOffset;

    if constexpr(maskType == CausalMaskT::MASK_NONE) {
        this->template VecScoreImpl<BlockMaskParams,is_first>(taskId, biasOffset, maskOffset, this->siluScale,
                                                 computeTaskInfo[taskId].computeASeqLen, computeTaskInfo[taskId].computeBSeqLen);
    }
    else {
        this->template VecScoreImpl<BlockMaskParams,is_first>(taskId, biasOffset, maskOffset, this->siluScale,
                                                 maskTaskInfo[taskId], computeTaskInfo[taskId].computeASeqLen,
                                                 computeTaskInfo[taskId].computeBSeqLen);
    }
    
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::TransResult(uint32_t transTaskId)
{
    // //AscendC::printf("this->transTaskId:%d\n",this->transTaskId);
    this->DoTransSvImpl(transTaskId, transTaskInfo[transTaskId % TRANS_PIPE_NUM].ioOffset, transTaskInfo[transTaskId % TRANS_PIPE_NUM].computeASeqLen);
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::ComputeAllBlock()
{
    auto multiPatch = this->taskNum / BASIC_BLOCK_PATCH;
    auto singlePatch = this->taskNum % BASIC_BLOCK_PATCH;

    uint32_t blkId = this->sBlkId;
    uint32_t kSeqId = 0;
    this->AllocQkUbTensor();
    this->GetTaskInfo(blkId);

    if(maskType == CausalMaskT::MASK_NONE) {
        this->ProcessMultiBlk(multiPatch,blkId,kSeqId);
        this->ProcessSingleBlk(multiPatch, singlePatch,blkId,kSeqId);
    }
    else {
        this->ProcessMultiBlk(multiPatch,blkId,kSeqId);
        this->ProcessSingleBlk(multiPatch, singlePatch,blkId,kSeqId);
    }
    

    if(singlePatch) {
        this->transTaskInfo[transTaskId % TRANS_PIPE_NUM] = this->computeTaskInfo[GetTaskId<true>(multiPatch)];
    }
    else {
        this->transTaskInfo[transTaskId % TRANS_PIPE_NUM] = this->computeTaskInfo[GetTaskId<false>(multiPatch-1)];
    }
    
    if (transTaskId > 4) this->TransResult(transTaskId - 5);
    if (transTaskId > 3) this->TransResult(transTaskId - 4);
    if (transTaskId > 2) this->TransResult(transTaskId - 3);
    if (transTaskId > 1) this->TransResult(transTaskId - 2);
    if (transTaskId > 0) this->TransResult(transTaskId - 1);

    this->transTaskId++;
    this->TransResult(transTaskId - 1);

    this->FreeQkUbTensor();
    ////AscendC::printf("-----------------------------------------------------------------------------------\n");
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::ProcessSingleBlk(uint32_t startTask, uint32_t taskCnt,uint32_t &blkId,uint32_t &kSeqId)
{
    if(!taskCnt) {
        return;
    }

    ////AscendC::printf("In ProcessSingleBlk @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n");
    ////AscendC::printf("taskCnt:%d\n",taskCnt);
    auto innerBlkId = blkId;
    auto innerKSeqId = kSeqId;

    auto taskEnd = taskCnt + COMPUTE_PIPE_NUM;
    for(uint32_t taskIdx = 0; taskIdx < taskEnd;taskIdx++) {
        
        if(taskIdx < taskCnt) {
            this->template FillTaskInfo<true>(taskIdx + startTask, blkId, kSeqId);
            this->template ComputeQkMatmul<true>(taskIdx + startTask);
        }

        if(1 < taskIdx && taskIdx < taskCnt + 2) {
            this->template ComputeSvMatmul<true>(taskIdx + startTask - 2);
        }

        if(0 < taskIdx && taskIdx < taskCnt + 1) {
            this->template ComputeVecScore<true>(taskIdx + startTask - 1);
        }

        if(taskIdx < taskCnt) {
            this->template WaitQkMatmul<true>();
        }

        if(1 < taskIdx && taskIdx < taskCnt + 2) {
            this->template WaitSvMatmul<true>();
        }
    }
    blkId = innerBlkId;
    kSeqId = innerKSeqId;
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::ProcessMultiBlk(uint32_t taskCnt,uint32_t &blkId,uint32_t &kSeqId)
{
    if(!taskCnt) {
        return;
    }
    
    ////AscendC::printf("In ProcessMultiBlk @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n");
    ////AscendC::printf("taskCnt:%d\n",taskCnt);
    auto innerBlkId = blkId;
    auto innerKSeqId = kSeqId;

    auto taskEnd = taskCnt + COMPUTE_PIPE_NUM;
    for(uint32_t taskIdx = 0;taskIdx < taskEnd;taskIdx++) {
        ////AscendC::printf("start taskIdx:%d\n",taskIdx);
        
        if(taskIdx < taskCnt) {
            this->template FillTaskInfo<true>(taskIdx,innerBlkId,innerKSeqId);
            this->template FillTaskInfo<false>(taskIdx,innerBlkId,innerKSeqId);
            this->template ComputeQkMatmul<true>(taskIdx);
            this->template ComputeQkMatmul<false>(taskIdx);
        }

        ////AscendC::printf("done QK\n");
        if(1 < taskIdx && taskIdx < taskCnt + 2) {
            this->template ComputeSvMatmul<true>(taskIdx - 2);
            this->template ComputeSvMatmul<false>(taskIdx - 2);
        }

        if(0 < taskIdx && taskIdx < taskCnt + 1) {
            this->template ComputeVecScore<true>(taskIdx - 1);
            this->template ComputeVecScore<false>(taskIdx - 1);
        }

        if(taskIdx < taskCnt) {
            this->template WaitQkMatmul<true>();
            this->template WaitQkMatmul<false>();
        }

        if(1 < taskIdx && taskIdx < taskCnt + 2) {
            this->template WaitSvMatmul<true>();
            this->template WaitSvMatmul<false>();
        }
        ////AscendC::printf("*****************************************************************");
    }
    blkId = innerBlkId;
    kSeqId = innerKSeqId;
    return;
}
template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::FillTaskDetail(uint32_t taskId) {
    auto batchId = this->batchId;
    auto headId = this->headId;
    auto seqGlobalOffset = this->seqGlobalOffset;
    auto nextBatchSeqOffset = this->nextBatchSeqOffset;
    auto currentBatchSeqOffset = this->currentBatchSeqOffset;

    auto nextBatchSeqOffsetK = this->nextBatchSeqOffsetK;
    auto currentBatchSeqOffsetK = this->currentBatchSeqOffsetK;

    auto numContext = this->numContextKernel;
    auto numTarget = this->numTargetKernel;

    computeTaskInfo[taskId].batchId = batchId;
    computeTaskInfo[taskId].actualSeqLen = nextBatchSeqOffset - currentBatchSeqOffset;
    computeTaskInfo[taskId].actualSeqLenK = nextBatchSeqOffsetK - currentBatchSeqOffsetK;
    computeTaskInfo[taskId].deltaQK = computeTaskInfo[taskId].actualSeqLenK - computeTaskInfo[taskId].actualSeqLen;

    computeTaskInfo[taskId].numTarget = numTargetKernel;
    computeTaskInfo[taskId].numContext = numContext;
    computeTaskInfo[taskId].batchOffset = currentBatchSeqOffset;
    computeTaskInfo[taskId].batchOffsetK = currentBatchSeqOffsetK;
    computeTaskInfo[taskId].headSeqLimit =
        computeTaskInfo[taskId].batchOffset * this->headNum + computeTaskInfo[taskId].actualSeqLen * (headId + 1);
    auto batchInnerOffset = seqGlobalOffset - (computeTaskInfo[taskId].batchOffset * this->headNum);
    //AscendC::printf("seqGlobalOffset:%d\n",seqGlobalOffset);

    computeTaskInfo[taskId].headId = headId;

    //AscendC::printf("QQ:batchInnerOffset:%d computeTaskInfo[taskId].headId:%d computeTaskInfo[taskId].actualSeqLen:%d\n",batchInnerOffset,computeTaskInfo[taskId].headId,computeTaskInfo[taskId].actualSeqLen);

    computeTaskInfo[taskId].qSeqId =
        (batchInnerOffset - computeTaskInfo[taskId].headId * computeTaskInfo[taskId].actualSeqLen) / this->blockHeight;

     //AscendC::printf("batchInnerOffset:%d computeTaskInfo[taskId].headId:%d computeTaskInfo[taskId].actualSeqLen:%d\n",batchInnerOffset,computeTaskInfo[taskId].headId,computeTaskInfo[taskId].actualSeqLen);
    computeTaskInfo[taskId].kSeqNum =
            (computeTaskInfo[taskId].actualSeqLenK + this->blockHeight - 1) / this->blockHeight;
    computeTaskInfo[taskId].qSeqNum =
            (computeTaskInfo[taskId].actualSeqLen + this->blockHeight - 1) / this->blockHeight;
    return;
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template<bool is_first>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::FillTaskInfo(uint32_t originTaskId, uint32_t &blkId,uint32_t &kSeqId)
{
    
    //AscendC::printf("In FillTaskInfo blkId:%d kSeqId:%d\n",blkId,kSeqId);
    auto &batchId = this->batchId;
    auto &headId = this->headId;
    auto &seqGlobalOffset = this->seqGlobalOffset;

    if (batchId >= this->batchSize) {
        return;
    }
    auto taskId = this->template GetTaskId<is_first>(originTaskId);

    //AscendC::printf("taskId:%d originTaskId:%d\n",taskId,originTaskId);
    this->FillTaskDetail(taskId);
    
    //AscendC::printf("KseqNum:%d\n",computeTaskInfo[taskId].kSeqNum);

    bool willCompuete = false;
    BlockMaskParams maskinfo;
    if constexpr (maskType == CausalMaskT::MASK_NONE) {
        auto deltaQK = computeTaskInfo[taskId].deltaQK;
        uint32_t nblk = deltaQK / this->blockHeight;
        bool isDeltaQK = deltaQK % this->blockHeight != 0;
        int64_t maskOffset1 = deltaQK % this -> blockHeight;
        int64_t maskOffset2 = deltaQK % this -> blockHeight - this -> blockHeight;
        auto taskinfo = this->computeTaskInfo[taskId];
        maskinfo = {
            taskinfo.qSeqId,
            static_cast<uint32_t> (kSeqId),
            taskinfo.actualSeqLen,
            taskinfo.actualSeqLenK,
            this->blockHeight,
            taskinfo.numContext,
            taskinfo.numTarget,
            this->targetGroupSize,
            taskinfo.scale,
            maskOffset1,
            maskOffset2,
            nblk,
            isDeltaQK
        };
        willCompuete = maskinfo.NoComputation(maskType);
    }
    
    // 在下三角下跳过运算
    // //AscendC::printf("maskinfo.NoComputation(maskType):%d\n",maskinfo.NoComputation(maskType));
    ////AscendC::printf("kSeqId == taskinfo.kSeqNum:%d\n",kSeqId == taskinfo.kSeqNum);
    ////AscendC::printf("result:%d\n",kSeqId == taskinfo.kSeqNum || maskinfo.NoComputation(maskType));
    if (kSeqId == computeTaskInfo[taskId].kSeqNum || willCompuete) {
        
        // //AscendC::printf("taskId:%d pretaskId:%d\n",taskId,this->PreTaskId<is_first>(taskId));
        ////AscendC::printf("transTaskId:%d ioOffset:%d computeASeqLen:%d\n",this->computeTaskInfo[this->PreTaskId<is_first>(taskId)].transTaskId       ,this->computeTaskInfo[this->PreTaskId<is_first>(taskId)].ioOffset,        this->computeTaskInfo[this->PreTaskId<is_first>(taskId)].computeASeqLen);

        this->transTaskInfo[transTaskId % TRANS_PIPE_NUM] = this->computeTaskInfo[this->PreTaskId<is_first>(taskId)];
        if(this->transTaskId > 4) {
            this->TransResult(transTaskId - 5);
        }
        this->transTaskId++;
        blkId++;
        kSeqId = 0;
        this->template UpdateTaskInfo<is_first>(taskId);
        if (batchId >= this->batchSize) {
            return;
        }

        if constexpr (maskType == CausalMaskT::MASK_NONE) {
            auto taskinfo = this->computeTaskInfo[taskId];
            auto deltaQK = computeTaskInfo[taskId].deltaQK;
            uint32_t nblk = deltaQK / this->blockHeight;
            bool isDeltaQK = deltaQK % this->blockHeight != 0;
            int64_t maskOffset1 = deltaQK % this -> blockHeight;
            int64_t maskOffset2 = deltaQK % this -> blockHeight - this -> blockHeight;
            maskinfo = {
                taskinfo.qSeqId,
                static_cast<uint32_t> (kSeqId),
                taskinfo.actualSeqLen,
                taskinfo.actualSeqLenK,
                this->blockHeight,
                taskinfo.numContext,
                taskinfo.numTarget,
                this->targetGroupSize,
                taskinfo.scale,
                maskOffset1,
                maskOffset2,
                nblk,
                isDeltaQK
            };
        }
    }
    else {
        computeTaskInfo[taskId].ioOffset =
        computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum +
        computeTaskInfo[taskId].qSeqId * this->blockHeight * this->headNum * this->headDim +
        computeTaskInfo[taskId].headId * this->headDim;

        if ((computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset) >= this->blockHeight) {
            computeTaskInfo[taskId].computeASeqLen = this->blockHeight;
        } else {
            computeTaskInfo[taskId].computeASeqLen = computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset;
        }
    }
    //AscendC::printf("Real FillTaskInfo blkId:%d kSeqId:%d\n",blkId,kSeqId);
    if constexpr (maskType == CausalMaskT::MASK_NONE) {
        maskTaskInfo[taskId] = maskinfo;
    }
    computeTaskInfo[taskId].kSeqId = kSeqId;
    computeTaskInfo[taskId].computeBSeqLen =
        (kSeqId != (computeTaskInfo[taskId].kSeqNum - 1)) ? (this->blockHeight) :
        (computeTaskInfo[taskId].actualSeqLenK - kSeqId * this->blockHeight);

    computeTaskInfo[taskId].kvOffset = 
    computeTaskInfo[taskId].batchOffsetK * this->headDim * this->headNum +
    kSeqId * this->blockHeight * this->headNum * this->headDim + computeTaskInfo[taskId].headId * this->headDim;

    computeTaskInfo[taskId].transTaskId = this->transTaskId;
    kSeqId++;

    //AscendC::printf("taskId:%d qSeqId:%d ioOffSet:%d KvOffset:%d\n" ,taskId,computeTaskInfo[taskId].qSeqId,    computeTaskInfo[taskId].ioOffset,    computeTaskInfo[taskId].kvOffset);
    //AscendC::printf("batchOffset:%d headId:%d batchOffsetK:%d\n", computeTaskInfo[taskId].batchOffset,computeTaskInfo[taskId].headId,computeTaskInfo[taskId].batchOffsetK);
    //AscendC::printf("End Fill: blkId:%d kSeqId:%d\n" ,blkId,kSeqId);
    
    return;
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
template <bool is_first>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::UpdateTaskInfo(uint32_t taskId)
{
    auto &batchId = this->batchId;
    auto &headId = this->headId;
    auto &seqGlobalOffset = this->seqGlobalOffset;
    int64_t gap = computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset;
    ////AscendC::printf("gap:%lld\n",gap);
    if (gap <= this->blockHeight) {
        headId++;
        if (headId >= this->headNum) {
            batchId++;
        }

        if (batchId >= this->batchSize) {
            return;
        }

        seqGlobalOffset = seqGlobalOffset + gap;
        headId = headId % this->headNum;

        this->batchId = batchId;
        this->headId = headId;
        this->seqGlobalOffset = seqGlobalOffset;

        this->nextBatchSeqOffset = this->seqOffsetsQGt.GetValue(batchId + 1);
        this->currentBatchSeqOffset = this->seqOffsetsQGt.GetValue(batchId);

        this->nextBatchSeqOffsetK = this->seqOffsetsKGt.GetValue(batchId + 1);
        this->currentBatchSeqOffsetK = this->seqOffsetsKGt.GetValue(batchId);

        this->numContextKernel = this->numContextGt.GetValue(batchId);
        this->numTargetKernel = this->numTargetGt.GetValue(batchId);


        FillTaskDetail(taskId);
        computeTaskInfo[taskId].ioOffset =
        computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum +
        computeTaskInfo[taskId].qSeqId * this->blockHeight * this->headNum * this->headDim +
        computeTaskInfo[taskId].headId * this->headDim;

        if ((computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset) >= this->blockHeight) {
            computeTaskInfo[taskId].computeASeqLen = this->blockHeight;
        } else {
            computeTaskInfo[taskId].computeASeqLen = computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset;
        }
    } else {
        seqGlobalOffset += this->blockHeight;
        this->batchId = batchId;
        this->headId = headId;
        this->seqGlobalOffset = seqGlobalOffset;

        FillTaskDetail(taskId);
        
        uint32_t computeASeqLen = this->blockHeight;
        if ((seqGlobalOffset + this->blockHeight) > computeTaskInfo[taskId].headSeqLimit) {
                computeASeqLen = computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset;
            }

        auto batchInnerOffset =
            seqGlobalOffset - (computeTaskInfo[taskId].batchOffset * this->headNum);
        ////AscendC::printf("PP:computeTaskInfo[taskId].seqGlobalOffset:%d this->seqGlobalOffset%d seqGlobalOffset%d\n\n",computeTaskInfo[taskId].seqGlobalOffset,this->seqGlobalOffset,seqGlobalOffset);
        ////AscendC::printf("PP:batchInnerOffset:%d computeTaskInfo[taskId].headId:%d computeTaskInfo[taskId].actualSeqLen:%d\n",    batchInnerOffset,computeTaskInfo[taskId].headId,computeTaskInfo[taskId].actualSeqLen);

        computeTaskInfo[taskId].qSeqId =
            (batchInnerOffset - computeTaskInfo[taskId].headId * computeTaskInfo[taskId].actualSeqLen) /
            this->blockHeight;
        computeTaskInfo[taskId].ioOffset =
            computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum +
            computeTaskInfo[taskId].qSeqId * this->blockHeight * this->headNum * this->headDim +
            computeTaskInfo[taskId].headId * this->headDim;
        computeTaskInfo[taskId].computeASeqLen = computeASeqLen;
    }
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline void HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::GetTaskInfo(uint32_t sBlkId)
{
    uint32_t offsetOfBlk = 0;
    int64_t offsetOfSeq = 0;
    int64_t seqGlobalOffset = 0;

    int64_t lastSeqOffValue = 0;
    int64_t currentSeqOffValue = 0;

    for (auto index = 0; index < this->batchSize * this->headNum; index++) {
        uint32_t batchId = index / this->headNum;
        uint32_t headId = index % this->headNum;
        
        uint32_t batchSeqSize = this->seqOffsetsQGt.GetValue(batchId + 1) - this->seqOffsetsQGt.GetValue(batchId);
        uint32_t batchBlkSize = (batchSeqSize + this->blockHeight - 1) / this->blockHeight;

        if (sBlkId < (offsetOfBlk + batchBlkSize)) {
            uint32_t innerBlkId = sBlkId - offsetOfBlk;
            seqGlobalOffset = seqGlobalOffset + innerBlkId * this->blockHeight;
            this->batchId = batchId;
            this->headId = headId;
            this->seqGlobalOffset = seqGlobalOffset;
            this->nextBatchSeqOffset = this->seqOffsetsQGt.GetValue(batchId + 1);
            this->currentBatchSeqOffset = this->seqOffsetsQGt.GetValue(batchId);

            this->nextBatchSeqOffsetK = this->seqOffsetsKGt.GetValue(batchId + 1);
            this->currentBatchSeqOffsetK = this->seqOffsetsKGt.GetValue(batchId);

            this->numContextKernel = this->numContextGt.GetValue(batchId);
            this->numTargetKernel = this->numTargetGt.GetValue(batchId);
            return;
        }
        offsetOfBlk += batchBlkSize;
        seqGlobalOffset += batchSeqSize;
        lastSeqOffValue = currentSeqOffValue;
    }
}

template <typename qType, typename oType, bool enableBias, bool isQkUseUb, CausalMaskT maskType>
__aicore__ inline int HstuDenseForwardJaggedKernel<qType, oType, enableBias, isQkUseUb, maskType>::PreInit(
    const HstuDenseForwardTilingData* __restrict tilingDataPtr)
{
    // if(GetBlockIdx() != 39) return -1;
    seqOffsetsQGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(this->seqOffsetQ), this->batchSize + 1);
    seqOffsetsKGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(this->seqOffsetK), this->batchSize + 1);
    auto validBatchSize = GetBatchSizeFromJaggedOffset(seqOffsetsQGt, this->xDim0 + 1);
    ASCENDC_ASSERT((validBatchSize > 0 && validBatchSize <= MAX_BATCH_SIZE), "batchSize exceed limit of (0, 20480]\n");

    const int blockId = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum() * GetTaskRation();
    this->batchSize = validBatchSize;
    this->xDim0 = validBatchSize;
    this->seqLen = this->xDim1;
    this->headNum = this->xDim2;
    this->headDim = this->xDim3;

    numContextGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(this->numContext), this->batchSize);
    numTargetGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(this->numTarget), this->batchSize);

    int blocks[3] = {0}; // start block id, end block id
    //AscendC::printf("taskAssigner\n");
    auto taskAssigner =
        BlockTaskAssign(maskType, coreNum, this->blockHeight, this->batchSize, this->headNum,
                        this->targetGroupSize, seqOffsetsQGt, seqOffsetsKGt, numContextGt, numTargetGt);
    //  MetricsProfStart();
    if(maskType == CausalMaskT::MASK_NONE) {
        taskAssigner.template Compute<true>(blocks, blockId);
    }
    else {
        taskAssigner.template Compute<false>(blocks, blockId);
    }
    //  MetricsProfStop();
    this->sBlkId = blocks[0];
    this->eBlkId = blocks[1];
    this->taskNum = blocks[2];
    //AscendC::printf("this->taskNum:%d\n",this->taskNum);
    //AscendC::printf("this->sBlkId:%d this->eBlkId:%d\n",this->sBlkId,this->eBlkId);
    if (this->taskNum == 0 || this->sBlkId == this->eBlkId) {
        return -1;
    }
    return 0;
}  // namespace HstuDenseForward
}
#endif