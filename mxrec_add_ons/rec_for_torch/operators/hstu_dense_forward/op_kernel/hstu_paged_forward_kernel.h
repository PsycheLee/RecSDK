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
#ifndef HSTU_DENSE_FORWARD_PAGED_KERNEL_FUN_H
#define HSTU_DENSE_FORWARD_PAGED_KERNEL_FUN_H


#include "hstu_dense_forward_kernel_patten_bsnd.h"
#include "hstu_dense_forward_jagged_kernel.h"

using namespace AscendC;

namespace HstuDenseForward {

struct PagedTaskArgs {
    uint32_t batchId = 0;           // 该基本块所属的batch
    uint32_t headId = 0;            // 该基本块所属的head
    uint32_t qSeqId = 0;            // 该基本块所属Query 输入的第几个seq block 一个block是256条seq
    uint32_t kSeqId = 0;            // 该基本块所属Key 输入的第几个seq block 一个block是256条seq
    uint32_t actualSeqLenQ = 0;     // 该基本块实际的Query序列长度
    uint32_t actualSeqLenK = 0;     // 该基本块实际的key/value序列长度 
    uint32_t actualSeqLenT = 0;     // 该基本块实际的candidate序列长度
    uint32_t actualHistLen = 0;     // 该基本块的历史序列长度
    uint32_t actualNewHistLen = 0;  // 该基本块的new history序列长度
    uint32_t kSeqNum = 0;           // 该基本块在K轴需要乘多少次
    uint32_t causalMask = 0;        // 该基本块是否需要做causal 掩码
    uint32_t transTaskId = 0;       // 该基本块转置任务的id
    uint32_t computeASeqLen = 0;    // 该基本块matmul计算左矩阵的序列长度
    uint32_t computeBSeqLen = 0;    // 该基本块matmul计算右矩阵的序列长度
    float scale = 0.0f;             // 该基本块的siluScale
    int64_t seqGlobalOffset = 0;    // 该基本块的全局序列偏移
    int64_t batchOffset = 0;        // 该基本块的batch偏移
    int64_t headSeqLimit = 0;       // 该基本块的head offset最大长度, 超过则需要考虑切换head_id
    int64_t kOffset = 0;           // 该基本块的key value计算偏移
    int64_t ioOffset = 0;           // 该基本块的query attenOutput计算偏移
    int64_t vOffset = 0;
    int64_t candOffset = 0;
    // GlobalTensor kGt;
    // GlobalTensor vGt;
};

template <typename qType>
class HstuDenseForwardPagedKernel : public HstuDenseForwardJaggedKernel<qType> {
public:
    __aicore__ inline HstuDenseForwardPagedKernel() {}
    __aicore__ inline void Init(const Args &args, const HstuDenseForwardTilingData *__restrict tilingDataPtr,
        TPipe *pipePtr);
    __aicore__ inline void ComputeAllBlock();

private:
    __aicore__ inline void InitPagedArgs(const Args &args, const HstuDenseForwardTilingData *__restrict tilingDataPtr);

    __aicore__ inline void GetTaskInfo(uint32_t sBlkId);

    __aicore__ inline void UpdateTaskInfo(uint32_t taskId);

    __aicore__ inline void FillTaskInfo(uint32_t batchId, uint32_t head_id, int64_t seqGlobalOffset, uint32_t taskId);

    __aicore__ inline void FetchKvMayFromCache(uint32_t taskId);

    uint32_t seqOffsets[MAX_BATCH_SIZE + 1];
    uint32_t sBlkId {0};
    uint32_t eBlkId {0};
    uint32_t maxSeqLen {0};

    uint32_t batchSize {0};
    uint32_t seqLen {0};
    uint32_t headNum {0};
    uint32_t headDim {0};

    PagedTaskArgs computeTaskInfo[COMPUTE_PIPE_NUM];
    PagedTaskArgs trasnTaskInfo[TRANS_PIPE_NUM];
    GlobalTensor<int64_t> blockNumberGt;
    GlobalTensor<qType> midkGt;
    GlobalTensor<qType> midKt;

    // GM_ADDR
    GM_ADDR kvCache;
    GM_ADDR pageOffset;
    GM_ADDR pageIds;
    GM_ADDR lastPageLen;
    GM_ADDR seqlen_k;
    GM_ADDR seqlen_t;
    GM_ADDR numTarget;
    GM_ADDR dataGm; // copyqkparams num_head

    int32_t pageSize;
    GlobalTensor<int32_t> seqkGt;
    GlobalTensor<int32_t> seqtGt;
    GlobalTensor<int32_t> candGt;
    GlobalTensor<int32_t> pageOffsetGt;
    GlobalTensor<int32_t> pageIdsGt; // todo 获取pageIds的dim0
    GlobalTensor<int32_t> lastPageLenGt;
    GlobalTensor<qType> kvCacheGt;

    TQueBind<TPosition::VECIN, TPosition::VECOUT, USE_QUEUE_NUM> queKv;
    uint32_t kvLtUbSize = 16 * 1024;
};


__aicore__ inline void HstuDenseForwardPagedKernel<qType>::Init(const Args &args, const HstuDenseForwardTilingData *__restrict tilingDataPtr,
    TPipe *pipePtr)
{
    InitArgs(args, tilingDataPtr);
    InitPagedArgs(args, tilingDataPtr, pipePtr);
    InitPipe(pipePtr);
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::InitPagedArgs(const Args &args, const HstuDenseForwardTilingData *__restrict tilingDataPtr, TPipe *pipePtr)
{
    pipe = pipePtr;

    kvCache = args.kvCache;
    pageOffset = args.pageOffset;
    pageIds = args.pagedIds;
    seqlen_k = args.seqlen_k;
    seqlen_t = args.seqlen_t;
    numTarget = args.numTarget;
    pageSize = tilingDataPtr.pagesize;
    lastPageLen = args.lastPageLen;

    int64_t oneBlockMidElem = this->blockHeight * this->blockHeight * COMPUTE_PIPE_NUM;
    int64_t oneCoreMidElem = GetBlockNum() * VCORE_NUM_IN_ONE_AIC * oneBlockMidElem;

    int64_t oneBlockMidTransElem = this->blockHeight * this->xDim3 * TRANS_PIPE_NUM;
    int64_t oneCoreTransMidElem = GetBlockNum() * VCORE_NUM_IN_ONE_AIC * oneBlockMidTransElem;

    int64_t kOffset = oneCoreMidElem + oneCoreTransMidElem;
    int64_t vOffset = kOffset + oneCoreTransMidElem;
    int64_t kvOffset = vOffset + oneCoreTransMidElem;

    midKGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(workspace) + kOffset + GetBlockIdx() * oneBlockMidTransElem, oneBlockMidTransElem);
    midVGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(workspace) + vOffset + GetBlockIdx() * oneBlockMidTransElem, oneBlockMidTransElem);
    seqkGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seqlen_k), this->xDim0 + 1);
    seqtGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seqlen_t), this->xDim0 + 1);
    candGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numTarget)), this->xDim0 + 1;
    pageOffsetGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pageOffset), this->xDim0 + 1);
    pageIdsGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pageIds)); // todo 初始化大小
    lastPageLenGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastPageLen), this->xDim0 + 1);
    kvCacheGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(kvCache));
    // 176 - 160 -> 16KB
    pipe->InitBuffer(queKv, USE_QUEUE_NUM, kvLtUbSize);
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::CopyFromKvCache(uint32_t pageSid, uint32_t page_num, uint32_t taskId) //page size需要能被blockHeight整除
{
    // datacopy pageSid 
    if (pageSize == this->blockHeight) {
        uint32_t kOffset = pageIdsGt[pageSid] * CONST_2 * pageSize * this->xDim2 * this->xDim3;
        uint32_t vOffset = pageIdsGt[pageSid] * CONST_2 * pageSize * this->xDim2 * this->xDim3 \
                           + pageSize * this->xDim2 * this->xDim3;
        this->dataGt.SetValue(taskId % COMPUTE_PIPE_NUM, this->xDim2);
        return;
    }
    this->dataGt.SetValue(taskId % COMPUTE_PIPE_NUM, 1); // workspace没有head_num维度
    auto kvLt =  queKv.template AllocTensor<qType>();
    for (uint32_t i = 0; i < page_num; i++) {
        uint32_t page_idx = pageIdsGt[pageSid + i]; // [page_num, 2, page_size, num_head, head_dim]
        // page_offset
        uint32_t offset = page_idx * CONST_2 * pageSize * this->xDim2 * this->xDim3;
       
        uint16_t blockLen = page_size * sizeof(dtype) / DATA_ALIGN_BYTES;
        uint16_t srcGap = this->xDim2 * this->xDim3 * sizeof(dtype) / DATA_ALIGN_BYTES;
        uint16_t totalBlockCnt = this->xDim3; // 256
        uint16_t maxBlockCnt = kvLtUbSize / this->xDim3 / sizeof(dtype);
        uint16_t dstGap = (this->blockHeight - pageSize) * sizeof(dtype) / DATA_ALIGN_BYTES;
        uint32_t copyOffset = 0;
        while(totalBlockCnt > 0) {
            // Copy K from kvCache->Lt
            uint16_t blockCnt = totalBlockCnt > maxBlockCnt ? maxBlockCnt : totalBlockCnt;
            DataCopyParams copyInK(blockCnt, blockLen, srcGap, 0);
            DataCopy(kvLt, kvCache[offset + CopyOffset * this->xDim2 * this->xDim3], copyInK);
            CopyOffset += blockCnt;
            // Copy Lt-> workspace
            // workspace gtoffset bl
            DataCopyParams copyInK(blockCnt, blockLen, 0, dstGap);
            DataCopy(midKGt[blockCnt * xDim1 + pageSize * i], kvLt, copyOutK);
        }
    // kv gt修改
    }
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::CopySeqFromKvCahe(
                                uint32_t offset,
                                uint32_t pageSize,
                                GlobalTensor<qType>& srcGt,
                                GlobalTensor<qType>& dstGt,
                                LocalTensor<qType>&kvLt)
{
    uint16_t blockLen = pageSize * sizeof(dtype) / DATA_ALIGN_BYTES;
    uint16_t srcGap = this->xDim2 * this->xDim3 * sizeof(dtype) / DATA_ALIGN_BYTES;
    uint16_t totalBlockCnt = this->xDim3;
    uint16_t maxBlockCnt = kvLtUbSize / this->xDim3 / sizeof(dtype);
    uint16_t dstGap = (this->blockHeight - pageSize) * sizeof(dtype) / DATA_ALIGN_BYTES;
    uint32_t copyOffset = 0;
    while(totalBlockCnt > 0) {
        // Copy K from kvCache->Lt
        uint16_t blockCnt = totalBlockCnt > maxBlockCnt ? maxBlockCnt : totalBlockCnt;
        DataCopyParams copyInK(blockCnt, blockLen, srcGap, 0);
        DataCopy(kvLt, srcGt[CopyOffset * this->xDim2 * this->xDim3], copyInK);
        CopyOffset += blockCnt;
        // Copy Lt-> workspace
        // workspace gtoffset bl
        DataCopyParams copyOutK(blockCnt, blockLen, 0, dstGap);
        DataCopy(dstGt[blockCnt * xDim1], kvLt, copyOutK); // [blockheight, blockdim] pageSize * i
    }
} 

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::CopyFromKvInputCache(uint32_t pageSid, uint32_t pageNum, uint32_t cacheLen, uint32_t candLen) //page size需要能被blockHeight整除
{
    // datacopy pageSid 
    this->dataGt.SetValue(taskId % COMPUTE_PIPE_NUM, 1); // workspace没有head_num维度
    auto kvLt =  queKv.template AllocTensor<qType>();
    for (uint32_t i = 0; i < page_num - 1; i++) {
        uint32_t page_idx = pageIdsGt[pageSid + i]; // [page_num, 2, page_size, num_head, head_dim]
        // page_offset
        uint32_t offset = page_idx * CONST_2 * pageSize * this->xDim2 * this->xDim3;
        if (lastPageLenGt[page_num - 1] > 0 && i == (page_num - 1)) {
            CopySeqFromKvCahe(lastPageLenGt[page_num - 1], kvCache[offset], midKGt[pageSize * i], kvLt);
        } else {
            CopySeqFromKvCahe(pageSize, kvCache[offset], midKGt[pageSize * i], kvLt);
        }
        // cand长度非32B对齐
    // kv gt修改
        
    }
    // copy kv from input 偏移newhistorylen
    uint32_t offset = this->computeTaskInfo[taskId].kvOffset = \
    this->computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum + \
    this->computeTaskInfo[taskId].actualNewHistLen * this->headNum * this->headDim + \
    this->computeTaskInfo[taskId].headId * this->headDim;
    CopySeqFromKvCahe(candLen, k[offset], midKGt[cacheLen], kvLt);
    this->computeTaskInfo[taskId].candOffset += candLen;
    queKv.template FreeTensor<qType>();
    this->dataGt.SetValue(taskId % COMPUTE_PIPE_NUM, 1);
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::FetchKvMayFromCache(uint32_t taskId) //page size需要能被blockHeight整除
{
    auto batchId = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].batchId; // 当前seqlen计算的长度
    // auto computelen = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].computeBSeqLen;
    auto seqLenStart = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].seqGlobalOffset;
    auto seqLenEnd = seqLenStart + computeTaskInfo[taskId % COMPUTE_PIPE_NUM].computeBSeqLen;
    if (seqLenEnd <= computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualHistLen) { // kv cache
        int32_t pageSid = seqLenStart / page_size + pageOffsetGt[batchId];
        CopyFromKvCache(pageSid, blockHeight / pageSize, taskId);
    } else if (seqLenStart > computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualHistLen) {
        // 从inputkv里拷贝
        // todo 计算startids
        uint32_t thisKLen = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].candOffset + computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualNewHistLen;
        computeTaskInfo[taskId % COMPUTE_PIPE_NUM].candOffset += computeTaskInfo[taskId % COMPUTE_PIPE_NUM].computeBSeqLen; // cand偏移
        this->computeTaskInfo[taskId].kvOffset = \
                this->computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum + \
                thisKLen * this->headNum * this->headDim + \
                this->computeTaskInfo[taskId].headId * this->headDim;
        this->dataGt.SetValue(taskId % COMPUTE_PIPE_NUM, this->headDim); 
    }
    else if (seqLenEnd > computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualHistLen) {
        // inputkv 拷贝长度
        int32_t pageSid = seqLenStart / page_size + pageOffsetGt[batchId];
        int32_t pageNum = (computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualHistLen - seqLenStart) / pageSize + 1;
        int32_t candLen = seqLenEnd - computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualHistLen;
        CopyFromKvInputCache(pageSid, pageNum, computeTaskInfo[taskId % COMPUTE_PIPE_NUM].actualHistLen - seqLenStart, candLen);
    }
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::ComputeAllBlock()
{
    GetTaskInfo(this->sBlkId);

    uint32_t taskId = 0;
    uint32_t transtaskId = 0;

    uint32_t currentTaskId = 0;
    uint32_t preTaskId = 0;
    uint32_t prePreTaskId = 0;
    uint32_t nextTaskId = 0;

    for (auto blkId = sBlkId; blkId < eBlkId; blkId++) {
        auto kSeqNum = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].kSeqNum;
        for (auto kSeqId = 0; kSeqId < kSeqNum; kSeqId++) {
            uint32_t causalMask = 0;

            if ((this->maskType == CausalMaskT::MASK_TRIL) &&
                kSeqId > computeTaskInfo[taskId % COMPUTE_PIPE_NUM].qSeqId) {
                continue;
            }

            currentTaskId = taskId % COMPUTE_PIPE_NUM;
            preTaskId = (taskId - 1) % COMPUTE_PIPE_NUM;
            prePreTaskId = (taskId - 2) % COMPUTE_PIPE_NUM;
            nextTaskId = (taskId + 1) % COMPUTE_PIPE_NUM;

            if ((this->maskType == CausalMaskT::MASK_TRIL) &&
                kSeqId == computeTaskInfo[currentTaskId].qSeqId) {
                causalMask = 1;
            }

            this->computeTaskInfo[currentTaskId].transTaskId = transtaskId % TRANS_PIPE_NUM;
            this->computeTaskInfo[currentTaskId].causalMask = causalMask;
            this->computeTaskInfo[currentTaskId].kSeqId = kSeqId;
            this->computeTaskInfo[currentTaskId].computeBSeqLen =
                (kSeqId != (kSeqNum - 1)) ?
                    (this->blockHeight) :
                    (this->computeTaskInfo[currentTaskId].actualSeqLen - kSeqId * this->blockHeight);
            this->computeTaskInfo[currentTaskId].kvOffset = \
                this->computeTaskInfo[currentTaskId].batchOffset * this->headDim * this->headNum + \
                this->computeTaskInfo[currentTaskId].kSeqId * this->blockHeight * this->headNum * this->headDim + \
                this->computeTaskInfo[currentTaskId].headId * this->headDim;
        
            // matmul qk
            FetchKvMayFromCache(currentTaskId);
            this->ComputeQkMatmul(currentTaskId);

            // matmul sv
            if (taskId > 1) {
                this->ComputeSvMatmul(prePreTaskId);
            }

            // VecScore
            if (taskId > 0) {
                this->ComputeVecScore(preTaskId);
            }

            // wait qk
            this->WaitQkMatmul();
            
            // wait sv
            if (taskId > 1) {
                this->WaitSvMatmul();
            }

            computeTaskInfo[nextTaskId] = computeTaskInfo[currentTaskId];
            taskId++;
        }

        this->trasnTaskInfo[transtaskId % TRANS_PIPE_NUM] = this->computeTaskInfo[currentTaskId];
        if (transtaskId > 1) {
            this->TransResult((transtaskId - 2) % TRANS_PIPE_NUM);
        }
        transtaskId++;

        this->UpdateTaskInfo(taskId % COMPUTE_PIPE_NUM);
    }

    if (taskId == 0) {
        return;
    }

    if (taskId == 1) {
        this->ComputeVecScore(currentTaskId);
        pipe_barrier(PIPE_ALL);

        this->ComputeSvMatmul(currentTaskId);
        this->WaitSvMatmul();

        this->TransResult((transtaskId - 1) % TRANS_PIPE_NUM);
        return;
    }

    if (transtaskId == 1) {
        this->ComputeSvMatmul(preTaskId);
        this->WaitSvMatmul();

        this->ComputeVecScore(currentTaskId);
        pipe_barrier(PIPE_ALL);

        this->ComputeSvMatmul(currentTaskId);
        this->WaitSvMatmul();
        this->TransResult((transtaskId - 1) % TRANS_PIPE_NUM);
        return;
    }

    this->ComputeSvMatmul(preTaskId);
    this->WaitSvMatmul();

    this->ComputeVecScore(currentTaskId);
    pipe_barrier(PIPE_ALL);

    this->ComputeSvMatmul(currentTaskId);
    this->WaitSvMatmul();

    this->TransResult((transtaskId - 2) % TRANS_PIPE_NUM);
    this->TransResult((transtaskId - 1) % TRANS_PIPE_NUM);
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::FillTaskInfo(uint32_t batchId, uint32_t headId,
                                                                         int64_t seqGlobalOffset, uint32_t taskId)
{
    if (batchId >= this->batchSize) {
        return;
    }

    taskId = taskId % COMPUTE_PIPE_NUM;

    auto nextBatchSeqOffset = this->seqOffsets[batchId + 1];
    auto currentBatchSeqOffset = this->seqOffsets[batchId];
    
    computeTaskInfo[taskId].seqGlobalOffset = seqGlobalOffset;
    computeTaskInfo[taskId].batchId = batchId;
    computeTaskInfo[taskId].actualSeqLen = nextBatchSeqOffset - currentBatchSeqOffset;
   
    computeTaskInfo[taskId].scale = this->siluScale;
    computeTaskInfo[taskId].batchOffset = currentBatchSeqOffset;
    computeTaskInfo[taskId].headSeqLimit =
        computeTaskInfo[taskId].batchOffset * this->headNum + computeTaskInfo[taskId].actualSeqLen * (headId + 1);

    auto batchInnerOffset = seqGlobalOffset - (computeTaskInfo[taskId].batchOffset * this->headNum);
    computeTaskInfo[taskId].headId = headId;
    computeTaskInfo[taskId].qSeqId =
        (batchInnerOffset - computeTaskInfo[taskId].headId * computeTaskInfo[taskId].actualSeqLen) / this->blockHeight;
    computeTaskInfo[taskId].kSeqNum =
        (computeTaskInfo[taskId].actualSeqLen + this->blockHeight - 1) / this->blockHeight;

    computeTaskInfo[taskId].ioOffset =
        computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum + \
        computeTaskInfo[taskId].qSeqId * this->blockHeight * this->headNum * this->headDim + \
        computeTaskInfo[taskId].headId * this->headDim;

    if ((computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset) >= this->blockHeight) {
        computeTaskInfo[taskId].computeASeqLen = this->blockHeight;
    } else {
        computeTaskInfo[taskId].computeASeqLen = computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset;
    }
    // fill kv cache task info
    compputeTaskInfo[taskId].actualSeqLenK = seqkGt[batchId + 1] - seqkGt[batchId];
    computeTaskInfo[currentTaskId].actualHistLen = compputeTaskInfo[taskId].actualSeqLenK - candGt[batchId];
    computeTaskInfo[currentTaskId].actualNewHistLen = computeTaskInfo[taskId].actualSeqLen - candGt[batchId];
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::UpdateTaskInfo(uint32_t taskId)
{
    auto batchId = computeTaskInfo[taskId].batchId;
    auto headId = computeTaskInfo[taskId].headId;

    int64_t seqGlobalOffset = computeTaskInfo[taskId].seqGlobalOffset;
    int64_t gap = computeTaskInfo[taskId].headSeqLimit - seqGlobalOffset;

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
        this->FillTaskInfo(batchId, headId, seqGlobalOffset, taskId);
    } else {
        computeTaskInfo[taskId].seqGlobalOffset = seqGlobalOffset + this->blockHeight;

        uint32_t computeASeqLen = this->blockHeight;
        if ((computeTaskInfo[taskId].seqGlobalOffset + this->blockHeight) > computeTaskInfo[taskId].headSeqLimit) {
            computeASeqLen = computeTaskInfo[taskId].headSeqLimit - computeTaskInfo[taskId].seqGlobalOffset;
        }

        auto batchInnerOffset =
            computeTaskInfo[taskId].seqGlobalOffset - (computeTaskInfo[taskId].batchOffset * this->headNum);
        computeTaskInfo[taskId].qSeqId =
            (batchInnerOffset - computeTaskInfo[taskId].headId * computeTaskInfo[taskId].actualSeqLen) /
            this->blockHeight;
        computeTaskInfo[taskId].ioOffset =
            computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum + \
            computeTaskInfo[taskId].qSeqId * this->blockHeight * this->headNum * this->headDim + \
            computeTaskInfo[taskId].headId * this->headDim;
        computeTaskInfo[taskId].computeASeqLen = computeASeqLen;
    }
}

template <typename qType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::GetTaskInfo(uint32_t sBlkId)
{
    uint32_t offsetOfBlk = 0;
    int64_t offsetOfSeq = 0;
    int64_t seqGlobalOffset = 0;

    for (auto index = 0; index < this->batchSize * this->headNum; index++) {
        uint32_t batchId = index / this->headNum;
        uint32_t headId = index % this->headNum;

        uint32_t batchSeqSize = this->seqOffsets[batchId + 1] - this->seqOffsets[batchId];
        uint32_t batchBlkSize = (batchSeqSize + this->blockHeight - 1) / this->blockHeight;

        if (sBlkId < (offsetOfBlk + batchBlkSize)) {
            uint32_t innerBlkId = sBlkId - offsetOfBlk;
            seqGlobalOffset = seqGlobalOffset + innerBlkId * this->blockHeight;
            this->FillTaskInfo(batchId, headId, seqGlobalOffset, 0);
            return;
        }

        offsetOfBlk += batchBlkSize;
        seqGlobalOffset += batchSeqSize;
    }
}

}

#endif