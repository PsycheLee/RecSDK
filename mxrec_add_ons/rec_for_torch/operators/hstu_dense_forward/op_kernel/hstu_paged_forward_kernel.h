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
    uint32_t actualSeqLen = 0;      // 该基本块实际的Query序列长度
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
    int64_t kOffset = 0;            // 该基本块的key计算偏移
    int64_t ioOffset = 0;           // 该基本块的query attenOutput计算偏移
    int64_t vOffset = 0;            // 该基本块的value计算偏移
    int64_t candOffset = 0;         // 该基本块的candidate计算偏移
    uint32_t pageNum = 0;           // 该基本块的kvcache数量
};

constexpr int KVUBSIZE = 16384; // 176KB-160KB
template <typename qType, typename oType>
class HstuDenseForwardPagedKernel : public HstuDenseForwardJaggedKernel<qType, oType> {
public:
    __aicore__ inline HstuDenseForwardPagedKernel() {}
    __aicore__ inline void Init(const Args &args, const HstuDenseForwardTilingData *__restrict tilingDataPtr,
        TPipe *pipePtr);
    __aicore__ inline void ComputeAllBlock();
    __aicore__ inline void ComputeSvMatmul(uint32_t taskId);
    __aicore__ inline void ComputeQkMatmul(uint32_t taskId);
    __aicore__ inline void ComputeVecScore(uint32_t taskId);

    __aicore__ inline void PrintTaskInfo(uint32_t taskId);
    __aicore__ inline void Compute(const HstuDenseForwardTilingData *__restrict tilingDataPtr);
    __aicore__ inline void TransResult(uint32_t transTaskId);
private:
    __aicore__ inline void InitPagedArgs(const Args &args, const HstuDenseForwardTilingData *__restrict tilingDataPtr, TPipe *pipePtr);

    __aicore__ inline void GetTaskInfo(uint32_t sBlkId);

    __aicore__ inline void UpdateTaskInfo(uint32_t taskId);

    __aicore__ inline void FillTaskInfo(uint32_t batchId, uint32_t head_id, int64_t seqGlobalOffset, uint32_t taskId);

    __aicore__ inline void FetchKvMayFromCache(uint32_t taskId);

    __aicore__ inline void CopyFromKvCache(uint32_t pageSid, uint32_t pageNum, uint32_t taskId);

    __aicore__ inline void CopySeqFromGT(uint32_t seqLen,
                                         const GlobalTensor<qType>& srcGt,
                                         const GlobalTensor<qType>& dstGt);
    __aicore__ inline void CopyFromKvInputCache(uint32_t taskId, uint32_t pageSid, uint32_t pageNum,
                                                uint32_t cacheLen, uint32_t candLen);

    PagedTaskArgs computeTaskInfo[COMPUTE_PIPE_NUM];
    PagedTaskArgs trasnTaskInfo[TRANS_PIPE_NUM];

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
    GlobalTensor<oType> seqkGt;
    GlobalTensor<oType> seqtGt;
    GlobalTensor<oType> candGt;
    GlobalTensor<oType> pageOffsetGt;
    GlobalTensor<oType> pageIdsGt;
    GlobalTensor<oType> lastPageLenGt;
    GlobalTensor<qType> kvCacheGt;
    GlobalTensor<qType> midkGt;
    GlobalTensor<qType> midvt;

    TQueBind<TPosition::VECIN, TPosition::VECOUT, USE_QUEUE_NUM> queKv;
    uint32_t kvLtUbSize = KVUBSIZE;
};

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::Compute(const Args &args,
                                                                   const HstuDenseForwardTilingData *__restrict tilingDataPtr)
{
    int ret = this->PreInit(tilingDataPtr);
    if (ret == -1) {
        return;
    }
    ComputeAllBlock();
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::Init(const Args &args,
                                                                const HstuDenseForwardTilingData *__restrict tilingDataPtr,
    TPipe *pipePtr)
{
    this->InitArgs(args, tilingDataPtr);
    this->InitPipe(pipePtr);
    InitPagedArgs(args, tilingDataPtr, pipePtr);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::InitPagedArgs(const Args &args,
                                                                         const HstuDenseForwardTilingData *__restrict tilingDataPtr,
                                                                         TPipe *pipePtr)
{
    pipe = pipePtr;

    kvCache = args.kv_cache;
    pageOffset = args.page_offsets;
    pageIds = args.page_ids;
    seqlen_k = args.seq_offset_k;
    seqlen_t = args.seq_offset_t;
    numTarget = args.num_target;
    lastPageLen = args.last_page_len;
    pageSize = tilingDataPtr->pageSize;

    int64_t oneBlockMidElem = this->blockHeight * this->blockHeight * COMPUTE_PIPE_NUM;
    int64_t oneCoreMidElem = GetBlockNum() * VCORE_NUM_IN_ONE_AIC * oneBlockMidElem;

    int64_t oneBlockMidTransElem = this->blockHeight * this->xDim3 * TRANS_PIPE_NUM;
    int64_t oneCoreTransMidElem = GetBlockNum() * VCORE_NUM_IN_ONE_AIC * oneBlockMidTransElem;

    int64_t kOffset = (oneCoreMidElem + oneCoreTransMidElem) * sizeof(float) / sizeof(qType);
    int64_t vOffset = kOffset + oneCoreTransMidElem;

    midkGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(this->workspace) + kOffset + GetBlockIdx() * oneBlockMidTransElem,\
                           oneBlockMidTransElem);
    midvGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(this->workspace) + vOffset + GetBlockIdx() * oneBlockMidTransElem, \
                           oneBlockMidTransElem);
    seqkGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(seqlen_k), this->xDim0 + 1);
    seqtGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(seqlen_t), this->xDim0 + 1);
    candGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(numTarget), this->xDim0 + 1);
    pageOffsetGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(pageOffset), this->xDim0 + 1);
    pageIdsGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(pageIds)); // todo 初始化大小
    lastPageLenGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(lastPageLen), this->xDim0 + 1);
    kvCacheGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(kvCache));
    // 176 - 160 -> 16KB
    pipePtr->InitBuffer(queKv, USE_QUEUE_NUM, kvLtUbSize);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::CopyFromKvCache(uint32_t pageSid,
                                                                           uint32_t pageNum,
                                                                           uint32_t taskId)
{
    // datacopy pageSid
    uint32_t headId = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].headId;
    uint32_t taskOffset = taskId * this->blockHeight * this->xDim3;

    uint32_t batchId = computeTaskInfo[taskId].batchId;
    uint32_t totalPageNum = computeTaskInfo[taksId].pageNum;
    uint32_t lastPageIdx - pageOffsetGt.GetValue(batchId) - 1;

    for (uint32_t i = 0; i < pageNum; i++) {
        uint32_t page_idx = pageIdsGt.GetValue(pageSid + i); // [page_num, 2, page_size, num_head, head_dim]
        // [pageIdx, 0, pageSize, headId, head_dim]
        uint32_t offsetK = page_idx * CONST_2 * pageSize * this->xDim2 * this->xDim3 + \
                           headId * this->xDim3;
        
        // [pageIdx, 1, pageSize, headId, head_dim]
        uint32_t offsetV = page_idx * CONST_2 * pageSize * this->xDim2 * this->xDim3 + \ 
                           pageSize * this->xDim2 * this->xDim3 + \
                           headId * this->xDim3;
        uint32_t dstOffset = taskOffset + pageSize * i * this->xDim3;

        if (lastPageLenGt.GetValue(batchId) > 0 && (i + pageSid) == lastPageIdx) {
            CopySeqFromGT(lastPageLenGt.GetValue(batchId), kvCacheGt[offsetK], midkGt[dstOffset]);
            CopySeqFromGT(lastPageLenGt.GetValue(batchId), kvCacheGt[offsetV], midvGt[dstOffset]);
        } else{
            CopySeqFromGT(pageSize, kvCacheGt[offsetK], midkGt[dstOffset]);
            CopySeqFromGT(pageSize, kvCacheGt[offsetV], midvGt[dstOffset]);
        }
    }
    computeTaskInfo[taskId].kOffset = taskOffset;
    computeTaskInfo[taskId].vOffset = taskOffset;
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::CopySeqFromGT(uint32_t seqLen,
                                                                         GlobalTensor<qType>& srcGt,
                                                                         GlobalTensor<qType>& dstGt)
{
    auto kvLt = queKv.template AllocTensor<qType>();

    uint16_t blockLen = this->xDim3 * sizeof(qtype) / DATA_ALIGN_BYTES;
    // 前一个数据尾和后一个数据头的间隔 (num_head - 1) * head_dim
    uint16_t srcGap = (this->xDim2 - 1) * this->xDim3 * sizeof(qtype) / DATA_ALIGN_BYTES;
    uint16_t totalBlockCnt = seqLen;
    uint16_t maxBlockCnt = kvLtUbSize / this->xDim3 / sizeof(qtype);
    uint16_t dstGap = (this->blockHeight - pageSize) * sizeof(qtype) / DATA_ALIGN_BYTES;
    uint32_t copyedCnt = 0;
    while(totalBlockCnt > 0) {
        // Copy K from kvCache->Lt
        uint16_t blockCnt = totalBlockCnt > maxBlockCnt ? maxBlockCnt : totalBlockCnt;
        DataCopyParams copyInK(blockCnt, blockLen, srcGap, 0);
        pipe_barrier(PIPE_ALL);

        DataCopy(kvLt, srcGt[copyedCnt * this->xDim2 * this->xDim3], copyInK);
        queKv.EnQue(kvLt);
        auto newKvLt = queKv.DeQue<qType>();

        // Copy Lt-> workspace
        DataCopyParams copyOut(blockCnt, blockLen, 0, 0);
        DataCopy(dstGt[copyedCnt * this->xDim3], newKvLt, blockCnt * this->xDim3);
        copyedCnt += blockCnt;
        totalBlockCnt -= blockCnt;
    }
    queKv.template FreeTensor(kvLt);
} 

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::CopyFromKvInputCache(uint32_t pageSid,
                                                                                uint32_t pageNum,
                                                                                uint32_t cacheLen,
                                                                                uint32_t candLen)
{
    // datacopy pageSid
    uint32_t taskOffset = taskId * this->this->blockHeight * this->xDim3;
    uint32_t batchId = computeTaskInfo[taskId].batchId;
    uint32_t totalPageNum = computeTaskInfo[taskId].pageNum;
    for (uint32_t i = 0; i < pageNum; i++) {
        uint32_t page_idx = pageIdsGt.GetValue(pageSid + i); // [page_num, 2, page_size, num_head, head_dim]
        // page_offset
        uint32_t offsetK = page_idx * CONST_2 * pageSize * this->xDim2 * this->xDim3 + \
                           computeTaskInfo[taskId].headId * this->xDim3;
        uint32_t offsetV = page_idx * CONST_2 * pageSize * this->xDim2 * this->xDim3 + \
                           pageSize * this->xDim2 * this->xDim3 + \
                           computeTaskInfo[taskId].headId * this->xDim3;

        uint32_t dstOffset = taskOffset + pageSize * i * this->xDim3;

        if (lastPageLenGt.GetValue(batchId) > 0 && (i + pageSid) == lastPageIdx) {
            CopySeqFromGT(lastPageLenGt.GetValue(batchId), kvCacheGt[offsetK], midkGt[dstOffset]);
            CopySeqFromGT(lastPageLenGt.GetValue(batchId), kvCacheGt[offsetV], midvGt[dstOffset]);
        } else{
            CopySeqFromGT(pageSize, kvCacheGt[offsetK], midkGt[dstOffset]);
            CopySeqFromGT(pageSize, kvCacheGt[offsetV], midvGt[dstOffset]);
        }
    }
    // copy kv from input 偏移newhistorylen
    uint32_t offset = this->computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum + \
                      this->computeTaskInfo[taskId].actualNewHistLen * this->headNum * this->headDim + \
                      this->computeTaskInfo[taskId].headId * this->headDim;
    CopySeqFromGT(candLen, this->kGt[offset], midkGt[taskOffset + cacheLen * this->xDim3]);
    CopySeqFromGT(candLen, this->vGt[offset], midvGt[taskOffset + cacheLen * this->xDim3]);

    computeTaskInfo[taskId].kOffset = taskOffset;
    computeTaskInfo[taskId].vOffset = taskOffset;
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::FetchKvMayFromCache(uint32_t taskId) //page size需要能被blockHeight整除
{
    auto batchId = computeTaskInfo[taskId].batchId; // 当前seqlen计算的长度
    auto computelen = computeTaskInfo[taskId].computeBSeqLen;
    auto seqLenStart = computeTaskInfo[taskId].kSeqId * this->blockHeight
    auto seqLenEnd = seqLenStart + computeLen - 1;
    uint32_t pageNum = this->blockHeight / pageSize;
    if (seqLenEnd <= computeTaskInfo[taskId].actualHistLen) { // kv cache
        int32_t pageSid = seqLenStart / page_size + pageOffsetGt[batchId];
        CopyFromKvCache(pageSid, blockHeight / pageSize, taskId);
    } else if (seqLenStart >= computeTaskInfo[taskId].actualHistLen) {
        // 从inputkv里拷贝
        // todo 计算startids
        uint32_t taskOffset = taskId * this->blockHeight * this->headDim;
        uint32_t offset = this->computeTaskInfo[taskId].batchOffset * this->headDim * this->headNum + \
                          seqLenStart * this->headNum * this->headDim + \
                          this->computeTaskInfo[taskId].headId * this->headDim;
        CopySeqFromGT(computeLen, this->kGt[offset], midkGt[taskOffset]);
        CopySeqFromGT(computeLen, this->vGt[offset], midvGt[taskOffset]);
        computeTaskInfo[taskId].vOffset = taskOffset;
        computeTaskInfo[taskId].kOffset = taskOffset;
    } else {
        // inputkv 拷贝长度
        int32_t pageSid = seqLenStart / pageSize + pageOffsetGt.GetValue(batchId);
        int32_t pageNum = (computeTaskInfo[taskId].actualHistLen - seqLenStart) / pageSize + 1;
        int32_t candLen = seqLenStart + computeLen - computeTaskInfo[taskId].actualHistLen;
        CopyFromKvInputCache(taskId, pageSid, pageNum, computeTaskInfo[taskId].actualHistLen - seqLenStart, candLen);
    }
    pipe_barrier(PIPE_ALL);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::ComputeSvMatmul(uint32_t taskId)
{
    int isAtomic = 1;
    if (computeTaskInfo[taskId].kSeqId == 0) {
        isAtomic = 0;
    }

    this->DoSvMatmulImpl(computeTaskInfo[taskId].kOffset, taskId, computeTaskInfo[taskId].transTaskId, isAtomic,
                         computeTaskInfo[taskId].computeASeqLen, this->headDim, computeTaskInfo[taskId].computeBSeqLen,
                         this->midkGt);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::ComputeQkMatmul(uint32_t taskId)
{
    this->DoQkMatmulImpl(computeTaskInfo[taskId].ioOffset, computeTaskInfo[taskId].vOffset, taskId,
                         computeTaskInfo[taskId].computeASeqLen, computeTaskInfo[taskId].computeBSeqLen, this->headDim,
                         this->midvGt);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::ComputeVecScore(uint32_t taskId)
{
    int64_t biasOffset = computeTaskInfo[taskId].batchId * this->headNum * this->maxSeqLen * this->maxSeqLen + \
        computeTaskInfo[taskId].headId * this->maxSeqLen * this->maxSeqLen + \
        computeTaskInfo[taskId].qSeqId * this->maxSeqLen * this->blockHeight + \
        computeTaskInfo[taskId].kSeqId * this->blockHeight;

    int64_t maskOffset = biasOffset;

    this->VecScoreImpl(taskId, biasOffset, maskOffset, computeTaskInfo[taskId].scale,
                       computeTaskInfo[taskId].causalMask, computeTaskInfo[taskId].computeASeqLen,
                       computeTaskInfo[taskId].computeBSeqLen);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::TransResult(uint32_t transtaskId)
{
    this->DoTransSvImpl(transtaskId, trasnTaskInfo[transtaskId].ioOffset, trasnTaskInfo[transtaskId].computeASeqLen);
}

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::ComputeAllBlock()
{
    GetTaskInfo(this->sBlkId);

    uint32_t taskId = 0;
    uint32_t transtaskId = 0;

    uint32_t currentTaskId = 0;
    uint32_t preTaskId = 0;
    uint32_t prePreTaskId = 0;
    uint32_t nextTaskId = 0;

    for (auto blkId = this->sBlkId; blkId < this->eBlkId; blkId++) {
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
            pipe_barrier(PIPE_ALL);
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

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::FillTaskInfo(uint32_t batchId, uint32_t headId,
                                                                         int64_t seqGlobalOffset, uint32_t taskId)
{
    if (batchId >= this->batchSize) {
        return;
    }

    taskId = taskId % COMPUTE_PIPE_NUM;

    auto nextBatchSeqOffset = this->seqOffsetsGt.GetValue(batchId + 1);
    auto currentBatchSeqOffset = this->seqOffsetsGt.GetValue(batchId);
    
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
    computeTaskInfo[taskId].actualSeqLenK = seqkGt.GetValue(batchId + 1) - seqkGt.GetValue(batchId);
    computeTaskInfo[taskId].actualHistLen = compputeTaskInfo[taskId].actualSeqLenK - candGt.GetValue(batchId);
    computeTaskInfo[taskId].actualNewHistLen = computeTaskInfo[taskId].actualSeqLen - candGt.GetValue(batchId);
    computeTaskInfo[taskId].pageNum = pageOffsetGt.GetValue(batchId + 1) - pageOffsetGt.GetValue(batchId);
}

template <typename qType, typename oType>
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
        FillTaskInfo(batchId, headId, seqGlobalOffset, taskId);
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

template <typename qType, typename oType>
__aicore__ inline void HstuDenseForwardPagedKernel<qType>::GetTaskInfo(uint32_t sBlkId)
{
    uint32_t offsetOfBlk = 0;
    int64_t offsetOfSeq = 0;
    int64_t seqGlobalOffset = 0;

    for (auto index = 0; index < this->batchSize * this->headNum; index++) {
        uint32_t batchId = index / this->headNum;
        uint32_t headId = index % this->headNum;

        uint32_t batchSeqSize = this->seqOffsetsGt.GetValue(batchId + 1) - this->seqOffsets.GetValue(batchId);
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