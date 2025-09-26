/*
Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#ifndef HSTU_SPLIT_CORE_POLICY_H
#define HSTU_SPLIT_CORE_POLICY_H

#include <unistd.h>
#include <cstdint>

#include "kernel_log.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "hstu_common_const.h"

using namespace AscendC;

namespace HstuDenseForward {
template <typename T>
__aicore__ inline T CeilDiv(T dividend, T divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

template <typename oType>
class BlockTaskAssign {
public:
    __aicore__ inline BlockTaskAssign(CausalMaskT maskType,
                                      uint32_t coreNum,
                                      int64_t blockLen,
                                      int64_t batchSize,
                                      int64_t headNum,
                                      int64_t tgsize,
                                      GlobalTensor<oType>& seqOffsetsGt,
                                      GlobalTensor<oType>& numContextGt,
                                      GlobalTensor<oType>& numTargetGt)
    {
        this->maskType = maskType;
        this->coreNum = coreNum;
        this->blockLen = blockLen;
        this->batchSize = batchSize;
        this->headNum = headNum;
        this->tgsize = tgsize;
        this->seqOffsetsGt = seqOffsetsGt;
        this->numContextGt = numContextGt;
        this->numTargetGt = numTargetGt;

        this->bxn = batchSize * headNum;
    }

    __aicore__ inline void Compute(int* result, int coreId)
    {
        // 计算总任务量
        uint32_t totalTaskNum = 0;
        for (auto batchId = 0; batchId < batchSize; batchId++) {
            int64_t seqlen = seqOffsetsGt.GetValue(batchId + 1) - seqOffsetsGt.GetValue(batchId);
            int64_t numBlk = CeilDiv(seqlen, blockLen);
            int64_t numCtx = numContextGt.GetValue(batchId);
            int64_t numTg = numTargetGt.GetValue(batchId);

            uint32_t seqTaskNum = ComputeSeqTaskNum(seqlen, numBlk, numCtx, numTg);
            totalTaskNum += headNum * seqTaskNum;

            // blockNumberGt 前batchSize x headNum (bxn)个位置记录每个batch每个head的block数
            for (auto headId = 0; headId < headNum; headId++) {
                blockNumber[batchId * headNum + headId] = numBlk;
            }
        }
        int64_t eachCoreTaskNumLimit = CeilDiv(totalTaskNum, this->coreNum);

        // 为指定核心分配任务
        uint32_t batchId = 0;
        uint32_t processedBlocks = 0;
        bool initFlag = false;
        uint32_t currentTaskNum = Get1stQBlockTaskNum(batchId, initFlag);
        
        for (uint32_t core = 0; core < coreId && batchId < bxn; core++) {
            processedBlocks += AssignQBlocksToCore(batchId, currentTaskNum, initFlag, eachCoreTaskNumLimit);
        }
        
        // 记录当前core的Q block范围
        result[0] = processedBlocks;
        
        // 计算当前core的Q block范围
        processedBlocks += AssignQBlocksToCore(batchId, currentTaskNum, initFlag, eachCoreTaskNumLimit);
        
        result[1] = processedBlocks;
    }

private:
    __aicore__ inline uint32_t AssignQBlocksToCore(uint32_t& batchId, 
                                                   uint32_t& currentTaskNum, 
                                                   bool& initFlag, 
                                                   uint32_t taskLimit)
    {
        // 如果没有更多Q block可分配，直接返回0
        if (blockNumber[batchId] == 0) {
            return 0;
        }
        
        uint32_t assignedQBlocks = 0;
        uint32_t workload = 0;
        
        while (workload < taskLimit && batchId < bxn) {
            workload += currentTaskNum;
            assignedQBlocks++;
            currentTaskNum = GetNextQBlockTaskNum(currentTaskNum, initFlag);
            
            // 移动到下一个batch
            blockNumber[batchId]--;
            if (blockNumber[batchId] == 0) {
                batchId++;
                currentTaskNum = Get1stQBlockTaskNum(batchId, initFlag);
            }
        }
        return assignedQBlocks;
    }

    __aicore__ inline uint32_t ComputeSeqTaskNum(int64_t seqlen, int64_t numBlk, int64_t numCtx, int64_t numTg)
    {
        uint32_t seqTaskNum;
        if (maskType == CausalMaskT::MASK_TRIL) {
            seqTaskNum = numBlk * (numBlk + 1) / 2;
            if (numCtx > 0) {
                seqTaskNum += CeilDiv(seqlen - numTg, blockLen) - 1;  // -1避免重复计算
            }
        } else {
            seqTaskNum = numBlk * numBlk;
        }
        return seqTaskNum;
    }

    __aicore__ inline uint32_t Get1stQBlockTaskNum(int64_t batchId, bool& initFlag)
    {
        initFlag = true;
        if (batchId >= bxn) {
            return 0;
        }
        // 得到batch的第一个Q block对应的计算量
        if (maskType == CausalMaskT::MASK_TRIL) {
            uint32_t taskNum = 1;
            int64_t batch = batchId / headNum;
            int64_t numCtx = numContextGt.GetValue(batch);
            int64_t numTg = numTargetGt.GetValue(batch);
            if (numCtx > 0) {
                int64_t seqlen = seqOffsetsGt.GetValue(batch + 1) - seqOffsetsGt.GetValue(batch);
                taskNum = CeilDiv(seqlen - numTg, blockLen);
            }
            return taskNum;
        } else {
            return blockNumber[batchId];
        }
    }

    __aicore__ inline uint32_t GetNextQBlockTaskNum(uint32_t taskNum, bool& initFlag)
    {
        if (maskType != CausalMaskT::MASK_TRIL) {
            return taskNum;
        }
        if (initFlag) {
            initFlag = false;
            taskNum = 1;
        }
        return taskNum + 1;
    }

    CausalMaskT maskType;
    uint32_t coreNum;
    int64_t blockLen;
    int64_t batchSize;
    int64_t headNum;
    int64_t tgsize;
    uint32_t bxn;  // 总序列数

    GlobalTensor<oType> seqOffsetsGt;
    GlobalTensor<oType> numContextGt;
    GlobalTensor<oType> numTargetGt;
    uint8_t blockNumber[MAX_BATCH_SIZE * MAX_HEAD_NUM] = {0};
};
}  // namespace HstuDenseForward
#endif