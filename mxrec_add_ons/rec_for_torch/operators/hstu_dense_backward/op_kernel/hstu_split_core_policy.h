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

#ifndef MXREC_HSTU_SPLIT_CORE_POLICY_H
#define MXREC_HSTU_SPLIT_CORE_POLICY_H

namespace {
template <typename T>
__aicore__ inline T CeilDiv(T dividend, T divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

class BlockTaskAssign {
public:
    __aicore__ inline BlockTaskAssign(uint32_t *seqOffsets, uint32_t coreNum, uint32_t blockLen, uint32_t batchSize, uint32_t headNum, GlobalTensor<int64_t> &taskBlockIdGt)
    {
        this->seqOffsets = seqOffsets;
        this->coreNum = coreNum;
        this->blockLen = blockLen;
        this->batchSize = batchSize;
        this->headNum = headNum;
        this->taskBlockIdGt = taskBlockIdGt;

        this->bxn = batchSize * headNum;
    }

    __aicore__ inline void Compute(bool isCol)
    {
        std::vector<int64_t> blockNumber(bxn, 0);
        int64_t totalTaskNumber = 0;
        for (auto batchId = 0; batchId < batchSize; batchId++) {
            auto batchBlockSize = this->seqOffsets[batchId + 1] - this->seqOffsets[batchId];
            int64_t blk = CeilDiv(batchBlockSize, blockLen);
            int64_t batchOffset = batchId * headNum;
            for (auto headId = 0; headId < headNum; headId++) {
                blockNumber[batchOffset + headId] = blk;
            }
            totalTaskNumber += blk * blk;
        }
        int64_t eachCoreTaskNumLimit = CeilDiv(totalTaskNumber, this->coreNum);

        uint32_t batchId = 0;
        uint32_t batchTaskNum = blockNumber[batchId];
        uint32_t processBlockNum = 0;

        uint32_t start = isCol * 2 * this->coreNum;
        uint32_t end = start + this->coreNum;
        for (int i = 0; i < this->coreNum && batchId < bxn; i++) {
            int64_t workLoads = 0;
            taskBlockIdGt.SetValue(start + i, processBlockNum);

            while (workLoads < eachCoreTaskNumLimit) {
                workLoads += batchTaskNum;
                processBlockNum++;
                blockNumber[batchId]--;
                if (blockNumber[batchId] == 0 && batchId + 1 >= bxn) {
                    batchId++;
                    break;
                }
                if (blockNumber[batchId] == 0) {
                    batchId++;
                    batchTaskNum = blockNumber[batchId];
                }
            }

            taskBlockIdGt.SetValue(end + i, processBlockNum);
        }
    }

    __aicore__ inline void ComputeCausal(bool isCol)
    {
        int64_t totalTaskNumber = 0;
        std::vector<int64_t> blockNumber(bxn, 0);
        for (auto batchId = 0; batchId < batchSize; batchId++) {
            auto batchBlockSize = this->seqOffsets[batchId + 1] - this->seqOffsets[batchId];
            int64_t blk = CeilDiv(batchBlockSize, blockLen);
            int64_t batchOffset = batchId * headNum;
            for (auto headId = 0; headId < headNum; headId++) {
                blockNumber[batchOffset + headId] = blk;
            }
            totalTaskNumber += blk * (blk + 1) / 2;
        }
        int64_t eachCoreTaskNumLimit = CeilDiv(totalTaskNumber, this->coreNum);

        uint32_t batchId = 0;
        uint32_t processBlockNum = 0;
        uint32_t taskNum = isCol ? blockNumber[0] : 1;

        uint32_t start = isCol * 2 * this->coreNum;
        uint32_t end = start + this->coreNum;
        for (int i = 0; i < this->coreNum && batchId < bxn; i++) {
            int64_t workLoads = 0;
            taskBlockIdGt.SetValue(start + i, processBlockNum);

            while (workLoads < eachCoreTaskNumLimit) {
                workLoads += taskNum;
                taskNum = isCol ? taskNum - 1 : taskNum + 1;
                processBlockNum++;
                blockNumber[batchId]--;
                if (blockNumber[batchId] == 0 && batchId + 1 >= bxn) {
                    batchId++;
                    break;
                }
                if (blockNumber[batchId] == 0) {
                    batchId++;
                    taskNum = isCol ? blockNumber[batchId] : 1;
                }
            }

            taskBlockIdGt.SetValue(end + i, processBlockNum);
        }
    }

private:
    uint32_t *seqOffsets = nullptr;
    uint32_t coreNum = 0;
    uint32_t blockLen = 0;
    uint32_t batchSize = 0;
    uint32_t headNum = 0;

    uint32_t bxn;
    GlobalTensor<int64_t> taskBlockIdGt;
};
} // namespace
#endif  // MXREC_HSTU_SPLIT_CORE_POLICY_H
