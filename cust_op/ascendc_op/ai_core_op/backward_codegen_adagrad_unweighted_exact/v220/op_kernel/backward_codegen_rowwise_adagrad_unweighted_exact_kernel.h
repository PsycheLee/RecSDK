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

#ifndef BACKWARD_CODEGEN_ROWWISE_ADAGRAD_UNWEIGHTED_EXACT_KERNEL_KERNEL_FUN_H
#define BACKWARD_CODEGEN_ROWWISE_ADAGRAD_UNWEIGHTED_EXACT_KERNEL_KERNEL_FUN_H

#include <cstdint>

#include "kernel_operator.h"
#include "backward_codegen_unweighted_exact_kernel.h"

using namespace AscendC;
using namespace BackwardCodegenUnweightedExact;

namespace BackwardCodegenRowwiseAdagradUnweightedExact {

// 定义更新参数结构体
struct UpdateArgs {
    int64_t embedDim;
    int64_t thisOutOffset;
};

// 自定义日志宏，用于Kernel层调试
#define KERNEL_LOG_INFO(fmt, ...) do { \
    printf("[INFO][%s:%d][%s] " fmt "\n", __FILE__, __LINE__, __FUNCTION__, ##__VA_ARGS__); \
} while (0)

#define KERNEL_LOG_ERROR(fmt, ...) do { \
    printf("[ERROR][%s:%d][%s] " fmt "\n", __FILE__, __LINE__, __FUNCTION__, ##__VA_ARGS__); \
} while (0)

class BackwardCodegenRowwiseAdagradUnweightedExactKernel : public BackwardCodegenUnweightedExactKernel {
public:
    __aicore__ inline BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}

    __aicore__ inline void UpdateEmbedRowwiseAda()
    {
        KERNEL_LOG_INFO("UpdateEmbedRowwiseAda started");
        
        __gm__ int32_t* dOffsetsPtr = (__gm__ int32_t*)dOffsets;
        __gm__ int64_t* weightsOffsetsPtr = (__gm__ int64_t*)weightsOffsets;
        __gm__ int64_t* offsetsPtr = (__gm__ int64_t*)offsets;

        int64_t allLen = totalHashSize;
        int64_t totalTableSizeSplit = allLen % GetBlockNum();
        int64_t aCoreTableLen = allLen / GetBlockNum();

        int64_t thisTableLen = 0;
        int64_t thisTableOffset = 0;

        if (GetBlockIdx() >= totalTableSizeSplit) {
            thisTableLen = aCoreTableLen;
            thisTableOffset =
                totalTableSizeSplit * (aCoreTableLen + 1) + (GetBlockIdx() - totalTableSizeSplit) * aCoreTableLen;
        } else {
            thisTableLen = aCoreTableLen + 1;
            thisTableOffset = GetBlockIdx() * (aCoreTableLen + 1);
        }
        
        KERNEL_LOG_INFO("BlockIdx: %d, TableLen: %ld, TableOffset: %ld", GetBlockIdx(), thisTableLen, thisTableOffset);

        int64_t tableIndex = 0;
        for (int64_t i = weightsOffsetsDim0; i >= 0; i--) {
            if (thisTableOffset >= hashSizeCumsumGT.GetValue(i)) {
                tableIndex = i;
                break;
            }
        }

        int64_t total = thisTableLen;
        int64_t remain = total;
        int numOfOut = 2;
        int indicesNumOneBlock = blockLen / numOfOut / maxD;
        int outIndex = 0 * maxD;
        int outIndex1 = 1 * maxD;
        UpdateArgs updateArgs[MAX_ARGS_PIPE_LEN];
        if (indicesNumOneBlock >= MAX_ARGS_PIPE_LEN) {
            indicesNumOneBlock = MAX_ARGS_PIPE_LEN;
        }
        
        KERNEL_LOG_INFO("Processing loop started. Total: %ld, Remain: %ld", total, remain);
        
        while (remain > 0) {
            int64_t thisLen = 0;
            while (thisLen < indicesNumOneBlock && remain > 0) {
                int64_t thisIndForTotalTable = thisTableOffset + total - remain;
                remain = remain - 1;
                if (thisIndForTotalTable >= hashSizeCumsumGT.GetValue(tableIndex + 1)) {
                    tableIndex = tableIndex + 1;
                }

                if (workspaceGT.GetValue(thisIndForTotalTable) != NEED_UPDATE) {
                    continue;
                }

                int64_t thisIndForThisTable = thisIndForTotalTable - hashSizeCumsumGT.GetValue(tableIndex);
                int64_t embedDim = *(dOffsetsPtr + tableIndex + 1) - *(dOffsetsPtr + tableIndex);
                int64_t thisWeightOffset = *(weightsOffsetsPtr + tableIndex);
                int64_t thisOutOffset = thisWeightOffset + thisIndForThisTable * embedDim;

                updateArgs[thisLen].embedDim = embedDim;
                updateArgs[thisLen].thisOutOffset = thisOutOffset;

                thisLen += 1;
            }
            
            KERNEL_LOG_INFO("Inner loop completed. thisLen: %ld", thisLen);

            LocalTensor<float> inputLt = queIn.AllocTensor<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisOutOffset],
                         theArgs.embedDim);
            }
            queIn.EnQue(inputLt);

            LocalTensor<float> newInputLt = queIn.DeQue<float>();
            LocalTensor<float> outLt = queOut.AllocTensor<float>();

            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                
                // Rowwise Adagrad计算逻辑 - 计算整行的平方和
                LocalTensor<float> rowSumSquares = queOut.AllocTensor<float>();;
                Duplicate(rowSumSquares, (float)0.0, theArgs.embedDim);
                
                // 计算行的平方和
                Mul<float>(outLt[thisGradIndex], newInputLt[thisGradIndex], newInputLt[thisGradIndex],
                           theArgs.embedDim);
                Add<float>(rowSumSquares, rowSumSquares, outLt[thisGradIndex], theArgs.embedDim);
                
                // 计算行均方值
                float scale = 1.0f / static_cast<float>(theArgs.embedDim);
                Muls<float>(rowSumSquares, rowSumSquares, scale, theArgs.embedDim);
                
                // 计算基于行的自适应学习率
                Sqrt<float>(outLt[thisGradIndex], rowSumSquares, theArgs.embedDim);
                Adds<float>(outLt[thisGradIndex], outLt[thisGradIndex], eps, theArgs.embedDim);
                Duplicate<float>(outLt[thisMomentIndex], learning_rate, theArgs.embedDim);
                Div<float>(outLt[thisGradIndex], outLt[thisMomentIndex], outLt[thisGradIndex], theArgs.embedDim);
                queOut.FreeTensor(rowSumSquares);
                // 将相同的自适应学习率应用于行的所有元素
                Mul<float>(outLt[thisGradIndex], outLt[thisGradIndex], newInputLt[thisGradIndex], theArgs.embedDim);
                Muls<float>(outLt[thisGradIndex], outLt[thisGradIndex], -1, theArgs.embedDim);

                Mul<float>(outLt[thisMomentIndex], newInputLt[thisGradIndex], newInputLt[thisGradIndex],
                           theArgs.embedDim);
            }

            queOut.EnQue(outLt);
            queIn.FreeTensor(newInputLt);
            LocalTensor<float> newOutLt = queOut.DeQue<float>();
            SetAtomicAdd<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                DataCopy(weightsDevOutGT[theArgs.thisOutOffset], newOutLt[thisGradIndex], theArgs.embedDim);
                DataCopy(momentum1DevOutGT[theArgs.thisOutOffset], newOutLt[thisMomentIndex], theArgs.embedDim);
            }
            SetAtomicNone();
            queOut.FreeTensor(newOutLt);
        }
        
        KERNEL_LOG_INFO("UpdateEmbedRowwiseAda completed");
    }

    __aicore__ inline void Compute(Args args)
    {
        KERNEL_LOG_INFO("Compute started");
        Init(args);

        ClearGT(workspaceGT, totalHashSize);
        ClearGrad();
        pipe_barrier(PIPE_ALL);
        SyncAll();

        ComputeGrad();
        pipe_barrier(PIPE_ALL);
        SyncAll();
        
        KERNEL_LOG_INFO("Compute completed");
    }
};
}  // namespace BackwardCodegenRowwiseAdagradUnweightedExact
#endif