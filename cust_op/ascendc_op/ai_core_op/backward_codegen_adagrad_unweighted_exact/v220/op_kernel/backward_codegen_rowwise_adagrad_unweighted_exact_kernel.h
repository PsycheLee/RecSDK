/**
 * @file backward_codegen_rowwise_adagrad_unweighted_exact_kernel.h
 *
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef BACKWARD_CODEGEN_ROWWISE_ADAGRAD_UNWEIGHTED_EXACT_KERNEL_H
#define BACKWARD_CODEGEN_ROWWISE_ADAGRAD_UNWEIGHTED_EXACT_KERNEL_H

#include "kernel_operator.h"
#include "backward_codegen_unweighted_exact_kernel.h"

// 自定义日志宏，用于Kernel层调试，只在GetBlockIdx()为0时打印日志
#define KERNEL_LOG_INFO(fmt, ...) do { \
    if (GetBlockIdx() == 0) { \
        printf("[KERNEL][INFO][%s:%d] " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define KERNEL_LOG_ERROR(fmt, ...) do { \
    if (GetBlockIdx() == 0) { \
        printf("[KERNEL][ERROR][%s:%d] " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

using namespace AscendC;
using namespace BackwardCodegenUnweightedExact;

namespace BackwardCodegenRowwiseAdagradUnweightedExact {

struct UpdateArgs {
    int64_t embedDim;
    int64_t thisOutOffset;
};

class BackwardCodegenRowwiseAdagradUnweightedExactKernel : public BackwardCodegenUnweightedExactKernel {
public:
    __aicore__ inline BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}
    __aicore__ inline ~BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}

    __aicore__ inline void UpdateEmbedRowwiseAda()
    {
        KERNEL_LOG_INFO("Enter UpdateEmbedRowwiseAda");
        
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

        KERNEL_LOG_INFO("thisTableLen=%ld, thisTableOffset=%ld", thisTableLen, thisTableOffset);

        int64_t tableIndex = 0;
        for (int64_t i = weightsOffsetsDim0; i >= 0; i--) {
            if (thisTableOffset >= hashSizeCumsumGT.GetValue(i)) {
                tableIndex = i;
                break;
            }
        }

        KERNEL_LOG_INFO("tableIndex=%ld", tableIndex);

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
        
        KERNEL_LOG_INFO("Start processing loop, total=%ld, indicesNumOneBlock=%d", total, indicesNumOneBlock);
        
        // 初始化用于rowSumSquares的专用队列
        TQue<TPosition::VECOUT, 1> queRowSumSquares;
        pipe.InitBuffer(queRowSumSquares, 1, maxD * sizeof(float));
        
        int loopCount = 0;
        while (remain > 0) {
            KERNEL_LOG_INFO("Loop iteration %d, remain=%ld", loopCount, remain);
            loopCount++;
            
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
            
            KERNEL_LOG_INFO("Processed indices, thisLen=%ld", thisLen);

            if (thisLen <= 0) {
                KERNEL_LOG_INFO("No valid indices to process, skipping tensor operations");
                continue;
            }

            LocalTensor<float> inputLt = queIn.AllocTensor<float>();
            KERNEL_LOG_INFO("Allocated input tensor");
            
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisOutOffset],
                         theArgs.embedDim);
            }
            queIn.EnQue(inputLt);
            
            KERNEL_LOG_INFO("Copied data to input queue");

            LocalTensor<float> newInputLt = queIn.DeQue<float>();
            LocalTensor<float> outLt = queOut.AllocTensor<float>();
            
            KERNEL_LOG_INFO("Dequeued input tensor and allocated output tensor");

            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                
                // Rowwise Adagrad计算逻辑 - 计算整行的平方和
                KERNEL_LOG_INFO("About to allocate rowSumSquares tensor for index %ld with embedDim %ld", i, theArgs.embedDim);
                LocalTensor<float> rowSumSquares = queRowSumSquares.AllocTensor<float>();
                KERNEL_LOG_INFO("Successfully allocated rowSumSquares tensor");
                Duplicate(rowSumSquares, (float)0.0, theArgs.embedDim);
                KERNEL_LOG_INFO("Initialized rowSumSquares tensor with zeros");
                
                KERNEL_LOG_INFO("Processing index %ld, embedDim=%ld", i, theArgs.embedDim);
                
                // 计算行的平方和
                Mul<float>(outLt[thisGradIndex], newInputLt[thisGradIndex], newInputLt[thisGradIndex],
                           theArgs.embedDim);
                KERNEL_LOG_INFO("Computed square of gradients");
                Add<float>(rowSumSquares, rowSumSquares, outLt[thisGradIndex], theArgs.embedDim);
                KERNEL_LOG_INFO("Added to row sum squares");
                
                // 计算行均方值
                float scale = 1.0f / static_cast<float>(theArgs.embedDim);
                Muls<float>(rowSumSquares, rowSumSquares, scale, theArgs.embedDim);
                KERNEL_LOG_INFO("Computed mean square");
                
                // 计算基于行的自适应学习率
                Sqrt<float>(outLt[thisGradIndex], rowSumSquares, theArgs.embedDim);
                KERNEL_LOG_INFO("Computed sqrt of mean square");
                Adds<float>(outLt[thisGradIndex], outLt[thisGradIndex], eps, theArgs.embedDim);
                KERNEL_LOG_INFO("Added epsilon");
                Duplicate<float>(outLt[thisMomentIndex], learning_rate, theArgs.embedDim);
                KERNEL_LOG_INFO("Duplicated learning rate");
                Div<float>(outLt[thisGradIndex], outLt[thisMomentIndex], outLt[thisGradIndex], theArgs.embedDim);
                KERNEL_LOG_INFO("Computed adaptive learning rate");
                queRowSumSquares.FreeTensor(rowSumSquares);
                KERNEL_LOG_INFO("Freed rowSumSquares tensor");
                // 将相同的自适应学习率应用于行的所有元素
                Mul<float>(outLt[thisGradIndex], outLt[thisGradIndex], newInputLt[thisGradIndex], theArgs.embedDim);
                KERNEL_LOG_INFO("Multiplied adaptive learning rate with gradient");
                Muls<float>(outLt[thisGradIndex], outLt[thisGradIndex], -1, theArgs.embedDim);
                KERNEL_LOG_INFO("Applied negative sign");

                Mul<float>(outLt[thisMomentIndex], newInputLt[thisGradIndex], newInputLt[thisGradIndex],
                           theArgs.embedDim);
                KERNEL_LOG_INFO("Computed squared gradient for moment");
            }
            
            KERNEL_LOG_INFO("Completed computation loop");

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
            
            KERNEL_LOG_INFO("Completed tensor operations for this batch");
        }
        
        KERNEL_LOG_INFO("Exit UpdateEmbedRowwiseAda");
    }

    __aicore__ inline void Compute(Args args)
    {
        KERNEL_LOG_INFO("Enter Compute");
        
        Init(args);

        ClearGT(workspaceGT, totalHashSize);
        ClearGrad();
        pipe_barrier(PIPE_ALL);
        SyncAll();

        ComputeGrad();
        pipe_barrier(PIPE_ALL);
        SyncAll();
        
        KERNEL_LOG_INFO("Exit Compute");
    }
};
}  // namespace BackwardCodegenRowwiseAdagradUnweightedExact
#endif