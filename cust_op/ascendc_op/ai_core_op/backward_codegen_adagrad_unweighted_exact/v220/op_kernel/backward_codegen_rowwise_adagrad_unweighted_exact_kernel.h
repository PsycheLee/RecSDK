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
    if (GetBlockIdx() != 100) { \
        printf("[KERNEL][INFO][%d] " fmt "\n", __LINE__, ##__VA_ARGS__); \
    } \
} while (0)




// ✅ 通用版本：支持 LocalTensor / GlobalTensor，且兼容 Ascend C 字符串
template <typename TensorType>
__aicore__ inline void MyDumpTensor(
    const TensorType& tensor,
    uint32_t num_elements,
    const __gm__ char* desc = nullptr  // 关键：用 __gm__ char*
) {
    int64_t actual_size = static_cast<int64_t>(tensor.GetSize());
    if (actual_size == 0 || num_elements == 0) return;

    uint32_t print_count = static_cast<uint32_t>(
        num_elements > actual_size ? actual_size : num_elements
    );
    
    constexpr uint32_t ELEMENTS_PER_LINE = 32;
    uint32_t num_lines = (print_count + ELEMENTS_PER_LINE - 1) / ELEMENTS_PER_LINE;
    KERNEL_LOG_INFO("num_elements %d, actual_size %d, print_count %d, num_lines %d, %p", num_elements, actual_size, print_count, num_lines, tensor.GetPhyAddr());
    for (uint32_t line = 0; line < num_lines; ++line) {
        uint32_t start_idx = line * ELEMENTS_PER_LINE;
        uint32_t count = min(ELEMENTS_PER_LINE, print_count - start_idx);

        // 打印描述（如果 desc 非空）
        if (desc != nullptr) {
            printf("[%s %d/%d] ", desc, start_idx, count);
        } else {
            printf("[%d/%d] ", start_idx, count);
        }

        for (uint32_t t = 0; t < count; ++t) {
            auto val = tensor.GetValue(start_idx + t);

            if constexpr (std::is_same_v<decltype(val), float>) {
                printf("%f", static_cast<float>(val));
            } else if constexpr (std::is_same_v<decltype(val), half>) {
                printf("%f", static_cast<float>(val));
            } else if constexpr (std::is_integral_v<decltype(val)>) {
                printf("%d", static_cast<int>(val));
            } else {
                printf("%f", static_cast<float>(val)); // fallback
            }

            if (t != count - 1) {
                printf(", ");
            }
        }
        printf("\n");
    }
}

// template <typename T>
// __aicore__ inline void MyDumpTensor(
//     const GlobalTensor<T>& tensor,
//     uint32_t num_elements,
//     const char* desc = ""
// ) {
//     MyDumpTensor(tensor.GetData(), num_elements, 0, desc);
// }


// 安全地 Dump Tensor，仅在 blockIdx == 0 时生效，避免多核日志混乱
#define KERNEL_DUMP_TENSOR(...) do { \
    if (GetBlockIdx() != 100) { \
        MyDumpTensor(__VA_ARGS__); \
    } \
} while (0)


using namespace AscendC;
using namespace BackwardCodegenUnweightedExact;

namespace BackwardCodegenRowwiseAdagradUnweightedExact {


class BackwardCodegenRowwiseAdagradUnweightedExactKernel : public BackwardCodegenUnweightedExactKernel {
public:
    __aicore__ inline BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}
    __aicore__ inline ~BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}

    __aicore__ inline int64_t min_int64(int64_t a, int64_t b) {
        return (a < b) ? a : b;
    }
    
    // 为rowwise adagrad添加专用的momentum队列
    TQue<TPosition::VECOUT, 1> queMomentum; 
    
    __aicore__ inline void InitAddr(Args& args, BackwardCodegenAdagradUnweightedExactTilingData& tilingData)
    {
        // ADDR
        gradOutput = args.gradOutput;
        devWeights = args.devWeights;
        weightsPlacements = args.weightsPlacements;
        weightsOffsets = args.weightsOffsets;
        dOffsets = args.dOffsets;
        hashSizeCumsum = args.hashSizeCumsum;
        indices = args.indices;
        hashIndices = args.hashIndices;
        offsets = args.offsets;
        momentum1Dev = args.momentum1Dev;
        workspace = args.workspace;

        out = args.out;
        momentum1DevOut = args.momentum1DevOut;
        weightsDevOut = args.weightsDevOut;

        gradOutputDim0 = tilingData.gradOutputDim0;
        gradOutputDim1 = tilingData.gradOutputDim1;
        devWeightsDim0 = tilingData.devWeightsDim0;
        weightsOffsetsDim0 = tilingData.weightsOffsetsDim0;
        dOffsetsDim0 = tilingData.dOffsetsDim0;
        indicesDim0 = tilingData.indicesDim0;
        offsetsDim0 = tilingData.offsetsDim0;
        outDim0 = tilingData.outDim0;
        maxD = tilingData.maxD;
        enableHash = tilingData.enableHash;
        momentumDim0 = tilingData.momentumDim0;
    }
    
    __aicore__ inline void InitPipe()
    {
        // 调用父类的InitPipe方法初始化基本队列
        BackwardCodegenUnweightedExactKernel::InitPipe();
        
        // 为rowwise adagrad初始化专用的momentum队列
        // 注意：rowwise adagrad中momentum只需要number_embedding大小，而不是number_embedding*dim
        pipe.InitBuffer(queMomentum, 1, this->maxD * sizeof(float));
    }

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
        // 新增：用于 reduction 的临时 buffer（标量）
        
        TQue<TPosition::VECIN, 1> queReduction;
        TQue<TPosition::VECIN, 1> queGradSq;
        pipe.InitBuffer(queReduction, 1, sizeof(float)); // 只需 1 个 float
        pipe.InitBuffer(queGradSq, 1, this->maxD * sizeof(float)); // 只需 maxD 个 float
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
            KERNEL_DUMP_TENSOR(momentum1DevGT, 50 * 128, "momentum1DevGT");
            
            // KERNEL_DUMP_TENSOR(momentum1DevGT, 1, info.)
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                // 对于rowwise adagrad，momentum只需要拷贝一个值（每个embedding一行一个momentum值）
                // 而不是拷贝整个embedDim长度的数据
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisOutOffset],
                         1);  // 只拷贝一个元素
            }
            queIn.EnQue(inputLt);
            
            KERNEL_LOG_INFO("Copied data to input queue this->maxD %ld", this->maxD);

            LocalTensor<float> newInputLt = queIn.DeQue<float>();
            LocalTensor<float> outLt = queOut.AllocTensor<float>();




           for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                int64_t embedDim = theArgs.embedDim;


                KERNEL_DUMP_TENSOR(outLt[thisGradIndex], 8, "outLt[thisGradIndex]");
                KERNEL_DUMP_TENSOR(outLt[thisMomentIndex], 8, "outLt[thisMomentIndex]");

                KERNEL_LOG_INFO("Processing row %ld with embedDim=%ld", i, embedDim);
                KERNEL_LOG_INFO("thisGradIndex=%ld, thisMomentIndex=%ld", thisGradIndex, thisMomentIndex);

                // Step 1: 计算 grad^2
                LocalTensor<float> gradSq = queGradSq.AllocTensor<float>();
                Mul(gradSq, newInputLt[thisGradIndex], newInputLt[thisGradIndex], embedDim);

                KERNEL_LOG_INFO("After computing gradSq for index %ld:", thisGradIndex);

                // GlobalTensor 继续用 KERNEL_DUMP_TENSOR
                KERNEL_DUMP_TENSOR(outLt[thisGradIndex], 8, "outLt[thisGradIndex] (after gradSq)");
                KERNEL_DUMP_TENSOR(outLt[thisMomentIndex], 8, "outLt[thisMomentIndex] (after gradSq)");

                // Step 2: ReduceSum(grad^2) -> scalar
                LocalTensor<float> sumSqTensor = queReduction.AllocTensor<float>();
                uint32_t srcShape[2] = {1, static_cast<uint32_t>(embedDim)};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(
                    sumSqTensor, gradSq, srcShape, false);
                float sum_sq = sumSqTensor.GetValue(0);
                float mean_sq = sum_sq / static_cast<float>(embedDim);
                
                // 获取当前embedding对应的momentum值
                float current_momentum = newInputLt.GetValue(thisMomentIndex);
                float new_momentum = current_momentum + mean_sq;  // rowwise更新公式
                
                float adaptive_lr = learning_rate / (sqrt(new_momentum) + eps);
                KERNEL_LOG_INFO("sum_sq=%f, mean_sq=%f, current_momentum=%f, new_momentum=%f, adaptive_lr=%f", 
                                sum_sq, mean_sq, current_momentum, new_momentum, adaptive_lr);

                // Step 3: 计算 delta = -adaptive_lr * grad
                Muls(outLt[thisGradIndex], newInputLt[thisGradIndex], -adaptive_lr, embedDim);
                KERNEL_LOG_INFO("After computing delta for index %ld:", thisGradIndex);
                KERNEL_DUMP_TENSOR(outLt[thisGradIndex], 8, "outLt[thisGradIndex] (after delta)");
                KERNEL_DUMP_TENSOR(outLt[thisMomentIndex], 8, "outLt[thisMomentIndex] (after delta)");

                // Step 4: 更新 momentum = old_momentum + mean_sq
                // 对于rowwise adagrad，只需要更新一个值
                outLt.SetValue(thisMomentIndex, new_momentum);
                KERNEL_LOG_INFO("After updating momentum for index %ld:", thisMomentIndex);
                KERNEL_DUMP_TENSOR(outLt[thisGradIndex], 8, "outLt[thisGradIndex] (after momentum)");
                KERNEL_DUMP_TENSOR(outLt[thisMomentIndex], 8, "outLt[thisMomentIndex] (after momentum)");

                // 释放临时 tensor
                queGradSq.FreeTensor(gradSq);
                queReduction.FreeTensor(sumSqTensor);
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
                // 对于rowwise adagrad，只需要拷贝一个momentum值
                DataCopy(momentum1DevOutGT[theArgs.thisOutOffset], newOutLt[thisMomentIndex], 1);  // 只拷贝一个元素
            }
            SetAtomicNone();
            queOut.FreeTensor(newOutLt);
            
            KERNEL_LOG_INFO("Completed tensor operations for this batch");
        }
        
        KERNEL_LOG_INFO("Exit UpdateEmbedRowwiseAda");
    }

    __aicore__ inline void InitTensor()
    {
        // tensor
        gradOutputGT.SetGlobalBuffer((__gm__ float*)gradOutput, gradOutputDim0 * gradOutputDim1);
        devWeightsGT.SetGlobalBuffer((__gm__ float*)devWeights, devWeightsDim0);
        momentum1DevGT.SetGlobalBuffer((__gm__ float*)momentum1Dev, outDim0);

        outGT.SetGlobalBuffer((__gm__ float*)out, outDim0);  // InitGlobalMemory
        momentum1DevOutGT.SetGlobalBuffer((__gm__ float*)momentum1DevOut, momentumDim0);
        weightsDevOutGT.SetGlobalBuffer((__gm__ float*)weightsDevOut, outDim0);
        hashSizeCumsumGT.SetGlobalBuffer((__gm__ int64_t*)hashSizeCumsum, weightsOffsetsDim0 + 1);

        totalHashSize = hashSizeCumsumGT.GetValue(weightsOffsetsDim0);
        workspaceGT.SetGlobalBuffer((__gm__ int8_t*)workspace, totalHashSize);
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


    int64_t momentumDim0;
};
}  // namespace BackwardCodegenRowwiseAdagradUnweightedExact
#endif