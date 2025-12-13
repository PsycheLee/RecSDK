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

// 日志开关宏定义，默认关闭日志输出
#ifndef ENABLE_ROWWISE_ADAGRAD_DEBUG_LOG
#define ENABLE_ROWWISE_ADAGRAD_DEBUG_LOG 0
#endif

// 自定义日志宏，用于Kernel层调试，只在GetBlockIdx()为0时打印日志
#if ENABLE_ROWWISE_ADAGRAD_DEBUG_LOG
#define KERNEL_LOG_INFO(fmt, ...) do { \
    if (GetBlockIdx() != 100) { \
        printf("[KERNEL%d][INFO][%s:%d] " fmt "\n", GetBlockIdx(), __FILE__, __LINE__, ##__VA_ARGS__); \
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

// 安全地 Dump Tensor，仅在 blockIdx == 0 时生效，避免多核日志混乱
#define KERNEL_DUMP_TENSOR(...) do { \
    if (GetBlockIdx() != 100) { \
        MyDumpTensor(__VA_ARGS__); \
    } \
} while (0)

#else
#define KERNEL_LOG_INFO(fmt, ...)
#define KERNEL_DUMP_TENSOR(...)
#endif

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
    
    __aicore__ inline void InitPipe()
    {
        // 调用父类的InitPipe方法初始化基本队列
        BackwardCodegenUnweightedExactKernel::InitPipe();
    }

    __aicore__ inline void UpdateEmbedRowwiseAda()
    {
        int MOMENTUM_PAD_NUM = 16;
        KERNEL_LOG_INFO("Enter UpdateEmbedRowwiseAda");
        KERNEL_DUMP_TENSOR(momentum1DevOutGT, 50, "momentum1DevOutGT");
        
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
        pipe.InitBuffer(queGradSq, 1, maxD * sizeof(float)); // 只需 maxD 个 float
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
                
                // 对于rowwise adagrad，momentum的偏移量与weights不同
                // momentum只需要number_embedding大小，而不是number_embedding*dim
                int64_t thisMomentumOffset = thisWeightOffset + thisIndForThisTable;

                updateArgs[thisLen].embedDim = embedDim;
                updateArgs[thisLen].thisOutOffset = thisOutOffset;
                updateArgs[thisLen].thisMomentumOffset = thisIndForTotalTable * MOMENTUM_PAD_NUM; // 设置动量偏移量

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
            
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                // 打印偏移量信息以便调试
                KERNEL_LOG_INFO("Copying data for index %ld: outOffset=%ld, embedDim=%ld", 
                               i, theArgs.thisOutOffset, theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisMomentumOffset], MOMENTUM_PAD_NUM);
                // 对于rowwise adagrad，momentum只需要拷贝一个值（每个embedding一行一个momentum值）
                // 而不是拷贝整个embedDim长度的数据
                KERNEL_LOG_INFO("Copying momentum for index %ld: momentumOffset=%ld", 
                               i, theArgs.thisMomentumOffset);
            }
            queIn.EnQue(inputLt);
            
            KERNEL_LOG_INFO("Copied data to input queue maxD %ld", maxD);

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
                KERNEL_LOG_INFO("Indices: thisGradIndex=%ld, thisMomentIndex=%ld", thisGradIndex, thisMomentIndex);

                // Step 1: 计算 grad^2
                LocalTensor<float> gradSq = queGradSq.AllocTensor<float>();
                KERNEL_LOG_INFO("Computing grad squared for index %ld with embedDim %ld", i, embedDim);
                Mul(gradSq, newInputLt[thisGradIndex], newInputLt[thisGradIndex], embedDim);

                KERNEL_LOG_INFO("After computing gradSq for index %ld:", i);

                // GlobalTensor 继续用 KERNEL_DUMP_TENSOR
                KERNEL_DUMP_TENSOR(outLt[thisGradIndex], 8, "outLt[thisGradIndex] (after gradSq)");
                KERNEL_DUMP_TENSOR(outLt[thisMomentIndex], 8, "outLt[thisMomentIndex] (after gradSq)");

                // Step 2: ReduceSum(grad^2) -> scalar
                LocalTensor<float> sumSqTensor = queReduction.AllocTensor<float>();
                uint32_t srcShape[2] = {1, static_cast<uint32_t>(embedDim)};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(sumSqTensor, gradSq, srcShape, false);
                float sum_sq = sumSqTensor.GetValue(0);
                float mean_sq = sum_sq / static_cast<float>(embedDim);
                
                // 获取当前embedding对应的momentum值，直接从全局内存中读取
                // 使用专门为momentum计算的偏移量
                float current_momentum = outLt.GetValue(thisMomentIndex);
                float new_momentum = current_momentum + mean_sq;  // rowwise更新公式
                
                float adaptive_lr = learning_rate / (sqrt(new_momentum) + eps);
                KERNEL_LOG_INFO("Calculated values - sum_sq=%f, mean_sq=%f, current_momentum=%f, new_momentum=%f, adaptive_lr=%f", 
                                sum_sq, mean_sq, current_momentum, new_momentum, adaptive_lr);

                // Step 3: 计算 delta = -adaptive_lr * grad
                KERNEL_LOG_INFO("Computing delta with adaptive learning rate: %f", adaptive_lr);
                Muls(outLt[thisGradIndex], newInputLt[thisGradIndex], -adaptive_lr, embedDim);
                KERNEL_LOG_INFO("After computing delta for index %ld:", i);
                KERNEL_DUMP_TENSOR(outLt[thisGradIndex], 8, "outLt[thisGradIndex] (after delta)");
                KERNEL_DUMP_TENSOR(outLt[thisMomentIndex], 8, "outLt[thisMomentIndex] (after delta)");

                // Step 4: 更新 momentum = old_momentum + mean_sq
                // 对于rowwise adagrad，只需要更新一个值
                KERNEL_LOG_INFO("Updating momentum %d from %f to %f", theArgs.thisMomentumOffset, current_momentum, new_momentum);
                outLt.SetValue(thisMomentIndex, new_momentum);
                KERNEL_LOG_INFO("After updating momentum for index %ld:", i);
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
                // int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                KERNEL_LOG_INFO("Writing back weights for index %ld: outOffset=%ld, embedDim=%ld", 
                               i, theArgs.thisOutOffset, theArgs.embedDim);
                DataCopy(weightsDevOutGT[theArgs.thisOutOffset], newOutLt[thisGradIndex], theArgs.embedDim);
                // 对于rowwise adagrad，只需要拷贝一个momentum值
                KERNEL_LOG_INFO("Writing back momentum for index %ld: momentumOffset=%ld", 
                               i, theArgs.thisMomentumOffset);
                // 直接使用float变量进行操作，而不是tensor
                // float momentum_value = newOutLt.GetValue(thisMomentIndex);
                // momentum1DevOutGT.SetValue(theArgs.thisMomentumOffset, momentum_value);
                // AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
                //                               AscendC::DcciDst::CACHELINE_OUT>(momentum1DevOutGT[theArgs.thisMomentumOffset * MOMENTUM_PAD_NUM]);
                // KERNEL_DUMP_TENSOR(momentum1DevOutGT, 50, "momentum1DevOutGT");
                // DataCopy(momentum1DevOutGT[theArgs.thisMomentumOffset], newOutLt[thisMomentIndex], 1);
            }
            SetAtomicNone();

            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                KERNEL_LOG_INFO("Writing back weights for index %ld: outOffset=%ld, embedDim=%ld", 
                               i, theArgs.thisMomentumOffset, theArgs.embedDim);
                DataCopy(momentum1DevGT[theArgs.thisMomentumOffset], newOutLt[thisMomentIndex], MOMENTUM_PAD_NUM);
            }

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