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
#include <type_traits>
#include "backward_codegen_unweighted_exact_kernel.h"

constexpr int64_t IndexEmbedDim = 0;
constexpr int64_t IndexThisOutOffset = 1;
constexpr int64_t IndexThisMomentumOffset = 2;

// 定义是否使用SIMT方式，默认为0，即不使用SIMT方式
#ifndef USE_SIMT_GATHER
#define USE_SIMT_GATHER 1  // 默认为0，即不使用SIMT方式
#endif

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

#define SIMT_KERNEL_LOG_INFO(fmt, ...) do { \
    if (GetBlockIdx() != 100) { \
        AscendC::Simt::printf("" fmt "\n", ##__VA_ARGS__); \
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
template <typename T>
__aicore__ __simd_vf__  inline void AdagradCompute(
    __local_mem__ T* dstGrad,
    __local_mem__ T* dstMoment,
    __local_mem__ T* srcGrad,
    __local_mem__ T* srcMoment,  // points to momentum block of CURRENT row (padded to 64)
    uint32_t calCount,           // = 128
    uint16_t repeatCount,        // = 2
    uint32_t oneRepeat,          // = 64
    float eps, 
    float learning_rate,
    float inv_embed_dim)
{
    AscendC::MicroAPI::RegTensor<float> vGrad, vGradSq, vSumSq;
    auto maskVec = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);

    uint32_t one = 1;
    auto maskScalar = AscendC::MicroAPI::UpdateMask<uint32_t>(one);
    
    // --- Step 1: Compute total sum of squared gradients over full row ---
    AscendC::MicroAPI::RegTensor<float> vSumTotal;
    AscendC::MicroAPI::RegTensor<float> vMomentOld;
    AscendC::MicroAPI::RegTensor<float> vNewMoment;
    AscendC::MicroAPI::RegTensor<float> vDenom, vAdaptiveLr;
    AscendC::MicroAPI::RegTensor<float> vOutGrad;
    AscendC::MicroAPI::Duplicate(vSumTotal, 0.0f, maskScalar); // init to 0

    for (uint16_t i = 0; i < repeatCount; ++i) {
        AscendC::MicroAPI::DataCopy(vGrad, srcGrad + i * oneRepeat);
        AscendC::MicroAPI::Mul(vGradSq, vGrad, vGrad, maskVec);
        AscendC::MicroAPI::Reduce<AscendC::MicroAPI::ReduceType::SUM>(vSumSq, vGradSq, maskVec);
        AscendC::MicroAPI::Add(vSumTotal, vSumTotal, vSumSq, maskScalar);
    }

    // mean_sq = total_sum / embed_dim
    AscendC::MicroAPI::Muls(vSumTotal, vSumTotal, inv_embed_dim, maskScalar); // vSumTotal = mean_sq

    // --- Step 2: Load old momentum (scalar, from current row's block) ---

    AscendC::MicroAPI::DataCopy(vMomentOld, srcMoment); // NO i * oneRepeat!

    // new_momentum = old + mean_sq
    
    AscendC::MicroAPI::Add(vNewMoment, vMomentOld, vSumTotal, maskScalar);

    // adaptive_lr = lr / (sqrt(new_momentum) + eps)
    
    AscendC::MicroAPI::Sqrt(vDenom, vNewMoment, maskScalar);
    AscendC::MicroAPI::Adds(vDenom, vDenom, eps, maskScalar);
    AscendC::MicroAPI::Duplicate(vAdaptiveLr, learning_rate, maskScalar);
    AscendC::MicroAPI::Div(vAdaptiveLr, vAdaptiveLr, vDenom, maskScalar);
    AscendC::MicroAPI::Duplicate(vAdaptiveLr, vAdaptiveLr, maskVec);

    // --- Step 3: Apply to each grad chunk ---
    
    for (uint16_t i = 0; i < repeatCount; ++i) {
        AscendC::MicroAPI::DataCopy(vGrad, srcGrad + i * oneRepeat);
        AscendC::MicroAPI::Mul(vOutGrad, vAdaptiveLr, vGrad, maskVec);
        AscendC::MicroAPI::Muls(vOutGrad, vOutGrad, -1.0f, maskVec);
        AscendC::MicroAPI::DataCopy(dstGrad + i * oneRepeat, vOutGrad, maskVec);
    }

    // --- Step 4: Store momentum delta (match golden: store mean_sq, NOT new_momentum) ---
    AscendC::MicroAPI::DataCopy(dstMoment, vSumTotal, maskScalar); // write mean_sq to [0] of momentum block
}


__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void simt_gather(
    __gm__ float *inputGT,
    __gm__ float *inputMoment,
    __ubuf__ int64_t *index,
    __ubuf__ float *gather_output,
    int64_t output_total_length,
    int64_t maxD)
{
    int idx = AscendC::Simt::GetThreadIdx<0>();
    if (idx >= output_total_length) {
        return;
    }
    int thisIndForTotalTableTimesMomentumPadNum = index[idx + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN];
    gather_output[idx * maxD * 2 + 1 * maxD] = inputMoment[thisIndForTotalTableTimesMomentumPadNum];
    AscendC::Simt::ThreadBarrier();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void simt_scather(
    __gm__ float *inputGT,
    __gm__ float *inputMoment,
    __ubuf__ int64_t *index,
    __ubuf__ float *gather_output,
    int64_t output_total_length,
    int64_t maxD)
{
    int idx = AscendC::Simt::GetThreadIdx<0>();
    if (idx >= output_total_length) {
        return;
    }
    int thisIndForTotalTableTimesMomentumPadNum = index[idx + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN];
    inputMoment[thisIndForTotalTableTimesMomentumPadNum] = gather_output[idx * maxD * 2 + 1 * maxD];
    AscendC::Simt::ThreadBarrier();
}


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
        this->UniqIndices();
        if (validListLen < 1) {
            return; 
        }
        int MOMENTUM_PAD_NUM = 16;
        KERNEL_LOG_INFO("Enter UpdateEmbedRowwiseAda");
        KERNEL_DUMP_TENSOR(momentum1DevOutGT, 50, "momentum1DevOutGT");
        
        __gm__ int32_t* dOffsetsPtr = (__gm__ int32_t*)dOffsets;
        __gm__ int64_t* weightsOffsetsPtr = (__gm__ int64_t*)weightsOffsets;
        __gm__ int64_t* offsetsPtr = (__gm__ int64_t*)offsets;

        // 参考ClearGrad函数的计算方式，初始化当前核的处理范围
        int64_t total = validListLen;  // 使用有效索引数量
        uint64_t thisIndForTotalTable = indicesUniqGT.GetValue(offsetOfThisCore);
        int64_t tableIndex = 0;
        for (int64_t i = weightsOffsetsDim0; i >= 0; i--) {
            if (thisIndForTotalTable >= hashSizeCumsumGT.GetValue(i)) {
                tableIndex = i;
                break;
            }
        }
        int64_t remain = total;
        int numOfOut = 2;
        int indicesNumOneBlock = blockLen / numOfOut / maxD;
        int outIndex = 0 * maxD;
        int outIndex1 = 1 * maxD;
        UpdateArgs updateArgs[MAX_ARGS_PIPE_LEN];
        if (indicesNumOneBlock >= MAX_ARGS_PIPE_LEN) {
            indicesNumOneBlock = MAX_ARGS_PIPE_LEN;
        }

        int64_t tableHashStart = hashSizeCumsumGT.GetValue(tableIndex);
        int64_t tableHashEnd = hashSizeCumsumGT.GetValue(tableIndex + 1);
        int64_t embedDim = *(dOffsetsPtr + tableIndex + 1) - *(dOffsetsPtr + tableIndex);
        int64_t weightOffsetBase = *(weightsOffsetsPtr + tableIndex);

        TQue<TPosition::VECIN, 1> queGradSq;
        pipe.InitBuffer(queGradSq, 1, maxD * sizeof(float)); // 只需 maxD 个 float
        TQue<TPosition::VECIN, 1> queScalar;
        pipe.InitBuffer(queScalar, 2, sizeof(float)); // 只需 maxD 个 float
        

        TQue<TPosition::VECIN, 1> queArg;
        pipe.InitBuffer(queArg, 1, 3 * sizeof(int64_t) * MAX_ARGS_PIPE_LEN); // 只需 maxD 个 float
        KERNEL_LOG_INFO();
        LocalTensor<int64_t> argLt = queArg.AllocTensor<int64_t>();
        KERNEL_LOG_INFO();
        while (remain > 0) {
            int64_t thisLen = 0;
            while (thisLen < indicesNumOneBlock && remain > 0) {
                // 从去重索引列表中获取索引
                KERNEL_LOG_INFO("indicesUniqGT %p, index %d\n", indicesUniqGT.GetPhyAddr(), total - remain);
                // DumpTensor(indicesUniqGT[offsetOfThisCore], 2, validListLen);
                thisIndForTotalTable = indicesUniqGT.GetValue(offsetOfThisCore + total - remain);
                KERNEL_LOG_INFO("validListLen %d, indicesNumOneBlock %d, thisLen %d, thisIndForTotalTable %d \n", validListLen,indicesNumOneBlock, thisLen, thisIndForTotalTable);
                if (totalHashSize <= thisIndForTotalTable) {
                    KERNEL_LOG_INFO("error thisIndForTotalTable %d", thisIndForTotalTable);
                    // printf("totalHashSize %d GetBlockIdx() %d  error thisIndForTotalTable %d, indicesUniqGT %p \n", totalHashSize, GetBlockIdx(), thisIndForTotalTable,  indicesUniqGT.GetPhyAddr());
                }   
                remain = remain - 1;

                while (thisIndForTotalTable >= tableHashEnd) {
                    tableIndex = tableIndex + 1;
                    tableHashStart = tableHashEnd;
                    tableHashEnd = hashSizeCumsumGT.GetValue(tableIndex + 1);
                    embedDim = *(dOffsetsPtr + tableIndex + 1) - *(dOffsetsPtr + tableIndex);
                    weightOffsetBase = *(weightsOffsetsPtr + tableIndex);
                }
                

                // 计算在当前表中的索引位置
                int64_t thisIndForThisTable = thisIndForTotalTable - tableHashStart;
                int64_t thisOutOffset = weightOffsetBase + thisIndForThisTable * embedDim;

                updateArgs[thisLen].embedDim = embedDim;
                updateArgs[thisLen].thisOutOffset = thisOutOffset;
                updateArgs[thisLen].thisMomentumOffset = thisIndForTotalTable * MOMENTUM_PAD_NUM; // 设置动量偏移量
                KERNEL_LOG_INFO("argLt input tensor");
            #if USE_SIMT_GATHER
                KERNEL_LOG_INFO("Allocated input tensor USE_SIMT_GATHER");
                argLt.SetValue(thisLen + IndexEmbedDim * MAX_ARGS_PIPE_LEN, embedDim);
                argLt.SetValue(thisLen + IndexThisOutOffset * MAX_ARGS_PIPE_LEN, thisOutOffset);
                argLt.SetValue(thisLen + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN, thisIndForTotalTable * MOMENTUM_PAD_NUM);
            #endif
                thisLen += 1;
            }


            LocalTensor<float> inputLt = queIn.AllocTensor<float>();
            KERNEL_LOG_INFO("Allocated input tensor");
            KERNEL_DUMP_TENSOR(momentum1DevGT, 50 * 128, "momentum1DevGT");
            
            KERNEL_LOG_INFO("Allocated input tensor thisLen %d maxD %d", thisLen, maxD);
            
#if USE_SIMT_GATHER
            KERNEL_LOG_INFO("Using SIMT gather copy");
            // printf("thislen %d\n", thisLen);
            // 使用SIMT方式的数据拷贝
            AscendC::Simt::VF_CALL<simt_gather>(AscendC::Simt::Dim3{static_cast<uint32_t>(thisLen), 1, 1},
                             (__gm__ float *)outGT.GetPhyAddr(),
                             (__gm__ float *)momentum1DevGT.GetPhyAddr(),
                             (__ubuf__ int64_t *)argLt.GetPhyAddr(),
                             (__ubuf__ float *)inputLt.GetPhyAddr(),
                             thisLen, 
                             maxD);
            pipe_barrier(PIPE_ALL);
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                // DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisMomentumOffset], MOMENTUM_PAD_NUM);
                // inputLt.SetValue(i * maxD * numOfOut + outIndex1, momentum1DevGT.GetValue(theArgs.thisMomentumOffset));
            }
#else
            KERNEL_LOG_INFO("Using SIMD gather copy");
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisMomentumOffset], MOMENTUM_PAD_NUM);
                // inputLt.SetValue(i * maxD * numOfOut + outIndex1, momentum1DevGT.GetValue(theArgs.thisMomentumOffset));
            }
#endif
            queIn.EnQue(inputLt);
            
            KERNEL_LOG_INFO("Copied data to input queue maxD %ld, useRegBase %d", maxD, useRegBase);

            LocalTensor<float> newInputLt = queIn.DeQue<float>();
            LocalTensor<float> outLt = queOut.AllocTensor<float>();
            LocalTensor<float> gradSq = queGradSq.AllocTensor<float>(); // temp for grad^2
            LocalTensor<float> accumScalar = queScalar.AllocTensor<float>();         // better name than adaptiveLr
            auto adaptiveLr = queScalar.AllocTensor<float>(); // scalar, not vector!
            // useRegBase = false;
            if (useRegBase)    {
                for (int64_t i = 0; i < thisLen; i++) {
                    UpdateArgs theArgs = updateArgs[i];
                    int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                    int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                    int64_t embedDim = theArgs.embedDim;
                    // useRegBase = true;
                    KERNEL_LOG_INFO("before newInputLt.GetValue(thisMomentIndex) %d] %f", thisMomentIndex, newInputLt.GetValue(thisMomentIndex));
                    const float inv_embed_dim = 1.0f / static_cast<float>(embedDim);
                        __local_mem__ float* dstGrad = (__local_mem__ float*)outLt[thisGradIndex].GetPhyAddr();
                        __local_mem__ float* dstMoment = (__local_mem__ float*)outLt[thisMomentIndex].GetPhyAddr();
                        __local_mem__ float* srcGrad = (__local_mem__ float*)newInputLt[thisGradIndex].GetPhyAddr();
                        __local_mem__ float* srcMoment = (__local_mem__ float*)newInputLt[thisMomentIndex].GetPhyAddr();

                        constexpr uint32_t vecLen = AscendC::GetVecLen();
                        constexpr uint32_t oneRepeat = vecLen / static_cast<uint32_t>(sizeof(float));
                        uint16_t repeatCount = (theArgs.embedDim + oneRepeat - 1) / oneRepeat;
                        // KERNEL_LOG_INFO("vecLen %d, oneRepeat %d, repeatCount %d", vecLen, oneRepeat, repeatCount);

                        VF_CALL<AdagradCompute<float>>(dstGrad, dstMoment, srcGrad, srcMoment, theArgs.embedDim,
                                                    repeatCount, oneRepeat, eps, learning_rate, inv_embed_dim);
 
                }
            } else {
                for (int64_t i = 0; i < thisLen; i++) {
                    UpdateArgs theArgs = updateArgs[i];
                    int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                    int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                    int64_t embedDim = theArgs.embedDim;
                    useRegBase = false;
                    KERNEL_LOG_INFO("before newInputLt.GetValue(thisMomentIndex) %d] %f", thisMomentIndex, newInputLt.GetValue(thisMomentIndex));
                    const float inv_embed_dim = 1.0f / static_cast<float>(embedDim);
                    
                        // 1. grad^2
                    Mul<float>(gradSq, newInputLt[thisGradIndex], newInputLt[thisGradIndex], embedDim);

                    // 2. Compute mean_sq
                    uint32_t srcShape[2] = {1, static_cast<uint32_t>(embedDim)};
                    ReduceSum<float, Pattern::Reduce::AR, false>(adaptiveLr, gradSq, srcShape, false);
                    Muls<float>(outLt[thisMomentIndex], adaptiveLr, inv_embed_dim, 1); // adaptiveLr = mean_sq

                    // 3. Compute accum_t = old_accum + mean_sq (for lr only)
                    Add<float>(adaptiveLr, newInputLt[thisMomentIndex], outLt[thisMomentIndex], 1); // now = accum_t

                    // 4. Compute adaptive_lr = lr / (sqrt(accum_t) + eps)
                    Sqrt<float>(adaptiveLr, adaptiveLr, 1);
                    Adds<float>(adaptiveLr, adaptiveLr, eps, 1);
                    Reciprocal<float>(adaptiveLr, adaptiveLr, 1);
                    Muls<float>(adaptiveLr, adaptiveLr, learning_rate, 1);

                    // 5. Apply to gradient
                    Duplicate<float>(gradSq, adaptiveLr, embedDim);
                    Mul<float>(outLt[thisGradIndex], gradSq, newInputLt[thisGradIndex], embedDim);
                    Muls<float>(outLt[thisGradIndex], outLt[thisGradIndex], -1.0f, embedDim);
                    KERNEL_LOG_INFO("after outLt[thisMomentIndex %d] %f", thisMomentIndex, outLt.GetValue(thisMomentIndex));
                }
            }

            queGradSq.FreeTensor(gradSq);
            queScalar.FreeTensor(accumScalar);
            queScalar.FreeTensor(adaptiveLr);


            queOut.EnQue(outLt);
            queIn.FreeTensor(newInputLt); 
            LocalTensor<float> newOutLt = queOut.DeQue<float>();    

    #if USE_SIMT_GATHER
                        // 使用SIMT方式的数据拷贝
            AscendC::Simt::VF_CALL<simt_scather>(AscendC::Simt::Dim3{static_cast<uint32_t>(thisLen ), 1, 1},
                             (__gm__ float *)weightsDevOutGT.GetPhyAddr(),
                             (__gm__ float *)momentum1DevOutGT.GetPhyAddr(),
                             (__ubuf__ int64_t *)argLt.GetPhyAddr(),
                             (__ubuf__ float *)newOutLt.GetPhyAddr(),
                             thisLen, 
                             maxD);
            pipe_barrier(PIPE_ALL);
            SetAtomicAdd<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                // int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;    
                DataCopy(weightsDevOutGT[theArgs.thisOutOffset], newOutLt[thisGradIndex], theArgs.embedDim);
                // momentum1DevOutGT.SetValue(theArgs.thisMomentumOffset, newOutLt.GetValue(thisMomentIndex));
                // DataCopy(momentum1DevOutGT[theArgs.thisMomentumOffset], newOutLt[thisMomentIndex], MOMENTUM_PAD_NUM);
            }
            SetAtomicNone();
    #else 
            SetAtomicAdd<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;    
                DataCopy(weightsDevOutGT[theArgs.thisOutOffset], newOutLt[thisGradIndex], theArgs.embedDim);
                // momentum1DevOutGT.SetValue(theArgs.thisMomentumOffset, newOutLt.GetValue(thisMomentIndex));
                DataCopy(momentum1DevOutGT[theArgs.thisMomentumOffset], newOutLt[thisMomentIndex], MOMENTUM_PAD_NUM);
            }
            SetAtomicNone();

    #endif


            queOut.FreeTensor(newOutLt);
            
            KERNEL_LOG_INFO("Completed tensor operations for this batch");
        }
        KERNEL_LOG_INFO("Exit UpdateEmbedRowwiseAda");
        // printf("end UpdateEmbedRowwiseAda\n");
        queArg.FreeTensor(argLt);

        pipe_barrier(PIPE_ALL);
        // SyncAll();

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
#endif  看看这个有没有优化点