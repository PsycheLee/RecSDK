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

constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int64_t IndexEmbedDim = 0;
constexpr int64_t IndexThisOutOffset = 1;
constexpr int64_t IndexThisMomentumOffset = 2;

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


class BackwardCodegenRowwiseAdagradUnweightedExactKernel : public BackwardCodegenUnweightedExactKernel {
public:
    __aicore__ inline BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}
    __aicore__ inline ~BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}

    __aicore__ inline int64_t min_int64(int64_t a, int64_t b) {
        return (a < b) ? a : b;
    }
    
    __aicore__ inline void UpdateEmbedRowwiseAda()
    {
        int MOMENTUM_PAD_NUM = 16;
        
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

        int64_t tableHashStart = hashSizeCumsumGT.GetValue(tableIndex);
        int64_t tableHashEnd = hashSizeCumsumGT.GetValue(tableIndex + 1);
        int64_t embedDim = *(dOffsetsPtr + tableIndex + 1) - *(dOffsetsPtr + tableIndex);
        int64_t weightOffsetBase = *(weightsOffsetsPtr + tableIndex);

        TQue<TPosition::VECIN, 1> queGradSq;
        pipe.InitBuffer(queGradSq, 1, maxD * sizeof(float)); // 只需 maxD 个 float
        TQue<TPosition::VECIN, 1> queScalar;
        pipe.InitBuffer(queScalar, 2, sizeof(float)); // 只需 maxD 个 float
        auto adaptiveLr = queScalar.AllocTensor<float>(); // scalar, not vector!

        TQue<TPosition::VECIN, 1> queArg;
        pipe.InitBuffer(queArg, 1, 3 * sizeof(int64_t) * MAX_ARGS_PIPE_LEN); // 只需 maxD 个 float

        LocalTensor<int64_t> argLt = queArg.AllocTensor<int64_t>();

        while (remain > 0) {
            int64_t thisLen = 0;
            while (thisLen < indicesNumOneBlock && remain > 0) {
                int64_t thisIndForTotalTable = thisTableOffset + total - remain;
                remain = remain - 1;
                while (thisIndForTotalTable >= tableHashEnd) {
                    tableIndex = tableIndex + 1;
                    tableHashStart = tableHashEnd;
                    tableHashEnd = hashSizeCumsumGT.GetValue(tableIndex + 1);
                    embedDim = *(dOffsetsPtr + tableIndex + 1) - *(dOffsetsPtr + tableIndex);
                    weightOffsetBase = *(weightsOffsetsPtr + tableIndex);
                }

                if (workspaceGT.GetValue(thisIndForTotalTable) != NEED_UPDATE) {
                    continue;
                }

                int64_t thisIndForThisTable = thisIndForTotalTable - tableHashStart;
                int64_t thisOutOffset = weightOffsetBase + thisIndForThisTable * embedDim;

                updateArgs[thisLen].embedDim = embedDim;
                updateArgs[thisLen].thisOutOffset = thisOutOffset;
                updateArgs[thisLen].thisMomentumOffset = thisIndForTotalTable * MOMENTUM_PAD_NUM; // 设置动量偏移量
                thisLen += 1;
            }

            LocalTensor<float> inputLt = queIn.AllocTensor<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisMomentumOffset], MOMENTUM_PAD_NUM);
            }

            queIn.EnQue(inputLt);
            
            LocalTensor<float> newInputLt = queIn.DeQue<float>();
            LocalTensor<float> outLt = queOut.AllocTensor<float>();
            LocalTensor<float> gradSq = queGradSq.AllocTensor<float>(); // temp for grad^2
            LocalTensor<float> accumScalar = queScalar.AllocTensor<float>();         // better name than adaptiveLr


            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                int64_t embedDim = theArgs.embedDim;
                useRegBase = false;
                const float inv_embed_dim = 1.0f / static_cast<float>(embedDim);
                
                    // 1. grad^2
                AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(embedDim);
                Mul<float>(gradSq, newInputLt[thisGradIndex], newInputLt[thisGradIndex], embedDim);

                // 2. Compute mean_sq
                AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(1);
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
                AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(embedDim);
                Duplicate<float>(gradSq, adaptiveLr, embedDim);
                Mul<float>(outLt[thisGradIndex], gradSq, newInputLt[thisGradIndex], embedDim);
                Muls<float>(outLt[thisGradIndex], outLt[thisGradIndex], -1.0f, embedDim);
            }


            queGradSq.FreeTensor(gradSq);
            queScalar.FreeTensor(accumScalar);
            queScalar.FreeTensor(adaptiveLr);


            queOut.EnQue(outLt);
            queIn.FreeTensor(newInputLt); 
            LocalTensor<float> newOutLt = queOut.DeQue<float>();    
            SetAtomicAdd<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;    
                DataCopy(weightsDevOutGT[theArgs.thisOutOffset], newOutLt[thisGradIndex], theArgs.embedDim);
                DataCopy(momentum1DevOutGT[theArgs.thisMomentumOffset], newOutLt[thisMomentIndex], MOMENTUM_PAD_NUM);
            }
            SetAtomicNone();
            queOut.FreeTensor(newOutLt);
            
        }
        queArg.FreeTensor(argLt);
    }

    __aicore__ inline void Compute(Args args)
    { 
        Init(args);

        ClearGT(workspaceGT, totalHashSize);
        ClearGrad();
        pipe_barrier(PIPE_ALL);
        SyncAll();

        ComputeGrad();
        pipe_barrier(PIPE_ALL);
        SyncAll();
    }
};
}  // namespace BackwardCodegenRowwiseAdagradUnweightedExact
#endif