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
constexpr int64_t MOMENTUM_PAD_NUM = 16;



using namespace AscendC;
using namespace BackwardCodegenUnweightedExact;

namespace BackwardCodegenRowwiseAdagradUnweightedExact {
template <typename T>
__aicore__ __simd_vf__ inline void AdagradCompute(
    __local_mem__ T* dstGrad,
    __local_mem__ T* dstMoment,
    __local_mem__ T* srcGrad,
    __local_mem__ T* srcMoment,
    uint32_t calCount,
    uint16_t repeatCount,
    uint32_t oneRepeat,
    float eps, 
    float learning_rate,
    float inv_embed_dim)
{
    // === Scalar mask: must be a variable (lvalue) ===
    uint32_t scalarLen = 1;
    auto maskScalar = AscendC::MicroAPI::UpdateMask<uint32_t>(scalarLen);

    // --- Step 1: Compute total sum of squared gradients ---
    AscendC::MicroAPI::RegTensor<float> vSumTotal;
    AscendC::MicroAPI::Duplicate(vSumTotal, 0.0f, maskScalar);

    for (uint16_t i = 0; i < repeatCount; ++i) {
        uint32_t offset = i * oneRepeat;
        uint32_t remaining = calCount - offset;
        uint32_t blockLen = (remaining > oneRepeat) ? oneRepeat : remaining;

        // === Vector mask: must be a variable ===
        auto maskVec = AscendC::MicroAPI::UpdateMask<uint32_t>(blockLen);

        AscendC::MicroAPI::RegTensor<float> vGrad, vGradSq, vSumSq;
        AscendC::MicroAPI::DataCopy(vGrad, srcGrad + offset);
        AscendC::MicroAPI::Mul(vGradSq, vGrad, vGrad, maskVec);
        AscendC::MicroAPI::Reduce<AscendC::MicroAPI::ReduceType::SUM>(vSumSq, vGradSq, maskVec);
        AscendC::MicroAPI::Add(vSumTotal, vSumTotal, vSumSq, maskScalar);
    }

    AscendC::MicroAPI::Muls(vSumTotal, vSumTotal, inv_embed_dim, maskScalar);

    // --- Step 2: Update momentum (scalar) ---
    AscendC::MicroAPI::RegTensor<float> vMomentOld, vNewMoment;
    AscendC::MicroAPI::DataCopy(vMomentOld, srcMoment);
    AscendC::MicroAPI::Add(vNewMoment, vMomentOld, vSumTotal, maskScalar);

    AscendC::MicroAPI::RegTensor<float> vDenom, vAdaptiveLr;
    AscendC::MicroAPI::Sqrt(vDenom, vNewMoment, maskScalar);
    AscendC::MicroAPI::Adds(vDenom, vDenom, eps, maskScalar);
    AscendC::MicroAPI::Duplicate(vAdaptiveLr, learning_rate, maskScalar);
    AscendC::MicroAPI::Div(vAdaptiveLr, vAdaptiveLr, vDenom, maskScalar);

    // === Broadcast scalar lr to full vector (use full mask as lvalue) ===
    uint32_t fullVecLen = oneRepeat; // e.g., 64
    auto fullMask = AscendC::MicroAPI::UpdateMask<uint32_t>(fullVecLen);
    AscendC::MicroAPI::Duplicate(vAdaptiveLr, vAdaptiveLr, fullMask);

    // --- Step 3: Apply update per chunk ---
    for (uint16_t i = 0; i < repeatCount; ++i) {
        uint32_t offset = i * oneRepeat;
        uint32_t remaining = calCount - offset;
        uint32_t blockLen = (remaining > oneRepeat) ? oneRepeat : remaining;

        auto maskVec = AscendC::MicroAPI::UpdateMask<uint32_t>(blockLen); // lvalue

        AscendC::MicroAPI::RegTensor<float> vGrad, vOutGrad;
        AscendC::MicroAPI::DataCopy(vGrad, srcGrad + offset);
        AscendC::MicroAPI::Mul(vOutGrad, vAdaptiveLr, vGrad, maskVec);
        AscendC::MicroAPI::Muls(vOutGrad, vOutGrad, -1.0f, maskVec);
        AscendC::MicroAPI::DataCopy(dstGrad + offset, vOutGrad, maskVec);
    }

    // --- Step 4: Store momentum ---
#if USE_SIMT_GATHER
    AscendC::MicroAPI::DataCopy(dstMoment, vNewMoment, maskScalar);
#else
    AscendC::MicroAPI::DataCopy(dstMoment, vSumTotal, maskScalar);
#endif
}


__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void simt_gather(
    __gm__ float volatile *inputMoment,
    __gm__ int64_t volatile *index,
    __ubuf__ float *gather_output,
    int64_t output_total_length,
    int64_t maxD,
    int64_t realTotalHashSize
    )
{
    int idx = AscendC::Simt::GetThreadIdx<0>();
    if (idx >= output_total_length) {
        // AscendC::Simt::printf("exit idx %d , output_total_length %d \n", idx, output_total_length);
        return;
    }

    
    //  AscendC::Simt::printf("thread idx %d , gather_output idx  %d, arg idx  %d\n",idx,  idx * maxD * 2 + 1 * maxD, idx + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN);
    
    // int thisIndForTotalTableTimesMomentumPadNum = index[idx + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN];
    // AscendC::Simt::printf("thisIndForTotalTableTimesMomentumPadNum %d, gather_output idx  %d, arg idx  %d\n", thisIndForTotalTableTimesMomentumPadNum, idx * maxD * 2 + 1 * maxD, idx + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN);
    int64_t totalIndex = index[idx * 3];

    if (realTotalHashSize <= totalIndex) {
        // AscendC::Simt::printf("simt_gather error realTotalHashSize %d , totalIndex %d indxptr addr %p\n", realTotalHashSize, totalIndex, index);
    }


    // AscendC::Simt::printf("simt_gather totalIndex %d\n", totalIndex);
    gather_output[idx * maxD * 2 + 1 * maxD] = inputMoment[index[idx * 3] * MOMENTUM_PAD_NUM];

    
    // AscendC::Simt::printf("simt_gather moindex %d gm %f , ub %f\n", totalIndex, inputMoment[totalIndex * MOMENTUM_PAD_NUM], gather_output[idx * maxD * 2 + 1 * maxD]);
    

    AscendC::Simt::ThreadBarrier();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void simt_scather(
    __gm__ float *inputGT,
    __gm__ float volatile *inputMoment,
    __gm__ volatile int64_t *index,
    __ubuf__ float *gather_output,
    int64_t output_total_length,
    int64_t maxD,
    int64_t realTotalHashSize)
{
    int idx = AscendC::Simt::GetThreadIdx<0>();
    if (idx >= output_total_length) {
        return;
    }
    int64_t totalIndex = index[idx * 3];

    if (realTotalHashSize <= totalIndex) {
        // AscendC::Simt::printf("simt_scather error realTotalHashSize %d , totalIndex %d indxptr addr %p\n", realTotalHashSize, totalIndex, index);
    }
    // AscendC::Simt::printf("simt_scather totalIndex %d\n", totalIndex);
    // int thisIndForTotalTableTimesMomentumPadNum = index[idx + IndexThisMomentumOffset * MAX_ARGS_PIPE_LEN];
    inputMoment[totalIndex * MOMENTUM_PAD_NUM] = gather_output[idx * maxD * 2 + 1 * maxD];
   
    // AscendC::Simt::printf("simt_scather moindex %d gm %f , ub %f\n", totalIndex, inputMoment[totalIndex * MOMENTUM_PAD_NUM], gather_output[idx * maxD * 2 + 1 * maxD]);
    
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
        KERNEL_LOG_INFO("Enter UpdateEmbedRowwiseAda");
        int64_t out1864 = 0;
        this->UniqIndices();
        momentum1DevOutGT.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        momentum1DevGT.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        indicesUniqGT.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        

        // 参考ClearGrad函数的计算方式，初始化当前核的处理范围
        int64_t total = validListLen;  // 使用有效索引数量
        int64_t remain = total;
        int numOfOut = 2;
        int indicesNumOneBlock = blockLen / numOfOut / maxD;
        int outIndex = 0 * maxD;
        int outIndex1 = 1 * maxD;
        UpdateArgs updateArgs[MAX_ARGS_PIPE_LEN];
        if (indicesNumOneBlock >= MAX_ARGS_PIPE_LEN) {
            indicesNumOneBlock = MAX_ARGS_PIPE_LEN;
        }

        TQue<TPosition::VECIN, 1> queGradSq;
        pipe.InitBuffer(queGradSq, 1, maxD * sizeof(float)); // 只需 maxD 个 float
        TQue<TPosition::VECIN, 1> queScalar;
        pipe.InitBuffer(queScalar, 2, sizeof(float)); // 只需 maxD 个 float
        

        while (remain > 0) {
            int64_t thisLen = 0;
            __gm__ int64_t * indicesUniqStartOffsetPtr = (__gm__ int64_t *)indicesUniqGT.GetPhyAddr() + (offsetOfThisCore + total - remain) * 3;
            __gm__ int64_t* triadPtr = indicesUniqStartOffsetPtr;
            while (thisLen < indicesNumOneBlock && remain > 0) {
                // 直接读取三元组
                int64_t thisIndForTotalTable = triadPtr[0];
                int64_t actualWeightOffset   = triadPtr[1];  // ✅ 这就是你要的 per-index weight offset
                int64_t embedDim            = triadPtr[2];

                // 动量偏移仍按全局 index 计算（假设动量是 flat 存储，每行 MOMENTUM_PAD_NUM 个元素）
                int64_t thisMomentumOffset = thisIndForTotalTable * MOMENTUM_PAD_NUM;

                // 存入 args 或 local tensor
                updateArgs[thisLen].embedDim = embedDim;
                updateArgs[thisLen].thisOutOffset = actualWeightOffset;   // 直接用！
                updateArgs[thisLen].thisMomentumOffset = thisMomentumOffset;
                KERNEL_LOG_INFO("argLt input tensor");

                KERNEL_LOG_INFO("validListLen %d, indicesNumOneBlock %d, thisLen %d, thisIndForTotalTable %d \n", validListLen,indicesNumOneBlock, thisLen, thisIndForTotalTable);
                thisLen += 1;
                triadPtr += 3;   // ✅ 移动到下一个三元组
                remain -= 1;     // ✅ 注意：这里要减 remain！
            }
            
            LocalTensor<float> inputLt = queIn.AllocTensor<float>();
            
            KERNEL_LOG_INFO("Allocated input tensor thisLen %d maxD %d", thisLen, maxD);

            
#if USE_SIMT_GATHER
            KERNEL_LOG_INFO("Using SIMT gather copy");
            // 使用SIMT方式的数据拷贝
            
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                
                KERNEL_LOG_INFO("moment idx %d, theArgs.thisOutOffset %d", theArgs.thisMomentumOffset / MOMENTUM_PAD_NUM, theArgs.thisOutOffset);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);

                KERNEL_DUMP_TENSOR(outGT[theArgs.thisOutOffset], theArgs.embedDim, "outGT[theArgs.thisOutOffset]");
                KERNEL_DUMP_TENSOR(inputLt[i * maxD * numOfOut + outIndex], theArgs.embedDim, "inputLt[i * maxD * numOfOut + outIndex]");

                // DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisMomentumOffset], MOMENTUM_PAD_NUM);
                // inputLt.SetValue(i * maxD * numOfOut + outIndex1, momentum1DevGT.GetValue(theArgs.thisMomentumOffset));
                KERNEL_DUMP_TENSOR(momentum1DevGT[theArgs.thisMomentumOffset], 1, "momentum1DevGT[theArgs.thisMomentumOffset]");
            }
            AscendC::Simt::VF_CALL<simt_gather>(AscendC::Simt::Dim3{static_cast<uint32_t>(thisLen), 1, 1},
                             (__gm__ float *)momentum1DevGT.GetPhyAddr(),
                             indicesUniqStartOffsetPtr,
                             (__ubuf__ float *)inputLt.GetPhyAddr(),
                             thisLen, 
                             maxD,
                             realTotalHashSize);
            pipe_barrier(PIPE_ALL);

#else
            KERNEL_LOG_INFO("Using SIMD gather copy");
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                KERNEL_LOG_INFO("moment idx %d, theArgs.thisOutOffset %d", theArgs.thisMomentumOffset / MOMENTUM_PAD_NUM, theArgs.thisOutOffset);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
                DataCopy(inputLt[i * maxD * numOfOut + outIndex1], momentum1DevGT[theArgs.thisMomentumOffset], MOMENTUM_PAD_NUM);
                KERNEL_DUMP_TENSOR(outGT[theArgs.thisOutOffset], theArgs.embedDim, "outGT[theArgs.thisOutOffset]");
                KERNEL_DUMP_TENSOR(inputLt[i * maxD * numOfOut + outIndex], theArgs.embedDim, "inputLt[i * maxD * numOfOut + outIndex]");
                KERNEL_DUMP_TENSOR(momentum1DevGT[theArgs.thisMomentumOffset], 1, "momentum1DevGT[theArgs.thisMomentumOffset]");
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
            if (useRegBase)    {
                for (int64_t i = 0; i < thisLen; i++) {
                    UpdateArgs theArgs = updateArgs[i];
                    int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                    int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                    int64_t embedDim = theArgs.embedDim;
                    int64_t moindex = theArgs.thisMomentumOffset / MOMENTUM_PAD_NUM;
                    KERNEL_LOG_INFO("UpdateArgs %d", moindex);
                    
                   
                    // useRegBase = true;
                    KERNEL_LOG_INFO("before moindex %d newInputLt.GetValue(thisMomentIndex) %d] %f", moindex, thisMomentIndex, newInputLt.GetValue(thisMomentIndex));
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
                        
                        KERNEL_LOG_INFO("after moindex %d outLt[thisMomentIndex %d] %f\n", moindex, thisMomentIndex, outLt.GetValue(thisMomentIndex));
 
                }
            } else {
                for (int64_t i = 0; i < thisLen; i++) {
                    UpdateArgs theArgs = updateArgs[i];
                    int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                    int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                    int64_t embedDim = theArgs.embedDim;
                    int64_t moindex = theArgs.thisMomentumOffset / MOMENTUM_PAD_NUM;
                    KERNEL_LOG_INFO("UpdateArgs %d", moindex);
                    
                    useRegBase = false;
                    KERNEL_LOG_INFO("before moindex %d newInputLt.GetValue(thisMomentIndex) %d] %f", moindex, thisMomentIndex, newInputLt.GetValue(thisMomentIndex));
                    const float inv_embed_dim = 1.0f / static_cast<float>(embedDim);
                    
                        // 1. grad^2
                    Mul<float>(gradSq, newInputLt[thisGradIndex], newInputLt[thisGradIndex], embedDim);

                    // 2. Compute mean_sq
                    uint32_t srcShape[2] = {1, static_cast<uint32_t>(embedDim)};
                    ReduceSum<float, Pattern::Reduce::AR, false>(adaptiveLr, gradSq, srcShape, false);
                    Muls<float>(outLt[thisMomentIndex], adaptiveLr, inv_embed_dim, 1); // adaptiveLr = mean_sq

                    // 3. Compute accum_t = old_accum + mean_sq (for lr only)
                    Add<float>(adaptiveLr, newInputLt[thisMomentIndex], outLt[thisMomentIndex], 1); // now = accum_t

                    #if USE_SIMT_GATHER
                    Add<float>(outLt[thisMomentIndex], newInputLt[thisMomentIndex], outLt[thisMomentIndex], 1); // now = sum_moment
                    #endif

                    // 4. Compute adaptive_lr = lr / (sqrt(accum_t) + eps)
                    Sqrt<float>(adaptiveLr, adaptiveLr, 1);
                    Adds<float>(adaptiveLr, adaptiveLr, eps, 1);
                    Reciprocal<float>(adaptiveLr, adaptiveLr, 1);
                    Muls<float>(adaptiveLr, adaptiveLr, learning_rate, 1);

                    // 5. Apply to gradient
                    Duplicate<float>(gradSq, adaptiveLr, embedDim);
                    Mul<float>(outLt[thisGradIndex], gradSq, newInputLt[thisGradIndex], embedDim);
                    Muls<float>(outLt[thisGradIndex], outLt[thisGradIndex], -1.0f, embedDim);
                    KERNEL_LOG_INFO("after moindex %d outLt[thisMomentIndex %d] %f\n", moindex, thisMomentIndex, outLt.GetValue(thisMomentIndex));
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
            AscendC::Simt::VF_CALL<simt_scather>(AscendC::Simt::Dim3{static_cast<uint32_t>(thisLen), 1, 1},
                             (__gm__ float *)weightsDevOutGT.GetPhyAddr(),
                             (__gm__ float *)momentum1DevOutGT.GetPhyAddr(),
                             indicesUniqStartOffsetPtr,
                             (__ubuf__ float *)newOutLt.GetPhyAddr(),
                             thisLen, 
                             maxD,
                             realTotalHashSize);
            pipe_barrier(PIPE_ALL);
            SetAtomicAdd<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;   
               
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
            
            KERNEL_LOG_INFO("Completed tensor operations for this batch\n");
            pipe_barrier(PIPE_ALL);
        }
        KERNEL_LOG_INFO("Exit UpdateEmbedRowwiseAda");

        pipe_barrier(PIPE_ALL);
        SyncAll();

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