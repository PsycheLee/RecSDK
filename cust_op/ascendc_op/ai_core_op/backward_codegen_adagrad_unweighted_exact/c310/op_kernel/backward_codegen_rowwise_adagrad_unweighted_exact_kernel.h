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

/// Index for embedding dimension in the triad
constexpr int64_t IndexEmbedDim = 0;
/// Index for output offset in the triad
constexpr int64_t IndexThisOutOffset = 1;
/// Index for momentum offset in the triad
constexpr int64_t IndexThisMomentumOffset = 2;
/// Padding number for momentum storage
constexpr int64_t MOMENTUM_PAD_NUM = 16;

using namespace AscendC;
using namespace BackwardCodegenUnweightedExact;

namespace BackwardCodegenRowwiseAdagradUnweightedExact {
/**
 * Performs Adagrad computation for rowwise updates
 * 
 * @tparam T Data type
 * @param dstGrad Destination gradient tensor
 * @param dstMoment Destination moment tensor
 * @param srcGrad Source gradient tensor
 * @param srcMoment Source moment tensor
 * @param calCount Number of elements to calculate
 * @param repeatCount Number of repeat operations
 * @param oneRepeat Size of one repeat operation
 * @param eps Epsilon value for numerical stability
 * @param learning_rate Learning rate
 * @param inv_embed_dim Inverse of embedding dimension
 */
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
    AscendC::MicroAPI::DataCopy(dstMoment, vNewMoment, maskScalar);
}


/**
 * SIMT gather function to collect momentum values
 * 
 * @param inputMoment Input momentum tensor
 * @param index Index tensor
 * @param gather_output Output tensor for gathered values
 * @param output_total_length Total length of output
 * @param maxD Maximum dimension
 * @param realTotalHashSize Real total hash size
 */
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
        return;
    }

    int64_t totalIndex = index[idx * 3];

    gather_output[idx * maxD * 2 + 1 * maxD] = inputMoment[index[idx * 3] * MOMENTUM_PAD_NUM];

    AscendC::Simt::ThreadBarrier();
}

/**
 * SIMT scatter function to distribute updated values
 * 
 * @param inputGT Input gradient tensor
 * @param inputMoment Input momentum tensor
 * @param index Index tensor
 * @param gather_output Values to scatter
 * @param output_total_length Total length of output
 * @param maxD Maximum dimension
 * @param realTotalHashSize Real total hash size
 */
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

    inputMoment[totalIndex * MOMENTUM_PAD_NUM] = gather_output[idx * maxD * 2 + 1 * maxD];
    
    AscendC::Simt::ThreadBarrier();
}


/**
 * Kernel class for backward codegen rowwise adagrad unweighted exact
 */
class BackwardCodegenRowwiseAdagradUnweightedExactKernel : public BackwardCodegenUnweightedExactKernel {
public:
    __aicore__ inline BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}
    __aicore__ inline ~BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}

    /**
     * Returns the minimum of two int64 values
     * 
     * @param a First value
     * @param b Second value
     * @return Minimum of a and b
     */
    __aicore__ inline int64_t min_int64(int64_t a, int64_t b) {
        return (a < b) ? a : b;
    }
    
    /**
     * Initializes pipeline queues
     */
    __aicore__ inline void InitPipe()
    {
        BackwardCodegenUnweightedExactKernel::InitPipe();
    }

    /**
     * Updates embedding using rowwise AdaGrad algorithm
     */
    __aicore__ inline void UpdateEmbedRowwiseAda()
    {
        this->UniqIndices();
        momentum1DevOutGT.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        momentum1DevGT.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        indicesUniqGT.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        


        int64_t total = validListLen;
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
        pipe.InitBuffer(queGradSq, 1, maxD * sizeof(float));
        TQue<TPosition::VECIN, 1> queScalar;
        pipe.InitBuffer(queScalar, 2, sizeof(float));
        

        while (remain > 0) {
            int64_t thisLen = 0;
            __gm__ int64_t * indicesUniqStartOffsetPtr = (__gm__ int64_t *)indicesUniqGT.GetPhyAddr() + (offsetOfThisCore + total - remain) * 3;
            __gm__ int64_t* triadPtr = indicesUniqStartOffsetPtr;
            while (thisLen < indicesNumOneBlock && remain > 0) {

                int64_t thisIndForTotalTable = triadPtr[0];
                int64_t actualWeightOffset   = triadPtr[1];
                int64_t embedDim            = triadPtr[2];

                int64_t thisMomentumOffset = thisIndForTotalTable * MOMENTUM_PAD_NUM;

                updateArgs[thisLen].embedDim = embedDim;
                updateArgs[thisLen].thisOutOffset = actualWeightOffset;
                updateArgs[thisLen].thisMomentumOffset = thisMomentumOffset;
                
                thisLen += 1;
                triadPtr += 3;
                remain -= 1;
            }
            
            LocalTensor<float> inputLt = queIn.AllocTensor<float>();
            
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];       
                DataCopy(inputLt[i * maxD * numOfOut + outIndex], outGT[theArgs.thisOutOffset], theArgs.embedDim);
            }
            AscendC::Simt::VF_CALL<simt_gather>(AscendC::Simt::Dim3{static_cast<uint32_t>(thisLen), 1, 1},
                             (__gm__ float *)momentum1DevGT.GetPhyAddr(),
                             indicesUniqStartOffsetPtr,
                             (__ubuf__ float *)inputLt.GetPhyAddr(),
                             thisLen, 
                             maxD,
                             realTotalHashSize);
            queIn.EnQue(inputLt);
            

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
                    
                    const float inv_embed_dim = 1.0f / static_cast<float>(embedDim);
                        __local_mem__ float* dstGrad = (__local_mem__ float*)outLt[thisGradIndex].GetPhyAddr();
                        __local_mem__ float* dstMoment = (__local_mem__ float*)outLt[thisMomentIndex].GetPhyAddr();
                        __local_mem__ float* srcGrad = (__local_mem__ float*)newInputLt[thisGradIndex].GetPhyAddr();
                        __local_mem__ float* srcMoment = (__local_mem__ float*)newInputLt[thisMomentIndex].GetPhyAddr();

                        constexpr uint32_t vecLen = AscendC::GetVecLen();
                        constexpr uint32_t oneRepeat = vecLen / static_cast<uint32_t>(sizeof(float));
                        uint16_t repeatCount = (theArgs.embedDim + oneRepeat - 1) / oneRepeat;

                        VF_CALL<AdagradCompute<float>>(dstGrad, dstMoment, srcGrad, srcMoment, theArgs.embedDim,
                                                    repeatCount, oneRepeat, eps, learning_rate, inv_embed_dim);
                        
                }
            } else {
                for (int64_t i = 0; i < thisLen; i++) {
                    UpdateArgs theArgs = updateArgs[i];
                    int64_t thisGradIndex = i * maxD * numOfOut + outIndex;
                    int64_t thisMomentIndex = i * maxD * numOfOut + outIndex1;
                    int64_t embedDim = theArgs.embedDim;
                    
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
                }
            }

            queGradSq.FreeTensor(gradSq);
            queScalar.FreeTensor(accumScalar);
            queScalar.FreeTensor(adaptiveLr);


            queOut.EnQue(outLt);
            queIn.FreeTensor(newInputLt); 
            LocalTensor<float> newOutLt = queOut.DeQue<float>();    

            AscendC::Simt::VF_CALL<simt_scather>(AscendC::Simt::Dim3{static_cast<uint32_t>(thisLen), 1, 1},
                             (__gm__ float *)weightsDevOutGT.GetPhyAddr(),
                             (__gm__ float *)momentum1DevOutGT.GetPhyAddr(),
                             indicesUniqStartOffsetPtr,
                             (__ubuf__ float *)newOutLt.GetPhyAddr(),
                             thisLen, 
                             maxD,
                             realTotalHashSize);

            SetAtomicAdd<float>();
            for (int64_t i = 0; i < thisLen; i++) {
                UpdateArgs theArgs = updateArgs[i];
                int64_t thisGradIndex = i * maxD * numOfOut + outIndex; 
                DataCopy(weightsDevOutGT[theArgs.thisOutOffset], newOutLt[thisGradIndex], theArgs.embedDim);
            }
            SetAtomicNone();


            queOut.FreeTensor(newOutLt);

        }

        pipe_barrier(PIPE_ALL);
        SyncAll();
    }

    /**
     * Main compute function
     * 
     * @param args Arguments for computation
     */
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