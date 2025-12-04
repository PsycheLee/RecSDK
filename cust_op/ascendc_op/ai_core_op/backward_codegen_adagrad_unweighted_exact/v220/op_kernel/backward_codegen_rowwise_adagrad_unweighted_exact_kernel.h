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

namespace BackwardCodegenRowwiseAdagradUnweightedExact {
class BackwardCodegenRowwiseAdagradUnweightedExactKernel
    : public BackwardCodegenUnweightedExact::BackwardCodegenUnweightedExactKernel {
public:
    __aicore__ inline BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}
    __aicore__ inline ~BackwardCodegenRowwiseAdagradUnweightedExactKernel() {}

    __aicore__ inline void RowwiseAdagradCompute(__local_mem__ float* dstGrad, __local_mem__ float* dstMoment,
                                               __local_mem__ float* srcGrad, __local_mem__ float* srcMoment,
                                               uint32_t calCount, uint16_t repeatCount, uint32_t oneRepeat,
                                               float eps, float learning_rate)
    {
        // 计算整行的梯度平方和
        AscendC::MicroAPI::RegTensor<float> rowSumSquares;
        AscendC::MicroAPI::Duplicate(rowSumSquares, (float)0.0, mask);
        
        // 计算行的平方和
        for (uint16_t i = 0; i < repeatCount; ++i) {
            mask = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);
            AscendC::MicroAPI::DataCopy(srcVregG, srcGrad + i * oneRepeat);
            AscendC::MicroAPI::Mul(dstVregG, srcVregG, srcVregG, mask);
            AscendC::MicroAPI::Add(rowSumSquares, rowSumSquares, dstVregG, mask);
        }

        // 计算行均方值
        AscendC::MicroAPI::Muls(rowSumSquares, rowSumSquares, (float)(1.0 / calCount), mask);
        
        // 计算基于行的自适应学习率
        AscendC::MicroAPI::Sqrt(dstVregG, rowSumSquares, mask);
        AscendC::MicroAPI::Adds(dstVregG, dstVregG, eps, mask);
        AscendC::MicroAPI::Duplicate(dstVregM, learning_rate, mask);
        AscendC::MicroAPI::Div(dstVregG, dstVregM, dstVregG, mask);
        
        // 将相同的自适应学习率应用于行的所有元素
        for (uint16_t i = 0; i < repeatCount; ++i) {
            mask = AscendC::MicroAPI::UpdateMask<uint32_t>(calCount);
            AscendC::MicroAPI::DataCopy(srcVregG, srcGrad + i * oneRepeat);
            AscendC::MicroAPI::Mul(dstVregM, srcVregG, srcVregG, mask);
            
            AscendC::MicroAPI::Mul(dstVregG, dstVregG, srcVregG, mask);
            AscendC::MicroAPI::Muls(dstVregG, dstVregG, -1, mask);
            
            AscendC::MicroAPI::DataCopy(dstGrad + i * oneRepeat, dstVregG, mask);
            AscendC::MicroAPI::DataCopy(dstMoment + i * oneRepeat, dstVregM, mask);
        }
    }

    __aicore__ inline void ProcessOneEmbedding(int64_t embeddingIdx, int64_t embeddingOffset, int64_t embeddingSize,
                                              Args& args)
    {
        // 获取Tiling数据
        GET_TILING_DATA(tiling_data, args.tilingData);

        // 计算当前embedding的参数
        uint32_t oneRepeat = tiling_data.oneRepeat;
        uint32_t calCount = tiling_data.calCount;
        uint16_t repeatCount = tiling_data.repeatCount;

        // 初始化本地内存
        InitLocalMem();

        // 数据搬移：从全局内存到本地内存
        CopyGlobalToLocal(embeddingIdx, embeddingOffset, embeddingSize, args);

        // 执行Rowwise Adagrad计算
        RowwiseAdagradCompute(localGrad, localMoment1, localSrcGrad, localSrcMoment1, 
                             calCount, repeatCount, oneRepeat,
                             tiling_data.eps, tiling_data.learning_rate);

        // 数据搬移：从本地内存到全局内存
        CopyLocalToGlobal(embeddingIdx, embeddingOffset, embeddingSize, args);
    }

    __aicore__ inline void Compute(Args& args)
    {
        GET_TILING_DATA(tiling_data, args.tilingData);
        int64_t jobStart = tiling_data.jobStart;
        int64_t jobNum = tiling_data.jobNum;

        // 处理每个embedding
        for (int64_t i = 0; i < jobNum; ++i) {
            int64_t embeddingIdx = jobStart + i;
            int64_t embeddingOffset = GetEmbeddingOffset(embeddingIdx, args);
            int64_t embeddingSize = GetEmbeddingSize(embeddingIdx, args);
            
            ProcessOneEmbedding(embeddingIdx, embeddingOffset, embeddingSize, args);
        }
    }

    __aicore__ inline void UpdateEmbedRowwiseAda()
    {
        // Rowwise Adagrad更新不需要额外的操作，已在ProcessOneEmbedding中完成
    }
};
}  // namespace BackwardCodegenRowwiseAdagradUnweightedExact

#endif  // BACKWARD_CODEGEN_ROWWISE_ADAGRAD_UNWEIGHTED_EXACT_KERNEL_H