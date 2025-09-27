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

#ifndef PERMUTE2D_SPARSE_DATA_H
#define PERMUTE2D_SPARSE_DATA_H

#include <cstdint>

#include "kernel_operator.h"

using namespace AscendC;

namespace Permute2dSparseData {

constexpr int USE_QUEUE_NUM = 2;
constexpr int QUEUE_SIZE = 64;
constexpr int UB_ALIGN = 8;
constexpr int DATA_TYPE_INT64 = 8;
constexpr int DATA_ALIGN_BYTES = 32;
constexpr int CORE_BASELEN = 256;

struct Args {
    GM_ADDR permute;
    GM_ADDR lengths;
    GM_ADDR values;
    GM_ADDR weights;
    GM_ADDR ruduce_sum_lengths;
    GM_ADDR out_lengths;
    GM_ADDR out_indices;
    GM_ADDR out_weights;
    GM_ADDR workspace;
    GM_ADDR tiling;
};

template <typename LType, typename VType>
class Permute2dSparseDataKernel {
public:
    __aicore__ inline Permute2dSparseDataKernel(Args args)
    {
        GET_TILING_DATA(tilingData, args.tiling);

        coreNum = tilingData.coreNum;

        permuteDim0 = tilingData.permuteDim0;
        lengthsT = tilingData.lengthsT;
        lengthsB = tilingData.lengthsB;
        valuesDim = tilingData.valuesDim;
        valuesOutDim = tilingData.valuesOutDim;

        totalBatch = tilingData.totalBatch;
        baseBatchLen = tilingData.baseBatchLen;
        tailSplitIndex = tilingData.tailSplitIndex;

        ubCanUsed = tilingData.ubCanUsed;

        permute = args.permute;
        lengths = args.lengths;
        values = args.values;
        weights = args.weights;
        reduce_sum_lengths = args.reduce_sum_lengths;

        enableWeights = tilingData.enableWeights;
        enableReducesum = tilingData.enableReducesum;

        outLengths = args.out_lengths;
        outIndices = args.out_indices;
        outWeights = args.out_weights;
        workspace = args.workspace;

        // 计算分核
        if (GetBlockIdx() < tailSplitIndex) {
            lenOfThisCore = baseBatchLen + 1;
            tOffsetOfThisCore = GetBlockIdx() * (baseBatchLen + 1);
        } else {
            lenOfThisCore = baseBatchLen;
            tOffsetOfThisCore = tailSplitIndex * (baseBatchLen + 1) + (GetBlockIdx() - tailSplitIndex) * baseBatchLen;
        }

        permuteGT.SetGlobalBuffer(permute, permuteDim0 * sizeof(int32_t));
        lengthsGT.SetGlobalBuffer(lengths, lengthsT * lengthsB * sizeof(LType));
        valuesGT.SetGlobalBuffer(values, valuesDim * sizeof(VType));

        outLengthsGT.SetGlobalBuffer(outLengths, lengthsT * lengthsB * sizeof(LType));
        outIndicesGT.SetGlobalBuffer(outIndices, valuesOutDim * sizeof(VType));

        if (enableWeights) {
            weightsGT.SetGlobalBuffer(weights, valuesDim * sizeof(float));
            outWeightsGT.SetGlobalBuffer(outWeights, valuesOutDim * sizeof(float));
        }
        if (enableReducesum) {
            reduce_sum_lengthsGT.SetGlobalBuffer(reduce_sum_lengths, lengthsT * sizeof(LType));
        }

        pipe.InitBuffer(inQueueX, USE_QUEUE_NUM, ubCanUsed / USE_QUEUE_NUM);
        blockLen = ubCanUsed / USE_QUEUE_NUM;

        pipe.InitBuffer(queueIn, 1, QUEUE_SIZE);
        pipe.InitBuffer(queueOut, 1, QUEUE_SIZE);
    }

    template <typename T>
    __aicore__ inline void CpGm2Local(const LocalTensor<T>& lt, const GlobalTensor<T>& gt, int64_t len)
    {
        uint32_t alignLen = len * sizeof(T) / DATA_ALIGN_BYTES * DATA_ALIGN_BYTES;
        uint32_t unAlignLen = len * sizeof(T) - alignLen;

        GlobalTensor<uint8_t> uint8Gt;
        uint8Gt.SetGlobalBuffer((__gm__ uint8_t*)gt.GetPhyAddr(), len * sizeof(T));
        LocalTensor<uint8_t> uint8Lt = lt.template ReinterpretCast<uint8_t>();

        DataCopy(uint8Lt, uint8Gt, alignLen);
        if (unAlignLen != 0) {
            const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
            const DataCopyPadExtParams<uint8_t> dataCopyPadExtParams{false, 0, 0, 0};
            DataCopyPad(uint8Lt[alignLen], uint8Gt[alignLen], dataCopyExtParams, dataCopyPadExtParams);
        }
    }

    template <typename T>
    __aicore__ inline void CpLocal2Gm(const GlobalTensor<T>& gt, const LocalTensor<T>& lt, int64_t len)
    {
        uint32_t alignLen = len * sizeof(T) / DATA_ALIGN_BYTES * DATA_ALIGN_BYTES;
        uint32_t unAlignLen = len * sizeof(T) - alignLen;

        GlobalTensor<uint8_t> uint8Gt;
        uint8Gt.SetGlobalBuffer((__gm__ uint8_t*)gt.GetPhyAddr(), len * sizeof(T));
        LocalTensor<uint8_t> uint8Lt = lt.template ReinterpretCast<uint8_t>();

        DataCopy(uint8Gt, uint8Lt, alignLen);
        if (unAlignLen != 0) {
            const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
            DataCopyPad(uint8Gt[alignLen], uint8Lt[alignLen], dataCopyExtParams);
        }
    }

    __aicore__ void CalculateLengthSum()
    {
        offsetPtr = (__gm__ int64_t*)workspace;
        GlobalTensor<int64_t> offsetGT;
        // 创建[T+1, UB_ALIGN]大小的workspace
        offsetGT.SetGlobalBuffer((__gm__ int64_t*)offsetPtr, (lengthsT + 1) * UB_ALIGN * sizeof(int64_t));
        if (enableReducesum) {
            __gm__ int64_t* reduce_sum_lengthsPtr = (__gm__ int64_t*)reduce_sum_lengths;
            int64_t rows;
            int64_t start;
            int64_t tailIndex = (lengthsT % coreNum);

            if (GetBlockIdx() < tailIndex) {
                rows = lengthsT / coreNum + 1;
                start = GetBlockIdx() * rows;
            } else {
                rows = lengthsT / coreNum;
                start = tailIndex * (rows + 1) + (GetBlockIdx() - tailIndex) * rows;
            }
            int64_t end = start + rows;
            if (end > lengthsT) {
                end = lengthsT;
            }
            for (int64_t i = start; i < end; i++) {
                int64_t lineSum = static_cast<int64_t>(*(reduce_sum_lengthsPtr + i));
                offsetGT.SetValue(i * UB_ALIGN, lineSum);
            }  
        } else {
            __gm__ LType* lengthsPtr = (__gm__ LType*)lengths;
            // 计算分核信息, 当前core计算lengths[T, B]中的哪几行之和
            int64_t rows;
            int64_t start;
            int64_t tailIndex = (lengthsT % coreNum);

            if (GetBlockIdx() < tailIndex) {
                rows = lengthsT / coreNum + 1;
                start = GetBlockIdx() * rows;
            } else {
                rows = lengthsT / coreNum;
                start = tailIndex * (rows + 1) + (GetBlockIdx() - tailIndex) * rows;
            }
            // 暂不考虑lengthsT过长情况, 默认UB可以装下lengthsT * sizeof(int64_t)
            for (int64_t i = start; i < start + rows; i++) {
                int64_t lineSum = 0;
                int64_t offset = i * lengthsB;
                for (int64_t j = 0; j < lengthsB; j++) {
                    lineSum += *(lengthsPtr + offset + j);
                }
                // 竖着写入,保证GT首地址32位对齐。否则DataCacheCleanAndInvalid同步失效
                offsetGT.SetValue(i * UB_ALIGN, lineSum);
            }
        }
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(offsetGT);
        pipe_barrier(PIPE_ALL);
        SyncAll();
    }

    __aicore__ void CalculateOffsets()
    {
        totalOffsetPtr = (__gm__ int64_t*)workspace + (1 + GetBlockIdx()) * (lengthsT + 1) * UB_ALIGN;
        *(totalOffsetPtr) = 0;
        GlobalTensor<int64_t> offsetGt;  // 为什么要重新定义一个offsetGt，而不是直接使用offsetGT？
        offsetGt.SetGlobalBuffer((__gm__ int64_t*)offsetPtr, (lengthsT + 1) * UB_ALIGN * UB_ALIGN);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(offsetGt);

        for (int64_t i = 1; i < lengthsT + 1; i++) {
            *(totalOffsetPtr + i * UB_ALIGN) = *(totalOffsetPtr + (i - 1) * UB_ALIGN) +
                                               offsetGt.GetValue((i - 1) * UB_ALIGN);
        }
    }

    __aicore__ void PermuteLengths()
    {
        permutePtr = (__gm__ int32_t*)permute;
        int64_t totalLen = lengthsB * sizeof(LType);

        for (int64_t i = tOffsetOfThisCore; i < lenOfThisCore + tOffsetOfThisCore; i++) {
            int64_t ToffsetThisIndex = *(permutePtr + i);
            int64_t lengthsStartIndex = ToffsetThisIndex * lengthsB * sizeof(LType);
            int64_t outStartIndex = i * lengthsB * sizeof(LType);

            int64_t remainLen = totalLen;
            while (remainLen > 0) {
                int64_t thisLen = blockLen;
                if (remainLen < blockLen) {
                    thisLen = remainLen;
                }
                LocalTensor<uint8_t> inputTensor = inQueueX.AllocTensor<uint8_t>();

                CpGm2Local(inputTensor, lengthsGT[lengthsStartIndex], thisLen);
                inQueueX.EnQue(inputTensor);
                LocalTensor<uint8_t> outPutTensor = inQueueX.DeQue<uint8_t>();

                CpLocal2Gm(outLengthsGT[outStartIndex], outPutTensor, thisLen);

                outStartIndex += thisLen;
                lengthsStartIndex += thisLen;
                inQueueX.FreeTensor(outPutTensor);
                remainLen = remainLen - thisLen;
            }
        }
    }

    /**
     * @brief 数据重排函数 - 根据permute索引重新排列稀疏数据
     * 
     * 该函数实现了2D稀疏数据的重排功能，支持两种模式：
     * 1. enableReducesum=true: 基于reduce_sum_lengths的优化重排模式
     * 2. enableReducesum=false: 传统的按维度重排模式
     * 
     * 在优化模式下，函数会：
     * - 将数据按core_baselen大小分块处理
     * - 多核并行处理，每个核处理不同的数据块
     * - 根据permute索引重新组织数据在内存中的布局
     * 
     * @param dstGT 目标全局张量（输出）
     * @param srcGT 源全局张量（输入）
     * @param datasize 数据元素大小（字节）
     */
    __aicore__ void PermuteData(GlobalTensor<uint8_t> dstGT, GlobalTensor<uint8_t> srcGT, uint8_t datasize)
    {
        //int64_t outValueOffset = 0;
        //int64_t currentT = 0;
        __gm__ int64_t* reduce_sum_lengthsPtr = (__gm__ int64_t*)reduce_sum_lengths;
        
        // 优化模式：基于reduce_sum_lengths的数据重排
        if (enableReducesum) {
            // 重排 reduce_sum_lengths 到 permute_reduce_sum_lengths 并同时计算 permute_row_blocks 和累加和
            __gm__ int64_t permute_reduce_sum_lengths[permuteDim0];
            __gm__ int64_t permute_row_blocks[permuteDim0];
            __gm__ int64_t permute_row_blocks_offset[permuteDim0 + 1];
            __gm__ int64_t total_block = 0;
            int64_t block_baselen = CORE_BASELEN / datasize;
            int64_t cores = coreNum;
            
            permute_row_blocks_offset[0] = 0;  // 第一个元素为0
            for (int64_t i = 0; i < permuteDim0; i++) {
                // 重排数据
                permute_reduce_sum_lengths[i] = *(reduce_sum_lengthsPtr + *(permutePtr + i));
                // 同时计算块数：np.ceil(length / core_baselen).astype(int) 等价于 (length + core_baselen - 1) / core_baselen
                permute_row_blocks[i] = (permute_reduce_sum_lengths[i] + block_baselen - 1) / block_baselen;
                total_block += permute_row_blocks[i];
                // 同时计算累加和
                permute_row_blocks_offset[i + 1] = permute_row_blocks_offset[i] + permute_row_blocks[i];
            }    
            // 确定实际使用的核数：如果总块数小于可用核数，则使用总块数；否则使用所有可用核数
            cores = (total_block < coreNum) ? total_block : coreNum;
            
            // 计算每个核均分的blocks（baseCore_blocks）和blocks的尾数（tail_blocks）
            // baseCore_blocks = total_block // cores #每个核均分的blocks
            // tail_blocks = total_block % cores #blocks的尾数
            int64_t baseCore_blocks = total_block / cores;  // 每个核均分的blocks
            int64_t tail_blocks = total_block % cores;     // blocks的尾数
            
            int64_t blocks_ThisCore;  // 当前核处理的blocks数量
            int64_t offset_ThisCore;  // 当前核处理的起始偏移量
            
            // 根据当前核的索引分配处理任务
            // 前tail_blocks个核多处理一个block，其余核处理baseCore_blocks个block
            if (GetBlockIdx() < tail_blocks) {
                blocks_ThisCore = baseCore_blocks + 1;  // 每个核的处理数据块量
                offset_ThisCore = GetBlockIdx() * (baseCore_blocks + 1);  // 每个核处理哪一部分数据块
            } else {
                blocks_ThisCore = baseCore_blocks;
                offset_ThisCore = tail_blocks * (baseCore_blocks + 1) + (GetBlockIdx() - tail_blocks) * baseCore_blocks;
            }

            // 初始化变量用于数据重排处理
            int64_t outAddr = offset_ThisCore;    // 初始化输出数组的地址addr
            int64_t currentRow = 0;               // 当前block属于哪一行的索引（用于找到srcGT中对应的位置）
            int64_t currentRowEnd = 0;            // 当前行的结束位置（用于区分完整块和最后一个不完整块）
            int64_t ori_addr = 0;                 // 原始数据地址
            int64_t lastLen = 0;                  // 最后一个数据块的长度

            // 查找当前核处理的第一个block属于哪一行
            // 通过二分查找的方式确定currentRow的初始值
            for (int64_t k = 1; k < permuteDim0; k++) {
                if (offset_ThisCore < permute_row_blocks_offset[k]) {
                    currentRow = k - 1;
                    break;
                }
            }          
            // 主循环：按输出地址递增遍历blocks，根据输出位置计算源位置
            for (int64_t i = offset_ThisCore; i < offset_ThisCore + blocks_ThisCore; i++) {
                // 如果当前block超出了当前行的范围，移动到下一行
                if (i >= permute_row_blocks_offset[currentRow + 1]) {
                    currentRow++;
                }
                currentRowEnd = permute_row_blocks_offset[currentRow + 1];
                
                // 计算原始数据地址：根据当前行索引找到srcGT中对应的位置
                // 计算当前行的偏移量*(totalOffsetPtr + *(permutePtr + currentRow))
                // 计算当前块的偏移量(i - permute_row_blocks_offset[currentRow]) * block_baselen
                // 计算原始数据地址：当前行的偏移量 + 当前块的偏移量
                ori_addr = *(totalOffsetPtr + *(permutePtr + currentRow)) + (i - permute_row_blocks_offset[currentRow]) * block_baselen;
                
                // 计算当前块的长度：完整块使用block_baselen，最后一个块使用实际长度
                int64_t blockLen = block_baselen;
                if (i == currentRowEnd - 1) {
                    // 最后一个不完整的数据块
                    //blockLen = 当前行的总数据量 - 除最后一个块外的其他块的数据量
                    blockLen = permute_reduce_sum_lengths[currentRow] - (permute_row_blocks[currentRow] - 1) * block_baselen;
                }
                
                // 统一的数据拷贝流程
                LocalTensor<uint8_t> inputTensor = inQueueX.AllocTensor<uint8_t>();
                CpGm2Local(inputTensor, srcGT[ori_addr], blockLen);
                inQueueX.EnQue(inputTensor);
                LocalTensor<uint8_t> outPutTensor = inQueueX.DeQue<uint8_t>();
                CpLocal2Gm(dstGT[i], outPutTensor, blockLen);
                //outAddr += blockLen;
                
                inQueueX.FreeTensor(outPutTensor);
            } 
            //LocalTensor<uint8_t> outPutTensor = inQueueX.DeQue<uint8_t>();
            //CpLocal2Gm(dstGT[outAddr], outPutTensor, all_len);
            //outAddr += blockLen;
            //inQueueX.FreeTensor(outPutTensor);
        } else {
            // 传统模式：按维度顺序重排数据
            for (int64_t i = 0; i < permuteDim0; i++) {
                // 获取当前要处理的维度索引（根据permute映射）
                currentT = *(permutePtr + i);
                // 计算该维度在原始数据中的起始和结束位置
                int64_t startIndex = *(totalOffsetPtr + currentT * UB_ALIGN);
                int64_t endIndex = *(totalOffsetPtr + (currentT + 1) * UB_ALIGN);

                // 计算该维度的数据长度
                int64_t tLen = endIndex - startIndex;
                // 计算每个核处理的基础长度和余数
                int64_t baseCoreLen = tLen / coreNum;
                int64_t tailLen = tLen % coreNum;

                // 计算当前核上处理的values起始位置、处理量
                // 前tailLen个核多处理一个元素，其余核处理baseCoreLen个元素
                if (GetBlockIdx() < tailLen) {
                    valueLenOfThisCore = baseCoreLen + 1;
                    offsetOfThisCore = GetBlockIdx() * (baseCoreLen + 1);
                } else {
                    valueLenOfThisCore = baseCoreLen;
                    offsetOfThisCore = tailLen * (baseCoreLen + 1) + (GetBlockIdx() - tailLen) * baseCoreLen;
                }

                // 计算输入和输出的起始地址
                int64_t valuesStartIndex = (startIndex + offsetOfThisCore) * datasize;
                int64_t outValueStartIndex = (outValueOffset + offsetOfThisCore) * datasize;

                // 分块拷贝数据：将大块数据分成小块处理，避免UB溢出
                int64_t remainLen = valueLenOfThisCore * datasize;
                while (remainLen > 0) {
                    int64_t thisLen = blockLen;
                    if (remainLen < blockLen) {
                        thisLen = remainLen;
                    }
                    LocalTensor<uint8_t> inputTensor = inQueueX.AllocTensor<uint8_t>();

                    // 从全局内存拷贝到本地内存
                    CpGm2Local(inputTensor, srcGT[valuesStartIndex], thisLen);
                    inQueueX.EnQue(inputTensor);
                    LocalTensor<uint8_t> outPutTensor = inQueueX.DeQue<uint8_t>();

                    // 从本地内存拷贝到输出全局内存
                    CpLocal2Gm(dstGT[outValueStartIndex], outPutTensor, thisLen);

                    // 更新地址指针
                    outValueStartIndex += thisLen;
                    valuesStartIndex += thisLen;
                    inQueueX.FreeTensor(outPutTensor);
                    remainLen = remainLen - thisLen;
                }
                // 累加输出偏移量
                outValueOffset += tLen;
            }
        }
    }

    __aicore__ void Compute()
    {
        CalculateLengthSum();
        CalculateOffsets();
        PermuteLengths();
        PermuteData(outIndicesGT, valuesGT, sizeof(VType));
        if (enableWeights) {
            PermuteData(outWeightsGT, weightsGT, sizeof(float));
        }
    }

private:
    // GM_ADDR
    GM_ADDR permute;
    GM_ADDR lengths;
    GM_ADDR values;
    GM_ADDR weights;
    GM_ADDR reduce_sum_lengths;
    GM_ADDR outLengths;
    GM_ADDR outIndices;
    GM_ADDR outWeights;
    GM_ADDR workspace;

    // Shape
    int64_t permuteDim0;
    int64_t lengthsT;
    int64_t lengthsB;
    int64_t valuesDim;
    int64_t valuesOutDim;
    bool enableWeights;
    bool enableReducesum;

    // Tiling
    int64_t totalBatch;
    int64_t baseBatchLen;
    int64_t tailSplitIndex;
    size_t coreNum;

    // Ub
    int64_t ubCanUsed;
    int64_t blockLen;

    // ThisCoreLen for T
    int64_t lenOfThisCore;
    int64_t tOffsetOfThisCore;

    // ThisCoreLen for B
    int64_t valueLenOfThisCore;
    int64_t weightLenOfThisCore;
    int64_t offsetOfThisCore;

    // Tpipe
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, USE_QUEUE_NUM> inQueueX;

    // ThisCoreAddr
    GlobalTensor<uint8_t> permuteGT;
    GlobalTensor<uint8_t> lengthsGT;
    GlobalTensor<uint8_t> valuesGT;
    GlobalTensor<uint8_t> weightsGT;
    GlobalTensor<uint8_t> reduce_sum_lengthsGT;
    GlobalTensor<int64_t> offsetGT;
    GlobalTensor<uint8_t> outLengthsGT;
    GlobalTensor<uint8_t> outIndicesGT;
    GlobalTensor<uint8_t> outWeightsGT;

    __gm__ int64_t* offsetPtr;
    __gm__ int32_t* permutePtr;
    __gm__ int64_t* totalOffsetPtr;
    __gm__ int64_t* reduce_sum_lengthsPtr;
    __gm__ int64_t* permutereduce_sum_lengthsPtr;

    TQue<TPosition::VECIN, 1> queueIn;
    TQue<TPosition::VECOUT, 1> queueOut;
};
}  // namespace Permute2dSparseData
#endif