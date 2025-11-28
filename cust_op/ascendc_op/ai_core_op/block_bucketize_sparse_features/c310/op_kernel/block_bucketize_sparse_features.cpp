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

#include <cstdint>
#include <type_traits>

#include "../../../asynchronous_complete_cumsum/c310/op_kernel/asynchronous_complete_cumsum_kernel.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {

#define RUN_SIMT_KERNEL(TYPE)                                                                           \
    do {                                                                                                \
        __gm__ TYPE* offsets = reinterpret_cast<__gm__ TYPE*>(GetUserWorkspace(workspace));             \
        __gm__ TYPE* newOffsets = offsets + (tilingData.lengthsSize + 1);                               \
        __gm__ TYPE* writeOffsets = newOffsets + (tilingData.newLengthsSize + 1);                       \
        __gm__ TYPE* blockSums = writeOffsets + (tilingData.newLengthsSize);                            \
        BlockBucketizeSimt::KernelArgs<TYPE> args{                                                      \
            reinterpret_cast<__gm__ TYPE*>(lengths),                                                    \
            reinterpret_cast<__gm__ TYPE*>(indices),                                                    \
            reinterpret_cast<__gm__ TYPE*>(block_sizes),                                                \
            reinterpret_cast<__gm__ TYPE*>(new_lengths),                                                \
            reinterpret_cast<__gm__ TYPE*>(new_indices),                                                \
            offsets,                                                                                    \
            newOffsets,                                                                                 \
            writeOffsets,                                                                               \
            blockSums,                                                                                  \
            tilingData.lengthsSize,                                                                     \
            tilingData.indicesSize,                                                                     \
            tilingData.batchSize,                                                                       \
            tilingData.mySize,                                                                          \
            tilingData.newLengthsSize};                                                                 \
        BlockBucketizeSimt::RunSimtKernel(args);                                                        \
    } while (0)

constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
#define THREAD_CONFIG AscendC::Simt::Dim3{MAX_THREADS_PER_BLOCK, 1, 1}

template <typename IndexT>
using UnsignedIndexT = typename std::make_unsigned<IndexT>::type;

template <typename IndexT>
__aicore__ inline UnsignedIndexT<IndexT> ComputeBucketId(
    UnsignedIndexT<IndexT> idx, IndexT blkSize, UnsignedIndexT<IndexT> mySize)
{
    if (mySize == 0) {
        return 0;
    }
    if (blkSize == 0) {
        return idx % mySize;
    }
    const UnsignedIndexT<IndexT> blkSizeUnsigned = static_cast<UnsignedIndexT<IndexT>>(static_cast<int64_t>(blkSize));
    const UnsignedIndexT<IndexT> globalIdxSize = blkSizeUnsigned * mySize;
    if (blkSizeUnsigned != 0 && idx < globalIdxSize) {
        return idx / blkSizeUnsigned;
    }
    return idx % mySize;
}

template <typename IndexT>
__aicore__ inline IndexT ComputeRemappedIndex(
    UnsignedIndexT<IndexT> idx, IndexT blkSize, UnsignedIndexT<IndexT> mySize)
{
    if (blkSize == 0) {
        return static_cast<IndexT>(idx / mySize);
    }
    const UnsignedIndexT<IndexT> blkSizeUnsigned = static_cast<UnsignedIndexT<IndexT>>(static_cast<int64_t>(blkSize));
    const UnsignedIndexT<IndexT> globalIdxSize = blkSizeUnsigned * mySize;
    if (blkSizeUnsigned != 0 && idx < globalIdxSize) {
        return static_cast<IndexT>(idx % blkSizeUnsigned);
    }
    return static_cast<IndexT>(idx / mySize);
}

namespace BlockBucketizeSimt {

template <typename IndexT>
struct KernelArgs {
    __gm__ IndexT* lengths;
    __gm__ IndexT* indices;
    __gm__ IndexT* blockSizes;
    __gm__ IndexT* newLengths;
    __gm__ IndexT* newIndices;
    __gm__ IndexT* offsets;
    __gm__ IndexT* newOffsets;
    __gm__ IndexT* writeOffsets;
    __gm__ IndexT* blockSums;
    int64_t lengthsSize;
    int64_t indicesSize;
    int64_t batchSize;
    int64_t mySize;
    int64_t newLengthsSize;
};

constexpr int32_t SMALL_DATA_THRESHOLD_INT32 = 24 * MAX_THREADS_PER_BLOCK;
constexpr int32_t SMALL_DATA_THRESHOLD_INT64 = 44 * MAX_THREADS_PER_BLOCK;

template <typename IndexT>
__aicore__ inline void RunParallelExclusiveScan(
    __gm__ IndexT* input, __gm__ IndexT* output, __gm__ IndexT* blockSums, __ubuf__ IndexT* sharedMemory, int64_t length)
{
    if (length <= 0) {
        if (AscendC::GetBlockIdx() == 0) {
            output[0] = static_cast<IndexT>(0);
        }
        return;
    }

    constexpr int32_t BLOCK_THREADS = MAX_THREADS_PER_BLOCK;
    constexpr int32_t ELEMENTS_PER_THREAD = AsynchronousCompleteCumsumSimt::MAX_ELEMENTS_PER_THREAD;
    const bool isInt32Type = std::is_same<IndexT, int32_t>::value;
    const int64_t smallThreshold = isInt32Type ? SMALL_DATA_THRESHOLD_INT32 : SMALL_DATA_THRESHOLD_INT64;
    const bool isSmall = (length <= smallThreshold);
    const int64_t perBlockCapacity = isSmall
        ? static_cast<int64_t>(BLOCK_THREADS)
        : static_cast<int64_t>(BLOCK_THREADS) * ELEMENTS_PER_THREAD;

    const int32_t totalLength = static_cast<int32_t>(length);
    const int32_t totalBlocks =
        static_cast<int32_t>((length + perBlockCapacity - 1) / perBlockCapacity);
    if (totalBlocks <= 0) {
        if (AscendC::GetBlockIdx() == 0) {
            output[0] = static_cast<IndexT>(0);
        }
        return;
    }

    int32_t coreNum = static_cast<int32_t>(AscendC::Simt::GetBlockNum());
    coreNum = (coreNum <= 0) ? 1 : coreNum;
    const int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
    const bool useSmallMode = isSmall && (coreNum >= totalBlocks);

    if (useSmallMode) {
        AscendC::Simt::VF_CALL<AsynchronousCompleteCumsumSimt::SimtSmallDataCompute<IndexT>>(
            THREAD_CONFIG, input, output, blockSums, sharedMemory, totalLength);
        if (totalBlocks > 1) {
            AscendC::SyncAll();
            AscendC::Simt::VF_CALL<AsynchronousCompleteCumsumSimt::SimtSmallDataUpdate<IndexT>>(
                THREAD_CONFIG, output, blockSums, totalLength);
        }
        return;
    }

    const int32_t blocksPerCore = totalBlocks / coreNum;
    const int32_t remainderBlocks = totalBlocks % coreNum;
    const int32_t curBlocksCount = (coreId < remainderBlocks) ? (blocksPerCore + 1) : blocksPerCore;
    const int32_t blockStartIdx =
        coreId * blocksPerCore + ((coreId < remainderBlocks) ? coreId : remainderBlocks);

    if (curBlocksCount > 0) {
        AscendC::Simt::VF_CALL<AsynchronousCompleteCumsumSimt::SimtLargeDataCompute<IndexT>>(
            THREAD_CONFIG,
            input,
            output,
            blockSums,
            sharedMemory,
            totalLength,
            totalBlocks,
            blockStartIdx,
            curBlocksCount);
    }
    AscendC::SyncAll();
    if (curBlocksCount > 0) {
        AscendC::Simt::VF_CALL<AsynchronousCompleteCumsumSimt::SimtLargeDataUpdate<IndexT>>(
            THREAD_CONFIG,
            output,
            blockSums,
            totalLength,
            totalBlocks,
            blockStartIdx,
            curBlocksCount);
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtFillZeros(
    __gm__ IndexT* data, int64_t size)
{
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    for (int64_t idx = threadIdx; idx < size; idx += blockDim) {
        data[idx] = static_cast<IndexT>(0);
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtCopyArray(
    const __gm__ IndexT* src, __gm__ IndexT* dst, int64_t size)
{
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    for (int64_t idx = threadIdx; idx < size; idx += blockDim) {
        dst[idx] = src[idx];
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtComputeNewLengths(
    const __gm__ IndexT* blockSizes,
    const __gm__ IndexT* offsets,
    const __gm__ IndexT* indices,
    __gm__ IndexT* newLengths,
    int64_t lengthsSize,
    int64_t batchSize,
    int64_t mySize)
{
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    const UnsignedIndexT<IndexT> mySizeUnsigned = static_cast<UnsignedIndexT<IndexT>>(static_cast<int64_t>(mySize));

    for (int64_t bt = threadIdx; bt < lengthsSize; bt += blockDim) {
        const int64_t featureIndex = bt / batchSize;
        const IndexT blkSizeVal = blockSizes[featureIndex];
        if (blkSizeVal < 0) {
            continue;
        }
        const int64_t rowStart = static_cast<int64_t>(offsets[bt]);
        const int64_t rowEnd = static_cast<int64_t>(offsets[bt + 1]);
        for (int64_t i = rowStart; i < rowEnd; ++i) {
            const UnsignedIndexT<IndexT> idxUnsigned = static_cast<UnsignedIndexT<IndexT>>(indices[i]);
            const UnsignedIndexT<IndexT> bucket = ComputeBucketId(idxUnsigned, blkSizeVal, mySizeUnsigned);
            const int64_t slot = static_cast<int64_t>(bucket) * lengthsSize + bt;
            newLengths[slot] += static_cast<IndexT>(1);
        }
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtScatterNewIndices(
    const __gm__ IndexT* blockSizes,
    const __gm__ IndexT* offsets,
    const __gm__ IndexT* indices,
    __gm__ IndexT* writeOffsets,
    __gm__ IndexT* newIndices,
    int64_t lengthsSize,
    int64_t batchSize,
    int64_t mySize,
    int64_t indicesSize)
{
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    const UnsignedIndexT<IndexT> mySizeUnsigned = static_cast<UnsignedIndexT<IndexT>>(static_cast<int64_t>(mySize));

    for (int64_t bt = threadIdx; bt < lengthsSize; bt += blockDim) {
        const int64_t featureIndex = bt / batchSize;
        const IndexT blkSizeVal = blockSizes[featureIndex];
        if (blkSizeVal < 0) {
            continue;
        }
        const int64_t rowStart = static_cast<int64_t>(offsets[bt]);
        const int64_t rowEnd = static_cast<int64_t>(offsets[bt + 1]);
        for (int64_t i = rowStart; i < rowEnd; ++i) {
            const UnsignedIndexT<IndexT> idxUnsigned = static_cast<UnsignedIndexT<IndexT>>(indices[i]);
            const UnsignedIndexT<IndexT> bucket = ComputeBucketId(idxUnsigned, blkSizeVal, mySizeUnsigned);
            const IndexT mappedIndex = ComputeRemappedIndex(idxUnsigned, blkSizeVal, mySizeUnsigned);
            const int64_t slot = static_cast<int64_t>(bucket) * lengthsSize + bt;
            IndexT writeCursor = writeOffsets[slot];
            if (static_cast<int64_t>(writeCursor) < indicesSize) {
                newIndices[writeCursor] = mappedIndex;
                writeOffsets[slot] = writeCursor + static_cast<IndexT>(1);
            }
        }
    }
}

template <typename IndexT>
__aicore__ inline void RunSimtKernel(KernelArgs<IndexT>& args)
{
    AscendC::TPipe pipe;
    const uint32_t sharedSizeInBytes = (MAX_THREADS_PER_BLOCK + 1) * sizeof(IndexT);
    AscendC::TBuf<AscendC::TPosition::VECCALC> sharedMem;
    pipe.InitBuffer(sharedMem, sharedSizeInBytes);
    AscendC::LocalTensor<IndexT> sharedTensor = sharedMem.Get<IndexT>();
    __ubuf__ IndexT* sharedMemory = reinterpret_cast<__ubuf__ IndexT*>(sharedTensor.GetPhyAddr());
    const bool isLeaderCore = (AscendC::GetBlockIdx() == 0);

    // 1) 对 lengths 做前缀和得到 offsets
    RunParallelExclusiveScan(args.lengths, args.offsets, args.blockSums, sharedMemory, args.lengthsSize);
    AscendC::SyncAll();

    // 2) 清零 new_lengths 并统计各 (bucket,row) 的元素个数（仅 leader 核执行）
    if (isLeaderCore) {
        AscendC::Simt::VF_CALL<SimtFillZeros<IndexT>>(THREAD_CONFIG, args.newLengths, args.newLengthsSize);
        AscendC::Simt::VF_CALL<SimtComputeNewLengths<IndexT>>(
            THREAD_CONFIG, args.blockSizes, args.offsets, args.indices,
            args.newLengths, args.lengthsSize, args.batchSize, args.mySize);
    }
    AscendC::SyncAll();

    // 3) 对 new_lengths 做前缀和，得到 bucket 化后的 offsets
    RunParallelExclusiveScan(args.newLengths, args.newOffsets, args.blockSums, sharedMemory, args.newLengthsSize);
    AscendC::SyncAll();

    // 4) 将 new_offsets 复制到 writeOffsets，后续 scatter 时逐行自增
    if (isLeaderCore) {
        AscendC::Simt::VF_CALL<SimtCopyArray<IndexT>>(
            THREAD_CONFIG, args.newOffsets, args.writeOffsets, args.newLengthsSize);
        const IndexT totalElems = args.newOffsets[args.newLengthsSize];
        args.blockSums[0] = (static_cast<int64_t>(totalElems) == args.indicesSize) ?
            static_cast<IndexT>(0) : static_cast<IndexT>(1);
    }
    AscendC::SyncAll();
    if (args.blockSums[0] != static_cast<IndexT>(0)) {
        return;
    }

    // 5) 再次遍历 indices，按 bucket 顺序写出 new_indices
    if (isLeaderCore) {
        AscendC::Simt::VF_CALL<SimtScatterNewIndices<IndexT>>(
            THREAD_CONFIG,
            args.blockSizes,
            args.offsets,
            args.indices,
            args.writeOffsets,
            args.newIndices,
            args.lengthsSize,
            args.batchSize,
            args.mySize,
            args.indicesSize);
    }
}

} // namespace BlockBucketizeSimt

} // namespace

extern "C" __global__ __aicore__ void block_bucketize_sparse_features(
    GM_ADDR lengths,
    GM_ADDR indices,
    GM_ADDR block_sizes,
    GM_ADDR new_lengths,
    GM_ADDR new_indices,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.isInt32) {
        RUN_SIMT_KERNEL(int32_t);
    } else {
        RUN_SIMT_KERNEL(int64_t);
    }
}
