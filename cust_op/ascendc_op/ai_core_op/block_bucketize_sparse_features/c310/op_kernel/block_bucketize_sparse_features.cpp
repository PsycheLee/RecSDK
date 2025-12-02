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
#include <limits>

#include "asynchronous_complete_cumsum_kernel.h"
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

constexpr int32_t SIMD_TILE_BYTES = 4096;
constexpr int32_t SIMD_COPY_ALIGN_BYTES = 32;
constexpr int32_t DATA_ALIGN_BYTES = 32;

template <typename IndexT>
using UnsignedIndexT = typename std::make_unsigned<IndexT>::type;

template <typename IndexT>
__aicore__ inline int64_t GetAlignedSimdLength(int64_t elementCount)
{
    const int64_t bytes = elementCount * static_cast<int64_t>(sizeof(IndexT));
    const int64_t alignedBytes = (bytes / SIMD_COPY_ALIGN_BYTES) * SIMD_COPY_ALIGN_BYTES;
    return alignedBytes / static_cast<int64_t>(sizeof(IndexT));
}

template <typename IndexT>
__aicore__ inline uint32_t GetTailCopyBytes(int64_t tailElements)
{
    return static_cast<uint32_t>(tailElements * static_cast<int64_t>(sizeof(IndexT)));
}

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

struct WorkRange {
    int64_t begin;
    int64_t end;
};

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

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtExclusiveScan(
    const __gm__ IndexT* input, __gm__ IndexT* output, __ubuf__ IndexT* sharedMemory, int64_t length)
{
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    __ubuf__ IndexT* tileBuffer = sharedMemory;
    __ubuf__ IndexT* blockState = sharedMemory + blockDim;

    if (threadIdx == 0) {
        blockState[0] = static_cast<IndexT>(0);
    }
    AscendC::Simt::ThreadBarrier();

    for (int64_t tileStart = 0; tileStart < length; tileStart += blockDim) {
        int32_t remaining = static_cast<int32_t>(length - tileStart);
        remaining = remaining < 0 ? 0 : remaining;
        const int32_t activeCount = (remaining > blockDim) ? blockDim : remaining;
        const bool isActive = (threadIdx < activeCount);
        const int64_t index = tileStart + threadIdx;
        IndexT value = static_cast<IndexT>(0);
        if (isActive) {
            value = input[index];
        }
        tileBuffer[threadIdx] = value;
        AscendC::Simt::ThreadBarrier();

        for (int32_t offset = 1; offset < blockDim; offset <<= 1) {
            IndexT temp = static_cast<IndexT>(0);
            if (isActive && threadIdx >= offset) {
                temp = tileBuffer[threadIdx - offset];
            }
            AscendC::Simt::ThreadBarrier();
            if (isActive) {
                tileBuffer[threadIdx] += temp;
            }
            AscendC::Simt::ThreadBarrier();
        }

        const IndexT prefixBase = blockState[0];
        if (isActive) {
            const IndexT inclusive = tileBuffer[threadIdx];
            const IndexT exclusive = prefixBase + inclusive - value;
            output[index] = exclusive;
        }
        AscendC::Simt::ThreadBarrier();

        if (threadIdx == 0) {
            const IndexT tileSum = (activeCount > 0) ? tileBuffer[activeCount - 1] : static_cast<IndexT>(0);
            blockState[0] = prefixBase + tileSum;
        }
        AscendC::Simt::ThreadBarrier();
    }

    if (threadIdx == 0) {
        output[length] = blockState[0];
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

__aicore__ inline void ComputeWorkRange(int64_t totalSize, int32_t coreId, int32_t coreNum, WorkRange &range)
{
    if (totalSize <= 0 || coreNum <= 0 || coreId < 0 || coreId >= coreNum) {
        range = {0, 0};
        return;
    }
    const int64_t base = totalSize / coreNum;
    const int64_t remainder = totalSize % coreNum;
    const int64_t extra = (coreId < remainder) ? 1 : 0;
    const int64_t begin = coreId * base + ((coreId < remainder) ? coreId : remainder);

    range = {begin, begin + base + extra};
    return;
}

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
    const int64_t int32Limit = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    ASCENDC_ASSERT(length <= int32Limit, "RunParallelExclusiveScan only supports length within int32 range");
    const bool isInt32Type = std::is_same<IndexT, int32_t>::value;
    const int64_t smallThreshold = isInt32Type ? SMALL_DATA_THRESHOLD_INT32 : SMALL_DATA_THRESHOLD_INT64;
    const int32_t totalLength = static_cast<int32_t>(length);
    const bool isSmall = (length <= smallThreshold);
    const int64_t perBlockCapacitySmall = static_cast<int64_t>(BLOCK_THREADS);
    const int64_t perBlockCapacityLarge = static_cast<int64_t>(BLOCK_THREADS) * ELEMENTS_PER_THREAD;

    const int32_t totalBlocksSmall =
        static_cast<int32_t>((length + perBlockCapacitySmall - 1) / perBlockCapacitySmall);
    const int32_t totalBlocksLarge =
        static_cast<int32_t>((length + perBlockCapacityLarge - 1) / perBlockCapacityLarge);

    int32_t totalBlocks = isSmall ? totalBlocksSmall : totalBlocksLarge;
    if (totalBlocks <= 0) {
        if (AscendC::GetBlockIdx() == 0) {
            output[0] = static_cast<IndexT>(0);
        }
        return;
    }

    int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    coreNum = (coreNum <= 0) ? 1 : coreNum;
    const int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
    const bool useSmallMode = isSmall && (coreNum >= totalBlocks);

    if (useSmallMode) {
        AscendC::Simt::VF_CALL<AsynchronousCompleteCumsumSimt::SimtSmallDataCompute<IndexT>>(
            THREAD_CONFIG, input, output, blockSums, sharedMemory, totalLength, totalBlocks);
        if (totalBlocks > 1) {
            AscendC::SyncAll();
            AscendC::Simt::VF_CALL<AsynchronousCompleteCumsumSimt::SimtSmallDataUpdate<IndexT>>(
                THREAD_CONFIG, output, blockSums, totalLength, totalBlocks);
        }
        return;
    }

    if (isSmall) {
        totalBlocks = totalBlocksLarge;
        if (totalBlocks <= 0) {
            if (AscendC::GetBlockIdx() == 0) {
                output[0] = static_cast<IndexT>(0);
            }
            return;
        }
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
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtFillZerosRange(
    __gm__ IndexT* data, int64_t start, int64_t end)
{
    if (end <= start) {
        return;
    }
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    for (int64_t idx = start + threadIdx; idx < end; idx += blockDim) {
        data[idx] = static_cast<IndexT>(0);
    }
}

template <typename IndexT>
__aicore__ inline void SimtZeroRowsBucketsRange(
    __gm__ IndexT* data, int64_t totalSize, const AscendC::LocalTensor<IndexT>& zeroTile, int64_t tileElems)
{
    if (totalSize <= 0 || tileElems <= 0) {
        return;
    }

    const int32_t coreNumRaw = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t coreNum = (coreNumRaw <= 0) ? 1 : coreNumRaw;
    const int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());

    const int64_t elemsPerCore = totalSize / coreNum;
    const int64_t remainder = totalSize % coreNum;
    const int64_t myLength = elemsPerCore + ((coreId < remainder) ? 1 : 0);
    if (myLength <= 0) {
        return;
    }
    const int64_t startOffset = coreId * elemsPerCore + ((coreId < remainder) ? coreId : remainder);
    AscendC::GlobalTensor<IndexT> dstTensor;
    dstTensor.SetGlobalBuffer(data + startOffset, myLength);

    const int64_t fullTiles = myLength / tileElems;
    const int64_t tailElems = myLength % tileElems;
    for (int64_t tileIdx = 0; tileIdx < fullTiles; ++tileIdx) {
        DataCopy(dstTensor, zeroTile, tileElems);
        dstTensor = dstTensor[tileElems];
    }
    if (tailElems > 0) {
        const int64_t alignedElems = GetAlignedSimdLength<IndexT>(tailElems);
        if (alignedElems > 0) {
            DataCopy(dstTensor, zeroTile, alignedElems);
        }
        if (tailElems > alignedElems) {
            const uint32_t tailBytes = GetTailCopyBytes<IndexT>(tailElems - alignedElems);
            if (tailBytes > 0) {
                const DataCopyExtParams copyParams{1, tailBytes, 0, 0, 0};
                DataCopyPad(dstTensor[alignedElems], zeroTile[alignedElems], copyParams);
            }
        }
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtCopyArrayRange(
    const __gm__ IndexT* src, __gm__ IndexT* dst, int64_t start, int64_t end)
{
    if (end <= start) {
        return;
    }
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    if (threadIdx != 0) {
        return;
    }
    const int64_t copyLength = end - start;
    if (copyLength <= 0) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> copyBufHolder;
    pipe.InitBuffer(copyBufHolder, SIMD_TILE_BYTES);
    AscendC::LocalTensor<IndexT> localTile = copyBufHolder.Get<IndexT>();
    const int64_t tileElems = SIMD_TILE_BYTES / static_cast<int64_t>(sizeof(IndexT));
    AscendC::GlobalTensor<IndexT> dstTensor;
    dstTensor.SetGlobalBuffer(dst + start, copyLength);
    AscendC::GlobalTensor<IndexT> srcTensor;
    // The const_cast is safe because the source buffer is never modified.
    srcTensor.SetGlobalBuffer(const_cast<__gm__ IndexT*>(src + start), copyLength);
    const DataCopyPadExtParams<IndexT> padExtParams{false, 0, 0, 0};
    int64_t remaining = copyLength;
    while (remaining > 0) {
        const int64_t chunkElems = (remaining > tileElems) ? tileElems : remaining;
        const int64_t alignedElems = GetAlignedSimdLength<IndexT>(chunkElems);
        if (alignedElems > 0) {
            DataCopy(localTile, srcTensor, alignedElems);
            DataCopy(dstTensor, localTile, alignedElems);
        }
        if (chunkElems > alignedElems) {
            const int64_t tailElems = chunkElems - alignedElems;
            const uint32_t tailBytes = GetTailCopyBytes<IndexT>(tailElems);
            if (tailBytes > 0) {
                const DataCopyExtParams copyParams{1, tailBytes, 0, 0, 0};
                DataCopyPad(localTile[alignedElems], srcTensor[alignedElems], copyParams, padExtParams);
                DataCopyPad(dstTensor[alignedElems], localTile[alignedElems], copyParams);
            }
        }
        srcTensor = srcTensor[chunkElems];
        dstTensor = dstTensor[chunkElems];
        remaining -= chunkElems;
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtComputeNewLengthsRange(
    const __gm__ IndexT* blockSizes,
    const __gm__ IndexT* offsets,
    const __gm__ IndexT* indices,
    __gm__ IndexT* newLengths,
    int64_t lengthsSize,
    int64_t batchSize,
    int64_t mySize,
    int64_t rowBegin,
    int64_t rowEnd)
{
    if (rowEnd <= rowBegin) {
        return;
    }
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    const UnsignedIndexT<IndexT> mySizeUnsigned = static_cast<UnsignedIndexT<IndexT>>(static_cast<int64_t>(mySize));

    const int64_t clampedEnd = (rowEnd > lengthsSize) ? lengthsSize : rowEnd;
    for (int64_t bt = rowBegin + threadIdx; bt < clampedEnd; bt += blockDim) {
        const int64_t featureIndex = bt / batchSize;
        const IndexT blkSizeVal = blockSizes[featureIndex];
        if (blkSizeVal < 0) {
            continue;
        }
        const int64_t rowStart = static_cast<int64_t>(offsets[bt]);
        const int64_t rowEndRow = static_cast<int64_t>(offsets[bt + 1]);
        for (int64_t i = rowStart; i < rowEndRow; ++i) {
            const UnsignedIndexT<IndexT> idxUnsigned = static_cast<UnsignedIndexT<IndexT>>(indices[i]);
            const UnsignedIndexT<IndexT> bucket = ComputeBucketId(idxUnsigned, blkSizeVal, mySizeUnsigned);
            const int64_t slot = static_cast<int64_t>(bucket) * lengthsSize + bt;
            newLengths[slot] += static_cast<IndexT>(1);
        }
    }
}

template <typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtScatterNewIndicesRange(
    const __gm__ IndexT* blockSizes,
    const __gm__ IndexT* offsets,
    const __gm__ IndexT* indices,
    __gm__ IndexT* writeOffsets,
    __gm__ IndexT* newIndices,
    int64_t lengthsSize,
    int64_t batchSize,
    int64_t mySize,
    int64_t indicesSize,
    int64_t rowBegin,
    int64_t rowEnd)
{
    if (rowEnd <= rowBegin) {
        return;
    }
    const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
    const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
    const UnsignedIndexT<IndexT> mySizeUnsigned = static_cast<UnsignedIndexT<IndexT>>(static_cast<int64_t>(mySize));

    const int64_t clampedEnd = (rowEnd > lengthsSize) ? lengthsSize : rowEnd;
    for (int64_t bt = rowBegin + threadIdx; bt < clampedEnd; bt += blockDim) {
        const int64_t featureIndex = bt / batchSize;
        const IndexT blkSizeVal = blockSizes[featureIndex];
        if (blkSizeVal < 0) {
            continue;
        }
        const int64_t rowStart = static_cast<int64_t>(offsets[bt]);
        const int64_t rowEndRow = static_cast<int64_t>(offsets[bt + 1]);
        for (int64_t i = rowStart; i < rowEndRow; ++i) {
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

constexpr bool STAGE1_LENGTH_SUM_SIGCORE = false;
constexpr bool STAGE2_ZERO_NEW_LENGTH_SIGCORE = false;
constexpr bool STAGE3_COMPUTE_NEW_LENGTH_SIGCORE = false;
constexpr bool STAGE4_COMPUTE_NEW_OFFSET_SIGCORE = false;
constexpr bool STAGE5_COPY_OFFSET_SIGCORE = false;
constexpr bool STAGE7_COMPUTE_NEW_INDICES_SIGCORE = false;

template <typename IndexT>
__aicore__ inline void RunSimtKernel(KernelArgs<IndexT>& args)
{
    AscendC::TPipe pipe;
    const uint32_t sharedSizeInBytes = (MAX_THREADS_PER_BLOCK + 1) * sizeof(IndexT);
    AscendC::TBuf<AscendC::TPosition::VECCALC> sharedMem;
    pipe.InitBuffer(sharedMem, sharedSizeInBytes);
    AscendC::LocalTensor<IndexT> sharedTensor = sharedMem.Get<IndexT>();
    __ubuf__ IndexT* sharedMemory = reinterpret_cast<__ubuf__ IndexT*>(sharedTensor.GetPhyAddr());
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBufHolder;
    pipe.InitBuffer(zeroBufHolder, SIMD_TILE_BYTES);
    AscendC::LocalTensor<IndexT> zeroTile = zeroBufHolder.Get<IndexT>();
    const int64_t zeroTileElems = SIMD_TILE_BYTES / static_cast<int64_t>(sizeof(IndexT));
    Duplicate(zeroTile, static_cast<IndexT>(0), static_cast<int32_t>(zeroTileElems));
    const int32_t coreNumRaw = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t coreNum = (coreNumRaw <= 0) ? 1 : coreNumRaw;
    const int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
    const bool isLeaderCore = (coreId == 0);

    WorkRange rowRange = {0};
    ComputeWorkRange(args.lengthsSize, coreId, coreNum, rowRange);
    WorkRange copyRange = {0};
    ComputeWorkRange(args.newLengthsSize, coreId, coreNum, copyRange);

    // 1) 对 lengths 做前缀和得到 offsets
    RunParallelExclusiveScan(args.lengths, args.offsets, args.blockSums, sharedMemory, args.lengthsSize);
    AscendC::SyncAll();

    // 2) 清零 new_lengths
    SimtZeroRowsBucketsRange<IndexT>(
        THREAD_CONFIG, args.newLengths, args.newLengthsSize, zeroTile, zeroTileElems);
    AscendC::SyncAll();

    // 3) 遍历原始 indices，统计各 (bucket,row) 的元素个数
    AscendC::Simt::VF_CALL<SimtComputeNewLengthsRange<IndexT>>(
        THREAD_CONFIG,
        args.blockSizes,
        args.offsets,
        args.indices,
        args.newLengths,
        args.lengthsSize,
        args.batchSize,
        args.mySize,
        rowRange.begin,
        rowRange.end);
    AscendC::SyncAll();

    // 4) 对 new_lengths 做前缀和，得到 bucket 化后的 offsets
    RunParallelExclusiveScan(args.newLengths, args.newOffsets, args.blockSums, sharedMemory, args.newLengthsSize);
    AscendC::SyncAll();

    // 5) 将 new_offsets 复制到 writeOffsets，后续 scatter 时逐行自增
    AscendC::Simt::VF_CALL<SimtCopyArrayRange<IndexT>>(
        THREAD_CONFIG, args.newOffsets, args.writeOffsets, copyRange.begin, copyRange.end);
    AscendC::SyncAll();

    // 6) 对所有核计算完的 new_offsets 后的结果进行校验
    if (isLeaderCore) {
        const IndexT totalElems = args.newOffsets[args.newLengthsSize];
        const bool countMatch = (static_cast<int64_t>(totalElems) == args.indicesSize);
        ASCENDC_ASSERT(countMatch, "new_offsets total mismatch indices size");
    }
    AscendC::SyncAll();

    // 7) 再次遍历 indices，按 bucket 顺序写出 new_indices
    AscendC::Simt::VF_CALL<SimtScatterNewIndicesRange<IndexT>>(
        THREAD_CONFIG,
        args.blockSizes,
        args.offsets,
        args.indices,
        args.writeOffsets,
        args.newIndices,
        args.lengthsSize,
        args.batchSize,
        args.mySize,
        args.indicesSize,
        rowRange.begin,
        rowRange.end);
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
