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

#ifndef BLOCK_BUCKETIZE_SPARSE_FEATURES_KERNEL_H
#define BLOCK_BUCKETIZE_SPARSE_FEATURES_KERNEL_H

#include <cstdint>
#include <type_traits>
#include <limits>

#include "kernel_operator.h"

using namespace AscendC;

template <typename IndexT>
class BlockBucketizeSparseFeaturesKernel {
public:
    static constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
    static constexpr int32_t SIMD_TILE_BYTES = 4096;
    static constexpr int32_t SIMD_COPY_ALIGN_BYTES = 32;
    static constexpr int32_t DATA_ALIGN_BYTES = 32;

    struct KernelArgs {
        __gm__ IndexT* lengths;
        __gm__ IndexT* indices;
        __gm__ IndexT* blockSizes;
        __gm__ IndexT* newLengths;
        __gm__ IndexT* newIndices;
        __gm__ IndexT* unbucketizePermute;
        __gm__ float* weights;
        __gm__ float* newWeights;
        __gm__ IndexT* newPos;
        __gm__ IndexT* offsets;
        __gm__ IndexT* newOffsets;
        __gm__ IndexT* writeOffsets;
        int64_t lengthsSize;
        int64_t indicesSize;
        int64_t batchSize;
        int64_t mySize;
        int64_t newLengthsSize;
        bool sequenceEnabled;
        bool weightsEnabled;
        bool bucketizePosEnabled;
    };

    struct WorkRange {
        int64_t begin;
        int64_t end;
    };

    __aicore__ inline BlockBucketizeSparseFeaturesKernel(KernelArgs<IndexT>& args)
        : lengths(args.lengths),
          indices(args.indices),
          blockSizes(args.blockSizes),
          newLengths(args.newLengths),
          newIndices(args.newIndices),
          unbucketizePermute(args.unbucketizePermute),
          weights(args.weights),
          newWeights(args.newWeights),
          newPos(args.newPos),
          offsets(args.offsets),
          newOffsets(args.newOffsets),
          writeOffsets(args.writeOffsets),
          lengthsSize(args.lengthsSize),
          indicesSize(args.indicesSize),
          batchSize(args.batchSize),
          mySize(args.mySize),
          newLengthsSize(args.newLengthsSize),
          sequenceEnabled(args.sequenceEnabled),
          weightsEnabled(args.weightsEnabled),
          bucketizePosEnabled(args.bucketizePosEnabled)
    {
        pipe.InitBuffer(sharedMem, (MAX_THREADS_PER_BLOCK + 1) * sizeof(IndexT));
        sharedTensor = sharedMem.Get<IndexT>();
        sharedMemory = reinterpret_cast<__ubuf__ IndexT*>(sharedTensor.GetPhyAddr());

        pipe.InitBuffer(zeroBufHolder, SIMD_TILE_BYTES);
        zeroTile = zeroBufHolder.Get<IndexT>();
        const int64_t zeroTileElems = SIMD_TILE_BYTES / static_cast<int64_t>(sizeof(IndexT));
        Duplicate(zeroTile, static_cast<IndexT>(0), static_cast<int32_t>(zeroTileElems));
    }

    __aicore__ inline void Process()
    {
        const int64_t zeroTileElems = SIMD_TILE_BYTES / static_cast<int64_t>(sizeof(IndexT));
        const int32_t coreNumRaw = static_cast<int32_t>(AscendC::GetBlockNum());
        const int32_t coreNum = (coreNumRaw <= 0) ? 1 : coreNumRaw;
        const int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
        const bool isLeaderCore = (coreId == 0);

        WorkRange rowRange = {0};
        ComputeWorkRange(lengthsSize, coreId, coreNum, rowRange);

        // Stage 1: 对lengths做前缀和得到offsets
        if (isLeaderCore) {
            AscendC::Simt::VF_CALL<SimtExclusiveScan>(
                AscendC::Simt::Dim3{MAX_THREADS_PER_BLOCK, 1, 1}, lengths, offsets, sharedMemory, lengthsSize);
        }
        AscendC::SyncAll();

        // Stage 2: 清零new_lengths
        SimdZeroRowsBucketsRange(newLengths, newLengthsSize, zeroTile, zeroTileElems);
        AscendC::SyncAll();

        // Stage 3: 遍历原始indices，统计各(bucket,row)的元素个数
        AscendC::Simt::VF_CALL<SimtComputeNewLengthsRange>(
            AscendC::Simt::Dim3{MAX_THREADS_PER_BLOCK, 1, 1},
            blockSizes,
            offsets,
            indices,
            newLengths,
            lengthsSize,
            batchSize,
            mySize,
            rowRange.begin,
            rowRange.end);
        AscendC::SyncAll();

        // Stage 4: 对new_lengths做前缀和，得到bucket化后的offsets
        if (isLeaderCore) {
            AscendC::Simt::VF_CALL<SimtExclusiveScan>(
                AscendC::Simt::Dim3{MAX_THREADS_PER_BLOCK, 1, 1}, newLengths, newOffsets, sharedMemory, newLengthsSize);
        }
        AscendC::SyncAll();

        // Stage 5: 将new_offsets复制到writeOffsets，后续scatter时逐行自增
        SimdCopyArrayRange(newOffsets, writeOffsets, newLengthsSize);
        AscendC::SyncAll();

        // Stage 6: 校验new_offsets总数是否匹配indices大小
        if (isLeaderCore) {
            const IndexT totalElems = newOffsets[newLengthsSize];
            const bool countMatch = (static_cast<int64_t>(totalElems) == indicesSize);
            ASCENDC_ASSERT(countMatch, "new_offsets total mismatch indices size");
        }
        AscendC::SyncAll();

        // Stage 7: 再次遍历indices，按bucket顺序写出new_indices
        AscendC::Simt::VF_CALL<SimtScatterNewIndicesRowsAtomic>(
            AscendC::Simt::Dim3{MAX_THREADS_PER_BLOCK, 1, 1},
            blockSizes,
            offsets,
            indices,
            weights,
            newWeights,
            newPos,
            writeOffsets,
            newIndices,
            unbucketizePermute,
            lengthsSize,
            batchSize,
            mySize,
            indicesSize,
            rowRange.begin,
            rowRange.end,
            sequenceEnabled,
            weightsEnabled,
            bucketizePosEnabled);
    }
private:
    __gm__ IndexT* lengths;
    __gm__ IndexT* indices;
    __gm__ IndexT* blockSizes;
    __gm__ IndexT* newLengths;
    __gm__ IndexT* newIndices;
    __gm__ IndexT* unbucketizePermute;
    __gm__ float* weights;
    __gm__ float* newWeights;
    __gm__ IndexT* newPos;
    __gm__ IndexT* offsets;
    __gm__ IndexT* newOffsets;
    __gm__ IndexT* writeOffsets;
    int64_t lengthsSize;
    int64_t indicesSize;
    int64_t batchSize;
    int64_t mySize;
    int64_t newLengthsSize;
    bool sequenceEnabled;
    bool weightsEnabled;
    bool bucketizePosEnabled;

    TPipe pipe;
    TBuf<TPosition::VECCALC> sharedMem;
    LocalTensor<IndexT> sharedTensor;
    __ubuf__ IndexT* sharedMemory;
    TBuf<TPosition::VECCALC> zeroBufHolder;
    LocalTensor<IndexT> zeroTile;

    __aicore__ static inline int64_t GetAlignedSimdLength(int64_t elementCount)
    {
        const int64_t bytes = elementCount * static_cast<int64_t>(sizeof(IndexT));
        const int64_t alignedBytes = (bytes / SIMD_COPY_ALIGN_BYTES) * SIMD_COPY_ALIGN_BYTES;
        return alignedBytes / static_cast<int64_t>(sizeof(IndexT));
    }

    __aicore__ static inline uint32_t GetTailCopyBytes(int64_t tailElements)
    {
        return static_cast<uint32_t>(tailElements * static_cast<int64_t>(sizeof(IndexT)));
    }

    __aicore__ static inline IndexT ComputeBucketId(
        IndexT idx, IndexT blkSize, IndexT mySize)
    {
        if (mySize == 0) {
            return 0;
        }
        if (blkSize == 0) {
            return idx % mySize;
        }
        const IndexT blkSizeUnsigned = static_cast<IndexT>(static_cast<int64_t>(blkSize));
        const IndexT globalIdxSize = blkSizeUnsigned * mySize;
        return (blkSizeUnsigned != 0 && idx < globalIdxSize) ? (idx / blkSizeUnsigned) : (idx % mySize);
    }

    __aicore__ static inline IndexT ComputeRemappedIndex(
        IndexT idx, IndexT blkSize, IndexT mySize)
    {
        if (blkSize == 0) {
            return static_cast<IndexT>(idx / mySize);
        }
        const IndexT blkSizeUnsigned = static_cast<IndexT>(static_cast<int64_t>(blkSize));
        const IndexT globalIdxSize = blkSizeUnsigned * mySize;
        if (blkSizeUnsigned != 0 && idx < globalIdxSize) {
            return static_cast<IndexT>(idx % blkSizeUnsigned);
        }
        return static_cast<IndexT>(idx / mySize);
    }

    __simt_vf__ __aicore__ static LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtExclusiveScan(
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

    __aicore__ static inline void ComputeWorkRange(int64_t totalSize, int32_t coreId, int32_t coreNum, WorkRange &range)
    {
        if (totalSize <= 0 || coreNum <= 0 || coreId < 0 || coreId >= coreNum) {
            range = {0, 0};
            return;
        }
        const int64_t base = totalSize / coreNum;
        const int64_t remainder = totalSize % coreNum;
        const int64_t begin = coreId * base + ((coreId < remainder) ? coreId : remainder);
        range = {begin, begin + base + ((coreId < remainder) ? 1 : 0)};
    }

    __aicore__ static inline void GetCoreInfo(int32_t& coreNum, int32_t& coreId, int64_t totalSize,
                                        int64_t& myLength, int64_t& startOffset)
    {
        const int32_t coreNumRaw = static_cast<int32_t>(AscendC::GetBlockNum());
        coreNum = (coreNumRaw <= 0) ? 1 : coreNumRaw;
        coreId = static_cast<int32_t>(AscendC::GetBlockIdx());

        const int64_t elemsPerCore = totalSize / coreNum;
        const int64_t remainder = totalSize % coreNum;
        myLength = elemsPerCore + ((coreId < remainder) ? 1 : 0);
        startOffset = coreId * elemsPerCore + ((coreId < remainder) ? coreId : remainder);
    }

    __aicore__ static inline void SimdZeroRowsBucketsRange(
        __gm__ IndexT* data, int64_t totalSize, const AscendC::LocalTensor<IndexT>& zeroTile, int64_t tileElems)
    {
        if (totalSize <= 0 || tileElems <= 0) {
            return;
        }

        int32_t coreNum, coreId;
        int64_t myLength, startOffset;
        GetCoreInfo(coreNum, coreId, totalSize, myLength, startOffset);
        if (myLength <= 0) {
            return;
        }

        AscendC::GlobalTensor<IndexT> dstTensor;
        dstTensor.SetGlobalBuffer(data + startOffset, myLength);

        const int64_t fullTiles = myLength / tileElems;
        const int64_t tailElems = myLength % tileElems;
        for (int64_t tileIdx = 0; tileIdx < fullTiles; ++tileIdx) {
            DataCopy(dstTensor, zeroTile, tileElems);
            dstTensor = dstTensor[tileElems];
        }
        if (tailElems > 0) {
            const int64_t alignedElems = GetAlignedSimdLength(tailElems);
            if (alignedElems > 0) {
                DataCopy(dstTensor, zeroTile, alignedElems);
            }
            if (tailElems > alignedElems) {
                const uint32_t tailBytes = GetTailCopyBytes(tailElems - alignedElems);
                if (tailBytes > 0) {
                    const DataCopyExtParams copyParams{1, tailBytes, 0, 0, 0};
                    DataCopyPad(dstTensor[alignedElems], zeroTile[alignedElems], copyParams);
                }
            }
        }
    }

    __aicore__ static inline void CpGm2Local(const LocalTensor<IndexT>& lt, const GlobalTensor<IndexT>& gt, int64_t len)
    {
        const uint32_t totalBytes = len * sizeof(IndexT);
        const uint32_t alignLen = (totalBytes / DATA_ALIGN_BYTES) * DATA_ALIGN_BYTES;
        const uint32_t unAlignLen = totalBytes - alignLen;

        GlobalTensor<uint16_t> uint16Gt;
        uint16Gt.SetGlobalBuffer((__gm__ uint16_t*)gt.GetPhyAddr(), totalBytes / 2);
        LocalTensor<uint16_t> uint16Lt = lt.template ReinterpretCast<uint16_t>();

        if (alignLen > 0) {
            DataCopy(uint16Lt, uint16Gt, alignLen / 2);
        }
        if (unAlignLen > 0) {
            const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
            const DataCopyPadExtParams<uint16_t> dataCopyPadExtParams{false, 0, 0, 0};
            DataCopyPad(uint16Lt[alignLen / 2], uint16Gt[alignLen / 2], dataCopyExtParams, dataCopyPadExtParams);
        }
    }

    __aicore__ static inline void CpLocal2Gm(const GlobalTensor<IndexT>& gt, const LocalTensor<IndexT>& lt, int64_t len)
    {
        const uint32_t totalBytes = len * sizeof(IndexT);
        const uint32_t alignLen = (totalBytes / DATA_ALIGN_BYTES) * DATA_ALIGN_BYTES;
        const uint32_t unAlignLen = totalBytes - alignLen;

        GlobalTensor<uint16_t> uint16Gt;
        uint16Gt.SetGlobalBuffer((__gm__ uint16_t*)gt.GetPhyAddr(), totalBytes / 2);
        LocalTensor<uint16_t> uint16Lt = lt.template ReinterpretCast<uint16_t>();

        if (alignLen > 0) {
            DataCopy(uint16Gt, uint16Lt, alignLen / 2);
        }
        if (unAlignLen > 0) {
            const DataCopyExtParams dataCopyExtParams{1, unAlignLen, 0, 0, 0};
            DataCopyPad(uint16Gt[alignLen / 2], uint16Lt[alignLen / 2], dataCopyExtParams);
        }
    }

    __aicore__ inline void SimdCopyArrayRange(const __gm__ IndexT* src, __gm__ IndexT* dst, int64_t length)
    {
        if (length <= 0) {
            return;
        }
        constexpr int32_t COPY_QUEUE_DEPTH = 2;
        TPipe copyPipe;
        TQueBind<QuePosition::VECIN, QuePosition::VECOUT, COPY_QUEUE_DEPTH> copyQueue;
        copyPipe.InitBuffer(copyQueue, COPY_QUEUE_DEPTH, SIMD_TILE_BYTES);
        const int64_t tileElems = SIMD_TILE_BYTES / static_cast<int64_t>(sizeof(IndexT));

        int32_t coreNum, coreId;
        int64_t myLength, startOffset;
        GetCoreInfo(coreNum, coreId, length, myLength, startOffset);
        if (myLength <= 0) {
            return;
        }

        AscendC::GlobalTensor<IndexT> srcTensor;
        srcTensor.SetGlobalBuffer(const_cast<__gm__ IndexT*>(src + startOffset), myLength);
        AscendC::GlobalTensor<IndexT> dstTensor;
        dstTensor.SetGlobalBuffer(dst + startOffset, myLength);

        int64_t remaining = myLength;
        while (remaining > 0) {
            const int64_t chunkElems = (remaining > tileElems) ? tileElems : remaining;
            LocalTensor<IndexT> localTile = copyQueue.AllocTensor<IndexT>();
            CpGm2Local(localTile, srcTensor, chunkElems);
            copyQueue.EnQue(localTile);
            LocalTensor<IndexT> localOut = copyQueue.DeQue<IndexT>();
            CpLocal2Gm(dstTensor, localOut, chunkElems);
            copyQueue.FreeTensor(localOut);
            srcTensor = srcTensor[chunkElems];
            dstTensor = dstTensor[chunkElems];
            remaining -= chunkElems;
        }
    }

    __simt_vf__ __aicore__ static LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtComputeNewLengthsRange(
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
        const IndexT mySizeUnsigned = static_cast<IndexT>(static_cast<int64_t>(mySize));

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
                const IndexT idxUnsigned = static_cast<IndexT>(indices[i]);
                const IndexT bucket = ComputeBucketId(idxUnsigned, blkSizeVal, mySizeUnsigned);
                const int64_t slot = static_cast<int64_t>(bucket) * lengthsSize + bt;
                AtomicAdd(newLengths + slot, static_cast<IndexT>(1));
            }
        }
    }

    __simt_vf__ __aicore__ static LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtScatterNewIndicesRowsAtomic(
        const __gm__ IndexT* blockSizes,
        const __gm__ IndexT* offsets,
        const __gm__ IndexT* indices,
        const __gm__ float* weights,
        __gm__ float* newWeights,
        __gm__ IndexT* newPos,
        __gm__ IndexT* writeOffsets,
        __gm__ IndexT* newIndices,
        __gm__ IndexT* unbucketizePermute,
        int64_t lengthsSize,
        int64_t batchSize,
        int64_t mySize,
        int64_t indicesSize,
        int64_t rowBegin,
        int64_t rowEnd,
        bool sequenceEnabled,
        bool weightsEnabled,
        bool bucketizePosEnabled)
    {
        if (rowEnd <= rowBegin) {
            return;
        }
        const int32_t blockDim = AscendC::Simt::GetThreadNum<0>();
        const int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();
        const IndexT mySizeUnsigned = static_cast<IndexT>(static_cast<int64_t>(mySize));
        const bool writeWeights = weightsEnabled && (weights != nullptr) && (newWeights != nullptr);
        const bool writePositions = bucketizePosEnabled && (newPos != nullptr);
        const bool writeUnbucketizePermute = sequenceEnabled && (unbucketizePermute != nullptr);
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
                const IndexT idxUnsigned = static_cast<IndexT>(indices[i]);
                const IndexT bucket = ComputeBucketId(idxUnsigned, blkSizeVal, mySizeUnsigned);
                const IndexT mappedIndex = ComputeRemappedIndex(idxUnsigned, blkSizeVal, mySizeUnsigned);
                const int64_t slot = static_cast<int64_t>(bucket) * lengthsSize + bt;
                const IndexT writeCursor =
                    AtomicAdd(writeOffsets + slot, static_cast<IndexT>(1));
                if (static_cast<int64_t>(writeCursor) < indicesSize) {
                    newIndices[writeCursor] = mappedIndex;
                    if (writeUnbucketizePermute) {
                        unbucketizePermute[i] = writeCursor;
                    }
                    if (writeWeights) {
                        newWeights[writeCursor] = weights[i];
                    }
                    if (writePositions) {
                        newPos[writeCursor] = static_cast<IndexT>(i - rowStart);
                    }
                }
            }
        }
    }
};

#endif // BLOCK_BUCKETIZE_SPARSE_FEATURES_KERNEL_H
