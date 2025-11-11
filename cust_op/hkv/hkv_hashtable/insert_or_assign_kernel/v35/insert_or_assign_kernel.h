/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ASCENDC_INSERT_OR_ASSIGN_KERNEL_H_
#define ASCENDC_INSERT_OR_ASSIGN_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"
#include "../../../include/bucket_type.h"
#include "../../../include/utils.h"

#define LAUNCH_BOUND(N) __attribute__((cce_launch_bounds(N)))

namespace npu {
namespace hkv {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;

template <typename K = uint64_t, typename V = float, typename S = uint64_t, uint32_t BLOCK_SIZE = 128,
    int Strategy = -1>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void insert_or_assign_kernel_vf(
    GM_ADDR bucketsGmAddr, GM_ADDR bucketsSizeGmAddr, uint64_t bucketsNum, uint32_t bucketCapacity, uint32_t dim,
    GM_ADDR keysGmAddr, GM_ADDR valuesGmAddr, GM_ADDR scores, uint64_t n, uint64_t global_epoch, uint32_t blockIdx)
{
    using BUCKET = Bucket<K, V, S>;
    uint32_t tx = threadIdx.x;
    uint32_t kvIdx = blockIdx * blockDim.x + tx;

    if (kvIdx >= n) {
        return;
    }
    if (!bucketsGmAddr) {
        return;
    }
    if (!bucketsSizeGmAddr) {
        return;
    }
    if (!keysGmAddr) {
        return;
    }
    if (!valuesGmAddr) {
        return;
    }
    // 当前仅支持lru模式
    if (Strategy != npu::hkv::EvictStrategyInternal::kLru) {
        return;
    }

    __gm__ Bucket<K, V, S> * __restrict__ buckets = reinterpret_cast<__gm__ Bucket<K, V, S> *>(bucketsGmAddr);
    __gm__ int32_t * __restrict__ bucketsSize = reinterpret_cast<__gm__ int32_t *>(bucketsSizeGmAddr);
    __gm__ const K * __restrict__ keys = reinterpret_cast<__gm__ const K *>(keysGmAddr);
    __gm__ V * __restrict__ values = reinterpret_cast<__gm__ V *>(valuesGmAddr);

    // 1. 每个线程处理一个key
    K key = keys[kvIdx];
    if (IS_RESERVED_KEY<K>(key)) {
        return;
    }

    // 2. 计算key的hash值 && 定位key
    const K hashedKey = Murmur3HashDevice(key);
    uint64_t globalIdx = static_cast<uint64_t>(hashedKey % (bucketsNum * bucketCapacity));
    uint32_t keyPos = globalIdx % bucketCapacity;
    uint64_t bktIdx = globalIdx / bucketCapacity;

    __gm__ int32_t *bucketSize = bucketsSize + bktIdx;
    __gm__ Bucket<K, V, S> *bucket = buckets + bktIdx;
    __gm__ K *bucketKeys = bucket->keys_;
    __gm__ V *bucketValues = bucket->vectors;
    __gm__ S *bucketScores = bucket->scores_;
    // 当前仅支持lru模式
    S score = bisheng::cce::simt::clock();

    // 3. 遍历桶，找key
    uint32_t targetPos = -1;
    constexpr K emptyKey = EMPTY_KEY;
    for (uint32_t offset = 0; offset < bucketCapacity; offset++) {
        uint32_t currentPos = (keyPos + offset) % bucketCapacity;
        auto currentKeyPtr = bucketKeys + currentPos;
        auto currentKey = *currentKeyPtr;
        // 3.1 找到key
        if (currentKey == key) {
            auto tryKey = Simt::AtomicCas(currentKeyPtr, currentKey, LOCKED_KEY);
            // 抢占成功
            if (tryKey == LOCKED_KEY) {
                targetPos = currentPos;
                // 当前仅支持lru模式
                bucketScores[targetPos] = score;
                break;
            }
        // 3.2 找到空位
        } else if (currentKey == EMPTY_KEY) {
            auto tryKey = Simt::AtomicCas(currentKeyPtr, EMPTY_KEY, LOCKED_KEY);
            // 抢占成功
            if (tryKey == LOCKED_KEY) {
                targetPos = currentPos;
                // 当前仅支持lru模式
                bucketScores[targetPos] = score;
                atomicAdd(bucketSize, 1);
                break;
            }
        }
    }

    // 4. 开始准入淘汰
    if (targetPos == -1) {
        S minScore = MAX_SCORE;
        uint32_t minPos = targetPos;
        // 4.1 遍历桶，找最小值
        for (uint32_t currentPos = 0; currentPos < bucketCapacity; currentPos++) {
            auto currentScore = bucketScores[currentPos];
            if (currentScore < minScore && bucketKeys[currentPos] != LOCKED_KEY) {
                minScore = currentScore;
                minPos = currentPos;
            }
        }
        // 4.2 分数不足，无法准入
        if (score > minScore) {
            auto currentKeyPtr = bucketKeys + minPos;
            auto currentKey = *currentKeyPtr;
            if (currentKey != LOCKED_KEY) {
                auto tryKey = Simt::AtomicCas(currentKeyPtr, currentKey, LOCKED_KEY);
                // 抢占成功
                if (tryKey == LOCKED_KEY) {
                    // 当前仅支持lru模式
                    targetPos = minPos;
                    bucketScores[targetPos] = score;
                }
            }
        }
    }

    // 5. 抢占成功，写入value
    if (targetPos != -1) {
        uint32_t bucketValueStart = targetPos * dim;
        uint32_t valueStart = kvIdx * dim;
        for (uint32_t i = 0; i < dim; i++) {
            bucketValues[bucketValueStart + i] = values[valueStart + i];
        }

        // key也是原子标记位，所有key的操作必须原子化
        (void)Simt::AtomicExch(bucketKeys + targetPos, key);
    }
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_INSERT_OR_ASSIGN_KERNEL_H_
