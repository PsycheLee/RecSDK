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

/* !
 * \file find_or_insert_ptr_kernel.h
 * \brief find_or_insert_ptr_kernel
 */

#ifndef ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_
#define ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_

#include <cstdint>
#include "kernel_operator.h"
// #include "../../inc/hashtable_common.h"
#include "../../../include/bucket_type.h"
#include "../../../include/utils.h"

#define LAUNCH_BOUND(N) __attribute__((cce_launch_bounds(N)))

namespace npu {
namespace hkv {
using namespace AscendC;

constexpr uint32_t FLOAT_TYPR_BYTES = 4;
constexpr uint32_t INT64_TYPE_BYTES = 8;
constexpr int64_t INT64_ONE = 1;
constexpr int64_t HANDLE_SIZE_ALL_OFFSET = 2;
constexpr int64_t HANDLE_SIZE_ALL_NOEXPORT_OFFSET = 4;
constexpr int64_t TABLE_FLAG_OFFSET = 20;
constexpr int64_t TABLE_STATE_OFFSET = 16;
constexpr int32_t BIG_ENDIAN_ONE = 16777216;
constexpr int32_t EVICTED_FLAG_MASK = 1 << 3;
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
constexpr int64_t VALUE_OFFSET = sizeof(int64_t) * 3; // key + counter + flags

// template <typename K, typename V, typename S,
//           uint32_t BLOCK_SIZE, int Strategy>
// __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void GetInsertCompute(
//     uint32_t tableSize, int32_t embeddingDim, uint32_t bucketSize, int64_t filterFreq, int64_t defaultKey,
//     float defaultValue, uint32_t defaultKeyOrValue, uint32_t filterKeyFlag, int64_t filterKey, uint32_t blockId,
//     uint32_t blockNums, uint32_t keyNum, __gm__ int64_t* tableHandleAddr, __gm__ int64_t* keys, __gm__ float* values,
//     __gm__ int8_t* table,
//     const uint32_t dim,
//     __gm__ Bucket<K, V, S>* __restrict__ buckets,
//     __gm__ int32_t* /*__restrict__*/ buckets_size,// not support restrict
//     const uint64_t buckets_num,
//     uint32_t bucket_capacity,
//     __gm__ V* __restrict__ value_ptrs,//not support **
//     __gm__ K* key_ptrs, //not support **
//     __gm__ bool* __restrict__ founds,
//     uint64_t n)
// {
template <typename K = uint64_t, typename V = float, typename S = uint64_t,
          uint32_t BLOCK_SIZE = 128, int Strategy = -1>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void find_or_insert_ptr_kernel_vf(
    __gm__ Bucket<K, V, S>* __restrict__ buckets,
    __gm__ int32_t* __restrict__ buckets_size,
    const uint64_t buckets_num,
    uint32_t bucket_capacity,
    const uint32_t dim,
    __gm__ const K* __restrict__ keys,
    __gm__ V* __gm__ * __restrict__ value_ptrs,
    __gm__ S* __restrict__ scores,
    __gm__ K* __gm__ * __restrict__ key_ptrs,
    uint64_t n,
    __gm__ bool* __restrict__ founds,
    const S global_epoch) {
  using BUCKET = Bucket<K, V, S>;
  uint32_t tx = threadIdx.x;
  uint32_t kv_idx = GetBlockIdx() * blockDim.x + tx;
  
  if (kv_idx >= n) return;
  
  K key = keys[kv_idx];
//   S score = scores[kv_idx]; // 简化评分计算
  
  if (IS_RESERVED_KEY<K>(key)) {
    key_ptrs[kv_idx] = 0;//nullptr;
    return;
  }

  // 计算哈希和桶位置
  const K hashed_key = Murmur3HashDevice(key);
  uint64_t global_idx = static_cast<uint64_t>(hashed_key % (buckets_num * bucket_capacity));
  uint32_t key_pos = global_idx % bucket_capacity;
  uint64_t bkt_idx = global_idx / bucket_capacity;
  
  __gm__ int32_t* bucket_size_ptr = buckets_size + bkt_idx;
  __gm__ Bucket<K, V, S>* bucket = buckets + bkt_idx;
  //K* bucket_keys_ptr = reinterpret_cast<K*>(bucket->keys(0));
  //error: no matching member function for call to 'keys'
  __gm__ K* bucket_keys_ptr = (bucket->keys_ + 0);
  __gm__ V* bucket_values_ptr = bucket->vectors;//reinterpret_cast<V*>(bucket->vectors);

  // 查找或插入逻辑（简化版）
  bool found = false;
  uint32_t target_pos = key_pos;
  
  for (int offset = 0; offset < bucket_capacity; offset++) {
    uint32_t current_pos = (key_pos + offset) % bucket_capacity;
    //auto current_key = Bucket<K, V, S>::keys(bucket_keys_ptr, current_pos);
    //error: no matching function for call to 'keys'
    auto current_key = bucket_keys_ptr + current_pos;

    // K key_val = current_key->load(cuda::std::memory_order_relaxed);
    K key_val = *current_key;
    
    if (key_val == key) {
      // 找到现有键
      found = true;
      target_pos = current_pos;
      break;
    } else if (key_val == EMPTY_KEY) {
      // 找到空位，尝试插入
      K expected = EMPTY_KEY;
      auto try_key = Simt::AtomicCas(
                            reinterpret_cast<__gm__ K*>(current_key),
                            expected, LOCKED_KEY);
      //if (current_key->compare_exchange_strong(expected, LOCKED_KEY)) {
      if (try_key == LOCKED_KEY) {
        target_pos = current_pos;
        atomicAdd(bucket_size_ptr, 1);
        //Simt::AtomicAdd(tableHandleAddr + HANDLE_SIZE_ALL_OFFSET, INT64_ONE);
        break;
      }
    }
  }

  // 设置输出
  if (found) {
    //__gm__ V** value_ptrs2 = reinterpret_cast<__gm__ V**>(value_ptrs);
    //__gm__ V** value_ptrs2 = (__gm__ V**)(void*)(value_ptrs);
    value_ptrs[kv_idx] = bucket_values_ptr + target_pos * dim;
    key_ptrs[kv_idx] = bucket_keys_ptr + target_pos;//reinterpret_cast<K*>(Bucket<K, V, S>::keys(bucket_keys_ptr, target_pos));
  } else {
    value_ptrs[kv_idx] = nullptr;
    key_ptrs[kv_idx] = nullptr;
  }
  
  founds[kv_idx] = found;
// }
  //using ScoreFunctor = ScoreFunctor<K, V, S, Strategy>;
    // for (uint32_t i = blockId * Simt::GetThreadNum() + Simt::GetThreadIdx(); i < keyNum;
    //      i = i + blockNums * Simt::GetThreadNum()) {
    //     int64_t insertKey = keys[i];
    //     if ((filterKeyFlag != 0 && (filterKey == insertKey))) {
    //         if (defaultKeyOrValue == 0) { // return defaultValue
    //             for (uint32_t j = 0; j < embeddingDim; ++j) {
    //                 values[i * embeddingDim + j] = defaultValue;
    //             }
    //             continue;
    //         }
    //         keys[i] = defaultKey;
    //         insertKey = defaultKey; // return defaultKey -> value
    //     }

    //     uint32_t hashValue = MurmurHash3(keys + i, INT64_TYPE_BYTES, 0);

    //     uint64_t currentIdx = hashValue % tableSize;
    //     uint64_t tableOffset = currentIdx * bucketSize;

    //     bool insertSuccess = false;
    //     uint32_t counter = 0;
    //     while (false == insertSuccess) {
    //         if (counter++ >= tableSize) {
    //             break;
    //         }
    //         const int32_t originalFlag = Simt::AtomicCas(
    //             reinterpret_cast<__gm__ int32_t*>(table + tableOffset + TABLE_FLAG_OFFSET), static_cast<int32_t>(0),
    //             BIG_ENDIAN_ONE);

    //         if (0 == originalFlag) {
    //             *reinterpret_cast<__gm__ int64_t*>(table + tableOffset) = insertKey;
    //             Simt::ThreadFence();
    //             *reinterpret_cast<__gm__ int32_t*>(table + tableOffset + TABLE_STATE_OFFSET) = 1;
    //             insertSuccess = true;
    //             Simt::AtomicAdd(tableHandleAddr + HANDLE_SIZE_ALL_OFFSET, INT64_ONE);
    //             Simt::AtomicAdd(tableHandleAddr + HANDLE_SIZE_ALL_NOEXPORT_OFFSET, INT64_ONE);
    //             break;
    //         } else {
    //             while (*reinterpret_cast<__gm__ volatile int32_t*>(table + tableOffset + TABLE_STATE_OFFSET) != 1) {
    //             }
    //             int64_t currentKey = *reinterpret_cast<__gm__ volatile int64_t*>(table + tableOffset);
    //             if (currentKey == insertKey) {
    //                 auto flag = *reinterpret_cast<__gm__ volatile int32_t*>(table + tableOffset + TABLE_FLAG_OFFSET);

    //                 if ((flag & EVICTED_FLAG_MASK) != 0) {
    //                     auto newFlag = flag ^ EVICTED_FLAG_MASK;
    //                     auto oldFlag = Simt::AtomicCas(
    //                         reinterpret_cast<__gm__ int32_t*>(table + tableOffset + TABLE_FLAG_OFFSET),
    //                         static_cast<int32_t>(flag), newFlag);

    //                     if ((oldFlag & EVICTED_FLAG_MASK) != 0) {
    //                         Simt::AtomicAdd(tableHandleAddr + HANDLE_SIZE_ALL_OFFSET, INT64_ONE);
    //                         Simt::AtomicAdd(tableHandleAddr + HANDLE_SIZE_ALL_NOEXPORT_OFFSET, INT64_ONE);
    //                     }
    //                 }

    //                 insertSuccess = true;
    //                 break;
    //             }
    //         }

    //         if (currentIdx == tableSize - 1) {
    //             currentIdx = 0;
    //         } else {
    //             ++currentIdx;
    //         }
    //         tableOffset = currentIdx * bucketSize;
    //     }
    //     if (false == insertSuccess) {
    //         // trap error?  table is full
    //         break;
    //     }
    //     Simt::AtomicAdd(reinterpret_cast<__gm__ int64_t*>(table + tableOffset) + 1, INT64_ONE);
    //     for (uint32_t j = 0; j < embeddingDim; ++j) {
    //         __gm__ float* tableValue =
    //             reinterpret_cast<__gm__ float*>(table + tableOffset + VALUE_OFFSET + j * FLOAT_TYPR_BYTES);
    //         values[i * embeddingDim + j] = *tableValue;
    //     }
    // }
}

/* *
 * current Bucket contains: int64_t key, int64_t count, int64_t flags, float value[]; // value 8Byte align
 */
template <typename K = uint64_t, typename V = float, typename S = uint64_t,
          uint32_t BLOCK_SIZE = 128, int Strategy = -1>
class KernelFindOrInsertPtr
{
public:
    __aicore__ inline KernelFindOrInsertPtr(){};
    __aicore__ inline void Init(__gm__ Bucket<K, V, S>* __restrict__ buckets, __gm__ int32_t* __restrict__ buckets_size,
                                const uint64_t buckets_num, uint32_t bucket_capacity, const uint32_t dim,
                                __gm__ const K* __restrict__ keys, __gm__ V*__gm__* __restrict__ value_ptrs,
                                __gm__ S* __restrict__ scores, __gm__ K*__gm__* __restrict__ key_ptrs, uint64_t n,
                                __gm__ bool* __restrict__ founds, const S global_epoch);
    __aicore__ inline void Process();
    __aicore__ inline uint32_t ROUND_UP8(const uint32_t x) const;

private:
    AscendC::GlobalTensor<int64_t> tableHandle_;
    AscendC::GlobalTensor<int64_t> keys_;
    AscendC::GlobalTensor<float> values_;
    AscendC::GlobalTensor<int8_t> table_;
    __gm__ int64_t* tableHandleAddr_;
    uint32_t tableSize_{1};
    uint32_t embeddingDim_{1};
    uint32_t filterFreq_{0};
    uint32_t keyNum_{1};
    int64_t unusedKey{-1};
    uint32_t filterMode_{0};
    uint32_t bucketSize_{0};
    int64_t defaultKey_{0};
    float defaultValue_{0};
    uint32_t defaultKeyOrValue_{0};
    uint32_t filterKeyFlag_{0};
    int64_t filterKey_{-1};

    uint32_t blockId_;
    uint32_t blockNums_;
};

template <typename K, typename V, typename S, uint32_t BLOCK_SIZE, int Strategy>
__aicore__ inline void KernelFindOrInsertPtr<K, V, S, BLOCK_SIZE, Strategy>::Init(
    __gm__ Bucket<K, V, S>* __restrict__ buckets, __gm__ int32_t* __restrict__ buckets_size, const uint64_t buckets_num,
    uint32_t bucket_capacity, const uint32_t dim, __gm__ const K* __restrict__ keys, __gm__ V*__gm__* __restrict__ value_ptrs,
    __gm__ S* __restrict__ scores, __gm__ K*__gm__* __restrict__ key_ptrs, uint64_t n, __gm__ bool* __restrict__ founds,
    const S global_epoch)
{
    // tableHandle_.SetGlobalBuffer((__gm__ int64_t*)(tableHandle));
    // keys_.SetGlobalBuffer((__gm__ int64_t*)(keys));
    // values_.SetGlobalBuffer((__gm__ float*)(values));
    // tableHandleAddr_ = reinterpret_cast<__gm__ int64_t*>(reinterpret_cast<__gm__ uint8_t*>(tableHandle_(0)));
    // table_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(*tableHandleAddr_));

    // tableSize_ = tilingData.size;
    // embeddingDim_ = tilingData.embeddingDim;
    // filterFreq_ = tilingData.filterFreq;
    // keyNum_ = tilingData.keyNum;
    // filterMode_ = tilingData.filterMode;
    // defaultKey_ = tilingData.defaultKey;
    // defaultValue_ = tilingData.defaultValue;
    // defaultKeyOrValue_ = tilingData.defaultKeyOrValue;
    // filterKeyFlag_ = tilingData.filterKeyFlag;
    // filterKey_ = tilingData.filterKey;
    // bucketSize_ = ROUND_UP8(VALUE_OFFSET + embeddingDim_ * FLOAT_TYPR_BYTES);

    // this->blockId_ = GetBlockIdx();
    // this->blockNums_ = GetBlockNum();
  
    Simt::VF_CALL<find_or_insert_ptr_kernel_vf<K,V,S,BLOCK_SIZE,Strategy>>(
        Simt::Dim3{static_cast<uint32_t>(THREAD_NUM)}, buckets, buckets_size, buckets_num,
              bucket_capacity, dim, keys, value_ptrs, scores,
              key_ptrs, n, founds, global_epoch);
}

template <typename K, typename V, typename S,
          uint32_t BLOCK_SIZE, int Strategy>
__aicore__ inline uint32_t KernelFindOrInsertPtr<K,V,S,BLOCK_SIZE,Strategy>::ROUND_UP8(const uint32_t x) const
{
    constexpr uint32_t ROUND_SIZE = 8;
    if (x % ROUND_SIZE != 0) {
        return (x / ROUND_SIZE + 1) * ROUND_SIZE;
    }
    return x;
}

template <typename K, typename V, typename S,
          uint32_t BLOCK_SIZE, int Strategy>
__aicore__ inline void KernelFindOrInsertPtr<K,V,S,BLOCK_SIZE,Strategy>::Process()
{
    // Simt::VF_CALL<find_or_insert_ptr_kernel_vf<K,V,S,BLOCK_SIZE,Strategy>>(
    //     Simt::Dim3{static_cast<uint32_t>(THREAD_NUM)}, tableSize_, embeddingDim_, bucketSize_, filterFreq_, defaultKey_,
    //     defaultValue_, defaultKeyOrValue_, filterKeyFlag_, filterKey_, blockId_, blockNums_, keyNum_, tableHandleAddr_,
    //     keys_.GetPhyAddr(0), values_.GetPhyAddr(0), table_.GetPhyAddr(0));
}
}  // namespace hkv
}  // namespace npu

#endif // ASCENDC_FIND_OR_INSERT_PTR_KERNEL_H_
