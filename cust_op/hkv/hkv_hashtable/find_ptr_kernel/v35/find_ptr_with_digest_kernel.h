/* *
 * Copyright (c) 2022, NVIDIA CORPORATION.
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

#ifndef ASCENDC_FIND_PTR_WITH_DIGEST_KERNEL_H_
#define ASCENDC_FIND_PTR_WITH_DIGEST_KERNEL_H_

#include <cstdint>
#include <kernel_operator.h>
#include "../../../include/types.h"
#include "../../../include/utils.h"

namespace npu {
namespace hkv {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;
template <typename K = uint64_t, typename V = float, typename S = uint64_t>
__simt_vf__ __aicore__
LAUNCH_BOUND(THREAD_NUM) inline void find_ptr_with_digest_kernel_vf(
    GM_ADDR buckets_gm, uint64_t buckets_num, uint32_t bucket_capacity, uint32_t dim, GM_ADDR keys_gm,
    GM_ADDR value_ptrs_gm, GM_ADDR scores_gm, GM_ADDR founds_gm, uint64_t n, const uint64_t total_thread_num,
    uint64_t global_epoch, uint32_t blockIdx) {
  if (buckets_gm == nullptr || keys_gm == nullptr || value_ptrs_gm == nullptr) {
    return;
  }
  using BUCKET = Bucket<K, V, S>;
  constexpr uint32_t STRIDE = sizeof(VecD_Load) / sizeof(D);

  __gm__ Bucket<K, V, S>* __restrict__ buckets =
      reinterpret_cast<__gm__ Bucket<K, V, S>*>(buckets_gm);
  __gm__ const K* __restrict__ keys =
      reinterpret_cast<__gm__ const K*>(keys_gm);
  __gm__ V* __gm__* __restrict__ value_ptrs =
      reinterpret_cast<__gm__ V * __gm__*>(value_ptrs_gm);
  __gm__ S* __restrict__ scores =
      reinterpret_cast<__gm__ S *>(scores_gm);
  __gm__ bool* __restrict__ founds =
      reinterpret_cast<__gm__ bool*>(founds_gm);

  for (uint64_t kv_idx = blockIdx * blockDim.x + threadIdx.x; kv_idx < n; kv_idx += total_thread_num) {
    VecD_Comp target_digests{0};
    // 1、每个线程处理一个key, 读取键值
    K key = keys[kv_idx];
    if (IS_RESERVED_KEY<K>(key)) {
      if (founds != nullptr) {
        founds[kv_idx] = false;
      }
      value_ptrs[kv_idx] = nullptr;
      continue;
    }
    // 2、计算key哈希 && 定位桶位置
    const K hashed_key = Murmur3HashDevice(key);
    target_digests = digests_from_hashed<K>(hashed_key);
    uint64_t global_idx =
        static_cast<uint64_t>(hashed_key % (buckets_num * bucket_capacity));
    uint32_t key_pos = global_idx % bucket_capacity;
    uint64_t bkt_idx = global_idx / bucket_capacity;

    __gm__ Bucket<K, V, S>* bucket = buckets + bkt_idx;
    __gm__ K* bucket_keys_ptr = bucket->keys_;
    __gm__ V* bucket_values_ptr = bucket->vectors;
    __gm__ S* bucket_scores_ptr = bucket->scores_;

    // 3、遍历桶查找key
    bool found = false;
    uint32_t target_pos = INVALID_KEY_POS;
    for (uint32_t offset = 0; offset < bucket_capacity + STRIDE; offset += STRIDE) {
      uint32_t pos_cur = align_to<STRIDE>(key_pos);
      pos_cur = (pos_cur + offset) & (bucket_capacity - 1);

      __gm__ D* digests_ptr = BUCKET::digests(bucket_keys_ptr, bucket_capacity, pos_cur);
      __gm__ VecD_Load* digests_vec = reinterpret_cast<__gm__ VecD_Load*>(digests_ptr);
      VecD_Comp digests_arr[4] = {(*digests_vec).x, (*digests_vec).y, (*digests_vec).z, (*digests_vec).w};

      for (uint32_t i = 0; i < 4; i++) {
        VecD_Comp probe_digests = digests_arr[i];
        uint32_t possible_pos = 0;
        // Perform a vectorized comparison by byte,
        // and if they are equal, set the corresponding byte in the result to
        // 0xff.
        uint32_t cmp_result = vcmpeq4(probe_digests, target_digests);
        cmp_result &= 0x01010101;
        do {
          if (cmp_result == 0) {
            break;
          }
          // NPU uses little endian,
          // and the lowest byte in register stores in the lowest address.
          uint32_t index = (AscendC::Simt::Ffs(static_cast<int32_t>(cmp_result)) - 1) >> 3;
          cmp_result &= (cmp_result - 1);
          possible_pos = pos_cur + i * 4 + index;
          auto current_key = bucket_keys_ptr[possible_pos];
          if (current_key == key) {
            found = true;
            target_pos = possible_pos;
            goto WRITE_BACK;
          }
        } while (true);
        VecD_Comp empty_digests_ = empty_digests<K>();
        cmp_result = vcmpeq4(probe_digests, empty_digests_);
        cmp_result &= 0x01010101;
        do {
          if (cmp_result == 0) {
            break;
          }
          uint32_t index = (AscendC::Simt::Ffs(static_cast<int32_t>(cmp_result)) - 1) >> 3;
          cmp_result &= (cmp_result - 1);
          possible_pos = pos_cur + i * 4 + index;
          // 如果offset为0，并且possible_pos小于key_pos，则跳过
          // 因为16字节向下对齐有可能第一轮找到了目标位置的前面，并且为空，所以需要跳过
          if (offset == 0 && possible_pos < key_pos) {
            continue;
          }
          auto current_key = bucket_keys_ptr[possible_pos];
          if (current_key == static_cast<K>(EMPTY_KEY)) {
            goto WRITE_BACK;
          }
        } while (true);
      }
    }

WRITE_BACK:
    // 4、设置输出
    if (found) {
      value_ptrs[kv_idx] = bucket_values_ptr + target_pos * dim;
      if (scores != nullptr) {
        scores[kv_idx] = bucket_scores_ptr[target_pos];
      }
    } else {
      value_ptrs[kv_idx] = nullptr;
    }
    if (founds != nullptr) {
      founds[kv_idx] = found;
    }
  }
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_FIND_PTR_WITH_DIGEST_KERNEL_H_
