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

#include "./v35/test_score_functor_kernel.h"
#include "kernel_operator.h"

using namespace npu::hkv;

// 调度不同策略的 VF
#define DISPATCH_STRATEGY(vf_template, ...) \
  if (strategy == EvictStrategyInternal::kLru) { \
    Simt::VF_CALL<vf_template<uint64_t, float, uint64_t, EvictStrategyInternal::kLru>>( \
        Simt::Dim3{TEST_THREAD_NUM}, __VA_ARGS__); \
  } else if (strategy == EvictStrategyInternal::kLfu) { \
    Simt::VF_CALL<vf_template<uint64_t, float, uint64_t, EvictStrategyInternal::kLfu>>( \
        Simt::Dim3{TEST_THREAD_NUM}, __VA_ARGS__); \
  } else if (strategy == EvictStrategyInternal::kEpochLru) { \
    Simt::VF_CALL<vf_template<uint64_t, float, uint64_t, EvictStrategyInternal::kEpochLru>>( \
        Simt::Dim3{TEST_THREAD_NUM}, __VA_ARGS__); \
  } else if (strategy == EvictStrategyInternal::kEpochLfu) { \
    Simt::VF_CALL<vf_template<uint64_t, float, uint64_t, EvictStrategyInternal::kEpochLfu>>( \
        Simt::Dim3{TEST_THREAD_NUM}, __VA_ARGS__); \
  } else if (strategy == EvictStrategyInternal::kCustomized) { \
    Simt::VF_CALL<vf_template<uint64_t, float, uint64_t, EvictStrategyInternal::kCustomized>>( \
        Simt::Dim3{TEST_THREAD_NUM}, __VA_ARGS__); \
  }

extern "C" __global__ __aicore__ void test_desired_when_missed_kernel(
    int strategy, GM_ADDR input_scores, int key_idx,
    uint64_t epoch, uint64_t cur_cycle, GM_ADDR output) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  DISPATCH_STRATEGY(test_desired_when_missed_vf, input_scores, key_idx, epoch, cur_cycle, output);
}

extern "C" __global__ __aicore__ void test_update_kernel(
    int strategy, GM_ADDR bucket, int key_pos, GM_ADDR input_scores,
    int key_idx, uint64_t desired_score, bool new_insert) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  DISPATCH_STRATEGY(test_update_vf, bucket, key_pos, input_scores, key_idx, desired_score, new_insert);
}

extern "C" __global__ __aicore__ void test_update_with_digest_kernel(
    int strategy, GM_ADDR bucket_keys, uint32_t key_pos, GM_ADDR input_scores,
    uint32_t key_idx, uint64_t desired_score, uint32_t bucket_capacity,
    uint8_t digest, bool new_insert) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  DISPATCH_STRATEGY(test_update_with_digest_vf, bucket_keys, key_pos, input_scores,
                    key_idx, desired_score, bucket_capacity, digest, new_insert);
}

extern "C" __global__ __aicore__ void test_update_without_missed_bucket_kernel(
    int strategy, GM_ADDR bucket, int key_pos, GM_ADDR input_scores,
    int key_idx, uint64_t epoch, uint64_t cur_cycle) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  DISPATCH_STRATEGY(test_update_without_missed_bucket_vf, bucket, key_pos,
                    input_scores, key_idx, epoch, cur_cycle);
}

extern "C" __global__ __aicore__ void test_update_without_missed_ptr_kernel(
    int strategy, GM_ADDR bucket_keys, uint32_t bucket_capacity, uint32_t key_pos,
    GM_ADDR input_scores, int key_idx, uint64_t epoch, uint64_t cur_cycle) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  DISPATCH_STRATEGY(test_update_without_missed_ptr_vf, bucket_keys, bucket_capacity,
                    key_pos, input_scores, key_idx, epoch, cur_cycle);
}

#undef DISPATCH_STRATEGY
