/*
 * Copyright (c) 2022, NVIDIA CORPORATION.
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "mock_hkv_variable.h"

#include <stdexcept>

#include "utils.h"


namespace dyn_emb {

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
HKVVariable<KeyType, ValueType, Strategy>::HKVVariable(
              DataType key_type, DataType value_type, int64_t dim,
              int64_t init_capacity, size_t max_capacity,
              size_t max_hbm_for_vectors, size_t max_bucket_size,
              float max_load_factor, int block_size,
              int io_block_size, int device_id,
              bool io_by_cpu, bool use_constant_memory,
              int reserved_key_start_bit,
              size_t num_of_buckets_per_alloc,
              const InitializerArgs &initializer_args,
              const SafeCheckMode safe_check_mode,
              const OptimizerType optimizer_type)
    : dim_(dim), max_capacity_(max_capacity), initializer_args_(initializer_args),
      key_type_(key_type), value_type_(value_type),
      safe_check_mode_(safe_check_mode), optimizer_type_(optimizer_type) {}


template <typename KeyType, typename ValueType, EvictStrategy Strategy>
HKVVariable<KeyType, ValueType, Strategy>::~HKVVariable() {}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
int64_t HKVVariable<KeyType, ValueType, Strategy>::get_max_capacity() {
  return max_capacity_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
DataType HKVVariable<KeyType, ValueType, Strategy>::get_key_type() {
  return key_type_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
DataType HKVVariable<KeyType, ValueType, Strategy>::get_value_type() {
  return value_type_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
EvictStrategy HKVVariable<KeyType, ValueType, Strategy>::get_evict_strategy() const {
  return Strategy;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
const InitializerArgs &
HKVVariable<KeyType, ValueType, Strategy>::get_initializer_args() const {
  return initializer_args_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
void HKVVariable<KeyType, ValueType, Strategy>::find_pointers(
    const size_t n, const void *keys, void **value_ptrs, bool *founds,
    void *scores, aclrtStream stream) const {
  if (n == 0)
    return;
  // hkv_table_->find(n, (KeyType *)keys, (ValueType **)value_ptrs, founds,
  //                  (uint64_t *)scores, stream);
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
void HKVVariable<KeyType, ValueType, Strategy>::find_pointers(
    const size_t n, const void *keys, void **value_ptrs, bool *founds,
    void *scores, aclrtStream stream) {
  if (n == 0)
    return;
  // hkv_table_->find_and_update(n, (KeyType *)keys, (ValueType **)value_ptrs,
  //                             founds, (uint64_t *)scores, stream);
}

// 2 × 3 = 6 种组合全部给出实例化
template class HKVVariable<int64_t,  float, EvictStrategy::kLru>;
template class HKVVariable<int64_t,  float, EvictStrategy::kCustomized>;
template class HKVVariable<int64_t,  float, EvictStrategy::kLfu>;
template class HKVVariable<uint64_t, float, EvictStrategy::kLru>;
template class HKVVariable<uint64_t, float, EvictStrategy::kCustomized>;
template class HKVVariable<uint64_t, float, EvictStrategy::kLfu>;

} // namespace dyn_emb
