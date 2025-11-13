/*
 * Copyright (c) 2022, NVIDIA CORPORATION.
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http:///www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstring>

namespace npu {
namespace hkv {

template <class K, class V, class S>
void create_atomic_keys(Bucket<K, V, S>* __restrict buckets,
                                   const size_t start, const size_t end,
                                   const size_t bucket_max_size) {
  // size_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
  // if (start + tid < end) {
  //   for (size_t i = 0; i < bucket_max_size; i++)
  //     buckets[start + tid].digests(i)[0] = empty_digest<K>();
  //   for (size_t i = 0; i < bucket_max_size; i++)
  //     new (buckets[start + tid].keys(i))
  //         AtomicKey<K>{static_cast<K>(EMPTY_KEY)};
  // }
}

template <class K, class V, class S>
void create_atomic_scores(Bucket<K, V, S>* __restrict buckets,
                                     const size_t start, const size_t end,
                                     const size_t bucket_max_size) {
  // size_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
  // if (start + tid < end) {
  //   for (size_t i = 0; i < bucket_max_size; i++) {
  //     new (buckets[start + tid].scores(i))
  //         AtomicScore<S>{static_cast<S>(EMPTY_SCORE)};
  //   }
  // }
}

template <class K, class V, class S>
void allocate_bucket_vectors(Bucket<K, V, S>* __restrict buckets,
                                        const size_t index, V* address) {
  buckets[index].vectors = address;
}

template <class K, class V, class S>
void allocate_bucket_others(Bucket<K, V, S>* __restrict buckets,
                                       size_t total_size_per_bucket,
                                       size_t num_of_buckets,
                                       const int start_index, uint8_t* address,
                                       const uint32_t reserve_size,
                                       const size_t bucket_max_size) {
  for (size_t step = 0; step < num_of_buckets; step++) {
    size_t index = start_index + step;
    buckets[index].digests_ = address;
    buckets[index].keys_ =
        reinterpret_cast<AtomicKey<K>*>(buckets[index].digests_ + reserve_size);
    buckets[index].scores_ = reinterpret_cast<AtomicScore<S>*>(
        buckets[index].keys_ + bucket_max_size);
    address += total_size_per_bucket;
  }
}

template <class P>
void realloc_host(P* ptr, size_t old_size, size_t new_size,
                  BaseAllocator* allocator) {
  // Truncate old_size to limit dowstream copy ops.
  old_size = std::min(old_size, new_size);

  // Alloc new buffer and copy at old data.
  char* new_ptr = nullptr;
  allocator->alloc(MemoryType::Host, (void**)&new_ptr, new_size);

  if (*ptr != nullptr) {
    std::memcpy(new_ptr, *ptr, old_size);
    allocator->free(MemoryType::Host, *ptr);
  }

  // Zero-fill remainder.
  std::memset(new_ptr + old_size, 0, new_size - old_size);

  // Switch to new pointer.
  *ptr = reinterpret_cast<P>(new_ptr);
  return;
}

/* Initialize the buckets with index from start to end. */
template <class K, class V, class S>
void initialize_buckets(Table<K, V, S>** table, BaseAllocator* allocator,
                        const size_t start, const size_t end) {
  /* As testing results show us, when the number of buckets is greater than
   * the 4 million the performance will drop significantly, we believe the
   * to many pinned memory allocation causes this issue, so we change the
   * strategy to allocate some memory slices whose size is not greater than
   * 64GB, and put the buckets pointer point to the slices.
   */
  HKV_CHECK(start < end,
               "initialize_buckets, start should be less than end!");
  size_t buckets_num = end - start;
  const size_t total_size_of_vectors =
      buckets_num * (*table)->bucket_max_size * sizeof(V) * (*table)->dim;
  const size_t num_of_memory_slices =
      1 + (total_size_of_vectors - 1) / (*table)->bytes_per_slice;
  size_t num_of_buckets_in_one_slice =
      (*table)->bytes_per_slice /
      ((*table)->bucket_max_size * sizeof(V) * (*table)->dim);
  size_t num_of_allocated_buckets = 0;

  realloc_host<V**>(
      &((*table)->slices), (*table)->num_of_memory_slices * sizeof(V*),
      ((*table)->num_of_memory_slices + num_of_memory_slices) * sizeof(V*),
      allocator);

  bool mixed_hbm = false;
  for (size_t i = (*table)->num_of_memory_slices;
       i < (*table)->num_of_memory_slices + num_of_memory_slices; i++) {
    if (i == (*table)->num_of_memory_slices + num_of_memory_slices - 1) {
      num_of_buckets_in_one_slice = buckets_num - num_of_allocated_buckets;
    }
    size_t slice_real_size = num_of_buckets_in_one_slice *
                             (*table)->bucket_max_size * sizeof(V) *
                             (*table)->dim;
    if ((*table)->remaining_hbm_for_vectors >= slice_real_size) {
      if (!(*table)->is_pure_hbm) {
        mixed_hbm = true;
      }
      allocator->alloc(MemoryType::Device, (void**)&((*table)->slices[i]),
                       slice_real_size);
      (*table)->remaining_hbm_for_vectors -= slice_real_size;
    } else {
      (*table)->is_pure_hbm = false;
      allocator->alloc(MemoryType::Pinned, (void**)&((*table)->slices[i]),
                       slice_real_size/*, cudaHostAllocMapped*/);
    }
    for (size_t j = 0; j < num_of_buckets_in_one_slice; j++) {
      if ((*table)->is_pure_hbm || mixed_hbm) {
        size_t index = start + num_of_allocated_buckets + j;
        V* address =
            (*table)->slices[i] + j * (*table)->bucket_max_size * (*table)->dim;
        // allocate_bucket_vectors<K, V, S>
        //     <<<1, 1>>>((*table)->buckets, index, address);
        ACLRT_LAUNCH_KERNEL(allocate_bucket_vectors_kernel)(1, 0, (*table)->buckets, index, address);
        CHECK_ACL(aclrtSynchronizeDevice());
      } else {
        V* h_ptr =
            (*table)->slices[i] + j * (*table)->bucket_max_size * (*table)->dim;
        V* address = nullptr;
        //CHECK_ACL(cudaHostGetDevicePointer(&address, h_ptr, 0));
        // aclError aclrtHostRegister(void *ptr, uint64_t size, aclrtHostRegisterType type, void **devPtr)
        size_t index = start + num_of_allocated_buckets + j;
        // allocate_bucket_vectors<K, V, S>
        //     <<<1, 1>>>((*table)->buckets, index, address);
        ACLRT_LAUNCH_KERNEL(allocate_bucket_vectors_kernel)(1, 0, (*table)->buckets, index, address);
      }
    }
    CHECK_ACL(aclrtSynchronizeDevice());
    num_of_allocated_buckets += num_of_buckets_in_one_slice;
  }

  (*table)->num_of_memory_slices += num_of_memory_slices;
  uint32_t bucket_max_size = static_cast<uint32_t>((*table)->bucket_max_size);
  size_t bucket_memory_size =
      bucket_max_size * (sizeof(AtomicKey<K>) + sizeof(AtomicScore<S>));
  // Align to the cache line size.
  constexpr uint32_t CACHE_LINE_SIZE = 128U / sizeof(uint8_t);
  uint32_t reserve_size =
      bucket_max_size < CACHE_LINE_SIZE ? CACHE_LINE_SIZE : bucket_max_size;
  bucket_memory_size += reserve_size * sizeof(uint8_t);

  HKV_CHECK(start % (*table)->num_of_buckets_per_alloc == 0,
               "initialize_buckets, start must be times of "
               "num_of_buckets_per_alloc!");
  /* NOTICE: Only the buckets which index is the times of
   * `num_of_buckets_per_alloc` will allocate a real address, that provides the
   * callers a method to avoid memory fragmentation.
   */
  for (size_t i = start; i < end; i += (*table)->num_of_buckets_per_alloc) {
    uint8_t* address = nullptr;
    size_t num_of_buckets =
        std::min(end - i, (*table)->num_of_buckets_per_alloc);
    allocator->alloc(MemoryType::Device, (void**)&(address),
                     bucket_memory_size * num_of_buckets);
    // allocate_bucket_others<K, V, S>
    //     <<<1, 1>>>((*table)->buckets, bucket_memory_size, num_of_buckets, i,
    //                address, reserve_size, bucket_max_size);
    ACLRT_LAUNCH_KERNEL(allocate_bucket_others_kernel)(1, 0, (*table)->buckets, bucket_memory_size, num_of_buckets, i,
                        address, reserve_size, bucket_max_size);
  }
  CHECK_ACL(aclrtSynchronizeDevice());

  {
    const size_t block_size = 512;
    const size_t N = end - start + 1;
    const int grid_size = SAFE_GET_GRID_SIZE(N, block_size);
    // create_locks<Mutex><<<grid_size, block_size>>>((*table)->locks, start, end);
  }

  {
    const size_t block_size = 512;
    const size_t N = end - start + 1;
    const int grid_size = SAFE_GET_GRID_SIZE(N, block_size);
    // create_atomic_keys<K, V, S><<<grid_size, block_size>>>(
    //     (*table)->buckets, start, end, (*table)->bucket_max_size);
    ACLRT_LAUNCH_KERNEL(create_atomic_keys_kernel)
        (grid_size, 0, (*table)->buckets, start, end, (*table)->bucket_max_size);
  }

  {
    const size_t block_size = 512;
    const size_t N = end - start + 1;
    const int grid_size = SAFE_GET_GRID_SIZE(N, block_size);
    // create_atomic_scores<K, V, S><<<grid_size, block_size>>>(
    //     (*table)->buckets, start, end, (*table)->bucket_max_size);
  }
  CHECK_ACL(aclrtSynchronizeDevice());
  NpuCheckError();
}

template <class K, class V, class S>
size_t get_slice_size(Table<K, V, S>** table) {
  const size_t min_slice_size =
      (*table)->bucket_max_size * sizeof(V) * (*table)->dim;
  const size_t max_table_size = (*table)->max_size * sizeof(V) * (*table)->dim;
  size_t slice_size = 0;

  if (max_table_size >= GB(128)) {
    slice_size = GB(16);
  } else if (max_table_size >= GB(16)) {
    slice_size = GB(2);
  } else if (max_table_size >= GB(2)) {
    slice_size = MB(128);
  } else if (max_table_size >= MB(128)) {
    slice_size = MB(16);
  } else if (max_table_size >= MB(16)) {
    slice_size = MB(1);
  } else {
    slice_size = min_slice_size;
  }

  return std::max(min_slice_size, slice_size);
}

/* Initialize a Table struct.

   K: The key type
   V: The value type which should be static array type and C++ class
      with customized construct is not supported.
   S: The score type, the score will be used to store the timestamp
      or occurrence frequency or any thing for eviction.
   DIM: Vector dimension.
*/
template <class K, class V, class S>
void create_table(Table<K, V, S>** table, BaseAllocator* allocator,
                  const size_t dim, const size_t init_size = 134217728,
                  const size_t max_size = std::numeric_limits<size_t>::max(),
                  const size_t max_hbm_for_vectors = 0,
                  const size_t bucket_max_size = 128,
                  const size_t num_of_buckets_per_alloc = 1,
                  const size_t tile_size = 32, const bool primary = true) {
  allocator->alloc(MemoryType::Host, (void**)table, sizeof(Table<K, V, S>));
  (void)std::memset((void*)*table, 0, sizeof(Table<K, V, S>));
  (*table)->dim = dim;
  (*table)->bucket_max_size = bucket_max_size;
  (*table)->max_size = std::max(init_size, max_size);
  (*table)->tile_size = tile_size;
  (*table)->is_pure_hbm = true;
  (*table)->bytes_per_slice = get_slice_size<K, V, S>(table);
  (*table)->num_of_buckets_per_alloc = num_of_buckets_per_alloc;

  // The bucket number will be the minimum needed for saving memory if no
  // rehash.
  if ((init_size * 2) > (*table)->max_size) {
    (*table)->buckets_num =
        1 + (((*table)->max_size - 1) / (*table)->bucket_max_size);
  } else {
    (*table)->buckets_num = 1;
    while ((*table)->buckets_num * (*table)->bucket_max_size < init_size) {
      (*table)->buckets_num *= 2;
    }
  }

  (*table)->capacity = (*table)->buckets_num * (*table)->bucket_max_size;
  (*table)->max_hbm_for_vectors = max_hbm_for_vectors;
  (*table)->remaining_hbm_for_vectors = max_hbm_for_vectors;
  (*table)->primary = primary;

  // allocator->alloc(MemoryType::Device, (void**)&((*table)->locks),
  //                  (*table)->buckets_num * sizeof(Mutex));
  // CHECK_ACL(
  //     aclrtMemset((*table)->locks, (*table)->buckets_num * sizeof(Mutex), 0, (*table)->buckets_num * sizeof(Mutex)));

  allocator->alloc(MemoryType::Device, (void**)&((*table)->buckets_size),
                   (*table)->buckets_num * sizeof(int));
  CHECK_ACL(aclrtMemset((*table)->buckets_size, (*table)->buckets_num * sizeof(int), 0,
                        (*table)->buckets_num * sizeof(int)));

  allocator->alloc(MemoryType::Device, (void**)&((*table)->buckets),
                   (*table)->buckets_num * sizeof(Bucket<K, V, S>));
  CHECK_ACL(aclrtMemset((*table)->buckets, (*table)->buckets_num * sizeof(Bucket<K, V, S>), 0,
                        (*table)->buckets_num * sizeof(Bucket<K, V, S>)));

  initialize_buckets<K, V, S>(table, allocator, 0, (*table)->buckets_num);
  NpuCheckError();
}

/* free all of the resource of a Table. */
template <class K, class V, class S>
void destroy_table(Table<K, V, S>** table, BaseAllocator* allocator) {
  // uint8_t** d_address = nullptr;
  // CUDA_CHECK(cudaMalloc((void**)&d_address, sizeof(uint8_t*)));
  // /* NOTICE: Only the buckets which index is the times of
  //  * `num_of_buckets_per_alloc` will hold a real address, and need to be freed
  //  */
  // for (int i = 0; i < (*table)->buckets_num;
  //      i += (*table)->num_of_buckets_per_alloc) {
  //   uint8_t* h_address;
  //   get_bucket_others_address<K, V, S>
  //       <<<1, 1>>>((*table)->buckets, i, d_address);
  //   CUDA_CHECK(cudaMemcpy(&h_address, d_address, sizeof(uint8_t*),
  //                         cudaMemcpyDeviceToHost));
  //   allocator->free(MemoryType::Device, h_address);
  // }
  // CUDA_CHECK(cudaFree(d_address));

  // for (int i = 0; i < (*table)->num_of_memory_slices; i++) {
  //   if (is_on_device((*table)->slices[i])) {
  //     allocator->free(MemoryType::Device, (*table)->slices[i]);
  //   } else {
  //     allocator->free(MemoryType::Pinned, (*table)->slices[i]);
  //   }
  // }
  // {
  //   const size_t block_size = 512;
  //   const size_t N = (*table)->buckets_num;
  //   const int grid_size = SAFE_GET_GRID_SIZE(N, block_size);
  //   release_locks<Mutex>
  //       <<<grid_size, block_size>>>((*table)->locks, 0, (*table)->buckets_num);
  // }
  // allocator->free(MemoryType::Host, (*table)->slices);
  // allocator->free(MemoryType::Device, (*table)->buckets_size);
  // allocator->free(MemoryType::Device, (*table)->buckets);
  // allocator->free(MemoryType::Device, (*table)->locks);
  // allocator->free(MemoryType::Host, *table);
  // CUDA_CHECK(cudaDeviceSynchronize());
  // CudaCheckError();
}

}  // namespace hkv
}  // namespace npu