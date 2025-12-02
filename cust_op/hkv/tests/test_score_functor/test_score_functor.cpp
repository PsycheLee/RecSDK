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

#include <gtest/gtest.h>
#include <vector>
#include <functional>
#include "acl/acl.h"

#include "aclrtlaunch_test_desired_when_missed_kernel.h"
#include "aclrtlaunch_test_update_kernel.h"
#include "aclrtlaunch_test_update_with_digest_kernel.h"
#include "aclrtlaunch_test_update_without_missed_bucket_kernel.h"
#include "aclrtlaunch_test_update_without_missed_ptr_kernel.h"

#include "../test_util.h"
#include "../../include/types.h"

using namespace std;
using namespace npu::hkv;
using namespace test_util;

using K = uint64_t;
using V = float;
using S = uint64_t;
using D = uint8_t;

constexpr uint32_t CAP = 128;

struct DeviceMem {
  DeviceMem(size_t size) : size_(size) { aclrtMalloc(&ptr_, size, ACL_MEM_MALLOC_HUGE_FIRST); }
  ~DeviceMem() { if (ptr_) aclrtFree(ptr_); }
  void* get() const { return ptr_; }
  void zero() { aclrtMemset(ptr_, size_, 0, size_); }
  template<typename T> void copy_from(const vector<T>& data) {
    aclrtMemcpy(ptr_, data.size() * sizeof(T), data.data(), 
                data.size() * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
  }
  template<typename T> void copy_to(vector<T>& data) const {
    aclrtMemcpy(data.data(), data.size() * sizeof(T), ptr_,
                data.size() * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
  }
private:
  void* ptr_ = nullptr;
  size_t size_ = 0;
};

class ScoreFunctorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    init_env();
    aclrtCreateStream(&stream_);
  }
  void TearDown() override { if (stream_) aclrtDestroyStream(stream_); }

  S run_single(function<void(void*)> launcher) {
    DeviceMem out(sizeof(S));
    launcher(out.get());
    aclrtSynchronizeStream(stream_);
    vector<S> out_data = {0};
    out.copy_to(out_data);
    return out_data[0];
  }

  // 创建设备上的 Bucket 结构体
  Bucket<K, V, S>* alloc_bucket() {
    // 1. 分配 Bucket 结构体
    Bucket<K, V, S>* d_bucket = nullptr;
    aclrtMalloc(reinterpret_cast<void**>(&d_bucket), sizeof(Bucket<K, V, S>), 
                ACL_MEM_MALLOC_HUGE_FIRST);

    // 2. 分配 keys/scores/digests 内存（布局：digests → keys → scores）
    uint32_t reserve = CAP < 128 ? 128 : CAP;
    void* d_mem = nullptr;
    aclrtMalloc(&d_mem, reserve * sizeof(D) + CAP * (sizeof(K) + sizeof(S)),
                ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(d_mem, reserve * sizeof(D) + CAP * (sizeof(K) + sizeof(S)), 0,
                reserve * sizeof(D) + CAP * (sizeof(K) + sizeof(S)));

    // 3. 初始化 Bucket 的指针成员
    Bucket<K, V, S> h_bucket;
    h_bucket.digests_ = reinterpret_cast<D*>(d_mem);
    h_bucket.keys_ = reinterpret_cast<K*>(h_bucket.digests_ + reserve);
    h_bucket.scores_ = reinterpret_cast<S*>(h_bucket.keys_ + CAP);
    h_bucket.vectors = nullptr;

    // 4. 拷贝到设备
    aclrtMemcpy(d_bucket, sizeof(Bucket<K, V, S>), &h_bucket, sizeof(Bucket<K, V, S>),
                ACL_MEMCPY_HOST_TO_DEVICE);

    return d_bucket;
  }

  // 从 Bucket 获取 keys 地址（用于 K* bucket_keys 参数）
  K* get_keys_from_bucket(Bucket<K, V, S>* d_bucket) {
    Bucket<K, V, S> h_bucket;
    aclrtMemcpy(&h_bucket, sizeof(Bucket<K, V, S>), d_bucket, sizeof(Bucket<K, V, S>),
                ACL_MEMCPY_DEVICE_TO_HOST);
    return h_bucket.keys_;
  }

  // 释放 Bucket 结构体
  void free_bucket(Bucket<K, V, S>* d_bucket) {
    if (!d_bucket) return;

    // 读取 Bucket 结构体
    Bucket<K, V, S> h_bucket;
    aclrtMemcpy(&h_bucket, sizeof(Bucket<K, V, S>), d_bucket, sizeof(Bucket<K, V, S>),
                ACL_MEMCPY_DEVICE_TO_HOST);
    
    // 释放内存块
    if (h_bucket.digests_) aclrtFree(h_bucket.digests_);
    
    // 释放 Bucket 结构体
    aclrtFree(d_bucket);
  }
  
  // 读取 scores
  vector<S> read_scores(Bucket<K, V, S>* d_bucket) {
    Bucket<K, V, S> h_bucket;
    aclrtMemcpy(&h_bucket, sizeof(Bucket<K, V, S>), d_bucket, sizeof(Bucket<K, V, S>),
                ACL_MEMCPY_DEVICE_TO_HOST);
    
    vector<S> scores(CAP);
    aclrtMemcpy(scores.data(), CAP * sizeof(S), h_bucket.scores_, CAP * sizeof(S),
                ACL_MEMCPY_DEVICE_TO_HOST);
    return scores;
  }
  
  // 写入 scores
  void write_scores(Bucket<K, V, S>* d_bucket, const vector<S>& scores) {
    Bucket<K, V, S> h_bucket;
    aclrtMemcpy(&h_bucket, sizeof(Bucket<K, V, S>), d_bucket, sizeof(Bucket<K, V, S>),
                ACL_MEMCPY_DEVICE_TO_HOST);
    
    aclrtMemcpy(h_bucket.scores_, CAP * sizeof(S), scores.data(), CAP * sizeof(S),
                ACL_MEMCPY_HOST_TO_DEVICE);
  }
  
  // 读取 digests
  vector<D> read_digests(Bucket<K, V, S>* d_bucket) {
    Bucket<K, V, S> h_bucket;
    aclrtMemcpy(&h_bucket, sizeof(Bucket<K, V, S>), d_bucket, sizeof(Bucket<K, V, S>),
                ACL_MEMCPY_DEVICE_TO_HOST);
    
    vector<D> result(CAP);
    aclrtMemcpy(result.data(), CAP * sizeof(D), h_bucket.digests_, CAP * sizeof(D),
                ACL_MEMCPY_DEVICE_TO_HOST);
    return result;
  }

  aclrtStream stream_ = nullptr;
};

// desired_when_missed
TEST_F(ScoreFunctorTest, desired_lru) {
  S cycle = 9876543210UL;
  S result = run_single([&](void* out) {
    ACLRT_LAUNCH_KERNEL(test_desired_when_missed_kernel)(
        1, stream_, EvictStrategyInternal::kLru, 0, 0, 0, cycle, out);
  });
  EXPECT_EQ(result, cycle);
}
