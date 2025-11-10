#include <vector>
#include <memory>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include "acl/acl.h"
#include "test_common.h"
#include "hkv_hashtable.h"

using namespace std;
using namespace npu::hkv;

TEST(test_insert_or_assign, basic_function)
{
    // 1. 初始化
    ASSERT_EQ(aclInit(nullptr), ACL_ERROR_NONE);
    int32_t deviceId = 0;
    ASSERT_EQ(aclrtSetDevice(deviceId), ACL_ERROR_NONE);

    size_t totalMem = 0;
    size_t freeMem = 0;
    constexpr size_t hbmForValues = 4UL << 30;
    ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem), ACL_ERROR_NONE);
    ASSERT_GT(freeMem, hbmForValues) << "free HBM is not enough free:" << freeMem << "need:" << hbmForValues;

    constexpr size_t dim = 8;
    constexpr size_t keyNum = 1UL * 1024 * 1024;
    constexpr size_t initCapacity = 128UL * 1024 * 1024;

    using K = uint64_t;
    using V = float;
    using S = uint64_t;
    size_t eachKeySize = sizeof(K);
    size_t eachScoreSize = sizeof(S);
    size_t eachValueSize = sizeof(V);

    // 2. 建表
    HashTableOptions options {
        .init_capacity = initCapacity,
        .max_capacity = initCapacity,
        .max_hbm_for_vectors = hbmForValues,
        .dim = dim,
        .io_by_cpu = false,
    };
    using Table = HashTable<K, V>;

    Table table;
    table.init(options);

    vector<K> hostKeys(keyNum, 0);
    vector<V> hostValues(keyNum * dim, 0);

    // 3.2 申请hbm内存
    K *deviceKeys = nullptr;
    V *deviceValues = nullptr;
    V **deviceValuesPtr = nullptr;
    bool *deviceFound = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceKeys), keyNum * eachKeySize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceValues), keyNum * eachValueSize * dim, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceValuesPtr), keyNum * sizeof(V *), ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceFound), keyNum * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);

    aclrtStream stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);

    // 4. 插值
    // 4.1 生产随机值
    S *scores = nullptr;
    CreateContinuousKeys(hostKeys.data(), scores, keyNum);
    InitValueUsingKey(hostKeys.data(), hostValues.data(), keyNum, dim);
    ASSERT_EQ(aclrtMemcpy(deviceKeys, keyNum * eachKeySize, hostKeys.data(), keyNum * eachKeySize,
        ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(deviceValues, keyNum * eachValueSize * dim, hostValues.data(), keyNum * eachValueSize * dim,
        ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);
    
    // 4.2 插值
    table.insert_or_assign(keyNum, deviceKeys, deviceValues, nullptr, stream);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    // 5. 校验值
    table.find_or_insert(keyNum, deviceKeys, deviceValuesPtr, deviceFound, nullptr, stream);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    bool *hostFound = nullptr;
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostFound), keyNum * sizeof(bool)), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(hostFound, keyNum * sizeof(bool), deviceFound, keyNum * sizeof(bool),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    vector<void *> realValuesPtr(keyNum, nullptr);
    ASSERT_EQ(aclrtMemcpy(realValuesPtr.data(), keyNum * sizeof(void *), deviceValuesPtr, keyNum * sizeof(void *),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    size_t foundNum = 0;
    for (size_t i = 0; i < keyNum; i++) {
        if (hostFound[i]) {
            ASSERT_NE(realValuesPtr[i], nullptr);
            foundNum++;

            vector<V> realValues(dim, 0);
            ASSERT_EQ(aclrtMemcpy(realValues.data(), dim * eachValueSize, deviceValuesPtr[i], dim * eachValueSize,
                ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
            vector<V> expectValues(hostValues.begin() + i * dim, hostValues.begin() + i * dim + dim);
            EXPECT_EQ(expectValues, realValues);
        } else {
            EXPECT_EQ(realValuesPtr[i], nullptr);
        }
    }
    EXPECT_EQ(foundNum, keyNum);
}