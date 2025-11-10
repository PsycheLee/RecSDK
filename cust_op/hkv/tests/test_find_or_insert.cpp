#include <vector>
#include <memory>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include "acl/acl.h"
#include "test_common.h"
#include "hkv_hashtable.h"

using namespace std;
using namespace npu::hkv;

TEST(test_find_or_insert, basic_function)
{
    // 1. 初始化
    ASSERT_EQ(aclInit(nullptr), ACL_ERROR_NONE);
    int32_t deviceId = 0;
    ASSERT_EQ(aclrtSetDevice(deviceId), ACL_ERROR_NONE);

    size_t freeMem = 0;
    size_t totalMem = 0;
    constexpr size_t hbmForValues = 4UL << 30;
    ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem), ACL_ERROR_NONE);
    ASSERT_GT(freeMem, hbmForValues) << "free HBM is not enough free:" << freeMem << "need:" << hbmForValues;

    constexpr size_t dim = 8;
    constexpr size_t initCapacity = 128UL * 1024 * 1024;
    constexpr size_t keyNum = 1UL * 1024 * 1024;

    using K = uint64_t;
    using V = float;
    using S = uint64_t;
    size_t eachKeySize = sizeof(K);
    size_t eachValueSize = sizeof(V);
    size_t eachScoreSize = sizeof(S);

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

    // 3. 数据准备
    // 3.1 host数据
    vector<K> hostKeys(keyNum, 0);
    vector<V> hostValues(keyNum * dim, 0);

    // 3.2 申请hbm内存
    K *deviceKeys = nullptr;
    V **deviceValuesPtr = nullptr;
    bool *deviceFound = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceKeys), keyNum * eachKeySize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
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

    // 4.2 下发算子
    table.find_or_insert(keyNum, deviceKeys, deviceValuesPtr, deviceFound, nullptr, stream);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    // 4.3 写值
    bool *hostFound = nullptr;
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostFound), keyNum * sizeof(bool)), ACL_ERROR_NONE);
    size_t foundNum = 0;
    ASSERT_EQ(aclrtMemcpy(hostFound, keyNum * sizeof(bool), deviceFound, keyNum * sizeof(bool),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    vector<void *> expectValuesPtr(keyNum, nullptr);
    ASSERT_EQ(aclrtMemcpy(expectValuesPtr.data(), keyNum * sizeof(void *), deviceValuesPtr, keyNum * sizeof(void *),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    for (size_t i = 0; i < keyNum; i++) {
        if (hostFound[i]) {
            ASSERT_NE(expectValuesPtr[i], nullptr);
            vector<V> expectValues(dim, i);
            ASSERT_EQ(aclrtMemcpy(deviceValuesPtr[i], dim * eachValueSize, expectValues.data(), dim * eachValueSize,
                ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);
            foundNum++;
        } else {
            EXPECT_EQ(expectValuesPtr[i], nullptr);
        }
    }
    ASSERT_NE(foundNum, 0);


    // 5. 校验结果
    ASSERT_EQ(aclrtMemset(deviceValuesPtr, keyNum * sizeof(V *), 0, keyNum * sizeof(V *)), ACL_ERROR_NONE);
    table.find_or_insert(keyNum, deviceKeys, deviceValuesPtr, deviceFound, nullptr, stream);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    vector<void *> realValuesPtr(keyNum, nullptr);
    ASSERT_EQ(aclrtMemcpy(realValuesPtr.data(), keyNum * sizeof(void *), deviceValuesPtr, keyNum * sizeof(void *),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    // 5.1 values指针相同
    EXPECT_EQ(realValuesPtr, expectValuesPtr);

    bool *hostFoundAgain = nullptr;
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostFoundAgain), keyNum * sizeof(bool)), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(hostFoundAgain, keyNum * sizeof(bool), deviceFound, keyNum * sizeof(bool),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    // 5.2 结果相同
    for (size_t i = 0; i < keyNum; i++) {
        EXPECT_EQ(hostFound[i], hostFoundAgain[i]);
        if (hostFoundAgain[i]) {
            ASSERT_NE(realValuesPtr[i], nullptr);
            vector<V> expectValues(dim, i);
            vector<V> realValues(dim, 0);
            ASSERT_EQ(aclrtMemcpy(realValues.data(), dim * eachValueSize, realValuesPtr[i], dim * eachValueSize,
                ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);
            EXPECT_EQ(realValues, expectValues);
        } else {
            EXPECT_EQ(realValuesPtr[i], nullptr);
        }
    }

    // 6. 释放内存
    ASSERT_EQ(aclrtFreeHost(hostFound), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFreeHost(hostFoundAgain), ACL_ERROR_NONE);

    ASSERT_EQ(aclrtFree(deviceKeys), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(deviceValuesPtr), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(deviceFound), ACL_ERROR_NONE);

    ASSERT_EQ(aclrtResetDevice(deviceId), ACL_ERROR_NONE);
    aclFinalize();
}