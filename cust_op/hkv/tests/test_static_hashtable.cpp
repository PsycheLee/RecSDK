#include <vector>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "../static_hashtable/inc/hashtable_tiling.h"
#include "aclrtlaunch_embedding_hash_table_lookup_or_insert.h"

using namespace std;

template <class T>
T RoundUp8(const T value)
{
    const T roundSize = 8;
    return (value / roundSize + 1) * roundSize;
}

template <class K, class S>
void CreateContinuousKeys(K *hostKeys, S *hostScores, const size_t keyNum,
                          const K start = 0, int freqRange = 1000) {
  for (K i = 0; i < keyNum; i++) {
    hostKeys[i] = start + static_cast<K>(i);
    if (hostScores != nullptr) {
        hostScores[i] = hostKeys[i] % freqRange;
    }
  }
}

template <class K, class V>
void InitValueUsingKey(K* hostKeys, V* hostValues, const size_t keyNum,
                          size_t dim) {
  for (size_t i = 0; i < keyNum; i++) {
    for (size_t j = 0; j < dim; j++) {
      hostValues[i * dim + j] = static_cast<V>(hostKeys[i] * 0.00001);
    }
  }
}

TEST(test_static_table, lookup_or_insert)
{
    // 1. 初始化
    const char *socVersion = "Ascend910_9589";
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    ASSERT_NE(ascendcPlatform, nullptr);

    ASSERT_EQ(aclInit(nullptr), ACL_ERROR_NONE);
    int32_t deviceId = 0;
    ASSERT_EQ(aclrtSetDevice(deviceId), ACL_ERROR_NONE);

    uint32_t blockDim = ascendcPlatform->GetCoreNumAiv();
    size_t freeMem = 0;
    size_t totalMem = 0;
    size_t hbmForValues = 4UL << 30;
    ASSERT_EQ(aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem), ACL_ERROR_NONE);
    ASSERT_GT(freeMem, hbmForValues) << "free HBM is not enough";

    // 2. 数据准备
    size_t dim = 8;
    size_t initCapacity = 128UL * 1024 * 1024;
    size_t keyNum = 1UL * 1024 * 1024;

    using K = uint64_t;
    using V = float;
    using S = uint64_t;
    size_t eachKeySize = sizeof(K);
    size_t eachValueSize = sizeof(V);
    size_t eachScoreSize = sizeof(S);

    // 2.1 申请host内存
    K *hostKeys = nullptr;
    V *hostValues = nullptr;
    S *hostScores = nullptr;
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostKeys), keyNum * eachKeySize), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostValues), keyNum * eachValueSize * dim), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostScores), keyNum * eachScoreSize), ACL_ERROR_NONE);
    
    // 2.2 申请hbm内存
    K *deviceKeys = nullptr;
    V *deviceValues = nullptr;
    S *deviceScores = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceKeys), keyNum * eachKeySize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceValues), keyNum * eachValueSize * dim, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceScores), keyNum * eachScoreSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);

    aclrtStream stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_ERROR_NONE);
    void *workspace = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&workspace), 16UL * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);

    // 3. 建表
    constexpr int64_t VALUE_OFFSET = sizeof(int64_t) * 3;
    InitEmbeddingHashTableTilingData initTiling {
        .bucketSize = initCapacity,
        .embeddingDim = dim,
        .initializerMode = 1,
        .constantValue = 0.0f,
        .bucketLength = RoundUp8(VALUE_OFFSET + dim * eachValueSize) / 8,
        .useThreadDim = 512,
    };

    uint8_t *hostTableHandle = nullptr;
    uint8_t *deviceTableHandle = nullptr;
    size_t tableHandleSize = sizeof(HashTableHandle);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void **>(&hostTableHandle), tableHandleSize), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceTableHandle), tableHandleSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);

    uint8_t *deviceTable = nullptr;
    size_t deviceTableSize = initTiling.bucketLength * initTiling.bucketSize * 8;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceTable), deviceTableSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);
    int64_t *deviceTableAddr = nullptr;
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void **>(&deviceTableAddr), sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST), ACL_ERROR_NONE);

    // 3.1 记录table的addr，并且host和device同步
    int64_t deviceTableAddrValue = reinterpret_cast<int64_t>(deviceTable);
    ASSERT_EQ(aclrtMemcpy(deviceTableAddr, sizeof(int64_t), &deviceTableAddrValue, sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE),
        ACL_ERROR_NONE);

    // 3.2 初始化hostHandle并同步
    HashTableHandle *hostTableHandlePoint = reinterpret_cast<HashTableHandle *>(hostTableHandle);
    hostTableHandlePoint->table_addr = reinterpret_cast<int64_t>(deviceTableAddr);
    hostTableHandlePoint->size_all = 0;
    hostTableHandlePoint->size_all_noexport = 0;
    hostTableHandlePoint->size_filter = 0;
    hostTableHandlePoint->size_filter_noexport = 0;
    ASSERT_EQ(aclrtMemcpy(deviceTableHandle, tableHandleSize, hostTableHandle, tableHandleSize, ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);

    void *sampledValues = nullptr;
    extern void init_embedding_hash_table_do(uint32_t , void *, uint8_t *,void *, void* , InitEmbeddingHashTableTilingData *);
    init_embedding_hash_table_do(blockDim, stream, deviceTableHandle, sampledValues, workspace, &initTiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    // 4. 插值
    // 4.1 生产随机值并同步device
    K start = 0;
    CreateContinuousKeys(hostKeys, hostScores, keyNum, start);
    InitValueUsingKey(hostKeys, hostValues, keyNum, dim);
    ASSERT_EQ(aclrtMemcpy(deviceKeys, keyNum * eachKeySize, hostKeys, keyNum * eachKeySize,
        ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtMemcpy(deviceValues, keyNum * eachValueSize * dim, hostValues,
        keyNum * eachValueSize * dim, ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);

    // 4.2 下发算子
    LookupOtInsertTilingData lookupOrInsertTiling {
        .size = initCapacity,
        .embeddingDim = dim,
        .filterFreq = 0,
        .keyNum = keyNum,
        .filterMode = 0,
        .defaultKeyOrValue = 0,
        .defaultKey = 0,
        .filterKeyFlag = 0,
        .filterKey = 0,
        .usedThread = 512,
    };
    ACLRT_LAUNCH_KERNEL(embedding_hash_table_lookup_or_insert)(blockDim, stream, deviceTableHandle, deviceKeys, deviceValues, workspace, &lookupOrInsertTiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    // 5. 校验结果
    vector<V> gtValues(keyNum * dim, 0);
    ASSERT_EQ(aclrtMemcpy(gtValues.data(), keyNum * eachValueSize * dim, deviceValues, keyNum * eachValueSize * dim,
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);
    
    vector<V> realValues(keyNum * dim, 0);
    ASSERT_EQ(aclrtMemcpy(deviceValues, keyNum * eachValueSize * dim, realValues.data(),
        keyNum * eachValueSize * dim, ACL_MEMCPY_HOST_TO_DEVICE), ACL_ERROR_NONE);
    ACLRT_LAUNCH_KERNEL(embedding_hash_table_lookup_or_insert)(blockDim, stream, deviceTableHandle, deviceKeys, deviceValues, workspace, &lookupOrInsertTiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_ERROR_NONE);

    ASSERT_EQ(aclrtMemcpy(realValues.data(), keyNum * eachValueSize * dim, deviceValues, keyNum * eachValueSize * dim,
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_ERROR_NONE);

    // 6. 释放内存
    ASSERT_EQ(aclrtFree(deviceKeys), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(deviceValues), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(workspace), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(deviceTableHandle), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(deviceTable), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFree(deviceTableAddr), ACL_ERROR_NONE);

    ASSERT_EQ(aclrtFreeHost(hostKeys), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFreeHost(hostValues), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFreeHost(hostScores), ACL_ERROR_NONE);
    ASSERT_EQ(aclrtFreeHost(hostTableHandle), ACL_ERROR_NONE);

    ASSERT_EQ(aclrtResetDevice(deviceId), ACL_ERROR_NONE);
    aclFinalize();
}