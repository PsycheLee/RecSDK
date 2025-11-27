/* Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#include "adaptor/acl_adaptor.h"
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "common_hdrs/types.h"
#include <acl/acl.h>

using namespace tensorflow::npu_xla;
using ::testing::_;
using ::testing::DoAll;
using ::testing::Return;
using ::testing::SetArgPointee;

// Mocking the C ACL API
class AclApiMock {
public:
    virtual ~AclApiMock() = default;
    MOCK_METHOD(aclError, aclInit, (const char *configPath));
    MOCK_METHOD(aclError, aclFinalize, ());
    MOCK_METHOD(aclError, aclrtSetDevice, (int32_t deviceId));
    MOCK_METHOD(aclError, aclrtMalloc, (void **devPtr, size_t size, aclrtMemMallocPolicy policy));
    MOCK_METHOD(aclError, aclrtFree, (void *devPtr));
    MOCK_METHOD(aclError, aclrtMemcpy, (void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind));
};

AclApiMock* g_acl_mock = nullptr;

// C-style stubs that call the mock object
#ifdef __cplusplus
extern "C" {
#endif

aclError aclInit(const char* configPath) {
    if (g_acl_mock) return g_acl_mock->aclInit(configPath);
    return ACL_SUCCESS;
}

aclError aclFinalize() {
    if (g_acl_mock) return g_acl_mock->aclFinalize();
    return ACL_SUCCESS;
}

aclError aclrtSetDevice(int32_t deviceId) {
    if (g_acl_mock) return g_acl_mock->aclrtSetDevice(deviceId);
    return ACL_SUCCESS;
}

aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy policy) {
    if (g_acl_mock) return g_acl_mock->aclrtMalloc(devPtr, size, policy);
    return ACL_ERROR_NONE;
}

aclError aclrtFree(void *devPtr) {
    if (g_acl_mock) return g_acl_mock->aclrtFree(devPtr);
    return ACL_SUCCESS;
}

aclError aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind) {
    if (g_acl_mock) return g_acl_mock->aclrtMemcpy(dst, destMax, src, count, kind);
    return ACL_SUCCESS;
}

#ifdef __cplusplus
}
#endif

class AclAdaptorTest : public ::testing::Test {
protected:
    // Due to the singleton nature of AclAdaptor, we use a single test case
    // to ensure mocks are correctly set up before the singleton is instantiated.
    static AclApiMock* mock;

    static void SetUpTestSuite() {
        // This is called once before all tests in this fixture.
        // We set up a new mock instance here.
        mock = new AclApiMock();
        g_acl_mock = mock;
    }

    static void TearDownTestSuite() {
        // This is called once after all tests in this fixture.
        g_acl_mock = nullptr;
        delete mock;
        mock = nullptr;
    }
};

AclApiMock* AclAdaptorTest::mock = nullptr;

TEST_F(AclAdaptorTest, AllMethods) {
    // The AclAdaptor singleton is created upon first call to GetInstance.
    // The constructor calls aclInit. Let's set the expectation for it.
    // This relies on this test running first and GetInstance not being called before.
    EXPECT_CALL(*mock, aclInit(nullptr)).WillOnce(Return(ACL_SUCCESS));
    EXPECT_CALL(*mock, aclrtSetDevice(0)).WillOnce(Return(ACL_SUCCESS));

    AclAdaptor& adaptor = AclAdaptor::GetInstance(0);

    // Test SetDevice
    EXPECT_CALL(*mock, aclrtSetDevice(1)).WillOnce(Return(ACL_SUCCESS));
    adaptor.SetDevice(1);

    // Test Allocate success
    size_t size = 1024;
    void* fake_ptr = &size;
    EXPECT_CALL(*mock, aclrtMalloc(_, size, ACL_MEM_MALLOC_HUGE_FIRST))
        .WillOnce(DoAll(SetArgPointee<0>(fake_ptr), Return(ACL_SUCCESS)));
    void* allocated = adaptor.Allocate(size);
    EXPECT_EQ(allocated, fake_ptr);

    // Test Allocate failure
    EXPECT_CALL(*mock, aclrtMalloc(_, size, ACL_MEM_MALLOC_HUGE_FIRST))
        .WillOnce(Return(ACL_ERROR_RT_MEMORY_ALLOCATION));
    allocated = adaptor.Allocate(size);
    EXPECT_EQ(allocated, nullptr);

    // Test Deallocate success
    EXPECT_CALL(*mock, aclrtFree(fake_ptr)).WillOnce(Return(ACL_SUCCESS));
    adaptor.Deallocate(fake_ptr);

    // Test Deallocate failure (should only log, not crash)
    EXPECT_CALL(*mock, aclrtFree(fake_ptr)).WillOnce(Return(ACL_ERROR_RT_MEMORY_FREE));
    adaptor.Deallocate(fake_ptr);

    // Test MemcpyHToD success
    char src_buf[1024];
    EXPECT_CALL(*mock, aclrtMemcpy(fake_ptr, size, src_buf, size, ACL_MEMCPY_HOST_TO_DEVICE))
        .WillOnce(Return(ACL_SUCCESS));
    bool success = adaptor.MemcpyHToD(fake_ptr, size, src_buf, size);
    EXPECT_TRUE(success);

    // Test MemcpyHToD failure
    EXPECT_CALL(*mock, aclrtMemcpy(fake_ptr, size, src_buf, size, ACL_MEMCPY_HOST_TO_DEVICE))
        .WillOnce(Return(ACL_ERROR_RT_MEMCPY_FAILED));
    success = adaptor.MemcpyHToD(fake_ptr, size, src_buf, size);
    EXPECT_FALSE(success);

    // Test MemcpyDToH success
    char dst_buf[1024];
    EXPECT_CALL(*mock, aclrtMemcpy(dst_buf, size, fake_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST))
        .WillOnce(Return(ACL_SUCCESS));
    success = adaptor.MemcpyDToH(dst_buf, size, fake_ptr, size);
    EXPECT_TRUE(success);

    // Test MemcpyDToH failure
    EXPECT_CALL(*mock, aclrtMemcpy(dst_buf, size, fake_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST))
        .WillOnce(Return(ACL_ERROR_RT_MEMCPY_FAILED));
    success = adaptor.MemcpyDToH(dst_buf, size, fake_ptr, size);
    EXPECT_FALSE(success);
}
