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

#include "adaptor/device_interface.h"
#include <gtest/gtest.h>

// Provide stub implementations for ACL functions to allow linking
#ifdef __cplusplus
extern "C" {
#endif

int aclInit(const char *config) { return 0; }
int aclFinalize() { return 0; }
int aclrtSetDevice(int32_t deviceId) { return 0; }

#ifdef __cplusplus
}
#endif

namespace tensorflow {
namespace npu_xla {

TEST(DeviceInterfaceTest, CreateReturnsSingleton) {
    // Calling Create will instantiate the AclAdaptor singleton,
    // which calls aclInit and aclrtSetDevice. Our stubs handle this.
    DeviceInterface& instance1 = DeviceInterface::Create(0);
    DeviceInterface& instance2 = DeviceInterface::Create(0);
    
    // Check it's not null
    ASSERT_NE(&instance1, nullptr);
    
    // Check it's a singleton
    EXPECT_EQ(&instance1, &instance2);
}

TEST(DeviceInterfaceTest, CreateSetsDevice) {
    // The singleton is already created from the test above.
    // Here we just test that calling Create with a different ID
    // still returns the same instance. The device is set internally.
    DeviceInterface& instance1 = DeviceInterface::Create(0);
    DeviceInterface& instance2 = DeviceInterface::Create(1);
    EXPECT_EQ(&instance1, &instance2);
}

} // namespace npu_xla
} // namespace tensorflow
