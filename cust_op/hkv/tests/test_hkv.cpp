#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include "debug.h"

using namespace std;
using namespace npu::hkv;

TEST(test_hkv, debug)
{
    const string str = "this is a test msg.";
    NpuException excep(str);
    EXPECT_EQ(excep.what(), str);
}