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

#include "tf_bridge/tf/xla_op_registry.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace {

TEST(XlaOpRegistryTest, GetCompilationDevice) {
  const XlaOpRegistry::DeviceRegistration* registration;
  // The NPU device should be registered as a compilation device.
  ASSERT_TRUE(XlaOpRegistry::GetCompilationDevice(DEVICE_NPU, &registration));
  EXPECT_EQ(registration->compilation_device_name, DEVICE_NPU_XLA_JIT);
  EXPECT_EQ(registration->autoclustering_policy,
              XlaOpRegistry::AutoclusteringPolicy::kIfEnabledGlobally);
  
  // A non-existent device should not be found.
  EXPECT_FALSE(XlaOpRegistry::GetCompilationDevice("NON_EXISTENT_DEVICE", &registration));
}

// Helper to find a KernelDef for a specific op in a list of kernels.
const KernelDef* FindKernel(const string& op_name,
                          const std::vector<const KernelDef*>& kernels) {
  for (const KernelDef* kernel : kernels) {
    if (kernel->op() == op_name) {
      return kernel;
    }
  }
  return nullptr;
}

TEST(XlaOpRegistryTest, DeviceKernels) {
  // This triggers the lazy registration of all kernels.
  XlaOpRegistry::RegisterCompilationKernels();
  
  std::vector<const KernelDef*> kernels =
      XlaOpRegistry::DeviceKernels(DEVICE_NPU_XLA_JIT, true);
      
  // Ensure some kernels were registered. There are many registered in the .cpp file.
  EXPECT_FALSE(kernels.empty());
  
  // Check for a simple op like "Add".
  const KernelDef* add_kernel = FindKernel("Add", kernels);
  ASSERT_NE(add_kernel, nullptr);
  EXPECT_EQ(add_kernel->device_type(), DEVICE_NPU_XLA_JIT);

  // Check for an op with type constraints, like "MatMul".
  const KernelDef* matmul_kernel = FindKernel("MatMul", kernels);
  ASSERT_NE(matmul_kernel, nullptr);
  EXPECT_EQ(matmul_kernel->device_type(), DEVICE_NPU_XLA_JIT);
  
  // Verify the type constraints on MatMul's "T" attribute.
  bool found_t_constraint = false;
  for (const auto& constraint : matmul_kernel->constraint()) {
    if (constraint.name() == "T") {
      found_t_constraint = true;
      const auto& allowed = constraint.allowed_values().list().type();
      EXPECT_TRUE(std::find(allowed.begin(), allowed.end(), DT_FLOAT) != allowed.end());
      EXPECT_TRUE(std::find(allowed.begin(), allowed.end(), DT_HALF) != allowed.end());
      break;
    }
  }
  EXPECT_TRUE(found_t_constraint);
}

TEST(XlaOpRegistryTest, CompileTimeConstantInputs) {
  NodeDef reshape_def;
  reshape_def.set_op("Reshape");
  reshape_def.set_name("my_reshape");
  
  const OpDef* op_def;
  TF_ASSERT_OK(OpRegistry::Global()->LookUpOpDef("Reshape", &op_def));

  // For "Reshape", the "shape" input is marked as a compile-time constant.
  std::vector<int> const_inputs;
  TF_ASSERT_OK(XlaOpRegistry::CompileTimeConstantInputs(reshape_def, nullptr, op_def, &const_inputs));
  
  // The "shape" input is the second input (index 1).
  ASSERT_EQ(const_inputs.size(), 1);
  EXPECT_EQ(const_inputs[0], 1);
  
  // Test for an op with no compile-time const inputs.
  NodeDef add_def;
  add_def.set_op("Add");
  const_inputs.clear();
  TF_ASSERT_OK(OpRegistry::Global()->LookUpOpDef("Add", &op_def));
  TF_ASSERT_OK(XlaOpRegistry::CompileTimeConstantInputs(add_def, nullptr, op_def, &const_inputs));
  EXPECT_TRUE(const_inputs.empty());
}

TEST(XlaOpRegistryTest, IsMetadataOp) {
  // "Shape" is registered as a metadata op.
  EXPECT_TRUE(XlaOpRegistry::IsMetadataOp("Shape"));
  EXPECT_TRUE(XlaOpRegistry::IsMetadataOp("Rank"));
  EXPECT_TRUE(XlaOpRegistry::IsMetadataOp("Size"));
  
  // "Add" is not a metadata op.
  EXPECT_FALSE(XlaOpRegistry::IsMetadataOp("Add"));
}

TEST(XlaOpRegistryTest, GetAllRegisteredOps) {
    auto ops = XlaOpRegistry::GetAllRegisteredOps();
    // Check if some representative ops are in the list.
    EXPECT_TRUE(std::find(ops.begin(), ops.end(), "MatMul") != ops.end());
    EXPECT_TRUE(std::find(ops.begin(), ops.end(), "Add") != ops.end());
    EXPECT_TRUE(std::find(ops.begin(), ops.end(), "Shape") != ops.end());

    // The list should be sorted.
    EXPECT_TRUE(std::is_sorted(ops.begin(), ops.end()));
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
