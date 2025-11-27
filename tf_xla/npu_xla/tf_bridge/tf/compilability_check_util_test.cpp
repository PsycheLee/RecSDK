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

#include "tf_bridge/tf/compilability_check_util.h"

#include "tensorflow/core/framework/function_testlib.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/tf/xla_op_registry.h"

namespace tensorflow {
namespace npu_xla {
namespace {

// This op is not registered with the XLA backend, so it is not compilable.
REGISTER_OP("UncompilableOp").Input("a: float").Output("b: float");

class CompilabilityCheckTest : public ::testing::Test {
 protected:
  CompilabilityCheckTest() {
    // The op registry needs to be initialized.
    XlaOpRegistry::RegisterCompilationKernels();
    DeviceType jit_device_type(DEVICE_NPU_XLA_JIT);

    const XlaOpRegistry::DeviceRegistration* registration;
    XlaOpRegistry::GetCompilationDevice(DEVICE_NPU, &registration);
    
    checker_ = std::make_unique<RecursiveCompilabilityChecker>(
        CreateOperationFilter(*registration), &jit_device_type);
  }

  std::unique_ptr<RecursiveCompilabilityChecker> checker_;
};

TEST_F(CompilabilityCheckTest, SimpleOps) {
  // MatMul is a compilable op.
  NodeDef matmul_def;
  TF_ASSERT_OK(NodeDefBuilder("matmul", "MatMul")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Finalize(&matmul_def));
  Graph g(OpRegistry::Global());
  Node* matmul_node;
  TF_ASSERT_OK(Graph::DoImport(matmul_def, &g, {}, &matmul_node));
  EXPECT_TRUE(checker_->IsCompilableNode(*matmul_node, nullptr));

  // UncompilableOp is not compilable.
  NodeDef uncompilable_def;
  TF_ASSERT_OK(NodeDefBuilder("uncompilable", "UncompilableOp")
                   .Input(FakeInput(DT_FLOAT))
                   .Finalize(&uncompilable_def));
  Node* uncompilable_node;
  TF_ASSERT_OK(Graph::DoImport(uncompilable_def, &g, {}, &uncompilable_node));
  EXPECT_FALSE(checker_->IsCompilableNode(*uncompilable_node, nullptr));
}

TEST_F(CompilabilityCheckTest, CompilableFunctionCall) {
  // Create a function that contains only compilable ops.
  FunctionDef compilable_func = test::function::XTimesY();
  compilable_func.mutable_signature()->set_name("CompilableFunc");
  FunctionDefLibrary f_lib;
  *f_lib.add_function() = compilable_func;
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), f_lib);
  
  // Create a call node for the function.
  NodeDef call_def;
  TF_ASSERT_OK(NodeDefBuilder("call", "PartitionedCall")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("f", NameAttrList())
                   .Finalize(&call_def));
  call_def.mutable_attr()->at("f").mutable_func()->set_name("CompilableFunc");
  
  EXPECT_TRUE(checker_->IsCompilableCall(call_def, &flib_def));
}

TEST_F(CompilabilityCheckTest, UncompilableFunctionCall) {
  // Create a function that contains an uncompilable op.
  FunctionDef uncompilable_func = test::function::XTimesY();
  uncompilable_func.mutable_signature()->set_name("UncompilableFunc");
  *uncompilable_func.add_node_def() = 
      NodeDefBuilder("uncompilable_op", "UncompilableOp")
          .Input(FakeInput(DT_FLOAT))
          .Finalize();

  FunctionDefLibrary f_lib;
  *f_lib.add_function() = uncompilable_func;
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), f_lib);

  // Create a call node for the function.
  NodeDef call_def;
  TF_ASSERT_OK(NodeDefBuilder("call", "PartitionedCall")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("f", NameAttrList())
                   .Finalize(&call_def));
  call_def.mutable_attr()->at("f").mutable_func()->set_name("UncompilableFunc");

  EXPECT_FALSE(checker_->IsCompilableCall(call_def, &flib_def));
}

TEST_F(CompilabilityCheckTest, OperationFilter) {
  // StackV2 is compilable, but let's test filtering it.
  NodeDef stack_def;
  TF_ASSERT_OK(NodeDefBuilder("stack", "StackV2")
                   .Attr("elem_type", DT_FLOAT)
                   .Finalize(&stack_def));
  Graph g(OpRegistry::Global());
  Node* stack_node;
  TF_ASSERT_OK(Graph::DoImport(stack_def, &g, {}, &stack_node));

  // Default filter for NPU disallows Stack ops.
  EXPECT_FALSE(checker_->IsCompilableNode(*stack_node, nullptr));

  // Now create a checker that allows stack ops.
  DeviceType jit_device_type(DEVICE_NPU_XLA_JIT);
  RecursiveCompilabilityChecker::OperationFilter filter = CreateAllowAllOperationFilter();
  RecursiveCompilabilityChecker checker_with_filter(&filter, &jit_device_type);
  EXPECT_TRUE(checker_with_filter.IsCompilableNode(*stack_node, nullptr));
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
