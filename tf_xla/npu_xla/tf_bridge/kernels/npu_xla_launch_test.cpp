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

#include "tf_bridge/kernels/npu_xla_launch.h"

#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/kernels/compilation_cache.h"
#include "tf_bridge/executable/executable.h"

namespace tensorflow {
namespace npu_xla {

// Mock for Executable::Run. It just copies input 0 to output 0.
Status Executable::Run(OpKernelContext* ctx) {
  Tensor* output;
  const Tensor& input = ctx->input(0);
  TF_RETURN_IF_ERROR(ctx->allocate_output(0, input.shape(), &output));
  output->flat<float>() = input.flat<float>();
  return absl::OkStatus();
}

// Mock for CompilationCache::Compile. It returns a fake executable.
Status CompilationCache::Compile(
    std::unique_ptr<CompilerInput> input, const NameAttrList& function,
    const std::map<int, Tensor>& constant_args,
    const std::set<int>& fixed_shape_args, const std::set<int>& host_args,
    const std::map<int, OptionalTensor>& variable_args, OpKernelContext* ctx,
    Executable** executable) {
  // Return a statically allocated, dummy executable.
  static Executable fake_executable(CompilationResultProto());
  *executable = &fake_executable;
  return absl::OkStatus();
}


class NpuXlaLaunchOpTest : public OpsTestBase {
 protected:
  void SetUp() override {
    OpsTestBase::SetUp();
    // Register the NPU device
    SetDevice(DEVICE_NPU,
              std::make_unique<Device>(
                  Env::Default(), DeviceRegistration("/job:localhost/replica:0/task:0/device:NPU:0",
                                                     {}, "NPU")));
  }
};

TEST_F(NpuXlaLaunchOpTest, BasicExecution) {
  // 1. Define a simple function to be "compiled".
  FunctionDef func = FunctionDefHelper::Create(
      "test_func_identity", {"a:float"}, {"o:float"}, {},
      {{{"identity"}, "Identity", {"a"}, {{"T", DT_FLOAT}}}},
      /*ret_def=*/{{"o", "identity:output:0"}});
  TF_ASSERT_OK(AddFunction(func));

  // 2. Build the NpuXlaLaunchOp kernel NodeDef.
  NameAttrList func_attr;
  func_attr.set_name("test_func_identity");
  TF_ASSERT_OK(NodeDefBuilder("npu_xla_launch", "NpuXlaLaunch")
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("Tconstants", DataTypeVector{})
                   .Attr("Targs", DataTypeVector{DT_FLOAT})
                   .Attr("Nresources", 0)
                   .Attr("mlir_function", func_attr)
                   .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());

  // 3. Provide inputs and run the kernel.
  AddInput<float>(TensorShape({2, 3}),
                   {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  TF_ASSERT_OK(RunOpKernel());

  // 4. Verify the output.
  // Our mocked Executable::Run copies the input to the output.
  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 3}));
  test::FillValues<float>(&expected, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

}  // namespace npu_xla
}  // namespace tensorflow
