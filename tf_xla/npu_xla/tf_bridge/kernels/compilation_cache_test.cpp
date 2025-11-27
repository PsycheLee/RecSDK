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

#include "tf_bridge/kernels/compilation_cache.h"

#include <fstream>

#include "absl/strings/str_cat.h"
#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/common.h"
#include "tf_bridge/executable/executable.h"

namespace tensorflow {
namespace npu_xla {

// Global state for mocks
namespace {
int g_compile_function_calls = 0;
}  // namespace

// Mock of the actual compilation function.
Status CompileFunction(const std::string& func_name,
                       const std::string& tf_mlir_bin_path,
                       const std::string& compile_dir, CompilerInput& input,
                       bool remove_after_compile) {
  g_compile_function_calls++;
  // Simulate creating a compiled model file, which the cache logic expects.
  std::ofstream(compile_dir + "/model.fb");
  return absl::OkStatus();
}

class CompilationCacheTest : public OpsTestBase {
 protected:
  void SetUp() override {
    OpsTestBase::SetUp();
    // Setup temp directory for cache
    ASSERT_TRUE(Env::Default()->LocalTempFilename(&cache_dir_));
    ASSERT_TRUE(Env::Default()->CreateDir(cache_dir_).ok());

    // Set options for the compilation cache to use our temp directory.
    auto* opts = GetTfBridgeOptions();
    original_cache_path_ = opts->cache_path;
    original_bin_path_ = opts->tf_mlir_bin_path;
    opts->cache_path = cache_dir_;
    opts->tf_mlir_bin_path = "/fake/bin";

    // Reset mock state
    g_compile_function_calls = 0;
  }

  void TearDown() override {
    // Restore options
    auto* opts = GetTfBridgeOptions();
    opts->cache_path = original_cache_path_;
    opts->tf_mlir_bin_path = original_bin_path_;

    OpsTestBase::TearDown();
    int64 undeleted_files, undeleted_dirs;
    ASSERT_TRUE(Env::Default()->DeleteRecursively(
        cache_dir_, &undeleted_files, &undeleted_dirs).ok());
  }

  string cache_dir_;
  string original_cache_path_;
  string original_bin_path_;
};

TEST_F(CompilationCacheTest, CompileAndCache) {
  // 1. Setup a dummy OpKernelContext and a function to compile.
  FunctionDef func = FunctionDefHelper::Create(
      "test_func_add", {"a:float"}, {"o:float"}, {},
      {{{"add"}, "Add", {"a", "a"}, {{"T", DT_FLOAT}}}},
      /*ret_def=*/{{"o", "add:z:0"}});
  TF_ASSERT_OK(AddFunction(func));

  // We don't need a real op, just the context.
  TF_ASSERT_OK(NodeDefBuilder("test_op", "NoOp").Finalize(node_def()));
  TF_ASSERT_OK(InitOp());

  // Provide an input tensor to define the shape for the signature.
  AddInput<float>(TensorShape({2, 2}), [](int i) -> float { return i; });

  // Prepare arguments for the cache's Compile method.
  NameAttrList func_attr;
  func_attr.set_name("test_func_add");
  std::map<int, Tensor> constant_args;
  std::set<int> fixed_shape_args;
  std::set<int> host_args;
  std::map<int, OptionalTensor> variable_args;

  // 2. Test Case 1: Cache Miss
  // This should call our mocked CompileFunction.
  CompilationCache cache;
  Executable* executable = nullptr;
  ASSERT_OK(cache.Compile(std::make_unique<CompilerInput>(), func_attr,
                            constant_args, fixed_shape_args, host_args,
                            variable_args, ctx(), &executable));

  ASSERT_NE(executable, nullptr);
  EXPECT_EQ(g_compile_function_calls, 1);

  // Check that persistent cache files were created. The table name is
  // an implementation detail, but we need to check it for this test.
  auto cache_table_path = absl::StrCat(cache_dir_, "/npu_xla_cache");
  EXPECT_TRUE(Env::Default()->FileExists(cache_table_path).ok());

  // 3. Test Case 2: In-Memory Cache Hit
  // A second call with the same signature should hit the in-memory cache.
  Executable* executable2 = nullptr;
  ASSERT_OK(cache.Compile(std::make_unique<CompilerInput>(), func_attr,
                            constant_args, fixed_shape_args, host_args,
                            variable_args, ctx(), &executable2));

  EXPECT_EQ(g_compile_function_calls, 1);  // No new compilation.
  EXPECT_EQ(executable, executable2);      // Should return the same object.

  // 4. Test Case 3: On-Disk Cache Hit
  // Simulate a new process by creating a new cache object. This forces it
  // to load from the files on disk written during the first call.
  CompilationCache cache2;
  Executable* executable3 = nullptr;
  g_compile_function_calls = 0;  // Reset for this check.

  ASSERT_OK(cache2.Compile(std::make_unique<CompilerInput>(), func_attr,
                             constant_args, fixed_shape_args, host_args,
                             variable_args, ctx(), &executable3));

  EXPECT_EQ(g_compile_function_calls, 0);  // No new compilation.
  ASSERT_NE(executable3, nullptr);
  // It's a new executable object, but it was loaded from cache.
  EXPECT_NE(executable, executable3);
}

}  // namespace npu_xla
}  // namespace tensorflow
