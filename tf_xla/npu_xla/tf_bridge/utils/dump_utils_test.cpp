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

#include "tf_bridge/utils/dump_graph.h"
#include "tf_bridge/utils/dump_options.h"

#include <stdlib.h>

#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/graph_to_functiondef.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace {

class DumpUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a temporary directory for dumping graphs.
    ASSERT_TRUE(Env::Default()->LocalTempFilename(&temp_dir_));
    ASSERT_TRUE(Env::Default()->CreateDir(temp_dir_).ok());
    
    // Set the environment variable to our temp directory.
    // Note: This is racy if tests are run in parallel, but for a single-threaded
    // test binary, it's okay. We can't reset the singleton used by
    // GetDumpOptions, so we must set the env var before its first use.
    setenv("NPU_XLA_GRAPH_DUMP_PATH", temp_dir_.c_str(), 1);
  }

  void TearDown() override {
    int64 undeleted_files, undeleted_dirs;
    ASSERT_TRUE(Env::Default()->DeleteRecursively(temp_dir_, &undeleted_files, &undeleted_dirs).ok());
    unsetenv("NPU_XLA_GRAPH_DUMP_PATH");
  }

  string temp_dir_;
};

TEST_F(DumpUtilsTest, GetDumpOptionsUsesEnvVar) {
  const DumpOptions* options = GetDumpOptions();
  ASSERT_NE(options, nullptr);
  EXPECT_EQ(options->graphDumpPath, temp_dir_);
}

TEST_F(DumpUtilsTest, DumpGraphToFile) {
  Graph g(OpRegistry::Global());
  GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
  ops::SourceOp("Const", builder.opts().WithName("A").Attr("dtype", DT_FLOAT));
  TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  
  string file_path = dump_graph::DumpGraphToFile("test_graph", g, nullptr);
  
  string expected_path = temp_dir_ + "/test_graph.pbtxt";
  EXPECT_EQ(file_path, expected_path);
  EXPECT_TRUE(Env::Default()->FileExists(expected_path).ok());
}

TEST_F(DumpUtilsTest, DumpGraphDefToFile) {
  GraphDef gdef;
  gdef.add_node()->set_name("A");
  
  string file_path = dump_graph::DumpGraphDefToFile("test_graph_def", gdef);

  string expected_path = temp_dir_ + "/test_graph_def.pbtxt";
  EXPECT_EQ(file_path, expected_path);
  EXPECT_TRUE(Env::Default()->FileExists(expected_path).ok());
}

TEST_F(DumpUtilsTest, DumpFunctionDefToFile) {
  FunctionDef fdef = FunctionDefHelper::Create(
      "test_func", {"arg: float"}, {"ret: float"}, {},
      {{{"add"}, "Add", {"arg", "arg"}, {{"T", DT_FLOAT}}}},
      {{"ret", "add:z:0"}});
      
  string file_path = dump_graph::DumpFunctionDefToFile("test_func_def", fdef);

  string expected_path = temp_dir_ + "/test_func_def.pbtxt";
  EXPECT_EQ(file_path, expected_path);
  EXPECT_TRUE(Env::Default()->FileExists(expected_path).ok());
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
