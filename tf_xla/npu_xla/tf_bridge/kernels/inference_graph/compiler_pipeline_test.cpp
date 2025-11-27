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

#include "tf_bridge/kernels/inference_graph/compiler_pipeline.h"

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#include "tensorflow/core/platform/env.h"
#include "absl/strings/match.h"

namespace {
std::vector<std::string> g_executed_commands;
}  // namespace

namespace tensorflow {
namespace npu_xla {
namespace compiler {

// Link-time seam to mock system calls
absl::Status RunSystemCommand(const std::string& command) {
  g_executed_commands.push_back(command);
  // Simulate file creation for commands that are expected to produce them
  if (command.find("mv model.fb") != std::string::npos) {
    std::string model_path = command.substr(strlen("mv model.fb "));
    // remove trailing slash if exists
    if (absl::EndsWith(model_path, "/")) {
      model_path.pop_back();
    }
    std::ofstream(std::string(model_path) + "/model.fb");
  } else if (command.find("mv ") == 0) {
      // For the `mv a b c` command, simulate creation of destination files.
      // This is a simplification.
      std::string dest_path = command.substr(command.rfind(' ') + 1);
      if (std::filesystem::is_directory(dest_path)) {
          std::ofstream(dest_path + "/model.o");
          std::ofstream(dest_path + "/libmodel.so");
      }
  }
  return absl::OkStatus();
}

class CompilerPipelineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a temporary directory for testing
    ASSERT_TRUE(Env::Default()->LocalTempFilename(&test_dir_));
    test_dir_ = test_dir_ + "_dir";
    ASSERT_TRUE(Env::Default()->CreateDir(test_dir_).ok());
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(test_dir_, ec);
    ASSERT_FALSE(ec);
    g_executed_commands.clear();
  }

  std::string test_dir_;
};

TEST_F(CompilerPipelineTest, CleanModelDirs) {
  // Create dummy files and directories
  std::string kernels_path = test_dir_ + "/kernels";
  std::filesystem::create_directory(kernels_path);
  std::ofstream(kernels_path + "/dummy.txt");
  std::ofstream(test_dir_ + "/model_before_gendag.mlir");
  std::ofstream(test_dir_ + "/model_hivm.mlir");
  std::ofstream(test_dir_ + "/model.fb");
  std::ofstream(test_dir_ + "/some_other_file.txt");

  ASSERT_TRUE(std::filesystem::exists(kernels_path + "/dummy.txt"));
  ASSERT_TRUE(std::filesystem::exists(test_dir_ + "/model_before_gendag.mlir"));

  // Call the function
  auto status = CleanModelDirs(test_dir_);
  ASSERT_TRUE(status.ok());

  // Check that the correct files/dirs are removed/recreated
  EXPECT_FALSE(std::filesystem::exists(kernels_path + "/dummy.txt"));
  EXPECT_TRUE(std::filesystem::is_directory(kernels_path));  // kernels dir is recreated
  EXPECT_TRUE(std::filesystem::is_empty(kernels_path));
  EXPECT_FALSE(std::filesystem::exists(test_dir_ + "/model_before_gendag.mlir"));
  EXPECT_FALSE(std::filesystem::exists(test_dir_ + "/model_hivm.mlir"));
  EXPECT_FALSE(std::filesystem::exists(test_dir_ + "/model.fb"));
  // check that other files are not touched
  EXPECT_TRUE(std::filesystem::exists(test_dir_ + "/some_other_file.txt"));
}

TEST_F(CompilerPipelineTest, CleanModelDirsNonExistent) {
    auto status = CleanModelDirs(test_dir_ + "/non_existent_dir");
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}


TEST_F(CompilerPipelineTest, RunPipelineNoEnvVar) {
  const char* old_env = getenv("INFERENCE_GRAPH_PATH");
  if (old_env) {
      unsetenv("INFERENCE_GRAPH_PATH");
  }

  auto status = RunPipeline(test_dir_);
  ASSERT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), ::testing::HasSubstr("INFERENCE_GRAPH_PATH is not set"));

  if (old_env) {
    setenv("INFERENCE_GRAPH_PATH", old_env, 1);
  }
}

TEST_F(CompilerPipelineTest, RunPipeline) {
  const char* old_env = getenv("INFERENCE_GRAPH_PATH");
  std::string fake_bin_path = "/fake/bin/path";
  setenv("INFERENCE_GRAPH_PATH", fake_bin_path.c_str(), 1);

  // Prep for ExportModel call inside RunPipeline
  std::filesystem::create_directory(test_dir_ + "/kernels");
  std::ofstream(test_dir_ + "/model.o");
  std::ofstream(test_dir_ + "/libmodel.so");
  // Prep for CompiledInCodegenMode
  std::ofstream(test_dir_ + "/model.stablehlo");

  auto status = RunPipeline(test_dir_);
  ASSERT_TRUE(status.ok());

  ASSERT_EQ(g_executed_commands.size(), 5);

  const std::string& cmd1 = g_executed_commands[0];
  EXPECT_THAT(cmd1, ::testing::StartsWith(fake_bin_path + "/mlir-opt --stablehlo-to-hfusion-pipeline"));
  EXPECT_THAT(cmd1, ::testing::HasSubstr(test_dir_ + "/model.stablehlo"));
  EXPECT_THAT(cmd1, ::testing::HasSubstr(test_dir_ + "/model_before_gendag.mlir"));

  const std::string& cmd2 = g_executed_commands[1];
  EXPECT_THAT(cmd2, ::testing::StartsWith(fake_bin_path + "/mlir-opt --generate-runtime-dag=graphName=model"));
  EXPECT_THAT(cmd2, ::testing::HasSubstr(test_dir_ + "/model_before_gendag.mlir"));
  EXPECT_THAT(cmd2, ::testing::HasSubstr(test_dir_ + "/model_hivm.mlir"));

  const std::string& cmd3 = g_executed_commands[2];
  EXPECT_THAT(cmd3, ::testing::StartsWith(fake_bin_path + "/mlir-compiler"));
  EXPECT_THAT(cmd3, ::testing::HasSubstr(test_dir_ + "/model_hivm.mlir"));
  EXPECT_THAT(cmd3, ::testing::HasSubstr(test_dir_ + "/model"));

  const std::string& cmd4 = g_executed_commands[3];
  EXPECT_EQ(cmd4, "mv " + test_dir_ + "/model.o " + test_dir_ + "/libmodel.so " + test_dir_ + "/kernels");

  const std::string& cmd5 = g_executed_commands[4];
  EXPECT_EQ(cmd5, "mv model.fb " + test_dir_ + "/");

  if (old_env) {
    setenv("INFERENCE_GRAPH_PATH", old_env, 1);
  } else {
      unsetenv("INFERENCE_GRAPH_PATH");
  }
}

}  // namespace compiler
}  // namespace npu_xla
}  // namespace tensorflow
