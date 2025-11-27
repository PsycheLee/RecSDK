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

#include "tf_bridge/passes/build_npu_xla_op_pass.h"

#include "tensorflow/core/common_runtime/optimization_registry.h"
#include "tensorflow/core/framework/graph_testutil.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/passes/encapsulate_subgraphs_pass.h" // For attribute constants

namespace tensorflow {
namespace npu_xla {
namespace {

class BuildNpuXlaOpPassTest : public ::testing::Test {
 protected:
  void RunPass(std::unique_ptr<Graph>* graph, FunctionLibraryDefinition* flib_def) {
    SessionOptions session_options;
    GraphOptimizationPassOptions options;
    options.graph = graph;
    options.flib_def = flib_def;
    options.session_options = &session_options;

    BuildNpuXlaOpPass pass;
    TF_ASSERT_OK(pass.Run(options));
  }
};

TEST_F(BuildNpuXlaOpPassTest, ReplacesCompiledKernel) {
  // Build a graph that simulates the output of the encapsulate pass.
  // It has a "cluster" node that is marked as a compiled kernel.
  // Graph: Const -> Cluster -> Identity
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  const char* cluster_name = "cluster_0";
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* constant_input = ops::SourceOp("Const", builder.opts().WithName("Const").Attr("dtype", DT_FLOAT));
    Node* dynamic_input = ops::SourceOp("Placeholder", builder.opts().WithName("Placeholder").Attr("dtype", DT_FLOAT));
    
    // Simulate a function call node for the cluster. We use NoOp as a stand-in.
    Node* cluster_node =
        ops::BinaryOp("NoOp", constant_input, dynamic_input,
                      builder.opts()
                          .WithName(cluster_name)
                          .WithAttr(kXlaCompiledKernelAttr, true)
                          .WithAttr(kXlaNumConstantArgsAttr, 1)
                          .WithAttr(kMlirNumFixedShapeArgsAttr, 0)
                          .WithAttr(kMlirNumHostArgsAttr, 0)
                          .WithAttr(kXlaNumResourceArgsAttr, 0)
                          .WithAttr(kMlirNumHostRetsAttr, 0));
    
    ops::UnaryOp("Identity", cluster_node, builder.opts().WithName("Output"));

    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
    
    // Add a function def for the cluster node to the library.
    FunctionDefLibrary f_lib;
    *f_lib.add_function() = FunctionDefHelper::Create(
        cluster_name, {"const_arg: float", "dynamic_arg: float"}, {"out: float"}, {},
        {{{"add"}, "Add", {"const_arg", "dynamic_arg"}, {{"T", DT_FLOAT}}}},
        /*ret_def=*/{{"out", "add:z:0"}});
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  
  // Run the pass.
  RunPass(&graph, &flib_def);

  // Check the resulting graph.
  // The original cluster node should be gone.
  EXPECT_EQ(test::FindNodeByName(*graph, cluster_name), nullptr);

  // A new NpuXlaLaunch op should exist.
  Node* launch_node = test::FindNodeByName(*graph, std::string(cluster_name) + "_npu_xla_launch");
  ASSERT_NE(launch_node, nullptr);
  EXPECT_EQ(launch_node->type_string(), "NpuXlaLaunch");

  // Check its connections.
  Node* constant_input = test::FindNodeByName(*graph, "Const");
  Node* dynamic_input = test::FindNodeByName(*graph, "Placeholder");
  Node* output_node = test::FindNodeByName(*graph, "Output");
  
  ASSERT_NE(constant_input, nullptr);
  ASSERT_NE(dynamic_input, nullptr);
  ASSERT_NE(output_node, nullptr);
  
  EXPECT_TRUE(test::IsConnected(constant_input, 0, launch_node, 0));
  EXPECT_TRUE(test::IsConnected(dynamic_input, 0, launch_node, 1));
  EXPECT_TRUE(test::IsConnected(launch_node, 0, output_node, 0));
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
