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

#include "tf_bridge/passes/npu_xla_optimization_pass.h"

#include "tensorflow/core/common_runtime/optimization_registry.h"
#include "tensorflow/core/framework/graph_testutil.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/common.h"

namespace tensorflow {
namespace npu_xla {
namespace {

// Helper to find a node by type. Returns nullptr if not found.
Node* FindNodeByType(const Graph& graph, const string& type) {
  for (Node* node : graph.nodes()) {
    if (node->type_string() == type) {
      return node;
    }
  }
  return nullptr;
}

class NpuXlaOptimizationPassTest : public ::testing::Test {
 protected:
  void RunPass(std::unique_ptr<Graph>* graph, FunctionLibraryDefinition* flib_def) {
    // Assign all nodes to an NPU device for clustering.
    for (Node* node : (*graph)->nodes()) {
      if (node->requested_device().empty()) {
        node->set_assigned_device_name("/job:localhost/replica:0/task:0/device:NPU:0");
      }
    }
    
    SessionOptions session_options;
    GraphOptimizationPassOptions options;
    options.graph = graph;
    options.flib_def = flib_def;
    options.session_options = &session_options;

    // Enable auto-clustering.
    auto* rewrite_options = options.session_options->config.mutable_graph_options()
                                ->mutable_rewrite_options();
    rewrite_options->set_meta_optimizer_iterations(RewriterConfig::ONE);
    rewrite_options->set_auto_mixed_precision(RewriterConfig::OFF);
    GetTfBridgeOptions()->enable_npu_xla = true;

    NpuXlaOptimizationPass pass;
    TF_ASSERT_OK(pass.Run(options));
  }

  void TearDown() override {
    GetTfBridgeOptions()->enable_npu_xla = false;
  }
};

TEST_F(NpuXlaOptimizationPassTest, EndToEndPipeline) {
  // Build a simple graph with a few compilable ops.
  // Const -> Identity -> Add
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A").Attr("dtype", DT_FLOAT));
    Node* b = ops::UnaryOp("Identity", a, builder.opts().WithName("B"));
    Node* c = ops::SourceOp("Const", builder.opts().WithName("C").Attr("dtype", DT_FLOAT));
    ops::BinaryOp("Add", b, c, builder.opts().WithName("D"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  
  // Run the full optimization pipeline.
  RunPass(&graph, &flib_def);

  // The end result should be a graph with an NpuXlaLaunch op.
  Node* launch_op = FindNodeByType(*graph, "NpuXlaLaunch");
  ASSERT_NE(launch_op, nullptr) << "The NpuXlaOptimizationPass should have created an NpuXlaLaunch op.";
  
  // The original nodes should have been encapsulated and removed from the main graph.
  EXPECT_EQ(test::FindNodeByName(*graph, "A"), nullptr);
  EXPECT_EQ(test::FindNodeByName(*graph, "B"), nullptr);
  EXPECT_EQ(test::FindNodeByName(*graph, "C"), nullptr);
  EXPECT_EQ(test::FindNodeByName(*graph, "D"), nullptr);
  
  // Check that the launch op has the expected number of inputs (none in this case,
  // as all inputs are constants and will be compiled into the function).
  EXPECT_EQ(launch_op->num_inputs(), 0);
  
  // And it should produce one output.
  EXPECT_EQ(launch_op->num_outputs(), 1);
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
