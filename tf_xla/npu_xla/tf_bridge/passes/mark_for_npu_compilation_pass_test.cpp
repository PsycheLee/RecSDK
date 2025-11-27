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

#include "tf_bridge/passes/mark_for_npu_compilation_pass.h"

#include "tensorflow/core/common_runtime/optimization_registry.h"
#include "tensorflow/core/framework/graph_testutil.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/tf/xla_cluster_util.h"
#include "tf_bridge/common.h"

namespace tensorflow {
namespace npu_xla {
namespace {

// A helper to get the value of the _xla_cluster attribute for a node.
string GetClusterAttr(const Node& node) {
  string attr;
  if (GetNodeAttr(node.attrs(), kXlaClusterAttr, &attr).ok()) {
    return attr;
  }
  return "";
}

class MarkForNpuCompilationPassTest : public ::testing::Test {
 protected:
  void RunPass(std::unique_ptr<Graph>* graph, FunctionLibraryDefinition* flib_def) {
    // The pass requires a device to be set.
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
    
    // Set JIT level to ON_1 to enable auto-clustering.
    auto* rewrite_options = options.session_options->config.mutable_graph_options()
                                ->mutable_rewrite_options();
    rewrite_options->set_meta_optimizer_iterations(RewriterConfig::ONE);
    rewrite_options->set_auto_mixed_precision(RewriterConfig::OFF);
    GetTfBridgeOptions()->enable_npu_xla = true;


    MarkForNpuCompilationPass pass;
    TF_ASSERT_OK(pass.Run(options));
  }
  
  void TearDown() override {
    GetTfBridgeOptions()->enable_npu_xla = false;
  }
};

TEST_F(MarkForNpuCompilationPassTest, BasicClustering) {
  // Build a simple graph: A -> B -> C, where A, B, C are all compilable.
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A").Attr("dtype", DT_FLOAT));
    Node* b = ops::UnaryOp("Identity", a, builder.opts().WithName("B"));
    ops::UnaryOp("Identity", b, builder.opts().WithName("C"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  RunPass(&graph, &flib_def);

  Node* a = test::FindNodeByName(*graph, "A");
  Node* b = test::FindNodeByName(*graph, "B");
  Node* c = test::FindNodeByName(*graph, "C");
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);
  
  string a_cluster = GetClusterAttr(*a);
  string b_cluster = GetClusterAttr(*b);
  string c_cluster = GetClusterAttr(*c);

  // All three nodes should be in the same cluster.
  EXPECT_FALSE(a_cluster.empty());
  EXPECT_EQ(a_cluster, b_cluster);
  EXPECT_EQ(b_cluster, c_cluster);
}

TEST_F(MarkForNpuCompilationPassTest, IncompatibleOpStopsClustering) {
  // Build a graph: A -> B -> C -> D
  // B is marked as non-compilable via _XlaCompile=false
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A").Attr("dtype", DT_FLOAT));
    Node* b = ops::UnaryOp("Identity", a, builder.opts().WithName("B").Attr("_XlaCompile", false));
    Node* c = ops::UnaryOp("Identity", b, builder.opts().WithName("C"));
    ops::UnaryOp("Identity", c, builder.opts().WithName("D"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  RunPass(&graph, &flib_def);

  Node* a = test::FindNodeByName(*graph, "A");
  Node* b = test::FindNodeByName(*graph, "B");
  Node* c = test::FindNodeByName(*graph, "C");
  Node* d = test::FindNodeByName(*graph, "D");

  // B should not be in any cluster.
  EXPECT_TRUE(GetClusterAttr(*b).empty());
  
  // A should be in a cluster by itself (or none if too small).
  string a_cluster = GetClusterAttr(*a);

  // C and D should be in a cluster together, separate from A.
  string c_cluster = GetClusterAttr(*c);
  string d_cluster = GetClusterAttr(*d);
  EXPECT_FALSE(c_cluster.empty());
  EXPECT_EQ(c_cluster, d_cluster);
  
  // A's cluster and C/D's cluster must be different.
  if (!a_cluster.empty() && !c_cluster.empty()) {
    EXPECT_NE(a_cluster, c_cluster);
  }
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
