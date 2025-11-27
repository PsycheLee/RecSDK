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

#include "tf_bridge/passes/encapsulate_subgraphs_pass.h"

#include "tensorflow/core/common_runtime/optimization_registry.h"
#include "tensorflow/core/framework/graph_testutil.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tf_bridge/tf/xla_cluster_util.h"

namespace tensorflow {
namespace npu_xla {
namespace {

// Finds a node in 'graph' by name.
Node* FindNode(const Graph& graph, const string& name) {
  for (Node* node : graph.nodes()) {
    if (node->name() == name) {
      return node;
    }
  }
  return nullptr;
}

class EncapsulateSubgraphsPassTest : public ::testing::Test {
 protected:
  void RunPass(std::unique_ptr<Graph>* graph, FunctionLibraryDefinition* flib_def) {
    SessionOptions session_options;
    GraphOptimizationPassOptions options;
    options.graph = graph;
    options.flib_def = flib_def;
    options.session_options = &session_options;

    EncapsulateSubgraphsPass pass;
    TF_ASSERT_OK(pass.Run(options));
  }
};

TEST_F(EncapsulateSubgraphsPassTest, Simple) {
  // Build a simple graph:
  // A = Const()
  // B = Identity(A)  (marked for compilation)
  // C = Identity(B)  (marked for compilation)
  // D = Identity(C)
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A").WithAttr("dtype", DT_FLOAT));
    Node* b = ops::UnaryOp("Identity", a, builder.opts().WithName("B").WithAttr(kXlaClusterAttr, "cluster_0"));
    Node* c = ops::UnaryOp("Identity", b, builder.opts().WithName("C").WithAttr(kXlaClusterAttr, "cluster_0"));
    ops::UnaryOp("Identity", c, builder.opts().WithName("D"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});

  // Run the pass.
  RunPass(&graph, &flib_def);

  // The graph should now be A -> cluster_0 -> D.
  Node* a = FindNode(*graph, "A");
  ASSERT_NE(a, nullptr);
  Node* call_node = FindNode(*graph, "cluster_0");
  ASSERT_NE(call_node, nullptr);
  Node* d = FindNode(*graph, "D");
  ASSERT_NE(d, nullptr);

  // Check edges
  EXPECT_TRUE(test::IsConnected(a, 0, call_node, 0));
  EXPECT_TRUE(test::IsConnected(call_node, 0, d, 0));
  
  // Check that the original nodes are gone.
  EXPECT_EQ(FindNode(*graph, "B"), nullptr);
  EXPECT_EQ(FindNode(*graph, "C"), nullptr);

  // Check the function definition.
  const FunctionDef* fdef = flib_def.Find("cluster_0");
  ASSERT_NE(fdef, nullptr);
  
  // Function should have 1 arg and 1 retval.
  EXPECT_EQ(fdef->signature().input_arg_size(), 1);
  EXPECT_EQ(fdef->signature().output_arg_size(), 1);
  
  // The function body should contain B and C.
  bool found_b = false;
  bool found_c = false;
  for (const NodeDef& node_def : fdef->node_def()) {
    if (node_def.name() == "B") found_b = true;
    if (node_def.name() == "C") found_c = true;
  }
  EXPECT_TRUE(found_b);
  EXPECT_TRUE(found_c);
}

TEST_F(EncapsulateSubgraphsPassTest, MultipleInputsAndOutputs) {
  // Build a graph with a cluster that has multiple inputs and outputs.
  // A, C -> B -> D, E
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A").WithAttr("dtype", DT_FLOAT));
    Node* c = ops::SourceOp("Const", builder.opts().WithName("C").WithAttr("dtype", DT_FLOAT));
    Node* b = ops::BinaryOp("Add", a, c, builder.opts().WithName("B").WithAttr(kXlaClusterAttr, "cluster_1"));
    ops::UnaryOp("Identity", b, builder.opts().WithName("D"));
    ops::UnaryOp("Identity", b, builder.opts().WithName("E"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  RunPass(&graph, &flib_def);

  Node* call_node = FindNode(*graph, "cluster_1");
  ASSERT_NE(call_node, nullptr);
  EXPECT_EQ(call_node->num_inputs(), 2);
  EXPECT_EQ(call_node->num_outputs(), 1); // Add has one output

  // B's output is used by D and E. Since it's the same output tensor,
  // there's only one result from the function.
  Node* d_node = FindNode(*graph, "D");
  Node* e_node = FindNode(*graph, "E");
  ASSERT_NE(d_node, nullptr);
  ASSERT_NE(e_node, nullptr);
  EXPECT_TRUE(test::IsConnected(call_node, 0, d_node, 0));
  EXPECT_TRUE(test::IsConnected(call_node, 0, e_node, 0));

  const FunctionDef* fdef = flib_def.Find("cluster_1");
  ASSERT_NE(fdef, nullptr);
  EXPECT_EQ(fdef->signature().input_arg_size(), 2);
  EXPECT_EQ(fdef->signature().output_arg_size(), 1);
}

TEST_F(EncapsulateSubgraphsPassTest, ControlDependencies) {
  // A --^ B -> C --^ D
  // B and C are in the cluster.
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("NoOp", builder.opts().WithName("A"));
    Node* b = ops::UnaryOp("Identity", ops::Source("Const", builder.opts().WithAttr("dtype", DT_FLOAT)), builder.opts().WithName("B").WithAttr(kXlaClusterAttr, "cluster_2"));
    Node* c = ops::UnaryOp("Identity", b, builder.opts().WithName("C").WithAttr(kXlaClusterAttr, "cluster_2"));
    Node* d = ops::UnaryOp("Identity", ops::Source("Const", builder.opts().WithAttr("dtype", DT_FLOAT)), builder.opts().WithName("D"));
    builder.AddControlInput(b, "A");
    builder.AddControlInput(d, "C");
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  RunPass(&graph, &flib_def);
  
  Node* call_node = FindNode(*graph, "cluster_2");
  ASSERT_NE(call_node, nullptr);
  
  Node* a = FindNode(*graph, "A");
  Node* d = FindNode(*graph, "D");
  ASSERT_NE(a, nullptr);
  ASSERT_NE(d, nullptr);

  bool found_control_in = false;
  for (const Edge* edge : call_node->in_edges()) {
    if (edge->IsControlEdge() && edge->src() == a) {
      found_control_in = true;
      break;
    }
  }
  EXPECT_TRUE(found_control_in);
  
  bool found_control_out = false;
  for (const Edge* edge : d->in_edges()) {
    if (edge->IsControlEdge() && edge->src() == call_node) {
      found_control_out = true;
      break;
    }
  }
  EXPECT_TRUE(found_control_out);
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
