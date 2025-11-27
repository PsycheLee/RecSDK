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

#include "tf_bridge/tf/xla_cluster_util.h"

#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/graph/testlib.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace {

TEST(XlaClusterUtilTest, GetXlaClusterForNode) {
  Graph g(OpRegistry::Global());
  Node* node;
  NodeDefBuilder builder("test_node", "NoOp");
  TF_ASSERT_OK(builder.Attr(kXlaClusterAttr, "cluster_1").Finalize(&g, &node));

  absl::optional<absl::string_view> cluster_name = GetXlaClusterForNode(*node);
  ASSERT_TRUE(cluster_name.has_value());
  EXPECT_EQ(*cluster_name, "cluster_1");
}

TEST(XlaClusterUtilTest, GetXlaClusterForNodeMissing) {
  Graph g(OpRegistry::Global());
  Node* node;
  NodeDefBuilder builder("test_node", "NoOp");
  TF_ASSERT_OK(builder.Finalize(&g, &node));

  absl::optional<absl::string_view> cluster_name = GetXlaClusterForNode(*node);
  EXPECT_FALSE(cluster_name.has_value());
}

TEST(XlaClusterUtilTest, IsSingleGpuGraph) {
  // Test with no GPUs.
  {
    Graph g(OpRegistry::Global());
    Node* a;
    TF_ASSERT_OK(NodeBuilder("A", "NoOp").Device("/device:CPU:0").Finalize(&g, &a));
    EXPECT_FALSE(IsSingleGpuGraph(g));
  }
  // Test with one GPU.
  {
    Graph g(OpRegistry::Global());
    Node *a, *b;
    TF_ASSERT_OK(NodeBuilder("A", "NoOp").Device("/device:GPU:0").Finalize(&g, &a));
    TF_ASSERT_OK(NodeBuilder("B", "NoOp").Device("/device:GPU:0").Finalize(&g, &b));
    EXPECT_TRUE(IsSingleGpuGraph(g));
  }
  // Test with multiple GPUs.
  {
    Graph g(OpRegistry::Global());
    Node *a, *b;
    TF_ASSERT_OK(NodeBuilder("A", "NoOp").Device("/device:GPU:0").Finalize(&g, &a));
    TF_ASSERT_OK(NodeBuilder("B", "NoOp").Device("/device:GPU:1").Finalize(&g, &b));
    EXPECT_FALSE(IsSingleGpuGraph(g));
  }
}

TEST(XlaClusterUtilTest, CreateCycleDetectionGraphNoLoops) {
  Graph g(OpRegistry::Global());
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A"));
    ops::UnaryOp("Identity", a, builder.opts().WithName("B"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }
  GraphCycles cycles;
  TF_ASSERT_OK(CreateCycleDetectionGraph(&g, &cycles).status());
  EXPECT_FALSE(cycles.HasCycle());
}

TEST(XlaClusterUtilTest, CreateCycleDetectionGraphWithWhileLoop) {
  // Build a graph representing a while loop.
  // This should not be detected as a cycle by CreateCycleDetectionGraph.
  Scope root = Scope::NewRootScope();
  auto initial_i = ops::Const(root.WithOpName("initial_i"), 0, {});
  Graph g(OpRegistry::Global());
  TF_ASSERT_OK(root.ToGraph(&g));
  
  Node* initial_i_node = test::FindNodeByName(g, "initial_i");

  Node *enter_i, *merge_i, *switch_i, *next_i, *exit_i, *loop_cond;
  TF_ASSERT_OK(NodeBuilder("enter_i", "Enter")
                   .Input(initial_i_node)
                   .Attr("frame_name", "loop")
                   .Finalize(&g, &enter_i));
  TF_ASSERT_OK(NodeBuilder("merge_i", "Merge")
                   .Input({enter_i, enter_i}) // Dummy input for backedge
                   .Attr("N", 2)
                   .Finalize(&g, &merge_i));
  TF_ASSERT_OK(NodeBuilder("loop_cond", "LoopCond").Input(ops::Source("Const")).Finalize(&g, &loop_cond));
  TF_ASSERT_OK(NodeBuilder("switch_i", "Switch")
                   .Input(merge_i)
                   .Input(loop_cond)
                   .Finalize(&g, &switch_i));
  TF_ASSERT_OK(NodeBuilder("next_i", "NextIteration")
                   .Input(switch_i, 1)
                   .Finalize(&g, &next_i));
  TF_ASSERT_OK(NodeBuilder("exit_i", "Exit")
                   .Input(switch_i, 0)
                   .Finalize(&g, &exit_i));

  // Connect the back-edge for the loop.
  g.AddEdge(next_i, 0, merge_i, 1);

  GraphCycles cycles;
  TF_ASSERT_OK(CreateCycleDetectionGraph(&g, &cycles).status());
  // The function should treat the while loop correctly and not find a cycle
  // in the "lifted" graph.
  EXPECT_FALSE(cycles.HasCycle());
}

TEST(XlaClusterUtilTest, GetXlaAutoClusteringSummary) {
  Graph g(OpRegistry::Global());
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A").Attr(kXlaClusterAttr, "c1"));
    Node* b = ops::UnaryOp("Identity", a, builder.opts().WithName("B").Attr(kXlaClusterAttr, "c1"));
    Node* c = ops::SourceOp("Const", builder.opts().WithName("C").Attr(kXlaClusterAttr, "c2"));
    ops::UnaryOp("Identity", b, builder.opts().WithName("D"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }
  
  XlaAutoClusteringSummary summary = GetXlaAutoClusteringSummary(g);

  EXPECT_EQ(summary.clustered_node_count(), 3);
  EXPECT_EQ(summary.unclustered_node_count(), 3); // D, _SOURCE, _SINK

  ASSERT_EQ(summary.clusters_size(), 2);

  // Clusters are sorted by name.
  const auto& c1 = summary.clusters(0);
  EXPECT_EQ(c1.name(), "c1");
  EXPECT_EQ(c1.size(), 2);
  ASSERT_EQ(c1.op_histogram_size(), 2);
  EXPECT_EQ(c1.op_histogram(0).op(), "Const");
  EXPECT_EQ(c1.op_histogram(0).count(), 1);
  EXPECT_EQ(c1.op_histogram(1).op(), "Identity");
  EXPECT_EQ(c1.op_histogram(1).count(), 1);
  
  const auto& c2 = summary.clusters(1);
  EXPECT_EQ(c2.name(), "c2");
  EXPECT_EQ(c2.size(), 1);
  ASSERT_EQ(c2.op_histogram_size(), 1);
  EXPECT_EQ(c2.op_histogram(0).op(), "Const");
  EXPECT_EQ(c2.op_histogram(0).count(), 1);
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
