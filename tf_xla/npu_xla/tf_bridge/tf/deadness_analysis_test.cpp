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

#include "tf_bridge/tf/deadness_analysis.h"

#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/graph/testlib.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/public/version.h"

namespace tensorflow {
namespace npu_xla {
namespace {

string GetDeadnessPredicate(const DeadnessAnalysis& analysis, Node* node,
                            int output_idx = 0) {
  auto result = analysis.GetPredicateFor(node, output_idx);
  TF_EXPECT_OK(result.status());
  if (result.ok()) {
    return analysis.DebugString(result.value());
  }
  return "Error";
}

TEST(DeadnessAnalysisTest, Simple) {
  Graph g(OpRegistry::Global());
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A"));
    Node* b = ops::UnaryOp("Identity", a, builder.opts().WithName("B"));
    ops::UnaryOp("Identity", b, builder.opts().WithName("C"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }

  std::unique_ptr<DeadnessAnalysis> analysis;
  TF_ASSERT_OK(DeadnessAnalysis::Run(g, &analysis));

  // The predicate for C should be True since its inputs are always live.
  EXPECT_EQ(GetDeadnessPredicate(*analysis, test::FindNodeByName(g, "C")),
            "#true");
}

TEST(DeadnessAnalysisTest, Switch) {
  Graph g(OpRegistry::Global());
  Node *data, *pred;
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    data = ops::SourceOp("Const", builder.opts().WithName("Data"));
    pred = ops::SourceOp("Placeholder", builder.opts().WithName("Pred").Attr("dtype", DT_BOOL));
    ops::Switch(data, pred, builder.opts().WithName("Switch"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }

  std::unique_ptr<DeadnessAnalysis> analysis;
  TF_ASSERT_OK(DeadnessAnalysis::Run(g, &analysis));

  Node* switch_node = test::FindNodeByName(g, "Switch");
  ASSERT_NE(switch_node, nullptr);

  // The false output (index 0) is live if the predicate is NOT true.
  EXPECT_EQ(GetDeadnessPredicate(*analysis, switch_node, 0), "(~*Pred:0)");

  // The true output (index 1) is live if the predicate IS true.
  EXPECT_EQ(GetDeadnessPredicate(*analysis, switch_node, 1), "(*Pred:0)");
}

TEST(DeadnessAnalysisTest, AcyclicMerge) {
  Graph g(OpRegistry::Global());
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* a = ops::SourceOp("Const", builder.opts().WithName("A"));
    Node* b = ops::SourceOp("Const", builder.opts().WithName("B"));
    ops::Merge({a, b}, builder.opts().WithName("Merge"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }
  
  std::unique_ptr<DeadnessAnalysis> analysis;
  TF_ASSERT_OK(DeadnessAnalysis::Run(g, &analysis));

  Node* merge_node = test::FindNodeByName(g, "Merge");
  ASSERT_NE(merge_node, nullptr);

  // An acyclic merge is live if any of its inputs are live. Since both inputs
  // are constants, their predicate is #true, so the result is #true.
  EXPECT_EQ(GetDeadnessPredicate(*analysis, merge_node, 0), "#true");
}

TEST(DeadnessAnalysisTest, CyclicMerge) {
  // Build a graph representing a while loop.
  // i = 0
  // while i < 10:
  //   i = i + 1
  Scope root = Scope::NewRootScope();
  auto initial_i = ops::Const(root.WithOpName("initial_i"), 0, {});
  auto limit = ops::Const(root.WithOpName("limit"), 10, {});

  Graph g(OpRegistry::Global());
  TF_ASSERT_OK(root.ToGraph(&g));
  
  Node* initial_i_node = test::FindNodeByName(g, "initial_i");
  Node* limit_node = test::FindNodeByName(g, "limit");

  // Manually construct the loop body to test deadness analysis internals.
  // This requires creating Enter, Merge, Switch, NextIteration, etc.
  Node* enter_i;
  TF_ASSERT_OK(NodeBuilder("enter_i", "Enter")
                   .Input(initial_i_node)
                   .Attr("frame_name", "while_loop")
                   .Finalize(&g, &enter_i));

  Node* merge_i;
  TF_ASSERT_OK(NodeBuilder("merge_i", "Merge")
                   .Input({enter_i}) // Incomplete, backedge added later
                   .Attr("N", 2)
                   .Finalize(&g, &merge_i));

  Node* cond_less;
  TF_ASSERT_OK(NodeBuilder("cond_less", "Less")
                   .Input(merge_i)
                   .Input(limit_node)
                   .Finalize(&g, &cond_less));
  
  Node* loop_cond;
  TF_ASSERT_OK(NodeBuilder("loop_cond", "LoopCond").Input(cond_less).Finalize(&g, &loop_cond));

  Node* switch_i;
  TF_ASSERT_OK(NodeBuilder("switch_i", "Switch")
                   .Input(merge_i)
                   .Input(loop_cond)
                   .Finalize(&g, &switch_i));

  Node* one;
  TF_ASSERT_OK(NodeBuilder("one", "Const").Attr("dtype", DT_INT32).Attr("value", Tensor(1)).Finalize(&g, &one));

  Node* add_i;
  TF_ASSERT_OK(NodeBuilder("add_i", "Add")
                   .Input(switch_i, 1) // True output of switch
                   .Input(one)
                   .Finalize(&g, &add_i));
  
  Node* next_i;
  TF_ASSERT_OK(NodeBuilder("next_i", "NextIteration")
                   .Input(add_i)
                   .Finalize(&g, &next_i));
  
  g.AddEdge(next_i, 0, merge_i, 1); // Add backedge

  Node* exit_i;
  TF_ASSERT_OK(NodeBuilder("exit_i", "Exit")
                   .Input(switch_i, 0) // False output of switch
                   .Finalize(&g, &exit_i));

  FixupSourceAndSinkEdges(&g);

  std::unique_ptr<DeadnessAnalysis> analysis;
  TF_ASSERT_OK(DeadnessAnalysis::Run(g, &analysis));

  // The merge node's predicate should be an AndRecurrence.
  // Start predicate is #true (from the constant initial value).
  // Step predicate is *cond_less:0 (the loop condition).
  // The frame name is "while_loop".
  EXPECT_EQ(GetDeadnessPredicate(*analysis, merge_i),
            "({#true,&,(*cond_less:0)}<while_loop>)");
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
