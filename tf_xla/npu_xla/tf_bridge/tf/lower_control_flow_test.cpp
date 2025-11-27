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

#include "tf_bridge/tf/lower_if_op.h"
#include "tf_bridge/tf/lower_while_op.h"

#include "tensorflow/core/framework/function_testlib.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/graph/testlib.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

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

TEST(LowerControlFlowTest, LowerIfOp) {
  Graph g(OpRegistry::Global());
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});

  // Create then_branch: x + 1
  FunctionDef then_fn = test::function::XPlusY();
  then_fn.mutable_signature()->set_name("ThenBranch");
  (*then_fn.mutable_node_def(1)->mutable_attr())["T"].set_type(DT_FLOAT);
  (*then_fn.mutable_node_def(2)->mutable_attr())["T"].set_type(DT_FLOAT);

  // Create else_branch: x - 1
  FunctionDef else_fn = test::function::XMinusY();
  else_fn.mutable_signature()->set_name("ElseBranch");
  (*else_fn.mutable_node_def(1)->mutable_attr())["T"].set_type(DT_FLOAT);
  (*else_fn.mutable_node_def(2)->mutable_attr())["T"].set_type(DT_FLOAT);
  
  TF_ASSERT_OK(flib_def.AddFunctionDef(then_fn));
  TF_ASSERT_OK(flib_def.AddFunctionDef(else_fn));

  Node *if_node, *cond_node, *input_node;
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately, &flib_def);
    cond_node = ops::SourceOp("Placeholder", builder.opts().WithName("cond").Attr("dtype", DT_BOOL));
    input_node = ops::SourceOp("Placeholder", builder.opts().WithName("input").Attr("dtype", DT_FLOAT));
    Node* one = ops::SourceOp("Const", builder.opts().WithName("one").Attr("dtype", DT_FLOAT).Attr("value", Tensor(1.0f)));

    NameAttrList then_branch_attr, else_branch_attr;
    then_branch_attr.set_name("ThenBranch");
    else_branch_attr.set_name("ElseBranch");

    if_node = ops::IfOp({cond_node, input_node, one}, {DT_FLOAT}, builder.opts()
        .WithName("if_node")
        .Attr("then_branch", then_branch_attr)
        .Attr("else_branch", else_branch_attr));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }
  
  TF_ASSERT_OK(RewriteIfNode(if_node, &g, flib_def));
  
  // Verify the transformation.
  EXPECT_EQ(FindNodeByType(g, "If"), nullptr); // Original If node is gone.
  EXPECT_NE(FindNodeByType(g, "Switch"), nullptr);
  EXPECT_NE(FindNodeByType(g, "Merge"), nullptr);

  // The function bodies are inlined, so we should find the Add and Sub ops.
  EXPECT_NE(FindNodeByType(g, "Add"), nullptr);
  EXPECT_NE(FindNodeByType(g, "Sub"), nullptr);
}

TEST(LowerControlFlowTest, LowerWhileOp) {
  Graph g(OpRegistry::Global());
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  
  // Create cond_fn: i < 10
  FunctionDef cond_fn = FunctionDefHelper::Create(
      "CondFn", {"i: int32"}, {"o: bool"}, {},
      {{{"Ten"}, "Const", {}, {{"dtype", DT_INT32}, {"value", Tensor(10)}}},
       {{"less"}, "Less", {"i", "Ten:output:0"}, {{"T", DT_INT32}}}},
      {{"o", "less:z:0"}});

  // Create body_fn: i + 1
  FunctionDef body_fn = FunctionDefHelper::Create(
      "BodyFn", {"i: int32"}, {"o: int32"}, {},
      {{{"One"}, "Const", {}, {{"dtype", DT_INT32}, {"value", Tensor(1)}}},
       {{"add"}, "Add", {"i", "One:output:0"}, {{"T", DT_INT32}}}},
      {{"o", "add:z:0"}});

  TF_ASSERT_OK(flib_def.AddFunctionDef(cond_fn));
  TF_ASSERT_OK(flib_def.AddFunctionDef(body_fn));
  
  Node* while_node;
  {
      GraphDefBuilder builder(GraphDefBuilder::kFailImmediately, &flib_def);
      Node* input = ops::SourceOp("Placeholder", builder.opts().WithName("input").Attr("dtype", DT_INT32));
      
      NameAttrList cond_attr, body_attr;
      cond_attr.set_name("CondFn");
      body_attr.set_name("BodyFn");

      while_node = ops::WhileOp({input}, {DT_INT32}, builder.opts()
          .WithName("while_node")
          .Attr("cond", cond_attr)
          .Attr("body", body_attr));
      TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }

  TF_ASSERT_OK(RewriteWhileNode(while_node, &g, flib_def));

  // Verify transformation.
  EXPECT_EQ(FindNodeByType(g, "While"), nullptr);
  EXPECT_NE(FindNodeByType(g, "Enter"), nullptr);
  EXPECT_NE(FindNodeByType(g, "Merge"), nullptr);
  EXPECT_NE(FindNodeByType(g, "LoopCond"), nullptr);
  EXPECT_NE(FindNodeByType(g, "Switch"), nullptr);
  EXPECT_NE(FindNodeByType(g, "NextIteration"), nullptr);
  EXPECT_NE(FindNodeByType(g, "Exit"), nullptr);
  
  // The function bodies are inlined.
  EXPECT_NE(FindNodeByType(g, "Add"), nullptr); // From body
  EXPECT_NE(FindNodeByType(g, "Less"), nullptr); // From cond
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
