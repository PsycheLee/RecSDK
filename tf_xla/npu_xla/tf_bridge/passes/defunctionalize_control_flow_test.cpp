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

#include "tf_bridge/passes/defunctionalize_control_flow.h"

#include "tensorflow/core/framework/graph_testutil.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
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

// Builds a simple function: func(arg0) -> arg0 + 1.0
FunctionDef SimpleAddOne() {
  return FunctionDefHelper::Create(
      "SimpleAddOne", {"arg: float"}, {"ret: float"}, {},
      {{{"add"}, "Add", {"arg", "One"}, {{"T", DT_FLOAT}}}},
      /*ret_def=*/{{"ret", "add:z:0"}},
      /*const_protos=*/{{{"One"}, 1.0f}});
}

class DefunctionalizeControlFlowTest : public ::testing::Test {
 protected:
  DefunctionalizeControlFlowTest() {
    // The factory needs to be initialized to register the handlers.
    factory_.Initialize();
  }
  
  DefunctionalizeFactory factory_;
};

TEST_F(DefunctionalizeControlFlowTest, LowersIfNode) {
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});
  TF_ASSERT_OK(flib_def.AddFunctionDef(SimpleAddOne()));
  TF_ASSERT_OK(flib_def.AddFunctionDef(SimpleAddOne())); // then and else are same for simplicity
  
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately, &flib_def);
    Node* cond = ops::SourceOp("Placeholder", builder.opts().WithName("cond").Attr("dtype", DT_BOOL));
    Node* input = ops::SourceOp("Placeholder", builder.opts().WithName("input").Attr("dtype", DT_FLOAT));

    NameAttrList then_branch, else_branch;
    then_branch.set_name("SimpleAddOne");
    else_branch.set_name("SimpleAddOne");

    ops::IfOp({cond, input}, {DT_FLOAT}, builder.opts()
        .WithName("if_node")
        .Attr("then_branch", then_branch)
        .Attr("else_branch", else_branch));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
  }

  Node* if_node = FindNodeByType(*graph, "If");
  ASSERT_NE(if_node, nullptr);

  // Run defunctionalization on the If node.
  TF_ASSERT_OK(factory_.defunctionalize(if_node, graph.get(), flib_def));

  // Verify the transformation.
  EXPECT_EQ(FindNodeByType(*graph, "If"), nullptr); // Original If node is gone.
  EXPECT_NE(FindNodeByType(*graph, "Switch"), nullptr);
  EXPECT_NE(FindNodeByType(*graph, "Merge"), nullptr);
  // The function body is inlined, so we should find the "Add" op.
  EXPECT_NE(FindNodeByType(*graph, "Add"), nullptr);
}

TEST_F(DefunctionalizeControlFlowTest, LowersWhileNode) {
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    FunctionLibraryDefinition flib_def(OpRegistry::Global(), {});

    // cond: i < 10
    FunctionDef cond_fn = FunctionDefHelper::Create(
        "CondFn", {"i: float"}, {"o: bool"}, {},
        {{{"Ten"}, "Const", {}, {{"dtype", DT_FLOAT}, {"value", Tensor(10.0f)}}},
         {{"less"}, "Less", {"i", "Ten:output:0"}, {{"T", DT_FLOAT}}}},
        /*ret_def=*/{{"o", "less:z:0"}});

    // body: i + 1
    FunctionDef body_fn = FunctionDefHelper::Create(
        "BodyFn", {"i: float"}, {"o: float"}, {},
        {{{"One"}, "Const", {}, {{"dtype", DT_FLOAT}, {"value", Tensor(1.0f)}}},
         {{"add"}, "Add", {"i", "One:output:0"}, {{"T", DT_FLOAT}}}},
        /*ret_def=*/{{"o", "add:z:0"}});

    TF_ASSERT_OK(flib_def.AddFunctionDef(cond_fn));
    TF_ASSERT_OK(flib_def.AddFunctionDef(body_fn));
    
    {
        GraphDefBuilder builder(GraphDefBuilder::kFailImmediately, &flib_def);
        Node* input = ops::SourceOp("Placeholder", builder.opts().WithName("input").Attr("dtype", DT_FLOAT));
        
        NameAttrList cond_attr, body_attr;
        cond_attr.set_name("CondFn");
        body_attr.set_name("BodyFn");

        ops::WhileOp({input}, {DT_FLOAT}, builder.opts()
            .WithName("while_node")
            .Attr("cond", cond_attr)
            .Attr("body", body_attr));
        TF_ASSERT_OK(GraphDefBuilderToGraph(builder, graph.get()));
    }

    Node* while_node = FindNodeByType(*graph, "While");
    ASSERT_NE(while_node, nullptr);

    // Run defunctionalization.
    TF_ASSERT_OK(factory_.defunctionalize(while_node, graph.get(), flib_def));

    // Verify transformation.
    EXPECT_EQ(FindNodeByType(*graph, "While"), nullptr);
    EXPECT_NE(FindNodeByType(*graph, "Enter"), nullptr);
    EXPECT_NE(FindNodeByType(*graph, "Merge"), nullptr);
    EXPECT_NE(FindNodeByType(*graph, "Switch"), nullptr);
    EXPECT_NE(FindNodeByType(*graph, "NextIteration"), nullptr);
    EXPECT_NE(FindNodeByType(*graph, "Exit"), nullptr);
}

} // namespace
} // namespace npu_xla
} // namespace tensorflow
