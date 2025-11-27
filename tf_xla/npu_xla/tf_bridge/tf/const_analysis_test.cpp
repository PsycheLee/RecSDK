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

#include "tf_bridge/tf/const_analysis.h"

#include "tensorflow/core/framework/function_testlib.h"
#include "tensorflow/core/graph/graph_constructor.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/graph/testlib.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace {

TEST(ConstAnalysisTest, SimplePropagation) {
  Graph g(OpRegistry::Global());
  {
    GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
    Node* data = ops::SourceOp("Placeholder", builder.opts().WithName("data").Attr("dtype", DT_FLOAT));
    Node* shape_producer = ops::SourceOp("Const", builder.opts().WithName("shape_producer").Attr("dtype", DT_INT32));
    Node* shape_identity = ops::UnaryOp("Identity", shape_producer, builder.opts().WithName("shape_identity"));

    // Reshape op requires its 'shape' input (index 1) to be a compile-time constant.
    ops::BinaryOp("Reshape", data, shape_identity, builder.opts().WithName("reshape"));
    TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
  }
  
  std::vector<bool> const_nodes(g.num_node_ids(), false);
  TF_ASSERT_OK(BackwardsConstAnalysis(g, nullptr, &const_nodes, nullptr, nullptr, nullptr));

  // The const requirement should propagate backward from reshape's shape input.
  EXPECT_TRUE(const_nodes[test::FindNodeByName(g, "shape_identity")->id()]);
  EXPECT_TRUE(const_nodes[test::FindNodeByName(g, "shape_producer")->id()]);
  
  // The 'data' input to reshape is not required to be constant.
  EXPECT_FALSE(const_nodes[test::FindNodeByName(g, "data")->id()]);
}

TEST(ConstAnalysisTest, ArgPropagation) {
  // Create a function where an op requires an argument to be constant.
  // F(arg0, arg1) { Reshape(arg0, arg1) }
  FunctionDef func = FunctionDefHelper::Create(
      "TestFunc", {"data: float", "shape: int32"}, {"out: float"}, {},
      {{{"reshape"}, "Reshape", {"data", "shape"}, {{"T", DT_FLOAT}, {"Tshape", DT_INT32}}}},
      {{"out", "reshape:output:0"}});
  
  FunctionDefLibrary f_lib;
  *f_lib.add_function() = func;
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), f_lib);

  // Instantiate the function to get its graph.
  std::unique_ptr<Graph> g;
  TF_ASSERT_OK(FunctionDefToGraph(flib_def, "TestFunc", &g));

  std::vector<bool> const_arg_indices(2, false);
  TF_ASSERT_OK(BackwardsConstAnalysis(*g, &const_arg_indices, nullptr, nullptr, nullptr, nullptr));

  // The 'data' argument (index 0) is not required to be constant.
  EXPECT_FALSE(const_arg_indices[0]);
  // The 'shape' argument (index 1) is required to be constant.
  EXPECT_TRUE(const_arg_indices[1]);
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
