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

#include "tf_bridge/utils/common_utils.h"

#include "tensorflow/core/framework/function_testlib.h"
#include "tensorflow/core/framework/graph_to_functiondef.h"
#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace util {
namespace {

TEST(CommonUtilsTest, HasOpType) {
  Graph g(OpRegistry::Global());
  GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
  Node* a = ops::SourceOp("Const", builder.opts().WithName("A").Attr("dtype", DT_FLOAT));
  ops::BinaryOp("Add", a, a, builder.opts().WithName("B"));
  TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));

  EXPECT_TRUE(HasOpType(g, "Add"));
  EXPECT_FALSE(HasOpType(g, "Sub"));
}

TEST(CommonUtilsTest, ReachableDefinitions) {
  // Create a function library with a chain of dependencies:
  // F1 (entry) -> F2
  // F2 -> F3 (via attribute)
  // F4 (unreferenced)
  FunctionDef f4 = test::function::XTimesY();
  f4.mutable_signature()->set_name("F4");
  
  FunctionDef f3 = test::function::XTimesY();
  f3.mutable_signature()->set_name("F3");
  
  NameAttrList f3_attr;
  f3_attr.set_name("F3");
  FunctionDef f2 = FunctionDefHelper::Create(
      "F2", {"x: float"}, {"z: float"}, {},
      {{{"f3_call"}, "Identity", {"x"}, {{"some_func_attr", f3_attr}}}},
      {{"z", "f3_call:output:0"}});
  
  FunctionDef f1 = test::function::Call("F2", test::function::XTimesY());
  f1.mutable_signature()->set_name("F1");

  FunctionDefLibrary f_lib;
  *f_lib.add_function() = f1;
  *f_lib.add_function() = f2;
  *f_lib.add_function() = f3;
  *f_lib.add_function() = f4;
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), f_lib);

  // Find reachable functions from F1.
  const FunctionDef* f1_ptr = flib_def.Find("F1");
  ASSERT_NE(f1_ptr, nullptr);
  std::unique_ptr<FunctionLibraryDefinition> reachable_flib =
      ReachableDefinitions(flib_def, *f1_ptr);

  // Check that F1, F2, and F3 are in the reachable library.
  EXPECT_NE(reachable_flib->Find("F1"), nullptr);
  EXPECT_NE(reachable_flib->Find("F2"), nullptr);
  EXPECT_NE(reachable_flib->Find("F3"), nullptr);
  
  // Check that F4 is not.
  EXPECT_EQ(reachable_flib->Find("F4"), nullptr);

  // Check the total number of functions.
  EXPECT_EQ(reachable_flib->num_functions(), 3);
}

}  // namespace
}  // namespace util
}  // namespace npu_xla
}  // namespace tensorflow
