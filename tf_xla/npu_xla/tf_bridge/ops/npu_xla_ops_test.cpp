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

#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_def.pb.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

// By including the op registration file, we ensure the REGISTER_OP macro is run.
#include "tf_bridge/ops/npu_xla_ops.cpp"

namespace tensorflow {
namespace {

TEST(NpuXlaOpsTest, NpuXlaLaunchOpRegistration) {
  const OpDef* op_def;
  TF_ASSERT_OK(OpRegistry::Global()->LookUp("NpuXlaLaunch", &op_def));

  ASSERT_NE(op_def, nullptr);

  // Verify inputs
  ASSERT_EQ(op_def->input_arg_size(), 5);
  EXPECT_EQ(op_def->input_arg(0).name(), "constants");
  EXPECT_EQ(op_def->input_arg(0).type_list_attr(), "Tconstants");
  EXPECT_EQ(op_def->input_arg(1).name(), "fixedshapes");
  EXPECT_EQ(op_def->input_arg(1).type_list_attr(), "Tfixedshapes");
  EXPECT_EQ(op_def->input_arg(2).name(), "hostargs");
  EXPECT_EQ(op_def->input_arg(2).type_list_attr(), "Thostargs");
  EXPECT_EQ(op_def->input_arg(3).name(), "args");
  EXPECT_EQ(op_def->input_arg(3).type_list_attr(), "Targs");
  EXPECT_EQ(op_def->input_arg(4).name(), "resources");
  EXPECT_EQ(op_def->input_arg(4).number_attr(), "Nresources");
  EXPECT_EQ(op_def->input_arg(4).type(), DT_RESOURCE);

  // Verify outputs
  ASSERT_EQ(op_def->output_arg_size(), 2);
  EXPECT_EQ(op_def->output_arg(0).name(), "hostresults");
  EXPECT_EQ(op_def->output_arg(0).type_list_attr(), "Thostresults");
  EXPECT_EQ(op_def->output_arg(1).name(), "deviceresults");
  EXPECT_EQ(op_def->output_arg(1).type_list_attr(), "Tdeviceresults");

  // Verify attributes
  // There are more than 8 attributes due to implicit ones added by TF.
  ASSERT_GE(op_def->attr_size(), 8);
  bool has_Tconstants = false;
  bool has_Tfixedshapes = false;
  bool has_Thostargs = false;
  bool has_Targs = false;
  bool has_Nresources = false;
  bool has_Thostresults = false;
  bool has_Tdeviceresults = false;
  bool has_mlir_function = false;

  for (const auto& attr : op_def->attr()) {
    if (attr.name() == "Tconstants") {
      EXPECT_EQ(attr.type(), "list(type)");
      has_Tconstants = true;
    } else if (attr.name() == "Tfixedshapes") {
      EXPECT_EQ(attr.type(), "list(type)");
      has_Tfixedshapes = true;
    } else if (attr.name() == "Thostargs") {
      EXPECT_EQ(attr.type(), "list(type)");
      has_Thostargs = true;
    } else if (attr.name() == "Targs") {
      EXPECT_EQ(attr.type(), "list(type)");
      has_Targs = true;
    } else if (attr.name() == "Nresources") {
      EXPECT_EQ(attr.type(), "int");
      has_Nresources = true;
    } else if (attr.name() == "Thostresults") {
      EXPECT_EQ(attr.type(), "list(type)");
      has_Thostresults = true;
    } else if (attr.name() == "Tdeviceresults") {
      EXPECT_EQ(attr.type(), "list(type)");
      has_Tdeviceresults = true;
    } else if (attr.name() == "mlir_function") {
      EXPECT_EQ(attr.type(), "func");
      has_mlir_function = true;
    }
  }

  EXPECT_TRUE(has_Tconstants);
  EXPECT_TRUE(has_Tfixedshapes);
  EXPECT_TRUE(has_Thostargs);
  EXPECT_TRUE(has_Targs);
  EXPECT_TRUE(has_Nresources);
  EXPECT_TRUE(has_Thostresults);
  EXPECT_TRUE(has_Tdeviceresults);
  EXPECT_TRUE(has_mlir_function);

  // Verify stateful property
  EXPECT_TRUE(op_def->is_stateful());
}

}  // namespace
}  // namespace tensorflow
