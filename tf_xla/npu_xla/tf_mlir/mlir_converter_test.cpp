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

#include "tf_mlir/mlir_converter.h"
#include "gtest/gtest.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "tensorflow/core/framework/types.pb.h"

namespace tensorflow {
namespace npu_xla {
namespace {

TEST(MlirConverterTest, DataTypeToMlirType) {
    mlir::MLIRContext context;
    mlir::OpBuilder builder(&context);

    EXPECT_EQ(DataTypeToMlirType(builder, DT_FLOAT), builder.getF32Type());
    EXPECT_EQ(DataTypeToMlirType(builder, DT_DOUBLE), builder.getF64Type());
    EXPECT_EQ(DataTypeToMlirType(builder, DT_HALF), builder.getF16Type());
    EXPECT_EQ(DataTypeToMlirType(builder, DT_INT64), builder.getIntegerType(64));
    EXPECT_EQ(DataTypeToMlirType(builder, DT_INT32), builder.getIntegerType(32));
    EXPECT_EQ(DataTypeToMlirType(builder, DT_BOOL), builder.getIntegerType(1));

    // Test for unimplemented type
    EXPECT_DEATH(DataTypeToMlirType(builder, DT_STRING), "Unimplemented DataTypeToMlirType conversion");
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
