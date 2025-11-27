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

#include "gtest/gtest.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_ops.h"
#include "tf_mlir/mlir/npu_hlo/transforms/passes.h"

namespace mlir {
namespace npu_hlo {
namespace {

TEST(ReviseArgsForStaticRankPassTest, Basic) {
    const char* const mlir_module_str = R"MLIR(
        module {
            func.func @main(%arg0: tensor<i32>, %arg1: tensor<*xf32>) -> tensor<*xf32> attributes {
                tf.entry_function = {
                    input_placements = "const,npu",
                    inputs = "arg0,arg1",
                    outputs = "output0",
                    hlo_input_value_0 = dense<42> : tensor<i32>,
                    hlo_input_shape_1 = dense<[1, 2, 3, 4]> : tensor<4xi64>
                }
            } {
                %0 = "tf.Identity"(%arg1) : (tensor<*xf32>) -> tensor<*xf32>
                "tf.PrintV2"(%arg0) : (tensor<i32>) -> ()
                return %0 : tensor<*xf32>
            }
        }
    )MLIR";

    MLIRContext context;
    context.getOrLoadDialect<TF::TensorFlowDialect>();
    context.getOrLoadDialect<func::FuncDialect>();

    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(mlir_module_str, &context);
    ASSERT_TRUE(module);

    PassManager pm(&context);
    pm.addPass(createReviseArgsForStaticRankPass());

    ASSERT_FALSE(failed(pm.run(*module)));

    func::FuncOp main_func = module->lookupSymbol<func::FuncOp>("main");
    ASSERT_TRUE(main_func);

    // Check that arg0 has no uses and a ConstOp was created.
    bool const_op_found = false;
    TF::ConstOp const_op;
    main_func.walk([&](TF::ConstOp op) {
        const_op_found = true;
        const_op = op;
    });
    EXPECT_TRUE(const_op_found);
    EXPECT_TRUE(main_func.getArgument(0).use_empty());
    
    // Check that the user of arg0 now uses the const_op
    bool print_op_found = false;
    main_func.walk([&](TF::PrintV2Op op) {
        print_op_found = true;
        EXPECT_EQ(op.getInput(), const_op.getOutput());
    });
    EXPECT_TRUE(print_op_found);

    // Check arg1 type is updated
    auto arg1_type = main_func.getArgument(1).getType().cast<RankedTensorType>();
    EXPECT_TRUE(arg1_type);
    EXPECT_TRUE(arg1_type.hasRank());
    EXPECT_EQ(arg1_type.getRank(), 4);
    EXPECT_EQ(arg1_type.getShape()[0], 1);
    EXPECT_EQ(arg1_type.getShape()[1], 2);
    EXPECT_EQ(arg1_type.getShape()[2], 3);
    EXPECT_EQ(arg1_type.getShape()[3], 4);
    EXPECT_TRUE(arg1_type.getElementType().isF32());

    // Check input_placements attr is updated
    auto entry_func_attr = main_func->getAttrOfType<DictionaryAttr>("tf.entry_function");
    EXPECT_TRUE(entry_func_attr);
    auto input_placements = entry_func_attr.get("input_placements").cast<StringAttr>().getValue();
    EXPECT_EQ(input_placements, "npu,npu");
}

}  // namespace
}  // namespace npu_hlo
}  // namespace mlir
