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
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_ops.h"
#include "tf_mlir/mlir/npu_hlo/transforms/passes.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"

namespace mlir {
namespace npu_hlo {
namespace {

TEST(TFToMHLOLegalizationPassTest, ReshapeOp) {
    const char* const mlir_module_str = R"MLIR(
        module {
            func.func @main(%arg0: tensor<1x4x1x1xf32>, %shape: tensor<4xi32>) -> tensor<1x4x1x1xf32> {
                %0 = "tf.Reshape"(%arg0, %shape) : (tensor<1x4x1x1xf32>, tensor<4xi32>) -> tensor<1x4x1x1xf32>
                return %0 : tensor<1x4x1x1xf32>
            }
        }
    )MLIR";

    MLIRContext context;
    context.getOrLoadDialect<TF::TensorFlowDialect>();
    context.getOrLoadDialect<mhlo::MhloDialect>();
    context.getOrLoadDialect<func::FuncDialect>();

    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(mlir_module_str, &context);
    EXPECT_TRUE(module);

    PassManager pm(&context);
    pm.addPass(createTFToMHLOLegalizationPass());

    EXPECT_FALSE(failed(pm.run(*module)));

    func::FuncOp main_func = module->lookupSymbol<func::FuncOp>("main");
    EXPECT_TRUE(main_func);

    bool found_reshape_op = false;
    main_func.walk([&](Operation* op) {
        if (isa<mhlo::DynamicReshapeOp>(op)) {
            found_reshape_op = true;
        }
        if(isa<TF::ReshapeOp>(op)){
            FAIL() << "TF::ReshapeOp should have been replaced";
        }
    });

    EXPECT_TRUE(found_reshape_op);
}

}  // namespace
}  // namespace npu_hlo
}  // namespace mlir
