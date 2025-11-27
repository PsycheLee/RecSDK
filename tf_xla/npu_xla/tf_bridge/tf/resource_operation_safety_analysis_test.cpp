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

#include "tf_bridge/tf/resource_operation_safety_analysis.h"

#include "tensorflow/core/graph/graph_def_builder.h"
#include "tensorflow/core/graph/testlib.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace {

Status RunAnalysis(const Graph& g, std::vector<std::pair<int, int>>* result) {
    return ComputeIncompatibleResourceOperationPairs(g, nullptr, {}, result);
}

TEST(ResourceOpSafetyAnalysis, SafeReadThenWrite) {
    Graph g(OpRegistry::Global());
    {
        GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
        Node* var = ops::SourceOp("VarHandleOp", builder.opts().WithName("var").Attr("dtype", DT_FLOAT));
        Node* read = ops::UnaryOp("ReadVariableOp", var, builder.opts().WithName("read").Attr("dtype", DT_FLOAT));
        ops::BinaryOp("AssignVariableOp", var, read, builder.opts().WithName("write").Attr("dtype", DT_FLOAT));
        TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
    }

    std::vector<std::pair<int, int>> incompatible_pairs;
    TF_ASSERT_OK(RunAnalysis(g, &incompatible_pairs));

    // Read -> Write is safe.
    EXPECT_TRUE(incompatible_pairs.empty());
}

TEST(ResourceOpSafetyAnalysis, UnsafeWriteThenRead) {
    Graph g(OpRegistry::Global());
    Node *write, *read;
    {
        GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
        Node* var = ops::SourceOp("VarHandleOp", builder.opts().WithName("var").Attr("dtype", DT_FLOAT));
        Node* val = ops::SourceOp("Const", builder.opts().WithName("val").Attr("dtype", DT_FLOAT));
        write = ops::BinaryOp("AssignVariableOp", var, val, builder.opts().WithName("write").Attr("dtype", DT_FLOAT));
        read = ops::UnaryOp("ReadVariableOp", write, builder.opts().WithName("read").Attr("dtype", DT_FLOAT));
        TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
    }
    // The analysis uses the resource handle, not the op output, so reconnect the edge for a valid data dependency.
    g.AddEdge(test::FindNodeByName(g, "var"), 0, read, 0);

    std::vector<std::pair<int, int>> incompatible_pairs;
    TF_ASSERT_OK(RunAnalysis(g, &incompatible_pairs));

    // Write -> Read is unsafe.
    ASSERT_EQ(incompatible_pairs.size(), 1);
    EXPECT_EQ(incompatible_pairs[0].first, write->id());
    EXPECT_EQ(incompatible_pairs[0].second, read->id());
}

TEST(ResourceOpSafetyAnalysis, UnsafeWriteThenWrite) {
    Graph g(OpRegistry::Global());
    Node *write1, *write2;
    {
        GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
        Node* var = ops::SourceOp("VarHandleOp", builder.opts().WithName("var").Attr("dtype", DT_FLOAT));
        Node* val = ops::SourceOp("Const", builder.opts().WithName("val").Attr("dtype", DT_FLOAT));
        write1 = ops::BinaryOp("AssignVariableOp", var, val, builder.opts().WithName("write1").Attr("dtype", DT_FLOAT));
        // A control edge enforces the ordering.
        write2 = ops::BinaryOp("AssignAddVariableOp", var, val, builder.opts().WithName("write2").WithControlInput(write1).Attr("dtype", DT_FLOAT));
        TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
    }

    std::vector<std::pair<int, int>> incompatible_pairs;
    TF_ASSERT_OK(RunAnalysis(g, &incompatible_pairs));

    // Write -> Write is unsafe.
    ASSERT_EQ(incompatible_pairs.size(), 1);
    EXPECT_EQ(incompatible_pairs[0].first, write1->id());
    EXPECT_EQ(incompatible_pairs[0].second, write2->id());
}

TEST(ResourceOpSafetyAnalysis, UnsafeReadThenRead) {
    Graph g(OpRegistry::Global());
    Node *read1, *read2;
    {
        GraphDefBuilder builder(GraphDefBuilder::kFailImmediately);
        Node* var = ops::SourceOp("VarHandleOp", builder.opts().WithName("var").Attr("dtype", DT_FLOAT));
        read1 = ops::UnaryOp("ReadVariableOp", var, builder.opts().WithName("read1").Attr("dtype", DT_FLOAT));
        read2 = ops::UnaryOp("ReadVariableOp", var, builder.opts().WithName("read2").WithControlInput(read1).Attr("dtype", DT_FLOAT));
        TF_ASSERT_OK(GraphDefBuilderToGraph(builder, &g));
    }

    std::vector<std::pair<int, int>> incompatible_pairs;
    TF_ASSERT_OK(RunAnalysis(g, &incompatible_pairs));

    // Read -> Read is unsafe.
    ASSERT_EQ(incompatible_pairs.size(), 1);
    EXPECT_EQ(incompatible_pairs[0].first, read1->id());
    EXPECT_EQ(incompatible_pairs[0].second, read2->id());
}


}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
