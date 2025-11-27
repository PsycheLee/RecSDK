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

#include "tf_bridge/tf/graphcycles.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace npu_xla {
namespace {

TEST(GraphCyclesTest, Basic) {
  GraphCycles g;
  int a = g.NewNode();
  int b = g.NewNode();
  int c = g.NewNode();
  int d = g.NewNode();
  EXPECT_TRUE(g.InsertEdge(a, b));
  EXPECT_TRUE(g.InsertEdge(b, c));
  EXPECT_TRUE(g.InsertEdge(a, d));
  EXPECT_TRUE(g.HasEdge(a, b));
  EXPECT_FALSE(g.HasEdge(b, a));
}

TEST(GraphCyclesTest, Cycle) {
  GraphCycles g;
  int a = g.NewNode();
  int b = g.NewNode();
  int c = g.NewNode();
  EXPECT_TRUE(g.InsertEdge(a, b));
  EXPECT_TRUE(g.InsertEdge(b, c));
  EXPECT_FALSE(g.InsertEdge(c, a));
  EXPECT_FALSE(g.HasEdge(c, a));
}

TEST(GraphCyclesTest, FindPath) {
  GraphCycles g;
  int a = g.NewNode();
  int b = g.NewNode();
  int c = g.NewNode();
  int d = g.NewNode();
  g.InsertEdge(a, b);
  g.InsertEdge(b, c);

  int32 path[4];
  EXPECT_EQ(g.FindPath(a, c, 4, path), 3);
  EXPECT_EQ(path[0], a);
  EXPECT_EQ(path[1], b);
  EXPECT_EQ(path[2], c);

  EXPECT_EQ(g.FindPath(a, d, 4, path), 0);
}

TEST(GraphCyclesTest, ContractEdge) {
  GraphCycles g;
  int a = g.NewNode();
  int b = g.NewNode();
  int c = g.NewNode();
  int d = g.NewNode();
  
  g.InsertEdge(a, b);
  g.InsertEdge(b, c);
  g.InsertEdge(a, d);

  // Cannot contract edge a->c as it would create a cycle a->b->c->a
  g.InsertEdge(c, a);
  EXPECT_FALSE(g.CanContractEdge(b, c));
  g.RemoveEdge(c, a);

  // Can contract b->c
  EXPECT_TRUE(g.CanContractEdge(b, c));
  EXPECT_TRUE(g.ContractEdge(b, c));

  // Now a should be a predecessor of b.
  // The original node c is removed.
  bool found = false;
  for (auto s : g.Successors(b)) {
    if (s == c) {
      found = true;
      break;
    }
  }
  EXPECT_FALSE(found);
}

TEST(GraphCyclesTest, RemoveNode) {
  GraphCycles g;
  int a = g.NewNode();
  int b = g.NewNode();
  int c = g.NewNode();
  g.InsertEdge(a, b);
  g.InsertEdge(b, c);

  EXPECT_TRUE(g.HasEdge(a, b));
  g.RemoveNode(b);
  EXPECT_FALSE(g.HasEdge(a, b));
  
  // The node ID should be available for reuse.
  int new_node = g.NewNode();
  EXPECT_EQ(new_node, b);
}

}  // namespace
}  // namespace npu_xla
}  // namespace tensorflow
