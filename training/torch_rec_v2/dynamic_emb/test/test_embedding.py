#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from typing import Dict, List, Optional
import pytest
import torch
import unittest
from unittest.mock import patch, MagicMock, Mock

from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.distributed.embedding import (
    EmbeddingCollectionContext,
)

mock_dynamicemb = MagicMock()
import sys
sys.modules["dynamicemb_extensions"] = mock_dynamicemb
from dynamic_emb.distributed.embedding import (
    ShardedDynamicEmbeddingCollection,
    DynamicEmbRwSparseFeaturesDist,
)


# 模拟输入分布类
class MockInputDist:
    def __init__(self, unbucketize_permute_tensor=None):
        self.unbucketize_permute_tensor = unbucketize_permute_tensor
    def __call__(self, features):
        mock_awaitable = Mock(spec=Awaitable)
        mock_awaitable.__await__.return_value = features  # 简化：返回输入特征
        return mock_awaitable

class TestShardedDynamicEmbeddingCollection_DedupIndices(unittest.TestCase):
    def setUp(self):
        # 初始化测试上下文和基础参数
        self.ctx = EmbeddingCollectionContext()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ec = ShardedDynamicEmbeddingCollection()
        self.ec._device = self.device
        self.ec._device_num_sms = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 1
        self.ec._unique_op = Mock()

        # 模拟buffer（hash_size_offset、table_offset）
        self.shard_idx = 0
        self.ec.register_buffer(
            f"_hash_size_offset_tensor_{self.shard_idx}",
            torch.tensor([0, 100], device=self.device)  # features=1
        )
        self.ec.register_buffer(
            f"_nonfuse_table_feature_offsets_host_{self.shard_idx}",
            torch.tensor([0, 5], dtype=torch.uint64)  # table_num=1
        )
        self.ec.register_buffer(
            f"_nonfuse_table_feature_offsets_device_{self.shard_idx}",
            torch.tensor([0, 5], dtype=torch.uint64, device=self.device)
        )

    def test_dedup_indices_int64(self):
        # 测试int64类型索引去重
        # 1. 构造输入特征：含重复索引（[1,2,2,3]）
        input_kjt = KeyedJaggedTensor(
            keys=["feature1"],
            lengths=torch.tensor([4], device=self.device),
            offsets=torch.tensor([0, 4], device=self.device),
            values=torch.tensor([1, 2, 2, 3], dtype=torch.int64, device=self.device)
        )

        # 2. 使用with patch创建mock，指定side_effect模拟去重结果
        with patch("dynamic_emb.distributed.embedding.dedup_input_indices") as mock_dedup_func:
            mock_dedup_func.side_effect = lambda *args: self._mock_dedup_input_indices(args)

            ec = self.ec
            ec._use_index_dedup = True
            deduped_features = ec._dedup_indices(self.ctx, [input_kjt])[0]

        self.assertEqual(deduped_features.values().shape[0], 3)
        self.assertTrue(torch.equal(deduped_features.values(), torch.tensor([1,2,3], device=self.device)))
        self.assertTrue(torch.equal(deduped_features.lengths(), torch.tensor([4], device=self.device)))
        self.assertTrue(torch.equal(deduped_features.offsets(), torch.tensor([0,4], device=self.device)))
        self.assertEqual(len(self.ctx.input_features), 1)
        self.assertEqual(len(self.ctx.reverse_indices), 1)
        self.assertEqual(mock_dedup_func.call_count, 1)


    def _mock_dedup_input_indices(self, args):
        # 模拟dedup_input_indices的逻辑：填充去重结果
        indices_input, offsets, h_table_offset, d_table_offset, table_num, local_batchsize, \
        reverse_idx, h_unique_nums, d_unique_nums, h_unique_offsets, d_unique_offsets, \
        unique_idx_list, new_offsets, new_lengths, _, _ = args

        # 模拟：唯一索引数量=3，reverse_idx映射重复索引到唯一索引
        h_unique_nums[0] = 3  # 第0个table的唯一数量
        h_unique_offsets[:] = torch.tensor([0, 3], dtype=torch.uint64)  # 偏移量
        d_unique_nums[0] = 3
        d_unique_offsets[:] = torch.tensor([0, 3], dtype=torch.uint64, device=self.device)

        # 唯一索引列表：[1,2,3]
        unique_idx_list[0][:3] = torch.tensor([1,2,3], dtype=torch.int64, device=self.device)

        # 反向索引：映射原索引到唯一索引（[0,1,1,2]→原索引1→0，2→1，2→1，3→2）
        reverse_idx[:] = torch.tensor([0,1,1,2], dtype=torch.uint64, device=self.device)

        # 长度和偏移量不变
        new_offsets[:] = offsets
        new_lengths[:] = torch.tensor([4], device=self.device)

class TestShardedDynamicEmbeddingCollection_InputDist(unittest.TestCase):
    def setUp(self):
        self.ctx = EmbeddingCollectionContext()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ec = ShardedDynamicEmbeddingCollection()
        self.ec._device = self.device
        self.ec._has_uninitialized_input_dist = False
        self.ec._features_order = None  # 不打乱特征顺序
        self.ec._feature_splits = [2, 2]  # 按2个特征分片（输入4个特征）
        self.ec._use_index_dedup = True

        self.ec._input_dists = [MockInputDist(), MockInputDist()]

        # 模拟去重所需的buffer（复用setUp逻辑）
        for shard_idx in [0, 1]:
            self.ec.register_buffer(
                f"_hash_size_offset_tensor_{shard_idx}",
                torch.tensor([0, 100], device=self.device)
            )
            self.ec.register_buffer(
                f"_nonfuse_table_feature_offsets_host_{shard_idx}",
                torch.tensor([0, 5], dtype=torch.uint64)
            )
            self.ec.register_buffer(
                f"_nonfuse_table_feature_offsets_device_{shard_idx}",
                torch.tensor([0, 5], dtype=torch.uint64, device=self.device)
            )
        self.ec._device_num_sms = 1
        self.ec._unique_op = Mock()

    def test_input_dist_without_dedup(self):
        # 测试关闭去重的场景
        self.ec._use_index_dedup = False
        input_kjt = KeyedJaggedTensor(
            keys=["f1", "f2", "f3", "f4"],
            lengths=torch.tensor([2,2,2,2], device=self.device),
            offsets=torch.tensor([0,2,4,6,8], device=self.device),
            values=torch.tensor([1,2,3,4,5,6,7,8], device=self.device)
        )

        with patch.object(self.ec, "_dedup_indices") as mock_dedup:
            result = self.ec.input_dist(self.ctx, input_kjt)
            # 断言：_dedup_indices未被调用
            mock_dedup.assert_not_called()
            # 断言：分片数正确
            self.assertEqual(len(result.awaitables), 2)
