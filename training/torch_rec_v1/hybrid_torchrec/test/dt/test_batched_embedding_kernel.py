#!/usr/bin/env python3
# Copyright (c) Huawei Platforms, Inc. and affiliates.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
import unittest
from unittest.mock import patch, MagicMock
import pytest
from parameterized import parameterized
import torch
from torch.optim import Adam, Adagrad, SGD
import torch.distributed as dist

from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    EmbeddingLocation,
    PoolingMode,
)

from RecSDK_POC.RecSDK.torchrec.torchrec_embcache.st_dt_test.configs.generate_config import optimizer, sharding_type
from RecSDK_POC.RecSDK_fix.RecSDK.torchrec.torchrec_embcache.tests.generate import embed_data
from torch_examples_benchmark.mmoe.aliccp.step6_gen_torch_dataset import result
from torchrec.torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.torchrec.distributed.tensor_pool import update
from torchrec.torchrec.modules.embedding_configs import PoolingType
from torchrec.torchrec.types import DataType

sys.modules['torch_npu'] = MagicMock

from hybrid_torchrec.distributed.batched_embedding_kernel import ( 
    HybridSplitTableBatchedEmbeddingBagsCodegen,
)

from torchrec import ComputeDevice
from torchrec.distributed.types import ShardingEnv

TORCH_OPTIMIZER_TO_FBGEMM = {
    Adam: EmbOptimType.ADAM,
    Adagrad: EmbOptimType.EXACT_ADAGRAD,
    SGD: EmbOptimType.EXACT_SGD
}


class TestHybridSplitTableBatchedEmbeddingBagsCodegen(unittest.TestCase):
    def setUp(self):
        self.indices = torch.Tensor([0, 1, 2, 3, 1]).to(torch.int64)
        self.offsets = torch.Tensor([0, 2, 4, 5]).to(torch.int64)
        self.hash_indices = torch.Tensor([0, 1, 2, 3]).to(torch.int64)
        self.unique_indices = torch.Tensor([0, 1, 2, 3]).to(torch.int64)
        self.unique_inverse = torch.Tensor([0, 1, 2, 3, 1]).to(torch.int64)
        self.per_sample_weights = torch.Tensor([1.0, 2.0])
        self.batch_size_per_feature_per_rank = ([1, 1], [1, 1])
        self.tables = [[100, 32], [200, 64]]
        self.embedding_specs = [
            (num_embeddings, embedding_dim, EmbeddingLocation.DEVICE, ComputeDevice.NPU)
            for (num_embeddings, embedding_dim) in self.tables
        ]
        self.base_model = HybridSplitTableBatchedEmbeddingBagsCodegen(
            self.embedding_specs,
            optimizer=TORCH_OPTIMIZER_TO_FBGEMM[Adam],
            pooling_mode=PoolingMode.SUM,
            device=torch.device("meta")
        )
    
    @parameterized.expand([
        ("SGD", SGD, "lookup_sgd.invoke"),
        ("Adagrad", Adagrad, "lookup_adagrad.invoke"),
        ("Adam", Adam, "lookup_adam.invoke"),
    ])
    def test_forward_with_all_parameter_return_success(self, name, optim, mock_target):
        # 1. Mock 优化器调用
        with patch(f"hybrid_torchrec.hybrid_lookup_invoke.{mock_target}") as mock_invoke:
            tbe = HybridSplitTableBatchedEmbeddingBagsCodegen(
                self.embedding_specs,
                optimizer=TORCH_OPTIMIZER_TO_FBGEMM[optim],
                pooling_mode=PoolingMode.SUM,
                device=torch.device("meta")
            )
            mock_result = torch.Tensor([1, 2, 3]).to(torch.float)
            tbe.iter = torch.Tensor([0]) # device为meta类型需要对使用的tensor进行初始化
            mock_invoke.return_value = mock_result
            result = tbe(self.indices,
                         self.offsets,
                         self.hash_indices,
                         self.unique_indices,
                         self.unique_inverse)
            assert torch.equal(mock_result, result)

            # 测试indices.detype != offset.dtype
            self.indices = torch.tensor([0, 1, 2, 3, 1]).to(torch.float)
            result = tbe(self.indices,
                         self.offsets,
                         self.hash_indices,
                         self.unique_indices,
                         self.unique_inverse)
            assert torch.equal(mock_result, result)

    
    def test_forward_with_unsupported_optim(self):
        tbe = HybridSplitTableBatchedEmbeddingBagsCodegen(
            self.embedding_specs,
            optimizer=EmbOptimType.EXACT_ROWWISE_ADAGRAD,
            pooling_mode=PoolingMode.SUM,
            device=torch.device("meta")
        )
        tbe.iter = torch.Tensor([0])
        assert tbe(self.indices,
                   self.offsets,
                   self.hash_indices,
                   self.unique_indices,
                   self.unique_inverse) == NotImplemented

    def test_forward_check_vbe_metadata(self):
        with patch(f"hybrid_torchrec.hybrid_lookup_invoke.lookup_sgd.invoke") as mock_invoke:
            mock_result = torch.Tensor([1, 2, 3]).to(torch.float)
            mock_invoke.return_value = mock_result
            tbe = HybridSplitTableBatchedEmbeddingBagsCodegen(
                self.embedding_specs,
                optimizer=EmbOptimType.EXACT_SGD,
                pooling_mode=PoolingMode.SUM,
                device=torch.device("meta")
            )
            tbe.iter = torch.Tensor([0])
            batch_size_per_feature_per_rank = [[2]]
            result = tbe(self.indices,
                self.offsets,
                self.hash_indices,
                self.unique_indices,
                self.unique_inverse,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank)
            assert torch.equal(mock_result, result)

    def test_scatter_update_embs(self):
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        updates = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=torch.float).repeat(1, 4) # 行保持不变，列4倍
        # 默认参数不支持
        with pytest.raises(ValueError, math="Mixed dimensions are not supported"):
            self.base_model.scatter_update_embs(indices, updates)
        # 修改默认参数能正常执行不报错
        self.base_model.is_mixed_dim = False
        self.base_model.scatter_update_embs(indices, updates)

    def test_gather_embs(self):
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        # 默认参数不支持
        with pytest.raises(ValueError, math="Mixed dimensions are not supported"):
            _ = self.base_model.gather_embs(indices)
        # 修改默认参数能正常执行不报错
        self.base_model.is_mixed_dim = False
        result_mixed = self.base_model.gather_embs(indices)
        self.assertIsInstance(result_mixed, torch.tensor)

    def test_gather_momentum(self):
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        # 默认参数不支持
        with pytest.raises(ValueError, math="Mixed dimensions are not supported"):
            _ = self.base_model.gather_momentum(indices)
        # 修改默认参数能正常执行不报错
        self.base_model.is_mixed_dim = False
        result = self.base_model.gather_momentum(indices)
        # adam 优化器动量为2阶动量，保持为list
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)

    def test_scatter_update_momentum(self):
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        updates = [torch.tensor([0.1, 0.2], dtype=torch.float).repeat(16),
                   torch.tensor([0.3, 0.4], dtype=torch.float).repeat(16)]  # 构造dim32
        # 默认参数不支持
        with pytest.raises(ValueError, math="Mixed dimensions are not supported"):
            _ = self.base_model.scatter_update_momentum(indices, updates)
        # 修改默认参,验证动量是否更新
        self.base_model.is_mixed_dim = False
        self.base_model.scatter_update_embs(indices, updates)
        # 初始化动量
        total_size = sum([t[0] * t[1] for t in self.tables])
        self.base_model.momentum1_dev = torch.zeros((total_size,), dtype=torch.float)
        self.base_model.momentum2_dev = torch.zeros((total_size,), dtype=torch.float)
        #更新
        self.base_model.scatter_update_momentum(indices, updates)
        self.assertNotEqual(torch.sum(self.base_model.momentum1_dev), 0)
        self.assertNotEqual(torch.sum(self.base_model.momentum2_dev), 0)

    def test_get_momentum(self):
        result = self.base_model.get_momentum()
        # 初始化使用的2阶动量
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)


class EmbeddingTable:
    def __init__(self,
                 name: str,
                 local_cols: int,
                 local_rows: int,
                 compute_kernel: str,
    ):
        self.name = name
        self.local_cols = local_cols
        self.local_rows = local_rows
        self.compute_kernel = compute_kernel

from torchrec.distributed.embedding_types import GroupedEmbeddingConfig
from hybrid_torchrec.distributed.batched_embedding_kernel import (
    HybridBatchedFusedEmbeddingBag,
    HybridBatchedFusedEmbedding
)

class TestHybridBatchedFusedEmbeddingBag(unittest.TestCase):
    def setUP(self):
        # 构造一个简单的Embedding_table
        self.embedding_tables = [
            EmbeddingTable(
                name="table1",
                local_cols=16,
                local_rows=200,
                compute_kernel=EmbeddingComputeKernel.DENSE
            ),
            EmbeddingTable(
                name="table2",
                local_cols=16,
                local_rows=200,
                compute_kernel=EmbeddingComputeKernel.DENSE
            )
        ]
        # 构造GroupedEmbeddingConfig
        self.config = GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.SUM,
            is_weighted=True,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.DENSE,
            embedding_tables=self.embedding_tables,
        )
        # EBC
        with patch(f"torchrec.distributed.batched_embedding_kernel.BaseBatchedEmbeddingBag.__init__") as mock_init:
            with patch(f"hybrid_torchrec.distributed.batched_embedding_kernel.HybridBatchedFusedEmbeddingBag.__init__") as mock_lookup:
                mock_init.return_value = None
                mock_lookup.return_value = None
                self.model_ebc = HybridBatchedFusedEmbeddingBag(
                    config=self.config,
                    pg=None,
                    device=None,
                    sharding_type=None
                )

        # EC
        with patch(f"torchrec.distributed.batched_embedding_kernel.BaseBatchedEmbedding.__init__") as mock_init:
            with patch(f"hybrid_torchrec.distributed.batched_embedding_kernel.HybridBatchedFusedEmbedding.__init__") as mock_lookup:
                mock_init.return_value = None
                mock_lookup.return_value = None
                self.model_ec = HybridBatchedFusedEmbedding(
                    config=self.config,
                    pg=None,
                    device=None,
                    sharding_type=None
                )

    def test_init_local_cols_error(self):
        with patch(f"torchrec.distributed.batched_embedding_kernel.BaseBatchedEmbeddingBag.__init__") as mock_init:
            mock_init.return_value = None
            # 修改cols使其不满足校验
            self.embedding_tables[0].local_cols = 15
            # 初始化异常
            with pytest.raises(ValueError, match="not divisible by 4"):
                _ = HybridBatchedFusedEmbeddingBag(
                    config=self.config,
                    pg=None,
                    device=None,
                    sharding_type=None
                )

    @parameterized.expand(
        torch.device("cuda"),
        torch.device("mtia"),
        torch.device("cpu"),
    )
    def test_different_device(self, device):
        with patch(f"torchrec.distributed.batched_embedding_kernel.BaseBatchedEmbeddingBag.__init__") as mock_init:
            mock_init.return_value = None
            # EBC
            model_ebc = HybridBatchedFusedEmbeddingBag(
                    config=self.config,
                    pg=None,
                    device=device,
                    sharding_type=None
                )
            # EC
            model_ebc = HybridBatchedFusedEmbedding(
                    config=self.config,
                    pg=None,
                    device=device,
                    sharding_type=None
                )
    def test_forward_variable_stride_per_key_true(self):
        pass







