#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

import unittest
import os
import sys
import shutil
from enum import Enum
from unittest.mock import patch, MagicMock
import torch

mock_dynamicemb_extensions = MagicMock()
sys.modules["dynamic_emb_extensions"] = mock_dynamicemb_extensions

from dynamic_emb.distributed.optimizers.base_dynamicemb_optimizer import EmbOptimType
from dynamic_emb.distributed.batched_dynamicemb_table import BatchedDynamicEmbeddingTablesV2
from dynamic_emb.distributed.key_value_table import KeyValueTable
from dynamic_emb.distributed.dump_load import DynamicEmbDump, DynamicEmbLoad

from dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbTableOptions,
    DynamicEmbPoolingMode,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbDataType,
)


# Mock Enums
class EvictStrategy(Enum):
    LRU = 0
    KLru = 1
    FIFO = 2
    CUSTOMIZED = 3


class TestDynamicEmbDumpLoad(unittest.TestCase):
    def setUp(self):
        # 创建测试目录
        self.test_dir = "test_dump_load"
        os.makedirs(self.test_dir, exist_ok=True)

        # 创建mock dynamicemb op接口
        self.mock_export_batch = MagicMock()
        self.mock_key_value_table_load = MagicMock() 

        # 创建mock的分布式环境
        self.distributed_patcher = patch('torch.distributed.is_initialized', return_value=True)
        self.mock_is_initialized = self.distributed_patcher.start()

        self.dist_rank_patcher = patch('torch.distributed.get_rank', return_value=0)
        self.mock_get_rank = self.dist_rank_patcher.start()

        self.dist_world_size_patcher = patch('torch.distributed.get_world_size', return_value=1)
        self.mock_get_world_size = self.dist_world_size_patcher.start()

        self.init_pg_patcher = patch('torch.distributed.init_process_group', return_value=None)
        self.mock_init_pg = self.init_pg_patcher.start()

        # 创建mock的optimizer
        self.mock_optimizer = MagicMock()
        self.mock_optimizer.get_state_dim.return_value = 1
        self.mock_optimizer.get_opt_args = MagicMock(return_value={"lr": "0.1"})
        self.mock_optimizer.set_opt_args = MagicMock()
        
        # 创建mock的 KeyValueTable
        self.mock_key_value_table = MagicMock()
        self.mock_key_value_table.capacity.return_value = 5
        self.mock_key_value_table.dim.return_value = 10
        self.mock_key_value_table.evict_strategy.return_value = EvictStrategy.KLru
        self.mock_key_value_table.key_type.return_value = DynamicEmbDataType.Int64
        self.mock_key_value_table.value_type.return_value = DynamicEmbDataType.Float32
        self.mock_key_value_table.optstate_dim.return_value = 2
        
        # Mock create_dynamicemb_table
        self.creat_table_patcher = patch(
            'dynamic_emb.distributed.key_value_table.create_dynamicemb_table',
            return_value=self.mock_key_value_table
        )
        self.mock_create_dynamicemb_table = self.creat_table_patcher.start()
        
        # 创建表名
        self.test_table_name = 'test_table'
        self.test_table_names = ['test_table']
        
        # Mock device_timestamp
        with patch("dynamic_emb.distributed.batched_dynamicemb_table.device_timestamp", return_value=5):
            # 创建mock的table options
            self.feature_table_map = [0]
            self.table_options = [
                DynamicEmbTableOptions(
                    index_type=torch.int64,
                    embedding_dtype=torch.float32,
                    optimizer_type=EmbOptimType.ADAM,
                    initializer_args=DynamicEmbInitializerArgs(
                        mode=DynamicEmbInitializerMode.NORMAL,
                        value=0.0,
                    ),
                    dim=10
                )
            ]
            self.model = self._create_test_model()
            
    def tearDown(self):
        self.distributed_patcher.stop()
        self.dist_rank_patcher.stop()
        self.dist_world_size_patcher.stop()
        self.init_pg_patcher.stop()
        self.creat_table_patcher.stop()
        
        # 清理测试目录
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def _create_test_model(self):
        """创建简单的测试模型，包含BatchedDynamicEmbeddingTablesV2"""
        
        # 创建optimizer
        def mock_create_optimizer(self_obj, *args, **kwargs):
            self_obj._optimizer = self.mock_optimizer
            self_obj._optimizer_type = EmbOptimType.ADAM
        
        BatchedDynamicEmbeddingTablesV2._create_optimizer = mock_create_optimizer
        
        class TestModel(nn.Module):
            def __init__(self, table_options, feature_table_map, test_table_name):
                super().__init__()
                self.embedding = BatchedDynamicEmbeddingTablesV2(
                    table_options=table_options,
                    pooling_mode=DynamicEmbPoolingMode.NONE,
                    feature_table_map=feature_table_map,
                    table_names=[test_table_name],
                    device=torch.device("npu:0")
                )
        
        return TestModel(
            table_options=self.table_options,
            feature_table_map=self.feature_table_map,
            test_table_name=self.test_table_name
        )


    def test_dynamic_emb_dump(self):
        """测试DynamicEmbDump的正确调用流程"""
        
        with patch('dynamic_emb.distributed.dump_load.find_sharded_modules') as mock_find_sharded, \
             patch(
                'dynamic_emb.distributed.key_value_table.dyn_emb_capacity', 
                side_effect=lambda table: table.capacity()
             ), \
             patch('dynamic_emb.distributed.key_value_table.dyn_emb_cols', side_effect=lambda table: table.dim()), \
             patch("dynamic_emb.distributed.key_value_table.export_batch", self.mock_export_batch):
            mock_find_sharded.return_value = [('embedding', 'embedding', self.model.embedding)]

            with patch('dynamic_emb.distributed.dump_load.get_dynamic_emb_module') as mock_get_dynamic_emb:
                mock_get_dynamic_emb.return_value = [self.model.embedding]
            
            # 调用DynamicEmbDump
            DynamicEmbDump(
                path=self.test_dir,
                model=self.model,
                optim=True,
                allow_overwrite=True
            )
            
            # 验证create_dynamicemb_table被正确调用
            self.mock_create_dynamicemb_table.assert_called_once()
                       
            # 验证export_batch被正确调用
            mock_export_batch.assert_called_once()

    
    def test_dynamic_emb_load(self):
        """测试DynamicEmbLoad的正确调用流程"""
        with patch('dynamic_emb.distributed.dump_load.find_sharded_modules') as mock_find_sharded, \
             patch('dynamic_emb.distributed.dump_load.get_dynamic_emb_module') as mock_get_dynamic_emb, \
             patch('dynamic_emb.distributed.key_value_table.dyn_emb_cols', side_effect=lambda table: table.dim()), \
             patch('dynamic_emb.distributed.key_value_table.KeyValueTable.load', self.mock_key_value_table_load):
            mock_find_sharded.return_value = [('embedding', 'embedding', self.model.embedding)]
            mock_get_dynamic_emb.return_value = [self.model.embedding]
            
             # 创建测试文件
            emb_subdir = os.path.join(self.test_dir, "embedding")
            os.makedirs(emb_subdir, exist_ok=True)
            
            opt_args_file = os.path.join(emb_subdir, "test_table_opt_args.json")
            with open(opt_args_file, "w") as f:
                f.write("{}")
            
            emb_keys_file = os.path.join(emb_subdir, "test_table_emb_keys.rank_0.world_size_1")
            with open(emb_keys_file, "wb") as f:
                f.write(b"test_keys")
            
            emb_values_file = os.path.join(emb_subdir, "test_table_emb_values.rank_0.world_size_1")
            with open(emb_values_file, "wb") as f:
                f.write(b"test_values")
            
            emb_scores_file = os.path.join(emb_subdir, "test_table_emb_scores.rank_0.world_size_1")
            with open(emb_scores_file, "wb") as f:
                f.write(b"test_scores")
            
            opt_values_file = os.path.join(emb_subdir, "test_table_emb_opt_values.rank_0.world_size_1")
            with open(opt_values_file, "wb") as f:
                f.write(b"test_opt_values")
            
            # 调用DynamicEmbLoad
            DynamicEmbLoad(
                path=self.test_dir,
                model=self.model,
                optim=True
            )
            
            # 验证调用
            self.mock_key_value_table_load.assert_called_once_with(
                opt_args_file,
                emb_keys_file,
                emb_values_file,
                emb_scores_file,
                opt_values_file,
                include_optim=True
            )
            

if __name__ == '__main__':
    unittest.main()

