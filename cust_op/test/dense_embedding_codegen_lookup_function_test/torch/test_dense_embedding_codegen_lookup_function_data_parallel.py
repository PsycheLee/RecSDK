#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You not use this file except in compliance with the License.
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

import logging
import random
import sysconfig
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
from torch.optim import Adam, Adagrad, SGD, SparseAdam
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import EmbeddingLocation, PoolingMode
from fbgemm_gpu.split_table_batched_embeddings_ops_training import SplitTableBatchedEmbeddingBagsCodegen

# 配置日志格式，包含文件名、函数名和行号
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(filename)s:%(lineno)d in %(funcName)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

DEVICE_ID = "cuda:0"
EPOCH = 4

torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

TORCH_OPTIMIZER_TO_FBGEMM = {
    SparseAdam: EmbOptimType.ADAM,
    Adagrad: EmbOptimType.EXACT_ADAGRAD,
    SGD: EmbOptimType.EXACT_SGD
}

OPTIMIZER_PARAM = {
    SparseAdam: dict(lr=0.01),
    Adagrad: dict(lr=0.01, eps=1.0e-8),
    SGD: dict(lr=0.01),
}

@dataclass
class EmbeddingConfig:
    name: str
    num_embeddings: int
    embedding_dim: int

@dataclass
class LookupParams:
    tables: list[list[int]]
    batch_size: int
    optim: torch.optim

class TestModel(torch.nn.Module):
    def __init__(self, weights, tables, params):
        super().__init__()
        self.table_names = list(map(lambda x: x.name, tables))
        
        self.name2table = nn.ModuleDict()
        for ind, config in enumerate(tables):
            self.name2table[config.name] = nn.Embedding(
                num_embeddings=config.num_embeddings,
                embedding_dim=config.embedding_dim,
                sparse=False if params.optim == SGD else True,
                device=torch.device("cpu"),
            )
            self.name2table[config.name].weight.data.copy_(weights[ind])

    def forward(self, indices):
        output = []
        offset = 0
        for ind, table_name in enumerate(self.table_names):
            table = self.name2table[table_name]
            num_embeddings = table.num_embeddings
            embedding_dim = table.embedding_dim
            
            # 获取当前表的索引
            table_indices = indices[offset:offset + num_embeddings]
            offset += num_embeddings
            
            # 执行嵌入查找
            table_output = table(table_indices)
            output.append(table_output)
        
        return torch.cat(output, dim=0)

    def get_table_weights(self, table_name):
        return self.name2table[table_name].weight.data

    def get_all_tables_weights(self):
        return list(map(self.get_table_weights, self.table_names))

def construct_collection_configs(weights, params):
    table_config_type = EmbeddingConfig

    table_configs_list, table_weights_list = [], []
    weights_offset = 0
    for table_id, (num_embeddings, embedding_dim) in enumerate(params.tables):
        table_name = f"t_{table_id}"
        table_configs = table_config_type(
            name=table_name,
            embedding_dim=embedding_dim,
            num_embeddings=num_embeddings
        )

        # 将一维的weights整理成多张二维的embedding表
        table_size = num_embeddings * embedding_dim
        table_weights = weights[weights_offset:weights_offset + table_size]
        table_weights = table_weights.reshape(num_embeddings, embedding_dim)

        table_configs_list.append(table_configs)
        table_weights_list.append(table_weights)

        weights_offset += table_size
    return table_weights_list, table_configs_list

def lookup_cpu(indices_list, weights, params):
    collection_configs = construct_collection_configs(weights, params)
    model = TestModel(*collection_configs, params)
    model.zero_grad()
    optimizer = params.optim(model.parameters(), **OPTIMIZER_PARAM[params.optim])

    output = None
    for i in range(EPOCH):
        # forward
        output = model(indices_list[i])

        # 计算损失
        loss = torch.sum(output ** 2 / 2)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    updated_weights = list(map(lambda x: x.reshape(-1), model.get_all_tables_weights()))
    updated_weights = torch.cat(updated_weights, dim=0)
    return output, updated_weights

def lookup_cuda(indices_list, weights, params):
    torch.cuda.set_device(DEVICE_ID)
    weights = weights.to(DEVICE_ID)

    embedding_specs = [
        (num_embeddings, embedding_dim, EmbeddingLocation.DEVICE, 1)  # 1 represents ComputeDevice.CUDA
        for (num_embeddings, embedding_dim) in params.tables
    ]
    
    tbe = SplitTableBatchedEmbeddingBagsCodegen(
        embedding_specs,
        optimizer=TORCH_OPTIMIZER_TO_FBGEMM[params.optim],
        device=torch.device(DEVICE_ID),
        pooling_mode=PoolingMode.NONE,  # 数据并行不使用池化
    )

    tbe.weights_dev = torch.nn.Parameter(weights.clone()).to(DEVICE_ID)

    output = None
    for i in range(EPOCH):
        indices = indices_list[i].to(DEVICE_ID)
        output = tbe(indices, None)  # offset为None因为是数据并行
        loss = torch.sum(output ** 2 / 2)
        loss.backward()
        
    return output, tbe.weights_dev

def create_data(params):
    total_size = sum([num_embeddings * embedding_dim for (num_embeddings, embedding_dim) in params.tables])
    indices_tests = []
    
    for _ in range(EPOCH):
        indices_test = []
        for table in params.tables:
            num_embeddings, _ = table
            # 为每个表生成随机索引
            table_indices = torch.randint(0, num_embeddings, (params.batch_size,)).to(torch.int64)
            indices_test.append(table_indices)
        
        # 合并所有表的索引
        indices_test = torch.cat(indices_test).to(torch.int64)
        indices_tests.append(indices_test)
        
    weights_test = torch.randn(total_size).to(torch.float32)

    return indices_tests, weights_test

def execute(params):
    indices_tests, weights_test = create_data(params)

    # CPU执行
    lookup_golden, weights_golden = lookup_cpu(indices_tests, weights_test, params)
    
    # CUDA执行
    lookup_cuda_result, weights_cuda_result = lookup_cuda(indices_tests, weights_test, params)

    lookup_cuda_result = lookup_cuda_result.detach().cpu()
    weights_cuda_result = weights_cuda_result.detach().cpu()

    logger.info("====== forward ===========")
    lookup_compare = torch.isclose(lookup_golden, lookup_cuda_result, 1e-4, 1e-4)
    logger.info((~lookup_compare).sum())
    logger.info(lookup_cuda_result[~lookup_compare])
    logger.info(lookup_golden[~lookup_compare])

    logger.info("====== backward ===========")
    weights_compare = torch.isclose(weights_golden, weights_cuda_result, 1e-4, 1e-4)
    logger.info((~weights_compare).sum())
    logger.info(weights_cuda_result[~weights_compare])
    logger.info(weights_golden[~weights_compare])

    total_size = weights_test.numel()
    assert (~lookup_compare).sum() / total_size < 1e-4
    assert (~weights_compare).sum() / total_size < 1e-4

@pytest.mark.parametrize("tables", [[(1000, 32), (2000, 32)], [(4000, 128), (8000, 128)]])
@pytest.mark.parametrize("batch_size", [8, 16, 64])
@pytest.mark.parametrize("optim", [SGD, Adagrad, SparseAdam])
def test_dense_embedding_codegen_lookup_function_data_parallel(tables, batch_size, optim):
    params = LookupParams(tables, batch_size, optim)
    execute(params)