#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.

import os
import logging
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from dataclasses import dataclass
import json

import pytest
import torch
import torch.nn as nn
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    EmbeddingLocation,
    PoolingMode,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import SplitTableBatchedEmbeddingBagsCodegen
from torch.optim import Adam, Adagrad, SGD, SparseAdam

import torchrec
from torchrec import JaggedTensor, KeyedJaggedTensor, PoolingType
import perf_common
from perf_common import RUN_ITERS,WARMUP_ITERS

logging.getLogger().setLevel(logging.INFO)
DEVICEID = torch.device("cuda:3")
EPOCH = 1

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True   # 确保CuDNN使用确定性算法
    torch.backends.cudnn.benchmark = False      # 关闭CuDNN自动优化

set_seed(10000)


TORCH_POOLING_MODE_TO_FBGEMM = {
    PoolingType.SUM: PoolingMode.SUM,
    PoolingType.MEAN: PoolingMode.MEAN,
    PoolingType.NONE: PoolingMode.NONE,
}

TORCH_POOLING_MODE_TO_NN = {
    PoolingType.SUM: 'sum',
    PoolingType.MEAN: 'mean',
}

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
    mutile_hots: list[int]
    batch_size: int
    pooling_mode: PoolingMode
    unique: bool
    optim: torch.optim
    feature_map: list[int] = None


class TestModel(torch.nn.Module):
    def __init__(self, weights, tables, params):
        super().__init__()
        if params.pooling_mode == PoolingType.NONE:
            collection = torch.nn.Embedding
            param_name = "embeddings"
            kwargs = dict()
        else:
            collection = torch.nn.EmbeddingBag
            param_name = "embedding_bags"
            kwargs = dict(include_last_offset=True, mode=TORCH_POOLING_MODE_TO_NN[params.pooling_mode])

        self.param_name = param_name
        self.table_names = list(map(lambda x: x.name, tables))
        self.mode = params.pooling_mode
        self.feature_map = params.feature_map

        self.name2table = nn.ModuleDict()
        for ind, config in enumerate(tables):
            self.name2table[config.name] = collection(
                num_embeddings=config.num_embeddings,
                embedding_dim=config.embedding_dim,
                sparse=False if params.optim == SGD else True,
                device=torch.device("cpu"),
                **kwargs
            )
            self.name2table[config.name].weight.data.copy_(weights[ind])

    def forward(self, jt_lst):
        output: List[torch.Tensor] = []
        if (self.mode == PoolingType.NONE):
            for ind, tid in enumerate(self.feature_map):
                output.append(self.name2table[self.table_names[tid]](jt_lst[ind].values()))
            output = torch.concat(output, dim=0)
        else:
            for ind, tid in enumerate(self.feature_map):
                output.append(self.name2table[self.table_names[tid]](jt_lst[ind].values(), jt_lst[ind].offsets()))
            output = torch.concat(output, dim=1)
        return output

    def get_table_weights(self, table_name):
        return self.name2table[table_name].weight.data

    def get_all_tables_weights(self):
        return list(map(self.get_table_weights, self.table_names))


def construct_collection_configs(weights, params):
    table_config_type = EmbeddingConfig

    features = defaultdict(list)
    for ind, tid in enumerate(params.feature_map):
        features[f"t_{tid}"].append(f"f_{ind}")

    table_configs_list, table_weights_list = [], []
    weights_offset = 0
    for table_id, (num_embeddings, embedding_dim) in enumerate(params.tables):
        table_name = f"t_{table_id}"
        table_configs = table_config_type(
            name=table_name,
            embedding_dim=embedding_dim,
            num_embeddings=num_embeddings
        )

        # 将一维的weights整理成多张二位的embedding表
        table_size = num_embeddings * embedding_dim
        table_weights = weights[weights_offset:weights_offset + table_size]
        table_weights = table_weights.reshape(num_embeddings, embedding_dim)

        table_configs_list.append(table_configs)
        table_weights_list.append(table_weights)

        weights_offset += table_size
    return table_weights_list, table_configs_list


def lookup_cpu(jt_lst, weights, params):
    collection_configs = construct_collection_configs(weights, params)
    model = TestModel(*collection_configs, params)
    model.zero_grad()
    optimizer = params.optim(model.parameters(), **OPTIMIZER_PARAM[params.optim])

    output = None
    for i in range(EPOCH):
        # forward
        output = model(jt_lst[i])

        # 将多个表的查询结果合并
        loss = torch.sum(output ** 2 / 2)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    updated_weights = list(map(lambda x: x.reshape(-1), model.get_all_tables_weights()))
    updated_weights = torch.cat(updated_weights, dim=0)
    return output, updated_weights

def lookup_gpu(indices, offsets, weights, jt_lst, params):
    torch.cuda.set_device(DEVICEID)

    weights = weights.to(DEVICEID)

    embedding_specs = [
        (num_embeddings, embedding_dim, EmbeddingLocation.DEVICE, "CUDA")
        for (num_embeddings, embedding_dim) in params.tables
    ]

    ebc_class = SplitTableBatchedEmbeddingBagsCodegen
    kwargs = dict()

    tbe = ebc_class(
        embedding_specs,
        optimizer=TORCH_OPTIMIZER_TO_FBGEMM[params.optim],
        device=torch.device(DEVICEID),
        pooling_mode=TORCH_POOLING_MODE_TO_FBGEMM[params.pooling_mode],
        feature_table_map=params.feature_map,
    )

    tbe.weights_dev = torch.nn.Parameter(weights.clone()).to(DEVICEID)

    for i in range(EPOCH):
        indice = indices[i].to(DEVICEID)
        offset = offsets[i].to(DEVICEID)
        output = tbe(indice, offset, **kwargs)
        loss = torch.sum(output ** 2 / 2)
        loss.backward()
    return output, tbe.weights_dev

def compute_gpu_performance(indices, offsets, weights, jt_lst, params):
    torch.cuda.set_device(DEVICEID)
    weights = weights.to(DEVICEID)
    embedding_specs = [
        (num_embeddings, embedding_dim, EmbeddingLocation.DEVICE, "CUDA")
        for (num_embeddings, embedding_dim) in params.tables
    ]
    ebc_class = SplitTableBatchedEmbeddingBagsCodegen
    kwargs = dict()
    tbe = ebc_class(
        embedding_specs,
        optimizer=TORCH_OPTIMIZER_TO_FBGEMM[params.optim],
        device=torch.device(DEVICEID),
        pooling_mode=TORCH_POOLING_MODE_TO_FBGEMM[params.pooling_mode],
        feature_table_map=params.feature_map,
    )

    tbe.weights_dev = torch.nn.Parameter(weights.clone()).to(DEVICEID)

    indice0 = indices[0].to(DEVICEID)
    offset0 = offsets[0].to(DEVICEID)

    torch.cuda.synchronize()

    run_iters = RUN_ITERS
    warmup_iters = WARMUP_ITERS
    fwd_output_dat = []
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
        with_modules=True,
        schedule=torch.profiler.schedule(wait=0, warmup=warmup_iters, active=run_iters, repeat=1)
    ) as prof:
        for _ in range(run_iters + warmup_iters):  # 包括等待和热身阶段
            fwd_out = tbe(indice0, offset0, **kwargs)
            fwd_output_dat.append(fwd_out)
            torch.cuda.synchronize()
            prof.step()

    fwd_perf_result = prof.key_averages().table(sort_by="cuda_time_total", row_limit=-1)
    # print("==============fwd_perf_result", fwd_perf_result)

    loss_dat = [ torch.sum(item ** 2 / 2) for item in fwd_output_dat]
    torch.cuda.synchronize()

    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
            with_modules=True,
            schedule=torch.profiler.schedule(wait=0, warmup=warmup_iters, active=run_iters, repeat=1)
    ) as prof:
        for i in range(run_iters + warmup_iters):  # 包括等待和热身阶段
            loss = loss_dat[i]
            loss.backward()
            torch.cuda.synchronize()
            prof.step()

    bwd_perf_result = prof.key_averages().table(sort_by="cuda_time_total", row_limit=-1)
    # print("==============bwd_perf_result", bwd_perf_result)

    fwd_time = perf_common.get_performance_time(run_iters, fwd_perf_result)
    bwd_time = perf_common.get_performance_time(run_iters, bwd_perf_result)

    return fwd_time, bwd_time


def create_data(params):
    total_size = sum([num_embeddings * embedding_dim for (num_embeddings, embedding_dim) in params.tables])
    indices_tests = []
    offsets_tests = []
    jt_lsts = []
    kjts = []
    for _ in range(EPOCH):
        indices_test = []
        offsets_test = []
        jt_lst = []
        for ind, tid in enumerate(params.feature_map):  # # "feature_map", [[0, 0, 1], [0, 1, 1]]
            table = params.tables[tid]  # "tables", [[(20000, 32), (40000, 32)], [(40000, 128), (80000, 128)]
            indices = torch.randint(0, table[0], (params.batch_size * params.mutile_hots[ind],)).to(torch.int64)
            indices_test.append(indices)
            offsets = torch.Tensor([params.mutile_hots[ind] for _ in range(params.batch_size)]).to(torch.int64)
            offsets_test.append(offsets)

            jt_lst.append(JaggedTensor(values=indices, lengths=offsets))

        indices_test = torch.cat(indices_test).to(torch.int64)
        offsets_test = torch.cat(offsets_test).to(torch.int64)
        offsets_test = torch.cat([torch.Tensor([0]), offsets_test]).to(torch.int64)
        offsets_test = torch.cumsum(offsets_test, dim=0)

        indices_tests.append(indices_test)
        offsets_tests.append(offsets_test)
        jt_lsts.append(jt_lst) 
        
    weights_test = torch.randn(total_size).to(torch.float32)

    return indices_tests, offsets_tests, weights_test, jt_lsts


def generate_tables(pooling_model):
    tables = []
    mutile_hots = []
    max_batch = 100
    max_tables = 10
    max_rows = 20000
    max_dims = 100
    max_offset = 100
    batches = random.randint(1, max_batch)
    table_num = random.randint(1, max_tables)
    embed_dim = random.randint(1, max_dims) * 8
    for _ in range(table_num):
        row = random.randint(1, max_rows)
        if pooling_model == PoolingType.NONE:
            col = embed_dim
        else:
            col = random.randint(1, max_dims) * 8
        tables.append((row, col))
        mutile_hots.append(random.randint(1, max_offset))
    return tables, mutile_hots, batches


def generate_unique(jt_lst, feature_map):
    unique_indices = []
    unique_inverse = []
    unique_offset = []
    start = 0
    # 合并同一个表的不同feature
    jt_values = defaultdict(list)
    for ind, tid in enumerate(feature_map):
        jt_values[tid].append(jt_lst[ind].values())

    for key in jt_values:
        jt = torch.cat(jt_values[key])
        unique_indice, inverse = torch.unique(jt, return_inverse=True)
        unique_indices.append(unique_indice)
        unique_inverse.append(inverse)
        unique_offset.extend(len(jt_values[key]) * [start])
        start += unique_indice.shape[0]
    unique_offset.extend([start])
    return unique_indices, unique_inverse, unique_offset


def execute(params):
    if params.unique and (params.optim == SGD):
        return  # 暂未适配SGD unique算子
    if params.feature_map is None:
        params.feature_map = list(range(len(params.tables)))
    indices_test, offsets_test, weights_test, jt_lst = create_data(params)

    lookup_golden, weights_golden = lookup_cpu(jt_lst, weights_test, params)
    lookup_gpu_result, weights_gpu_result = lookup_gpu(indices_test, offsets_test, weights_test, jt_lst,
                                                       params)

    total_size = sum([num_embeddings * embedding_dim for (num_embeddings, embedding_dim) in params.tables])
    lookup_gpu_result = lookup_gpu_result.detach().cpu()
    weights_gpu_result = weights_gpu_result.detach().cpu()

    logging.info("====== forward ===========")
    lookup_compare = torch.isclose(lookup_golden, lookup_gpu_result, 1e-4, 1e-4)
    print(f"lookup_compare:{lookup_compare}")
    logging.info((~lookup_compare).sum())
    logging.info(lookup_gpu_result[~lookup_compare])
    logging.info(lookup_golden[~lookup_compare])

    logging.info("====== backward ===========")
    weights_compare = torch.isclose(weights_golden, weights_gpu_result, 1e-4, 1e-4)
    print(f"weights_compare:{weights_compare}")
    logging.info((~weights_compare).sum())
    logging.info(torch.arange(total_size)[~weights_compare])
    logging.info(weights_gpu_result[~weights_compare])
    logging.info(weights_golden[~weights_compare])

    torch.cuda.synchronize()
    fwd_time, bwd_time = compute_gpu_performance(indices_test, offsets_test, weights_test, jt_lst,
                         params)

    info = {
        "tables": params.tables,
        "mutile_hots": params.mutile_hots,
        "batch_size": params.batch_size,
        "pooling_mode": params.pooling_mode,
        "unique": params.unique,
        "optim": params.optim,
        "feature_map": params.feature_map,
        "fwd_time(us)": fwd_time,
        "bwd_time(us)": bwd_time,
    }

    result_df = pd.DataFrame([info])
    file_name = f'result_split_and_back.csv'

    if not os.path.exists(file_name):
        result_df.to_csv(file_name, index=False)
    else:
        old_df = pd.read_csv(file_name)
        # 将新数据追加到现有数据中
        new_df = pd.concat([old_df, result_df], ignore_index=True)
        new_df.to_csv(file_name, index=False)

    assert (~lookup_compare).sum() / total_size < 1e-4
    assert (~weights_compare).sum() / total_size < 1e-4


@pytest.mark.parametrize("tables", [[(20000, 32), (40000, 32)], [(40000, 128), (80000, 128)]])  # (num_embeddings, embedding_dim)
@pytest.mark.parametrize("mutile_hots", [[8, 16, 100], [2, 64, 200]])
@pytest.mark.parametrize("batch_size", [8, 16, 64])
@pytest.mark.parametrize("unique", [False])
@pytest.mark.parametrize("feature_map", [[0, 0, 1], [0, 1, 1]])
@pytest.mark.parametrize("pooling_model", [PoolingType.SUM, PoolingType.MEAN, PoolingType.NONE])
@pytest.mark.parametrize("optim", [SGD, Adagrad, SparseAdam])
def test_lookup_two_tables(tables, mutile_hots, batch_size, pooling_model, unique, optim, feature_map):
    params = LookupParams(tables, mutile_hots, batch_size, pooling_model, unique, optim, feature_map)
    execute(params)

@pytest.mark.parametrize("tables", [[(10240, 1024)], [(1234, 1536)], [(1, 8)]])
@pytest.mark.parametrize("mutile_hots", [[4], [11], [69]])
@pytest.mark.parametrize("batch_size", [96, 123])
@pytest.mark.parametrize("unique", [False])
@pytest.mark.parametrize("pooling_model", [PoolingType.SUM, PoolingType.MEAN, PoolingType.NONE])
@pytest.mark.parametrize("optim", [SGD, Adagrad, SparseAdam])
def test_lookup_backward_one_table(tables, mutile_hots, batch_size, pooling_model, unique, optim):
    params = LookupParams(tables, mutile_hots, batch_size, pooling_model, unique, optim, None)
    execute(params)


@pytest.mark.parametrize("unique", [False])
@pytest.mark.parametrize("pooling_model", [PoolingType.SUM, PoolingType.MEAN, PoolingType.NONE])
@pytest.mark.parametrize("optim", [SGD, Adagrad, SparseAdam])
def test_lookup_multi_tables(pooling_model, unique, optim):
    tables, mutile_hots, batch_size = generate_tables(pooling_model)
    params = LookupParams(tables, mutile_hots, batch_size, pooling_model, unique, optim, None)
    execute(params)