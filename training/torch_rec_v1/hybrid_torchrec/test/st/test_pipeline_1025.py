#!/usr/bin/env python3
# Copyright (c) Huawei Platforms, Inc. and affiliates.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import os
from typing import List
import logging
import pytest
from dataset import RandomRecDataset, Batch
from model import Model
from util import setup_logging
import torch
import torch_npu
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.optim import Adam, Adagrad, SGD, SparseAdam

from hybrid_torchrec import HashEmbeddingBagCollection, HashEmbeddingBagConfig
from hybrid_torchrec.distributed.sharding_plan import get_default_hybrid_sharders
from hybrid_torchrec.distributed.hybrid_train_pipeline import (
    HybridTrainPipelineSparseDist,
)

import torchrec
from torchrec import EmbeddingBagConfig, EmbeddingBagCollection
import torchrec.distributed
from torchrec.optim.apply_optimizer_in_backward import apply_optimizer_in_backward
from torchrec.distributed.planner import (
    EmbeddingShardingPlanner,
    Topology,
    ParameterConstraints,
)
from torchrec.distributed.types import ShardingEnv
from torchrec.optim.keyed import CombinedOptimizer

OPTIMIZER_PARAM = {
    Adam: dict(lr=0.02),
    Adagrad: dict(lr=0.02, eps=1.0e-8),
    SGD: dict(lr=0.02),
    SparseAdam: dict(lr=0.02),
}

WORLD_SIZE = 2  # 参与训练卡数
BATCH_NUM = 200  # 生成的Dataset中的Batch数
LOOP_TIMES = 200  # 执行lookup次数，不能大于Batch数

_BIG_TABLE_BS = 128
_BIG_TABLE_ID_NUM_PER_SAMPLE = 20
_BIG_TABLE_LOOKUP_LEN = 128 * 20  # 5千万的大表，单次lookup的id个数


def execute(
    rank,
    world_size,
    table_num,
    embedding_dims,
    num_embeddings,
    pool_type,
    sharding_type,
    lookup_lens,
    device,
    optim,
):
    setup_logging(rank)
    logging.info("this test %s", os.path.basename(__file__))
    # generate dateset
    dataset = RandomRecDataset(BATCH_NUM, lookup_lens, num_embeddings, table_num,
                               permute_features=False,
                               id_repeat_rate=0.2)
    dataset_loader_golden = DataLoader(
        dataset,
        batch_size=None,
        batch_sampler=None,
        pin_memory=True,
    )
    data_loader = DataLoader(
        dataset,
        batch_size=None,
        batch_sampler=None,
        pin_memory=True,
        pin_memory_device="npu",
        num_workers=1,
    )
    embedding_config = []
    for i in range(table_num):
        ebc_config = HashEmbeddingBagConfig(
            name=f"table{i}",
            embedding_dim=embedding_dims[i],
            num_embeddings=num_embeddings[i],
            feature_names=[f"feat{i}"],
            pooling=pool_type,
            init_fn=weight_init,
        )
        embedding_config.append(ebc_config)

    test_model = TestModel(rank, world_size, device)
    golden_results = test_model.cpu_golden_loss(embedding_config, dataset_loader_golden, optim)
    test_results = test_model.test_npu_loss(embedding_config, data_loader, sharding_type, optim)
    count = 0
    for golden, result in zip(golden_results, test_results):
        batch_id = count // 2
        logging.debug("")
        logging.debug(f"============rank:{rank}, batch_id:{batch_id}===============")
        logging.debug(f"rank:{rank}, batch_id:{batch_id}, result test %s", golden)
        logging.debug(f"rank:{rank}, batch_id:{batch_id}, golden test %s", result)
        assert torch.allclose(
            golden, result, rtol=1e-04, atol=1e-04
        ), f"rank:{rank}, batch_id:{batch_id}, golden and result is not closed"


def weight_init(param: torch.nn.Parameter):
    if len(param.shape) != 2:
        return
    torch.manual_seed(param.shape[1])
    result = torch.randn((1, param.shape[1])).repeat(param.shape[0], 1)
    param.data.copy_(result)


class TestModel:
    def __init__(self, rank, world_size, device):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.pg_method = "hccl" if device == "npu" else "gloo"
        if device == "npu":
            torch_npu.npu.set_device(rank)
        self.setup(rank=rank, world_size=world_size)

    @staticmethod
    def cpu_golden_loss(
        embedding_config: List[EmbeddingBagConfig], dataloader: DataLoader[Batch], optim
    ):
        ebc = EmbeddingBagCollection(device="cpu", tables=embedding_config)
        num_features = sum([c.num_features() for c in embedding_config])

        if optim == Adam:
            optim = SparseAdam
            # 注: Rec SDK Torch中Adam优化器融合算子使用的更新算法和SparseAdam算法对应，和torch原生Adam更新算法有差异
            # 因此cpu侧需使用SparseAdam优化器进行更新,需将torch.nn.Embedding对象的sparse字段更新为True
            for config in embedding_config:
                ebc.embedding_bags[config.name].sparse = True

        ebc = Model(ebc, num_features)
        pg = dist.new_group(backend="gloo")
        model = DDP(ebc, device_ids=None, process_group=pg)
        opt = optim(ebc.parameters(), **OPTIMIZER_PARAM[optim])
        results = []
        batch: Batch
        iter_ = iter(dataloader)
        for _ in range(LOOP_TIMES):
            batch = next(iter_)
            opt.zero_grad()
            loss, output = model(batch)
            results.append(loss.detach().cpu())
            results.append(output.detach().cpu())
            loss.backward()
            opt.step()
        return results

    def setup(self, rank: int, world_size: int):
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "6000"
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        dist.init_process_group(self.pg_method, rank=rank, world_size=world_size)
        os.environ["LOCAL_RANK"] = f"{rank}"

    def test_npu_loss(
        self,
        embedding_config: List[EmbeddingBagConfig],
        dataloader: DataLoader[Batch],
        sharding_type: str,
        optim,
    ):
        rank, world_size = self.rank, self.world_size
        host_gp = dist.new_group(backend="gloo")
        host_env = ShardingEnv(world_size=world_size, rank=rank, pg=host_gp)

        table_num = len(embedding_config)
        ebc = HashEmbeddingBagCollection(device=self.device, tables=embedding_config)
        num_features = sum([c.num_features() for c in embedding_config])
        ebc = Model(ebc, num_features)
        apply_optimizer_in_backward(
            optimizer_class=optim,
            params=ebc.parameters(),
            optimizer_kwargs=OPTIMIZER_PARAM[optim],
        )
        # shard constraints
        constrains = {
            f"table{i}": ParameterConstraints(
                sharding_types=[sharding_type], compute_kernels=["fused"]
            )
            for i in range(table_num)
        }
        planner = EmbeddingShardingPlanner(
            topology=Topology(world_size=self.world_size, compute_device=self.device),
            constraints=constrains,
        )
        plan = planner.collective_plan(
            ebc, get_default_hybrid_sharders(host_env), dist.GroupMember.WORLD
        )
        if self.rank == 0:
            logging.debug(plan)

        ddp_model = torchrec.distributed.DistributedModelParallel(
            ebc,
            sharders=get_default_hybrid_sharders(host_env),
            device=torch.device(self.device),
            plan=plan,
        )
        logging.debug(ddp_model)
        # Optimizer
        optimizer = CombinedOptimizer([ddp_model.fused_optimizer])
        results = []
        iter_ = iter(dataloader)
        ddp_model.train()
        pipe = HybridTrainPipelineSparseDist(
            ddp_model,
            optimizer=optimizer,
            device=torch.device(self.device),
            return_loss=True,
        )
        for _ in range(LOOP_TIMES):
            out, loss = pipe.progress(iter_)
            results.append(loss.detach().cpu())
            results.append(out.detach().cpu())

        return results


@pytest.mark.parametrize("table_num", [2])
@pytest.mark.parametrize("embedding_dims", [[32, 64, 128]])
@pytest.mark.parametrize("num_embeddings", [[40000, 4000, 50000000]])
@pytest.mark.parametrize("pool_type", [torchrec.PoolingType.MEAN])
@pytest.mark.parametrize("sharding_type", ["row_wise"])
@pytest.mark.parametrize("lookup_lens", [[100, 20, _BIG_TABLE_LOOKUP_LEN]])  # 一次lookup中，KJT内每个表key(表)对应的id个数
@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize("optim", [Adam])  # 注: Rec SDK Torch中Adam优化器融合算子使用的更新算法和SparseAdam算法对应，和torch原生Adam更新算法有差异
def test_hybrid_pipeline_hash_embedding_bag(
    table_num,
    embedding_dims,
    num_embeddings,
    pool_type,
    sharding_type,
    lookup_lens,
    device,
    optim,
):
    mp.spawn(
        execute,
        args=(
            WORLD_SIZE,
            table_num,
            embedding_dims,
            num_embeddings,
            pool_type,
            sharding_type,
            lookup_lens,
            device,
            optim,
        ),
        nprocs=WORLD_SIZE,
        join=True,
    )


if __name__ == '__main__':
    look_up_lens = [100, 20, _BIG_TABLE_LOOKUP_LEN]
    # 注: Rec SDK Torch中Adam优化器融合算子使用的更新算法和SparseAdam算法对应，和torch原生Adam更新算法有差异
    optimizer_class = Adam
    test_hybrid_pipeline_hash_embedding_bag(
        2, [32, 64, 128], [40000, 4000, 50000000], torchrec.PoolingType.MEAN,
        "row_wise", look_up_lens, "npu", optimizer_class
    )
