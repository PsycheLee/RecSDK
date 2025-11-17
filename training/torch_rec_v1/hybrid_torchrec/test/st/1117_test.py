import os
import random
from dataclasses import dataclass
from typing import Iterator

import torch_npu
from torch.utils.data import IterableDataset, DataLoader
from torchrec import Pipelineable
from torchrec.optim import CombinedOptimizer

import hybrid_torchrec
import torch
import torch.distributed as dist
import torchrec

from hybrid_torchrec.distributed import HybridTrainPipelineSparseDist
from hybrid_torchrec.distributed.sharding_plan import get_default_hybrid_sharders
from torchrec.distributed.planner import (
    EmbeddingShardingPlanner,
    ParameterConstraints,
    Topology,
)
from torchrec.distributed.types import ShardingEnv
from torchrec.optim.apply_optimizer_in_backward import apply_optimizer_in_backward
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor


@dataclass
class Batch(Pipelineable):
    sparse_features: KeyedJaggedTensor
    labels: torch.Tensor

    def __init__(self, sparse_features, labels) -> None:
        self.sparse_features = sparse_features
        self.labels = labels

    def to(self, device: torch.device, non_blocking: bool = False) -> "Batch":
        return Batch(
            sparse_features=self.sparse_features.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
        )

    def record_stream(self, stream: torch_npu.npu.streams.Stream) -> None:
        self.sparse_features.record_stream(stream)
        self.labels.record_stream(stream)

    def pin_memory(self) -> "Batch":
        return Batch(
            sparse_features=self.sparse_features.pin_memory(),
            labels=self.labels.pin_memory(),
        )


class RandomRecDataset(IterableDataset[Batch]):
    def __init__(self, batch_num, lookup_lens, num_embeddings, table_num, index_data=None):
        super().__init__()
        self.index = 0
        self.lookup_lens = lookup_lens
        self.num_embeddings = num_embeddings
        self.table_num = table_num
        self.batch_num = batch_num
        self.index_data = index_data
        torch.manual_seed(1)
        self.data = [self.generate_one_batch() for _ in range(batch_num)]

    def __iter__(self) -> Iterator[Batch]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def generate_one_batch(self) -> Batch:
        input_dict = {}
        feature_len = len(self.num_embeddings)
        for ind in range(feature_len):
            name = f"product{ind}"
            id_range = self.num_embeddings[ind]
            if self.index_data:
                ids = self.index_data.clone()
            else:
                ids = torch.randint(0, id_range, (self.lookup_lens,))
            lengths = torch.ones(self.lookup_lens).long()
            input_dict[name] = JaggedTensor(values=ids, lengths=lengths)
        kjt_tensor = KeyedJaggedTensor.from_jt_dict(input_dict)
        label = torch.randint(0, 2, (self.lookup_lens,))
        return Batch(kjt_tensor, label)



local_rank = int(os.environ.get("LOCAL_RANK"))
world_size = int(os.environ.get("WORLD_SIZE"))
rank = int(os.environ.get("RANK", 0))
device = torch.device(f"npu:{local_rank}")
torch.npu.set_device(local_rank)
print("local_rank: ", local_rank, "world_size: ", world_size, "rank: ", rank)


# 初始化分布式进程组
dist.init_process_group("hccl", rank=rank, world_size=world_size)
host_gp = dist.new_group(backend="gloo")
host_env = ShardingEnv(world_size=world_size, rank=rank, pg=host_gp)

ebc = hybrid_torchrec.HashEmbeddingBagCollection(
    device=device,
    tables=[
        hybrid_torchrec.HashEmbeddingBagConfig(
            name="product_table",
            embedding_dim=8,
            num_embeddings=4,
            feature_names=["product"],
            pooling=torchrec.PoolingType.SUM,
        )
    ],
)

apply_optimizer_in_backward(
    optimizer_class=torch.optim.Adam,
    params=ebc.parameters(),
    optimizer_kwargs=dict(lr=0.02),
)

constrans = {
    f"table{i}": ParameterConstraints(sharding_types=["row_wise"], compute_kernels=["fused"]) for i in range(1)
}
planner = EmbeddingShardingPlanner(
    topology=Topology(world_size=world_size, compute_device="npu"),
    constraints=constrans,
)
plan = planner.collective_plan(ebc, get_default_hybrid_sharders(host_env), dist.GroupMember.WORLD)

ddp_ebc = torchrec.distributed.DistributedModelParallel(
    ebc,
    sharders=get_default_hybrid_sharders(host_env),
    device=torch.device("npu"),
    plan=plan,
)


l = [4096, 666, 334, 9999, 4096, 666]
random.shuffle(l)
print(f"shuffle rank {rank}: ", l)
#
# kjt = KeyedJaggedTensor.from_jt_dict(
#     {
#         "product": JaggedTensor(
#             values=torch.tensor(l, device=device), lengths=torch.tensor([1, 1, 1, 1, 1, 1], device=device)
#         )
#     }
# )

batch_num = 1

dataset = RandomRecDataset(batch_num, len(l), 4, 1)
data_loader = DataLoader(
        dataset,
        batch_size=None,
        batch_sampler=None,
        pin_memory=True,
        pin_memory_device="npu",
        num_workers=1,
    )

optimizer = CombinedOptimizer([ddp_ebc.fused_optimizer])
results = []
iter_ = iter(data_loader)
ddp_ebc.train()
pipe = HybridTrainPipelineSparseDist(
    ddp_ebc,
    optimizer=optimizer,
    device=device,
    return_loss=True,
)
for _ in range(batch_num):
    out, loss = pipe.progress(iter_)
    results.append(loss.detach().cpu())
    results.append(out.detach().cpu())


# print(f"Call EmbeddingBagCollection Forward rnak {rank}:\n{ebc(kjt)['product']}")

print(f"Call ddp EmbeddingBagCollection Forward rnak {rank}:\n{results}")


# torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=56789 test.py
