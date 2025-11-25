import math

import torch
import torch.distributed as dist
import torch_npu
from fbgemm_gpu.split_table_batched_embeddings_ops_common import BoundsCheckMode
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    QCommsConfig,
    get_qcomm_codecs_registry,
)
from torchrec.distributed.planner import ParameterConstraints, Topology, EmbeddingShardingPlanner
from torchrec.distributed.planner.enumerators import EmbeddingEnumerator
from torchrec.distributed.planner.storage_reservations import HeuristicalStorageReservation
from torchrec.modules.embedding_configs import DATA_TYPE_NUM_BITS, ShardingType
from torchrec.torchrec.distributed.comm import get_local_size
from torchrec.types import DataType
from torchrec.modules.embedding_modules import EmbeddingConfig, EmbeddingCollection
from fbgemm_gpu.split_embedding_configs import SparseType

from dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbTableOptions,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
)
from dynamic_emb.distributed.embedding import DynamicEmbeddingCollectionSharder
from dynamic_emb.distributed.planner.enumerators import DynamicEmbeddingEnumerator
from dynamic_emb.distributed.planner.planners import DynamicEmbeddingShardingPlanner
from dynamic_emb.distributed.planner.types import DynamicEmbParameterConstraints


def get_sharder(use_dynamic_emb: bool = True):
    # set optimizer args
    learning_rate = 0.001
    beta1 = 0.9
    beta2 = 0.999
    weight_decay = 0
    eps = 0.001

    # Put args into a optimizer kwargs , which is same usage of torchrec
    optimizer_kwargs = {
        "optimizer": "adam",
        "learning_rate": learning_rate,
        "beta1": beta1,
        "beta2": beta2,
        "weight_decay": weight_decay,
        "eps": eps,
    }

    fused_params = {"output_dtype": SparseType.FP32}
    fused_params.update(optimizer_kwargs)
    fused_params["prefetch_pipeline"] = False  # whether enable prefetch for embedding lookup module

    # precision of all-to-all
    qcomm_codecs_registry = get_qcomm_codecs_registry(
        qcomms_config=QCommsConfig(
            forward_precision=CommType.FP32,
            backward_precision=CommType.FP32,
        )
    )

    if use_dynamic_emb:
        return DynamicEmbeddingCollectionSharder(
            qcomm_codecs_registry=qcomm_codecs_registry,
            fused_params=fused_params,
            use_index_dedup=False,
        )
    return EmbeddingCollectionSharder(
        qcomm_codecs_registry=qcomm_codecs_registry,
        fused_params=fused_params,
        use_index_dedup=False,
    )


def get_planner(eb_configs, use_dynamic_emb: bool = True):
    dict_const = {}
    for eb_config in eb_configs:
        dim = eb_config.embedding_dim
        tmp_type = eb_config.data_type

        embedding_type_bytes = DATA_TYPE_NUM_BITS[tmp_type] / 8
        eb_num_embeddings = eb_config.num_embeddings
        eb_num_embeddings_next_power_of_2 = 2 ** math.ceil(math.log2(eb_num_embeddings))
        total_hbm_need = embedding_type_bytes * dim * eb_num_embeddings_next_power_of_2

        if use_dynamic_emb:
            const = DynamicEmbParameterConstraints(
                sharding_types=[
                    ShardingType.ROW_WISE.value,
                ],
                enforce_hbm=True,
                bounds_check_mode=BoundsCheckMode.NONE,
                use_dynamicemb=use_dynamic_emb,
                dynamicemb_options=DynamicEmbTableOptions(
                    global_hbm_for_values=total_hbm_need,
                    initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL),
                ),
            )
        else:
            const = ParameterConstraints(
                sharding_types=[
                    ShardingType.ROW_WISE.value,
                ],
                enforce_hbm=True,
                bounds_check_mode=BoundsCheckMode.NONE,
            )
        dict_const[eb_config.name] = const

    topology = Topology(
        local_world_size=get_local_size(),
        world_size=dist.get_world_size(),
        compute_device=device.type,
        hbm_cap=60 * 1024 * 1024 * 1024,
        ddr_cap=1024 * 1024 * 1024 * 1024,
        intra_host_bw=256e9,
        inter_host_bw=50e9,
    )

    batch_size = 32
    if use_dynamic_emb:
        enumerator = DynamicEmbeddingEnumerator(
            topology=topology,
            constraints=dict_const,
        )
        sharding_options = enumerator.enumerate(ec, [eb_sharder])
        for i, sharding_option in enumerate(sharding_options):
            print(f"======== sharding_option.sharding_type: {sharding_option.sharding_type}")
            print(f"======== [shard.size for shard in sharding_option.shards]: "
                  f"{[shard.size for shard in sharding_option.shards]}")
            print(f"======== [shard.offset for shard in sharding_option.shards]: "
                  f"{[shard.offset for shard in sharding_option.shards]}")
    else:
        enumerator = EmbeddingEnumerator(
            topology=topology,
            constraints=dict_const,
            batch_size=batch_size,
        )

    if use_dynamic_emb:
        return DynamicEmbeddingShardingPlanner(
            eb_configs=eb_configs,
            topology=topology,
            constraints=dict_const,
            batch_size=batch_size,
            enumerator=enumerator,
            storage_reservation=HeuristicalStorageReservation(percentage=0.05),
            debug=True,
        )
    return EmbeddingShardingPlanner(
        topology=topology,
        constraints=dict_const,
        batch_size=batch_size,
        enumerator=enumerator,
        storage_reservation=HeuristicalStorageReservation(percentage=0.05),
        debug=True,
    )


if __name__ == "__main__":
    backend = "hccl"
    dist.init_process_group(backend=backend)

    local_rank = dist.get_rank()  # for one node
    world_size = dist.get_world_size()
    torch_npu.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    eb_configs = [
        EmbeddingConfig(
            name="user_id",
            embedding_dim=8,
            num_embeddings=8,
            feature_names=["user_id"],
            data_type=DataType.FP32,
        ),
        EmbeddingConfig(
            name="item_id",
            embedding_dim=8,
            num_embeddings=16,
            feature_names=["item_id"],
            data_type=DataType.FP32,
        ),
    ]
    ec = EmbeddingCollection(
        tables=eb_configs,
        device=torch.device("npu"),
    )

    eb_sharder = get_sharder(True)
    ori_sharder = get_sharder(False)

    eb_planner = get_planner(eb_configs, True)
    ori_planner = get_planner(eb_configs, False)

    eb_plan = eb_planner.collective_plan(
        module=ec,
        sharders=[eb_sharder],
        pg=dist.GroupMember.WORLD,
    )
    ori_plan = ori_planner.collective_plan(
        module=ec,
        sharders=[ori_sharder],
        pg=dist.GroupMember.WORLD,
    )

    # data_parallel_wrapper = DefaultDataParallelWrapper(allreduce_comm_precision="fp16")
    # eb_model = DistributedModelParallel(
    #     module=ec,
    #     device=device,
    #     sharders=[eb_sharder],
    #     plan=eb_plan,
    #     data_parallel_wrapper=data_parallel_wrapper,
    # )
    # ori_model = DistributedModelParallel(
    #     module=ec,
    #     device=device,
    #     sharders=[ori_sharder],
    #     plan=ori_plan,
    #     data_parallel_wrapper=data_parallel_wrapper,
    # )
    print("=========================== eb")
    print(eb_plan)
    print("===========================")
    print(ori_plan)
    print("=========================== ori")
