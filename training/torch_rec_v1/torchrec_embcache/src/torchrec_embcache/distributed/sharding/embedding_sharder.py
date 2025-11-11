#!/usr/bin/env python3
# Copyright (c) Huawei Platforms, Inc. and affiliates.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Type,
)

import torch
from torchrec_embcache.distributed.embedding_bag import (
    EmbCacheShardedEmbeddingBagCollection,
    EmbCacheEmbeddingBagCollection,
)
from torchrec_embcache.distributed.embedding import (
    EmbCacheShardedEmbeddingCollection,
    EmbCacheEmbeddingCollection,
)

from torchrec.distributed.types import (
    ParameterSharding,
    QuantizedCommCodecs,
    ShardingEnv,
    ShardingType,
)
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.embedding import EmbeddingCollectionSharder


def _validate_sharder_params(
    cpu_device: torch.device,
    cpu_env: ShardingEnv,
    npu_device: torch.device,
    npu_env: ShardingEnv,
    fused_params: Optional[Dict[str, Any]] = None,
    qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
) -> None:
    """校验sharder参数类型"""
    if not isinstance(cpu_device, torch.device):
        raise TypeError(f"cpu_device must be torch.device, but got {type(cpu_device)}")
    if not isinstance(cpu_env, ShardingEnv):
        raise TypeError(f"cpu_env must be ShardingEnv, but got {type(cpu_env)}")
    if not isinstance(npu_device, torch.device):
        raise TypeError(f"npu_device must be torch.device, but got {type(npu_device)}")
    if not isinstance(npu_env, ShardingEnv):
        raise TypeError(f"npu_env must be ShardingEnv, but got {type(npu_env)}")
    if fused_params is not None and not isinstance(fused_params, dict):
        raise TypeError(
            f"fused_params must be dict or None, but got {type(fused_params)}"
        )
    if qcomm_codecs_registry is not None and not isinstance(
        qcomm_codecs_registry, dict
    ):
        raise TypeError(
            f"qcomm_codecs_registry must be dict or None, but got {type(qcomm_codecs_registry)}"
        )


class EmbCacheEmbeddingBagCollectionSharder(EmbeddingBagCollectionSharder):
    """
    This implementation uses non-fused `EmbCacheEmbeddingBagCollection`
    """

    def __init__(
        self,
        cpu_device: torch.device,
        cpu_env: ShardingEnv,
        npu_device: torch.device,
        npu_env: ShardingEnv,
        fused_params: Optional[Dict[str, Any]] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> None:
        # 类型校验
        _validate_sharder_params(
            cpu_device,
            cpu_env,
            npu_device,
            npu_env,
            fused_params,
            qcomm_codecs_registry,
        )

        super().__init__(
            fused_params=fused_params,
            qcomm_codecs_registry=qcomm_codecs_registry,
        )
        self._cpu_device = cpu_device
        self._cpu_env = cpu_env
        self._npu_device = npu_device
        self._npu_env = npu_env

    def shard(
        self,
        module: EmbCacheEmbeddingBagCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        module_fqn: Optional[str] = None,
    ) -> EmbCacheShardedEmbeddingBagCollection:
        return EmbCacheShardedEmbeddingBagCollection(
            module=module,
            table_name_to_parameter_sharding=params,
            fused_params=self.fused_params,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
            cpu_env=self._cpu_env,
            cpu_device=self._cpu_device,
            npu_device=self._npu_device,
            npu_env=self._npu_env,
            module_fqn=module_fqn,
        )

    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [
            ShardingType.ROW_WISE.value,
        ]

    @property
    def module_type(self) -> Type[EmbCacheEmbeddingBagCollection]:
        return EmbCacheEmbeddingBagCollection


class EmbCacheEmbeddingCollectionSharder(EmbeddingCollectionSharder):
    """
    This implementation uses non-fused `EmbCacheEmbeddingCollection`
    """

    def __init__(
        self,
        cpu_device: torch.device,
        cpu_env: ShardingEnv,
        npu_device: torch.device,
        npu_env: ShardingEnv,
        fused_params: Optional[Dict[str, Any]] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> None:
        # 类型校验
        _validate_sharder_params(
            cpu_device,
            cpu_env,
            npu_device,
            npu_env,
            fused_params,
            qcomm_codecs_registry,
        )

        super().__init__(
            fused_params=fused_params,
            qcomm_codecs_registry=qcomm_codecs_registry,
        )
        self._cpu_device = cpu_device
        self._cpu_env = cpu_env
        self._npu_device = npu_device
        self._npu_env = npu_env

    def shard(
        self,
        module: EmbCacheEmbeddingCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        module_fqn: Optional[str] = None,
    ) -> EmbCacheShardedEmbeddingCollection:
        return EmbCacheShardedEmbeddingCollection(
            module=module,
            table_name_to_parameter_sharding=params,
            fused_params=self.fused_params,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
            cpu_env=self._cpu_env,
            cpu_device=self._cpu_device,
            npu_device=self._npu_device,
            npu_env=self._npu_env,
            module_fqn=module_fqn,
        )

    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [
            ShardingType.ROW_WISE.value,
        ]

    @property
    def module_type(self) -> Type[EmbCacheEmbeddingCollection]:
        return EmbCacheEmbeddingCollection
