#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

import pytest
import torch
from unittest.mock import Mock

from torchrec.distributed.types import QuantizedCommCodecs, ShardingEnv
from torchrec_embcache.distributed.sharding.embedding_sharder import (
    EmbCacheEmbeddingBagCollectionSharder,
    EmbCacheEmbeddingCollectionSharder,
    _validate_sharder_params,
)


def test_validate_sharder_params_with_valid_inputs():
    """测试_valid_sharder_params函数使用有效输入"""
    # 准备有效的输入参数
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    fused_params = {"param1": "value1"}
    qcomm_codecs_registry = {"codec1": Mock(spec=QuantizedCommCodecs)}

    # 应该不会抛出异常
    _validate_sharder_params(
        cpu_device,
        cpu_env,
        npu_device,
        npu_env,
        fused_params,
        qcomm_codecs_registry
    )


@pytest.mark.parametrize("invalid_cpu_device", [None, "cpu", 123])
def test_validate_sharder_params_with_invalid_cpu_device(invalid_cpu_device):
    """测试_valid_sharder_params函数使用无效的cpu_device参数"""
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    
    with pytest.raises(TypeError, match=r"cpu_device must be torch\.device"):
        _validate_sharder_params(
            invalid_cpu_device,
            cpu_env,
            npu_device,
            npu_env
        )


@pytest.mark.parametrize("invalid_cpu_env", [None, "cpu_env", 123])
def test_validate_sharder_params_with_invalid_cpu_env(invalid_cpu_env):
    """测试_valid_sharder_params函数使用无效的cpu_env参数"""
    cpu_device = torch.device("cpu")
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    
    with pytest.raises(TypeError, match=r"cpu_env must be ShardingEnv"):
        _validate_sharder_params(
            cpu_device,
            invalid_cpu_env,
            npu_device,
            npu_env
        )


@pytest.mark.parametrize("invalid_npu_device", [None, "npu", 123])
def test_validate_sharder_params_with_invalid_npu_device(invalid_npu_device):
    """测试_valid_sharder_params函数使用无效的npu_device参数"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_env = ShardingEnv(world_size=2, rank=0)
    
    with pytest.raises(TypeError, match=r"npu_device must be torch\.device"):
        _validate_sharder_params(
            cpu_device,
            cpu_env,
            invalid_npu_device,
            npu_env
        )


@pytest.mark.parametrize("invalid_npu_env", [None, "npu_env", 123])
def test_validate_sharder_params_with_invalid_npu_env(invalid_npu_env):
    """测试_valid_sharder_params函数使用无效的npu_env参数"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    
    with pytest.raises(TypeError, match=r"npu_env must be ShardingEnv"):
        _validate_sharder_params(
            cpu_device,
            cpu_env,
            npu_device,
            invalid_npu_env
        )


@pytest.mark.parametrize("invalid_fused_params", ["string", 123, []])
def test_validate_sharder_params_with_invalid_fused_params(invalid_fused_params):
    """测试_valid_sharder_params函数使用无效的fused_params参数"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    
    with pytest.raises(TypeError, match=r"fused_params must be dict or None"):
        _validate_sharder_params(
            cpu_device,
            cpu_env,
            npu_device,
            npu_env,
            invalid_fused_params
        )


@pytest.mark.parametrize("invalid_qcomm_codecs_registry", ["string", 123, []])
def test_validate_sharder_params_with_invalid_qcomm_codecs_registry(invalid_qcomm_codecs_registry):
    """测试_valid_sharder_params函数使用无效的qcomm_codecs_registry参数"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    
    with pytest.raises(TypeError, match=r"qcomm_codecs_registry must be dict or None"):
        _validate_sharder_params(
            cpu_device,
            cpu_env,
            npu_device,
            npu_env,
            None,
            invalid_qcomm_codecs_registry
        )


def test_emb_cache_embedding_bag_collection_sharder_init_with_valid_inputs():
    """测试EmbCacheEmbeddingBagCollectionSharder初始化使用有效输入"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    fused_params = {"param1": "value1"}
    qcomm_codecs_registry = {"codec1": Mock(spec=QuantizedCommCodecs)}
    
    # 应该不会抛出异常
    sharder = EmbCacheEmbeddingBagCollectionSharder(
        cpu_device=cpu_device,
        cpu_env=cpu_env,
        npu_device=npu_device,
        npu_env=npu_env,
        fused_params=fused_params,
        qcomm_codecs_registry=qcomm_codecs_registry
    )
    
    # 验证属性设置正确
    assert sharder._cpu_device == cpu_device
    assert sharder._cpu_env == cpu_env
    assert sharder._npu_device == npu_device
    assert sharder._npu_env == npu_env


@pytest.mark.parametrize("invalid_cpu_device", [None, "cpu", 123])
def test_emb_cache_embedding_bag_collection_sharder_init_with_invalid_cpu_device(invalid_cpu_device):
    """测试EmbCacheEmbeddingBagCollectionSharder初始化使用无效的cpu_device"""
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    
    with pytest.raises(TypeError, match=r"cpu_device must be torch\.device"):
        EmbCacheEmbeddingBagCollectionSharder(
            cpu_device=invalid_cpu_device,
            cpu_env=cpu_env,
            npu_device=npu_device,
            npu_env=npu_env
        )


def test_emb_cache_embedding_collection_sharder_init_with_valid_inputs():
    """测试EmbCacheEmbeddingCollectionSharder初始化使用有效输入"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    npu_env = ShardingEnv(world_size=2, rank=0)
    fused_params = {"param1": "value1"}
    qcomm_codecs_registry = {"codec1": Mock(spec=QuantizedCommCodecs)}
    
    # 应该不会抛出异常
    sharder = EmbCacheEmbeddingCollectionSharder(
        cpu_device=cpu_device,
        cpu_env=cpu_env,
        npu_device=npu_device,
        npu_env=npu_env,
        fused_params=fused_params,
        qcomm_codecs_registry=qcomm_codecs_registry
    )
    
    # 验证属性设置正确
    assert sharder._cpu_device == cpu_device
    assert sharder._cpu_env == cpu_env
    assert sharder._npu_device == npu_device
    assert sharder._npu_env == npu_env


@pytest.mark.parametrize("invalid_npu_env", [None, "npu_env", 123])
def test_emb_cache_embedding_collection_sharder_init_with_invalid_npu_env(invalid_npu_env):
    """测试EmbCacheEmbeddingCollectionSharder初始化使用无效的npu_env"""
    cpu_device = torch.device("cpu")
    cpu_env = ShardingEnv(world_size=2, rank=0)
    npu_device = torch.device("npu")
    
    with pytest.raises(TypeError, match=r"npu_env must be ShardingEnv"):
        EmbCacheEmbeddingCollectionSharder(
            cpu_device=cpu_device,
            cpu_env=cpu_env,
            npu_device=npu_device,
            npu_env=invalid_npu_env
        )