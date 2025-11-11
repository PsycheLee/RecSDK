#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

import pytest
import torch
from unittest.mock import Mock

from torchrec.distributed.types import ShardingEnv, QuantizedCommCodecs
from torchrec_embcache.distributed.sharding.embedding_sharder import (
    _validate_sharder_params,
    EmbCacheEmbeddingBagCollectionSharder,
    EmbCacheEmbeddingCollectionSharder
)


class TestSharderData:
    @staticmethod
    def get_valid_params():
        return {
            "cpu_device": torch.device("cpu"),
            "cpu_env": ShardingEnv(world_size=2, rank=0),
            "npu_device": torch.device("npu"),
            "npu_env": ShardingEnv(world_size=2, rank=0),
            "fused_params": {"param1": "value1"},
            "qcomm_codecs_registry": {"codec1": Mock(spec=QuantizedCommCodecs)}
        }


def test_validate_sharder_params_with_valid_inputs():
    params = TestSharderData.get_valid_params()
    _validate_sharder_params(**params)


@pytest.mark.parametrize("param_name,invalid_value,error_pattern", [
    ("cpu_device", None, r"cpu_device must be torch\.device"),
    ("cpu_device", "cpu", r"cpu_device must be torch\.device"),
    ("cpu_device", 123, r"cpu_device must be torch\.device"),
    ("cpu_env", None, r"cpu_env must be ShardingEnv"),
    ("cpu_env", "cpu_env", r"cpu_env must be ShardingEnv"),
    ("cpu_env", 123, r"cpu_env must be ShardingEnv"),
    ("npu_device", None, r"npu_device must be torch\.device"),
    ("npu_device", "npu", r"npu_device must be torch\.device"),
    ("npu_device", 123, r"npu_device must be torch\.device"),
    ("npu_env", None, r"npu_env must be ShardingEnv"),
    ("npu_env", "npu_env", r"npu_env must be ShardingEnv"),
    ("npu_env", 123, r"npu_env must be ShardingEnv"),
])
def test_validate_sharder_params_invalid_params(param_name, invalid_value, error_pattern):
    params = TestSharderData.get_valid_params()
    params[param_name] = invalid_value
    
    with pytest.raises(TypeError, match=error_pattern):
        _validate_sharder_params(**params)


@pytest.mark.parametrize("invalid_fused_params", ["string", 123, []])
def test_validate_sharder_params_invalid_fused_params(invalid_fused_params):
    params = TestSharderData.get_valid_params()
    params["fused_params"] = invalid_fused_params
    
    with pytest.raises(TypeError, match=r"fused_params must be dict or None"):
        _validate_sharder_params(**params)


@pytest.mark.parametrize("invalid_qcomm_codecs_registry", ["string", 123, []])
def test_validate_sharder_params_invalid_qcomm_codecs_registry(invalid_qcomm_codecs_registry):
    params = TestSharderData.get_valid_params()
    params["qcomm_codecs_registry"] = invalid_qcomm_codecs_registry
    
    with pytest.raises(TypeError, match=r"qcomm_codecs_registry must be dict or None"):
        _validate_sharder_params(**params)


@pytest.mark.parametrize("sharder_class", [
    EmbCacheEmbeddingBagCollectionSharder,
    EmbCacheEmbeddingCollectionSharder
])
def test_emb_cache_sharders_with_valid_inputs(sharder_class):
    params = TestSharderData.get_valid_params()
    sharder = sharder_class(**params)
    
    assert sharder._cpu_device == params["cpu_device"]
    assert sharder._npu_device == params["npu_device"]


@pytest.mark.parametrize("sharder_class,param_name,invalid_value,error_pattern", [
    (EmbCacheEmbeddingBagCollectionSharder, "cpu_device", None, r"cpu_device must be torch\.device"),
    (EmbCacheEmbeddingCollectionSharder, "npu_env", None, r"npu_env must be ShardingEnv"),
])
def test_emb_cache_sharders_invalid_params(sharder_class, param_name, invalid_value, error_pattern):
    params = TestSharderData.get_valid_params()
    params[param_name] = invalid_value
    
    with pytest.raises(TypeError, match=error_pattern):
        sharder_class(**params)
