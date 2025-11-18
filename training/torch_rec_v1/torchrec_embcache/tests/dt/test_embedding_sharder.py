#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

import pytest
import torch
import torch.distributed as dist
from unittest.mock import Mock

from torchrec.distributed.types import ShardingEnv, QuantizedCommCodecs
from torchrec_embcache.distributed.sharding.embedding_sharder import (
    _validate_sharder_params,
    EmbCacheEmbeddingBagCollectionSharder,
    EmbCacheEmbeddingCollectionSharder,
    SharderParams
)


class TestSharderData:
    @staticmethod
    def get_valid_params():
        # 实际创建ProcessGroup对象
        if not dist.is_initialized():
            # 初始化分布式环境（如果尚未初始化）
            try:
                dist.init_process_group(backend="gloo", rank=0, world_size=1)
            except RuntimeError:
                # 如果无法初始化，创建一个fake的ProcessGroup对象
                class FakeProcessGroup:
                    def _get_backend_name(self):
                        return "gloo"
                
                pg = FakeProcessGroup()
        else:
            pg = dist.group.WORLD
            
        return SharderParams(
            cpu_device=torch.device("cpu"),
            cpu_env=ShardingEnv(world_size=2, rank=0, pg=pg),
            npu_device=torch.device("npu"),
            npu_env=ShardingEnv(world_size=2, rank=0, pg=pg),
            fused_params={"param1": "value1"},
            qcomm_codecs_registry={"codec1": Mock(spec=QuantizedCommCodecs)}
        )


def test_validate_sharder_params_with_valid_inputs():
    params = TestSharderData.get_valid_params()
    _validate_sharder_params(params)


@pytest.mark.parametrize("field_name,invalid_value,error_pattern", [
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
def test_validate_sharder_params_invalid_params(field_name, invalid_value, error_pattern):
    # 实际创建ProcessGroup对象
    class FakeProcessGroup:
        def _get_backend_name(self):
            return "gloo"
    
    pg = FakeProcessGroup()
    
    params_dict = {
        "cpu_device": torch.device("cpu"),
        "cpu_env": ShardingEnv(world_size=2, rank=0, pg=pg),
        "npu_device": torch.device("npu"),
        "npu_env": ShardingEnv(world_size=2, rank=0, pg=pg),
        "fused_params": {"param1": "value1"},
        "qcomm_codecs_registry": {"codec1": Mock(spec=QuantizedCommCodecs)}
    }
    
    # 替换特定字段为无效值
    params_dict[field_name] = invalid_value
    params = SharderParams(**params_dict)
    
    with pytest.raises(TypeError, match=error_pattern):
        _validate_sharder_params(params)


@pytest.mark.parametrize("invalid_fused_params", ["string", 123, []])
def test_validate_sharder_params_invalid_fused_params(invalid_fused_params):
    try:
        params = TestSharderData.get_valid_params()._replace(fused_params=invalid_fused_params)
        
        with pytest.raises(TypeError, match=r"fused_params must be dict or None, but got .*"):
            _validate_sharder_params(params)
    except RuntimeError:
        pytest.skip("Distributed environment not available")


@pytest.mark.parametrize("invalid_qcomm_codecs_registry", ["string", 123, []])
def test_validate_sharder_params_invalid_qcomm_codecs_registry(invalid_qcomm_codecs_registry):
    try:
        params = TestSharderData.get_valid_params()._replace(qcomm_codecs_registry=invalid_qcomm_codecs_registry)
        
        with pytest.raises(TypeError, match=r"qcomm_codecs_registry must be dict or None, but got .*"):
            _validate_sharder_params(params)
    except RuntimeError:
        pytest.skip("Distributed environment not available")


@pytest.mark.parametrize("sharder_class", [
    EmbCacheEmbeddingBagCollectionSharder,
    EmbCacheEmbeddingCollectionSharder
])
def test_emb_cache_sharders_with_valid_inputs(sharder_class):
    try:
        params = TestSharderData.get_valid_params()
        # 使用patch模拟torch_npu模块
        sharder = sharder_class(
            cpu_device=params.cpu_device,
            cpu_env=params.cpu_env,
            npu_device=params.npu_device,
            npu_env=params.npu_env,
            fused_params=params.fused_params,
            qcomm_codecs_registry=params.qcomm_codecs_registry
        )
        
        assert sharder._cpu_device == params.cpu_device
        assert sharder._npu_device == params.npu_device
    except RuntimeError:
        pytest.skip("Distributed environment not available")


@pytest.mark.parametrize("sharder_class,param_name,invalid_value,error_pattern", [
    (EmbCacheEmbeddingBagCollectionSharder, "cpu_device", None, r"cpu_device must be torch\.device"),
    (EmbCacheEmbeddingCollectionSharder, "npu_env", None, r"npu_env must be ShardingEnv"),
])
def test_emb_cache_sharders_invalid_params(sharder_class, param_name, invalid_value, error_pattern):
    try:
        params = TestSharderData.get_valid_params()
        
        # 构建参数字典
        kwargs = {
            "cpu_device": params.cpu_device,
            "cpu_env": params.cpu_env,
            "npu_device": params.npu_device,
            "npu_env": params.npu_env,
            "fused_params": params.fused_params,
            "qcomm_codecs_registry": params.qcomm_codecs_registry
        }
        
        # 替换特定参数为无效值
        kwargs[param_name] = invalid_value
        
        with pytest.raises(TypeError, match=error_pattern):
            sharder_class(**kwargs)
    except RuntimeError:
        pytest.skip("Distributed environment not available")