import pytest
import torch
from torchrec_embcache.sparse.jagged_tensor_with_timestamp import (
    JaggedTensorWithTimestamp,
    KeyedJaggedTensorWithTimestamp
)

def test_jagged_tensor_with_timestamp():
    """DT: 测试JaggedTensorWithTimestamp的基本功能"""
    
    # 创建基本的JaggedTensorWithTimestamp
    values = torch.tensor([1, 2, 3, 4, 5])
    timestamps = torch.tensor([10, 20, 30, 40, 50])
    lengths = torch.tensor([2, 3])
    offsets = torch.tensor([0, 2])
    
    # 测试正常初始化
    jt = JaggedTensorWithTimestamp(
        values=values,
        weights=None,
        lengths=lengths,
        offsets=offsets,
        timestamps=timestamps
    )
    
    assert jt.values.shape == (5,)
    assert jt.timestamps.shape == (5,)
    assert torch.equal(jt.timestamps, timestamps)
    
    # 测试不提供timestamps的情况
    jt_no_timestamp = JaggedTensorWithTimestamp(
        values=values,
        weights=None,
        lengths=lengths,
        offsets=offsets,
        timestamps=None
    )
    
    assert jt_no_timestamp.timestamps is None
    
    # 测试类型校验
    with pytest.raises(TypeError):
        JaggedTensorWithTimestamp(values="invalid", weights=None, lengths=None, offsets=None, timestamps=None)
    
    with pytest.raises(TypeError):
        JaggedTensorWithTimestamp(values=torch.tensor([1]), weights="invalid", lengths=None, offsets=None, timestamps=None)
    
    with pytest.raises(TypeError):
        JaggedTensorWithTimestamp(values=torch.tensor([1]), weights=None, lengths="invalid", offsets=None, timestamps=None)
    
    with pytest.raises(TypeError):
        JaggedTensorWithTimestamp(values=torch.tensor([1]), weights=None, lengths=None, offsets="invalid", timestamps=None)
    
    with pytest.raises(TypeError):
        JaggedTensorWithTimestamp(values=torch.tensor([1]), weights=None, lengths=None, offsets=None, timestamps="invalid")
    
    # 测试形状一致性校验
    with pytest.raises(ValueError):
        JaggedTensorWithTimestamp(
            values=torch.tensor([1, 2, 3]),
            weights=None,
            lengths=None,
            offsets=None,
            timestamps=torch.tensor([1, 2])
        )

def test_keyed_jagged_tensor_with_timestamp():
    """DT: 测试KeyedJaggedTensorWithTimestamp的基本功能"""
    
    # 创建基本的KeyedJaggedTensorWithTimestamp
    keys = ["feat1", "feat2"]
    values = torch.tensor([1, 2, 3, 4, 5])
    timestamps = torch.tensor([10, 20, 30, 40, 50])
    lengths = torch.tensor([2, 3])
    offsets = torch.tensor([0, 2])
    
    # 测试正常初始化
    kjt = KeyedJaggedTensorWithTimestamp(
        keys=keys,
        values=values,
        timestamps=timestamps,
        weights=None,
        lengths=lengths,
        offsets=offsets,
        stride=None,
        stride_per_key_per_rank=None,
        stride_per_key=None,
        length_per_key=None,
        lengths_offset_per_key=None,
        offset_per_key=None,
        index_per_key=None,
        jt_dict=None,
        inverse_indices=None,
        extra=None
    )
    
    assert len(kjt.keys) == 2
    assert kjt.values.shape == (5,)
    assert kjt.timestamps.shape == (5,)
    assert torch.equal(kjt.timestamps, timestamps)
    
    # 测试不提供timestamps的情况
    kjt_no_timestamp = KeyedJaggedTensorWithTimestamp(
        keys=keys,
        values=values,
        timestamps=None,
        weights=None,
        lengths=lengths,
        offsets=offsets,
        stride=None,
        stride_per_key_per_rank=None,
        stride_per_key=None,
        length_per_key=None,
        lengths_offset_per_key=None,
        offset_per_key=None,
        index_per_key=None,
        jt_dict=None,
        inverse_indices=None,
        extra=None
    )
    
    assert kjt_no_timestamp.timestamps is None
    
    # 测试类型校验
    with pytest.raises(TypeError):
        KeyedJaggedTensorWithTimestamp(keys="invalid", values=torch.tensor([1]), timestamps=None, weights=None, lengths=None, offsets=None)
    
    with pytest.raises(TypeError):
        KeyedJaggedTensorWithTimestamp(keys=["feat1"], values="invalid", timestamps=None, weights=None, lengths=None, offsets=None)
    
    with pytest.raises(TypeError):
        KeyedJaggedTensorWithTimestamp(keys=["feat1"], values=torch.tensor([1]), timestamps="invalid", weights=None, lengths=None, offsets=None)
    
    with pytest.raises(TypeError):
        KeyedJaggedTensorWithTimestamp(keys=["feat1"], values=torch.tensor([1]), timestamps=None, weights="invalid", lengths=None, offsets=None)
    
    with pytest.raises(TypeError):
        KeyedJaggedTensorWithTimestamp(keys=["feat1"], values=torch.tensor([1]), timestamps=None, weights=None, lengths="invalid", offsets=None)
    
    with pytest.raises(TypeError):
        KeyedJaggedTensorWithTimestamp(keys=["feat1"], values=torch.tensor([1]), timestamps=None, weights=None, lengths=None, offsets="invalid")
    
    # 测试形状一致性校验
    with pytest.raises(ValueError):
        KeyedJaggedTensorWithTimestamp(
            keys=["feat1"],
            values=torch.tensor([1, 2, 3]),
            timestamps=torch.tensor([1, 2]),
            weights=None,
            lengths=None,
            offsets=None,
            stride=None,
            stride_per_key_per_rank=None,
            stride_per_key=None,
            length_per_key=None,
            lengths_offset_per_key=None,
            offset_per_key=None,
            index_per_key=None,
            jt_dict=None,
            inverse_indices=None,
            extra=None
        )