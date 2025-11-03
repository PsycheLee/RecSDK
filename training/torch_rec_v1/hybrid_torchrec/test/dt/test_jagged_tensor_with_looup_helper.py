#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from typing import Dict, List, Tuple, Optional
from torch import Tensor
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from hybrid_torchrec.sparse.jagged_tensor_with_looup_helper import KeyedJaggedTensorWithLookHelper


class TestKeyedJaggedTensorWithLookHelper:
    """Test KeyedJaggedTensorWithLookHelper class"""

    def test_keyed_jagged_tensor_with_look_helper_various_configs(self):
        """Test KeyedJaggedTensorWithLookHelper with various configurations"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        offsets = torch.tensor([0, 2, 6])
        
        # Test basic initialization
        kjtlh_basic = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        assert kjtlh_basic.keys() == keys
        assert torch.equal(kjtlh_basic.values(), values)
        assert torch.equal(kjtlh_basic.hash_indices, hash_indices)
        assert torch.equal(kjtlh_basic.unique_indices, unique_indices)
        assert torch.equal(kjtlh_basic.unique_offset, unique_offset)
        assert torch.equal(kjtlh_basic.unique_ids, unique_ids)
        assert torch.equal(kjtlh_basic.unique_inverse, unique_inverse)
        assert torch.equal(kjtlh_basic.lengths(), lengths)
        
        # Test with weights=None
        kjtlh_no_weights = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths,
            weights=None
        )
        assert kjtlh_no_weights.keys() == keys
        assert torch.equal(kjtlh_no_weights.values(), values)
        assert kjtlh_no_weights.weights_or_none() is None
        assert torch.equal(kjtlh_no_weights.lengths(), lengths)
        
        # Test with both lengths and offsets
        kjtlh_with_offsets = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths,
            offsets=offsets
        )
        assert kjtlh_with_offsets.keys() == keys
        assert torch.equal(kjtlh_with_offsets.values(), values)
        assert torch.equal(kjtlh_with_offsets.hash_indices, hash_indices)
        assert torch.equal(kjtlh_with_offsets.unique_indices, unique_indices)
        assert torch.equal(kjtlh_with_offsets.unique_offset, unique_offset)
        assert torch.equal(kjtlh_with_offsets.unique_ids, unique_ids)
        assert torch.equal(kjtlh_with_offsets.unique_inverse, unique_inverse)
        assert torch.equal(kjtlh_with_offsets.lengths(), lengths)
        assert torch.equal(kjtlh_with_offsets.offsets(), offsets)

    def test_keyed_jagged_tensor_with_look_helper_properties_and_setters(self):
        """Test KeyedJaggedTensorWithLookHelper properties and setters"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        unique_offset_host = [0, 2, 4]
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths,
            unique_offset_host=unique_offset_host
        )
        
        # Test properties
        assert torch.equal(kjtlh.hash_indices, hash_indices)
        assert torch.equal(kjtlh.unique_indices, unique_indices)
        assert torch.equal(kjtlh.unique_offset, unique_offset)
        assert torch.equal(kjtlh.unique_ids, unique_ids)
        assert torch.equal(kjtlh.unique_inverse, unique_inverse)
        assert kjtlh.unique_offset_host == unique_offset_host
        
        # Test unique_indices setter
        new_unique_indices = torch.tensor([10, 20, 30, 40])
        kjtlh.unique_indices = new_unique_indices
        assert torch.equal(kjtlh.unique_indices, new_unique_indices)
        
        # Test when unique_offset_host is None
        kjtlh_no_host = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        kjtlh_no_host._unique_offset_host = None
        unique_offset_host = kjtlh_no_host.unique_offset_host
        assert isinstance(unique_offset_host, list)

    def test_keyed_jagged_tensor_with_look_helper_operations(self):
        """Test KeyedJaggedTensorWithLookHelper operations: split and device operations"""
        keys = ["feature1", "feature2", "feature3"]
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8])
        unique_indices = torch.tensor([1, 2, 4, 5, 7, 8])
        unique_offset = torch.tensor([0, 2, 4, 6])
        unique_offset_host = [0, 2, 4, 6]
        unique_ids = torch.tensor([10, 20, 40, 50, 70, 80])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3, 4, 5, 4])
        lengths = torch.tensor([2, 3, 4])  # Each feature has different number of values
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_offset_host=unique_offset_host,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # Test split method
        segments = [1, 2]  # Split into 2 segments
        split_result = kjtlh.split(segments)
        assert len(split_result) == 2
        assert split_result[0].keys() == ["feature1"]
        assert split_result[1].keys() == ["feature2", "feature3"]
        
        # Test to method (device operations)
        moved_kjtlh = kjtlh.to(torch.device("cpu"))
        assert torch.equal(moved_kjtlh.values(), values)
        assert torch.equal(moved_kjtlh.hash_indices, hash_indices)
        assert torch.equal(moved_kjtlh.unique_indices, unique_indices)
        assert torch.equal(moved_kjtlh.unique_offset, unique_offset)
        assert torch.equal(moved_kjtlh.unique_ids, unique_ids)
        assert torch.equal(moved_kjtlh.unique_inverse, unique_inverse)
        
        # Test pin_memory method (only if CUDA is available)
        if torch.cuda.is_available():
            pinned_kjtlh = kjtlh.pin_memory()
            assert pinned_kjtlh.values().is_pinned()
            assert pinned_kjtlh.hash_indices.is_pinned()
            assert pinned_kjtlh.unique_indices.is_pinned()
            assert pinned_kjtlh.unique_offset.is_pinned()
            assert pinned_kjtlh.unique_inverse.is_pinned()

    def test_keyed_jagged_tensor_with_look_helper_edge_cases(self):
        """Test KeyedJaggedTensorWithLookHelper edge cases"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # Test split_with_segment_zero
        split_list = []
        kjtlh.split_with_segment_zero(
            keys=["feature1"],
            split_list=split_list,
            stride=2,
            stride_per_key_per_rank=[[1], [1]]
        )
        assert len(split_list) == 1
        assert isinstance(split_list[0], KeyedJaggedTensorWithLookHelper)
        
        # Test split_with_segment_equal_keys_length
        split_list = []
        kjtlh.split_with_segment_equal_keys_length(
            split_list=split_list,
            stride=2,
            stride_per_key_per_rank=[[1], [1]]
        )
        assert len(split_list) == 1
        assert isinstance(split_list[0], KeyedJaggedTensorWithLookHelper)
        assert split_list[0].keys() == keys

    def test_keyed_jagged_tensor_with_look_helper_labels_and_not_implemented(self):
        """Test KeyedJaggedTensorWithLookHelper label generation and NotImplemented methods"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # Test dist_labels method
        labels = kjtlh.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "weights" not in labels  # No weights provided
        
        # Test with weights=None
        kjtlh_with_weights = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths,
            weights=None
        )
        labels = kjtlh_with_weights.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "weights" not in labels  # weights is None, so not included
        
        # Test methods that return NotImplemented
        assert kjtlh.from_offsets_sync(
            keys=keys,
            values=values,
            offsets=torch.tensor([0, 2, 6])
        ) == NotImplemented
        
        assert kjtlh.from_lengths_sync(
            keys=keys,
            values=values,
            lengths=lengths
        ) == NotImplemented
        
        assert kjtlh.concat(['KeyedJaggedTensor']) == NotImplemented
        
        assert kjtlh.empty() == NotImplemented
        
        assert kjtlh.empty_like('KeyedJaggedTensor') == NotImplemented
        
        assert kjtlh.from_jt_dict({"feat": torch.tensor([1])}) == NotImplemented
        
        assert kjtlh.dist_init(
            keys=['feat1', 'feat2'],
            tensors=[torch.tensor([1]), torch.tensor([2])],
            variable_stride_per_key=True,
            num_workers=1,
            recat=torch.tensor([1]),
            stride_per_rank=[0]
        ) == NotImplemented
        
        assert kjtlh.permute([1, 2, 3]) == NotImplemented
        
        assert kjtlh.to_dict() == NotImplemented
        
        assert kjtlh.dist_splits([1, 2]) == NotImplemented
        
        assert kjtlh.dist_tensors() == NotImplemented

    def test_keyed_jagged_tensor_with_look_helper_record_stream(self):
        """Test KeyedJaggedTensorWithLookHelper record_stream method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        hash_indices = torch.tensor([0, 1, 2, 3])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # Test record_stream method (only if CUDA is available)
        if torch.cuda.is_available():
            stream = torch.cuda.Stream()
            # This should not raise any exceptions
            kjtlh.record_stream(stream)

    def test_keyed_jagged_tensor_with_look_helper_to_device_non_blocking(self):
        """Test KeyedJaggedTensorWithLookHelper to_device_non_blocking static method"""
        tensor = torch.tensor([1, 2, 3])
        device = torch.device("cpu")
        
        # Test with valid tensor
        result = KeyedJaggedTensorWithLookHelper.to_device_non_blocking(tensor, device, True)
        assert torch.equal(result, tensor)
        
        # Test with None tensor
        result = KeyedJaggedTensorWithLookHelper.to_device_non_blocking(None, device, True)
        assert result is None

    def test_keyed_jagged_tensor_with_look_helper_str(self):
        """Test KeyedJaggedTensorWithLookHelper __str__ method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        
        # Test with lengths
        kjtlh_with_lengths = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        str_repr = str(kjtlh_with_lengths)
        assert isinstance(str_repr, str)
        assert "KeyedJaggedTensor" in str_repr
        
        # Test with offsets
        offsets = torch.tensor([0, 2, 6])
        kjtlh_with_offsets = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            offsets=offsets
        )
        
        str_repr = str(kjtlh_with_offsets)
        assert isinstance(str_repr, str)
        assert "KeyedJaggedTensor" in str_repr
        
        # Test empty tensor
        empty_kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=[],
            values=torch.tensor([]),
            hash_indices=None,
            unique_indices=None,
            unique_offset=None,
            unique_ids=None,
            unique_inverse=None
        )
        
        str_repr = str(empty_kjtlh)
        assert isinstance(str_repr, str)
        assert "KeyedJaggedTensor()" in str_repr

    def test_keyed_jagged_tensor_with_look_helper_split_exception(self):
        """Test KeyedJaggedTensorWithLookHelper split method with exception"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_offset_host = torch.tensor([0, 2, 4])  # 添加unique_offset_host
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        # Test split with exception condition
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_offset_host=unique_offset_host,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # 测试正常split
        splits = kjtlh.split([1, 1])
        assert len(splits) == 2
        for split in splits:
            assert isinstance(split, KeyedJaggedTensorWithLookHelper)
            
    def test_keyed_jagged_tensor_with_look_helper_dist_splits(self):
        """Test KeyedJaggedTensorWithLookHelper dist_splits method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_offset_host = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_offset_host=unique_offset_host,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # Test dist_splits method
        splits = kjtlh.dist_splits([1, 1])
        assert splits is NotImplemented
        
    def test_keyed_jagged_tensor_with_look_helper_dist_tensors(self):
        """Test KeyedJaggedTensorWithLookHelper dist_tensors method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_offset_host = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
            keys=keys,
            values=values,
            hash_indices=hash_indices,
            unique_indices=unique_indices,
            unique_offset=unique_offset,
            unique_offset_host=unique_offset_host,
            unique_ids=unique_ids,
            unique_inverse=unique_inverse,
            lengths=lengths
        )
        
        # Test dist_tensors method
        tensors = kjtlh.dist_tensors()
        assert tensors is NotImplemented

def test_keyed_jagged_tensor_with_look_helper_dist_splits_and_tensors():
    """Test KeyedJaggedTensorWithLookHelper dist_splits and dist_tensors methods"""
    keys = ["feature1", "feature2"]
    values = torch.tensor([1, 2, 3, 4])
    lengths = torch.tensor([1, 1, 1, 1])
    
    kjt = KeyedJaggedTensorWithLookHelper(
        keys=keys,
        values=values,
        lengths=lengths,
    )
    
    # 测试dist_splits方法
    splits = kjt.dist_splits([1, 1])
    assert splits is NotImplemented
    
    # 测试dist_tensors方法
    tensors = kjt.dist_tensors()
    assert len(tensors) == 2
    assert torch.equal(tensors[0], lengths)
    assert torch.equal(tensors[1], values)
    
    # 测试带weights的情况
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
    kjt_with_weights = KeyedJaggedTensorWithLookHelper(
        keys=keys,
        values=values,
        lengths=lengths,
        weights=weights,
    )
    
    tensors_with_weights = kjt_with_weights.dist_tensors()
    assert len(tensors_with_weights) == 3
    assert torch.equal(tensors_with_weights[0], lengths)
    assert torch.equal(tensors_with_weights[1], values)
    assert torch.equal(tensors_with_weights[2], weights)


def test_keyed_jagged_tensor_with_look_helper_pin_memory():
    """Test KeyedJaggedTensorWithLookHelper pin_memory method"""
    keys = ["feature1", "feature2"]
    values = torch.tensor([1, 2, 3, 4])
    lengths = torch.tensor([1, 1, 1, 1])
    
    kjt = KeyedJaggedTensorWithLookHelper(
        keys=keys,
        values=values,
        lengths=lengths,
    )
    
    # 测试pin_memory方法
    kjt_pinned = kjt.pin_memory()
    assert kjt_pinned is not None
    assert isinstance(kjt_pinned, KeyedJaggedTensorWithLookHelper)
