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

from hybrid_torchrec.sparse.jagged_tensor_with_looup_helper import (
    KeyedJaggedTensorWithLookHelper,
)


class TestKeyedJaggedTensorWithLookHelper:
    """Test KeyedJaggedTensorWithLookHelper class"""

    def test_keyed_jagged_tensor_with_look_helper_init(self):
        """Test KeyedJaggedTensorWithLookHelper initialization"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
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
        
        assert kjtlh.keys() == keys
        assert torch.equal(kjtlh.values(), values)
        assert torch.equal(kjtlh.hash_indices, hash_indices)
        assert torch.equal(kjtlh.unique_indices, unique_indices)
        assert torch.equal(kjtlh.unique_offset, unique_offset)
        assert torch.equal(kjtlh.unique_ids, unique_ids)
        assert torch.equal(kjtlh.unique_inverse, unique_inverse)
        assert torch.equal(kjtlh.lengths(), lengths)

    def test_keyed_jagged_tensor_with_look_helper_init_with_weights_none(self):
        """Test KeyedJaggedTensorWithLookHelper initialization with weights=None"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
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
        
        assert kjtlh.keys() == keys
        assert torch.equal(kjtlh.values(), values)
        assert torch.equal(kjtlh.hash_indices, hash_indices)
        assert torch.equal(kjtlh.unique_indices, unique_indices)
        assert torch.equal(kjtlh.unique_offset, unique_offset)
        assert torch.equal(kjtlh.unique_ids, unique_ids)
        assert torch.equal(kjtlh.unique_inverse, unique_inverse)
        assert torch.equal(kjtlh.lengths(), lengths)
        assert kjtlh.weights_or_none() is None

    def test_keyed_jagged_tensor_with_look_helper_init_with_offsets_and_lengths(self):
        """Test KeyedJaggedTensorWithLookHelper initialization with offsets and lengths"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        offsets = torch.tensor([0, 2, 6])
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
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
        
        assert kjtlh.keys() == keys
        assert torch.equal(kjtlh.values(), values)
        assert torch.equal(kjtlh.hash_indices, hash_indices)
        assert torch.equal(kjtlh.unique_indices, unique_indices)
        assert torch.equal(kjtlh.unique_offset, unique_offset)
        assert torch.equal(kjtlh.unique_ids, unique_ids)
        assert torch.equal(kjtlh.unique_inverse, unique_inverse)
        assert torch.equal(kjtlh.lengths(), lengths)
        assert torch.equal(kjtlh.offsets(), offsets)

    def test_keyed_jagged_tensor_with_look_helper_properties(self):
        """Test KeyedJaggedTensorWithLookHelper properties"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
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
        
        # Test properties
        assert torch.equal(kjtlh.hash_indices, hash_indices)
        assert torch.equal(kjtlh.unique_indices, unique_indices)
        assert torch.equal(kjtlh.unique_offset, unique_offset)
        assert torch.equal(kjtlh.unique_ids, unique_ids)
        assert torch.equal(kjtlh.unique_inverse, unique_inverse)

    def test_keyed_jagged_tensor_with_look_helper_unique_offset_host(self):
        """Test KeyedJaggedTensorWithLookHelper unique_offset_host property"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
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
        
        # Test unique_offset_host property
        unique_offset_host = kjtlh.unique_offset_host
        assert isinstance(unique_offset_host, list) or torch.is_tensor(unique_offset_host)
        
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

    def test_keyed_jagged_tensor_with_look_helper_unique_indices_setter(self):
        """Test KeyedJaggedTensorWithLookHelper unique_indices setter"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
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
        
        # Test setting unique_indices
        new_unique_indices = torch.tensor([10, 20, 30, 40])
        kjtlh.unique_indices = new_unique_indices
        assert torch.equal(kjtlh.unique_indices, new_unique_indices)

    def test_keyed_jagged_tensor_with_look_helper_split(self):
        """Test KeyedJaggedTensorWithLookHelper split method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_offset_host = [0, 2, 4]
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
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
        
        # Test splitting into segments
        # Split into 2 segments: first segment with 1 feature, second with 1 feature
        segments = [1, 1]
        split_result = kjtlh.split(segments)
        
        assert len(split_result) == 2
        assert split_result[0].keys() == ["feature1"]
        assert split_result[1].keys() == ["feature2"]

    def test_keyed_jagged_tensor_with_look_helper_split_with_segment_zero(self):
        """Test KeyedJaggedTensorWithLookHelper split_with_segment_zero method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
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

    def test_keyed_jagged_tensor_with_look_helper_split_with_segment_equal_keys_length(self):
        """Test KeyedJaggedTensorWithLookHelper split_with_segment_equal_keys_length method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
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

    def test_keyed_jagged_tensor_with_look_helper_to_device(self):
        """Test KeyedJaggedTensorWithLookHelper to method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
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
        
        # Test moving to device (CPU in this case)
        moved_kjtlh = kjtlh.to(torch.device("cpu"))
        
        assert torch.equal(moved_kjtlh.values(), values)
        assert torch.equal(moved_kjtlh.hash_indices, hash_indices)
        assert torch.equal(moved_kjtlh.unique_indices, unique_indices)
        assert torch.equal(moved_kjtlh.unique_offset, unique_offset)
        assert torch.equal(moved_kjtlh.unique_ids, unique_ids)
        assert torch.equal(moved_kjtlh.unique_inverse, unique_inverse)

    def test_keyed_jagged_tensor_with_look_helper_pin_memory(self):
        """Test KeyedJaggedTensorWithLookHelper pin_memory method"""
        if not torch.cuda.is_available():
            # Skip test if CUDA is not available
            return
            
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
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
        
        # Test pin_memory
        pinned_kjtlh = kjtlh.pin_memory()
        
        # Check that tensors are pinned
        assert pinned_kjtlh.values().is_pinned()
        assert pinned_kjtlh.hash_indices.is_pinned()
        assert pinned_kjtlh.unique_indices.is_pinned()
        assert pinned_kjtlh.unique_offset.is_pinned()
        assert pinned_kjtlh.unique_inverse.is_pinned()

    def test_keyed_jagged_tensor_with_look_helper_dist_labels(self):
        """Test KeyedJaggedTensorWithLookHelper dist_labels method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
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
        
        labels = kjtlh.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "weights" not in labels  # No weights provided

    def test_keyed_jagged_tensor_with_look_helper_dist_labels_with_weights_none(self):
        """Test KeyedJaggedTensorWithLookHelper dist_labels method with weights=None"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtlh = KeyedJaggedTensorWithLookHelper(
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
        
        labels = kjtlh.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "weights" not in labels  # weights is None, so not included

    def test_keyed_jagged_tensor_with_look_helper_not_implemented(self):
        """Test KeyedJaggedTensorWithLookHelper methods that return NotImplemented"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        hash_indices = torch.tensor([0, 1, 2, 3, 4, 5])
        unique_indices = torch.tensor([1, 2, 4, 5])
        unique_offset = torch.tensor([0, 2, 4])
        unique_ids = torch.tensor([10, 20, 40, 50])
        unique_inverse = torch.tensor([0, 1, 0, 1, 2, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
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
        
        # Test methods that return NotImplemented
        assert kjtlh.from_offsets_sync(
            keys=keys,
            values=values,
            offsets=torch.tensor([0, 2, 5, 6])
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