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

from hybrid_torchrec.sparse.extended_jagged_tensor import (
    ExtendedJaggedTensor,
    KeyedExtendedJaggedTensor,
)


class TestExtendedJaggedTensor:
    """Test ExtendedJaggedTensor class"""

    def test_extended_jagged_tensor_init(self):
        """Test ExtendedJaggedTensor initialization"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
        ejt = ExtendedJaggedTensor(values=values, extra=extra, lengths=lengths)
        
        assert torch.equal(ejt.values(), values)
        assert torch.equal(ejt.extra, extra)
        assert torch.equal(ejt.lengths(), lengths)

    def test_extended_jagged_tensor_with_weights(self):
        """Test ExtendedJaggedTensor with weights"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        lengths = torch.tensor([2, 0, 3, 1])
        
        ejt = ExtendedJaggedTensor(values=values, extra=extra, weights=weights, lengths=lengths)
        
        assert torch.equal(ejt.values(), values)
        assert torch.equal(ejt.extra, extra)
        assert torch.equal(ejt.weights(), weights)
        assert torch.equal(ejt.lengths(), lengths)

    def test_extended_jagged_tensor_with_offsets(self):
        """Test ExtendedJaggedTensor with offsets"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        offsets = torch.tensor([0, 2, 2, 5, 6])
        
        ejt = ExtendedJaggedTensor(values=values, extra=extra, offsets=offsets)
        
        assert torch.equal(ejt.values(), values)
        assert torch.equal(ejt.extra, extra)
        assert torch.equal(ejt.offsets(), offsets)
        assert torch.equal(ejt.lengths(), torch.tensor([2, 0, 3, 1]))


class TestKeyedExtendedJaggedTensor:
    """Test KeyedExtendedJaggedTensor class"""

    def test_keyed_extended_jagged_tensor_init(self):
        """Test KeyedExtendedJaggedTensor initialization"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        assert kejt.keys() == keys
        assert torch.equal(kejt.values(), values)
        assert torch.equal(kejt.extra, extra)
        assert torch.equal(kejt.lengths(), lengths)

    def test_keyed_extended_jagged_tensor_field_tensors(self):
        """Test KeyedExtendedJaggedTensor with field tensors"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys,
            values=values,
            extra=extra,
            lengths=lengths,
            field_tensors={"_counts": extra}
        )
        
        assert kejt.keys() == keys
        assert torch.equal(kejt.values(), values)
        assert torch.equal(kejt.extra, extra)
        assert hasattr(kejt, "_counts")
        assert torch.equal(kejt._counts, extra)

    def test_keyed_extended_jagged_tensor_invalid_field_tensors(self):
        """Test KeyedExtendedJaggedTensor with invalid field tensors"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
        # Should raise ValueError for mismatched field name
        with pytest.raises(ValueError):
            KeyedExtendedJaggedTensor(
                keys=keys,
                values=values,
                extra=extra,
                lengths=lengths,
                field_tensors={"invalid_field": extra}
            )

    def test_keyed_extended_jagged_tensor_mismatched_sizes(self):
        """Test KeyedExtendedJaggedTensor with mismatched tensor sizes"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2])  # Mismatched size
        lengths = torch.tensor([2, 0, 3, 1])
        
        # Should raise ValueError for mismatched sizes
        with pytest.raises(ValueError):
            KeyedExtendedJaggedTensor(
                keys=keys,
                values=values,
                extra=extra,
                lengths=lengths,
                field_tensors={"_counts": extra}
            )

    def test_keyed_extended_jagged_tensor_split_extend(self):
        """Test KeyedExtendedJaggedTensor split_extend method"""
        keys = ["feature1", "feature2", "feature3"]
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        extra = torch.tensor([1, 1, 2, 2, 3, 3, 4, 4, 4])
        lengths = torch.tensor([2, 2, 3, 1, 1])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        # Test splitting into segments
        segments = [1, 2]
        split_result = kejt.split_extend(segments, KeyedExtendedJaggedTensor)
        
        assert len(split_result) == 2
        assert split_result[0].keys() == ["feature1"]
        assert split_result[1].keys() == ["feature2", "feature3"]
        
        # Test empty segment
        segments = [0, 3]
        split_result = kejt.split_extend(segments, KeyedExtendedJaggedTensor)
        
        assert len(split_result) == 2
        assert split_result[0].keys() == []
        assert split_result[1].keys() == keys

    def test_keyed_extended_jagged_tensor_permute_extend(self):
        """Test KeyedExtendedJaggedTensor permute_extend method"""
        keys = ["feature1", "feature2", "feature3"]
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        extra = torch.tensor([1, 1, 2, 2, 3, 3, 4, 4, 4])
        lengths = torch.tensor([2, 2, 3, 1, 1])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        # Test permutation
        indices = [2, 0, 1]
        permuted_kejt = kejt.permute_extend(
            indices, None, KeyedExtendedJaggedTensor
        )
        
        assert permuted_kejt.keys() == ["feature3", "feature1", "feature2"]
        assert permuted_kejt.length_per_key() == [1, 2, 2]  # Based on original lengths

    def test_keyed_extended_jagged_tensor_pin_memory_extend(self):
        """Test KeyedExtendedJaggedTensor pin_memory_extend method"""
        if not torch.cuda.is_available():
            # Skip test if CUDA is not available
            return
            
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        # Test pin_memory
        pinned_kejt = kejt.pin_memory_extend(KeyedExtendedJaggedTensor)
        
        # Check that tensors are pinned
        assert pinned_kejt.values().is_pinned()
        assert pinned_kejt.extra.is_pinned()
        assert pinned_kejt.lengths().is_pinned()

    def test_keyed_extended_jagged_tensor_construct_from_jt_dict(self):
        """Test KeyedExtendedJaggedTensor _construct_from_jt_dict method"""
        from torchrec.sparse.jagged_tensor import JaggedTensor
        
        # Create mock JT dict
        jt_dict = {}
        keys = ["feature1", "feature2"]
        values_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7])]
        extra_list = [torch.tensor([1, 1, 2]), torch.tensor([2, 3, 3, 4])]
        lengths_list = [torch.tensor([2, 1]), torch.tensor([2, 2])]
        
        for i, key in enumerate(keys):
            jt = JaggedTensor(
                values=values_list[i],
                lengths=lengths_list[i]
            )
            jt_dict[key] = jt
            
        # Create a dummy instance to access _construct_from_jt_dict
        dummy_kejt = KeyedExtendedJaggedTensor(
            keys=[],
            values=torch.tensor([]),
            extra=None
        )
        
        # Mock extra field getter
        def extra_field_getter(jt):
            # In a real implementation, this would extract the extra field from the JT
            # For testing purposes, we'll just return None
            return None
            
        # Test construction from JT dict
        constructed_kejt = dummy_kejt._construct_from_jt_dict(
            jt_dict, KeyedExtendedJaggedTensor, extra_field_getter
        )
        
        assert constructed_kejt.keys() == keys
        assert torch.equal(constructed_kejt.values(), torch.cat(values_list))
        assert constructed_kejt.lengths().numel() > 0