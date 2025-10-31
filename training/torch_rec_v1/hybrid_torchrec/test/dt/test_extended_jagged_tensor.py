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

    def test_extended_jagged_tensor_various_configs(self):
        """Test ExtendedJaggedTensor with various configurations"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        offsets = torch.tensor([0, 2, 2, 5, 6])
        
        # Test basic initialization
        ejt_basic = ExtendedJaggedTensor(values=values, extra=extra, lengths=lengths)
        assert torch.equal(ejt_basic.values(), values)
        assert torch.equal(ejt_basic.extra, extra)
        assert torch.equal(ejt_basic.lengths(), lengths)
        
        # Test with weights=None
        ejt_no_weights = ExtendedJaggedTensor(values=values, extra=extra, weights=None, lengths=lengths)
        assert torch.equal(ejt_no_weights.values(), values)
        assert torch.equal(ejt_no_weights.lengths(), lengths)
        
        # Test with both lengths and offsets
        ejt_with_offsets = ExtendedJaggedTensor(values=values, extra=extra, lengths=lengths, offsets=offsets)
        assert torch.equal(ejt_with_offsets.values(), values)
        assert torch.equal(ejt_with_offsets.extra, extra)
        assert torch.equal(ejt_with_offsets.lengths(), lengths)
        assert torch.equal(ejt_with_offsets.offsets(), offsets)

    def test_extended_jagged_tensor_field_validation(self):
        """Test ExtendedJaggedTensor field validation"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 0, 3, 1])
        
        # Test with mismatched field tensor size
        with pytest.raises(ValueError, match="Field '_extra' size must match values size"):
            ExtendedJaggedTensor(
                values=values,
                extra=extra,
                lengths=lengths,
                field_tensors={"_extra": torch.tensor([1, 2])}  # Wrong size
            )


class TestKeyedExtendedJaggedTensor:
    """Test KeyedExtendedJaggedTensor class"""

    def test_keyed_extended_jagged_tensor_various_configs(self):
        """Test KeyedExtendedJaggedTensor with various configurations"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        offsets = torch.tensor([0, 2, 6])
        
        # Test basic initialization
        kejt_basic = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        assert kejt_basic.keys() == keys
        assert torch.equal(kejt_basic.values(), values)
        assert torch.equal(kejt_basic.extra, extra)
        assert torch.equal(kejt_basic.lengths(), lengths)
        
        # Test with weights=None
        kejt_no_weights = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, weights=None, lengths=lengths
        )
        assert kejt_no_weights.keys() == keys
        assert torch.equal(kejt_no_weights.values(), values)
        assert kejt_no_weights.weights_or_none() is None
        assert torch.equal(kejt_no_weights.lengths(), lengths)
        
        # Test with both lengths and offsets
        kejt_with_offsets = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths, offsets=offsets
        )
        assert kejt_with_offsets.keys() == keys
        assert torch.equal(kejt_with_offsets.values(), values)
        assert torch.equal(kejt_with_offsets.extra, extra)
        assert torch.equal(kejt_with_offsets.lengths(), lengths)
        assert torch.equal(kejt_with_offsets.offsets(), offsets)

    def test_keyed_extended_jagged_tensor_operations(self):
        """Test KeyedExtendedJaggedTensor operations: split and permute"""
        keys = ["feature1", "feature2", "feature3"]
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        extra = torch.tensor([1, 1, 2, 2, 3, 3, 4, 4, 4])
        lengths = torch.tensor([2, 3, 4])  # Each feature has different number of values
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        # Test split_extend method
        segments = [1, 2]  # Split into 2 segments
        split_result = kejt.split_extend(segments, KeyedExtendedJaggedTensor)
        assert len(split_result) == 2
        assert split_result[0].keys() == ["feature1"]
        assert split_result[1].keys() == ["feature2", "feature3"]
        
        # Test permute_extend method
        indices = [2, 0, 1]  # Reorder features
        permuted_kejt = kejt.permute_extend(
            indices, None, KeyedExtendedJaggedTensor
        )
        assert permuted_kejt.keys() == ["feature3", "feature1", "feature2"]

    def test_keyed_extended_jagged_tensor_edge_cases(self):
        """Test KeyedExtendedJaggedTensor edge cases"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 4])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        # Test split with zero segment
        split_list = []
        kejt.split_extend([0, 2], KeyedExtendedJaggedTensor)
        # Just make sure it doesn't crash
        
        # Test split with segment equal to keys length
        split_result = kejt.split_extend([2], KeyedExtendedJaggedTensor)
        assert len(split_result) == 1
        assert split_result[0].keys() == keys
        
        # Test permute with tensor indices
        indices_tensor = torch.tensor([1, 0])
        permuted_kejt = kejt.permute_extend(
            [1, 0], indices_tensor, KeyedExtendedJaggedTensor
        )
        assert permuted_kejt.keys() == ["feature2", "feature1"]

    def test_keyed_extended_jagged_tensor_pin_memory_and_construct(self):
        """Test KeyedExtendedJaggedTensor pin_memory and construction from jt_dict"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 4])
        
        kejt = KeyedExtendedJaggedTensor(
            keys=keys, values=values, extra=extra, lengths=lengths
        )
        
        # Test pin_memory_extend method (only if CUDA is available)
        if torch.cuda.is_available():
            pinned_kejt = kejt.pin_memory_extend(KeyedExtendedJaggedTensor)
            assert pinned_kejt.values().is_pinned()
            assert pinned_kejt.extra.is_pinned()
            assert pinned_kejt.lengths().is_pinned()
        
        # Test _construct_from_jt_dict method
        from torchrec.sparse.jagged_tensor import JaggedTensor
        
        # Create mock JT dict
        jt_dict = {}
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
            return None
            
        # Test construction from JT dict
        constructed_kejt = dummy_kejt._construct_from_jt_dict(
            jt_dict, KeyedExtendedJaggedTensor, extra_field_getter
        )
        
        assert constructed_kejt.keys() == keys
        assert torch.equal(constructed_kejt.values(), torch.cat(values_list))
        assert constructed_kejt.lengths().numel() > 0

    def test_keyed_extended_jagged_tensor_field_validation(self):
        """Test KeyedExtendedJaggedTensor field validation"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        extra = torch.tensor([1, 1, 2, 2, 3, 3])
        lengths = torch.tensor([2, 4])
        
        # Test with mismatched field name
        with pytest.raises(ValueError, match="Field '_extra' not match declared field '_extra'"):
            KeyedExtendedJaggedTensor(
                keys=keys,
                values=values,
                extra=extra,
                lengths=lengths,
                field_tensors={"_wrong_field": extra}
            )