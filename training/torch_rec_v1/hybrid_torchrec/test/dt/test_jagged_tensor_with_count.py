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

from hybrid_torchrec.sparse.jagged_tensor_with_count import (
    JaggedTensorWithCount,
    KeyedJaggedTensorWithCount,
)
from torchrec.sparse.jagged_tensor import JaggedTensor


class TestJaggedTensorWithCount:
    """Test JaggedTensorWithCount class"""

    def test_jagged_tensor_with_count_init(self):
        """Test JaggedTensorWithCount initialization"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        
        jtwc = JaggedTensorWithCount(values=values, counts=counts, lengths=lengths)
        
        assert torch.equal(jtwc.values(), values)
        assert torch.equal(jtwc.counts, counts)
        assert torch.equal(jtwc.lengths(), lengths)
        assert torch.equal(jtwc.extra, counts)

    def test_jagged_tensor_with_count_weights_none(self):
        """Test JaggedTensorWithCount with weights=None"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        
        jtwc = JaggedTensorWithCount(
            values=values, counts=counts, weights=None, lengths=lengths
        )
        
        assert torch.equal(jtwc.values(), values)
        assert torch.equal(jtwc.counts, counts)
        assert jtwc.weights() is None
        assert torch.equal(jtwc.lengths(), lengths)

    def test_jagged_tensor_with_count_offsets_and_lengths(self):
        """Test JaggedTensorWithCount with offsets and lengths"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        offsets = torch.tensor([0, 2, 2, 5, 6])
        
        jtwc = JaggedTensorWithCount(values=values, counts=counts, lengths=lengths, offsets=offsets)
        
        assert torch.equal(jtwc.values(), values)
        assert torch.equal(jtwc.counts, counts)
        assert torch.equal(jtwc.lengths(), lengths)
        assert torch.equal(jtwc.offsets(), offsets)


class TestKeyedJaggedTensorWithCount:
    """Test KeyedJaggedTensorWithCount class"""

    def test_keyed_jagged_tensor_with_count_init(self):
        """Test KeyedJaggedTensorWithCount initialization"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        assert kjtwc.keys() == keys
        assert torch.equal(kjtwc.values(), values)
        assert torch.equal(kjtwc.counts, counts)
        assert torch.equal(kjtwc.lengths(), lengths)
        assert torch.equal(kjtwc.extra, counts)

    def test_keyed_jagged_tensor_with_count_weights_none(self):
        """Test KeyedJaggedTensorWithCount with weights=None"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, weights=None, lengths=lengths
        )
        
        assert kjtwc.keys() == keys
        assert torch.equal(kjtwc.values(), values)
        assert torch.equal(kjtwc.counts, counts)
        assert kjtwc.weights_or_none() is None
        assert torch.equal(kjtwc.lengths(), lengths)

    def test_keyed_jagged_tensor_with_count_offsets_and_lengths(self):
        """Test KeyedJaggedTensorWithCount with offsets and lengths"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        offsets = torch.tensor([0, 2, 6])
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths, offsets=offsets
        )
        
        assert kjtwc.keys() == keys
        assert torch.equal(kjtwc.values(), values)
        assert torch.equal(kjtwc.counts, counts)
        assert torch.equal(kjtwc.lengths(), lengths)
        assert torch.equal(kjtwc.offsets(), offsets)

    def test_keyed_jagged_tensor_with_count_from_jt_dict(self):
        """Test KeyedJaggedTensorWithCount from_jt_dict method"""
        # Create mock JT dict with counts
        jt_dict = {}
        keys = ["feature1", "feature2"]
        values_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7])]
        counts_list = [torch.tensor([2, 1, 3]), torch.tensor([1, 2, 3, 1])]
        lengths_list = [torch.tensor([2, 1]), torch.tensor([2, 2])]
        
        for i, key in enumerate(keys):
            jt = JaggedTensorWithCount(
                values=values_list[i],
                counts=counts_list[i],
                lengths=lengths_list[i]
            )
            jt_dict[key] = jt
            
        # Test construction from JT dict
        kjtwc = KeyedJaggedTensorWithCount.from_jt_dict(jt_dict)
        
        assert kjtwc.keys() == keys
        assert torch.equal(kjtwc.values(), torch.cat(values_list))
        assert torch.equal(kjtwc.counts, torch.cat(counts_list))
        assert kjtwc.lengths().numel() > 0

    def test_keyed_jagged_tensor_with_count_split(self):
        """Test KeyedJaggedTensorWithCount split method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        # For 2 features, we need 2 length values, one for each feature
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test splitting into segments
        # Split into 2 segments: first segment with 1 feature, second with 1 feature
        segments = [1, 1]
        split_result = kjtwc.split(segments)
        
        assert len(split_result) == 2
        assert split_result[0].keys() == ["feature1"]
        assert split_result[1].keys() == ["feature2"]

    def test_keyed_jagged_tensor_with_count_permute(self):
        """Test KeyedJaggedTensorWithCount permute method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test permutation
        indices = [1, 0]  # Swap the order of features
        permuted_kjtwc = kjtwc.permute(indices)
        
        assert permuted_kjtwc.keys() == ["feature2", "feature1"]
        assert permuted_kjtwc.counts is not None

    def test_keyed_jagged_tensor_with_count_pin_memory(self):
        """Test KeyedJaggedTensorWithCount pin_memory method"""
        if not torch.cuda.is_available():
            # Skip test if CUDA is not available
            return
            
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test pin_memory
        pinned_kjtwc = kjtwc.pin_memory()
        
        # Check that tensors are pinned
        assert pinned_kjtwc.values().is_pinned()
        assert pinned_kjtwc.counts.is_pinned()
        assert pinned_kjtwc.lengths().is_pinned()

    def test_keyed_jagged_tensor_with_count_to_device(self):
        """Test KeyedJaggedTensorWithCount to method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test moving to device (CPU in this case)
        moved_kjtwc = kjtwc.to(torch.device("cpu"))
        
        assert torch.equal(moved_kjtwc.values(), values)
        assert torch.equal(moved_kjtwc.counts, counts)
        assert torch.equal(moved_kjtwc.lengths(), lengths)

    def test_keyed_jagged_tensor_with_count_dist_labels(self):
        """Test KeyedJaggedTensorWithCount dist_labels method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        # Test without weights
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        labels = kjtwc.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "counts" in labels
        assert "weights" not in labels
        
        # Test with weights=None
        kjtwc_with_weights = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, weights=None, lengths=lengths
        )
        
        labels = kjtwc_with_weights.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "counts" in labels
        assert "weights" not in labels  # weights is None, so not included

    def test_keyed_jagged_tensor_with_count_dist_tensors(self):
        """Test KeyedJaggedTensorWithCount dist_tensors method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        tensors = kjtwc.dist_tensors()
        assert len(tensors) >= 3  # lengths, values, counts
        assert torch.equal(tensors[0], lengths)
        assert torch.equal(tensors[1], values)
        assert torch.equal(tensors[2], counts)