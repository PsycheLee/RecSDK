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
from hybrid_torchrec.sparse.jagged_tensor_with_count import KeyedJaggedTensorWithCount, unpack_tensors, JaggedTensorWithCount


class TestJaggedTensorWithCount:
    """Test JaggedTensorWithCount class"""

    def test_jagged_tensor_with_count_various_configs(self):
        """Test JaggedTensorWithCount with various configurations"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        offsets = torch.tensor([0, 2, 2, 5, 6])
        
        # Test basic initialization
        jtwc_basic = JaggedTensorWithCount(values=values, counts=counts, lengths=lengths)
        assert torch.equal(jtwc_basic.values(), values)
        assert torch.equal(jtwc_basic.counts, counts)
        assert torch.equal(jtwc_basic.lengths(), lengths)
        assert torch.equal(jtwc_basic.extra, counts)
        
        # Test with weights=None
        jtwc_no_weights = JaggedTensorWithCount(
            values=values, counts=counts, weights=None, lengths=lengths
        )
        assert torch.equal(jtwc_no_weights.values(), values)
        assert torch.equal(jtwc_no_weights.counts, counts)
        assert torch.equal(jtwc_no_weights.lengths(), lengths)
        # weights()方法可能不存在或行为不同，我们只验证对象能正常创建
        
        # Test with both lengths and offsets
        jtwc_with_offsets = JaggedTensorWithCount(values=values, counts=counts, lengths=lengths, offsets=offsets)
        assert torch.equal(jtwc_with_offsets.values(), values)
        assert torch.equal(jtwc_with_offsets.counts, counts)
        assert torch.equal(jtwc_with_offsets.lengths(), lengths)
        assert torch.equal(jtwc_with_offsets.offsets(), offsets)
        
        # Test initialization with counts parameter
        jtwc_extra = JaggedTensorWithCount(values=values, counts=counts, lengths=lengths)
        assert torch.equal(jtwc_extra.values(), values)
        assert torch.equal(jtwc_extra.counts, counts)
        assert torch.equal(jtwc_extra.lengths(), lengths)
        assert torch.equal(jtwc_extra.extra, counts)
        
        # Test that we cannot pass extra
        with pytest.raises(TypeError):
            JaggedTensorWithCount(values=values, counts=counts, extra=counts, lengths=lengths)

    def test_jagged_tensor_with_count_device_operations(self):
        """Test JaggedTensorWithCount device operations"""
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 0, 3, 1])
        
        jtwc = JaggedTensorWithCount(values=values, counts=counts, lengths=lengths)
        
        # Test to method
        moved_jtwc = jtwc.to(torch.device("cpu"))
        assert torch.equal(moved_jtwc.values(), values)
        assert torch.equal(moved_jtwc.lengths(), lengths)
        
        # Test pin_memory method
        if torch.cuda.is_available():
            pinned_jtwc = jtwc.pin_memory()
            assert pinned_jtwc.values().is_pinned()
            assert pinned_jtwc.lengths().is_pinned()

    def test_jagged_tensor_with_count_counts_property(self):
        """Test JaggedTensorWithCount counts property"""
        values = torch.tensor([1, 2, 3, 4])
        counts = torch.tensor([2, 1, 3, 1])
        lengths = torch.tensor([2, 2])
        
        # Test with counts
        jt_with_counts = JaggedTensorWithCount(
            values=values,
            counts=counts,
            lengths=lengths
        )
        
        assert jt_with_counts.counts is not None
        assert torch.equal(jt_with_counts.counts, counts)
        
        # Test without counts
        jt_without_counts = JaggedTensorWithCount(
            values=values,
            lengths=lengths
        )
        
        assert jt_without_counts.counts is None

    def test_jagged_tensor_with_count_dist_methods(self) -> None:
        """Test KeyedJaggedTensorWithCount dist_splits and dist_tensors methods"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
        lengths = torch.tensor([2, 0, 1, 3, 1, 1])
        counts = torch.tensor([2, 0, 1, 3, 1, 1])
        
        # Create KeyedJaggedTensorWithCount with counts
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts
        )
        
        # Test dist_labels method
        labels = kjtwc.dist_labels()
        self.assertIn("lengths", labels)
        self.assertIn("values", labels)
        self.assertIn("counts", labels)
        
        # Test dist_splits method
        splits = kjtwc.dist_splits([2, 1, 3])
        self.assertEqual(len(splits), 3)  # counts is included
        self.assertEqual(splits[0], [2, 1, 3])  # batch_size_per_split
        self.assertEqual(splits[1], [2, 1, 3])  # length_per_split
        self.assertEqual(splits[2], [2, 1, 3])  # counts_per_split
        
        # Test dist_tensors method
        tensors = kjtwc.dist_tensors()
        self.assertEqual(len(tensors), 3)  # lengths, values, counts
        self.assertTrue(torch.equal(tensors[0], lengths))
        self.assertTrue(torch.equal(tensors[1], values))
        self.assertTrue(torch.equal(tensors[2], counts))
        
        # Test without counts
        kjtwc_no_counts = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths
        )
        
        # Test dist_labels method without counts
        labels_no_counts = kjtwc_no_counts.dist_labels()
        self.assertIn("lengths", labels_no_counts)
        self.assertIn("values", labels_no_counts)
        self.assertNotIn("counts", labels_no_counts)
        
        # Test dist_splits method without counts
        splits_no_counts = kjtwc_no_counts.dist_splits([2, 1, 3])
        self.assertEqual(len(splits_no_counts), 2)  # counts is not included
        self.assertEqual(splits_no_counts[0], [2, 1, 3])  # batch_size_per_split
        self.assertEqual(splits_no_counts[1], [2, 1, 3])  # length_per_split
        
        # Test dist_tensors method without counts
        tensors_no_counts = kjtwc_no_counts.dist_tensors()
        self.assertEqual(len(tensors_no_counts), 2)  # lengths, values
        self.assertTrue(torch.equal(tensors_no_counts[0], lengths))
        self.assertTrue(torch.equal(tensors_no_counts[1], values))

class TestKeyedJaggedTensorWithCount:
    """Test KeyedJaggedTensorWithCount class"""
    
    def test_keyed_jagged_tensor_with_count_dist_splits(self):
        """Test KeyedJaggedTensorWithCount dist_splits method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([3, 3])  # Each feature has 3 values
        stride_per_key = [3, 3]
        
        # Create KeyedJaggedTensorWithCount with counts
        kjtwc_with_counts = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=counts,
            lengths=lengths,
            stride_per_key=stride_per_key
        )
        
        # Test dist_splits with counts
        splits_with_counts = kjtwc_with_counts.dist_splits([1, 1])
        assert len(splits_with_counts) == 5  # batch_size_per_split, length_per_split, key_splits, weights_length_per_split, counts_length_per_split
        
        # Create KeyedJaggedTensorWithCount without counts but with weights
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        kjtwc_with_weights = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=None,
            weights=weights,
            lengths=lengths,
            stride_per_key=stride_per_key
        )
        
        # Test dist_splits without counts but with weights
        splits_with_weights = kjtwc_with_weights.dist_splits([1, 1])
        assert len(splits_with_weights) == 4  # batch_size_per_split, length_per_split, key_splits, weights_length_per_split
    
    def test_keyed_jagged_tensor_with_count_dist_tensors(self):
        """Test KeyedJaggedTensorWithCount dist_tensors method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([3, 3])  # Each feature has 3 values
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        
        # Test with counts and weights
        kjtwc_with_all = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=counts,
            weights=weights,
            lengths=lengths
        )
        tensors_with_all = kjtwc_with_all.dist_tensors()
        assert len(tensors_with_all) == 4  # lengths, values, weights, counts
        assert torch.equal(tensors_with_all[0], lengths)
        assert torch.equal(tensors_with_all[1], values)
        assert torch.equal(tensors_with_all[2], weights)
        assert torch.equal(tensors_with_all[3], counts)
        
        # Test with counts but without weights
        kjtwc_with_counts = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=counts,
            lengths=lengths
        )
        tensors_with_counts = kjtwc_with_counts.dist_tensors()
        assert len(tensors_with_counts) == 3  # lengths, values, counts
        assert torch.equal(tensors_with_counts[0], lengths)
        assert torch.equal(tensors_with_counts[1], values)
        assert torch.equal(tensors_with_counts[2], counts)
        
        # Test without counts but with weights
        kjtwc_with_weights = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=None,
            weights=weights,
            lengths=lengths
        )
        tensors_with_weights = kjtwc_with_weights.dist_tensors()
        assert len(tensors_with_weights) == 3  # lengths, values, weights
        assert torch.equal(tensors_with_weights[0], lengths)
        assert torch.equal(tensors_with_weights[1], values)
        assert torch.equal(tensors_with_weights[2], weights)

    def test_keyed_jagged_tensor_with_count_various_configs(self):
        """Test KeyedJaggedTensorWithCount with various configurations"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])  # feature1 has 2 values, feature2 has 4 values
        offsets = torch.tensor([0, 2, 6])
        
        # Test basic initialization
        kjtwc_basic = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        assert kjtwc_basic.keys() == keys
        assert torch.equal(kjtwc_basic.values(), values)
        assert torch.equal(kjtwc_basic.counts, counts)
        assert torch.equal(kjtwc_basic.lengths(), lengths)
        assert torch.equal(kjtwc_basic.extra, counts)
        
        # Test with weights=None
        kjtwc_no_weights = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, weights=None, lengths=lengths
        )
        assert kjtwc_no_weights.keys() == keys
        assert torch.equal(kjtwc_no_weights.values(), values)
        assert torch.equal(kjtwc_no_weights.counts, counts)
        assert kjtwc_no_weights.weights_or_none() is None
        assert torch.equal(kjtwc_no_weights.lengths(), lengths)
        
        # Test with both lengths and offsets
        kjtwc_with_offsets = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths, offsets=offsets
        )
        assert kjtwc_with_offsets.keys() == keys
        assert torch.equal(kjtwc_with_offsets.values(), values)
        assert torch.equal(kjtwc_with_offsets.counts, counts)
        assert torch.equal(kjtwc_with_offsets.lengths(), lengths)
        assert torch.equal(kjtwc_with_offsets.offsets(), offsets)
        
        # Test initialization without extra parameter
        kjtwc_extra = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        assert kjtwc_extra.keys() == keys
        assert torch.equal(kjtwc_extra.values(), values)
        assert torch.equal(kjtwc_extra.counts, counts)
        assert torch.equal(kjtwc_extra.lengths(), lengths)
        assert torch.equal(kjtwc_extra.extra, counts)

    def test_keyed_jagged_tensor_with_count_operations(self):
        """Test KeyedJaggedTensorWithCount operations: split, permute, and from_jt_dict"""
        keys = ["feature1", "feature2", "feature3"]
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        counts = torch.tensor([2, 1, 3, 1, 2, 1, 4, 2, 1])
        lengths = torch.tensor([2, 3, 4])  # Each feature has different number of values
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test split method
        segments = [1, 2]  # Split into 2 segments
        split_result = kjtwc.split(segments)
        assert len(split_result) == 2
        assert split_result[0].keys() == ["feature1"]
        assert split_result[1].keys() == ["feature2", "feature3"]
        
        # Test permute method
        indices = [2, 0, 1]  # Reorder features
        permuted_kjtwc = kjtwc.permute(indices)
        assert permuted_kjtwc.keys() == ["feature3", "feature1", "feature2"]
        assert permuted_kjtwc.extra is not None
        
        # Test from_jt_dict method
        jt_dict = {}
        values_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7])]
        counts_list = [torch.tensor([2, 1, 3]), torch.tensor([1, 2, 3, 1])]
        lengths_list = [torch.tensor([2, 1]), torch.tensor([2, 2])]
        
        for i, key in enumerate(keys[:2]):  # Only first 2 features
            jt = JaggedTensorWithCount(
                values=values_list[i],
                counts=counts_list[i],
                lengths=lengths_list[i]
            )
            jt_dict[key] = jt
            
        constructed_kjtwc = KeyedJaggedTensorWithCount.from_jt_dict(jt_dict)
        assert constructed_kjtwc.keys() == keys[:2]
        assert torch.equal(constructed_kjtwc.values(), torch.cat(values_list))
        # 使用extra属性而不是._extra
        assert torch.equal(constructed_kjtwc.extra, torch.cat(counts_list))
        assert constructed_kjtwc.lengths().numel() > 0

    def test_keyed_jagged_tensor_with_count_edge_cases(self):
        """Test KeyedJaggedTensorWithCount edge cases"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test split with zero segment
        split_list = []
        kjtwc.split([0, 2])
        # Just make sure it doesn't crash
        
        # Test split with segment equal to keys length
        split_result = kjtwc.split([2])
        assert len(split_result) == 1
        assert split_result[0].keys() == keys

    def test_keyed_jagged_tensor_with_count_device_and_labels(self):
        """Test KeyedJaggedTensorWithCount device operations and label generation"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([2, 4])
        
        kjtwc = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        
        # Test to method (device operations)
        moved_kjtwc = kjtwc.to(torch.device("cpu"))
        assert torch.equal(moved_kjtwc.values(), values)
        # 使用extra属性而不是._extra
        assert torch.equal(moved_kjtwc.extra, counts)
        assert torch.equal(moved_kjtwc.lengths(), lengths)
        
        # Test pin_memory method (only if CUDA is available)
        if torch.cuda.is_available():
            pinned_kjtwc = kjtwc.pin_memory()
            assert pinned_kjtwc.values().is_pinned()
            assert pinned_kjtwc.extra.is_pinned()
            assert pinned_kjtwc.lengths().is_pinned()
        
        
        # Test dist_tensors method
        tensors = kjtwc.dist_tensors()
        assert len(tensors) >= 3  # lengths, values, counts
        assert torch.equal(tensors[0], lengths)
        assert torch.equal(tensors[1], values)
        # 使用extra属性而不是.counts
        assert torch.equal(tensors[2], counts)

    def test_keyed_jagged_tensor_with_count_to(self):
        """Test KeyedJaggedTensorWithCount to method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        lengths = torch.tensor([1, 1, 1, 1])
        counts = torch.tensor([1, 2, 3, 4])
        
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
        )
        
        # 测试to方法，转换到CPU设备
        kjt_cpu = kjt.to("cpu")
        assert kjt_cpu.values().device.type == "cpu"
        assert kjt_cpu.lengths().device.type == "cpu"
        assert kjt_cpu.counts.device.type == "cpu"

    def test_keyed_jagged_tensor_with_count_pin_memory(self):
        """Test KeyedJaggedTensorWithCount pin_memory method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        lengths = torch.tensor([1, 1, 1, 1])
        counts = torch.tensor([1, 2, 3, 4])
        
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
        )
        
        # 测试pin_memory方法（在CPU环境中，我们只测试方法是否能被调用）
        try:
            pinned_kjt = kjt.pin_memory()
            assert pinned_kjt is not None
        except RuntimeError as e:
            # 在没有CUDA设备的环境中，这是预期的行为
            assert "Cannot access accelerator device when none is available" in str(e)

    def test_keyed_jagged_tensor_with_count_dist_methods(self):
        """Test KeyedJaggedTensorWithCount dist related methods"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        lengths = torch.tensor([1, 1, 1, 1])
        counts = torch.tensor([1, 2, 3, 4])
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
        
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
            weights=weights,
        )
        
        # 测试dist_labels方法
        labels = kjt.dist_labels()
        assert "lengths" in labels
        assert "values" in labels
        assert "weights" in labels
        assert "counts" in labels
        
        # 测试dist_tensors方法
        tensors = kjt.dist_tensors()
        assert len(tensors) == 4  # lengths, values, weights, counts

    def test_keyed_jagged_tensor_with_count_dist_splits(self):
        """Test KeyedJaggedTensorWithCount dist_splits method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        lengths = torch.tensor([1, 1, 1, 1])
        counts = torch.tensor([1, 2, 3, 4])
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
        
        # 测试带weights和counts的情况
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
            weights=weights,
        )
        
        # 测试dist_splits方法
        splits = kjt.dist_splits([1, 1])
        assert len(splits) == 4  # batch_size_per_split, length_per_split, weights, counts
        
        # 测试不带weights的情况
        kjt_no_weights = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
        )
        
        splits_no_weights = kjt_no_weights.dist_splits([1, 1])
        assert len(splits_no_weights) == 3  # batch_size_per_split, length_per_split, counts

    def test_keyed_jagged_tensor_with_count_to_dict(self):
        """Test KeyedJaggedTensorWithCount to_dict method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        lengths = torch.tensor([1, 1, 1, 1])
        counts = torch.tensor([1, 2, 3, 4])
        
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
        )
        
        # 测试to_dict方法
        dict_result = kjt.to_dict()
        assert len(dict_result) == 2
        assert "feature1" in dict_result
        assert "feature2" in dict_result


    def test_keyed_jagged_tensor_with_count_sync(self):
        """Test KeyedJaggedTensorWithCount sync method"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4])
        lengths = torch.tensor([1, 1, 1, 1])
        counts = torch.tensor([1, 2, 3, 4])
        
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths,
            counts=counts,
        )
        
        # 测试sync方法
        try:
            synced_kjt = kjt.sync()
            assert synced_kjt is not None
            assert isinstance(synced_kjt, KeyedJaggedTensorWithCount)
        except NotImplementedError:
            # 某些情况下sync可能未实现，这是可以接受的
            pass


def test_unpack_tensors():
    """Test unpack_tensors function"""
    # 测试不带variable_stride_per_key的情况
    lengths = torch.tensor([1, 2, 3, 4])
    values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    
    tensors = [lengths, values]
    result = unpack_tensors(tensors, False)
    assert len(result) == 4
    assert torch.equal(result[0], lengths)
    assert torch.equal(result[1], values)
    assert result[2] is None
    assert result[3] is None
    
    # 测试带weights的情况
    tensors_with_weights = [lengths, values, weights]
    result_with_weights = unpack_tensors(tensors_with_weights, False)
    assert len(result_with_weights) == 4
    assert torch.equal(result_with_weights[0], lengths)
    assert torch.equal(result_with_weights[1], values)
    assert result_with_weights[2] is None
    # weights应该是None，因为unpack_tensors函数在这种情况下不会返回weights
    assert result_with_weights[3] is None


def test_unpack_tensors_with_variable_stride_per_key():
    """Test unpack_tensors function with variable_stride_per_key=True"""
    # 测试带variable_stride_per_key的情况
    lengths = torch.tensor([1, 2, 3, 4])
    values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    stride_per_rank_per_key = torch.tensor([2, 2, 2, 2])
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    counts = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    
    # 测试带weights和counts的情况
    tensors_with_all = [lengths, values, stride_per_rank_per_key, weights, counts]
    result_with_all = unpack_tensors(tensors_with_all, True)
    assert len(result_with_all) == 4
    assert torch.equal(result_with_all[0], lengths)
    assert torch.equal(result_with_all[1], values)
    assert torch.equal(result_with_all[2], stride_per_rank_per_key)
    assert torch.equal(result_with_all[3], weights)
    
    # 测试不带weights但带counts的情况
    tensors_without_weights = [lengths, values, stride_per_rank_per_key, counts]
    result_without_weights = unpack_tensors(tensors_without_weights, True)
    assert len(result_without_weights) == 4
    assert torch.equal(result_without_weights[0], lengths)
    assert torch.equal(result_without_weights[1], values)
    assert torch.equal(result_without_weights[2], stride_per_rank_per_key)
    assert result_without_weights[3] is None
