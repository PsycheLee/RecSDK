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
from unittest.mock import patch

from typing import Dict, List, Tuple, Optional
from torch import Tensor
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from hybrid_torchrec.sparse.jagged_tensor_with_count import KeyedJaggedTensorWithCount, unpack_tensors, JaggedTensorWithCount


import unittest

class TestJaggedTensorWithCount(unittest.TestCase):
    """Test cases for JaggedTensorWithCount class"""
    
    def _create_test_data(self):
        """Helper method to create common test data for JaggedTensorWithCount"""
        values = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
        lengths = torch.tensor([2, 0, 1, 3, 1, 1])
        counts = torch.tensor([2, 0, 1, 3, 1, 1])
        return values, lengths, counts

    def test_jagged_tensor_with_count_comprehensive(self) -> None:
        """Test JaggedTensorWithCount comprehensive functionality"""
        values, lengths, counts = self._create_test_data()

        # Test basic construction with counts
        jtc1 = JaggedTensorWithCount(
            values=values,
            lengths=lengths,
            counts=counts
        )
        self.assertTrue(torch.equal(jtc1.values(), values))
        self.assertTrue(torch.equal(jtc1.lengths(), lengths))
        self.assertTrue(torch.equal(jtc1.counts, counts))
        self.assertIsNone(jtc1.weights_or_none())
        
        # Test permute method
        # Test that JaggedTensorWithCount does not have permute method
        self.assertFalse(hasattr(jtc1, 'permute'))
        
        # Test counts property
        values_simple = torch.tensor([1, 2, 3, 4, 5, 6])
        lengths_simple = torch.tensor([2, 0, 1, 3])
        counts_simple = torch.tensor([2, 0, 1, 3])

        # Test with counts
        jtc_with_counts = JaggedTensorWithCount(
            values=values_simple,
            lengths=lengths_simple,
            counts=counts_simple
        )
        self.assertTrue(torch.equal(jtc_with_counts.counts, counts_simple))

        # Test without counts
        jtc_without_counts = JaggedTensorWithCount(
            values=values_simple,
            lengths=lengths_simple
        )
        self.assertIsNone(jtc_without_counts.counts)
        self.assertIsNone(jtc_without_counts.weights_or_none())


class TestKeyedJaggedTensorWithCount(unittest.TestCase):
    """Test cases for KeyedJaggedTensorWithCount class"""
    
    def _create_test_data(self):
        """Helper method to create common test data"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        counts = torch.tensor([2, 1, 3, 1, 2, 1])
        lengths = torch.tensor([3, 3])
        return keys, values, counts, lengths
    
    def _create_test_data_with_weights(self):
        """Helper method to create common test data with weights"""
        keys, values, counts, lengths = self._create_test_data()
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        return keys, values, counts, lengths, weights

    def test_keyed_jagged_tensor_with_count_comprehensive(self):
        """Comprehensive test for KeyedJaggedTensorWithCount"""
        keys, values, counts, lengths, weights = self._create_test_data_with_weights()
        
        # Create KeyedJaggedTensorWithCount with weights and counts
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=counts,
            weights=weights,
            lengths=lengths
        )
        
        # Test basic initialization
        kjtwc_basic = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths
        )
        assert kjtwc_basic.keys() == keys
        assert torch.equal(kjtwc_basic.values(), values)
        assert torch.equal(kjtwc_basic.counts, counts)
        assert torch.equal(kjtwc_basic.lengths(), lengths)
        
        # Test with both lengths and offsets
        offsets = torch.tensor([0, 3, 6])
        kjtwc_with_offsets = KeyedJaggedTensorWithCount(
            keys=keys, values=values, counts=counts, lengths=lengths, offsets=offsets
        )
        assert kjtwc_with_offsets.keys() == keys
        assert torch.equal(kjtwc_with_offsets.values(), values)
        assert torch.equal(kjtwc_with_offsets.counts, counts)
        assert torch.equal(kjtwc_with_offsets.lengths(), lengths)
        assert torch.equal(kjtwc_with_offsets.offsets(), offsets)
        
        # Test dist_labels method with weights and counts
        labels = kjt.dist_labels()
        self.assertIn("lengths", labels)
        self.assertIn("values", labels)
        self.assertIn("weights", labels)
        self.assertIn("counts", labels)
        self.assertEqual(len(labels), 4)
        
        # Test dist_tensors method with weights and counts
        tensors = kjt.dist_tensors()
        self.assertEqual(len(tensors), 4)
        self.assertTrue(torch.equal(tensors[0], lengths))
        self.assertTrue(torch.equal(tensors[1], values))
        self.assertTrue(torch.equal(tensors[2], weights))
        self.assertTrue(torch.equal(tensors[3], counts))
        
        # Test dist_labels method
        labels_simple = kjtwc_basic.dist_labels()
        self.assertIn("lengths", labels_simple)
        self.assertIn("values", labels_simple)
        self.assertIn("counts", labels_simple)
        
        # Test dist_splits method
        splits = kjtwc_basic.dist_splits([1, 1])
        self.assertEqual(len(splits), 3)  # counts is included
        # Key splits是[1,1]，表示将keys分为两组，每组1个key
        # 第一个key的长度是4，第二个key的长度也是4
        # batch_size_per_split
        self.assertEqual(len(splits[0]), 2)
        # length_per_split
        self.assertEqual(len(splits[1]), 2)
        # counts_per_split
        self.assertEqual(len(splits[2]), 2)
        
        # Test dist_tensors method
        tensors = kjtwc_basic.dist_tensors()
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
        splits_no_counts = kjtwc_no_counts.dist_splits([1, 1])
        self.assertEqual(len(splits_no_counts), 2)  # counts is not included
        self.assertEqual(len(splits_no_counts[0]), 2)  # batch_size_per_split
        self.assertEqual(len(splits_no_counts[1]), 2)  # length_per_split
        
        # Test dist_tensors method without counts
        tensors_no_counts = kjtwc_no_counts.dist_tensors()
        self.assertEqual(len(tensors_no_counts), 2)  # lengths, values
        self.assertTrue(torch.equal(tensors_no_counts[0], lengths))
        self.assertTrue(torch.equal(tensors_no_counts[1], values))
        
        # Test split with zero segment
        split_list = []
        kjtwc_basic.split([0, 2])
        # Just make sure it doesn't crash
        
        # Test split with segment equal to keys length
        split_result = kjtwc_basic.split([2])
        assert len(split_result) == 1
        assert split_result[0].keys() == keys

        # Test to method (device operations)
        moved_kjtwc = kjtwc_basic.to(torch.device("cpu"))
        assert torch.equal(moved_kjtwc.values(), values)
        assert torch.equal(moved_kjtwc.counts, counts)
        assert torch.equal(moved_kjtwc.lengths(), lengths)
        
        # Test dist_tensors method
        tensors = kjtwc_basic.dist_tensors()
        assert len(tensors) >= 3  # lengths, values, counts
        assert torch.equal(tensors[0], lengths)
        assert torch.equal(tensors[1], values)
        assert torch.equal(tensors[2], counts)
        
        # Test to方法，转换到CPU设备
        kjt_cpu = kjtwc_basic.to("cpu")
        assert kjt_cpu.values().device.type == "cpu"
        assert kjt_cpu.lengths().device.type == "cpu"
        assert kjt_cpu.counts.device.type == "cpu"
        
        # 测试pin_memory方法（在CPU环境中，我们只测试方法是否能被调用）
        try:
            pinned_kjt = kjtwc_basic.pin_memory()
            assert pinned_kjt is not None
        except RuntimeError as e:
            # 在没有CUDA设备的环境中，这是预期的行为
            assert "Cannot access accelerator device when none is available" in str(e)
        
        # 测试to_dict方法
        dict_result = kjtwc_basic.to_dict()
        assert len(dict_result) == 2
        assert "feature1" in dict_result
        assert "feature2" in dict_result

        # 测试sync方法
        try:
            synced_kjt = kjtwc_basic.sync()
            assert synced_kjt is not None
            assert isinstance(synced_kjt, KeyedJaggedTensorWithCount)
        except NotImplementedError:
            # 某些情况下sync可能未实现，这是可以接受的
            pass

    def test_keyed_jagged_tensor_with_count_permute(self):
        """Test KeyedJaggedTensorWithCount permute method"""
        keys, values, counts, lengths, weights = self._create_test_data_with_weights()
        
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            counts=counts,
            weights=weights,
            lengths=lengths
        )
        
        # Test permute method
        indices = [1, 0]
        permuted_kjt = kjt.permute(indices)
        self.assertIsInstance(permuted_kjt, KeyedJaggedTensorWithCount)
        self.assertEqual(permuted_kjt.keys(), ["feature2", "feature1"])

    def test_keyed_jagged_tensor_with_count_from_jt_dict(self):
        """Test KeyedJaggedTensorWithCount from_jt_dict method"""
        # Create JaggedTensorWithCount instances
        jt1 = JaggedTensorWithCount(
            values=torch.tensor([1, 2, 3]),
            counts=torch.tensor([1, 1, 1]),
            lengths=torch.tensor([3])
        )
        jt2 = JaggedTensorWithCount(
            values=torch.tensor([4, 5, 6]),
            counts=torch.tensor([2, 1, 3]),
            lengths=torch.tensor([3])
        )
        
        # Create dictionary
        jt_dict = {"feature1": jt1, "feature2": jt2}
        
        # Test from_jt_dict method
        kjt = KeyedJaggedTensorWithCount.from_jt_dict(jt_dict)
        self.assertIsInstance(kjt, KeyedJaggedTensorWithCount)
        self.assertEqual(kjt.keys(), ["feature1", "feature2"])
        self.assertTrue(torch.equal(kjt.counts, torch.tensor([1, 1, 1, 2, 1, 3])))


    def test_keyed_jagged_tensor_with_count_without_counts(self):
        """Test KeyedJaggedTensorWithCount without counts"""
        keys, values, counts, lengths, weights = self._create_test_data_with_weights()
        
        # Create KeyedJaggedTensorWithCount without counts
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            weights=weights,
            lengths=lengths
        )
        
        # Test dist_labels method without counts
        labels = kjt.dist_labels()
        self.assertIn("lengths", labels)
        self.assertIn("values", labels)
        self.assertIn("weights", labels)
        self.assertNotIn("counts", labels)
        self.assertEqual(len(labels), 3)
        
        # Test dist_tensors method without counts
        tensors = kjt.dist_tensors()
        self.assertEqual(len(tensors), 3)
        self.assertTrue(torch.equal(tensors[0], lengths))
        self.assertTrue(torch.equal(tensors[1], values))
        self.assertTrue(torch.equal(tensors[2], weights))
        
        # Test dist_splits method without counts
        key_splits = [1, 1]
        splits = kjt.dist_splits(key_splits)
        self.assertEqual(len(splits), 3)

    def test_keyed_jagged_tensor_with_count_without_weights_and_counts(self):
        """Test KeyedJaggedTensorWithCount without weights and counts"""
        keys = ["feature1", "feature2"]
        values = torch.tensor([1, 2, 3, 4, 5, 6])
        lengths = torch.tensor([3, 3])
        
        # Create KeyedJaggedTensorWithCount without weights and counts
        kjt = KeyedJaggedTensorWithCount(
            keys=keys,
            values=values,
            lengths=lengths
        )
        
        # Test dist_labels method without weights and counts
        labels = kjt.dist_labels()
        self.assertIn("lengths", labels)
        self.assertIn("values", labels)
        self.assertNotIn("weights", labels)
        self.assertNotIn("counts", labels)
        self.assertEqual(len(labels), 2)
        
        # Test dist_tensors method without weights and counts
        tensors = kjt.dist_tensors()
        self.assertEqual(len(tensors), 2)
        self.assertTrue(torch.equal(tensors[0], lengths))
        self.assertTrue(torch.equal(tensors[1], values))
        
        # Test dist_splits method without weights and counts
        key_splits = [1, 1]
        splits = kjt.dist_splits(key_splits)
        self.assertEqual(len(splits), 2)


def test_unpack_tensors_function():
    """Test unpack_tensors function with various tensor configurations"""
    from hybrid_torchrec.sparse.jagged_tensor_with_count import unpack_tensors
    
    # Test with 2 tensors (lengths, values)
    tensors_2 = [torch.tensor([1, 2]), torch.tensor([1, 2, 3])]
    lengths, values, stride_per_rank_per_key, weights = unpack_tensors(tensors_2, False)
    assert torch.equal(lengths, tensors_2[0])
    assert torch.equal(values, tensors_2[1])
    assert stride_per_rank_per_key is None
    assert weights is None
    
    # Test with 3 tensors (lengths, values, stride_per_rank_per_key)
    tensors_3 = [torch.tensor([1, 2]), torch.tensor([1, 2, 3]), torch.tensor([2, 4])]
    lengths, values, stride_per_rank_per_key, weights = unpack_tensors(tensors_3, True)
    assert torch.equal(lengths, tensors_3[0])
    assert torch.equal(values, tensors_3[1])
    assert stride_per_rank_per_key is not None
    assert torch.equal(stride_per_rank_per_key, tensors_3[2])
    assert weights is None
    
    # Test with 4 tensors (lengths, values, stride_per_rank_per_key, counts)
    # In this case, weights is None because counts is at the end
    tensors_4 = [torch.tensor([1, 2]), torch.tensor([1, 2, 3]), torch.tensor([2, 4]), torch.tensor([0.1, 0.2, 0.3])]
    lengths, values, stride_per_rank_per_key, weights = unpack_tensors(tensors_4, True)
    assert torch.equal(lengths, tensors_4[0])
    assert torch.equal(values, tensors_4[1])
    assert stride_per_rank_per_key is not None
    assert torch.equal(stride_per_rank_per_key, tensors_4[2])
    assert weights is None  # weights is None because 4 tensors with variable_stride_per_key means last tensor is counts
    
    # Test with 4 tensors (lengths, values, weights, counts) - no variable stride
    tensors_4_no_var = [torch.tensor([1, 2]), torch.tensor([1, 2, 3]), torch.tensor([0.1, 0.2, 0.3]), torch.tensor([1, 1, 2])]
    lengths, values, stride_per_rank_per_key, weights = unpack_tensors(tensors_4_no_var, False)
    assert torch.equal(lengths, tensors_4_no_var[0])
    assert torch.equal(values, tensors_4_no_var[1])
    assert stride_per_rank_per_key is None
    assert weights is not None
    assert torch.equal(weights, tensors_4_no_var[2])
    
    # Test with 5 tensors (lengths, values, stride_per_rank_per_key, weights, counts)
    tensors_5 = [torch.tensor([1, 2]), torch.tensor([1, 2, 3]), torch.tensor([2, 4]), torch.tensor([0.1, 0.2, 0.3]), torch.tensor([1, 1, 2])]
    lengths, values, stride_per_rank_per_key, weights = unpack_tensors(tensors_5, True)
    assert torch.equal(lengths, tensors_5[0])
    assert torch.equal(values, tensors_5[1])
    assert stride_per_rank_per_key is not None
    assert torch.equal(stride_per_rank_per_key, tensors_5[2])
    assert weights is not None
    assert torch.equal(weights, tensors_5[3])
    
    # Test with invalid number of tensors
    with pytest.raises(RuntimeError):
        unpack_tensors([torch.tensor([1])], False)


if __name__ == "__main__":
    unittest.main()