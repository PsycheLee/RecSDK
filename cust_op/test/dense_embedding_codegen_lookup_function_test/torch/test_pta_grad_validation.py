#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import sysconfig
import torch
import pytest
import logging
import fbgemm_gpu

# 加载NPU库
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_test_data():
    """创建标准测试数据"""
    # 标准输入数据
    dev_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32, device="cpu")
    weights_offsets = torch.tensor([0, 3, 6], dtype=torch.int64, device="cpu")
    d_offsets = torch.tensor([0, 2, 4], dtype=torch.int64, device="cpu")
    hash_size_cumsum = torch.tensor([0, 2, 4], dtype=torch.int64, device="cpu")
    indices = torch.tensor([0, 1, 1, 0], dtype=torch.int64, device="cpu")
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64, device="cpu")
    weights_grad = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=torch.float32, device="cpu")
    
    return dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets

def test_standard_grad_inputs():
    """测试标准反向输入 - 应该正常运行"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 调用反向算子
    result = torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
        dev_weights=dev_weights,
        grad=weights_grad,
        weights_offsets=weights_offsets,
        d_offsets=d_offsets,
        total_D=4,
        max_D=2,
        hash_size_cumsum=hash_size_cumsum,
        total_hash_size_bits=2,
        indices=indices,
        offsets=offsets,
        pooling_mode=0,
        indice_weights_optional=None,
        feature_requires_grad=None,
        output_dtype_optional=0,
        b_offset=None,
        vbe_output_offsets_feature_rank=None,
        vbe_b_offsets_rank_per_feature=None,
        max_B=0,
        max_B_feature_rank=0,
        vbe_output_size=0
    )
    
    # 验证输出形状
    assert result is not None
    assert len(result) > 0
    assert result[0].shape == dev_weights.shape  # 输出应该与dev_weights形状相同
    logger.info("Standard grad inputs test passed")

def test_empty_tensor_grad_validation():
    """测试反向算子空张量输入校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试空的weights_grad
    empty_weights_grad = torch.tensor([], dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError, match="weightsGrad tensor must be non-empty"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=dev_weights,
            grad=empty_weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    # 测试空的dev_weights
    empty_dev_weights = torch.tensor([], dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError, match="devWeights tensor must be non-empty"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=empty_dev_weights,
            grad=weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    logger.info("Empty tensor grad validation test passed")

def test_wrong_dimension_grad_validation():
    """测试反向算子错误维度输入校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试错误的weights_grad维度 (应该是1D，但提供2D)
    wrong_dim_weights_grad = weights_grad.reshape(2, 3)
    with pytest.raises(RuntimeError, match="weightsGrad must be 1D"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=dev_weights,
            grad=wrong_dim_weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    # 测试错误的dev_weights维度 (应该是1D，但提供2D)
    wrong_dim_dev_weights = dev_weights.reshape(2, 3)
    with pytest.raises(RuntimeError, match="devWeights must be 1D"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=wrong_dim_dev_weights,
            grad=weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    logger.info("Wrong dimension grad validation test passed")

def test_wrong_dtype_grad_validation():
    """测试反向算子错误数据类型输入校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试错误的weights_grad数据类型 (应该是float32，但提供int64)
    wrong_dtype_weights_grad = weights_grad.to(torch.int64)
    with pytest.raises(RuntimeError, match="weightsGrad must be float type"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=dev_weights,
            grad=wrong_dtype_weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    # 测试错误的dev_weights数据类型 (应该是float32，但提供int64)
    wrong_dtype_dev_weights = dev_weights.to(torch.int64)
    with pytest.raises(RuntimeError, match="devWeights must be float type"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=wrong_dtype_dev_weights,
            grad=weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    logger.info("Wrong dtype grad validation test passed")

def test_device_mismatch_grad_validation():
    """测试反向算子设备不匹配校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 如果有NPU设备，测试设备不匹配
    if torch.npu.is_available():
        npu_dev_weights = dev_weights.npu()
        npu_weights_grad = weights_grad.npu()
        cpu_weights_offsets = weights_offsets  # 仍在CPU上
        
        with pytest.raises(RuntimeError, match="weightsOffsets device mismatch"):
            torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
                dev_weights=npu_dev_weights,
                grad=npu_weights_grad,
                weights_offsets=cpu_weights_offsets,
                d_offsets=d_offsets.npu(),
                total_D=4,
                max_D=2,
                hash_size_cumsum=hash_size_cumsum.npu(),
                total_hash_size_bits=2,
                indices=indices.npu(),
                offsets=offsets.npu(),
                pooling_mode=0,
                indice_weights_optional=None,
                feature_requires_grad=None,
                output_dtype_optional=0,
                b_offset=None,
                vbe_output_offsets_feature_rank=None,
                vbe_b_offsets_rank_per_feature=None,
                max_B=0,
                max_B_feature_rank=0,
                vbe_output_size=0
            )
    
    logger.info("Device mismatch grad validation test passed")

def test_offset_indices_mismatch_grad_validation():
    """测试反向算子offsets和indices大小不匹配校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 修改offsets，使其最后一个元素与indices大小不匹配
    wrong_offsets = torch.tensor([0, 1, 3], dtype=torch.int64, device="cpu")  # 最后一个是3，但indices长度是4
    
    with pytest.raises(RuntimeError, match="offsets last element must match indices size"):
        torch.ops.fbgemm.dense_embedding_codegen_lookup_function_grad(
            dev_weights=dev_weights,
            grad=weights_grad,
            weights_offsets=weights_offsets,
            d_offsets=d_offsets,
            total_D=4,
            max_D=2,
            hash_size_cumsum=hash_size_cumsum,
            total_hash_size_bits=2,
            indices=indices,
            offsets=wrong_offsets,
            pooling_mode=0,
            indice_weights_optional=None,
            feature_requires_grad=None,
            output_dtype_optional=0,
            b_offset=None,
            vbe_output_offsets_feature_rank=None,
            vbe_b_offsets_rank_per_feature=None,
            max_B=0,
            max_B_feature_rank=0,
            vbe_output_size=0
        )
    
    logger.info("Offset-indices mismatch grad validation test passed")

if __name__ == "__main__":
    test_standard_grad_inputs()
    test_empty_tensor_grad_validation()
    test_wrong_dimension_grad_validation()
    test_wrong_dtype_grad_validation()
    test_device_mismatch_grad_validation()
    test_offset_indices_mismatch_grad_validation()
    logger.info("All PTA grad validation tests passed!")