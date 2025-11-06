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
    dev_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32)
    weights_offsets = torch.tensor([0, 3, 6], dtype=torch.int64)
    d_offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    hash_size_cumsum = torch.tensor([0, 2, 4], dtype=torch.int64)
    indices = torch.tensor([0, 1, 1, 0], dtype=torch.int64)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64)
    weights_grad = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=torch.float32)
    
    # 如果有NPU设备，将张量移到NPU上
    if torch.npu.is_available():
        dev_weights = dev_weights.npu()
        weights_offsets = weights_offsets.npu()
        d_offsets = d_offsets.npu()
        hash_size_cumsum = hash_size_cumsum.npu()
        indices = indices.npu()
        offsets = offsets.npu()
        weights_grad = weights_grad.npu()
    
    return dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets

def test_standard_grad_inputs():
    """测试标准反向输入 - 应该正常运行"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 调用反向算子
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
        devWeights=dev_weights,
        grad=weights_grad,
        weightsOffsets=weights_offsets,
        dOffsets=d_offsets,
        totalD=4,
        maxD=2,
        hashSizeCumsum=hash_size_cumsum,
        totalHashSizeBits=2,
        indices=indices,
        offsets=offsets,
        poolingMode=0,
        indiceWeightsOptional=None,
        featureRequiresGrad=None,
        outputDtypeOptional=0,
        bOffsetOptional=None,
        vbeOutputOffsetsFeatureRankOptional=None,
        vbeBOffsetsRankPerFeatureOptional=None,
        maxB=0,
        maxBFeatureRank=0,
        vbeOutputSize=0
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
    empty_weights_grad = torch.tensor([], dtype=torch.float32)
    # 如果有NPU设备，将张量移到NPU上
    if torch.npu.is_available():
        empty_weights_grad = empty_weights_grad.npu()
    with pytest.raises(RuntimeError, match="weightsGrad tensor must be non-empty"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=dev_weights,
            grad=empty_weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
        )
    
    # 测试空的dev_weights
    empty_dev_weights = torch.tensor([], dtype=torch.float32)
    # 如果有NPU设备，将张量移到NPU上
    if torch.npu.is_available():
        empty_dev_weights = empty_dev_weights.npu()
    with pytest.raises(RuntimeError, match="devWeights tensor must be non-empty"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=empty_dev_weights,
            grad=weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
        )
    
    logger.info("Empty tensor grad validation test passed")

def test_wrong_dimension_grad_validation():
    """测试反向算子错误维度输入校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试错误的weights_grad维度 (应该是1D，但提供2D)
    wrong_dim_weights_grad = weights_grad.reshape(2, 3)
    with pytest.raises(RuntimeError, match="weightsGrad must be 1D"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=dev_weights,
            grad=wrong_dim_weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
        )
    
    # 测试错误的dev_weights维度 (应该是1D，但提供2D)
    wrong_dim_dev_weights = dev_weights.reshape(2, 3)
    with pytest.raises(RuntimeError, match="devWeights must be 1D"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=wrong_dim_dev_weights,
            grad=weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
        )
    
    logger.info("Wrong dimension grad validation test passed")

def test_wrong_dtype_grad_validation():
    """测试反向算子错误数据类型输入校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试错误的weights_grad数据类型 (应该是float32，但提供int64)
    wrong_dtype_weights_grad = weights_grad.to(torch.int64)
    with pytest.raises(RuntimeError, match="weightsGrad must be float type"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=dev_weights,
            grad=wrong_dtype_weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
        )
    
    # 测试错误的dev_weights数据类型 (应该是float32，但提供int64)
    wrong_dtype_dev_weights = dev_weights.to(torch.int64)
    with pytest.raises(RuntimeError, match="devWeights must be float type"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=wrong_dtype_dev_weights,
            grad=weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
        )
    
    logger.info("Wrong dtype grad validation test passed")

def test_device_mismatch_grad_validation():
    """测试反向算子设备不匹配校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 如果有NPU设备，测试设备不匹配
    if torch.npu.is_available():
        cpu_dev_weights = dev_weights.cpu()
        cpu_weights_grad = weights_grad.cpu()
        npu_weights_offsets = weights_offsets  # 仍在NPU上
        
        with pytest.raises(RuntimeError, match="weightsOffsets device mismatch"):
            torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
                devWeights=cpu_dev_weights,
                grad=cpu_weights_grad,
                weightsOffsets=npu_weights_offsets,
                dOffsets=d_offsets.cpu(),
                totalD=4,
                maxD=2,
                hashSizeCumsum=hash_size_cumsum.cpu(),
                totalHashSizeBits=2,
                indices=indices.cpu(),
                offsets=offsets.cpu(),
                poolingMode=0,
                indiceWeightsOptional=None,
                featureRequiresGrad=None,
                outputDtypeOptional=0,
                bOffsetOptional=None,
                vbeOutputOffsetsFeatureRankOptional=None,
                vbeBOffsetsRankPerFeatureOptional=None,
                maxB=0,
                maxBFeatureRank=0,
                vbeOutputSize=0
            )
    
    logger.info("Device mismatch grad validation test passed")

def test_offset_indices_mismatch_grad_validation():
    """测试反向算子offsets和indices大小不匹配校验"""
    dev_weights, weights_grad, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 修改offsets，使其最后一个元素与indices大小不匹配
    wrong_offsets = torch.tensor([0, 1, 3], dtype=torch.int64)
    # 如果有NPU设备，将张量移到NPU上
    if torch.npu.is_available():
        wrong_offsets = wrong_offsets.npu()
        
    with pytest.raises(RuntimeError, match="offsets last element must match indices size"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
            devWeights=dev_weights,
            grad=weights_grad,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=indices,
            offsets=wrong_offsets,
            poolingMode=0,
            indiceWeightsOptional=None,
            featureRequiresGrad=None,
            outputDtypeOptional=0,
            bOffsetOptional=None,
            vbeOutputOffsetsFeatureRankOptional=None,
            vbeBOffsetsRankPerFeatureOptional=None,
            maxB=0,
            maxBFeatureRank=0,
            vbeOutputSize=0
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