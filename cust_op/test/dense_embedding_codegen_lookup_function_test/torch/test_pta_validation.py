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

import logging
import random
import sysconfig
import torch
import pytest
import fbgemm_gpu
# 加载NPU库
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEVICE_ID = "npu:0"

def create_test_data():
    """创建标准测试数据"""
    # 检查NPU是否可用
    if not torch.npu.is_available():
        pytest.skip("NPU is not available, skipping NPU-only tests")
    
    # 标准输入数据
    dev_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32).to(DEVICE_ID)
    weights_offsets = torch.tensor([0, 3, 6], dtype=torch.int64).to(DEVICE_ID)
    d_offsets = torch.tensor([0, 2, 4], dtype=torch.int32).to(DEVICE_ID)
    hash_size_cumsum = torch.tensor([0, 2, 4], dtype=torch.int64).to(DEVICE_ID)
    indices = torch.tensor([0, 1, 1, 0], dtype=torch.int64).to(DEVICE_ID)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64).to(DEVICE_ID)
    
    return dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets

def test_standard_inputs():
    """测试标准输入 - 应该正常运行"""
    dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 调用算子
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function(
        devWeights=dev_weights,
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
    assert result.shape == (4, 2)  # indices长度为4，max_D为2
    logger.info("Standard inputs test passed")

def test_empty_tensor_validation():
    """测试空张量输入校验"""
    dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试空的dev_weights
    empty_dev_weights = torch.tensor([], dtype=torch.float32).to(DEVICE_ID)
        
    with pytest.raises(RuntimeError, match=r".*devWeights tensor must be non-empty.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=empty_dev_weights,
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
    
    # 测试空的indices
    empty_indices = torch.tensor([], dtype=torch.int64).to(DEVICE_ID)
        
    with pytest.raises(RuntimeError, match=r".*indices tensor must be non-empty.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=dev_weights,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=empty_indices,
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
    
    logger.info("Empty tensor validation test passed")

def test_wrong_dimension_validation():
    """测试错误维度输入校验"""
    dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试错误的dev_weights维度 (应该是1D，但提供2D)
    wrong_dim_dev_weights = dev_weights.reshape(2, 3)
    with pytest.raises(RuntimeError, match=r".*devWeights must be 1D.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=wrong_dim_dev_weights,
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
    
    # 测试错误的indices维度 (应该是1D，但提供2D)
    wrong_dim_indices = indices.reshape(2, 2)
    with pytest.raises(RuntimeError, match=r".*indices must be 1D.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=dev_weights,
            weightsOffsets=weights_offsets,
            dOffsets=d_offsets,
            totalD=4,
            maxD=2,
            hashSizeCumsum=hash_size_cumsum,
            totalHashSizeBits=2,
            indices=wrong_dim_indices,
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
    
    logger.info("Wrong dimension validation test passed")

def test_wrong_dtype_validation():
    """测试错误数据类型输入校验"""
    dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试错误的dev_weights数据类型 (应该是float32，但提供int64)
    wrong_dtype_dev_weights = dev_weights.to(torch.int64)
    with pytest.raises(RuntimeError, match=r".*devWeights must be float type.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=wrong_dtype_dev_weights,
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
    
    logger.info("Wrong dtype validation test passed")

def test_device_mismatch_validation():
    """测试设备不匹配校验"""
    dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 测试设备不匹配 (CPU tensors with NPU tensors)
    cpu_dev_weights = dev_weights.cpu()
    cpu_weights_offsets = weights_offsets.cpu()
        
    with pytest.raises(RuntimeError, match=r".*weightsOffsets device mismatch.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=cpu_dev_weights,
            weightsOffsets=cpu_weights_offsets,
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
    
    logger.info("Device mismatch validation test passed")

def test_offset_indices_mismatch_validation():
    """测试offsets和indices大小不匹配校验"""
    dev_weights, weights_offsets, d_offsets, hash_size_cumsum, indices, offsets = create_test_data()
    
    # 修改offsets，使其最后一个元素与indices大小不匹配
    wrong_offsets = torch.tensor([0, 1, 3], dtype=torch.int64).to(DEVICE_ID)
        
    with pytest.raises(RuntimeError, match=r".*offsets last element must match indices size.*"):
        torch.ops.mxrec.dense_embedding_codegen_lookup_function(
            devWeights=dev_weights,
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
    
    logger.info("Offset-indices mismatch validation test passed")

if __name__ == "__main__":
    # 检查NPU是否可用
    if not torch.npu.is_available():
        print("NPU is not available, skipping NPU-only tests")
        exit(0)
        
    test_standard_inputs()
    test_empty_tensor_validation()
    test_wrong_dimension_validation()
    test_wrong_dtype_validation()
    test_device_mismatch_validation()
    test_offset_indices_mismatch_validation()
    logger.info("All PTA validation tests passed!")