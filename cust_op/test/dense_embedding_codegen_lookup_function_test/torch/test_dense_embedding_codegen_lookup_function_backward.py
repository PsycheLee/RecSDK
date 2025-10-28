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
import os
import numpy as np

# 配置日志格式，包含文件名、函数名和行号
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(filename)s:%(lineno)d in %(funcName)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

DEVICE_ID = "npu:0"
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")


def backward_cpu(weights, weights_offsets, indices, offsets, max_d, grad_output):
    """
    CPU反向传播实现 - 直接实现反向逻辑，不依赖前向过程
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
    
    Returns:
        gradient tensor with same shape as weights
    """
    # 创建梯度张量，初始化为0，与NPU版本保持一致
    grad_weights = torch.zeros_like(weights)
    
    # 获取嵌入维度
    embedding_dim = weights.size(1) if weights.dim() > 1 else 1
    
    # 计算表数量
    num_tables = len(weights_offsets) if weights_offsets is not None else 1
    
    # 处理每个表
    for i in range(num_tables):
        # 计算当前表的索引范围
        indices_start = int(offsets[i].item()) if hasattr(offsets[i], 'item') else int(offsets[i])
        indices_end = int(offsets[i + 1].item()) if hasattr(offsets[i + 1], 'item') else int(offsets[i + 1])
        
        # 获取当前表的权重偏移量，需要除以嵌入维度得到实际的索引偏移
        weight_offset = int(weights_offsets[i].item()) // embedding_dim if weights_offsets is not None else 0
        
        # 计算当前表的大小（以嵌入向量为单位）
        if weights_offsets is not None:
            if i < num_tables - 1:
                table_size = (int(weights_offsets[i + 1].item()) - int(weights_offsets[i].item())) // embedding_dim
            else:
                table_size = (weights.size(0) * embedding_dim - int(weights_offsets[i].item())) // embedding_dim
        else:
            table_size = weights.size(0)
        
        # 处理当前表的所有索引
        for j in range(indices_start, indices_end):
            if j < len(indices):
                idx = indices[j]
                actual_idx = int(idx.item()) + weight_offset if hasattr(idx, 'item') else int(idx) + weight_offset
                
                # 检查索引是否超出总权重范围
                if actual_idx >= weights.size(0):
                    logging.warning(f"索引 {actual_idx} 超出权重张量范围 {weights.size(0)}")
                
                # 检查索引是否超出当前表范围
                raw_idx = int(idx.item()) if hasattr(idx, 'item') else int(idx)
                if raw_idx >= table_size:
                    logging.warning(f"索引 {raw_idx} 超出表 {i} 的范围 {table_size}")
                
                # 将grad_output的梯度累加到对应位置的grad_weights中
                if actual_idx < weights.size(0):
                    grad_weights[actual_idx, :max_d] += grad_output[j, :]

    return grad_weights


def backward_npu(weights, weights_offsets, indices, offsets, max_d, grad_output):
    """
    NPU反向传播实现 - 直接调用反向算子，不调用前向过程
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
    
    Returns:
        gradient tensor with same shape as weights
    """
    torch.npu.set_device(DEVICE_ID)
    
    # 参数类型验证
    # 检查indices和offsets是否为torch.Tensor类型
    if not isinstance(indices, torch.Tensor):
        raise TypeError(f"indices必须是torch.Tensor类型，但得到的是{type(indices)}")
        
    if not isinstance(offsets, torch.Tensor):
        raise TypeError(f"offsets必须是torch.Tensor类型，但得到的是{type(offsets)}")
        
    # 检查indices和offsets的数据类型是否一致且为int32或int64
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices的数据类型必须是torch.int32或torch.int64，但得到的是{indices.dtype}")
        
    if offsets.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"offsets的数据类型必须是torch.int32或torch.int64，但得到的是{offsets.dtype}")
        
    if indices.dtype != offsets.dtype:
        raise TypeError(f"indices和offsets的数据类型必须一致，但indices是{indices.dtype}，offsets是{offsets.dtype}")
    
    # Move tensors to NPU
    weights_npu = weights.to(DEVICE_ID)
    indices_npu = indices.to(DEVICE_ID)
    offsets_npu = offsets.to(DEVICE_ID)
    grad_output_npu = grad_output.to(DEVICE_ID)
    
    # 处理权重偏移量
    if weights_offsets is not None:
        # 检查weights_offsets的数据类型是否为int64
        if weights_offsets.dtype != torch.int64:
            raise TypeError(f"weights_offsets的数据类型必须是torch.int64，但得到的是{weights_offsets.dtype}")
        weights_offsets_npu = weights_offsets.to(DEVICE_ID)
    else:
        # 单表情况，创建默认偏移量
        weights_offsets_npu = torch.tensor([0], dtype=torch.int64).to(DEVICE_ID)
    
    # Prepare parameters for the custom operator
    dev_weights = weights_npu.contiguous().view(-1)  # 将权重拉平为一维张量
    
    # 直接调用反向传播函数，只传递实际需要的核心参数
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
        devWeights=dev_weights,
        grad=grad_output_npu,
        weightsOffsets=weights_offsets_npu,
        dOffsets=torch.tensor([0, max_d], dtype=torch.int32).to(DEVICE_ID),
        totalD=max_d,
        maxD=max_d,
        hashSizeCumsum=torch.tensor([0, weights.size(0)], dtype=indices.dtype).to(DEVICE_ID),
        totalHashSizeBits=0,
        indices=indices_npu,
        offsets=offsets_npu,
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
    
    # 返回梯度，需要恢复为原始形状
    # 注意：反向传播算子返回的是一个tensor_list，其中第一个元素是梯度累计结果
    return result[0].view_as(weights).detach().cpu()


def generate_test_data(num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables=1):
    """
    生成测试数据
    
    Args:
        num_embeddings: 总的嵌入向量数量
        embedding_dim: 嵌入维度
        batch_size: 批次大小
        max_seq_len: 最大序列长度
        num_tables: 表数量(默认为1表示单表)
    
    Returns:
        weights, weights_offsets, indices, offsets, max_d
    """
    # 创建权重矩阵
    weights = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)
    
    # 初始化索引和偏移量
    indices_list = []
    offsets = [0]
    
    total_tables = max(1, num_tables)
    
    # 为每个表和每个批次生成数据
    for table_id in range(total_tables):
        # 计算当前表的索引范围
        table_start = (table_id * num_embeddings) // total_tables
        table_end = ((table_id + 1) * num_embeddings) // total_tables
        table_end = min(table_end, num_embeddings)
        
        # 确保索引不会超过当前表的范围
        table_size = table_end - table_start
        if table_size <= 0:
            table_size = max(1, num_embeddings // total_tables)
            
        table_total_indices = 0
        # 为当前表的每个批次生成索引
        for batch_idx in range(batch_size):
            seq_len = min(max_seq_len, max(1, random.randint(1, max_seq_len)))
            # 在当前表的范围内生成随机索引，确保不超过表的大小
            # indices表示的就是表内索引，不是全局索引
            if table_size > 0:
                batch_indices = torch.randint(0, table_size, (seq_len,), dtype=torch.int64)
                indices_list.append(batch_indices)
                table_total_indices += len(batch_indices)
        
        # 更新偏移量 - 每个表一个偏移量值
        offsets.append(offsets[-1] + table_total_indices)
    
    # 合并所有表的索引
    indices = torch.cat(indices_list) if indices_list else torch.tensor([], dtype=torch.int64)
    offsets = torch.tensor(offsets, dtype=torch.int64)
    
    # 创建权重偏移量 - 以元素为单位而不是以嵌入向量为单位
    weights_offsets = torch.tensor([
        (i * num_embeddings) // num_tables * embedding_dim for i in range(num_tables)
    ], dtype=torch.int64)
    
    # 如果有多个表，需要调整最终的weights大小以适应所有表
    if num_tables > 1:
        final_num_embeddings = max([(i + 1) * num_embeddings // num_tables for i in range(num_tables)])
        if final_num_embeddings < num_embeddings:
            # 扩展weights张量以包含所有可能的索引
            padding_size = num_embeddings - final_num_embeddings
            padding = torch.zeros(padding_size, embedding_dim, dtype=weights.dtype)
            weights = torch.cat([weights, padding], dim=0)
    
    max_d = embedding_dim
    
    return weights, weights_offsets, indices, offsets, max_d


@pytest.mark.parametrize("num_embeddings", [50, 100, 500, 1000])
@pytest.mark.parametrize("embedding_dim", [16, 32, 64, 128])
@pytest.mark.parametrize("batch_size", [1, 4, 8])
@pytest.mark.parametrize("max_seq_len", [3, 5, 10, 20])
@pytest.mark.parametrize("num_tables", [1, 2, 3, 5])
def test_dense_embedding_codegen_lookup_function_backward(num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables):
    """
    参数化测试反向传播函数
    """
    # 生成测试数据
    weights, weights_offsets, indices, offsets, max_d = generate_test_data(
        num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables
    )
    
    # 生成grad_output
    total_indices = indices.size(0)
    grad_output = torch.randn(total_indices, max_d, dtype=torch.float32)
    
    # 打印测试信息
    logger.info(f"测试参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
                f"batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}")
    
    try:
        # 调用CPU版本
        cpu_grad = backward_cpu(weights, weights_offsets, indices, offsets, max_d, grad_output)
        
        # 调用NPU版本
        npu_grad = backward_npu(weights, weights_offsets, indices, offsets, max_d, grad_output)
        
        # 验证输出形状一致
        if cpu_grad.shape != npu_grad.shape:
            logger.error(f"输出形状不匹配: CPU {cpu_grad.shape} vs NPU {npu_grad.shape}")
            # 保存失败的测试数据
            save_failed_test_data(weights, weights_offsets, indices, offsets, grad_output, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
            raise AssertionError(f"输出形状不匹配: CPU {cpu_grad.shape} vs NPU {npu_grad.shape}")
        
        # 验证输出结果一致
        if not torch.allclose(cpu_grad, npu_grad, rtol=1e-4, atol=1e-4):
            logger.error("CPU和NPU输出不一致")
            # 保存失败的测试数据
            save_failed_test_data(weights, weights_offsets, indices, offsets, grad_output, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
            raise AssertionError("CPU和NPU输出不一致")
        
        logger.info("✓ 参数化测试通过")
    except Exception as e:
        # 保存失败的测试数据
        save_failed_test_data(weights, weights_offsets, indices, offsets, grad_output, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        raise e


def save_failed_test_data(weights, weights_offsets, indices, offsets, grad_output, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables):
    """
    保存失败的测试数据为numpy格式
    """
    # 创建保存目录
    save_dir = "failed_test_data"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 生成文件名
    filename_prefix = f"failed_test_{num_embeddings}_{embedding_dim}_{batch_size}_{max_seq_len}_{num_tables}"
    
    # 保存各个张量为numpy格式
    np.save(os.path.join(save_dir, f"{filename_prefix}_weights.npy"), weights.detach().cpu().numpy())
    if weights_offsets is not None:
        np.save(os.path.join(save_dir, f"{filename_prefix}_weights_offsets.npy"), weights_offsets.detach().cpu().numpy())
    else:
        # 保存一个空数组表示None
        np.save(os.path.join(save_dir, f"{filename_prefix}_weights_offsets.npy"), np.array([]))
    np.save(os.path.join(save_dir, f"{filename_prefix}_indices.npy"), indices.detach().cpu().numpy())
    np.save(os.path.join(save_dir, f"{filename_prefix}_offsets.npy"), offsets.detach().cpu().numpy())
    np.save(os.path.join(save_dir, f"{filename_prefix}_grad_output.npy"), grad_output.detach().cpu().numpy())
    
    logger.info(f"失败的测试数据已保存到 {save_dir} 目录下")

test_cases = [
        # (case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        # 已通过测试的2的幂次参数组合 (CASE-001 to CASE-024)
        # ("CASE-001", 64, 8, 1, 1, 1),      # 小规模2的幂次 - 通过
        # ("CASE-002", 128, 16, 1, 1, 1),    # 2的幂次，最简单情况 - 通过
        # ("CASE-003", 256, 32, 1, 1, 1),    # 更大的2的幂次 - 通过
        # ("CASE-004", 512, 64, 1, 1, 1),    # 更大的2的幂次 - 通过
        # ("CASE-005", 32, 4, 1, 1, 1),      # 更小的2的幂次 - 通过
        # ("CASE-006", 1024, 128, 1, 1, 1),  # 更大的2的幂次 - 通过
        
        # # 相同参数但增加batch_size
        # ("CASE-007", 64, 8, 2, 1, 1),      # 增加batch_size - 通过
        # ("CASE-008", 128, 16, 2, 1, 1),    # 增加batch_size - 通过
        # ("CASE-009", 256, 32, 2, 1, 1),    # 增加batch_size - 通过
        # ("CASE-010", 32, 4, 2, 1, 1),      # 增加batch_size - 通过
        # ("CASE-011", 512, 64, 2, 1, 1),    # 增加batch_size - 通过
        
        # # 相同参数但增加seq_len
        # ("CASE-012", 64, 8, 1, 2, 1),      # 增加seq_len - 通过
        # ("CASE-013", 128, 16, 1, 2, 1),    # 增加seq_len - 通过
        # ("CASE-014", 256, 32, 1, 2, 1),    # 增加seq_len - 通过
        # ("CASE-015", 32, 4, 1, 2, 1),      # 增加seq_len - 通过
        # ("CASE-016", 512, 64, 1, 2, 1),    # 增加seq_len - 通过
        
        # # 相同参数但增加batch_size和seq_len
        # ("CASE-017", 64, 8, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        # ("CASE-018", 128, 16, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        # ("CASE-019", 256, 32, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        # ("CASE-020", 32, 4, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        ("CASE-021", 64, 8, 1, 1, 2),      # 2表最简单情况 - 通过
        # ("CASE-022", 32, 4, 1, 1, 2),      # 2表更小参数 - 通过
        # ("CASE-023", 128, 16, 1, 1, 2),    # 2表简单情况 - 通过
        # ("CASE-024", 256, 32, 1, 1, 2),    # 2表简单情况 - 通过
        
        # # 新增测试用例 - 探索边界情况
        # ("CASE-025", 512, 64, 1, 1, 2),    # 2表较大参数 - 待测试
        # ("CASE-026", 64, 8, 1, 1, 3),      # 3表简单情况 - 待测试
        # ("CASE-027", 32, 4, 1, 1, 3),      # 3表更小参数 - 待测试
        # ("CASE-028", 128, 16, 1, 1, 3),    # 3表简单情况 - 待测试
        # ("CASE-029", 64, 8, 2, 1, 2),      # 2表增加batch_size - 待测试
        # ("CASE-030", 32, 4, 2, 1, 2),      # 2表更小参数增加batch_size - 待测试
        # ("CASE-031", 64, 8, 1, 2, 2),      # 2表增加seq_len - 待测试
        # ("CASE-032", 32, 4, 1, 2, 2),      # 2表更小参数增加seq_len - 待测试
        # ("CASE-033", 32, 4, 2, 2, 2),      # 2表增加batch_size和seq_len - 待测试
        # ("CASE-034", 64, 4, 1, 1, 1),      # 不同比例参数 - 待测试
        # ("CASE-035", 128, 8, 1, 1, 1),     # 不同比例参数 - 待测试
        # ("CASE-036", 256, 16, 1, 1, 1),    # 不同比例参数 - 待测试
        # ("CASE-037", 64, 8, 4, 1, 1),      # 增加更大batch_size - 待测试
        # ("CASE-038", 32, 4, 4, 1, 1),      # 小参数增加batch_size - 待测试
        # ("CASE-039", 64, 8, 1, 4, 1),      # 增加更大seq_len - 待测试
        # ("CASE-040", 32, 4, 1, 4, 1),      # 小参数增加seq_len - 待测试
        # ("CASE-041", 100, 16, 1, 1, 1),    # 原始成功用例 - 待测试
        # ("CASE-042", 100, 16, 2, 1, 1),    # 增加batch_size - 待测试
        # ("CASE-043", 100, 16, 1, 2, 1),    # 增加seq_len - 待测试
        # ("CASE-044", 64, 8, 2, 2, 3),      # 3表增加batch_size和seq_len - 待测试
        # ("CASE-045", 32, 4, 2, 2, 3),      # 3表更小参数增加batch_size和seq_len - 待测试
        # ("CASE-046", 512, 64, 2, 2, 1),    # 大参数增加batch_size和seq_len - 待测试
        # ("CASE-047", 1024, 128, 1, 1, 1),  # 最大参数 - 待测试
        # ("CASE-048", 32, 4, 1, 1, 4),      # 4表最小参数 - 待测试
        # ("CASE-049", 64, 8, 1, 1, 4),      # 4表简单情况 - 待测试
        # ("CASE-050", 32, 4, 2, 1, 3),      # 3表更小参数增加batch_size - 待测试
        
        # # 参数化扩展测试用例 (CASE-051 to CASE-100)
        # ("CASE-051", 16, 4, 1, 1, 1),      # 更小的参数 (修正embedding_dim为4)
        # ("CASE-052", 16, 4, 2, 1, 1),      # 更小的参数 + batch_size (修正embedding_dim为4)
        # ("CASE-053", 16, 4, 1, 2, 1),      # 更小的参数 + seq_len (修正embedding_dim为4)
        # ("CASE-054", 16, 4, 2, 2, 1),      # 更小的参数 + batch_size + seq_len (修正embedding_dim为4)
        # ("CASE-055", 16, 4, 1, 1, 2),      # 更小的参数 + 2 tables (修正embedding_dim为4)
        # ("CASE-056", 16, 4, 1, 1, 3),      # 更小的参数 + 3 tables (修正embedding_dim为4)
        # ("CASE-057", 16, 4, 2, 1, 2),      # 更小的参数 + batch_size + 2 tables (修正embedding_dim为4)
        # ("CASE-058", 16, 4, 1, 2, 2),      # 更小的参数 + seq_len + 2 tables (修正embedding_dim为4)
        # ("CASE-059", 16, 4, 2, 2, 2),      # 更小的参数 + batch_size + seq_len + 2 tables (修正embedding_dim为4)
        # ("CASE-060", 16, 4, 2, 2, 3),      # 更小的参数 + batch_size + seq_len + 3 tables (修正embedding_dim为4)
        
        # # 更多2的幂次参数组合
        # ("CASE-061", 8, 4, 1, 1, 1),       # 最小2的幂次参数 (修正embedding_dim为4)
        # ("CASE-062", 8, 4, 2, 1, 1),       # 最小2的幂次参数 + batch_size (修正embedding_dim为4)
        # ("CASE-063", 8, 4, 1, 2, 1),       # 最小2的幂次参数 + seq_len (修正embedding_dim为4)
        # ("CASE-064", 8, 4, 2, 2, 1),       # 最小2的幂次参数 + batch_size + seq_len (修正embedding_dim为4)
        # ("CASE-065", 8, 4, 1, 1, 2),       # 最小2的幂次参数 + 2 tables (修正embedding_dim为4)
        # ("CASE-066", 8, 4, 2, 1, 2),       # 最小2的幂次参数 + batch_size + 2 tables (修正embedding_dim为4)
        # ("CASE-067", 8, 4, 1, 2, 2),       # 最小2的幂次参数 + seq_len + 2 tables (修正embedding_dim为4)
        # ("CASE-068", 8, 4, 2, 2, 2),       # 最小2的幂次参数 + batch_size + seq_len + 2 tables (修正embedding_dim为4)
        
        # # 大参数测试
        # ("CASE-069", 2048, 256, 1, 1, 1),  # 更大的参数
        # ("CASE-070", 2048, 256, 2, 1, 1),  # 更大的参数 + batch_size
        # ("CASE-071", 2048, 256, 1, 2, 1),  # 更大的参数 + seq_len
        # ("CASE-072", 2048, 256, 2, 2, 1),  # 更大的参数 + batch_size + seq_len
        # ("CASE-073", 2048, 256, 1, 1, 2),  # 更大的参数 + 2 tables
        # ("CASE-074", 2048, 256, 2, 1, 2),  # 更大的参数 + batch_size + 2 tables
        # ("CASE-075", 2048, 256, 1, 2, 2),  # 更大的参数 + seq_len + 2 tables
        # ("CASE-076", 2048, 256, 2, 2, 2),  # 更大的参数 + batch_size + seq_len + 2 tables
        
        # # 多表测试
        # ("CASE-077", 64, 8, 1, 1, 5),      # 5 tables
        # ("CASE-078", 64, 8, 2, 1, 5),      # 5 tables + batch_size
        # ("CASE-079", 64, 8, 1, 2, 5),      # 5 tables + seq_len
        # ("CASE-080", 64, 8, 2, 2, 5),      # 5 tables + batch_size + seq_len
        # ("CASE-081", 32, 4, 1, 1, 5),      # 5 tables + 小参数
        # ("CASE-082", 32, 4, 2, 1, 5),      # 5 tables + 小参数 + batch_size
        # ("CASE-083", 32, 4, 1, 2, 5),      # 5 tables + 小参数 + seq_len
        # ("CASE-084", 32, 4, 2, 2, 5),      # 5 tables + 小参数 + batch_size + seq_len
        
        # # 更多表测试
        # ("CASE-085", 64, 8, 1, 1, 6),      # 6 tables
        # ("CASE-086", 64, 8, 1, 1, 7),      # 7 tables
        # ("CASE-087", 64, 8, 1, 1, 8),      # 8 tables
        # ("CASE-088", 32, 4, 1, 1, 6),      # 6 tables + 小参数
        # ("CASE-089", 32, 4, 1, 1, 7),      # 7 tables + 小参数
        # ("CASE-090", 32, 4, 1, 1, 8),      # 8 tables + 小参数
        
        # # 特殊比例参数
        # ("CASE-091", 128, 4, 1, 1, 1),     # embedding_dim远小于num_embeddings
        # ("CASE-092", 128, 4, 2, 1, 1),     # embedding_dim远小于num_embeddings + batch_size
        # ("CASE-093", 128, 4, 1, 2, 1),     # embedding_dim远小于num_embeddings + seq_len
        # ("CASE-094", 128, 4, 2, 2, 1),     # embedding_dim远小于num_embeddings + batch_size + seq_len
        # ("CASE-095", 32, 64, 1, 1, 1),     # embedding_dim远大于num_embeddings
        # ("CASE-096", 32, 64, 2, 1, 1),     # embedding_dim远大于num_embeddings + batch_size
        # ("CASE-097", 32, 64, 1, 2, 1),     # embedding_dim远大于num_embeddings + seq_len
        # ("CASE-098", 32, 64, 2, 2, 1),     # embedding_dim远大于num_embeddings + batch_size + seq_len
        
        # # 极端batch_size和seq_len
        # ("CASE-099", 64, 8, 8, 1, 1),      # 大batch_size
        # ("CASE-100", 64, 8, 1, 8, 1),      # 大seq_len
        
        # # 质数参数测试用例 (CASE-101 to CASE-150)
        # ("CASE-101", 17, 4, 1, 1, 1),      # 质数参数 (修正embedding_dim为4)
        # ("CASE-102", 19, 8, 1, 1, 1),      # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-103", 23, 8, 1, 1, 1),      # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-104", 29, 12, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-105", 31, 16, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-106", 37, 20, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-107", 41, 24, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-108", 43, 28, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-109", 47, 32, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-110", 53, 36, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        
        # # 质数参数 + 多表
        # ("CASE-111", 17, 4, 1, 1, 2),      # 质数参数 + 2 tables (修正embedding_dim为4)
        # ("CASE-112", 19, 8, 1, 1, 3),      # 质数参数 + 3 tables (修正embedding_dim为4的倍数)
        # ("CASE-113", 23, 8, 1, 1, 5),      # 质数参数 + 5 tables (修正embedding_dim为4的倍数)
        # ("CASE-114", 29, 12, 1, 1, 7),     # 质数参数 + 7 tables (修正embedding_dim为4的倍数)
        # ("CASE-115", 31, 16, 1, 1, 11),    # 质数参数 + 11 tables (修正embedding_dim为4的倍数)
        
        # # 质数参数 + batch_size/seq_len
        # ("CASE-116", 17, 4, 2, 1, 1),      # 质数参数 + batch_size (修正embedding_dim为4)
        # ("CASE-117", 19, 8, 1, 2, 1),      # 质数参数 + seq_len (修正embedding_dim为4的倍数)
        # ("CASE-118", 23, 8, 2, 2, 1),      # 质数参数 + batch_size + seq_len (修正embedding_dim为4的倍数)
        # ("CASE-119", 29, 12, 3, 1, 1),     # 质数参数 + batch_size (修正embedding_dim为4的倍数)
        # ("CASE-120", 31, 16, 1, 3, 1),     # 质数参数 + seq_len (修正embedding_dim为4的倍数)
        
        # # 更大的质数参数
        # ("CASE-121", 67, 40, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-122", 71, 44, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-123", 73, 48, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-124", 79, 52, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-125", 83, 56, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-126", 89, 60, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-127", 97, 64, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-128", 101, 68, 1, 1, 1),    # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-129", 103, 72, 1, 1, 1),    # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-130", 107, 76, 1, 1, 1),    # 大质数参数 (修正embedding_dim为4的倍数)
        
        # # 质数参数组合 + 多表
        # ("CASE-131", 67, 40, 1, 1, 2),     # 大质数参数 + 2 tables (修正embedding_dim为4的倍数)
        # ("CASE-132", 71, 44, 1, 1, 3),     # 大质数参数 + 3 tables (修正embedding_dim为4的倍数)
        # ("CASE-133", 73, 48, 1, 1, 5),     # 大质数参数 + 5 tables (修正embedding_dim为4的倍数)
        # ("CASE-134", 79, 52, 1, 1, 7),     # 大质数参数 + 7 tables (修正embedding_dim为4的倍数)
        # ("CASE-135", 83, 56, 1, 1, 11),    # 大质数参数 + 11 tables (修正embedding_dim为4的倍数)
        
        # # 特殊数值测试 (CASE-136 to CASE-200)
        # ("CASE-136", 99, 12, 1, 1, 1),     # 99和12的组合 (修正embedding_dim为4的倍数)
        # ("CASE-137", 101, 16, 1, 1, 1),    # 101和16的组合 (修正embedding_dim为4的倍数)
        # ("CASE-138", 121, 16, 1, 1, 1),    # 121(11^2)和16的组合 (修正embedding_dim为4的倍数)
        # ("CASE-139", 125, 8, 1, 1, 1),     # 125(5^3)和8的组合 (修正embedding_dim为4的倍数)
        # ("CASE-140", 169, 20, 1, 1, 1),    # 169(13^2)和20的组合 (修正embedding_dim为4的倍数)
        # ("CASE-141", 289, 24, 1, 1, 1),    # 289(17^2)和24的组合 (修正embedding_dim为4的倍数)
        # ("CASE-142", 361, 28, 1, 1, 1),    # 361(19^2)和28的组合 (修正embedding_dim为4的倍数)
        # ("CASE-143", 529, 32, 1, 1, 1),    # 529(23^2)和32的组合 (修正embedding_dim为4的倍数)
        # ("CASE-144", 841, 36, 1, 1, 1),    # 841(29^2)和36的组合 (修正embedding_dim为4的倍数)
        # ("CASE-145", 961, 40, 1, 1, 1),    # 961(31^2)和40的组合 (修正embedding_dim为4的倍数)
        
        # # 特殊数值 + 多表
        # ("CASE-146", 99, 12, 1, 1, 2),     # 特殊数值 + 2 tables (修正embedding_dim为4的倍数)
        # ("CASE-147", 121, 16, 1, 1, 3),    # 特殊数值 + 3 tables (修正embedding_dim为4的倍数)
        # ("CASE-148", 169, 20, 1, 1, 5),    # 特殊数值 + 5 tables (修正embedding_dim为4的倍数)
        # ("CASE-149", 289, 24, 1, 1, 7),    # 特殊数值 + 7 tables (修正embedding_dim为4的倍数)
        # ("CASE-150", 361, 28, 1, 1, 11),   # 特殊数值 + 11 tables (修正embedding_dim为4的倍数)
        
        # # 极端多表测试 (CASE-201 to CASE-250)
        # ("CASE-201", 32, 4, 1, 1, 13),     # 13 tables
        # ("CASE-202", 32, 4, 1, 1, 17),     # 17 tables
        # ("CASE-203", 32, 4, 1, 1, 19),     # 19 tables
        # ("CASE-204", 32, 4, 1, 1, 23),     # 23 tables
        # ("CASE-205", 32, 4, 1, 1, 29),     # 29 tables
        # ("CASE-206", 32, 4, 1, 1, 31),     # 31 tables
        # ("CASE-207", 32, 4, 1, 1, 37),     # 37 tables
        # ("CASE-208", 32, 4, 1, 1, 41),     # 41 tables
        # ("CASE-209", 32, 4, 1, 1, 43),     # 43 tables
        # ("CASE-210", 32, 4, 1, 1, 47),     # 47 tables
        
        # # 极端多表 + batch_size/seq_len
        # ("CASE-211", 32, 4, 2, 1, 13),     # 13 tables + batch_size
        # ("CASE-212", 32, 4, 1, 2, 17),     # 17 tables + seq_len
        # ("CASE-213", 32, 4, 2, 2, 19),     # 19 tables + batch_size + seq_len
        # ("CASE-214", 32, 4, 3, 1, 23),     # 23 tables + batch_size
        # ("CASE-215", 32, 4, 1, 3, 29),     # 29 tables + seq_len
        
        # # 接近限制的多表测试
        # ("CASE-216", 32, 4, 1, 1, 64),     # 64 tables
        # ("CASE-217", 32, 4, 1, 1, 128),    # 128 tables
        # ("CASE-218", 32, 4, 1, 1, 256),    # 256 tables
        # ("CASE-219", 32, 4, 1, 1, 512),    # 512 tables
        # ("CASE-220", 32, 4, 1, 1, 1024),   # 1024 tables (最大限制)
        
        # # 接近限制的多表 + batch_size/seq_len
        # ("CASE-221", 32, 4, 2, 1, 64),     # 64 tables + batch_size
        # ("CASE-222", 32, 4, 1, 2, 128),    # 128 tables + seq_len
        # ("CASE-223", 32, 4, 2, 2, 256),    # 256 tables + batch_size + seq_len
        # ("CASE-224", 32, 4, 3, 1, 512),    # 512 tables + batch_size
        # ("CASE-225", 32, 4, 1, 3, 1024),   # 1024 tables + seq_len
        
        # # 极限值测试用例 - 确保num_embeddings > num_tables(<=1024) (CASE-251 to CASE-300)
        # ("CASE-251", 2048, 128, 1, 1, 1024),  # 最大num_tables
        # ("CASE-252", 2048, 128, 2, 1, 1024),  # 最大num_tables + batch_size
        # ("CASE-253", 2048, 128, 1, 2, 1024),  # 最大num_tables + seq_len
        # ("CASE-254", 2048, 128, 2, 2, 1024),  # 最大num_tables + batch_size + seq_len
        # ("CASE-255", 1025, 16, 1, 1, 1024),   # 刚好满足num_embeddings > num_tables
        # ("CASE-256", 1025, 16, 2, 1, 1024),   # 刚好满足num_embeddings > num_tables + batch_size
        # ("CASE-257", 1025, 16, 1, 2, 1024),   # 刚好满足num_embeddings > num_tables + seq_len
        # ("CASE-258", 1025, 16, 2, 2, 1024),   # 刚好满足num_embeddings > num_tables + batch_size + seq_len
        # ("CASE-259", 1024, 8, 1, 1, 512),     # num_embeddings == num_tables * 2
        # ("CASE-260", 1024, 8, 2, 1, 512),     # num_embeddings == num_tables * 2 + batch_size
        # ("CASE-261", 1024, 8, 1, 2, 512),     # num_embeddings == num_tables * 2 + seq_len
        # ("CASE-262", 1024, 8, 2, 2, 512),     # num_embeddings == num_tables * 2 + batch_size + seq_len
        # ("CASE-263", 512, 4, 1, 1, 256),      # num_embeddings == num_tables * 2
        # ("CASE-264", 512, 4, 2, 1, 256),      # num_embeddings == num_tables * 2 + batch_size
        # ("CASE-265", 512, 4, 1, 2, 256),      # num_embeddings == num_tables * 2 + seq_len
        # ("CASE-266", 512, 4, 2, 2, 256),      # num_embeddings == num_tables * 2 + batch_size + seq_len
        # ("CASE-267", 256, 4, 1, 1, 128),      # num_embeddings == num_tables * 2 (修正embedding_dim为4的倍数)
        # ("CASE-268", 256, 4, 2, 1, 128),      # num_embeddings == num_tables * 2 + batch_size (修正embedding_dim为4的倍数)
        # ("CASE-269", 256, 4, 1, 2, 128),      # num_embeddings == num_tables * 2 + seq_len (修正embedding_dim为4的倍数)
        # ("CASE-270", 256, 4, 2, 2, 128),      # num_embeddings == num_tables * 2 + batch_size + seq_len (修正embedding_dim为4的倍数)
        
        # # 更多极限值测试
        # ("CASE-271", 4096, 256, 1, 1, 1024),  # 超大num_embeddings + 最大num_tables
        # ("CASE-272", 4096, 256, 2, 1, 1024),  # 超大num_embeddings + 最大num_tables + batch_size
        # ("CASE-273", 4096, 256, 1, 2, 1024),  # 超大num_embeddings + 最大num_tables + seq_len
        # ("CASE-274", 4096, 256, 2, 2, 1024),  # 超大num_embeddings + 最大num_tables + batch_size + seq_len
        # ("CASE-275", 8192, 512, 1, 1, 1024),  # 极大num_embeddings + 最大num_tables
        # ("CASE-276", 8192, 512, 2, 1, 1024),  # 极大num_embeddings + 最大num_tables + batch_size
        # ("CASE-277", 8192, 512, 1, 2, 1024),  # 极大num_embeddings + 最大num_tables + seq_len
        # ("CASE-278", 8192, 512, 2, 2, 1024),  # 极大num_embeddings + 最大num_tables + batch_size + seq_len
        
        # # 中等极限值测试
        # ("CASE-279", 2000, 64, 1, 1, 512),    # 中等num_embeddings + 中等num_tables
        # ("CASE-280", 2000, 64, 2, 1, 512),    # 中等num_embeddings + 中等num_tables + batch_size
        # ("CASE-281", 2000, 64, 1, 2, 512),    # 中等num_embeddings + 中等num_tables + seq_len
        # ("CASE-282", 2000, 64, 2, 2, 512),    # 中等num_embeddings + 中等num_tables + batch_size + seq_len
        # ("CASE-283", 1500, 32, 1, 1, 256),    # 中等num_embeddings + 中等num_tables
        # ("CASE-284", 1500, 32, 2, 1, 256),    # 中等num_embeddings + 中等num_tables + batch_size
        # ("CASE-285", 1500, 32, 1, 2, 256),    # 中等num_embeddings + 中等num_tables + seq_len
        # ("CASE-286", 1500, 32, 2, 2, 256),    # 中等num_embeddings + 中等num_tables + batch_size + seq_len
        # ("CASE-287", 1200, 16, 1, 1, 128),    # 中等num_embeddings + 中等num_tables
        # ("CASE-288", 1200, 16, 2, 1, 128),    # 中等num_embeddings + 中等num_tables + batch_size
        # ("CASE-289", 1200, 16, 1, 2, 128),    # 中等num_embeddings + 中等num_tables + seq_len
        # ("CASE-290", 1200, 16, 2, 2, 128),    # 中等num_embeddings + 中等num_tables + batch_size + seq_len
        
        # # 特殊比例极限值测试
        # ("CASE-291", 1028, 4, 1, 1, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim(4)
        # ("CASE-292", 1028, 4, 2, 1, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim + batch_size
        # ("CASE-293", 1028, 4, 1, 2, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim + seq_len
        # ("CASE-294", 1028, 4, 2, 2, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim + batch_size + seq_len
        # ("CASE-295", 2048, 4, 1, 1, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim
        # ("CASE-296", 2048, 4, 2, 1, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim + batch_size
        # ("CASE-297", 2048, 4, 1, 2, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim + seq_len
        # ("CASE-298", 2048, 4, 2, 2, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim + batch_size + seq_len
        
        # # 边界值测试
        # ("CASE-299", 1025, 8, 4, 4, 1024),    # 刚好满足条件 + 大batch_size + 大seq_len
        # ("CASE-300", 4096, 128, 4, 4, 1024),  # 超大参数组合
    ]
@pytest.mark.parametrize("test_case, num_embeddings, embedding_dim, batch_size, seq_len, num_tables", test_cases)
def test_xxx(test_case, num_embeddings, embedding_dim, batch_size, seq_len, num_tables):
    test_dense_embedding_codegen_lookup_function_backward(num_embeddings, embedding_dim, batch_size, seq_len, num_tables)