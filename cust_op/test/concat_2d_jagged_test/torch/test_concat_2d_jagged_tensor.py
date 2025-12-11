#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
from http.cookiejar import debug

import numpy as np
import os
import random
import subprocess
import sys
import pytest


debug = False
if debug:
    seed=42
    random.seed(seed)



def concat_jagged_tensor_golden(valuesList, offsetList, max_seqlens):
    output = []
    offsetListLen = len(offsetList)
    offsetLen = len(offsetList[0])
    for j in range(offsetLen -1):
        for i in range (offsetListLen):
            for k in range(offsetList[i][j], offsetList[i][j+1]):
                output.append(valuesList[i][k])
    return np.array(output)


def random_seq_len(num: int, min_len: int=2, max_len: int = None):
    # check
    if num < 1:
        raise ValueError("num 必须大于等于 1 否则无法生成递增序列")
    if max_len is None:
        max_len = num + 1
    min_len = max(min_len, 2)
    max_len = min(max_len, num + 1)
    if min_len > max_len:
        raise ValueError(f"min_len({min_len}) 不能大于 max_len({max_len})")
    seq_len = random.randint(min_len, max_len)
    return seq_len


def generate_increasing_sequence(num: int, seq_len: int):
    """
    生成从0开始，严格递增到num的随机数组
    return:随机递增序列
    """
    # 随机选择中间元素
    middle_candidates = list(range(1, num))
    selected_middle = random.sample(middle_candidates, k=seq_len - 2)
    # 拼接并排序（确保递增）
    result = [0] + sorted(selected_middle) + [num]
    result_np = np.array(result, dtype=np.int32)
    return result_np

def gen_data(jt_num, inputs_shape, input_col, input_dtype):
    input_values = []
    for i in range(jt_num):
        input_value = np.random.uniform(1, 100, [inputs_shape[i], input_col]).astype(input_dtype)
        input_values.append(input_value)
    offsets = []
    seq_len = random_seq_len(num=min(inputs_shape), min_len=2)
    for i in range(0, jt_num):
        offset = generate_increasing_sequence(num=inputs_shape[i], seq_len=seq_len)
        offsets.append(offset)

    seqlens = []
    for i in range(jt_num):
        seqlen = []
        for j in range(len(offsets[i] - 1)):
            seqlen.append(offsets[i][j + 1] - offsets[i][j])
        seqlens.append(seqlen)

    max_seqlens_np = np.array([max(seqlen) for seqlen in seqlens], dtype=np.int32)
    return input_values, offsets, max_seqlens_np


@pytest.mark.parametrize("input_shape", [[2, 3], [20, 15]])
@pytest.mark.parametrize("input_col", [32, 16])
@pytest.mark.parametrize("input_dtype", [np.float16, np.float32])
def test_concat_jagged_tensor(inputs_shape, input_col, input_dtype):
    jt_num = len(inputs_shape)
    input_values, offsets, max_seqlens = gen_data(jt_num, inputs_shape, input_col, input_dtype)
    offsetLen = len(offsets[0])
    golden_output = concat_jagged_tensor_golden(input_values, offsets, max_seqlens)
    return golden_output


