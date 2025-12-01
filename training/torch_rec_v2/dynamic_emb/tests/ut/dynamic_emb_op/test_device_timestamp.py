#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

import time

import pytest
import torch

import dynamic_emb_extensions as demb


def get_device_timestamp():
    """获取设备时间戳"""
    return demb.device_timestamp()


def test_device_timestamp_basic():
    """测试基本功能"""
    # 获取时间戳
    ts1 = get_device_timestamp()
    assert isinstance(ts1, int)
    # 等待一小段时间
    time.sleep(0.01)
    # 再次获取时间戳
    ts2 = get_device_timestamp()
    # 验证时间戳递增
    assert ts2 > ts1, "时间戳应该递增"
    

def test_device_timestamp_multiple_calls():
    """测试多次调用的一致性"""
    # 连续获取多个时间戳
    timestamps = []
    for _ in range(10):
        ts = get_device_timestamp()
        timestamps.append(ts)
        time.sleep(0.001)  # 等待1ms
    
    # 验证所有时间戳都是递增的
    for i in range(1, len(timestamps)):
        assert timestamps[i] > timestamps[i-1], f"时间戳应该递增，但在索引{i}处发现问题"
