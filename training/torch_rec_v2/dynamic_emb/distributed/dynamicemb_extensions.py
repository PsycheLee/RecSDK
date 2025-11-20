#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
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

import enum


# mock dynamic emb op
class InitializerArgs:
    def __init__(self, mode_value, mean, std_dev, lower, upper, value):
        self._mode_value = mode_value
        self._mean = mean
        self._std_dev = std_dev
        self._lower = lower
        self._upper = upper
        self._value = value


# mock dynamic emb op
@enum.unique
class OptimizerType(enum.Enum):
    Adam = "adam"
    Null = "null"

    def __str__(self) -> str:
        return self.value


# mock dynamic emb op
@enum.unique
class EvictStrategy(enum.Enum):
    KLru = "KLru"
    KLfu = "KLfu"
    KEpochLru = "KEpochLru"
    KEpochLfu = "KEpochLfu"
    KCustomized = "KCustomized"
