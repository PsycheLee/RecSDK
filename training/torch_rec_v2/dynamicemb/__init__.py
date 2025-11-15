#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
# import torch_npu
# import fbgemm_gpu
# torch.ops.load_library(f"{sysconfig.get_path('platlib')}/libfbgemm_npu_api.so")
from dynamicemb_extensions import(
    InitializerArgs,
    DynamicEmbTable,
    DataType,
    EvictStrategy,
    SafeCheckMode,
    OptimizerType,
)
# import torch.ops.mxrec.load_from_pointers as load_from_pointers


__all__ = [
    InitializerArgs,
    DynamicEmbTable, 
    DataType,
    EvictStrategy,
    SafeCheckMode,
    OptimizerType,
]