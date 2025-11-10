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

import torch

import unittest
from unittest.mock import patch

from torch_rec_v2.distributes.optimizers import (
    OptimizerArgs,
    EmbOptimType,
    string_to_opt_type,
    convert_optimizer_type,
    AdamDynamicEmbeddingOptimizerV2,
    OptimizerType
)

class TestOptimizers(unittest.TestCase):
    def test_optimizer_args_defaults(self):
        args = OptimizerArgs()
        assert args.learning_rate == 0.01
        assert args.betas[0] == 0.9
        assert args.betas[1] == 0.999
        assert args.eps == 1e-8

    def test_emb_optim_type_enum(self):
        assert EmbOptimType.ADAM.value == "adam"
        assert EmbOptimType.NONE.value == "none"
        assert str(EmbOptimType.ADAM) == "adam"


    def test_string_to_opt_type(self):
        assert string_to_opt_type("adam") == EmbOptimType.ADAM
        assert string_to_opt_type("none") == EmbOptimType.NONE

        with pytest.raises(ValueError):
            string_to_opt_type("invalid")


    def test_convert_optimizer_type(self):
        assert convert_optimizer_type(EmbOptimType.ADAM) == OptimizerType.Adam

        with pytest.raises(ValueError):
            convert_optimizer_type(EmbOptimType.NONE)


    def test_adam_optimizer_initialization(self):
        opt_args = OptimizerArgs(learning_rate=0.001, betas=[0.95, 0.995])
        optimizer = AdamDynamicEmbeddingOptimizerV2(opt_args)

        assert optimizer.get_opt_args()["lr"] == 0.001
        assert optimizer.get_opt_args()["betas"][0] == 0.95
        assert optimizer.get_opt_args()["iters"] == 0
        assert optimizer.get_state_dim(10) == 20


    def test_adam_step_increment(self):
        optimizer = AdamDynamicEmbeddingOptimizerV2(OptimizerArgs())
        assert optimizer.get_opt_args()["iters"] == 0
        optimizer.step()
        assert optimizer.get_opt_args()["iters"] == 1

    def test_set_learning_rate(self):
        optimizer = AdamDynamicEmbeddingOptimizerV2(OptimizerArgs(learning_rate=0.01))
        assert optimizer.get_opt_args()["lr"] == 0.01
        optimizer.set_learning_rate(0.005)
        assert optimizer.get_opt_args()["lr"] == 0.005


    def test_set_opt_args(self):
        optimizer = AdamDynamicEmbeddingOptimizerV2(OptimizerArgs())
        new_args = {
            "lr": 0.02,
            "iters": 100,
            "betas": (0.8, 0.99),
            "eps": 1e-7,
            "weight_decay": 0.001
        }

        optimizer.set_opt_args(new_args)
        opt_args = optimizer.get_opt_args()

        assert opt_args["lr"] == 0.02
        assert opt_args["iters"] == 100
        assert opt_args["betas"][0] == 0.8
        assert opt_args["betas"][1] == 0.99
        assert opt_args["eps"] == 1e-7
        assert opt_args["weight_decay"] == 0.001

    def test_get_state_dim(self):
        emb_dim = 128
        optimizer = AdamDynamicEmbeddingOptimizerV2(OptimizerArgs())
        assert optimizer.get_state_dim(emb_dim) == emb_dim * 2

    def test_fused_update_with_pointer_shape(self):
        optimizer = AdamDynamicEmbeddingOptimizerV2(OptimizerArgs())
        batch_size = 32
        emb_dim = 16

        grads = torch.randn(batch_size, emb_dim)
        value_ptr = torch.tensor([i for i in range(batch_size)], dtype=torch.int64)  # 模拟指针
        value_type = torch.float32  # 假设数据类型
        with patch('torch_rec_v2.distributes.optimizers.adam_dynamic_emb_optimizer.dynamic_emb_adam_with_pointer') \
                as mocked_dynamic_emb_adam_with_pointer:
            mocked_dynamic_emb_adam_with_pointer.return_value = ()
            optimizer.fused_update_with_pointer(grads, value_ptr, value_type)
            mocked_dynamic_emb_adam_with_pointer.assert_called_once()

    def test_initial_optim_states(self):
        initial_val = 0.5
        opt_args = OptimizerArgs(initial_accumulator_value=initial_val)
        optimizer = AdamDynamicEmbeddingOptimizerV2(opt_args)
        assert optimizer.get_initial_optim_states() == initial_val
        new_initial = 0.1
        optimizer.set_initial_optim_states(new_initial)
        assert optimizer.get_initial_optim_states() == new_initial
