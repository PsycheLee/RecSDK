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

import pytest

from dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbInitializerMode,
    DynamicEmbInitializerArgs,
    DynamicEmbScoreStrategy,
    DynamicEmbCheckMode,
    DynamicEmbTableOptions,
    DynamicEmbEvictStrategy,
    next_power_of_2,
)
from dynamic_emb_extensions import InitializerArgs


class TestDynamicEmbInitializerMode:
    @staticmethod
    def test_ok():
        assert DynamicEmbInitializerMode.NORMAL.value == "normal"
        assert DynamicEmbInitializerMode.TRUNCATED_NORMAL.value == "truncated_normal"
        assert DynamicEmbInitializerMode.UNIFORM.value == "uniform"
        assert DynamicEmbInitializerMode.CONSTANT.value == "constant"
        assert DynamicEmbInitializerMode.DEBUG.value == "debug"


class TestDynamicEmbEvictStrategy:
    @staticmethod
    def test_ok():
        assert DynamicEmbEvictStrategy.LRU.value.value == 0
        assert DynamicEmbEvictStrategy.LFU.value.value == 1
        assert DynamicEmbEvictStrategy.EPOCH_LRU.value.value == 2
        assert DynamicEmbEvictStrategy.EPOCH_LFU.value.value == 3
        assert DynamicEmbEvictStrategy.CUSTOMIZED.value.value == 4


class TestDynamicEmbInitializerArgs:
    @staticmethod
    def test_init_ok():
        init_args = DynamicEmbInitializerArgs()
        assert isinstance(init_args.as_ctype(), InitializerArgs)

    @staticmethod
    def test_eq_isinstance_err():
        init_args = DynamicEmbInitializerArgs()
        other_args = "xxxx"
        assert init_args.__eq__(other_args) is NotImplementedError

    @staticmethod
    def test_eq_normal_ok():
        init_args = DynamicEmbInitializerArgs()
        other_args = DynamicEmbInitializerArgs()
        assert init_args.__eq__(other_args)

    @staticmethod
    def test_eq_not_normal_ok():
        init_args = DynamicEmbInitializerArgs()
        other_args = DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.CONSTANT)
        assert init_args.__eq__(other_args)

    @staticmethod
    def test_ne_isinstance_err():
        init_args = DynamicEmbInitializerArgs()
        other_args = "xxx"
        assert init_args.__ne__(other_args) is NotImplementedError

    @staticmethod
    def test_ne_ok():
        init_args = DynamicEmbInitializerArgs()
        other_args = DynamicEmbInitializerArgs(mean=2.0)
        assert init_args.__ne__(other_args)


class TestDynamicEmbScoreStrategy:
    @staticmethod
    def test_ok():
        assert DynamicEmbScoreStrategy.TIMESTAMP == 0
        assert DynamicEmbScoreStrategy.STEP == 1
        assert DynamicEmbScoreStrategy.CUSTOMIZED == 2
        assert DynamicEmbScoreStrategy.LFU == 3


class TestDynamicEmbCheckMode:
    @staticmethod
    def test_ok():
        assert DynamicEmbCheckMode.ERROR == 0
        assert DynamicEmbCheckMode.WARNING == 1
        assert DynamicEmbCheckMode.IGNORE == 2


class TestDynamicEmbTableOptions:
    @staticmethod
    def test_init_ok():
        de_table_opt = DynamicEmbTableOptions(init_capacity=3)
        assert de_table_opt.training

    @staticmethod
    def test_eval_initializer_args_not_normal_err():
        with pytest.raises(ValueError):
            DynamicEmbTableOptions(
                eval_initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.CONSTANT)
            )

    @staticmethod
    def test_eq_isinstance_err():
        de_table_opt = DynamicEmbTableOptions()
        other_table_opt = "xxx"
        assert de_table_opt.__eq__(other_table_opt) is NotImplementedError

    @staticmethod
    def test_eq_ok():
        de_table_opt = DynamicEmbTableOptions()
        other_table_opt = DynamicEmbTableOptions()
        assert de_table_opt.__eq__(other_table_opt)

    @staticmethod
    def test_ne_isinstance_err():
        de_table_opt = DynamicEmbTableOptions()
        other_table_opt = "xxx"
        assert de_table_opt.__ne__(other_table_opt) is NotImplementedError

    @staticmethod
    def test_ne_ok():
        de_table_opt = DynamicEmbTableOptions()
        other_table_opt = DynamicEmbTableOptions()
        assert not de_table_opt.__ne__(other_table_opt)


class TestNextPowerOf2:
    @staticmethod
    def test_n_is_0():
        assert next_power_of_2(0) == 1

    @staticmethod
    def test_n_is_already_a_power_of_2():
        assert next_power_of_2(2) == 2

    @staticmethod
    def test_n_is_3():
        assert next_power_of_2(3) == 4
