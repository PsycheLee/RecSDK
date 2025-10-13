# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
配置管理系统的单元测试。

测试简化的 ConfigManager 和相关组件。
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import toml

from ngo.core.config import (
    ConfigChangeType, ConfigError, ConfigManager, ConfigValidationError
)


class TestConfigManager:
    """ConfigManager 的测试用例。"""

    def test_创建管理器(self):
        """测试创建 ConfigManager。"""
        manager = ConfigManager()
        assert manager.config is not None
        # ConfigManager 以空配置开始，从文件加载配置
        assert isinstance(manager.config, dict)

    def test_获取设置值(self):
        """测试获取和设置配置值。"""
        manager = ConfigManager()

        # 测试获取不存在的值
        assert manager.get("nonexistent.key") is None
        assert manager.get("nonexistent.key", "default") == "default"

        # 测试设置值
        manager.set("core.log_level", "DEBUG")
        assert manager.get("core.log_level") == "DEBUG"

        # 测试设置嵌套值
        manager.set("new.section.value", 42)
        assert manager.get("new.section.value") == 42

    def test_加载保存文件(self):
        """测试加载和保存配置文件。"""
        manager = ConfigManager()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            test_config = {
                "core": {"log_level": "DEBUG", "max_workers": 8},
                "test": {"value": 42},
            }
            toml.dump(test_config, f)
            temp_file = f.name

        try:
            # 测试加载文件
            manager.load_file(temp_file)
            assert manager.get("core.log_level") == "DEBUG"
            assert manager.get("core.max_workers") == 8
            assert manager.get("test.value") == 42

            # 测试保存文件
            manager.set("test.new_value", "hello")
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".toml", delete=False
            ) as f:
                save_file = f.name

            manager.save_file(save_file)

            # 验证保存的内容
            with open(save_file, "r") as f:
                saved_config = toml.load(f)
            assert saved_config["test"]["new_value"] == "hello"

            os.unlink(save_file)

        finally:
            os.unlink(temp_file)
