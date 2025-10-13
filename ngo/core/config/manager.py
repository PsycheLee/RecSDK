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
NGO 的配置管理器。

该模块提供了一个简化的 ConfigManager 类来处理基本配置管理。
"""

import copy
import logging
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import toml


class ConfigError(Exception):
    """配置错误的基础异常。"""

    pass


class ConfigValidationError(ConfigError):
    """Exception raised when configuration validation fails."""

    pass


class ConfigChangeType(Enum):
    """Types of configuration changes."""

    ADDED = "added"
    MODIFIED = "modified"
    REMOVED = "removed"
    RESET = "reset"


@dataclass
class ConfigChangeEvent:
    """Event representing a configuration change."""

    path: str
    old_value: Any
    new_value: Any
    change_type: ConfigChangeType


@dataclass
class ConfigManager:
    """Simplified configuration manager for NGO."""

    def __init__(self):
        """Initialize configuration manager."""
        self.config: Dict[str, Any] = {}
        self.file_path: Optional[str] = None
        self._watchers: List[Callable[[ConfigChangeEvent], None]] = []
        self._lock = threading.RLock()
        self._logger = logging.getLogger(__name__)

        # 配置日志系统
        try:
            from ngo.utils.logger import configure_from_config
            configure_from_config(self.config)
        except ImportError:
            # 如果logger模块还没准备好，使用默认配置
            pass

    def load_file(self, file_path: str) -> None:
        """Load configuration from a TOML file.

        Args:
            file_path: Path to the configuration file

        Raises:
            ConfigError: If file cannot be loaded or parsed
        """
        try:
            with self._lock:
                path = Path(file_path)
                if not path.exists():
                    raise ConfigError(f"Configuration file not found: {file_path}")

                # Load TOML file
                with open(path, "r", encoding="utf-8") as f:
                    file_config = toml.load(f)

                # Update configuration
                self.config = file_config
                self.file_path = file_path

                # 配置日志系统
                try:
                    from ngo.utils.logger import configure_from_config
                    configure_from_config(self.config)
                except ImportError:
                    pass

                self._logger.info(f"Configuration loaded from {file_path}")

        except toml.TomlDecodeError as e:
            raise ConfigError(f"Invalid TOML format in {file_path}: {e}")
        except Exception as e:
            raise ConfigError(f"Error loading configuration from {file_path}: {e}")

    def save_file(self, file_path: Optional[str] = None) -> None:
        """Save configuration to a TOML file.

        Args:
            file_path: Path to save the configuration file. If None, uses current file_path.

        Raises:
            ConfigError: If file cannot be saved
        """
        save_path = file_path or self.file_path
        if not save_path:
            raise ConfigError("No file path specified for saving configuration")

        try:
            with self._lock:
                # Create directory if it doesn't exist
                path = Path(save_path)
                path.parent.mkdir(parents=True, exist_ok=True)

                # Save TOML file
                with open(path, "w", encoding="utf-8") as f:
                    toml.dump(self.config, f)

                self.file_path = save_path
                self._logger.info(f"Configuration saved to {save_path}")

        except Exception as e:
            raise ConfigError(f"Error saving configuration to {save_path}: {e}")

    def get(self, path: str, default: Any = None) -> Any:
        """Get a configuration value by path.

        Args:
            path: Configuration path (e.g., "core.log_level")
            default: Default value if path not found

        Returns:
            Configuration value or default
        """
        with self._lock:
            keys = path.split(".")
            value = self.config

            try:
                for key in keys:
                    value = value[key]
                return value
            except (KeyError, TypeError):
                return default

    def set(self, path: str, value: Any) -> None:
        """Set a configuration value by path.

        Args:
            path: Configuration path (e.g., "core.log_level")
            value: Value to set
        """
        with self._lock:
            # Get old value for change detection
            old_value = self.get(path)

            # Skip if value hasn't changed
            if old_value == value:
                return

            # Set the value
            keys = path.split(".")
            config = self.config

            # Navigate to parent
            for key in keys[:-1]:
                if key not in config:
                    config[key] = {}
                config = config[key]

            # Set the value
            config[keys[-1]] = value

    def from_dict(self, config: Dict[str, Any]) -> None:
        """Load configuration from dictionary.

        Args:
            config: Configuration dictionary
        """
        with self._lock:
            # Update configuration
            self.config = copy.deepcopy(config)
