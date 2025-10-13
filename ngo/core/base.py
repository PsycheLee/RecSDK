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
Base components for NGO optimization framework.

This module provides the fundamental abstract base classes and context management
for the NGO (NPU Graph Optimizer) framework.
"""

import dataclasses
import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Type, Union

import torch.fx
from sympy import N
from torch.fx import GraphModule

from ngo.utils.logger import get_logger


class ComponentState(Enum):
    """Component lifecycle states."""

    CREATED = "created"
    INITIALIZED = "initialized"
    RUNNING = "running"
    ERROR = "error"
    DESTROYED = "destroyed"


class ComponentPriority(Enum):
    """Component execution priorities."""
    LOWEST = 0
    LOW = 1
    NORMAL = 2
    HIGH = 3
    HIGHER = 4
    HIGHEST = 5


@dataclass
class ComponentMetadata:
    """Metadata for optimizer components."""

    name: str
    version: str
    description: str = ""
    author: str = ""
    dependencies: List[str] = field(default_factory=list)
    tags: Set[str] = field(default_factory=set)
    config_schema: Optional[Dict[str, Any]] = None


class OptimizerComponent(ABC):
    """
    Abstract base class for all NGO optimizer components.

    This class defines the interface and lifecycle management for all
    optimizer components in the NGO framework.
    """

    def __init__(self, metadata: ComponentMetadata):
        """
        Initialize the optimizer component.

        Args:
            metadata: Component metadata including name, version, etc.
        """
        self._metadata = metadata
        self._state = ComponentState.CREATED
        self._priority = ComponentPriority.NORMAL
        self._config: Dict[str, Any] = {}
        self._logger = get_logger()
        self._id = str(uuid.uuid4())
        self._created_time = time.time()
        self._last_execution_time: Optional[float] = None
        self._execution_count = 0
        self._error_count = 0

    @property
    def metadata(self) -> ComponentMetadata:
        """Get component metadata."""
        return self._metadata

    @property
    def state(self) -> ComponentState:
        """Get current component state."""
        return self._state

    @property
    def priority(self) -> ComponentPriority:
        """Get component priority."""
        return self._priority

    @priority.setter
    def priority(self, value: ComponentPriority) -> None:
        """Set component priority."""
        self._priority = value

    @property
    def id(self) -> str:
        """Get unique component identifier."""
        return self._id

    @property
    def config(self) -> Dict[str, Any]:
        """Get component configuration."""
        return self._config.copy()

    @property
    def execution_stats(self) -> Dict[str, Any]:
        """Get component execution statistics."""
        return {
            "created_time": self._created_time,
            "last_execution_time": self._last_execution_time,
            "execution_count": self._execution_count,
            "error_count": self._error_count,
            "uptime": (
                time.time() - self._created_time
                if self._state != ComponentState.DESTROYED
                else 0
            ),
        }

    def set_config(self, config: Dict[str, Any]) -> None:
        """
        Set component configuration.

        Args:
            config: Configuration dictionary

        Raises:
            ValueError: If configuration is invalid
        """
        if self._state in [ComponentState.RUNNING, ComponentState.DESTROYED]:
            raise ValueError(f"Cannot set config in {self._state} state")

        if not self._validate_config(config):
            raise ValueError("Invalid configuration")

        self._config = config.copy()
        self._logger.info(f"Configuration updated for {self._metadata.name}")

    def _validate_config(self, config: Dict[str, Any]) -> bool:
        """
        Validate component configuration.

        Args:
            config: Configuration to validate

        Returns:
            True if configuration is valid, False otherwise
        """
        # Basic validation - can be overridden by subclasses
        if self._metadata.config_schema:
            # Basic JSON schema validation
            try:
                json.dumps(config)  # Ensure config is JSON serializable
                # TODO: Implement proper schema validation
                return True
            except (TypeError, ValueError) as e:
                self._logger.error(f"Configuration validation failed: {e}")
                return False
        return True

    @abstractmethod
    def initialize(self) -> None:
        """
        Initialize the component.

        This method is called once before the component is used.
        Subclasses should override this method to perform initialization.

        Raises:
            RuntimeError: If initialization fails
        """
        if self._state != ComponentState.CREATED:
            raise RuntimeError(
                f"Component already initialized or in invalid state: {self._state}"
            )

        try:
            self._logger.info(f"Initializing {self._metadata.name}")
            # Subclasses should implement specific initialization logic
            self._state = ComponentState.INITIALIZED
            self._logger.info(f"Successfully initialized {self._metadata.name}")
        except Exception as e:
            self._state = ComponentState.ERROR
            self._error_count += 1
            self._logger.error(f"Failed to initialize {self._metadata.name}: {e}")
            raise RuntimeError(f"Initialization failed: {e}") from e

    @abstractmethod
    def execute(self, context: "OptimizationContext") -> Any:
        """
        Execute the component's optimization logic.

        Args:
            context: Optimization context containing execution environment

        Returns:
            Execution result

        Raises:
            RuntimeError: If execution fails
        """
        if self._state != ComponentState.INITIALIZED:
            raise RuntimeError(f"Component not ready for execution: {self._state}")

        try:
            self._state = ComponentState.RUNNING
            self._logger.info(f"Executing {self._metadata.name}")

            # Update execution stats
            self._last_execution_time = time.time()
            self._execution_count += 1

            # Subclasses should implement specific execution logic
            result = self._execute_impl(context)

            self._logger.info(f"Successfully executed {self._metadata.name}")
            return result

        except Exception as e:
            self._state = ComponentState.ERROR
            self._error_count += 1
            self._logger.error(f"Execution failed for {self._metadata.name}: {e}")
            raise RuntimeError(f"Execution failed: {e}") from e
        finally:
            if self._state == ComponentState.RUNNING:
                self._state = ComponentState.INITIALIZED

    @abstractmethod
    def _execute_impl(self, context: "OptimizationContext") -> Any:
        """
        Internal implementation of component execution.

        Subclasses must implement this method to provide specific optimization logic.

        Args:
            context: Optimization context

        Returns:
            Execution result
        """
        pass

    def reset(self) -> None:
        """Reset the component to initial state."""
        if self._state == ComponentState.DESTROYED:
            raise RuntimeError("Cannot reset destroyed component")

        self._state = ComponentState.CREATED
        self._config.clear()
        self._execution_count = 0
        self._error_count = 0
        self._logger.info(f"Reset {self._metadata.name}")

    def destroy(self) -> None:
        """Destroy the component and release resources."""
        try:
            self._logger.info(f"Destroying {self._metadata.name}")
            # Subclasses can override to clean up specific resources
            self._state = ComponentState.DESTROYED
            self._logger.info(f"Successfully destroyed {self._metadata.name}")
        except Exception as e:
            self._logger.error(f"Error destroying {self._metadata.name}: {e}")
            self._state = ComponentState.ERROR
            raise

    def __str__(self) -> str:
        """String representation of the component."""
        return f"{self._metadata.name} v{self._metadata.version} ({self._state.value})"

    def __repr__(self) -> str:
        """Detailed string representation."""
        return (
            f"{self.__class__.__name__}(name='{self._metadata.name}', "
            f"version='{self._metadata.version}', state='{self._state.value}', "
            f"id='{self._id[:8]}...')"
        )


class OptimizationContext:
    """
    Context for optimization operations.

    This class manages the execution environment and shared state
    for optimization components.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the optimization context.

        Args:
            config: Global configuration for the optimization context
        """
        self._config = config or {}
        self._data: Dict[str, Any] = {}
        self._metadata: Dict[str, Any] = {}
        self._logger = get_logger("ngo.OptimizationContext")
        self._start_time = time.time()
        self._components: Dict[str, OptimizerComponent] = {}
        self._execution_stack: List[str] = []
        self._graph_module: Optional[GraphModule] = None
        self._component_results: Dict[str, Any] = {}

    @property
    def config(self) -> Dict[str, Any]:
        """Get global configuration."""
        return self._config.copy()

    @property
    def data(self) -> Dict[str, Any]:
        """Get context data."""
        return self._data.copy()

    @property
    def graph_module(self) -> Optional[GraphModule]:
        """Get graph module."""
        return self._graph_module

    @property
    def graph_size(self) -> Optional[int]:
        """Get graph size."""
        return self._data.get("graph_size", -1)
    
    @property
    def component_results(self) -> Dict[str, Any]:
        """Get component results."""
        return self._component_results

    def get_config(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.

        Args:
            key: Configuration key
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        return self._config.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        """
        Set configuration value.

        Args:
            key: Configuration key
            value: Configuration value
        """
        self._config[key] = value
        self._logger.debug(f"Set config {key} = {value}")

    def get_data(self, key: str, default: Any = None) -> Any:
        """
        Get data value by key.

        Args:
            key: Data key
            default: Default value if key not found

        Returns:
            Data value or default
        """
        return self._data.get(key, default)

    def set_data(self, key: str, value: Any) -> None:
        """
        Set data value.

        Args:
            key: Data key
            value: Data value
        """
        self._data[key] = value
        self._logger.debug(f"Set data {key} = {value}")

    def has_data(self, key: str) -> bool:
        """
        Check if data key exists.

        Args:
            key: Data key

        Returns:
            True if key exists, False otherwise
        """
        return key in self._data

    def remove_data(self, key: str) -> bool:
        """
        Remove data key.

        Args:
            key: Data key

        Returns:
            True if key was removed, False if key didn't exist
        """
        if key in self._data:
            del self._data[key]
            self._logger.debug(f"Removed data {key}")
            return True
        return False

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """
        Get metadata value by key.

        Args:
            key: Metadata key
            default: Default value if key not found

        Returns:
            Metadata value or default
        """
        return self._metadata.get(key, default)

    def set_metadata(self, key: str, value: Any) -> None:
        """
        Set metadata value.

        Args:
            key: Metadata key
            value: Metadata value
        """
        self._metadata[key] = value
        self._logger.debug(f"Set metadata {key} = {value}")

    def set_graph_module(self, graph_module: GraphModule) -> None:
        """
        Set graph module.

        Args:
            graph_module: Graph module
        """
        self._graph_module = graph_module
        self._logger.debug(f"Set graph module")
        
    def set_component_result(self, component_name: str, result: Any) -> None:
        """
        Set component result.
        """
        self._component_results[component_name] = result
        self._logger.debug(f"Set component result {component_name} = {result}")

    def clear_graph_module(self) -> None:
        """
        Clear graph module.
        """
        self._graph_module = None
        self._logger.debug("Cleared graph module")

    def get_execution_stack(self) -> List[str]:
        """
        Get execution stack.

        Returns:
            Execution stack
        """
        return self._execution_stack.copy()

    def register_component(self, component: OptimizerComponent) -> None:
        """
        Register a component with the context.

        Args:
            component: Component to register
        """
        self._components[component.id] = component
        self._logger.debug(f"Registered component {component.metadata.name}")

    def unregister_component(self, component_id: str) -> bool:
        """
        Unregister a component from the context.

        Args:
            component_id: Component ID to unregister

        Returns:
            True if component was unregistered, False if not found
        """
        if component_id in self._components:
            component = self._components[component_id]
            del self._components[component_id]
            self._logger.debug(f"Unregistered component {component.metadata.name}")
            return True
        return False

    def get_component(self, component_id: str) -> Optional[OptimizerComponent]:
        """
        Get component by ID.

        Args:
            component_id: Component ID

        Returns:
            Component or None if not found
        """
        return self._components.get(component_id)

    def push_execution(self, component_id: str) -> None:
        """
        Push component onto execution stack.

        Args:
            component_id: Component ID
        """
        self._execution_stack.append(component_id)
        self._logger.debug(f"Pushed execution stack: {component_id}")

    def pop_execution(self) -> Optional[str]:
        """
        Pop component from execution stack.

        Returns:
            Component ID or None if stack is empty
        """
        if self._execution_stack:
            component_id = self._execution_stack.pop()
            self._logger.debug(f"Popped execution stack: {component_id}")
            return component_id
        return None

    @property
    def current_execution(self) -> Optional[str]:
        """Get current executing component ID."""
        return self._execution_stack[-1] if self._execution_stack else None

    @property
    def execution_depth(self) -> int:
        """Get current execution stack depth."""
        return len(self._execution_stack)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get context statistics.

        Returns:
            Context statistics dictionary
        """
        return {
            "uptime": time.time() - self._start_time,
            "start_time": self._start_time,
            "registered_components": len(self._components),
            "data_keys": len(self._data),
            "metadata_keys": len(self._metadata),
            "execution_depth": self.execution_depth,
            "current_execution": self.current_execution,
        }

    def clear(self) -> None:
        """Clear all context data and metadata."""
        self._data.clear()
        self._metadata.clear()
        self._execution_stack.clear()
        self._components.clear()
        self._logger.info("Context cleared")

    def copy(self) -> "OptimizationContext":
        """
        Create a copy of the context.

        Returns:
            New context with copied data
        """
        new_context = OptimizationContext(self._config.copy())
        new_context._data = self._data.copy()
        new_context._metadata = self._metadata.copy()
        new_context._components = self._components.copy()
        new_context._execution_stack = self._execution_stack.copy()
        return new_context

    def __enter__(self) -> "OptimizationContext":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        if exc_type is not None:
            self._logger.error(f"Context exited with error: {exc_val}")
        self._logger.info("Context exited")

    def __str__(self) -> str:
        """String representation of the context."""
        return f"OptimizationContext(components={len(self._components)}, data={len(self._data)})"

    def __repr__(self) -> str:
        """Detailed string representation."""
        return (
            f"OptimizationContext(config_keys={len(self._config)}, "
            f"data_keys={len(self._data)}, components={len(self._components)}, "
            f"execution_depth={self.execution_depth})"
        )
