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
优化引擎的单元测试。

测试简化的 OptimizationEngine 和 ExecutionResult 功能。
"""

import time
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ngo.core.base import (
    ComponentMetadata, ComponentPriority, OptimizerComponent
)
from ngo.core.engine import (
    EngineError, ExecutionError, ExecutionResult, OptimizationEngine
)
from ngo.core.unified_registry import UnifiedRegistry, get_registry, clear_registry


class MockOptimizerComponent(OptimizerComponent):
    """用于测试的模拟优化器组件。"""

    def __init__(self, metadata: ComponentMetadata, **kwargs):
        super().__init__(metadata)
        self.executed = False
        self.should_fail = False

    def initialize(self) -> None:
        """初始化组件。"""
        # 简单的初始化实现
        pass

    def execute(self, context) -> Any:
        """执行组件。"""
        if self.should_fail:
            raise RuntimeError("模拟组件失败")
        self.executed = True
        return {"success": True, "component": self.metadata.name}

    def _execute_impl(self, context) -> Any:
        """组件执行的内部实现。"""
        if self.should_fail:
            raise RuntimeError("模拟组件失败")
        self.executed = True
        return {"success": True, "component": self.metadata.name}


class TestExecutionResult:
    """测试 ExecutionResult 功能。"""

    def test_执行结果创建(self):
        """测试执行结果创建。"""
        result = ExecutionResult(
            success=True,
            execution_time=0.1,
            components_executed=2
        )

        assert result.success is True
        assert result.execution_time == 0.1
        assert result.components_executed == 2
        assert len(result.errors) == 0
        assert len(result.warnings) == 0

    def test_包含错误的执行结果(self):
        """测试包含错误的执行结果。"""
        result = ExecutionResult(
            success=False,
            execution_time=0.2,
            components_executed=1,
            errors=["组件失败"]
        )

        assert result.success is False
        assert len(result.errors) == 1
        assert "组件失败" in result.errors


class TestOptimizationEngine:
    """测试 OptimizationEngine 功能。"""

    def test_引擎初始化(self):
        """测试引擎初始化。"""
        registry = UnifiedRegistry()
        engine = OptimizationEngine(registry)

        assert engine.registry is registry
        assert engine.context is not None
        assert engine.performance_metrics["total_executions"] == 0

    def test_使用默认注册器的引擎(self):
        """测试使用默认注册器的引擎。"""
        engine = OptimizationEngine()

        assert engine.registry is not None
        assert isinstance(engine.registry, UnifiedRegistry)

    def test_引擎初始化功能(self):
        """测试引擎初始化功能。"""
        engine = OptimizationEngine()

        # 不应该抛出任何异常
        engine.initialize()

        # 测试性能指标
        metrics = engine.performance_metrics
        assert metrics["total_executions"] == 0

    def test_引擎执行无组件(self):
        """测试引擎执行无组件的情况。"""
        # 清除全局注册表，然后创建干净的注册器
        clear_registry()
        engine = OptimizationEngine()

        result = engine.execute()

        assert result.success is True
        assert result.components_executed == 0
        assert result.execution_time > 0

    def test_引擎执行模拟组件(self):
        """测试引擎执行模拟组件。"""
        # 创建模拟组件
        metadata = ComponentMetadata(
            name="test_component",
            version="1.0.0",
            description="测试组件"
        )
        mock_component = MockOptimizerComponent(metadata)

        # 直接在注册表中注册组件
        registry = UnifiedRegistry()
        from ngo.core.unified_registry import RegistrationInfo, RegistrationPhase
        registration_info = RegistrationInfo(
            name="test_component",
            component_class=MockOptimizerComponent,
            component_type="pass",
            enabled=True,
            priority=5,
            phase=RegistrationPhase.BOTH,
            metadata=metadata,
            instance=mock_component
        )
        registry._registrations["test_component"] = registration_info
        registry._pass_registrations["test_component"] = registration_info

        # 创建引擎并执行
        engine = OptimizationEngine(registry)
        result = engine.execute(["test_component"])

        assert result.success is True
        assert result.components_executed == 1
        assert mock_component.executed is True

    def test_引擎执行失败组件(self):
        """测试引擎执行失败组件。"""
        # 创建失败的模拟组件
        metadata = ComponentMetadata(
            name="failing_component",
            version="1.0.0",
            description="失败的测试组件"
        )
        mock_component = MockOptimizerComponent(metadata)
        mock_component.should_fail = True

        # 直接在注册表中注册组件
        registry = UnifiedRegistry()
        from ngo.core.unified_registry import RegistrationInfo, RegistrationPhase
        registration_info = RegistrationInfo(
            name="failing_component",
            component_class=MockOptimizerComponent,
            component_type="pass",
            enabled=True,
            priority=5,
            phase=RegistrationPhase.BOTH,
            metadata=metadata,
            instance=mock_component
        )
        registry._registrations["failing_component"] = registration_info
        registry._pass_registrations["failing_component"] = registration_info

        # 创建引擎并执行
        engine = OptimizationEngine(registry)
        result = engine.execute(["failing_component"])

        assert result.success is False
        assert result.components_executed == 0
        assert len(result.errors) == 1
        assert "模拟组件失败" in result.errors[0]

    def test_引擎执行带配置(self):
        """测试引擎执行带配置。"""
        # 清除全局注册表以避免其他测试的失败组件影响
        clear_registry()
        engine = OptimizationEngine()

        config = {"test_key": "test_value"}
        result = engine.execute(config=config)

        assert result.success is True
        # 检查配置是否已应用到上下文
        assert engine.context.get_config("execution_config") == config

    def test_引擎重置(self):
        """测试引擎重置。"""
        engine = OptimizationEngine()

        # 设置一些上下文数据
        engine.context.set_data("test", "value")

        # 重置引擎
        engine.reset()

        # 上下文应该被清空
        assert engine.context.get_data("test") is None

    def test_引擎获取状态(self):
        """测试引擎状态。"""
        engine = OptimizationEngine()

        status = engine.get_status()

        assert "total_executions" in status
        assert "successful_executions" in status
        assert "failed_executions" in status
        assert "average_execution_time" in status
        assert "registry_components" in status

    def test_引擎字符串表示(self):
        """测试引擎字符串表示。"""
        engine = OptimizationEngine()

        str_repr = str(engine)
        assert "OptimizationEngine" in str_repr
        assert "组件数" in str_repr

    def test_引擎repr(self):
        """测试引擎 repr。"""
        engine = OptimizationEngine()

        repr_str = repr(engine)
        assert "OptimizationEngine" in repr_str
        assert "执行次数" in repr_str


class TestEnginePerformanceMetrics:
    """测试引擎性能指标。"""

    def test_性能指标更新(self):
        """测试性能指标更新。"""
        engine = OptimizationEngine()

        # 执行成功操作
        result = ExecutionResult(
            success=True,
            execution_time=0.1,
            components_executed=1
        )
        engine._update_performance_metrics(result)

        metrics = engine.performance_metrics
        assert metrics["total_executions"] == 1
        assert metrics["successful_executions"] == 1
        assert metrics["failed_executions"] == 0
        assert metrics["total_execution_time"] == 0.1
        assert metrics["average_execution_time"] == 0.1

    def test_失败的性能指标(self):
        """测试失败的性能指标。"""
        engine = OptimizationEngine()

        # 执行失败操作
        result = ExecutionResult(
            success=False,
            execution_time=0.2,
            components_executed=0
        )
        engine._update_performance_metrics(result)

        metrics = engine.performance_metrics
        assert metrics["total_executions"] == 1
        assert metrics["successful_executions"] == 0
        assert metrics["failed_executions"] == 1
        assert metrics["total_execution_time"] == 0.2
        assert metrics["average_execution_time"] == 0.2

    def test_性能指标平均值计算(self):
        """测试平均执行时间计算。"""
        engine = OptimizationEngine()

        # 执行多个操作
        for i in range(3):
            result = ExecutionResult(
                success=True,
                execution_time=0.1 * (i + 1),
                components_executed=1
            )
            engine._update_performance_metrics(result)

        metrics = engine.performance_metrics
        assert metrics["total_executions"] == 3
        assert abs(metrics["average_execution_time"] - 0.2) < 0.0001  # (0.1 + 0.2 + 0.3) / 3


class TestEngineErrorHandling:
    """测试引擎错误处理。"""

    def test_执行错误创建(self):
        """测试 ExecutionError 创建。"""
        error = ExecutionError("测试错误")

        assert str(error) == "测试错误"
        assert isinstance(error, EngineError)

    def test_引擎错误创建(self):
        """测试 EngineError 创建。"""
        error = EngineError("测试引擎错误")

        assert str(error) == "测试引擎错误"

    def test_收集执行指标(self):
        """测试执行指标收集。"""
        engine = OptimizationEngine()

        metrics = engine._collect_execution_metrics()

        assert "engine_metrics" in metrics
        assert "registry_stats" in metrics
        assert "context_stats" in metrics
        assert metrics["engine_metrics"]["total_executions"] == 0