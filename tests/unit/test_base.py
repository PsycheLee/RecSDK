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
基础优化组件的单元测试。

测试 OptimizerComponent 抽象基类和 OptimizationContext 类。
"""

from unittest.mock import Mock, patch

import pytest

from ngo.core.base import (
    ComponentMetadata,
    ComponentPriority,
    ComponentState,
    OptimizationContext,
    OptimizerComponent,
)


class MockOptimizerComponent(OptimizerComponent):
    """用于测试的 OptimizerComponent 模拟实现。"""

    def __init__(self, metadata: ComponentMetadata):
        super().__init__(metadata)
        self.initialized = False
        self.executed = False

    def initialize(self) -> None:
        """初始化模拟组件。"""
        super().initialize()
        self.initialized = True

    def execute(self, context: OptimizationContext) -> str:
        """执行模拟组件。"""
        return super().execute(context)

    def _execute_impl(self, context: OptimizationContext) -> str:
        """执行模拟组件。"""
        self.executed = True
        return f"模拟执行结果：{self.metadata.name}"


class TestComponentMetadata:
    """ComponentMetadata 的测试用例。"""

    def test_组件元数据创建(self):
        """测试使用最小参数创建 ComponentMetadata。"""
        metadata = ComponentMetadata(name="test", version="1.0.0")
        assert metadata.name == "test"
        assert metadata.version == "1.0.0"
        assert metadata.description == ""
        assert metadata.author == ""
        assert metadata.dependencies == []
        assert metadata.tags == set()
        assert metadata.config_schema is None

    def test_组件元数据包含所有字段(self):
        """测试创建包含所有字段的 ComponentMetadata。"""
        metadata = ComponentMetadata(
            name="test",
            version="1.0.0",
            description="测试组件",
            author="测试作者",
            dependencies=["dep1", "dep2"],
            tags={"test", "mock"},
            config_schema={"type": "object"},
        )
        assert metadata.name == "test"
        assert metadata.version == "1.0.0"
        assert metadata.description == "测试组件"
        assert metadata.author == "测试作者"
        assert metadata.dependencies == ["dep1", "dep2"]
        assert metadata.tags == {"test", "mock"}
        assert metadata.config_schema == {"type": "object"}


class TestOptimizerComponent:
    """OptimizerComponent 的测试用例。"""

    def setup_method(self):
        """设置测试夹具。"""
        self.metadata = ComponentMetadata(name="test-component", version="1.0.0")
        self.component = MockOptimizerComponent(self.metadata)

    def test_组件初始化(self):
        """测试组件初始化。"""
        assert self.component.metadata.name == "test-component"
        assert self.component.metadata.version == "1.0.0"
        assert self.component.state == ComponentState.CREATED
        assert self.component.priority == ComponentPriority.NORMAL
        assert self.component.config == {}
        assert self.component.id is not None
        assert len(self.component.id) == 36  # UUID 长度
        assert self.component.execution_stats["execution_count"] == 0
        assert self.component.execution_stats["error_count"] == 0

    def test_组件属性(self):
        """测试组件属性访问。"""
        # 测试优先级属性
        self.component.priority = ComponentPriority.HIGH
        assert self.component.priority == ComponentPriority.HIGH

        # 测试执行统计
        stats = self.component.execution_stats
        assert "created_time" in stats
        assert "last_execution_time" in stats
        assert "execution_count" in stats
        assert "error_count" in stats
        assert "uptime" in stats
        assert stats["execution_count"] == 0
        assert stats["error_count"] == 0

    def test_设置有效配置(self):
        """测试设置有效配置。"""
        config = {"param1": "value1", "param2": 42}
        self.component.set_config(config)
        assert self.component.config == config

    def test_在无效状态下设置配置(self):
        """测试在无效状态下设置配置。"""
        # 在 RUNNING 状态下测试
        self.component._state = ComponentState.RUNNING
        with pytest.raises(
            ValueError, match="Cannot set config in ComponentState.RUNNING state"
        ):
            self.component.set_config({"param": "value"})

        # 在 DESTROYED 状态下测试
        self.component._state = ComponentState.DESTROYED
        with pytest.raises(
            ValueError, match="Cannot set config in ComponentState.DESTROYED state"
        ):
            self.component.set_config({"param": "value"})

    def test_初始化成功(self):
        """测试成功的组件初始化。"""
        assert not self.component.initialized
        self.component.initialize()
        assert self.component.initialized
        assert self.component.state == ComponentState.INITIALIZED

    def test_重复初始化(self):
        """测试初始化已初始化的组件。"""
        self.component.initialize()
        with pytest.raises(RuntimeError, match="Component already initialized"):
            self.component.initialize()

    def test_执行成功(self):
        """测试成功的组件执行。"""
        self.component.initialize()
        context = OptimizationContext()

        result = self.component.execute(context)

        assert self.component.executed
        assert result == "模拟执行结果：test-component"
        assert self.component.state == ComponentState.INITIALIZED
        assert self.component.execution_stats["execution_count"] == 1
        assert self.component.execution_stats["last_execution_time"] is not None

    def test_未初始化执行(self):
        """测试未初始化的组件执行。"""
        context = OptimizationContext()
        with pytest.raises(RuntimeError, match="Component not ready for execution"):
            self.component.execute(context)

    def test_执行异常(self):
        """测试组件执行异常。"""

        class ErrorComponent(MockOptimizerComponent):
            def _execute_impl(self, context: OptimizationContext) -> str:
                raise ValueError("测试错误")

        error_component = ErrorComponent(self.metadata)
        error_component.initialize()
        context = OptimizationContext()

        with pytest.raises(RuntimeError, match="Execution failed: 测试错误"):
            error_component.execute(context)

        assert error_component.state == ComponentState.ERROR
        assert error_component.execution_stats["error_count"] == 1

    def test_重置功能(self):
        """测试组件重置功能。"""
        self.component.initialize()
        self.component.set_config({"test": "value"})
        # 通过多次成功执行设置执行计数
        for i in range(5):
            self.component._execution_count += 1
        # 模拟错误计数
        self.component._error_count = 2

        self.component.reset()

        assert self.component.state == ComponentState.CREATED
        assert self.component.config == {}
        assert self.component.execution_stats["execution_count"] == 0
        assert self.component.execution_stats["error_count"] == 0

    def test_重置销毁的组件(self):
        """测试重置已销毁的组件。"""
        self.component._state = ComponentState.DESTROYED
        with pytest.raises(RuntimeError, match="Cannot reset destroyed component"):
            self.component.reset()

    def test_销毁功能(self):
        """测试组件销毁功能。"""
        self.component.initialize()
        self.component._state = ComponentState.RUNNING

        self.component.destroy()
        assert self.component.state == ComponentState.DESTROYED

    def test_销毁异常(self):
        """测试组件销毁异常。"""

        class FailingDestroyComponent(MockOptimizerComponent):
            def destroy(self):
                raise ValueError("销毁错误")

        failing_component = FailingDestroyComponent(self.metadata)

        with pytest.raises(ValueError, match="销毁错误"):
            failing_component.destroy()
        # 注意：基类的 destroy 方法在异常时不会将状态设置为 ERROR
        # 因为它会重新抛出异常，所以状态保持不变

    def test_字符串表示(self):
        """测试组件的字符串表示。"""
        str_repr = str(self.component)
        assert "test-component" in str_repr
        assert "1.0.0" in str_repr
        assert "created" in str_repr

        repr_str = repr(self.component)
        assert "MockOptimizerComponent" in repr_str
        assert "test-component" in repr_str
        assert "1.0.0" in repr_str


class TestOptimizationContext:
    """OptimizationContext 的测试用例。"""

    def setup_method(self):
        """设置测试夹具。"""
        self.context = OptimizationContext({"global": "config"})

    def test_上下文初始化(self):
        """测试上下文初始化。"""
        assert self.context.config == {"global": "config"}
        assert self.context.data == {}
        assert self.context.get_stats()["registered_components"] == 0

    def test_配置管理(self):
        """测试配置管理。"""
        # 测试带默认值的 get_config
        assert self.context.get_config("nonexistent", "default") == "default"
        assert self.context.get_config("global") == "config"

        # 测试 set_config
        self.context.set_config("new_key", "new_value")
        assert self.context.get_config("new_key") == "new_value"

    def test_数据管理(self):
        """测试数据管理。"""
        # 测试带默认值的 get_data
        assert self.context.get_data("nonexistent", "default") == "default"

        # 测试 set_data 和 get_data
        self.context.set_data("key1", "value1")
        self.context.set_data("key2", 42)
        assert self.context.get_data("key1") == "value1"
        assert self.context.get_data("key2") == 42



    def test_组件注册(self):
        """测试组件注册。"""
        metadata = ComponentMetadata(name="test", version="1.0.0")
        component = MockOptimizerComponent(metadata)

        # 测试注册
        self.context.register_component(component)
        assert self.context.get_component(component.id) is component


    def test_统计信息(self):
        """测试上下文统计信息。"""
        stats = self.context.get_stats()
        assert "uptime" in stats
        assert "start_time" in stats
        assert "registered_components" in stats
        assert "data_keys" in stats
        assert "metadata_keys" in stats

        # 添加一些数据并检查统计信息
        self.context.set_data("key1", "value1")

        stats = self.context.get_stats()
        assert stats["data_keys"] == 1

    def test_清空功能(self):
        """测试上下文清空。"""
        self.context.set_data("key1", "value1")

        self.context.clear()

        assert len(self.context.data) == 0
        assert len(self.context._metadata) == 0
        assert len(self.context._components) == 0

    def test_复制功能(self):
        """测试上下文复制。"""
        self.context.set_data("key1", "value1")

        copied = self.context.copy()

        assert copied.config == self.context.config
        assert copied.data == self.context.data
        assert copied._metadata == self.context._metadata

        # 验证是深拷贝
        copied.set_data("key2", "value2")
        assert copied.get_data("key2") == "value2"
        assert self.context.get_data("key2") is None

    def test_上下文管理器(self):
        """测试上下文管理器功能。"""
        with OptimizationContext() as ctx:
            ctx.set_data("test_key", "test_value")
            assert ctx.get_data("test_key") == "test_value"

    def test_上下文字符串表示(self):
        """测试上下文的字符串表示。"""
        str_repr = str(self.context)
        assert "OptimizationContext" in str_repr
        assert "components=0" in str_repr
        assert "data=0" in str_repr

        repr_str = repr(self.context)
        assert "OptimizationContext" in repr_str
        assert "config_keys=1" in repr_str
        assert "data_keys=0" in repr_str


class TestComponentIntegration:
    """组件和上下文的集成测试。"""

    def test_组件在上下文中执行(self):
        """测试组件在上下文中执行。"""
        metadata = ComponentMetadata(name="integration-test", version="1.0.0")
        component = MockOptimizerComponent(metadata)
        context = OptimizationContext()

        # 在上下文中注册组件
        context.register_component(component)

        # 初始化并执行
        component.initialize()
        result = component.execute(context)

        assert result == "模拟执行结果：integration-test"
        assert component.execution_stats["execution_count"] == 1
        assert context.get_component(component.id) is component

    def test_多个组件在同一上下文中操作(self):
        """测试多个组件在同一上下文中操作。"""
        metadata1 = ComponentMetadata(name="comp1", version="1.0.0")
        metadata2 = ComponentMetadata(name="comp2", version="1.0.0")

        component1 = MockOptimizerComponent(metadata1)
        component2 = MockOptimizerComponent(metadata2)

        context = OptimizationContext()
        context.register_component(component1)
        context.register_component(component2)

        # 初始化两个组件
        component1.initialize()
        component2.initialize()

        # 执行两个组件
        result1 = component1.execute(context)
        result2 = component2.execute(context)

        assert result1 == "模拟执行结果：comp1"
        assert result2 == "模拟执行结果：comp2"
        assert component1.execution_stats["execution_count"] == 1
        assert component2.execution_stats["execution_count"] == 1

        # 验证两个组件都已注册
        assert context.get_component(component1.id) is component1
        assert context.get_component(component2.id) is component2
