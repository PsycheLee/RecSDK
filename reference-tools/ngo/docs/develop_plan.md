# NGO (NPU Graph Optimizer) 开发计划

## 1. 项目概述

### 1.1 项目目标
在TorchInductor编译优化生态下，针对搜广推业务模型场景，开发一个兼容torch compile后端的图优化器(NGO)，提供图优化Pass系统、Pattern匹配系统和图相似度匹配系统，完善昇腾生态上的图优化能力，提升搜广推业务模型的泛化性能。

### 1.2 开发范围
- 图优化器核心框架
- 图优化Pass系统
- Pattern匹配系统
- 图相似度匹配系统

### 1.3 技术栈
- 开发语言：Python 3.11
- 深度学习框架：PyTorch 2.6.0
- 硬件平台：昇腾硬件（Atlas 800T/I A2、Atlas 200T A2 Box16）
- 操作系统：openEuler 22.03、debian 12、centos 7.6

### 1.4 验证策略
每个开发步骤都包含独立的验证机制，确保功能正确性：
- 单元测试：验证基础组件功能
- 集成测试：验证组件间交互
- 功能测试：验证端到端流程
- 性能测试：验证优化效果

## 2. 开发指导

### 2.1 开发环境设置

#### 2.1.1 环境要求
- Python 3.11+
- PyTorch 2.6.0+
- 昇腾硬件支持
- 测试依赖：pytest, pytest-cov

#### 2.1.2 项目结构
```
ngo/
├── src/                    # 源代码目录
│   ├── core/              # 核心框架
│   │   ├── config/        # 配置管理
│   │   ├── registry/      # 组件注册
│   │   └── engine/        # 执行引擎
│   ├── passes/            # Pass系统
│   │   ├── base/          # Pass基类
│   │   ├── manager/       # Pass管理器
│   │   └── common/        # 常用Pass
│   ├── patterns/          # Pattern系统
│   │   ├── base/          # Pattern基类
│   │   ├── manager/       # Pattern管理器
│   │   └── common/        # 常用Pattern
│   ├── similarity/        # 相似度系统
│   │   ├── extractor/     # 特征提取器
│   │   ├── engine/        # 相似度计算引擎
│   │   └── manager/       # 子结构管理器
│   └── utils/             # 工具类
│       ├── graph/         # 图操作工具
│       ├── visualization/ # 可视化工具
│       ├── metrics/       # 性能指标工具
│       ├── logging/       # 日志工具
│       └── profiling/     # 性能分析工具
├── tests/                 # 测试目录
│   ├── unit/             # 单元测试
│   ├── integration/      # 集成测试
│   └── performance/      # 性能测试
├── examples/             # 示例代码
├── docs/                 # 文档
└── scripts/              # 构建脚本
```

### 2.2 开发规范

#### 2.2.1 代码风格
- 遵循PEP 8规范
- 使用类型注解
- 函数和类必须有文档字符串
- 变量和函数命名使用下划线分隔

#### 2.2.2 测试规范
- 每个模块必须有对应的单元测试
- 测试覆盖率要求 > 85%
- 使用pytest作为测试框架
- 集成测试验证组件间交互

#### 2.2.3 文档规范
- 每个公共接口必须有文档字符串
- 复杂算法需要添加注释说明
- 更新代码时同步更新文档
- 使用Markdown格式编写文档

### 2.3 调试和优化

#### 2.3.1 调试工具
- 使用Python内置调试器pdb
- 集成PyTorch的调试工具
- 使用日志系统记录关键信息
- 实现性能分析工具

#### 2.3.2 性能优化
- 使用PyTorch Profiler分析性能瓶颈
- 实现内存使用监控
- 优化图遍历算法
- 使用并行处理提升效率

### 2.4 持续集成

#### 2.4.1 CI流程
- 代码提交触发自动测试
- 运行单元测试和集成测试
- 生成测试覆盖率报告
- 自动构建和部署

#### 2.4.2 质量保证
- 代码审查流程
- 自动化测试
- 性能回归检测
- 文档更新检查

## 3. 开发里程碑和时间规划


### 3.1 开发里程碑

#### 里程碑1：核心框架完成（第1-2周）
- [ ] 基础架构设计
- [ ] 配置管理系统
- [ ] 组件注册系统
- [ ] 执行引擎
- [ ] TorchInductor集成

#### 里程碑2：Pass系统完成（第3-4周）
- [ ] Pass基类设计
- [ ] Pass管理器
- [ ] 常用Pass实现
- [ ] Pass系统测试

#### 里程碑3：Pattern系统完成（第5-6周）
- [ ] 多策略Pattern基类设计
- [ ] 策略模式架构实现
- [ ] Pattern管理器（支持多策略）
- [ ] 常用多策略Pattern实现
- [ ] Pattern系统测试

#### 里程碑4：相似度系统完成（第7-8周）
- [ ] 图特征提取器
- [ ] 相似度计算引擎
- [ ] 大规模图匹配优化
- [ ] 子结构管理器
- [ ] 相似度系统测试

#### 里程碑5：工具类系统完成（第9周）
- [ ] 图操作工具开发
- [ ] 可视化工具开发
- [ ] 性能指标工具开发
- [ ] 日志工具开发
- [ ] 性能分析工具开发
- [ ] 工具类系统测试

#### 里程碑6：集成测试完成（第10-11周）
- [ ] 组件集成测试
- [ ] 端到端测试
- [ ] 性能基准测试
- [ ] 文档完善

### 3.2 时间规划

| 阶段            | 开始时间 | 结束时间 | 持续时间 | 负责人   |
| --------------- | -------- | -------- | -------- | -------- |
| 核心框架开发    | 第1周    | 第2周    | 2周      | 开发团队 |
| Pass系统开发    | 第3周    | 第4周    | 2周      | 开发团队 |
| Pattern系统开发 | 第5周    | 第6周    | 2周      | 开发团队 |
| 相似度系统开发  | 第7周    | 第8周    | 2周      | 开发团队 |
| 工具类系统开发  | 第9周    | 第9周    | 1周      | 开发团队 |
| 集成测试        | 第10周   | 第11周   | 2周      | 测试团队 |
| 文档和部署      | 第11周   | 第11周   | 1周      | 开发团队 |

### 3.3 风险管理

#### 风险1：TorchInductor兼容性问题
- **风险等级**：高
- **影响**：可能导致集成失败
- **应对策略**：
  - 深入研究TorchInductor源码
  - 建立兼容性测试套件
  - 准备备用集成方案

#### 风险2：大规模图匹配性能问题
- **风险等级**：中
- **影响**：可能导致优化时间过长
- **应对策略**：
  - 优化匹配算法
  - 实现并行处理
  - 设置合理的匹配阈值

#### 风险3：优化结果正确性保证
- **风险等级**：高
- **影响**：可能导致模型功能异常
- **应对策略**：
  - 实现严格的验证机制
  - 建立完善的测试用例
  - 支持优化结果的回滚


## 4. 图优化器核心框架开发

### 4.1 阶段目标
构建图优化器的核心框架，提供与torch compile的集成能力和组件管理功能。

### 4.2 开发步骤

#### 4.2.1 步骤1：基础架构设计（1周）
**开发内容：**
- 设计核心框架架构
- 定义基础接口和抽象类
- 建立项目目录结构

**具体实现：**
```python
# ngo/core/base.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

class OptimizerComponent(ABC):
    """优化器组件基类"""
    
    def __init__(self, name: str, priority: int = 0):
        self.name = name
        self.priority = priority
        self.enabled = True
    
    @abstractmethod
    def execute(self, context: 'OptimizationContext') -> Any:
        """执行组件逻辑"""
        pass
    
    def validate(self, context: 'OptimizationContext') -> bool:
        """验证执行条件"""
        return True
```

**验证方式：**
- [ ] 基类抽象方法定义正确性测试
- [ ] 项目结构完整性检查
- [ ] 设计文档一致性验证

**验证命令：**
```bash
python -m pytest tests/core/test_base.py -v
```

#### 4.2.2 步骤2：配置管理系统（2天）
**开发内容：**
- 实现配置文件解析和管理
- 支持toml格式的配置文件
- 提供配置动态更新机制

**具体实现：**
```python
# ngo/config/manager.py
import toml
from typing import Dict, Any
from pathlib import Path

class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_path: str = "config/optimizer.toml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        if self.config_path.exists():
            return toml.load(self.config_path)
        return self._get_default_config()
    
    def get_component_config(self, component_name: str) -> Dict[str, Any]:
        """获取组件配置"""
        return self.config.get('components', {}).get(component_name, {})
    
    def is_component_enabled(self, component_name: str) -> bool:
        """检查组件是否启用"""
        return self.get_component_config(component_name).get('enabled', True)
```

**验证方式：**
- [ ] 配置文件加载测试
- [ ] 配置更新测试
- [ ] 默认配置生成测试

**验证命令：**
```bash
python -m pytest tests/config/test_manager.py -v
```

#### 4.2.3 步骤3：组件注册系统（3天）
**开发内容：**
- 实现组件注册和发现机制
- 支持优先级管理
- 提供组件生命周期管理

**具体实现：**
```python
# ngo/core/registry.py
from typing import Dict, List, Type, Optional
from .base import OptimizerComponent

class ComponentRegistry:
    """组件注册器"""
    
    def __init__(self):
        self._components: Dict[str, Type[OptimizerComponent]] = {}
        self._instances: Dict[str, OptimizerComponent] = {}
    
    def register(self, component_class: Type[OptimizerComponent]) -> None:
        """注册组件类"""
        name = component_class.__name__
        self._components[name] = component_class
    
    def create_instance(self, name: str, **kwargs) -> Optional[OptimizerComponent]:
        """创建组件实例"""
        if name in self._components:
            instance = self._components[name](**kwargs)
            self._instances[name] = instance
            return instance
        return None
    
    def get_instances(self) -> List[OptimizerComponent]:
        """获取所有实例，按优先级排序"""
        instances = list(self._instances.values())
        return sorted(instances, key=lambda x: x.priority, reverse=True)
```

**验证方式：**
- [ ] 组件注册测试
- [ ] 实例创建测试
- [ ] 优先级排序测试

**验证命令：**
```bash
python -m pytest tests/core/test_registry.py -v
```

#### 4.2.4 步骤4：执行引擎（3天）
**开发内容：**
- 实现优化流程执行引擎
- 支持错误处理和回滚机制
- 提供执行状态监控

**具体实现：**
```python
# ngo/core/engine.py
from typing import List, Any
from .base import OptimizerComponent
from .context import OptimizationContext

class OptimizationEngine:
    """优化执行引擎"""
    
    def __init__(self):
        self.components: List[OptimizerComponent] = []
        self.context = OptimizationContext()
    
    def add_component(self, component: OptimizerComponent):
        """添加优化组件"""
        self.components.append(component)
    
    def execute(self, input_data: Any) -> Any:
        """执行优化流程"""
        try:
            # 按优先级排序组件
            sorted_components = sorted(
                self.components, 
                key=lambda x: x.priority, 
                reverse=True
            )
            
            result = input_data
            for component in sorted_components:
                if component.enabled and component.validate(self.context):
                    result = component.execute(self.context)
                    self.context.update_result(component.name, result)
            
            return result
        except Exception as e:
            # 错误处理和回滚
            self._handle_error(e)
            raise
```

**验证方式：**
- [ ] 执行流程测试
- [ ] 错误处理测试
- [ ] 状态监控测试

**验证命令：**
```bash
python -m pytest tests/core/test_engine.py -v
```

#### 4.2.5 步骤5：与TorchInductor集成（4天）
**开发内容：**
- 实现与torch.compile的集成接口
- 支持昇腾后端适配
- 提供兼容性保证

**具体实现：**
```python
# ngo/core/torch_integration.py
import torch
from torch._inductor.compile import compile
from typing import Any, Dict, Optional
from ngo.core.registry import PassRegistry, PatternRegistry
from ngo.core.engine import OptimizationEngine

class NGOBackend:
    """NGO TorchInductor后端"""
    
    def __init__(self):
        self.engine = OptimizationEngine()
        self._setup_components()
    
    def _setup_components(self):
        """设置优化组件 - 自动注册所有装饰器标记的组件"""
        # 导入时自动注册所有pass和pattern
        from ngo.passes import *  # 触发装饰器注册
        from ngo.patterns import *  # 触发装饰器注册
        
        # 从注册表获取所有组件
        for pass_class in PassRegistry.get_all_passes():
            self.engine.pass_manager.register_pass(pass_class)
        
        for pattern_class in PatternRegistry.get_all_patterns():
            self.engine.pattern_manager.register_pattern(pattern_class)
    
    def compile(self, model: torch.nn.Module, example_inputs: Any, **kwargs) -> Any:
        """编译模型 - 作为torch.compile的后端"""
        # 首先执行NGO优化
        optimized_model = self.engine.execute(model)
        
        # 然后使用TorchInductor编译
        return compile(optimized_model, example_inputs, **kwargs)

def register_ngo_backend():
    """注册NGO后端到torch.compile"""
    torch._inductor.compile.register_backend_for_device(
        "ngo", NGOBackend
    )

# 自动注册后端
register_ngo_backend()
```

**验证方式：**
- [ ] 基础模型编译测试
- [ ] 优化效果验证测试
- [ ] 兼容性测试

**验证命令：**
```bash
python -m pytest tests/integration/test_torch_integration.py -v
```

### 4.3 验收标准
- [ ] 核心框架架构设计完整
- [ ] 组件注册和发现机制正常工作
- [ ] 执行引擎能够按优先级执行组件
- [ ] 与torch.compile集成成功
- [ ] 基础单元测试覆盖率 > 90%

## 5. 图优化Pass系统开发

### 5.1 阶段目标
构建完整的图优化Pass系统，支持通用和特定场景的图优化Pass。

### 5.2 开发步骤

#### 5.2.1 步骤1：Pass基类设计（2天）
**开发内容：**
- 设计Pass基类和接口
- 定义Pass生命周期
- 实现Pass状态管理

**具体实现：**
```python
# ngo/passes/base.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from torch.fx import GraphModule
from ..core.base import OptimizerComponent

class BasePass(OptimizerComponent):
    """图优化Pass基类"""
    
    def __init__(self, name: str, priority: int = 0):
        super().__init__(name, priority)
        self.metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def apply(self, graph_module: GraphModule) -> GraphModule:
        """应用Pass优化"""
        pass
    
    def execute(self, context: Any) -> Any:
        """执行Pass"""
        graph_module = context.get('graph_module')
        if graph_module is None:
            return context
        
        # 保存原始图用于验证
        original_graph = graph_module.graph.copy()
        
        # 应用Pass
        optimized_graph = self.apply(graph_module)
        
        # 验证优化结果
        if self._validate_optimization(original_graph, optimized_graph):
            context.set('graph_module', optimized_graph)
            return context
        else:
            raise ValueError(f"Pass {self.name} validation failed")
    
    def _validate_optimization(self, original: Any, optimized: Any) -> bool:
        """验证优化结果"""
        # 基础验证逻辑
        return True
    
    def get_metadata(self) -> Dict[str, Any]:
        """获取Pass元数据"""
        return self.metadata.copy()
```

**验证方式：**
- [ ] Pass基类接口测试
- [ ] 生命周期管理测试
- [ ] 元数据管理测试

**验证命令：**
```bash
python -m pytest tests/passes/test_base.py -v
```

#### 5.2.2 步骤2：Pass管理器（3天）
**开发内容：**
- 实现Pass管理器
- 支持Pass注册和调度
- 提供Pass执行监控

**具体实现：**
```python
# ngo/passes/manager.py
from typing import Dict, List, Optional, Type
from torch.fx import GraphModule
from .base import BasePass

class PassManager:
    """Pass管理器"""
    
    def __init__(self):
        self._passes: Dict[str, Type[BasePass]] = {}
        self._instances: Dict[str, BasePass] = {}
        self._execution_history: List[Dict] = []
    
    def register_pass(self, pass_class: Type[BasePass]) -> None:
        """注册Pass类"""
        name = pass_class.__name__
        self._passes[name] = pass_class
    
    def create_pass_instance(self, name: str, **kwargs) -> Optional[BasePass]:
        """创建Pass实例"""
        if name in self._passes:
            instance = self._passes[name](**kwargs)
            self._instances[name] = instance
            return instance
        return None
    
    def execute_passes(self, graph_module: GraphModule, 
                     pass_names: Optional[List[str]] = None) -> GraphModule:
        """执行指定的Pass"""
        if pass_names is None:
            # 执行所有Pass
            passes_to_execute = list(self._instances.values())
        else:
            # 执行指定的Pass
            passes_to_execute = [
                self._instances[name] for name in pass_names 
                if name in self._instances
            ]
        
        # 按优先级排序
        passes_to_execute.sort(key=lambda x: x.priority, reverse=True)
        
        result = graph_module
        for pass_instance in passes_to_execute:
            if pass_instance.enabled:
                try:
                    start_time = time.time()
                    result = pass_instance.apply(result)
                    end_time = time.time()
                    
                    # 记录执行信息
                    self._execution_history.append({
                        'pass_name': pass_instance.name,
                        'execution_time': end_time - start_time,
                        'success': True
                    })
                except Exception as e:
                    self._execution_history.append({
                        'pass_name': pass_instance.name,
                        'execution_time': 0,
                        'success': False,
                        'error': str(e)
                    })
                    raise
        
        return result
    
    def get_execution_history(self) -> List[Dict]:
        """获取执行历史"""
        return self._execution_history.copy()
```

**验证方式：**
- [ ] Pass注册测试
- [ ] Pass执行测试
- [ ] 执行历史记录测试

**验证命令：**
```bash
python -m pytest tests/passes/test_manager.py -v
```

#### 5.2.3 步骤3：常用Pass实现（5天）
**开发内容：**
- 实现常用的图优化Pass
- 包括死代码消除、常量折叠等
- 提供Pass示例和模板

**具体实现：**
```python
# ngo/passes/common.py
from torch.fx import GraphModule, Node
from .base import BasePass

class DeadCodeEliminationPass(BasePass):
    """死代码消除Pass"""
    
    def __init__(self):
        super().__init__("DeadCodeElimination", priority=100)
    
    def apply(self, graph_module: GraphModule) -> GraphModule:
        """应用死代码消除"""
        graph = graph_module.graph
        
        # 标记所有可达节点
        reachable = set()
        for node in graph.nodes:
            if node.op == 'output':
                self._mark_reachable(node, reachable)
        
        # 删除不可达节点
        for node in list(graph.nodes):
            if node not in reachable:
                graph.erase_node(node)
        
        graph_module.recompile()
        return graph_module
    
    def _mark_reachable(self, node: Node, reachable: set):
        """标记可达节点"""
        if node in reachable:
            return
        reachable.add(node)
        
        for arg in node.args:
            if isinstance(arg, Node):
                self._mark_reachable(arg, reachable)
        
        for kwarg in node.kwargs.values():
            if isinstance(kwarg, Node):
                self._mark_reachable(kwarg, reachable)

class ConstantFoldingPass(BasePass):
    """常量折叠Pass"""
    
    def __init__(self):
        super().__init__("ConstantFolding", priority=90)
    
    def apply(self, graph_module: GraphModule) -> GraphModule:
        """应用常量折叠"""
        graph = graph_module.graph
        
        for node in list(graph.nodes):
            if self._is_constant_expr(node):
                try:
                    # 计算常量表达式
                    result = self._evaluate_constant(node)
                    
                    # 替换为常量节点
                    with graph.inserting_before(node):
                        const_node = graph.call_function(
                            torch.tensor, (result,), {}
                        )
                    
                    # 替换所有使用点
                    node.replace_all_uses_with(const_node)
                    graph.erase_node(node)
                    
                except Exception:
                    # 常量计算失败，保持原样
                    continue
        
        graph_module.recompile()
        return graph_module
    
    def _is_constant_expr(self, node: Node) -> bool:
        """判断是否为常量表达式"""
        # 实现常量表达式检测逻辑
        return True
    
    def _evaluate_constant(self, node: Node) -> Any:
        """计算常量表达式"""
        # 实现常量计算逻辑
        return None
```

**验证方式：**
- [ ] 死代码消除功能测试
- [ ] 常量折叠功能测试
- [ ] Pass组合执行测试

**验证命令：**
```bash
python -m pytest tests/passes/test_common.py -v
```

### 5.3 验收标准
- [ ] Pass基类设计完整，支持生命周期管理
- [ ] Pass管理器能够正确注册和执行Pass
- [ ] 常用优化Pass功能正确
- [ ] Pass执行状态监控正常
- [ ] 单元测试覆盖率 > 90%

## 6. Pattern匹配系统开发

### 6.1 阶段目标
构建Pattern匹配系统，支持计算图中的模式识别和替换。

### 6.2 开发步骤

#### 6.2.1 步骤1：Pattern基类设计（2天）
**开发内容：**
- 设计Pattern基类和接口
- 定义Pattern匹配规则
- 实现Pattern替换逻辑

**具体实现：**
```python
# ngo/patterns/base.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from torch.fx import Graph, Node, GraphModule
from ..core.base import OptimizerComponent

class BasePattern(OptimizerComponent):
    """Pattern基类"""
    
    def __init__(self, name: str, priority: int = 0):
        super().__init__(name, priority)
        self.pattern_definition: Dict[str, Any] = {}
    
    @abstractmethod
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配Pattern"""
        pass
    
    @abstractmethod
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换匹配的Pattern"""
        pass
    
    def execute(self, context: Any) -> Any:
        """执行Pattern匹配和替换"""
        graph_module = context.get('graph_module')
        if graph_module is None:
            return context
        
        graph = graph_module.graph
        
        # 匹配Pattern
        matches = self.match(graph)
        
        if matches:
            # 替换匹配的Pattern
            optimized_graph = self.replace(graph, matches)
            
            # 更新GraphModule
            graph_module.graph = optimized_graph
            graph_module.recompile()
            
            context.set('graph_module', graph_module)
            context.update_result(self.name, {
                'matches_found': len(matches),
                'replacements_made': len(matches)
            })
        
        return context
    
    def validate_replacement(self, original_graph: Graph, 
                           optimized_graph: Graph) -> bool:
        """验证替换结果的正确性"""
        # 基础验证逻辑
        return True
```

**验证方式：**
- [ ] Pattern基类接口测试
- [ ] 匹配逻辑测试
- [ ] 替换逻辑测试

**验证命令：**
```bash
python -m pytest tests/patterns/test_base.py -v
```

#### 6.2.2 步骤2：多策略Pattern基类设计（4天）
**开发内容：**
- 重新设计Pattern基类支持多策略
- 实现策略模式架构
- 提供策略组合和调度机制

**具体实现：**
```python
# ngo/patterns/base.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple, Type
from torch.fx import Graph, Node, GraphModule
from ..core.base import OptimizerComponent

class BaseStrategy(ABC):
    """策略基类"""
    
    def __init__(self, name: str):
        self.name = name
        self.enabled = True
    
    @abstractmethod
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配策略"""
        pass
    
    @abstractmethod
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换策略"""
        pass
    
    def validate_match(self, match: Dict[str, Node]) -> bool:
        """验证匹配结果"""
        return True
    
    def get_priority(self) -> int:
        """获取策略优先级"""
        return 0

class BasePattern(OptimizerComponent):
    """支持多策略的Pattern基类"""
    
    def __init__(self, name: str, priority: int = 0):
        super().__init__(name, priority)
        self.strategies: List[BaseStrategy] = []
        self.strategy_config: Dict[str, Any] = {}
    
    def add_strategy(self, strategy: BaseStrategy) -> None:
        """添加策略"""
        self.strategies.append(strategy)
    
    def remove_strategy(self, strategy_name: str) -> None:
        """移除策略"""
        self.strategies = [s for s in self.strategies if s.name != strategy_name]
    
    def get_strategy(self, strategy_name: str) -> Optional[BaseStrategy]:
        """获取策略"""
        for strategy in self.strategies:
            if strategy.name == strategy_name:
                return strategy
        return None
    
    def configure_strategy(self, strategy_name: str, config: Dict[str, Any]) -> None:
        """配置策略"""
        self.strategy_config[strategy_name] = config
    
    def execute_strategies(self, graph: Graph) -> Tuple[Graph, Dict[str, Any]]:
        """执行所有策略"""
        result_graph = graph
        total_stats = {
            'total_matches': 0,
            'total_replacements': 0,
            'strategy_stats': {}
        }
        
        # 按优先级排序策略
        sorted_strategies = sorted(self.strategies, key=lambda s: s.get_priority(), reverse=True)
        
        for strategy in sorted_strategies:
            if not strategy.enabled:
                continue
            
            try:
                # 执行策略
                matches = strategy.match(result_graph)
                
                if matches:
                    # 验证匹配结果
                    valid_matches = [m for m in matches if strategy.validate_match(m)]
                    
                    if valid_matches:
                        # 执行替换
                        result_graph = strategy.replace(result_graph, valid_matches)
                        
                        # 记录统计信息
                        stats = {
                            'matches_found': len(matches),
                            'valid_matches': len(valid_matches),
                            'replacements_made': len(valid_matches)
                        }
                        total_stats['strategy_stats'][strategy.name] = stats
                        total_stats['total_matches'] += len(matches)
                        total_stats['total_replacements'] += len(valid_matches)
                
            except Exception as e:
                # 记录策略执行错误
                total_stats['strategy_stats'][strategy.name] = {
                    'error': str(e),
                    'matches_found': 0,
                    'valid_matches': 0,
                    'replacements_made': 0
                }
        
        return result_graph, total_stats
    
    def execute(self, context: Any) -> Any:
        """执行Pattern（支持多策略）"""
        graph_module = context.get('graph_module')
        if graph_module is None:
            return context
        
        graph = graph_module.graph
        
        # 执行所有策略
        optimized_graph, stats = self.execute_strategies(graph)
        
        if stats['total_replacements'] > 0:
            # 更新GraphModule
            graph_module.graph = optimized_graph
            graph_module.recompile()
            
            context.set('graph_module', graph_module)
            context.update_result(self.name, stats)
        
        return context
    
    def validate_replacement(self, original_graph: Graph, 
                           optimized_graph: Graph) -> bool:
        """验证替换结果的正确性"""
        # 验证图结构完整性
        return True
    
    def get_strategy_stats(self) -> Dict[str, Any]:
        """获取策略统计信息"""
        return {
            'strategy_count': len(self.strategies),
            'enabled_strategies': len([s for s in self.strategies if s.enabled]),
            'strategy_names': [s.name for s in self.strategies]
        }
```

**验证方式：**
- [ ] 多策略Pattern基类接口测试
- [ ] 策略添加和移除测试
- [ ] 策略配置测试
- [ ] 策略执行顺序测试

**验证命令：**
```bash
python -m pytest tests/patterns/test_base.py -v
```

#### 6.2.3 步骤3：Pattern管理器（3天）
**开发内容：**
- 实现Pattern管理器
- 支持多策略Pattern注册和调度
- 提供Pattern执行优化和策略管理

**具体实现：**
```python
# ngo/patterns/manager.py
from typing import Dict, List, Optional, Type, Any
from torch.fx import GraphModule
from .base import BasePattern, BaseStrategy

class PatternManager:
    """支持多策略的Pattern管理器"""
    
    def __init__(self):
        self._patterns: Dict[str, Type[BasePattern]] = {}
        self._instances: Dict[str, BasePattern] = {}
        self._strategies: Dict[str, Type[BaseStrategy]] = {}
        self._execution_stats: Dict[str, Dict] = {}
        self._global_config: Dict[str, Any] = {}
    
    def register_pattern(self, pattern_class: Type[BasePattern]) -> None:
        """注册Pattern类"""
        name = pattern_class.__name__
        self._patterns[name] = pattern_class
    
    def register_strategy(self, strategy_class: Type[BaseStrategy]) -> None:
        """注册策略类"""
        name = strategy_class.__name__
        self._strategies[name] = strategy_class
    
    def create_pattern_instance(self, name: str, **kwargs) -> Optional[BasePattern]:
        """创建Pattern实例"""
        if name in self._patterns:
            instance = self._patterns[name](**kwargs)
            self._instances[name] = instance
            return instance
        return None
    
    def create_strategy_instance(self, name: str, **kwargs) -> Optional[BaseStrategy]:
        """创建策略实例"""
        if name in self._strategies:
            return self._strategies[name](**kwargs)
        return None
    
    def add_strategy_to_pattern(self, pattern_name: str, strategy_name: str, 
                               strategy_config: Optional[Dict[str, Any]] = None) -> bool:
        """向Pattern添加策略"""
        if pattern_name not in self._instances:
            return False
        
        strategy_instance = self.create_strategy_instance(strategy_name)
        if strategy_instance is None:
            return False
        
        pattern_instance = self._instances[pattern_name]
        pattern_instance.add_strategy(strategy_instance)
        
        if strategy_config:
            pattern_instance.configure_strategy(strategy_name, strategy_config)
        
        return True
    
    def configure_pattern(self, pattern_name: str, config: Dict[str, Any]) -> bool:
        """配置Pattern"""
        if pattern_name in self._instances:
            self._instances[pattern_name].update_config(config)
            return True
        return False
    
    def configure_strategy(self, pattern_name: str, strategy_name: str, 
                          config: Dict[str, Any]) -> bool:
        """配置策略"""
        if pattern_name in self._instances:
            pattern = self._instances[pattern_name]
            pattern.configure_strategy(strategy_name, config)
            return True
        return False
    
    def execute_patterns(self, graph_module: GraphModule, 
                        pattern_names: Optional[List[str]] = None) -> GraphModule:
        """执行Pattern匹配和替换（支持多策略）"""
        if pattern_names is None:
            # 执行所有Pattern
            patterns_to_execute = list(self._instances.values())
        else:
            # 执行指定的Pattern
            patterns_to_execute = [
                self._instances[name] for name in pattern_names 
                if name in self._instances
            ]
        
        # 按优先级排序
        patterns_to_execute.sort(key=lambda x: x.priority, reverse=True)
        
        result = graph_module
        for pattern_instance in patterns_to_execute:
            if pattern_instance.enabled:
                try:
                    start_time = time.time()
                    
                    # 执行Pattern（包含多策略）
                    context = {'graph_module': result}
                    result = pattern_instance.execute(context).get('graph_module', result)
                    
                    end_time = time.time()
                    
                    # 记录执行统计
                    self._execution_stats[pattern_instance.name] = {
                        'execution_time': end_time - start_time,
                        'success': True,
                        'strategies_executed': len(pattern_instance.strategies),
                        'strategy_stats': pattern_instance.get_strategy_stats()
                    }
                except Exception as e:
                    self._execution_stats[pattern_instance.name] = {
                        'execution_time': 0,
                        'success': False,
                        'error': str(e),
                        'strategies_executed': 0
                    }
                    raise
        
        return result
    
    def get_pattern_info(self, pattern_name: str) -> Optional[Dict[str, Any]]:
        """获取Pattern信息"""
        if pattern_name in self._instances:
            pattern = self._instances[pattern_name]
            return {
                'name': pattern.name,
                'enabled': pattern.enabled,
                'priority': pattern.priority,
                'strategies': pattern.get_strategy_stats()
            }
        return None
    
    def get_all_patterns_info(self) -> Dict[str, Dict[str, Any]]:
        """获取所有Pattern信息"""
        return {name: self.get_pattern_info(name) for name in self._instances.keys()}
    
    def get_execution_stats(self) -> Dict[str, Dict]:
        """获取执行统计信息"""
        return self._execution_stats.copy()
    
    def set_global_config(self, config: Dict[str, Any]) -> None:
        """设置全局配置"""
        self._global_config.update(config)
    
    def get_global_config(self) -> Dict[str, Any]:
        """获取全局配置"""
        return self._global_config.copy()
```

**验证方式：**
- [ ] Pattern注册测试
- [ ] Pattern执行测试
- [ ] 统计信息收集测试

**验证命令：**
```bash
python -m pytest tests/patterns/test_manager.py -v
```

#### 6.2.4 步骤4：常用多策略Pattern实现（4天）
**开发内容：**
- 实现支持多策略的常用优化Pattern
- 包括算子融合、布局转换等
- 提供Pattern和策略开发模板

**具体实现：**
```python
# ngo/patterns/common.py
from typing import List, Dict, Any
from torch.fx import Graph, Node, GraphModule
from .base import BasePattern, BaseStrategy

class ConvBNStrategy(BaseStrategy):
    """卷积+批量归一化融合策略"""
    
    def __init__(self):
        super().__init__("ConvBNStrategy")
    
    def get_priority(self) -> int:
        return 150
    
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配Conv+BN模式"""
        matches = []
        
        for node in graph.nodes:
            if (node.op == 'call_module' and 
                hasattr(node.target, '_module') and
                'conv' in str(node.target).lower()):
                
                # 查找后续的BN层
                for user in node.users:
                    if (user.op == 'call_module' and
                        hasattr(user.target, '_module') and
                        'batch_norm' in str(user.target).lower()):
                        
                        matches.append({
                            'conv': node,
                            'bn': user
                        })
        
        return matches
    
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换为融合的Conv+BN算子"""
        for match in matches:
            conv_node = match['conv']
            bn_node = match['bn']
            
            # 创建融合算子
            with graph.inserting_before(conv_node):
                fused_node = graph.call_function(
                    self._create_fused_conv_bn,
                    (conv_node.args[0],),  # 输入
                    {
                        'conv_weight': conv_node.args[1],
                        'conv_bias': conv_node.args[2] if len(conv_node.args) > 2 else None,
                        'bn_weight': bn_node.args[1],
                        'bn_bias': bn_node.args[2],
                        'bn_mean': bn_node.args[3],
                        'bn_var': bn_node.args[4]
                    }
                )
            
            # 替换所有使用点
            bn_node.replace_all_uses_with(fused_node)
            
            # 删除原始节点
            graph.erase_node(bn_node)
            graph.erase_node(conv_node)
        
        return graph
    
    def _create_fused_conv_bn(self, input, conv_weight, conv_bias, 
                              bn_weight, bn_bias, bn_mean, bn_var):
        """创建融合的Conv+BN算子"""
        # 实现融合逻辑
        pass

class ConvBNReluStrategy(BaseStrategy):
    """卷积+批量归一化+ReLU融合策略"""
    
    def __init__(self):
        super().__init__("ConvBNReluStrategy")
    
    def get_priority(self) -> int:
        return 160
    
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配Conv+BN+ReLU模式"""
        matches = []
        
        for node in graph.nodes:
            if (node.op == 'call_module' and 
                hasattr(node.target, '_module') and
                'conv' in str(node.target).lower()):
                
                # 查找后续的BN层
                for user in node.users:
                    if (user.op == 'call_module' and
                        hasattr(user.target, '_module') and
                        'batch_norm' in str(user.target).lower()):
                        
                        # 查找BN后的ReLU
                        for relu_user in user.users:
                            if (relu_user.op == 'call_function' and 
                                relu_user.target.__name__ == 'relu'):
                                
                                matches.append({
                                    'conv': node,
                                    'bn': user,
                                    'relu': relu_user
                                })
        
        return matches
    
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换为融合的Conv+BN+ReLU算子"""
        for match in matches:
            conv_node = match['conv']
            bn_node = match['bn']
            relu_node = match['relu']
            
            # 创建融合算子
            with graph.inserting_before(conv_node):
                fused_node = graph.call_function(
                    self._create_fused_conv_bn_relu,
                    (conv_node.args[0],),  # 输入
                    {
                        'conv_weight': conv_node.args[1],
                        'conv_bias': conv_node.args[2] if len(conv_node.args) > 2 else None,
                        'bn_weight': bn_node.args[1],
                        'bn_bias': bn_node.args[2],
                        'bn_mean': bn_node.args[3],
                        'bn_var': bn_node.args[4]
                    }
                )
            
            # 替换所有使用点
            relu_node.replace_all_uses_with(fused_node)
            
            # 删除原始节点
            graph.erase_node(relu_node)
            graph.erase_node(bn_node)
            graph.erase_node(conv_node)
        
        return graph
    
    def _create_fused_conv_bn_relu(self, input, conv_weight, conv_bias, 
                                  bn_weight, bn_bias, bn_mean, bn_var):
        """创建融合的Conv+BN+ReLU算子"""
        # 实现融合逻辑
        pass

class ConvBNFusionPattern(BasePattern):
    """卷积+批量归一化融合Pattern（支持多策略）"""
    
    def __init__(self):
        super().__init__("ConvBNFusion", priority=150)
        
        # 添加多种融合策略
        self.add_strategy(ConvBNStrategy())
        self.add_strategy(ConvBNReluStrategy())
    
    def validate_replacement(self, original_graph: Graph, 
                           optimized_graph: Graph) -> bool:
        """验证替换结果的正确性"""
        # 检查节点数量是否减少
        original_nodes = len(list(original_graph.nodes))
        optimized_nodes = len(list(optimized_graph.nodes))
        
        return optimized_nodes < original_nodes

class MatmulAddStrategy(BaseStrategy):
    """矩阵乘法+加法融合策略"""
    
    def __init__(self):
        super().__init__("MatmulAddStrategy")
    
    def get_priority(self) -> int:
        return 140
    
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配Matmul+Add模式"""
        matches = []
        
        for node in graph.nodes:
            if (node.op == 'call_function' and 
                node.target.__name__ == 'matmul'):
                
                # 查找后续的加法
                for user in node.users:
                    if (user.op == 'call_function' and 
                        user.target.__name__ == 'add'):
                        
                        matches.append({
                            'matmul': node,
                            'add': user
                        })
        
        return matches
    
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换为融合的Matmul+Add算子"""
        for match in matches:
            matmul_node = match['matmul']
            add_node = match['add']
            
            # 创建融合算子
            with graph.inserting_before(matmul_node):
                fused_node = graph.call_function(
                    self._create_fused_matmul_add,
                    (matmul_node.args[0], matmul_node.args[1]),  # matmul输入
                    {'bias': add_node.args[1] if len(add_node.args) > 1 else None}
                )
            
            # 替换所有使用点
            add_node.replace_all_uses_with(fused_node)
            
            # 删除原始节点
            graph.erase_node(add_node)
            graph.erase_node(matmul_node)
        
        return graph
    
    def _create_fused_matmul_add(self, input1, input2, bias=None):
        """创建融合的Matmul+Add算子"""
        # 实现融合逻辑
        pass

class MatmulAddBiasStrategy(BaseStrategy):
    """矩阵乘法+加法+偏置融合策略"""
    
    def __init__(self):
        super().__init__("MatmulAddBiasStrategy")
    
    def get_priority(self) -> int:
        return 145
    
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配Matmul+Add+Bias模式"""
        matches = []
        
        for node in graph.nodes:
            if (node.op == 'call_function' and 
                node.target.__name__ == 'matmul'):
                
                # 查找后续的加法
                for user in node.users:
                    if (user.op == 'call_function' and 
                        user.target.__name__ == 'add'):
                        
                        # 检查是否有第二个偏置
                        if len(user.args) > 1:
                            matches.append({
                                'matmul': node,
                                'add': user,
                                'has_bias': True
                            })
        
        return matches
    
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换为融合的Matmul+Add+Bias算子"""
        for match in matches:
            matmul_node = match['matmul']
            add_node = match['add']
            
            # 创建融合算子
            with graph.inserting_before(matmul_node):
                fused_node = graph.call_function(
                    self._create_fused_matmul_add_bias,
                    (matmul_node.args[0], matmul_node.args[1]),  # matmul输入
                    {'bias': add_node.args[1]}
                )
            
            # 替换所有使用点
            add_node.replace_all_uses_with(fused_node)
            
            # 删除原始节点
            graph.erase_node(add_node)
            graph.erase_node(matmul_node)
        
        return graph
    
    def _create_fused_matmul_add_bias(self, input1, input2, bias):
        """创建融合的Matmul+Add+Bias算子"""
        # 实现融合逻辑
        pass

class MatmulFusionPattern(BasePattern):
    """矩阵乘法融合Pattern（支持多策略）"""
    
    def __init__(self):
        super().__init__("MatmulFusion", priority=140)
        
        # 添加多种融合策略
        self.add_strategy(MatmulAddStrategy())
        self.add_strategy(MatmulAddBiasStrategy())
    
    def validate_replacement(self, original_graph: Graph, 
                           optimized_graph: Graph) -> bool:
        """验证替换结果的正确性"""
        # 检查节点数量是否减少
        original_nodes = len(list(original_graph.nodes))
        optimized_nodes = len(list(optimized_graph.nodes))
        
        return optimized_nodes < original_nodes
```

**验证方式：**
- [ ] 多策略Pattern基类测试
- [ ] 策略添加和移除测试
- [ ] 多策略组合执行测试
- [ ] Conv+BN+ReLU多策略融合测试
- [ ] Matmul+Add+Bias多策略融合测试

**验证命令：**
```bash
python -m pytest tests/patterns/test_common.py -v
```

### 6.3 验收标准
- [ ] Pattern基类设计完整，支持多策略架构
- [ ] 策略模式实现正确，支持策略组合
- [ ] Pattern管理器能够正确注册和执行多策略Pattern
- [ ] 常用优化Pattern功能正确，支持多种融合策略
- [ ] 单元测试覆盖率 > 90%

## 7. 图相似度匹配系统开发

### 7.1 阶段目标
构建图相似度匹配系统，支持基于torch.fx的大规模图与小规模子结构匹配。

### 7.2 开发步骤

#### 7.2.1 步骤1：图特征提取器（3天）
**开发内容：**
- 实现torch.fx图特征提取
- 支持节点特征和结构特征
- 提供特征向量生成

**具体实现：**
```python
# ngo/similarity/extractor.py
from typing import List, Dict, Any, Set
from torch.fx import Graph, Node, GraphModule
import numpy as np

class GraphFeatureExtractor:
    """图特征提取器"""
    
    def __init__(self):
        self.node_types = set()
        self.op_types = set()
    
    def extract_features(self, graph_module: GraphModule) -> Dict[str, Any]:
        """提取图特征"""
        graph = graph_module.graph
        
        features = {
            'node_count': len(list(graph.nodes)),
            'edge_count': self._count_edges(graph),
            'node_type_distribution': self._get_node_type_distribution(graph),
            'op_type_distribution': self._get_op_type_distribution(graph),
            'degree_distribution': self._get_degree_distribution(graph),
            'structural_features': self._get_structural_features(graph)
        }
        
        return features
    
    def _count_edges(self, graph: Graph) -> int:
        """计算边的数量"""
        edge_count = 0
        for node in graph.nodes:
            edge_count += len([arg for arg in node.args if isinstance(arg, Node)])
            edge_count += len([kwarg for kwarg in node.kwargs.values() if isinstance(kwarg, Node)])
        return edge_count // 2  # 每条边被计算两次
    
    def _get_node_type_distribution(self, graph: Graph) -> Dict[str, int]:
        """获取节点类型分布"""
        distribution = {}
        for node in graph.nodes:
            node_type = type(node).__name__
            distribution[node_type] = distribution.get(node_type, 0) + 1
        return distribution
    
    def _get_op_type_distribution(self, graph: Graph) -> Dict[str, int]:
        """获取操作类型分布"""
        distribution = {}
        for node in graph.nodes:
            if node.op == 'call_function':
                op_type = node.target.__name__ if hasattr(node.target, '__name__') else str(node.target)
            else:
                op_type = node.op
            distribution[op_type] = distribution.get(op_type, 0) + 1
        return distribution
    
    def _get_degree_distribution(self, graph: Graph) -> Dict[int, int]:
        """获取度数分布"""
        degree_count = {}
        for node in graph.nodes:
            degree = len([arg for arg in node.args if isinstance(arg, Node)])
            degree += len([kwarg for kwarg in node.kwargs.values() if isinstance(kwarg, Node)])
            degree_count[degree] = degree_count.get(degree, 0) + 1
        return degree_count
    
    def _get_structural_features(self, graph: Graph) -> Dict[str, Any]:
        """获取结构特征"""
        return {
            'avg_degree': np.mean(list(self._get_degree_distribution(graph).keys())),
            'max_degree': max(self._get_degree_distribution(graph).keys()) if self._get_degree_distribution(graph) else 0,
            'density': self._calculate_density(graph)
        }
    
    def _calculate_density(self, graph: Graph) -> float:
        """计算图密度"""
        n = len(list(graph.nodes))
        if n <= 1:
            return 0.0
        m = self._count_edges(graph)
        max_edges = n * (n - 1) / 2
        return m / max_edges if max_edges > 0 else 0.0
    
    def extract_node_features(self, node: Node) -> Dict[str, Any]:
        """提取单个节点特征"""
        return {
            'op_type': node.op,
            'target_type': type(node.target).__name__ if node.target else None,
            'input_count': len([arg for arg in node.args if isinstance(arg, Node)]),
            'output_count': len(list(node.users)),
            'has_kwargs': len(node.kwargs) > 0
        }
```

**验证方式：**
- [ ] 图特征提取测试
- [ ] 节点特征提取测试
- [ ] 特征计算准确性测试

**验证命令：**
```bash
python -m pytest tests/similarity/test_extractor.py -v
```

#### 7.2.2 步骤2：相似度计算引擎（3天）
**开发内容：**
- 实现多种相似度计算算法
- 支持结构相似度和语义相似度
- 提供相似度评分机制

**具体实现：**
```python
# ngo/similarity/calculator.py
from typing import Dict, Any, List
import numpy as np
from torch.fx import Graph, GraphModule
from .extractor import GraphFeatureExtractor

class SimilarityCalculator:
    """相似度计算器"""
    
    def __init__(self):
        self.extractor = GraphFeatureExtractor()
    
    def calculate_similarity(self, graph1: GraphModule, 
                           graph2: GraphModule) -> Dict[str, float]:
        """计算两个图的相似度"""
        features1 = self.extractor.extract_features(graph1)
        features2 = self.extractor.extract_features(graph2)
        
        # 计算不同维度的相似度
        structural_similarity = self._calculate_structural_similarity(
            features1['structural_features'], 
            features2['structural_features']
        )
        
        node_type_similarity = self._calculate_distribution_similarity(
            features1['node_type_distribution'],
            features2['node_type_distribution']
        )
        
        op_type_similarity = self._calculate_distribution_similarity(
            features1['op_type_distribution'],
            features2['op_type_distribution']
        )
        
        degree_similarity = self._calculate_distribution_similarity(
            features1['degree_distribution'],
            features2['degree_distribution']
        )
        
        # 综合相似度
        overall_similarity = (
            structural_similarity * 0.4 +
            node_type_similarity * 0.3 +
            op_type_similarity * 0.2 +
            degree_similarity * 0.1
        )
        
        return {
            'overall_similarity': overall_similarity,
            'structural_similarity': structural_similarity,
            'node_type_similarity': node_type_similarity,
            'op_type_similarity': op_type_similarity,
            'degree_similarity': degree_similarity
        }
    
    def _calculate_structural_similarity(self, features1: Dict[str, Any], 
                                       features2: Dict[str, Any]) -> float:
        """计算结构相似度"""
        # 使用欧几里得距离计算相似度
        vec1 = np.array([features1['avg_degree'], features1['max_degree'], features1['density']])
        vec2 = np.array([features2['avg_degree'], features2['max_degree'], features2['density']])
        
        distance = np.linalg.norm(vec1 - vec2)
        max_distance = np.linalg.norm(np.array([100, 100, 1.0]))  # 最大可能距离
        
        return 1.0 - (distance / max_distance)
    
    def _calculate_distribution_similarity(self, dist1: Dict[str, int], 
                                          dist2: Dict[str, int]) -> float:
        """计算分布相似度"""
        # 获取所有类型
        all_types = set(dist1.keys()) | set(dist2.keys())
        
        if not all_types:
            return 1.0
        
        # 计算余弦相似度
        vec1 = np.array([dist1.get(t, 0) for t in all_types])
        vec2 = np.array([dist2.get(t, 0) for t in all_types])
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        cosine_sim = np.dot(vec1, vec2) / (norm1 * norm2)
        return max(0.0, cosine_sim)
    
    def find_similar_subgraphs(self, target_graph: GraphModule, 
                              query_graph: GraphModule, 
                              threshold: float = 0.8) -> List[Dict[str, Any]]:
        """在目标图中查找与查询图相似的子图"""
        # 提取查询图特征
        query_features = self.extractor.extract_features(query_graph)
        
        # 在目标图中查找相似子图
        matches = []
        
        # 这里需要实现子图枚举和匹配算法
        # 由于复杂度较高，这里提供一个简化版本
        subgraphs = self._enumerate_subgraphs(target_graph, max_nodes=20)
        
        for subgraph in subgraphs:
            similarity_score = self.calculate_similarity(subgraph, query_graph)
            
            if similarity_score['overall_similarity'] >= threshold:
                matches.append({
                    'subgraph': subgraph,
                    'similarity': similarity_score,
                    'position': self._get_subgraph_position(subgraph)
                })
        
        # 按相似度排序
        matches.sort(key=lambda x: x['similarity']['overall_similarity'], reverse=True)
        
        return matches
    
    def _enumerate_subgraphs(self, graph: GraphModule, max_nodes: int) -> List[GraphModule]:
        """枚举子图"""
        # 实现子图枚举算法
        # 由于复杂度较高，实际实现需要优化
        return []
    
    def _get_subgraph_position(self, subgraph: GraphModule) -> Dict[str, Any]:
        """获取子图位置信息"""
        # 实现子图位置定位逻辑
        return {}
```

**验证方式：**
- [ ] 相似度计算测试
- [ ] 分布相似度测试
- [ ] 综合相似度测试

**验证命令：**
```bash
python -m pytest tests/similarity/test_calculator.py -v
```

#### 7.2.3 步骤3：大规模图匹配优化（4天）
**开发内容：**
- 实现大规模图的高效匹配算法
- 支持索引优化和并行处理
- 提供内存优化机制

**具体实现：**
```python
# ngo/similarity/large_graph_matcher.py
from typing import List, Dict, Any, Set, Optional
from torch.fx import Graph, Node, GraphModule
from .extractor import GraphFeatureExtractor
from .calculator import SimilarityCalculator
import threading
from concurrent.futures import ThreadPoolExecutor

class LargeGraphMatcher:
    """大规模图匹配器"""
    
    def __init__(self, max_workers: int = 4):
        self.extractor = GraphFeatureExtractor()
        self.calculator = SimilarityCalculator()
        self.max_workers = max_workers
        
        # 构建索引
        self.node_index: Dict[str, List[Node]] = {}
        self.type_index: Dict[str, List[Node]] = {}
        self.structure_index: Dict[str, List[Node]] = {}
    
    def build_indexes(self, graph: GraphModule):
        """为图构建索引"""
        graph_nodes = list(graph.graph.nodes)
        
        # 节点类型索引
        self.node_index.clear()
        for node in graph_nodes:
            node_type = type(node).__name__
            if node_type not in self.node_index:
                self.node_index[node_type] = []
            self.node_index[node_type].append(node)
        
        # 操作类型索引
        self.type_index.clear()
        for node in graph_nodes:
            op_type = node.op
            if op_type not in self.type_index:
                self.type_index[op_type] = []
            self.type_index[op_type].append(node)
        
        # 结构特征索引
        self.structure_index.clear()
        for node in graph_nodes:
            # 基于节点的度数和邻居特征构建结构签名
            signature = self._get_structure_signature(node)
            if signature not in self.structure_index:
                self.structure_index[signature] = []
            self.structure_index[signature].append(node)
    
    def _get_structure_signature(self, node: Node) -> str:
        """获取节点结构签名"""
        input_count = len([arg for arg in node.args if isinstance(arg, Node)])
        output_count = len(list(node.users))
        
        # 简化的结构签名
        return f"{node.op}_{input_count}_{output_count}"
    
    def find_similar_subgraphs_parallel(self, target_graph: GraphModule, 
                                       query_graph: GraphModule,
                                       threshold: float = 0.8) -> List[Dict[str, Any]]:
        """并行查找相似子图"""
        # 构建索引
        self.build_indexes(target_graph)
        
        # 提取查询图特征
        query_features = self.extractor.extract_features(query_graph)
        
        # 生成候选子图
        candidates = self._generate_candidates(target_graph, query_features)
        
        # 并行处理候选子图
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            for candidate in candidates:
                future = executor.submit(
                    self._evaluate_candidate, 
                    candidate, query_graph, threshold
                )
                futures.append(future)
            
            matches = []
            for future in futures:
                result = future.result()
                if result:
                    matches.append(result)
        
        # 按相似度排序
        matches.sort(key=lambda x: x['similarity']['overall_similarity'], reverse=True)
        
        return matches
    
    def _generate_candidates(self, target_graph: GraphModule, 
                           query_features: Dict[str, Any]) -> List[GraphModule]:
        """生成候选子图"""
        candidates = []
        
        # 基于特征索引生成候选
        # 这里提供一个简化的实现
        
        # 基于操作类型分布生成候选
        for op_type, count in query_features['op_type_distribution'].items():
            if op_type in self.type_index:
                nodes = self.type_index[op_type]
                
                # 为每个操作类型生成一些候选子图
                for i in range(min(10, len(nodes))):
                    candidate = self._extract_subgraph_around_node(
                        target_graph, nodes[i], radius=2
                    )
                    if candidate:
                        candidates.append(candidate)
        
        return candidates
    
    def _extract_subgraph_around_node(self, graph: GraphModule, 
                                     center_node: Node, 
                                     radius: int) -> Optional[GraphModule]:
        """围绕中心节点提取子图"""
        # 实现子图提取逻辑
        pass
    
    def _evaluate_candidate(self, candidate: GraphModule, 
                           query_graph: GraphModule,
                           threshold: float) -> Optional[Dict[str, Any]]:
        """评估候选子图"""
        try:
            similarity = self.calculator.calculate_similarity(candidate, query_graph)
            
            if similarity['overall_similarity'] >= threshold:
                return {
                    'subgraph': candidate,
                    'similarity': similarity,
                    'position': self._get_subgraph_position(candidate)
                }
        except Exception:
            pass
        
        return None
    
    def _get_subgraph_position(self, subgraph: GraphModule) -> Dict[str, Any]:
        """获取子图位置信息"""
        # 实现子图位置定位逻辑
        return {}
```

**验证方式：**
- [ ] 索引构建测试
- [ ] 并行匹配测试
- [ ] 内存优化测试

**验证命令：**
```bash
python -m pytest tests/similarity/test_large_graph_matcher.py -v
```

#### 7.2.4 步骤4：子结构管理器（2天）
**开发内容：**
- 实现典型子结构管理
- 支持子结构注册和查询
- 提供子结构关联Pattern功能

**具体实现：**
```python
# ngo/similarity/substructure_manager.py
from typing import Dict, List, Any, Optional
from torch.fx import GraphModule
from .calculator import SimilarityCalculator

class SubstructureManager:
    """子结构管理器"""
    
    def __init__(self):
        self.substructures: Dict[str, GraphModule] = {}
        self.substructure_metadata: Dict[str, Dict[str, Any]] = {}
        self.pattern_associations: Dict[str, List[str]] = {}
        self.calculator = SimilarityCalculator()
    
    def register_substructure(self, name: str, 
                              subgraph: GraphModule,
                              metadata: Optional[Dict[str, Any]] = None) -> bool:
        """注册典型子结构"""
        try:
            self.substructures[name] = subgraph
            self.substructure_metadata[name] = metadata or {}
            return True
        except Exception:
            return False
    
    def find_similar_substructures(self, target_graph: GraphModule,
                                  threshold: float = 0.8) -> List[Dict[str, Any]]:
        """在目标图中查找与注册子结构相似的子图"""
        results = []
        
        for substructure_name, substructure in self.substructures.items():
            matches = self.calculator.find_similar_subgraphs(
                target_graph, substructure, threshold
            )
            
            for match in matches:
                results.append({
                    'substructure_name': substructure_name,
                    'substructure_metadata': self.substructure_metadata[substructure_name],
                    'match': match
                })
        
        # 按相似度排序
        results.sort(key=lambda x: x['match']['similarity']['overall_similarity'], 
                    reverse=True)
        
        return results
    
    def associate_with_pattern(self, substructure_name: str, 
                              pattern_name: str) -> bool:
        """将子结构与Pattern关联"""
        if substructure_name not in self.substructures:
            return False
        
        if substructure_name not in self.pattern_associations:
            self.pattern_associations[substructure_name] = []
        
        if pattern_name not in self.pattern_associations[substructure_name]:
            self.pattern_associations[substructure_name].append(pattern_name)
        
        return True
    
    def get_optimization_suggestions(self, target_graph: GraphModule,
                                   threshold: float = 0.8) -> List[Dict[str, Any]]:
        """获取优化建议"""
        similar_substructures = self.find_similar_substructures(
            target_graph, threshold
        )
        
        suggestions = []
        for result in similar_substructures:
            substructure_name = result['substructure_name']
            associated_patterns = self.pattern_associations.get(
                substructure_name, []
            )
            
            if associated_patterns:
                suggestions.append({
                    'substructure': substructure_name,
                    'similarity': result['match']['similarity']['overall_similarity'],
                    'position': result['match']['position'],
                    'suggested_patterns': associated_patterns,
                    'expected_improvement': self._estimate_improvement(
                        result['match']['similarity']
                    )
                })
        
        return suggestions
    
    def _estimate_improvement(self, similarity: Dict[str, float]) -> float:
        """估算优化改进程度"""
        # 基于相似度分数估算改进程度
        base_improvement = similarity['overall_similarity']
        
        # 根据不同维度的相似度调整估算
        if similarity['structural_similarity'] > 0.9:
            base_improvement *= 1.2
        
        if similarity['op_type_similarity'] > 0.95:
            base_improvement *= 1.1
        
        return min(base_improvement, 1.0)
    
    def get_substructure_info(self, name: str) -> Optional[Dict[str, Any]]:
        """获取子结构信息"""
        if name not in self.substructures:
            return None
        
        return {
            'name': name,
            'metadata': self.substructure_metadata[name],
            'associated_patterns': self.pattern_associations.get(name, []),
            'features': self.calculator.extractor.extract_features(
                self.substructures[name]
            )
        }
    
    def list_substructures(self) -> List[str]:
        """列出所有注册的子结构"""
        return list(self.substructures.keys())
```

**验证方式：**
- [ ] 子结构注册测试
- [ ] 相似度查找测试
- [ ] Pattern关联测试
- [ ] 优化建议生成测试

**验证命令：**
```bash
python -m pytest tests/similarity/test_substructure_manager.py -v
```

### 7.3 验收标准
- [ ] 图特征提取器功能正确
- [ ] 相似度计算算法准确
- [ ] 大规模图匹配优化有效
- [ ] 子结构管理器功能完整
- [ ] 单元测试覆盖率 > 90%

## 8. 工具类系统开发

### 8.1 阶段目标
开发NGO项目的核心工具类系统，为整个优化器提供图操作、可视化、性能监控、日志记录和性能分析等基础功能支持。

### 8.2 开发步骤

#### 8.2.1 步骤1：图操作工具开发（2天）
**开发内容：**
- 实现图结构分析和操作工具
- 提供节点和边的统计功能
- 实现图遍历和搜索算法

**具体实现：**
```python
# ngo/utils/graph_utils.py
from typing import List, Dict, Any, Optional, Set, Tuple
from torch.fx import Graph, Node, GraphModule
import torch

class GraphUtils:
    """图操作工具类"""
    
    @staticmethod
    def count_nodes(graph: Graph) -> int:
        """计算图中节点数量"""
        return len(list(graph.nodes))
    
    @staticmethod
    def count_edges(graph: Graph) -> int:
        """计算图中边数量"""
        edge_count = 0
        for node in graph.nodes:
            edge_count += len([arg for arg in node.args if isinstance(arg, Node)])
            edge_count += len([kwarg for kwarg in node.kwargs.values() if isinstance(kwarg, Node)])
        return edge_count // 2
    
    @staticmethod
    def get_node_types(graph: Graph) -> Dict[str, int]:
        """获取节点类型分布"""
        type_count = {}
        for node in graph.nodes:
            node_type = type(node).__name__
            type_count[node_type] = type_count.get(node_type, 0) + 1
        return type_count
    
    @staticmethod
    def get_operation_types(graph: Graph) -> Dict[str, int]:
        """获取操作类型分布"""
        op_count = {}
        for node in graph.nodes:
            if node.op == 'call_function':
                op_name = node.target.__name__ if hasattr(node.target, '__name__') else str(node.target)
            elif node.op == 'call_module':
                op_name = str(node.target)
            else:
                op_name = node.op
            op_count[op_name] = op_count.get(op_name, 0) + 1
        return op_count
    
    @staticmethod
    def find_nodes_by_type(graph: Graph, node_type: str) -> List[Node]:
        """根据类型查找节点"""
        return [node for node in graph.nodes if type(node).__name__ == node_type]
    
    @staticmethod
    def find_nodes_by_op(graph: Graph, op_type: str) -> List[Node]:
        """根据操作类型查找节点"""
        return [node for node in graph.nodes if node.op == op_type]
    
    @staticmethod
    def get_node_inputs(node: Node) -> List[Node]:
        """获取节点的输入节点"""
        inputs = []
        for arg in node.args:
            if isinstance(arg, Node):
                inputs.append(arg)
        for kwarg in node.kwargs.values():
            if isinstance(kwarg, Node):
                inputs.append(kwarg)
        return inputs
    
    @staticmethod
    def get_node_outputs(node: Node) -> List[Node]:
        """获取节点的输出节点"""
        return list(node.users)
    
    @staticmethod
    def extract_subgraph(graph: Graph, nodes: List[Node]) -> Graph:
        """提取子图"""
        # 创建新图
        subgraph = Graph()
        
        # 节点映射
        node_map = {}
        
        # 复制节点
        for node in nodes:
            with subgraph.inserting_before(None):
                new_node = subgraph.node_copy(node)
            node_map[node] = new_node
        
        # 重建连接
        for node, new_node in node_map.items():
            # 更新参数
            new_args = []
            for arg in node.args:
                if isinstance(arg, Node) and arg in node_map:
                    new_args.append(node_map[arg])
                else:
                    new_args.append(arg)
            new_node.args = tuple(new_args)
            
            # 更新关键字参数
            new_kwargs = {}
            for key, value in node.kwargs.items():
                if isinstance(value, Node) and value in node_map:
                    new_kwargs[key] = node_map[value]
                else:
                    new_kwargs[key] = value
            new_node.kwargs = new_kwargs
        
        return subgraph
    
    @staticmethod
    def validate_graph_integrity(graph: Graph) -> bool:
        """验证图完整性"""
        try:
            # 检查所有节点
            for node in graph.nodes:
                # 检查参数
                for arg in node.args:
                    if isinstance(arg, Node):
                        if arg not in list(graph.nodes):
                            return False
                
                # 检查关键字参数
                for kwarg in node.kwargs.values():
                    if isinstance(kwarg, Node):
                        if kwarg not in list(graph.nodes):
                            return False
            
            return True
        except Exception:
            return False
    
    @staticmethod
    def get_graph_statistics(graph: Graph) -> Dict[str, Any]:
        """获取图统计信息"""
        return {
            'node_count': GraphUtils.count_nodes(graph),
            'edge_count': GraphUtils.count_edges(graph),
            'node_types': GraphUtils.get_node_types(graph),
            'operation_types': GraphUtils.get_operation_types(graph),
            'density': GraphUtils.calculate_graph_density(graph),
            'avg_degree': GraphUtils.calculate_average_degree(graph)
        }
    
    @staticmethod
    def calculate_graph_density(graph: Graph) -> float:
        """计算图密度"""
        n = GraphUtils.count_nodes(graph)
        if n <= 1:
            return 0.0
        m = GraphUtils.count_edges(graph)
        max_edges = n * (n - 1) / 2
        return m / max_edges if max_edges > 0 else 0.0
    
    @staticmethod
    def calculate_average_degree(graph: Graph) -> float:
        """计算平均度数"""
        total_degree = 0
        node_count = GraphUtils.count_nodes(graph)
        
        if node_count == 0:
            return 0.0
        
        for node in graph.nodes:
            degree = len(GraphUtils.get_node_inputs(node)) + len(GraphUtils.get_node_outputs(node))
            total_degree += degree
        
        return total_degree / node_count

class GraphComparator:
    """图比较工具类"""
    
    @staticmethod
    def are_isomorphic(graph1: Graph, graph2: Graph) -> bool:
        """检查两个图是否同构"""
        # 简化的同构检查
        stats1 = GraphUtils.get_graph_statistics(graph1)
        stats2 = GraphUtils.get_graph_statistics(graph2)
        
        return (
            stats1['node_count'] == stats2['node_count'] and
            stats1['edge_count'] == stats2['edge_count'] and
            stats1['node_types'] == stats2['node_types'] and
            stats1['operation_types'] == stats2['operation_types']
        )
    
    @staticmethod
    def calculate_similarity(graph1: Graph, graph2: Graph) -> float:
        """计算图相似度"""
        stats1 = GraphUtils.get_graph_statistics(graph1)
        stats2 = GraphUtils.get_graph_statistics(graph2)
        
        # 简化的相似度计算
        node_count_sim = 1.0 - abs(stats1['node_count'] - stats2['node_count']) / max(stats1['node_count'], stats2['node_count'])
        edge_count_sim = 1.0 - abs(stats1['edge_count'] - stats2['edge_count']) / max(stats1['edge_count'], stats2['edge_count'])
        
        return (node_count_sim + edge_count_sim) / 2.0
```

**验证方式：**
- [ ] 图统计功能正确性测试
- [ ] 图遍历算法验证
- [ ] 图相似度计算准确性测试

**验证命令：**
```bash
python -m pytest tests/utils/test_graph_utils.py -v
```

#### 8.2.2 步骤2：可视化工具开发（2天）
**开发内容：**
- 实现图结构可视化功能
- 提供多种可视化输出格式
- 支持图优化前后对比展示

**具体实现：**
```python
# ngo/utils/visualization.py
from typing import Dict, List, Any, Optional
from torch.fx import Graph, Node, GraphModule
import graphviz
import matplotlib.pyplot as plt
import networkx as nx
import json

class GraphVisualizer:
    """图可视化工具"""
    
    def __init__(self):
        self.output_dir = "graph_visualizations"
    
    def render_graph(self, graph: Graph, output_name: str = "graph", 
                    format: str = "png", engine: str = "dot") -> str:
        """渲染图为图像"""
        dot = graphviz.Digraph(comment="NGO Graph Visualization", engine=engine)
        
        # 添加节点
        for i, node in enumerate(graph.nodes):
            node_label = self._get_node_label(node)
            node_attrs = self._get_node_attributes(node)
            
            dot.node(str(i), node_label, **node_attrs)
        
        # 添加边
        for i, node in enumerate(graph.nodes):
            for j, arg in enumerate(node.args):
                if isinstance(arg, Node):
                    source_idx = list(graph.nodes).index(arg)
                    dot.edge(str(source_idx), str(i), label=f"arg{j}")
            
            for key, value in node.kwargs.items():
                if isinstance(value, Node):
                    source_idx = list(graph.nodes).index(value)
                    dot.edge(str(source_idx), str(i), label=f"kwarg_{key}")
        
        # 渲染图像
        output_path = dot.render(filename=output_name, directory=self.output_dir, 
                               format=format, cleanup=True)
        return output_path
    
    def _get_node_label(self, node: Node) -> str:
        """获取节点标签"""
        if node.op == 'placeholder':
            return f"Input\\n{node.name}"
        elif node.op == 'get_attr':
            return f"GetAttr\\n{node.target}"
        elif node.op == 'call_function':
            return f"Function\\n{node.target.__name__ if hasattr(node.target, '__name__') else str(node.target)}"
        elif node.op == 'call_method':
            return f"Method\\n{node.target}"
        elif node.op == 'call_module':
            return f"Module\\n{node.target}"
        elif node.op == 'output':
            return "Output"
        else:
            return f"Unknown\\n{node.op}"
    
    def _get_node_attributes(self, node: Node) -> Dict[str, str]:
        """获取节点属性"""
        attrs = {
            'shape': 'box',
            'style': 'rounded,filled',
            'fontname': 'Arial'
        }
        
        # 根据节点类型设置颜色
        if node.op == 'placeholder':
            attrs['fillcolor'] = 'lightgreen'
        elif node.op == 'get_attr':
            attrs['fillcolor'] = 'lightblue'
        elif node.op in ['call_function', 'call_method', 'call_module']:
            attrs['fillcolor'] = 'lightyellow'
        elif node.op == 'output':
            attrs['fillcolor'] = 'lightcoral'
        else:
            attrs['fillcolor'] = 'lightgray'
        
        return attrs
    
    def create_interactive_graph(self, graph: Graph, output_file: str = "interactive_graph.html") -> str:
        """创建交互式图可视化"""
        try:
            import plotly.graph_objects as go
            import plotly.offline as pyo
            
            # 创建NetworkX图
            G = nx.DiGraph()
            
            # 添加节点
            for i, node in enumerate(graph.nodes):
                G.add_node(i, label=self._get_node_label(node), 
                          type=node.op, pos=(i % 5, i // 5))
            
            # 添加边
            for i, node in enumerate(graph.nodes):
                for arg in node.args:
                    if isinstance(arg, Node):
                        source_idx = list(graph.nodes).index(arg)
                        G.add_edge(source_idx, i)
                
                for value in node.kwargs.values():
                    if isinstance(value, Node):
                        source_idx = list(graph.nodes).index(value)
                        G.add_edge(source_idx, i)
            
            # 创建边轨迹
            edge_trace = []
            for edge in G.edges():
                x0, y0 = G.nodes[edge[0]]['pos']
                x1, y1 = G.nodes[edge[1]]['pos']
                edge_trace.append(go.Scatter(
                    x=[x0, x1, None], y=[y0, y1, None],
                    line=dict(width=1, color='#888'),
                    hoverinfo='none',
                    mode='lines'
                ))
            
            # 创建节点轨迹
            node_trace = []
            for node in G.nodes():
                x, y = G.nodes[node]['pos']
                node_trace.append(go.Scatter(
                    x=[x], y=[y],
                    text=G.nodes[node]['label'],
                    mode='markers+text',
                    hoverinfo='text',
                    textposition='middle center',
                    marker=dict(
                        size=30,
                        color=self._get_node_color(G.nodes[node]['type']),
                        line=dict(width=2, color='black')
                    )
                ))
            
            # 创建图形
            fig = go.Figure(data=edge_trace + node_trace,
                           layout=go.Layout(
                               title='Interactive Graph Visualization',
                               showlegend=False,
                               hovermode='closest',
                               margin=dict(b=20, l=5, r=5, t=40),
                               xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                               yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                           ))
            
            # 保存HTML文件
            pyo.plot(fig, filename=output_file, auto_open=False)
            return output_file
            
        except ImportError:
            print("Plotly not available. Skipping interactive visualization.")
            return ""
    
    def _get_node_color(self, node_type: str) -> str:
        """获取节点颜色"""
        color_map = {
            'placeholder': 'lightgreen',
            'get_attr': 'lightblue',
            'call_function': 'lightyellow',
            'call_method': 'lightyellow',
            'call_module': 'lightyellow',
            'output': 'lightcoral'
        }
        return color_map.get(node_type, 'lightgray')
    
    def export_graph_json(self, graph: Graph, output_file: str) -> str:
        """导出图为JSON格式"""
        graph_data = {
            'nodes': [],
            'edges': []
        }
        
        # 添加节点
        for i, node in enumerate(graph.nodes):
            graph_data['nodes'].append({
                'id': i,
                'op': node.op,
                'target': str(node.target) if node.target else None,
                'name': node.name if hasattr(node, 'name') else None,
                'label': self._get_node_label(node)
            })
        
        # 添加边
        for i, node in enumerate(graph.nodes):
            for j, arg in enumerate(node.args):
                if isinstance(arg, Node):
                    source_idx = list(graph.nodes).index(arg)
                    graph_data['edges'].append({
                        'source': source_idx,
                        'target': i,
                        'type': 'arg',
                        'index': j
                    })
            
            for key, value in node.kwargs.items():
                if isinstance(value, Node):
                    source_idx = list(graph.nodes).index(value)
                    graph_data['edges'].append({
                        'source': source_idx,
                        'target': i,
                        'type': 'kwarg',
                        'key': key
                    })
        
        # 保存JSON文件
        with open(output_file, 'w') as f:
            json.dump(graph_data, f, indent=2)
        
        return output_file

class OptimizationVisualizer:
    """优化过程可视化工具"""
    
    def __init__(self):
        self.optimization_steps = []
    
    def record_step(self, step_name: str, graph: Graph, 
                   execution_time: float, stats: Dict[str, Any]):
        """记录优化步骤"""
        self.optimization_steps.append({
            'step_name': step_name,
            'graph': graph,
            'execution_time': execution_time,
            'stats': stats,
            'timestamp': len(self.optimization_steps)
        })
    
    def generate_optimization_report(self, output_file: str = "optimization_report.html") -> str:
        """生成优化报告"""
        if not self.optimization_steps:
            return ""
        
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            import plotly.offline as pyo
            
            # 准备数据
            step_names = [step['step_name'] for step in self.optimization_steps]
            execution_times = [step['execution_time'] for step in self.optimization_steps]
            node_counts = [step['stats'].get('node_count', 0) for step in self.optimization_steps]
            edge_counts = [step['stats'].get('edge_count', 0) for step in self.optimization_steps]
            
            # 创建子图
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Execution Time', 'Node Count', 'Edge Count', 'Optimization Progress'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # 执行时间图
            fig.add_trace(
                go.Bar(x=step_names, y=execution_times, name='Execution Time'),
                row=1, col=1
            )
            
            # 节点数量图
            fig.add_trace(
                go.Scatter(x=step_names, y=node_counts, mode='lines+markers', name='Node Count'),
                row=1, col=2
            )
            
            # 边数量图
            fig.add_trace(
                go.Scatter(x=step_names, y=edge_counts, mode='lines+markers', name='Edge Count'),
                row=2, col=1
            )
            
            # 优化进度图
            fig.add_trace(
                go.Scatter(x=step_names, y=range(len(step_names)), mode='lines+markers', name='Progress'),
                row=2, col=2
            )
            
            # 更新布局
            fig.update_layout(
                title_text="Optimization Process Report",
                showlegend=False,
                height=800
            )
            
            # 保存HTML文件
            pyo.plot(fig, filename=output_file, auto_open=False)
            return output_file
            
        except ImportError:
            print("Plotly not available. Skipping optimization report.")
            return ""
```

**验证方式：**
- [ ] 图可视化功能测试
- [ ] 多种输出格式验证
- [ ] 优化对比展示测试

**验证命令：**
```bash
python -m pytest tests/utils/test_visualization.py -v
```

#### 8.2.3 步骤3：性能指标工具开发（2天）
**开发内容：**
- 实现性能监控和指标收集
- 提供内存和计算资源监控
- 支持性能基准测试

**具体实现：**
```python
# ngo/utils/metrics.py
from typing import Dict, List, Any, Optional, Tuple
import time
import psutil
import torch
from torch.fx import Graph, GraphModule
import numpy as np

class PerformanceMetrics:
    """性能指标收集工具"""
    
    def __init__(self):
        self.metrics_history = []
        self.current_session = {}
    
    def start_session(self, session_name: str):
        """开始性能收集会话"""
        self.current_session = {
            'session_name': session_name,
            'start_time': time.time(),
            'start_memory': psutil.Process().memory_info().rss / 1024 / 1024,  # MB
            'metrics': []
        }
    
    def record_metric(self, metric_name: str, value: Any, unit: str = ""):
        """记录性能指标"""
        if not self.current_session:
            raise ValueError("No active session. Call start_session() first.")
        
        metric = {
            'name': metric_name,
            'value': value,
            'unit': unit,
            'timestamp': time.time() - self.current_session['start_time']
        }
        
        self.current_session['metrics'].append(metric)
    
    def end_session(self):
        """结束性能收集会话"""
        if not self.current_session:
            return
        
        self.current_session['end_time'] = time.time()
        self.current_session['end_memory'] = psutil.Process().memory_info().rss / 1024 / 1024
        self.current_session['duration'] = self.current_session['end_time'] - self.current_session['start_time']
        self.current_session['memory_usage'] = self.current_session['end_memory'] - self.current_session['start_memory']
        
        self.metrics_history.append(self.current_session.copy())
        self.current_session = {}
    
    def get_session_summary(self, session_name: Optional[str] = None) -> Dict[str, Any]:
        """获取会话摘要"""
        if session_name:
            sessions = [s for s in self.metrics_history if s['session_name'] == session_name]
        else:
            sessions = self.metrics_history[-1:] if self.metrics_history else []
        
        if not sessions:
            return {}
        
        session = sessions[0]
        return {
            'session_name': session['session_name'],
            'duration': session['duration'],
            'memory_usage': session['memory_usage'],
            'metrics_count': len(session['metrics']),
            'metrics': session['metrics']
        }
    
    def compare_sessions(self, session_names: List[str]) -> Dict[str, Any]:
        """比较多个会话"""
        sessions = {}
        for name in session_names:
            for session in self.metrics_history:
                if session['session_name'] == name:
                    sessions[name] = session
                    break
        
        comparison = {}
        for name, session in sessions.items():
            comparison[name] = {
                'duration': session['duration'],
                'memory_usage': session['memory_usage'],
                'metrics': {m['name']: m['value'] for m in session['metrics']}
            }
        
        return comparison

class GraphMetrics:
    """图指标分析工具"""
    
    @staticmethod
    def calculate_graph_complexity(graph: Graph) -> Dict[str, float]:
        """计算图复杂度指标"""
        node_count = len(list(graph.nodes))
        
        # 计算边的数量
        edge_count = 0
        for node in graph.nodes:
            edge_count += len([arg for arg in node.args if isinstance(arg, type(node))])
            edge_count += len([kwarg for kwarg in node.kwargs.values() if isinstance(kwarg, type(node))])
        
        # 计算复杂度指标
        density = GraphMetrics.calculate_density(node_count, edge_count)
        avg_degree = GraphMetrics.calculate_average_degree(node_count, edge_count)
        
        return {
            'node_count': node_count,
            'edge_count': edge_count,
            'density': density,
            'average_degree': avg_degree,
            'complexity_score': GraphMetrics.calculate_complexity_score(node_count, edge_count)
        }
    
    @staticmethod
    def calculate_density(node_count: int, edge_count: int) -> float:
        """计算图密度"""
        if node_count <= 1:
            return 0.0
        max_edges = node_count * (node_count - 1) / 2
        return edge_count / max_edges if max_edges > 0 else 0.0
    
    @staticmethod
    def calculate_average_degree(node_count: int, edge_count: int) -> float:
        """计算平均度数"""
        return (2 * edge_count) / node_count if node_count > 0 else 0.0
    
    @staticmethod
    def calculate_complexity_score(node_count: int, edge_count: int) -> float:
        """计算复杂度分数"""
        # 简化的复杂度计算
        return node_count * 0.5 + edge_count * 0.3
    
    @staticmethod
    def analyze_optimization_impact(original_graph: Graph, 
                                 optimized_graph: Graph) -> Dict[str, Any]:
        """分析优化影响"""
        original_metrics = GraphMetrics.calculate_graph_complexity(original_graph)
        optimized_metrics = GraphMetrics.calculate_graph_complexity(optimized_graph)
        
        return {
            'original_complexity': original_metrics,
            'optimized_complexity': optimized_metrics,
            'node_reduction': original_metrics['node_count'] - optimized_metrics['node_count'],
            'edge_reduction': original_metrics['edge_count'] - optimized_metrics['edge_count'],
            'complexity_reduction': original_metrics['complexity_score'] - optimized_metrics['complexity_score'],
            'optimization_ratio': optimized_metrics['complexity_score'] / original_metrics['complexity_score'] if original_metrics['complexity_score'] > 0 else 1.0
        }

class ModelBenchmark:
    """模型性能基准测试工具"""
    
    def __init__(self):
        self.benchmark_results = []
    
    def benchmark_model(self, model: torch.nn.Module, 
                        input_shapes: List[Tuple],
                        num_runs: int = 100,
                        warmup_runs: int = 10) -> Dict[str, Any]:
        """基准测试模型性能"""
        device = next(model.parameters()).device
        results = {}
        
        for shape in input_shapes:
            # 准备输入数据
            input_data = torch.randn(shape, device=device)
            
            # 预热
            for _ in range(warmup_runs):
                with torch.no_grad():
                    _ = model(input_data)
            
            # 性能测试
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.time()
            
            for _ in range(num_runs):
                with torch.no_grad():
                    _ = model(input_data)
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.time()
            
            # 计算指标
            avg_time = (end_time - start_time) / num_runs
            throughput = 1.0 / avg_time if avg_time > 0 else 0.0
            
            # 内存使用
            if torch.cuda.is_available():
                memory_used = torch.cuda.memory_allocated(device) / 1024 / 1024  # MB
            else:
                memory_used = psutil.Process().memory_info().rss / 1024 / 1024
            
            results[str(shape)] = {
                'avg_time_ms': avg_time * 1000,
                'throughput_ops': throughput,
                'memory_usage_mb': memory_used,
                'input_shape': shape
            }
        
        return results
    
    def compare_models(self, models: Dict[str, torch.nn.Module],
                      input_shapes: List[Tuple],
                      num_runs: int = 100) -> Dict[str, Any]:
        """比较多个模型的性能"""
        comparison = {}
        
        for name, model in models.items():
            print(f"Benchmarking {name}...")
            results = self.benchmark_model(model, input_shapes, num_runs)
            comparison[name] = results
        
        # 计算加速比
        baseline_name = list(comparison.keys())[0]
        baseline_results = comparison[baseline_name]
        
        for name, results in comparison.items():
            if name != baseline_name:
                for shape in input_shapes:
                    shape_key = str(shape)
                    if shape_key in results and shape_key in baseline_results:
                        speedup = baseline_results[shape_key]['avg_time_ms'] / results[shape_key]['avg_time_ms']
                        results[shape_key]['speedup_vs_baseline'] = speedup
        
        return comparison
    
    def generate_benchmark_report(self, comparison: Dict[str, Any], 
                                output_file: str = "benchmark_report.html") -> str:
        """生成基准测试报告"""
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            import plotly.offline as pyo
            
            model_names = list(comparison.keys())
            input_shapes = [list(model.values())[0].keys()]
            
            # 创建性能比较图
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Execution Time', 'Throughput', 'Memory Usage', 'Speedup'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # 执行时间比较
            for model_name in model_names:
                times = [results[shape]['avg_time_ms'] for shape in input_shapes[0] for results in [comparison[model_name]]]
                fig.add_trace(
                    go.Bar(x=input_shapes[0], y=times, name=model_name),
                    row=1, col=1
                )
            
            # 吞吐量比较
            for model_name in model_names:
                throughput = [results[shape]['throughput_ops'] for shape in input_shapes[0] for results in [comparison[model_name]]]
                fig.add_trace(
                    go.Scatter(x=input_shapes[0], y=throughput, mode='lines+markers', name=model_name),
                    row=1, col=2
                )
            
            # 内存使用比较
            for model_name in model_names:
                memory = [results[shape]['memory_usage_mb'] for shape in input_shapes[0] for results in [comparison[model_name]]]
                fig.add_trace(
                    go.Bar(x=input_shapes[0], y=memory, name=model_name),
                    row=2, col=1
                )
            
            # 加速比比较
            baseline_name = model_names[0]
            for model_name in model_names[1:]:
                speedup = [results[shape].get('speedup_vs_baseline', 1.0) for shape in input_shapes[0] for results in [comparison[model_name]]]
                fig.add_trace(
                    go.Scatter(x=input_shapes[0], y=speedup, mode='lines+markers', name=f"{model_name} vs {baseline_name}"),
                    row=2, col=2
                )
            
            # 更新布局
            fig.update_layout(
                title_text="Model Performance Benchmark Report",
                showlegend=True,
                height=800
            )
            
            # 保存HTML文件
            pyo.plot(fig, filename=output_file, auto_open=False)
            return output_file
            
        except ImportError:
            print("Plotly not available. Skipping benchmark report.")
            return ""
```

**验证方式：**
- [ ] 性能指标收集准确性测试
- [ ] 内存监控功能验证
- [ ] 基准测试功能测试

**验证命令：**
```bash
python -m pytest tests/utils/test_metrics.py -v
```

#### 8.2.4 步骤4：日志工具开发（1天）
**开发内容：**
- 实现统一的日志管理系统
- 支持多级别日志输出
- 提供日志文件管理功能

**具体实现：**
```python
# ngo/utils/logger.py
import logging
import sys
import os
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path

class NGOLogger:
    """NGO日志工具"""
    
    def __init__(self, name: str = "ngo", level: int = logging.INFO):
        self.name = name
        self.level = level
        self.logger = self._setup_logger()
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志器"""
        logger = logging.getLogger(self.name)
        logger.setLevel(self.level)
        
        # 避免重复添加处理器
        if logger.handlers:
            return logger
        
        # 创建格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # 文件处理器
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"{self.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(self.level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        return logger
    
    def debug(self, message: str, **kwargs):
        """调试日志"""
        self.logger.debug(message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """信息日志"""
        self.logger.info(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """警告日志"""
        self.logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """错误日志"""
        self.logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """严重错误日志"""
        self.logger.critical(message, **kwargs)
    
    def log_optimization_step(self, step_name: str, graph_stats: Dict[str, Any], 
                            execution_time: float, **kwargs):
        """记录优化步骤"""
        message = f"Optimization Step: {step_name}"
        details = {
            'execution_time': execution_time,
            'graph_stats': graph_stats,
            **kwargs
        }
        self.info(message, extra={'details': details})
    
    def log_performance_metrics(self, metrics: Dict[str, Any], **kwargs):
        """记录性能指标"""
        message = "Performance Metrics"
        self.info(message, extra={'metrics': metrics, **kwargs})
    
    def log_error(self, error: Exception, context: Optional[Dict[str, Any]] = None):
        """记录错误信息"""
        error_info = {
            'error_type': type(error).__name__,
            'error_message': str(error),
            'context': context or {}
        }
        self.error(f"Error occurred: {error_info}")

class OptimizationLogger:
    """优化过程专用日志工具"""
    
    def __init__(self, base_logger: Optional[NGOLogger] = None):
        self.base_logger = base_logger or NGOLogger("ngo_optimization")
        self.optimization_history = []
    
    def start_optimization(self, model_name: str, input_shape: tuple):
        """开始优化记录"""
        self.optimization_history.append({
            'model_name': model_name,
            'input_shape': input_shape,
            'start_time': datetime.now(),
            'steps': []
        })
        
        self.base_logger.info(f"Starting optimization for model: {model_name}")
        self.base_logger.info(f"Input shape: {input_shape}")
    
    def log_step(self, step_name: str, execution_time: float, 
                 graph_stats: Dict[str, Any], success: bool = True):
        """记录优化步骤"""
        if not self.optimization_history:
            raise ValueError("No optimization session started")
        
        step_info = {
            'step_name': step_name,
            'execution_time': execution_time,
            'graph_stats': graph_stats,
            'success': success,
            'timestamp': datetime.now()
        }
        
        self.optimization_history[-1]['steps'].append(step_info)
        
        status = "SUCCESS" if success else "FAILED"
        self.base_logger.log_optimization_step(step_name, graph_stats, execution_time, status=status)
    
    def end_optimization(self, success: bool = True):
        """结束优化记录"""
        if not self.optimization_history:
            return
        
        session = self.optimization_history[-1]
        session['end_time'] = datetime.now()
        session['duration'] = (session['end_time'] - session['start_time']).total_seconds()
        session['success'] = success
        
        total_steps = len(session['steps'])
        successful_steps = len([s for s in session['steps'] if s['success']])
        
        self.base_logger.info(f"Optimization completed: {'SUCCESS' if success else 'FAILED'}")
        self.base_logger.info(f"Total duration: {session['duration']:.2f}s")
        self.base_logger.info(f"Steps: {successful_steps}/{total_steps} successful")
    
    def get_optimization_summary(self) -> Dict[str, Any]:
        """获取优化摘要"""
        if not self.optimization_history:
            return {}
        
        latest_session = self.optimization_history[-1]
        
        return {
            'model_name': latest_session['model_name'],
            'input_shape': latest_session['input_shape'],
            'duration': latest_session['duration'],
            'success': latest_session['success'],
            'total_steps': len(latest_session['steps']),
            'successful_steps': len([s for s in latest_session['steps'] if s['success']]),
            'steps': [
                {
                    'name': step['step_name'],
                    'execution_time': step['execution_time'],
                    'success': step['success']
                }
                for step in latest_session['steps']
            ]
        }
    
    def export_optimization_log(self, output_file: str) -> str:
        """导出优化日志"""
        import json
        
        log_data = {
            'optimization_sessions': self.optimization_history,
            'export_time': datetime.now().isoformat()
        }
        
        with open(output_file, 'w') as f:
            json.dump(log_data, f, indent=2, default=str)
        
        return output_file

# 全局日志实例
logger = NGOLogger("ngo")
optimization_logger = OptimizationLogger(logger)
```

**验证方式：**
- [ ] 日志输出功能测试
- [ ] 多级别日志验证
- [ ] 日志文件管理测试

**验证命令：**
```bash
python -m pytest tests/utils/test_logger.py -v
```

#### 8.2.5 步骤5：性能分析工具开发（2天）
**开发内容：**
- 实现代码性能分析功能
- 提供内存和CPU使用监控
- 支持性能瓶颈识别

**具体实现：**
```python
# ngo/utils/profiler.py
import cProfile
import pstats
import time
import threading
from typing import Dict, List, Any, Optional, Callable
from contextlib import contextmanager
import psutil
import torch

class NGOProfiler:
    """NGO性能分析工具"""
    
    def __init__(self):
        self.profiles = {}
        self.current_profile = None
    
    def start_profiling(self, name: str):
        """开始性能分析"""
        self.current_profile = {
            'name': name,
            'start_time': time.time(),
            'start_memory': psutil.Process().memory_info().rss / 1024 / 1024,  # MB
            'profiler': cProfile.Profile()
        }
        self.current_profile['profiler'].enable()
    
    def end_profiling(self) -> Dict[str, Any]:
        """结束性能分析"""
        if not self.current_profile:
            return {}
        
        # 停止分析器
        self.current_profile['profiler'].disable()
        
        # 计算统计信息
        stats = pstats.Stats(self.current_profile['profiler'])
        stats.sort_stats('cumulative')
        
        # 获取内存使用情况
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024
        memory_usage = end_memory - self.current_profile['start_memory']
        
        # 创建结果
        result = {
            'name': self.current_profile['name'],
            'duration': time.time() - self.current_profile['start_time'],
            'memory_usage_mb': memory_usage,
            'total_calls': stats.total_calls,
            'primitive_calls': stats.prim_calls,
            'total_time': stats.total_tt,
            'top_functions': self._get_top_functions(stats, 10)
        }
        
        # 保存结果
        self.profiles[self.current_profile['name']] = result
        self.current_profile = None
        
        return result
    
    @contextmanager
    def profile(self, name: str):
        """上下文管理器形式的性能分析"""
        self.start_profiling(name)
        try:
            yield
        finally:
            result = self.end_profiling()
            logger.info(f"Profile '{name}' completed in {result['duration']:.4f}s")
    
    def _get_top_functions(self, stats: pstats.Stats, limit: int) -> List[Dict[str, Any]]:
        """获取最耗时的函数"""
        functions = []
        for func, (cc, nc, tt, ct, callers) in stats.stats.items():
            if len(functions) >= limit:
                break
            functions.append({
                'function': f"{func[2]}:{func[1]}({func[0]})",
                'calls': nc,
                'total_time': tt,
                'cumulative_time': ct
            })
        return functions
    
    def get_profile_summary(self, name: str) -> Dict[str, Any]:
        """获取性能分析摘要"""
        return self.profiles.get(name, {})
    
    def compare_profiles(self, names: List[str]) -> Dict[str, Any]:
        """比较多个性能分析结果"""
        profiles = {name: self.profiles.get(name) for name in names}
        
        comparison = {}
        for name, profile in profiles.items():
            if profile:
                comparison[name] = {
                    'duration': profile['duration'],
                    'memory_usage': profile['memory_usage_mb'],
                    'total_calls': profile['total_calls'],
                    'total_time': profile['total_time']
                }
        
        return comparison
    
    def export_profile_stats(self, name: str, output_file: str) -> str:
        """导出性能分析统计"""
        if name not in self.profiles:
            return ""
        
        profile = self.profiles[name]
        stats = pstats.Stats(profile['profiler'])
        
        # 保存统计信息到文件
        stats.dump_stats(output_file)
        
        return output_file

class MemoryProfiler:
    """内存分析工具"""
    
    def __init__(self):
        self.memory_snapshots = []
    
    def take_snapshot(self, name: str):
        """拍摄内存快照"""
        process = psutil.Process()
        memory_info = process.memory_info()
        
        snapshot = {
            'name': name,
            'timestamp': time.time(),
            'rss': memory_info.rss / 1024 / 1024,  # MB
            'vms': memory_info.vms / 1024 / 1024,  # MB
            'percent': process.memory_percent()
        }
        
        if torch.cuda.is_available():
            snapshot['cuda_memory'] = torch.cuda.memory_allocated() / 1024 / 1024  # MB
            snapshot['cuda_cached'] = torch.cuda.memory_reserved() / 1024 / 1024  # MB
        
        self.memory_snapshots.append(snapshot)
    
    def get_memory_usage(self) -> Dict[str, float]:
        """获取当前内存使用情况"""
        process = psutil.Process()
        memory_info = process.memory_info()
        
        usage = {
            'rss_mb': memory_info.rss / 1024 / 1024,
            'vms_mb': memory_info.vms / 1024 / 1024,
            'percent': process.memory_percent()
        }
        
        if torch.cuda.is_available():
            usage['cuda_memory_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
            usage['cuda_cached_mb'] = torch.cuda.memory_reserved() / 1024 / 1024
        
        return usage
    
    def get_memory_timeline(self) -> List[Dict[str, Any]]:
        """获取内存使用时间线"""
        return self.memory_snapshots.copy()
    
    def analyze_memory_growth(self) -> Dict[str, Any]:
        """分析内存增长"""
        if len(self.memory_snapshots) < 2:
            return {}
        
        first = self.memory_snapshots[0]
        last = self.memory_snapshots[-1]
        
        return {
            'initial_rss_mb': first['rss'],
            'final_rss_mb': last['rss'],
            'rss_growth_mb': last['rss'] - first['rss'],
            'growth_percent': (last['rss'] - first['rss']) / first['rss'] * 100 if first['rss'] > 0 else 0,
            'duration': last['timestamp'] - first['timestamp']
        }

class TimingProfiler:
    """时间分析工具"""
    
    def __init__(self):
        self.timings = {}
        self.current_timings = {}
    
    def start_timing(self, name: str):
        """开始计时"""
        self.current_timings[name] = time.time()
    
    def end_timing(self, name: str) -> float:
        """结束计时"""
        if name not in self.current_timings:
            return 0.0
        
        elapsed = time.time() - self.current_timings[name]
        del self.current_timings[name]
        
        if name not in self.timings:
            self.timings[name] = []
        self.timings[name].append(elapsed)
        
        return elapsed
    
    @contextmanager
    def time_it(self, name: str):
        """上下文管理器形式的计时"""
        self.start_timing(name)
        try:
            yield
        finally:
            elapsed = self.end_timing(name)
            logger.debug(f"Timing '{name}': {elapsed:.4f}s")
    
    def get_timing_stats(self, name: str) -> Dict[str, float]:
        """获取计时统计"""
        if name not in self.timings:
            return {}
        
        times = self.timings[name]
        return {
            'count': len(times),
            'total_time': sum(times),
            'average_time': sum(times) / len(times),
            'min_time': min(times),
            'max_time': max(times)
        }
    
    def get_all_timing_stats(self) -> Dict[str, Dict[str, float]]:
        """获取所有计时统计"""
        return {name: self.get_timing_stats(name) for name in self.timings.keys()}
    
    def reset_timings(self):
        """重置计时"""
        self.timings.clear()
        self.current_timings.clear()

# 全局分析器实例
profiler = NGOProfiler()
memory_profiler = MemoryProfiler()
timing_profiler = TimingProfiler()
```

**验证方式：**
- [ ] 性能分析功能测试
- [ ] 内存监控准确性验证
- [ ] 性能瓶颈识别测试

**验证命令：**
```bash
python -m pytest tests/utils/test_profiler.py -v
```

### 8.3 验收标准
- [ ] 所有工具类功能完整实现
- [ ] 工具类单元测试覆盖率≥90%
- [ ] 工具类集成测试通过
- [ ] 工具类性能基准测试通过
- [ ] 工具类文档完整

## 9. 集成测试和验证

### 9.1 阶段目标
进行系统集成测试，验证各组件协同工作的正确性。

### 9.2 测试步骤

#### 9.2.1 步骤1：组件集成测试（3天）
**测试内容：**
- 核心框架与Pass系统集成
- 核心框架与Pattern系统集成
- 核心框架与相似度系统集成
- 各系统间的协同工作

**测试实现：**
```python
# tests/integration/test_component_integration.py
import pytest
import torch
import torch.nn as nn
from torch.fx import GraphModule
from ngo.core.engine import OptimizationEngine
from ngo.passes.manager import PassManager
from ngo.patterns.manager import PatternManager
from ngo.similarity.substructure_manager import SubstructureManager

class TestComponentIntegration:
    
    def test_pass_pattern_integration(self):
        """测试Pass和Pattern系统集成"""
        # 创建测试模型
        model = self._create_test_model()
        
        # 创建管理器
        pass_manager = PassManager()
        pattern_manager = PatternManager()
        
        # 注册测试组件
        pass_manager.register_pass(DeadCodeEliminationPass)
        pattern_manager.register_pattern(ConvBNFusionPattern)
        pattern_manager.register_strategy(ConvBNStrategy)
        pattern_manager.register_strategy(ConvBNReluStrategy)
        
        # 创建组件实例
        dce_pass = pass_manager.create_pass_instance("DeadCodeEliminationPass")
        convbn_pattern = pattern_manager.create_pattern_instance("ConvBNFusionPattern")
        
        # 向Pattern添加策略
        pattern_manager.add_strategy_to_pattern("ConvBNFusionPattern", "ConvBNStrategy")
        pattern_manager.add_strategy_to_pattern("ConvBNFusionPattern", "ConvBNReluStrategy")
        
        # 创建优化引擎
        engine = OptimizationEngine()
        engine.add_component(dce_pass)
        engine.add_component(convbn_pattern)
        
        # 执行优化
        optimized_model = engine.execute(model)
        
        # 验证结果
        assert optimized_model is not None
        assert isinstance(optimized_model, torch.nn.Module)
        
        # 验证多策略功能
        pattern_info = pattern_manager.get_pattern_info("ConvBNFusionPattern")
        assert pattern_info is not None
        assert pattern_info['strategies']['strategy_count'] == 2
    
    def test_similarity_pattern_integration(self):
        """测试相似度系统和Pattern系统集成"""
        # 创建测试模型
        model = self._create_test_model()
        
        # 创建管理器
        similarity_manager = SubstructureManager()
        pattern_manager = PatternManager()
        
        # 注册子结构
        graph_module = torch.fx.symbolic_trace(model)
        similarity_manager.register_substructure(
            "test_substructure", graph_module
        )
        
        # 关联Pattern
        similarity_manager.associate_with_pattern(
            "test_substructure", "ConvBNPattern"
        )
        
        # 获取优化建议
        suggestions = similarity_manager.get_optimization_suggestions(graph_module)
        
        # 验证结果
        assert len(suggestions) >= 0
    
    def _create_test_model(self):
        """创建测试模型"""
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 64, 3)
                self.bn = nn.BatchNorm2d(64)
                self.relu = nn.ReLU()
            
            def forward(self, x):
                x = self.conv(x)
                x = self.bn(x)
                x = self.relu(x)
                return x
        
        return TestModel()
```

**验证命令：**
```bash
python -m pytest tests/integration/test_component_integration.py -v
```

#### 9.2.2 步骤2：端到端测试（3天）
**测试内容：**
- 完整的优化流程测试
- 实际模型优化效果测试
- 性能基准测试

**测试实现：**
```python
# tests/integration/test_end_to_end.py
import pytest
import torch
import torch.nn as nn
import time
from ngo.core.torch_integration import NGOBackend

class TestEndToEnd:
    
    def test_model_optimization_pipeline(self):
        """测试完整的模型优化流程"""
        # 创建测试模型
        model = self._create_complex_model()
        
        # 创建输入数据
        example_inputs = torch.randn(1, 3, 224, 224)
        
        # 原始模型性能
        start_time = time.time()
        original_output = model(example_inputs)
        original_time = time.time() - start_time
        
        # 使用NGO优化
        optimized_model = torch.compile(model, backend="ngo")
        
        # 优化后模型性能
        start_time = time.time()
        optimized_output = optimized_model(example_inputs)
        optimized_time = time.time() - start_time
        
        # 验证优化效果
        assert optimized_time < original_time * 1.1  # 允许10%的性能波动
        assert torch.allclose(original_output, optimized_output, atol=1e-5)
    
    def _create_complex_model(self):
        """创建复杂测试模型"""
        class ComplexModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
                self.bn1 = nn.BatchNorm2d(64)
                self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
                self.bn2 = nn.BatchNorm2d(128)
                self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
                self.bn3 = nn.BatchNorm2d(256)
                self.relu = nn.ReLU()
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(256, 1000)
            
            def forward(self, x):
                x = self.relu(self.bn1(self.conv1(x)))
                x = self.relu(self.bn2(self.conv2(x)))
                x = self.relu(self.bn3(self.conv3(x)))
                x = self.avgpool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x
        
        return ComplexModel()
```

**验证命令：**
```bash
python -m pytest tests/integration/test_end_to_end.py -v
```

#### 9.2.3 步骤3：性能基准测试（2天）
**测试内容：**
- 性能基准测试框架
- 多模型性能对比
- 优化效果量化分析

**测试实现：**
```python
# tests/integration/test_performance_benchmark.py
import pytest
import torch
import torch.nn as nn
import time
import statistics
from ngo.core.torch_integration import NGOBackend

class TestPerformanceBenchmark:
    
    def test_optimization_performance_improvement(self):
        """测试优化性能提升"""
        models = [
            self._create_resnet_like_model(),
            self._create_densenet_like_model(),
            self._create_mobilenet_like_model()
        ]
        
        results = []
        
        for model in models:
            # 测试原始模型
            original_time = self._benchmark_model(model, iterations=100)
            
            # 测试优化模型
            example_inputs = torch.randn(1, 3, 224, 224)
            optimized_model = torch.compile(model, backend="ngo")
            optimized_time = self._benchmark_model(optimized_model, iterations=100)
            
            # 计算性能提升
            speedup = original_time / optimized_time
            results.append({
                'model': model.__class__.__name__,
                'original_time': original_time,
                'optimized_time': optimized_time,
                'speedup': speedup
            })
        
        # 验证性能提升
        avg_speedup = statistics.mean([r['speedup'] for r in results])
        assert avg_speedup > 1.0, f"平均加速比应该大于1.0，实际为{avg_speedup}"
    
    def _benchmark_model(self, model, iterations=100):
        """模型性能基准测试"""
        model.eval()
        example_inputs = torch.randn(1, 3, 224, 224)
        
        # 预热
        for _ in range(10):
            with torch.no_grad():
                _ = model(example_inputs)
        
        # 正式测试
        times = []
        for _ in range(iterations):
            start_time = time.time()
            with torch.no_grad():
                _ = model(example_inputs)
            times.append(time.time() - start_time)
        
        return statistics.mean(times)
    
    def _create_resnet_like_model(self):
        """创建ResNet风格模型"""
        class ResNetLike(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
                self.bn1 = nn.BatchNorm2d(64)
                self.relu = nn.ReLU()
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
                
                self.layer1 = self._make_layer(64, 64, 2)
                self.layer2 = self._make_layer(64, 128, 2, stride=2)
                self.layer3 = self._make_layer(128, 256, 2, stride=2)
                
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(256, 1000)
            
            def _make_layer(self, in_channels, out_channels, blocks, stride=1):
                layers = []
                layers.append(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU())
                
                for _ in range(1, blocks):
                    layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
                    layers.append(nn.BatchNorm2d(out_channels))
                    layers.append(nn.ReLU())
                
                return nn.Sequential(*layers)
            
            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                
                x = self.avgpool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x
        
        return ResNetLike()
    
    def _create_densenet_like_model(self):
        """创建DenseNet风格模型"""
        class DenseNetLike(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
                self.bn1 = nn.BatchNorm2d(64)
                self.relu = nn.ReLU()
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
                
                self.dense1 = self._make_dense_block(64, 32, 4)
                self.trans1 = self._make_transition(64 + 32*4, 128)
                self.dense2 = self._make_dense_block(128, 32, 4)
                self.trans2 = self._make_transition(128 + 32*4, 256)
                
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(256, 1000)
            
            def _make_dense_block(self, in_channels, growth_rate, num_layers):
                layers = []
                for i in range(num_layers):
                    layers.append(nn.Conv2d(in_channels + i * growth_rate, growth_rate, 3, padding=1))
                    layers.append(nn.BatchNorm2d(growth_rate))
                    layers.append(nn.ReLU())
                return nn.Sequential(*layers)
            
            def _make_transition(self, in_channels, out_channels):
                return nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.AvgPool2d(2, stride=2)
                )
            
            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                
                x = self.dense1(x)
                x = self.trans1(x)
                x = self.dense2(x)
                x = self.trans2(x)
                
                x = self.avgpool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x
        
        return DenseNetLike()
    
    def _create_mobilenet_like_model(self):
        """创建MobileNet风格模型"""
        class MobileNetLike(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 32, 3, stride=2, padding=1)
                self.bn1 = nn.BatchNorm2d(32)
                self.relu = nn.ReLU()
                
                self.dwconv1 = nn.Conv2d(32, 32, 3, padding=1, groups=32)
                self.bn2 = nn.BatchNorm2d(32)
                self.pwconv1 = nn.Conv2d(32, 64, 1)
                self.bn3 = nn.BatchNorm2d(64)
                
                self.dwconv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, groups=64)
                self.bn4 = nn.BatchNorm2d(64)
                self.pwconv2 = nn.Conv2d(64, 128, 1)
                self.bn5 = nn.BatchNorm2d(128)
                
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(128, 1000)
            
            def forward(self, x):
                x = self.relu(self.bn1(self.conv1(x)))
                
                x = self.relu(self.bn2(self.dwconv1(x)))
                x = self.relu(self.bn3(self.pwconv1(x)))
                
                x = self.relu(self.bn4(self.dwconv2(x)))
                x = self.relu(self.bn5(self.pwconv2(x)))
                
                x = self.avgpool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x
        
        return MobileNetLike()
```

**验证命令：**
```bash
python -m pytest tests/integration/test_performance_benchmark.py -v
```

### 9.3 验收标准
- [ ] 所有集成测试通过
- [ ] 端到端测试通过
- [ ] 性能基准测试通过
- [ ] 测试覆盖率≥85%
- [ ] 性能提升≥10%

## 10. 部署和使用指南

### 10.1 安装和部署

#### 10.1.1 安装步骤
```bash
# 克隆代码库
git clone <repository-url>
cd ngo

# 安装依赖
pip install -r requirements.txt

# 安装NGO
pip install -e .
```

#### 10.1.2 配置文件
```toml
# config/optimizer.toml
[components]
enabled_passes = ["DeadCodeElimination", "ConstantFolding"]
enabled_patterns = ["ConvBNFusion", "MatmulAddFusion"]

[optimization]
max_execution_time = 300
enable_verification = true
fallback_to_original = true
```

### 10.2 使用示例

#### 10.2.1 基本使用
```python
import torch
import torch.nn as nn
from ngo.core.torch_integration import NGOBackend

# 创建模型
model = nn.Sequential(
    nn.Conv2d(3, 64, 3),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Conv2d(64, 128, 3),
    nn.BatchNorm2d(128),
    nn.ReLU()
)

# 使用torch.compile与NGO后端
example_inputs = torch.randn(1, 3, 224, 224)
optimized_model = torch.compile(model, backend="ngo")

# 使用优化后的模型
output = optimized_model(example_inputs)
```

#### 10.2.2 装饰器注册机制
```python
from ngo.passes.base import BasePass
from ngo.patterns.base import BasePattern, BaseStrategy
from ngo.core.registry import register_pass, register_pattern, register_strategy
from torch.fx import GraphModule, Graph

# 使用装饰器注册Pass
@register_pass(priority=50)
class CustomPass(BasePass):
    def __init__(self):
        super().__init__("CustomPass", priority=50)
    
    def apply(self, graph_module: GraphModule) -> GraphModule:
        # 实现自定义优化逻辑
        return graph_module

# 使用装饰器注册Strategy
@register_strategy(priority=100)
class CustomStrategy(BaseStrategy):
    def __init__(self):
        super().__init__("CustomStrategy")
    
    def get_priority(self) -> int:
        return 100
    
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        # 实现策略匹配逻辑
        matches = []
        # 具体匹配实现
        return matches
    
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        # 实现策略替换逻辑
        for match in matches:
            # 具体替换实现
            pass
        return graph

# 使用装饰器注册Pattern
@register_pattern(priority=100)
class CustomPattern(BasePattern):
    def __init__(self):
        super().__init__("CustomPattern", priority=100)
        
        # 添加策略
        self.add_strategy(CustomStrategy())
    
    def validate_replacement(self, original_graph: Graph, 
                           optimized_graph: Graph) -> bool:
        # 实现自定义验证逻辑
        return True

# 导入NGOBackend时自动注册所有装饰器标记的组件
from ngo.core.torch_integration import NGOBackend  # 这里会自动注册所有pass和pattern
```

#### 10.2.4 装饰器注册机制实现
```python
# ngo/core/registry.py
"""
装饰器注册机制实现
支持自动注册Pass、Pattern和Strategy
"""

from typing import Dict, List, Type, Any
from functools import wraps

class PassRegistry:
    """Pass注册表"""
    _passes: Dict[str, Type] = {}
    
    @classmethod
    def register(cls, name: str, pass_class: Type, priority: int = 50):
        """注册Pass类"""
        cls._passes[name] = {
            'class': pass_class,
            'priority': priority
        }
    
    @classmethod
    def get_all_passes(cls) -> List[Type]:
        """获取所有注册的Pass类"""
        return [info['class'] for info in cls._passes.values()]
    
    @classmethod
    def get_pass_by_name(cls, name: str) -> Type:
        """根据名称获取Pass类"""
        return cls._passes.get(name, {}).get('class')

class PatternRegistry:
    """Pattern注册表"""
    _patterns: Dict[str, Type] = {}
    
    @classmethod
    def register(cls, name: str, pattern_class: Type, priority: int = 50):
        """注册Pattern类"""
        cls._patterns[name] = {
            'class': pattern_class,
            'priority': priority
        }
    
    @classmethod
    def get_all_patterns(cls) -> List[Type]:
        """获取所有注册的Pattern类"""
        return [info['class'] for info in cls._patterns.values()]

class StrategyRegistry:
    """Strategy注册表"""
    _strategies: Dict[str, Type] = {}
    
    @classmethod
    def register(cls, name: str, strategy_class: Type, priority: int = 50):
        """注册Strategy类"""
        cls._strategies[name] = {
            'class': strategy_class,
            'priority': priority
        }
    
    @classmethod
    def get_all_strategies(cls) -> List[Type]:
        """获取所有注册的Strategy类"""
        return [info['class'] for info in cls._strategies.values()]

# 装饰器函数
def register_pass(priority: int = 50):
    """Pass注册装饰器"""
    def decorator(pass_class):
        name = pass_class.__name__
        PassRegistry.register(name, pass_class, priority)
        return pass_class
    return decorator

def register_pattern(priority: int = 50):
    """Pattern注册装饰器"""
    def decorator(pattern_class):
        name = pattern_class.__name__
        PatternRegistry.register(name, pattern_class, priority)
        return pattern_class
    return decorator

def register_strategy(priority: int = 50):
    """Strategy注册装饰器"""
    def decorator(strategy_class):
        name = strategy_class.__name__
        StrategyRegistry.register(name, strategy_class, priority)
        return strategy_class
    return decorator
```

#### 10.2.3 使用torch.compile的高级配置
```python
import torch
import torch.nn as nn
from ngo.core.torch_integration import NGOBackend

# 创建复杂模型
class ComplexModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.fc = nn.Linear(128, 10)
    
    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# 使用torch.compile配置NGO后端
model = ComplexModel()
example_inputs = torch.randn(1, 3, 224, 224)

# 配置编译选项
compiled_model = torch.compile(
    model, 
    backend="ngo",
    mode="max-autotune",  # 最大优化模式
    options={
        "ngo.enable_verification": True,
        "ngo.fallback_to_original": True,
        "ngo.max_execution_time": 300
    }
)

# 使用优化后的模型
output = compiled_model(example_inputs)
```

### 10.3 监控和调试

#### 10.3.1 执行监控
```python
from ngo.core.engine import OptimizationEngine

# 创建优化引擎
engine = OptimizationEngine()

# 添加监控回调
def execution_callback(component_name, execution_time, success):
    print(f"Component {component_name} executed in {execution_time:.4f}s")
    print(f"Success: {success}")

# 执行优化
result = engine.execute(model)
```

#### 10.3.2 性能分析
```python
import cProfile
import pstats

# 性能分析
profiler = cProfile.Profile()
profiler.enable()

# 执行优化
result = engine.execute(model)

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)
```

## 11. 示例代码实现

本节提供了完整的示例代码，展示了如何使用NGO框架进行各种图优化任务。这些示例涵盖了基础使用、高级优化、模型适配和可视化等方面，为开发者提供了实用的参考实现。所有示例都使用了第7节中实现的工具类，展示了工具类的实际应用场景。

### 11.1 基础使用示例

#### 基本图优化示例
```python
# examples/basic_optimization.py
"""
基础图优化示例
演示如何使用NGO进行基本的图优化操作
"""

import torch
import torch.nn as nn
from ngo.core.torch_integration import NGOBackend  # 导入时自动注册所有pass和pattern
from ngo.utils.logger import get_logger

logger = get_logger(__name__)

class SimpleModel(nn.Module):
    """简单的测试模型"""
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(20, 5)
    
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

def main():
    # 创建模型
    model = SimpleModel()
    
    # 使用torch.compile与NGO后端
    logger.info("开始编译模型...")
    compiled_model = torch.compile(model, backend="ngo")
    
    # 测试推理
    input_data = torch.randn(1, 10)
    logger.info("执行推理...")
    with torch.no_grad():
        output = compiled_model(input_data)
    
    logger.info(f"输出形状: {output.shape}")
    logger.info("优化完成!")

if __name__ == "__main__":
    main()
```

#### 自定义Pass示例
```python
# examples/custom_pass.py
"""
自定义Pass示例
演示如何创建和注册自定义优化Pass
"""

import torch
import torch.nn as nn
from torch.fx import Graph, Node
from ngo.passes.base import BasePass
from ngo.core.registry import register_pass
from ngo.core.torch_integration import NGOBackend  # 导入时自动注册所有pass和pattern
from ngo.utils.logger import get_logger

logger = get_logger(__name__)

# 使用装饰器注册自定义Pass
@register_pass(priority=50)
class ReLUConvFusionPass(BasePass):
    """ReLU-Conv融合Pass"""
    
    def __init__(self):
        super().__init__("relu_conv_fusion", priority=50)
    
    def apply(self, graph_module) -> bool:
        """执行Pass"""
        graph = graph_module.graph
        modified = False
        
        # 遍历所有节点
        for node in list(graph.nodes):
            if (node.op == 'call_function' and 
                node.target == torch.relu and
                len(node.users) == 1):
                
                # 获取下一个节点
                next_node = list(node.users)[0]
                
                if (next_node.op == 'call_function' and 
                    next_node.target.__name__ == 'conv2d'):
                    
                    # 创建融合节点
                    with graph.inserting_after(next_node):
                        fused_node = graph.call_function(
                            self.fused_relu_conv,
                            (node.args[0],) + next_node.args[1:],
                            next_node.kwargs
                        )
                        
                        # 替换原始节点
                        next_node.replace_all_uses_with(fused_node)
                        graph.erase_node(node)
                        graph.erase_node(next_node)
                        modified = True
        
        return modified
    
    def fused_relu_conv(self, x, *args, **kwargs):
        """ReLU-Conv融合函数"""
        return torch.conv2d(torch.relu(x), *args, **kwargs)

def main():
    # 创建测试模型
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3),
        nn.ReLU()
    )
    
    # 使用torch.compile与NGO后端（自动包含注册的Pass）
    logger.info("开始编译模型...")
    compiled_model = torch.compile(model, backend="ngo")
    
    # 测试推理
    input_data = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = compiled_model(input_data)
    
    logger.info(f"输出形状: {output.shape}")
    logger.info("自定义Pass编译完成!")

if __name__ == "__main__":
    main()
```

### 11.2 高级优化示例

#### Pattern匹配和替换示例
```python
# examples/pattern_matching.py
"""
Pattern匹配示例
演示如何使用Pattern匹配系统进行子图替换
"""

import torch
import torch.nn as nn
from torch.fx import GraphModule, Graph, Node
from ngo.patterns.base import BasePattern, BaseStrategy
from ngo.core.registry import register_pattern, register_strategy
from ngo.core.torch_integration import NGOBackend  # 导入时自动注册所有pass和pattern
from ngo.utils.logger import get_logger

logger = get_logger(__name__)

# 使用装饰器注册注意力策略
@register_strategy(priority=100)
class AttentionStrategy(BaseStrategy):
    """注意力机制策略"""
    
    def __init__(self):
        super().__init__("attention_strategy")
    
    def get_priority(self) -> int:
        return 100
    
    def match(self, graph: Graph) -> List[Dict[str, Node]]:
        """匹配注意力模式"""
        matches = []
        
        # 查找QKV计算模式
        for node in graph.nodes:
            if (node.op == 'call_function' and 
                node.target.__name__ == 'linear'):
                
                # 检查是否有后续的注意力计算
                for user in node.users:
                    if self._is_attention_computation(user):
                        matches.append({
                            'qkv_node': node,
                            'attention_node': user,
                            'pattern': 'attention'
                        })
        
        return matches
    
    def replace(self, graph: Graph, matches: List[Dict[str, Node]]) -> Graph:
        """替换注意力计算为优化版本"""
        for match in matches:
            qkv_node = match['qkv_node']
            attention_node = match['attention_node']
            
            # 创建优化后的注意力节点
            with graph.inserting_after(attention_node):
                optimized_node = graph.call_function(
                    self.optimized_attention,
                    (qkv_node.args[0],),
                    attention_node.kwargs
                )
                
                # 替换原始节点
                attention_node.replace_all_uses_with(optimized_node)
                graph.erase_node(attention_node)
        
        return graph
    
    def _is_attention_computation(self, node) -> bool:
        """判断是否为注意力计算"""
        # 简化的注意力计算检测
        return (node.op == 'call_function' and 
                'attention' in node.target.__name__.lower())
    
    def optimized_attention(self, x, **kwargs):
        """优化后的注意力函数"""
        # 这里实现优化后的注意力计算
        # 可以使用AscendC或其他优化实现
        return torch.nn.functional.scaled_dot_product_attention(
            x, x, x, **kwargs
        )

# 使用装饰器注册注意力Pattern
@register_pattern(priority=100)
class AttentionPattern(BasePattern):
    """注意力机制Pattern"""
    
    def __init__(self):
        super().__init__("attention_pattern", priority=100)
        
        # 添加策略
        self.add_strategy(AttentionStrategy())
    
    def validate_replacement(self, original_graph: Graph, 
                           optimized_graph: Graph) -> bool:
        """验证替换结果"""
        # 实现自定义验证逻辑
        return True

def main():
    # 创建测试模型
    class AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(512, 512)
            self.k_proj = nn.Linear(512, 512)
            self.v_proj = nn.Linear(512, 512)
        
        def forward(self, x):
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            
            # 注意力计算
            attn = torch.matmul(q, k.transpose(-2, -1))
            attn = torch.softmax(attn, dim=-1)
            output = torch.matmul(attn, v)
            
            return output
    
    model = AttentionModel()
    
    # 使用torch.compile与NGO后端（自动包含注册的Pattern）
    logger.info("开始编译模型...")
    compiled_model = torch.compile(model, backend="ngo")
    
    # 测试推理
    input_data = torch.randn(1, 128, 512)
    with torch.no_grad():
        output = compiled_model(input_data)
    
    logger.info(f"输出形状: {output.shape}")
    logger.info("Pattern匹配优化完成!")

if __name__ == "__main__":
    main()
```

#### 性能分析示例
```python
# examples/performance_analysis.py
"""
性能分析示例
演示如何使用NGO的性能分析工具
"""

import torch
import torch.nn as nn
import time
import psutil
from ngo.core.optimizer import NGOOptimizer
from ngo.utils.metrics import PerformanceMetrics
from ngo.utils.profiler import Profiler
from ngo.utils.logger import get_logger

logger = get_logger(__name__)

class BenchmarkModel(nn.Module):
    """基准测试模型"""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10000, 512)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=512, 
                nhead=8, 
                dim_feedforward=2048
            ),
            num_layers=6
        )
        self.classifier = nn.Linear(512, 10)
    
    def forward(self, x):
        x = self.embed(x)
        x = x.transpose(0, 1)
        x = self.transformer(x)
        x = x.transpose(0, 1)
        x = x.mean(dim=1)
        x = self.classifier(x)
        return x

def run_benchmark(model, input_data, num_runs=100):
    """运行基准测试"""
    metrics = PerformanceMetrics()
    profiler = Profiler()
    
    # 预热
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_data)
    
    # 内存分析
    memory_before = psutil.Process().memory_info().rss / 1024 / 1024
    
    # 性能测试
    with profiler.profile("benchmark"):
        metrics.start_session("benchmark")
        
        for i in range(num_runs):
            start_time = time.time()
            
            with torch.no_grad():
                output = model(input_data)
            
            end_time = time.time()
            
            metrics.record_metric(
                "inference_time",
                end_time - start_time,
                {"iteration": i}
            )
        
        metrics.end_session()
    
    memory_after = psutil.Process().memory_info().rss / 1024 / 1024
    
    # 输出结果
    logger.info("=== 性能分析结果 ===")
    logger.info(f"总运行时间: {profiler.get_duration('benchmark'):.4f}s")
    logger.info(f"内存使用: {memory_after - memory_before:.2f}MB")
    logger.info(f"平均推理时间: {metrics.get_average('inference_time'):.4f}s")
    logger.info(f"最大推理时间: {metrics.get_max('inference_time'):.4f}s")
    logger.info(f"最小推理时间: {metrics.get_min('inference_time'):.4f}s")
    
    return metrics

def compare_optimization():
    """比较优化前后的性能"""
    model = BenchmarkModel()
    input_data = torch.randint(0, 10000, (32, 128))
    
    logger.info("=== 原始模型性能 ===")
    original_metrics = run_benchmark(model, input_data)
    
    # 优化模型
    logger.info("=== 优化模型性能 ===")
    optimized_model = torch.compile(model, backend="ngo")
    optimized_metrics = run_benchmark(optimized_model, input_data)
    
    # 比较结果
    logger.info("=== 性能对比 ===")
    original_time = original_metrics.get_average('inference_time')
    optimized_time = optimized_metrics.get_average('inference_time')
    
    speedup = original_time / optimized_time
    logger.info(f"加速比: {speedup:.2f}x")
    logger.info(f"性能提升: {((speedup - 1) * 100):.2f}%")

if __name__ == "__main__":
    compare_optimization()
```

### 11.3 模型适配示例

#### 推荐模型适配示例
```python
# examples/recommendation_model.py
"""
推荐模型适配示例
演示如何为推荐模型使用NGO优化
"""

import torch
import torch.nn as nn
from torchrec import EmbeddingBagCollection
from ngo.core.optimizer import NGOOptimizer
from ngo.utils.logger import get_logger

logger = get_logger(__name__)

class DLRM(nn.Module):
    """Deep Learning Recommendation Model"""
    def __init__(self, num_features, embedding_dim, hidden_dims):
        super().__init__()
        
        # Embedding层
        self.embeddings = nn.ModuleList([
            nn.EmbeddingBag(10000, embedding_dim, mode='sum')
            for _ in range(num_features)
        ])
        
        # Dense网络
        layers = []
        input_dim = num_features * embedding_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        
        self.dense = nn.Sequential(*layers)
    
    def forward(self, categorical_features, numerical_features=None):
        # 处理类别特征
        embedded_features = []
        for i, embedding in enumerate(self.embeddings):
            embedded = embedding(categorical_features[:, i])
            embedded_features.append(embedded)
        
        # 拼接特征
        if numerical_features is not None:
            all_features = torch.cat(
                embedded_features + [numerical_features], dim=1
            )
        else:
            all_features = torch.cat(embedded_features, dim=1)
        
        # Dense网络
        output = self.dense(all_features)
        return output.sigmoid()

class DLRMOptimizer(NGOOptimizer):
    """DLRM专用优化器"""
    
    def __init__(self):
        super().__init__()
        self.setup_dlrm_specific_optimizations()
    
    def setup_dlrm_specific_optimizations(self):
        """设置DLRM特定优化"""
        # 注册DLRM特定的Pass
        from ngo.passes.embedding_optimization import EmbeddingOptimizationPass
        from ngo.passes.feature_interaction import FeatureInteractionPass
        
        self.pass_manager.register_pass(EmbeddingOptimizationPass())
        self.pass_manager.register_pass(FeatureInteractionPass())
        
        # 注册DLRM Pattern
        from ngo.patterns.dlrm_patterns import DLRMEmbeddingPattern
        from ngo.patterns.dlrm_patterns import DLRMInteractionPattern
        
        self.pattern_matcher.register_pattern(DLRMEmbeddingPattern())
        self.pattern_matcher.register_pattern(DLRMInteractionPattern())

def prepare_dlrm_data():
    """准备DLRM训练数据"""
    batch_size = 1024
    num_features = 26
    
    # 模拟类别特征
    categorical_features = torch.randint(0, 10000, (batch_size, num_features))
    
    # 模拟数值特征
    numerical_features = torch.randn(batch_size, 13)
    
    # 模拟标签
    labels = torch.randint(0, 2, (batch_size, 1)).float()
    
    return categorical_features, numerical_features, labels

def train_dlrm_model():
    """训练DLRM模型"""
    # 创建模型
    model = DLRM(
        num_features=26,
        embedding_dim=128,
        hidden_dims=[512, 256, 128]
    )
    
    # 创建优化器
    optimizer = DLRMOptimizer()
    
    # 编译模型
    logger.info("编译DLRM模型...")
    compiled_model = torch.compile(model, backend="ngo")
    
    # 准备数据
    categorical_features, numerical_features, labels = prepare_dlrm_data()
    
    # 训练循环
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(compiled_model.parameters(), lr=0.001)
    
    logger.info("开始训练...")
    compiled_model.train()
    
    for epoch in range(10):
        # 前向传播
        outputs = compiled_model(categorical_features, numerical_features)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 2 == 0:
            logger.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    logger.info("训练完成!")

if __name__ == "__main__":
    train_dlrm_model()
```

### 11.4 可视化示例

#### 图可视化示例
```python
# examples/graph_visualization.py
"""
图可视化示例
演示如何使用NGO的可视化工具
"""

import torch
import torch.nn as nn
from ngo.core.optimizer import NGOOptimizer
from ngo.utils.visualization import GraphVisualizer
from ngo.utils.logger import get_logger

logger = get_logger(__name__)

class VisualizationModel(nn.Module):
    """可视化测试模型"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 10)
    
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def visualize_computation_graph():
    """可视化计算图"""
    # 创建模型
    model = VisualizationModel()
    
    # 创建优化器
    optimizer = NGOOptimizer()
    
    # 获取计算图
    graph_model = torch.fx.symbolic_trace(model)
    
    # 创建可视化器
    visualizer = GraphVisualizer()
    
    # 生成静态图
    logger.info("生成静态图...")
    static_graph_path = visualizer.render_graph(
        graph_model.graph, 
        output_name="computation_graph",
        format="png"
    )
    logger.info(f"静态图已保存到: {static_graph_path}")
    
    # 生成交互式图
    logger.info("生成交互式图...")
    interactive_graph_path = visualizer.create_interactive_graph(
        graph_model.graph,
        output_file="interactive_graph.html"
    )
    logger.info(f"交互式图已保存到: {interactive_graph_path}")
    
    # 生成优化前后对比图
    logger.info("生成优化前后对比图...")
    optimized_model = torch.compile(model, backend="ngo")
    
    # 保存可视化结果
    comparison_path = visualizer.create_comparison_graph(
        graph_model.graph,
        optimized_model.graph,
        output_name="optimization_comparison"
    )
    logger.info(f"对比图已保存到: {comparison_path}")

def visualize_performance_metrics():
    """可视化性能指标"""
    from ngo.utils.metrics import PerformanceMetrics
    import matplotlib.pyplot as plt
    
    # 创建性能指标收集器
    metrics = PerformanceMetrics()
    
    # 模拟性能数据
    for i in range(100):
        metrics.record_metric("latency", 0.1 + 0.05 * torch.rand(1).item())
        metrics.record_metric("memory", 100 + 50 * torch.rand(1).item())
    
    # 生成性能报告
    report_path = metrics.generate_report("performance_report")
    logger.info(f"性能报告已保存到: {report_path}")
    
    # 生成图表
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    # 延迟分布
    latencies = metrics.get_metric_values("latency")
    axes[0].hist(latencies, bins=20, alpha=0.7, color='blue')
    axes[0].set_title('Latency Distribution')
    axes[0].set_xlabel('Latency (ms)')
    axes[0].set_ylabel('Frequency')
    
    # 内存使用
    memory_usage = metrics.get_metric_values("memory")
    axes[1].plot(memory_usage, color='green')
    axes[1].set_title('Memory Usage Over Time')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Memory (MB)')
    
    plt.tight_layout()
    plt.savefig('performance_metrics.png')
    logger.info("性能指标图已保存到: performance_metrics.png")

if __name__ == "__main__":
    visualize_computation_graph()
    visualize_performance_metrics()
```

## 12. 总结

本开发计划提供了NGO项目的详细开发指南，涵盖了从需求分析到部署使用的完整流程。每个开发步骤都包含具体的实现指导、验证方式和验收标准，确保开发过程的规范性和可验证性。

通过遵循本开发计划，开发团队可以：
1. 按照清晰的步骤进行开发
2. 每个阶段都有明确的验证机制
3. 确保代码质量和功能正确性
4. 实现预期的性能优化目标
5. 建立可持续的开发和维护流程

开发过程中需要重点关注：
- 组件间的解耦和可扩展性
- 与TorchInductor的兼容性
- 优化结果的正确性保证
- 大规模图处理的性能优化
- 完善的测试和文档覆盖

通过严格的开发流程和质量控制，NGO项目将能够成功实现其设计目标，为昇腾生态提供强大的图优化能力。