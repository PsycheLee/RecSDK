# NGO (NPU Graph Optimizer)

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://ngo.readthedocs.io)

NGO (NPU Graph Optimizer) 是一个专为昇腾硬件平台设计的图优化器框架，与 PyTorch TorchInductor 编译器深度集成，为搜广推业务模型提供高性能的图优化能力。

## 🚀 主要特性

### 🔧 核心功能
- **图优化Pass系统**：提供灵活的图优化Pass管理和执行框架
- **多策略Pattern匹配**：支持多种匹配策略的模式识别和替换系统
- **图相似度匹配**：基于torch.fx的大规模图与小规模子结构匹配
- **工具类系统**：完整的图操作、可视化、性能监控和分析工具

### 🎯 技术亮点
- **TorchInductor集成**：无缝集成PyTorch 2.6.0+编译优化生态
- **昇腾硬件支持**：针对Atlas 800T/I A2、Atlas 200T A2 Box16优化
- **多策略架构**：灵活的策略模式设计，支持算法组合和扩展
- **大规模图处理**：高效的大规模图匹配和优化算法

## 📦 安装

### 环境要求
- Python 3.11+
- PyTorch 2.6.0+
- 昇腾硬件支持

### 从源码安装

```bash
# 克隆项目
git clone https://github.com/example/ngo.git
cd ngo

# 创建虚拟环境
python -m venv ngo_env
source ngo_env/bin/activate  # Linux/Mac
# 或 ngo_env\Scripts\activate  # Windows

# 安装依赖
pip install -e .

# 可选：安装开发依赖
pip install -e ".[dev,test,docs]"
```

### 快速开始

```python
import torch
import ngo

# 创建简单的模型
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 64, 3)
        self.bn = torch.nn.BatchNorm2d(64)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# 使用NGO优化器编译模型
model = SimpleModel()
example_inputs = torch.randn(1, 3, 32, 32)

# 启用NGO优化
optimized_model = torch.compile(model, backend="ngo")

# 运行优化后的模型
output = optimized_model(example_inputs)
```

## 🏗️ 项目架构

```
ngo/
├── src/                    # 源代码目录
│   ├── core/              # 核心框架
│   │   ├── base.py        # 基础抽象类
│   │   ├── config/        # 配置管理
│   │   ├── registry.py    # 组件注册
│   │   ├── engine.py      # 执行引擎
│   │   └── torch_integration.py  # TorchInductor集成
│   ├── passes/            # Pass系统
│   │   ├── base.py        # Pass基类
│   │   ├── manager.py     # Pass管理器
│   │   └── common.py      # 常用Pass
│   ├── patterns/          # Pattern系统
│   │   ├── base.py        # Pattern基类（支持多策略）
│   │   ├── manager.py     # Pattern管理器
│   │   └── common.py      # 常用Pattern
│   ├── similarity/        # 相似度系统
│   │   ├── extractor.py   # 特征提取器
│   │   ├── calculator.py  # 相似度计算引擎
│   │   ├── large_graph_matcher.py  # 大规模图匹配
│   │   └── substructure_manager.py  # 子结构管理器
│   └── utils/             # 工具类
│       ├── graph_utils.py  # 图操作工具
│       ├── visualization.py  # 可视化工具
│       ├── metrics.py     # 性能指标工具
│       ├── logging.py     # 日志工具
│       └── profiling.py   # 性能分析工具
├── tests/                 # 测试目录
├── examples/              # 示例代码
├── docs/                  # 文档
└── scripts/               # 构建脚本
```

## 🔬 核心组件

### 1. 核心框架 (Core Framework)
提供整个优化器的基础架构，包括组件管理、配置系统和执行引擎。

```python
from ngo.core import OptimizerComponent, OptimizationEngine

# 自定义优化组件
class MyOptimizerComponent(OptimizerComponent):
    def execute(self, context):
        # 实现优化逻辑
        return optimized_result

# 创建优化引擎
engine = OptimizationEngine()
engine.add_component(MyOptimizerComponent())
```

### 2. Pass系统 (Pass System)
提供图优化Pass的管理和执行框架，支持死代码消除、常量折叠等常用优化。

```python
from ngo.passes import DeadCodeEliminationPass, ConstantFoldingPass
from ngo.passes.manager import PassManager

# 创建Pass管理器
pass_manager = PassManager()
pass_manager.register_pass(DeadCodeEliminationPass)
pass_manager.register_pass(ConstantFoldingPass)

# 执行Pass优化
optimized_graph = pass_manager.execute_passes(graph_module)
```

### 3. Pattern系统 (Pattern System)
支持多策略的模式匹配和替换，提供灵活的图结构优化能力。

```python
from ngo.patterns import ConvBNFusionPattern, ConvBNStrategy
from ngo.patterns.manager import PatternManager

# 创建Pattern管理器
pattern_manager = PatternManager()
pattern_manager.register_pattern(ConvBNFusionPattern)

# 添加自定义策略
conv_bn_pattern = pattern_manager.create_pattern_instance("ConvBNFusionPattern")
conv_bn_pattern.add_strategy(MyCustomStrategy())

# 执行Pattern匹配
optimized_graph = pattern_manager.execute_patterns(graph_module)
```

### 4. 相似度系统 (Similarity System)
提供图相似度计算和大规模图匹配能力，支持子结构优化建议。

```python
from ngo.similarity import SubstructureManager, SimilarityCalculator

# 创建子结构管理器
substructure_manager = SubstructureManager()
substructure_manager.register_substructure("conv_bn", conv_bn_subgraph)

# 查找相似子结构
similar_subgraphs = substructure_manager.find_similar_substructures(
    target_graph, threshold=0.8
)

# 获取优化建议
suggestions = substructure_manager.get_optimization_suggestions(target_graph)
```

## 📊 性能特性

### 优化效果
- **算子融合**：自动识别并融合Conv+BN、Conv+BN+ReLU等模式
- **死代码消除**：智能识别和移除不可达的计算节点
- **常量折叠**：编译时计算常量表达式，减少运行时开销
- **内存优化**：优化内存访问模式，减少内存占用

### 性能指标
- **图优化速度**：支持大规模图的高效处理
- **内存使用**：优化的内存管理机制
- **优化效果**：典型场景性能提升20-50%

## 🧪 测试

### 运行测试

```bash
# 运行所有测试
pytest

# 运行单元测试
pytest tests/unit/

# 运行集成测试
pytest tests/integration/

# 运行性能测试
pytest tests/performance/

# 生成覆盖率报告
pytest --cov=ngo --cov-report=html
```

### 测试覆盖率
- 单元测试覆盖率 > 90%
- 集成测试覆盖率 > 85%
- 端到端测试覆盖率 > 80%

## 📚 文档

### 文档结构
- [用户指南](https://ngo.readthedocs.io/en/latest/user-guide/)
- [API参考](https://ngo.readthedocs.io/en/latest/api/)
- [开发者文档](https://ngo.readthedocs.io/en/latest/developer/)
- [示例代码](https://ngo.readthedocs.io/en/latest/examples/)

### 构建文档

```bash
# 安装文档依赖
pip install -e ".[docs]"

# 构建文档
cd docs
make html

# 查看文档
open _build/html/index.html
```

## 🤝 贡献

欢迎贡献代码！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

### 开发规范
- 遵循 PEP 8 代码规范
- 使用类型注解
- 编写完整的测试用例
- 更新相关文档

## 📄 许可证

本项目采用 Apache 2.0 许可证 - 详见 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- [PyTorch](https://pytorch.org/) - 深度学习框架
- [昇腾硬件](https://www.huawei.com/cn/products/computing/ascend/) - 硬件平台支持
- [TorchInductor](https://pytorch.org/docs/stable/torch.compiler.html) - 编译器框架

## 📞 联系我们

- 问题报告：[GitHub Issues](https://github.com/example/ngo/issues)
- 功能请求：[GitHub Discussions](https://github.com/example/ngo/discussions)
- 邮箱：ngo-dev@example.com

---

**注意**：这是一个为昇腾硬件平台优化的项目，需要相应的硬件支持和软件环境。