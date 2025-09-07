# NGO (NPU Graph Optimizer) 软件设计文档

## 1. 系统概述

### 1.1 设计目标
NGO是一个基于PyTorch编译器的自定义后端，专门针对昇腾NPU硬件优化搜广推模型。系统采用模块化设计，提供图优化、相似度匹配、性能分析等核心功能，作为TorchInductor的补充，实现搜广推模型的高效编译和优化。

### 1.2 设计原则
- **模块化设计**：清晰的模块边界和接口定义
- **可扩展性**：支持新Pass的插件式添加
- **高性能**：针对昇腾NPU硬件特性优化
- **易用性**：提供友好的用户接口和调试工具
- **兼容性**：与现有TorchInductor生态无缝集成

## 2. 系统架构设计

### 2.1 4+1架构视图

#### 2.1.1 逻辑视图 (Logical View)

```mermaid
graph TB
    subgraph "用户接口层"
        CLI[命令行接口]
        API[Python API]
        Dashboard[性能监控面板]
    end
    
    subgraph "编译优化层"
        Compiler[编译引擎]
        PassManager[Pass管理器]
        GraphAnalyzer[图分析器]
    end
    
    subgraph "Pass执行层"
        SimilarityEngine[相似度匹配引擎]
        FusionPass[融合优化Pass]
        MemoryPass[内存优化Pass]
        EmbeddingPass[Embedding优化Pass]
    end
    
    subgraph "硬件适配层"
        NPUAdapter[昇腾NPU适配器]
        TorchInductor[TorchInductor集成]
        CodeGen[代码生成器]
    end
    
    CLI --> Compiler
    API --> Compiler
    Dashboard --> GraphAnalyzer
    
    Compiler --> PassManager
    Compiler --> GraphAnalyzer
    
    PassManager --> SimilarityEngine
    PassManager --> FusionPass
    PassManager --> MemoryPass
    PassManager --> EmbeddingPass
    
    SimilarityEngine --> NPUAdapter
    FusionPass --> NPUAdapter
    MemoryPass --> NPUAdapter
    EmbeddingPass --> NPUAdapter
    
    NPUAdapter --> TorchInductor
    NPUAdapter --> CodeGen
```

#### 2.1.2 进程视图 (Process View)

```mermaid
sequenceDiagram
    participant User as 用户
    participant NGO as NGO编译器
    participant PassMgr as Pass管理器
    participant SimEngine as 相似度引擎
    participant NPU as 昇腾NPU
    participant TI as TorchInductor
    
    User->>NGO: 提交模型编译请求
    NGO->>NGO: 解析计算图
    NGO->>SimEngine: 分析图结构相似度
    SimEngine-->>NGO: 返回匹配结果和优化建议
    NGO->>PassMgr: 执行优化Pass
    PassMgr->>PassMgr: 执行融合优化
    PassMgr->>PassMgr: 执行内存优化
    PassMgr-->>NGO: 返回优化后的图
    NGO->>NPU: 生成昇腾NPU代码
    NPU-->>NGO: 返回编译结果
    NGO->>TI: 输出优化后的图给TorchInductor
    TI-->>NGO: 返回最终编译结果
    NGO-->>User: 返回编译报告
```

#### 2.1.3 物理视图 (Physical View)

```mermaid
graph TB
    subgraph "开发环境"
        DevMachine[开发机器]
        BuildSystem[构建系统]
        TestFramework[测试框架]
    end
    
    subgraph "昇腾NPU环境"
        NPU1[昇腾NPU卡1]
        NPU2[昇腾NPU卡2]
        NPU3[昇腾NPU卡N]
    end
    
    subgraph "存储系统"
        ModelRepo[模型仓库]
        PassLib[Pass库]
        ConfigDB[配置数据库]
    end
    
    subgraph "监控系统"
        Monitor[性能监控]
        LogSystem[日志系统]
        Dashboard[监控面板]
    end
    
    DevMachine --> BuildSystem
    BuildSystem --> NPU1
    BuildSystem --> NPU2
    BuildSystem --> NPU3
    
    NPU1 --> ModelRepo
    NPU2 --> ModelRepo
    NPU3 --> ModelRepo
    
    NPU1 --> PassLib
    NPU2 --> PassLib
    NPU3 --> PassLib
    
    NPU1 --> Monitor
    NPU2 --> Monitor
    NPU3 --> Monitor
    
    Monitor --> LogSystem
    Monitor --> Dashboard
```

#### 2.1.4 开发视图 (Development View)

```mermaid
graph TB
    subgraph "核心模块"
        Core[core/]
        Passes[passes/]
        Analysis[analysis/]
        Adapter[adapter/]
    end
    
    subgraph "工具模块"
        CLI[cli/]
        Utils[utils/]
        Config[config/]
    end
    
    subgraph "测试模块"
        Tests[tests/]
        Benchmarks[benchmarks/]
        Examples[examples/]
    end
    
    subgraph "文档模块"
        Docs[docs/]
        API[api/]
        Tutorials[tutorials/]
    end
    
    Core --> Passes
    Core --> Analysis
    Core --> Adapter
    
    CLI --> Core
    Utils --> Core
    Config --> Core
    
    Tests --> Core
    Benchmarks --> Core
    Examples --> Core
    
    Docs --> Core
    API --> Core
    Tutorials --> Core
```

#### 2.1.5 场景视图 (Scenarios View)

```mermaid
graph TB
    subgraph "典型使用场景"
        Scenario1[DLRM模型优化]
        Scenario2[DIN模型优化]
        Scenario3[自定义模型优化]
    end
    
    subgraph "优化流程"
        Input[输入模型]
        Analysis[图结构分析]
        Matching[相似度匹配]
        Optimization[Pass优化]
        Output[输出优化模型]
    end
    
    subgraph "性能监控"
        Profiling[性能分析]
        Reporting[报告生成]
        Visualization[可视化展示]
    end
    
    Scenario1 --> Input
    Scenario2 --> Input
    Scenario3 --> Input
    
    Input --> Analysis
    Analysis --> Matching
    Matching --> Optimization
    Optimization --> Output
    
    Optimization --> Profiling
    Profiling --> Reporting
    Reporting --> Visualization
```

## 3. 核心模块设计

### 3.1 编译引擎模块

```mermaid
classDiagram
    class CompilerEngine {
        +compile(model: PyTorchModel) CompileResult
        +registerPass(pass: OptimizationPass) void
        +setConfig(config: CompilerConfig) void
        -parseGraph(model: PyTorchModel) ComputationGraph
        -executePasses(graph: ComputationGraph) ComputationGraph
        -generateCode(graph: ComputationGraph) NPUCode
    }
    
    class ComputationGraph {
        +nodes: List~GraphNode~
        +edges: List~GraphEdge~
        +getSubgraph(pattern: GraphPattern) SubGraph
        +replaceSubgraph(old: SubGraph, new: SubGraph) void
        +validate() bool
    }
    
    class GraphNode {
        +opType: string
        +inputs: List~Tensor~
        +outputs: List~Tensor~
        +attributes: Map~string, any~
    }
    
    CompilerEngine --> ComputationGraph
    ComputationGraph --> GraphNode
```

### 3.2 相似度匹配引擎

```mermaid
classDiagram
    class SimilarityEngine {
        +computeSimilarity(graph1: ComputationGraph, graph2: ComputationGraph) float
        +findMatchingPatterns(graph: ComputationGraph) List~MatchResult~
        +generateOptimizationSuggestions(graph: ComputationGraph) List~Suggestion~
        -extractFeatures(graph: ComputationGraph) GraphFeatures
        -matchPatterns(features: GraphFeatures) List~PatternMatch~
    }
    
    class GraphFeatures {
        +nodeFeatures: Map~string, FeatureVector~
        +edgeFeatures: Map~string, FeatureVector~
        +subgraphFeatures: Map~string, FeatureVector~
        +globalFeatures: FeatureVector
    }
    
    class PatternLibrary {
        +patterns: List~GraphPattern~
        +addPattern(pattern: GraphPattern) void
        +findSimilarPatterns(features: GraphFeatures) List~GraphPattern~
        +updatePattern(pattern: GraphPattern, performance: PerformanceData) void
    }
    
    class MatchResult {
        +pattern: GraphPattern
        +similarity: float
        +matchedSubgraph: SubGraph
        +optimizationPotential: float
    }
    
    SimilarityEngine --> GraphFeatures
    SimilarityEngine --> PatternLibrary
    SimilarityEngine --> MatchResult
```

### 3.3 Pass管理器

```mermaid
classDiagram
    class PassManager {
        +registerPass(pass: OptimizationPass) void
        +executePasses(graph: ComputationGraph) ComputationGraph
        +setPassOrder(passes: List~string~) void
        +enablePass(passName: string) void
        +disablePass(passName: string) void
        -validatePassDependencies() bool
        -executePass(pass: OptimizationPass, graph: ComputationGraph) ComputationGraph
    }
    
    class OptimizationPass {
        <<interface>>
        +getName() string
        +getDependencies() List~string~
        +execute(graph: ComputationGraph) ComputationGraph
        +validate(graph: ComputationGraph) bool
        +getPerformanceImpact() PerformanceImpact
    }
    
    class FusionPass {
        +execute(graph: ComputationGraph) ComputationGraph
        +findFusableNodes(graph: ComputationGraph) List~NodeGroup~
        +createFusedNode(nodeGroup: NodeGroup) GraphNode
        +validateFusion(nodeGroup: NodeGroup) bool
    }
    
    class MemoryPass {
        +execute(graph: ComputationGraph) ComputationGraph
        +optimizeMemoryLayout(graph: ComputationGraph) void
        +reduceMemoryFootprint(graph: ComputationGraph) void
        +optimizeMemoryAccess(graph: ComputationGraph) void
    }
    
    PassManager --> OptimizationPass
    OptimizationPass <|-- FusionPass
    OptimizationPass <|-- MemoryPass
```

### 3.4 昇腾NPU适配器

```mermaid
classDiagram
    class NPUAdapter {
        +generateNPUCode(graph: ComputationGraph) NPUCode
        +optimizeForNPU(graph: ComputationGraph) ComputationGraph
        +validateNPUCompatibility(graph: ComputationGraph) bool
        +getNPUResources() NPUResourceInfo
        -convertToNPUOps(graph: ComputationGraph) NPUComputationGraph
        -optimizeMemoryLayout(graph: NPUComputationGraph) void
    }
    
    class NPUComputationGraph {
        +npuNodes: List~NPUNode~
        +memoryLayout: MemoryLayout
        +executionPlan: ExecutionPlan
        +getMemoryRequirements() MemoryRequirements
    }
    
    class NPUNode {
        +npuOpType: string
        +inputTensors: List~NPUTensor~
        +outputTensors: List~NPUTensor~
        +npuAttributes: NPUAttributes
        +getNPUResourceUsage() ResourceUsage
    }
    
    class CodeGenerator {
        +generateKernelCode(node: NPUNode) string
        +generateMemoryCode(layout: MemoryLayout) string
        +generateExecutionCode(plan: ExecutionPlan) string
        +optimizeCode(code: string) string
    }
    
    NPUAdapter --> NPUComputationGraph
    NPUComputationGraph --> NPUNode
    NPUAdapter --> CodeGenerator
```

## 4. 数据流设计

### 4.1 编译流程数据流

```mermaid
flowchart TD
    A[PyTorch模型] --> B[图解析器]
    B --> C[计算图]
    C --> D[图结构分析]
    D --> E[相似度匹配]
    E --> F[优化建议]
    F --> G[Pass执行]
    G --> H[优化后图]
    H --> I[昇腾NPU适配]
    I --> J[NPU代码生成]
    J --> K[TorchInductor集成]
    K --> L[最终编译结果]
    
    D --> M[性能分析]
    G --> M
    M --> N[性能报告]
    
    E --> O[模式库更新]
    O --> P[学习优化]
```

### 4.2 相似度匹配数据流

```mermaid
flowchart TD
    A[输入计算图] --> B[特征提取]
    B --> C[图特征向量]
    C --> D[模式匹配]
    D --> E[相似度计算]
    E --> F[匹配结果]
    F --> G[优化建议生成]
    G --> H[建议报告]
    
    I[模式库] --> D
    D --> J[模式更新]
    J --> I
    
    K[历史性能数据] --> E
    E --> L[性能预测]
    L --> G
```

## 5. 接口设计

### 5.1 Python API接口

```python
class NGOCompiler:
    """NGO编译器主接口"""
    
    def __init__(self, config: CompilerConfig = None):
        """初始化编译器"""
        pass
    
    def compile(self, model: torch.nn.Module, 
                input_shapes: Dict[str, Tuple] = None) -> CompileResult:
        """编译PyTorch模型"""
        pass
    
    def register_pass(self, pass_class: Type[OptimizationPass]) -> None:
        """注册优化Pass"""
        pass
    
    def analyze_similarity(self, model: torch.nn.Module) -> SimilarityReport:
        """分析模型图结构相似度"""
        pass
    
    def get_optimization_suggestions(self, model: torch.nn.Module) -> List[Suggestion]:
        """获取优化建议"""
        pass

class CompileResult:
    """编译结果"""
    
    def __init__(self):
        self.optimized_model: torch.nn.Module
        self.performance_report: PerformanceReport
        self.optimization_log: List[OptimizationLog]
        self.compilation_time: float

class SimilarityReport:
    """相似度分析报告"""
    
    def __init__(self):
        self.matched_patterns: List[PatternMatch]
        self.similarity_scores: Dict[str, float]
        self.optimization_potential: float
        self.suggestions: List[Suggestion]
```

### 5.2 配置接口

```python
@dataclass
class CompilerConfig:
    """编译器配置"""
    
    # Pass配置
    enabled_passes: List[str] = field(default_factory=list)
    pass_configs: Dict[str, Dict] = field(default_factory=dict)
    
    # 性能配置
    optimization_level: int = 2  # 0-3
    memory_optimization: bool = True
    precision_mode: str = "auto"  # auto, fp16, fp32, bf16
    
    # 相似度匹配配置
    similarity_threshold: float = 0.8
    pattern_library_path: str = "default"
    enable_learning: bool = True
    
    # 昇腾NPU配置
    npu_device_id: int = 0
    npu_memory_limit: int = None
    npu_optimization_flags: List[str] = field(default_factory=list)
```

## 6. 性能设计

### 6.1 性能优化策略

```mermaid
graph TB
    subgraph "编译时优化"
        A[图结构优化]
        B[Pass并行执行]
        C[增量编译]
        D[缓存机制]
    end
    
    subgraph "运行时优化"
        E[内存池管理]
        F[算子融合]
        G[流水线执行]
        H[异步执行]
    end
    
    subgraph "硬件优化"
        I[昇腾NPU特性利用]
        J[内存访问优化]
        K[计算并行化]
        L[数据传输优化]
    end
    
    A --> E
    B --> F
    C --> G
    D --> H
    
    E --> I
    F --> J
    G --> K
    H --> L
```

### 6.2 内存管理设计

```mermaid
classDiagram
    class MemoryManager {
        +allocate(size: int) MemoryBlock
        +deallocate(block: MemoryBlock) void
        +optimizeLayout(graph: ComputationGraph) void
        +getMemoryUsage() MemoryUsage
        -defragmentMemory() void
        -garbageCollect() void
    }
    
    class MemoryBlock {
        +address: int
        +size: int
        +isAllocated: bool
        +allocationTime: datetime
        +getFragmentationLevel() float
    }
    
    class MemoryLayout {
        +blocks: List~MemoryBlock~
        +totalSize: int
        +fragmentationRatio: float
        +optimize() void
        +validate() bool
    }
    
    MemoryManager --> MemoryBlock
    MemoryManager --> MemoryLayout
```

## 7. 错误处理和日志设计

### 7.1 错误处理策略

```mermaid
graph TB
    A[错误发生] --> B{错误类型}
    B -->|编译错误| C[编译错误处理]
    B -->|运行时错误| D[运行时错误处理]
    B -->|Pass错误| E[Pass错误处理]
    B -->|硬件错误| F[硬件错误处理]
    
    C --> G[回滚到原始图]
    D --> H[优雅降级]
    E --> I[跳过失败Pass]
    F --> J[切换到CPU模式]
    
    G --> K[错误报告]
    H --> K
    I --> K
    J --> K
    
    K --> L[用户通知]
    K --> M[日志记录]
    K --> N[性能影响评估]
```

### 7.2 日志系统设计

```python
class NGOLogger:
    """NGO日志系统"""
    
    def __init__(self, level: LogLevel = LogLevel.INFO):
        self.level = level
        self.handlers = []
    
    def log_compilation_start(self, model_name: str) -> None:
        """记录编译开始"""
        pass
    
    def log_pass_execution(self, pass_name: str, 
                          duration: float, 
                          success: bool) -> None:
        """记录Pass执行"""
        pass
    
    def log_optimization_result(self, 
                               before_performance: PerformanceMetrics,
                               after_performance: PerformanceMetrics) -> None:
        """记录优化结果"""
        pass
    
    def log_error(self, error: Exception, context: Dict) -> None:
        """记录错误"""
        pass
```

## 8. 测试策略

### 8.1 测试层次结构

```mermaid
graph TB
    subgraph "单元测试"
        A[Pass功能测试]
        B[相似度算法测试]
        C[图解析测试]
        D[NPU适配测试]
    end
    
    subgraph "集成测试"
        E[端到端编译测试]
        F[性能回归测试]
        G[精度验证测试]
        H[兼容性测试]
    end
    
    subgraph "系统测试"
        I[搜广推模型测试]
        J[压力测试]
        K[稳定性测试]
        L[性能基准测试]
    end
    
    A --> E
    B --> E
    C --> E
    D --> E
    
    E --> I
    F --> I
    G --> I
    H --> I
```

### 8.2 测试用例设计

```python
class TestCase:
    """测试用例基类"""
    
    def setup(self) -> None:
        """测试准备"""
        pass
    
    def teardown(self) -> None:
        """测试清理"""
        pass
    
    def run(self) -> TestResult:
        """执行测试"""
        pass

class DLRMOptimizationTest(TestCase):
    """DLRM模型优化测试"""
    
    def test_embedding_fusion(self) -> None:
        """测试embedding融合优化"""
        pass
    
    def test_performance_improvement(self) -> None:
        """测试性能提升"""
        pass
    
    def test_accuracy_preservation(self) -> None:
        """测试精度保持"""
        pass
```

## 9. 部署和运维

### 9.1 部署架构

```mermaid
graph TB
    subgraph "开发环境"
        Dev[开发机器]
        Build[构建系统]
        Test[测试环境]
    end
    
    subgraph "生产环境"
        Prod1[生产节点1]
        Prod2[生产节点2]
        ProdN[生产节点N]
    end
    
    subgraph "监控系统"
        Monitor[性能监控]
        Alert[告警系统]
        Dashboard[监控面板]
    end
    
    Dev --> Build
    Build --> Test
    Test --> Prod1
    Test --> Prod2
    Test --> ProdN
    
    Prod1 --> Monitor
    Prod2 --> Monitor
    ProdN --> Monitor
    
    Monitor --> Alert
    Monitor --> Dashboard
```

### 9.2 运维监控

```python
class MonitoringSystem:
    """监控系统"""
    
    def __init__(self):
        self.metrics_collector = MetricsCollector()
        self.alert_manager = AlertManager()
        self.dashboard = Dashboard()
    
    def collect_compilation_metrics(self) -> CompilationMetrics:
        """收集编译指标"""
        pass
    
    def collect_performance_metrics(self) -> PerformanceMetrics:
        """收集性能指标"""
        pass
    
    def check_system_health(self) -> HealthStatus:
        """检查系统健康状态"""
        pass
    
    def send_alert(self, alert: Alert) -> None:
        """发送告警"""
        pass
```

## 10. 总结

NGO系统采用模块化、可扩展的架构设计，通过4+1视图全面展示了系统的各个方面。核心设计包括：

1. **分层架构**：用户接口层、编译优化层、Pass执行层、硬件适配层
2. **核心模块**：编译引擎、相似度匹配引擎、Pass管理器、昇腾NPU适配器
3. **关键特性**：图相似度匹配、融合优化、性能监控、精度验证
4. **设计原则**：模块化、可扩展、高性能、易用性、兼容性

该设计能够满足搜广推模型的优化需求，提供高效的编译和优化能力，同时保持与现有TorchInductor生态的兼容性。
