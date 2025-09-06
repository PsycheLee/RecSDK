
# 1. 系统需求分析说明书

## 1.5 摘要

在TorchInductor编译优化生态下，针对搜广推业务模型场景，利用通用和昇腾专有的优化技术，完善昇腾生态上的图编译优化能力，提升搜广推业务模型的泛化性能。

In the TorchInductor compilation and optimization ecosystem, for the industrial search, advertising and recommendation scenario, we utilize general and Ascend-specific optimization technologies to improve the graph compilation and optimization capabilities of the Ascend ecosystem and enhance the generalization performance of the industrial search, advertising and recommendation model.

# 2. 简介

## 2.1 目的

搜广推业务场景的模型有如下特点：

- vector耗时/算子占比高：DLRM、DIN、ETA、MMOE等开源传统推荐模型，以及基于开源模型结构衍生的工业界私有模型算力负载cube和vector的比值为6:4（单卡训练/推理，非分布式场景）。一些工业界私有模型，算子数量规模上万。同时，vector算子类型分布广，算子数量多。
- 存在较严重的host bound：小算子比较多，算子下发开销大。
- 双bound：在昇腾硬件上，vector算子面临算力bound和访存bound的双重困境。

Pytorch社区在2.0版本后发布了TorchInductor编译器后端，大大缓解了上述问题。昇腾社区，也在逐步适配TorchInductor技术栈的相关能力。

然而，昇腾TorchInductor在功能和性能层面，对齐社区还有一定距离。同时，昇腾基于TensorFlow构筑的图优化能力（GE Pass）并没有针对TorchInductor生态进行适配。

为此，需要针对昇腾硬件设计开发一个编译后端，提供对应的接口和注册机制，以添加社区缺少的通用或特定领域优化能力。在弥补和社区性能优化能力差距的同时，也可以构筑昇腾生态独有的竞争力优势。

## 2.2 范围

针对TorchInductor开源社区方案，提供适配昇腾生态的编译后端，即npu_graph_optimizer(NGO)。此编译后端，兼容当前昇腾适配的TorchInductor方案。同时，参照Pytorch社区的Performance Dashboard构造搜广推模型特定领域的Performance Dashboard。

提供的npu_compiler，在和TorchInductor编译后端解耦的同时，能够补充额外的图优化能力，提升搜广推模型的泛化性能。

Performance Dashboard，提供昇腾生态下，看护搜广推模型在图优化、算子融合优化场景下的性能和功能的能力。对昇腾生态和英伟达生态对标场景的性能提升比较，为昇腾社区TorchInductor开发者识别问题和优化性能，提供指导和输入。

# 8. 非功能性需求分析

## 8.1 系统可靠性/可用性需求分析

### 8.1.1 精度分析能力需求

针对不同的Pass有精度分析能力和性能分析能力。

**精度验证机制：**
- 提供自动化的精度回归测试框架，确保图优化Pass不会引入数值误差
- 支持FP16、FP32、BF16等不同精度模式的精度验证
- 建立搜广推模型的标准精度基准测试集，包括DLRM、DIN、ETA、MMOE等典型模型
- 实现精度差异的量化分析工具，能够识别和定位精度损失的具体位置
- 提供精度容差配置机制，支持不同业务场景的精度要求

**精度监控能力：**
- 实时监控图优化过程中的精度变化
- 提供精度损失预警机制，当精度偏差超过阈值时自动告警
- 支持精度分析报告的自动生成和可视化展示

### 8.1.2 性能分析能力需求

**性能基准测试：**
- 建立搜广推模型的性能基准测试集，覆盖训练和推理场景
- 提供端到端的性能测试框架，包括数据加载、模型编译、执行等全流程
- 支持单卡和多卡分布式场景的性能测试
- 实现与英伟达生态的性能对标分析能力

**性能监控与分析：**
- 提供细粒度的性能分析工具，能够分析算子级别的性能瓶颈
- 支持vector算子和cube算子的性能占比分析
- 实现host bound和device bound的性能瓶颈识别
- 提供性能优化建议和自动调优能力

### 8.1.3 系统稳定性需求

**容错机制：**
- 实现图优化Pass的容错处理，当某个Pass失败时能够优雅降级
- 提供编译失败的自动回滚机制，确保系统能够恢复到稳定状态
- 支持部分Pass失败时的继续执行能力

**资源管理：**
- 实现内存使用的监控和限制，防止内存泄漏导致的系统不稳定
- 提供编译过程中的资源使用统计和优化建议
- 支持大规模模型编译时的资源调度和负载均衡

### 8.1.4 可用性保障

**服务可用性：**
- 系统可用性要求达到99.9%以上
- 提供编译服务的健康检查和自动恢复机制
- 实现编译任务的队列管理和负载均衡

**用户体验：**
- 提供友好的错误信息和调试建议
- 支持编译过程的实时进度显示
- 实现编译结果的详细报告和可视化展示

**兼容性保障：**
- 确保与现有昇腾TorchInductor方案的完全兼容
- 提供向后兼容的API接口设计
- 支持不同版本PyTorch的兼容性测试和验证