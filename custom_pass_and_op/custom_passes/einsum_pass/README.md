einsum_pass README
一、Pass 概述
1. 功能描述
在GE正常流程中，EinSum算子是通过pass进行拆分为小算子进行处理。但该pass位于原图优化阶段，在kAfterInferShape之后，会导致其余该阶段自定义pass无法对Einsum算子拆分后的结构进行优化，故在kAfterInferShape阶段实现一个einsum_pass，针对常见网络中的一些EinSum结构进行提前拆分，使其余pass能对拆分后的结构生效。
2. 核心价值
提前拆分Einsum算子，使得自定义pass可以对拆分后的Einsum算子生效。
3. 算子约束：
1) 只支持2个input oprands + 1个output oprands的场景。
2) 不支持oprands中出现相同subcript的Diag算子场景, 如ii, j -> ij。
3) 不支持矩阵运算中多根k轴, 如ijk, jkl -> il。
4) 不支持矩阵运算中k轴带广播，如ij, jk -> ik(i=1)。
5) 不支持矩阵运算中mn轴，带多跟非1的轴，如ijk，kl -> ijl (i != 1 && j != 1)
6) 不支持矩阵运算中隐式的m，n轴，如j, jl -> l。
7) 不支持Reduce操作，如mik，kn -> mn(i != 1)。

二、核心原理
1. 整体流程
图遍历与模式匹配：
遍历计算图中的所有 Matmul 算子：
1) 基于约束中的shape进行校验后，通过转置const矩阵重新连接Matmul算子，同时修改Matmul算子的transpose_x2属性为True

2. 示意图（简化版）
![alt text](image.png)
三、使用方法
1. 代码编译
1). mkdir build
2). cd build
3). cmake ..
4). make
编译完成后生成动态库文件：libcast_int64_reduce_pass.so

2. 使能PASS
参考https://www.hiascend.com/官网中 “使用自定义Pass修改Graph” 部分内容将编译后的so放到CANN目录下的opp/vendors/xxx/custom_fusion_passes/后在GE启动时就会自动load相关so并完成pass注册。

3. 测试demo
可以在是否开启pass场景，分别执行python3 ./demo.py, 回显输出其1000次迭代的端到端耗时及与cpu的精度对比，具体的代码片段耗时需要手动采集profiling，以profiling数据为准。