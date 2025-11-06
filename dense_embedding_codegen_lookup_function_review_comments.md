# Dense Embedding Codegen Lookup Function 算子检视意见整理

## 1. 安全性问题

### 1.1 空指针校验
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 未对 `context->GetAttrs()` 做空指针校验
- **建议**: 添加 `const gert::RuntimeAttrs* attrs = context->GetAttrs(); OPS_CHECK_PTR_NULL(attrs, nullptr);`

- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 直接解引用 `*context->GetAttrs()->GetInt(1)` 存在空指针风险
- **建议**: 使用前校验是否为空指针

### 1.2 除零风险
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 计算 `dev_weights_length` 时可能存在除零错误
- **建议**: 校验 `embed_dim_length` 是否为0

- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 计算 `weightsTileLength` 时可能存在除零错误
- **建议**: 校验 `alignedEmbedDimLength` 是否为0

- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 计算 `batch_size` 时可能存在除零错误
- **建议**: 校验 `weights_offsets_length` 是否为0

- **文件**: `op_kernel/dense_embedding_codegen_lookup_function_grad.cpp`
- **问题**: 计算 `weightsOffsetsValue` 时存在除零风险
- **建议**: 在除法操作前检查 `embedDimLength` 是否为0

### 1.3 数据类型范围风险
- **文件**: `op_host/dense_embedding_codegen_lookup_function_tiling.h`
- **问题**: `devWeightsLength` 表示表的大小可能超过20亿，int32有溢出可能
- **建议**: 评估是否需要使用更大范围的数据类型

### 1.4 脚本安全
- **文件**: `run.sh`
- **问题**: `ai_core` 变量可以由外部参数传入，存在命令注入风险
- **建议**: 使用双引号包裹变量 `ai_core="$1"`

- **文件**: `run.sh`
- **问题**: 使用通配符执行部署脚本可能导致外部攻击
- **建议**: 固定执行文件名，避免使用通配符

## 2. 性能问题

### 2.1 内存访问优化
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 先从GM拷贝到UB再取值，效率低
- **建议**: 使用 `GlobalTensor` 的 `GetValue` 直接取值

### 2.2 同步操作优化
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: `PipeBarrier<PIPE_ALL>()` 同步范围太大，影响性能
- **建议**: 不从UB里面getValue，避免做同步

### 2.3 循环效率
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 遍历weight的长度来取值，效率太低
- **建议**: 提前计算出类似于 `offset_per_key` 的数据结构，索引每个indices对应的表

## 3. 可读性问题

### 3.1 魔鬼数字
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 多处出现魔鬼数字，如2048、81920等
- **建议**: 将这些数字提取为具名常量，并添加注释说明其含义

- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 代码中多次出现数字32
- **建议**: 提取为常量，命名自注释

### 3.2 未使用代码
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 存在被注释掉的无用代码
- **建议**: 直接删除，不要保留注释形式的代码

### 3.3 重复代码
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 多处重复代码
- **建议**: 提炼为函数，减少重复

### 3.4 变量命名规范
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 变量命名不统一
- **建议**: 统一使用驼峰或下划线命名方式

## 4. 资料/文档问题

### 4.1 参数描述
- **文件**: `README.md`
- **问题**: 参数描述不够清晰
- **建议**: 使用表格罗列参数名、参数类型、数据类型、参数说明等信息

### 4.2 逻辑描述错误
- **文件**: `README.md`
- **问题**: Python脚本中使用了不支持的 `offset++` 表达式
- **建议**: 改为 `offset += 1`

- **文件**: `README.md`
- **问题**: 使用未声明变量 `offsets`
- **建议**: 重新梳理函数逻辑，补充入参

### 4.3 资料与代码不符
- **文件**: `README.md`, `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 资料描述与实际代码实现不一致
- **建议**: 确保资料校验和限制范围在代码中体现

## 5. 代码规范问题

### 5.1 缩进规范
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 缩进不规范
- **建议**: 统一代码缩进风格

### 5.2 二元运算符空格
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 二元运算符前后缺少空格
- **建议**: 在二元运算符前后添加空格

### 5.3 条件语句格式
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: if条件括号位置不规范
- **建议**: 将括号放在行末

## 6. 架构设计问题

### 6.1 Tiling Key设计
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 不使用tilingKey进行类型的转发，不易于扩展
- **建议**: 使用AscendC的DataTypeXXX定义类型

### 6.2 数据类型处理
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 使用TILING_KEY区别数据类型的方式不推荐
- **建议**: kernel侧可以直接使用框架获取对应参数类型

## 7. 数组越界风险

### 7.1 固定大小数组
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function.cpp`
- **问题**: 使用固定大小的二维数组 `indices_arr[TABLE_MAX_NUM][MES_LENGTH]`，但循环变量可能超出范围
- **建议**: 在循环开始前添加边界检查，或使用动态分配的内存

## 8. 整数溢出风险

### 8.1 中间计算结果溢出
- **文件**: `op_host/dense_embedding_codegen_lookup_function_grad.cpp`
- **问题**: 计算 `tileLength` 时进行了多个乘法运算，未检查中间结果是否会导致整数溢出
- **建议**: 使用更大的数据类型（如int64_t）进行中间计算，或在计算前检查各参数的范围

## 9. 其他建议

### 9.1 常量提取
- **文件**: 多个文件
- **问题**: 多处硬编码常量
- **建议**: 提取为常量变量，提高代码可维护性

### 9.2 圈复杂度优化
- **文件**: `op_kernel/dense_embedding_codegen_lookup_function_grad.cpp`
- **问题**: 代码嵌套层次过深，圈复杂度高
- **建议**: 使用卫语句减少if-statement嵌套

### 9.3 平台支持
- **文件**: `op_host/dense_embedding_codegen_lookup_function.cpp`
- **建议**: 增加对 ascend910_93 平台的支持