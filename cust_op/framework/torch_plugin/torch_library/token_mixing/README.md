# 使用PyTorch框架调用tokenmixing算子

该样例基于 PyTorch 2.6.0 和 Python 3.11.0 运行。

## token_mixing算子

### PyTorch框架对外接口原型

```python
torch.ops.fbgemm.token_mixing(Tensor x, float epsilon) -> Tensor
torch.ops.mxrec.token_mixing(Tensor x, float epsilon) -> Tensor
```

### 参数说明

| 名称      | 输入/输出 | 参数类型 | 数据类型         | 数据格式       | 范围         | 说明                                     |
|---------|--------|------|--------------|------------|------------|----------------------------------------|
| x       | 输入     | Tensor | float16/float32/bfloat16 | [s_b, H] | `[未确定]` | 仅支持三维张量              |
| epsilon | 输入(属性)  | float | float   |           |          | 小整数，防止除零，默认值为1e-7    |
| y (返回值) | 输出     | Tensor | float16/float32/bfloat16 | `[index_num]` | NA         | 返回从 `x` 中按 `index` 索引选取的元素组成的张量           |

### 算子调用示例

```python

```
