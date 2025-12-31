# 在 Server 上编译和测试

## Step 0: 设置环境变量

```bash
# 同步模式（便于调试）
export ASCEND_LAUNCH_BLOCKING=1

# 日志级别 (0=Debug, 1=Info, 2=Warning, 3=Error)
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# 指定 NPU 设备（可选，默认使用 device:0）
# 方式1: 设置可见设备（推荐）
export ASCEND_RT_VISIBLE_DEVICES=3   # 只看到物理卡3，程序中 device:0 对应物理卡3

# 方式2: 在 Python 代码中设置
# import torch
# torch.npu.set_device(3)
```

## Step 1: 重新编译 AscendC 算子（默认启用 Debug）

```bash
cd /data2/RecSDK/cust_op/ascendc_op/ai_core_op/hstu_dense_forward/v220
bash run.sh
```

- 预期输出：
```
# [BUILD KERNEL] HSTU_DEBUG enabled - 将打印详细调试信息 (默认)
```

## Step 2: 重新编译 Torch Plugin（默认启用 Debug）

```bash
cd /data2/RecSDK/cust_op/framework/torch_plugin/torch_library/common
bash build_ops.sh
```

- 预期输出：
```
# [BUILD] HSTU_DEBUG enabled - 将打印详细调试信息 (默认)
```

## Step 3: 运行测试

```bash
cd /data2/RecSDK/cust_op/test/hstu_dense/torch
python3 -m pytest -s -x test_hstu_paged_forward.py --hstu-accuracy
```

## 常用调试技巧

### 指定 NPU 设备运行测试
```bash
ASCEND_RT_VISIBLE_DEVICES=3 python3 -m pytest -s -x test_hstu_paged_forward.py
```

### 查看详细日志
```bash
export ASCEND_GLOBAL_LOG_LEVEL=0  # Debug 级别
```
