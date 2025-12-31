# 在 Server 上编译和测试
  ## Step 0:
  ```
  export ASCEND_LAUNCH_BLOCKING=1
  export ASCEND_GLOBAL_LOG_LEVEL=3
  export ASCEND_SLOG_PRINT_TO_STDOUT=1
  ```

  ## Step 1: 重新编译 AscendC 算子（默认启用 Debug）

  ```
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
