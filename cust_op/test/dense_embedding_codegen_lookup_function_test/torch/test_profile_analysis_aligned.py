                if actual_idx &lt; weights.size(0):
                    grad_weights[actual_idx, :max_d] += grad_output[j, :]

    return grad_weights


def lookup_npu(weights, weights_offsets, indices, offsets, max_d, device_manager):
    """
    NPU前向传播实现
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        device_manager: DeviceManager实例
    
    Returns:
        output tensor [total_indices, max_d]
    """
    torch.npu.set_device(device_manager.device)
    weights_npu = weights.to(device_manager.device)
    indices_npu = indices.to(device_manager.device)
    offsets_npu = offsets.to(device_manager.device)
    weights_offsets_npu = weights_offsets.to(device_manager.device)
    
    # 参数类型验证
    # 检查indices和offsets是否为torch.Tensor类型
    if not isinstance(indices_npu, torch.Tensor):
        raise TypeError(f"indices必须是torch.Tensor类型，但得到的是{type(indices_npu)}")
        
    if not isinstance(offsets_npu, torch.Tensor):
        raise TypeError(f"offsets必须是torch.Tensor类型，但得到的是{type(offsets_npu)}")
        
    # 检查indices和offsets的数据类型是否一致且为int32或int64
    if indices_npu.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices的数据类型必须是torch.int32或torch.int64，但得到的是{indices_npu.dtype}")
        
    if offsets_npu.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"offsets的数据类型必须是torch.int32或torch.int64，但得到的是{offsets_npu.dtype}")
        
    if indices_npu.dtype != offsets_npu.dtype:
        raise TypeError(f"indices和offsets的数据类型必须一致，但indices是{indices_npu.dtype}，offsets是{offsets_npu.dtype}")
    
    # 处理权重偏移量
    if weights_offsets_npu is not None:
        # 检查weights_offsets的数据类型是否为int64
        if weights_offsets_npu.dtype != torch.int64:
            raise TypeError(f"weights_offsets的数据类型必须是torch.int64，但得到的是{weights_offsets_npu.dtype}")
    else:
        # 单表情况，创建默认偏移量
        weights_offsets_npu = torch.tensor([0], dtype=torch.int64).to(device_manager.device)
    
    # 准备参数
    dev_weights = weights_npu.contiguous().view(-1)
    d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
    total_d = max_d
    max_d_param = max_d
    hash_size_cumsum = torch.tensor([0, weights.size(0)], dtype=indices.dtype, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    # 检查d_offsets的数据类型是否为int32
    if d_offsets.dtype != torch.int32:
        raise TypeError(f"d_offsets的数据类型必须是torch.int32，但得到的是{d_offsets.dtype}")
        
    # 检查hash_size_cumsum的数据类型是否为int32或int64
    if hash_size_cumsum.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"hash_size_cumsum的数据类型必须是torch.int32或torch.int64，但得到的是{hash_size_cumsum.dtype}")
    
    # 调用NPU算子
    output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
        dev_weights, weights_offsets_npu, d_offsets, total_d, max_d_param,
        hash_size_cumsum, total_hash_size_bits, indices_npu,
        offsets_npu, pooling_mode, None, None, output_dtype_optional,
        None, None, None, 0, 0, 0
    )
    
    return output, dev_weights


def lookup_cuda(weights, weights_offsets, indices, offsets, max_d, device_manager):
    """
    CUDA前向传播实现，使用张量对齐方案
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        device_manager: DeviceManager实例
    
    Returns:
        output tensor [total_indices, max_d]
    """
    torch.cuda.set_device(device_manager.device)
    
    # 确保所有输入张量在CPU上是连续的并满足对齐要求
    weights, indices, offsets, weights_offsets = ensure_all_tensors_aligned(
        weights, indices, offsets, weights_offsets)
    
    # 将张量移动到CUDA设备
    weights_cuda = weights.to(device_manager.device)
    indices_cuda = indices.to(device_manager.device)
    offsets_cuda = offsets.to(device_manager.device)
    weights_offsets_cuda = weights_offsets.to(device_manager.device) if weights_offsets is not None else None
    
    # 处理权重偏移量
    if weights_offsets_cuda is None:
        # 单表情况，创建默认偏移量
        weights_offsets_cuda = torch.tensor([0], dtype=torch.int64, device=device_manager.device)
        weights_offsets_cuda = ensure_tensor_alignment(weights_offsets_cuda)
    
    # 确保所有CUDA张量是连续的并满足对齐要求
    weights_cuda, indices_cuda, offsets_cuda, weights_offsets_cuda = ensure_all_tensors_aligned(
        weights_cuda, indices_cuda, offsets_cuda, weights_offsets_cuda)
    
    # 准备参数，确保dev_weights是连续的
    dev_weights = weights_cuda.view(-1)
    dev_weights = ensure_tensor_alignment(dev_weights)
    
    # 调用CUDA算子 - 尝试直接调用模型并行版本
    try:
        output = torch.ops.fbgemm.split_embedding_codegen_forward_unweighted_cuda(
            dev_weights, weights_offsets_cuda, max_d, indices_cuda, offsets_cuda, 0, False
        )
    except RuntimeError as e:
        if "aligned" in str(e).lower():
            print("调用split_embedding_codegen_forward_unweighted_cuda时出现对齐错误，尝试使用默认路径")
            # 准备参数，确保所有参数满足要求
            d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
            d_offsets = ensure_tensor_alignment(d_offsets)
            
            total_d = max_d
            max_d_param = max_d
            hash_size_cumsum = torch.tensor([0, weights.size(0)], dtype=indices.dtype, device=device_manager.device)
            hash_size_cumsum = ensure_tensor_alignment(hash_size_cumsum)
            total_hash_size_bits = 0
            pooling_mode = 0
            output_dtype_optional = 0
            
            # 调用默认路径
            output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
                dev_weights, weights_offsets_cuda, d_offsets, total_d, max_d_param,
                hash_size_cumsum, total_hash_size_bits, indices_cuda,
                offsets_cuda, pooling_mode, None, None, output_dtype_optional,
                None, None, None, 0, 0, 0
            )
        else:
            raise e
    
    return output, dev_weights


def backward_npu(dev_weights, weights_offsets, indices, offsets, max_d, grad_output, device_manager):
    """
    NPU反向传播实现
    
    Args:
        dev_weights: dev_weights tensor (已展平)
        weights_offsets: weights_offsets tensor [num_tables]
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
        device_manager: DeviceManager实例
    
    Returns:
        gradient tensor
    """
    # 准备参数
    d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
    total_d = max_d
    hash_size_cumsum = torch.tensor([0, dev_weights.size(0) // max_d], dtype=indices.dtype, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    # 调用NPU反向算子
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
        devWeights=dev_weights,
        grad=grad_output,
        weightsOffsets=weights_offsets,
        dOffsets=d_offsets,
        totalD=total_d,
        maxD=max_d,
        hashSizeCumsum=hash_size_cumsum,
        totalHashSizeBits=total_hash_size_bits,
        indices=indices,
        offsets=offsets,
        poolingMode=pooling_mode,
        indiceWeightsOptional=None,
        featureRequiresGrad=None,
        outputDtypeOptional=output_dtype_optional,
        bOffsetOptional=None,
        vbeOutputOffsetsFeatureRankOptional=None,
        vbeBOffsetsRankPerFeatureOptional=None,
        maxB=0,
        maxBFeatureRank=0,
        vbeOutputSize=0
    )
    
    return result[0].view_as(dev_weights).detach().cpu()


def backward_cuda(dev_weights, weights_offsets, indices, offsets, max_d, grad_output, device_manager):
    """
    CUDA反向传播实现，使用张量对齐方案
    
    Args:
        dev_weights: dev_weights tensor (已展平)
        weights_offsets: weights_offsets tensor [num_tables]
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
        device_manager: DeviceManager实例
    
    Returns:
        gradient tensor
    """
    # 确保所有输入张量在CPU上是连续的并满足对齐要求
    dev_weights, weights_offsets, indices, offsets, grad_output = ensure_all_tensors_aligned(
        dev_weights, weights_offsets, indices, offsets, grad_output)
    
    # 将张量移动到CUDA设备
    dev_weights_cuda = dev_weights.to(device_manager.device)
    weights_offsets_cuda = weights_offsets.to(device_manager.device)
    indices_cuda = indices.to(device_manager.device)
    offsets_cuda = offsets.to(device_manager.device)
    grad_output_cuda = grad_output.to(device_manager.device)
    
    # 确保所有CUDA张量是连续的并满足对齐要求
    dev_weights_cuda, weights_offsets_cuda, indices_cuda, offsets_cuda, grad_output_cuda = ensure_all_tensors_aligned(
        dev_weights_cuda, weights_offsets_cuda, indices_cuda, offsets_cuda, grad_output_cuda)
    
    # 准备参数
    hash_size_cumsum = torch.tensor([0, dev_weights_cuda.size(0) // max_d], dtype=indices.dtype, device=device_manager.device)
    hash_size_cumsum = ensure_tensor_alignment(hash_size_cumsum)
    
    # 调用CUDA反向算子
    result = torch.ops.fbgemm.split_embedding_nobag_backward_codegen_dense_unweighted_exact_cuda(
        grad_output_cuda, dev_weights_cuda, weights_offsets_cuda, max_d, hash_size_cumsum, 0, indices_cuda, offsets_cuda, 0, 0, 0.0
    )
    
    return result


def compare_tensors(cpu_tensor, device_tensor, name="Tensor"):
    """
    对比两个张量，先对比shape再对比数据
    
    Args:
        cpu_tensor: CPU上的张量
        device_tensor: 设备(NPU/CUDA)上的张量
        name: 张量名称，用于打印信息
    
    Returns:
        bool: 是否一致
    """
    # 先对比shape
    if cpu_tensor.shape != device_tensor.shape:
        print(f"✗ {name} shape不一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")
        return False
    
    # 再对比数据
    if torch.allclose(cpu_tensor, device_tensor, rtol=1e-4, atol=1e-4):
        print(f"✓ {name}与CPU一致")
        return True
    else:
        max_diff = (cpu_tensor - device_tensor).abs().max()
        print(f"✗ {name}与CPU不一致")
        print(f"  最大差异: {max_diff}")
        return False

def compare_forward_and_backward(cpu_fw, device_fw, cpu_bw, device_bw):
    return compare_tensors(cpu_fw, device_fw, "Forward") and compare_tensors(cpu_bw, device_bw, "Backward")


def test_profile_analysis(device_manager, device_type):
    """
    测试NPU/GPU的profile分析，并与CPU结果进行对比
    """
    print(f"开始测试{device_type}设备的profile分析...")
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 记录测试结果
    test_results = []
    
    # 遍历执行测试用例
    for i, test_case in enumerate(test_cases):
        print(f"\n测试用例 {i+1}/{len(test_cases)}:")
        result = run_single_test_case(test_case, device_manager, device_type)
        test_results.append(result)
    
    # 打印测试总结
    print_test_summary(test_results)
    
    print(f"{device_type}设备测试完成!")
    return True


def generate_test_cases():
    """
    生成测试用例参数列表
    
    Returns:
        list: 测试用例参数列表，每个元素为(case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
    """
    # 测试用例参数 - 基于已通过测试的模式
    test_cases = [
        # (case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        # 已通过测试的2的幂次参数组合 (CASE-001 to CASE-024)
        ("CASE-001", 64, 8, 1, 1, 1),      # 小规模2的幂次 - 通过
        ("CASE-002", 128, 16, 1, 1, 1),    # 2的幂次，最简单情况 - 通过
        ("CASE-003", 256, 32, 1, 1, 1),    # 更大的2的幂次 - 通过
        ("CASE-004", 512, 64, 1, 1, 1),    # 更大的2的幂次 - 通过
        ("CASE-005", 32, 4, 1, 1, 1),      # 更小的2的幂次 - 通过
        ("CASE-006", 1024, 128, 1, 1, 1),  # 更大的2的幂次 - 通过
        
        # 相同参数但增加batch_size
        ("CASE-007", 64, 8, 2, 1, 1),      # 增加batch_size - 通过
        ("CASE-008", 128, 16, 2, 1, 1),    # 增加batch_size - 通过
        ("CASE-009", 256, 32, 2, 1, 1),    # 增加batch_size - 通过
        ("CASE-010", 32, 4, 2, 1, 1),      # 增加batch_size - 通过
        ("CASE-011", 512, 64, 2, 1, 1),    # 增加batch_size - 通过
        
        # 相同参数但增加seq_len
        ("CASE-012", 64, 8, 1, 2, 1),      # 增加seq_len - 通过
        ("CASE-013", 128, 16, 1, 2, 1),    # 增加seq_len - 通过
        ("CASE-014", 256, 32, 1, 2, 1),    # 增加seq_len - 通过
        ("CASE-015", 32, 4, 1, 2, 1),      # 增加seq_len - 通过
        ("CASE-016", 512, 64, 1, 2, 1),    # 增加seq_len - 通过
        
        # 相同参数但增加batch_size和seq_len
        ("CASE-017", 64, 8, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        ("CASE-018", 128, 16, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        ("CASE-019", 256, 32, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        ("CASE-020", 32, 4, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        ("CASE-021", 64, 8, 1, 1, 2),      # 2表最简单情况 - 通过
        ("CASE-022", 32, 4, 1, 1, 2),      # 2表更小参数 - 通过
        ("CASE-023", 128, 16, 1, 1, 2),    # 2表简单情况 - 通过
        ("CASE-024", 256, 32, 1, 1, 2),    # 2表简单情况 - 通过
        
        # 新增测试用例 - 探索边界情况
        ("CASE-025", 512, 64, 1, 1, 2),    # 2表较大参数 - 待测试
        ("CASE-026", 64, 8, 1, 1, 3),      # 3表简单情况 - 待测试
        ("CASE-027", 32, 4, 1, 1, 3),      # 3表更小参数 - 待测试
        ("CASE-028", 128, 16, 1, 1, 3),    # 3表简单情况 - 待测试
        ("CASE-029", 64, 8, 2, 1, 2),      # 2表增加batch_size - 待测试
        ("CASE-030", 32, 4, 2, 1, 2),      # 2表更小参数增加batch_size - 待测试
        ("CASE-031", 64, 8, 1, 2, 2),      # 2表增加seq_len - 待测试
        ("CASE-032", 32, 4, 1, 2, 2),      # 2表更小参数增加seq_len - 待测试
        ("CASE-033", 32, 4, 2, 2, 2),      # 2表增加batch_size和seq_len - 待测试
        ("CASE-034", 64, 4, 1, 1, 1),      # 不同比例参数 - 待测试
        ("CASE-035", 128, 8, 1, 1, 1),     # 不同比例参数 - 待测试
        ("CASE-036", 256, 16, 1, 1, 1),    # 不同比例参数 - 待测试
        ("CASE-037", 64, 8, 4, 1, 1),      # 增加更大batch_size - 待测试
        ("CASE-038", 32, 4, 4, 1, 1),      # 小参数增加batch_size - 待测试
        ("CASE-039", 64, 8, 1, 4, 1),      # 增加更大seq_len - 待测试
        ("CASE-040", 32, 4, 1, 4, 1),      # 小参数增加seq_len - 待测试
        ("CASE-041", 100, 16, 1, 1, 1),    # 原始成功用例 - 待测试
        ("CASE-042", 100, 16, 2, 1, 1),    # 增加batch_size - 待测试
        ("CASE-043", 100, 16, 1, 2, 1),    # 增加seq_len - 待测试
        ("CASE-044", 64, 8, 2, 2, 3),      # 3表增加batch_size和seq_len - 待测试
        ("CASE-045", 32, 4, 2, 2, 3),      # 3表更小参数增加batch_size和seq_len - 待测试
        ("CASE-046", 512, 64, 2, 2, 1),    # 大参数增加batch_size和seq_len - 待测试
        ("CASE-047", 1024, 128, 1, 1, 1),  # 最大参数 - 待测试
        ("CASE-048", 32, 4, 1, 1, 4),      # 4表最小参数 - 待测试
        ("CASE-049", 64, 8, 1, 1, 4),      # 4表简单情况 - 待测试
        ("CASE-050", 32, 4, 2, 1, 3),      # 3表更小参数增加batch_size - 待测试
    ]
    return test_cases


def print_test_summary(test_results):
    """
    打印测试总结
    
    Args:
        test_results: 测试结果列表
    """
    print("\n=== 测试总结 ===")
    for test_case, success, msg in test_results:
        case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
        status = "✓ 通过" if success else "✗ 失败"
        print(f"[{case_id}] 参数组合(num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}): {status}")
        if not success:
            print(f"  错误信息: {msg}")


def run_npu_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output):
    """
    运行单个NPU测试用例
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值
        device_manager: 设备管理器
        cpu_output: CPU计算结果
    
    Returns:
        bool: 是否成功执行
        str: 错误信息（如果有的话）
    """
    try:
        print("  启用NPU性能分析模式...")
        # 预热运行
        print("  执行预热运行...")
        for i in range(20):
            # 执行计算
            output, dev_weights, result = run_npu_computation(
                weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)

            # 清空梯度
            if dev_weights.grad is not None:
                dev_weights.grad.zero_()
            
            # 同步设备
            torch.npu.synchronize()
        
        # 正式性能测试
        print("  执行正式性能测试...")
        with profile(activities=[ProfilerActivity.CPU], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(10):
                with record_function("model_inference"):
                    # 执行计算
                    output, dev_weights, result = run_npu_computation(
                        weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)
                    
                    # 验证结果一致性（仅在第一次迭代时验证）
                    if i == 0:
                        npu_output = output.detach().cpu()
                        # 验证反向传播结果
                        cpu_weights = weights.clone().detach().requires_grad_(True)
                        cpu_grad = backward_cpu(cpu_weights, weights_offsets, indices, offsets, max_d, grad_output)
                        
                        npu_grad = result.view_as(cpu_grad)
                        compare_forward_and_backward(cpu_output, npu_output, cpu_grad, npu_grad)
                    
                    # 清空梯度
                    if dev_weights.grad is not None:
                        dev_weights.grad.zero_()
                    
                    # 同步设备
                    torch.npu.synchronize()
        
        # 保存性能分析结果到文件
        trace_file = "npu_trace.json"
        prof.export_chrome_trace(trace_file)
        print(f"\n  NPU性能分析追踪数据已保存到 {trace_file}")
        
        # 分析结果
        analyze_trace(trace_file, "npu")
        
        return True, "Success"
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return False, error_msg


def run_cuda_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output):
    """
    运用张量对齐方案运行单个CUDA测试用例
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值
        device_manager: 设备管理器
        cpu_output: CPU计算结果
    
    Returns:
        bool: 是否成功执行
        str: 错误信息（如果有的话）
    """
    try:
        print("  启用CUDA性能分析模式...")
        # 预热运行
        print("  执行预热运行...")
        for i in range(20):
            # 执行计算
            output, dev_weights, result = run_cuda_computation(
                weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)

            # 清空梯度
            if dev_weights.grad is not None:
                dev_weights.grad.zero_()
            
            # 同步设备
            torch.cuda.synchronize()
        
        # 正式性能测试
        print("  执行正式性能测试...")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(10):
                with record_function("model_inference"):
                    # 执行计算
                    output, dev_weights, result = run_cuda_computation(
                        weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)
                    
                    # 验证结果一致性（仅在第一次迭代时验证）
                    if i == 0:
                        cuda_output = output.detach().cpu()
                        # 验证反向传播结果
                        cpu_weights = weights.clone().detach().requires_grad_(True)
                        cpu_grad = backward_cpu(cpu_weights, weights_offsets, indices, offsets, max_d, grad_output)
                        
                        cuda_grad = result.view_as(cpu_grad).cpu()
                        compare_forward_and_backward(cpu_output, cuda_output, cpu_grad, cuda_grad)
                    
                    # 清空梯度
                    if dev_weights.grad is not None:
                        dev_weights.grad.zero_()
                    
                    # 同步设备
                    torch.cuda.synchronize()
        
        # 保存性能分析结果到文件
        trace_file = "cuda_trace.json"
        prof.export_chrome_trace(trace_file)
        print(f"\n  CUDA性能分析追踪数据已保存到 {trace_file}")
        
        # 分析结果
        analyze_trace(trace_file, "cuda")
        
        return True, "Success"
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return False, error_msg


def run_single_test_case(test_case, device_manager, device_type):
    """
    运行单个测试用例
    
    Args:
        test_case: 测试用例参数 (case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        device_manager: 设备管理器
        device_type: 设备类型
    
    Returns:
        tuple: (test_case_params, success, message)
    """
    
    case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
    print(f"\n测试用例 [{case_id}]:")
    print(f"  参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}")
    
    try:
        # 生成测试数据
        weights, weights_offsets, indices, offsets, max_d = generate_test_data(
            num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables
        )
        
        print(f"  输入数据详情:")
        print(f"    weights.shape={weights.shape}")
        print(f"    weights_offsets={weights_offsets}")
        print(f"    indices.shape={indices.shape}")
        print(f"    offsets.shape={offsets.shape}")
        print(f"    max_d={max_d}")
        
        # CPU计算结果
        print("  执行CPU计算...")
        cpu_output = lookup_cpu(weights, weights_offsets, indices, offsets, max_d)
        
        # 直接创建grad_output用于反向传播测试
        grad_output = torch.randn_like(cpu_output)
        print(f"    grad_output.shape={grad_output.shape}")
        
        # 为所有设备生成统一的target数据 (仅用于前向传播损失计算)
        target = torch.randn_like(cpu_output)
        
        # 设备相关计算
        if device_type == "npu" and device_manager.npu_available:
            return (test_case, *run_npu_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output))
        elif device_type == "cuda" and device_manager.cuda_available:
            return (test_case, *run_cuda_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output))
        else:
            return (test_case, False, f"设备 {device_type} 不可用")
            
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return (test_case, False, error_msg)


def run_npu_computation(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager):
    """
    在NPU上执行前向和反向传播计算
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值（用于损失计算）
        device_manager: 设备管理器
    
    Returns:
        output, dev_weights, result: 前向输出、设备权重和反向结果
    """
    # 前向传播
    output, dev_weights = lookup_npu(weights, weights_offsets, indices, offsets, max_d, device_manager)
    # 确保output需要梯度
    output.requires_grad_(True)
    
    # 计算损失（仅用于前向传播测试，不用于反向传播）
    target_npu = target.to(device_manager.device)
    loss_fn = nn.MSELoss()
    loss = loss_fn(output, target_npu)
    
    # 反向传播 - NPU反向算子
    # 使用直接创建的grad_output而不是自动微分计算得到的梯度
    grad_output_npu = grad_output.to(device_manager.device)
    weights_offsets_npu = weights_offsets.to(device_manager.device)
    indices_npu = indices.to(device_manager.device)
    offsets_npu = offsets.to(device_manager.device)
    result = backward_npu(dev_weights, weights_offsets_npu, indices_npu, offsets_npu, max_d, grad_output_npu, device_manager)
    
    return output, dev_weights, result


def run_cuda_computation(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager):
    """
    在CUDA上执行前向和反向传播计算，使用张量对齐方案
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值（用于损失计算）
        device_manager: 设备管理器
    
    Returns:
        output, dev_weights, result: 前向输出、设备权重和反向结果
    """
    # 确保所有输入张量在CPU上是连续的并满足对齐要求
    weights, indices, offsets, weights_offsets, grad_output, target = ensure_all_tensors_aligned(
        weights, indices, offsets, weights_offsets, grad_output, target)
    
    # 前向传播 - CUDA前向算子
    output, dev_weights = lookup_cuda(weights, weights_offsets, indices, offsets, max_d, device_manager)
    # 确保output需要梯度
    output.requires_grad_(True)
    
    # 计算损失（仅用于前向传播测试，不用于反向传播）
    target_cuda = target.to(device_manager.device)
    target_cuda, = ensure_all_tensors_aligned(target_cuda)
        
    loss_fn = nn.MSELoss()
    loss = loss_fn(output, target_cuda)
    
    # 反向传播 - CUDA反向算子
    # 使用直接创建的grad_output而不是自动微分计算得到的梯度
    grad_output_cuda = grad_output.to(device_manager.device)
    grad_output_cuda, = ensure_all_tensors_aligned(grad_output_cuda)
        
    weights_offsets_cuda = weights_offsets.to(device_manager.device)
    weights_offsets_cuda, = ensure_all_tensors_aligned(weights_offsets_cuda)
        
    indices_cuda = indices.to(device_manager.device)
    indices_cuda, = ensure_all_tensors_aligned(indices_cuda)
        
    offsets_cuda = offsets.to(device_manager.device)
    offsets_cuda, = ensure_all_tensors_aligned(offsets_cuda)
        
    result = backward_cuda(dev_weights, weights_offsets_cuda, indices_cuda, offsets_cuda, max_d, grad_output_cuda, device_manager)
    
    return output, dev_weights, result


def print_event_details(aggregated_events, event_type, device_type):
    """
    打印事件详细信息的通用函数
    
    Args:
        aggregated_events: 聚合后的事件数据
        event_type: 事件类型名称
        device_type: 设备类型
    """
    print(f"\n=== {device_type.upper()} {event_type}算子详细信息（合并同名算子） ===")
    # 按持续时间排序并显示
    sorted_events = sorted(aggregated_events.items(), key=lambda x: x[1]['total_time'], reverse=True)
    for i, (name, data) in enumerate(sorted_events, 1):
        total_time_ms = data['total_time'] / 1000  # 转换为毫秒
        count = data['count']
        avg_time_ms = total_time_ms / count if count > 0 else 0
        cpu_memory = data['cpu_memory']
        
        if 'cuda_memory' in data:
            cuda_memory = data['cuda_memory']
            print(f"{i:2d}. {name:<50} 总时间: {total_time_ms:>8.4f} ms  调用次数: {count:>3}  平均时间: {avg_time_ms:>8.4f} ms  CPU内存: {cpu_memory:>8}  CUDA内存: {cuda_memory:>8}")
        else:
            print(f"{i:2d}. {name:<50} 总时间: {total_time_ms:>8.4f} ms  调用次数: {count:>3}  平均时间: {avg_time_ms:>8.4f} ms  CPU内存: {cpu_memory:>8}")

def analyze_trace(trace_file, device_type):
    """
    分析trace文件
    """
    if not os.path.exists(trace_file):
        print(f"未找到trace文件: {trace_file}")
        return
    
    with open(trace_file, 'r') as f:
        trace_data = json.load(f)
    
    # 提取事件数据
    trace_events = trace_data.get('traceEvents', [])
    
    # 查找相关事件
    fbgemm_events = []
    mxrec_events = []
    aclnn_dense_events = []
    embedding_events = []
    
    for event in trace_events:
        if event.get('name'):
            if 'fbgemm' in event['name'].lower():
                fbgemm_events.append(event)
            elif 'mxrec' in event['name'].lower():
                mxrec_events.append(event)
            elif 'aclnndense' in event['name'].lower():
                aclnn_dense_events.append(event)
            elif 'embedding' in event['name'].lower():
                embedding_events.append(event)
    
    # 统计各类事件的总时间
    def calculate_total_time(events):
        total_time = 0
        for event in events:
            if 'dur' in event:  # dur表示事件持续时间（微秒）
                total_time += event['dur']
        return total_time / 1000  # 转换为毫秒
    
    fbgemm_time = calculate_total_time(fbgemm_events)
    mxrec_time = calculate_total_time(mxrec_events)
    aclnn_dense_time = calculate_total_time(aclnn_dense_events)
    embedding_time = calculate_total_time(embedding_events)
    
    print(f"\n=== {device_type.upper()} Trace文件分析结果 ===")
    print(f"FBGEMM相关算子总时间: {fbgemm_time:.4f} ms")
    print(f"MXREC相关算子总时间: {mxrec_time:.4f} ms")
    print(f"ACLNN DENSE相关算子总时间: {aclnn_dense_time:.4f} ms")
    print(f"嵌入相关算子总时间: {embedding_time:.4f} ms")
    
    # 合并同名算子并计算统计信息
    def aggregate_events_by_name(events):
        aggregated = {}
        for event in events:
            name = event.get('name', 'Unknown')
            dur = event.get('dur', 0) if 'dur' in event else 0
            if name in aggregated:
                aggregated[name]['total_time'] += dur
                aggregated[name]['count'] += 1
                aggregated[name]['cpu_memory'] += event.get('cpu_memory_usage', 0) if 'cpu_memory_usage' in event else 0
                # CUDA内存使用情况（如果存在）
                if 'cuda_memory_usage' in event:
                    aggregated[name]['cuda_memory'] = aggregated[name].get('cuda_memory', 0) + event['cuda_memory_usage']
            else:
                aggregated[name] = {
                    'total_time': dur,
                    'count': 1,
                    'cpu_memory': event.get('cpu_memory_usage', 0) if 'cpu_memory_usage' in event else 0
                }
                # CUDA内存使用情况（如果存在）
                if 'cuda_memory_usage' in event:
                    aggregated[name]['cuda_memory'] = event['cuda_memory_usage']
        return aggregated
    
    # 定义事件类型配置
    event_configs = [
        (fbgemm_events, "FBGEMM"),
        (mxrec_events, "MXREC"), 
        (aclnn_dense_events, "ACLNN DENSE")
    ]
    
    # 统一处理各类事件的输出
    for events, event_type in event_configs:
        if events:
            aggregated_events = aggregate_events_by_name(events)
            print_event_details(aggregated_events, event_type, device_type)

def main():
    parser = argparse.ArgumentParser(description='测试NPU/GPU的性能分析，并与CPU结果进行对比，使用张量对齐方案')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'npu'],
                        help='指定要测试的设备类型')
    
    args = parser.parse_args()
    
    # 创建设备管理器
    device_manager = DeviceManager()
    
    # 初始化设备
    device = device_manager.initialize_device(args.device)
    if device is None:
        print(f"设备 {args.device} 初始化失败，测试无法执行")
        return False
    
    # 检查fbgemm算子是否可用
    if not device_manager.check_fbgemm_availability():
        print("fbgemm算子不可用，测试无法执行")
        return False
    
    # 执行测试
    success = test_profile_analysis(device_manager, args.device)
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)