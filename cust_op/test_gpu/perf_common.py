import re
import json
import torch

def profile_core_gpu(func, *args, **kwargs, run_iterations=100, warmup_iterations=10, wait_iterations=0):

    # wait：等待阶段，不进行分析。
    # warmup：热身阶段，进行分析但不记录结果。
    # active：活跃阶段，进行分析并记录结果。
    # repeat：重复次数。
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
            with_modules=True,
            schedule=torch.profiler.schedule(wait=wait_iterations, warmup=warmup_iterations, active=run_iterations, repeat=1)
    ) as prof:
        for _ in range(run_iterations + warmup_iterations + wait_iterations):  # 包括等待和热身阶段
            out = func(*args, **kwargs)
            torch.cuda.synchronize()
            prof.step()

    return prof, run_iterations, out


def get_performance_time(times, perf_result):
    cuda_time_pattern = re.compile("Self CUDA time total: (.+)")
    search_result = cuda_time_pattern.search(perf_result)
    if search_result:
        total_time = search_result.group(1).strip()
    else:
        raise RuntimeError('No matching results found.')

    if total_time.endswith('us'):
        performance_time = float(total_time[:-2]) / times
    elif total_time.endswith('ms'):
        performance_time = float(total_time[:-2]) / times * 1000
    elif total_time.endswith('s'):
        performance_time = float(total_time[:-2]) / times * 10 ** 6
    else:
        raise RuntimeError('The ending character should be in {us, ms, s}')

    return performance_time


def profile_core_npu(func, *args, run_iterations=100, warmup_iterations=10, wait_iterations=0):
    import torch_npu
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        export_type=[
            torch_npu.profiler.ExportType.Text,
            torch_npu.profiler.ExportType.Db
        ],
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
        msprof_tx=False,    # 原参数名称msprof_tx改名为mstx，新版本依旧兼容原参数名
        aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
        l2_cache=False,
        op_attr=False,
        data_simplification=False,
        record_op_args=False,
        gc_detect_threshold=None,
        host_sys=[
            torch_npu.profiler.HostSystem.CPU,
            torch_npu.profiler.HostSystem.MEM],
        sys_io=False,
        sys_interconnection=False
    )

    prof = torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.NPU
        ],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=warmup_iterations, active=run_iterations, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./result"),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        with_flops=False,
        experimental_config=experimental_config)
    prof.start()
    for step in range(warmup_iterations + run_iterations):   # step总数 > = skip_first + ( wait + warmup + active ) * repeat
        out = func(*args)
        torch_npu.npu.synchronize()
        prof.step()    # 与schedule配套使用
    prof.stop()

    return prof, run_iterations, out


def parse_prof(run_iterations, prof):
    json_name = "trace.json"
    prof.export_chrome_trace(json_name)

    average_duration = 0.
    kernel_list = {}    # 键为 kernel_name,value 为[duration,]
    # 读取 Chrome Trace 格式的 JSON 文件
    with open(json_name, 'r') as f:
        trace_data = json.load(f)
    for event in trace_data['traceEvents']:
        if event.get("cat", None) in ["kernel", "gpu_memcpy"]:
            kernel_name = event["name"]
            kernel_duration = event["dur"]
            if kernel_name not in kernel_list:
                kernel_list[kernel_name] = []
            kernel_list[kernel_name].append(kernel_duration)

    half_iters = run_iterations // 2
    rear_half_iters = run_iterations - half_iters

    removed_keys = [] # 保存数量不等于训练步数的kernel信息
    for kernel in kernel_list:
        if len(kernel_list[kernel]) != run_iterations:
            removed_keys.append(kernel)
        average_duration += sum(kernel_list[kernel][rear_half_iters:])
    for kernel in removed_keys:
        kernel_list.pop(kernel)

    average_duration /= rear_half_iters

    return average_duration


def save_prof(prof, json_name, csv_name):
    prof.export_chrome_trace(json_name)

    # 读取 Chrome Trace 格式的 JSON 文件
    with open(json_name, 'r') as f:
        trace_data = json.load(f)

    # 提取事件数据
    events = trace_data['traceEvents']
    # 将事件数据转换为 DataFrame
    df = pd.DataFrame(events)
    # 保存为 CSV 文件
    df.to_csv(csv_name, index=False)


def profile_event_gpu(func, *args, **kwargs, run_iterations=100, warmup_iterations=10):

    event_start = torch.cuda.Event(enable_timing=True)
    event_stop = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()

    for i in range(run_iterations + warmup_iterations):
        if i == warmup_iterations:
            event_start.record()
        # 执行核心操作：
        out = func(*args, **kwargs)
    event_stop.record()

    torch.cuda.synchronize()
    durations = event_start.elapsed_time(event_stop) / run_iterations

    return durations, out
