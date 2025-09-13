import torch
import torch_npu

RUN_ITERS = 100
WARMUP_ITERS = 100

def profile_event_npu(func, *args, **kwargs):

    event_start = torch_npu.npu.Event(enable_timing=True)
    event_stop = torch_npu.npu.Event(enable_timing=True)
    torch_npu.npu.synchronize()

    for i in range(RUN_ITERS + WARMUP_ITERS):
        if i == WARMUP_ITERS:
            event_start.record()
        # 执行核心操作：
        out = func(*args, **kwargs)
    event_stop.record()

    torch_npu.npu.synchronize()
    durations = event_start.elapsed_time(event_stop) / RUN_ITERS

    return durations, out


