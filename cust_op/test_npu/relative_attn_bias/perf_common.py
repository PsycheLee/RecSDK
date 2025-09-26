import torch
import torch_npu

RUN_ITERS = 20
WARMUP_ITERS = 10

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

def allclose(a, b, atol, ratio):
    if a.shape != b.shape:
        raise Exception("The shape of a and b must be same.")
    diff = torch.abs(a - b) > atol
    diff_count = torch.sum(diff)
    diff_ratio = diff_count / a.numel()
    return diff_ratio < ratio
