import os
import re
import math
import random
import sysconfig
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
# from einops import rearrange


device_id = 3
device_type = 'cuda'
device_version = f"{device_type}:{device_id}"
rb = 0 if device_type == 'cuda' else 2  # run_benchmark
gpu_type = "A100"   # A100 or L20

if device_type == "cuda":

    sm_major_version = torch.cuda.get_device_properties(0).major
    sm_minor_version = torch.cuda.get_device_properties(0).minor
    if sm_major_version == 9 and sm_minor_version == 0:
        from hstu_attn_interface import hstu_attn_varlen_func
    elif sm_major_version == 8:
        from hstu_attn import hstu_attn_varlen_func

    torch.cuda.set_device(device_id)
elif device_type == "npu":
    import torch_npu
    torch.npu.config.allow_internal_format = False
    torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")
    torch.npu.set_device(device_id)
else:
    pass


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True   # 确保CuDNN使用确定性算法
    torch.backends.cudnn.benchmark = False      # 关闭CuDNN自动优化

set_seed(10000)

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


def pad_input(unpadded_input, cu_seqlen, batch, seqlen):
    indices = []
    for i in range(batch):
        indices.append(
            torch.arange(seqlen * i, seqlen * i + cu_seqlen[i + 1] - cu_seqlen[i])
        )
    indices = torch.cat(indices)
    output = torch.zeros(
        (batch * seqlen),
        *unpadded_input.shape[1:],
        device=unpadded_input.device,
        dtype=unpadded_input.dtype,
    )
    output[indices] = unpadded_input
    return output.view(batch, -1 , *output.shape[1:])
    # return rearrange(output, "(b s) ... -> b s ...", b=batch)


def pad_input_delta_q(unpadded_input, cu_seqlen_q, cu_seqlen_k, batch, seqlen):
    indices = []
    for i in range(batch):
        act_seqlen_q = (cu_seqlen_q[i + 1] - cu_seqlen_q[i]).item()
        act_seqlen_k = (cu_seqlen_k[i + 1] - cu_seqlen_k[i]).item()
        indices.append(
            torch.arange(
                seqlen * i + act_seqlen_k - act_seqlen_q, seqlen * i + act_seqlen_k
            )
        )
    indices = torch.cat(indices)
    output = torch.zeros(
        (batch * seqlen),
        *unpadded_input.shape[1:],
        device=unpadded_input.device,
        dtype=unpadded_input.dtype,
    )
    output[indices] = unpadded_input
    return output.view(batch, -1 , *output.shape[1:])
    # return rearrange(output, "(b s) ... -> b s ...", b=batch)


def unpad_input(padded_input, cu_seqlen):
    padded_input.reshape(padded_input.size(0), padded_input.size(1), -1)
    output = []
    for i in range(len(cu_seqlen) - 1):
        output.append(padded_input[i, : (cu_seqlen[i + 1] - cu_seqlen[i]), :])
    return torch.cat(output, dim=0)


def unpad_input_delta_q(padded_input, cu_seqlen_q, cu_seqlen_k, batch, seqlen):
    padded_input.reshape(padded_input.size(0), padded_input.size(1), -1)
    output = []
    for i in range(batch):
        act_seqlen_q = (cu_seqlen_q[i + 1] - cu_seqlen_q[i]).item()
        act_seqlen_k = (cu_seqlen_k[i + 1] - cu_seqlen_k[i]).item()
        output.append(padded_input[i, act_seqlen_k - act_seqlen_q : act_seqlen_k, :])
    return torch.cat(output, dim=0)


def construct_mask(
        seqlen_c,
        seqlen,
        seqlen_t=0,
        target_group_size=1,
        window_size=(-1, -1),  # -1 means infinite window size
        seq_offsets=None,
        num_contexts=None,
        device=None,
):
    seqlen = seqlen_c + seqlen + seqlen_t
    bs = seq_offsets.size(0) - 1

    mask = torch.zeros((seqlen, seqlen), device=device, dtype=torch.bool)
    if window_size[0] < 0 and window_size[1] == 0:
        # causal mask
        for i in range(seqlen):
            mask[i, : i + 1] = True

        # context mask
        if seqlen_c != 0:
            mask = mask.unsqueeze(0).unsqueeze(0).repeat(bs, 1, 1, 1)
            for i in range(bs):
                target_start = (
                        num_contexts[i] + seq_offsets[i + 1] - seq_offsets[i]
                ).item()
                # y轴方向：0~num_contexts[i]；x轴方向：0~[num_contexts[i] + seq_offsets[i + 1] - seq_offsets[i]]
                mask[i, 0, : num_contexts[i], :target_start] = True

        # target mask
        if seqlen_t != 0:
            mask = (
                mask.unsqueeze(0).unsqueeze(0).repeat(bs, 1, 1, 1)
                if mask.ndim == 2
                else mask
            )
            for i in range(bs):
                target_start = (
                        num_contexts[i] + seq_offsets[i + 1] - seq_offsets[i]
                ).item()
                # target group mask
                if target_group_size > 1:
                    group_num = math.ceil((seqlen - target_start) / target_group_size)
                    for j in range(group_num):
                        for k in range(
                                min(
                                    target_group_size,
                                    seqlen - target_start - j * target_group_size,
                                )
                        ):
                            mask[
                            i,
                            0,
                            target_start + j * target_group_size + k,
                            target_start : target_start + j * target_group_size,
                            ] = False
                else:
                    for j in range(target_start, seqlen):
                        mask[i, 0, j, target_start:j] = False

    # local mask
    else:
        window_size_0 = window_size[0] if window_size[0] > 0 else seqlen
        window_size_1 = window_size[1] if window_size[1] > 0 else seqlen
        for i in range(seqlen):
            mask[
            i, max(0, i - window_size_0) : min(seqlen, i + window_size_1 + 1)
            ] = True
    return mask


def generate_input(
        batch_size: int,
        heads: int,
        heads_rab: Optional[int],
        max_seq_len_q: int,
        max_seq_len_k: int,
        max_context_len: int,
        max_target_len: int,
        target_group_size: int,
        attn_dim: int,
        hidden_dim: int,
        window_size: Tuple[int, int],
        dtype: torch.dtype,
        full_batch: bool,
        has_drab: bool,
        is_delta_q: bool,
):
    has_context = max_context_len > 0
    has_target = max_target_len > 0
    target_group_size > 1
    # Generate lengths for context

    gen_device_type = "cpu"
    if max_context_len > 0:
        if full_batch:
            num_contexts = (
                    torch.ones(
                        (batch_size,), device=torch.device(gen_device_type), dtype=torch.int32
                    )
                    * max_context_len
            )
        else:
            num_contexts = torch.randint(
                0,
                max_context_len + 1,
                size=(batch_size,),
                dtype=torch.int32,
                device=torch.device(gen_device_type),
                )
    else:
        num_contexts = torch.zeros(
            (batch_size,), dtype=torch.int32, device=torch.device(gen_device_type)
        )
    seq_offsets_c = torch.zeros(
        (batch_size + 1,), dtype=torch.int32, device=torch.device(gen_device_type)
    )
    seq_offsets_c[1:] = torch.cumsum(num_contexts, dim=0)

    # Generate lengths for historial qkv
    if full_batch:
        lengths_k = (
                torch.ones((batch_size,), device=torch.device(gen_device_type), dtype=torch.int32)
                * max_seq_len_k
        )
    else:
        lengths_k = torch.randint(
            1, max_seq_len_k + 1, size=(batch_size,), device=torch.device(gen_device_type)
        )
    # seq_offsets_k的含义：
    seq_offsets_k = torch.zeros(
        (batch_size + 1,), dtype=torch.int32, device=torch.device(gen_device_type)
    )
    seq_offsets_k[1:] = torch.cumsum(lengths_k, dim=0)

    # Generate lengths for target qkv
    if has_target:
        if full_batch:
            num_targets = (
                    torch.ones(
                        (batch_size,), device=torch.device(gen_device_type), dtype=torch.int32
                    )
                    * max_target_len
            )
        else:
            num_targets = torch.randint(
                0,
                max_target_len + 1,
                size=(batch_size,),
                dtype=torch.int32,
                device=torch.device(gen_device_type),
                )
    else:
        num_targets = torch.zeros(
            (batch_size,), dtype=torch.int32, device=torch.device(gen_device_type)
        )
    seq_offsets_t = torch.zeros(
        (batch_size + 1,), dtype=torch.int32, device=torch.device(gen_device_type)
    )
    seq_offsets_t[1:] = torch.cumsum(num_targets, dim=0)

    # Generate lengths for delta q
    if is_delta_q:
        if full_batch:
            lengths_q = (
                    torch.ones(
                        (batch_size,), device=torch.device(gen_device_type), dtype=torch.int32
                    )
                    * max_seq_len_q
            )
        else:
            # lengths_q[i] is an integer between 1 and min(max_seq_len_q, lengths_k[i])
            lengths_q = torch.zeros(
                (batch_size,), device=torch.device(gen_device_type), dtype=torch.int32
            )
            for i in range(batch_size):
                lengths_q[i] = torch.randint(
                    1,
                    min(max_seq_len_q, lengths_k[i]) + 1,
                    size=(1,),
                    device=torch.device(gen_device_type),
                    )
        seq_offsets_q = torch.zeros(
            (batch_size + 1,), dtype=torch.int32, device=torch.device(gen_device_type)
        )
        seq_offsets_q[1:] = torch.cumsum(lengths_q, dim=0)
    else:
        seq_offsets_q = seq_offsets_k

    # Lengths for whole q, kv
    seq_offsets_q_wt = torch.zeros(
        (batch_size + 1,), dtype=torch.int32, device=torch.device(gen_device_type)
    )
    seq_offsets_q_wt = seq_offsets_c + seq_offsets_q + seq_offsets_t
    seq_offsets_k_wt = torch.zeros(
        (batch_size + 1,), dtype=torch.int32, device=torch.device(gen_device_type)
    )
    seq_offsets_k_wt = seq_offsets_c + seq_offsets_k + seq_offsets_t

    L_q = int(seq_offsets_q_wt[-1].item())
    L_k = int(seq_offsets_k_wt[-1].item())
    if dtype == torch.float8_e4m3fn:
        dtype_init = torch.float16
    else:
        dtype_init = dtype

    # Generate q, k, v for history + target
    q = (
        torch.empty(
            (L_q, heads, attn_dim), dtype=dtype_init, device=torch.device(gen_device_type)
        )
        .uniform_(-1, 1)
        .requires_grad_()
    ).to(dtype)
    k = (
        torch.empty(
            (L_k, heads, attn_dim), dtype=dtype_init, device=torch.device(gen_device_type)
        )
        .uniform_(-1, 1)
        .requires_grad_()
    ).to(dtype)
    v = (
        torch.empty(
            (L_k, heads, hidden_dim), dtype=dtype_init, device=torch.device(gen_device_type)
        )
        .uniform_(-1, 1)
        .requires_grad_()
    ).to(dtype)

    rab = torch.empty(
        (
            batch_size,
            heads if heads_rab is None else heads_rab,
            max_context_len + max_seq_len_k + max_target_len,
            max_context_len + max_seq_len_k + max_target_len,
        ),
        dtype=dtype_init,
        device=torch.device(gen_device_type),
    ).uniform_(-1, 1)
    if has_drab:
        rab = rab.requires_grad_()
    if window_size[0] == -1 and window_size[1] == -1:
        attn_mask = None
    else:
        attn_mask = (
            construct_mask(
                seqlen_c=max_context_len,
                seqlen=max_seq_len_k,
                seqlen_t=max_target_len,
                target_group_size=target_group_size,
                window_size=window_size,
                num_contexts=num_contexts,
                seq_offsets=seq_offsets_k,
            )
            .to(gen_device_type)
            .to(torch.float32)
        )

    return (
        L_q,
        L_k,
        num_contexts if has_context else None,
        seq_offsets_q_wt,
        seq_offsets_k_wt,
        num_targets if has_target else None,
        q,
        k,
        v,
        rab,
        attn_mask,
    )


def _hstu_attention_maybe_from_cache(
        num_heads: int,
        attention_dim: int,
        linear_dim: int,
        seqlen_q: int,
        seqlen_k: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_offsets: torch.Tensor,
        k_offsets: torch.Tensor,
        rab: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
        alpha: float,
        upcast: bool = True,
        reorder_op: bool = False,
        is_delta_q: bool = False,
):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    B: int = q_offsets.size(0) - 1
    dtype_out = q.dtype
    if is_delta_q:
        padded_q = pad_input_delta_q(q, q_offsets, k_offsets, B, seqlen_k)
    else:
        padded_q = pad_input(q, q_offsets, B, seqlen_q)
    padded_k = pad_input(k, k_offsets, B, seqlen_k)
    padded_v = pad_input(v, k_offsets, B, seqlen_k)

    padded_q = padded_q.view(B, seqlen_k, num_heads, attention_dim)
    padded_k = padded_k.view(B, seqlen_k, num_heads, attention_dim)
    padded_v = padded_v.view(B, seqlen_k, num_heads, linear_dim)
    if upcast:
        padded_q, padded_k, padded_v = (
            padded_q.float(),
            padded_k.float(),
            padded_v.float(),
        )
        if rab is not None:
            rab = rab.float()
    qk_attn = torch.einsum(
        "bnhd,bmhd->bhnm",
        padded_q,
        padded_k,
    )

    if rab is not None:
        padding = (
            0,
            qk_attn.shape[-1] - rab.shape[-1],
            0,
            qk_attn.shape[-2] - rab.shape[-2],
        )
        rab = F.pad(rab, padding, value=0)
        masked_qk_attn = qk_attn + rab
    else:
        masked_qk_attn = qk_attn
    masked_qk_attn = masked_qk_attn * alpha
    masked_qk_attn = F.silu(masked_qk_attn)
    masked_qk_attn = masked_qk_attn / seqlen_q
    if invalid_attn_mask is not None:
        if invalid_attn_mask.ndim == 2:
            invalid_attn_mask = invalid_attn_mask.unsqueeze(0).unsqueeze(0)
        masked_qk_attn = (
                masked_qk_attn * invalid_attn_mask.type(masked_qk_attn.dtype)[:, :, :, :]
        )

    attn_output = torch.einsum(
        "bhnm,bmhd->bnhd",
        masked_qk_attn,
        padded_v,
    )

    attn_output = attn_output.reshape(B, seqlen_k, num_heads * linear_dim)
    if is_delta_q:
        attn_output = unpad_input_delta_q(
            attn_output, q_offsets, k_offsets, B, seqlen_k
        )
    else:
        attn_output = unpad_input(attn_output, q_offsets)
    attn_output = attn_output.reshape(-1, num_heads * linear_dim)

    return attn_output.to(dtype_out)



# window_size[0] == -1 and window_size[1] == -1表示 mask为None
# window_size[0] < 0 and window_size[1] == 0表示使用自定义mask，其他情况使用local mask
# max_target_len = 0，表示没有 target mask
# max_context_len = 0，表示没有 context mask
# window_size[0] < 0 and window_size[1] == 0 and max_target_len = 0 and max_context_len = 0 表示下三角mask
def fused_attn(
        batch_size: int,
        heads: int,
        heads_rab: Optional[int],
        max_seq_len_q: int,
        max_seq_len_k: int,
        max_context_len: int,
        max_target_len: int,
        target_group_size: int,
        attn_dim: int,
        hidden_dim: int,
        alpha: float,
        has_rab: bool,
        has_drab: bool,
        window_size: Tuple[int, int],
        run_benchmark: Optional[int],
        dtype: torch.dtype,
        full_batch: bool,
        is_delta_q: bool,
) -> None:
    has_context = max_context_len > 0
    has_target = max_target_len > 0
    group_target = target_group_size > 1
    is_causal = window_size[0] == -1 and window_size[1] == 0
    if dtype == torch.float8_e4m3fn:
        raise ValueError(
            "float8_e4m3fn is not supported, please use fused_attn_fp8 instead"
        )
    if has_drab and not has_rab:
        raise ValueError("has_drab is True but has_rab is False")
    if (has_target and not is_causal) or (
            has_target and (window_size[0] > 0 or window_size[1] > 0)
    ):
        raise ValueError(
            "has_target is True but is_causal is False or window_size is not (-1, -1)"
        )
    if (max_seq_len_q != max_seq_len_k) and not is_delta_q:
        raise ValueError("max_seq_len_q != max_seq_len_k but is_delta_q is False")
    if is_delta_q and max_seq_len_q > max_seq_len_k:
        raise ValueError("is_delta_q is True but max_seq_len_q > max_seq_len_k")
    if group_target and not has_target:
        raise ValueError("group_target is True but has_target is False")
    # TODO: find a better way to avoid these combinations
    if is_delta_q and has_target:
        return 0, 0
    if is_delta_q and has_context:
        return 0, 0
    if not is_causal and has_context:
        return 0, 0
    if (window_size[0] > 0 or window_size[1] > 0) and has_context:
        return 0, 0

    # 判断mask矩阵类型
    if window_size[0] == -1 and window_size[1] == -1:
        mask_type = 2   # mask：None
    elif window_size[0] < 0 and window_size[1] == 0 and max_target_len == 0 and max_context_len == 0:
        mask_type = 0   # mask：下三角矩阵
    else:
        mask_type = 3   # mask：自定义矩阵

    if device_type == "cuda":
        torch.cuda.synchronize()
    else:
        torch_npu.npu.synchronize()

    if run_benchmark is not None:
        assert run_benchmark in [
            0,
            1,
            2
        ]  # 0 is run hstu-nv and 1 is run hstu-NoOp and 2 is run hstu-npu

        if device_type == "cuda":
            run_iterations = 100
            warmup_iterations = 40
        else:
            run_iterations = 20
            warmup_iterations = 20
        wait_iterations = 0

        input_datas = []
        for i in range(2):
            (
                bak_L_q,
                bak_L_k,
                bak_num_contexts,
                bak_seq_offsets_q,
                bak_seq_offsets_k,
                bak_num_targets,
                bak_q,
                bak_k,
                bak_v,
                bak_rab,
                bak_attn_mask,
            ) = generate_input(
                batch_size=batch_size,
                heads=heads,
                heads_rab=heads_rab,
                max_seq_len_q=max_seq_len_q,
                max_seq_len_k=max_seq_len_k,
                max_context_len=max_context_len,
                max_target_len=max_target_len,
                target_group_size=target_group_size,
                attn_dim=attn_dim,
                hidden_dim=hidden_dim,
                window_size=window_size,
                dtype=dtype,
                full_batch=full_batch,
                has_drab=has_drab,
                is_delta_q=is_delta_q,
            )

            input_data = (
                bak_L_q,
                bak_L_k,
                bak_num_contexts.to(device_type) if bak_num_contexts is not None else None,
                bak_seq_offsets_q.to(device_type),
                bak_seq_offsets_k.to(device_type),
                bak_num_targets.to(device_type) if bak_num_targets is not None else None,
                bak_q.to(device_type),
                bak_k.to(device_type),
                bak_v.to(device_type),
                bak_rab.to(device_type),
                bak_attn_mask.to(device_type) if bak_attn_mask is not None else None
            )
            input_datas.append(input_data)

        output_datas = []
        if device_type == "cuda":
            torch.cuda.synchronize()

            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=True,
                    with_flops=True,
                    with_modules=True,
                    schedule=torch.profiler.schedule(wait=wait_iterations, warmup=warmup_iterations, active=run_iterations, repeat=1)
            ) as prof:
                for i in range(run_iterations + warmup_iterations + wait_iterations):  # 包括等待和热身阶段
                    (
                        L_q,
                        L_k,
                        num_contexts,
                        seq_offsets_q,
                        seq_offsets_k,
                        num_targets,
                        q,
                        k,
                        v,
                        rab,
                        attn_mask,
                    ) = input_datas[i % 2]

                    if run_benchmark == 0:
                        fwd_out = hstu_attn_varlen_func(
                            q=q,
                            k=k,
                            v=v,
                            seq_offsets_q=seq_offsets_q,
                            seq_offsets_k=seq_offsets_k,
                            max_seqlen_q=max_context_len + max_seq_len_q + max_target_len,
                            max_seqlen_k=max_context_len + max_seq_len_k + max_target_len,
                            num_contexts=num_contexts if has_context else None,
                            num_targets=num_targets if has_target else None,
                            target_group_size=target_group_size,
                            window_size=window_size,
                            alpha=alpha,
                            rab=rab if has_rab else None,
                            has_drab=has_drab,
                            is_delta_q=is_delta_q,
                        )
                    elif run_benchmark == 1:
                        fwd_out = _hstu_attention_maybe_from_cache(
                            num_heads=heads,
                            attention_dim=attn_dim,
                            linear_dim=hidden_dim,
                            seqlen_q=max_context_len + max_seq_len_q + max_target_len,
                            seqlen_k=max_context_len + max_seq_len_k + max_target_len,
                            q=q.view(L_q, -1),
                            k=k.view(L_k, -1),
                            v=v.view(L_k, -1),
                            q_offsets=seq_offsets_q,
                            k_offsets=seq_offsets_k,
                            rab=rab if has_rab else None,
                            invalid_attn_mask=attn_mask.to(torch.float32)
                            if attn_mask is not None
                            else None,
                            alpha=alpha,
                            upcast=False,
                            reorder_op=True,
                            is_delta_q=is_delta_q,
                        )
                    else:
                        raise ValueError("run_benchmark must be 0 or 1 when device is cuda")
                    output_datas.append(fwd_out)
                    torch.cuda.synchronize()
                    prof.step()

            torch_perf_fwd = prof.key_averages().table(sort_by="cuda_time_total", row_limit=-1)

            print("==============torch_perf_fwd", torch_perf_fwd)
            torch.cuda.synchronize()
            fwd_time = get_performance_time(run_iterations, torch_perf_fwd)

            if gpu_type == "L20":
                return fwd_time, 0

            grads = []
            for i in range(run_iterations + warmup_iterations + wait_iterations):
                grad = torch.rand_like(output_datas[i])
                grads.append(grad)

            torch.cuda.synchronize()

            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=True,
                    with_flops=True,
                    with_modules=True,
                    schedule=torch.profiler.schedule(wait=wait_iterations, warmup=warmup_iterations, active=run_iterations, repeat=1)
            ) as prof:
                for i in range(run_iterations + warmup_iterations + wait_iterations):  # 包括等待和热身阶段
                    (
                        L_q,
                        L_k,
                        num_contexts,
                        seq_offsets_q,
                        seq_offsets_k,
                        num_targets,
                        q,
                        k,
                        v,
                        rab,
                        attn_mask,
                    ) = input_datas[i % 2]
                    g = grads[i]
                    fwd_out = output_datas[i]
                    if not has_drab:
                        if run_benchmark == 0:
                            (dq, dk, dv) = torch.autograd.grad(
                                fwd_out,
                                (q, k, v),
                                g,
                                retain_graph=True,
                            )
                        elif run_benchmark == 1:
                            (dq_torch, dk_torch, dv_torch) = torch.autograd.grad(
                                fwd_out,
                                (q, k, v),
                                g,
                                retain_graph=True,
                            )
                        else:
                            raise ValueError("run_benchmark must be 0 or 1 when device is cuda")
                    else:
                        if run_benchmark == 0:
                            (dq, dk, dv, drab) = torch.autograd.grad(
                                fwd_out,
                                (q, k, v, rab),
                                g,
                                retain_graph=True,
                            )
                        elif run_benchmark == 1:
                            (dq_torch, dk_torch, dv_torch, drab_torch) = torch.autograd.grad(
                                fwd_out,
                                (q, k, v, rab),
                                g,
                                retain_graph=True,
                            )
                        else:
                            raise ValueError("run_benchmark must be 0 or 1 when device is cuda")
                    torch.cuda.synchronize()
                    prof.step()

            torch_perf_bwd = prof.key_averages().table(sort_by="cuda_time_total", row_limit=-1)
            torch.cuda.synchronize()
            bwd_time = get_performance_time(run_iterations, torch_perf_bwd)

        else:
            fwd_event_start = torch_npu.npu.Event(enable_timing=True)
            fwd_event_stop = torch_npu.npu.Event(enable_timing=True)
            torch_npu.npu.synchronize()

            for i in range((run_iterations+warmup_iterations)):
                if i == warmup_iterations:
                    fwd_event_start.record()
                (
                    L_q,
                    L_k,
                    num_contexts,
                    seq_offsets_q,
                    seq_offsets_k,
                    num_targets,
                    q,
                    k,
                    v,
                    rab,
                    attn_mask,
                ) = input_datas[i % 2]

                if run_benchmark == 1:
                    fwd_out = _hstu_attention_maybe_from_cache(
                        num_heads=heads,
                        attention_dim=attn_dim,
                        linear_dim=hidden_dim,
                        seqlen_q=max_context_len + max_seq_len_q + max_target_len,
                        seqlen_k=max_context_len + max_seq_len_k + max_target_len,
                        q=q.view(L_q, -1),
                        k=k.view(L_k, -1),
                        v=v.view(L_k, -1),
                        q_offsets=seq_offsets_q,
                        k_offsets=seq_offsets_k,
                        rab=rab if has_rab else None,
                        invalid_attn_mask=attn_mask.to(torch.float32)
                        if attn_mask is not None
                        else None,
                        alpha=alpha,
                        upcast=False,
                        reorder_op=True,
                        is_delta_q=is_delta_q,
                    )
                elif run_benchmark == 2:
                    seq_offsets_k = seq_offsets_k.tolist()
                    fwd_out = torch.ops.mxrec.hstu_dense(
                        q,
                        k,
                        v,
                        attn_mask if mask_type == 3 else None,  # mask矩阵
                        rab if has_rab else None,
                        mask_type, # mask矩阵类型
                        max_context_len + max_seq_len_k + max_target_len, # max_seq_len
                        alpha / (max_context_len + max_seq_len_k + max_target_len), #silu_scale,
                        "jagged",
                        seq_offsets_k
                    )
                else:
                    raise ValueError("run_benchmark must be 1 or 2 when device is npu")
                output_datas.append(fwd_out)
            fwd_event_stop.record()

            torch_npu.npu.synchronize()
            # ms -> us
            fwd_time = fwd_event_start.elapsed_time(fwd_event_stop) / run_iterations * 1000

            grads = []
            for i in range(run_iterations + warmup_iterations + wait_iterations):
                grad = torch.rand_like(output_datas[i])
                grads.append(grad)

            bwd_event_start = torch_npu.npu.Event(enable_timing=True)
            bwd_event_stop = torch_npu.npu.Event(enable_timing=True)
            torch_npu.npu.synchronize()

            for i in range((run_iterations+warmup_iterations)):
                if i == warmup_iterations:
                    bwd_event_start.record()
                (
                    L_q,
                    L_k,
                    num_contexts,
                    seq_offsets_q,
                    seq_offsets_k,
                    num_targets,
                    q,
                    k,
                    v,
                    rab,
                    attn_mask,
                ) = input_datas[i % 2]
                g = grads[i]
                fwd_out = output_datas[i]
                if not has_drab:
                    if run_benchmark == 1:
                        (dq_torch, dk_torch, dv_torch) = torch.autograd.grad(
                            fwd_out,
                            (q, k, v),
                            g,
                            retain_graph=True,
                        )
                    elif run_benchmark == 2:
                        (dq_npu, dk_npu, dv_npu, drab_npu) = torch.ops.mxrec.hstu_dense_backward(
                            g.view(-1, heads, hidden_dim),
                            q,
                            k,
                            v,
                            attn_mask if mask_type == 3 else None,
                            rab if has_rab else None,
                            "jagged",
                            mask_type,
                            max_context_len + max_seq_len_k + max_target_len, # max_seq_len
                            alpha / (max_context_len + max_seq_len_k + max_target_len),
                            seq_offsets_k.tolist()
                            )
                    else:
                        raise ValueError("run_benchmark must be 1 or 2 when device is npu")

                else:
                    if run_benchmark == 1:
                        (dq_torch, dk_torch, dv_torch, drab_torch) = torch.autograd.grad(
                            fwd_out,
                            (q, k, v, rab),
                            g,
                            retain_graph=True,
                        )
                    elif run_benchmark == 2:
                        (dq_npu, dk_npu, dv_npu, drab_npu) = torch.ops.mxrec.hstu_dense_backward(
                            g.view(-1, heads, hidden_dim),
                            q,
                            k,
                            v,
                            attn_mask if mask_type == 3 else None,
                            rab if has_rab else None,
                            "jagged",
                            mask_type,
                            max_context_len + max_seq_len_k + max_target_len, # max_seq_len
                            alpha / (max_context_len + max_seq_len_k + max_target_len),
                            seq_offsets_k.tolist()
                            )
                    else:
                        raise ValueError("run_benchmark must be 1 or 2 when device is npu")
            bwd_event_stop.record()

            torch_npu.npu.synchronize()
            # ms -> us
            bwd_time = bwd_event_start.elapsed_time(bwd_event_stop) / run_iterations * 1000

        return fwd_time, bwd_time

    (
        L_q,
        L_k,
        num_contexts,
        seq_offsets_q,
        seq_offsets_k,
        num_targets,
        q,
        k,
        v,
        rab,
        attn_mask,
    ) = generate_input(
        batch_size=batch_size,
        heads=heads,
        heads_rab=heads_rab,
        max_seq_len_q=max_seq_len_q,
        max_seq_len_k=max_seq_len_k,
        max_context_len=max_context_len,
        max_target_len=max_target_len,
        target_group_size=target_group_size,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        window_size=window_size,
        dtype=dtype,
        full_batch=full_batch,
        has_drab=has_drab,
        is_delta_q=is_delta_q,
    )

    print(f'============mask_type:{mask_type}')

    num_contexts = num_contexts.to(device_type) if num_contexts is not None else None
    seq_offsets_q = seq_offsets_q.to(device_type)
    seq_offsets_k = seq_offsets_k.to(device_type)
    num_targets = num_targets.to(device_type) if num_targets is not None else None
    q = q.to(device_type)
    k = k.to(device_type)
    v = v.to(device_type)
    rab = rab.to(device_type)
    attn_mask = attn_mask.to(device_type) if attn_mask is not None else None

    if device_type == "cuda":
        gpu_out = hstu_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            seq_offsets_q=seq_offsets_q,
            seq_offsets_k=seq_offsets_k,
            max_seqlen_q=max_context_len + max_seq_len_q + max_target_len,
            max_seqlen_k=max_context_len + max_seq_len_k + max_target_len,
            num_contexts=num_contexts if has_context else None,
            num_targets=num_targets if has_target else None,
            target_group_size=target_group_size,
            window_size=window_size,
            alpha=alpha,
            rab=rab if has_rab else None,
            has_drab=has_drab,
            is_delta_q=is_delta_q,
        )
        op_out = gpu_out
    elif device_type == "npu":
        npu_out = torch.ops.mxrec.hstu_dense(
            q,
            k,
            v,
            attn_mask if mask_type == 3 else None,  # mask矩阵
            rab if has_rab else None,
            mask_type, # mask矩阵类型
            max_context_len + max_seq_len_k + max_target_len, # max_seq_len
            alpha / (max_context_len + max_seq_len_k + max_target_len), #silu_scale,
            "jagged",
            seq_offsets_k.tolist()
        )
        op_out = npu_out
    else:
        pass

    torch_out = _hstu_attention_maybe_from_cache(
        num_heads=heads,
        attention_dim=attn_dim,
        linear_dim=hidden_dim,
        seqlen_q=max_context_len + max_seq_len_q + max_target_len,
        seqlen_k=max_context_len + max_seq_len_k + max_target_len,
        q=q.view(L_q, -1),
        k=k.view(L_k, -1),
        v=v.view(L_k, -1),
        q_offsets=seq_offsets_q,
        k_offsets=seq_offsets_k,
        rab=rab if has_rab else None,
        invalid_attn_mask=attn_mask.to(torch.float32)
        if attn_mask is not None
        else None,
        alpha=alpha,
        upcast=False,
        is_delta_q=is_delta_q,
    )

    torch_out_fp32 = _hstu_attention_maybe_from_cache(
        num_heads=heads,
        attention_dim=attn_dim,
        linear_dim=hidden_dim,
        seqlen_q=max_context_len + max_seq_len_q + max_target_len,
        seqlen_k=max_context_len + max_seq_len_k + max_target_len,
        q=q.view(L_q, -1),
        k=k.view(L_k, -1),
        v=v.view(L_k, -1),
        q_offsets=seq_offsets_q,
        k_offsets=seq_offsets_k,
        rab=rab if has_rab else None,
        invalid_attn_mask=attn_mask.to(torch.float32)
        if attn_mask is not None
        else None,
        alpha=alpha,
        upcast=True,
        is_delta_q=is_delta_q,
    )

    print(f"=============== q =============")
    print(f"q.shape:{q.shape}")
    print(q)

    print("========= forward ===========")
    print(f"op max diff: {(op_out.view(L_q, -1) - torch_out_fp32).abs().max().item()}")
    print(f"torch max diff: {(torch_out - torch_out_fp32).abs().max().item()}")

    print(f"op mean diff: {(op_out.view(L_q, -1) - torch_out_fp32).abs().mean().item()}")
    print(f"torch mean diff: {(torch_out - torch_out_fp32).abs().mean().item()}")

    assert (
            (op_out.view(L_q, -1) - torch_out_fp32).abs().max().item() <=
            2 * (torch_out - torch_out_fp32).abs().max().item()
    )

    # torch_out: (total_seq_len, num_heads * head_dim)
    # op_out: (total_seq_len, num_heads, head_dim)

    g = torch.rand_like(torch_out)
    if not has_drab:
        if device_type == "cuda":
            (dq_gpu, dk_gpu, dv_gpu) = torch.autograd.grad(
                op_out,
                (q, k, v),
                g.view(-1, heads, hidden_dim),
                retain_graph=True,
            )
            (dq, dk, dv) = (dq_gpu, dk_gpu, dv_gpu)
        elif device_type == "npu":
            (dq_npu, dk_npu, dv_npu, drab_npu) = torch.ops.mxrec.hstu_dense_backward(
                g.view(-1, heads, hidden_dim),
                q,
                k,
                v,
                attn_mask if mask_type == 3 else None,
                rab if has_rab else None,
                "jagged",
                mask_type,
                max_context_len + max_seq_len_k + max_target_len, # max_seq_len
                alpha / (max_context_len + max_seq_len_k + max_target_len),
                seq_offsets_k.tolist()
            )
            (dq, dk, dv, drab) = (dq_npu, dk_npu, dv_npu, drab_npu)
        else:
            pass
        (dq_torch, dk_torch, dv_torch) = torch.autograd.grad(
            torch_out, (q, k, v), g, retain_graph=True
        )
        (dq_torch_fp32, dk_torch_fp32, dv_torch_fp32) = torch.autograd.grad(
            torch_out_fp32, (q, k, v), g, retain_graph=True
        )
    else:
        if device_type == "cuda":
            (dq_gpu, dk_gpu, dv_gpu, drab_gpu) = torch.autograd.grad(
                gpu_out,
                (q, k, v, rab),
                g.view(-1, heads, hidden_dim),
                retain_graph=True,
            )
            (dq, dk, dv, drab) = (dq_gpu, dk_gpu, dv_gpu, drab_gpu)
        elif device_type == "npu":
            (dq_npu, dk_npu, dv_npu, drab_npu) = torch.ops.mxrec.hstu_dense_backward(
                g.view(-1, heads, hidden_dim),
                q,
                k,
                v,
                attn_mask if mask_type == 3 else None,
                rab if has_rab else None,
                "jagged",
                mask_type,
                max_context_len + max_seq_len_k + max_target_len, # max_seq_len
                alpha / (max_context_len + max_seq_len_k + max_target_len),
                seq_offsets_k.tolist()
                )
            (dq, dk, dv, drab) = (dq_npu, dk_npu, dv_npu, drab_npu)
        else:
            pass
        (dq_torch, dk_torch, dv_torch, drab_torch) = torch.autograd.grad(
            torch_out, (q, k, v, rab), g, retain_graph=True
        )
        (dq_torch_fp32, dk_torch_fp32, dv_torch_fp32, drab_torch_fp32) = torch.autograd.grad(
            torch_out_fp32, (q, k, v, rab), g, retain_graph=True
        )

    print("========= backward ===========")
    print(f"dV op max diff: {(dv - dv_torch_fp32).abs().max().item()}")
    print(f"dV torch max diff: {(dv_torch - dv_torch_fp32).abs().max().item()}")

    print(f"dK op max diff: {(dk - dk_torch_fp32).abs().max().item()}")
    print(f"dK torch max diff: {(dk_torch - dk_torch_fp32).abs().max().item()}")

    print(f"dQ op max diff: {(dq - dq_torch_fp32).abs().max().item()}")
    print(f"dQ torch max diff: {(dq_torch - dq_torch_fp32).abs().max().item()}")

    if has_drab:
        print(f"dRab op max diff: {(drab - drab_torch_fp32).abs().max().item()}")
        print(f"dRab torch max diff: {(drab_torch - drab_torch_fp32).abs().max().item()}")
    
    assert (dv - dv_torch_fp32).abs().max().item() <= 5 * (
            dv_torch - dv_torch_fp32
    ).abs().max().item()
    assert (dk - dk_torch_fp32).abs().max().item() <= 5 * (
            dk_torch - dk_torch_fp32
    ).abs().max().item()
    assert (dq - dq_torch_fp32).abs().max().item() <= 5 * (
            dq_torch - dq_torch_fp32
    ).abs().max().item()
    if has_drab:
        assert (drab - drab_torch_fp32).abs().max().item() <= 5 * (
                drab_torch - drab_torch_fp32
        ).abs().max().item()

    return -1, -1   # fwd_time, bwd_time


# mask为下三角矩阵
@pytest.mark.parametrize("batch_size", [4, 8, 32])
@pytest.mark.parametrize("heads", [2, 3, 4])
@pytest.mark.parametrize(
    "max_seq_len_q, max_seq_len_k, is_delta_q",
    [
        (32, 32, False),
        (99, 99, False),
        (256, 256, False),
        (367, 367, False),
        (1024, 1024, False),
        (2416, 2416, False),
        (3400, 3400, False),
    ],
)
@pytest.mark.parametrize("max_context_len", [0])
@pytest.mark.parametrize(
    "max_target_len, target_group_size",
    [(0, 1)],
)
@pytest.mark.parametrize("window_size", [(-1, 0)])
@pytest.mark.parametrize(
    "attn_dim, hidden_dim",
    [
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 256),
    ],
)  # attn_dim & hidden_dim cannot exceed 256
@pytest.mark.parametrize(
    "has_rab, has_drab, heads_rab",
    [
        (False, False, None),
        (True, False, None),  # None is heads_rab=heads
        (True, True, None),
    ],
)
@pytest.mark.parametrize("run_benchmark", [rb])
@pytest.mark.parametrize("dtype", [torch.bfloat16])  # torch.float16
@pytest.mark.parametrize("full_batch", [True, False])
@pytest.mark.parametrize("alpha", [1.0, 1024])
# @pytest.mark.parametrize("batch_size", [2])
# @pytest.mark.parametrize("heads", [2])
# @pytest.mark.parametrize(
#     "max_seq_len_q, max_seq_len_k, is_delta_q",
#     [
#         (256, 256, False),
#     ],
# )
# @pytest.mark.parametrize("max_context_len", [0])
# @pytest.mark.parametrize(
#     "max_target_len, target_group_size",
#     [(0, 1)],
# )
# @pytest.mark.parametrize("window_size", [(-1, 0)])
# @pytest.mark.parametrize(
#     "attn_dim, hidden_dim",
#     [
#         (32, 32),
#     ],
# )  # attn_dim & hidden_dim cannot exceed 256
# @pytest.mark.parametrize(
#     "has_rab, has_drab, heads_rab",
#     [
#         (False, False, None),
#     ],
# )
# @pytest.mark.parametrize("run_benchmark", [None])
# @pytest.mark.parametrize("dtype", [torch.bfloat16])  # torch.float16
# @pytest.mark.parametrize("full_batch", [True])
# @pytest.mark.parametrize("alpha", [1.0])
def test_hstu_lower_triangular_mask(
        batch_size,
        heads,
        heads_rab,
        max_seq_len_q,
        max_seq_len_k,
        max_context_len,
        max_target_len,
        target_group_size,
        attn_dim,
        hidden_dim,
        alpha,
        has_rab,
        has_drab,
        window_size,
        run_benchmark,
        dtype,
        full_batch,
        is_delta_q,
):
    fwd_time, bwd_time = fused_attn(
        batch_size,
        heads,
        heads_rab,
        max_seq_len_q,
        max_seq_len_k,
        max_context_len,
        max_target_len,
        target_group_size,
        attn_dim,
        hidden_dim,
        alpha,
        has_rab,
        has_drab,
        window_size,
        run_benchmark,
        dtype,
        full_batch,
        is_delta_q,
    )

    info = {
        "Op_type": "hstu-nv" if run_benchmark == 0 else "hstu-NoOp" if run_benchmark == 1 else "hstu-npu",
        "window_size": str(window_size),
        "max_context_len": max_context_len,
        "max_target_len": max_target_len,
        "target_group_size": target_group_size,
        "batch_size": batch_size,
        "max_seq_len_q": max_seq_len_q,
        "max_seq_len_k": max_seq_len_k,
        "is_delta_q": is_delta_q,
        "dtype": str(dtype),
        "is_rab": has_rab,
        "num_heads": heads,
        "attn_dim": attn_dim,
        "hidden_dim": hidden_dim,
        "alpha": alpha,
        "fwd_time(us)": fwd_time,
        "bwd_time(us)": bwd_time,
    }


    result_df = pd.DataFrame([info])
    if run_benchmark == 0:
        hstu_name = 'gpu'
    elif run_benchmark == 1:
        hstu_name = 'torch'
    elif run_benchmark == 2:
        hstu_name = 'npu'
    else:
        pass

    file_name = f'result_{hstu_name}_lower_tri_profiler.csv'
    if not os.path.exists(file_name):
        result_df.to_csv(file_name, index=False)
    else:
        old_df = pd.read_csv(file_name)
        # 将新数据追加到现有数据中
        new_df = pd.concat([old_df, result_df], ignore_index=True)
        new_df.to_csv(file_name, index=False)



# mask为自定义矩阵矩阵
@pytest.mark.parametrize("batch_size", [4, 8, 32])
@pytest.mark.parametrize("heads", [2, 3, 4])
@pytest.mark.parametrize(
    "max_seq_len_q, max_seq_len_k, is_delta_q",
    [
        (32, 32, False),
        (99, 99, False),
        (256, 256, False),
        (367, 367, False),
        (1024, 1024, False),
    ],
)
@pytest.mark.parametrize("max_context_len", [11, 99, 333])
@pytest.mark.parametrize(
    "max_target_len, window_size, target_group_size",
    [
        (0, (-1, 0), 1),    # 下三角+context
        (0, (111, 11), 1),  # local mask
        (111, (-1, 0), 11), # target mask
    ],
)
@pytest.mark.parametrize(
    "attn_dim, hidden_dim",
    [
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 256),
    ],
)  # attn_dim & hidden_dim cannot exceed 256
@pytest.mark.parametrize(
    "has_rab, has_drab, heads_rab",
    [
        (False, False, None),
        (True, False, None),  # None is heads_rab=heads
        (True, True, None),
    ],
)
@pytest.mark.parametrize("run_benchmark", [rb])
@pytest.mark.parametrize("dtype", [torch.bfloat16])  # torch.float16
@pytest.mark.parametrize("full_batch", [True, False])
@pytest.mark.parametrize("alpha", [1.0, 1024])
def test_hstu_custom_mask(
        batch_size: int,
        heads: int,
        heads_rab: Optional[int],
        max_seq_len_q: int,
        max_seq_len_k: int,
        max_context_len: int,
        max_target_len: int,
        target_group_size: int,
        attn_dim: int,
        hidden_dim: int,
        alpha: float,
        has_rab: bool,
        has_drab: bool,
        window_size: Tuple[int, int],
        run_benchmark: Optional[int],
        dtype: torch.dtype,
        full_batch: bool,
        is_delta_q: bool,
):
    if run_benchmark == 0:
        torch.cuda.empty_cache()

    fwd_time, bwd_time = fused_attn(
        batch_size,
        heads,
        heads_rab,
        max_seq_len_q,
        max_seq_len_k,
        max_context_len,
        max_target_len,
        target_group_size,
        attn_dim,
        hidden_dim,
        alpha,
        has_rab,
        has_drab,
        window_size,
        run_benchmark,
        dtype,
        full_batch,
        is_delta_q,
    )

    info = {
        "Op_type": "hstu-nv" if run_benchmark == 0 else "hstu-NoOp" if run_benchmark == 1 else "hstu-npu",
        "window_size": str(window_size),
        "max_context_len": max_context_len,
        "max_target_len": max_target_len,
        "target_group_size": target_group_size,
        "batch_size": batch_size,
        "max_seq_len_q": max_seq_len_q,
        "max_seq_len_k": max_seq_len_k,
        "is_delta_q": is_delta_q,
        "dtype": str(dtype),
        "is_rab": has_rab,
        "num_heads": heads,
        "attn_dim": attn_dim,
        "hidden_dim": hidden_dim,
        "alpha": alpha,
        "fwd_time(us)": fwd_time,
        "bwd_time(us)": bwd_time,
    }

    result_df = pd.DataFrame([info])

    if run_benchmark == 0:
        hstu_name = 'gpu'
    elif run_benchmark == 1:
        hstu_name = 'torch'
    elif run_benchmark == 2:
        hstu_name = 'npu'
    else:
        pass

    file_name = f'result_{hstu_name}_custom_profiler.csv'
    if not os.path.exists(file_name):
        result_df.to_csv(file_name, index=False)
    else:
        old_df = pd.read_csv(file_name)
        # 将新数据追加到现有数据中
        new_df = pd.concat([old_df, result_df], ignore_index=True)
        new_df.to_csv(file_name, index=False)


# 测试用例按顺序说明：
# 1、MT shape；2、benchmark 02shape；3、benchmark 03shape；4、JD shape
@pytest.mark.parametrize(
    "batch_size, heads, max_seq_len_q, max_seq_len_k, is_delta_q, max_context_len, max_target_len, target_group_size, \
     window_size, attn_dim, hidden_dim, has_rab, has_drab, heads_rab, run_benchmark, dtype, full_batch, alpha, tag",
    [
    (
        8, 3, 0, 0, False, 1991, 425, 1,
         (-1,0), 256, 256, False, False, None, rb, torch.bfloat16, True, 1.0, "MT"
    ),
    (
        4, 4, 16384, 16384, False, 0, 0, 1,
        (-1,0), 128, 128, False, False, None, rb, torch.bfloat16, True, 1.0, "benchmark-02shape"
    ),
    (
        32, 4, 1024, 1024, False, 0, 0, 1,
        (-1,0), 128, 128, False, False, None, rb, torch.bfloat16, True, 1.0, "benchmark-03shape"
    ),
    (
        24, 4, 2316, 2316, False, 0, 0, 1,
        (-1,0), 128, 128, False, False, None, rb, torch.bfloat16, True, 1.0, "JD"
    ),
    ]
)
def test_hstu_customer_shape(
        batch_size: int,
        heads: int,
        heads_rab: Optional[int],
        max_seq_len_q: int,
        max_seq_len_k: int,
        max_context_len: int,
        max_target_len: int,
        target_group_size: int,
        attn_dim: int,
        hidden_dim: int,
        alpha: float,
        has_rab: bool,
        has_drab: bool,
        window_size: Tuple[int, int],
        run_benchmark: Optional[int],
        dtype: torch.dtype,
        full_batch: bool,
        is_delta_q: bool,
        tag: str,
):
    if run_benchmark == 0:
        torch.cuda.empty_cache()

    fwd_time, bwd_time = fused_attn(
        batch_size,
        heads,
        heads_rab,
        max_seq_len_q,
        max_seq_len_k,
        max_context_len,
        max_target_len,
        target_group_size,
        attn_dim,
        hidden_dim,
        alpha,
        has_rab,
        has_drab,
        window_size,
        run_benchmark,
        dtype,
        full_batch,
        is_delta_q,
    )

    info = {
        "Op_type": "hstu-nv" if run_benchmark == 0 else "hstu-NoOp" if run_benchmark == 1 else "hstu-npu",
        "window_size": str(window_size),
        "max_context_len": max_context_len,
        "max_target_len": max_target_len,
        "target_group_size": target_group_size,
        "batch_size": batch_size,
        "max_seq_len_q": max_seq_len_q,
        "max_seq_len_k": max_seq_len_k,
        "is_delta_q": is_delta_q,
        "dtype": str(dtype),
        "is_rab": has_rab,
        "num_heads": heads,
        "attn_dim": attn_dim,
        "hidden_dim": hidden_dim,
        "alpha": alpha,
        "fwd_time(us)": fwd_time,
        "bwd_time(us)": bwd_time,
        "tag": tag,
    }

    result_df = pd.DataFrame([info])

    if run_benchmark == 0:
        hstu_name = 'gpu'
    elif run_benchmark == 1:
        hstu_name = 'torch'
    elif run_benchmark == 2:
        hstu_name = 'npu'
    else:
        pass

    file_name = f'result_{hstu_name}_customer.csv'
    if not os.path.exists(file_name):
        result_df.to_csv(file_name, index=False)
    else:
        old_df = pd.read_csv(file_name)
        # 将新数据追加到现有数据中
        new_df = pd.concat([old_df, result_df], ignore_index=True)
        new_df.to_csv(file_name, index=False)



