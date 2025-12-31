#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
# Copyright c) 2025 NVIDIA CORPORATION AFFILIATES. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from typing import Optional, Tuple

import random
import pytest
import torch
import torch.nn.functional as F
import numpy as np
from einops import rearrange

from test_common_utils import allclose, MaskType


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
        dtype=unpadded_input.dtype
    )
    output[indices] = unpadded_input
    return rearrange(output, "(b s) ... -> b s ...", b=batch)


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
        dtype=unpadded_input.dtype
    )
    output[indices] = unpadded_input
    return rearrange(output, "(b s) ... -> b s ...", b=batch)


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
        output.append(padded_input[i, act_seqlen_k - act_seqlen_q: act_seqlen_k, :])
    return torch.cat(output, dim=0)


def generate_attn_mask(batch_size, num_heads, max_seq_len, max_seq_len_k, dtype,
                       seqlen, kvdata_seqlen, num_candidates):
    """生成 attention mask

    Args:
        kvdata_seqlen: 每个 batch 的 kv cache 历史长度 (不包含 candidates)
    """
    mask = torch.zeros(
            (batch_size, num_heads, max_seq_len, max_seq_len_k),
            dtype=dtype,
            device=torch.npu.current_device(),
        )
    for seq_idx in range(batch_size):
        qlen = seqlen[seq_idx].item()
        cachelen = kvdata_seqlen[seq_idx].item()  # 直接使用 kvdata_seqlen
        num_cand = num_candidates[seq_idx].item()
        seq_mask = torch.cat(
            [
                torch.tril(
                    torch.ones((qlen, cachelen), dtype=torch.int32),
                    diagonal=cachelen + num_cand - qlen,
                ),
                torch.cat(
                    [
                        torch.zeros((qlen - num_cand, num_cand), dtype=torch.int32),
                        torch.eye(num_cand, dtype=torch.int32),
                    ],
                    dim=0,
                ),
            ],
            dim=1,
        )
        mask[seq_idx, :, :qlen, : cachelen + num_cand].copy_(seq_mask.type(dtype))
    return mask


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
    upcast: bool = True,
    is_delta_q: bool = False,
    alpha: float = 1.0,
):
    B: int = q_offsets.size(0) - 1
    if is_delta_q:
        padded_q = pad_input_delta_q(q, q_offsets, k_offsets, B, seqlen_k)
    else:
        padded_q = pad_input(q, q_offsets, B, seqlen_q)
    padded_k = pad_input(k, k_offsets, B, seqlen_k)
    padded_v = pad_input(v, k_offsets, B, seqlen_k)

    padded_q = padded_q.view(B, seqlen_q, num_heads, attention_dim)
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
        ext_invalid_attn_mask = torch.zeros_like(masked_qk_attn)
        d0, d1, d2, d3 = invalid_attn_mask.shape
        d1 = masked_qk_attn.shape[1]
        ext_invalid_attn_mask[:d0, :d1, :d2, :d3].copy_(
            invalid_attn_mask.type(masked_qk_attn.dtype)[:, :, :, :]
        )
        masked_qk_attn = masked_qk_attn * ext_invalid_attn_mask[:, :, :, :]

    attn_output = torch.einsum(
        "bhnm,bmhd->bnhd",
        masked_qk_attn,
        padded_v,
    )

    attn_output = attn_output.reshape(B, seqlen_q, num_heads * linear_dim)
    if is_delta_q:
        attn_output = unpad_input_delta_q(
            attn_output, q_offsets, k_offsets, B, seqlen_k
        )
    else:
        attn_output = unpad_input(attn_output, q_offsets)
    attn_output = attn_output.reshape(-1, num_heads * linear_dim)

    return attn_output


def _hstu_paged_kv_attention(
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
    num_targets: torch.Tensor,
    invalid_attn_mask: torch.Tensor,
    upcast: bool = True,
    kv_cache: torch.Tensor = None,
    page_ids_2d: torch.Tensor = None,  # 2D [Batch, MaxBlocks]
    kvdata_seqlen: torch.Tensor = None,  # 每个 batch 的历史长度
    page_size: int = 32,
    alpha: float = 1.0,
):
    """Golden implementation for paged attention with 2D block table"""
    batch_size = page_ids_2d.shape[0]
    k_con = torch.empty((0, num_heads, attention_dim), device=k.device, dtype=k.dtype)
    v_con = torch.empty((0, num_heads, attention_dim), device=v.device, dtype=v.dtype)

    for i in range(batch_size):
        hist_len = kvdata_seqlen[i].item()
        num_pages = (hist_len + page_size - 1) // page_size
        last_page_len = hist_len - (num_pages - 1) * page_size if hist_len > 0 else 0
        new_history_len = q_offsets[i + 1] - q_offsets[i] - num_targets[i]

        # 从 kv_cache 中读取历史数据
        for j in range(num_pages - 1):
            page_id = page_ids_2d[i, j].item()
            if page_id >= 0:
                k_con = torch.cat(
                    (k_con, kv_cache[page_id, 0, :, :, :]), dim=0
                )
                v_con = torch.cat(
                    (v_con, kv_cache[page_id, 1, :, :, :]), dim=0
                )

        # 最后一页
        if num_pages > 0 and last_page_len > 0:
            last_page_id = page_ids_2d[i, num_pages - 1].item()
            if last_page_id >= 0:
                k_con = torch.cat(
                    (k_con, kv_cache[last_page_id, 0, :last_page_len, :, :]), dim=0
                )
                v_con = torch.cat(
                    (v_con, kv_cache[last_page_id, 1, :last_page_len, :, :]), dim=0
                )

        # 添加当前 candidates
        k_con = torch.cat(
            (k_con, k[(q_offsets[i] + new_history_len): q_offsets[i + 1], :, :]), dim=0
        )
        v_con = torch.cat(
            (v_con, v[(q_offsets[i] + new_history_len): q_offsets[i + 1], :, :]), dim=0
        )

    return _hstu_attention_maybe_from_cache(
        num_heads=num_heads,
        attention_dim=attention_dim,
        linear_dim=linear_dim,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        q=q,
        k=k_con,
        v=v_con,
        q_offsets=q_offsets,
        k_offsets=k_offsets,
        rab=None,
        invalid_attn_mask=invalid_attn_mask,
        upcast=upcast,
        is_delta_q=False,
        alpha=alpha,
    )


def get_offsets_from_lengths(lengths):
    offsets = torch.zeros(
        (lengths.shape[0] + 1,), dtype=lengths.dtype, device=lengths.device
    )
    torch.cumsum(lengths, 0, out=offsets[1:])
    return offsets


def generate_kvdata_testcase(
    max_seq_len: int, batch_size: int, num_heads: int, head_dim: int, is_prev_hist: bool = False
):
    min_seq_len = min(1, max_seq_len // 2)
    new_hist_lens = torch.randint(
        min_seq_len, max_seq_len + 1, (batch_size,), dtype=torch.int32
    )
    prev_lengths = torch.randint(
            1, max_seq_len + 1, (batch_size,), dtype=torch.int32
        ) * int(is_prev_hist)

    lengths = new_hist_lens + prev_lengths
    num_tokens = torch.sum(lengths).item()
    values = torch.randn(
        (2, num_tokens, num_heads, head_dim),
        dtype=torch.bfloat16,
        device=torch.npu.current_device(),
    ).uniform_(-1, 1)
    return (values, new_hist_lens, lengths)


def setup_kvcache_testcase_2d(
    page_size: int,
    kvcache_num_heads: int,
    kvcache_head_dim: int,
    kvcache_dtype: torch.dtype,
    new_history_kv_data: torch.Tensor,  # [2, num_tokens, num_heads, head_dim]
    new_history_kv_lengths: torch.Tensor,
    kvcache_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """设置 KV cache 并返回 2D block table

    Returns:
        kvcache_table: [total_page_num, 2, page_size, num_head, head_dim]
        page_ids_2d: [batch_size, max_blocks] - 2D block table, -1 表示无效
    """
    batch_size = new_history_kv_lengths.shape[0]
    new_history_kv_length_offsets = get_offsets_from_lengths(new_history_kv_lengths)

    # 计算每个 batch 需要的 page 数量
    num_pages_per_batch = []
    for seq_idx in range(batch_size):
        hist_len = new_history_kv_lengths[seq_idx].item()
        num_pages = (hist_len + page_size - 1) // page_size if hist_len > 0 else 0
        num_pages_per_batch.append(num_pages)

    max_blocks = max(num_pages_per_batch) if num_pages_per_batch else 1
    total_pages = sum(num_pages_per_batch)

    print(f"[TEST] batch_size={batch_size}, max_blocks={max_blocks}, total_pages={total_pages}")
    print(f"[TEST] num_pages_per_batch={num_pages_per_batch}")
    print(f"[TEST] new_history_kv_lengths={new_history_kv_lengths.tolist()}")

    if kvcache_table is None:
        kvcache_table = torch.zeros(
            (max(total_pages, 1), 2, page_size, kvcache_num_heads, kvcache_head_dim),
            dtype=kvcache_dtype,
            device=torch.npu.current_device(),
        )

    # 创建 2D block table，用 -1 填充无效位置
    page_ids_2d = torch.full(
        (batch_size, max_blocks), -1, dtype=torch.int64, device=torch.npu.current_device()
    )

    acc_num_pages = 0
    for seq_idx in range(batch_size):
        new_history_length = new_history_kv_lengths[seq_idx].item()
        if new_history_length == 0:
            continue

        user_kv_data = new_history_kv_data[
            :,
            new_history_kv_length_offsets[seq_idx]: new_history_kv_length_offsets[seq_idx + 1],
            ...,
        ]

        # Allocation
        num_pages = num_pages_per_batch[seq_idx]
        page_ids = list(range(acc_num_pages, acc_num_pages + num_pages))

        # 填充 2D block table
        for j, page_id in enumerate(page_ids):
            page_ids_2d[seq_idx, j] = page_id

        acc_num_pages += num_pages

        # Copy data
        last_page_size = new_history_length % page_size
        for page_idx in range(0, (new_history_length - last_page_size) // page_size):
            page_id = page_ids[page_idx]
            token_begin = page_idx * page_size
            token_end = (page_idx + 1) * page_size
            kvcache_table[page_id, ...].copy_(
                user_kv_data[:, token_begin:token_end, ...], non_blocking=True
            )
        if last_page_size > 0:
            page_idx = (new_history_length - last_page_size) // page_size
            page_id = page_ids[page_idx]
            token_begin = page_idx * page_size
            token_end = token_begin + last_page_size
            kvcache_table[page_id, ...] *= 0.0
            kvcache_table[page_id, :, :last_page_size, ...].copy_(
                user_kv_data[:, token_begin:token_end, ...], non_blocking=True
            )

    torch.npu.synchronize()

    print(f"[TEST] page_ids_2d shape={page_ids_2d.shape}, device={page_ids_2d.device}")
    print(f"[TEST] page_ids_2d=\n{page_ids_2d}")

    return kvcache_table, page_ids_2d


@pytest.mark.parametrize("batch_size", [32])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize(
    "case_name,max_new_history_seqlen,max_num_candidates",
    [
        pytest.param("tiny_100_0",    100,   0,  id="seq_tiny"),
        #pytest.param("short_200_25",  200,  25,  id="seq_short"),
        #pytest.param("medium_750_80", 750,  80,  id="seq_medium"),
        #pytest.param("long_2048_300", 2048, 300, id="seq_long"),
    ],
)
@pytest.mark.parametrize("num_heads", [8])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("page_size", [32])
@pytest.mark.parametrize("is_prev_hist", [True])
def test_paged_hstu_attn_kernel(
    batch_size,
    dtype,
    max_new_history_seqlen,
    max_num_candidates,
    num_heads,
    head_dim,
    page_size,
    is_prev_hist,
    case_name,
    seq_case,      # fixture from conftest.py
    hstu_seed,     # fixture from conftest.py
    hstu_accuracy, # fixture from conftest.py
):

    # ------------ 1) 先根據 --seq-case 決定要不要跑這個 case -----------
    # seq_case: "short" / "long" / "all"
    if seq_case != "all" and case_name != seq_case:
        pytest.skip(f"seq_case={seq_case}, skip case {case_name}")

    # ------------ 2) 固定 seed（CPU / numpy / Python / NPU）------------
    random.seed(hstu_seed)
    np.random.seed(hstu_seed)
    torch.manual_seed(hstu_seed)
    if hasattr(torch, "npu") and hasattr(torch.npu, "manual_seed"):
        torch.npu.manual_seed(hstu_seed)

    # =========== Original test kv_data, mask, 呼叫 op 等）==============

    device = torch.npu.current_device()

    max_seq_len = max_new_history_seqlen + max_num_candidates
    max_kvcache_history_seqlen = max_new_history_seqlen

    # (values, new_hist_lens, lengths)
    kv_data, new_hist_lens, kvdata_seqlen = generate_kvdata_testcase(
        max_kvcache_history_seqlen, batch_size, num_heads, head_dim, is_prev_hist=is_prev_hist
    )

    # 使用新的 2D block table 设置函数
    kvcache_table, page_ids_2d = setup_kvcache_testcase_2d(
        page_size, num_heads, head_dim, dtype, kv_data, kvdata_seqlen, None
    )

    if max_num_candidates > 0:
        num_candidates = torch.randint(
            1, max_num_candidates + 1, (batch_size,), dtype=torch.int32
        )
    else:
        num_candidates = torch.zeros((batch_size,), dtype=torch.int32)
    num_candidates_offsets = get_offsets_from_lengths(num_candidates)

    kvdata_seqlen_offsets = get_offsets_from_lengths(kvdata_seqlen)
    seqlen = new_hist_lens + num_candidates
    seqlen_offsets = get_offsets_from_lengths(seqlen)
    num_tokens = seqlen_offsets[-1].item()

    query = torch.randn(
        (num_tokens, num_heads, head_dim), dtype=dtype, device=device
    ).uniform_(-1, 1)
    key = torch.randn(
        (num_tokens, num_heads, head_dim), dtype=dtype, device=device
    ).uniform_(-1, 1)
    value = torch.randn(
        (num_tokens, num_heads, head_dim), dtype=dtype, device=device
    ).uniform_(-1, 1)

    max_kvdata_len = kvdata_seqlen.max().item()
    max_target_len = num_candidates.max().item()
    torch.npu.synchronize()
    seqlen_k = num_candidates.npu() + kvdata_seqlen.npu()
    seqlen_offsets_k = get_offsets_from_lengths(seqlen_k)
    max_seq_len_q = int(seqlen.max())
    max_seq_len_k = int(seqlen_k.max())

    # generate attn mask - 使用新的接口
    mask = generate_attn_mask(batch_size, num_heads, max_seq_len_q, max_seq_len_k, dtype,
                              seqlen, kvdata_seqlen, num_candidates)

    print(f"[TEST] Calling torch.ops.mxrec.hstu_paged...")
    print(f"[TEST] page_ids_2d shape={page_ids_2d.shape}, dtype={page_ids_2d.dtype}")

    # ------------ 3) RUN custom OP on NPU first  ------------------------
    # 新接口：不再传入 page_offsets 和 last_page_len，只传入 2D page_ids
    torch.npu.synchronize()
    attn_out_custom = torch.ops.mxrec.hstu_paged(
        q=query,
        k=key,
        v=value,
        kv_cache=kvcache_table.npu(),
        mask=mask.npu(),
        attn_bias=None,
        mask_type=MaskType.CUSTOM,
        max_seq_len=max_seq_len_q,
        max_seq_len_k=max_seq_len_k,
        silu_scale=1.0 / max_seq_len_q,
        alpha=1.0 / (head_dim ** 0.5),
        target_group_size=1,
        seq_offset=seqlen_offsets.npu().to(torch.int64),
        seq_offset_k=seqlen_offsets_k.npu().to(torch.int64),
        seq_offset_t=num_candidates_offsets.npu().to(torch.int64),
        page_ids=page_ids_2d,  # 2D [Batch, MaxBlocks]
        num_target=num_candidates.npu().to(torch.int64),
    )
    torch.npu.synchronize()

    print(f"[TEST] Custom OP completed, output shape={attn_out_custom.shape}")

    # ------------ 4) 如果沒開 --hstu-accuracy，就當成功跑完就好 -----------
    if not hstu_accuracy:
        return

    # ------------ 5) 開了 --hstu-accuracy 時才算 golden + 比較 ------------
    attn_out_golden = _hstu_paged_kv_attention(
        num_heads=num_heads,
        attention_dim=head_dim,
        linear_dim=head_dim,
        seqlen_q=max_seq_len_q,
        seqlen_k=max_seq_len_k,
        q=query,
        k=key,
        v=value,
        q_offsets=seqlen_offsets.npu(),
        k_offsets=seqlen_offsets_k.npu(),
        num_targets=num_candidates.npu(),
        invalid_attn_mask=mask.npu(),
        upcast=False,
        kv_cache=kvcache_table,
        page_ids_2d=page_ids_2d,
        kvdata_seqlen=kvdata_seqlen,
        page_size=page_size,
        alpha=1.0 / (head_dim ** 0.5),
    )
    attn_out_golden = attn_out_golden.view(-1, num_heads, head_dim)
    output = attn_out_custom.cpu()
    golden = attn_out_golden.cpu()
    if dtype == torch.bfloat16:
        res = allclose(output, golden, 1e-2, 1e-2)
    elif dtype == torch.float16:
        res = allclose(output, golden, 1e-3, 1e-3)
    else:
        res = allclose(output, golden, 1e-4, 1e-4)
    assert res


if __name__ == "__main__":
    test_paged_hstu_attn_kernel(batch_size=1,
                                dtype=torch.float16,
                                max_new_history_seqlen=32,
                                max_num_candidates=1,
                                num_heads=1,
                                head_dim=16,
                                page_size=32,
                                is_prev_hist=True)
