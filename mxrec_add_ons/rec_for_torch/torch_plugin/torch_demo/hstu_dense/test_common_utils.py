import sysconfig
import numpy as np
import pytest
import torch
import torch.nn.functional as F

device_id: int = 0
mask_tril: int = 0
mask_triu: int = 1
mask_none: int = 2
mask_custom: int = 3

def init():
    torch.npu.config.allow_internal_format = False
    torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

def get_chip():
    return False


def skip_seq_len(seq_len):
    block_len = 128
    if get_chip() and seq_len % block_len:
        return True
    return False

def allclose(tensor, other, atol, ratio):
    assert tensor.shape == other.shape
    diff = (torch.abs(tensor - other) > atol)
    diff_count = torch.sum(diff)
    return diff_count / tensor.numel() < ratio
