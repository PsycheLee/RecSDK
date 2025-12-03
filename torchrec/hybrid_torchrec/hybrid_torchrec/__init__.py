#!/usr/bin/env python3
# Copyright (c) Huawei Platforms, Inc. and affiliates.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import os
import sysconfig
import torch

import torchrec

from hybrid_torchrec.modules.hash_embedding import HashEmbeddingCollection, EmbeddingConfig
from hybrid_torchrec.modules.hash_embeddingbag import HashEmbeddingBagCollection, HashEmbeddingBagConfig, \
    HybridHashTable


# check if is torchrec 1.2.0 version
IS_TORCH_REC_120 = str(torchrec.__version__).startswith("1.2.0")

if os.path.exists(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so"):
    torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")
else:
    raise RuntimeError("libfbgemm_npu_api.so is not exist")