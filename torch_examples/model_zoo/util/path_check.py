#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co.,Ltd. 2025. All rights reserved.

from pathlib import Path

MAX_PATH_LENGTH = 1024


def check_input_path_valid(path: str):
    if not path or not isinstance(path, str):
        raise TypeError(f"Input path '{path}' is not valid str")
    if len(path) > MAX_PATH_LENGTH:
        raise ValueError(f"Input path '{path[: MAX_PATH_LENGTH]}' length over limit")
    if ".." in path:
        raise ValueError(f"theres are illegal characters in path '{path}'")
    # link file check
    if Path(path).resolve() != Path(path).absolute():
        raise ValueError(f"Input path '{path}' is not valid")
