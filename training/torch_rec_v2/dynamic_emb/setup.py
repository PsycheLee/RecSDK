#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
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
from pathlib import Path
from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11
import sys
import os

import platform
system = platform.system().lower()

def get_all_source_files(source_dir, extensions = ('.cpp', '.cc', '.cxx', '.c')):
    """递归获取目录下所有指定扩展名的源文件"""
    source_dir = Path(source_dir)
    source_files = []

    for ext in extensions:
        source_files.extend(source_dir.rglob(f"*{ext}"))

    # 转换为字符串路径并排序（为了可重复性）
    return sorted([str(file) for file in source_files])

# 使用示例
current_dir = Path(__file__).parent.resolve()
source_directory = current_dir / "csrc"

library_name = "dynamic_emb"

package = find_packages(exclude=("tests*", "*test"))

# 检查是否启用覆盖率分析
ENABLE_COVERAGE = os.getenv('ENABLE_COVERAGE', '0').lower() in ('1', 'true', 'yes', 'on')

# 基础编译选项
extra_compile_args = []
extra_link_args = []

# 如果启用覆盖率分析，添加相应的编译选项
if ENABLE_COVERAGE:
    print("Building with coverage analysis enabled")
    extra_compile_args.extend(['-fprofile-arcs', '-ftest-coverage'])
    # extra_link_args.extend(['-lgcov', '--coverage'])
    if system == 'darwin':  # macOS
        # macOS上不需要链接gcov库，只需要--coverage选项
        print("Configuring coverage for macOS")
        extra_link_args.extend(['--coverage'])
    else:  # Linux等其他系统
        # Linux等系统需要链接gcov库
        print("Configuring coverage for Linux/Unix")
        extra_link_args.extend(['-lgcov', '--coverage'])

ext_modules = [
    Pybind11Extension(
        f"{library_name}_extensions",  # 与cpp中的模块名一致
        sources=get_all_source_files(source_directory),   # 递归遍历获取当前目录下的所有源文件
        include_dirs=[
            pybind11.get_include(),
            str(source_directory)
        ],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        language='c++'
    )
]

setup(
    name=library_name,
    ext_modules=ext_modules,
    packages=package,
    cmdclass={"build_ext": build_ext},
    zip_safe=False
)