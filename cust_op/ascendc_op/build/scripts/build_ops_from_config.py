#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from glob import glob
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List


logging.getLogger().setLevel(logging.INFO)


# 默认跳过的目录（公共代码和 cmake 模板）
DEFAULT_SKIP_DIRS = {"cmake", "common"}


class Args:
    def __init__(self, argv: List[str]):
        if len(argv) != 4:
            raise ValueError(
                "Usage: build_ops_from_config.py <config_json> <ops_root> <output_dir>"
            )
        self.config_file = argv[1]
        self.ops_root = argv[2]
        self.output_dir = argv[3]


# 读取配置文件，验证 ops_build_maps 格式
def load_config(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "ops_build_maps" not in data:
        raise ValueError(f"Invalid config format in {path}")
    if not isinstance(data["ops_build_maps"], list):
        raise ValueError(f"'ops_build_maps' must be a list in {path}")
    return data["ops_build_maps"]


# 列出算子根目录下可参与编译的算子
def list_all_ops(root: Path) -> List[str]:
    skip = DEFAULT_SKIP_DIRS
    ops = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        if entry.name in skip or entry.name.startswith("."):
            continue
        ops.append(entry.name)
    return sorted(ops)


# 临时规避：在A5 CANN 包发布正式版后可删除该接口
# 在交替构建 910_95 与其他版本时，需要动态切换 run.sh 中 msopgen 的查找路径
# find /usr/local/Ascend/ <---> find /usr/local/
def _patch_msopgen_find(run_script: Path, build_sub_dir: str) -> str:
    # 默认 run.sh 中查找 Ascend 安装目录，但 910_95 版本需要更宽的 /usr/local/。
    ascend_pattern = "find /usr/local/Ascend/ -name msopgen"
    generic_pattern = "find /usr/local/ -name msopgen"
    desired_pattern = generic_pattern if build_sub_dir == "910_95" else ascend_pattern
    fallback_pattern = ascend_pattern if desired_pattern == generic_pattern else generic_pattern

    try:
        original_text = run_script.read_text(encoding="utf-8")
    except OSError:
        return ""

    if fallback_pattern not in original_text:
        return ""

    updated_text = original_text.replace(fallback_pattern, desired_pattern)
    run_script.write_text(updated_text, encoding="utf-8")
    logging.info("Updated msopgen lookup root to '%s' in %s", desired_pattern, run_script)
    return original_text


@dataclass(frozen=True)
class BuildOpTask:
    op_dir: Path
    op_name: str
    ai_core: str
    build_sub_dir: str
    run_suffix: str
    dest_dir: Path


# 调用单个算子的 run.sh，传入 ai_core 和 build_sub_dir，并收集 *.run 文件
def build_op(task: BuildOpTask):
    run_script = task.op_dir / "run.sh"
    if not run_script.exists():
        raise FileNotFoundError(f"{run_script} not found")

    logging.info("Building op '%s' for %s in %s", task.op_name, task.ai_core, task.op_dir)
    run_args = ["bash", str(run_script), task.ai_core]
    if task.build_sub_dir is not None:
        run_args.append(task.build_sub_dir)

    original_run_script = _patch_msopgen_find(run_script, task.build_sub_dir or "")
    try:
        subprocess.run(run_args, cwd=str(task.op_dir), check=True, shell=False)
    finally:
        if original_run_script:
            run_script.write_text(original_run_script, encoding="utf-8")

    generated_root = task.op_dir / task.op_name
    if not generated_root.exists():
        raise FileNotFoundError(f"Expected generated directory {generated_root} was not created.")
    run_files = glob(str(generated_root / "build_out" / "custom_opp*.run"))
    if not run_files:
        raise FileNotFoundError(f"No custom_opp*.run found under {generated_root}/build_out")
    if len(run_files) > 1:
        raise RuntimeError(f"Multiple run files found for {task.op_name}: {run_files}")
    src = Path(run_files[0])
    dest_name = f"mxrec_opp_{task.op_name}{task.run_suffix}.run"
    dest = task.dest_dir / dest_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    logging.info("Copied %s -> %s", src, dest)


# 主调度：按配置选择算子并触发构建
def build_from_config(args: Args):
    config_path = Path(args.config_file).resolve()
    ops_root = Path(args.ops_root).resolve()
    output_dir = Path(args.output_dir).resolve()

    build_maps = load_config(config_path)
    all_ops_cache = list_all_ops(ops_root)
    allowed_ops = set(all_ops_cache)

    for build_cfg in build_maps:
        ai_core = build_cfg.get("ai_core")
        if not ai_core:
            raise ValueError(f"'ai_core' missing in config entry {build_cfg}")
        suffix = build_cfg.get("run_file_suffix", "")
        build_all = bool(build_cfg.get("build_all"))
        build_sub_dir = build_cfg.get("build_sub_dir", "")

        if build_all:
            op_list = all_ops_cache
        else:
            op_list = build_cfg.get("ops_list") or []
        if not op_list:
            logging.warning("No ops specified for %s, skipping.", ai_core)
            continue

        for op_name in op_list:
            # 确保算子在已知路径下
            if op_name not in allowed_ops:
                raise ValueError(f"[ERROR] Op '{op_name}' is not a valid directory under {ops_root}")
            op_dir = ops_root / op_name
            if not op_dir.exists():
                raise RuntimeError(f"[ERROR] Op directory {op_dir} not found, skipping.")

            try:
                build_op(
                    BuildOpTask(
                        op_dir=op_dir, op_name=op_name,
                        ai_core=ai_core, build_sub_dir=build_sub_dir,
                        run_suffix=suffix, dest_dir=output_dir,
                    )
                )
            except subprocess.CalledProcessError as exc:
                logging.error("Build failed for %s (%s). Return code: %s", op_name, ai_core, exc.returncode)
                raise


def main():
    try:
        args = Args(sys.argv)
        build_from_config(args)
    except Exception as exc:
        logging.exception("Fatal error during op build execution: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
