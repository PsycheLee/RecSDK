# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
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
import collections
import os
import random
import time
import argparse
import json
from contextlib import nullcontext

import numpy as np

import torch._inductor.fx_passes.fuse_attention as fuse_attention
import functools
@functools.lru_cache(None)
def new_sfdp_init():
    return
fuse_attention._sfdp_init = new_sfdp_init

import torch
from tqdm import tqdm
from easydict import EasyDict as edict
from torch.fx import symbolic_trace

from utils.common import evaluate_model, save_json, Profiler
from utils.logger import logger
from utils.CapturingInterpreter import CapturingInterpreter, to_clean_cpu_tensor

def get_params():
    params = edict(
        {
            "data_dir": "",
            "num_epochs": 200,
            "device": "cpu",
            "mode": "train",
            "model_dir": "",
            "batch_size": 128,
            "learning_rate": 0.001,
            "embedding_size": 16,
            "field_size": 39,
            "extra_fields": 0
        }
    )
    return params


def nonegative_int(value, name):
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError(f"{name}: {value} must be positive")
    return ivalue


def range_int(value, min_val, max_val, name):
    if value < min_val or value > max_val:
        logger.error(f"value {value} min_val {min_val} max_val{max_val}")
        raise argparse.ArgumentTypeError(
            f"{name} must between {min_val} and {max_val}, but get {value}."
        )
    return value


def check_positive_range(pos_dict: dict, range_dict: dict):
    for key, val in pos_dict.items():
        nonegative_int(val, key)

    for key, val in range_dict.items():
        range_int(val[0], val[1], val[2], key)


def get_opts(argv, params):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="infer",
        choices=["train", "eval", "infer"],
        help="模型运行模型，支持train/eval/infer",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", choices=["cpu", "cuda", "npu"], help="指定训练设置，支持cpu/cuda/npu"
    )
    parser.add_argument("--device_id", type=int, default=0, help="指定设备id")
    parser.add_argument("--data_dir", type=str, default="", help="数据集路径")
    parser.add_argument("--model_dir", type=str, default="", help="模型ckpt路径")

    parser.add_argument("--train_size", type=int, default=33003326, help="训练数据集样本数")
    parser.add_argument("--valid_size", type=int, default=8250124, help="验证数据集样本数")
    parser.add_argument("--test_size", type=int, default=4587176, help="测试数据集样本数")

    parser.add_argument("--num_epochs", type=int, default=100, help="模型训练轮次")
    parser.add_argument("--batch_size", type=int, default=256, help="模型批处理大小")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="模型学习率大小")
    parser.add_argument("--embedding_size", type=int, default=16, help="embedding大小")
    parser.add_argument(
        "--profiling_mode", type=str, default="false", choices=["true", "false"], help="是否启用profiling"
    )
    parser.add_argument(
        "--compile", type=str, default="false", choices=["true", "false"], help="是否启用compile"
    )
    parser.add_argument("--profiling_path", type=str, default="./", help="profiling保存路径")
    args = parser.parse_args(argv[1:])

    positive_check_dict = {
        "device_id": args.device_id,
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "embedding_size": args.embedding_size,
    }

    range_check_dict = {
        "num_epochs": (args.num_epochs, 1, 1000),
        "batch_size": (args.batch_size, 1, 10000),
        "learning_rate": (args.learning_rate, 1e-8, 10),
        "embedding_size": (args.embedding_size, 4, 1024),
    }

    check_positive_range(positive_check_dict, range_check_dict)

    if not args.data_dir:
        raise argparse.ArgumentTypeError("The dataset path is not specified.")

    if not os.path.exists(args.data_dir):
        raise argparse.ArgumentTypeError(f"The dataset path {args.data_dir} does not exist.")

    params.update(vars(args))
    params.profiling_mode = params.profiling_mode == "true"
    params.compile = params.compile == "true"
    if args.device != "cpu":
        if args.device == "npu":
            import torch_npu
        params.device = f"{args.device}:{args.device_id}"

    return params


class ModelHandler:
    def __init__(self, params, model: torch.nn.Module, optimizer, train_loader, test_loader, val_loader) -> None:
        self.params = params
        logger.info(f"*********************compile:{params.compile}************************")
        if params.compile:
            self.model = torch.compile(model)
        else:
            self.model = model
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = model.loss
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.saved_dir = self.get_saved_path()

        if self.params.get("model_dir", ""):
            if os.path.exists(self.params.model_dir):
                try:
                    pth_path = os.path.join(self.saved_dir, "best_val.pth")
                    self.model.load_state_dict(torch.load(pth_path))
                    logger.info(f"load {pth_path} success !")
                except FileNotFoundError as e:
                    logger.info("no saved pth file found !")
            else:
                logger.info("model path not exist!")

        self.npu_experimental_config = None
        if "npu" in params.device:
            import torch_npu

            self.npu_experimental_config = torch_npu.profiler._ExperimentalConfig(
                export_type=[torch_npu.profiler.ExportType.Text],
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                l2_cache=False,
            )

    def get_saved_path(self):
        saved_path = None
        if self.params.get("model_dir", ""):
            saved_path = os.path.join(self.params["model_dir"], self.params.model)
            if not os.path.exists(saved_path):
                os.makedirs(saved_path, mode=0o750)
        return saved_path

    def trace_handler(self, p):
        profiling_output_dir = self.params.profiling_path
        if not os.path.exists(profiling_output_dir):
            os.makedirs(profiling_output_dir, mode=0o750)
        p.export_chrome_trace(os.path.join(profiling_output_dir, f"trace_{str(p.step_num)}.json"))

    def get_profiler(self):
        profiler = None
        if "npu" in self.params.device and self.params.profiling_mode:
            import torch_npu

            profiler = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(
                    wait=0, warmup=1, active=10, repeat=1, skip_first=100
                ),  # 与prof.step()配套使用
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(self.params.profiling_path),
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_modules=False,
                with_flops=False,
                experimental_config=self.npu_experimental_config,
            )
        elif "cuda" in self.params.device and self.params.profiling_mode:
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(
                    wait=0, warmup=1, active=10, repeat=1, skip_first=100
                ),  # 与prof.step()配套使用
                on_trace_ready=self.trace_handler,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_modules=False,
                with_flops=False,
            )
        else:
            profiler = nullcontext()
        return profiler

    def run_train_one_epoch(self, epoch):
        total_loss = 0
        idx = 0
        profiler = self.get_profiler()
        with profiler as prof:
            for inputs, labels in tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.params.num_epochs} - Train"):
                idx += 1
                # 前向传播
                outputs = self.model(inputs, "train")
                loss = self.loss_fn(outputs, labels)

                # 反向传播和优化
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                # 统计信息
                total_loss += loss.item()
                if ("cuda" in self.params.device or "npu" in self.params.device) and self.params.profiling_mode:
                    prof.step()
        return total_loss

    def eval(self, epoch=0):
        total_loss = 0
        self.model.eval()
        with torch.no_grad():
            idx = 0
            profiler = self.get_profiler()
            with profiler as prof:
                for inputs, labels in tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.params.num_epochs} - Val"):
                    outputs = self.model(inputs, "val")
                    loss = self.loss_fn(outputs, labels)
                    total_loss += loss.item()
                    if ("cuda" in self.params.device or "npu" in self.params.device) and self.params.profiling_mode:
                        prof.step()
                logger.info(idx)
        return total_loss

    def test(self, epoch=0):
        total_loss = 0
        self.model.eval()
        with torch.no_grad():
            idx = 0
            profiler = self.get_profiler()
            with profiler as prof:
                for inputs, labels in tqdm(self.test_loader, desc=f"Epoch {epoch+1}/{self.params.num_epochs} - Infer"):
                    outputs = self.model(inputs, "val")
                    loss = self.loss_fn(outputs, labels)
                    total_loss += loss.item()
                    if ("cuda" in self.params.device or "npu" in self.params.device) and self.params.profiling_mode:
                        prof.step()
                logger.info(idx)
        return total_loss

    def train(self):
        self.model.train()
        train_losses = []
        val_losses = []
        min_val_loss = 1e8
        saved_path = self.saved_dir

        for epoch in range(self.params.num_epochs):
            # 训练阶段
            self.model.train()
            running_loss = 0.0

            running_loss = self.run_train_one_epoch(epoch)

            train_loss = running_loss / (len(self.train_loader) * self.params.num_epochs)
            train_losses.append(train_loss)

            # 验证阶段
            val_running_loss = 0.0
            val_running_loss = self.eval(epoch)

            val_loss = val_running_loss / (len(self.val_loader) * self.params.num_epochs)
            if saved_path is not None and val_loss < min_val_loss:
                min_val_loss = val_loss
                file_path = os.path.join(saved_path, "best_val.pth")
                logger.info(f"saving checkpoint to {file_path}!")
                torch.save(self.model.state_dict(), file_path)

            val_losses.append(val_loss)

            # 打印统计信息
            logger.info(f"Epoch {epoch+1}/{self.params.num_epochs}")
            logger.info("-" * 50)

    def run(self):
        if self.params["mode"] == "train":
            self.train()
        elif self.params["mode"] == "eval":
            self.params["mode"] = "val"
            self.eval()
        elif self.params["mode"] == "infer":
            self.params["mode"] = "test"
            self.test()
