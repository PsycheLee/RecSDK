#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import shutil
from pathlib import Path

# ================== 配置路径 ==================
CONFIG_FILE = "config.json"
MODELS_DIR = Path("models")

# 确保 models 目录存在
MODELS_DIR.mkdir(exist_ok=True)

def read_config(config_path: Path) -> dict:
    """读取 config.json 并返回配置字典"""
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件未找到: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    return config

def download_and_install(config: dict, repo_url: str, target_dir: Path, commit_id: str, patch_path: str) -> bool:
    if target_dir.exists():
        print(f"目标目录已存在：{target_dir}")
        return True
    
    print(f"正在克隆仓库: {repo_url}")
    try:
        result = subprocess.run(
            ["git", "clone", repo_url, str(target_dir)],
            capture_output=True,
            text=True,
            check=True  # 如果失败会抛出异常
        )
        result = subprocess.run(
            ["git", "checkout", commit_id],
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            check=True  # 如果失败会抛出异常
        )
        print(f"克隆成功！保存在: {target_dir}")
    except subprocess.CalledProcessError as e:
        print(f"克隆失败！错误信息：\n{e.stderr}")
        return False
    except Exception as e:
        print(f"未知错误：{e}")
        return False

    # 检查并应用补丁    
    if patch_path:
        patch_file = Path.absolute(Path(patch_path))
        print(f"lrh_debug {patch_file}")
        os.system("pwd")
        if not apply_patch(patch_file, target_dir):
            return False
    else:
        print("未指定补丁路径，跳过补丁步骤。")
    
    if not install_depend(config, target_dir):
        print("环境配置失败")
        return
    return True

def apply_patch(patch_path: Path, target_dir: Path) -> bool:
    """使用 git apply 打补丁"""
    if not patch_path.exists():
        print(f"⚠️ 补丁文件不存在：{patch_path}")
        return False

    print(f"🔧 正在应用补丁：{patch_path}")
    try:
        result = subprocess.run(
            ["git", "apply", str(patch_path)],
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            check=True
        )
        print(f"补丁应用成功！")
        return True
    except subprocess.CalledProcessError as e:
        print(f"补丁应用失败！错误信息：\n{e.stderr}")
        return False
    except Exception as e:
        print(f"未知错误：{e}")
        return False

def get_args():
    parser = argparse.ArgumentParser(description="用于克隆仓库并应用补丁的脚本")
    parser.add_argument(
        "config", type=str,
        help="配置文件"
    )
    args = parser.parse_args()
    return args

def install_depend(config: dict, taget_dir: Path) -> bool:
    try:
        if config.get("pip_install_self"):
            subprocess.run(["pip", "install", "-e", "."], cwd=str(taget_dir), check=True)
        if config.get("pip_install_requirements"):
            subprocess.run(["pip", "install", "-r", "requirements.txt"], cwd=str(taget_dir), check=True)
        if config.get("extra_cmd"):
            cmd = config.get("extra_cmd")
            subprocess.run(cmd.split(" "), cwd=str(taget_dir), check=True)
    except subprocess.CalledProcessError as e:
        print(f"pip 失败，错误信息：\n{e.stderr}")
        return False
    except Exception as e:
        print(f"未知错误：{e}")
        return False
    return True

def set_env(config: dict):
    os.environ["DEEPCTR_MODE"] = config.get("mode")
    os.environ["DEEPCTR_EPOCH"] = str(config.get("epoch"))
    os.environ["DEEPCTR_PROFILING_FLAG"] = str(config.get("profiling_flag"))
    os.environ["DEEPCTR_COMPILE_FLAG"] = str(config.get("compile_flag"))
    os.environ["DEEPCTR_ACLGRAPH_FLAG"] = str(config.get("aclgraph_flag"))
    os.environ["DEEPCTR_DATA_TYPE"] = config.get("data_type")
    os.environ["DEEPCTR_NAME"] = config.get("name")

def run_model(config: dict, taget_dir: Path) -> bool:
    set_env(config)
    try:
        subprocess.run(config.get("run_cmd"), cwd=str(taget_dir), check=True)
    except subprocess.CalledProcessError as e:
        print(f"模型运行失败，错误信息：\n{e.stderr}")
        return False
    except Exception as e:
        print(f"未知错误：{e}")
        return False
    return True

def main():
    args = get_args()
    # 1. 读取配置
    config = read_config(Path.absolute(Path("configs") / args.config))

    repo_url = config.get("url")
    patch_path = config.get("patch_path")
    commit_id = config.get("commit_id", "")
    if not repo_url:
        raise ValueError("配置中缺少 'url' 字段")
    repo_name = repo_url.split("/")[-1].replace(".git", "")
    target_dir = MODELS_DIR / repo_name

    # 2. 执行 git clone 和打补丁
    if not download_and_install(config, repo_url, target_dir, commit_id, patch_path):
        print("克隆失败，流程终止。")
        return
    
    if not run_model(config, target_dir):
        print("模型运行失败")
        return

if __name__ == "__main__":
    main()
