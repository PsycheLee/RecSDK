#!/usr/bin/env python3
"""
决策扩散器补丁管理脚本
用于清理decision-diffuser目录并从patch目录复制更新内容
"""

import os
import shutil
import sys
import glob
import logging
import argparse
from typing import List, Tuple

class PatchManager:
    """补丁管理器"""
    
    def __init__(self, config: dict):
        """初始化管理器"""
        self.config = config
        self.setup_logging()
        
    def setup_logging(self):
        """配置日志系统"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('patch_operations.log')
            ]
        )
        self.logger = logging.getLogger('PatchManager')
    
    def validate_paths(self) -> bool:
        """验证所有路径是否存在"""
        decision_path = self.config['decision_path']
        patch_path = self.config['patch_path']
        
        if not os.path.exists(decision_path):
            self.logger.info("请在patch.py文件中修改目标Decision-diffuser目录路径")
            self.logger.error(f"目标Decision-diffuser目录不存在: {decision_path}")
            return False
        
        if not os.path.exists(patch_path):
            self.logger.info("请在patch.py文件中修改补丁目录路径")
            self.logger.error(f"补丁目录不存在: {patch_path}")
            return False
        
        self.logger.info(f"目标Decision-diffuser目录已验证: {decision_path}")
        self.logger.info(f"补丁目录已验证: {patch_path}")
        return True
    
    def delete_item(self, item_path: str, is_directory: bool = True) -> bool:
        """删除单个项目（文件或文件夹）"""
        try:
            if is_directory:
                if os.path.exists(item_path) and os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    self.logger.info(f"已删除文件夹: {item_path}")
                    return True
            else:
                if os.path.exists(item_path) and os.path.isfile(item_path):
                    os.remove(item_path)
                    self.logger.info(f"已删除文件: {item_path}")
                    return True
        except Exception as error:
            self.logger.error(f"删除失败 {item_path}: {error}")
        
        return False
    
    def delete_with_pattern(self, base_dir: str, pattern: str) -> int:
        """使用通配符删除匹配的文件"""
        deleted_count = 0
        try:
            matched_files = glob.glob(os.path.join(base_dir, pattern))
            for file_path in matched_files:
                if self.delete_item(file_path, is_directory=False):
                    deleted_count += 1
        except Exception as error:
            self.logger.error(f"通配符删除失败 {pattern}: {error}")
        
        return deleted_count
    
    def copy_item(self, source_path: str, destination_path: str, is_directory: bool = True) -> bool:
        """复制单个项目（文件或文件夹）"""
        try:
            if not os.path.exists(source_path):
                self.logger.error(f"源路径不存在: {source_path}")
                return False
            
            # 处理目标路径已存在的情况
            if os.path.exists(destination_path):
                if self.config['overwrite']:
                    self.delete_item(destination_path, is_directory)
                    self.logger.warning(f"已覆盖: {destination_path}")
                else:
                    self.logger.info(f"跳过已存在项: {destination_path}")
                    return True
            
            # 执行复制操作
            if is_directory:
                shutil.copytree(source_path, destination_path)
            else:
                os.makedirs(os.path.dirname(destination_path), exist_ok=True)
                shutil.copy2(source_path, destination_path)
            
            self.logger.info(f"已复制: {source_path} -> {destination_path}")
            return True
            
        except Exception as error:
            self.logger.error(f"复制失败 {source_path}: {error}")
            return False
    
    def copy_with_pattern(self, source_dir: str, destination_dir: str, pattern: str) -> int:
        """使用通配符复制匹配的文件"""
        copied_count = 0
        try:
            matched_files = glob.glob(os.path.join(source_dir, pattern))
            for source_file in matched_files:
                if os.path.isfile(source_file):
                    filename = os.path.basename(source_file)
                    destination_file = os.path.join(destination_dir, filename)
                    if self.copy_item(source_file, destination_file, is_directory=False):
                        copied_count += 1
        except Exception as error:
            self.logger.error(f"通配符复制失败 {pattern}: {error}")
        
        return copied_count
    
    def delete_folders(self) -> int:
        """删除指定的文件夹"""
        decision_path = self.config['decision_path']
        folders_to_delete = self.config['folders_to_delete']
        deleted_count = 0
        
        self.logger.info("开始删除文件夹...")
        for folder_name in folders_to_delete:
            folder_path = os.path.join(decision_path, folder_name)
            if self.delete_item(folder_path, is_directory=True):
                deleted_count += 1
        
        return deleted_count
    
    def delete_files(self) -> int:
        """删除指定的文件"""
        decision_path = self.config['decision_path']
        files_to_delete = self.config['files_to_delete']
        deleted_count = 0
        
        self.logger.info("开始删除文件...")
        for file_pattern in files_to_delete:
            if '*' in file_pattern:
                deleted_count += self.delete_with_pattern(decision_path, file_pattern)
            else:
                file_path = os.path.join(decision_path, file_pattern)
                if self.delete_item(file_path, is_directory=False):
                    deleted_count += 1
        
        return deleted_count
    
    def copy_folders(self) -> int:
        """复制指定的文件夹"""
        patch_path = self.config['patch_path']
        decision_path = self.config['decision_path']
        folders_to_copy = self.config['folders_to_copy']
        copied_count = 0
        
        self.logger.info("开始复制文件夹...")
        for folder_name in folders_to_copy:
            source_folder = os.path.join(patch_path, folder_name)
            destination_folder = os.path.join(decision_path, folder_name)
            if self.copy_item(source_folder, destination_folder, is_directory=True):
                copied_count += 1
        
        return copied_count
    
    def copy_files(self) -> int:
        """复制指定的文件"""
        patch_path = self.config['patch_path']
        decision_path = self.config['decision_path']
        files_to_copy = self.config['files_to_copy']
        copied_count = 0
        
        self.logger.info("开始复制文件...")
        for file_pattern in files_to_copy:
            if '*' in file_pattern:
                copied_count += self.copy_with_pattern(patch_path, decision_path, file_pattern)
            else:
                source_file = os.path.join(patch_path, file_pattern)
                destination_file = os.path.join(decision_path, file_pattern)
                if self.copy_item(source_file, destination_file, is_directory=False):
                    copied_count += 1
        
        return copied_count
    
    def show_preview(self) -> None:
        """显示操作预览"""
        self.logger.info("=" * 60)
        self.logger.info("操作预览")
        self.logger.info("=" * 60)
        
        decision_path = self.config['decision_path']
        patch_path = self.config['patch_path']
        
        self.logger.info(f"目标Decision-diffuser目录: {decision_path}")
        self.logger.info(f"补丁目录: {patch_path}")
        
        # 预览删除操作
        self.logger.info("|将要删除的文件夹:|")
        for folder in self.config['folders_to_delete']:
            path = os.path.join(decision_path, folder)
            status = "存在" if os.path.exists(path) else "不存在"
            self.logger.info(f"  - {folder} ({status})")
        
        self.logger.info("|将要删除的文件:|")
        for file_pattern in self.config['files_to_delete']:
            self.logger.info(f"  - {file_pattern}")
        
        # 预览复制操作
        self.logger.info("|将要复制的文件夹:|")
        for folder in self.config['folders_to_copy']:
            src = os.path.join(patch_path, folder)
            dst = os.path.join(decision_path, folder)
            src_status = "存在" if os.path.exists(src) else "不存在"
            dst_status = "已存在" if os.path.exists(dst) else "不存在"
            self.logger.info(f"  - {folder} (源: {src_status}, 目标: {dst_status}, 即将删除)")
        
        self.logger.info("|将要复制的文件:|")
        for file_pattern in self.config['files_to_copy']:
            self.logger.info(f"  - {file_pattern}")
        
        self.logger.info("=" * 60)
    
    def execute(self) -> Tuple[int, int, int, int]:
        """执行所有操作"""
        if not self.validate_paths():
            return (0, 0, 0, 0)
        
        self.show_preview()
        
        # 确认操作
        response = input("\n是否继续执行操作？(y/n): ").strip().lower()
        if response != 'y':
            self.logger.info("操作已取消")
            return (0, 0, 0, 0)
        
        # 执行操作
        deleted_folders_count = self.delete_folders()
        deleted_files_count = self.delete_files()
        copied_folders_count = self.copy_folders()
        copied_files_count = self.copy_files()
        
        return (deleted_folders_count, deleted_files_count, 
                copied_folders_count, copied_files_count)
    
    def show_summary(self, counts: Tuple[int, int, int, int]) -> None:
        """显示操作摘要"""
        deleted_folders_count, deleted_files_count, copied_folders_count, copied_files_count = counts
        
        self.logger.info("=" * 60)
        self.logger.info("操作完成摘要")
        self.logger.info("=" * 60)
        self.logger.info(f"删除文件夹: {deleted_folders_count} 个")
        self.logger.info(f"删除文件: {deleted_files_count} 个")
        self.logger.info(f"复制文件夹: {copied_folders_count} 个")
        self.logger.info(f"复制文件: {copied_files_count} 个")
        self.logger.info("=" * 60)


def load_config(decision_path,patch_path) -> dict:
    """加载配置"""
    config = {
        # 路径配置
        'decision_path': decision_path,  # 请修改为实际路径
        'patch_path': patch_path,                 # 请修改为实际路径
        
        # 删除配置
        'folders_to_delete': [
            "code/analysis",          # 要删除的文件夹1
            "code/config",            # 要删除的文件夹2  
            "code/scripts",      # 要删除的文件夹3
            "code/diffuser/models"
        ],
        
        'files_to_delete': [
            "code/diffuser/datasets/buffer.py",     # 具体文件名
            "code/diffuser/utils/config.py",           
            "code/diffuser/utils/training.py",           
            "code/diffuser/utils/setup.py"
        ],
        
        # 复制配置
        'folders_to_copy': [
            "code/analysis",      # 要复制的文件夹1
            "code/config",          # 要复制的文件夹2
            "code/scripts",          # 要复制的文件夹3
            "code/diffuser/models"
        ],
        
        'files_to_copy': [
            "code/diffuser/datasets/buffer.py", # 具体文件名
            "code/diffuser/utils/config.py",         # 具体文件名
            "code/diffuser/utils/training.py",
            "code/diffuser/utils/setup.py"
        ],
        
        # 选项配置
        'overwrite': True
    }
    
    return config
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='决策扩散器补丁管理脚本')
    parser.add_argument('--DD_path', type=str, required=True,
                       help='decision-diffuser目录路径')
    parser.add_argument('--patch_path', type=str, required=True,
                       help='patch目录路径')

    try:
        # 解析命令行参数
        args = parser.parse_args()
        decision_path = args.DD_path
        patch_path = args.patch_path

        # 加载配置
        app_config = load_config(decision_path, patch_path)
        
        # 创建管理器并执行
        manager = PatchManager(app_config)
        operation_counts = manager.execute()
        
        # 显示摘要
        if any(operation_counts):
            manager.show_summary(operation_counts)
        
    except KeyboardInterrupt:
        logging.getLogger('PatchManager').info("用户中断操作")
        sys.exit(0)
    except Exception as error:
        logging.getLogger('PatchManager').error(f"程序执行出错: {error}")
        sys.exit(1)