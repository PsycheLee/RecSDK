# NGO Installation Guide

NGO (NPU Graph Optimizer) 支持多种安装方式，包括从源码安装、wheel包安装和开发环境安装。

## 系统要求

### 必需要求
- Python 3.11+
- PyTorch 2.6.0+
- 昇腾硬件支持（推荐）

### 推荐配置
- 内存: 16GB+
- 存储: 10GB 可用空间
- GPU: 昇腾 NPU

## 安装方式

### 1. 从 PyPI 安装（推荐）

#### 标准安装
```bash
pip install ngo
```

#### 完整安装（包含可视化）
```bash
pip install "ngo[viz]"
```

#### 开发安装
```bash
pip install "ngo[dev,test,docs]"
```

### 2. 从源码安装

#### 克隆仓库
```bash
git clone https://github.com/example/ngo.git
cd ngo
```

#### 创建虚拟环境
```bash
python -m venv ngo_env
source ngo_env/bin/activate  # Linux/Mac
# 或 ngo_env\Scripts\activate  # Windows
```

#### 安装依赖
```bash
# 标准安装
pip install -e .

# 包含可视化
pip install -e ".[viz]"

# 开发安装
pip install -e ".[dev,test,docs]"
```

### 3. Wheel 包安装

#### 下载 Wheel 包
从 [GitHub Releases](https://github.com/example/ngo/releases) 下载对应平台的 wheel 包。

#### 使用安装脚本
```bash
# 标准安装
bash scripts/install/install_standard.sh

# 完整安装（包含可视化）
bash scripts/install/install_full.sh

# 开发安装
bash scripts/install/install_dev.sh
```

#### 手动安装
```bash
# 标准安装
pip install ngo-0.1.0-py3-none-any.whl

# 完整安装
pip install "ngo-0.1.0-py3-none-any.whl[viz]"

# 开发安装
pip install "ngo-0.1.0-py3-none-any.whl[dev,test,docs]"
```


## 验证安装

### 基础验证
```python
import ngo
print(f"NGO version: {ngo.__version__}")

# 测试核心功能
from ngo.core import OptimizerComponent, OptimizationEngine
from ngo.utils import GraphUtils
print("Core components: OK")
```

### 可视化验证
```python
# 如果安装了可视化组件
try:
    from ngo.utils import GraphVisualizer
    print("Visualization components: OK")
except ImportError as e:
    print(f"Visualization warning: {e}")
```

### 完整功能测试
```bash
# 运行测试套件
pytest tests/

# 运行性能测试
pytest tests/performance/

# 检查代码覆盖率
pytest --cov=ngo --cov-report=html
```

## 配置

### 环境变量
```bash
# 设置日志级别
export NGO_LOG_LEVEL=INFO

# 设置配置文件路径
export NGO_CONFIG_PATH=/path/to/config.toml

# 启用调试模式
export NGO_DEBUG=1
```

### 配置文件
创建 `~/.ngo/config.toml`：
```toml
[core]
log_level = "INFO"
debug = false

[optimization]
enable_passes = true
enable_patterns = true
enable_similarity = true

[visualization]
enabled = true
output_format = "png"
```

## 常见问题

### 安装问题

#### Q: PyTorch 安装失败
**A:** 确保使用正确的 PyTorch 版本：
```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

#### Q: 依赖冲突
**A:** 使用虚拟环境隔离依赖：
```bash
python -m venv ngo_env
source ngo_env/bin/activate
pip install ngo
```

#### Q: 权限错误
**A:** 使用用户安装：
```bash
pip install --user ngo
```

### 运行时问题

#### Q: 昇腾硬件不支持
**A:** NGO 可以在 CPU 上运行，但某些优化功能可能受限：
```python
import ngo
ngo.config.set('hardware.target', 'cpu')
```

#### Q: 内存不足
**A:** 调整配置以减少内存使用：
```python
ngo.config.set('optimization.max_memory', '4GB')
```

#### Q: 导入错误
**A:** 确保正确设置了 PYTHONPATH：
```bash
export PYTHONPATH=/path/to/ngo/src:$PYTHONPATH
```

## 卸载

### 卸载包
```bash
pip uninstall ngo
```

### 清理配置文件
```bash
rm -rf ~/.ngo
rm -rf ~/.cache/ngo
```

### 清理虚拟环境
```bash
deactivate  # 退出虚拟环境
rm -rf ngo_env  # 删除虚拟环境
```

## 更新

### 更新到最新版本
```bash
pip install --upgrade ngo
```

### 从源码更新
```bash
cd ngo
git pull origin main
pip install -e .
```

## 开发环境设置

### 设置开发环境
```bash
# 克隆仓库
git clone https://github.com/example/ngo.git
cd ngo

# 创建虚拟环境
python -m venv ngo_dev
source ngo_dev/bin/activate

# 安装开发依赖
pip install -e ".[dev,test,docs]"

# 安装 pre-commit 钩子
pre-commit install
```

### 构建 Wheel 包
```bash
# 清理之前的构建
python scripts/build_wheel.py

# 手动构建
python -m build --wheel
python -m build --sdist
```

### 发布到 PyPI
```bash
# 构建
python -m build

# 上传
twine upload dist/*
```

## 性能优化

### 编译时优化
```bash
# 启用优化标志
export NGO_OPTIMIZE=1
export NGO_PARALLEL=1

pip install --compile --no-cache-dir ngo
```

### 运行时优化
```python
import ngo

# 启用并行处理
ngo.config.set('optimization.parallel', True)

# 设置内存限制
ngo.config.set('optimization.max_memory', '8GB')

# 启用缓存
ngo.config.set('optimization.cache_enabled', True)
```

## 获取帮助

### 文档
- [用户指南](https://ngo.readthedocs.io/en/latest/user-guide/)
- [API 参考](https://ngo.readthedocs.io/en/latest/api/)
- [示例代码](https://ngo.readthedocs.io/en/latest/examples/)

### 支持
- [GitHub Issues](https://github.com/example/ngo/issues)
- [GitHub Discussions](https://github.com/example/ngo/discussions)
- 邮箱：ngo-dev@example.com

### 社区
- 加入我们的 [Slack 频道](https://ngo-community.slack.com)
- 参与 [GitHub Discussions](https://github.com/example/ngo/discussions)
- 关注我们的 [博客](https://ngo-blog.example.com)

---

选择最适合您需求的安装方式，开始使用 NGO 进行图优化吧！