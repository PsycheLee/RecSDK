# EulerNet模型NPU适配说明

## 适配说明

本样例的适配对象为FuxiCTR提供用于点击率预测的开源库里 Huawei开源的EulerNet(EulerNet: Adaptive Feature Interaction Learning via Euler's Formula for CTR Prediction)模型, 将其迁移至NPU侧训练。
模型参考的开源链接为: https://github.com/reczoo/FuxiCTR/tree/main/model_zoo/EulerNet
克隆源码并固定版本为:Commits on Jun 17, 2025，提交的SHA-1 hash值（提交ID）：b7dff73

## 代码结构说明

```shell
├── eulernet_npu.patch    # 模型迁移适配patch文件
├── README.md        # 样例迁移说明文档
```

## 运行环境准备
请参考：https://gitcode.com/Ascend/RecSDK/tree/develop/torch_examples/README.md

## dmr源码适配

进入当前目录，下载官方模型代码后，并使用patch文件进行修改。
```shell
git clone -b main https://github.com/reczoo/FuxiCTR.git
cd FuxiCTR && git checkout b7dff73
cp -f ../eulernet_npu.patch ./
git apply eulernet_npu.patch
```

## DMR具有以下依赖项：

Python 3.9+
pytorch 1.10.0--2.1.2（用于 torch 模型）
请通过 安装其他必需的软件包。pip install -r requirements.txt

可能出现sklearn版本过高的情况 可通过降版本至 sklearn<1.5 解决
详情见 https://github.com/reczoo/FuxiCTR/issue/156

## 在微小数据上运行模型
此外，用户可以修改数据集配置和模型配置文件，以在自己的数据集上运行或使用新的超参数运行。更多详细信息可以在 README 中找到。
```shell
cd model_zoo/EulerNet
python run_expid.py --expid EulerNet_test --gpu 0
```

Profiler收集到的数据结果会自动保存至EulerNet同级目录下生成的 result 文件夹内