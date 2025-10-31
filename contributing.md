
[TOC]

# 开发RecSDK
## 环境配置
参考[版本配套](https://gitcode.com/Ascend/RecSDK#%E7%89%88%E6%9C%AC%E9%85%8D%E5%A5%97)章节。
## 如何Debug
# 代码架构
可参考[deepwiki](https://deepwiki.com/SimmerChan/RecSDK)（解析结果未必准确，时效性无法保证，仅供参考）
TODO：详细的代码目录说明
# 单元测试
## Tensorflow
参考[测试用例](https://gitcode.com/Ascend/RecSDK#%E6%B5%8B%E8%AF%95%E7%94%A8%E4%BE%8B)章节。
## TorchRec
# 设计文档
## 详细设计文档
TODO：贴链接
## 如何编写文档
参照详细设计文档
# Profiling
# 开发指南
## 构建
参考[源码编译安装](https://gitcode.com/Ascend/RecSDK#%E6%BA%90%E7%A0%81%E7%BC%96%E8%AF%91%E5%AE%89%E8%A3%85)章节。
## 代码补全、IDE
# CI说明
CI检查项目有：
* 执行Shell：CI内部调用。
* 执行Shell：CI内部调用。
* code_check：编码规范、安全编码检查。
* sca：开源合规检查。
* anti_poison
* pr编译构建：构建RecSDK TF v1 wheel包。
* build_DT_python_common
* build_DT_python_tf1
* build_DT_cpp_tf1
* torchrec构建
* add_ons构建：构建算子及插件。
* torchrec_DT
* AccCTR_UT
任意一项失败可以通过详情链接查看具体问题。如果是CI自身故障，请[联系committer](https://gitcode.com/Ascend/community/blob/master/MindSDK/sigs/RecSDK/sig-info.yaml)。


# Special Interest Group
## 使命和远景
## 工作目标和范围
## 例会
周期：每1个月举行一次例会，贡献者可通过[x文件]()中的会议链接加入会议
申报议题：通过会议链接中的Etherpad链接进入共享文档，编辑申报议题。
参会人员：maintainer、committer、contributor等核心成员，其他对本SIG感兴趣的人员。
会议内容：讨论遗留问题和进展；当期申报的议题；需求评审、任务和优先级；需求规划和进展（roadmap）；新晋maintainer、committer准入评审。
文档归档：[归档链接](https://gitcode.com/Ascend/RecSDK/tree/branch_xxx)。
## 联系方式
### 邮箱
### 微信群