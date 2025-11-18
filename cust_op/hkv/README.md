## 概述
本目录参考https://github.com/NVIDIA-Merlin/HierarchicalKV.git，实现了昇腾A5架构下HKV HashTable的移植样例。

## 目录结构介绍
```
├── hkv                       // HKV HashTable根目录
│   ├── benchmark             // 算子性能评估工程
│   ├── cmake                 // 编译工程文件
│   ├── hkv_hashtable         // HKV算子kernel实现
│   ├── include               // HKV HashTable Host类实现
│   │   ├── hkv_hashtable.h   // HKV HashTable对外主接口头文件
│   ├── static_hashtable      // embedding hash table静态表实现，来自cann包内建算子，仅作为性能评估参考
│   ├── tests                 // HKV算子测试工程和测试代码
│   ├── CMakeLists.txt        // 编译工程文件
│   ├── main.cpp              // HKV应用最小Demo
│   └── run.sh                // 编译运行算子的脚本
```

## 运行样例算子
  - 打开样例目录   
    以命令行方式下载样例代码，master分支为例。
    ```bash
    cd ${git_clone_path}/RecSDK/cust_op/hkv/
    ```

  - 配置环境变量

    请根据当前环境上CANN开发套件包的[安装方式](https://hiascend.com/document/redirect/CannCommunityInstSoftware)，选择对应配置环境变量的命令。
    - 默认路径，root用户安装CANN软件包
      ```bash
      export ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
      ```
    - 默认路径，非root用户安装CANN软件包
      ```bash
      export ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
      ```
    - 指定路径install_path，安装CANN软件包
      ```bash
      export ASCEND_INSTALL_PATH=${install_path}/ascend-toolkit/latest
      ```

  - 配置googletest
    注意：此安装方式仅用作本地简单验证时使用，未考虑网络安全等问题，谨慎使用！
    参考示例如下，请修改HKV_HOME为实际hkv目录路径。
    ```bash
    export HKV_HOME=/home/Ascend/cust_op/hkv
    wget https://github.com/google/googletest/archive/refs/tags/release-1.11.0.tar.gz --no-check-certificate &&
    tar xf release-1.11.0.tar.gz && cd googletest-release-1.11.0 &&
    cmake -DBUILD_SHARED_LIBS=ON -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=0" -DCMAKE_INSTALL_PREFIX=$HKV_HOME/3rdparty/googletest . && make -j && make install &&
    cd .. && rm -rf release-1.11.0.tar.gz googletest-release-1.11.0
    ```

  - 样例执行

    ```bash
    bash run.sh -r [RUN_MODE] -v [SOC_VERSION] -d [DEVICE_ID]
    ```
    - RUN_MODE：编译方式，可选择NPU仿真，NPU上板。支持参数为[sim / npu]
    - SOC_VERSION：昇腾AI处理器型号，如果无法确定具体的[SOC_VERSION]，则在安装昇腾AI处理器的服务器执行npu-smi info命令进行查询，在查询到的“Name”前增加Ascend信息，例如“Name”对应取值为xxxyy，实际配置的[SOC_VERSION]值为Ascendxxxyy。支持以下产品型号：
      - Ascend910_9589
    - DEVICE_ID：样例执行的npu的卡号。

    示例如下，Ascendxxxyy请替换为实际的AI处理器型号。
    ```bash
    bash run.sh -r npu -v Ascend910_9589 -d 1
    ```