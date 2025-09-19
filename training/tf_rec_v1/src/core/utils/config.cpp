/* Copyright 2024. Huawei Technologies Co.,Ltd. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#include <cstdlib>
#include <cerrno>
#include <climits>
#include "config.h"
#include "log/logger.h"

using namespace std;

namespace MxRec {
    // 设置环境变量默认值
    int GlobalEnv::aclTimeout = -1; // 默认阻塞方式，一直等待直到数据接收完成。
    int GlobalEnv::hdChannelSize = 40; // 默认通道深度40
    int GlobalEnv::keyProcessThreadNum = 6; // 默认6个线程
    int GlobalEnv::maxUniqueThreadNum = 8; // 默认最大8个线程
    bool GlobalEnv::fastUnique = false;
    int GlobalEnv::hotEmbUpdateStep = 1000;  // 默认1000步更新
    int GlobalEnv::glogStderrthreshold = 0;  // 默认info级别
    bool GlobalEnv::useCombineFaae = false;
    bool GlobalEnv::recordKeyCount = false; // 默认不打开记录key count的开关
    bool GlobalEnv::useShmSwap = false;     // By default, the switchover of shared memory is disabled
    int GlobalEnv::ssdSaveCompactLevel = 2;  // 0:完全不压缩；1：只压缩超阈值的文件；2：所有文件都压缩

    // 安全的字符串到整数转换函数
    static bool SafeStoi(const char* str, int& result)
    {
        if (str == nullptr || *str == '\0') {
            return false; // 空指针或空字符串
        }
        
        char* endPtr = nullptr;
        errno = 0; // 清除之前的错误
        long value = strtol(str, &endPtr, 10); // 使用strtol进行安全转换
        
        // 检查转换是否成功：无范围错误、完全转换、非空输入
        if (errno == ERANGE || *endPtr != '\0' || endPtr == str) {
            return false;
        }
        
        // 检查值是否在int范围内
        if (value < INT_MIN || value > INT_MAX) {
            return false;
        }
        
        result = static_cast<int>(value);
        return true;
    }

    /// 配置环境变量，Python侧已经做了变量值校验，CPP侧直接使用即可；bool类型，1代表true，0代表false
    void ConfigGlobalEnv()
    {
        // 设置ACL超时时间
        const char *envAclTimeout = getenv(RecEnvNames::ACL_TIMEOUT);
        if (envAclTimeout != nullptr) {
            int value;
            if (SafeStoi(envAclTimeout, value)) {
                GlobalEnv::aclTimeout = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::ACL_TIMEOUT, envAclTimeout, GlobalEnv::aclTimeout);
            }
        }

        // 设置ACL通道深度
        const char *envHDChannelSize = getenv(RecEnvNames::HD_CHANNEL_SIZE);
        if (envHDChannelSize != nullptr) {
            int value;
            if (SafeStoi(envHDChannelSize, value)) {
                GlobalEnv::hdChannelSize = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::HD_CHANNEL_SIZE, envHDChannelSize, GlobalEnv::hdChannelSize);
            }
        }

        // 设置数据处理线程数
        const char *envKPNum = getenv(RecEnvNames::KEY_PROCESS_THREAD_NUM);
        if (envKPNum != nullptr) {
            int value;
            if (SafeStoi(envKPNum, value)) {
                GlobalEnv::keyProcessThreadNum = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::KEY_PROCESS_THREAD_NUM, envKPNum, GlobalEnv::keyProcessThreadNum);
            }
        }

        // 设置去重处理线程数
        const char *envUniqNum = getenv(RecEnvNames::MAX_UNIQUE_THREAD_NUM);
        if (envUniqNum != nullptr) {
            int value;
            if (SafeStoi(envUniqNum, value)) {
                GlobalEnv::maxUniqueThreadNum = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::MAX_UNIQUE_THREAD_NUM, envUniqNum, GlobalEnv::maxUniqueThreadNum);
            }
        }

        // 设置是否使用fast unique库进行去重
        const char *envFastUnique = getenv(RecEnvNames::FAST_UNIQUE);
        if (envFastUnique != nullptr) {
            int value;
            if (SafeStoi(envFastUnique, value)) {
                GlobalEnv::fastUnique = (value == 1); // LCOV_EXCL_BR_LINE
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::FAST_UNIQUE, envFastUnique, GlobalEnv::fastUnique);
            }
        }

        // 设置hot emb更新步数
        const char *envHotEmbStep = getenv(RecEnvNames::HOT_EMB_UPDATE_STEP);
        if (envHotEmbStep != nullptr) {
            int value;
            if (SafeStoi(envHotEmbStep, value)) {
                GlobalEnv::hotEmbUpdateStep = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::HOT_EMB_UPDATE_STEP, envHotEmbStep, GlobalEnv::hotEmbUpdateStep);
            }
        }

        // 设置日志级别
        const char *envLogLevel = getenv(RecEnvNames::GLOG_STDERR_THRESHOLD);
        if (envLogLevel != nullptr) {
            int value;
            if (SafeStoi(envLogLevel, value)) {
                GlobalEnv::glogStderrthreshold = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::GLOG_STDERR_THRESHOLD, envLogLevel, GlobalEnv::glogStderrthreshold);
            }
        }

        // 设置特征准入统计模式
        const char *envFAAEMode = getenv(RecEnvNames::USE_COMBINE_FAAE);
        if (envFAAEMode != nullptr) {
            int value;
            if (SafeStoi(envFAAEMode, value)) {
                GlobalEnv::useCombineFaae = (value == 1); // LCOV_EXCL_BR_LINE
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::USE_COMBINE_FAAE, envFAAEMode, GlobalEnv::useCombineFaae);
            }
        }

        // 设置打开记录开关，记录batch中key与出现的count的数目
        const char *envRecordKeyCount = getenv(RecEnvNames::RECORD_KEY_COUNT);
        if (envRecordKeyCount != nullptr) {
            int value;
            if (SafeStoi(envRecordKeyCount, value)) {
                GlobalEnv::recordKeyCount = (value == 1); // LCOV_EXCL_BR_LINE
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::RECORD_KEY_COUNT, envRecordKeyCount, GlobalEnv::recordKeyCount);
            }
        }

        // Set the swap in/out switch of shared memory
        const char *envUseShmSwap = getenv(RecEnvNames::USE_SHM_SWAP);
        if (envUseShmSwap != nullptr) {
            int value;
            if (SafeStoi(envUseShmSwap, value)) {
                GlobalEnv::useShmSwap = (value == 1); // LCOV_EXCL_BR_LINE
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::USE_SHM_SWAP, envUseShmSwap, GlobalEnv::useShmSwap);
            }
        }

        // 设置SSD保存时的压缩等级
        const char *envSsdSaveCompactLevel = getenv(RecEnvNames::SSD_SAVE_COMPACT_LEVEL);
        if (envSsdSaveCompactLevel != nullptr) {
            int value;
            if (SafeStoi(envSsdSaveCompactLevel, value)) {
                GlobalEnv::ssdSaveCompactLevel = value;
            } else {
                LOG_WARN("Invalid value for {}: {}, using default: {}", 
                         RecEnvNames::SSD_SAVE_COMPACT_LEVEL, envSsdSaveCompactLevel, GlobalEnv::ssdSaveCompactLevel);
            }
        }
    }

    void LogGlobalEnv()
    {
        LOG_DEBUG("Environment variables are: [{}: {}], [{}: {}], [{}: {}], [{}: {}], [{}: {}], " // LCOV_EXCL_BR_LINE
                  "[{}: {}], [{}: {}], [{}: {}], [{}: {}], [{}: {}], [{}: {}], [{}: {}].",
                  RecEnvNames::ACL_TIMEOUT, GlobalEnv::aclTimeout,
                  RecEnvNames::HD_CHANNEL_SIZE, GlobalEnv::hdChannelSize,
                  RecEnvNames::KEY_PROCESS_THREAD_NUM, GlobalEnv::keyProcessThreadNum,
                  RecEnvNames::MAX_UNIQUE_THREAD_NUM, GlobalEnv::maxUniqueThreadNum,
                  RecEnvNames::FAST_UNIQUE, GlobalEnv::fastUnique,
                  RecEnvNames::HOT_EMB_UPDATE_STEP, GlobalEnv::hotEmbUpdateStep,
                  RecEnvNames::GLOG_STDERR_THRESHOLD, GlobalEnv::glogStderrthreshold,
                  RecEnvNames::USE_COMBINE_FAAE, GlobalEnv::useCombineFaae,
                  RecEnvNames::RECORD_KEY_COUNT, GlobalEnv::recordKeyCount,
                  RecEnvNames::USE_SHM_SWAP, GlobalEnv::useShmSwap,
                  RecEnvNames::SSD_SAVE_COMPACT_LEVEL, GlobalEnv::ssdSaveCompactLevel);
    }
}