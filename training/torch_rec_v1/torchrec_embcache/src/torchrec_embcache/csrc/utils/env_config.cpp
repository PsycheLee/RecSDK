/*
* Copyright (c) huawei Platforms, Inc. and affiliates.
* All rights reserved.
*
* This source code is licensed under the BSD-style license found in the
* LICENSE file in the root directory of this source tree.
 */
#include "env_config.h"

#include <cstdlib>
#include <stdexcept>

#include "logger.h"

namespace Embcache {
    // 日志级别环境变量 默认INFO
    int GlobalEnv::glogStderrthreshold = Logger::INFO;

    void ConfigGlobalEnv()
    {
        // 设置日志级别
        int logLevel = Logger::INFO;
        auto flag = ParseEnv2Int(EnvVariableNames::GLOG_STDERRTHRESHOLD, logLevel);
        if (flag) {
            GlobalEnv::glogStderrthreshold = logLevel;
        }
    }

    bool ParseEnv2Int(const std::string& envName, int& output)
    {
        const char* envVariablePtr = std::getenv(envName);
        if (envVariablePtr == nullptr) {
            return false;
        }
        try {
            output = std::stoi(envVariablePtr);
            return true;
        } catch (std::invalid_argument const& ex) {
            LOG_ERROR("Parse environment variable to int error, env variable is invalid, env variable name:{}.",
                      envName);
            throw std::runtime_error("Parse environment variable error.");
        } catch (std::out_of_range const& ex) {
            LOG_ERROR("Parse environment variable to int error, env variable is out of range, env variable name:{}.",
                      envName);
            throw std::runtime_error("Parse environment variable error.");
        }
        return false;
    }

    void LogGlobalEnv()
    {
        LOG_DEBUG("Environment variables: [{}: {}].",
                  EnvVariableNames::GLOG_STDERRTHRESHOLD, GlobalEnv::glogStderrthreshold);
    }
}