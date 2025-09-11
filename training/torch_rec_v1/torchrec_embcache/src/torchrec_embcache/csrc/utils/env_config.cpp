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

    bool ParseEnv2Int(const char* envName, int& output)
    {
        const char* envVariablePtr = std::getenv(envName);
        if (envVariablePtr == nullptr) {
            return false;
        }
        std::string envNameStr = envName;
        try {
            output = std::stoi(envVariablePtr);
            return true;
        } catch (std::invalid_argument const& ex) {
            LOG_ERROR("Parse environment variable to int error, env variable is invalid, env variable name:{}.",
                      envNameStr);
            throw std::runtime_error("Parse environment variable error.");
        } catch (std::out_of_range const& ex) {
            LOG_ERROR("Parse environment variable to int error, env variable is out of range, env variable name:{}.",
                      envNameStr);
            throw std::runtime_error("Parse environment variable error.");
        }
        return false;
    }

    void ConfigGlobalEnv()
    {
        // 设置日志级别
        int logLevel = Logger::INFO;
        auto flag = ParseEnv2Int(EnvVariableNames::GLOG_STDERRTHRESHOLD, logLevel);
        if (flag) {
            if (logLevel < Logger::TRACE || logLevel > Logger::ERROR) {
                auto errMsg = Logger::Format("log level by env value:{} is invalid, it muse in range:[{}, {}]",
                                               logLevel, Logger::TRACE, Logger::ERROR);
                throw std::runtime_error(errMsg);
            }
            GlobalEnv::glogStderrthreshold = logLevel;
        }
    }

    void LogGlobalEnv()
    {
        LOG_DEBUG("Environment variables: [{}: {}].",
                  EnvVariableNames::GLOG_STDERRTHRESHOLD, GlobalEnv::glogStderrthreshold);
    }
}