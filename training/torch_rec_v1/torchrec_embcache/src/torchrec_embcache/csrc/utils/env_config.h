/*
* Copyright (c) huawei Platforms, Inc. and affiliates.
* All rights reserved.
*
* This source code is licensed under the BSD-style license found in the
* LICENSE file in the root directory of this source tree.
*/

#ifndef EMBEDDING_CACHE_ENV_CONFIG_H
#define EMBEDDING_CACHE_ENV_CONFIG_H

#include <string>

namespace Embcache {
    namespace EnvVariableNames {
        const char *const GLOG_STDERRTHRESHOLD = "GLOG_stderrthreshold";
    }

    struct GlobalEnv {
        static int glogStderrthreshold;
    };

    void ConfigGlobalEnv();
    void LogGlobalEnv();

    int ParseEnv2Int(const std::string& envName, int& output);
}
#endif  // EMBEDDING_CACHE_ENV_CONFIG_H
