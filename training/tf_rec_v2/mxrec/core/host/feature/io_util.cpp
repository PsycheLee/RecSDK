/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <experimental/filesystem>

#include <sys/stat.h>

#include "io_util.h"

namespace rec_sdk {
namespace feature {

namespace fs = std::experimental::filesystem;

size_t GetFileSize(const std::string& filePath)
{
    std::ifstream readFile;
    readFile.open(filePath.c_str(), std::ios::in | std::ios::binary | std::ios::ate);
    if (!readFile.is_open()) {
        spdlog::error("Open file {} to get file size failed.", filePath);
        throw std::runtime_error("failed to get file size");
    }
    size_t fileSize = static_cast<size_t>(readFile.tellg());
    readFile.close();
    return fileSize;
}

bool ValidateReadFile(const std::string& filePath)
{
    // validate soft link
    struct stat fileInfo;
    if (lstat(filePath.c_str(), &fileInfo) == -1) {
        spdlog::error("Failed to lstat {}", filePath);
        return false;
    }
    if (S_ISLNK(fileInfo.st_mode)) {
        spdlog::error("Found soft link in path: {}.", filePath);
        return false;
    }

    // validate file size
    size_t fileSize;
    try {
        fileSize = GetFileSize(filePath);
    } catch (std::runtime_error& e) {
        spdlog::error("Failed to GetFileSize {}", filePath);
        return false;
    }
    if (fileSize > FILE_MAX_SIZE) {
        spdlog::error("The reading file {} size is invalid FILE_MAX_SIZE:{}", filePath, FILE_MAX_SIZE);
        return false;
    }

    // validate file privilege
    fs::perms permissions = fs::status(filePath).permissions();
    if ((permissions & fs::perms::owner_read) == fs::perms::none) {
        spdlog::error("no read permission for file: {}.", filePath);
        return false;
    }
    return true;
}

}  // namespace feature
}  // namespace rec_sdk