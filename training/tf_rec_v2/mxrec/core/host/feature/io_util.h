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

#ifndef REC_SDK_IO_UTIL_H
#define REC_SDK_IO_UTIL_H

#include <chrono>
#include <fstream>
#include <string>
#include <fcntl.h>

#include "absl/container/flat_hash_map.h"
#include "spdlog/spdlog.h"

namespace rec_sdk {
namespace feature {

constexpr int FILE_RIGHT_MODE = 0640;
constexpr long long FILE_MAX_SIZE = 1LL << 40;

size_t GetFileSize(const std::string& filePath);
bool ValidateReadFile(const std::string& filePath);

template <typename K, typename V>
bool SaveFlatHashMapToBinaryFileAnyKV(const absl::flat_hash_map<K, V>& map, const std::string& filePath)
{
    int fd = open(filePath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, FILE_RIGHT_MODE);
    if (fd == -1) {
        spdlog::error("Failed to open file: {}, error info: {}.", filePath, strerror(errno));
        return false;
    }

    size_t len = map.size();
    if (write(fd, &len, sizeof(len)) != sizeof(len)) {
        spdlog::error("Failed to write length: {}, file: {}, error info: {}.", len, filePath, strerror(errno));
        close(fd);
        return false;
    }

    for (const auto& [key, value] : map) {
        if (write(fd, &key, sizeof(K)) != sizeof(K)) {
            spdlog::error("Failed to write key: {}, file: {}, error info: {}.", key, filePath, strerror(errno));
            close(fd);
            return false;
        }

        if (write(fd, &value, sizeof(V)) != sizeof(V)) {
            spdlog::error("Failed to write value: {}, file: {}, error info: {}.", value, filePath, strerror(errno));
            close(fd);
            return false;
        }
    }
    close(fd);
    return true;
}

template <typename K, typename V>
bool LoadFlatHashMapFromBinaryFileAnyKV(absl::flat_hash_map<K, V>& map, const std::string& filePath)
{
    int fd = open(filePath.c_str(), O_RDONLY);
    if (fd == -1) {
        spdlog::error("Failed to open file: {}, error info: {}.", filePath, strerror(errno));
        return false;
    }

    if (ValidateReadFile(filePath) != true) {
        spdlog::error("ValidateReadFile is false file: {}.", filePath);
        close(fd);
        return false;
    }

    size_t len = 0;
    if (read(fd, &len, sizeof(len)) != sizeof(len)) {
        spdlog::error("Failed to read length from file: {}, error info: {}.", filePath, strerror(errno));
        close(fd);
        return false;
    }

    map.clear();
    for (size_t i = 0; i < len; ++i) {
        auto key = K();
        auto value = V();

        if (read(fd, &key, sizeof(K)) != sizeof(K)) {
            spdlog::error("Failed to read key from file: {}, error info: {}.", filePath, strerror(errno));
            close(fd);
            return false;
        }
        if (read(fd, &value, sizeof(V)) != sizeof(V)) {
            spdlog::error("Failed to read value from file: {}, error info: {}.", filePath, strerror(errno));
            close(fd);
            return false;
        }

        map.emplace(key, value);
    }

    close(fd);
    return true;
}

template <typename K>
bool SaveFlatHashMapToBinaryFile(const absl::flat_hash_map<K, std::chrono::time_point<std::chrono::system_clock>>& map,
                                 const std::string& filePath)
{
    int fd = open(filePath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, FILE_RIGHT_MODE);
    if (fd == -1) {
        spdlog::error("Failed to open file: {}, error info: {}.", filePath, strerror(errno));
        return false;
    }

    size_t len = map.size();
    if (write(fd, &len, sizeof(len)) != sizeof(len)) {
        spdlog::error("Failed to write length: {}, file: {}, error info: {}.", len, filePath, strerror(errno));
        close(fd);
        return false;
    }

    for (const auto& [key, value] : map) {
        if (write(fd, &key, sizeof(K)) != sizeof(K)) {
            spdlog::error("Failed to write key: {}, file: {}, error info: {}.", key, filePath, strerror(errno));
            close(fd);
            return false;
        }

        auto duration_since_epoch = value.time_since_epoch();
        auto count = std::chrono::duration_cast<std::chrono::milliseconds>(duration_since_epoch).count();
        if (write(fd, &count, sizeof(count)) != sizeof(count)) {
            spdlog::error("Failed to write value: {}, file: {}, error info: {}.", key, filePath, strerror(errno));
            close(fd);
            return false;
        }
    }

    close(fd);
    return true;
}

template <typename K>
bool LoadFlatHashMapFromBinaryFile(absl::flat_hash_map<K, std::chrono::time_point<std::chrono::system_clock>>& map,
                                   const std::string& filePath)
{
    int fd = open(filePath.c_str(), O_RDONLY);
    if (fd == -1) {
        spdlog::error("Failed to open file: {}, error info: {}.", filePath, strerror(errno));
        return false;
    }

    if (ValidateReadFile(filePath) != true) {
        spdlog::error("ValidateReadFile is false file: {}.", filePath);
        close(fd);
        return false;
    }

    size_t len = 0;
    if (read(fd, &len, sizeof(len)) != sizeof(len)) {
        spdlog::error("Failed to read length from file: {}, error info: {}.", filePath, strerror(errno));
        close(fd);
        return false;
    }

    map.clear();
    for (size_t i = 0; i < len; ++i) {
        auto key = K();
        auto count = 0;

        if (read(fd, &key, sizeof(K)) != sizeof(K)) {
            spdlog::error("Failed to read key from file: {}, error info: {}.", filePath, strerror(errno));
            close(fd);
            return false;
        }
        if (read(fd, &count, sizeof(count)) != sizeof(count)) {
            spdlog::error("Failed to read value from file: {}, error info: {}.", filePath, strerror(errno));
            close(fd);
            return false;
        }

        auto value = std::chrono::time_point<std::chrono::system_clock>(std::chrono::milliseconds(count));
        map.emplace(key, value);
    }

    close(fd);
    return true;
}

}  // namespace util
}  // namespace rec_sdk

#endif // REC_SDK_IO_UTIL_H
