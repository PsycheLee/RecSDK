/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include "feature_filter.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

#include <c10/util/Exception.h>
#include "common/constants.h"
#include "utils/logger.h"
#include "scorning_strategy.h"

namespace Embcache {

void FeatureFilter::RecordTimestamp(const int64_t* featureDataPtr, int64_t startIndex, int64_t endIndex,
                                    const int64_t* timestampDataPtr)
{
    // 添加空指针校验
    TORCH_CHECK(featureDataPtr != nullptr, "featureDataPtr should not be nullptr");
    TORCH_CHECK(timestampDataPtr != nullptr, "timestampDataPtr should not be nullptr");
    TORCH_CHECK(startIndex >= 0, "startIndex should be >= 0");

    auto beforeRecordSize = timestampRecordMap_.size();
    for (int64_t i = startIndex; i < endIndex; ++i) {
        auto feature = *(featureDataPtr + i);
        auto timestampData = *(timestampDataPtr + i);
        auto timestamp = static_cast<std::time_t>(timestampData);
        timestampRecordMap_.insert_or_assign(feature, timestamp);
        latestTimestamp_ = std::max(latestTimestamp_, timestamp);
    }
    auto afterRecordSize = timestampRecordMap_.size();
    LOG_DEBUG("Enter RecordTimestamp, beforeRecordSize: {}, afterRecordSize: {}", beforeRecordSize, afterRecordSize);

    // 因记录timestamp和计算swap info存在步数差异，因此记录timestamp时需同时记录淘汰keys
    if (recordTsBatchId_ > 0 && (recordTsBatchId_ + 1) % evictStepInterval_ == 0) {
        FeatureEvict();
    }
    recordTsBatchId_++;
}

void FeatureFilter::RecordFeatureScore(const int64_t* featureDataPtr, int64_t startIndex, int64_t endIndex)
{
    // 添加空指针校验
    TORCH_CHECK(featureDataPtr != nullptr, "featureDataPtr should not be nullptr");
    TORCH_CHECK(startIndex >= 0, "startIndex should be >= 0");

    auto beforeRecordSize = scoreRecordMap_.size();

    for (int64_t i = startIndex; i < endIndex; ++i) {
        auto feature = *(featureDataPtr + i);

        auto srcIter = featureRecordMap_.find(feature);
        if (srcIter == featureRecordMap_.end()) {
            continue;
        }

        auto score = srcIter->second.score;

        auto destIter = scoreRecordMap_.find(feature);
        if (destIter != scoreRecordMap_.end()) {
            destIter->second = score;
        } else {
            scoreRecordMap_.insert({feature, score});
        }
    }

    auto afterRecordSize = scoreRecordMap_.size();
    LOG_DEBUG("Enter RecordTimestamp, beforeRecordSize: {}, afterRecordSize: {}", beforeRecordSize, afterRecordSize);

    // 因记录timestamp和计算swap info存在步数差异，因此记录timestamp时需同时记录淘汰keys
    if (recordTsBatchId_ > 0 && (recordTsBatchId_ + 1) % evictStepInterval_ == 0) {
        FeatureEvict();
    }
    recordTsBatchId_++;
}

void FeatureFilter::FeatureEvict()
{
    std::vector<int64_t>& evictKeys = evictFeatureRecord_.GetEvictKeys();
    if (evictThreshold_ == 0) {
        LOG_DEBUG("Current table evictThreshold is 0, will skip.");
        return;
    }

    LOG_DEBUG("The latestTimestamp for current table: {}, evictThreshold: {}", latestTimestamp_, evictThreshold_);
    auto tempEvictThreshold = static_cast<std::time_t>(evictThreshold_);
    for (const auto& iter : timestampRecordMap_) {
        auto feature = iter.first;
        if (feature == INVALID_KEY) {
            continue;
        }
        if (latestTimestamp_ - iter.second > tempEvictThreshold) {
            evictKeys.emplace_back(feature);
        }
    }
    // 淘汰掉的key从timestampRecordMap中移出
    for (const auto& feature : evictKeys) {
        timestampRecordMap_.erase(feature);
        if (IsAdmitEnabled()) {
            // 开启准入时同时移出准入map中的key
            featureRecordMap_.erase(feature);
        }
    }
    LOG_INFO("The table name: {}, get evict keys size: {}", tableName_, evictKeys.size());
}


c
{
    std::vector<int64_t>& evictKeys = evictFeatureRecord_.GetEvictKeys();
    if (evictThreshold_ == 0) {
        LOG_DEBUG("Current table evictThreshold is 0, will skip.");
        return;
    }

    if (scoreRecordMap_.empty()) {
        LOG_DEBUG("scoreRecordMap_ is empty, no features to evict.");
        return;
    }

    size_t totalSize = scoreRecordMap_.size();
    size_t evictCount = totalSize / 10; // 淘汰10%

    LOG_INFO("scoreRecordMap_.size {}, evictCount: {}", totalSize, evictCount);
    // LOG_INFO("The table name: {}, get evict keys size: {}", tableName_, evictKeys.size());

    // 如果计算出的淘汰数量为0，但map不为空，则至少淘汰1个元素
    if (evictCount == 0 && totalSize > 0) {
        evictCount = 1;
    }

    std::vector<std::pair<int64_t, double>> sortedScores(scoreRecordMap_.begin(), scoreRecordMap_.end());

    // 按值升序排序 - 值小的排在前面
    std::sort(sortedScores.begin(), sortedScores.end(),
        [](const std::pair<int64_t, double>& a, const std::pair<int64_t, double>& b) {
            if (a.second != b.second) {
                return a.second < b.second;  // 按second升序
            } else {
                return a.first > b.first;    // second相等时，按first降序
            }
        });

    // 打印排序后的结果
    std::cout << "排序后的结果（键 -> 值）:" << std::endl;
    for (const auto& pair : sortedScores) {
        std::cout << "Key: " << pair.first << " -> Value: " << pair.second << std::endl;
    }

    evictKeys.clear();
    for (size_t i = 0; i < evictCount; ++i) {
        // 从头开始取（值最小的元素）
        int64_t feature = sortedScores[i].first;
        if (feature != INVALID_KEY) {
            evictKeys.emplace_back(feature);
            
            // 调试打印：查看被淘汰的特征和对应的值
            LOG_DEBUG("Evicting feature: {}, score: {}", feature, sortedScores[i].second);
        }
    }

    for (const auto& feature : evictKeys) {
        scoreRecordMap_.erase(feature);
           
    if (IsAdmitEnabled()) {
        auto featureIt = featureRecordMap_.find(feature);
        if (featureIt != featureRecordMap_.end()) {
            std::cout << "  从featureRecordMap_中移除: " << feature 
                      << " -> 值: " << featureIt->second.score << std::endl;
        }
        // 开启准入时同时移出准入map中的key
        featureRecordMap_.erase(feature);
        }
    }

    for (const auto& pair : featureRecordMap_) {
        std::cout << "Key: " << pair.first << "  Value: " << pair.second.score << std::endl;
    }



    
    LOG_INFO("The table name: {}, get evict keys size: {}", tableName_, evictKeys.size());

} 

const std::unordered_map<int64_t, FeatureRecord>& FeatureFilter::GetFeatureCountMap()
{
    return featureRecordMap_;
}

const std::unordered_map<int64_t, std::time_t>& FeatureFilter::GetFeatureTimestampMap()
{
    return timestampRecordMap_;
}

const std::unordered_map<int64_t, double>& FeatureFilter::GetScoreRecordMap()
{
    return scoreRecordMap_;
}

void FeatureFilter::LoadFeatureRecords(const std::vector<int64_t>& keys, std::vector<uint64_t>& counts)
{
    if (keys.size() != counts.size()) {
        throw std::runtime_error("Failed to load key count info, vector size is not same between keys and counts.");
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        featureRecordMap_[keys[i]].count = counts[i];
    }
}

void FeatureFilter::LoadScoreRecords(const std::vector<int64_t>& keys, std::vector<int64_t>& scores)
{
    if (keys.size() != scores.size()) {
        throw std::runtime_error("Failed to load key count info, vector size is not same between keys and counts.");
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        scoreRecordMap_[keys[i]] = static_cast<double>(scores[i]);
    }
}

void FeatureFilter::LoadTimestampRecords(const std::vector<int64_t>& keys, std::vector<int64_t>& timestamps)
{
    if (keys.size() != timestamps.size()) {
        throw std::runtime_error("Failed to load timestamp info, vector size is not same between keys and timestamps.");
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        timestampRecordMap_[keys[i]] = static_cast<std::time_t>(timestamps[i]);
    }
}

void FeatureFilter::StatisticsKeyCount(const int64_t* featureDataPtr, const int64_t* countDataPtr, int64_t startIndex,
                                       int64_t endIndex, bool isCountDataEmpty, int64_t countDim)
{
    // 添加空指针校验
    TORCH_CHECK(featureDataPtr != nullptr, "featureDataPtr should not be nullptr");
    TORCH_CHECK(isCountDataEmpty || countDataPtr != nullptr,
                "countDataPtr should not be nullptr when counts data is not empty");
    TORCH_CHECK(startIndex >= 0, "startIndex should be >= 0");

    for (int64_t i = startIndex; i < endIndex; ++i) {
        auto feature = *(featureDataPtr + i);
        int64_t rawCount, rawLabel;
        if (isCountDataEmpty) {
            rawCount = 1;
            rawLabel = 0;
        } else {
            if (countDim == 2) {
                rawCount = *(countDataPtr + i * 2);
                rawLabel = *(countDataPtr + i * 2 + 1);
            } else if (countDim == 1) {
                rawCount = *(countDataPtr + i);
                rawLabel = 0;
            } 
        }
        if (rawCount < 0){
            rawCount = 0;
        }
        if (rawLabel < 0){
            rawLabel = 0;
        }
        
        auto count = static_cast<uint64_t>(rawCount);
        auto label = static_cast<uint64_t>(rawLabel);
        auto iter = featureRecordMap_.find(feature);
        if (iter != featureRecordMap_.end()) {
            iter->second.count += count;
            iter->second.label += label;
        } else {
            FeatureRecord featureRecord = {count, label};
            featureRecordMap_[feature] = featureRecord;
        }
    }
}

void FeatureFilter::CountFilter(int64_t* featureDataPtr, int64_t startIndex, int64_t endIndex)
{
    // 添加空指针校验
    TORCH_CHECK(featureDataPtr != nullptr, "featureDataPtr should not be nullptr");
    TORCH_CHECK(startIndex >= 0, "startIndex should be >= 0");

    // 准入检查，将未准入的特征置为INVALID_KEY
    if (!IsAdmitEnabled()) {
        return;
    }
    double score = 0.0;
    TORCH_CHECK(admitThreshold_ >= 0, "admitThreshold_ should be >= 0");
    auto thresholdCount = static_cast<uint64_t>(admitThreshold_);
    for (int64_t i = startIndex; i < endIndex; ++i) {
        auto feature = *(featureDataPtr + i);
        auto iter = featureRecordMap_.find(feature);
        if (iter != featureRecordMap_.end()) {
            auto count = iter->second.count - iter->second.used_count;
            auto label = iter->second.label - iter->second.used_label;
            score = ComputeScore(count, label, this->scoreParams_);
            iter->second.score = iter->second.score * score_decay_ + score;
            if (score < thresholdCount) {
                LOG_DEBUG("Feature filtered out due to insufficient count. TableName : {}, Feature : {}, Count : {}, "
                        "Threshold : {}", tableName_, feature, iter->second.count, thresholdCount);
                *(featureDataPtr + i) = INVALID_KEY;
            }
        }
    }
}

bool FeatureFilter::IsAdmitEnabled() const
{
    return admitThreshold_ != INVALID_KEY;
}

}  // namespace Embcache