/**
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

/*!
 * \file hashtable_tiling.h
 * \brief
 */

#pragma once

#include <cstdint>

struct LookupOtInsertTilingData {
  int64_t size;
  int64_t embeddingDim;
  int64_t filterFreq;
  int64_t keyNum;
  uint32_t filterMode;
  uint32_t defaultKeyOrValue;
  int64_t defaultKey;
  float defaultValue;
  uint32_t filterKeyFlag;
  int64_t filterKey;
  uint32_t usedThread;
};

struct InitEmbeddingHashTableTilingData {
  int64_t bucketSize;
  int64_t embeddingDim;
  int64_t initializerMode;
  float constantValue;
  int64_t bucketLength;
  int64_t useThreadDim;
};

struct HashTableHandle {
  int64_t table_addr;
  int64_t size_filter;
  int64_t size_all;
  int64_t size_filter_noexport;
  int64_t size_all_noexport;
};

#define LAUNCH_BOUND(N) __attribute__((cce_launch_bounds(N)))