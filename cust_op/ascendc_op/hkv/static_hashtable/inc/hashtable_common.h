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
 * \file hashtable_common.h
 * \brief
 */

 #pragma once

 #include "kernel_operator.h"
 
 
 namespace Hashtbl {
 
 __aicore__ inline uint32_t MurmurHash3(__gm__ int64_t *key, int len, uint32_t seed)
 {
     const uint32_t c1 = 0xcc9e2d51;
     const uint32_t c2 = 0x1b873593;
     const int r1 = 15;
     const int r2 = 13;
     const int m = 5;
     const uint32_t n = 0xe6546b64;
     uint32_t hash = seed;
     const int nblocks = len / 4;
     __gm__ int32_t *blocks = (__gm__ int32_t *)key;
 
     for (uint16_t i = 0; i < nblocks; ++i) {
         uint32_t k = blocks[i];
         k *= c1;
         k = (k << r1) | (k >> (32 - r1));
         k *= c2;
         hash ^= k;
         hash = ((hash << r2) | (hash >> (32 - r2))) * m + n;
     }
     hash ^= len;
     hash ^= hash >> 16;
     hash *= 0x85ebca6b;
     hash ^= hash >> 13;
     hash *= 0xc2b2ae35;
     hash ^= hash >> 16;
     return hash;
 }
 
 } // namespace Hashtbl