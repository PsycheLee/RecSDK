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
 * \file embedding_hash_table_lookup_or_insert.cpp
 * \brief embedding_hash_table_lookup_or_insert
 */

#include "../inc/hashtable_tiling.h"
#include "./v35/embedding_hash_table_lookup_or_insert.h"

using namespace Hashtbl;

extern "C" __global__ __aicore__ void embedding_hash_table_lookup_or_insert(GM_ADDR tableHandle, GM_ADDR keys, GM_ADDR values, GM_ADDR workspace,
                                                     /*GM_ADDR tiling*/LookupOtInsertTilingData tilingData) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (workspace == nullptr) {
    return;
  }
  SetSysWorkspace(workspace);
  GM_ADDR userWS = GetUserWorkspace(workspace);
  if (userWS == nullptr) {
    return;
  }
  // GET_TILING_DATA(tilingData, tiling);

  KernelLookupOrInsert op;
  op.Init(tableHandle, keys, values, tilingData);
  op.Process();
}
