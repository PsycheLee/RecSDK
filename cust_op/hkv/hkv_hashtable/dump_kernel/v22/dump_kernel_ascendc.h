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

#ifndef ASCENDC_DUMP_KERNEL_ASCNDC_H_
#define ASCENDC_DUMP_KERNEL_ASCNDC_H_

#include <kernel_operator.h>
#include <cstdint>

#include "../../../include/types.h"
#include "../../../include/utils.h"

namespace npu {
namespace hkv {
using namespace AscendC;

constexpr uint32_t ASCEND_C_VEC_SIZE = 16; // 16 elements per vector operation

/**
 * @brief 纯Ascend C实现的dump内核函数
 * @tparam K 键类型
 * @tparam V 值类型
 * @tparam S 分数类型
 * @param table_gm 表的全局内存地址
 * @param buckets_gm 桶的全局内存地址
 * @param key_gm 输出键的全局内存地址
 * @param val_gm 输出值的全局内存地址
 * @param score_gm 输出分数的全局内存地址
 * @param offset 偏移量
 * @param search_length 搜索长度
 * @param dump_counter_gm 全局计数器的全局内存地址
 * @param ub_shared_kvs_mem 共享内存地址
 * @param block_acc 块内计数器
 * @param global_acc 全局计数器
 * @param blockIdx 块索引
 */
template <class K, class V, class S>
__aicore__ __gm__ __forceinline__ void dump_kernel_vf_ascendc(
    GM_ADDR table_gm, GM_ADDR buckets_gm, GM_ADDR key_gm, GM_ADDR val_gm,
    GM_ADDR score_gm, const size_t offset, const size_t search_length,
    GM_ADDR dump_counter_gm, uint64_t ub_shared_kvs_mem, 
    __ubuf__ uint32_t* block_acc, __ubuf__ uint32_t* global_acc, uint32_t blockIdx) {
    
    // 参数验证
    if ((!table_gm) || (!buckets_gm) || (!key_gm) || (!val_gm) || (!dump_counter_gm)) {
        return;
    }

    // 类型转换
    __gm__ Table<K, V, S>* __restrict__ table =
        reinterpret_cast<__gm__ Table<K, V, S>*>(table_gm);
    __gm__ Bucket<K, V, S>* __restrict__ buckets =
        reinterpret_cast<__gm__ Bucket<K, V, S>*>(buckets_gm);
    __gm__ K* __restrict__ d_key = reinterpret_cast<__gm__ K*>(key_gm);
    __gm__ V* __restrict__ d_val = reinterpret_cast<__gm__ V*>(val_gm);
    __gm__ S* __restrict__ d_score = reinterpret_cast<__gm__ S*>(score_gm);
    __gm__ size_t* __restrict__ d_dump_counter =
        reinterpret_cast<__gm__ size_t*>(dump_counter_gm);

    // 获取表参数
    const size_t bucket_max_size = table->bucket_max_size;
    const size_t dim = table->dim;
    const size_t buckets_num = table->buckets_num;

    // 计算当前块需要处理的桶范围
    const size_t total_blocks = GetBlockNum();
    const size_t buckets_per_block = (buckets_num + total_blocks - 1) / total_blocks;
    const size_t block_start_bucket = blockIdx * buckets_per_block;
    const size_t block_end_bucket = (blockIdx + 1) * buckets_per_block > buckets_num ? 
                                    buckets_num : (blockIdx + 1) * buckets_per_block;

    // 初始化共享内存缓冲区
    auto block_tuples = reinterpret_cast<__ubuf__ KVM<K, V, S>*>(ub_shared_kvs_mem);
    block_acc[0] = 0;

    // 遍历当前块负责的所有桶
    for (size_t bucket_idx = block_start_bucket; bucket_idx < block_end_bucket; ++bucket_idx) {
        __gm__ Bucket<K, V, S>* bucket = buckets + bucket_idx;
        
        // 使用Ascend C向量指令批量处理桶内元素
        for (size_t key_idx = 0; key_idx < bucket_max_size; key_idx += ASCEND_C_VEC_SIZE) {
            // 计算当前批次的实际元素数量
            size_t batch_size = (key_idx + ASCEND_C_VEC_SIZE > bucket_max_size) ? 
                               (bucket_max_size - key_idx) : ASCEND_C_VEC_SIZE;

            // 向量加载键
            Vector<K, ASCEND_C_VEC_SIZE> keys_vec;
            VectorLoad(keys_vec, bucket->keys_ + key_idx, batch_size);

            // 向量加载分数
            Vector<S, ASCEND_C_VEC_SIZE> scores_vec;
            VectorLoad(scores_vec, bucket->scores_ + key_idx, batch_size);

            // 向量检查键是否为保留键
            for (size_t i = 0; i < batch_size; ++i) {
                if (!IS_RESERVED_KEY<K>(keys_vec[i])) {
                    // 原子操作获取本地索引
                    size_t local_index = atomicAdd(block_acc, 1u);
                    
                    // 存储到共享内存
                    block_tuples[local_index].key = keys_vec[i];
                    block_tuples[local_index].value = &bucket->vectors[key_idx * dim + i * dim];
                    block_tuples[local_index].score = scores_vec[i];
                }
            }
        }
    }

    // 如果当前块没有收集到任何键值对，直接返回
    if (block_acc[0] == 0) {
        return;
    }

    // 原子操作更新全局计数器
    global_acc[0] = atomicAdd(d_dump_counter, static_cast<size_t>(block_acc[0]));

    // 将共享内存中的键值对复制到全局内存
    for (size_t i = 0; i < block_acc[0]; ++i) {
        const size_t global_idx = global_acc[0] + i;
        
        // 复制键
        d_key[global_idx] = block_tuples[i].key;
        
        // 使用Ascend C向量指令批量复制值
        Vector<V, ASCEND_C_VEC_SIZE> values_vec;
        for (size_t j = 0; j < dim; j += ASCEND_C_VEC_SIZE) {
            size_t batch_size = (j + ASCEND_C_VEC_SIZE > dim) ? (dim - j) : ASCEND_C_VEC_SIZE;
            VectorLoad(values_vec, block_tuples[i].value + j, batch_size);
            VectorStore(values_vec, d_val + global_idx * dim + j, batch_size);
        }
        
        // 复制分数
        if (d_score != nullptr) {
            d_score[global_idx] = block_tuples[i].score;
        }
    }
}

}  // namespace hkv
}  // namespace npu

#endif  // ASCENDC_DUMP_KERNEL_ASCNDC_H_