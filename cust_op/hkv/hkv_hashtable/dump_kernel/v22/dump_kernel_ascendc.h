/**
 * @file dump_kernel_ascendc.h
 *
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 */

#ifndef DUMP_KERNEL_ASCENDC_H
#define DUMP_KERNEL_ASCENDC_H

#include <kernel_operator.h>
#include <cstdint>
#include "../../../include/types.h"
#include "../../../include/utils.h"

// #include "register/tilingdata_base.h"

struct DumpKernelAscendcTilingData {
  uint64_t offset;           // 导出起始偏移
  uint64_t search_length;    // 搜索长度
  uint32_t bucket_max_size;  // 桶最大大小
  uint32_t dim;              // 向量维度
  uint32_t buckets_num;      // 桶数量
  uint32_t value_size;       // 值类型大小
  uint32_t thread_num;       // 线程数
};

// namespace optiling {

// BEGIN_TILING_DATA_DEF(DumpKernelAscendcTilingData)
//     TILING_DATA_FIELD_DEF(uint64_t, offset);           // 导出起始偏移
//     TILING_DATA_FIELD_DEF(uint64_t, search_length);      // 搜索长度
//     TILING_DATA_FIELD_DEF(uint32_t, bucket_max_size);  // 桶最大大小
//     TILING_DATA_FIELD_DEF(uint32_t, dim);               // 向量维度
//     TILING_DATA_FIELD_DEF(uint32_t, buckets_num);      // 桶数量
//     TILING_DATA_FIELD_DEF(uint32_t, value_size);       // 值类型大小
//     TILING_DATA_FIELD_DEF(uint32_t, thread_num);        // 线程数
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(DumpKernelAscendc, DumpKernelAscendcTilingData)

// }  // namespace optiling

namespace npu {
namespace hkv {

using namespace AscendC;

template <typename K, typename V, typename S>
class DumpKernelAscendc {
 public:
  __aicore__ inline DumpKernelAscendc() {}

  __aicore__ inline void Init(GM_ADDR table_gm, GM_ADDR buckets_gm,
                              GM_ADDR key_gm, GM_ADDR val_gm, GM_ADDR score_gm,
                              DumpKernelAscendcTilingData* tiling_gm, GM_ADDR dump_counter_gm) {
    this->tilingData = tiling_gm;
    __gm__ Table<K, V, S>* __restrict__ table =
      reinterpret_cast<__gm__ Table<K, V, S>*>(table_gm);

    // 保存参数
    offset = tilingData->offset;
    search_length = tilingData->search_length;
    bucket_max_size = tilingData->bucket_max_size;
    dim = table->dim;
    buckets_num = tilingData->buckets_num;
    thread_num = tilingData->thread_num; 

    buckets_gm_ = buckets_gm;
    table_gm_ = table_gm;

    __gm__ S* __restrict__ d_score = reinterpret_cast<__gm__ S*>(score_gm);
    if (d_score == nullptr) {
      scores_provided_ = false;
    } else {
      scores_provided_ = true;
    }
    
    keys_out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ K*>(key_gm),
                                search_length);
    vals_out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ V*>(val_gm),
                                search_length * dim);
    scores_out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(score_gm),
                                  search_length);
    dump_counter_gt.SetGlobalBuffer(
        reinterpret_cast<__gm__ size_t*>(dump_counter_gm), 1);

    // 初始化管道和队列
    //pipe.InitBuffer(que_tuples, 1, PROCESS_BLOCK_SIZE * sizeof(KVM<K, V, S>));
    pipe.InitBuffer(que_keys, 1, PROCESS_BLOCK_SIZE * sizeof(K));
    pipe.InitBuffer(que_vals, 1, PROCESS_BLOCK_SIZE * dim * sizeof(V));
    pipe.InitBuffer(que_scores, 1, PROCESS_BLOCK_SIZE * sizeof(S));

    start_idx = GetBlockIdx() * buckets_num;
    end_idx = start_idx + buckets_num;
    if (end_idx > thread_num) {
      end_idx = thread_num;
    }

  }

  __aicore__ inline void Process() {
    // 分块处理，每块PROCESS_BLOCK_SIZE个元素
    for (uint32_t block_start = start_idx; block_start < end_idx;
         block_start += 1) {
      uint32_t block_end = block_start + PROCESS_BLOCK_SIZE;
      if (block_end > end_idx) {
        block_end = end_idx;
      }

      __gm__ Bucket<K, V, S>* __restrict__ buckets =
      reinterpret_cast<__gm__ Bucket<K, V, S>*>(buckets_gm_);
      __gm__ Bucket<K, V, S>* bucket = buckets + block_start;
      GM_ADDR bucket_keys_ptr = (GM_ADDR)bucket->keys_;
      GM_ADDR bucket_values_ptr = (GM_ADDR)bucket->vectors;
      GM_ADDR bucket_scores_ptr = (GM_ADDR)bucket->scores_;

      uint32_t block_size = block_end - block_start;

      // 处理当前块
      ProcessBlock2(block_start, PROCESS_BLOCK_SIZE, bucket_keys_ptr, bucket_values_ptr,
                    bucket_scores_ptr);
    }
  }

   __aicore__ inline void ProcessBlock1(uint32_t block_start,
                                      uint32_t block_size, GM_ADDR bucket_keys_ptr,
                                      GM_ADDR bucket_values_ptr, GM_ADDR bucket_scores_ptr) {
    //uint32_t block_size = block_end - block_start;

    keys_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ K*>(bucket_keys_ptr),
                                block_size);
    vals_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ V*>(bucket_values_ptr),
                                block_size * dim);
    scores_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(bucket_scores_ptr),
                                  block_size);
                        
    LocalTensor<K> keys = que_keys.AllocTensor<K>();
    LocalTensor<V> vals = que_vals.AllocTensor<V>();
    LocalTensor<S> scores = que_scores.AllocTensor<S>();

    DataCopy(keys, keys_in_gt, block_size);
    DataCopy(vals, vals_in_gt, block_size * dim);
    DataCopy(scores, scores_in_gt, block_size);

    que_keys.EnQue(keys);
    que_vals.EnQue(vals);
    que_scores.EnQue(scores);

    LocalTensor<K> keys_out = que_keys.DeQue<K>();
    LocalTensor<V> vals_out = que_vals.DeQue<V>();
    LocalTensor<S> scores_out = que_scores.DeQue<S>();
    
    DataCopy(keys_out_gt[block_start * block_size], keys_out, block_size);
    DataCopy(vals_out_gt[block_start * dim * block_size], vals_out, block_size * dim);
    DataCopy(scores_out_gt[block_start * block_size], scores_out, block_size);

    // que_tuples.FreeTensor(tuples);
    que_keys.FreeTensor(keys_out);
    que_vals.FreeTensor(vals_out);
    que_scores.FreeTensor(scores_out);
  }

  __aicore__ inline void ProcessBlock2(uint32_t block_start,
                                       uint32_t block_size,
                                       GM_ADDR bucket_keys_ptr,
                                       GM_ADDR bucket_values_ptr,
                                       GM_ADDR bucket_scores_ptr) {
    // 设置输入缓冲区
    keys_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ K*>(bucket_keys_ptr),
                               block_size);
    vals_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ V*>(bucket_values_ptr),
                               block_size * dim);
    scores_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(bucket_scores_ptr),
                                 block_size);

    // 分配本地张量
    LocalTensor<K> keys = que_keys.AllocTensor<K>();
    LocalTensor<V> vals = que_vals.AllocTensor<V>();
    LocalTensor<S> scores = que_scores.AllocTensor<S>();

    // 分配有效数据缓冲区
    LocalTensor<K> valid_keys = que_keys.AllocTensor<K>();
    LocalTensor<V> valid_vals = que_vals.AllocTensor<V>();
    LocalTensor<S> valid_scores = que_scores.AllocTensor<S>();

    // 从全局内存复制到本地内存
    DataCopy(keys, keys_in_gt, block_size);
    DataCopy(vals, vals_in_gt, block_size * dim);
    if (scores_provided_) {
      DataCopy(scores, scores_in_gt, block_size);
    }

    // 计数有效数据
    size_t valid_count = 0;

    //1、使用broadcast加载mask数据到本地内存

    //2、使用and运算计算有效键的掩码

    //3、使用compare计算有效键的掩码

    //4、使用gathermask从有效键中收集有效数据

    // 遍历所有键值对，检查有效性
    for (uint32_t i = 0; i < block_size; ++i) {
      K key = keys[i];
      // 检查键是否为保留键
      if (!IS_RESERVED_KEY<K>(key)) {
        // 复制有效数据
        valid_keys[valid_count] = key;
        // 复制向量数据
        for (uint32_t j = 0; j < dim; ++j) {
          valid_vals[valid_count * dim + j] = vals[i * dim + j];
        }
        // 检查分数指针是否为空
        if (scores_provided_) {
          // 复制分数
          valid_scores[valid_count] = scores[i];
        }
        // 增加有效计数
        valid_count++;
      }
    }

    // 如果有有效数据，使用原子操作获取全局偏移并复制数据
    if (valid_count > 0) {
      // 原子操作获取全局位置
      size_t global_offset = atomicAdd(dump_counter_gt[0], valid_count);

      // 复制有效键到全局内存
      DataCopy(keys_out_gt[global_offset], valid_keys, valid_count);

      // 复制有效值到全局内存
      DataCopy(vals_out_gt[global_offset * dim], valid_vals, valid_count * dim);

      // 复制有效分数到全局内存
      if (scores_provided_) {
        DataCopy(scores_out_gt[global_offset], valid_scores, valid_count);
      }
    }

    // 释放本地张量
    que_keys.FreeTensor(keys);
    que_vals.FreeTensor(vals);
    que_scores.FreeTensor(scores);
    que_keys.FreeTensor(valid_keys);
    que_vals.FreeTensor(valid_vals);
    que_scores.FreeTensor(valid_scores);
  }

//   __aicore__ inline void ProcessBlock(uint32_t block_start,
//                                       uint32_t block_size) {
//     LocalTensor<KVM<K, V, S>> tuples = que_tuples.AllocTensor<KVM<K, V, S>>();
//     LocalTensor<K> keys = que_keys.AllocTensor<K>();
//     LocalTensor<V> vals = que_vals.AllocTensor<V>();
//     LocalTensor<S> scores = que_scores.AllocTensor<S>();

//     uint32_t valid_count = 0;

//     // 收集有效的键值对
//     for (uint32_t i = 0; i < block_size; ++i) {
//       uint32_t global_idx = block_start + i + offset;
//       uint32_t bucket_idx = global_idx / bucket_max_size;
//       uint32_t key_idx = global_idx % bucket_max_size;

//       if (bucket_idx >= buckets_num) {
//         continue;
//       }

//       // 加载键并检查是否为保留键
//       K key = buckets_gt[bucket_idx].keys_[key_idx];
//       if (!IS_RESERVED_KEY<K>(key)) {
//         // 收集有效数据
//         tuples[valid_count].key = key;
//         tuples[valid_count].value =
//             &buckets_gt[bucket_idx].vectors[key_idx * dim];
//         tuples[valid_count].score = buckets_gt[bucket_idx].scores_[key_idx];
//         valid_count++;
//       }
//     }

//     // 如果有有效数据，复制到输出缓冲区
//     if (valid_count > 0) {
//       // 原子操作获取全局位置
//       size_t global_offset = atomicAdd(dump_counter_gt[0], valid_count);

//       // 复制键
//       for (uint32_t i = 0; i < valid_count; ++i) {
//         keys[i] = tuples[i].key;
//       }
//       DataCopy(keys_out_gt[global_offset], keys, valid_count);

//       // 复制值
//       for (uint32_t i = 0; i < valid_count; ++i) {
//         for (uint32_t j = 0; j < dim; ++j) {
//           vals[i * dim + j] = tuples[i].value[j];
//         }
//       }
//       DataCopy(vals_out_gt[global_offset * dim], vals, valid_count * dim);

//       // 复制分数
//       for (uint32_t i = 0; i < valid_count; ++i) {
//         scores[i] = tuples[i].score;
//       }
//       DataCopy(scores_out_gt[global_offset], scores, valid_count);
//     }

//     que_tuples.FreeTensor(tuples);
//     que_keys.FreeTensor(keys);
//     que_vals.FreeTensor(vals);
//     que_scores.FreeTensor(scores);
//   }

  __aicore__ inline void Compute() { Process(); }

 private:
  // 分块大小常量
  static constexpr uint32_t PROCESS_BLOCK_SIZE = 128;

  // 分块数据
  uint64_t offset;
  uint64_t search_length;
  uint32_t bucket_max_size;
  uint32_t dim;
  uint32_t buckets_num;
  uint32_t thread_num;
  uint32_t start_idx;
  uint32_t end_idx;

  bool scores_provided_;

  GM_ADDR table_gm_;
  GM_ADDR buckets_gm_;

  DumpKernelAscendcTilingData *tilingData;

  // 全局内存张量
//   GlobalTensor<Table<K, V, S>> table_gt;
//   GlobalTensor<Bucket<K, V, S>> buckets_gt;
  //我需要对每个key、val、score数组进行setglobalbuffer操作，
  GlobalTensor<K> keys_in_gt;
  GlobalTensor<V> vals_in_gt;
  GlobalTensor<S> scores_in_gt;

  GlobalTensor<K> keys_out_gt;
  GlobalTensor<V> vals_out_gt;
  GlobalTensor<S> scores_out_gt;
  GlobalTensor<size_t> dump_counter_gt;

  // 管道和队列
  TPipe pipe;
  TQue<TPosition::VECCALC, 1> que_tuples;
  TQue<TPosition::VECCALC, 1> que_keys;
  TQue<TPosition::VECCALC, 1> que_vals;
  TQue<TPosition::VECCALC, 1> que_scores;
};

}  // namespace hkv
}  // namespace npu

#endif  // DUMP_KERNEL_ASCENDC_H