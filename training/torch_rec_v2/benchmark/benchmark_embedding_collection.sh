#!/bin/bash

export PYTHONPATH=${PYTHONPATH}:torch_rec_v2的路径
USE_INDEX_DEDUP=${1:-True}
USE_DYNAMIC_EMBEDDING=${2:-True}
BATCH_SIZE=${3:-65536}

echo "Use Index Dedup: $USE_INDEX_DEDUP"
echo "Use Dynamic Embedding: $USE_DYNAMIC_EMBEDDING"
echo "Batch Size: $BATCH_SIZE"

export ASCEND_RT_VISIBLE_DEVICES=6,7

torchrun \
  --nnodes 1 \
  --nproc_per_node 2 \
  ./benchmark_embedding_collection.py --use_index_dedup $USE_INDEX_DEDUP --use_dynamic_embedding $USE_DYNAMIC_EMBEDDING --batch_size $BATCH_SIZE
