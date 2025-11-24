#!/bin/bash

export PYTHONPATH=${PYTHONPATH}:/home/zyc/code/A5_PT/RecSDK/

export ASCEND_RT_VISIBLE_DEVICES=0,1

torchrun \
  --nnodes 1 \
  --nproc_per_node 2 \
  ./demo.py