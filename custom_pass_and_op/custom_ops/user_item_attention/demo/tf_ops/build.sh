#!/bin/bash

TF_INCLUDE="/usr/local/python3.9/lib/python3.9/site-packages/tensorflow/include"
TF_LIB="/usr/local/python3.9/lib/python3.9/site-packages/tensorflow"

# g++ 编译命令
g++ -std=c++11 -g -Wall -fPIC -shared \
UserItemFlashAttention.cc \
-o user_item_flash_attention_op.so \
-D_GLIBCXX_USE_CXX11_ABI=0 \
-I${TF_INCLUDE} \
-I${TF_INCLUDE}/tensorflow/core/platform/linux \
-L${TF_LIB} \
-ltensorflow_framework \
-pthread
