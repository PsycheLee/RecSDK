#!/bin/bash
script=$1
len=${#script}
file_name=${script:5:$((len - 5 - 3))}
cur_path=$(pwd)

msprof --application="/usr/local/python3.11.0/bin/pytest ${cur_path}/${script}" --output="${file_name}_prof"
