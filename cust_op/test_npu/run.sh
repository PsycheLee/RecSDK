#!/bin/bash
script=$1
len=${#script}
file_name=${script:5:$((len - 5 - 3))}
cur_path=$(pwd)
for _ in {1..2}
do
  pytest ${script}
done

for i in {1..2}
do
  msprof --application="/usr/local/python3.11.0/bin/pytest ${cur_path}/${script}" --output=prof_${i}
done