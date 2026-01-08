import logging
import time

import numpy as np
import tensorflow as tf

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s', 
    datefmt='%Y-%m-%d %H:%M:%S'
)

tf.compat.v1.disable_eager_execution()

tf_dtype = tf.float32
np_dtype = np.float32

data_shape = [100, 2333, 4]
const_shape = [100, 1, 4]

x = tf.compat.v1.placeholder(tf_dtype, shape=data_shape)
inputs_y = np.random.rand(*const_shape).astype(np_dtype)
y = tf.constant(inputs_y, dtype=tf_dtype, shape=const_shape)

ret = tf.matmul(x, y, transpose_b=True)

inputs_x = np.random.rand(*data_shape)
inputs_x = inputs_x.astype(np_dtype)

with tf.compat.v1.Session() as sess:
    result_cpu = sess.run(ret, feed_dict={x: inputs_x})

import npu_device
from npu_device.compat.v1.npu_init import RewriterConfig

session_config = tf.compat.v1.ConfigProto()
optimizer = session_config.graph_options.rewrite_options.custom_optimizers.add()
optimizer.name = "NpuOptimizer"
optimizer.parameter_map["graph_max_parallel_model_num"].i = 1
session_config.graph_options.rewrite_options.remapping = RewriterConfig.OFF

with tf.compat.v1.Session(config=session_config) as sess:
    # warmup
    result_npu = sess.run(ret, feed_dict={x: inputs_x}) 

    start_time = time.time()
    for i in range(1000):
        sess.run(ret, feed_dict={x: inputs_x})
    end_time = time.time()
  
total_time_ms = (end_time - start_time) * 1000
logging.info(f"Total time of 1000 inference runs: {total_time_ms:.3f}")

max_rel_precision_error = np.max(np.abs(result_npu - result_cpu) / result_cpu)
logging.info(f"maximum relative precision error vs. the CPU is: {max_rel_precision_error:.6f}") 

