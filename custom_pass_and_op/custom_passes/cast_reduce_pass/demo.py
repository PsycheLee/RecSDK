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

tf_dtype = tf.bool
np_dtype = np.bool

input0_shape = [1, 2000]

x = tf.compat.v1.placeholder(tf_dtype, shape=input0_shape)

tile_ret = tf.tile(x, [20000, 1])
cast_ret = tf.cast(tile_ret, dtype=tf.int64)
ret = tf.reduce_sum(cast_ret, axis=0)

inputs_x = np.random.rand(*input0_shape).astype(np_dtype)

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
    #warmup
    sess.run(ret, feed_dict={x: inputs_x})

    start_time = time.time()
    result_npu = sess.run(ret, feed_dict={x: inputs_x})
    end_time = time.time()

total_time_ms = (end_time - start_time) * 1000
logging.info(f"Total time of inference runs: {total_time_ms:.3f}ms")

eps = 1e-10
precision_diff = np.abs(result_npu - result_cpu) / np.abs(result_cpu + eps)
max_rel_precision_error = np.max(precision_diff)
logging.info(f"maximum relative precision error vs. the CPU is: {max_rel_precision_error:.6f}")

