import logging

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

left_shape = [100, 1, 2, 16]
right_shape = [100, 101, 2, 16]

x = tf.compat.v1.placeholder(tf_dtype, shape=left_shape)
y = tf.compat.v1.placeholder(tf_dtype, shape=right_shape)

ret = tf.einsum("...NHO, ...MHO ->...NHM", x, y)

inputs_x = np.random.rand(*left_shape).astype(np_dtype)
inputs_y = np.random.rand(*right_shape).astype(np_dtype)

with tf.compat.v1.Session() as sess:
    result_cpu = sess.run(ret, feed_dict={x: inputs_x, y: inputs_y})

import npu_device
from npu_device.compat.v1.npu_init import RewriterConfig

session_config = tf.compat.v1.ConfigProto()
custom_op = session_config.graph_options.rewrite_options.custom_optimizers.add()
custom_op.name = "NpuOptimizer"
custom_op.parameter_map["graph_max_parallel_model_num"].i = 1
session_config.graph_options.rewrite_options.remapping = RewriterConfig.OFF

npu_ret = run_100_einsum(x, y)
with tf.compat.v1.Session(config=session_config) as sess:
    result_npu = sess.run(ret, feed_dict={x: inputs_x, y: inputs_y})

eps = 1e-10
precision_diff = np.abs(result_npu - result_cpu) / np.abs(result_cpu + eps)
max_rel_precision_error = np.max(precision_diff)
logging.info(f"maximum relative precision error vs. the CPU is: {max_rel_precision_error:.6f}")


