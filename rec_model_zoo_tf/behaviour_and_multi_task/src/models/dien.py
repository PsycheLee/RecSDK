# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import random
from datetime import date, timedelta
import os
import sys

root_path = os.path.abspath(__file__)
root_path = os.path.sep.join(root_path.split(os.path.sep)[:-4])
sys.path.append(root_path)

import tensorflow as tf
from tensorflow.nn.rnn_cell import GRUCell

from utils import embedding_lookup_sparse_fake, build_optimizer, main, define_common_flag, check_args
import utils
from common import setup_logger

# 设置随机种子
tf.compat.v1.set_random_seed(2024)
random.seed(2024)

MODEL_NAME = "DIEN"


def define_flags():
    model_conf = tf.app.flags.FLAGS
    define_common_flag(MODEL_NAME)
    tf.app.flags.DEFINE_string("optimizer", "Adam", "optimizer type {Adam, Adagrad, GD, Momentum}")
    tf.app.flags.DEFINE_string("attention_layers", "80,40", "Attention Net mlp layers")
    tf.app.flags.DEFINE_string("deep_layers", "512,256,128,64", "deep layers")
    tf.app.flags.DEFINE_string("dt_dir", "", "data dt partition")
    tf.app.flags.DEFINE_string(
        "servable_model_dir", f"../model/serving/{MODEL_NAME}/", "export servable code for TensorFlow Serving"
    )
    tf.app.flags.DEFINE_boolean("clear_existing_model", True, "clear existing code or not")
    tf.app.flags.DEFINE_string("log_level", "DEBUG", "log level {DEBUG, INFO, WARNING, ERROR, CRITICAL}")
    tf.app.flags.DEFINE_integer("att_size", 16, "attention size")
    tf.app.flags.DEFINE_float("l2_reg", 0.0, "l2 regularization")
    check_args(model_conf)
    return model_conf


# 修改后的 VecAttGRUCell 类
class VecAttGRUCell(tf.nn.rnn_cell.RNNCell):
    def __init__(self, num_units, input_size=None, att_size=16, l2_reg=0.0):
        self._num_units = num_units
        self._input_size = input_size or num_units
        self._att_size = att_size
        self._l2_reg = l2_reg
        self.build()

    @property
    def state_size(self):
        return self._num_units

    @property
    def output_size(self):
        return self._num_units

    def build(self):
        initializer = tf.random_uniform_initializer(-0.1, 0.1)

        # 只使用标准GRU参数
        with tf.variable_scope("gates"):
            self._W_z = tf.get_variable("W_z", [self._input_size * 2, self._num_units], initializer=initializer)
            self._W_r = tf.get_variable("W_r", [self._input_size * 2, self._num_units], initializer=initializer)
            self._W = tf.get_variable("W", [self._input_size * 2, self._num_units], initializer=initializer)

        # 向量注意力参数
        with tf.variable_scope("vec_attention"):
            self._W_att = tf.get_variable(
                "W_att", [self._input_size + self._num_units, self._att_size], initializer=initializer
            )
            self._v_att = tf.get_variable("v_att", [self._att_size, 1], initializer=initializer)

        self.built = True

    def __call__(self, inputs, state, scope=None):
        with tf.variable_scope(scope or "VecAttGRUCell"):
            # 组合当前输入和历史状态
            combined = tf.concat([inputs, state], axis=1)

            # 更新门
            z = tf.sigmoid(tf.matmul(combined, self._W_z), name="z_gate")

            # 重置门
            r = tf.sigmoid(tf.matmul(combined, self._W_r) + state, name="r_gate")

            # 候选状态
            h_ = tf.tanh(tf.matmul(combined, self._W) + r * state, name="candidate")

            # 新状态
            new_state = (1 - z) * state + z * h_

            # 向量注意力机制 (使用当前输入和整个新状态)
            # 注意: 这里我们使用整个序列状态而不是外部传入的att_states
            att_input = tf.concat([inputs, new_state], axis=1)
            att_input = tf.nn.relu(tf.matmul(att_input, self._W_att))
            att_scores = tf.matmul(att_input, self._v_att)
            att_scores = tf.reshape(att_scores, [-1, 1])
            att_scores = tf.nn.softmax(att_scores)

            # 应用注意力到新状态
            output = new_state * att_scores

            return output, new_state


# 激活函数
def p_re_lu(_x, name=""):
    alphas = tf.compat.v1.get_variable(
        "alpha_" + name, _x.get_shape()[-1], initializer=tf.constant_initializer(0.0), dtype=tf.float32
    )
    pos = tf.nn.relu(_x)
    neg = alphas * (_x - abs(_x)) * 0.5
    return pos + neg


def dice(_x, axis=-1, epsilon=0.000000001, name="dice", training=True):
    alphas = tf.compat.v1.get_variable(
        "alpha_" + name, _x.get_shape()[-1], initializer=tf.constant_initializer(0.0), dtype=tf.float32
    )
    inputs_normed = tf.layers.batch_normalization(
        inputs=_x, axis=axis, epsilon=epsilon, center=False, scale=False, training=training
    )
    x_p = tf.sigmoid(inputs_normed)
    return alphas * (1.0 - x_p) * _x + x_p * _x


# DIN风格的注意力机制
def din_fcn_attention(query, facts, mask, stag="null", mode="SUM"):
    if isinstance(facts, tuple):
        facts = tf.concat(facts, 2)
    if len(facts.get_shape().as_list()) == 2:
        facts = tf.expand_dims(facts, 1)

    mask = tf.equal(mask, tf.ones_like(mask))
    facts_size = facts.get_shape().as_list()[-1]
    query_size = query.get_shape().as_list()[-1]

    # 注意：这里使用DIN的MLP结构
    query = tf.layers.dense(query, facts_size, activation=None, name="f1" + stag)
    query = p_re_lu(query, name="f1_att" + stag)
    queries = tf.tile(query, [1, tf.shape(facts)[1]])
    queries = tf.reshape(queries, tf.shape(facts))

    din_all = tf.concat([queries, facts, queries - facts, queries * facts], axis=-1)
    d_layer_1_all = tf.layers.dense(din_all, 80, activation=tf.nn.sigmoid, name="f1_att" + stag)
    d_layer_2_all = tf.layers.dense(d_layer_1_all, 40, activation=tf.nn.sigmoid, name="f2_att" + stag)
    d_layer_3_all = tf.layers.dense(d_layer_2_all, 1, activation=None, name="f3_att" + stag)
    d_layer_3_all = tf.reshape(d_layer_3_all, [-1, 1, tf.shape(facts)[1]])
    scores = d_layer_3_all

    # Masking
    key_masks = tf.expand_dims(mask, 1)
    paddings = tf.ones_like(scores) * (-(2**32) + 1)
    scores = tf.where(key_masks, scores, paddings)

    # Activation
    scores = tf.nn.softmax(scores)

    # Weighted sum
    if mode == "SUM":
        output = tf.matmul(scores, facts)
    else:
        scores = tf.reshape(scores, [-1, tf.shape(facts)[1]])
        output = facts * tf.expand_dims(scores, -1)
        output = tf.reshape(output, tf.shape(facts))

    return output


def model_fn(features, labels, mode, params):
    """构建DIEN模型"""
    with tf.compat.v1.variable_scope("Embedding-Layer"):
        emb_weights = {}
        for key, vocab_len in utils.spec["vocab_length"].items():
            emb_weights[key] = tf.compat.v1.get_variable(
                name=key + "_emb_wgts",
                shape=[vocab_len + 1, params.embedding_size],
                dtype=tf.float32,
                initializer=tf.random_normal_initializer(stddev=(2 / 512) ** 0.5),
            )

        embeddings = {}
        dense_ids = {}
        tgt_key = ["206", "207", "216", "210"]
        hist_key = ["109_14", "110_14", "127_14", "150_14"]
        other_one_hot_key = [
            "101",
            "121",
            "122",
            "124",
            "125",
            "126",
            "127",
            "128",
            "129",
            "205",
            "508",
            "509",
            "702",
            "301",
        ]

        # 单值特征嵌入
        for key in other_one_hot_key:
            embeddings[key] = tf.nn.embedding_lookup(
                emb_weights.get(key), features.get(key), name=key + "_embedding_lookup"
            )
            embeddings[key] = tf.reshape(embeddings[key], [-1, 1, params.embedding_size])

        # 多值特征嵌入
        embeddings["853"] = tf.expand_dims(
            embedding_lookup_sparse_fake(
                emb_weights.get("853"), features.get("853"), combiner="sum", name="853" + "_embedding_lookup"
            ),
            axis=1,
        )

        # 目标特征嵌入
        for key in ["206", "207", "216"]:
            embeddings[key] = tf.nn.embedding_lookup(
                emb_weights.get(key), features.get(key), name=key + "_embedding_lookup"
            )

        # 序列特征嵌入
        embeddings["210"] = embedding_lookup_sparse_fake(
            emb_weights.get("210"), features.get("210"), combiner="sum", name="210" + "_embedding_lookup"
        )

        # 历史行为序列嵌入
        for key in hist_key:
            feature_dense = features.get(key)
            dense_ids[key] = feature_dense
            dense_mask = tf.expand_dims(tf.cast(feature_dense >= 0, tf.float32), axis=-1)
            feature_dense = tf.where(tf.equal(feature_dense, -1), tf.zeros_like(feature_dense), feature_dense)
            emb = tf.nn.embedding_lookup(emb_weights.get(key), feature_dense, name=key + "_embedding_lookup")
            emb = tf.multiply(emb, dense_mask)
            embeddings[key] = emb

    # 构建GRU输入序列
    with tf.compat.v1.variable_scope("GRU-Layer"):
        # 获取目标物品嵌入
        tgt_emb_list = []
        for k in tgt_key:
            emb = embeddings.get(k, None)
            if emb is not None:
                tgt_emb_list.append(emb)
        target_emb = tf.concat(tgt_emb_list, axis=-1)  # [batch_size, 3 * embedding_size]

        # 获取历史序列嵌入
        hist_emb_list = []
        for k in hist_key:
            emb = embeddings.get(k, None)
            if emb is not None:
                hist_emb_list.append(emb)
        hist_emb = tf.concat(hist_emb_list, axis=-1)  # [batch_size, max_seq_len, embedding_size]
        mask = tf.cast(tf.not_equal(tf.reduce_sum(hist_emb, axis=-1), 0), tf.float32)

        # 扩展目标嵌入以匹配序列长度
        target_emb_expanded = tf.tile(target_emb[:, None, :], [1, tf.shape(hist_emb)[1], 1])

        # 拼接目标嵌入和历史嵌入
        gru_input = tf.concat([target_emb_expanded, hist_emb], axis=-1)

        # 第一层GRU
        seq_length = tf.reduce_sum(tf.cast(mask, tf.int32), axis=1)
        gru_output, _ = tf.nn.dynamic_rnn(
            GRUCell(params.embedding_size), gru_input, dtype=tf.float32, sequence_length=seq_length
        )

        # 第二层GRU
        # att_gru_cell = QAAttGRUCell(params.embedding_size, att_size=params.att_size)
        gru_cell = VecAttGRUCell(params.embedding_size, att_size=params.att_size)
        att_gru_output, _ = tf.nn.dynamic_rnn(gru_cell, gru_output, dtype=tf.float32, sequence_length=seq_length)

        # 使用DIN注意力
        att_output = din_fcn_attention(query=target_emb, facts=att_gru_output, mask=mask, stag="dien_att")
        att_output = tf.squeeze(att_output, axis=1)

    # 构建MLP输入
    with tf.compat.v1.variable_scope("MLP-input"):
        # 获取其他上下文特征
        context_embs = []
        for k in other_one_hot_key + ["853"]:
            emb = embeddings.get(k, None)
            if emb is not None:
                context_embs.append(emb)
        context_embs.append(att_output[:, None, :])

        # 拼接所有嵌入
        deep_input = tf.concat(context_embs, axis=1)
        deep_input = tf.reshape(deep_input, [-1, 16 * params.embedding_size])

    # MLP层
    with tf.compat.v1.variable_scope("MLP-layer"):
        deep_layers = list(map(int, params.deep_layers.strip().split(",")))
        for layer_i, _ in enumerate(deep_layers):
            deep_input = tf.contrib.layers.fully_connected(
                inputs=deep_input, num_outputs=deep_layers[layer_i], activation_fn=None, scope="mlp%d" % layer_i
            )
            deep_input = p_re_lu(deep_input, name="mlp%d" % layer_i)

    # 输出层
    with tf.compat.v1.variable_scope("DIEN-out"):
        y_deep = tf.contrib.layers.fully_connected(
            inputs=deep_input, num_outputs=1, activation_fn=tf.identity, scope="dien_out"
        )
        y = tf.reshape(y_deep, shape=[-1])
        pred = tf.sigmoid(y)

    predictions = {"prob": pred}
    export_outputs = {tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY: tf.estimator.export.PredictOutput(predictions)}

    # 预测模式
    if mode == tf.estimator.ModeKeys.PREDICT:
        return tf.estimator.EstimatorSpec(mode=mode, predictions=predictions, export_outputs=export_outputs)

    # 损失计算
    with tf.compat.v1.variable_scope("loss-function-part"):
        epsilon = 1e-7
        click_weight = 0.14
        ctr_loss = -(1 - click_weight) / click_weight * labels["y"] * tf.math.log(pred + epsilon) - (
            1 - labels["y"]
        ) * tf.math.log(1 - pred + epsilon)
        loss = tf.reduce_mean(ctr_loss)

    # 评估模式
    if mode == tf.estimator.ModeKeys.EVAL:
        eval_metric_ops = {
            "auc_ctr": tf.compat.v1.metrics.auc(labels["y"], pred),
        }
        return tf.estimator.EstimatorSpec(
            mode=mode,
            predictions=predictions,
            loss=loss,
            eval_metric_ops=eval_metric_ops,
        )

    # 训练模式
    if mode == tf.estimator.ModeKeys.TRAIN:
        train_op = build_optimizer(loss, params)
        return tf.estimator.EstimatorSpec(mode=mode, predictions=predictions, loss=loss, train_op=train_op)
    else:
        raise ValueError("mode should be 'train' or 'eval' or 'infer'")


if __name__ == "__main__":
    tf.enable_control_flow_v2()
    tf.enable_resource_variables()
    model_config = define_flags()
    logger = setup_logger(model_config, MODEL_NAME)
    if model_config.dt_dir == "":
        model_config.dt_dir = (date.today() + timedelta(-1)).strftime("%Y%m%d")
    logger.info("FLAGS: " + str(model_config))
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.INFO)
    tf.compat.v1.app.run(main=lambda argv: main(argv[0], model_fn, logger, "prob"), argv=[model_config])
