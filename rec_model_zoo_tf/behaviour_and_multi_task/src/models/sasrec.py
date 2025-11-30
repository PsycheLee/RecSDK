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

import sys
import os
import random
from datetime import datetime

root_path = os.path.abspath(__file__)
root_path = os.path.sep.join(root_path.split(os.path.sep)[:-4])
sys.path.append(root_path)

import tensorflow as tf
import pytz

import utils
from utils import build_optimizer, main, define_common_flag, check_args
from common import setup_logger

tf.compat.v1.enable_control_flow_v2()
tf.compat.v1.enable_resource_variables()
tf.compat.v1.set_random_seed(2024)
random.seed(2024)

MODEL_NAME = "SasRec"


def define_flags():
    """为SASRec模型定义特定的命令行参数"""
    model_conf = tf.app.flags.FLAGS
    define_common_flag(MODEL_NAME)
    tf.app.flags.DEFINE_string("optimizer", "Adam", "optimizer type {Adam, Adagrad, GD, Momentum}")
    tf.app.flags.DEFINE_integer("num_blocks", 2, "Number of transformer blocks.")
    tf.app.flags.DEFINE_integer("num_heads", 1, "Number of attention heads.")
    tf.app.flags.DEFINE_float("dropout_rate", 0.2, "Dropout rate.")
    tf.app.flags.DEFINE_float("l2_emb", 0.0, "L2 regularization on embeddings.")
    tf.app.flags.DEFINE_boolean("norm_first", False, "Apply layer norm before attention/FFN.")
    tf.app.flags.DEFINE_string("dt_dir", "", "data dt partition")
    tf.app.flags.DEFINE_string(
        "servable_model_dir", f"../model/serving/{MODEL_NAME}/", "export servable code for TensorFlow Serving"
    )
    tf.app.flags.DEFINE_boolean("clear_existing_model", True, "clear existing code or not")
    tf.app.flags.DEFINE_string("log_level", "DEBUG", "log level {DEBUG, INFO, WARNING, ERROR, CRITICAL}")
    check_args(model_conf)
    return model_conf


def point_wise_feed_forward(inputs, embedding_size, dropout_rate, is_training):
    """
    TensorFlow 实现的 PointWiseFeedForward，等同于PyTorch版本中的1D卷积。
    """
    with tf.compat.v1.variable_scope("ffn", reuse=tf.compat.v1.AUTO_REUSE):
        # Inner layer
        outputs = tf.layers.conv1d(inputs, filters=embedding_size, kernel_size=1, activation=tf.nn.relu, name="conv1")
        outputs = tf.layers.dropout(outputs, rate=dropout_rate, training=is_training)
        # Outer layer
        outputs = tf.layers.conv1d(outputs, filters=embedding_size, kernel_size=1, name="conv2")
        outputs = tf.layers.dropout(outputs, rate=dropout_rate, training=is_training)
        return outputs


def multihead_attention(queries, keys, params, is_training):
    """
    TensorFlow 实现的 Multi-Head Attention。
    """
    num_units = params.embedding_size
    num_heads = params.num_heads
    dropout_rate = params.dropout_rate
    with tf.compat.v1.variable_scope("multihead_attention", reuse=tf.compat.v1.AUTO_REUSE):
        # Linear projections
        Q = tf.layers.dense(queries, num_units, activation=None, name="Q")  # (B, T_q, C)
        K = tf.layers.dense(keys, num_units, activation=None, name="K")  # (B, T_k, C)
        V = tf.layers.dense(keys, num_units, activation=None, name="V")  # (B, T_k, C)

        # Split and concat for num_heads
        Q_ = tf.concat(tf.split(Q, num_heads, axis=2), axis=0)  # (B*H, T_q, C/H)
        K_ = tf.concat(tf.split(K, num_heads, axis=2), axis=0)  # (B*H, T_k, C/H)
        V_ = tf.concat(tf.split(V, num_heads, axis=2), axis=0)  # (B*H, T_k, C/H)

        # Multiplication
        outputs = tf.matmul(Q_, tf.transpose(K_, [0, 2, 1]))  # (B*H, T_q, T_k)
        outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

        # Key masking
        key_masks = tf.sign(tf.reduce_sum(tf.abs(keys), axis=-1))  # (B, T_k)
        key_masks = tf.tile(key_masks, [num_heads, 1])  # (B*H, T_k)
        key_masks = tf.tile(tf.expand_dims(key_masks, 1), [1, tf.shape(queries)[1], 1])  # (B*H, T_q, T_k)
        paddings = tf.ones_like(outputs) * (-(2**32) + 1)
        outputs = tf.where(tf.equal(key_masks, 0), paddings, outputs)

        # Causality (Future blinding)
        diag_vals = tf.ones_like(outputs[0, :, :])  # (T_q, T_k)
        tril = tf.linalg.band_part(diag_vals, -1, 0)  # Lower triangular matrix
        masks = tf.tile(tf.expand_dims(tril, 0), [tf.shape(outputs)[0], 1, 1])  # (B*H, T_q, T_k)
        paddings = tf.ones_like(masks) * (-(2**32) + 1)
        outputs = tf.where(tf.equal(masks, 0), paddings, outputs)

        # Activation
        outputs = tf.nn.softmax(outputs)
        # Dropout
        outputs = tf.layers.dropout(outputs, rate=dropout_rate, training=is_training)
        # Weighted sum
        outputs = tf.matmul(outputs, V_)  # (B*H, T_q, C/H)
        # Restore shape
        outputs = tf.concat(tf.split(outputs, num_heads, axis=0), axis=2)  # (B, T_q, C)
        # Residual connection
        outputs += queries

    return outputs


def model_fn(features: dict, labels: dict, mode: tf.estimator.ModeKeys, params: object) -> tf.estimator.EstimatorSpec:
    """
    SASRec 的模型函数 (model_fn)。
    """
    is_training = mode == tf.estimator.ModeKeys.TRAIN

    # 1. 定义 Embedding 表
    item_num = utils.spec["vocab_length"]["110_14"]
    item_emb_w = tf.compat.v1.get_variable(
        "item_emb_w", [item_num + 2, params.embedding_size], initializer=tf.random_normal_initializer(stddev=0.01)
    )
    poss_emb_w = tf.compat.v1.get_variable(
        "pos_emb_w",
        [params.max_seq_len + 1, params.embedding_size],
        initializer=tf.random_normal_initializer(stddev=0.01),
    )

    # 2. 准备输入序列 (seq, pos, neg)
    # features['110_14'] 是一个形状为 [batch_size, seq_len] 的张量，代表物品序列
    # 全体数值+1，将填充值-1变为0
    shop_id_seq = features["110_14"] + 1

    # 创建输入序列 (log_seqs) -> [item1, item2, ..., item_{T-1}]
    log_seqs = shop_id_seq[:, :-1]

    # 创建正样本序列 (pos_seqs) -> [item2, item3, ..., item_T]
    pos_seqs = shop_id_seq[:, 1:]

    # 创建负样本序列 (neg_seqs) -> [random_item, random_item, ...]
    neg_seqs = tf.random.uniform(tf.shape(pos_seqs), minval=1, maxval=item_num + 1, dtype=tf.int64)

    # 3. Embedding Lookup 和 Positional Encoding
    seqs_emb = tf.nn.embedding_lookup(item_emb_w, log_seqs)

    seqs_emb *= params.embedding_size**0.5  # Scale

    # Positional embedding
    poss_ids = tf.range(1, tf.shape(log_seqs)[1] + 1)
    poss_ids = tf.tile(tf.expand_dims(poss_ids, 0), [tf.shape(log_seqs)[0], 1])
    poss_emb = tf.nn.embedding_lookup(poss_emb_w, poss_ids)

    seqs_emb += poss_emb
    seqs_emb = tf.layers.dropout(seqs_emb, rate=params.dropout_rate, training=is_training)

    # 4. Transformer 块
    for i in range(params.num_blocks):
        with tf.compat.v1.variable_scope(f"num_blocks_{i}"):
            # Self-attention
            if params.norm_first:
                seqs_emb_norm = tf.contrib.layers.layer_norm(seqs_emb, begin_norm_axis=2, scope="ln_1")
                seqs_emb = multihead_attention(
                    queries=seqs_emb_norm,
                    keys=seqs_emb_norm,
                    params=params,
                    is_training=is_training,
                )

                # Feed forward
                seqs_emb_norm = tf.contrib.layers.layer_norm(seqs_emb, begin_norm_axis=2, scope="ln_2")
                ffn_output = point_wise_feed_forward(
                    seqs_emb_norm, params.embedding_size, params.dropout_rate, is_training
                )
                seqs_emb += ffn_output
            else:
                seqs_emb = multihead_attention(
                    queries=seqs_emb,
                    keys=seqs_emb,
                    params=params,
                    is_training=is_training,
                )
                seqs_emb = tf.contrib.layers.layer_norm(seqs_emb, begin_norm_axis=2, scope="ln_1")

                # Feed forward
                ffn_output = point_wise_feed_forward(seqs_emb, params.embedding_size, params.dropout_rate, is_training)
                seqs_emb += ffn_output
                seqs_emb = tf.contrib.layers.layer_norm(seqs_emb, begin_norm_axis=2, scope="ln_2")

    log_feats = seqs_emb  # (B, T-1, C)

    # 5. PREDICT 模式
    if mode == tf.estimator.ModeKeys.PREDICT:
        # 取最后一个时间步的输出，与所有物品的 embedding 计算内积，得到所有物品的分数
        last_item_feat = log_feats[:, -1, :]  # (B, C)
        all_item_embs = item_emb_w[1:, :]  # (item_num, C)

        logits_all = tf.matmul(last_item_feat, all_item_embs, transpose_b=True)  # (B, item_num)

        predictions = {"logits": logits_all, "top_k": tf.nn.top_k(logits_all, k=10)[1]}  # 推荐 Top 10 物品
        export_outputs = {
            tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY: tf.estimator.export.PredictOutput(predictions)
        }
        return tf.estimator.EstimatorSpec(mode=mode, predictions=predictions, export_outputs=export_outputs)

    # 6. 计算损失 (TRAIN 和 EVAL 模式)
    pos_embs = tf.nn.embedding_lookup(item_emb_w, pos_seqs)  # (B, T-1, C)
    neg_embs = tf.nn.embedding_lookup(item_emb_w, neg_seqs)  # (B, T-1, C)

    pos_logits = tf.reduce_sum(log_feats * pos_embs, axis=-1)  # (B, T-1)
    neg_logits = tf.reduce_sum(log_feats * neg_embs, axis=-1)  # (B, T-1)

    # 使用 mask 忽略 padding 部分的损失
    mask = tf.cast(tf.not_equal(log_seqs, 0), tf.float32)

    pos_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(pos_logits), logits=pos_logits)
    neg_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.zeros_like(neg_logits), logits=neg_logits)

    loss_per_item = (pos_loss + neg_loss) * mask
    loss = tf.reduce_sum(loss_per_item) / tf.reduce_sum(mask)

    # L2 正则化
    if params.l2_emb > 0:
        reg_loss = params.l2_emb * (tf.nn.l2_loss(seqs_emb) + tf.nn.l2_loss(pos_embs) + tf.nn.l2_loss(neg_embs))
        loss += reg_loss

    # 7. 定义 train_op 和 eval_metric_ops
    train_op = None
    if is_training:
        train_op = build_optimizer(loss, params)

    eval_metric_ops = {
        "accuracy": tf.compat.v1.metrics.accuracy(
            labels=tf.ones_like(pos_logits, dtype=tf.int64),
            predictions=tf.cast(tf.greater(pos_logits, neg_logits), dtype=tf.int64),
            weights=mask,
        ),
        "auc": tf.compat.v1.metrics.auc(
            labels=tf.reshape(tf.concat([tf.ones_like(pos_logits), tf.zeros_like(neg_logits)], axis=1), [-1]),
            predictions=tf.reshape(tf.concat([tf.sigmoid(pos_logits), tf.sigmoid(neg_logits)], axis=1), [-1]),
            weights=tf.reshape(tf.concat([mask, mask], axis=1), [-1]),
        ),
    }

    return tf.estimator.EstimatorSpec(mode=mode, loss=loss, train_op=train_op, eval_metric_ops=eval_metric_ops)


if __name__ == "__main__":
    model_config = define_flags()
    logger = setup_logger(model_config, MODEL_NAME)
    china_tz = pytz.timezone("Asia/Shanghai")
    model_config.model_dir = model_config.model_dir + datetime.now(china_tz).strftime("%Y%m%d")
    logger.info("FLAGS: " + str(model_config.flag_values_dict()))
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.INFO)
    tf.compat.v1.app.run(main=lambda argv: main(argv[0], model_fn, logger, "topk"), argv=[model_config])
