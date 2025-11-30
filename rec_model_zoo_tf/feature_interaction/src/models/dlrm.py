#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
from typing import List

root_path = os.path.abspath(__file__)
root_path = os.path.sep.join(root_path.split(os.path.sep)[:-4])
sys.path.append(root_path)

import tensorflow as tf

import utils
from utils import define_common_flag, build_optimizer, main, define_common_flag, check_args, build_estimator_spec
from common import setup_logger

MODEL_NAME = "DLRM"


#################### CMD Arguments ####################
def define_flags():
    model_conf = tf.app.flags.FLAGS
    define_common_flag(MODEL_NAME)
    tf.app.flags.DEFINE_string("predict_layers", "1024,1024,512,256,1", "predict layers")
    model_conf.deep_layers = "512,256"
    check_args(model_conf)
    return model_conf


def embedding_layer(feat_ids: tf.Tensor, feat_emb_deep: tf.Tensor) -> tf.Tensor:
    """
    Build the embedding layer.

    Args:
        feat_ids (tf.Tensor): Feature IDs.
        feat_vals (tf.Tensor): Feature values.
        feat_emb_deep (tf.Tensor): Embedding weights.
        field_size (int): Number of fields.
        embedding_size (int): Embedding size.

    Returns:
        tf.Tensor: Embedding layer output.
    """
    embeddings_origin_deep = tf.nn.embedding_lookup(feat_emb_deep, feat_ids)  # None * F * E
    out_dims = embeddings_origin_deep.shape[1] * embeddings_origin_deep.shape[2]
    embeddings = tf.reshape(embeddings_origin_deep, shape=[-1, out_dims])
    return embeddings


def dot_interaction(inputs: tf.Tensor) -> tf.Tensor:
    num_features = tf.shape(inputs)[1]
    batch_size = tf.shape(inputs)[0]
    xactions = tf.matmul(inputs, inputs, transpose_b=True)
    ones = tf.ones_like(xactions, dtype=tf.float32)
    upper_tri_mask = tf.linalg.band_part(ones, 0, -1)

    activations = tf.where(condition=tf.cast(upper_tri_mask, tf.bool), x=tf.zeros_like(xactions), y=xactions)
    out_dim = num_features * num_features
    activations = tf.reshape(activations, (batch_size, out_dim))
    return activations


def deep_layer(deep_inputs: tf.Tensor, layers: List[int], output_dims) -> tf.Tensor:
    """
    Build the deep layer.

    Args:
        deep_inputs (tf.Tensor): Input tensor for the deep layer.
        layers (List[int]): List of layer sizes.

    Returns:
        tf.Tensor: Deep layer output.
    """
    for layer_i, _ in enumerate(layers):
        deep_inputs = tf.contrib.layers.fully_connected(
            inputs=deep_inputs, num_outputs=layers[layer_i], scope="mlp%d" % layer_i
        )
    deep_inputs = tf.contrib.layers.fully_connected(
        inputs=deep_inputs, num_outputs=int(output_dims), scope="mlp%d" % (layer_i + 1)
    )
    return deep_inputs


def prediction_layer(dense_embeddings: tf.Tensor, interaction_embeddings: tf.Tensor, layers: List[int]) -> tf.Tensor:
    """
    Build the prediction layer.

    Args:
        cross_inputs (tf.Tensor): Cross layer output.
        deep_inputs (tf.Tensor): Deep layer output.

    Returns:
        tf.Tensor: Prediction layer output.
    """
    fc_inputs = tf.concat([dense_embeddings, interaction_embeddings], axis=-1)
    for layer_i, output_dims in enumerate(layers):
        fc_inputs = tf.contrib.layers.fully_connected(
            inputs=fc_inputs, num_outputs=output_dims, activation_fn=tf.identity, scope="fc_out{}".format(layer_i)
        )
    return tf.reshape(fc_inputs, shape=[-1])


def model_fn(features, labels, mode, params):
    """
    Build Model function f(x) for Estimator.
    """
    # ------hyperparameters----
    field_size = params.field_size
    feature_size = params.feature_size
    embedding_size = params.embedding_size
    learning_rate = params.learning_rate
    deep_layers = list(map(int, params.deep_layers.split(",")))
    predict_layers = list(map(int, params.predict_layers.split(",")))

    # ------bulid weights------
    feat_emb_deep = tf.compat.v1.get_variable(
        name="emb_deep",
        shape=[feature_size, embedding_size],
        initializer=tf.random_normal_initializer(stddev=0.1),
    )

    # ------build feature-------
    feat_ids = features["feat_ids"]
    feat_ids = tf.reshape(feat_ids, shape=[-1, field_size])
    feat_vals = features["feat_vals"]
    feat_vals = tf.reshape(feat_vals, shape=[-1, field_size])

    # ------build f(x)------
    embeddings = embedding_layer(feat_ids, feat_emb_deep)
    dense_embeddings = deep_layer(feat_vals, deep_layers, embeddings.shape[-1])

    interaction_embeddings = tf.stack([dense_embeddings, embeddings], axis=1)
    interaction_output = dot_interaction(interaction_embeddings)
    y = prediction_layer(dense_embeddings, interaction_output, predict_layers)

    return build_estimator_spec(y_list=[y], mode=mode, labels=labels, params=params, learning_rate=learning_rate)


if __name__ == "__main__":
    model_config = define_flags()
    logger = setup_logger(model_config, MODEL_NAME)

    logger.info("FLAGS: " + str(model_config))
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.INFO)
    tf.compat.v1.app.run(main=lambda argv: main(argv[0], model_fn, logger), argv=[model_config])
