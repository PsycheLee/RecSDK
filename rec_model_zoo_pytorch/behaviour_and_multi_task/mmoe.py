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

import os
import sys
import logging

import torch
import torch.nn as nn
from deepctr_torch.inputs import DenseFeat
from deepctr_torch.models import MMOE
from easydict import EasyDict as edict

root_path = os.path.abspath(__file__)
root_path = os.path.sep.join(root_path.split(os.path.sep)[:-2])
sys.path.append(root_path)

from datasets.aliccp import load_data, infer_with_generate_data
from utils.handler import ModelHandler, get_params, get_opts


class MMOEHandler(nn.Module):
    def __init__(self, params, spec) -> None:
        super().__init__()
        self.spec = spec
        self.params = params
        self.feature_columns = []
        var_len_feat_key = self.spec["multi_hot_fields"] + self.spec["special_fields"]
        for key in self.spec["one_hot_fields"]:
            feat = DenseFeat(key, dimension=params.embedding_size)
            self.feature_columns.append(feat)
        for key in self.spec["multi_hot_fields"]:
            feat = DenseFeat(key, dimension=params.embedding_size)
            self.feature_columns.append(feat)
        for key in self.spec["special_fields"]:
            feat = DenseFeat(key, dimension=params.embedding_size)
            self.feature_columns.append(feat)
        self.emb_weights = {}
        for key, vocab_len in self.spec["vocab_length"].items():
            self.emb_weights[key] = torch.nn.Embedding.from_pretrained(
                torch.normal(mean=0, std=(2 / 512) ** 0.5, size=(vocab_len + 1, params.embedding_size))
            ).to(self.params.device)

        self.model = MMOE(
            dnn_feature_columns=self.feature_columns,
            num_experts=params.num_experts,
            expert_dnn_hidden_units=params.expert_dnn_hidden_size,
            tower_dnn_hidden_units=params.tower_dnn_hidden_size,
            device=self.params.device,
        )

    def forward(self, features, mode="train"):
        embeddings = []
        for key in self.spec["one_hot_fields"]:
            tmp_emb = self.emb_weights.get(key)
            embeddings.append(torch.reshape(tmp_emb(features[key]), [-1, 1, params.embedding_size]).squeeze(dim=1))
        for key in self.spec["multi_hot_fields"]:
            feature_dense = features.get(key)
            feature_dense = torch.where(feature_dense == -1, torch.zeros_like(feature_dense), feature_dense)
            embeddings.append(torch.sum(self.emb_weights[key](feature_dense), dim=1))
        for key in self.spec["special_fields"]:
            feature_sparse = features.get(key)
            sparse_marsk = (feature_sparse >= 0).to(torch.float32)[..., None]
            feature_sparse = torch.where(feature_sparse == -1, torch.zeros_like(feature_sparse), feature_sparse)
            sparse_lookup_embedding = self.emb_weights[key](feature_sparse) * sparse_marsk
            embeddings.append(torch.sum(sparse_lookup_embedding, dim=1))

        input_features = torch.concat(embeddings, dim=1)
        res = self.model(input_features)
        return {"ctr": res[:, 0], "ctcvr": res[:, 1]}

    def loss(self, pred, labels):
        epsilon = 1e-7
        click_weight = 0.14
        conversion_weight = 0.023
        y_ctr = pred["ctr"]
        y_ctcvr = pred["ctcvr"]
        ctr_loss = -(1 - click_weight) / click_weight * labels["y"] * torch.log(y_ctr + epsilon) - (
            1 - labels["y"]
        ) * torch.log(1 - y_ctr + epsilon)
        ctr_loss = torch.mean(ctr_loss)

        ctcvr_loss = -(1 - conversion_weight) / conversion_weight * labels["z"] * torch.log(y_ctcvr + epsilon) - (
            1 - labels["z"]
        ) * torch.log(1 - y_ctcvr + epsilon)
        ctcvr_loss = torch.mean(ctcvr_loss)
        return ctr_loss + ctcvr_loss


if __name__ == "__main__":
    params = get_params()
    params.update(
        edict(
            {
                "reuse_hash": True,
                "hash_bits": 32,
                "num_experts": 8,
                "expert_dnn_hidden_size": (512, 256),
                "tower_dnn_hidden_size": (128, 64),
                "model": "mmoe",
            }
        )
    )
    params = get_opts(sys.argv, params)
    logging.info(params)
    train_loader, test_loader, val_loader, spec = load_data(params)
    model = MMOEHandler(params, spec).to(params.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)

    handler = ModelHandler(params, model, optimizer, train_loader, test_loader, val_loader)

    handler.run()
