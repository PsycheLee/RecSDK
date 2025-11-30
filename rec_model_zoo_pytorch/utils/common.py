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

from sklearn.metrics import roc_auc_score
import torch


def evaluate_model(model, features, labels, device):
    """评估模型性能"""
    model.eval()
    with torch.no_grad():
        # 将数据移到设备
        features = {k: v.to(device) for k, v in features.items()}
        labels = {k: v.to(device) for k, v in labels.items()}

        predictions = model(features)

        # 计算AUC
        res = {}
        if features.get("ctr", None) is not None:
            ctr_auc = roc_auc_score(labels["y"].cpu().numpy(), predictions["ctr"].cpu().numpy())
            res["ctr_auc"] = ctr_auc

        if features.get("ctcvr", None) is not None:
            ctcvr_auc = roc_auc_score(labels["z"].cpu().numpy(), predictions["ctcvr"].cpu().numpy())
            res["ctcvr_auc"] = ctcvr_auc

        # 计算CVR AUC（只在点击样本上）
        if features.get("cvr", None) is None:
            return res

        ctr_mask = labels["y"] > 0
        if ctr_mask.sum() <= 0:
            return res

        cvr_labels = labels["z"][ctr_mask]
        cvr_predictions = predictions["cvr"][ctr_mask]
        if len(torch.unique(cvr_labels)) > 1:  # 确保有正负样本
            cvr_auc = roc_auc_score(cvr_labels.cpu().numpy(), cvr_predictions.cpu().numpy())
            res["cvr_auc"] = cvr_auc

        return res
