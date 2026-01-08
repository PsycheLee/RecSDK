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

import numpy as np
import torch
from utils.handler import TestHandler


INPUT_TYPE = {
    'LONG': int,
    'FLOAT32': np.float32,
}


class TestFakeDataHandler(TestHandler):
    def __init__(self, params):
        super().__init__(params)

    def generate_data(self, batch_size):
        features = {}
        device = self.params.device
        for key, val in self.params.input_shapes.items():
            val = [val[0] * batch_size] + val[1:]
            features[key] = np.random.random(size=val).astype(INPUT_TYPE[self.params.input_type])
            features[key] = torch.tensor(features[key]).to(device)
        return features


class TestSIMDataHandler(TestHandler):
    def __init__(self, params):
        super().__init__(params)

    def generate_data(self, batch_size):
        features = {}
        device = self.params.device
        num_samples = batch_size

        feature_specs = {
            'user_behavior_seq': (
                'randn',
                (num_samples, 1000, 512),    # seq_len=1000, embedding_dim=512
                {}
            ),
            'target_item_emb': (
                'randn',
                (num_samples, 512),           # embedding_dim=512
                {}
            ),
            'behavior_categories': (
                'randint',
                (0, 100, (num_samples, 1000)),  # num_categories=100, seq_len=1000
                {}
            ),
            'time_intervals': (
                'randint',
                (0, 100, (num_samples, 200)),   # time_intervals=200
                {}
            ),
            'user_features': (
                'randn',
                (num_samples, 512), # embedding_dim=512
                {}
            ),
            'target_ctrs': (
                'randint',
                (0, 2, (num_samples, 1)),
                {'cast_float': True}  # 需要转成 float
            ),
        }

        for name, (gen_type, args, extra_kwargs) in feature_specs.items():
            if gen_type == 'randn':
                tensor = torch.randn(*args, device=device)
            elif gen_type == 'randint':
                low, high, shape = args
                tensor = torch.randint(low, high, shape, device=device)
            else:
                raise ValueError(f"Unknown generator type: {gen_type}")

            # 处理附加要求，例如转 float
            if extra_kwargs.get('cast_float'):
                tensor = tensor.float()

            features[name] = tensor

        return features

