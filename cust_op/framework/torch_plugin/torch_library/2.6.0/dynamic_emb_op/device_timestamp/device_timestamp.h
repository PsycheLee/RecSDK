/**
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once

#include <ATen/Tensor.h>

/**
 * @brief 获取设备时间戳（设备cycle数）
 * @return 包含时间戳的张量（标量）
 */
at::Tensor device_timestamp_npu();