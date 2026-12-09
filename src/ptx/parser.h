// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.h"
#include "ptx/program.h"

namespace rubigi {
namespace ptx {

std::shared_ptr<Program> parsePTX(std::string text, bool simpleptx = false,
                                  std::string layout = "");

}  // namespace ptx
}  // namespace rubigi
