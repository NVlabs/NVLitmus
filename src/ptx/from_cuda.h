// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ptx/program.h"

namespace rubigi {
namespace ptx {

std::string ptxFromCUDA(std::string filename, bool disable_opts = false);

}  // namespace ptx
}  // namespace rubigi