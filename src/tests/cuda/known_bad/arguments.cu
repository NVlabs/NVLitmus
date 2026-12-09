// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>

__device__ void foo(uint64_t* x, uint32_t* y) {
    *y = *x;
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/known_bad/arguments.cu
// CHECK: Permitted: 0
