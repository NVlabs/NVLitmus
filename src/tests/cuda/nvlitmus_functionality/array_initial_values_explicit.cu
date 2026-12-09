// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A complete byte array initializer retains each explicit value.
#include <cstdint>

__device__ uint8_t values[4] = {1, 7, 63, 127};

__device__ void d0_b0_t0() {
    assert(values[0] == 1);
    assert(values[1] == 7);
    assert(values[2] == 63);
    assert(values[3] == 127);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/nvlitmus_functionality/array_initial_values_explicit.cu
// CHECK-NOT: FAIL
// CHECK: Permitted: 0
