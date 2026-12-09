// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// An array without an explicit initializer is zero-initialized.
#include <cstdint>

__device__ uint8_t values[4];

__device__ void d0_b0_t0() {
    assert(values[0] == 0);
    assert(values[1] == 0);
    assert(values[2] == 0);
    assert(values[3] == 0);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/nvlitmus_functionality/array_initial_values_zero.cu
// CHECK-NOT: FAIL
// CHECK: Permitted: 0
