// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int x;
__device__ char y;

__device__ void d0_b0_t0() {
    x = y + 1;
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/nvlitmus_functionality/widening.cu
// CHECK: Permitted: 0
