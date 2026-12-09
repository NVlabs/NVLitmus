// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ volatile int data;

__device__ void d0_b0_t0() {
    data = 1;
    data = 2;
    data = 3;
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/vol_writes2.cu
// CHECK: Permitted: 0
