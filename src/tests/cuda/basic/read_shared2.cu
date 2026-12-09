// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ void d0_b0_t0() {
    __shared__ int x;
    *(volatile int*)(&x);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/read_shared2.cu
// CHECK: Permitted: 0
