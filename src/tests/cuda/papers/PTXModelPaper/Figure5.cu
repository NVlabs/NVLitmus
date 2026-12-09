// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int x;
__device__ cuda::atomic<int> y;

__device__ void d0_b0_t0() {
    x = 1;
    y.store(1, cuda::memory_order_release);
}
__device__ void d0_b1_t1() {
    int r1 = y.load(cuda::memory_order_acquire);
    int r2 = x;
    assume(r1 == 1);
    assert(r2 != 0);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/papers/PTXModelPaper/Figure5.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:y = 1, line 16:x = 1 }
