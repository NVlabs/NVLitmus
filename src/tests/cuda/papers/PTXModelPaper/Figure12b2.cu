// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

// follows the paper text, using CUDA.

__device__ void d0_b0_t0() {
    x = 42;
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b1_t0() {
    int r1 = y.fetch_add(1, cuda::memory_order_acquire);
    assume(r1 == 1);
    y.store(2, cuda::memory_order_relaxed);
}

__device__ void d0_b2_t2() {
    while(y.load(cuda::memory_order_acquire) != 2) {}
    int r3 = x;
    assert(r3 == 42);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/papers/PTXModelPaper/Figure12b2.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 16:y = 1, line 23:x = 42 }
