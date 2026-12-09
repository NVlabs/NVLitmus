// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_relaxed);
}

__device__ void d0_b1_t1() {
    int r1 = x.load(cuda::memory_order_relaxed);
    x = 2;
    int r2 = x;
    assume(r1 == 1);
    assert(r2 != 1);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/papers/PTXModelPaper/Figure9b.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:x = 1, line 16:x = 2 }
