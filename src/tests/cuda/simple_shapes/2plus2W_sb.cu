// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests 2+2 Write pattern: each thread writes to both variables
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    // First thread writes to x then y
    x.store(1, cuda::memory_order_release);
    y.store(2, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    // Second thread writes to y then x
    y.store(1, cuda::memory_order_release);
    x.store(2, cuda::memory_order_release);

    // Load values and check ordering
    int r0 = y.load(cuda::memory_order_acquire);
    int r1 = x.load(cuda::memory_order_acquire);
    assume(r0 == 1);
    permit(r1 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/2plus2W_sb.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 22:y = 1, line 23:x = 1 }
// CHECK: 2: { line 22:y = 1, line 23:x = 2 }
