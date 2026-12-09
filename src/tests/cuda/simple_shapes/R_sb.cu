// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Read pattern: verifies that multiple threads can read the same variable consistently
#include <cuda/atomic>

__device__ cuda::atomic<int> x;
__device__ cuda::atomic<int> y;

__device__ void d0_b0_t0() {
    // First thread writes to x then y
    x.store(1, cuda::memory_order_release);
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    // Second thread writes to y then reads from x
    y.store(2, cuda::memory_order_release);
    int r0 = x.load(cuda::memory_order_acquire);
    permit(r0 == 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/R_sb.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 19:x = 0 }
// CHECK: 2: { line 19:x = 1 }
