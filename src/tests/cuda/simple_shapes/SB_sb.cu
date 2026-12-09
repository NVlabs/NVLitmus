// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Store-Buffer pattern in same block: each thread writes to one variable then reads from another
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    // First thread writes to x then reads from y
    x.store(1, cuda::memory_order_release);
    int r0 = y.load(cuda::memory_order_acquire);
    assume(r0 == 0);
}

__device__ void d0_b0_t1() {
    // Second thread writes to y then reads from x
    y.store(1, cuda::memory_order_release);
    int r1 = x.load(cuda::memory_order_acquire);
    permit(r1 == 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/SB_sb.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 12:y = 0, line 19:x = 0 }
// CHECK: 2: { line 12:y = 0, line 19:x = 1 }
