// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Independent Reads of Independent Writes: two threads write to different variables while two other threads observe the writes in different orders
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t2() {
    int r0 = x.load(cuda::memory_order_acquire);
    int r1 = y.load(cuda::memory_order_acquire);
    assume(r0 == 1);
    assume(r1 == 0);
}

__device__ void d0_b0_t3() {
    int r0 = y.load(cuda::memory_order_acquire);
    int r1 = x.load(cuda::memory_order_acquire);
    assume(r0 == 1);
    permit(r1 == 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/IRIW_sb.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 19:x = 1, line 20:y = 0, line 26:y = 1, line 27:x = 0 }
// CHECK: 2: { line 19:x = 1, line 20:y = 0, line 26:y = 1, line 27:x = 1 }
