// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Independent Read Write Into Write pattern: t0 writes x=2; t1 reads x then writes y=1; t2 writes y=2; t3 reads y then writes x=1
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x.store(2, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    int r0 = x.load(cuda::memory_order_acquire);
    y.store(1, cuda::memory_order_release);
    assume(r0 == 2);
}

__device__ void d0_b0_t2() {
    y.store(2, cuda::memory_order_release);
}

__device__ void d0_b0_t3() {
    int r0 = y.load(cuda::memory_order_acquire);
    x.store(1, cuda::memory_order_release);
    assume(r0 == 2);
    int r1 = x.load(cuda::memory_order_acquire);
    assume(r1 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/IRWIW_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:x = 2, line 25:y = 2, line 27:x = 1 }
