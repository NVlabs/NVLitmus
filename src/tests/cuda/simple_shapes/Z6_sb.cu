// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Z6 pattern: t0 writes x=2,y=1; t1 reads y then writes z=1; t2 writes z=2,x=1 then reads x
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y, z;

__device__ void d0_b0_t0() {
    x.store(2, cuda::memory_order_release);
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    int r0 = y.load(cuda::memory_order_acquire);
    z.store(1, cuda::memory_order_release);
    assume(r0 == 1);
}

__device__ void d0_b0_t2() {
    int r0 = z.load(cuda::memory_order_acquire);
    assume(r0 == 1);
    x.store(1, cuda::memory_order_release);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/Z6_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 16:y = 1, line 21:z = 1 }
