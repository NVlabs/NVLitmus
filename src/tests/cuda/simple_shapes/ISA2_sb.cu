// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Indirect Synchronization with 2 variables
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y, z;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release);
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    while(y.load(cuda::memory_order_acquire) == 0);
    z.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t2() {
    while(z.load(cuda::memory_order_acquire) == 0);
    int r1 = x.load(cuda::memory_order_acquire);
    assert(r1 != 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/ISA2_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 21:x = 1 }
