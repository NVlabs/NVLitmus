// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x;
__device__ cuda::atomic<int> y;

__device__ void d0_b0_t0() {
    // Write data with release semantics
    x.store(1, cuda::memory_order_release);
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    int r0 = 0;
    int r1 = 0;
    // Wait for y with acquire semantics
    while (y.load(cuda::memory_order_acquire) == 0) {}
    // Read data with acquire semantics
    r1 = x.load(cuda::memory_order_acquire);
    // With release-acquire, we should see the updated value
    assert(r1 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 22:x = 1 }
