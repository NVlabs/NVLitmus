// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Load Buffering with store buffer: verifies that loads can be reordered with respect to stores in presence of store buffer
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    int r0 = x.load(cuda::memory_order_acquire);
    y.store(1, cuda::memory_order_release);
    assume(r0 == 1);
}

__device__ void d0_b0_t1() {
    int r0 = y.load(cuda::memory_order_acquire);
    x.store(1, cuda::memory_order_release);
    assert(r0 != 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/LB_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:x = 1, line 17:y = 0 }
