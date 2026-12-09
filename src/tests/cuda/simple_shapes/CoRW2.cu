// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x;

__device__ void d0_b0_t0() {
    int r0 = x.load(cuda::memory_order_acquire);
    x.store(1, cuda::memory_order_release);
    int r1 = x.load(cuda::memory_order_relaxed);
    assume(r0 == 2);
    assert(r1 != 2);
}

__device__ void d0_b1_t1() {
    x.store(2, cuda::memory_order_release);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/CoRW2.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:x = 2, line 12:x = 1 }
