// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests CoWR pattern: t0 writes x=1 then reads x
#include <cuda/atomic>

__device__ cuda::atomic<int> x;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release);
    int r0 = x.load(cuda::memory_order_acquire);
    assume(r0 == 2);
    int r1 = x.load(cuda::memory_order_relaxed);
    assert(r1 != 1);
}

__device__ void d0_b0_t1() {
    x.store(2, cuda::memory_order_release);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/CoWR_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:x = 2, line 13:x = 2 }
