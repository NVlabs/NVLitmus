// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests CoRR pattern
#include <cuda/atomic>

__device__ cuda::atomic<int> x;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    int r0 = x.load(cuda::memory_order_acquire);
    int r1 = x.load(cuda::memory_order_acquire);
    assume(r0 == 1);
    assert(r1 != 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/CoRR_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:x = 1, line 16:x = 1 }
