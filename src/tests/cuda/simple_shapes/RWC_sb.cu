// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Read-Write-Causality pattern
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    int r0 = x.load(cuda::memory_order_acquire);
    int r1 = y.load(cuda::memory_order_acquire);
    assume(r0 == 1);
    assume(r1 == 0);
}

__device__ void d0_b0_t2() {
    y.store(1, cuda::memory_order_release);
    int r0 = x.load(cuda::memory_order_acquire);
    permit(r0 == 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/RWC_sb.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 15:x = 1, line 16:y = 0, line 22:x = 0 }
// CHECK: 2: { line 15:x = 1, line 16:y = 0, line 22:x = 1 }
