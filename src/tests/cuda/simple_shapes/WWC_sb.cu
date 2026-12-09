// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Write-Write-Causality: verifies that a write followed by another write maintains causality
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
    int r1 = y.load(cuda::memory_order_acquire);
    x.store(1, cuda::memory_order_release);
    assume(r1 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/WWC_sb.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:x = 2, line 21:y = 1 }
