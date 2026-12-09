// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Store Buffering: verifies that stores can be buffered and reordered in the absence of synchronization
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release);
    int r0 = y.load(cuda::memory_order_acquire);
    assume(r0 == 0);
}

__device__ void d0_b1_t1() {
    y.store(1, cuda::memory_order_release);
    int r1 = x.load(cuda::memory_order_acquire);
    permit(r1 == 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/SB.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 11:y = 0, line 17:x = 0 }
// CHECK: 2: { line 11:y = 0, line 17:x = 1 }
