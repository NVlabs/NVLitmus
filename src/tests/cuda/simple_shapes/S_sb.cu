// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests Store pattern: verifies store ordering with non-atomic operations
#include <cuda/atomic>

__device__ cuda::atomic<int> x;
__device__ int y;

__device__ void d0_b0_t0() {
    // Write to x with release then non-atomic write to y
    x.store(2, cuda::memory_order_release);
    y = 1;
}

__device__ void d0_b0_t1() {
    // Read y non-atomically then write to x with release
    int r0 = y;
    x.store(1, cuda::memory_order_release);
    permit(r0 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/S_sb.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 2
// CHECK: 1: { line 19:y = 0 }
// CHECK: 2: { line 19:y = 1 }
