// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// Initially:
__device__ cuda::atomic<int> message = 0;
__device__ cuda::atomic<int> flag = 0;
__device__ volatile int r0 = 0;
__device__ volatile int r1 = 0;

__device__ void d0_b0_t0() {
    message.store(42, cuda::memory_order_relaxed);
    flag.store(1, cuda::memory_order_relaxed);
}

__device__ void d0_b0_t1() {
    while (flag.load(cuda::memory_order_relaxed) == 0);
    r0 = message.load(cuda::memory_order_relaxed);
    assert(r0 == 0 || r0 == 42);
}

__device__ void d0_b0_t2() {
    while (flag.load(cuda::memory_order_relaxed) == 0);
    r1 = message.load(cuda::memory_order_relaxed);
    assert(r1 == 0 || r1 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP2Crlx_w_shared.cu
// CHECK: Permitted: 4
// CHECK: 1: { line 19:r0 = 0, line 25:r1 = 0 }
// CHECK: 2: { line 19:r0 = 0, line 25:r1 = 42 }
// CHECK: 3: { line 19:r0 = 42, line 25:r1 = 0 }
// CHECK: 4: { line 19:r0 = 42, line 25:r1 = 42 }
