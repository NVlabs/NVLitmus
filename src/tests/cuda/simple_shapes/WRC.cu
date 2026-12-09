// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// Write-to-read causality (WRC) through acq_rel fences.

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x.store(1, cuda::memory_order_release); // ok because store; hb; ld;
}

__device__ void d0_b1_t1() {
    int r0 = x.load(cuda::memory_order_relaxed);
    if (r0 == 1) {
        cuda::atomic_thread_fence(cuda::memory_order_acq_rel);
        y.store(1, cuda::memory_order_relaxed);
    }
}

__device__ void d0_b1_t2() {
    int r1 = y.load(cuda::memory_order_relaxed);
    if (r1 == 1) {
        cuda::atomic_thread_fence(cuda::memory_order_acq_rel);
        int r2 = x;
        assert(r1 == 1 && r2 != 0);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/WRC.cu
// CHECK: Permitted: 3
// CHECK: 1: { line 15:x = 0, line 23:y = 0, line 26:x = 0 }
// CHECK: 2: { line 15:x = 1, line 23:y = 0, line 26:x = 0 }
// CHECK: 3: { line 15:x = 1, line 23:y = 1, line 26:x = 1 }
