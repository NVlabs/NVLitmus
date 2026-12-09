// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x = 42;
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b1_t0() {
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst);
    int r1 = y.load(cuda::memory_order_acquire);
    r1++;
    y.store(r1, cuda::memory_order_relaxed);
    // see 12b3
    assume(r1 == 2);
    y.store(2, cuda::memory_order_relaxed);
}

__device__ void d0_b2_t2() {
    int r2 = y.load(cuda::memory_order_acquire);
    int r3 = x;
    assume(r2 == 2);
    permit(r3 != 42);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/papers/PTXModelPaper/Figure12b.cu
// CHECK: Permitted: 2
// CHECK: 1: { line 18:y = 2, line 25:y = 2, line 26:x = 0 }
// CHECK: 2: { line 18:y = 2, line 25:y = 2, line 26:x = 42 }
