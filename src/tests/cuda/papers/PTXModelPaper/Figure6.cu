// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int x, y;

__device__ void d0_b0_t0() {
    x = 1;
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst);
    int r1 = y;
    assume(r1 == 0);
}
__device__ void d0_b1_t1() {
    y = 1;
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst);
    int r2 = x;
    assert(r2 != 0);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/papers/PTXModelPaper/Figure6.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 1
// CHECK: 1: { line 11:y = 0, line 17:x = 1 }
