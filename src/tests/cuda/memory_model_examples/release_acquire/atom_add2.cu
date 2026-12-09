// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x = 0;
__device__ int y = 0;
__device__ int z = 0;

__device__ void d0_b0_t0() {
    y = 1;
    cuda::atomic_thread_fence(cuda::memory_order_release);
    x.fetch_add(0, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    int r0 = z;
    assume(r0 == 1);
}

__device__ void d0_b0_t1() {
    z = 1;
    cuda::atomic_thread_fence(cuda::memory_order_release);
    x.fetch_add(0, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    int r1 = y;
    permit(r1 == 0 || r1 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/release_acquire/atom_add2.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 2
// CHECK: 1: { line 15:z = 1, line 24:y = 0 }
// CHECK: 2: { line 15:z = 1, line 24:y = 1 }
