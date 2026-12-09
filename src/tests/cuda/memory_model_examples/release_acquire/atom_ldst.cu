// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x = 0;
__device__ int y = 0;
__device__ int z = 0;

__device__ void d0_b0_t0() {
    y = 1;
    cuda::atomic_thread_fence(cuda::memory_order_release);
    x.load(cuda::memory_order_relaxed);
    x.store(1, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    int r0 = z;
    permit(r0 == 0 || r0 == 1);
}

__device__ void d0_b0_t1() {
    z = 1;
    cuda::atomic_thread_fence(cuda::memory_order_release);
    x.load(cuda::memory_order_relaxed);
    x.store(1, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    int r0 = y;
    permit(r0 == 0 || r0 == 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/release_acquire/atom_ldst.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 4
// CHECK: 1: { line 16:z = 0, line 26:y = 0 }
// CHECK: 2: { line 16:z = 0, line 26:y = 1 }
// CHECK: 3: { line 16:z = 1, line 26:y = 0 }
// CHECK: 4: { line 16:z = 1, line 26:y = 1 }
