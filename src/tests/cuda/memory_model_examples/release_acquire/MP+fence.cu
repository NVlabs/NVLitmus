// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int message = 0;
__device__ cuda::atomic<int> flag = 0;

__device__ void d0_b0_t0() {
    message = 42;
    cuda::atomic_thread_fence(cuda::memory_order_release);
    flag.store(1, cuda::memory_order_relaxed);
}

__device__ void d0_b0_t1() {
    while(flag.load(cuda::memory_order_relaxed) == 0);
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    int r1 = message;
    assert(r1 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/release_acquire/MP+fence.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 18:message = 42 }
