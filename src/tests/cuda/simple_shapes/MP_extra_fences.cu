// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int data;
__device__ cuda::atomic<int, cuda::thread_scope_device> flag;

__device__ void d0_b0_t0() {
    data = 42;
    cuda::atomic_thread_fence(cuda::memory_order_release);
    flag.store(1, cuda::memory_order_release);
}

__device__ void d0_b1_t0() {
    while (flag.load(cuda::memory_order_acquire) == 0)
        ;
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    assert(data == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP_extra_fences.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 18:data = 42 }
