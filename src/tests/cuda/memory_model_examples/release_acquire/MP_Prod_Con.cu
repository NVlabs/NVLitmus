// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// Initially:
__device__ int data = 0;
__device__ cuda::atomic<int> pflag = 0, cflag = 0;

// unbounded loops not supported, unroll three times.

__device__ void d0_b0_t0() {
    pflag.store(1,cuda::memory_order_relaxed);
    while(pflag.load(cuda::memory_order_acquire) == 0);
    pflag.store(0, cuda::memory_order_relaxed);
    data++;
    cflag.store(1, cuda::memory_order_release);
    while(pflag.load(cuda::memory_order_acquire) == 0);
    pflag.store(0, cuda::memory_order_relaxed);
    data++;
    cflag.store(1, cuda::memory_order_release);
    while(pflag.load(cuda::memory_order_acquire) == 0);
    pflag.store(0, cuda::memory_order_relaxed);
    data++;
    cflag.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    int local = 0;
    while(cflag.load(cuda::memory_order_acquire) == 0);
    cflag.store(0, cuda::memory_order_relaxed);
    local++;
    assert(data == local);
    pflag.store(1, cuda::memory_order_release);
    while(cflag.load(cuda::memory_order_acquire) == 0);
    cflag.store(0, cuda::memory_order_relaxed);
    local++;
    assert(data == local);
    pflag.store(1, cuda::memory_order_release);
    while(cflag.load(cuda::memory_order_acquire) == 0);
    cflag.store(0, cuda::memory_order_relaxed);
    local++;
    assert(data == local);
    pflag.store(1, cuda::memory_order_release);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/release_acquire/MP_Prod_Con.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 32:data = 1, line 37:data = 2, line 42:data = 3 }
