// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>

__device__ int data;

__device__ void d0_b0_t0() {
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    init(&barrier, 1);
    barrier.arrive();
    data = 42;
    barrier.arrive_and_wait();
    assert(data == 42);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_non_async/mbarrier.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 13:data = 42 }
