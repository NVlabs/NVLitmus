// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> counter = 0;

__device__ void d0_b0_t0() {
    int r0 = counter.fetch_add(1, cuda::memory_order_relaxed);
    assume(r0 == 0);
}

__device__ void d0_b0_t1() {
    int r1 = counter.fetch_add(1, cuda::memory_order_relaxed);
    assume(counter == 2);
    assert(r1 == 1);
}

// see also rmw
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/relaxed_accesses/rmw2.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 14:counter = 2, line 15:counter = 1, line 9:counter = 0 }
