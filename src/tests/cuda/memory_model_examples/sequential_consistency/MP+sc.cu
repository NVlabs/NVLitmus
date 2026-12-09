// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> message = 0;
__device__ cuda::atomic<int> flag = 0;

__device__ void d0_b0_t0() {
    message.store(42, cuda::memory_order_seq_cst);
    flag.store(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    while(flag.load(cuda::memory_order_seq_cst) == 0);
    int r0 = message.load(cuda::memory_order_seq_cst);
    assert(r0 == 42);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/sequential_consistency/MP+sc.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 16:message = 42 }
