// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// Initially
__device__ int message;
__device__ cuda::atomic<int> flag;

__device__ void d0_b0_t0() {
    message = 42; // st.weak
    flag.store(1, cuda::memory_order_seq_cst); // fence.sc; st.relaxed
}

__device__ void d0_b0_t1() {
    while(flag.load(cuda::memory_order_seq_cst) == 0); // fence.sc; ld.acquire
    int r0 = message; // ld.weak
    assert(r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/sequential_consistency/MP_seq_cst_weak.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 17:message = 42 }
