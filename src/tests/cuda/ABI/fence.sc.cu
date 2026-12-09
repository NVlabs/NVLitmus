// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// In the ABI https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/index.html#atomics-application-binary-interface
// we map c++ fence.sc to PTX fence.sc, this test checks that mappings holds.

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    int r0 = x.load(cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst);
    int r1 = y.load(cuda::memory_order_relaxed);
    assume(r0 == 1);
    assert(r1 != 0);
}



__device__ void d0_b1_t1() {
    y.store(1,cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst);
    x.store(1,cuda::memory_order_relaxed);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/ABI/fence.sc.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 14:x = 1, line 15:y = 1 }
