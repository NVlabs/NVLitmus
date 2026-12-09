// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// In the ABI https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/index.html#atomics-application-binary-interface
// we map c++ rmw.sc to PTX fence.sc; atom.acq_rel, this test checks that mappings holds.

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    int r0 = x.load(cuda::memory_order_relaxed);
    y.fetch_add(1, cuda::memory_order_seq_cst);
    assume(r0 == 1);
}

__device__ void d0_b1_t1() {
    int r1 = y.load(cuda::memory_order_relaxed);
    x.fetch_add(1, cuda::memory_order_seq_cst);
    assert(r1 != 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/ABI/rmw.sc.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 13:x = 1, line 19:y = 0 }
