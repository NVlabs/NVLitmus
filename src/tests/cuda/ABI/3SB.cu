// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Three-thread store buffering (3SB) with seq_cst atomics; z is block-scoped and
// t2 and t3 share a block. The PTX model forbids all three loads reading 0.
#include <cuda/atomic>

__device__ cuda::atomic<int, cuda::thread_scope_device> x;
__device__ cuda::atomic<int, cuda::thread_scope_device> y;
__device__ cuda::atomic<int, cuda::thread_scope_block> z;

__device__ void d0_b0_t1() {
    int a = 0;
    x.store(1, cuda::memory_order_seq_cst);
    a = y.load(cuda::memory_order_seq_cst);
    assume(a == 0);
}

__device__ void d0_b1_t2() {
    int b = 0;
    y.store(1, cuda::memory_order_seq_cst);
    b = z.load(cuda::memory_order_seq_cst);
    assume(b == 0);
}

__device__ void d0_b1_t3() {
    int c = 0;
    z.store(1, cuda::memory_order_seq_cst);
    c = x.load(cuda::memory_order_seq_cst);
    assert(c != 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/ABI/3SB.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:y = 0, line 22:z = 0, line 29:x = 1 }
