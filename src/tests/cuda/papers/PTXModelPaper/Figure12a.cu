// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> x, y;

__device__ void d0_b0_t0() {
    x = 42;
    y.store(1, cuda::memory_order_release);
}

__device__ void d0_b1_t1() {
    int r1 = y.fetch_add(1, cuda::memory_order_seq_cst);
    assume(r1 == 1);
    y.store(2, cuda::memory_order_relaxed);
}

__device__ void d0_b2_t2() {
    int r2 = y.load(cuda::memory_order_acquire);
    int r3 = x;
    assume(r2 == 2);
    permit(r3 == 0 || r3 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/papers/PTXModelPaper/Figure12a.cu
// fetch_add(seq_cst) lowers via the CUDA ABI to `fence.sc; atom.acquire`
// (see Figure12b2.sptx for the PTX counterpart). The leading fence.sc
// provides release cumulativity and atom.acquire closes the chain, so
// x = 42 is forced.
// CHECK: Permitted: 1
// CHECK: 1: { line 14:y = 1, line 21:y = 2, line 22:x = 42 }
