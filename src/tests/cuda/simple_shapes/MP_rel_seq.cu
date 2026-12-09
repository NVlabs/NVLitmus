// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int data;
__device__ cuda::atomic<int> flag;

__device__ void d0_b0_t0() {
    data = 42;
    int val = 1;
    asm("st.release.gpu.u32 [%0], %1;" ::"l"(&flag), "r"(val) : "memory");
    flag.store(2, cuda::memory_order_relaxed);
}
__device__ void d0_b1_t0() {
    int tmp;
    asm("ld.acquire.gpu.u32 %0, [%1];" : "=r"(tmp) : "l"(&flag) : "memory");
    assume(tmp == 2);
    assert(data == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP_rel_seq.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 17:flag = 2, line 18:data = 42 }
