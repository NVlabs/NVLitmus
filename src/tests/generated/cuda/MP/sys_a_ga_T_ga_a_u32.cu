// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Test MP_sys_a_ga_T_ga_a_u32

// Message Passing (MP) Test
// Operates on 2 shared variables of type u32, which are zero-initialised
// The first thread
// Writes the value data to 42 via proxy proxyA
// Emits a fence via the generic::proxyA proxy
// Writes the value flag to 1 via proxy generic
// On a different thread in a different CTA/block and different device (d1_b0_t0)
// Reads flag via proxy generic into register r0
// Emits a fence via the generic::proxyA proxy
// Reads data via proxy proxyA into register r1
// The assertions check if r0 == 42 && r1 == 0

#include <cuda/atomic>
__device__ uint32_t data;
__device__ cuda::atomic<uint32_t> flag;

__device__ void d0_b0_t0() {
    {
    uint32_t val = 42;
    asm("st.weak.proxy::proxyA.u32 [%0], %1;" ::"l"(&data), "r"(val) : "memory");
    }
    asm("fence.proxy.generic::proxyA.release.sys;" ::: "memory");
    {
    uint32_t val = 1;
    asm("st.relaxed.sys.u32 [%0], %1;" ::"l"(&flag), "r"(val) : "memory");
    }
}
__global__ void d1_b0_t0() {
    uint32_t r0;
    asm("ld.relaxed.sys.u32 %0, [%1];" : "=r"(r0) : "l"(&flag) : "memory");
    assume(r0 == 1);
    asm("fence.proxy.generic::proxyA.acquire.sys;" ::: "memory");
    uint32_t r1;
    asm("ld.weak.proxy::proxyA.u32 %0, [%1];" : "=r"(r1) : "l"(&data) : "memory");
    permit(r1 != 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/generated/cuda/MP/sys_a_ga_T_ga_a_u32.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 2
// CHECK: 1: { line 35:flag = 1, line 39:data = 0 }
// CHECK: 2: { line 35:flag = 1, line 39:data = 42 }
