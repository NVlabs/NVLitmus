// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Test SB_gpu_a_ag_T_ga_a_s32

// Store Buffering (SB) Test
// Operates on 2 shared variables of type s32, which are zero-initialised
// The first thread
// Writes the value flag to 42 via proxy generic
// Emits a fence via the proxyA::generic proxy
// Reads data via proxy proxyA into register r0
// On a different thread in a different CTA/block, but the same device (d0_b1_t0)
// Writes the value data to 42 via proxy proxyA
// Reads flag via proxy generic into register r1
// Emits a fence via the generic::proxyA proxy
// The assertions check if r0 == 0 && r1 == 0

#include <cuda/atomic>
__device__ int data;
__device__ cuda::atomic<int> flag;

__device__ void d0_b0_t0() {
    {
    int val = 42;
    asm("st.relaxed.gpu.s32 [%0], %1;" ::"l"(&flag), "r"(val) : "memory");
    }
    asm("fence.proxy.proxyA::generic.release.gpu;" ::: "memory");
    int r0;
    asm("ld.weak.proxy::proxyA.s32 %0, [%1];" : "=r"(r0) : "l"(&data) : "memory");
    permit(r0 != 0);
}
__device__ void d0_b1_t0() {
    {
    int val = 42;
    asm("st.weak.proxy::proxyA.s32 [%0], %1;" ::"l"(&data), "r"(val) : "memory");
    }
    asm("fence.proxy.generic::proxyA.acquire.gpu;" ::: "memory");
    int r1;
    asm("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(r1) : "l"(&flag) : "memory");
    permit(r1 == 0);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/generated/cuda/SB/gpu_a_ag_T_ga_a_s32.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 4
// CHECK: 1: { line 29:data = 0, line 39:flag = 0 }
// CHECK: 2: { line 29:data = 0, line 39:flag = 42 }
// CHECK: 3: { line 29:data = 42, line 39:flag = 0 }
// CHECK: 4: { line 29:data = 42, line 39:flag = 42 }
