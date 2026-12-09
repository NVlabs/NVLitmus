// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Test CoWR_ababu32

// Coherent Write Read (CoWR) Test
// Operates on 1 shared variable of type u32, which are zero-initialised
// The first thread
// Writes the value data to 42 via proxy proxyA
// Emits a fence via the proxyB proxy
// Emits a fence via the proxyA proxy
// Reads data via proxy proxyB into register r0
// The assertions check if r0 == 42

#include <cuda/atomic>
__device__ uint32_t data;

__device__ void CoWR_ababu32() {
    {
    uint32_t val = 42;
    asm("st.weak.proxy::proxyA.u32 [%0], %1;" ::"l"(&data), "r"(val) : "memory");
    }
    asm("fence.proxy.proxyB;" ::: "memory");
    asm("fence.proxy.proxyA;" ::: "memory");
    uint32_t r0;
    asm("ld.weak.proxy::proxyB.u32 %0, [%1];" : "=r"(r0) : "l"(&data) : "memory");
    permit(!r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/generated/cuda/CoWR/ababu32.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 0
