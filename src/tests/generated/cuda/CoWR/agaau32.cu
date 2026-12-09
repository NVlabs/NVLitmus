// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Test CoWR_agaau32

// Coherent Write Read (CoWR) Test
// Operates on 1 shared variable of type u32, which are zero-initialised
// The first thread
// Writes the value data to 42 via proxy proxyA
// Emits a fence via the generic proxy
// Emits a fence via the proxyA proxy
// Reads data via proxy proxyA into register r0
// The assertions check if r0 == 42

#include <cuda/atomic>
__device__ uint32_t data;

__device__ void CoWR_agaau32() {
    {
    uint32_t val = 42;
    asm("st.weak.proxy::proxyA.u32 [%0], %1;" ::"l"(&data), "r"(val) : "memory");
    }
    asm("fence.proxy.proxyA;" ::: "memory");
    uint32_t r0;
    asm("ld.weak.proxy::proxyA.u32 %0, [%1];" : "=r"(r0) : "l"(&data) : "memory");
    assert(r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/generated/cuda/CoWR/agaau32.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 25:data = 42 }
