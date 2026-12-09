// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Test CoWR_gabau32

// Coherent Write Read (CoWR) Test
// Operates on 1 shared variable of type u32, which are zero-initialised
// The first thread
// Writes the value data to 42 via proxy generic
// Emits a fence via the proxyA proxy
// Emits a fence via the proxyB proxy
// Reads data via proxy proxyA into register r0
// The assertions check if r0 == 42

#include <cuda/atomic>
__device__ uint32_t data;

__device__ void CoWR_gabau32() {
    {
    uint32_t val = 42;
    asm("st.weak.u32 [%0], %1;" ::"l"(&data), "r"(val) : "memory");
    }
    asm("fence.proxy.proxyA;" ::: "memory");
    asm("fence.proxy.proxyB;" ::: "memory");
    uint32_t r0;
    asm("ld.weak.proxy::proxyA.u32 %0, [%1];" : "=r"(r0) : "l"(&data) : "memory");
    assert(r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/generated/cuda/CoWR/gabau32.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 26:data = 42 }
