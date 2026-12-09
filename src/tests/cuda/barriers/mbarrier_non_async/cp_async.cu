// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int g;

__device__ void d0_b0_t0() {
    __shared__ int s;

    g = 42;
    int ss = static_cast<int>(__cvta_generic_to_shared(&s));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(ss), "l"(&g)
                 : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    assert(s == 42);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_non_async/cp_async.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:s = 42 }
