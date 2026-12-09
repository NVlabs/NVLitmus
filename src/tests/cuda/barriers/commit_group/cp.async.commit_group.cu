// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>

#pragma nv_diag_suppress static_var_with_dynamic_init

__device__ int g = 1;
__device__ int h = 1;

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1 and b==1.

// RATIONALE: This is the correct use of mbarrier with cp.async using a single thread that issues two asynchronous op and then waits on the value written by that op to become visible to the issuing thread.

//This is what a correct cp.async looks like
// does 2 copies
// puts them in a commit group and waits on their completion

__device__ void d0_b0_t0() {
    __shared__ int a;
    __shared__ int b;

    asm("cp.async.ca.shared::cta.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(&a)), "l"(&g) : "memory");
    asm("cp.async.ca.shared::cta.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(&b)), "l"(&h) : "memory");
    asm("cp.async.commit_group;" :: : "memory");
    asm("cp.async.wait_all;" :: : "memory");

    assert(a == 1); // PASS
    assert(b == 1); // PASS
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/commit_group/cp.async.commit_group.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 28:a = 1, line 29:b = 1 }
