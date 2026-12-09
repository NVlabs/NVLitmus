// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1.

// RATIONALE: This is the correct use of mbarrier with cp.async using a single thread that issues an asynchronous op and then waits on the value written by that op to become visible to the issuing thread.

//This is what a correct cp.async looks like

__device__ int g = 1;

__device__ void d0_b0_t0() {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    init(&bar, 1);

    asm("cp.async.ca.shared::cta.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(&a)), "l"(&g) : "memory");
    asm("cp.async.mbarrier.arrive.shared.b64 [%0];" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");

    uint64_t complete = cuda::ptx::mbarrier_arrive(
        cuda::ptx::sem_release,
        cuda::ptx::scope_cluster,
        cuda::ptx::space_shared,
        bar_ptr,
        1);

    while(!cuda::ptx::mbarrier_try_wait(
        cuda::ptx::sem_acquire,
        cuda::ptx::scope_cluster,
        bar_ptr,
        complete));

    assert(a == 1); // PASS
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_non_async/cp.async.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 41:a = 1 }
