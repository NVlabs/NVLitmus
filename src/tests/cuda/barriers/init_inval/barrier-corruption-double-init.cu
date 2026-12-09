// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// An mbarrier must be invalidated before its location is re-initialised.
// OUTCOME: The assertions pass, that is the only outcome allowed is when a==1 and b==2.

// RATIONALE: This test invalidates the barrier after use and before the next use,
// so the second init is legal

__device__ void d0_b0_t0() {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    __shared__ int b;
    init(&bar, 1);

    cuda::ptx::st_async(&a, 1, bar_ptr); // Initialize new barrier for first time in this location

    uint64_t complete = cuda::ptx::mbarrier_arrive_expect_tx(
        cuda::ptx::sem_release,
        cuda::ptx::scope_cluster,
        cuda::ptx::space_shared,
        bar_ptr,
        sizeof(int));
    // the barrier is now in use

    while(!cuda::ptx::mbarrier_try_wait(
        cuda::ptx::sem_acquire,
        cuda::ptx::scope_cluster,
        bar_ptr,
        complete));

    assert(a == 1); // PASS

    asm("mbarrier.inval.shared.b64 [%0];" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
    // mbarrier.inval, per programming model
    // required before the location is initialised again

    init(&bar, 1); // Initialize next barrier in same location
    cuda::ptx::st_async(&b, 2, bar_ptr);

    uint64_t complete2 = cuda::ptx::mbarrier_arrive_expect_tx(
        cuda::ptx::sem_release,
        cuda::ptx::scope_cluster,
        cuda::ptx::space_shared,
        bar_ptr,
        sizeof(int));

    while(!cuda::ptx::mbarrier_try_wait(
        cuda::ptx::sem_acquire,
        cuda::ptx::scope_cluster,
        bar_ptr,
        complete2));

    assert(b == 2); // PASS
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/init_inval/barrier-corruption-double-init.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 1
// CHECK: 1: { line 40:a = 1, line 62:b = 2 }
