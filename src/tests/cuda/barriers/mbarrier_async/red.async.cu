// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// this is how to correctly use mbarrier and red

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1.

// RATIONALE: This is the correct use of mbarrier with red.async using a single thread that issues an asynchronous op and then waits on the value written by that op to become visible to the issuing thread.

__device__ void d0_b0_t0() {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    init(&bar, 1);

    cuda::ptx::red_async(cuda::ptx::op_add, &a, 1, bar_ptr);

    uint64_t complete = cuda::ptx::mbarrier_arrive_expect_tx(
        cuda::ptx::sem_release,
        cuda::ptx::scope_cluster,
        cuda::ptx::space_shared,
        bar_ptr,
        sizeof(int));

    while(!cuda::ptx::mbarrier_try_wait(
        cuda::ptx::sem_acquire,
        cuda::ptx::scope_cluster,
        bar_ptr,
        complete));

    assert(a == 1); // PASS
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_async/red.async.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 38:a = 1 }
