// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// this is how to correctly use mbarrier with red.async
// across multiple threads.

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1.

// RATIONALE: This is the correct use of mbarrier with red.async where one thread emits a st async and the other uses the mbarrier to set expected counts and wait until the async op has completed. The mbarrier bar itself is declared and initialised in thread d0_b0_t0 and accessed from t1 in the same cta

__device__ void test_2threads() {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    if (threadIdx.x == 0) {
        init(&bar, 1);
    }

    // needed to sync across blocks
    __syncthreads();

    if (threadIdx.x == 1) {
        cuda::ptx::red_async(cuda::ptx::op_add, &a, 1, bar_ptr);
    }

    uint64_t complete = cuda::ptx::mbarrier_arrive_expect_tx(
        cuda::ptx::sem_release,
        cuda::ptx::scope_cluster,
        cuda::ptx::space_shared,
        bar_ptr,
        sizeof(int));

    if (threadIdx.x == 0) {
        while(!cuda::ptx::mbarrier_try_wait(
            cuda::ptx::sem_acquire,
            cuda::ptx::scope_cluster,
            bar_ptr,
            complete));

        assert(a == 1); // PASS
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_async/red.async.multithread.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 47:a = 1 }
