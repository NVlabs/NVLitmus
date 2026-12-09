// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// this is how to correctly use mbarrier with st.async
// across multiple threads.

//This is oversyncrhonised because:
// 1) we use barrier.cluster.arrive + wait
// 2) we use mbarrier arrive expect_tx release
// 3) we use ld.acquire
// 4) it uses cluster.sync

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1.

// RATIONALE: This is the correct use of mbarrier with st.async, however it is oversynchronised in the ways described above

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
    cluster.sync();

    if (threadIdx.x == 1) {
        cuda::ptx::st_async(&a, 1, bar_ptr);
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

        assert(a == 1);
    }
}
// RUN: nvlitmus --all --succinct ../src/tests/cuda/barriers/mbarrier_async/st.async.multithread.oversync.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 53:a = 1 }
