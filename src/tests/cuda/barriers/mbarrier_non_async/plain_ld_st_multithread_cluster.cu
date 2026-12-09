// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1.

// RATIONALE: Blocks in the same cluster hand off a plain store with an mbarrier. One thread stores to the other block's a and arrives on the other block's mbarrier through .shared::cluster. The other block's thread waits on its own mbarrier, then reads a.

__device__ void test_2blocks_2threads() {
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    if (threadIdx.x == 0) {
        a = 0; // Initial value of a
        init(&bar, 1);
    }

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    cluster.sync();

    if (blockIdx.x == 1 && threadIdx.x == 0) {
        cuda::ptx::barrier_cluster_arrive();
        cuda::ptx::barrier_cluster_wait();
        while (!cuda::ptx::mbarrier_try_wait_parity(
            cuda::ptx::sem_acquire,
            cuda::ptx::scope_cluster,
            bar_ptr,
            0));
        assert(a == 1); // PASS
    }

    if (blockIdx.x == 0 && threadIdx.x == 1) {
        uint64_t *dst_m = cluster.map_shared_rank(bar_ptr, 1);
        int *dst_a = cluster.map_shared_rank(&a, 1);
        *dst_a = 1;

        cuda::ptx::mbarrier_arrive(
            cuda::ptx::sem_release,
            cuda::ptx::scope_cluster,
            cuda::ptx::space_cluster,
            dst_m,
            1);
        cuda::ptx::barrier_cluster_arrive();
    }
}
// RUN: nvlitmus --all --succinct ../src/tests/cuda/barriers/mbarrier_non_async/plain_ld_st_multithread_cluster.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 17:a = 0, line 17:a = 1, line 27:a = 0, line 27:a = 1, line 35:a = 1, line 38:a = 0, line 38:a = 1 }
