// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: The assertion passes, that is the only outcome allowed is when a==1.

// RATIONALE: This is the correct use of mbarrier with plain loads and stores in the same block/CTA. One thread arrives and waits, and reads the shared value a. The other thead emits stores to a and uses mbarrier arrive/try_wait to loop until completion before also arriving at the barrier.


__device__ void test_2threads() {
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    if (threadIdx.x == 0) {
        a = 0; // Initial value of a
        init(&bar, 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        cuda::ptx::barrier_cluster_arrive();
        cuda::ptx::barrier_cluster_wait();
        assert(a == 1); // PASS
    }

    if (threadIdx.x == 1) {
        a = 1;
        uint64_t complete = cuda::ptx::mbarrier_arrive(
            cuda::ptx::sem_release,
            cuda::ptx::scope_cta,
            cuda::ptx::space_shared,
            bar_ptr,
            1);

        while(!cuda::ptx::mbarrier_try_wait(
            cuda::ptx::sem_acquire,
            cuda::ptx::scope_cta,
            bar_ptr,
            complete));
        cuda::ptx::barrier_cluster_arrive();
    }
}
// RUN: nvlitmus --all --succinct ../src/tests/cuda/barriers/mbarrier_non_async/plain_ld_st_multithread.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 26:a = 1, line 29:a = 0 }
