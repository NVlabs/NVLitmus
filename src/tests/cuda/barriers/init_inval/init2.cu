// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

// A test that initialises and uses two mbarriers in one shared array.

// OUTCOME: bar[1] is initialised with with a weak write of 1 to the expected and pending arrival counts.
// RATIONALE: mbarrier.init sets the phase, the pending and expected arrival counts and
// the tx-count, whatever the shared memory held before, so phase 0 of bar[1] completes
// after one arrival and the 4 bytes of the st.async, and try_wait then succeeds.
// The load after the wait therefore sees the async store: a == 1.
// This test shows that the PTX model forbids any other outcome.

#pragma nv_diag_suppress static_var_with_dynamic_init

__device__ void d0_b0_t0() {
    namespace cg = cooperative_groups;

    __shared__ cuda::barrier<cuda::thread_scope_block> bar[2];
    init(&bar[0], 1);
    init(&bar[1], 1);

    cg::cluster_group cluster = cg::this_cluster();
    uint64_t *bar_ptr2 = cuda::device::barrier_native_handle(bar[1]);
    __shared__ int a;

    cuda::ptx::st_async(&a, 1, bar_ptr2);

    uint64_t complete = cuda::ptx::mbarrier_arrive_expect_tx(
        cuda::ptx::sem_release,
        cuda::ptx::scope_cluster,
        cuda::ptx::space_shared,
        bar_ptr2,
        sizeof(int));

    while(!cuda::ptx::mbarrier_try_wait(
        cuda::ptx::sem_acquire,
        cuda::ptx::scope_cluster,
        bar_ptr2,
        complete));

    assert(a == 1); // PASS
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/init_inval/init2.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 44:a = 1 }
