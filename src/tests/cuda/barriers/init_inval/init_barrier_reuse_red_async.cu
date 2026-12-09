// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

// A test that initialises and uses two mbarriers in one shared array.

// OUTCOME: bar[1] is initialised with with a weak write of 1 to the expected and pending arrival counts.
// RATIONALE: mbarrier.init sets the phase, the pending and expected arrival counts and
// the tx-count, whatever the location held before.
// Here the second mbarrier's location may hold stale data before its init,
// which must have no effect on the initialised mbarrier.
// This test explores whether reusing an mbarrier causes issues.
// Specifically this test checks that the expected arrival count is not stale.
// Such stale data would only be detected in the second phase of a barrier as the first phase only uses the arrival thread count, tx count, and phase bit.
// This test shows that the PTX model forbids such an outcome.
// This test does red async ops.

#pragma nv_diag_suppress static_var_with_dynamic_init

__device__ void d0_b0_t0() {
    namespace cg = cooperative_groups;

    __shared__ cuda::barrier<cuda::thread_scope_block> bar[2];
    init(&bar[0], 1);
    init(&bar[1], 1);

    cg::cluster_group cluster = cg::this_cluster();
    uint64_t *bar_ptr2 = cuda::device::barrier_native_handle(bar[1]);
    __shared__ int a;
    __shared__ int b;

    // phase 0 - assuming tx count, phase bit, and pending thread counts are zero
    cuda::ptx::red_async(cuda::ptx::op_add, &a, 1, bar_ptr2);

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

    // phase flips to 1, now the pending thread count is assigned the (stale) expected thread count.
    cuda::ptx::red_async(cuda::ptx::op_add, &b, 2, bar_ptr2);

    complete = cuda::ptx::mbarrier_arrive_expect_tx(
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

    assert(b == 2); // PASS

    // ie the program does not hang according to the PTX model
}

// RUN: nvlitmus --all --succinct ../src/tests/cuda/barriers/init_inval/init_barrier_reuse_red_async.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 50:a = 1, line 68:b = 2 }
