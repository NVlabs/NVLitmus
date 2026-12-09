// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// Thread 0 copies a to global g with cp.async.bulk, commit_group and wait_group 0,
// then increments counter (release); thread 1 polls counter (acquire), then reads g.
// OUTCOME: The assertion passes, that is the only outcome allowed is when g==1

// RATIONALE: This is the correct use of cp.async.bulk bulk_group operations with an atomic counter to signal completion to another thread. Thread 1 should poll until counter is > 1 signalling that a async cp from a to g has completed. Since the counter add and the async ops are not ordered, the add must use release semantics

__device__ int g = 0;
__device__ cuda::atomic<int> counter = 0;

__device__ void d0_b0_t0() {
    __shared__ int a;
    a = 1;
    cuda::ptx::fence_proxy_async();

    cuda::ptx::cp_async_bulk(
        cuda::ptx::space_global,
        cuda::ptx::space_shared,
        &g, &a, sizeof(int32_t));

    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>());

    counter.fetch_add(1, cuda::memory_order_release);
}

__device__ void d0_b0_t1() {
    while(counter.load(cuda::memory_order_acquire) == 0);
    assert(g == 1); // PASS
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/commit_group/kernel_end_cp_red.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 36:g = 1 }
