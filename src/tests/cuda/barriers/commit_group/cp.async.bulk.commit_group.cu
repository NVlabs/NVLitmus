// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: The assertions pass, that is the only outcome allowed is when g==1 and h==1.

// RATIONALE: This is the correct use of cp.async.bulk_group using a single thread that issues two asynchronous ops and then uses wait_group to wait on the value written by the ops to become visible to the issuing thread.

__device__ int g = 0;
__device__ int h = 0;

__device__ void d0_b0_t0() {
    __shared__ int a;
    __shared__ int b;
    a = 1;
    b = 1;
    cuda::ptx::fence_proxy_async();

    cuda::ptx::cp_async_bulk(
        cuda::ptx::space_global,
        cuda::ptx::space_shared,
        &g, &a, sizeof(int32_t));
    cuda::ptx::cp_async_bulk(
        cuda::ptx::space_global,
        cuda::ptx::space_shared,
        &h, &b, sizeof(int32_t));

    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>());

    assert(g == 1); // PASS
    assert(h == 1); // PASS
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/commit_group/cp.async.bulk.commit_group.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 35:g = 1, line 36:h = 1 }
