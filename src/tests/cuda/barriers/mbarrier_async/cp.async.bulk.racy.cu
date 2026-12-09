// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

__device__ int g = 1;

__device__ void d0_b0_t0() {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    uint64_t *bar_ptr = cuda::device::barrier_native_handle(bar);
    __shared__ int a;
    init(&bar, 1);

    cuda::ptx::cp_async_bulk(
        cuda::ptx::space_cluster,
        cuda::ptx::space_global,
        &a, &g, sizeof(int), bar_ptr);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_async/cp.async.bulk.racy.cu
// CHECK: Permitted: 0
