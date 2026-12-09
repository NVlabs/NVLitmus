// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>

__device__ void d0_b0_t0() {
    __shared__ int smem;

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/barrier_cluster.cu
// CHECK: Permitted: 0
