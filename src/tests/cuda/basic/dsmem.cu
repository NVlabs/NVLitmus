// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>

__device__ void foo_2blocks() {
    __shared__ int smem;

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int clusterBlockRank = cluster.block_rank();

    smem = 42;

    cluster.sync();

    int dst_block_rank = 1 - clusterBlockRank;
    int* dst_smem = cluster.map_shared_rank(&smem, dst_block_rank);

    assert(*dst_smem == 42);

    cluster.sync();
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/dsmem.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 19:smem = 42 }
