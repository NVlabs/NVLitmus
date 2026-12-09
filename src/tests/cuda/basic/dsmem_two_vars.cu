// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>

__device__ void foo_2blocks() {
    __shared__ int x;
    __shared__ int y;

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int clusterBlockRank = cluster.block_rank();

    x = 42;
    y = 7;

    cluster.sync();

    int dst_block_rank = 1 - clusterBlockRank;
    int* remote_x = cluster.map_shared_rank(&x, dst_block_rank);
    int* remote_y = cluster.map_shared_rank(&y, dst_block_rank);

    assert(*remote_x == 42);
    assert(*remote_y == 7);

    cluster.sync();
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/dsmem_two_vars.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 22:x = 42, line 23:y = 7 }
