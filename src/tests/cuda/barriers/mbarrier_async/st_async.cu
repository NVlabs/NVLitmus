// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cuda_awbarrier_primitives.h>

namespace cg = cooperative_groups;

__device__ void foo_2blocks() {
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ int data;
    int* d = cluster.map_shared_rank(&data, 1);

    __shared__ uint64_t barrier;
    uint64_t* b = cluster.map_shared_rank(&barrier, 1);

    if (blockIdx.x == 1) {
        asm volatile("mbarrier.init.b64 [%0], 2;" ::"l"(b) : "memory");
        asm volatile("fence.proxy.async;" ::: "memory");
    }

    cluster.sync();

    if (blockIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.release.cluster.b64 _, [%0], 4;"
                     :
                     : "l"(b)
                     : "memory");
        asm volatile("st.async.u32 [%0], 42, [%1];"
                     :
                     : "l"(d), "l"(b)
                     : "memory");
    } else {
        uint64_t state;
        asm volatile("mbarrier.arrive.release.cluster.b64 %0, [%1];"
                     : "=l"(state)
                     : "l"(b)
                     : "memory");

        int done = 0;
        while (done == 0) {
            asm volatile(R"({
                 .reg .pred       P;
                 mbarrier.try_wait.acquire.cluster.b64 P, [%1], %2;
                 selp.b32 %0, 1, 0, P;})"
                         : "=r"(done)
                         : "l"(b), "l"(state));
        }
        assert(data == 42);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_async/st_async.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 49:data = 42 }
