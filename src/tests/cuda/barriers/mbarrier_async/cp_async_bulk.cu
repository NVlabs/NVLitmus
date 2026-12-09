// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>

__device__ int g;

__device__ void foo_2threads() {
    __shared__ int s;
    __shared__ cuda::barrier<cuda::thread_scope_block> b;

    int ss = static_cast<int>(__cvta_generic_to_shared(&s));
    int bs = static_cast<int>(__cvta_generic_to_shared(&b));

    if (threadIdx.x == 0) {
        init(&b, 2);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        g = 42;
        asm volatile("fence.proxy.async;" ::: "memory");
        asm volatile(
            "mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], 4;"
            :
            : "r"(bs)
            : "memory");
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
            "[%0], [%1], 4, [%2];"
            :
            : "r"(ss), "l"(&g), "r"(bs)
            : "memory");
    } else {
        b.arrive_and_wait();
        assert(s == 42);
        permit(g != 42);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/mbarrier_async/cp_async_bulk.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 2
// CHECK: 1: { line 36:s = 42, line 37:g = 0 }
// CHECK: 2: { line 36:s = 42, line 37:g = 42 }
