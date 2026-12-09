// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// MP across blocks, replicated by --layout: block 0 releases flag, block 1 acquires.
#include <cuda/atomic>
__device__ int data;
__device__ cuda::atomic<int> flag;
__device__ void mp() {
    if (blockIdx.x == 0) {
        data = 42;
        flag.store(1, cuda::memory_order_release);
    }
    if (blockIdx.x == 1) {
        int tmp = flag.load(cuda::memory_order_acquire);
        assume(tmp == 1);
        assert(data == 42);
    }
}

// RUN: nvlitmus --all --succinct --experimental --layout 2blocks_1threads ../src/tests/cuda/layout/mp_blocks.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 14:flag = 1, line 15:data = 42, line 8:flag = 1 }
