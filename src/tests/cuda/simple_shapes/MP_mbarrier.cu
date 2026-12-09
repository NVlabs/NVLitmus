// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>

__device__ int data;

__device__ void grid_2threads() {
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    if (threadIdx.x == 0) {
        init(&barrier, 2);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        data = 42;
    }
    barrier.arrive_and_wait();
    if (threadIdx.x == 1) {
        assert(data == 42);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP_mbarrier.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 19:data = 42 }
