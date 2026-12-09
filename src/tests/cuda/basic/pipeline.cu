// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>

__device__ int global_buf[32] = {0};

__device__ void with_barrier(size_t size) {
    global_buf[threadIdx.x] = 42;
    __shared__ int shared_buf[32];
    __shared__ cuda::barrier<cuda::thread_scope::thread_scope_block> barrier;

    init(&barrier, 1);
    cuda::memcpy_async(shared_buf, global_buf, sizeof(int), barrier);
    barrier.arrive_and_wait();

    assert(shared_buf[threadIdx.x] == global_buf[threadIdx.x]);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/pipeline.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 16:global_buf = 42, line 16:shared_buf = 42 }
