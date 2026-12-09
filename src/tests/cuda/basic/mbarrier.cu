// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>

__device__ int data;

__device__ void grid() {
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    init(&barrier, 1);
    barrier.arrive();
    // data = 42;
    // barrier.arrive_and_wait();
    // assert(data == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/mbarrier.cu
// CHECK: Permitted: 0
