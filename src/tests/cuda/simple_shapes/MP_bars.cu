// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int data[2];
__device__ cuda::atomic<int, cuda::thread_scope_device> flag;

__device__ void foo_2blocks_2threads() {
    if (blockIdx.x == 0) {
        data[threadIdx.x] = 42;
        __syncthreads();
        if (threadIdx.x == 0) {
            flag.store(1, cuda::memory_order_release);
        }
    } else {
        if (threadIdx.x == 0) {
            while (flag.load(cuda::memory_order_relaxed) == 0)
                ;
            cuda::atomic_thread_fence(cuda::memory_order_acquire);
        }
        __syncthreads();
        assert(data[threadIdx.x] == 42);
    }
}
// RUN: nvlitmus --all --succinct ../src/tests/cuda/simple_shapes/MP_bars.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 12:flag = 1, line 16:flag = 1, line 22:%r4 = 42, line 22:data = 42, line 9:flag = 1 }
