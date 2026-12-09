// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// MP via __syncthreads, replicated to 2 threads by --layout: tid 0 writes, tid 1 reads.
__device__ int data;
__device__ void mp() {
    if (threadIdx.x == 0) {
        data = 42;
    }
    __syncthreads();
    if (threadIdx.x == 1) {
        assert(data == 42);
    }
}

// RUN: nvlitmus --all --succinct --experimental --layout 1blocks_2threads ../src/tests/cuda/layout/mp_syncthreads.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:data = 42 }
