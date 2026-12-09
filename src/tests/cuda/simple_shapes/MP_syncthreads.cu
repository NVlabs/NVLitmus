// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ int data;

__device__ void foo_2threads() {
    if (threadIdx.x == 0) {
        data = 42;
    }
    __syncthreads();
    if (threadIdx.x == 1) {
        assert(data == 42);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP_syncthreads.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:data = 42 }
