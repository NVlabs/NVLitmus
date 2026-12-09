// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ void foo_4threads() {
    if (threadIdx.x < 2) {
        __syncthreads();
    }
    asm("bar.sync 1;");
    if (threadIdx.x >= 2) {
        __syncthreads();
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/progress/syncthreads_deadlock.cu
// CHECK: Permitted: 0
