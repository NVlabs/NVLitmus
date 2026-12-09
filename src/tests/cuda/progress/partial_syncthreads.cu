// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ void foo_3threads() {
    if (threadIdx.x < 2) {
        __syncthreads();
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/progress/partial_syncthreads.cu
// CHECK: Permitted: 0
