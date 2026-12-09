// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int data = 0;

__device__ void d0_b0_t0() {
    atomicAdd(&data, 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/atom_and_red/atom.cu
// CHECK: Permitted: 0
