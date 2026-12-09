// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__shared__ int data;

__device__ void d0_b0_t0() {
    data = 0;
    atomicAdd(&data, 1);
    atomicAdd(&data, 1);
    assert(data == 2);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/atom_and_red/atoms_shared.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:data = 2 }
