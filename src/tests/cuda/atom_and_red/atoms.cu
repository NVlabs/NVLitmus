// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int x = 0;

__device__ void d0_b0_t0() {
    atomicAdd_block(&x, 1);
    atomicAdd_block(&x, 1);
    assert(x == 2);
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/atom_and_red/atoms.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 10:x = 2 }
