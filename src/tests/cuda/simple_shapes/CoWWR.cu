// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ volatile int data;

__device__ void d0_b0_t0() {
    data = 1;
    data = 2;
    assert(data == 2);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/CoWWR.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 8:data = 2 }
