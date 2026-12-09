// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int data;

__device__ void d0_b0_t0() {
    data = 42;
}

__device__ void d0_b0_t1() {
    permit(data == 42);
    permit(data != 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/racy2.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 2
// CHECK: 1: { line 12:data = 0 }
// CHECK: 2: { line 12:data = 42 }
