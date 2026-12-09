// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

// Initially
__device__ int message = 0;
__device__ int flag = 0;

__device__ void d0_b0_t0() {
    message = 42;
    flag = 1;
}

__device__ void d0_b0_t1() {
    while(flag == 0);
    int r0 = message;
    assert(r0 == 0 || r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/weak_accesses/MPw.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 2
// CHECK: 1: { line 14:flag = 1, line 17:message = 0 }
// CHECK: 2: { line 14:flag = 1, line 17:message = 42 }
