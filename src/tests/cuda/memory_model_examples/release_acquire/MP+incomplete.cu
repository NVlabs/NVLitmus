// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int message = 0;
__device__ cuda::atomic<int> flag0 = 0;
__device__ cuda::atomic<int> flag1 = 0;

__device__ void d0_b0_t0() {
    message = 42;
    flag0.store(1, cuda::memory_order_release);
    flag1.store(1, cuda::memory_order_relaxed);
}

__device__ void d0_b0_t1() {
    while(flag0.load(cuda::memory_order_acquire) == 0
          && flag1.load(cuda::memory_order_acquire) == 0);
    assume(flag0 != flag1);
    int r0 = message;
    assert(r0 == 0 || r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/release_acquire/MP+incomplete.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 3
// CHECK: 1: { line 17:flag1 = 0, line 18:flag0 = 1, line 18:flag1 = 0, line 20:message = 42 }
// CHECK: 2: { line 17:flag1 = 1, line 18:flag0 = 0, line 18:flag1 = 1, line 20:message = 0 }
// CHECK: 3: { line 17:flag1 = 1, line 18:flag0 = 0, line 18:flag1 = 1, line 20:message = 42 }
