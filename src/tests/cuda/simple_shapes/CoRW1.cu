// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tests CoRW pattern
#include <cuda/atomic>

__device__ cuda::atomic<int> x;

__device__ void d0_b0_t0() {
    int r0 = x.load(cuda::memory_order_acquire);
    x.store(1, cuda::memory_order_release);
    assert(r0 != 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/CoRW1.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 11:x = 0 }
