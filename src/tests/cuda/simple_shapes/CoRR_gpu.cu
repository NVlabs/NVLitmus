// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int, cuda::thread_scope_device> data;

__device__ void d0_b0_t0() {
    data.store(42, cuda::memory_order_relaxed);
}

__device__ void d0_b1_t0() {
    int a = data.load(cuda::memory_order_relaxed);
    int b = data.load(cuda::memory_order_relaxed);
    if (a == 1) {
        assert(b != 0);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/CoRR_gpu.cu
// CHECK: Permitted: 3
// CHECK: 1: { line 14:data = 0, line 15:data = 0 }
// CHECK: 2: { line 14:data = 0, line 15:data = 42 }
// CHECK: 3: { line 14:data = 42, line 15:data = 42 }
