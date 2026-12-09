// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int, cuda::thread_scope_device> a, b, result;

__device__ void d0_b0_t0() {
    a.store(42, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
    b.store(1, cuda::memory_order_relaxed);
}

__device__ void d0_b1_t0() {
    b.fetch_add(1, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
    int r = a.load(cuda::memory_order_relaxed);

    if (r == 0) {
        result.fetch_or(1, cuda::memory_order_relaxed);
    }
}

__device__ void d0_b2_t0() {
    int r = b.load(cuda::memory_order_relaxed);
    if (r == 2) {
        result.fetch_or(2, cuda::memory_order_relaxed);
    }
}

__device__ void d0_b3_t0() {
    assert(result.load(cuda::memory_order_relaxed) != 3);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/atom_and_red/atom_fence_acq.cu
// CHECK: Permitted: 8
// CHECK: 1: { line 18:a = 0, line 25:b = 0, line 31:result = 0 }
// CHECK: 2: { line 18:a = 0, line 25:b = 0, line 31:result = 1 }
// CHECK: 3: { line 18:a = 0, line 25:b = 1, line 31:result = 0 }
// CHECK: 4: { line 18:a = 0, line 25:b = 1, line 31:result = 1 }
// CHECK: 5: { line 18:a = 42, line 25:b = 0, line 31:result = 0 }
// CHECK: 6: { line 18:a = 42, line 25:b = 1, line 31:result = 0 }
// CHECK: 7: { line 18:a = 42, line 25:b = 2, line 31:result = 0 }
// CHECK: 8: { line 18:a = 42, line 25:b = 2, line 31:result = 2 }
