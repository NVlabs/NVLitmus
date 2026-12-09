// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> a, b, result;

__device__ void d0_b0_t0() {
    a.store(1, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_system);
    int b0 = b.load(cuda::memory_order_relaxed);

    result.fetch_add(b0 == 1 ? 4 : 1, cuda::memory_order_relaxed);
}

__device__ void d0_b1_t0() {
    b.store(1, cuda::memory_order_relaxed);
    cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_system);
    int a1 = a.load(cuda::memory_order_relaxed);

    result.fetch_add(a1 == 1 ? 4 : 1, cuda::memory_order_relaxed);
}

__device__ void d0_b2_t0() {
    int r = result.load(cuda::memory_order_relaxed);
    permit(r == 2);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/sb_acqrel.cu
// CHECK: Permitted: 14
// CHECK: 1:  { line 12:b = 0, line 20:a = 0, line 25:result = 0 }
// CHECK: 2:  { line 12:b = 0, line 20:a = 0, line 25:result = 1 }
// CHECK: 3:  { line 12:b = 0, line 20:a = 0, line 25:result = 2 }
// CHECK: 4:  { line 12:b = 0, line 20:a = 1, line 25:result = 0 }
// CHECK: 5:  { line 12:b = 0, line 20:a = 1, line 25:result = 1 }
// CHECK: 6:  { line 12:b = 0, line 20:a = 1, line 25:result = 4 }
// CHECK: 7:  { line 12:b = 0, line 20:a = 1, line 25:result = 5 }
// CHECK: 8:  { line 12:b = 1, line 20:a = 0, line 25:result = 0 }
// CHECK: 9:  { line 12:b = 1, line 20:a = 0, line 25:result = 1 }
// CHECK: 10: { line 12:b = 1, line 20:a = 0, line 25:result = 4 }
// CHECK: 11: { line 12:b = 1, line 20:a = 0, line 25:result = 5 }
// CHECK: 12: { line 12:b = 1, line 20:a = 1, line 25:result = 0 }
// CHECK: 13: { line 12:b = 1, line 20:a = 1, line 25:result = 4 }
// CHECK: 14: { line 12:b = 1, line 20:a = 1, line 25:result = 8 }
