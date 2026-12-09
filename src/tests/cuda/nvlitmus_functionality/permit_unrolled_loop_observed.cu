// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Copies of one assertion in an unrolled loop share a name, so they are
// checked as one group. A permit group passes when every copy is observed.
#include <cuda/atomic>

__device__ int x;

__device__ void d0_t0() {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        cuda::atomic_ref<int> a(x);
        a.store(it + 1, cuda::memory_order_relaxed);
        permit(a.load(cuda::memory_order_relaxed) == it + 1);
    }
}

// RUN: nvlitmus --all --experimental ../src/tests/cuda/nvlitmus_functionality/permit_unrolled_loop_observed.cu
// CHECK: [PASS]: At least one outcome is observable.
// CHECK: 1: { x = 1, x = 2 }
// CHECK-NEXT: See execution graph:
// CHECK: [PASS]: At least one outcome is observable.
// CHECK: 1: { line 14:x = 1, line 14:x = 2 }
// CHECK: [PASS]: All user checks succeeded.
