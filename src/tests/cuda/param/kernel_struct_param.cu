// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A struct passed by value arrives as one aggregate parameter whose fields are
// read at byte offsets, so each field holds its own value.
#include <cuda/atomic>

__device__ cuda::atomic<int> first;
__device__ cuda::atomic<int> second;
struct Args { int a; int b; };

__global__ void foo(Args s) {
    assume(s.a == 1);
    assume(s.b == 2);
    first.store(s.a, cuda::memory_order_relaxed);
    second.store(s.b, cuda::memory_order_relaxed);
    int x = first.load(cuda::memory_order_relaxed);
    int y = second.load(cuda::memory_order_relaxed);
    assert(x == 1);
    assert(y == 2);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/param/kernel_struct_param.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 18:first = 1, line 19:second = 2 }
