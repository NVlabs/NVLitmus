// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A field of a struct passed by value carries its value into the kernel, and
// reaches memory unchanged.
#include <cuda/atomic>

__device__ cuda::atomic<int> data;
struct Args { int* in; int n; };

__global__ void foo(Args s) {
    int n = s.n;
    assume(n == 42);
    data.store(n, cuda::memory_order_relaxed);
    int v = data.load(cuda::memory_order_relaxed);
    assert(v == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/param/kernel_struct_param_value.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 15:data = 42 }
