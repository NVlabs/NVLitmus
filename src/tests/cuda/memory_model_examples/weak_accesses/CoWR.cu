// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int x = 0;

__device__ void thread0() {
    x = 42;
    int r0 = x;
    assert (r0 == 42);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/memory_model_examples/weak_accesses/CoWR.cu
// CHECK: Permitted: 0
