// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ void d0_b0_t0(volatile int* x) {
    (void)(*x);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/read2.cu
// CHECK: Permitted: 0
