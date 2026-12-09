// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> a = 0;

// simple test to ensure device funs don't fail
__device__ void d0_b0_t0() {
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/device.cu
// CHECK: Permitted: 0
