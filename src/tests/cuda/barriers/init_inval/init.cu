// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// correct way to init mbar is using a shared var
#include <cuda/barrier>
#include <cuda/atomic>

// OUTCOME: bar is initialised with with a weak write of 1 to the expected and pending arrival counts.
// RATIONALE: This is the normal mode of use of the init instruction

__device__ void d0_b0_t0() {
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    init(&bar, 1); // should pass in nvlitmus
}

// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/init_inval/init.cu
// CHECK: Permitted: 0
