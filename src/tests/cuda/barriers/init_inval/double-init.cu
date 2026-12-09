// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: This test allows an mbarrier to be initialised again after inval ie nvlitmus return code == 0, no assertions are checked

// RATIONALE: This test describes a case where a barrier is invalidated after use and invalidated later

__device__ void d0_b0_t0() {
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    init(&bar, 1);
    asm("mbarrier.inval.shared.b64 [%0];" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
    init(&bar, 1);
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/init_inval/double-init.cu
// CHECK: Permitted: 0
