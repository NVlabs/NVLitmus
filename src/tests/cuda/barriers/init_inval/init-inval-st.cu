// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: This test permits an mbar loc to be used after invalidation
// RATIONALE: mbar locs are free to be reused after invalidation

__device__ void d0_b0_t0() {
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    init(&bar, 1);
    asm("mbarrier.inval.shared.b64 [%0];" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
    asm("st.weak.shared.u32 [%0], 42;" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/init_inval/init-inval-st.cu
// CHECK: Permitted: 0
