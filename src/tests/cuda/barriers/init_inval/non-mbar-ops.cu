// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/barrier>
#include <cuda/atomic>

#pragma nv_diag_suppress static_var_with_dynamic_init

// OUTCOME: This test forbids an mbarrier to be accessed via non-mbarrier ops until after the
// barrier is invalidated during its lifetime
// RATIONALE: mbar locs are free to be reused after invalidation

__device__ void d0_b0_t0() {
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    init(&bar, 1);
    asm("mbarrier.inval.shared.b64 [%0];" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
    asm("st.weak.shared.u32 [%0], 42;" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
    int r2 = 0;
    asm("assert(ld.weak.shared.u32 %0, [%1]; == 42);" :: "r"(r2), "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/init_inval/non-mbar-ops.cu
// CHECK: Permitted: 1
// CHECK: 1: { line 18:bar = 42 }
