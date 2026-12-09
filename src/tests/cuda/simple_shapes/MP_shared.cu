// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>
// do not use cuda namespace as it clashes with std

__shared__ int data;
__device__ cuda::atomic<int> flag;

__global__ void __launch_bounds__(2, 1, 1) foo() {
    if (threadIdx.x == 0) {
        data = 42;
        asm("st.release.cta.u32 [%0], %1;" ::"l"(&flag), "r"(1) : "memory");
    } else if (threadIdx.x == 1) {
        int tmp;
        asm("ld.acquire.cta.u32 %0, [%1];" : "=r"(tmp) : "l"(&flag) : "memory");
        assume(tmp == 1);
        assert(data == 42);
    }
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/simple_shapes/MP_shared.cu
// CHECK: Permitted: 0
