// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// -v four times also prints the PTX for CUDA input.
__device__ void foo(volatile int* x) {
    (void)(*x);
}

// RUN: nvlitmus -v -v -v -v ../src/tests/command_line/with_verbose4_cu_flag.cu
// CHECK: PTX dump:
// CHECK: .version
// CHECK: ld.volatile.u32
