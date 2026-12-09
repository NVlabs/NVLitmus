// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Minimal CUDA input for --dump-ptx (PTX path only).
__device__ void foo(volatile int* x) {
    (void)(*x);
}

// RUN: nvlitmus --dump-ptx ../src/tests/command_line/with_dump_ptx_flag.cu
// CHECK: PTX dump:
// CHECK: .version
// CHECK: .target
// CHECK: .address_size
// CHECK: ld.volatile.u32
// CHECK: [PASS]: All sanity checks succeeded.
