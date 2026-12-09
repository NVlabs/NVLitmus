// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ int data;

__device__ inline void write_data() {
    data = 42;
}

__device__ void d0_b0_t0() {
    write_data();
}

__device__ void d0_b0_t1() {
    permit(data == 42);
    permit(data != 42);
}
// RUN: nvlitmus --all --experimental ../src/tests/command_line/racy_inlined.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: [FAIL]: Non-benign race detected between:
// CHECK: thread d0_g0_c0_b0_t0:line 6 'data = 42;' and
// CHECK: thread d0_g0_c0_b0_t1:line 14 'permit(data == 42);'
// CHECK: [PASS]: Expected outcome { data = 42 } is observable.
// CHECK: 1: { line 14:data = 0 }
// CHECK: 2: { line 14:data = 42 }
