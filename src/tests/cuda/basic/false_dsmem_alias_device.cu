// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ int data;

__global__ void d0_b0_t0() {
    data = 42;
}

__global__ void d0_b1_t0() {
    assert(data != 13);  // nothing writes 13 to data, the initial value is assumed to be zero
}

__device__ int sdata;

__global__ void d1_b0_t0() {
    sdata = 42;
}

__global__ void d1_b0_t1() {
    permit(sdata == 42);  // same device, possible to see 42
}

__global__ void d2_b0_t1() {
    permit(sdata == 42);  // __device__ is global memory, so cross-device access is valid
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/false_dsmem_alias_device.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 8
// CHECK: 1: { line 12:data = 0, line 22:sdata = 0, line 26:sdata = 0 }
// CHECK: 2: { line 12:data = 0, line 22:sdata = 0, line 26:sdata = 42 }
// CHECK: 3: { line 12:data = 0, line 22:sdata = 42, line 26:sdata = 0 }
// CHECK: 4: { line 12:data = 0, line 22:sdata = 42, line 26:sdata = 42 }
// CHECK: 5: { line 12:data = 42, line 22:sdata = 0, line 26:sdata = 0 }
// CHECK: 6: { line 12:data = 42, line 22:sdata = 0, line 26:sdata = 42 }
// CHECK: 7: { line 12:data = 42, line 22:sdata = 42, line 26:sdata = 0 }
// CHECK: 8: { line 12:data = 42, line 22:sdata = 42, line 26:sdata = 42 }
