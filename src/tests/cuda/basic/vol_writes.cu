// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ volatile int data;
__device__ void foo() {
    data = 1;
    data = 2;
    data = 3;
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/vol_writes.cu
// CHECK: Permitted: 0
