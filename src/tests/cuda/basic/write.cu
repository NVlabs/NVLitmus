// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
__device__ void foo(int* x) {
    *x = 1;
}
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/basic/write.cu
// CHECK: Permitted: 0
