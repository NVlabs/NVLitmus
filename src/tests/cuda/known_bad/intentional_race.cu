// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>

__device__ cuda::atomic<int> flag;
__device__ int data;

__device__ void producer_2threads() {
    if (threadIdx.x == 0) {
        data = 42;
        flag.store(1, cuda::memory_order_release);
    } else {
        if (0 != flag.load(cuda::memory_order_acquire)) {
            assert(data == 42);
        }
    }
}
// RUN: nvlitmus --all --succinct ../src/tests/cuda/known_bad/intentional_race.cu
// CHECK: [FAIL]: Sanity check 'Program has data races.'
// CHECK: Permitted: 3
// CHECK: 1: { line 13:flag = 0, line 14:data = 0, line 9:flag = 1 }
// CHECK: 2: { line 13:flag = 0, line 14:data = 42, line 9:flag = 1 }
// CHECK: 3: { line 13:flag = 1, line 14:data = 42, line 9:flag = 1 }
