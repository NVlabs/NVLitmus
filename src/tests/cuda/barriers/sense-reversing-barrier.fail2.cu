// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Verify Sense-Reversing Barrier with bug hangs
// This sense-reversing barrier has a bug (an off-by-one error in arrive)
// and it therefore hangs.
#include <cstdint>

// Utilities
__device__ inline uint32_t ld_gen_acq_sys_u32(void* p) {
  uint32_t r;
  asm volatile("ld.acquire.sys.b32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ inline void red_rel_sys_add_u32(void* p, uint32_t v) {
  asm volatile("red.release.sys.add.u32 [%0], %1;" :: "l"(p), "r"(v));
}

// Sense Reversing Barrier
template <uint32_t expectedCount>
struct barrier {
  uint32_t data = 0; // red.add.uXX requires XX >= 32: at least 32-bit
  __device__ inline void arrive(bool master) {
    uint32_t c = master? 2'147'483'648 - expectedCount /* + 1 */: 1; // BUG: missing +1
    red_rel_sys_add_u32(&data, c);
  }
  __device__ inline void wait(bool phase) {
    auto get_phase = [](uint32_t v) -> uint32_t { 
        return (v & ((uint32_t)1 << 31)) >> 31; 
    };
    while (get_phase(ld_gen_acq_sys_u32(&data)) == (uint32_t)phase);
  }
};

constexpr char nthreads = 3;
__device__ barrier<nthreads> b{};
__device__ uint32_t data[nthreads] = { 0, 0, 0 };

template <int blockId>
__device__ inline void test() {
  constexpr uint32_t niter = 3; // test iterations
  #pragma unroll
  for (uint32_t it = 0; it < niter; ++it) {
    data[blockId]++;
    b.arrive(blockId == 0? true : false); // block0 is master
    b.wait((2*it) % (uint32_t)2); // wait for round 2*it to complete (sense = round % 2)
    #pragma unroll
    for (char t = 0; t < nthreads; ++t) {
        assert(data[t] == (it + 1));
    }
    b.arrive(blockId == 0? true : false); // block0 is master
    b.wait((2*it + 1) % (uint32_t)2); // wait for round 2*it+1 to complete (sense = round % 2)
  }
}

__device__ void d0_b0_t0() { test<0>(); }
__device__ void d1_b1_t1() { test<1>(); }
__device__ void d2_b2_t2() { test<2>(); }
// RUN: nvlitmus --all --succinct --experimental ../src/tests/cuda/barriers/sense-reversing-barrier.fail2.cu
// CHECK: [FAIL]: Sanity check 'Program is legal'
// CHECK: [FAIL]: Sanity check 'Program has any consistent executions.'
// CHECK: [FAIL]: command line: print all outcomes.
