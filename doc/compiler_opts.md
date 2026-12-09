<!--
SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Interesting Compiler Optimizations Observed in Practice

## Introduction of "Benign" Data Races

Benign data races are a tricky topic.  C++ absolutely forbids any kind of data race: the presence of a race invalidates the entire program (this is called "catch fire" semantics).  This is, loosely speaking, because compiler optimizations may derive unexpected consequences from the presence of the racy accesses, and these can severely affect the behavior of the program.

On the other hand, CPUs at the ISA level usually don't strictly forbid data races.  Accesses tend to be performed with coherence/atomicity by default, and there are fewer compiler-like optimizations that could drastically affect code beyond the racy access itself.

PTX sits at an awkward spot in between: it has a full-blown compiler underneath, but traditionally it doesn't strictly forbid data races with catch fire semantics the same way C++ does.

In any case, the compiler may introduce data races that are benign at the PTX level as optimizations.

As an example, this CUDA C++ code...
```cpp
#include <cuda/atomic>
__device__ int buf[2048]; // 2 4KB pages
__global__ void foo() {
    cuda::atomic_ref<int> flag_buf0_is_ready(buf[2047]);
    if (0 != flag_buf0_is_ready.load(cuda::memory_order_acquire)) {
        assert(buf[0] == 42);
    }
}
```

...translates into this PTX, which performs the second load unconditionally:
```
        ld.acquire.sys.b32 %r1,[%rd1];
        setp.eq.s32     %p1, %r1, 0;
        ld.global.u32   %r2, [buf];
        setp.eq.s32     %p2, %r2, 42;
        or.pred         %p3, %p1, %p2;
        @%p3 bra        $L__BB0_2;
```

In practice, performing the second load unconditionally is benign; however, nvlitmus currently flags this as a data race; see [intentional_race.cu](../src/tests/cuda/known_bad/intentional_race.cu).

## Promotion of thread-conditional loads to warp-wide loads

The load in the CUDA assertion is performed only by a single thread, but the compiler promotes it to an unconditional warp-wide load.

See also: [MP_syncthreads.cu](../src/tests/cuda/simple_shapes/MP_syncthreads.cu).

```cpp
__device__ int data;

__global__ void grid() {
    if (threadIdx.x == 0) {
        data = 42;
    }
    __syncthreads();
    if (threadIdx.x == 1) {
        assert(data == 42);
    }
}
```

```
.visible .entry grid()()
{
        .reg .pred      %p<5>;
        .reg .b32       %r<5>;
        .reg .b64       %rd<8>;
        .loc    1 3 0

        .loc    1 4 5
        mov.u32         %r1, %tid.x;
        setp.ne.s32     %p1, %r1, 0;
        @%p1 bra        $L__BB0_2;

        .loc    1 5 9
        mov.u32         %r2, 42;
        st.global.u32   [data], %r2;

$L__BB0_2:
        .loc    1 7 5
        bar.sync        0;
        .loc    1 9 8
        ld.global.u32   %r3, [data];  // <-- here
        setp.eq.s32     %p2, %r3, 42;  // if r3 == 42
        .loc    1 8 5
        setp.ne.s32     %p3, %r1, 1;  // ...or tid != 1
        or.pred         %p4, %p3, %p2;
        @%p4 bra        $L__BB0_4;  // ...then skip assert_fail

        // fall through if tid == 1 && r3 != 42

        <call assert_fail>

$L__BB0_4:
        .loc    1 11 1
        ret;

}
```
