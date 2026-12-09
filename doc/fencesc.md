<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SC Fences with Weak Accesses: SB vs. IRIW

The SB test with weak accesses fenced by `fence.sc.cta` forbids `r1 == 0 && r2 == 0`, but the IRIW test permits `r0 == 1 && r1 == 0 && r2 == 1 && r3 == 0`. At first glance this looks inconsistent — both shapes put a `fence.sc` between the two memory operations on every fenced thread — so this document records why the asymmetry is intentional.

## Forbid: SB with weak

Classical store-buffering: each thread stores to one location and loads the other, separated by `fence.sc.cta`. The outcome `r1 == 0 && r2 == 0` (both loads see the initial value) would mean neither `fence.sc` globally ordered its own thread's store before the other thread's load. The model rejects the outcome `r1 == 0 && r2 == 0`.

Example — [`SB_fencesc_weak.sptx`](../src/tests/simpleptx/fence/SB_fencesc_weak.sptx):

```nvlitmus
.global .u32 x = y = 0;

d0_b0_t0 {
    st.weak.u32 [x], 1;
    fence.sc.cta;
    ld.weak.u32 r1, [y];
}

d0_b0_t1 {
    st.weak.u32 [y], 1;
    fence.sc.cta;
    ld.weak.u32 r2, [x];
}

forbid(r1 == 0 && r2 == 0)
```

```
Permitted: 3
1: { r1 = 0, r2 = 1 }
2: { r1 = 1, r2 = 0 }
3: { r1 = 1, r2 = 1 }
```

The `{ 0, 0 }` outcome is absent — the per-thread `W; F; R` pattern is enough to rule it out, because each fence still orders its own thread's program-order neighbours even when those neighbours are weak.

## Permit: IRIW with weak (may be surprising)

Independent-reads-of-independent-writes: two writers and two readers, with each reader separating its two loads by `fence.sc.cta`. The outcome `r0 == 1 && r1 == 0 && r2 == 1 && r3 == 0` means the two readers disagree on the relative order of the two writes — neither reader's `fence.sc` was strong enough to reconcile them. Under weak accesses this outcome **is** reachable in the model, even with both readers fenced.

Example — [`IRIW_fencesc_weak.sptx`](../src/tests/simpleptx/fence/IRIW_fencesc_weak.sptx):

```nvlitmus
.global .u32 x = y = 0;

d0_b0_t0 {
    st.weak.u32 [x], 1;
}

d0_b0_t1 {
    ld.weak.u32 r0, [x];
    fence.sc.cta;
    ld.weak.u32 r1, [y];
}

d0_b0_t2 {
    st.weak.u32 [y], 1;
}

d0_b0_t3 {
    ld.weak.u32 r2, [y];
    fence.sc.cta;
    ld.weak.u32 r3, [x];
}

allow(r0 == 1 && r1 == 0 && r2 == 1 && r3 == 0)
```

```
Permitted: 16
...
11: { r0 = 1, r1 = 0, r2 = 1, r3 = 0 }    <-- bad outcome observable
...
```

All 16 combinations of `(r0, r1, r2, r3) ∈ {0,1}^4` are permitted; the `allow` predicate is satisfied, signalling the model considers the outcome reachable.

## Why permit IRIW?

SB's forbidden outcome is ruled out from a *single-thread* ordering observation: each thread's own `fence.sc` already orders its preceding store before its following load on that same thread. No cross-thread cumulativity is needed.

IRIW would need *cross-thread cumulativity*: the fence on T1 must also order T2's store that T3 eventually sees, and vice versa. In the model that comes from `causality`, through `sc ⊆ sw`. On weak accesses NVLitmus deliberately does not provide it, for two reasons:

1. **Compiler freedom.** If every access in the program is weak (non-atomic in C++/PTX terms), the compiler is free to optimise SC fences away — there are no relaxed-or-stronger ops whose ordering the fence was required to protect. A model that forbids IRIW here would be stronger than the compiler is required to preserve, so tools built on it could mis-flag compiler-transformed code as buggy.
2. **No synchronisation edge to cumulate over.** SC-fence cumulativity needs an external observation chain (`po; fre; (com \ po)*; po`) between two SC fences. With all accesses weak and no release/acquire / relaxed-with-scope pairings on the rf edges, the model has no synchronises-with anchor to feed the cumulative chain, so the symmetric gate never fires.

Promoting just the two `W → R` rf edges on the writer→reader boundary to `relaxed.cta` is enough to restore cumulativity; the post-fence loads can stay weak.

Example — [`IRIW_fencesc_relaxed_cta_weak.sptx`](../src/tests/simpleptx/fence/IRIW_fencesc_relaxed_cta_weak.sptx):

```nvlitmus
.global .u32 x = y = 0;

d0_b0_t0 {
    st.relaxed.cta.u32 [x], 1;
}

d0_b0_t1 {
    ld.relaxed.cta.u32 r0, [x];
    fence.sc.cta;
    ld.weak.u32 r1, [y];
}

d0_b0_t2 {
    st.relaxed.cta.u32 [y], 1;
}

d0_b0_t3 {
    ld.relaxed.cta.u32 r2, [y];
    fence.sc.cta;
    ld.weak.u32 r3, [x];
}

forbid(r0 == 1 && r1 == 0 && r2 == 1 && r3 == 0)
```

```
Permitted: 15
...   # 11: { r0=1, r1=0, r2=1, r3=0 } absent
```
