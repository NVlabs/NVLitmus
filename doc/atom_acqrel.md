<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# atom.acq_rel and its Split Forms: the `po_loc` Extension to `obs`

PTX provides four equivalent ways to write an acquire-release RMW:

| | release side | rmw | acquire side |
|---|---|---|---|
| (a) `atom.acq_rel` | — | `atom.acq_rel [f]` | — |
| (b) `fence.release; atom.acquire` | `fence.release` | `atom.acquire [f]` | — |
| (c) `atom.release; fence.acquire` | — | `atom.release [f]` | `fence.acquire` |
| (d) `fence.release; atom.relaxed; fence.acquire` | `fence.release` | `atom.relaxed [f]` | `fence.acquire` |

Form (d) is how one composes an acq_rel rmw from a relaxed atom plus two separate fences. Forms (b) and (c) are the one-fence hybrids. The CUDA ABI uses a related but *not* identical shape for `memory_order_seq_cst` rmws — `fence.sc; atom.relaxed; fence.acquire` or `fence.sc; atom.acquire` (see [`ISA2.split_out_fences.sptx`](../src/tests/simpleptx/ABI/ISA2.split_out_fences.sptx) and [`ISA2.sptx`](../src/tests/simpleptx/ABI/ISA2.sptx)).

The model extends `obs` with a single same-address `po_loc` step anchored at an rmw, making forms (a)–(d) behave identically. This document explains why.

## One canonical event layout

NVLitmus decomposes every `atom.acq`, `atom.rel`, and `atom.acq_rel` by placing its release/acquire fences *outside* the `rmw_r`/`rmw_w` pair, so forms (a), (b), (c) and (d) all produce the same event graph on the thread containing the atom:

```
[fence.rel]  -po->  rmw_r  -rmw->  rmw_w  -po->  [fence.acq]
```

## Why the base `obs` is not enough

The base synchronises-with edge

```
rel_acq_pairs  =  release_pattern ; obs ; acquire_pattern
```

has `obs = strong_rf ; (rmw ; strong_rf)*`. A Release fence propagates via `release_pattern` to a Write, `obs` chains observations across threads through RMWs, and an Acquire fence po-after a Read closes the chain via `acquire_pattern`.

Take form (d) in ISA2 shape as a concrete example:

```nvlitmus
.shared::cta .u32 x = f = 0;
d0_b0_t0 {
  st.shared.u32 [x], 1;
  st.release.cta.shared.u32 [f], 1;
}
d0_b0_t1 {
  fence.release.cta;
  atom.relaxed.cta.shared.add.u32 r0, [f], 1;
  fence.acquire.cta;
  st.relaxed.cta.shared.u32 [f], 3;
}
d0_b0_t2 {
  ld.acquire.cta.shared.u32 r1, [f];
  ld.shared.u32 r2, [x];
}

forbid(r0 == 1 && r1 == 3 && r2 == 0)
```

Walk `obs` from `T0 st[f]=1`:

- `strong_rf(T0 st[f]=1, T1 rmw_r)` — T1's rmw reads 1.
- `rmw(T1 rmw_r, T1 rmw_w)` — T1's rmw_w writes 2.
- `strong_rf(T1 rmw_w, ?)` — no match. T2 reads 3, which came from T1's `st.rlx[f]=3`, not from `rmw_w`.
- T1 cannot pass T0's release on either: `T0 -sw-> T1` ends at T1's acquire fence, and `T1 -sw-> T2` starts at T1's release fence, which is po-before it, so the two don't chain. The outcome `r0 == 1 && r1 == 3 && r2 == 0` the `forbid` aimed to rule out remains reachable.

The release-acquire chain is broken in exactly the same place for forms (a), (b) and (c): they all produce `[fence.rel] -po-> rmw_r -rmw-> rmw_w -po-> [fence.acq] -po-> st.rlx[f]=3` on T1, and since `obs`'s rmw step forces the next `strong_rf` to originate from `rmw_w`, it can never reach the consumer, which reads the po-later `st.rlx` instead.

The fix is a `po_loc` hop on the rmw step: after `rmw_w`, obs may take zero or one same-address program-ordered step before the next `strong_rf`. Written in full:

```
obs  =  strong_rf ; (rmw ; po_loc? ; strong_rf)*
```

`po_loc?` is the reflexive-or-single-step union over same-address same-thread program order. After `rmw_w`, obs can remain at `rmw_w` (the original ptx6 behaviour) or step once to a po-later same-address event — typically the trailing `st.rlx[f]=3` — before handing to `strong_rf`.

## Examples

All four of these are ISA2-shape: `T0` writes `[x]` and release writes using `[f]`, `T1` contains the atom, `T2` reads `[f]` and then `[x]` and must see `r2 = 1`.

T1's release side plays no part in that outcome: as the chain at the end shows, T0's release reaches T2 through T1's rmw, not through T1's fences. So (b) and (d) are shown without their leading `fence.release`; [`ISA2_atom.frel.atomacq.sptx`](../src/tests/simpleptx/atom_and_red/ISA2_atom.frel.atomacq.sptx) and [`ISA2_atom.frel.atomrlx.facq.sptx`](../src/tests/simpleptx/atom_and_red/ISA2_atom.frel.atomrlx.facq.sptx) keep it and give the same result.

### (a) Canonical — [`ISA2_atom.acq_rel.sptx`](../src/tests/simpleptx/atom_and_red/ISA2_atom.acq_rel.sptx)

```nvlitmus
.shared::cta .u32 x = f =  0;
d0_b0_t0() {
  st.shared.u32 [x], 1;
  st.release.cta.shared.u32 [f], 1;
}

d0_b0_t1() {
  atom.acq_rel.cta.shared.add.u32 r0, [f], 1;
  assume.eq.u32 r0, 1;
  st.relaxed.cta.shared.u32 [f], 3;
}

d0_b0_t2() {
  ld.acquire.cta.shared.u32 r1, [f];
  assume.eq.u32 r1, 3;
  assert(ld.shared.u32 r2, [x]; == 1);
}
```

```
Permitted: 1
1: { r0 = 1, r1 = 3, r2 = 1 }
```

### (b) Split acquire without `fence.release` — [`ISA2_atom.atomacq.undersync.sptx`](../src/tests/simpleptx/atom_and_red/ISA2_atom.atomacq.undersync.sptx)

```nvlitmus
.shared::cta .u32 x = f =  0;
d0_b0_t0() {
  st.shared.u32 [x], 1;
  st.release.cta.shared.u32 [f], 1;
}

d0_b0_t1() {
  atom.acquire.cta.shared.add.u32 r0, [f], 1;
  assume.eq.u32 r0, 1;
  st.relaxed.cta.shared.u32 [f], 3;
}

d0_b0_t2() {
  ld.acquire.cta.shared.u32 r1, [f];
  assume.eq.u32 r1, 3;
  assert(ld.shared.u32 r2, [x]; == 1);
}
```

```
Permitted: 1
1: { r0 = 1, r1 = 3, r2 = 1 }
```

### (c) Split release — [`ISA2_atom.atomrel.facq.sptx`](../src/tests/simpleptx/atom_and_red/ISA2_atom.atomrel.facq.sptx)

```nvlitmus
.shared::cta .u32 x = f =  0;
d0_b0_t0() {
  st.shared.u32 [x], 1;
  st.release.cta.shared.u32 [f], 1;
}

d0_b0_t1() {
  atom.release.cta.shared.add.u32 r0, [f], 1;
  fence.acquire.cta;
  assume.eq.u32 r0, 1;
  st.relaxed.cta.shared.u32 [f], 3;
}

d0_b0_t2() {
  ld.acquire.cta.shared.u32 r1, [f];
  assume.eq.u32 r1, 3;
  assert(ld.shared.u32 r2, [x]; == 1);
}
```

```
Permitted: 1
1: { r0 = 1, r1 = 3, r2 = 1 }
```

### (d) Fully split without `fence.release` — [`ISA2_atom.atomrlx.facq.undersync.sptx`](../src/tests/simpleptx/atom_and_red/ISA2_atom.atomrlx.facq.undersync.sptx)

```nvlitmus
.shared::cta .u32 x = f =  0;
d0_b0_t0() {
  st.shared.u32 [x], 1;
  st.release.cta.shared.u32 [f], 1;
}

d0_b0_t1() {
  atom.relaxed.cta.shared.add.u32 r0, [f], 1;
  fence.acquire.cta;
  assume.eq.u32 r0, 1;
  st.relaxed.cta.shared.u32 [f], 3;
}

d0_b0_t2() {
  ld.acquire.cta.shared.u32 r1, [f];
  assume.eq.u32 r1, 3;
  assert(ld.shared.u32 r2, [x]; == 1);
}
```

```
Permitted: 1
1: { r0 = 1, r1 = 3, r2 = 1 }
```

In each case the rmw's `po_loc?` step carries obs from `rmw_w` to `st.rlx[f]=3`, and the chain is

```
T0 st.rel_fence
  ─ release_pattern ─►  T0 st[f]=1
                          │ strong_rf
                          ▼
                       T1 rmw_r
                          │ rmw
                          ▼
                       T1 rmw_w
                          │ po_loc?
                          ▼
                       T1 st.rlx[f]=3
                          │ strong_rf
                          ▼
                       T2 ld[f]=3
                          │ acquire_pattern
                          ▼
                       T2 _acq_fence
```

a single sw edge `T0 -sw-> T2` that uses none of T1's fences, the same for all four, and hence `cause(T0 st[x]=1, T2 ld[x])` and the forced `r2 = 1`.
