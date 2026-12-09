<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fence types in the model

The four subdivisions of `Fence`, and the `AsyncOpRestrict` tag.

## Summary

| Subdivision | PTX trigger | Reach restriction |
| --- | --- | --- |
| `PlainFence` | `fence.{sem}.{scope}` | none |
| `DataSyncRestrictFence` | `fence.proxy.tensormap::generic.acquire.{scope} [addr], size`, the release half of `tensormap.cp_fenceproxy`, `fence.{sem}.sync_restrict::shared::*.cluster`, `fence.proxy.async::generic.{acquire,release}.sync_restrict::shared::*.cluster` | `[addr, addr+size)`, or a state space's addresses (`.shared::cta`: its CTA's; `.shared::cluster`: the cluster's) |
| `FlagSyncRestrictFence` | from `ld.acquire`/`st.release` decomposition | none (its pattern legs need the load/store VA) |
| `ImplicitFlagSyncRestrictFence` | barrier-like ops (`mbarrier.*`, `cp.async.*`, async fork/finish) | none |
| `AsyncOpRestrict` (tags `ImplicitFlagSyncRestrictFence`) | async completion fences (`cp.async`/`cp.async.bulk`/`st.async`/`red.async`) | its async thread's prior ops (`po⁻¹`) |

## PlainFence

```nvlitmus
.global .u32 data = 0;
.global .u32 flag = 0;

d0_b0_t0() {
    st.weak.u32 [data], 42;
    fence.release.cta;
    st.relaxed.cta.u32 [flag], 1;
}
d0_b0_t1() {
    ld.relaxed.cta.u32 r0, [flag];
    fence.acquire.cta;
    ld.weak.u32 r1, [data];
}
forbid(r0 == 1 && r1 == 0)
```

## DataSyncRestrictFence

Both fences cover only the 128-byte `[descriptor]`: the release half of `tensormap.cp_fenceproxy` and `fence.proxy.tensormap::generic.acquire`. From [`tensormap.cp_fenceproxy.gpu.sptx`](../src/tests/simpleptx/barriers/tensormap_cp_fenceproxy/tensormap.cp_fenceproxy.gpu.sptx):

```nvlitmus
.global       .b1024 descriptor = 0;
.shared::cta  .b1024 src = 1;
.global       .u32   flag = 0;

d0_c0_b0_t0 {
    tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [descriptor], [src], 128;
    st.relaxed.gpu.u32 [flag], 1;
}

d0_c1_b0_t0 {
    while(ld.relaxed.gpu.u32 r0, [flag]; == 0);
    fence.proxy.tensormap::generic.acquire.gpu [descriptor], 128;
    ld.relaxed.proxy::tensormap.gpu.b1024 r1, [descriptor];
}

allow(r1 == 1)
```

The `.b1024` declarations and `ld.relaxed.proxy::tensormap` are not PTX ([experimental features](experimental.md)). NVLitmus accepts them only with `--experimental`.

## DataSyncRestrictFence on a state space

`[data]` (shared) is synchronized; `[data2]` (global) is left racy. From [`fence.sync_restrict.acquire.mixed_data.sptx`](../src/tests/simpleptx/fence/fence.sync_restrict.acquire.mixed_data.sptx):

```nvlitmus
.shared::cta .u32 data = 0;
.global .u32 data2 = 0;
.shared::cta .u32 flag = 0;

d0_b0_t0() {
    st.shared::cta.u32 [data], 42;
    st.weak.u32 [data2], 1;
    fence.release.cluster;
    st.relaxed.cta.shared::cta.u32 [flag], 1;
}
d0_b0_t1() {
    ld.relaxed.cta.shared::cta.u32 r0, [flag];
    fence.acquire.sync_restrict::shared::cluster.cluster;
    ld.shared::cta.u32 r1, [data];
    ld.weak.u32 r2, [data2];
}
allow(r0 == 1 && r1 == 42 && r2 == 0)
```

## FlagSyncRestrictFence

Synthesized from `ld.acquire`/`st.release` decomposition; acquire/release never tag memory ops directly.

```nvlitmus
.global .u32 data = 0;
.global .u32 flag = 0;

d0_b0_t0() {
    st.weak.u32 [data], 42;
    st.release.cta.u32 [flag], 1;
}
d0_b0_t1() {
    ld.acquire.cta.u32 r0, [flag];
    ld.weak.u32 r1, [data];
}
forbid(r0 == 1 && r1 == 0)
```

## ImplicitFlagSyncRestrictFence

Sync variable is the operation itself (mbarriers, async fork/finish, etc); it never ends an acquire pattern.

```nvlitmus
.shared::cta .s32 a = 0;
.global .s32 g = 1;

d0_b0_t0() {
    cp.async.ca.shared::cta.global [a], [g], 4;
    cp.async.commit_group;
    cp.async.wait_all;
    ld.weak.shared.s32 r1, [a];
}
forbid(r1 != 1)
```

## AsyncOpRestrict

Tags the `ImplicitFlagSyncRestrictFence` completion fences on `cp.async`/`cp.async.bulk`/`st.async`/`red.async`; restricted to its async thread's prior ops (`po⁻¹`).

```nvlitmus
.global .u32 data = 0;
.shared .u32 flag = 0;
.shared .u64 bar = 0;

d0_b0_t0 {
    st.relaxed.cta.u32 [data], 1;
    mbarrier.init.shared.b64 [bar], 1;
    mbarrier.arrive.expect_tx.relaxed.cta.shared.b64 done, [bar], 4;
    st.async.release.cta.shared::cluster.mbarrier::complete_tx::bytes.u32 [flag], 1, [bar];
    loop: mbarrier.try_wait.acquire.cta.shared.b64 p, [bar], done;
    @!p bra loop;
}

d0_b0_t1 {
    ld.acquire.cta.shared.u32 r1, [flag];
    fence.acquire.cta;
    ld.relaxed.cta.u32 r2, [data];
}
allow(r1 == 1 && r2 == 0)
```

`st.async.release` with an mbarrier is not PTX ([experimental features](experimental.md)). NVLitmus accepts it only with `--experimental`.
