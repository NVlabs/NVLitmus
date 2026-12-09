<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# red vs atom: why `red` does not form acquire patterns

**Short answer:** an acquire pattern needs the program to observe what was read, and `red` discards what it reads.

## What

PTX read-modify-write instructions come in two flavors — those that return the old value and those that discard it. Only the first flavor can form an acquire pattern with the appropriate fence:

| | returns the old value | forms acquire pattern with a later fence.acquire |
|---|---|---|
| `atom.op` | yes | yes |
| `red.op`  | no  | **no** |
| `mbarrier.arrive r0, [bar]` | yes | yes |
| `mbarrier.arrive _, [bar]`  | no  | **no** |

The rest of this document focuses on `red`; the `mbarrier.arrive` split works the same way for the same reason.

`red` is a fire-and-forget instruction: the hardware still performs the read-modify-write, but the old value is discarded. See PTX ISA 9.4, ["Reductions do not form Acquire Patterns"](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#red-read):

> Atomic reduction operations like `red` do not form acquire patterns with acquire fences.

and ["Release and Acquire Patterns"](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#release-acquire-patterns), which lists the acquire-pattern forms. `red` is absent in each bullet:

> An *acquire* pattern on a location M consists of one of the following:
>
> 1. An *acquire* operation on M
>
>    E.g.: `ld.acquire [M];` or `atom.acquire [M];` or `mbarrier.test_wait.acquire [M];`
> 2. Or a *strong* read on M followed by an *acquire* operation on M in *program order*
>
>    E.g.: `ld.relaxed [M]; ld.acquire [M];`
> 3. Or a *strong* read on M followed by an acquire *memory fence* in *program order*
>
>    E.g.: `ld.relaxed [M]; fence.acquire;` or `atom.relaxed [M]; fence.acquire;`
> 4. Or first observing completion of an asynchronous operation that performs a *strong* read on M
>    and then this observation is followed by an *acquire* memory fence in *program order*
>
>    E.g.:
>    ```
>    cp.async.bulk.mbarrier::complete_tx::bytes.relaxed.sys.b128 [dst], [M], size, [barrier]; // strong read on M
>    mbarrier.try_wait.relaxed p, [barrier];  // observes completion of async op that performs strong read on M
>    @p fence.acquire; // acquire fence in program order after observing completion
>    ```

Form 3's example uses `atom.relaxed [M]; fence.acquire;` — swapping in `red` breaks it, as the same section notes:

> Note that while atomic reductions conceptually perform a strong read as part of its
> read-modify-write sequence, this strong read does not form an acquire pattern.
>
> E.g.: `red.add [M], 1; fence.acquire;` is not an acquire pattern.

## Why

An acquire pattern is the contract that *this read* is the load-side partner of a release store: anything ordered before the release happens-before anything ordered after the read. If the program never observes the value, the contract has nothing to attach to.

In this model, `red` is not part of any acquire pattern, so a `red` is never the load-side partner of a release store.

Using `red` as the consumer-side load in a message passing pattern silently loses the synchronizes-with edge, even with a `fence.acquire` immediately after. For acquire semantics, use `atom` (or `ld.acquire`); `red` is for cases where only the cumulative write effect matters — incrementing an atomic counter, say.

## How

The model gives `red` a Read event and a Write event joined by an `rmw` edge, just like `atom`, but tags the Read so it does not count among the reads that can form an acquire pattern with the appropriate fence.

### Why this encoding

The natural alternative is to model `red` as a Write-only event and drop the Read entirely. The model keeps the Read for two reasons:

1. **Coherence and atomicity.** `red` writes a value derived from the current contents of `[M]`; it is co-ordered against every other write to `[M]`, no other write may interleave between its read and write halves, and a po-later access must observe at least its effect. The Read event is what carries those constraints; remove it and atomicity and coherence quietly weaken.
2. **It mirrors "Release and Acquire Patterns".** The spec defines acquire patterns in terms of which reads can root them — forms 2 and 3 begin with a *strong read*. The model does the same thing one level down: it keeps the read but marks it as the wrong kind of read to form an acquire pattern with the appropriate fence.

### In the model

`atom` and `red` produce the same `rmw_r -rmw-> rmw_w` event pair, but `red`'s Read is also in `RedRead`, a subset of `Read` that is **subtracted** from the reads that can start an acquire pattern, `Read \ RedRead`.

A natural worry: if `red`'s Read is not Strong, what stops it from introducing a data race? Nothing about the rmw itself starts racing. Both the Read and Write of a `red` remain strong as usual; the only thing the `RedRead` tag changes is whether the Read contributes to forming an acquire pattern. The `RedRead` tag is consulted only by the `acquire_pattern` rules; everything else — atomicity, coherence, conflict on the Write side, the release pattern of `red.release` — is untouched.

The `acquire_pattern` rules that carry a relaxed read forward to an acquire fence (implementing pattern form 3) start at `Read \ RedRead`, not `Read`. For a `fence.acquire`, the rule is

```
[Read \ RedRead] ; po ; [PlainFence & Acquire]
```

So a `red`'s `rmw_r` does not reach a po-later `fence.acquire`, and no acquire pattern is formed.

## Examples

### `red; fence.acquire` — [`MP_red.sptx`](../src/tests/simpleptx/atom_and_red/MP_red.sptx)

```nvlitmus
d0_b0_t0 {
    st.weak.u32 [x], 42;
    st.release.sys.u32 [flag], 1;
}
d0_b1_t0 {
    red.sys.global.add.u32 [flag], 1;
    fence.acquire.sys;
    ld.weak.u32 r2, [x];
    ld.relaxed.sys.u32 r3, [flag];
    permit.eq.u32 r2, 0;
    permit.eq.u32 r3, 2;
}
```

```
Permitted: 4
1: { r2 = 0, r3 = 1 }
2: { r2 = 0, r3 = 2 }
3: { r2 = 42, r3 = 1 }
4: { r2 = 42, r3 = 2 }
```

(plus `[FAIL]: Sanity check 'Program has data races.'`)

`r2 == 0` is observable — the consumer reads the initial value of `[x]`, not T0's `42`. The consumer has `red; fence.acquire`, which would be an acquire pattern if the rmw were `atom.relaxed`. Because it is `red`, its `rmw_r` is a `RedRead`, the acquire-pattern rule does not fire, and T0's `st.release [flag]` has no matching acquire pattern on T1 to form an `sw` edge. The producer's `st.weak [x]=42` is not `cause`-before T1's `ld [x]`, so `r2 = 0` is permitted.

### Same shape, data axis — [`MP_red2.sptx`](../src/tests/simpleptx/atom_and_red/MP_red2.sptx)

```nvlitmus
.global .u32 data = flag = 0;

d0_b0_t0() {
    st.relaxed.gpu.u32 [data], 42;
    st.release.gpu.u32 [flag], 1;
}

d0_b1_t0() {
    red.sys.global.add.u32 [flag], 1;
    fence.acquire.gpu;
    permit(ld.relaxed.gpu.u32 r2, [data]; == 0|42);
    ld.relaxed.gpu.u32 r1, [flag];
    permit.eq.u32 r1, 2;
}
```

```
Permitted: 4
1: { r2 = 0,  r1 = 1 }
2: { r2 = 0,  r1 = 2 }
3: { r2 = 42, r1 = 1 }
4: { r2 = 42, r1 = 2 }
```

Both `[data]` and `[flag]` observations are independently racy, for the same reason. `r2 ∈ {0, 42}` (no sw from T0 to T1's `ld [data]`) and `r1 ∈ {1, 2}` (the red's Write may or may not be visible to the po-later `ld [flag]`).
