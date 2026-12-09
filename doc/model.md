<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The NVLitmus Memory Model

This is the axiomatic model that [`src/ptx/model.cpp`](../src/ptx/model.cpp) implements, written as relations and axioms. An execution is consistent when it satisfies the [axioms](#axioms) and the [well-formed mbarrier rules](#well-formed-mbarrier-rules). NVLitmus reports the pairs in `racy` as data races.

## Notation

```
(* r;s sequence   r|s union   r&s intersection   r\s difference   r^-1 inverse
   r? r+ r* closures   [X] identity on X   X*Y product   id = [Op]
   in: membership or inclusion   X&Rel, X&Acq: the release or acquire events of X *)
```

## Base relations and sets

```
(* base : po rf co rmw sc dep constructed_sync async_fork scope subscope issued proxy from_proxy to_proxy
   sets : Op = R|W|F   M = R|W   F = F_PLN | F_DATA | F_FLAG | F_IMP   F_IMP_ASYNC in F_IMP   F_SC in F&Rel&Acq
          RedRead in R   MBarrierOp in M   Init, Inval in W   InitDecl in Init   MBarrierUndefined in W
          System, GPU: the system and device scope instances *)
```

`InitDecl` is an `mbarrier.init` of an mbarrier declared with an initial value. `MBarrierUndefined` is an mbarrier write that leaves the mbarrier's state undefined.

The short names map to `model.cpp` as follows:

| Here | `model.cpp` |
|---|---|
| `Op`, `R`, `W`, `F`, `M` | `Op`, `Read`, `Write`, `Fence`, `MemoryOp` |
| `F_PLN`, `F_DATA`, `F_FLAG`, `F_IMP`, `F_IMP_ASYNC` | `PlainFence`, `DataSyncRestrictFence`, `FlagSyncRestrictFence`, `ImplicitFlagSyncRestrictFence`, `AsyncOpRestrict` |
| `Rel`, `Acq`, `F_SC` | `Release`, `Acquire`, `Fence & SeqCst` |
| `Init`, `Inval`, `InitDecl` | `InitWrite`, `InvalWrite`, `init_on_declared_mb` |
| `same_va_op`, `R_async` | `same_va_base`, `StrongAsyncRead` |
| `Proxy_gpu`, `Proxy_sys`, `GPU` | `GpuConverging`, `SysConverging`, `Devices` |
| `address(e)`, `num_bytes(f)` | `getMemoryAddress(e)`, the `num_bytes` attribute |

## Base relations and moral strength

```
in_scope = scope; subscope*; issued^-1
mutual_scope_incl = in_scope & in_scope^-1
same_va_op = {(a,b) in Op*Op | address(a) = address(b)} \ cross_cluster_cta_local
same_va = [M]; same_va_op; [M]
access_same_proxy = proxy; proxy^-1
fence_same_proxy = (to_proxy; to_proxy^-1) & (from_proxy; from_proxy^-1)
po_loc = po & same_va & access_same_proxy
fr = (rf^-1; co) | (((R \ range(rf)) * W) & same_va)
Proxy_gpu = {GenericProxy, AsyncProxy}
Proxy_sys = {GenericProxy, AsyncProxy, TensormapProxy}
in_proxy_reconvergence_set(P) = proxy; (P*P); proxy^-1
both_in_scope(L) = scope; (L*L); scope^-1
converged = (in_proxy_reconvergence_set(Proxy_gpu) & same_va & both_in_scope(System | GPU))
          | (in_proxy_reconvergence_set(Proxy_sys) & same_va & both_in_scope(System))
same_proxy_or_converged = fence_same_proxy | (access_same_proxy & same_va) | converged
morally_strong = mutual_scope_incl & same_proxy_or_converged
strong_rf = morally_strong & rf
com = rf | co | fr | (co; strong_rf) | (fr; strong_rf)
```

`model.cpp` also puts the illustrative `proxyA`, `proxyB` and `proxyC` in `Proxy_sys`. They are not PTX; documentation examples and tests use them with `--experimental` ([experimental features](experimental.md)).

## Ordering relations: patterns, synchronisation, and causality

```
po_maybe_fork = po; (async_fork; po?)?
R_async = (R \ RedRead) & range(async_fork; po)
obs = strong_rf; (rmw; po_loc?; strong_rf)*
release_pattern = [(F_PLN | F_DATA | F_IMP_ASYNC) & Rel]; po_maybe_fork; [W]
                | [F_FLAG & Rel]; (po_maybe_fork & same_va_op); [W]
acquire_pattern = [R \ RedRead]; po; [(F_PLN | F_DATA) & Acq]
                | [R \ RedRead]; (po & same_va_op); [F_FLAG & Acq]
                | [R_async]; po; [MBarrierOp & W]; obs; [MBarrierOp & R];
                  ((po; [(F_PLN | F_DATA) & Acq]) | ((po & same_va_op); [F_FLAG & Acq]))
fence_sync = ([F] \ (from_proxy; to_proxy^-1)); (po & fence_same_proxy)
rel_acq_pairs = morally_strong & fence_same_proxy & (release_pattern; obs; acquire_pattern)
sw = rel_acq_pairs | constructed_sync | sc | fence_sync
op_restrict = {(f,op) in F_DATA*Op | address(f) <= address(op) and address(op) < address(f) + num_bytes(f)}
            | ((F_IMP_ASYNC*Op) & po^-1)
cause_pre = (po & access_same_proxy); [(F_PLN | F_FLAG | F_IMP) & Rel]
          | (po & access_same_proxy & op_restrict^-1); [F_DATA & Rel]
          | (po & op_restrict^-1); [F_IMP_ASYNC]
cause_post = [(F_PLN | F_FLAG | F_IMP) & Acq]; (po & access_same_proxy)
           | [F_DATA & Acq]; (po & access_same_proxy & op_restrict)
acq_rel_hop = [F & Acq]; (po & (to_proxy; from_proxy^-1)); [F & Rel]
acq_rel_hop(x) = {(a,b) in acq_rel_hop | forall f in {a,b} & (F_DATA | F_IMP_ASYNC). (f,x) in op_restrict}
cause_base = {(x,y) | (x,y) in cause_pre?; (sw; acq_rel_hop(x)?)*; sw; cause_post?}
cause = same_va & (cause_base | (obs; (cause_base | po_loc)))
racy = same_va \ (id | (R*R) | morally_strong | cause | cause^-1)
```

## Axioms

```
Axiom 1 (Coherence)          [W]; cause; [W] in co
Axiom 2 (FenceSC)            irreflexive(sc; cause)
Axiom 3 (Atomicity)          empty(rmw & ((morally_strong & fr); (morally_strong & co)))
Axiom 4 (No-Thin-Air)        acyclic(rf | dep)
Axiom 5 (SC-per-Location)    irreflexive(com; po_loc)
Axiom 6 (Causality)          irreflexive(com?; cause)
```

## Well-formed mbarrier rules

```
cause_loc = cause | po_loc
via(X) = cause_loc; [X]; cause_loc
nointervening(d, w, r) = [d]; cause_loc; [r] in via(w) | via(w)^-1 | id
B1 (No Double Init)                     nointervening(Init, Inval, Init)
B2 (No Double Inval)                    nointervening(Inval, Init, Inval)
B3 (No PlainOp During Lifetime)         nointervening(Init, Inval, Op \ MBarrierOp)
B4 (No MBarrierOp After Inval)          nointervening(Inval, Init, MBarrierOp \ Init)
B5 (No MBarrierOp Before Init)          nointervening(MBarrierOp \ Inval, Inval, Init)
B6 (No Out-of-Range Update)             empty(MBarrierUndefined)
B7 (No Re-Init Of Declared MBarrier)    InitDecl in range([Inval]; cause_loc; [InitDecl])
```
