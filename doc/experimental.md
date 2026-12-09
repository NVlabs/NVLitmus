<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experimental features

`--experimental` (`-e`) turns on features that are not part of the PTX ISA (checked against PTX ISA 9.4). Without the flag, using one stops NVLitmus with a diagnostic that names the feature, for example:

```
[FAIL]: Instruction: 'st.weak.proxy::surface.u32 [x], 1;'.
Line: thread d0_g0_c0_b0_t0:line 6.
Problem: the surface proxy is experimental.
Expected: the --experimental flag.
Actual: flag is not set and the surface proxy is used.
Fix: change your program, or re-run NVLitmus with --experimental.
```

**Experimental is not blessed.** These features are not official PTX, and NVIDIA does not endorse them as PTX semantics. They exist to explore the memory model: some describe behaviour that no ISA version or GPU provides, and any of them may change or be removed. Do not use them as a reference for what PTX allows. The flag changes nothing else: a program that uses no experimental feature gives the same results with or without it.

## Summary

| Feature | PTX 9.4 | Tests |
| --- | --- | --- |
| [Surface, texture and proxyA–C proxies](#surface-texture-and-proxyac-proxies) | no such proxies on `ld`/`st` or `fence.proxy` | [`proxies`](../src/tests/simpleptx/proxies), [`generated/cuda`](../src/tests/generated/cuda) |
| [Proxy qualifiers on `ld` and `st`](#proxy-qualifiers-on-ld-and-st) | none of these | [`tensormap_cp_fenceproxy`](../src/tests/simpleptx/barriers/tensormap_cp_fenceproxy), [`fence`](../src/tests/simpleptx/fence) |
| [Proxy fence pairs other than `tensormap::generic`](#proxy-fence-pairs-other-than-tensormapgeneric) | only `.tensormap::generic`, with `[addr], size` on the acquire | [`proxies`](../src/tests/simpleptx/proxies), [`cp_async_bulk_tensor`](../src/tests/simpleptx/barriers/cp_async_bulk_tensor), [`generated/cuda`](../src/tests/generated/cuda) |
| [Strong `cp.async`](#strong-cpasync) | no `.sem` or `.scope` | [`strong_cp_async`](../src/tests/simpleptx/barriers/strong_cp_async), [`memory_model_examples/buffer_handoff`](../src/tests/simpleptx/memory_model_examples/buffer_handoff), [`memory_model_examples/strong_async_ops`](../src/tests/simpleptx/memory_model_examples/strong_async_ops) |
| [Strong `cp.async.bulk` without `.b128`](#strong-cpasyncbulk-without-b128) | `.b128` only | [`strong_cp_async_bulk`](../src/tests/simpleptx/barriers/strong_cp_async_bulk) |
| [`cp.async.bulk` sizes that are not a multiple of 16](#cpasyncbulk-sizes-that-are-not-a-multiple-of-16) | size must be a multiple of 16 | [`cp_async_bulk`](../src/tests/simpleptx/barriers/cp_async_bulk), [`strong_cp_async_bulk`](../src/tests/simpleptx/barriers/strong_cp_async_bulk) |
| [`st.async` beyond the weak form](#stasync-beyond-the-weak-form) | weak `.shared::cluster` form, or `.release.{gpu,sys}` without an mbarrier | [`strong_st_async`](../src/tests/simpleptx/barriers/strong_st_async), [`st_async.cu`](../src/tests/cuda/barriers/mbarrier_async/st_async.cu) |
| [Barriers without an id or membermask](#barriers-without-an-id-or-membermask) | operand required | [`nvlitmus_functionality`](../src/tests/simpleptx/nvlitmus_functionality) |
| [`.b1024` on `ld`, `st` and declarations](#b1024-on-ld-st-and-declarations) | only a qualifier of `tensormap.replace` | [`tensormap_cp_fenceproxy`](../src/tests/simpleptx/barriers/tensormap_cp_fenceproxy), [`nvlitmus_functionality`](../src/tests/simpleptx/nvlitmus_functionality) |

## Surface, texture and proxyA–C proxies

With `--experimental`, NVLitmus accepts these proxies, written as `P` below:

- `ld.relaxed.proxy::P`, `ld.acquire.proxy::P`, `ld.weak.proxy::P`
- `st.relaxed.proxy::P`, `st.release.proxy::P`, `st.weak.proxy::P`
- `fence.proxy.P`

`P` is `surface`, `texture`, `proxyA`, `proxyB` or `proxyC`.

None of these proxies is valid on `ld`, `st` or `fence.proxy` in PTX 9.4. NVLitmus uses the surface and texture proxies to model surface and texture accesses as loads and stores through those proxies. It uses proxyA–C as abstract proxies for testing the model's proxy rules.

Tests: [`src/tests/simpleptx/proxies`](../src/tests/simpleptx/proxies), [`memory_model_examples/proxies`](../src/tests/simpleptx/memory_model_examples/proxies) and the generated CUDA tests in [`src/tests/generated/cuda`](../src/tests/generated/cuda), which use `proxyA` and `proxyB`. [`scripts/generate.py`](../scripts/generate.py) generates them, and [`scripts/annotate_gen_cuda.sh`](../scripts/annotate_gen_cuda.sh) runs them with `--experimental`. [`with_surface_proxy_no_experimental.sptx.fail`](../src/tests/command_line/with_surface_proxy_no_experimental.sptx.fail), [`ld_proxy_texture_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/ld_proxy_texture_no_experimental.sptx), [`st_proxy_proxyA_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/st_proxy_proxyA_no_experimental.sptx), [`fence_proxy_proxyB_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/fence_proxy_proxyB_no_experimental.sptx) and [`ld_weak_proxy_proxyC_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/ld_weak_proxy_proxyC_no_experimental.sptx) check that each proxy is rejected without the flag.

## Proxy qualifiers on `ld` and `st`

Any `.proxy::` qualifier on `ld` or `st` needs `--experimental`, whatever the proxy. Besides the proxies above, that covers:

- `.proxy::tensormap` and `.proxy::async` on `ld.relaxed`, `ld.acquire`, `st.relaxed` and `st.release`
- `.proxy::generic` and `.proxy::async` on `ld.weak` and `st.weak`

None of these qualifiers is valid on `ld` or `st` in PTX 9.4. NVLitmus uses these qualifiers to access memory through a chosen proxy, for example to read a tensor map back through the tensormap proxy after `tensormap.cp_fenceproxy`.

Tests: [`tensormap_cp_fenceproxy`](../src/tests/simpleptx/barriers/tensormap_cp_fenceproxy), [`tensormap`](../src/tests/simpleptx/barriers/tensormap), [`cp_async_bulk_tensor`](../src/tests/simpleptx/barriers/cp_async_bulk_tensor), the `fence.proxy.async_generic*` and `fence.proxy.tensormap` tests in [`fence`](../src/tests/simpleptx/fence), and [`memory_model_examples/proxies`](../src/tests/simpleptx/memory_model_examples/proxies). [`with_ld_proxy_no_experimental.sptx.fail`](../src/tests/command_line/with_ld_proxy_no_experimental.sptx.fail) and [`st_proxy_tensormap_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/st_proxy_tensormap_no_experimental.sptx) check that the qualifiers are rejected without the flag.

## Proxy fence pairs other than `tensormap::generic`

With `--experimental`, NVLitmus accepts these unidirectional proxy fences:

- `fence.proxy.<to>::<from>.release.<scope>`
- `fence.proxy.<to>::<from>.acquire.<scope>{ [addr], size}`

`<to>` and `<from>` can be any of `tensormap`, `surface`, `generic`, `texture` and `proxyA`–`proxyC`.

Of these pairs, PTX 9.4 defines only `.tensormap::generic`, and its acquire takes `[addr], size`. That release and that acquire need no flag. An acquire without `[addr], size` needs `--experimental` for every pair. NVLitmus accepts the whole matrix so that one-way ordering between any two proxies can be explored.

Tests: [`src/tests/simpleptx/proxies`](../src/tests/simpleptx/proxies), [`cp_async_bulk_tensor`](../src/tests/simpleptx/barriers/cp_async_bulk_tensor), [`with_tensormap_acquire_no_operands_no_experimental.sptx.fail`](../src/tests/command_line/with_tensormap_acquire_no_operands_no_experimental.sptx.fail), and the generated CUDA tests. [`with_proxy_pair_no_experimental.sptx.fail`](../src/tests/command_line/with_proxy_pair_no_experimental.sptx.fail) and [`fence_proxy_acquire_pair_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/fence_proxy_acquire_pair_no_experimental.sptx) check that a release and an acquire pair are rejected without the flag.

## Strong `cp.async`

`cp.async` with `.relaxed` or a scope, for example `cp.async.ca.shared.global.relaxed.gpu`. PTX `cp.async` has no `.sem` or `.scope` qualifiers.

Tests: [`src/tests/simpleptx/barriers/strong_cp_async`](../src/tests/simpleptx/barriers/strong_cp_async), [`memory_model_examples/buffer_handoff`](../src/tests/simpleptx/memory_model_examples/buffer_handoff), [`memory_model_examples/strong_async_ops`](../src/tests/simpleptx/memory_model_examples/strong_async_ops), and [`strong_cp_async_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/strong_cp_async_no_experimental.sptx) without the flag.

## Strong `cp.async.bulk` without `.b128`

A strong `cp.async.bulk` (`.relaxed.<scope>`) needs `--experimental` unless its type is `.b128`. That covers the untyped, `.b32` and `.u32` strong forms, for example `cp.async.bulk.global.shared::cta.bulk_group.relaxed.sys.u32`. PTX 9.4's strong form allows only `.b128`, and that form needs no flag.

NVLitmus supports only `.sys` as the scope of a strong copy that completes through an mbarrier. So it rejects a strong copy from `.shared::cta` to `.shared::cluster`, where PTX allows only `.cta` and `.cluster`.

Tests: [`src/tests/simpleptx/barriers/strong_cp_async_bulk`](../src/tests/simpleptx/barriers/strong_cp_async_bulk), and the `with_cp_async_bulk_*` tests in [`command_line`](../src/tests/command_line).

## `cp.async.bulk` sizes that are not a multiple of 16

PTX 9.4 requires the size of a `cp.async.bulk` copy to be a multiple of 16. With `--experimental`, NVLitmus also accepts a constant size that is not a multiple of 16, such as a 4-byte copy of a `.u32` variable. Without the flag it stops with `cp.async.bulk size must be a multiple of 16`.

Tests: the copies of fewer than 16 bytes in [`cp_async_bulk`](../src/tests/simpleptx/barriers/cp_async_bulk) and [`strong_cp_async_bulk`](../src/tests/simpleptx/barriers/strong_cp_async_bulk), and [`with_cp_async_bulk_size4_no_experimental.sptx`](../src/tests/command_line/with_cp_async_bulk_size4_no_experimental.sptx).

## `st.async` beyond the weak form

PTX 9.4 has two `st.async` forms:

- weak: `st.async{.weak}.shared::cluster.mbarrier::complete_tx::bytes{.vec}.type [a], b, [mbar]`
- strong: `st.async{.mmio}.release.{gpu,sys}{.global}.type [a], b`, with no mbarrier. NVLitmus does not model this form.

NVLitmus has one form, which always takes an mbarrier. With `--experimental` that form also accepts strong semantics: `.release` or `.relaxed`, with `.cta`, `.cluster`, `.gpu` or `.sys`. PTX has no strong `st.async` that completes through an mbarrier, and `.relaxed` is not an `st.async` semantic at all. These model strong asynchronous stores that complete through an mbarrier. With `--experimental` it also accepts a weak `st.async` without `.mbarrier::complete_tx::bytes`.

Tests: [`strong_st_async`](../src/tests/simpleptx/barriers/strong_st_async), [`memory_model_examples/strong_async_ops`](../src/tests/simpleptx/memory_model_examples/strong_async_ops), [`st_async.cu`](../src/tests/cuda/barriers/mbarrier_async/st_async.cu), and without the flag [`strong_st_async_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/strong_st_async_no_experimental.sptx) and [`with_st_async_no_completion_mechanism_no_experimental.sptx.fail`](../src/tests/command_line/with_st_async_no_completion_mechanism_no_experimental.sptx.fail).

## Barriers without an id or membermask

PTX requires a barrier id on `bar{.cta}.sync` and `barrier{.cta}.sync`, and a membermask on `bar.warp.sync`. With `--experimental`, NVLitmus accepts these instructions without them.

Tests: [`bar_sync_no_id.sptx`](../src/tests/simpleptx/nvlitmus_functionality/bar_sync_no_id.sptx), [`barrier_sync_no_id.sptx`](../src/tests/simpleptx/nvlitmus_functionality/barrier_sync_no_id.sptx), [`bar_warp_sync_no_mask.sptx`](../src/tests/simpleptx/nvlitmus_functionality/bar_warp_sync_no_mask.sptx).

## `.b1024` on `ld`, `st` and declarations

`.b1024` is not PTX for `ld`, `st` or variable declarations. PTX 9.4 uses it only as a qualifier of `tensormap.replace`, where it names the 1024-bit tensor-map object; that use needs no flag.

With `--experimental`, NVLitmus also accepts it on `ld`, `st` and declarations, so that a 128-byte tensor map can be held and compared as one value. For example, a map can be declared as `.global .b1024 descriptor`, copied by `tensormap.cp_fenceproxy` and read back with `ld.relaxed.proxy::tensormap.gpu.b1024`. A `.tma.b1024` tensor-map declaration is NVLitmus syntax, not this feature, and needs no flag.

Tests: [`tma_decl`](../src/tests/simpleptx/barriers/tma_decl), [`tensormap`](../src/tests/simpleptx/barriers/tensormap), [`tensormap_cp_fenceproxy`](../src/tests/simpleptx/barriers/tensormap_cp_fenceproxy), [`cp_async_bulk_tensor`](../src/tests/simpleptx/barriers/cp_async_bulk_tensor), and `b1024*.sptx` and [`allow_forbid_b1024.sptx`](../src/tests/simpleptx/nvlitmus_functionality/allow_forbid_b1024.sptx) in [`nvlitmus_functionality`](../src/tests/simpleptx/nvlitmus_functionality). Without the flag, [`ld_weak_b1024_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/ld_weak_b1024_no_experimental.sptx), [`st_weak_b1024_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/st_weak_b1024_no_experimental.sptx) and [`b1024_decl_no_experimental.sptx`](../src/tests/simpleptx/nvlitmus_functionality/b1024_decl_no_experimental.sptx) check that each is rejected.

## Elsewhere in the tool

- **Templated tests** are an experimental way to mass-produce tests from templates with embedded Python ([`scripts/templates`](../scripts/templates)). They do not depend on `--experimental`. See the testing section of the [README](../README.md).
- **NVLitmus test syntax** is not PTX, but it is not experimental either. This covers `assert`, `assume`, `permit`, `allow`, `forbid` and `while(...)`, and the SimplePTX-only declarations: `.tma.b1024` and `.mbarrier.b64` named-field initialisers, and scalar `bf16`, `e4m3` and `e5m2` values. See [`sptx_syntax.md`](sptx_syntax.md).
- **[`run_tests.py`](../scripts/run_tests.py)** adds `--experimental` to every exit-code test, so those suites never run a test without it.
- **Developer environment variables:**
  - `NVLITMUS_MBARRIER_WAIT`, when set (even empty), makes every `mbarrier.try_wait` succeed. Tests: [`with_mbarrier_wait_env.sptx`](../src/tests/command_line/with_mbarrier_wait_env.sptx), [`with_mbarrier_wait_env_parity.sptx`](../src/tests/command_line/with_mbarrier_wait_env_parity.sptx).
  - `NVLITMUS_TRAP_FACT`, set to the name of a solver fact, aborts NVLitmus when that fact is added, so that a debugger stops there.
