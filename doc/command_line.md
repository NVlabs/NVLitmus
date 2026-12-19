<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVLitmus Command-Line Reference

`nvlitmus` takes an input file (`.cu`, `.sptx`, or `.ptx`) plus options. Run `nvlitmus -h` for the canonical list; the same flags are documented below with one runnable example each.

## Input-selection flags

### `--simpleptx`, `--sptx`

Parse input as SimplePTX: same PTX instruction mnemonics but no module boilerplate (`.version`, `.target`, register/function declarations, `ret`), plus macros (`while(<instr>; <cond>)`, `assert`, `permit`, `assume`, `allow`, `forbid`), `dX_bY_tZ { … }` thread blocks, and top-level global init (`.global .u32 x = 0;`). See `src/tests/simpleptx/` for examples. Default is CUDA input.

Example — [`with_sptx_flag.sptx`](../src/tests/command_line/with_sptx_flag.sptx):

```bash
nvlitmus ../src/tests/command_line/with_sptx_flag.sptx --sptx
```

### `--ptx`

Parse input as raw PTX (as emitted by `nvcc --ptx`). Mutually exclusive with `--sptx`.

Example — [`MP_simplified.ptx`](../src/tests/ptx/MP_simplified.ptx), raw-PTX message passing:

```bash
nvlitmus --all --ptx --succinct ../src/tests/ptx/MP_simplified.ptx
```

### `--layout <N>blocks_<M>threads`

Replicate each thread body across `N` blocks x `M` threads (the same `_Nblocks_Mthreads` suffix grammar CUDA thread-function names use).

Raw PTX — [`MP_layout_threads.ptx`](../src/tests/ptx/layout/MP_layout_threads.ptx): one body where `--layout 1blocks_2threads` makes tid 0 the producer and tid 1 the consumer:

```ptx
.version 8.7
.target sm_90
.address_size 64

.visible .global .align 4 .u32 data;
.visible .global .align 4 .u32 flag;

.visible .entry _Z2mpv()
{
    mov.u32 r0, %tid.x;
    setp.eq.s32 %p1, r0, 0;
    @!%p1 bra CONSUMER;
    st.global.u32 [data], 42;
    st.release.gpu.u32 [flag], 1;
    bra END;
CONSUMER:
    ld.acquire.gpu.u32 r1, [flag];
    assume.eq.u32 r1, 1;
    ld.global.u32 r2, [data];
    assert.eq.u32 r2, 42;
END:
    ret;
}
```

```bash
nvlitmus --all --ptx --succinct --layout 1blocks_2threads ../src/tests/ptx/layout/MP_layout_threads.ptx
```

CUDA — [`mp_syncthreads.cu`](../src/tests/cuda/layout/mp_syncthreads.cu): the same body with `threadIdx.x`, no thread id in the name:

```cpp
__device__ int data;
__device__ void mp() {
    if (threadIdx.x == 0) {
        data = 42;
    }
    __syncthreads();
    if (threadIdx.x == 1) {
        assert(data == 42);
    }
}
```

```bash
nvlitmus --all --succinct --experimental --layout 1blocks_2threads ../src/tests/cuda/layout/mp_syncthreads.cu
```

SimplePTX — [`MP_layout_threads.sptx`](../src/tests/simpleptx/layout/MP_layout_threads.sptx): the same body in SimplePTX:

```ptx
.global .u32 data = 0;
.global .u32 flag = 0;

d0_b0_t0 {
    mov.u32 r0, %tid.x;
    setp.eq.u32 %p, r0, 0;
    @!%p bra CONSUMER;
    st.global.u32 [data], 42;
    st.release.gpu.u32 [flag], 1;
    bra END;
CONSUMER:
    assume(ld.acquire.gpu.u32 r1, [flag]; == 1);
    assert(ld.global.u32 r2, [data]; == 42);
END:
    ret;
}
```

```bash
nvlitmus --all --sptx --succinct --experimental --layout 1blocks_2threads ../src/tests/simpleptx/layout/MP_layout_threads.sptx
```

### `-G`

Compile `.cu` with `nvcc -G` (no optimizations). Useful when the optimizer drops litmus assertions. CUDA input only.

Example — [`with_default_cu_G_flag.cu`](../src/tests/command_line/with_default_cu_G_flag.cu):

```bash
nvlitmus -G --succinct --experimental ../src/tests/command_line/with_default_cu_G_flag.cu
```

## Execution-control flags

### `-h`, `--help`

Print usage and exit.

Example — [`help.cu`](../src/tests/command_line/help.cu):

```bash
nvlitmus --help ../src/tests/command_line/help.cu
```

### `-v`

Increase verbosity (repeatable, max 4). Level 1 enables `--dump-checks` and echoes the invocation; 2 adds `--dump-parser`/`--dump-analysis`; 3 adds `--dump-init` and full model dumps; 4 also prints the PTX that `nvcc` produces for CUDA input.

Examples — [`with_verbose_sptx_flag.sptx`](../src/tests/command_line/with_verbose_sptx_flag.sptx), [`with_verbose2_sptx_flag.sptx`](../src/tests/command_line/with_verbose2_sptx_flag.sptx), [`with_verbose3_sptx_flag.sptx`](../src/tests/command_line/with_verbose3_sptx_flag.sptx):

```bash
nvlitmus ../src/tests/command_line/with_verbose_sptx_flag.sptx --sptx -v
nvlitmus ../src/tests/command_line/with_verbose2_sptx_flag.sptx --sptx -v -v
nvlitmus ../src/tests/command_line/with_verbose3_sptx_flag.sptx --sptx -v -v -v
```

### `-r`

Exit non-zero on any failed check (sanity or user). Without `-r`, `nvlitmus` always exits 0. Implied by `--quiet`.

Example — [`with_r_flag_nonzero_return_racy.sptx`](../src/tests/command_line/with_r_flag_nonzero_return_racy.sptx):

```bash
nvlitmus -r ../src/tests/command_line/with_r_flag_nonzero_return_racy.sptx --sptx
```

### `-o <filename>`

Route stdout to `<filename>`. Warnings still go to stderr; ANSI color is suppressed.

```bash
nvlitmus -o nvlitmus.log ../src/tests/command_line/with_sptx_flag.sptx --sptx
```

### `--quiet`, `-q`

Silence stdout and graph generation. Implies `-r`. Useful in CI.

```bash
nvlitmus -q ../src/tests/command_line/with_sptx_flag.sptx --sptx
```

### `--succinct`

Print only PASS/FAIL lines plus the `--all` outcome list (implies `--all`). Handy for regression diffs.

Example — [`with_succinct_sptx_flag.sptx`](../src/tests/command_line/with_succinct_sptx_flag.sptx):

```bash
nvlitmus --succinct ../src/tests/command_line/with_succinct_sptx_flag.sptx --sptx
```

### `--json`

Write an execution-graph
JSON file per witnessed execution. The file is written to
`$NVLITMUS_OUTPUT_PATH`; when `$NVLITMUS_SERVER` is set, the printed
`See execution graph:` line links to the file under that server (as for
the HTML graphs), otherwise it prints the local JSON path.

Example — [`with_json_sptx_flag.sptx`](../src/tests/command_line/with_json_sptx_flag.sptx):

```bash
NVLITMUS_OUTPUT_PATH=/tmp nvlitmus --json ../src/tests/command_line/with_json_sptx_flag.sptx --sptx
```

### `--ptx6`

Use the legacy PTX 6 model.

```bash
nvlitmus --ptx6 ../src/tests/command_line/with_sptx_flag.sptx --sptx
```

### `--experimental`, `-e`

Enable features that are not PTX. [Experimental features](experimental.md) lists each one and why it is experimental. Experimental is not blessed: these are not official PTX.

Example — [`with_experimental_sptx_flag.sptx`](../src/tests/command_line/with_experimental_sptx_flag.sptx):

```bash
nvlitmus --experimental ../src/tests/command_line/with_experimental_sptx_flag.sptx --sptx
```

## Outcome-display flags

### `--exhaustive`, `--all`

Enumerate every distinct outcome over all registers and locations referenced by any `assert`/`permit`/`assume`/`allow`/`forbid`, not just the first. Pairs well with `--succinct` (which implies `--all`).

Example — [`with_all_sptx_flag.sptx`](../src/tests/command_line/with_all_sptx_flag.sptx):

```bash
nvlitmus --all ../src/tests/command_line/with_all_sptx_flag.sptx --sptx
```

### `--hex`

Print registers and addresses in hex (decimal by default). Effect is mostly visible on multi-word numerals and graph output.

```bash
nvlitmus --hex ../src/tests/command_line/with_sptx_flag.sptx --sptx
```

### `--no-color-diagnostics`

Disable ANSI color. Already off when stdout is not a TTY or `-o` is set, so this is mainly for interactive sessions piped through `less`/`tee`.

```bash
nvlitmus --no-color-diagnostics ../src/tests/command_line/with_sptx_flag.sptx --sptx
```

## Check-disabling flags

### `--disable-race-check`, `--drc`

Skip the data-race sanity check.

Examples — [`with_disable_race_check_sptx_flag.sptx`](../src/tests/command_line/with_disable_race_check_sptx_flag.sptx), [`with_disable_race_check_drc_short_flag.sptx`](../src/tests/command_line/with_disable_race_check_drc_short_flag.sptx):

```bash
nvlitmus --disable-race-check ../src/tests/command_line/with_disable_race_check_sptx_flag.sptx --sptx
nvlitmus --drc ../src/tests/command_line/with_disable_race_check_drc_short_flag.sptx --sptx
```

### `--disable-sanity-check`, `--dsc`

Skip all sanity checks; only user `assert`/`permit`/`forbid`/`allow` run. Combined with `--duc`, nothing runs (nvlitmus warns).

Examples — [`with_disable_sanity_check_sptx_flag.sptx`](../src/tests/command_line/with_disable_sanity_check_sptx_flag.sptx), [`with_dsc_short_sptx_flag.sptx`](../src/tests/command_line/with_dsc_short_sptx_flag.sptx):

```bash
nvlitmus --disable-sanity-check ../src/tests/command_line/with_disable_sanity_check_sptx_flag.sptx --sptx
nvlitmus --dsc ../src/tests/command_line/with_dsc_short_sptx_flag.sptx --sptx
```

### `--disable-user-check`, `--duc`

Skip user `assert`/`permit`/`forbid`/`allow`; run sanity checks only.

Example — [`with_disable_user_check_sptx_flag.sptx`](../src/tests/command_line/with_disable_user_check_sptx_flag.sptx):

```bash
nvlitmus --disable-user-check ../src/tests/command_line/with_disable_user_check_sptx_flag.sptx --sptx
```

## Debug-dump flags

### `--dump-init`

Print the initial-state table before analysis. Implied by `-v -v -v`.

Example — [`with_dump_init_sptx_flag.sptx`](../src/tests/command_line/with_dump_init_sptx_flag.sptx):

```bash
nvlitmus --dump-init ../src/tests/command_line/with_dump_init_sptx_flag.sptx --sptx
```

### `--dump-parser`

Print parser debug output. Implied by `-v -v`.

Example — [`with_dump_parser_sptx_flag.sptx`](../src/tests/command_line/with_dump_parser_sptx_flag.sptx):

```bash
nvlitmus --dump-parser ../src/tests/command_line/with_dump_parser_sptx_flag.sptx --sptx
```

### `--dump-analysis`

Print semantic-analysis output, including the axiomatic model. Implied by `-v -v`.

Example — [`with_dump_analysis_sptx_flag.sptx`](../src/tests/command_line/with_dump_analysis_sptx_flag.sptx):

```bash
nvlitmus --dump-analysis ../src/tests/command_line/with_dump_analysis_sptx_flag.sptx --sptx
```

### `--dump-checks`

Print each sanity check with its PASS/FAIL. Implied by `-v`.

Example — [`with_dump_checks_sptx_flag.sptx`](../src/tests/command_line/with_dump_checks_sptx_flag.sptx):

```bash
nvlitmus --dump-checks ../src/tests/command_line/with_dump_checks_sptx_flag.sptx --sptx
```

### `--dump-ptx`

Run `nvcc` and print the resulting PTX before the checks run. CUDA input only.

Example — [`with_dump_ptx_flag.cu`](../src/tests/command_line/with_dump_ptx_flag.cu):

```bash
nvlitmus --dump-ptx ../src/tests/command_line/with_dump_ptx_flag.cu
```

### `--dump-timing`

Print per-stage wall-clock timing at the end of the run.

Example — [`with_dump_timing_sptx_flag.sptx`](../src/tests/command_line/with_dump_timing_sptx_flag.sptx):

```bash
nvlitmus --dump-timing ../src/tests/command_line/with_dump_timing_sptx_flag.sptx --sptx
```

### `--dump-smtlib`

Write each Z3 query to `*.smt2`. Debug builds only; release builds warn and ignore.

```bash
nvlitmus --dump-smtlib ../src/tests/command_line/with_sptx_flag.sptx --sptx
```
