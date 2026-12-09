<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

Guidance for AI coding agents working in this repository. [README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md) are the full documentation.

## Layout

- `src/relation.*`, `src/solver.*`, `src/graphviz.*` and `src/common.*`: Rubigi, the relational modeling framework, built on Z3.
- `src/ptx/`: the PTX memory model and the CUDA, PTX and SimplePTX front ends.
- `src/tools/`: `nvlitmus`.
- `src/tests/`: the litmus tests. `scripts/template.py` and `scripts/generate.py` generate `src/tests/generated/`; change the generators, not the generated files.
- `doc/`: reference documentation. [doc/experimental.md](doc/experimental.md) lists the features behind `--experimental`.

## Build and test

From a `build` directory:

```
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j install
make test-quick
make test
```

`make test-quick` runs the quick suites and `make test` runs every suite. A test runs its `// RUN:` line and checks the output against its `// CHECK:` lines with FileCheck. A test whose extension contains `.fail` is expected to exit with a non-zero code.

## Checking PTX kernels with nvlitmus

nvlitmus checks a PTX kernel against the PTX memory model and reports data races.

### Run a kernel

```bash
nvlitmus --ptx -r --layout 2blocks_2threads kernel.ptx
```

| Flag | Use |
|---|---|
| `--ptx` | The input is PTX. |
| `-r` | Exit with the code below. Without it, nvlitmus exits 0 even when it finds a race. |
| `--layout <N>blocks_<M>threads` | Run the kernel as N blocks of M threads. Without it, the kernel's name sets the threads (e.g. a `_2blocks_2threads` suffix), or the kernel runs as one thread. The cost grows quickly with the number of threads: use the smallest layout that has the threads involved. |
| `--json` | Write each witness as JSON instead of drawing an HTML graph. |
| `-v` | Also print the command line and every check with its result. |

Witness graphs are drawn with Graphviz `dot`. Where it is not installed, pass `--json`, `--succinct` or `-q`, or the run fails at its first witness with `graphviz command failed`.

### Return codes (with `-r`)

The code ORs these bits:

| Bit | Meaning |
|---|---|
| 1 | Input rejected (a parse error, an unsupported instruction), or nvlitmus ran out of memory or could not draw a witness graph. |
| 2 | The solver could not decide a check. |
| 4 | A forbidden execution was found, e.g. a race. |
| 8 | A required execution was not found, e.g. a well-formed execution. |
| 16 | A sanity check failed. |

| rc | Meaning | What to do |
|---|---|---|
| 0 | No race; every check passed. | |
| 1 | Bit 1 alone: the `[FAIL]` line says why. | Fix the input, give more memory, or add `--json`. |
| 20 | A race. | Read the report. |
| 24 | No well-formed execution, e.g. a loop that must iterate. | See **Loops** below. |

A clean result holds for the threads checked, for every value of the kernel's parameters, and within the limits below.

### Reading a race report

A data race is two conflicting accesses, at least one a write, that are not morally strong and not ordered by causality order (PTX ISA 9.4 sections 8.7, 8.7.1 and 8.9.5).

```
[FAIL]: Sanity check 'Program has data races.'
[FAIL]: Non-benign race detected between:
           i21: thread d0_g0_c0_b0_t0:line 39 'ld.shared.b32   %r13, [%r12+1020];' and
           i44: thread d0_g0_c0_b0_t1:line 37 'st.shared.b32   [%r11], %r8;'
```

- Each pair of lines is two racing accesses: event, thread, PTX line and instruction. An event `i<N>` can have a suffix for one part of an instruction, e.g. `i191_e0` the first element of a vector load or `i400_w0` the first write of a tensor copy.
- Thread names `d<device>_g<grid>_c<cluster>_b<CTA>_t<thread>` show whether the two threads share a CTA (same `c` and `b`), a cluster (same `c`) or neither.
- The witness (`See execution graph:`, or `See execution JSON:` with `--json`) is one execution with the race. It gives every event's thread, address, value, scope and proxy, and the relations between events, e.g. `racy` (the racing pairs), `po` (program order), `rf` (the write each read reads from), `co` (the order of writes to one address) and `cause` (causality order): a racing pair is in `cause` neither way.
- `[WARNING]` lines say what the run assumed or modelled less exactly, and what that means.

To find the missing order, check in turn:

1. Is there a release before the write and an acquire after the read: a barrier, an mbarrier wait, or `st.release`/`ld.acquire` on a flag (section 8.8)?
2. Do their scopes include both threads, e.g. `.cluster` or `.gpu` between CTAs (section 8.7)?
3. Are both accesses in the same proxy (section 8.6)? Bulk and tensor copies access memory in the async proxy. Once a thread observes a copy's completion, the copy's writes are visible to the generic proxy.
4. Can the mbarrier wait complete on another phase than the arrival or `complete_tx` it relies on?

### Limits, by effect

- **Loops**: nvlitmus does not take backward branches. It warns `Assuming backward branches are not taken` and checks only the executions in which each loop exits on its first pass. Races in later iterations are not found, and a loop that must iterate leaves no well-formed execution (rc 24).
- **Tensor copies** (`cp.async.bulk.tensor`): only tensor coordinates `{0}` are accepted. A copy moves the elements of the shared-memory variable its address names, or one 2-byte element when the address is not a declared variable. Races on the rest of the tile are not found.

### Compiler Explorer

- Run a local Compiler Explorer as [README.md](README.md#compiler-explorer-integration) describes. Paste the PTX and put the flags in the compiler options, e.g. `--ptx --layout 2blocks_2threads`; `--ptx` is required.
- Leave out `-r`: with a nonzero exit code the CE shows only the warnings and `Compiler returned: <rc>`.
- The CE adds `--json`. With `NVLITMUS_SERVER` set, `See execution graph:` links to the witness JSON.
- The CE stops long runs: run big kernels from the shell.

### Environment variables

| Variable | Effect |
|---|---|
| `NVLITMUS_OUTPUT_PATH` | The directory for witness files (default `$TMPDIR/rubigi`). |
| `TMPDIR` | The directory for temporary files (default `/tmp`). |
| `NVLITMUS_SERVER` | `See execution graph:` links start with this URL, followed by the witness file's path under `NVLITMUS_OUTPUT_PATH`, instead of the file's own path. |
| `NVLITMUS_PREFIX` | CUDA (`.cu`) input only: the directory that holds `include/nvlitmus.h` (default: the current directory). |
| `NVLITMUS_MBARRIER_WAIT` | Set to anything (even empty), it makes every `mbarrier.try_wait` succeed whether or not its phase completed, with the warning `assuming try_wait always succeeds!`, so it can hide races. For debugging only: leave it unset. |
| `NVLITMUS_TRAP_FACT` | For debugging only: the run aborts when the solver is given the fact of this name. |

## Conventions

- Sign off every commit (`git commit -s`), as [CONTRIBUTING.md](CONTRIBUTING.md) describes.
- Format C++ with `clang-format` and check it with `clang-tidy`. Check Python with `ruff`.
- Start new files with the SPDX header the other files use: the `NVIDIA CORPORATION & AFFILIATES` copyright and `Apache-2.0`.
- Comments say what the code does.
- Diagnostics state what is supported.
- Errors about an instruction use `instrFailMsg` where possible, so the message gives the instruction, its line, the problem, what was expected, what was found and the fix.
- A test that lists outcomes runs with `--all --succinct` and checks `// CHECK: Permitted: N`, then each of the N outcomes on its own `// CHECK:` line.
