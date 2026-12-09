<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FileCheck Directives

The FileCheck test harness keeps a test program and its output checks in the same source file. `scripts/filecheck_runner.py` runs the command on each file's `RUN` line, combines its standard output and standard error, and checks the result with FileCheck against the file's `CHECK` directives.

## Directives

```text
// RUN: nvlitmus --all --succinct test.sptx --sptx
// CHECK: Permitted: 1
// CHECK-NEXT: 1: { line 5:r0 = 1 }
```

A test has exactly one `RUN` line. The runner uses only the first one; later `RUN` lines are ignored.

Commands run from the directory in which the runner was started. When a command contains an argument whose basename is the test filename, the runner replaces that argument with the absolute test path.

FileCheck rejects empty input, so when a command that passes `-q` or `--quiet` prints nothing, the runner gives FileCheck a placeholder line instead.

## Running the tests

```bash
python3 scripts/filecheck_runner.py src/tests/simpleptx src/tests/ptx
python3 scripts/filecheck_runner.py src/tests/simpleptx -w 8 -t 360
```

The target arguments are directories and are searched recursively. Files ending in `.py`, `.sh`, `.md`, `.cpp`, `.swp` or `.dnf` are not tests; every other file must have a `RUN` line. `-w` sets the number of files checked in parallel (default: the number of CPU cores) and `-t` the time limit for each command in seconds (default: 60).

When `RUBIGI_NO_CUDA` is set, the runner skips each file whose `RUN` line runs `nvlitmus` on CUDA input, that is without `--sptx` or `--ptx`, and prints `[SKIP] <file>: needs CUDA`.

For each failing file the runner prints `[FAIL]`, the command it ran and FileCheck's output. A timeout counts as a failure. The exit status is the number of files that failed.

## FileCheck directives

The most common FileCheck directives are:

- `CHECK: text` searches for `text` after the previous positive match.
- `CHECK-NEXT: text` requires `text` on the line immediately after the previous match.
- `CHECK-NOT: text` requires `text` not to occur between the surrounding positive matches, or before or after them when it is at an edge.
- `CHECK-EMPTY:` requires the line immediately after the previous match to be empty.

FileCheck treats ordinary checked text literally. Put a regular expression inside `{{...}}`, such as `{{[0-9]+}}`.

See the [LLVM FileCheck documentation](https://llvm.org/docs/CommandGuide/FileCheck.html) for reference.

Here is a small test:

```text
.global .u32 x = 0;

d0_b0_t0() {
    st.u32 [x], 1;
    ld.u32 r0, [x];
}

// RUN: nvlitmus --all --succinct test.sptx --sptx
// CHECK: Permitted: 1
// CHECK-NEXT: 1: { line {{[0-9]+}}:r0 = 1 }
```
