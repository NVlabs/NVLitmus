<!--
SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

[![build-and-test](https://github.com/NVlabs/NVLitmus/actions/workflows/build-and-test.yml/badge.svg)](https://github.com/NVlabs/NVLitmus/actions/workflows/build-and-test.yml)

<h1>NVLitmus</h1>

> NVLitmus and the other tools in this repository are experimental software, not official NVIDIA products. Some test cases and reported outcomes may not be fully reviewed, and NVLitmus's implementation of the memory model may change. Refer to [Chapter 8 of the PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model) as the authoritative reference for the memory model.

This repository contains:

- [Rubigi](#rubigi), a relational modeling framework.
- [NVLitmus](#nvlitmus), built on Rubigi, a tool that statically analyzes small PTX programs or CUDA programs ("litmus tests") and checks them for data races according to the rules of the [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model).

Contact NVLitmus Developers (nvlitmus_devs@nvidia.com) with questions, comments, or bug reports.

NVLitmus can also be run inside a local Compiler Explorer instance; see [Compiler Explorer Integration](#compiler-explorer-integration).

<h1>Contents</h1>

- [Running NVLitmus](#running-nvlitmus)
- [Litmus Test Syntax](#litmus-test-syntax)
- [Use Cases](#use-cases)
- [Installation](#installation)
- [Contributing](#contributing)
- [Frequently Asked Questions](#frequently-asked-questions)
- [History and Papers](#history-and-papers)
- [Security](#security)
- [License](#license)
- [Notice and Disclaimer](#notice-and-disclaimer)

# Running NVLitmus
<a name="nvlitmus"></a>

## Quick Install
If you just want to try NVLitmus interactively, run a local Compiler Explorer instance (see [Compiler Explorer Integration](#compiler-explorer-integration)).

If you need NVLitmus in a shell (for instance to run multiple tests on it), build a local copy in Docker (see [With Docker](#with-docker)). We support Linux amd64 and arm64 builds.

## How to Use NVLitmus

First, some caveats:
* NVLitmus is under active development and features may be missing.
* NVLitmus supports a small subset of PTX ("SimplePTX") that is relevant to the memory model. It is unlikely to support all of PTX.
* NVLitmus scales to programs with maybe a few dozen memory operations.

See the [tests](src/tests/cuda) folder for examples.

## Running a SimplePTX Litmus Test

Copy the following example into a local Compiler Explorer instance (see [Compiler Explorer Integration](#compiler-explorer-integration)), or run it from a shell as shown below.

SimplePTX mode allows for writing litmus tests not in CUDA, but rather in a variant of PTX that:
* Removes boilerplate, for brevity
* Adds macros such as `while` and `assert`, for convenience.

For example, see [whileloop.sptx](src/tests/simpleptx/nvlitmus_functionality/whileloop.sptx):
```
// Initial state of global x and y
.global .u32 x = 0;
.global .u32 y = 0;
.global .u32 flag = 0;

// device 0, block 0, thread 0
d0_b0_t0() {
    st.u32 [x], 42;
    st.release.gpu.u32 [flag], 1;
}

// device 0, block 1, thread 0
d0_b1_t0() {
    // while(ld.acquire.gpu.u32 r1, [flag]; < 1) {}
    assert(ld.u32 r2, [x]; == 42);
}
```
To run this using NVLitmus, add `--simpleptx` to the nvlitmus command line (The CE instance has a box on the right to input command-line arguments):

```
> nvlitmus --simpleptx src/tests/simpleptx/nvlitmus_functionality/whileloop.sptx
[FAIL]: Sanity check 'Program has data races.'
[FAIL]: Non-benign race detected between:
           i0: thread d0_g0_c0_b0_t0:line 10 'st.u32 [x], 42;' and
           i2: thread d0_g0_c0_b1_t0:line 17 'ld.u32 r2, [x];'

[FAIL]: At least one sanity check failed.

User check on thread d0_g0_c0_b1_t0:line 17 'assert.eq.u32 r2, 42;'
[FAIL]: Counterexample { r2 = 0 } is observed.

[FAIL]: At least one user check failed.

Re-run with '-v' for more information.
```

Note the test fails because the user `assert` has  been violated.

nvlitmus runs the whileloop sptx program as follows:
* Given the fixed initial state where `x` and `y` are global `u32` types, both initialised to `0`.
* Run each "thread" function `d0_b0/1_t0` in parallel, executing each instruction in each thread.
* Each thread reads and writes to shared memory, storing data in local registers according to the semantics of the PTX model.
* Given "assert" statements, check if the program reads particular values at particular points in time.

The sequence of reads and writes to memory made by these instructions form an "execution" and a concurrent program has multiple such executions. Each execution assigns values to program state in a particular order thus inducing multiple possible final states (or "outcomes").

In the above example, the assert statement checks if there is an execution where register `r2` has any value other than 42. Such an execution is undesirable as it means the store to `x` on the first "producer" thread (`d0_b0_t0`) happens after the read of `x` by the second "consumer" thread (`d0_b1_t0`). In the above case we observe an outcome where `{ r2 = 0 }`. To prevent this undesirable outcome, uncomment the `while` loop line of code to ensure the consumer thread spins on the `flag` value until it is set to `1`. Run nvlitmus again to see the bad outcome disappear:

```
[PASS]: All sanity checks succeeded.

User check on thread d0_g0_c0_b1_t0:line 17 'assert.eq.u32 r2, 42;'
[PASS]: Bad outcome is not observable.

[PASS]: All user checks succeeded.

Re-run with '-v' for more information.
```
And now the test passes!

## Passing CUDA C/C++ programs to NVLitmus

By default nvlitmus accepts CUDA C/C++ code (see for instance the below example [here](src/tests/cuda/memory_model_examples/weak_accesses/MPw.cu)).

For example consider:
```
> nvlitmus src/tests/cuda/memory_model_examples/weak_accesses/MPw.cu --drc --all

[PASS]: All sanity checks succeeded.

User check on thread d0_g0_c0_b0_t1:line 17 'assert(r0 == 0 || r0 == 42);'
[PASS]: Bad outcome is not observable.

User check on command line: print all outcomes.
[PASS]: At least one outcome is observable.
1: { line 14:flag = 1, line 17:message = 0 }
2: { line 14:flag = 1, line 17:message = 42 }

[PASS]: All user checks succeeded.
```

This flow is the similar to the simplePTX flow above, with the following exceptions:
* It first compiles from CUDA to PTX using a shell call to `nvcc`.
* Parse the PTX into an internal abstract representation (the same used to parse simplePTX tests).
* Translate the litmus test into memory model primitives.
* Analyze the memory model primitives.
* Display the results in terms of assertions and outcomes that violate those assertions.

## Kernel parameters

`nvcc` passes kernel arguments in the `.param` state space, so compiled tests read them with
`ld.param` at a byte offset into one aggregate:

```ptx
.visible .entry foo(.param .align 8 .b8 foo_param_0[296])
    ld.param.u64 %rd1, [foo_param_0];
    ld.param.u64 %rd3, [foo_param_0+8];
```

NVLitmus reads a parameter at any offset, at the width the load asks for. A parameter holds no
particular value: it is host-supplied data, so each byte is unspecified, and reads that cover the
same byte agree on it. A kernel's parameters are shared by every thread in the grid; a device
function's are per-thread.

Parameters are not memory. `ld.param` performs no memory access, so a parameter never races with,
or shares a location with, a declared object. A pointer read from a parameter is an unconstrained address.

Writes must target a `.param` variable the function declares, within its bounds. Input parameters
are read-only, matching `ptxas`.

# Litmus Test Syntax

## SimplePTX Rules and Conventions for SimplePTX parsing

For a concise feature-by-feature reference with runnable examples, see [`doc/sptx_syntax.md`](doc/sptx_syntax.md).

The body of SimplePTX functions is parsed the same way as the bodies of real PTX files. We add some conventions to streamline the process.

* Put initial declarations of global objects at the top of the file. This is parsed as the initial state of shared variables. e.g `.global .u32 x = 0;` above.
* Multiple program threads follow initial declaration(s), described using the grid syntax below. e.g. `d0_b0_t0 ...`
* Each thread contains a ;-separated sequence PTX instructions, assert statements, and custom macros (all defined below).
* PTX instruction forms follow the PTX ISA, with the exception of a few non-standard instructions we use to make analysis easier.
* Asserts are used to check the value of state at particular points in program execution. e.g. `assert(ld.u32 r2, [x]; == 42)`
* Macros combine multiple instructions using a C-like syntax to capture constructs (e.g. loops) that otherwise require several lines of instructions. e.g. `while(ld.u32 r1, [x]; == 1);` re-reads location `x` while the value read is 1, and exits once it is not 1.
* We do not require that functions end with `ret` instructions. Analysing PTX code from compiled CUDA that lacks `ret`s will induce an nvlitmus warning.
* We do not require that functions have parameters in simpleptx. so `d0_b0_t0() { ...}`  or `d0_b0_t0 { ... }` are both valid.
* You can define multiple global locations on one line in simpleptx programs: e.g. `.global .u32 x = y = 0;`

## Grid names

A grid name of the form `d<n>[_c<n>]_b<n>_t<n>` will be executed with the device ID, (if applicable) cluster ID x dimension, block ID x dimension, and thread ID x dimension set to the specified values.  Setting the y and z dimensions is not currently supported. In the above `sptx` test, we use `d0_b0_t0` and `d0_b1_t0` to represent two different threads running in different blocks on the same device.

A grid name that ends in "<n>blocks", "<n>threads", or "<m>blocks_<n>threads" will instantiate the specified number of blocks and/or threads.

These two schemes can be used separately or together to control the thread hierarchy.

## Macros

There are four kinds of custom macros supported in nvlitmus:
* `while`: loop until the condition is false.
* `assert`: assert there is no execution where the condition is false.
* `permit`: require there is at least one execution where the condition is true.
* `assume`: only check executions where this condition holds (reduces the search space).

We cover `while` macros here and assertions in the next section.

<h3>While</h3>

`while(<cond>)` in C/C++ or `while(<instr>; <cond>);` in PTX.

where `<cond>` is `{ ==, !=, <=, <, >=, > } <number>`.

For `while` and `assert` macros, the rules are (mostly for parsing convenience):
* For `while` macros and CUDA asserts. Place the open parenthesis right after the keyword, with no spaces. e.g. `while(<instr>; <cond>);`
* The instruction should parse as a real PTX instruction, including semicolon. e.g. `while(ld.u32 r1, [x]; <cond>);`.
* The condition checks that some property holds given a particular value. e.g. `while(ld.u32 r1, [x]; == 1);`.
* The macro expansion will look up the destination (`d`) register (e.g. `r1` above) and the `.type` (e.g. `.u32`) modifier from the instruction, and use those in the macro expansion. e.g. `while(ld.u32 r1, [x]; == 1);` checks whether the value in the `r1` register is equal to `1`.
* CUDA `while` statements are simple: just write `while(x == 1);`

## Assertions

NVLitmus supports statically checking for possible violations of `assert()` calls.  It also checks for reachability of `permit()` calls, which behave like the opposite of `assert()` calls.  Assertion checking is enabled by default; pass `--disable-user-check` (`--duc`) to skip it and run only the sanity checks. NVLitmus also supports `assume()` calls, which tell the solver to assume the specified condition must hold true, and ignores possible executions where it does not. These calls are non-standard extensions to CUDA C++ and PTX which are ignored by compiled and passed to the Rubigi solver to check whether registers and values have certain values. The syntax is precisely:

<h3>Assert</h3>

`assert(<cond>)` in C/C++ or `assert.op.sign <var>, <val>` in PTX.

The assert statement checks whether there are states reachable that do not satisfy the condition. For instance, suppose in some PTX program you know that some register `%r1` should always have the value `42`. Then `assert.eq.s32 %r1, 42` will check if there is any execution where `%r1` is not 42. Dually, suppose `%r1` should never be assigned 42, then `assert.ne.s32 %r1, 42` can be used to check for the reachability of the bad state.

<h3>Assume</h3>

`assume(<cond>)` in C/C++ or `assume.op.sign <var>, <val>` in PTX

Assume adds global assumptions (or implications) to the verification context. Concretely, suppose you only care about the states of a PTX program where register `%r1` is 42. Then by writing `assume.s32.eq %r1, 42` you are providing hints to the solver that you care about executions where this holds.

Assumes can be combined with asserts by first assuming the program reaches a state where `%r1` has some normal value, but then later (in the same thread) asserting that `%r2` has some bad value. A smart solver can be guided to look for _bad_ states. For an example see [MP_proxy.sptx](src/tests/simpleptx/proxies/MP_proxy.sptx), which uses the abstract proxy `proxyA`: that is not PTX, and NVLitmus accepts it only with `--experimental` ([experimental features](doc/experimental.md)). If the `proxyA` fence is removed on `b1_t0`, then the bad state where `r2` is not `42` is reachable.

<h3>Permit</h3>

`permit(<cond>)` in C/C++ or `permit.op.sign <var>, <val>` in PTX

Permit documents states you expect the program should reach. For instance, suppose you expect to see at least one execution where `%r1` is assigned the value 15 in your program. Consider [permit.sptx.fail](src/tests/simpleptx/nvlitmus_functionality/permit.sptx.fail) which deliberately fails since the program writes 42 to x, and never writes 15 to x. Removing the permit statement fixes this. Permits can be used to check for expected states, and dually asserts can be used to check for unexpected states.

<h3>Allow / Forbid</h3>

`allow(<cond>)` and `forbid(<cond>)` are compound assertion statements placed outside thread bodies that use simple boolean comparisons to check complex cross-thread outcomes. `allow` checks that an outcome is reachable (like `permit`), while `forbid` checks that it is unreachable (like `assert`). Conditions are built from comparisons of registers, memory locations, and integer literals using `==`, `!=`, `<`, `>`, `<=`, `>=`, combined with `&&` (conjunction) and `||` (disjunction). Unlike inline `assert`/`permit` which are placed inside a single thread, `allow`/`forbid` can reference registers and locations from any thread. For example, given two threads that atomically increment a shared counter:

```ptx
.global .u32 counter = 0;

d0_b0_t0 {
    atom.add.relaxed.u32 r0, [counter], 1;
}

d0_b0_t1 {
    atom.add.relaxed.u32 r1, [counter], 1;
}

allow(counter == 2 && r0 == 0 && r1 == 1 || counter == 2 && r0 == 1 && r1 == 0)
```

The `allow` statement passes if at least one of the two disjunctions is observable: either thread 0 increments first (`r0 = 0, r1 = 1`) or thread 1 does (`r0 = 1, r1 = 0`), with a final counter value of 2.

# Use Cases

## Analyze Concurrent Programs

NVlitmus checks two things: "sanity" checks and "user" checks. Sanity checks consist of a number of built-in tests applied to your program before user checks are run. User checks are the assert statements outlined above, typically added to test whether a particular bad outcome is observable. Each check returns PASS or FAIL. Sanity checks are not printed to stdout unless they fail, user checks are always printed.

As a rough approximation if any sanity check fails, then there may be a bug in the user program. If sanity checks pass, but a user check fails, then the program is likely syntactically correct and passes some checks, but a particular state is (un)expectedly (un)reachable --- the semantics may be incorrect.

The sanity checks nvlitmus performs include:
* "Program has at least one well-formed execution": Checks the program passes static rules of the PTX model. If this fails then the program may have a semantic error that could cause anything to happen, including undefined behaviour.
* "Program has any consistent executions": At least one well-formed execution follows the rules of the PTX model. This should also pass.
* "Program is legal": Checks the rules of the PTX model (coherence, causality, atomicity, `fence.sc`, correct mbarrier use) hold; see [Check correct use of mbarriers](#check-correct-use-of-mbarriers).

## Detect Data Races

NVLitmus can detect data races in CUDA and PTX programs according to the definition in the "Memory Consistency Model" chapter of the PTX ISA 9.4.

The following example detects a data race that arises when mbarriers are misused. Consider the simplePTX litmus test [here](src/tests/simpleptx/barriers/st_async/st.async.racy.sptx.fail) which shows a single-threaded test that does an asynchronous store and uses the mbarrier completion mechanism to ensure the issuing thread observes the store to `a`.

Observe the output:
```
> nvlitmus --simpleptx src/tests/simpleptx/barriers/st_async/st.async.racy.sptx.fail

[FAIL]: Sanity check 'Program has data races.'
[FAIL]: Non-benign race detected between:
           i3_w: thread d0_g0_c0_b0_t0:line 17 'st.async.shared::cluster.mbarrier::complete_tx::bytes.s32  [a], 1, [bar];' and
           i7: thread d0_g0_c0_b0_t0:line 22 'ld.weak.shared.s32 %r1, [a];'

[FAIL]: At least one sanity check failed.

User check on thread d0_g0_c0_b0_t0:line 23 'assert.eq.s32 %r1, 1;'
[FAIL]: Counterexample { %r1 = 0 } is observed.

[FAIL]: At least one user check failed.

Re-run with '-v' for more information.
```

In this case nvlitmus fails as both a sanity check and a user check fail. There is a race between the asynchronous store and the load of `a` and the data race sanity check fails. The user check fails as the racy program has two outcomes: `{ a = 0 }` or `{ a = 1 }` and the assertion that `r1` (ie a read of `a`) can only be `1` fails.

The race arises because the program incorrectly uses the `mbarrier.arrive.cta` instruction when an `mbarrier.arrive.expect_tx.cta.shared.b64 complete, [bar], 4;` should have been used. The reason being that the asynchronous store uses the `complete_tx` count which must be paired with an `expect_tx` of the same size (`4`). Replace the `arrive` instruction with its `expect_tx` variant and the error goes away.

If nvlitmus detects data races, the following sanity check will fail:
* "Program has data races": if this fails then there is a data race, it may be benign in that it does not induce an unexpected outcome or it may be racy like the above example.

Many more mbarrier tests that induce races can be found [here](src/tests/simpleptx/barriers).

## Check compilation from CUDA to PTX

NVLitmus compiles CUDA C/C++ to PTX using `nvcc`, so it can help investigate selected concurrency behaviours of the PTX that `nvcc` emits for a test, subject to the supported instructions, the model's assumptions and the test's coverage. It does not show that a kernel is compiled correctly in general. Asserts in CUDA programs are compiled to asserts in the PTX program, which can be leveraged to check if compiler mappings or optimisations introduce unexpected outcomes in that test.

The NVIDIA Atomics Application Binary Interface is documented [here](https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/atomic-abi.html).

## Check correct use of mbarriers

NVLitmus can automatically detect if mbarriers are correctly used.

```
> nvlitmus ../src/tests/simpleptx/barriers/mbarrier_init_inval/double-init.sptx.fail --sptx
[FAIL]: Sanity check 'Program is legal'
[FAIL]: Sanity check 'Program is legal->Correct mbarrier use'
[FAIL]: Sanity check 'Program double initializes barriers.'
[FAIL]: Double mbarrier initialization detected between:
           i0: thread d0_g0_c0_b0_t0:line 10 'mbarrier.init.shared.b64 [bar], 1;' and
           i1: thread d0_g0_c0_b0_t0:line 11 'mbarrier.init.shared.b64 [bar], 1;'
[...]
```

## Mixed-size Accesses

NVLitmus does not model mixed-size accesses (accesses of different widths to the same location), so results for programs that use them may be wrong.

# Installation

## Dependencies

NVLitmus is a C++ project that requires (with minimum versions):
* A linux-based machine (tested on Ubuntu 22, Ubuntu 24, and MacOS)
* The `clang` or `gcc` (13.3.0) compilers and `cmake` (version 3.16).
* GNU `make` (3.81) builds NVLitmus.
* It uses the `z3` SMT solver to check programs. If CMake can't find Z3, the build downloads and installs it, which also needs `python3`.
* The regression tests are run using a `python` script (`python3.12.3`).
* Checking CUDA C/C++ programs requires `nvcc` to be installed (`sudo apt-get install cuda-nvcc-12-8`).
* `clang-format` (version 23) is used to lint the source code (`sudo apt-get install clang-format-23`, from [apt.llvm.org](https://apt.llvm.org/)). The checks run it as `clang-format`.
* `clang-tidy` (version 23) is used to check include hygiene (`sudo apt-get install clang-tidy-23`, from [apt.llvm.org](https://apt.llvm.org/)). The checks run it as `clang-tidy`.
* `Ruff` is used to lint python scripts (`pip install ruff`).
* `FileCheck` is used by the output test suites to check that test outcomes are as expected (`sudo apt-get install filecheck`).
* `dot` is used to generate execution graphs (`sudo apt-get install graphviz`).

If you are building using docker:
* `docker`
* `hpccm` only if you're building using the docker container (`pip install hpccm`).
* `ruff`

## Install NVLitmus

1. `mkdir build`
2. `cd build`
3. `cmake -DCMAKE_BUILD_TYPE={Release|Debug} -DCMAKE_INSTALL_PREFIX=<install path> [-DFORCE_COLOR=ON] ..`
  * `FORCE_COLOR` forces color in the build (`-fdiagnostics-color=always` or equivalent)
4. `make [-j[N]] install`

## Setup Environment

```
# used for calling nvcc to compile CUDA to PTX
export CUDA_PREFIX=<path to CUDA> # (e.g., /usr/local/cuda)

# used for nvlitmus.h header pre-included before processed .cu files
export NVLITMUS_PREFIX=<install path specified during CMake call>

export PATH=$NVLITMUS_PREFIX/bin:$CUDA_PREFIX/bin:$PATH

nvlitmus [options] [filename]
```

## Command-line Options

For a per-flag reference with runnable examples, see [`doc/command_line.md`](doc/command_line.md).

To see the available command-line options, run:
```
Usage: nvlitmus [options] <input filename>

Options:
 -h, --help                    : Display this message and exit (default: no display, run checks)
 --version                     : Display the NVLitmus version and exit
 -v                            : Increase verbosity level (default: 0, max: 4, e.g. -v -v == is level 2)
 -r                            : Use return code when exiting (default: return code 0, failures only printed on stdout)
 -o <filename>                 : Write output to the file instead of stdout; warnings stay on stderr (default: stdout)
 -G                            : Disable nvcc optimizations when compiling cu files (default: enabled)
 --quiet, -q                   : Do not print to stdout, files, or generate graphs/models. implies -r (default: disabled)
 --succinct                    : Print only the essential check PASS/FAIL and --all outcomes
 --json                        : Write an execution-graph JSON file per witnessed execution (even under --succinct/--quiet)
 --simpleptx, --sptx           : Take an sptx file as input (default: cu)
 --ptx                         : Take a raw ptx file as input (default: cu)
 --layout <N>blocks_<M>threads : Replicate each thread body over N blocks x M threads, e.g. 2blocks_2threads (default: as named)
 --exhaustive, --all           : Print all outcomes (default: disabled)
 --experimental, -e            : Enable features that are not PTX (default: disabled)
 --dump-init                   : Dump initial state of program (default: disabled)
 --dump-parser                 : Dump parser debug info (default: disabled)
 --dump-analysis               : Dump debug info on semantics build and analysis stage (default: disabled)
 --dump-checks                 : Dump debug info on sanity and user checks (default: disabled)
 --dump-ptx                    : Dump the PTX produced by NVCC on input cu file (default: disabled)
 --dump-timing                 : Dump timing info for each stage (default: disabled)
 --dump-smtlib                 : Dump each query as an SMTLIB file, requires DEBUG BUILD (default: disabled)
 --no-color-diagnostics        : Do not print ANSI colors out (default: print)
 --disable-race-check, --drc   : Disable data race detection (default: enabled)
 --disable-sanity-check, --dsc : Disable all sanity checks, just check asserts/permits (default: enabled)
 --disable-user-check, --duc   : Disable user asserts/permit checks, just run sanity checks (default: enabled)
 --hex                         : Outcomes and graph data are displayed in hex (default: decimal)
 --ptx6                        : Use the old ptx6 model (default: uses current PTX model)

Contact NVLitmus Developers (nvlitmus_devs@nvidia.com) with questions, comments, or bug reports.
```
Run `nvlitmus -h` to see the current list.

## Compiler Explorer Integration

First, install `node` version 16(LTS), as required by the Compiler Explorer [directions](https://github.com/compiler-explorer/compiler-explorer#developing).

Rather than mirroring upstream CE, we provide a patch against a specific version of CE.

The first step is to clone the [specific commit](https://stackoverflow.com/questions/31278902/how-to-shallow-clone-a-specific-commit-with-depth-1) that this patch is based on:

```
git init
git remote add origin https://github.com/compiler-explorer/compiler-explorer.git
git fetch --depth 1 origin 4ca94205
git checkout FETCH_HEAD
```

Then apply the patch

```
git apply <rubigi path>/patch/compiler-explorer.patch
```

Then set the same env vars as when running locally.

```
# used for calling nvcc to compile CUDA to PTX
export CUDA_PREFIX=<path to CUDA> # (e.g., /usr/local/cuda)

# used for nvlitmus.h header pre-included before processed .cu files
export NVLITMUS_PREFIX=<install path specified during CMake call>

export PATH=$NVLITMUS_PREFIX/bin:$CUDA_PREFIX/bin:$PATH
```

Then run compiler explorer:

```
make [dev] [EXTRA_ARGS='--language nvlitmus']
```

## Web server for displaying graphs

Pick a temporary directory such as `/tmp/rubigi` (the default).
```
export NVLITMUS_OUTPUT_PATH=/tmp/rubigi  # or otherwise
```

Host a basic web server at that path, e.g.,
```
cd $NVLITMUS_OUTPUT_PATH
python3 -m http.server
```

Pass the webserver information into the environment before calling nvlitmus or compiler explorer
```
export NVLITMUS_SERVER="http://<hostname>:8000"
<continue as above>
```

## JSON output

`--json` writes a self-contained JSON description of each witnessed execution
(events, relations, groupings, source, result) to `NVLITMUS_OUTPUT_PATH`, in
place of the HTML execution graph.

## With Docker

Use these instructions to build a docker container (called `rubigi:latest`) that contains the changes you made locally.

Make sure you install the required dependencies for docker listed above.

```shell
# Build & test using gcc
./scripts/docker config-gcc
./scripts/docker build
./scripts/docker tests

# OR Build & test clang
./scripts/docker config
./scripts/docker build
./scripts/docker tests

# OR Build compiler-explorer & serve it (clang-version)
./scripts/docker config
./scripts/docker build
./scripts/docker ce-setup
./scripts/docker ce-serve
```

# Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution guidelines, including the required DCO sign-off on every commit.

## File hierarchy

* [README.md](README.md)
* [CMakeLists.txt](CMakeLists.txt): Top-level build + CTest config
* [CONTRIBUTING.md](CONTRIBUTING.md): Contribution guidelines and DCO sign-off
* [LICENSE](LICENSE): Apache License 2.0
* [LICENSES](LICENSES)/: Licence texts for REUSE tooling
* [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): Third-party components, copyrights and licences
* [doc](doc)/: Development notes
  * [atom_acqrel.md](doc/atom_acqrel.md): `atom.acq_rel`, its split fence forms, and the `po_loc` extension to `obs`
  * [command_line.md](doc/command_line.md): Per-flag CLI reference with runnable examples
  * [compiler_opts.md](doc/compiler_opts.md): Notes on compiler optimisations observed in practice
  * [fences.md](doc/fences.md): Reference for the five `Fence` types
  * [fencesc.md](doc/fencesc.md): Why `fence.sc` with weak accesses forbids SB but permits IRIW
  * [filecheck_directives.md](doc/filecheck_directives.md): How to write embedded `RUN` and `CHECK` directives for FileCheck tests
  * [model.md](doc/model.md): The axiomatic model in `model.cpp`, written as relations and axioms
  * [red.md](doc/red.md): Why `red`, unlike `atom`, does not form acquire patterns
  * [sptx_syntax.md](doc/sptx_syntax.md): SimplePTX (`.sptx`) syntax reference and grammar
* [include](include)/
  * [nvlitmus.h](include/nvlitmus.h): Header pre-included before any CUDA code passed to NVLitmus
* [patch](patch)/
  * [compiler-explorer.patch](patch/compiler-explorer.patch): Patch that adds the `nvlitmus` compiler and language to Compiler Explorer
* [scripts](scripts)/: Build, test, and codegen helpers
  * [run_tests.py](scripts/run_tests.py): Regression runner keyed on exit codes (`.fail` suffix inverts expected result)
  * [filecheck_runner.py](scripts/filecheck_runner.py): Runs each test's embedded `// RUN:` line and pipes output through `filecheck`
  * [generate.py](scripts/generate.py), [template*.py](scripts), [templates](scripts/templates): Templated test-corpus generator
  * [gen_and_annotate_templates.sh](scripts/gen_and_annotate_templates.sh), [annotate_gen_cuda.sh](scripts/annotate_gen_cuda.sh): Shell drivers for the generator
  * [clang-tidy.sh](scripts/clang-tidy.sh): Include-hygiene checks (`--fix` applies them)
  * [add_check.py](scripts/add_check.py): Helper for adding `// CHECK:` directives to tests
  * [docker](scripts/docker), [recipe.py](scripts/recipe.py): Docker build targets (config / build / tests / ce-setup / ce-serve)
* [src](src)/
  * [common.h](src/common.h)/[common.cpp](src/common.cpp): Basic infrastructure common to the project
  * [solver.h](src/solver.h)/[solver.cpp](src/solver.cpp): API for the SMT solver (z3)
  * [relation.h](src/relation.h)/[relation.cpp](src/relation.cpp): Core relational modeling library
  * [graphviz.h](src/graphviz.h)/[graphviz.cpp](src/graphviz.cpp): Graphviz output for RelationalModels
  * [telemetry.h](src/telemetry.h)/[telemetry.cpp](src/telemetry.cpp): Per-stage timing collection (`--dump-timing`)
  * [ptx](src/ptx)/: PTX modeling infrastructure
    * [ptx.h](src/ptx/ptx.h)/[ptx.cpp](src/ptx/ptx.cpp): Concepts and data structures common across the PTX abstract machine
    * [inst.h](src/ptx/inst.h)/[inst.cpp](src/ptx/inst.cpp): Custom PTX parser and AST
    * [program.h](src/ptx/program.h)/[program.cpp](src/ptx/program.cpp): Structs representing a parsed PTX program
    * [parser.h](src/ptx/parser.h)/[parser.cpp](src/ptx/parser.cpp): PTX file → program parser
    * [from_cuda.h](src/ptx/from_cuda.h)/[from_cuda.cpp](src/ptx/from_cuda.cpp): CUDA → PTX via `nvcc`
    * [model.h](src/ptx/model.h)/[model.cpp](src/ptx/model.cpp): *PTX memory consistency model in axiomatic (relational) form*
    * [program_to_model.h](src/ptx/program_to_model.h)/[program_to_model.cpp](src/ptx/program_to_model.cpp): Executes a PTX program against a model
    * [instructions.cpp](src/ptx/instructions.cpp): *Parsing + semantics for known PTX instructions*
    * [debug.h](src/ptx/debug.h)/[debug.cpp](src/ptx/debug.cpp): Debug dumps of model/execution state and Graphviz/HTML output
  * [tests](src/tests)/: Regression tests
    * [command_line](src/tests/command_line)/: CLI-behaviour tests (the `.sptx`/`.cu` files linked from `doc/command_line.md`)
    * [simpleptx](src/tests/simpleptx)/: SimplePTX litmus tests
    * [ptx](src/tests/ptx)/: Raw PTX litmus tests
    * [cuda](src/tests/cuda)/: CUDA C++ litmus tests
    * [generated](src/tests/generated)/: Output of `scripts/generate.py` (cuda) and `scripts/template.py` (simpleptx)
  * [tools](src/tools)/: Top-level binaries
    * [nvlitmus/main.cpp](src/tools/nvlitmus/main.cpp): Entry point for the NVLitmus CLI

## Regression Tests

From the `build` directory, run:
```
make test
```
which runs tests in `src/tests`. If you want verbose output, you can run `make test ARGS="-V"`.
Without CUDA, `make test-no-cuda` runs every test that does not need `nvcc`.

If a test is failing, `cat` the generated log file show the test(s) and command(s) needed to reproduce it. Failed tests look like:
```
Running: "nvlitmus /<path-to>/rubigi/src/tests/cuda/basic/cp_async.cu -r --disable-race-check -q --experimental", Exit Code: -6, FAIL!
```
Copy the quoted command onto the command line to reproduce (Note make sure you add `nvlitmus` to your path, and set the `NVLITMUS_OUTPUT_PATH` as the `make` script does.

After a failed `make test` run, you can also re-run only the suite of failed tests using `make test ARGS="--rerun-failed --output-on-failure -V"`.

You can run each suite manually without Make as follows:
```
cd <rubigi>/scripts

./run_tests.py -t ../src/tests/cuda/basic
./run_tests.py -t ../src/tests/simpleptx/
./generate.py ../src/tests/generated/cuda  # to re-generate, if needed
./run_tests.py -t ../src/tests/generated/cuda/CoWR
./filecheck_runner.py ../src/tests/simpleptx -w `nproc` -t 360
```
and so on...

As a convention, if the file extension of a test contains `.fail`, then it is expected to return a non-zero exit code. If the exit code of a `fail` test is zero, then `make test` will fail. Dually, if a file does not contain `.fail` in its extension then it should pass with an exit code of zero, if such a test returns a non-zero exit code, then `make test` will fail. Tests marked `.dnf` do not finish in a reasonable time, and are thus skipped.

The `make test` command consists of `quick` and `slow` suites. You can expect `quick` suites to give you immediate regressions (5 mins) whereas `slow` testing is much more thorough. `make test` runs every suite: `quick` and `slow`. As a rule, all testing should pass before merging.

Most `retcode` suites check only nvlitmus's exit code and most `output` suites use FileCheck to ensure expected and actual output (stdout/stderr, outcomes) of the tool match; CTest labels split them into `quick` and `slow`. See [FileCheck Directives](doc/filecheck_directives.md) for the embedded test directive syntax. To run the quick suite type `make test-quick` and likewise `make test-slow`.

There is an experimental template generation mechanism for mass-producing tests from a "template" with embedded python code (example syntax [here](scripts/templates/MP.template.sptx)). The tests generated from these templates are checked in under [src/tests/generated/simpleptx](src/tests/generated/simpleptx) and run by the `test_gen_simpleptx_output_slow` suite, part of `make test-slow`; the `.template` files themselves are not run.

The template generator can be run via:

```
./scripts/template.py $TEMPLATE_PATH [-o $OUTPUT_DIRECTORY]
```
Where the latter argument is a new temporary directory if omitted.

The templates have access to a number of small helper utilities, both during python control code evaluation (in [scripts/template_control.py](scripts/template_control.py)), and during template rendering (in [scripts/template_render.py](scripts/template_render.py)).

# Frequently Asked Questions

<h2> Could not create tmpfile at: `<path-to>/rubigi/nvlitmus*.svg` </h2>

Specifically:
```
[FAIL]: Could not create tmpfile at: /<path-to>/rubigi/nvlitmus_XXXXXX.svg
Sys error: No such file or directory
```
nvlitmus creates `NVLITMUS_OUTPUT_PATH` (default `$TMPDIR/rubigi`, or `/tmp/rubigi`) if it is missing; this error means that path is not writable. Point `NVLITMUS_OUTPUT_PATH` at a writable directory:
```
export NVLITMUS_OUTPUT_PATH=/tmp/rubigi
```
<h2> Cannot initialise register at top-level (outside thread). </h2>

Consider `reg_directive.sptx.fail`, you may recieve an error when running it with `nvlitmus --simpleptx`:
```
[FAIL]: Parser Error! Expected 'thread:register' syntax, got 'r1'.

.reg .s32 r1;
            ^
```
Top-level register declarations must name their thread, e.g. `.reg .s32 d0_b0_t0:r1 = 1;` (see [`doc/sptx_syntax.md`](doc/sptx_syntax.md#initial-state--registers)). You can also declare and initialise registers inside threads:

Just declare:
```
d0_b0_t0() {
    .reg .s32 %r1; // don't forget the %
}
```
or declare and initialise:
```
d0_b0_t0() {
    .reg .s32 %r1; // don't forget the %
    mov.s32 %r1, 1;
}
```

Note that a name without `%` that is read but never declared or written will be interpreted as a global variable and treated as unconstrained by the solver (allowing it to assign it any value that satisfies an assert). Sanitise your inputs!

<h2> Testing failures with retcode tests </h2>

The `retcode` tests check the expected and actual return code of a file. To fix e.g.:

```
Running: "nvlitmus /<path-to>/src/tests/simpleptx/<...>/my_file.sptx -r --disable-race-check -q --experimental --simpleptx", Exit Code: 4, FAIL!
```

First find out why the exit code changed: rerun the command above and read NVLitmus's diagnostic. If NVLitmus now crashes or gives a wrong result, fix NVLitmus rather than the test. Add `.fail` to the file extension (e.g. `my_file.sptx.fail`) only when a non-zero exit code is the intended result of the test, such as a diagnosed race, a failed `assert` or a rejected instruction.

<h2> Filecheck errors when running output tests </h2>

The 'output' suites check the stdout of NVLitmus (ie compare outcomes and precisely see when the race errors change for each test). Suppose you see an error:
```
[FAIL] Command: "nvlitmus /<path-to>/Figure12a.sptx --all --succinct --sptx 2>&1 | filecheck /<path-to>/Figure12a.sptx"
/<path-to>/Figure12a.sptx:26:11: error: CHECK: expected string not found in input
// CHECK: Permitted: 1
          ^
<stdin>:1:1: note: scanning from here
[FAIL]: Sanity check 'Program has data races.'
^
<stdin>:3:1: note: possible intended match here
Permitted: 2
^
Input file: <stdin>
Check file: /<path-to>/Figure12a.sptx
-dump-input=help explains the following input dump.
Input was:
<<<<<<
            1: [FAIL]: Sanity check 'Program has data races.' 
check:26'0     X~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ error: no match found
            2: [FAIL]: thread d0_g0_c0_b2_t2:line 22 'assert.eq.u32 r3, 42;' 
check:26'0     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            3: Permitted: 2 
check:26'0     ~~~~~~~~~~~~~
check:26'1     ?             possible intended match
            4: 1: { line 12:r1 = 1, line 21:r2 = 1, line 22:r3 = 0 }  
check:26'0     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            5: 2: { line 12:r1 = 1, line 21:r2 = 1, line 22:r3 = 42 }  
check:26'0     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
>>>>>>
```
This means your version of NVLitmus produces a different output from the `CHECK` lines of the file.

To fix the sptx filecheck failures (by updating the `CHECK` lines in the files), run on the affected subdirectory:
```
cd scripts
python3 ./add_check.py ../src/tests/simpleptx/<subdir> -c "nvlitmus --all --succinct --experimental {filepath}" -p 12 -t 720
```
and likewise for CUDA tests:
```
cd scripts
python3 ./add_check.py ../src/tests/cuda/<subdir> -c "nvlitmus --all --succinct --experimental {filepath}" -p 12 -t 720
```

`add_check.py` rewrites the `RUN` and `CHECK` lines of every test in the directory with the given command, so tests whose `RUN` line uses other flags (e.g. `--layout`, `--ptx6`) must be re-annotated with their own command. Please check the changes match your expectation.

# History and Papers

<h2> Rubigi </h2>
<a name="rubigi"></a>

Rubigi is designed to be a lean, flexible modeling library replacing [Alloy](https://alloytools.org), the tool that NVIDIA previously used to analyze memory models.  Alloy is built on top of a solver called [Kodkod](https://emina.github.io/kodkod/) that translates the model into a SAT formula that a SAT solver can analyze.  The [kodkod](https://en.wikipedia.org/wiki/Kodkod) is the smallest species of cat native to the Americas.  The [rusty-spotted cat](https://en.wikipedia.org/wiki/Rusty-spotted_cat) (Prionailurus rubiginosus) is an even smaller species of cat (not native to the Americas).

<h2> Papers </h2>

* "_A formal analysis of the NVIDIA PTX memory consistency model_": Daniel Lustig, Sameer Sahasrabuddhe, Olivier Giroux. The Alloy formalism of the PTX memory model, paper [here](https://dl.acm.org/doi/pdf/10.1145/3297858.3304043).
* "_Mixed-proxy extensions for the NVIDIA PTX memory consistency model_": Daniel Lustig, Simon Cooksey, Olivier Giroux. Introduces _proxies_ into the PTX memory model, paper [here](https://dl.acm.org/doi/pdf/10.1145/3470496.3533045).
* "_Automated synthesis of comprehensive memory model litmus test suites_": Daniel Lustig, Andrew Wright, Alexandros Papakonstantinou, Olivier Giroux. Given a model, generate suites of litmus tests that check for violations of that model, paper [here](https://dl.acm.org/doi/pdf/10.1145/3093336.3037723).

# Security

To report a security vulnerability, see [SECURITY.md](SECURITY.md).

# License

Unless otherwise noted, the contents of this repository are licensed under the [Apache License 2.0](LICENSE). Third-party components and their licences are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# Notice and Disclaimer

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**

The build and container flows retrieve the following materials:

* [Z3](https://github.com/Z3Prover/z3) (MIT): downloaded by CMake when no system Z3 is found.
* [doctest](https://github.com/doctest/doctest) (MIT): downloaded by CMake when tests are built.
* [Compiler Explorer](https://github.com/compiler-explorer/compiler-explorer) (BSD-2-Clause) and its npm dependencies: cloned and installed by `scripts/docker ce-setup` / `ce-serve`.
* The NVIDIA CUDA container image `nvidia/cuda` (NVIDIA Deep Learning Container License), plus Ubuntu packages, CMake, GCC, LLVM, Node.js and Z3 release binaries: pulled by the container recipe `scripts/recipe.py`.
