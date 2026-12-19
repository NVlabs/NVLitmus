// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// RUN: nvlitmus --help ../src/tests/command_line/help.cu
// CHECK: {{^Usage: nvlitmus \[options\] <input filename>$}}
// CHECK-EMPTY:
// CHECK-NEXT: Options:
// CHECK-NEXT:  -h, --help                    : Display this message and exit (default: no display, run checks)
// CHECK-NEXT:  --version                     : Display the NVLitmus version and exit
// CHECK-NEXT:  -v                            : Increase verbosity level (default: 0, max: 4, e.g. -v -v == is level 2)
// CHECK-NEXT:  -r                            : Use return code when exiting (default: return code 0, failures only printed on stdout)
// CHECK-NEXT:  -o <filename>                 : Write output to the file instead of stdout; warnings stay on stderr (default: stdout)
// CHECK-NEXT:  -G                            : Disable nvcc optimizations when compiling cu files (default: enabled)
// CHECK-NEXT:  --quiet, -q                   : Do not print to stdout, files, or generate graphs/models. implies -r (default: disabled)
// CHECK-NEXT:  --succinct                     : Print only the essential check PASS/FAIL and --all outcomes
// CHECK-NEXT:  --json                        : Write an execution-graph JSON file per witnessed execution (even under --succinct/--quiet)
// CHECK-NEXT:  --simpleptx, --sptx           : Take an sptx file as input (default: cu)
// CHECK-NEXT:  --ptx                         : Take a raw ptx file as input (default: cu)
// CHECK-NEXT:  --layout <N>blocks_<M>threads : Replicate each thread body over N blocks x M threads, e.g. 2blocks_2threads (default: as named)
// CHECK-NEXT:  --exhaustive, --all           : Print all outcomes (default: disabled)
// CHECK-NEXT:  --experimental, -e            : Enable features that are not PTX (default: disabled)
// CHECK-NEXT:  --dump-init                   : Dump initial state of program (default: disabled)
// CHECK-NEXT:  --dump-parser                 : Dump parser debug info (default: disabled)
// CHECK-NEXT:  --dump-analysis               : Dump debug info on semantics build and analysis stage (default: disabled)
// CHECK-NEXT:  --dump-checks                 : Dump debug info on sanity and user checks (default: disabled)
// CHECK-NEXT:  --dump-ptx                    : Dump the PTX produced by NVCC on input cu file (default: disabled)
// CHECK-NEXT:  --dump-timing                 : Dump timing info for each stage (default: disabled)
// CHECK-NEXT:  --dump-smtlib                 : Dump each query as an SMTLIB file, requires DEBUG BUILD (default: disabled)
// CHECK-NEXT:  --no-color-diagnostics        : Do not print ANSI colors out (default: print)
// CHECK-NEXT:  --disable-race-check, --drc   : Disable data race detection (default: enabled)
// CHECK-NEXT:  --disable-sanity-check, --dsc : Disable all sanity checks, just check asserts/permits (default: enabled)
// CHECK-NEXT:  --disable-user-check, --duc   : Disable user asserts/permit checks, just run sanity checks (default: enabled)
// CHECK-NEXT:  --hex                         : Outcomes and graph data are displayed in hex (default: decimal)
// CHECK-NEXT:  --ptx6                        : Use the old ptx6 model (default: uses current PTX model)
// CHECK-EMPTY:
// CHECK-NEXT: Contact NVLitmus Developers (nvlitmus_devs@nvidia.com) with questions, comments, or bug reports.
