// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// RUN: nvlitmus --this-is-not-a-valid-flag ../src/tests/command_line/bad_cmd.cu
// CHECK: {{.*}}: unrecognized option '--this-is-not-a-valid-flag'
// CHECK: Input Argument(s):
