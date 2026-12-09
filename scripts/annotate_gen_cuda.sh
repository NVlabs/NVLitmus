#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -e
cd "$(dirname "$0")"
export NVLITMUS_PREFIX="$(cd .. && pwd)"
echo "Adding filecheck annotations to generated CUDA tests"
for family in CoWR MP LB SB; do
    echo "$family"
    python3 ./add_check.py ../src/tests/generated/cuda/$family \
        -c "nvlitmus --all --succinct --experimental {filepath}" -p 12 -t 720
done
