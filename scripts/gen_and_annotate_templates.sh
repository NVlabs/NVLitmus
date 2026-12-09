#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cd "$(dirname "$0")"
families="MP LB SB ISA2 CoWW WRC WWC RWC S CoRR1 CoRW1 CoRW CoWR R 2plus2W IRIW"

echo "Generating template tests"
for family in $families; do
    echo "$family"
    python3 template.py -o ../src/tests/generated/simpleptx/$family templates/$family.template.sptx
done

echo "Adding filecheck annotations"
for family in $families; do
    echo "$family"
    python3 ./add_check.py ../src/tests/generated/simpleptx/$family -c "nvlitmus --all --succinct {filepath}" -p 12 -t 720
done
