#!/usr/bin/env sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ] || { [ "$#" -eq 3 ] && [ "$3" != --fix ]; }; then
    echo "usage: $0 <build-directory> <source-directory> [--fix]" >&2
    exit 2
fi

build_directory=$1
source_directory=$2

if [ "${3:-}" = --fix ]; then
    # Apply serially because several translation units may propose the same
    # edit to a shared project header.
    jobs=1
    mode=--fix
else
    jobs=${CTEST_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN)}
    mode=--warnings-as-errors=misc-include-cleaner
fi

find "$source_directory/src" -type f -name '*.cpp' -print0 | \
    xargs -0 -n 1 -P "$jobs" clang-tidy \
        -p "$build_directory" \
        --checks=-*,misc-include-cleaner \
        --header-filter="^$source_directory/(src|include)/" \
        '--config={CheckOptions: {misc-include-cleaner.MissingIncludes: false}}' \
        "$mode" \
        --extra-arg=-Wno-deprecated-literal-operator
