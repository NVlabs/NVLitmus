// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES

#include <doctest/doctest.h>

#include "ptx/inst.h"

DOCTEST_TEST_CASE("assertion opcodes share one classification list") {
    DOCTEST_CHECK(rubigi::ptx::isAssertionOpcode("assert"));
    DOCTEST_CHECK(rubigi::ptx::isAssertionOpcode("permit"));
    DOCTEST_CHECK(rubigi::ptx::isAssertionOpcode("assume"));
    DOCTEST_CHECK_FALSE(rubigi::ptx::isAssertionOpcode("while"));
}
