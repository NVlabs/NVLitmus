// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>
#include <z3++.h>

#include "ptx/program.h"
#include "ptx/ptx.h"

using rubigi::ptx::Reg;
using rubigi::ptx::typeIsUnsigned;
using rubigi::ptx::typeSizeBits;

// .pred registers are stored in the final state as 1-bit values,
// which must print as 0/1.
DOCTEST_TEST_CASE("pred is a 1-bit unsigned type") {
    DOCTEST_CHECK_EQ(typeSizeBits("pred"), 1u);
    DOCTEST_CHECK(typeIsUnsigned("pred"));
}

DOCTEST_TEST_CASE("a pred register is printed as 0 or 1, never -1") {
    z3::context ctx;
    Reg p("pred", "p", "metadata", 1, -1, false);

    DOCTEST_CHECK_EQ(p.prettyPrintRegisterState(ctx.bv_val(1, 1)), "p = 1");
    DOCTEST_CHECK_EQ(p.prettyPrintRegisterState(ctx.bv_val(0, 1)), "p = 0");
    // Bool values print correctly
    DOCTEST_CHECK_EQ(p.prettyPrintRegisterState(ctx.bool_val(true)), "p = 1");
    DOCTEST_CHECK_EQ(p.prettyPrintRegisterState(ctx.bool_val(false)), "p = 0");
}
