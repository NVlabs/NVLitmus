// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include "ptx/inst.h"
#include "ptx/parser.h"
#include "test_helpers.h"

using rubigi::ptx::InstructionForm;
using rubigi::ptx::InstructionParser;
using rubigi::ptx::parsePTX;

DOCTEST_TEST_CASE("InstructionForm rejects empty modifier after dot") {
    rubigi::test::check_stdout_contains(
        [] { InstructionForm::parseInstructionForms(R"(ld d, [a].;)"); },
        "Empty modifier name after '.'");
}

DOCTEST_TEST_CASE("InstructionForm rejects unbalanced brackets") {
    const struct {
        const char* text;
        const char* message;
    } cases[] = {
        {"op [outer, [inner]];\n", "Nested '[' in instruction form"},
        {"op value];\n", "Unmatched ']' in instruction form"},
        {"op [address;\n", "Unclosed '[' in instruction form"},
    };

    for (const auto& test : cases) {
        rubigi::test::check_stdout_contains(
            [&] { InstructionForm::parseInstructionForms(test.text); },
            test.message);
    }
}

DOCTEST_TEST_CASE("InstructionForm rejects duplicate init") {
    rubigi::test::check_stdout_contains(
        [] {
            InstructionForm::forms_.clear();
            InstructionForm::init();
            InstructionForm::init();
        },
        "InstructionForm::init() is called twice");
}

DOCTEST_TEST_CASE("InstructionParser rejects unknown instruction") {
    InstructionParser parser;

    auto instruction =
        parser.parseInstruction("unknownop.u32 %rd1, [%rd2], %rd3;");

    DOCTEST_CHECK_FALSE(instruction);
}

DOCTEST_TEST_CASE("Parser records vector register widths") {
    auto program = parsePTX(R"(
d0_b0_t0 {
    .reg .u32 scalar;
    .reg .v2 .u32 pair;
    .reg .v4 .u32 quad;
}
)",
                            true);

    DOCTEST_REQUIRE(program);
    DOCTEST_REQUIRE_EQ(program->grids_.size(), 1U);
    const auto& regs = program->grids_.front().regs_;
    DOCTEST_REQUIRE_EQ(regs.size(), 3U);
    DOCTEST_CHECK_EQ(regs[0].vec_, 1);
    DOCTEST_CHECK_EQ(regs[1].vec_, 2);
    DOCTEST_CHECK_EQ(regs[2].vec_, 4);
}

DOCTEST_TEST_CASE(
    "parseDecl registers each name in a comma-separated `.global` with its "
    "own per-declarator size") {
    auto program = parsePTX(R"(.version 8.7
.target sm_90
.address_size 64

.visible .global .align 4 .u32 arr[2], scalar;

.visible .func _Z8d0_b0_t0v()
{
    ret;
}
)");
    DOCTEST_REQUIRE(program);
    auto arr = program->objects_.find("arr");
    auto scalar = program->objects_.find("scalar");
    DOCTEST_REQUIRE_NE(arr, program->objects_.end());
    DOCTEST_REQUIRE_NE(scalar, program->objects_.end());
    DOCTEST_CHECK_EQ(arr->second.length_, 2U);
    DOCTEST_CHECK_EQ(scalar->second.length_, 1U);
    DOCTEST_CHECK_EQ(arr->second.type_, "u32");
    DOCTEST_CHECK_EQ(scalar->second.type_, "u32");
    DOCTEST_CHECK_EQ(arr->second.space_, "global");
    DOCTEST_CHECK_EQ(scalar->second.space_, "global");
}
