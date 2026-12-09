// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include <string>

#include "ptx/ptx.h"
#include "test_helpers.h"

using rubigi::ptx::convertFpInitializer;
using rubigi::ptx::isFloatType;
using rubigi::ptx::looksLikeFpLiteral;
using rubigi::ptx::typeIsUnsigned;
using rubigi::ptx::typeSizeBits;
using rubigi::test::check_stdout_contains;

// The "unknown type" assert is unreachable from a litmus test. The assert can
// only be exercised directly.
DOCTEST_TEST_CASE("typeIsUnsigned aborts on an unknown type") {
    check_stdout_contains([] { typeIsUnsigned("e4m3x2"); },
                          "Unknown or unsupported type");
}

DOCTEST_TEST_CASE("typeSizeBits aborts on an unknown type") {
    check_stdout_contains([] { typeSizeBits("e4m3x2"); },
                          "Unknown or unsupported type");
}

DOCTEST_TEST_CASE("typeSizeBits: float type widths") {
    DOCTEST_CHECK_EQ(typeSizeBits("f16"), 16u);
    DOCTEST_CHECK_EQ(typeSizeBits("bf16"), 16u);
    DOCTEST_CHECK_EQ(typeSizeBits("f32"), 32u);
    DOCTEST_CHECK_EQ(typeSizeBits("f64"), 64u);
    DOCTEST_CHECK_EQ(typeSizeBits("e4m3"), 8u);
    DOCTEST_CHECK_EQ(typeSizeBits("e5m2"), 8u);
    DOCTEST_CHECK_EQ(typeSizeBits("f16x2"), 32u);
    DOCTEST_CHECK_EQ(typeSizeBits("bf16x2"), 32u);
}

DOCTEST_TEST_CASE("typeIsUnsigned: float types are opaque bit-vectors") {
    for (const char* t :
         {"f16", "bf16", "f32", "f64", "e4m3", "e5m2", "f16x2", "bf16x2"}) {
        DOCTEST_CHECK(typeIsUnsigned(t));
    }
}

DOCTEST_TEST_CASE("isFloatType membership") {
    for (const char* t :
         {"f16", "bf16", "f32", "f64", "e4m3", "e5m2", "f16x2", "bf16x2"}) {
        DOCTEST_CHECK(isFloatType(t));
    }
    // scalar ints, packed/exotic types we don't model, and registers are not.
    for (const char* t :
         {"u32", "s32", "b32", "b16", "pred", "tf32", "e4m3x2"}) {
        DOCTEST_CHECK_FALSE(isFloatType(t));
    }
}

DOCTEST_TEST_CASE("looksLikeFpLiteral classification") {
    for (const char* v : {"1.0", "-2.5", "+1.5", "1e3", "1e-3", "-4.25e+2",
                          "0f3F800000", "0d3ff0000000000000", "0F40490FDB"}) {
        DOCTEST_CHECK(looksLikeFpLiteral(v));
    }
    // plain integers and 0x.. hex (even with an 'e' digit) are not FP literals.
    for (const char* v : {"5", "-7", "42", "0x1F", "0xABCD", "0x1e", "r0"}) {
        DOCTEST_CHECK_FALSE(looksLikeFpLiteral(v));
    }
}

DOCTEST_TEST_CASE("convertFpInitializer: literal -> bit pattern") {
    auto conv = [](std::string v, const std::string& t) {
        convertFpInitializer(v, t);
        return v;
    };
    DOCTEST_CHECK_EQ(conv("1.0", "f32"), "1065353216");   // 0x3F800000
    DOCTEST_CHECK_EQ(conv("-2.5", "f32"), "3223322624");  // 0xC0200000
    DOCTEST_CHECK_EQ(conv("0f3F800000", "f32"), "1065353216");
    DOCTEST_CHECK_EQ(conv("1.0", "f64"), "4607182418800017408");
    // non-float types and non-FP literals are left untouched.
    DOCTEST_CHECK_EQ(conv("5", "u32"), "5");
    DOCTEST_CHECK_EQ(conv("0x1F", "b32"), "0x1F");
}

DOCTEST_TEST_CASE("convertFpInitializer: invalid literals abort") {
    check_stdout_contains(
        [] {
            std::string v = "-0f3F800000";
            convertFpInitializer(v, "f32");
        },
        "sign prefix");
    check_stdout_contains(
        [] {
            std::string v = "1.5";
            convertFpInitializer(v, "f16x2");
        },
        "no scalar decimal literal");
    check_stdout_contains(
        [] {
            std::string v = "0f3F80";
            convertFpInitializer(v, "f32");
        },
        "malformed raw FP-bit literal");
    check_stdout_contains(
        [] {
            std::string v = "1.5abc";
            convertFpInitializer(v, "f32");
        },
        "malformed or out-of-range");
}
