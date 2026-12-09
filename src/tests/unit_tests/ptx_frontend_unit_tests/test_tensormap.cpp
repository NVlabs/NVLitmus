// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include <string>
#include <utility>
#include <vector>

#include "ptx/ptx.h"

using rubigi::ptx::Tensormap;
using Field = Tensormap::Field;

namespace {

const Field ALL_FIELDS[] = {Field::GlobalAddress, Field::Rank,
                            Field::Elemtype,      Field::GlobalDim,
                            Field::BoxDim,        Field::ElementStride};

// The value of a constant expression.
uint64_t value(const z3::expr& e) {
    z3::expr s = e.simplify();
    DOCTEST_REQUIRE(s.is_numeral());
    return s.get_numeral_uint64();
}

// A tensor-map with every field 0.
Tensormap zero(z3::context& c) {
    return Tensormap(c.bv_val(0, Tensormap::SIZE_BITS));
}

// The largest value `field` holds.
uint64_t maxValue(Field field) {
    unsigned bits = Tensormap::fieldBits(field);
    return bits == 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
}

}  // namespace

// Each field is as wide as tensormap.replace's new_val operand for it.
DOCTEST_TEST_CASE("tensormap: field widths follow tensormap.replace") {
    DOCTEST_CHECK(Tensormap::fieldBits(Field::GlobalAddress) == 64);
    for (Field f : ALL_FIELDS) {
        if (f != Field::GlobalAddress) {
            DOCTEST_CHECK(Tensormap::fieldBits(f) == 32);
        }
    }
}

DOCTEST_TEST_CASE("tensormap: field names") {
    for (Field f : ALL_FIELDS) {
        DOCTEST_CHECK(Tensormap::fieldByName(Tensormap::fieldName(f)) == f);
    }
    DOCTEST_CHECK(Tensormap::fieldName(Field::BoxDim) == "box_dim");
    DOCTEST_CHECK_FALSE(Tensormap::fieldByName("global_stride").has_value());
}

// Fields are stored independently: setting one to its largest value reads
// back and leaves every other field 0.
DOCTEST_TEST_CASE("tensormap: each field reads back what was set") {
    z3::context c;
    for (Field set : ALL_FIELDS) {
        Tensormap d = zero(c);
        d.set(set, c.bv_val(maxValue(set), 64));
        for (Field get : ALL_FIELDS) {
            uint64_t expected = get == set ? maxValue(set) : 0;
            DOCTEST_CHECK(value(d.get(get)) == expected);
        }
    }
}

// A declared tensor-map is the one tensormap.replace builds from all-zero
// memory.
DOCTEST_TEST_CASE("tensormap: a declared value matches set()") {
    z3::context c;
    const std::vector<std::pair<Field, uint64_t>> values = {
        {Field::Rank, 0},   {Field::Elemtype, 5},      {Field::GlobalDim, 4},
        {Field::BoxDim, 7}, {Field::ElementStride, 1},
    };
    z3::expr declared = c.bv_val(Tensormap::declaredValue(values).c_str(),
                                 Tensormap::SIZE_BITS);

    Tensormap built = zero(c);
    for (const auto& [f, v] : values) {
        built.set(f, c.bv_val(v, 32));
    }
    DOCTEST_CHECK((declared == built.contents_).simplify().is_true());
}

DOCTEST_TEST_CASE("tensormap: elemtype names and codes") {
    DOCTEST_CHECK(Tensormap::elemtypeCode("u8") == 0u);
    DOCTEST_CHECK(Tensormap::elemtypeCode("s64") == 5u);
    DOCTEST_CHECK(Tensormap::elemtypeCode(".s64") == 5u);
    // PTX numbering, not CUtensorMapDataType: f32.ftz is 8, bf16 is 10.
    DOCTEST_CHECK(Tensormap::elemtypeCode("f32.ftz") == 8u);
    DOCTEST_CHECK(Tensormap::elemtypeCode("bf16") == 10u);
    DOCTEST_CHECK(Tensormap::elemtypeCode("b6x16_p32") == 15u);
    DOCTEST_CHECK(Tensormap::elemtypeCode("b6p2x16") == 15u);
    DOCTEST_CHECK_FALSE(Tensormap::elemtypeCode("f128").has_value());
    DOCTEST_CHECK(Tensormap::elemtypeName(5) == "s64");
    DOCTEST_CHECK(Tensormap::elemtypeName(12) == "tf32.ftz");
}

// Printing accepts any field value, including ones the PTX ISA gives no
// meaning (e.g. written by an ordinary store).
DOCTEST_TEST_CASE("tensormap: printing accepts any value") {
    z3::context c;
    for (unsigned code = 0; code < Tensormap::NUM_ELEMTYPES; ++code) {
        Tensormap d = zero(c);
        d.set(Field::Elemtype, c.bv_val(code, 32));
        DOCTEST_CHECK(
            d.toString().find("etype:" + Tensormap::elemtypeName(code)) !=
            std::string::npos);
    }
    Tensormap d = zero(c);
    d.set(Field::Elemtype, c.bv_val(99, 32));
    d.set(Field::Rank, c.bv_val(7, 32));
    std::string s = d.toString();
    DOCTEST_CHECK(s.find("etype:99") != std::string::npos);
    DOCTEST_CHECK(s.find("rank:7") != std::string::npos);
}
