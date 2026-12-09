// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include <memory>
#include <regex>
#include <set>
#include <string>
#include <utility>

#include "ptx/parser.h"
#include "ptx/program_to_model.h"
#include "solver.h"

using rubigi::Solver;
using rubigi::ptx::parsePTX;
using rubigi::ptx::ProgramToAxiomaticModel;

namespace {

using LinePairs = std::set<std::pair<int, int>>;

// The line of source that contains text, which must be unique.
int lineOf(const std::string& source, const std::string& text) {
    const auto pos = source.find(text);
    DOCTEST_REQUIRE(pos != std::string::npos);
    DOCTEST_REQUIRE(source.find(text, pos + 1) == std::string::npos);
    return 1 + static_cast<int>(
                   std::count(source.begin(), source.begin() + pos, '\n'));
}

// The pairs of memory accesses, identified by their source lines, that the
// model relates through relation once the program has been analyzed. Pairs
// the model could not decide statically are related by a symbolic condition,
// so they are listed too.
LinePairs relatedLines(const std::string& source, const std::string& relation) {
    auto program = parsePTX(source, true);
    program->calculate();
    auto solver = std::make_shared<Solver>();
    ProgramToAxiomaticModel ptm(solver, program.get());
    ptm.init();
    ptm.execute(true);
    ptm.axiomatic_model_->analyze();

    auto line = [&ptm](const std::string& node) {
        std::smatch m;
        const std::string position =
            ptm.positions_.at(node.substr(0, node.find('_')));
        DOCTEST_REQUIRE(
            std::regex_search(position, m, std::regex(":line (\\d+)")));
        return std::stoi(m[1]);
    };
    LinePairs pairs;
    for (auto s : ptm.axiomatic_model_->r(relation)) {
        pairs.insert({line(s.keys()[0]), line(s.keys()[1])});
    }
    return pairs;
}

// All ordered pairs over the accesses of one location.
LinePairs allPairs(std::initializer_list<int> lines) {
    LinePairs pairs;
    for (int a : lines) {
        for (int b : lines) pairs.insert({a, b});
    }
    return pairs;
}

LinePairs unite(LinePairs a, const LinePairs& b) {
    a.insert(b.begin(), b.end());
    return a;
}

const std::string kDistinctObjects = R"(
.global .u32 x = 0;
.global .u32 y = 0;
.global .u32 a[2] = {0, 0};

d0_b0_t0 {
    st.weak.u32 [x], 1;
    st.weak.u32 [y], 1;
    ld.weak.u32 r0, [x];
    ld.weak.u32 r1, [a];
    ld.weak.u32 r2, [a+4];
}
)";

}  // namespace

DOCTEST_TEST_CASE("only accesses to the same location have the same address") {
    const auto& src = kDistinctObjects;
    const int st_x = lineOf(src, "st.weak.u32 [x]");
    const int st_y = lineOf(src, "st.weak.u32 [y]");
    const int ld_x = lineOf(src, "ld.weak.u32 r0, [x]");
    const int ld_a0 = lineOf(src, "[a];");
    const int ld_a1 = lineOf(src, "[a+4]");

    // Different objects, and different offsets of one object, are known to
    // differ, so they are not even candidates for being the same address.
    const LinePairs expected =
        unite(unite(allPairs({st_x, ld_x}), allPairs({st_y})),
              unite(allPairs({ld_a0}), allPairs({ld_a1})));

    DOCTEST_CHECK(relatedLines(src, "same_va") == expected);
}

DOCTEST_TEST_CASE("out-of-bounds accesses are left to the solver") {
    const std::string src = R"(
.global .u32 x = 0;
.global .u32 y = 0;

d0_b0_t0 {
    st.weak.u32 [x], 1;
    ld.weak.u32 r0, [y];
    ld.weak.u32 r1, [x+4];
}
)";
    const int st_x = lineOf(src, "st.weak.u32 [x]");
    const int ld_y = lineOf(src, "ld.weak.u32 r0, [y]");
    const int ld_past_x = lineOf(src, "[x+4]");

    // x+4 is past the end of x, so it may be the first byte of y. It is not a
    // location in any object, and must stay related to the access to y.
    const auto pairs = relatedLines(src, "same_va");
    DOCTEST_CHECK(pairs.count({ld_past_x, ld_y}) == 1);
    DOCTEST_CHECK(pairs.count({ld_y, ld_past_x}) == 1);
    // In bounds, the accesses to x and y are still told apart.
    DOCTEST_CHECK(pairs.count({st_x, ld_y}) == 0);
}
