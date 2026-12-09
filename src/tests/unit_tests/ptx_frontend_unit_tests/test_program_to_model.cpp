// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include <memory>
#include <string>

#include "ptx/parser.h"
#include "ptx/program_to_model.h"
#include "test_helpers.h"

using rubigi::Solver;
using rubigi::ptx::parsePTX;
using rubigi::ptx::ProgramToAxiomaticModel;
using rubigi::test::check_stdout_contains;

// The unknown-operator branch in allow/forbid lowering is unreachable from
// a litmus test: the parser only emits the six operators it knows and rejects
// anything else first. The branch can only be exercised by corrupting the
// parsed statement before building the model.
DOCTEST_TEST_CASE("allow/forbid lowering aborts on an unknown operator") {
    check_stdout_contains(
        [] {
            auto program = parsePTX(R"(
.global .u32 x = 0;

d0_b0_t0 {
    st.weak.u32 [x], 1;
}

allow(x == 1)
)",
                                    true);
            program->compound_asserts_.at(0).clauses.at(0).at(0).op = "xx";
            program->calculate();
            auto solver = std::make_shared<Solver>();
            ProgramToAxiomaticModel ptm(solver, program.get());
            ptm.init();
            ptm.execute(true);
        },
        "Unknown comparison operator 'xx' in 'allow(x == 1)'");
}

namespace {

// The parser only accepts nonnegative integer literals that fit in an unsigned,
// so other counts cannot be written in a litmus test.
void buildModelWithWaitGroupCount(const std::string& count) {
    auto program = parsePTX(R"(
.shared::cta .u8 sdata = 1;
.global .u8 dst = 0;
.global .tma.b1024 tma_desc = ( global_address = dst, rank = 0, elemtype = u8, global_dim = 1, box_dim = 1, element_stride = 1 );

d0_b0_t0() {
    cp.async.bulk.tensor.1d.global.shared::cta.bulk_group [tma_desc, {0}], [sdata];
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;
}
)",
                            true);
    bool replaced = false;
    for (auto& grid : program->grids_) {
        for (auto& inst : grid.insts_) {
            if (inst->modifiers_.count("wait_group") != 0 &&
                inst->operands_.count("N") != 0) {
                inst->operands_.at("N").name_ = count;
                replaced = true;
            }
        }
    }
    DOCTEST_REQUIRE(replaced);
    program->calculate();
    auto solver = std::make_shared<Solver>();
    ProgramToAxiomaticModel ptm(solver, program.get());
    ptm.init();
    ptm.execute(true);
}

}  // namespace

DOCTEST_TEST_CASE("wait_group rejects a non-literal pending-group count") {
    check_stdout_contains([] { buildModelWithWaitGroupCount("%r1"); },
                          "Pending-group count is not an integer literal");
}

DOCTEST_TEST_CASE("wait_group rejects a negative pending-group count") {
    check_stdout_contains([] { buildModelWithWaitGroupCount("-1"); },
                          "Negative pending-group count");
}

DOCTEST_TEST_CASE("wait_group rejects a pending-group count above unsigned") {
    check_stdout_contains([] { buildModelWithWaitGroupCount("4294967296"); },
                          "Pending-group count exceeds unsigned range");
}

DOCTEST_TEST_CASE("wait_group rejects a pending-group count above long long") {
    check_stdout_contains(
        [] { buildModelWithWaitGroupCount("99999999999999999999"); },
        "Pending-group count exceeds unsigned range");
}
