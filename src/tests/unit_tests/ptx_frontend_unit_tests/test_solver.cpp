// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES

#include <doctest/doctest.h>

#include "solver.h"
#include "test_helpers.h"

DOCTEST_TEST_CASE("a check the solver cannot decide is unknown, not passed") {
    rubigi::test::check_stdout_contains(
        [] {
            rubigi::setup_out();
            rubigi::Solver solver;
            solver.solver_.set("rlimit", 1u);
            z3::expr x = solver.ctx_.bv_const("x", 32);
            z3::expr y = solver.ctx_.bv_const("y", 32);
            rubigi::Query q("factor",
                            x * y == 1000003 && z3::ugt(x, 1) && z3::ugt(y, 1),
                            false, false, true);
            int rc = solver.runQuery(q, true).return_code_;
            rubigi::out() << "return code " << rc << std::endl;
        },
        "return code 2");
}
