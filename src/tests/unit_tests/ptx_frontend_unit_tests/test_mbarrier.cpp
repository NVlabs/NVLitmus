// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include "ptx/ptx.h"

using rubigi::ptx::TransactionBarrier;

namespace {

using Update = void (TransactionBarrier::*)(z3::expr);

// Whether applying `update` with `count` to a barrier just initialised with
// a count of 2 (two pending arrivals, tx-count 0) is undefined behaviour.
bool isUndefined(Update update, unsigned count) {
    z3::context c;
    TransactionBarrier bar = TransactionBarrier::init(c.bv_val(2, 32));
    (bar.*update)(c.bv_val(count, 32));
    // All inputs are constants, so this reduces to true or false.
    z3::expr undefined = bar.undefined_.simplify();
    DOCTEST_REQUIRE((undefined.is_true() || undefined.is_false()));
    return undefined.is_true();
}

}  // namespace

// PTX leaves arrive-on, expect-tx and complete-tx undefined for a count of 0.
DOCTEST_TEST_CASE("mbarrier: a count of 0 is undefined") {
    DOCTEST_CHECK(isUndefined(&TransactionBarrier::arrive, 0));
    DOCTEST_CHECK(isUndefined(&TransactionBarrier::expect_tx, 0));
    DOCTEST_CHECK(isUndefined(&TransactionBarrier::complete_tx, 0));
}

DOCTEST_TEST_CASE("mbarrier: a count of 1 is defined") {
    DOCTEST_CHECK_FALSE(isUndefined(&TransactionBarrier::arrive, 1));
    DOCTEST_CHECK_FALSE(isUndefined(&TransactionBarrier::expect_tx, 1));
    // From a tx-count of 0, complete-tx by 1 leaves it at -1, still in range.
    DOCTEST_CHECK_FALSE(isUndefined(&TransactionBarrier::complete_tx, 1));
}

// arrive.expect_tx with a tx count of 0 is a plain arrive, so it is defined.
DOCTEST_TEST_CASE(
    "mbarrier: arrive.expect_tx with a tx count of 0 is defined") {
    DOCTEST_CHECK_FALSE(isUndefined(&TransactionBarrier::arrive_expect_tx, 0));
}
