// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES

#include <doctest/doctest.h>

#include "ptx/model.h"
#include "ptx/ptx.h"
#include "test_helpers.h"

using rubigi::Solver;
using rubigi::ptx::Address;
using rubigi::ptx::AddressSemantics;
using rubigi::ptx::AxiomaticModel;
using rubigi::ptx::decodeTmemAddress;
using rubigi::ptx::GenericAddressMap;
using rubigi::test::check_stdout_contains;

DOCTEST_TEST_CASE("TMEM addresses preserve row, column, and CTA identity") {
    auto solver = std::make_shared<Solver>();
    auto& ctx = solver->ctx_;
    auto map = std::make_shared<GenericAddressMap>(solver.get());
    AddressSemantics semantics(map);

    Address base = decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 32));
    Address same = decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 32));
    Address next_column =
        decodeTmemAddress(ctx.bv_val(1, 32), ctx.bv_val(0, 32));
    Address next_row =
        decodeTmemAddress(ctx.bv_val(1 << 16, 32), ctx.bv_val(0, 32));
    Address next_cta = decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(1, 32));

    DOCTEST_CHECK(base.isTmem());
    DOCTEST_CHECK(semantics.sameVirtualAddress(base, same).is_true());
    DOCTEST_CHECK(semantics.sameVirtualAddress(base, next_column).is_false());
    DOCTEST_CHECK(semantics.sameVirtualAddress(base, next_row).is_false());
    DOCTEST_CHECK(semantics.sameVirtualAddress(base, next_cta).is_false());

    const Address::TMEM& decoded = next_row.tmemAddress();
    DOCTEST_CHECK((decoded.cta == ctx.bv_val(0, 32)).simplify().is_true());
    DOCTEST_CHECK((decoded.row == ctx.bv_val(1, 16)).simplify().is_true());
    DOCTEST_CHECK((decoded.col == ctx.bv_val(0, 16)).simplify().is_true());
}

DOCTEST_TEST_CASE("Axiomatic memory events retain one typed address") {
    auto solver = std::make_shared<Solver>();
    auto map = std::make_shared<GenericAddressMap>(solver.get());
    AxiomaticModel model(solver, map);
    auto& ctx = solver->ctx_;

    model.setMemoryAddress("tmem_op", Address::generic(ctx.bv_val(99, 64)));
    model.setMemoryAddress(
        "tmem_op", decodeTmemAddress(ctx.bv_val(5, 32), ctx.bv_val(1, 32)));
    model.setMemoryAddress("generic_op", Address::generic(ctx.bv_val(5, 64)));

    const Address* tmem = model.getMemoryAddress("tmem_op");
    const Address* generic = model.getMemoryAddress("generic_op");
    DOCTEST_REQUIRE(tmem);
    DOCTEST_REQUIRE(generic);
    DOCTEST_CHECK(tmem->isTmem());
    DOCTEST_CHECK(generic->isGeneric());
    DOCTEST_CHECK(model.address_semantics_.sameVirtualAddress(*tmem, *generic)
                      .is_false());
}

DOCTEST_TEST_CASE("Solved models evaluate typed address components") {
    auto solver = std::make_shared<Solver>();
    auto map = std::make_shared<GenericAddressMap>(solver.get());
    AxiomaticModel model(solver, map);
    auto& ctx = solver->ctx_;

    z3::expr generic_value = ctx.bv_const("generic_value", 64);
    z3::expr owner = ctx.bv_const("tmem_owner", 32);
    z3::expr taddr = ctx.bv_const("tmem_address", 32);
    model.setMemoryAddress("generic_op", Address::generic(generic_value));
    model.setMemoryAddress("tmem_op", decodeTmemAddress(taddr, owner));

    solver->solver_.add(generic_value == ctx.bv_val(7, 64));
    solver->solver_.add(owner == ctx.bv_val(2, 32));
    solver->solver_.add(taddr == ctx.bv_val((3 << 16) | 4, 32));
    DOCTEST_REQUIRE(solver->solver_.check() == z3::sat);
    z3::model solution = solver->solver_.get_model();

    std::shared_ptr<AxiomaticModel> solved = model.solvedCopy(solution);
    const Address* original_generic = model.getMemoryAddress("generic_op");
    const Address* original_tmem = model.getMemoryAddress("tmem_op");
    const Address* solved_generic = solved->getMemoryAddress("generic_op");
    const Address* solved_tmem = solved->getMemoryAddress("tmem_op");
    DOCTEST_REQUIRE(original_generic);
    DOCTEST_REQUIRE(original_tmem);
    DOCTEST_REQUIRE(solved_generic);
    DOCTEST_REQUIRE(solved_tmem);
    DOCTEST_CHECK(z3::eq(original_generic->genericAddress(), generic_value));
    DOCTEST_CHECK(z3::eq(original_tmem->tmemAddress().cta, owner));
    DOCTEST_CHECK(
        z3::eq(original_tmem->tmemAddress().row, taddr.extract(31, 16)));
    DOCTEST_CHECK(
        z3::eq(original_tmem->tmemAddress().col, taddr.extract(15, 0)));
    DOCTEST_CHECK((solved_generic->genericAddress() == ctx.bv_val(7, 64))
                      .simplify()
                      .is_true());
    DOCTEST_CHECK((solved_tmem->tmemAddress().cta == ctx.bv_val(2, 32))
                      .simplify()
                      .is_true());
    DOCTEST_CHECK((solved_tmem->tmemAddress().row == ctx.bv_val(3, 16))
                      .simplify()
                      .is_true());
    DOCTEST_CHECK((solved_tmem->tmemAddress().col == ctx.bv_val(4, 16))
                      .simplify()
                      .is_true());
}

DOCTEST_TEST_CASE("Address semantics dispatch by address kind") {
    auto solver = std::make_shared<Solver>();
    auto& ctx = solver->ctx_;
    auto map = std::make_shared<GenericAddressMap>(solver.get());
    AddressSemantics semantics(map);

    Address tmem = decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 32));
    Address generic_aligned = Address::generic(ctx.bv_val(0, 64));
    Address generic_unaligned = Address::generic(ctx.bv_val(4, 64));
    z3::expr bytes8 = ctx.bv_val(8, 64);
    z3::expr bytes4 = ctx.bv_val(4, 64);

    DOCTEST_CHECK(semantics.properlyAligned(generic_aligned, bytes8)
                      .simplify()
                      .is_true());
    DOCTEST_CHECK(semantics.properlyAligned(generic_unaligned, bytes8)
                      .simplify()
                      .is_false());
    DOCTEST_CHECK(semantics.properlyAligned(tmem, bytes4).is_true());
    DOCTEST_CHECK(semantics.accessWidthMatchesData(tmem, bytes4, 32)
                      .simplify()
                      .is_true());
    DOCTEST_CHECK_FALSE(semantics.hasDeclaredObjects(tmem));
    DOCTEST_CHECK(semantics.hasDeclaredObjects(generic_aligned));
}

DOCTEST_TEST_CASE("Address construction reports invalid component widths") {
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            Address::generic(solver->ctx_.bv_val(0, 32));
        },
        "Generic addresses must be 64-bit values.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto& ctx = solver->ctx_;
            Address::tmem(ctx.bv_val(0, 16), ctx.bv_val(0, 16),
                          ctx.bv_val(0, 16));
        },
        "TMEM owner CTA must be a 32-bit value.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto& ctx = solver->ctx_;
            Address::tmem(ctx.bv_val(0, 32), ctx.bv_val(0, 8),
                          ctx.bv_val(0, 16));
        },
        "TMEM row must be a 16-bit value.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto& ctx = solver->ctx_;
            Address::tmem(ctx.bv_val(0, 32), ctx.bv_val(0, 16),
                          ctx.bv_val(0, 8));
        },
        "TMEM column must be a 16-bit value.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto& ctx = solver->ctx_;
            decodeTmemAddress(ctx.bv_val(0, 64), ctx.bv_val(0, 32));
        },
        "TMEM addresses must be 32-bit values.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto& ctx = solver->ctx_;
            decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 16));
        },
        "TMEM owner CTA must be a 32-bit value.");
}

DOCTEST_TEST_CASE("Address accessors and semantics report kind violations") {
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto& ctx = solver->ctx_;
            decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 32))
                .genericAddress();
        },
        "Address is not a generic address.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            Address::generic(solver->ctx_.bv_val(0, 64)).tmemAddress();
        },
        "Address is not a TMEM address.");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto map = std::make_shared<GenericAddressMap>(solver.get());
            AddressSemantics semantics(map);
            auto& ctx = solver->ctx_;
            Address tmem =
                decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 32));
            semantics.accessWidthMatchesData(tmem, ctx.bv_val(4, 64), 64);
        },
        "TMEM events must contain one 32-bit cell");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto map = std::make_shared<GenericAddressMap>(solver.get());
            AddressSemantics semantics(map);
            semantics.properlyAligned(
                Address::generic(solver->ctx_.bv_val(0, 64)),
                solver->ctx_.bv_val(2, 65));
        },
        "Access width must be as wide as the address.");
}

DOCTEST_TEST_CASE("Axiomatic analysis reports incomplete memory events") {
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto map = std::make_shared<GenericAddressMap>(solver.get());
            AxiomaticModel model(solver, map);
            model.r("Read").add("missing_address");
            model.analyze();
        },
        "No memory address for node missing_address");
    check_stdout_contains(
        [] {
            auto solver = std::make_shared<Solver>();
            auto map = std::make_shared<GenericAddressMap>(solver.get());
            AxiomaticModel model(solver, map);
            model.r("Read").add("missing_width");
            model.setMemoryAddress(
                "missing_width", Address::generic(solver->ctx_.bv_val(0, 64)));
            model.analyze();
        },
        "No num_bytes for node missing_width");
}

DOCTEST_TEST_CASE("TMEM and generic addresses are disjoint by address kind") {
    auto solver = std::make_shared<Solver>();
    auto& ctx = solver->ctx_;
    auto map = std::make_shared<GenericAddressMap>(solver.get());
    AddressSemantics semantics(map);

    Address tmem = decodeTmemAddress(ctx.bv_val(0, 32), ctx.bv_val(0, 32));
    Address generic = Address::generic(ctx.bv_val(0, 64));

    DOCTEST_CHECK(semantics.sameVirtualAddress(tmem, generic).is_false());
    DOCTEST_CHECK(semantics.sameVirtualAddress(generic, tmem).is_false());
    DOCTEST_CHECK(semantics.ownerIsClusterRelative(tmem).is_true());
    DOCTEST_CHECK(semantics.isShared(tmem).is_false());
}
