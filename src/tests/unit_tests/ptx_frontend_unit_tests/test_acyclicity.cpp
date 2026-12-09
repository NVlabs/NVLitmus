// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include <memory>

#include "relation.h"
#include "solver.h"

using rubigi::Atoms;
using rubigi::Bool;
using rubigi::Relation;
using rubigi::RelationalModel;
using rubigi::Solver;

namespace {

// Whether the solver can satisfy its facts together with e.
bool satisfiable(Solver& solver, const z3::expr& e) {
    solver.solver_.push();
    solver.solver_.add(e);
    const bool sat = solver.solver_.check() == z3::sat;
    solver.solver_.pop();
    return sat;
}

// A relation with a conditional 2-cycle a -> b -> a and a conditional self
// loop on c.
struct CyclicRelation {
    std::shared_ptr<Solver> solver = std::make_shared<Solver>();
    RelationalModel model{solver};
    Bool ab = solver->ctx_.bool_const("ab");
    Bool ba = solver->ctx_.bool_const("ba");
    Bool cc = solver->ctx_.bool_const("cc");
    Relation edges{&model, 2};

    CyclicRelation() {
        edges.add(Atoms{"a", "b"}, ab);
        edges.add(Atoms{"b", "a"}, ba);
        edges.add(Atoms{"c", "c"}, cc);
    }
};

}  // namespace

DOCTEST_TEST_CASE("an asserted acyclic relation has no cycle") {
    CyclicRelation r;
    Bool acyclic = r.model.acyclic(r.edges);

    DOCTEST_CHECK_FALSE(satisfiable(*r.solver, acyclic && r.ab && r.ba));
    DOCTEST_CHECK_FALSE(satisfiable(*r.solver, acyclic && r.cc));
    DOCTEST_CHECK(satisfiable(*r.solver, acyclic && r.ab && !r.ba && !r.cc));
}

DOCTEST_TEST_CASE("an asserted cyclic relation has a cycle") {
    CyclicRelation r;
    Bool cyclic = r.model.cyclic(r.edges);

    DOCTEST_CHECK(satisfiable(*r.solver, cyclic && r.ab && r.ba));
    DOCTEST_CHECK(satisfiable(*r.solver, cyclic && r.cc));
    DOCTEST_CHECK_FALSE(
        satisfiable(*r.solver, cyclic && r.ab && !r.ba && !r.cc));
    DOCTEST_CHECK_FALSE(satisfiable(*r.solver, cyclic && !r.ab && !r.cc));
    DOCTEST_CHECK_FALSE(
        satisfiable(*r.solver, cyclic && r.model.acyclic(r.edges)));
}

DOCTEST_TEST_CASE("a longer cycle needs all of its edges") {
    auto solver = std::make_shared<Solver>();
    RelationalModel model(solver);
    Bool ab = solver->ctx_.bool_const("ab");
    Bool bc = solver->ctx_.bool_const("bc");
    Bool ca = solver->ctx_.bool_const("ca");
    Relation edges(&model, 2);
    edges.add(Atoms{"a", "b"}, ab);
    edges.add(Atoms{"b", "c"}, bc);
    edges.add(Atoms{"c", "a"}, ca);
    Bool cyclic = model.cyclic(edges);

    DOCTEST_CHECK(satisfiable(*solver, cyclic && ab && bc && ca));
    DOCTEST_CHECK_FALSE(satisfiable(*solver, cyclic && ab && bc && !ca));
    DOCTEST_CHECK_FALSE(satisfiable(*solver, cyclic && !bc));
}

DOCTEST_TEST_CASE("an empty relation has no cycle") {
    auto solver = std::make_shared<Solver>();
    RelationalModel model(solver);
    Relation edges(&model, 2);

    DOCTEST_CHECK_FALSE(satisfiable(*solver, model.cyclic(edges)));
}
