// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>

#include <map>
#include <memory>
#include <string>
#include <utility>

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

using Edges = std::map<std::pair<std::string, std::string>, z3::expr>;

Edges edgesOf(const Relation& relation) {
    Edges edges;
    for (auto s : relation) {
        edges.insert({{s.keys()[0], s.keys()[1]}, s.condition()});
    }
    return edges;
}

}  // namespace

DOCTEST_TEST_CASE("the transitive closure holds exactly when there is a path") {
    auto solver = std::make_shared<Solver>();
    RelationalModel model(solver);
    Bool ab = solver->ctx_.bool_const("ab");
    Bool bc = solver->ctx_.bool_const("bc");
    Bool cd = solver->ctx_.bool_const("cd");
    Bool ac = solver->ctx_.bool_const("ac");
    Relation edges(&model, 2);
    edges.add(Atoms{"a", "b"}, ab);
    edges.add(Atoms{"b", "c"}, bc);
    edges.add(Atoms{"c", "d"}, cd);
    edges.add(Atoms{"a", "c"}, ac);

    const Edges closure = edgesOf(model.tc(edges));
    const z3::expr& a_to_d = closure.at({"a", "d"});

    // a reaches d through b and c, or through the edge a -> c.
    DOCTEST_CHECK_FALSE(satisfiable(*solver, ab && bc && cd && !a_to_d));
    DOCTEST_CHECK_FALSE(satisfiable(*solver, ac && cd && !a_to_d));
    DOCTEST_CHECK_FALSE(satisfiable(*solver, !cd && a_to_d));
    DOCTEST_CHECK_FALSE(satisfiable(*solver, !ac && !ab && a_to_d));
    DOCTEST_CHECK(satisfiable(*solver, ab && bc && cd && a_to_d));
}
