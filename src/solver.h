// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <z3++.h>

#include <chrono>
#include <functional>
#include <map>
#include <optional>

#include "common.h"

namespace rubigi {

struct Query {
    std::string name_;
    z3::expr expr_;
    bool sanity_;
    bool expect_reachable_;
    bool expect_unreachable_;
    std::function<std::string(z3::model& solution)> callback_;

    Query(std::string name, z3::expr expr, bool sanity, bool expect_reachable,
          bool expect_unreachable,
          std::function<std::string(z3::model& solution)> callback = nullptr)
        : name_(name),
          expr_(expr),
          sanity_(sanity),
          expect_reachable_(expect_reachable),
          expect_unreachable_(expect_unreachable),
          callback_(callback) {}
};

constexpr const unsigned char SUCCESS = 0;
constexpr const unsigned char INVALID_ARG = 1;
constexpr const unsigned char UNKNOWN = 2;
constexpr const unsigned char OBSERVED_ILLEGAL_OUTCOME = 4;
constexpr const unsigned char UNOBSERVED_LEGAL_OUTCOME = 8;
constexpr const unsigned char FAILED_SANITY_CHECK = 16;

struct QueryResult {
    unsigned char return_code_;
    std::optional<z3::model> solution_;
    z3::solver solver_;
    std::chrono::duration<double> solve_time_;

    z3::expr_vector unsatCore() {
        ASSERT_MSG(!solution_.has_value(),
                   "Unexpected solution when returning unsat core.");
        return solver_.unsat_core();
    }
};

class Solver {
  public:
    // The encoding must remain pure bit-vector (QF_BV): do not introduce
    // integers, uninterpreted functions or quantifiers. The default solver is
    // used instead of the "QF_BV" one, because extracting a model from the
    // latter is much more expensive.
    Solver() : solver_(ctx_) {}
    z3::context ctx_;
    z3::solver solver_;

    // Counter for fresh Bool names. It lives here, not in RelationalModel,
    // because model copies share this context and z3 identifies constants by
    // name.
    unsigned next_bool_ = 0;

    // Result of a single solver check: timing, optional model, and
    // sat/unsat status.
    struct CheckOut {
        std::chrono::duration<double> duration{};
        std::optional<z3::model> model{};
        bool sat = false;
        bool unknown = false;
        std::string reason;
    };

    void addFact(z3::expr f, std::string name = "", bool quiet = false);

    QueryResult runQuery(Query& q, bool quiet = false);

    void push();
    void pop();

  private:
    std::map<std::string, unsigned> facts_;
    std::map<std::string, z3::expr> fact_exprs_;

    CheckOut check(const z3::expr_vector& assumptions);
};

}  // namespace rubigi
