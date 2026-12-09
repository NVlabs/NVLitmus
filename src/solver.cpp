// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "solver.h"

#include <signal.h>

#include <chrono>

#include "common.h"

namespace rubigi {

QueryResult Solver::runQuery(Query& q, bool quiet) {
    // always print user assertions, only print sanity checks if verbose > 0 or
    // they fail
    if (!q.sanity_ && !quiet) {
        out() << "User check on " + q.name_ + "\n";
    } else if (dump_checks_ && !quiet) {
        out() << "Sanity check " << quote(q.name_) << std::endl;
    }

    // Pass the query expression as an assumption rather than
    // push/add/pop — avoids expensive Z3 scope save/restore.
    z3::expr_vector assumptions(ctx_);
    z3::expr qe = q.expr_.simplify();
    if (!qe.is_true()) {
        assumptions.push_back(qe);
    }

    CheckOut co = check(assumptions);
    if (co.unknown) {
        out() << FAIL("Undecided check " + quote(q.name_) +
                      ": the solver returned unknown (" + co.reason + ")");
        return {UNKNOWN, std::nullopt, solver_, co.duration};
    }
    std::optional<z3::model> result = std::move(co.model);
    bool sat = co.sat;

    unsigned char return_code = 0;

    if (sat) {
        if (q.expect_unreachable_) {
            if (dump_checks_) {
                out() << FAIL("Assertion may be violated!");
            }
            return_code |= OBSERVED_ILLEGAL_OUTCOME;
            if (q.sanity_) {
                if (dump_checks_) {
                    out() << FAIL("Sanity check failed!");
                }
                return_code |= FAILED_SANITY_CHECK;
            }
        }
        if (q.callback_) {
            out() << q.callback_(*result) << "\n";
        }
    } else {
        if (q.expect_reachable_) {
            if (dump_checks_) {
                out() << FAIL(
                    "Cannot reach statement expected to be reachable!");
            }
            return_code |= UNOBSERVED_LEGAL_OUTCOME;
            if (q.sanity_) {
                if (dump_checks_) {
                    out() << FAIL("Sanity check failed!");
                }
                return_code |= FAILED_SANITY_CHECK;
            }
        }
    }
    if ((q.sanity_ && return_code != 0)) {
        out() << FAIL("Sanity check " + quote(q.name_));
    } else if (q.sanity_ && return_code == 0 && verbose_ > 0) {
        out() << PASS("Sanity check " + quote(q.name_));
    }

    return {return_code, result, solver_, co.duration};
}

void Solver::addFact(z3::expr f, std::string name, bool quiet) {
    f = f.simplify();
    if (f.is_false() && !quiet) {
        std::string msg = "Solver determined unnamed fact is false.";
        ASSERT_MSG(!name.empty(), msg);
        WARNING("Solver determined fact " + quote(name) + " is false!");
    } else if (f.is_true()) {
        return;
    }

    if (name.empty()) {
        name = "X";
    }

    auto i = facts_[name]++;
    if (i > 0) {
        name += " #" + std::to_string(i);
    }

    static const char* c = getenv("NVLITMUS_TRAP_FACT");
    static std::string trap_name = c ? c : "";
    if (!trap_name.empty() && name == trap_name) {
        raise(SIGABRT);
    }
    if (verbose_ > 1) {
        solver_.add(f, name.c_str());
        fact_exprs_.insert({name, f});
    } else {
        solver_.add(f);
    }
}

void Solver::push() {
    solver_.push();
}

void Solver::pop() {
    solver_.pop();
}

Solver::CheckOut Solver::check(const z3::expr_vector& assumptions) {
    using clock = std::chrono::steady_clock;
    CheckOut o;

    if (verbose_ > 1) {
        out() << "Starting solver... ";
    }
    auto start = clock::now();

    z3::check_result r = solver_.check(assumptions);
    o.duration = clock::now() - start;

    bool is_sat = r == z3::sat;
    o.sat = is_sat;

    if (is_sat) {
        if (dump_checks_) {
            out() << "Solver returned SAT in " << o.duration.count() << "s.\n";
        }
        if (!quiet_) {
            o.model = solver_.get_model();
        }
    } else if (r == z3::unknown) {
        o.unknown = true;
        o.reason = solver_.reason_unknown();
        if (dump_checks_) {
            out() << "Solver returned UNKNOWN in " << o.duration.count()
                  << "s.\n";
        }
    } else {
        if (dump_checks_) {
            out() << "Solver returned UNSAT in " << o.duration.count()
                  << "s.\n";
        }
        if (verbose_ > 1) {
            auto u = solver_.unsat_core();
            out() << "(UNSAT core has " << u.size() << " elements)\n";
            if (u.size() < 31) {
                out() << "UNSAT Core:\n";
                for (auto i : u) {
                    std::string s = i.to_string();

                    /* Before looking up the expression, remove the bars z3 puts
                     * around strings with spaces in them */
                    if (s[0] == '|') {
                        s = s.substr(1, s.size() - 2);
                    }

                    // skip facts without names, i.e., taken as basic
                    // assumptions
                    if (s[0] == ' ') {
                        continue;
                    }

                    out() << i << "\n";
                    auto it = fact_exprs_.find(s);
                    if (it == fact_exprs_.end()) {
                        out() << "(unknown)\n\n";
                    } else {
                        out() << toOneLineString(it->second) << "\n\n";
                    }
                }
            }
        }
    }
    return o;
}

}  // namespace rubigi
