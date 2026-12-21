// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <getopt.h>  // IWYU pragma: keep

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <new>
#include <regex>

#include "ptx/from_cuda.h"
#include "ptx/parser.h"
#include "ptx/program_to_model.h"
#include "telemetry.h"

using namespace rubigi;
using namespace rubigi::ptx;

struct ProgramInfo {
    const std::string& ptx_text;
    std::string address_info;
};

rubigi::Telemetry telemetry;

bool user_checks_fail = false;

// Forward-declare runQuery so helpers below can call it.
static std::shared_ptr<AxiomaticModel> runQuery(
    Program* program, AxiomaticModel* model, const std::string& ptx_text,
    Query& q, char& return_code, ProgramToAxiomaticModel ptm,
    bool exhaustive = false, bool quiet = false);

static void report_relation_pairs(AxiomaticModel& model,
                                  const std::string& relation,
                                  const std::string& message,
                                  ProgramToAxiomaticModel& ptm) {
    for (auto i : model.r(relation)) {
        std::string a = i.keys()[0];
        std::string b = i.keys()[1];
        std::string aa = a.substr(0, a.find('_'));
        std::string bb = b.substr(0, b.find('_'));
        out() << FAIL(message + ":\n           " + a + ": " +
                      ptm.positions_[aa] + " and\n" + "           " + b + ": " +
                      ptm.positions_[bb] + "\n");
    }
}

static void run_legal_check(Program* program, AxiomaticModel* m,
                            const std::string& ptx_text, char& return_code,
                            ProgramToAxiomaticModel& ptm) {
    Query legal("Program is legal", m->ptxConsistent() && ptm.exit_condition_,
                true, true, false);
    std::shared_ptr<AxiomaticModel> s =
        runQuery(program, m, ptx_text, legal, return_code, ptm, false, false);
    if (!s && !succinct_ && !quiet_) {
        Query coherence("Program is legal->Coherence rules hold",
                        m->coherence(), true, true, false);
        runQuery(program, m, ptx_text, coherence, return_code, ptm, false,
                 true);
        Query causality("Program is legal->Causality holds", m->causality(),
                        true, true, false);
        s = runQuery(program, m, ptx_text, causality, return_code, ptm, false,
                     true);
        Query atomicity("Program is legal->Atomicity holds", m->atomicity(),
                        true, true, false);
        s = runQuery(program, m, ptx_text, atomicity, return_code, ptm, false,
                     true);
        Query fencesc("Program is legal->fencesc rules hold", m->fencesc(),
                      true, true, false);
        s = runQuery(program, m, ptx_text, fencesc, return_code, ptm, false,
                     true);
        Query mbarrier("Program is legal->Correct mbarrier use",
                       m->noMbarrierRaces(), true, true, false);
        s = runQuery(program, m, ptx_text, mbarrier, return_code, ptm, false,
                     true);
        m->debug_->debugMbarrierUse();

        Query q("Program double initializes barriers.",
                m->atLeastOne("double_init"), true, false, true);
        s = runQuery(program, m, ptx_text, q, return_code, ptm, false, true);
        if (s && !succinct_)
            report_relation_pairs(
                *s, "double_init",
                "Double mbarrier initialization detected between", ptm);

        Query q2("Program double frees barriers.",
                 m->atLeastOne("double_inval"), true, false, true);
        s = runQuery(program, m, ptx_text, q2, return_code, ptm, false, true);
        if (s && !succinct_)
            report_relation_pairs(
                *s, "double_inval",
                "Double mbarrier invalidation detected between", ptm);

        Query q3(
            "Program loads from or stores to mbarrier during its lifetime "
            "(between init and inval instructions).",
            m->atLeastOne("access_mbar_during_lifetime"), true, false, true);
        s = runQuery(program, m, ptx_text, q3, return_code, ptm, false, true);
        if (s && !succinct_)
            report_relation_pairs(
                *s, "access_mbar_during_lifetime",
                "Non-mbarrier instruction access detected between", ptm);

        Query q4(
            "Use before init: Mbarrier instruction accesses mbarrier "
            "before initialization.",
            m->atLeastOne("access_mbar_before_lifetime"), true, false, true);
        s = runQuery(program, m, ptx_text, q4, return_code, ptm, false, true);
        if (s && !succinct_)
            report_relation_pairs(
                *s, "access_mbar_before_lifetime",
                "Mbarrier instruction access detected between", ptm);

        Query q5(
            "Use after free: Mbarrier instruction accesses mbarrier "
            "after invalidation.",
            m->atLeastOne("access_mbar_after_lifetime"), true, false, true);
        s = runQuery(program, m, ptx_text, q5, return_code, ptm, false, true);
        if (s && !succinct_)
            report_relation_pairs(
                *s, "access_mbar_after_lifetime",
                "Mbarrier instruction access detected between", ptm);

        Query q_no_init(
            "Use without init: Mbarrier op on a barrier with no preceding "
            "mbarrier.init.",
            m->atLeastOne("access_mbar_no_init"), true, false, true);
        s = runQuery(program, m, ptx_text, q_no_init, return_code, ptm, false,
                     true);
        if (s && !succinct_) {
            for (auto i : s->r("access_mbar_no_init")) {
                std::string a = i.keys()[0];
                std::string aa = a.substr(0, a.find('_'));
                out() << FAIL(
                    "Mbarrier op with no preceding mbarrier.init:\n"
                    "           " +
                    a + ": " + ptm.positions_[aa] + "\n");
            }
        }

        Query q_undefined(
            "mbarrier update with undefined behaviour: a count of 0, or a "
            "pending arrival count or tx-count outside its PTX range.",
            m->mbarrierUndefinedUpdate() && ptm.exit_condition_, true, false,
            true);
        s = runQuery(program, m, ptx_text, q_undefined, return_code, ptm, false,
                     true);
        if (s && !succinct_) {
            for (auto i : s->r("MBarrierUndefined")) {
                std::string a = i.keys()[0];
                std::string aa = a.substr(0, a.find('_'));
                out() << FAIL(
                    "mbarrier update with undefined behaviour:\n"
                    "           " +
                    a + ": " + ptm.positions_[aa] + "\n");
            }
        }

        auto declaredMbarrierViolations = [](AxiomaticModel* model) {
            Relation invalBefore =
                model->intersect(model->cross(model->r("InvalWrite"),
                                              model->r("init_on_declared_mb")),
                                 "cause_loc");
            return model->difference(model->r("init_on_declared_mb"),
                                     model->join("Op", invalBefore));
        };
        Query q6(
            "Runtime mbarrier.init on declared mbarrier without an "
            "intervening mbarrier.inval.",
            m->atLeastOne(declaredMbarrierViolations(m)), true, false, true);
        s = runQuery(program, m, ptx_text, q6, return_code, ptm, false, true);
        if (s && !succinct_) {
            auto getSourceLine = [&ptx_text](unsigned line_num) {
                size_t pos = 0;
                unsigned current = 1;
                while (pos < ptx_text.size() && current < line_num) {
                    if (ptx_text[pos] == '\n') current++;
                    pos++;
                }
                size_t end = ptx_text.find('\n', pos);
                if (end == std::string::npos) end = ptx_text.size();
                std::string line = ptx_text.substr(pos, end - pos);
                return line.empty() ? line : trim(line);
            };
            for (auto i : declaredMbarrierViolations(s.get())) {
                std::string a = i.keys()[0];
                std::string aa = a.substr(0, a.find('_'));
                std::string decl_line_str;
                auto dl_it = s->declared_mb_decl_lines_.find(aa);
                if (dl_it != s->declared_mb_decl_lines_.end()) {
                    unsigned ln = dl_it->second;
                    decl_line_str = "           declared at line " +
                                    std::to_string(ln) + " '" +
                                    getSourceLine(ln) + "'\n";
                }
                out() << FAIL(
                    "Runtime mbarrier.init on declared mbarrier:\n"
                    "           " +
                    a + ": " + ptm.positions_[aa] + "\n" + decl_line_str);
            }
        }

        Query scperloc("Program is legal->sc per location", m->scperlocation(),
                       true, true, false);
        s = runQuery(program, m, ptx_text, scperloc, return_code, ptm, false,
                     true);
    }
}

static void run_remaining_sanity_checks(Program* program, AxiomaticModel* m,
                                        const std::string& ptx_text,
                                        char& return_code,
                                        ProgramToAxiomaticModel& ptm,
                                        bool race_check) {
    if (!m->empty("sc").simplify().is_true()) {
        WARNING(
            "NVLitmus has a known bug in its modelling of fence.sc, so results "
            "for this program may be incorrect.");
    }
    Query sanity("Program has any consistent executions.",
                 m->solver_->ctx_.bool_val(true), true, true, false);
    runQuery(program, m, ptx_text, sanity, return_code, ptm, false, false);

    if (race_check) {
        Query race_q("Program has data races.", m->atLeastOne("racy"), true,
                     false, true);
        std::shared_ptr<AxiomaticModel> s = runQuery(
            program, m, ptx_text, race_q, return_code, ptm, false, true);
        if (s && !succinct_) {
            for (auto i : s->r("racy")) {
                std::string a = i.keys()[0];
                std::string b = i.keys()[1];
                if (a > b) continue;
                std::string aa = a.substr(0, a.find('_'));
                std::string bb = b.substr(0, b.find('_'));
                out() << FAIL("Non-benign race detected between:\n           " +
                              a + ": " + ptm.positions_[aa] + " and\n" +
                              "           " + b + ": " + ptm.positions_[bb] +
                              "\n");
            }
        } else {
            if (dump_checks_ && !(return_code & UNKNOWN)) {
                out() << PASS("No data races detected!");
            }
        }
    }
}

inline void smtlib_to_file(std::string filename, std::string qname,
                           AxiomaticModel* model) {
    Z3_set_ast_print_mode(model->ctx(), Z3_PRINT_SMTLIB2_COMPLIANT);

    std::ofstream smtlib_file(filename);

    if (smtlib_file.is_open()) {
        Solver* solver = model->solver_.get();
        smtlib_file << "(set-logic QF_BV)\n";
        smtlib_file << solver->solver_ << std::endl;
        smtlib_file << "(check-sat)" << std::endl;
        smtlib_file.close();
        out() << "Dumping smtlib query " << quote(qname) << " to file "
              << quote(filename) << std::endl;
    } else {
        RAISE("Unable to open file " + quote(filename) + " for writing.");
    }
}

const std::string lookup_cuda_name(Program* program, AxiomaticModel* model,
                                   QueryResult r, std::string node,
                                   std::string fallback_name) {
    const Address* address = model->getMemoryAddress(node);
    if (!address || !address->isGeneric()) {
        return fallback_name;
    }
    z3::expr assert_vaddr = r.solution_->eval(address->genericAddress(), true);
    // find the vaddr in the model matching assert_vaddr
    for (auto& i : program->objects_) {
        // I wish there were a cheaper way to do this...
        z3::expr model_vaddr = r.solution_->eval(
            model->ctx().bv_const(i.second.name_.c_str(),
                                  spaceAddressSizeBits(i.second.space_)),
            true);
        if (model_vaddr.get_sort().bv_size() == 32) {
            model_vaddr = z3::zext(model_vaddr, 32);
        }
        bool same_va = assert_vaddr.get_sort().bv_size() ==
                           model_vaddr.get_sort().bv_size() &&
                       (assert_vaddr == model_vaddr).simplify().is_true();
        if (same_va) {
            return i.first;
        }
    }

    // For shared memory objects, the direct comparison above fails: it compares
    // the generic address of the access with the object's raw shared address,
    // but each CTA's copy is in that CTA's window, and toGeneric adds the
    // shared window base. Retry with each object's generic address in every CTA
    // in the program.
    for (auto& i : program->objects_) {
        if (i.second.space_ != "shared" && i.second.space_ != "shared::cta" &&
            i.second.space_ != "shared::cluster") {
            continue;
        }
        z3::expr obj_addr = model->ctx().bv_const(
            i.second.name_.c_str(), spaceAddressSizeBits(i.second.space_));
        for (unsigned cta = 0; cta < model->amap_->cta_windows_.size(); cta++) {
            z3::expr generic_va = r.solution_->eval(
                model->amap_->toGeneric(
                    i.second.space_,
                    model->amap_->ctaWindow(model->ctx().bv_val(cta, 32)) +
                        obj_addr),
                true);
            bool same = assert_vaddr.get_sort().bv_size() ==
                            generic_va.get_sort().bv_size() &&
                        (assert_vaddr == generic_va).simplify().is_true();
            if (same) {
                return i.first;
            }
        }
    }

    return fallback_name;
}

// For compiled CUDA, name a tracked register after the CUDA variable it reads
// in this solution, so outcomes print '{ line n:x = 1 }' and not
// '{ line n:%r1 = 1 }'. The tracked state itself (final_state, assertion_regs_)
// keeps the PTX names; only what is printed is renamed.
static std::string outcomeName(Program* program, AxiomaticModel* model,
                               QueryResult r, const Reg& var) {
    if (!cuda_ || var.memory_read_node_.empty()) {
        return var.name_;
    }
    std::string mangled_name =
        lookup_cuda_name(program, model, r, var.memory_read_node_, var.name_);
    const std::regex pat(
        "_ZZ[0-9]+[a-zA-Z0-9_]+[vm]?E[0-9]+([a-zA-Z][_a-zA-Z0-9]*)");
    std::smatch match;
    if (std::regex_match(mangled_name, match, pat)) {
        return match[1];
    }
    return mangled_name;
}

// A register shown in an outcome, with its value expression and the value it
// has in the current solution
struct PrintedValue {
    z3::expr expr;
    z3::expr concrete;
};

// True when regs hold the same set of values as in the current solution, in
// any order. Registers printed under one name show one line per distinct
// value, so for the printed outcome it does not matter which one holds which.
static z3::expr holdSameValues(z3::context& ctx,
                               const std::vector<PrintedValue>& regs) {
    std::map<std::string, z3::expr> values;
    for (const auto& reg : regs) {
        values.emplace(reg.concrete.to_string(), reg.concrete);
    }
    z3::expr_vector conditions(ctx);
    for (const auto& [str, value] : values) {
        z3::expr_vector holders(ctx);
        for (const auto& reg : regs) holders.push_back(reg.expr == value);
        conditions.push_back(z3::mk_or(holders));
    }
    for (const auto& reg : regs) {
        z3::expr_vector options(ctx);
        for (const auto& [str, value] : values) {
            options.push_back(reg.expr == value);
        }
        conditions.push_back(z3::mk_or(options));
    }
    return z3::mk_and(conditions);
}

std::string constructOutcome(Program* program, QueryResult r,
                             ProgramToAxiomaticModel ptm, Query* q,
                             bool multiple_outcomes = false) {
    AxiomaticModel* model = ptm.axiomatic_model_.get();
    std::set<std::string> outcome;
    z3::expr_vector current_constraints(ptm.ctx());

    std::map<const Reg*, std::string> names;
    for (const auto& var : program->assertion_regs_) {
        names.emplace(&var, outcomeName(program, model, r, var));
    }

    std::set<std::string> constrained_vars;
    for (const auto& var : program->assertion_regs_) {
        if (!var.memory_read_node_.empty() && var.path_cond_) {
            bool path_taken = r.solution_->eval(var.path_cond_.value(), true)
                                  .simplify()
                                  .is_true();
            if (path_taken) {
                int line = var.cuda_line_ > -1 ? var.cuda_line_ : var.ptx_line_;
                constrained_vars.insert(std::to_string(line) + ":" +
                                        names.at(&var));
            }
        }
    }

    // Registers in the outcome, grouped by how they print
    std::map<std::string, std::vector<PrintedValue>> printed;

    for (const auto& var : program->assertion_regs_) {
        bool path_taken =
            !var.path_cond_ || r.solution_->eval(var.path_cond_.value(), true)
                                   .simplify()
                                   .is_true();
        bool matches_query = q->name_ == var.metadata_ || dump_state_;
        Reg shown = var;
        shown.name_ = names.at(&var);

        if (cuda_ && !var.is_location_ && var.memory_read_node_.empty()) {
            continue;
        }
        if (path_taken) {
            std::string fs_key =
                var.is_location_
                    ? var.name_
                    : (var.metadata_.value_or("") + ":" + var.name_);
            auto it = model->attr("final_state").find(fs_key);
            if (it == model->attr("final_state").end()) {
                continue;
            }
            z3::expr retval = it->second;
            z3::expr concrete = r.solution_->eval(retval, true);
            if (matches_query) {
                outcome.insert(shown.prettyPrintRegisterState(concrete));
                // The type decides how a value prints, so it is part of the key
                printed[shown.prettyPrintName() + "|" + var.type_].push_back(
                    {retval, concrete});
            } else {
                current_constraints.push_back(retval == concrete);
            }
        } else if (matches_query && !var.memory_read_node_.empty()) {
            int line = var.cuda_line_ > -1 ? var.cuda_line_ : var.ptx_line_;
            std::string var_key = std::to_string(line) + ":" + shown.name_;
            if (constrained_vars.count(var_key)) {
                continue;
            }
            z3::expr zero = ptm.ctx().bv_val(0, typeSizeBits(var.type_));
            outcome.insert(shown.prettyPrintRegisterState(zero));
        }
    }

    std::string output;
    for (const auto& state : outcome) {
        output += ((!output.empty()) ? ", " : std::string()) + state;
    }
    if (multiple_outcomes) {
        for (const auto& [key, regs] : printed) {
            current_constraints.push_back(holdSameValues(ptm.ctx(), regs));
        }
        q->expr_ = q->expr_ && !z3::mk_and(current_constraints);
    }
    return (!output.empty()) ? " { " + output + " } " : std::string();
}

inline void format_strs(Query& q, QueryResult r, bool multiple_outcomes,
                        std::string& outcome_str, std::string& outcome_msg,
                        std::string& outcome_html, std::string outcome,
                        std::string msg, std::string msg2, int i, bool& pass) {
    if (!q.expect_reachable_ && r.return_code_ == OBSERVED_ILLEGAL_OUTCOME) {
        // assert fail
        msg = "At least one counterexample is observed.";
        msg2 =
            (succinct_) ? q.name_ : "Counterexample" + outcome + "is observed.";
        if (cuda_ && outcome == " ") {
            WARNING("For check " + quote(q.name_) +
                    " compiler may have optimised away locals "
                    "(make locals __shared__/__device__ volatile)");
        }
        pass = false;
        user_checks_fail = true;
    } else if (!q.expect_unreachable_ && r.return_code_ == SUCCESS &&
               !outcome.empty()) {
        // permit succeed
        msg = "At least one outcome is observable.";
        msg2 = (succinct_) ? q.name_
                           : "Expected outcome" + outcome + "is observable.";
        pass = true;
    } else if (!q.expect_unreachable_ && r.return_code_ == SUCCESS &&
               outcome.empty()) {
        // permit succeed
        msg = "No outcomes.";
        msg2 = "No outcomes.";
        pass = true;
    }

    if (pass) {
        if (multiple_outcomes) {
            if (i == 1) {
                outcome_msg = (succinct_) ? "" : PASS(msg);
                outcome_html = PASS_HTML(msg + "<br>");
            }
            outcome_str += outcome + "\n";
            outcome_html += outcome + "<br>";
        } else {
            outcome_msg = (succinct_) ? "" : PASS(msg2);
            outcome_html = PASS_HTML(msg2);
        }
    } else {
        if (multiple_outcomes) {
            if (i == 1) {
                outcome_msg = FAIL(msg);
                outcome_html = FAIL_HTML(msg + "<br>");
            }
            outcome_str += outcome + "\n";
            outcome_html += outcome + "<br>";
        } else {
            outcome_msg = FAIL(msg2);
            outcome_html = FAIL_HTML(msg2);
        }
    }
    return;
}

static std::shared_ptr<AxiomaticModel> runQuery(Program* program,
                                                AxiomaticModel* model,
                                                const std::string& ptx_text,
                                                Query& q, char& return_code,
                                                ProgramToAxiomaticModel ptm,
                                                bool exhaustive, bool quiet) {
    auto parse_start_time = std::chrono::steady_clock::now();
    Solver* solver = model->solver_.get();

    std::shared_ptr<AxiomaticModel> s;

    QueryResult r = solver->runQuery(q, quiet || succinct_);
    telemetry.push_data(Telemetry::Solver, r.solve_time_);

    if (r.solution_.has_value()) {
        std::string outcome_str;   // formatted output e.g. { r0 = 0, ... }
        std::string outcome_msg;   // e.g. PASS/FAIL
        std::string outcome_html;  // html equivs
        std::string address_info;

        // Create a copy of *model populated with the solution.
        s = model->solvedCopy(*r.solution_);
        if (verbose_ > 2) {
            out() << "Solution: " << s->toString() << "\n";
        }

        // Capture the solution now; the outcome enumeration loop below may
        // consume r.solution_ (toJSON resolves source names from it + program).
        std::optional<z3::model> jsonSol;
        if (json_) {
            jsonSol = r.solution_;
        }

        if (!q.sanity_ && !quiet_) {
            address_info = model->amap_->toString(*r.solution_);

            for (auto& i : program->objects_) {
                address_info +=
                    i.first + " = " +
                    r.solution_
                        ->eval(model->ctx().bv_const(
                                   i.second.name_.c_str(),
                                   spaceAddressSizeBits(i.second.space_)),
                               true)
                        .to_string() +
                    "\n";
            }

            // only print outcomes for assertion checks
            std::set<std::string> outcomes;
            std::string msg;
            std::string msg2;
            bool pass = true;

            for (int i = 1; (i == 1 || exhaustive) && r.solution_.has_value();
                 i++) {
                std::string outcome =
                    constructOutcome(program, r, ptm, &q, exhaustive);

                format_strs(q, r, exhaustive, outcome_str, outcome_msg,
                            outcome_html, outcome, msg, msg2, i, pass);
                if (outcome.empty() || outcome == " ") {
                    break;
                }
                if (exhaustive) {
                    // construct outcomes will have run q and appended
                    // a condition forbidding that particular outcome
                    // run again to get another
                    if ((i == 30 || i == 100 || i % 200 == 0) && !succinct_) {
                        std::string msg = "Computing many (" +
                                          std::to_string(i) + "+) outcomes.";
                        out() << msg << std::endl;
                    }
                    r = solver->runQuery(q, true);
                    telemetry.push_data(Telemetry::Solver, r.solve_time_);
                    // The copy is only needed to draw a graph
                    if (r.solution_.has_value() && !(succinct_ && !json_)) {
                        s = model->solvedCopy(*r.solution_);
                    }
                }
                // accumulate formatted outcome strings
                outcomes.insert(outcome_str);
                outcome_str.clear();
            }
            // print the PASS/FAIL msg
            out() << outcome_msg;
            // optionally print list of outcomes if --all specified
            if (exhaustive) {
                int i = 0;
                std::string number = "";
                int padding = std::to_string(outcomes.size()).length();
                if (succinct_) {
                    out() << "Permitted: " << outcomes.size() << "\n";
                }
                for (const std::string& outcome : outcomes) {
                    i++;
                    int i_sz = std::to_string(i).length();
                    number = std::to_string(i) + ":" +
                             std::string(padding - i_sz, ' ');
                    out() << number + outcome;
                }
            }
        } else {
            if (!q.expect_reachable_ &&
                r.return_code_ == OBSERVED_ILLEGAL_OUTCOME) {
                outcome_html = FAIL_HTML("Sanity Check " + quote(q.name_));
            } else if (!q.expect_unreachable_ && r.return_code_ == SUCCESS) {
                outcome_html += PASS_HTML("Sanity Check " + quote(q.name_));
            }
        }

        // Draw a graph for a failed sanity check, any user check, or at -v;
        // filters the passing sanity sub-checks so links don't scatter.
        bool meaningful_graph =
            (q.sanity_ && r.return_code_ != 0) || !q.sanity_ || verbose_ > 0;
        if (meaningful_graph) {
            std::unordered_map<std::string, const std::string&> fields = {
                {"PTX", ptx_text},
                {"Addresses", address_info},
            };
            if (json_) {
                // --json: produced even under --succinct/--quiet.
                s->debug_->toJSON(q.name_, outcome_html, fields, program,
                                  jsonSol ? &*jsonSol : nullptr);
            } else if (!quiet_ && !succinct_) {
                s->debug_->toHTML(q.name_, outcome_html, fields);
            }
        }

        if (!quiet && q.sanity_ && verbose_ > 0 && !succinct_) {
            out() << "\n";
        }
    } else if (!(r.return_code_ & UNKNOWN)) {
        if (!quiet && !q.expect_reachable_ && !q.sanity_ && !succinct_) {
            // assert succeed
            out() << PASS("Bad outcome is not observable.");
        } else if (q.expect_reachable_ && !q.sanity_) {
            // permit fail
            out() << ((succinct_) ? FAIL(q.name_)
                                  : FAIL("Expected outcome is not observed."));
            user_checks_fail = true;
        }
    }
    return_code |= r.return_code_;
    if (!quiet && !q.sanity_ && !succinct_) {
        out() << "\n";
    }

    auto parse_end_time = std::chrono::steady_clock::now();
    telemetry.push_query_data("query " + quote(q.name_),
                              parse_end_time - parse_start_time);

    return s;
}

// Run a group of queries (e.g. permit a=0|1|2) and print results together:
//   User check on thread ...:line N 'permit.eq.u32 r0, 0|1|2;'
//   [PASS]: At least one outcome is observable.
//   1: { r0 = 0 }
//   2: { r0 = 1 }
//   3: { r0 = 2 }
// If any sub-query fails, the group fails: each member is judged by its own
// expect_* flags (an assert member fails when satisfiable, a permit member when
// not).
std::shared_ptr<AxiomaticModel> runQueryGroup(
    Program* program, AxiomaticModel* model, const std::string& ptx_text,
    std::vector<Query>& group, char& return_code, ProgramToAxiomaticModel ptm) {
    auto group_start_time = std::chrono::steady_clock::now();
    Solver* solver = model->solver_.get();
    std::shared_ptr<AxiomaticModel> last_solution;
    std::optional<z3::model> lastSol;
    std::string address_info;
    bool group_pass = true;
    std::vector<std::string> outcomes;

    for (size_t idx = 0; idx < group.size(); idx++) {
        auto& q = group[idx];
        bool first = (idx == 0);

        // All members of a group are copies of one statement, so they share
        // sanity_ and expect_reachable_. The message printed after the loop
        // describes the whole group but is chosen from group[0]'s flags alone
        // (an assert says "Bad outcome is not observable", a permit says
        // "Expected outcome is not observed"), so a member of another kind
        // would be described by the wrong message. This check guarantees the
        // members agree.
        ASSERT_MSG(q.sanity_ == group[0].sanity_ &&
                       q.expect_reachable_ == group[0].expect_reachable_,
                   "Queries in group " + quote(group[0].name_) +
                       " must all be of the same kind");

        // First query prints "User check on ..." header; rest are quiet
        QueryResult r = solver->runQuery(q, !first || succinct_);
        telemetry.push_data(Telemetry::Solver, r.solve_time_);

        if (r.solution_.has_value()) {
            auto s = model->solvedCopy(*r.solution_);

            if (!quiet_) {
                std::string outcome =
                    constructOutcome(program, r, ptm, &q, false);
                // Several members can produce the same outcome (e.g. copies
                // of one permit in an unrolled loop); list each one once
                if (!outcome.empty() && outcome != " " &&
                    std::find(outcomes.begin(), outcomes.end(), outcome) ==
                        outcomes.end()) {
                    outcomes.push_back(outcome);
                }
                if (address_info.empty()) {
                    address_info = model->amap_->toString(*r.solution_);
                    for (auto& obj : program->objects_) {
                        address_info += obj.first + " = " +
                                        r.solution_
                                            ->eval(model->ctx().bv_const(
                                                       obj.second.name_.c_str(),
                                                       spaceAddressSizeBits(
                                                           obj.second.space_)),
                                                   true)
                                            .to_string() +
                                        "\n";
                    }
                }
            }
            last_solution = s;
            if (json_) {
                lastSol = r.solution_;
            }
        }
        // The group fails if any member's own verdict reports a failure, as in
        // runQuery: a permit whose outcome is not observed, or an assert
        // whose bad outcome is observed
        if (r.return_code_ &
            (OBSERVED_ILLEGAL_OUTCOME | UNOBSERVED_LEGAL_OUTCOME)) {
            group_pass = false;
        }
        return_code |= r.return_code_;
    }

    // Sanity groups are reported by the solver itself, so only user checks
    // (assert, permit, allow, forbid) get a verdict here
    bool report = !group[0].sanity_;
    std::string outcome_html;
    if (!quiet_ && !succinct_) {
        if (report) {
            if (!group[0].expect_reachable_) {
                if (group_pass) {
                    std::string msg = "Bad outcome is not observable.";
                    out() << PASS(msg);
                    outcome_html = PASS_HTML(msg + "<br>");
                } else {
                    user_checks_fail = true;
                    std::string msg =
                        "At least one counterexample is observed.";
                    outcome_html = FAIL_HTML(msg + "<br>");
                    for (const auto& outcome : outcomes) {
                        out() << FAIL("Counterexample" + outcome +
                                      "is observed.");
                        outcome_html += outcome + "<br>";
                    }
                    if (outcomes.empty()) {
                        out() << FAIL(msg);
                    }
                }
            } else if (group_pass && !outcomes.empty()) {
                std::string msg = "At least one outcome is observable.";
                out() << PASS(msg);
                outcome_html = PASS_HTML(msg + "<br>");
                int padding = std::to_string(outcomes.size()).length();
                for (size_t i = 0; i < outcomes.size(); i++) {
                    int num = static_cast<int>(i) + 1;
                    int num_sz = std::to_string(num).length();
                    std::string number = std::to_string(num) + ":" +
                                         std::string(padding - num_sz, ' ');
                    out() << number << outcomes[i] << "\n";
                    outcome_html += outcomes[i] + "<br>";
                }
            } else if (!group_pass) {
                user_checks_fail = true;
                std::string msg = "Expected outcome is not observed.";
                out() << FAIL(msg);
                outcome_html = FAIL_HTML(msg);
                if (!outcomes.empty()) {
                    int padding = std::to_string(outcomes.size()).length();
                    for (size_t i = 0; i < outcomes.size(); i++) {
                        int num = static_cast<int>(i) + 1;
                        int num_sz = std::to_string(num).length();
                        std::string number = std::to_string(num) + ":" +
                                             std::string(padding - num_sz, ' ');
                        out() << number << outcomes[i] << "\n";
                        outcome_html += outcomes[i] + "<br>";
                    }
                }
            }
        }
        // --json supersedes the HTML graph; it is emitted below (even under
        // --quiet/--succinct), so only draw HTML here.
        if (last_solution && !json_) {
            last_solution->debug_->toHTML(group[0].name_, outcome_html,
                                          {
                                              {"PTX", ptx_text},
                                              {"Addresses", address_info},
                                          });
        }
        out() << "\n";
    } else if (succinct_) {
        if (report && !group_pass) {
            out() << FAIL(group[0].name_);
            user_checks_fail = true;
        }
    }

    // --json is the requested artifact, so emit it for grouped queries even
    // under --quiet/--succinct (matching the per-query path in runQuery).
    if (json_ && last_solution) {
        last_solution->debug_->toJSON(group[0].name_, outcome_html,
                                      {
                                          {"PTX", ptx_text},
                                          {"Addresses", address_info},
                                      },
                                      program, lastSol ? &*lastSol : nullptr);
    }

    auto group_end_time = std::chrono::steady_clock::now();
    telemetry.push_query_data("query " + quote(group[0].name_),
                              group_end_time - group_start_time);
    return last_solution;
}

std::string nvlitmus_devs =
    "Contact NVLitmus Developers (nvlitmus_devs@nvidia.com) "
    "with questions, comments, or bug reports.";

void usage() {
    // put commonly used flags at the top while keeping this list minimal
    out() << R"(
Usage: nvlitmus [options] <input filename>

Options:
 -h, --help                    : Display this message and exit (default: no display, run checks)
 --version                     : Display the NVLitmus version and exit
 -v                            : Increase verbosity level (default: 0, max: 4, e.g. -v -v == is level 2)
 -r                            : Use return code when exiting (default: return code 0, failures only printed on stdout)
 -o <filename>                 : Write output to the file instead of stdout; warnings stay on stderr (default: stdout)
 -G                            : Disable nvcc optimizations when compiling cu files (default: enabled)
 --quiet, -q                   : Do not print to stdout, files, or generate graphs/models. implies -r (default: disabled)
 --succinct                    : Print only the essential check PASS/FAIL and --all outcomes
 --json                        : Write an execution-graph JSON file per witnessed execution (even under --succinct/--quiet)
 --simpleptx, --sptx           : Take an sptx file as input (default: cu)
 --ptx                         : Take a raw ptx file as input (default: cu)
 --layout <N>blocks_<M>threads : Replicate each thread body over N blocks x M threads, e.g. 2blocks_2threads (default: as named)
 --exhaustive, --all           : Print all outcomes (default: disabled)
 --experimental, -e            : Enable features that are not PTX (default: disabled)
 --dump-init                   : Dump initial state of program (default: disabled)
 --dump-parser                 : Dump parser debug info (default: disabled)
 --dump-analysis               : Dump debug info on semantics build and analysis stage (default: disabled)
 --dump-checks                 : Dump debug info on sanity and user checks (default: disabled)
 --dump-ptx                    : Dump the PTX produced by NVCC on input cu file (default: disabled)
 --dump-timing                 : Dump timing info for each stage (default: disabled)
 --dump-smtlib                 : Dump each query as an SMTLIB file, requires DEBUG BUILD (default: disabled)
 --no-color-diagnostics        : Do not print ANSI colors out (default: print)
 --disable-race-check, --drc   : Disable data race detection (default: enabled)
 --disable-sanity-check, --dsc : Disable all sanity checks, just check asserts/permits (default: enabled)
 --disable-user-check, --duc   : Disable user asserts/permit checks, just run sanity checks (default: enabled)
 --hex                         : Outcomes and graph data are displayed in hex (default: decimal)
 --ptx6                        : Use the old ptx6 model (default: uses current PTX model)
)" << "\n" << nvlitmus_devs
          << std::endl;
}

struct Options {
    int disable_nvcc_opts = 0;
    int dump_ptx = 0;
    std::string input_filename;
    std::string output_filename;
    std::string layout;
    int ptx6 = 0;
    int race_check = 1;
    int sanity = 1;
    int user = 1;
    int simpleptx = 0;
    int ptx = 0;
    int use_return_code = 0;
    int verbose = 0;
    int help = 0;
    int version = 0;
    int color = 1;
    int dump_init = 0;
    int dump_parser = 0;
    int dump_analysis = 0;
    int dump_checks = 0;
    int dump_timing = 0;
    int dump_smtlib = 0;
    int hex = 0;
    int exhaustive = 0;
    int quiet = 0;
    int succinct = 0;
    int json = 0;
    int experimental = 0;
} options;

// make this the only place we can exit
inline void opt_dump_return_code(Options options, char return_code) {
    if (verbose_ > 0 || options.use_return_code == 1) {
        out() << "Return code: " << (int)return_code << "\n";
    }
    if (options.use_return_code) {
        exit(return_code);
    }
    exit(0);
}

// Out of memory fails as RAISE does, from a reserve freed to report it.
static char* oom_reserve = new char[1 << 24];
static void outOfMemory() {
    delete[] oom_reserve;
    std::set_new_handler(nullptr);
    RAISE("Out of memory.");
}

int main(int argc, char* argv[]) try {
    std::set_new_handler(outOfMemory);
    setup_out();
    ASSERT_MSG(
        argc > 1,
        "No arguments given, expected options and a filename:\nUsage: nvlitmus "
        "[options] <input filename>\nType nvlitmus -h for help.");
    WARNING("NVLitmus is in active development. " + nvlitmus_devs);

    char return_code = 0;

    constexpr int OPT_LAYOUT = 256;  // >= 256: no clash with short option chars

    struct option long_options[] = {
        {"disable-sanity-check", no_argument, &options.sanity, 0},
        {"dsc", no_argument, &options.sanity, 0},
        {"disable-race-check", no_argument, &options.race_check, 0},
        {"drc", no_argument, &options.race_check, 0},
        {"dump-init", no_argument, &options.dump_init, 1},
        {"dump-parser", no_argument, &options.dump_parser, 1},
        {"dump-analysis", no_argument, &options.dump_analysis, 1},
        {"dump-checks", no_argument, &options.dump_checks, 1},
        {"dump-timing", no_argument, &options.dump_timing, 1},
        {"dump-smtlib", no_argument, &options.dump_smtlib, 1},
        {"disable-user-check", no_argument, &options.user, 0},
        {"duc", no_argument, &options.user, 0},
        {"dump-ptx", no_argument, &options.dump_ptx, 1},
        {"ptx6", no_argument, &options.ptx6, 1},
        {"simpleptx", no_argument, &options.simpleptx, 1},
        {"ptx", no_argument, &options.ptx, 1},
        {"sptx", no_argument, &options.simpleptx, 1},
        {"layout", required_argument, nullptr, OPT_LAYOUT},
        {"help", no_argument, &options.help, 1},
        {"version", no_argument, &options.version, 1},
        {"no-color-diagnostics", no_argument, &options.color, 0},
        {"hex", no_argument, &options.hex, 1},
        {"exhaustive", no_argument, &options.exhaustive, 1},
        {"all", no_argument, &options.exhaustive, 1},
        {"quiet", no_argument, &options.quiet, 1},
        {"succinct", no_argument, &options.succinct, 1},
        {"json", no_argument, &options.json, 1},
        {"experimental", no_argument, &options.experimental, 1},
        {0, 0, 0, 0}};

    auto nvlitmus_start_time = std::chrono::steady_clock::now();

    while (true) {
        int c = getopt_long(argc, argv, "Go:rvhqe", long_options, nullptr);
        if (c == -1) {
            break;
        }

        switch (c) {
        case 0:  // parsed long argument
            continue;
        case 'G':
            options.disable_nvcc_opts = 1;
            break;
        case OPT_LAYOUT:
            options.layout = optarg;
            break;
        case 'q':
            options.quiet = 1;
            break;
        case 'o':
            options.output_filename = optarg;
            break;
        case 'e':
            options.experimental = 1;
            break;
        case 'r':
            options.use_return_code = 1;
            break;
        case 'v':
            verbose_ += 1;
            break;
        case 'h':
            usage();
            opt_dump_return_code(options, return_code);
            break;
        case -1:
        case '?':
        default:
            usage();
            return_code = 1;
            out() << "Input Argument(s):\n";
            for (int i = 0; i < argc; ++i) {
                out() << "argv[" << i << "]: " << argv[i] << std::endl;
            }
            opt_dump_return_code(options, return_code);
            break;
        }
    }

    if (options.help) {
        usage();
        opt_dump_return_code(options, return_code);
    }
    if (options.version) {
        out() << "NVLitmus " << NVLITMUS_VERSION
              << ", commit hash: " << NVLITMUS_COMMIT_HASH << "\n"
              << "Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All "
                 "rights reserved.\n"
              << "Licensed under the Apache License, Version 2.0.\n";
        opt_dump_return_code(options, return_code);
    }

    // options are int, but everywhere else should use bool
    ASSERT_MSG(
        !(options.simpleptx && options.ptx),
        "Cannot use both --simpleptx and --ptx at the same time, pick one.");

    rubigi::color_ = options.color;
    rubigi::dump_init_ = options.dump_init == 1 || verbose_ > 2;
    rubigi::dump_parser_ = options.dump_parser == 1 || verbose_ > 1;
    rubigi::dump_analysis_ = options.dump_analysis == 1 || verbose_ > 1;
    rubigi::dump_checks_ = options.dump_checks == 1 || verbose_ > 0;
    rubigi::hex_ = options.hex;
    rubigi::exhaustive_ = options.exhaustive;
    rubigi::quiet_ = options.quiet;
    rubigi::succinct_ = options.succinct;
    rubigi::json_ = options.json;
    rubigi::simpleptx_ = options.simpleptx;
    rubigi::ptx_ = options.ptx;
    rubigi::cuda_ = !(options.ptx || options.simpleptx);
    rubigi::experimental_ = options.experimental;

    if (quiet_) {
        options.use_return_code = 1;
        verbose_ = 0;
    }
    if (succinct_) {
        verbose_ = 0;
    }

#ifdef NDEBUG
    if (options.dump_smtlib) {
        WARNING(
            "--dump-smtlib argument detected, only works with a Debug build. "
            "Recompile the code.");
    }
#endif

    // regardless of whether we set color_, do not print color if
    // the output is a file
    // if output is redirected using > or -o file.txt is provided
    if (!isatty(STDOUT_FILENO) || !options.output_filename.empty()) {
        rubigi::color_ = false;
    }

    bool argv_ok = optind < argc;
    if (!argv_ok) {
        return_code = 1;
        ASSERT_MSG(
            argv_ok,
            "No filename given, expected options and a filename:\nUsage: "
            "nvlitmus [options] <input filename>\nType nvlitmus -h for help.")
    }
    if (optind + 1 < argc) {
        // more than one input filename given
        return_code = 1;
        usage();
        opt_dump_return_code(options, return_code);
    }
    options.input_filename = argv[optind];

    if (!options.output_filename.empty()) {
        outfile_ = std::ofstream(options.output_filename, std::ofstream::out);
    }
    setup_out();
    const bool open_output_file =
        options.output_filename.empty() || outfile_.is_open();
    ASSERT_MSG(open_output_file,
               "Could not open output file " + options.output_filename);

    // do not need to display this every time
    if (verbose_ > 0) {
        out() << nvlitmus_devs << std::endl;
        out() << "Running: ";
        for (int i = 0; i < argc; ++i) {
            out() << argv[i] << " ";
        }
        out() << "\n\n";
    }

    std::shared_ptr<Program> program;
    std::string ptx_text;

    if (dump_parser_) {
        out() << "====Parsing Program====\n";
    }
    if (options.simpleptx) {
        const std::optional<std::string> input_text =
            readFile(options.input_filename);
        const bool open_file = input_text.has_value();
        ASSERT_MSG(open_file, "Could not open file " + options.input_filename);
        ptx_text = *input_text;

        auto parse_start_time = std::chrono::steady_clock::now();
        program = parsePTX(ptx_text, true, options.layout);
        auto parse_end_time = std::chrono::steady_clock::now();
        telemetry.push_data(Telemetry::Parser,
                            parse_end_time - parse_start_time);
    } else if (options.ptx) {
        const std::optional<std::string> input_text =
            readFile(options.input_filename);
        const bool open_file = input_text.has_value();
        ASSERT_MSG(open_file, "Could not open file " + options.input_filename);
        ptx_text = *input_text;

        auto parse_start_time = std::chrono::steady_clock::now();
        program = parsePTX(ptx_text, false, options.layout);
        auto parse_end_time = std::chrono::steady_clock::now();
        telemetry.push_data(Telemetry::Parser,
                            parse_end_time - parse_start_time);
    } else {
        // load cuda code in so we can lookup lines with asserts
        // for pretty printing
        if (!quiet_) {
            // no point reading the file in quiet/CI mode
            rubigi::cuda_code_ = loadCudaCodeFromFile(options.input_filename);
        }

        auto compile_start_time = std::chrono::steady_clock::now();
        std::string ptx_filename =
            ptx::ptxFromCUDA(options.input_filename, options.disable_nvcc_opts);
        auto compile_end_time = std::chrono::steady_clock::now();
        telemetry.push_data(Telemetry::Compiler,
                            compile_end_time - compile_start_time);

        const std::optional<std::string> input_text = readFile(ptx_filename);
        std::remove(ptx_filename.c_str());
        const bool open_file = input_text.has_value();
        ASSERT_MSG(open_file, "Could not open file " + ptx_filename);
        ptx_text = *input_text;

        if (verbose_ > 3 || options.dump_ptx) {
            out() << "PTX dump:\n" << ptx_text << "\n";
        }

        auto parse_start_time = std::chrono::steady_clock::now();
        program = parsePTX(ptx_text, false, options.layout);
        auto parse_end_time = std::chrono::steady_clock::now();
        telemetry.push_data(Telemetry::Parser,
                            parse_end_time - parse_start_time);
    }

    if (dump_parser_) {
        out() << "====Parsing Finished====\n\n";
    }

    if (dump_analysis_) {
        out() << "====Analysing Instruction Sequence====\n";
    }

    program->calculate();

    auto analysis_start_time = std::chrono::steady_clock::now();
    auto solver = std::make_shared<Solver>();
    ProgramToAxiomaticModel ptm(solver, program.get());
    ptm.init();
    ptm.execute(options.simpleptx);
    if (verbose_ > 2) {
        out() << ptm.axiomatic_model_->toString() << "\n";
    }

    AxiomaticModel* m = ptm.axiomatic_model_.get();
    m->analyze();
    if (m->memory_addresses_.empty()) {
        WARNING(
            "Program does not access memory - execution graphs will be empty!");
    }
    auto analysis_end_time = std::chrono::steady_clock::now();
    telemetry.push_data(Telemetry::Analysis,
                        analysis_end_time - analysis_start_time);
    if (dump_analysis_) {
        out() << "====Analysis Finished====\n\n";
    }

    if (m->queries_.empty()) {
        if (!options.simpleptx && !options.disable_nvcc_opts) {
            WARNING(
                "No user assert/permit statements in program (or assertions "
                "were optimized away by NVCC). Running sanity "
                "checks only (Add -G to disable NVCC optimizations).");
        } else {
            WARNING(
                "No user assert/permit statements in program. Running sanity "
                "checks only.");
        }
    }

    if (options.sanity) {
        if (verbose_ > 1) {
            out() << "====Running Sanity Checks====\n";
        }

        Query sanity_check("Program has at least one well-formed execution.",
                           solver->ctx_.bool_val(true), true, true, false);

        runQuery(program.get(), m, ptx_text, sanity_check, return_code, ptm);

#ifndef NDEBUG
        if (options.dump_smtlib) {
            std::string filename = "well-formed.smt2";
            std::string qname =
                "Program has at least one well-formed execution.";
            smtlib_to_file(filename, qname, m);
        }
#endif

        if (options.ptx6) {
            Query legal("Program is legal.",
                        m->ptx6Consistent() && ptm.exit_condition_, true, true,
                        false);
            runQuery(program.get(), m, ptx_text, legal, return_code, ptm);
#ifndef NDEBUG
            if (options.dump_smtlib) {
                smtlib_to_file("legal.smt2", "Program is legal.", m);
            }
#endif
            m->addFact(m->ptx6Consistent() && ptm.exit_condition_,
                       "consistent executions only");
        } else {
            run_legal_check(program.get(), m, ptx_text, return_code, ptm);
            m->addFact(m->ptxConsistent() && ptm.exit_condition_,
                       "consistent executions only");
        }

        run_remaining_sanity_checks(program.get(), m, ptx_text, return_code,
                                    ptm, options.race_check);

        if (!succinct_) {
            if (return_code == 0) {
                out() << PASS("All sanity checks succeeded.\n");
            } else {
                out() << FAIL("At least one sanity check failed.\n");
            }
        }
        if (verbose_ > 1) {
            out() << "====Finished Sanity Checks====\n\n";
        }
    } else {
        // Skip every sanity query, but keep the facts they would add so
        // user checks still see only consistent executions.
        if (options.ptx6) {
            m->addFact(m->ptx6Consistent() && ptm.exit_condition_,
                       "consistent executions only");
        } else {
            m->addFact(m->ptxConsistent() && ptm.exit_condition_,
                       "consistent executions only");
        }
    }

    if (options.user) {
        if (verbose_ > 1) {
            out() << "====Running User Checks====\n";
        }
        for (auto& group : m->queries_) {
            if (group.second.size() > 1) {
                runQueryGroup(program.get(), m, ptx_text, group.second,
                              return_code, ptm);
            } else {
                runQuery(program.get(), m, ptx_text, group.second[0],
                         return_code, ptm);
            }
        }
    }

    if (options.exhaustive || succinct_) {
        // add a query that prints everything.
        dump_state_ = true;
        z3::expr e = ptm.ctx().bool_val(true);
        out()
            << std::flush;  // flush prior asserts since this can produce lots
                            // of output and user shouldn't have to wait on that
        Query all("command line: print all outcomes.", e, false, true, false);
        char dummy_return_code =
            0;  // we don't care about the output of this run
        // temporarily silence solver errors - this run just prints
        // makes no judgement about good/bad outcomes, unlike asserts
        int tmp_v = verbose_;
        bool tmp_dump_checks = dump_checks_;
        verbose_ = 0;
        dump_checks_ = false;
        runQuery(program.get(), m, ptx_text, all, dummy_return_code, ptm, true);
#ifndef NDEBUG
        if (options.dump_smtlib) {
            std::string filename = "print-all-outcomes.smt2";
            std::string qname = "print all outcomes.";
            smtlib_to_file(filename, qname, m);
        }
#endif
        verbose_ = tmp_v;
        dump_checks_ = tmp_dump_checks;
    }

    if (succinct_) {
        // from now on this is all user-friendly stuff, not needed for
        // succinct mode
        quiet_ = true;
    }

    if (user_checks_fail && options.user && !quiet_) {
        out() << FAIL("At least one user check failed.\n");
    } else if (!m->queries_.empty() && options.user && !quiet_ &&
               !(return_code & UNKNOWN)) {
        out() << PASS("All user checks succeeded.\n");
    }
    if (verbose_ > 1) {
        out() << "====Finished User Checks====\n\n";
    }

    if (!options.user && !options.sanity) {
        WARNING(
            "Both sanity and user checks are disabled. Nothing has run! "
            "(remove '--disable-sanity-check/--dsc' or "
            "'--disable-user-check/--duc')");
    }

    if (verbose_ > 1) {
        out() << "====NVLitmus Warnings====\n";
    }
    dumpWarnings();
    if (verbose_ > 1) {
        out() << "====End Warnings====\n\n";
    }

    if (verbose_ > 1 || options.dump_timing == 1) {
        out() << "====Timing Information====" << std::endl;
        auto nvlitmus_end_time = std::chrono::steady_clock::now();
        std::chrono::duration<double> nvlitmus_duration(nvlitmus_end_time -
                                                        nvlitmus_start_time);
        out() << "Total execution time: " << nvlitmus_duration.count() << "s"
              << std::endl;
        telemetry.print_all(out(), nvlitmus_duration);
        out() << "====End Timing Information====" << std::endl << std::endl;
    }

    if (!quiet_) {
        out() << "Re-run with '-v' for more information.\n";
    }
    opt_dump_return_code(options, return_code);
} catch (const z3::exception& e) {
    if (std::string(e.msg()).find("memory") == std::string::npos) {
        RAISE("The solver failed: " << e.msg());
    }
    RAISE("Out of memory: " << e.msg());
}
