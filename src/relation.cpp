// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "relation.h"

#include <algorithm>
#include <map>
#include <set>

#include "graphviz.h"

namespace rubigi {

Bool booleanAtMostOne(const z3::expr_vector& values) {
    if (values.size() <= 1) return values.ctx().bool_val(true);
    Bool seen = values[0];
    z3::expr_vector constraints(values.ctx());
    for (unsigned i = 1; i < values.size(); ++i) {
        constraints.push_back(!(seen && values[i]));
        if (i + 1 < values.size()) seen = seen || values[i];
    }
    return z3::mk_and(constraints);
}

Bool booleanExactlyOne(const z3::expr_vector& values) {
    return z3::mk_or(values) && booleanAtMostOne(values);
}

void RelationalModel::addAtom(Atom a, Bool b) {
    ASSERT(!a.empty());
    atoms_.insert({a, b});
}

z3::expr RelationalModel::newBool() {
    return ctx().bool_const(
        (std::string("_b") + std::to_string(solver_->next_bool_++)).c_str());
}

std::size_t AtomsHash::operator()(const Atoms& t) const {
    std::size_t h = 0;
    for (auto& i : t) {
        // hash_combine formula from Boost.ContainerHash (BSL-1.0).
        h ^= std::hash<Atom>()(i) + 0x9E3779B97F4A7C15 + (h << 6) + (h >> 2);
    }
    return h;
}

bool AtomsHash::operator()(const Atoms& a, const Atoms& b) const {
    return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
}

z3::context& RelationBase::ctx() const {
    return model()->ctx();
}

void Relation::add(Atoms a, Bool b) {
    for (unsigned i = 0; i < arity(); i++) {
        model()->addAtom(a[i]);
    }

    for (unsigned i = 0; i < arity(); i++) {
        ASSERT_MSG(!a[i].empty(), "Arity mismatch");
    }
    for (unsigned i = arity(); i < MAX_RELATION_ARITY; i++) {
        ASSERT_MSG(a[i].empty(), "Arity mismatch");
    }

    b = b.simplify();
    if (b.is_false()) {
        return;
    }

    auto i = impl_->contents_.insert({a, b});
    if (!i.second) {
        i.first->second = (i.first->second || b).simplify();
    }
}

Singleton RelationBase::Iterator::operator*() const {
    return Singleton(model_, arity_, i_->first, i_->second);
}

void Relation::add(const RelationBase& r, Bool b) {
    for (auto& i : r.contents()) {
        add(i.first, i.second && b);
    }
}

void Relation::remove(Atom a) {
    /* Can't erase while iterating */
    std::vector<Atoms> to_erase;
    for (auto& i : contents()) {
        for (auto& j : i.first) {
            if (j == a) {
                to_erase.push_back(i.first);
                break;
            }
        }
    }

    for (auto& i : to_erase) {
        impl_->contents_.erase(i);
    }
}

Bool RelationBase::get(Atoms a) const {
    auto i = contents().find(a);
    if (i == contents().end()) {
        return ctx().bool_val(false);
    } else {
        return i->second;
    }
}

Relation RelationBase::solved(z3::model& m) {
    Relation r(model(), arity());
    for (auto& i : contents()) {
        if (m.eval(i.second, true).is_true()) {
            r.add(i.first);
        }
    }
    return r;
}

z3::expr RelationBase::checkBounds() const {
    if (impl_->bounds_.empty()) {
        return ctx().bool_val(true);
    }

    std::vector<RelationOrString> bounds;
    for (auto& i : impl_->bounds_) {
        bounds.push_back(model()->r(i));
    }

    Relation b = model()->cross(bounds);
    for (auto i : *this) {
        if (b.get(i.keys()).is_false()) {
            return ctx().bool_val(false);
        }
    }
    return ctx().bool_val(true);
}

Relation RelationBase::outOfBoundsSubset() const {
    ASSERT(!impl_->bounds_.empty());

    std::vector<RelationOrString> bounds;

    for (auto& i : impl_->bounds_) {
        bounds.push_back(model()->r(i));
    }

    return model()->difference(*this, model()->cross(bounds));
}

z3::expr Relation::checkBounds() const {
    z3::expr_vector v(ctx());
    v.push_back(RelationBase::checkBounds());

    for (auto& s : disjoint_sets_) {
        for (unsigned i = 0; i < s.size(); i++) {
            Relation a = model()->r(s[i]);
            for (unsigned j = 0; j < i; j++) {
                Relation b = model()->r(s[j]);
                v.push_back(model()->empty(model()->intersect(a, b)));
            }
        }
    }

    return z3::mk_and(v);
}

Relation RelationOrString::get(RelationalModel* model) {
    if (r_.has_value()) {
        bool model_mismatch = r_->model() == model || exhaustive_;
        ASSERT_MSG(model_mismatch,
                   "Internal error: the relation belongs to another model.");
        return Relation(*r_);
    } else {
        return model->r(s_);
    }
}

Relation::Relation(const RelationBase r) : RelationBase(r) {}

Relation::Relation(RelationalModel* model, std::string name, unsigned arity)
    : RelationBase(model, arity, name, {}) {
    if (!name.empty() &&
        model->relations_.find(name) == model->relations_.end()) {
        model->addRelation(name, *this);
        ASSERT(model->r(name).impl_ == impl_);
    }
}

Relation::Relation(RelationalModel* model, std::string name,
                   std::vector<std::string> bounds)
    : RelationBase(model, bounds.size(), name, bounds) {
    if (!name.empty()) {
        model->addRelation(name, *this);
        ASSERT(model->r(name).impl_ == impl_);
    }
}

Atom Singleton::key() const {
    ASSERT(arity() == 1);
    return keys()[0];
}

Atoms Singleton::keys() const {
    ASSERT(contents().size() == 1);
    for (auto& i : contents()) {
        return i.first;
    }
    UNREACHABLE("No keys in contents");
}

z3::expr Singleton::condition() const {
    ASSERT(contents().size() == 1);
    for (auto& i : contents()) {
        return i.second;
    }
    UNREACHABLE("No condition in contents");
}

std::string RelationBase::toString(bool question_marks) const {
    std::stringstream ss;
    ss << "{\n";
    for (auto& i : contents()) {
        ss << "  (" << i.first[0];
        for (unsigned j = 1; j < arity(); j++) {
            ss << ", " << i.first[j];
        }
        ss << "): ";

        Bool b = i.second.simplify();
        if (b.is_true()) {
            ss << "true\n";
        } else if (b.is_false()) {
            UNREACHABLE("Unable to turn relation to string");
        } else if (question_marks) {
            ss << "?\n";
        } else {
            ss << toOneLineString(i.second) << "\n";
        }
    }
    ss << "}\n";
    return ss.str();
}

Bool Relation::empty() const {
    Bool r = ctx().bool_val(true);
    for (auto& i : contents()) {
        r = r && !i.second;
    }
    return r.simplify();
}

Relation RelationalModel::addRelation(std::string name, RelationOrString r) {
    auto i = relations_.insert({name, r.get(this)});
    ASSERT_MSG(i.second, "Duplicate relation " + name);
    return i.first->second;
}

Relation RelationalModel::r(std::string name) {
    bool inv = false;
    char op = 0;
    std::string current;

    std::optional<Relation> v;

    for (auto c : name + " ") {
        if (c == ' ') {
            if (!current.empty()) {
                auto i = relations_.find(current);
                ASSERT_MSG(i != relations_.end(),
                           "Unknown relation " + current);
                Relation z = i->second;

                if (inv) {
                    z = invert(z);
                    inv = false;
                }

                switch (op) {
                case 0:
                    v = z;
                    break;
                case '+':
                    ASSERT(v.has_value());
                    v = union_(*v, z);
                    break;
                case '-':
                    ASSERT(v.has_value());
                    v = difference(*v, z);
                    break;
                case '*':
                    ASSERT(v.has_value());
                    v = cross(*v, z);
                    break;
                case '&':
                    ASSERT(v.has_value());
                    v = intersect(*v, z);
                    break;
                default:
                    UNREACHABLE("Unknown relation operator " +
                                quote(std::to_string(op)) + " in relation " +
                                quote(name));
                }
                op = 0;
                current.clear();
            }
            continue;
        } else if (isalnum(c) || c == '_') {
            current += c;
        } else if (c == '~') {
            ASSERT(current.empty());
            ASSERT(!inv);
            inv = true;
        } else if (c == '+' || c == '-' || c == '*' || c == '&') {
            ASSERT(op == 0);
            op = c;
        } else if (c == '[') {
            ASSERT(op == 0);
            op = c;
        } else if (c == ']') {
            ASSERT(op == '[');
            ASSERT(!current.empty());
            ASSERT(!v.has_value());
            v = r(current);
            v = iden(*v);
            current.clear();
            op = 0;
        } else {
            ASSERT_MSG(false, "Unknown character " + c);
        }
    }

    ASSERT(op == 0 && !inv && current.empty());
    ASSERT(v.has_value());
    return *v;
}

Attribute& RelationalModel::addAttribute(std::string name) {
    auto i = attributes_.insert({name, {}});
    ASSERT_MSG(i.second, "Duplicate attribute " + name);
    return i.first->second;
}

Attribute& RelationalModel::attr(std::string name) {
    auto i = attributes_.find(name);
    ASSERT_MSG(i != attributes_.end(), "Unknown attribute " + name);
    return i->second;
}

z3::expr RelationalModel::attr(std::string name, Singleton s) {
    Attribute& a = attr(name);
    auto i = a.find(s.key());
    ASSERT_MSG(i != a.end(),
               "Could not find key " + s.key() + " in attribute " + name);
    return i->second;
}

Relation RelationalModel::cross(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    if (a.arity() != 1 || b.arity() != 1) {
        UNIMPLEMENTED("Cross product for non-arity-1 relation(s)");
    }

    Relation r(this, a.arity() + b.arity());
    for (auto& i : a.contents()) {
        for (auto& j : b.contents()) {
            Atoms t = {i.first[0], j.first[0]};
            r.add(t, i.second && j.second);
        }
    }
    return r;
}

Relation RelationalModel::cross(std::vector<RelationOrString> v) {
    ASSERT(v.size() >= 1);
    Relation r = v[0].get(this);
    for (unsigned i = 1; i < v.size(); i++) {
        r = cross(r, v[i]);
    }
    return r;
}

Relation RelationalModel::difference(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    ASSERT(a.arity() == b.arity());

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add(i.first, i.second && !b.get(i.first));
    }
    return r;
}

Relation RelationalModel::difference(std::vector<RelationOrString> v) {
    ASSERT(v.size() >= 2);
    Relation r = v[0].get(this);
    for (unsigned i = 1; i < v.size(); i++) {
        r = difference(r, v[i]);
    }
    return r;
}

Bool RelationalModel::disjoint(std::vector<RelationOrString> v) {
    ASSERT(!v.empty());
    z3::expr_vector r(v[0].get(this).ctx());

    for (unsigned i = 0; i < v.size(); i++) {
        for (unsigned j = 0; j < i; j++) {
            r.push_back(empty(intersect(v[i], v[j])));
        }
    }
    return z3::mk_and(r).simplify();
}

Relation RelationalModel::domain(RelationOrString rdom, RelationOrString ra) {
    Relation dom = rdom.get(this);
    Relation a = ra.get(this);

    ASSERT(dom.arity() == 1);

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add(i.first, i.second && dom.get(i.first[0]));
    }
    return r;
}

Relation RelationalModel::domain_range(RelationOrString rdom,
                                       RelationOrString ra,
                                       RelationOrString rrng) {
    Relation dom = rdom.get(this);
    Relation a = ra.get(this);
    Relation rng = rrng.get(this);

    ASSERT(dom.arity() == 1);
    ASSERT(rng.arity() == 1);

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add(i.first, i.second && dom.get(i.first[0]) &&
                           rng.get(i.first[a.arity() - 1]));
    }
    return r;
}

Bool RelationalModel::equal(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    ASSERT(a.arity() == b.arity());

    return (in(a, b) && in(b, a)).simplify();
}

Relation RelationalModel::iden() {
    Relation r(this, 2);
    for (auto& i : atoms_) {
        Atoms t;
        t[0] = i.first;
        t[1] = i.first;
        r.add(t, i.second);
    }
    return r;
}

Relation RelationalModel::iden(RelationOrString ra) {
    Relation a = ra.get(this);

    ASSERT(a.arity() == 1);

    Relation r(this, 2);
    for (auto& i : a.contents()) {
        Atoms t;
        t[0] = i.first[0];
        t[1] = i.first[0];
        r.add(t, i.second);
    }
    return r;
}

Relation RelationalModel::intersect(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    ASSERT(a.arity() == b.arity());

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add(i.first, i.second && b.get(i.first));
    }
    return r;
}

Relation RelationalModel::intersect(std::vector<RelationOrString> v) {
    ASSERT(!v.empty());

    Relation r = v[0].get(this);
    for (unsigned i = 1; i < v.size(); i++) {
        r = intersect(r, v[i]);
    }
    return r;
}

Relation RelationalModel::invert(RelationOrString ra) {
    Relation a = ra.get(this);

    ASSERT(a.arity() == 2);

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add({i.first[1], i.first[0]}, i.second);
    }
    return r;
}

Relation RelationalModel::joinSymbolic(RelationOrString ra,
                                       RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    std::unordered_map<
        Atom, std::vector<std::pair<Atoms, std::reference_wrapper<const Bool>>>>
        b_index;
    for (auto& j : b.contents()) {
        b_index[j.first[0]].push_back({j.first, std::cref(j.second)});
    }

    // Track which output pairs are unconditionally true (no Z3 work needed)
    std::set<Atoms> unconditional;
    std::map<Atoms, z3::expr_vector> m;

    for (auto& i : a.contents()) {
        const Atom& join_key = i.first[a.arity() - 1];
        auto it = b_index.find(join_key);
        if (it == b_index.end()) continue;

        for (auto& [jk, jcond] : it->second) {
            Atoms t;
            if (a.arity() == 1 && b.arity() == 2) {
                t[0] = jk[1];
            } else if (a.arity() == 2 && b.arity() == 1) {
                t[0] = i.first[0];
            } else if (a.arity() == 2 && b.arity() == 2) {
                t[0] = i.first[0];
                t[1] = jk[1];
            } else {
                UNIMPLEMENTED("join for arities " + std::to_string(a.arity()) +
                              " " + std::to_string(b.arity()));
            }

            if (unconditional.count(t)) continue;

            if (i.second.is_true() && jcond.get().is_true()) {
                unconditional.insert(t);
                m.erase(t);
                continue;
            }

            auto p = m.insert({t, z3::expr_vector(a.ctx())}).first;
            if (i.second.is_true()) {
                p->second.push_back(jcond);
            } else if (jcond.get().is_true()) {
                p->second.push_back(i.second);
            } else {
                p->second.push_back(i.second && jcond);
            }
        }
    }

    Relation r(a.model(), a.arity() + b.arity() - 2);
    for (auto& t : unconditional) {
        r.add(t);
    }
    for (auto& i : m) {
        z3::expr e = z3::mk_or(i.second).simplify();
        if (e.is_true()) {
            r.add(i.first);
        } else {
            Bool x = a.model()->newBool();
            r.add(i.first, x);
            a.model()->solver_->solver_.add(x == e);
        }
    }

    return r;
}

Relation RelationalModel::joinDirect(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    Relation r(a.model(), a.arity() + b.arity() - 2);
    for (auto& i : a.contents()) {
        for (auto& j : b.contents()) {
            if (i.first[a.arity() - 1] != j.first[0]) {
                continue;
            }

            Atoms t;
            if (a.arity() == 1 && b.arity() == 2) {
                t[0] = j.first[1];
            } else if (a.arity() == 2 && b.arity() == 1) {
                t[0] = i.first[0];
            } else if (a.arity() == 2 && b.arity() == 2) {
                t[0] = i.first[0];
                t[1] = j.first[1];
            } else {
                UNIMPLEMENTED("join for arity > 2");
            }

            r.add(t, i.second && j.second);
        }
    }
    return r;
}

Relation RelationalModel::join(RelationOrString ra, RelationOrString rb) {
    return joinSymbolic(ra, rb);
}

Relation RelationalModel::join(std::vector<RelationOrString> v) {
    ASSERT(!v.empty());

    Relation r = v[0].get(this);
    for (unsigned i = 1; i < v.size(); i++) {
        r = join(r, v[i]);
    }
    return r;
}

Relation RelationalModel::optional(RelationOrString ra) {
    Relation a = ra.get(this);
    return union_(a, iden());
}

Relation RelationalModel::range(RelationOrString ra, RelationOrString rrng) {
    Relation a = ra.get(this);
    Relation rng = rrng.get(this);

    ASSERT(rng.arity() == 1);

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add(i.first, i.second & rng.get(i.first[a.arity() - 1]));
    }
    return r;
}

Relation RelationalModel::rtc(RelationOrString ra) {
    return optional(tc(ra));
}

Relation RelationalModel::subset(RelationOrString ra) {
    Relation a = ra.get(this);

    Relation r(this, a.arity());

    for (auto& i : a.contents()) {
        Bool b = a.model()->newBool();
        solver_->addFact(z3::implies(b, i.second),
                         b.to_string() + " subset of " + i.second.to_string());
        r.add(i.first, b);
    }
    return r;
}

// Transitive closure using Warshall's algorithm.
// Complexity: O(|events|^3) Bool variables in the worst case.
//
// For each event k (in arbitrary order), we ask whether k connects i to j:
//     path(i,j) = path(i,j) | (path(i,k) & path(k,j))
// After processing k, path(i,j) covers all paths from i to j whose
// intermediate events are among the ones processed so far.
// We create a fresh path(i,j) for each k and thus the O(|events|^3).
Relation RelationalModel::tc(RelationOrString ra) {
    Relation a = ra.get(this);

    ASSERT(a.arity() == 2);

    std::set<Atom> events;
    std::unordered_map<Atom, std::unordered_map<Atom, Bool>> path;
    for (auto& [edge, cond] : a.contents()) {
        if (cond.is_false()) continue;
        const Atom& i = edge[0];
        const Atom& j = edge[1];
        events.insert(i);
        events.insert(j);
        path[i].insert({j, cond});
    }

    for (const Atom& k : events) {
        // k_incoming holds (i, path(i,k)) and k_outgoing holds (j, path(k,j)).
        // path is indexed by source, so k_outgoing is the row path[k], while
        // k_incoming has to be collected from the rows of all events. Both
        // are rebuilt for each k from the current path, as copies rather than
        // references into path since the updates below may modify path[k] and
        // path[i][k] (when i == k or j == k) while we are iterating over them.
        std::vector<std::pair<Atom, Bool>> k_incoming;
        for (const Atom& i : events) {
            auto ik = path[i].find(k);
            if (ik != path[i].end()) k_incoming.push_back({i, ik->second});
        }
        std::vector<std::pair<Atom, Bool>> k_outgoing(path[k].begin(),
                                                      path[k].end());
        for (auto& [i, cik] : k_incoming) {
            for (auto& [j, ckj] : k_outgoing) {
                auto cur = path[i].find(j);
                Bool val = cik && ckj;
                if (cur != path[i].end()) {
                    // Already known to be connected, nothing to improve.
                    if (cur->second.is_true()) continue;
                    val = cur->second || val;
                }
                Bool path_i_j_after_processing_k = newBool();
                solver_->solver_.add(path_i_j_after_processing_k == val);
                path[i].insert_or_assign(j, path_i_j_after_processing_k);
            }
        }
    }

    Relation tc_a(this, 2);
    for (auto& [i, row] : path) {
        for (auto& [j, c] : row) {
            tc_a.add(Atoms{i, j}, c);
        }
    }
    return tc_a;
}

Relation RelationalModel::union_(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);

    ASSERT(a.arity() == b.arity());

    Relation r(this, a.arity());
    for (auto& i : a.contents()) {
        r.add(i.first, i.second);
    }
    for (auto& i : b.contents()) {
        r.add(i.first, i.second);
    }
    return r;
}

Relation RelationalModel::union_(std::vector<RelationOrString> v) {
    ASSERT(!v.empty());

    Relation r = v[0].get(this);
    for (unsigned i = 1; i < v.size(); i++) {
        r = union_(r, v[i]);
    }
    return r;
}

Bool RelationalModel::acyclic(RelationOrString ra) {
    // Rank-based encoding: each event gets a rank, and every edge adds the
    // constraint R(a,b) => rank(a) < rank(b). These constraints are
    // satisfiable only if R is acyclic (and any acyclic R has such a ranking).
    // Complexity: O(|R|).
    //
    // The returned Bool only implies acyclicity, so it must be used in
    // positive polarity (asserted/conjoined), never negated.

    Relation a = ra.get(this);
    ASSERT(a.arity() == 2);

    std::set<Atom> events;
    for (auto& [edge, cond] : a.contents()) {
        if (cond.is_false()) continue;
        events.insert(edge[0]);
        events.insert(edge[1]);
    }
    if (events.empty()) {
        return ctx().bool_val(true);
    }

    // The smallest number of bits that can give every event a distinct rank,
    // i.e. 2^width >= |events|.
    unsigned width = 1;
    while ((1ULL << width) < events.size()) width++;

    Bool check_acyclic_a = newBool();
    std::unordered_map<Atom, z3::expr> rank;
    auto rankOf = [&](const Atom& x) -> z3::expr {
        auto it = rank.find(x);
        if (it != rank.end()) return it->second;
        z3::expr r = ctx().bv_const(
            ("rank_" + check_acyclic_a.to_string() + "_" + x).c_str(), width);
        rank.insert({x, r});
        return r;
    };

    for (auto& i : a.contents()) {
        const Bool& c = i.second;
        if (c.is_false()) continue;
        const Atom& u = i.first[0];
        const Atom& v = i.first[1];
        z3::expr edge =
            (u == v) ? ctx().bool_val(false) : z3::ult(rankOf(u), rankOf(v));
        solver_->solver_.add(
            z3::implies(check_acyclic_a, z3::implies(c, edge)));
    }
    return check_acyclic_a;
}

Bool RelationalModel::cyclic(RelationOrString ra) {
    // Guess a non-empty set S of events such that every event in S has an
    // edge to an event in S. Following such edges never leaves S, which is
    // finite, so it must reach an event twice: R has a cycle. Conversely, the
    // events of any cycle form such a set. Only events with outgoing edges can
    // be in S.
    // Complexity: O(|R|).
    //
    // The returned Bool only implies a cycle, so it must be used in positive
    // polarity (asserted/conjoined), never negated.

    Relation a = ra.get(this);
    ASSERT(a.arity() == 2);

    std::map<Atom, std::vector<std::pair<Atom, Bool>>> successors;
    for (auto& [edge, cond] : a.contents()) {
        if (cond.is_false()) continue;
        successors[edge[0]].push_back({edge[1], cond});
    }
    if (successors.empty()) {
        return ctx().bool_val(false);
    }

    Bool guess_cycle = newBool();
    std::map<Atom, z3::expr> in_cycle;
    for (auto& [e, _] : successors) {
        in_cycle.insert(
            {e,
             ctx().bool_const(
                 ("in_cycle_" + guess_cycle.to_string() + "_" + e).c_str())});
    }

    z3::expr_vector non_empty(ctx());
    for (auto& [e, edges] : successors) {
        std::sort(edges.begin(), edges.end(), [](const auto& x, const auto& y) {
            return x.first < y.first;
        });
        z3::expr_vector next(ctx());
        for (auto& [f, cond] : edges) {
            auto it = in_cycle.find(f);
            if (it != in_cycle.end()) next.push_back(cond && it->second);
        }
        const z3::expr& in_e = in_cycle.at(e);
        solver_->solver_.add(z3::implies(guess_cycle && in_e, z3::mk_or(next)));
        non_empty.push_back(in_e);
    }
    solver_->solver_.add(z3::implies(guess_cycle, z3::mk_or(non_empty)));
    return guess_cycle;
}

Bool RelationalModel::atLeastOne(RelationOrString ra) {
    Relation a = ra.get(this);
    z3::expr_vector v(a.ctx());
    for (auto& i : a.contents()) {
        v.push_back(i.second);
    }
    if (v.empty()) {
        return a.ctx().bool_val(false);
    }
    return z3::mk_or(v);
}

Bool RelationalModel::atMostOne(RelationOrString ra) {
    Relation a = ra.get(this);
    z3::expr_vector v(a.ctx());
    for (auto& i : a.contents()) {
        v.push_back(i.second);
    }
    if (v.empty()) {
        return a.ctx().bool_val(true);
    }
    return booleanAtMostOne(v);
}

Bool RelationalModel::exactlyOne(RelationOrString ra) {
    Relation a = ra.get(this);
    z3::expr_vector v(a.ctx());
    for (auto& i : a.contents()) {
        v.push_back(i.second);
    }
    if (v.empty()) {
        return a.ctx().bool_val(false);
    }
    return booleanExactlyOne(v);
}

Bool RelationalModel::in(RelationOrString ra, RelationOrString rb) {
    Relation a = ra.get(this);
    Relation b = rb.get(this);
    ASSERT(a.model() == b.model());
    ASSERT(a.arity() == b.arity());
    z3::expr_vector v(a.ctx());
    for (auto& i : a.contents()) {
        v.push_back(z3::implies(i.second, b.get(i.first)));
    }
    return z3::mk_and(v);
}

Bool RelationalModel::isTree(RelationOrString nodes, RelationOrString edges) {
    Relation tc_edges = tc(edges);
    Relation rtc_edges = optional(tc_edges);
    return irreflexive(tc_edges) &&
           in(cross(nodes, nodes), join(invert(rtc_edges), rtc_edges));
}

Bool RelationalModel::irreflexive(RelationOrString ra) {
    Relation a = ra.get(this);
    return empty(intersect(a, iden()));
}

Bool RelationalModel::transitive(RelationOrString ra) {
    Relation a = ra.get(this);
    return in(join(a, a), a);
}

Bool RelationalModel::empty(RelationOrString ra) {
    Relation a = ra.get(this);
    z3::expr_vector v(a.ctx());
    for (auto& i : a.contents()) {
        v.push_back(i.second);
    }
    return !z3::mk_or(v);
}

void Relation::subdivide(std::vector<std::string> names) {
    ASSERT(!impl_->name_.empty());
    for (auto& i : names) {
        Relation(model(), i, {impl_->name_});
    }
    disjoint_sets_.push_back(names);
}

Bool RelationalModel::forAll(RelationOrString a,
                             std::function<Bool(Singleton)> f) {
    z3::expr_vector v(ctx());
    for (Singleton i : a.get(this)) {
        v.push_back(z3::implies(i.condition(), f(i)));
    }
    return z3::mk_and(v);
}

Relation RelationalModel::filter(RelationOrString a,
                                 std::function<Bool(Singleton)> f) {
    Relation ra = a.get(this);
    Relation r(this, ra.arity());

    for (Singleton i : ra) {
        r.add(i, f(i));
    }
    return r;
}

void RelationalModel::checkBounds() {
    for (auto& i : relations_) {
        ASSERT_MSG(i.second.checkBounds().simplify().is_true(),
                   "Relation " + quote(i.first) + " may be out of bounds: " +
                       i.second.outOfBoundsSubset().toString());
    }
}

std::string RelationalModel::toString(bool question_marks) const {
    std::stringstream s;
    // Name order, not hash order, so the output is the same on every platform.
    for (auto& i : std::map<std::string, Relation>(relations_.begin(),
                                                   relations_.end())) {
        s << i.first << ": " << i.second.toString(question_marks) << "\n";
    }
    for (auto& i : std::map<std::string, Attribute>(attributes_.begin(),
                                                    attributes_.end())) {
        s << i.first << ": {\n";
        for (auto& j : std::map<std::string, z3::expr>(i.second.begin(),
                                                       i.second.end())) {
            s << "  " << j.first << ": " << toOneLineString(j.second) << "\n";
        }
        s << "}\n";
    }
    return s.str();
}

std::string RelationalModel::relationsHTML() const {
    std::stringstream s;
    for (auto& i : relations_) {
        s << "<details><summary>" << i.first << "</summary><p>\n";
        s << "  <table>\n";
        for (auto j : i.second) {
            ASSERT(j.condition().is_true() || exhaustive_);
            s << "    <tr>\n";
            for (unsigned n = 0; n < j.arity(); n++) {
                s << "      <td>" << j.keys().at(n) << "</td>\n";
            }
            s << "    </tr>\n";
        }
        s << "  </table>\n</p></details>\n";
    }
    return s.str();
}

std::shared_ptr<RelationalModel> RelationalModel::solved(z3::model solution) {
    auto m = std::make_shared<RelationalModel>(*this);
    solved(m.get(), solution);
    return m;
}

void RelationalModel::solved(RelationalModel* m, z3::model solution) {
    m->relations_.clear();
    for (auto& i : relations_) {
        // The same as i.second.solved(), except redone using `m` as the model
        // instead of `this`
        Relation r(m, i.second.arity());
        for (Singleton j : i.second) {
            r.add(j.keys(), solution.eval(j.condition(), true));
        }
        m->addRelation(i.first, r);
    }
    m->attributes_.clear();
    for (auto& i : attributes_) {
        Attribute& a = m->addAttribute(i.first);
        for (auto& j : i.second) {
            a.insert({j.first, solution.eval(j.second, true)});
        }
    }
}

void RelationalModel::labelNodes(GVGraph& g, std::set<std::string> nodes,
                                 std::set<std::string> exceptions) {
    for (auto& i : relations_) {
        if (i.second.arity() != 1) {
            continue;
        }
        if (!nodes.empty() && nodes.find(i.first) == nodes.end()) {
            continue;
        }
        if (exceptions.find(i.first) != exceptions.end()) {
            continue;
        }
        g.labelNodes(i.second, i.first);
    }
}

void RelationalModel::labelEdges(GVGraph& g, std::vector<std::string> edges,
                                 std::string color, bool constraint) {
    for (auto& i : edges) {
        g.labelEdges(r(i), i, color, constraint);
    }
}

void RelationalModel::labelAttrs(GVGraph& g, std::string nodes,
                                 std::vector<std::string> attrs) {
    for (auto& a : attrs) {
        g.labelNodes(r(a), a);
    }
}

}  // namespace rubigi
