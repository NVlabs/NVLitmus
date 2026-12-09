// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <optional>
#include <set>

#include "common.h"
#include "solver.h"

namespace rubigi {

#define MAX_RELATION_ARITY 2
typedef std::string Atom;
typedef std::array<Atom, MAX_RELATION_ARITY> Atoms;
typedef z3::expr Bool;

Bool booleanAtMostOne(const z3::expr_vector& values);
Bool booleanExactlyOne(const z3::expr_vector& values);

class RelationalModel;
class Relation;
class GVGraph;
class Singleton;

struct AtomsHash {
  public:
    AtomsHash() {}

    std::size_t operator()(const Atoms& t) const;
    bool operator()(const Atoms& a, const Atoms& b) const;
};

/**
 * At a high level, a Relation is a map where keys are tuples of Atoms
 * (represented as strings) and values are boolean expressions (represented as
 * z3::expr) indicating whether the element is indeed contained in the Relation.
 * Each tuple must have the same size, called the _arity_ of the Relation. Each
 * tuple of Atoms must have the same size, called the _arity_.
 *
 * RelationBase captures this baseline functionality, and then Relation and
 * Singleton further extend it.
 */
class RelationBase {
  protected:
    // Hidden behind a shared_ptr, so that we can just pass Relation around
    struct Impl {
        Impl(RelationalModel* model, unsigned arity, std::string name,
             std::vector<std::string> bounds)
            : model_(model), arity_(arity), name_(name), bounds_(bounds) {
            ASSERT(arity > 0 && arity <= MAX_RELATION_ARITY);
            ASSERT(bounds_.empty() || bounds_.size() == arity);
        }

        RelationalModel* model_;
        const unsigned arity_;
        std::string name_;
        std::unordered_map<Atoms, Bool, AtomsHash> contents_;
        std::vector<std::string> bounds_;
    };
    std::shared_ptr<Impl> impl_;

    friend class RelationalModel;
    friend class Relation;

    /**
     * Return a const reference to the underlying map from Atoms to Bool
     */
    inline const std::unordered_map<Atoms, Bool, AtomsHash>& contents() const {
        return impl_->contents_;
    }

  public:
    RelationBase(RelationalModel* model, unsigned arity, std::string name,
                 std::vector<std::string> bounds)
        : impl_(std::make_shared<Impl>(model, arity, name, bounds)) {}

    z3::context& ctx() const;
    inline RelationalModel* model() const {
        return impl_->model_;
    }
    inline unsigned arity() const {
        return impl_->arity_;
    }

    Bool get(Atoms a) const;
    inline Bool get(Atom a) const {
        return get(Atoms{a});
    }

    /**
     * Return a copy of this Relation in which the boolean conditions of all
     * elements are concretely evaluated according to the provided solution.
     */
    Relation solved(z3::model& solution);

    /**
     * If bounds were passed into the constructor, check that the current
     * contents fit inside those bounds
     */
    z3::expr checkBounds() const;
    /**
     * Return the subset of the current Relation contents that are out of
     * bounds.  (This should always be empty, but it can be helpful to print
     * this when debugging code that doesn't work as expected.)
     */
    Relation outOfBoundsSubset() const;

    class Iterator {
      public:
        Iterator(RelationalModel* m, unsigned arity,
                 std::unordered_map<Atoms, Bool, AtomsHash>::const_iterator i)
            : model_(m), arity_(arity), i_(i) {}

        Singleton operator*() const;

        bool operator==(const Iterator& other) {
            return i_ == other.i_;
        }

        bool operator!=(const Iterator& other) {
            return i_ != other.i_;
        }

        Iterator& operator++() {
            i_++;
            return *this;
        }

      private:
        RelationalModel* model_;
        unsigned arity_;
        std::unordered_map<Atoms, Bool, AtomsHash>::const_iterator i_;
    };

    Iterator begin() const {
        return Iterator(model(), arity(), impl_->contents_.begin());
    }
    Iterator end() const {
        return Iterator(model(), arity(), impl_->contents_.end());
    }

    std::string toString(bool question_marks = false) const;
};

/**
 * A special subclass of RelationBase that has exactly one element.  Used when
 * iterating over a RelationBase.
 *
 * The main benefit of the Singleton subclass is that it provides the key() and
 * condition() methods.
 */
class Singleton : public RelationBase {
  public:
    Singleton(RelationalModel* model, unsigned arity, Atoms keys,
              z3::expr condition)
        : RelationBase(model, arity, "", {}) {
        impl_->contents_.insert({keys, condition});
    }

    /* Return the name of the one Atom in the Singleton.  `this` must have
     * arity 1.
     */
    Atom key() const;

    /* Return the names of the Atoms in the one element in the Singleton. `this`
     * can have any arity.
     */
    Atoms keys() const;

    /* Return the boolean expression indicating whether this element is present
     * in the Relation.
     */
    Bool condition() const;
};

/**
 * A modifiable Relation.  This is the form that will be used most of the time.
 */
class Relation : public RelationBase {
  public:
    Relation(const RelationBase r);

    Relation(RelationalModel* model, std::string name, unsigned arity);
    Relation(RelationalModel* model, unsigned arity)
        : Relation(model, "", arity) {}
    Relation(RelationalModel* model, std::string name,
             std::vector<std::string> bounds);

    void add(Atoms a, Bool b);
    inline void add(Atoms a) {
        add(a, ctx().bool_val(true));
    }
    inline void add(Atom a, Bool b) {
        add(Atoms{a}, b);
    }
    inline void add(Atom a) {
        add(Atoms{a}, ctx().bool_val(true));
    }

    void add(const RelationBase& r, Bool b);
    inline void add(const RelationBase& r) {
        add(r, ctx().bool_val(true));
    }

    void remove(Atom a);

    Bool empty() const;

    /**
     * Subdivide `this` into a set of disjoint child Relations with the
     * specified names
     */
    void subdivide(std::vector<std::string> names);

    /**
     * If bounds were passed into the constructor, check that the current
     * contents fit inside those bounds
     */
    z3::expr checkBounds() const;

  private:
    std::vector<std::vector<std::string>> disjoint_sets_;
};

/**
 * An Attribute assigns a z3::expr to one or more Atoms.  These assignments are
 * unconditional; pair them with a Relation if a condition is needed.
 */
typedef std::unordered_map<std::string, z3::expr> Attribute;

/**
 * A sort of union type (sum type) that allows passing either a RelationBase
 * or a DSL string (see RelationalModel::r()) to operations on Relations within
 * a RelationalModel
 */
struct RelationOrString {
    RelationOrString(RelationBase r) : r_(r) {}
    RelationOrString(std::string s) : s_(s) {}
    RelationOrString(const char* s) : s_(s) {}
    Relation get(RelationalModel* model);
    std::optional<RelationBase> r_;
    std::string s_;
};

/**
 * A RelationalModel holds a set of Relations and Attributes, and provides the
 * methods for manipulating Relations
 */
class RelationalModel {
  public:
    RelationalModel(std::shared_ptr<Solver> solver) : solver_(solver) {}

    z3::context& ctx() {
        return solver_->ctx_;
    }

    void addAtom(Atom a, Bool b);
    inline void addAtom(Atom a) {
        addAtom(a, ctx().bool_val(true));
    }

    z3::expr newBool();

    void addFact(z3::expr f, std::string name = "") {
        solver_->addFact(f, name);
    }

    Relation addRelation(std::string name, RelationOrString r);

    /**
     * Evaluate a string written in a mini proto-DSL used for relational
     * expressions:
     *
     * | <name> | Named relation          |
     * | a + b  | Union                   |
     * | a - b  | Difference              |
     * | a & b  | Intersection            |
     * | a * b  | Cross product           |
     * | ~a     | Invert                  |
     * | [a]    | Identity mapping on 'a' |
     *
     * There are no strict precedence rules, so don't get too tricky :)
     */
    Relation r(std::string name);

    Attribute& addAttribute(std::string name);
    Attribute& attr(std::string name);
    z3::expr attr(std::string name, Singleton s);

    void checkBounds();
    std::string toString(bool question_marks = false) const;
    std::string relationsHTML() const;

    // Create a copy of `this` in which all relations are replaced with concrete
    // counterparts from the provided solution
    std::shared_ptr<RelationalModel> solved(z3::model solution);
    // Like above, except allow passing in a pointer to the model to modify.
    // Useful when subclassing RelationalModel (so that the generic version
    // can't itself properly make a copy)
    void solved(RelationalModel* m, z3::model solution);

    Relation cross(RelationOrString a, RelationOrString b);
    Relation cross(std::vector<RelationOrString> v);
    Relation difference(RelationOrString a, RelationOrString b);
    Relation difference(std::vector<RelationOrString> v);
    Relation domain(RelationOrString dom, RelationOrString a);
    Relation domain_range(RelationOrString dom, RelationOrString a,
                          RelationOrString rng);
    Relation iden(RelationOrString a);
    Relation iden();
    Relation intersect(RelationOrString a, RelationOrString b);
    Relation intersect(std::vector<RelationOrString> v);
    Relation invert(RelationOrString a);
    Relation join(RelationOrString a, RelationOrString b);
    Relation join(std::vector<RelationOrString> v);
    Relation optional(RelationOrString a);
    Relation range(RelationOrString a, RelationOrString rng);
    Relation rtc(RelationOrString a);
    Relation subset(RelationOrString a);
    Relation tc(RelationOrString a);
    Relation union_(RelationOrString a, RelationOrString b);
    Relation union_(std::vector<RelationOrString> v);

    Relation filter(RelationOrString a, std::function<Bool(Singleton)> f);

    // acyclic() and cyclic() return a Bool that only implies the property, so
    // they are sound only in positive polarity: asserted or conjoined, never
    // negated. To state that a relation has a cycle, use cyclic() and not the
    // negation of acyclic().
    Bool acyclic(RelationOrString a);
    Bool cyclic(RelationOrString a);
    Bool atLeastOne(RelationOrString a);
    Bool atMostOne(RelationOrString a);
    Bool disjoint(std::vector<RelationOrString> v);
    Bool equal(RelationOrString a, RelationOrString b);
    Bool exactlyOne(RelationOrString a);
    Bool in(RelationOrString a, RelationOrString b);
    Bool irreflexive(RelationOrString a);
    Bool isTree(RelationOrString nodes, RelationOrString edges);
    Bool transitive(RelationOrString a);
    Bool empty(RelationOrString a);

    Bool forAll(RelationOrString a, std::function<Bool(Singleton)> f);

    std::shared_ptr<Solver> solver_;
    std::unordered_map<std::string, Relation> relations_;
    std::unordered_map<std::string, Attribute> attributes_;
    std::unordered_map<std::string, std::string> labels_;

    // we group queries by their unique name
    // base case: one query has one name e.g an assert in code
    //  e.g. in d0_b0_t0() { [...]; assert(x == 1); [...] }
    // group case: one name describes multiple queries:
    //  1) e.g. permit a=1|2|3 is [permit a==1;permit a==2; permit a==3]
    //  2) e.g. the same assert/permit reached by several threads
    std::map<std::string, std::vector<Query>> queries_;

    void labelNodes(GVGraph& g, std::set<std::string> nodes = {},
                    std::set<std::string> exceptions = {});
    void labelEdges(GVGraph& g, std::vector<std::string> edges,
                    std::string color = "", bool constraint = false);
    void labelAttrs(GVGraph& g, std::string nodes,
                    std::vector<std::string> attrs);

  private:
    std::unordered_map<Atom, Bool> atoms_;

    Relation joinSymbolic(RelationOrString a, RelationOrString b);
    Relation joinDirect(RelationOrString a, RelationOrString b);
};

}  // namespace rubigi
