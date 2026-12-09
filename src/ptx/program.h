// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <variant>
#include <vector>

#include "common.h"
#include "ptx/inst.h"
#include "ptx/ptx.h"

namespace rubigi {
namespace ptx {

struct Reg {
    // the reg struct tracks registers that read data in asserts.
    std::string type_;  // used to pretty print the final outcomes
    std::string name_;  // e.g. r0, r1 etc...
    // vector width from a `.reg .v2/.v4` declaration; 1 = scalar
    int vec_ = 1;
    // the metadata is a unique string that identifies
    // the location of an assert.
    // e.g. thread d0_g0_c0_b0_t0:line 8 'ld.u32 r1, [x];'
    std::optional<std::string> metadata_;
    int ptx_line_ = 0;
    int cuda_line_ = 0;
    bool is_location_ = false;
    std::string memory_read_node_;  // node in data backing this register
    std::optional<z3::expr> path_cond_ =
        std::nullopt;  // unreachables should be ignored

    std::optional<std::string> initial_value_;
    std::optional<z3::expr> value_ = std::nullopt;  // current runtime value

    Reg(std::string type, std::string name, int vec = 1)
        : type_(type), name_(name), vec_(vec) {}
    Reg(std::string type, std::string name, std::string initial_value)
        : type_(type), name_(name), initial_value_(initial_value) {}
    Reg(std::string type, std::string name, std::string metadata, int ptx_line,
        int cuda_line)
        : type_(type),
          name_(name),
          metadata_(metadata),
          ptx_line_(ptx_line),
          cuda_line_(cuda_line) {}
    Reg(std::string type, std::string name, std::string metadata, int ptx_line,
        int cuda_line, bool is_location)
        : type_(type),
          name_(name),
          metadata_(metadata),
          ptx_line_(ptx_line),
          cuda_line_(cuda_line),
          is_location_(is_location) {}
    bool operator<(const Reg& other) const {
        return std::tie(name_, type_, memory_read_node_, ptx_line_, cuda_line_,
                        metadata_) <
               std::tie(other.name_, other.type_, other.memory_read_node_,
                        other.ptx_line_, other.cuda_line_, other.metadata_);
    }

    // The part of a printed state before " = ", e.g. "line 46:data"
    inline std::string prettyPrintName() const {
        std::string line =
            (dump_state_ && !is_location_)
                ? "line " +
                      ((cuda_line_ > -1) ? std::to_string(cuda_line_)
                                         : std::to_string(ptx_line_)) +
                      ":"
                : "";
        return line + name_;
    }

    inline std::string prettyPrintRegisterState(z3::expr retval) const {
        // we print the unsigned decimal of the bit pattern (bools as 0/1)
        // under the hood the solver uses hex vals
        // and that is what is generated in graphs
        // but to match user litmus tests (which use ints)
        // we convert output to int
        // retval is the value returned by the model after solving
        std::string val;
        if (!hex_ && typeIsUnsigned(type_) && retval.get_sort().is_bv()) {
            val = (retval.get_sort().bv_size() <= 64)
                      ? std::to_string(retval.get_numeral_uint64())
                      : toShortString(retval);
        } else if (hex_) {
            val = retval.simplify().to_string();
        } else if (retval.get_sort().is_bool()) {
            val = (retval.simplify().is_true()) ? "1" : "0";
        } else {  // other types: unsigned decimal of the bit pattern
            val = (retval.get_sort().bv_size() <= 64)
                      ? std::to_string(retval.get_numeral_uint64())
                      : toShortString(retval);
        }
        return prettyPrintName() + " = " + val;
    }
};

struct Object {
    Object(std::string space, std::string type, unsigned alignment,
           std::string name, unsigned length = 1,
           std::string initial_value = "", unsigned line = -1)
        : space_(space),
          type_(type),
          alignment_(alignment),
          name_(name),
          length_(length),
          initial_value_(initial_value),
          line_(line) {
        ASSERT_MSG(alignment_ > 0, "Object " + name + " must be aligned.");
        ASSERT_MSG((alignment_ & (alignment_ >> 1)) == 0,
                   "Object " + name + " must be aligned.");
    }
    std::string space_;
    std::string type_;
    unsigned alignment_;
    std::string name_;
    unsigned length_;
    std::string initial_value_;
    unsigned line_;
    bool declared_ = true;
    // .tma.b1024 global_address = <var>: variable name resolved to its
    // symbolic address at model-construction time.
    std::string tma_vaddr_var_;

    unsigned sizeBytes() const {
        return length_ * ptx::typeSizeBytes(type_);
    }

    std::string initial_value_as_string() const {
        if (initial_value_.empty()) {
            // no initializer: the object is zero-initialized
            return "0";
        } else if (length_ == 1) {
            return initial_value_;
        } else if (initial_value_.size() == typeSizeBytes(type_)) {
            // this can happen in cuda compiled code
            // array size > 1, but one element...
            return std::to_string(element(0));
        } else {
            std::stringstream ss;
            ss << "{";
            for (unsigned i = 0;
                 i * typeSizeBytes(type_) < initial_value_.size(); i++) {
                ss << (i ? "," : "") << element(i);
            }
            ss << "}";
            return ss.str();
        }
    }

    // Element i of an array initializer: little-endian bytes of type_, or 0.
    uint64_t element(unsigned i) const {
        uint64_t v = 0;
        unsigned w = typeSizeBytes(type_);
        for (unsigned b = 0; b < w && b < 8; b++) {
            size_t k = i * w + b;
            if (k < initial_value_.size()) {
                v |= (uint64_t)(unsigned char)initial_value_[k] << (8 * b);
            }
        }
        return v;
    }
    std::string to_string() const {
        std::string initial = quote(initial_value_as_string());
        return "." + space_ + " ." + type_ + " " + name_ + " = " + initial +
               " (alignment = " + std::to_string(alignment_) +
               ", length = " + std::to_string(length_) + ")";
    }
};

struct ThreadID {
    ThreadID(std::string name, std::string layout = "");
    // TODO: more dimensions (y, z), etc.
    unsigned threadIdx_x_;
    unsigned blockDim_x_;
    unsigned blockIdx_x_;
    unsigned clusterDim_x_;
    unsigned clusterIdx_x_;
    unsigned gridDim_x_;
    unsigned device_;
    int grid_id_;
    // Total threads in this block as observed across all sibling Grids;
    // populated by Program::calculate(). 0 means "fall back to blockDim_x_".
    // warpSize() prefers this when set, so sptx tests can declare multiple
    // thread functions per block without each Grid's iterator expanding into
    // N instances. warp_id and lane_id are derived from threadIdx_x_:
    // warp_id = threadIdx_x_ / 32, lane_id = threadIdx_x_ % 32.
    unsigned block_threads_ = 0;

    bool operator==(const ThreadID& other) const;

    std::string deviceName();
    std::string gridName();
    std::string clusterName();
    std::string blockName();
    std::string warpGroupName();
    std::string warpName();
    unsigned warpSize();
    unsigned warpGroupSize();
    std::string threadName();
    unsigned ctaID() {
        return blockIdx_x_;
    }
};

struct ThreadIDs {
    ThreadIDs(ThreadID first);
    ThreadID first_;

    struct Iterator {
        Iterator(ThreadIDs* parent);

        Iterator& operator++();
        ThreadID& operator*();
        bool operator==(const Iterator& other) const;
        bool operator!=(const Iterator& other) const;

        std::shared_ptr<ThreadID> self_;
    };
    Iterator begin();
    Iterator end();
};

class BasicBlock {
  public:
    std::vector<std::shared_ptr<Instruction>> insts_;
    std::set<std::string> predecessors_;
    std::set<std::string> successors_;
    std::string fallthrough_successor_;
};

class Grid {
  public:
    Grid(std::string name, std::string layout = "");
    std::string name_;
    bool kernel_ = false;
    std::map<std::string, Object> params_;
    // .param variables declared in the body, for passing call arguments
    std::map<std::string, Object> local_params_;
    std::vector<Reg> regs_;
    std::vector<std::shared_ptr<Instruction>> insts_;

    std::map<std::string, BasicBlock> basic_blocks_;
    std::set<std::pair<std::string, std::string>> backedges_;
    std::vector<std::string> execution_order_;

    void calculate();

    ThreadIDs thread_ids_;

  private:
    void calculateDominators();
    void calculateBasicBlocks();
    void calculateBackedges();
    void calculateExecutionOrder();
    std::map<std::string, std::set<std::string>> dominators_;
};

enum class ExprKind { Reg, Loc, Literal };

struct AssertExpr {
    std::string lhs;
    std::string op;  // "eq", "ne", "lt", "le", "gt", "ge"
    std::string rhs;
    ExprKind lhs_kind = ExprKind::Reg;
    ExprKind rhs_kind = ExprKind::Literal;
};

struct CompoundAssertStmt {
    // Each inner vector is a conjunction (&&) of expressions.
    // The outer vector represents disjunction (||) of conjunctions.
    std::vector<std::vector<AssertExpr>> clauses;
    unsigned line;
    std::string source;
    bool is_forbid = false;
};

struct Program {
    std::vector<Grid> grids_;
    std::map<std::string, Object> objects_;
    z3::context ctx_;
    // registers and locations read by assertions, tracked at model construction
    std::set<Reg> assertion_regs_;
    bool all_objects_declared_ = true;

    std::vector<CompoundAssertStmt> compound_asserts_;

    void calculate();
};

}  // namespace ptx
}  // namespace rubigi
