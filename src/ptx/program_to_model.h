// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <queue>
#include <set>
#include <utility>

#include "ptx/model.h"
#include "ptx/program.h"
#include "solver.h"

#define DEBUG_ENCODING 0

namespace rubigi {
namespace ptx {

struct Assertion {
    std::string name_;
    z3::expr expr_;
    // see $CUDA/include/crt/common_functions.h
    std::string assertion_;
    std::string file_;
    unsigned line_;
    std::string function_;
    unsigned charsize_;
    bool expect_reachable_;

    std::string toString() const;
};

class ProgramToModel;
class ProgramToAxiomaticModel;

class ThreadExecutor {
  public:
    ThreadExecutor(ProgramToModel* ptm, Grid* grid, ThreadID tid,
                   unsigned& inst_num)
        : grid_(grid),
          program_to_model_(ptm),
          thread_id_(tid),
          inst_num_(inst_num),
          inst_condition_(ctx().bool_val(true)),
          current_condition_(ctx().bool_val(true)),
          exit_condition_(ctx().bool_val(false)) {}

    virtual void init();
    void execute(bool simpleptx);
    void assign(const Instruction* i, std::string name, z3::expr value);
    void assign(std::string name, z3::expr value);
    void assignParam(std::string name, int offset, z3::expr value,
                     const Instruction* i = nullptr);

    z3::expr getPredicateValue(Instruction* inst);
    z3::expr getParamValue(const Operand& op, const Instruction* i = nullptr);
    z3::expr getParamValue(std::string name, const Instruction* i = nullptr);
    z3::expr paramValue(const Instruction* i, const Operand& op, unsigned bits);
    std::string getGlobalValue(const Operand& op,
                               const Instruction* i = nullptr);
    std::string getGlobalValue(std::string name,
                               const Instruction* i = nullptr);
    z3::expr cmpOp(z3::expr a, z3::expr b, std::string cmpop, std::string type,
                   const Instruction* i);

    void checkBarrierOp(z3::expr condition);

    z3::context& ctx();
    Solver* solver();
    Grid* grid_;
    Program* program();
    ProgramToModel* program_to_model_;
    ThreadID thread_id_;
    std::string async_thread_;

    std::string positionInfo(const Instruction* i);
    unsigned& inst_num_;
    std::string inst_name_;
    std::string basic_block_name_;
    z3::expr inst_condition_;
    z3::expr current_condition_;
    z3::expr exit_condition_;

    std::function<void(Grid*, ThreadID&)> thread_handler_;
    std::map<std::string, std::function<void(const Instruction*)>>
        inst_handlers_;

    std::map<std::string, std::vector<std::pair<std::string, z3::expr>>>
        po_prev_;
    std::map<std::string, z3::expr> labels_;
    std::map<std::string, Reg> regs_;
    std::map<std::pair<std::string, int>, z3::expr> param_memory_;

    struct MemoryModelModifiers {
        std::string sem_;
        std::string scope_;
        std::string proxy_;
        std::string ss_;
        void populateWithDefaults(const Instruction* i);
    };

  protected:
    unsigned returnSizeBits(const Instruction* i);
    z3::expr extendToRegister(const Instruction* i, const std::string& reg,
                              z3::expr value);
    bool isLiteral(std::optional<const Instruction*> i, std::string operand);
    z3::expr addressOperandContents(const Instruction* i, std::string operand,
                                    unsigned bits = 0);
    z3::expr genericAddress(const Instruction* i, const std::string& ss,
                            z3::expr a, const std::string& operand);
    z3::expr ctaRank() {
        return namedOperandContents("%cluster_ctarank", 32);
    }
    z3::expr operandContents(const Instruction* i, std::string operand,
                             unsigned bits = 0, bool implicit_size = false,
                             bool is_address = false);
    std::string instrFailMsg(std::optional<const Instruction*> i,
                             std::string problem, std::string exp,
                             std::string act, std::string fix);
    void checkExperimentalProxy(const Instruction* i, const std::string& proxy);
    void checkExperimentalType(const Instruction* i);
    z3::expr operandContents(
        std::string operand, unsigned bits = 0,
        std::optional<const Instruction*> instr = std::nullopt,
        bool is_address = false);
    bool isObject(const std::string& operand);
    z3::expr namedOperandContents(
        std::string operand, unsigned bits = 0,
        std::optional<const Instruction*> instr = std::nullopt);

    virtual void executeInstruction(const Instruction* i);
    std::string currentThread();

    unsigned globaltimer_accesses = 0;

  private:
    std::string nextInstructionName();
};

class ThreadToAxiomaticModel : public ThreadExecutor {
  public:
    ThreadToAxiomaticModel(ProgramToAxiomaticModel* ptm, Grid* grid,
                           ThreadID tid, unsigned& inst_num);
    void init() override;
    AxiomaticModel* axiomaticModel();

    void addNode(const Instruction* i, std::string name, std::string op,
                 MemoryModelModifiers m, std::string parent,
                 std::string label = "", bool program_order = true);
    void addEdge(std::string edge, std::string src, std::string dst,
                 std::optional<z3::expr> condition = std::nullopt);
    void addAttr(std::string attr, std::string node, z3::expr value);
    void addGenericAddress(std::string node, z3::expr address);
    void addStateSpaceRange(std::string node, std::string space);
    void trackAssertLoc(const Instruction* i, std::string operand, z3::expr a,
                        std::optional<z3::expr> path_cond = std::nullopt);
    z3::expr resolveAssertOperand(const Instruction* i, const std::string& key);
    void addToExisting(std::string rel, std::string node, z3::expr value);

  private:
    // Each sync counter increments at most once per instruction, and execution
    // rejects instruction-index overflow, so 32 bits never wrap around.
    static constexpr unsigned syncCounterBits = 32;
    // The counter for key, created at zero on first use.
    z3::expr& syncCounter(std::map<std::string, z3::expr>& counters,
                          const std::string& key);
    static z3::expr asyncGroupOutsideWaitWindow(const z3::expr& group,
                                                const z3::expr& committed,
                                                unsigned pending);

    z3::expr objectFinalStateAddress(const Object& obj);
    z3::expr lookup(std::string attr, std::string key);
    ProgramToAxiomaticModel* ptam_;
    void executeInstruction(const Instruction* i) override;
    void updateProgramOrder(std::vector<std::string> names);
    std::vector<std::string> atom(const Instruction* i, std::string name,
                                  std::string parent, MemoryModelModifiers m,
                                  z3::expr va, std::string op, z3::expr b,
                                  std::string result,
                                  bool implicit_mbarrier = false);
    std::vector<std::string> fence(
        const Instruction* i, std::string name, MemoryModelModifiers m,
        std::string parent = "", std::string label = "",
        std::optional<z3::expr> sync_vaddr = std::nullopt);
    std::vector<std::string> proxyFence(std::string name, std::string proxykind,
                                        std::string scope,
                                        std::string direction,
                                        std::string parent, std::string label,
                                        const Instruction* i);

    void defaultSemHandler(std::string name, const MemoryModelModifiers& m,
                           const Instruction* i);
    void defaultScopeHandler(std::string name, const MemoryModelModifiers& m,
                             const Instruction* i);
    // Model name of a proxy; reports an error at instruction i if the proxy is
    // not one of ptam_->proxy_names_
    std::string proxyName(const std::string& proxy,
                          std::optional<const Instruction*> i = std::nullopt);
    void defaultProxyHandler(std::string name, const MemoryModelModifiers& m,
                             const Instruction* i);
    void defaultModifierHandlers(std::string name,
                                 const MemoryModelModifiers& m,
                                 const Instruction* i);
    void defaultModifierHandlers(const MemoryModelModifiers& m,
                                 const Instruction* i) {
        defaultModifierHandlers(inst_name_, m, i);
    }
    void defaultModifierHandlers(const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        defaultModifierHandlers(inst_name_, m, i);
    }

    z3::expr returnValue(const Instruction* i, std::string name = "",
                         unsigned bits = 0);

    void trackDotSyncOp(const Instruction* i);

    std::map<std::string, z3::expr> barrier_count_;
    // Per-mask .sync step counter, so a thread that calls bar.warp.sync
    // with different masks aligns each mask's step numbering separately.
    std::map<std::string, z3::expr> dot_sync_op_count_;
    unsigned dot_sync_op_count_max_;

    ////////////////////////////////////////////////////////////////////////////
    // Async Ops

    struct TrackedAsyncOp {
        std::string op_;
        z3::expr execute_condition_;
        z3::expr committed_condition_;

        struct RegisterWrite {
            std::string reg_;
            z3::expr value_;
        };
        std::optional<RegisterWrite> reg_write_;

        // The async thread the op was issued into, if any.
        std::string async_thread_;
    };
    struct AsyncOpCommitGroup {
        AsyncOpCommitGroup(z3::expr count, z3::expr condition)
            : count_(count),
              commit_condition_(condition),
              waited_on_condition_(count.ctx().bool_val(false)) {}
        z3::expr count_;
        z3::expr commit_condition_;
        z3::expr waited_on_condition_;
        std::vector<TrackedAsyncOp> ops_;
    };
    struct AsyncOps {
        AsyncOps(z3::context& ctx)
            : commit_group_count_(ctx.bv_val(0, syncCounterBits)) {}
        std::vector<TrackedAsyncOp> all_ops_;
        std::vector<AsyncOpCommitGroup> commit_groups_;
        z3::expr commit_group_count_;
    };
    std::map<std::string, AsyncOps> async_ops_;
    AsyncOps& asyncOps(std::string type);
    void commitAsyncOps(std::string type);
    unsigned pendingGroupCount(const Instruction* i);
    void waitOnAsyncOps(const Instruction* i, std::vector<std::string> types,
                        std::vector<std::string> proxies = {},
                        std::string edge_type = "", unsigned n = 0,
                        std::string label = "");
    void waitOnAsyncOps(const Instruction* i, std::string type,
                        std::vector<std::string> proxies = {},
                        std::string edge_type = "", unsigned n = 0,
                        std::string label = "") {
        waitOnAsyncOps(i, std::vector<std::string>{std::move(type)}, proxies,
                       edge_type, n, label);
    }

    // Parallel non-generic proxies (e.g. {"async"}, {"tensormap"}, or
    // {"async", "tensormap"}) for which an ImplicitFlagSyncRestrictFence
    // pair is emitted alongside the generic-proxy fork/finish. Empty =
    // generic-only.
    void forkAsyncThreadInCTA(const Instruction* i,
                              std::vector<std::string> proxies = {});
    void finishAsyncThread(
        const Instruction*, std::string category, bool fence = true,
        std::vector<std::string> proxies = {},
        std::optional<TrackedAsyncOp::RegisterWrite> w = std::nullopt);
    // An AsyncOpRestrict release fence: completes an async op.
    void asyncOpFence(const Instruction* i, const std::string& name,
                      const std::string& scope, const std::string& proxy,
                      const std::string& parent);
    // The value of a size operand: a constant, or the value of a register.
    z3::expr sizeOperand(const Instruction* i, const std::string& operand);
    // The cp.async.bulk size rules.
    void checkBulkCopySize(const Instruction* i, const z3::expr& size);
    // A copy of `bytes` through `operand` must not run past the end of the
    // variable it names.
    void checkCopyBounds(const Instruction* i, const std::string& operand,
                         uint64_t bytes);
    // The bytes from the address in `operand` to the end of the variable it
    // names, if it names one.
    std::optional<uint64_t> bytesLeftInVariable(const Instruction* i,
                                                const std::string& operand);
};

class ProgramToModel {
  public:
    ProgramToModel(std::shared_ptr<Solver> solver, Program* program);

    void execute(bool simpleptx);
    virtual void executeGrid(Grid* grid, unsigned& inst_num,
                             bool simpleptx) = 0;
    virtual void init() {}
    virtual void finish() {}

    std::shared_ptr<Solver> solver_;
    std::shared_ptr<GenericAddressMap> amap_;
    Program* program_;

    z3::expr objectAddress(const Object& o);
    z3::expr objectGenericAddress(const Object& o, unsigned cta_id);

    std::vector<Assertion> assertions_;

  public:
    z3::context& ctx() {
        return solver_->ctx_;
    }
};

class ProgramToAxiomaticModel : public ProgramToModel {
  public:
    ProgramToAxiomaticModel(std::shared_ptr<Solver> solver, Program* program);

    void executeGrid(Grid* grid, unsigned& inst_num, bool simpleptx) override;
    void init() override;
    void finish() override;

    std::shared_ptr<AxiomaticModel> axiomatic_model_;

    std::set<std::string> non_generic_proxies_;
    std::map<std::string, std::string> proxy_names_;
    z3::expr exit_condition_;

    std::map<std::string, std::string> positions_;

    struct BarrierOp {
        std::string name_;
        z3::expr condition_;
        z3::expr count_;
        bool is_arrive_;
    };
    std::map<std::string, std::vector<BarrierOp>> barrier_ops_;

    struct DotSyncOp {
        std::string name_;
        std::string form_;
        std::string position_;
        std::string string_;
        z3::expr condition_;
        z3::expr count_;
        std::optional<z3::expr> membermask_;
    };
    struct WarpDotSyncOps {
        unsigned warp_size_;
        unsigned max_sync_op_count_;
        std::vector<DotSyncOp> ops_;
    };
    std::map<std::string, WarpDotSyncOps> dot_sync_ops_;

    void trackVar(const std::string& type, const std::string& name,
                  const std::string& metadata, int ptx_line, int cuda_line,
                  bool is_location, const z3::expr& value,
                  std::optional<std::string> memory_read_node = std::nullopt,
                  std::optional<z3::expr> path_cond = std::nullopt);

  private:
    void constrainObjects();
    z3::expr operandConstant(const Object& o);
};

}  // namespace ptx
}  // namespace rubigi
