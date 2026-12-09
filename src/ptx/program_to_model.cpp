// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/program_to_model.h"

#include <cctype>
#include <climits>
#include <iostream>
#include <limits>

namespace rubigi {
namespace ptx {

std::string ThreadExecutor::nextInstructionName() {
    ASSERT_MSG(inst_num_ < std::numeric_limits<unsigned>::max(),
               "Too many instructions: instruction index would overflow");
    auto name = "i" + std::to_string(inst_num_);
    ++inst_num_;
    return name;
}

z3::expr& ThreadToAxiomaticModel::syncCounter(
    std::map<std::string, z3::expr>& counters, const std::string& key) {
    auto it = counters.find(key);
    if (it == counters.end()) {
        it = counters.insert({key, ctx().bv_val(0, syncCounterBits)}).first;
    }
    return it->second;
}

z3::expr ThreadToAxiomaticModel::asyncGroupOutsideWaitWindow(
    const z3::expr& group, const z3::expr& committed, unsigned pending) {
    // One extra bit preserves unsigned counter values and negative differences
    // for the signed comparison group < committed - pending, without overflow.
    auto pending_value = group.ctx().bv_val(pending, syncCounterBits + 1);
    return z3::slt(z3::zext(group, 1), z3::zext(committed, 1) - pending_value);
}

ProgramToModel::ProgramToModel(std::shared_ptr<Solver> solver, Program* program)
    : solver_(std::move(solver)),
      amap_(std::make_shared<GenericAddressMap>(solver_.get())),
      program_(program) {
    // Tests without a cluster size get one CTA per block up to the largest.
    unsigned ctas = 1;
    for (auto& grid : program_->grids_) {
        for (ThreadID& thread : grid.thread_ids_) {
            ctas = std::max(
                ctas, std::max(thread.clusterDim_x_, thread.blockIdx_x_ + 1));
        }
    }
    amap_->setCtasPerCluster(ctas);
}

z3::context& ThreadExecutor::ctx() {
    return program_to_model_->solver_->ctx_;
}

Solver* ThreadExecutor::solver() {
    return program_to_model_->solver_.get();
}

Program* ThreadExecutor::program() {
    return program_to_model_->program_;
}

AxiomaticModel* ThreadToAxiomaticModel::axiomaticModel() {
    return ptam_->axiomatic_model_.get();
}

// A special kind of failure that prints instruction
// output in a principled manner that we should use for all
// instruction sem, parsing, or type checking errors.
std::string ThreadExecutor::instrFailMsg(std::optional<const Instruction*> i,
                                         std::string problem, std::string exp,
                                         std::string act, std::string fix) {
    return rubigi::ptx::instrFailMsg(i, i ? positionInfo(i.value()) : "",
                                     std::move(problem), std::move(exp),
                                     std::move(act), std::move(fix));
}

z3::expr ThreadExecutor::namedOperandContents(
    std::string operand, unsigned bits,
    std::optional<const Instruction*> instr) {
    // Registers
    {
        auto i = regs_.find(operand);
        if (i != regs_.end()) {
            return *i->second.value_;
        }
    }

    // Registers with '%' stripped
    if (operand[0] == '%') {
        auto i = regs_.find(operand.substr(1));
        if (i != regs_.end()) {
            return *i->second.value_;
        }
    }

    // Grid parameters
    {
        auto i = grid_->params_.find(operand);
        if (i != grid_->params_.end()) {
            return ctx().bv_const(i->second.name_.c_str(),
                                  spaceAddressSizeBits(i->second.space_));
        }
    }

    // Local parameters
    {
        auto i = param_memory_.find({operand, 0});
        if (i != param_memory_.end()) {
            return i->second;
        }
    }

    // Global objects
    {
        auto i = program()->objects_.find(operand);
        if (i != program()->objects_.end()) {
            z3::expr a = ctx().bv_const(i->second.name_.c_str(),
                                        spaceAddressSizeBits(i->second.space_));
            // A .shared variable refers to the executing CTA's copy, in that
            // CTA's part of the .shared::cluster window (PTX ISA 9.4, "Shared
            // State Space").
            if (i->second.space_ == "shared" ||
                i->second.space_ == "shared::cta") {
                a = program_to_model_->amap_->ctaWindow(ctaRank()) + a;
            }
            return a;
        }
    }
    // Only .const and .global start initialised (PTX ISA 9.4, "Initializers").
    for (const Reg& r : grid_->regs_) {
        if (r.name_ == operand) {
            std::string name = inst_name_ + "_" + operand;
            z3::expr v =
                r.type_ == "pred"
                    ? ctx().bool_const(name.c_str())
                    : ctx().bv_const(name.c_str(), typeSizeBits(r.type_));
            assign(operand, v);
            return v;
        }
    }

    // Undeclared objects, if applicable
    if (!program()->all_objects_declared_) {
        std::string space = "global";
        std::string inst_ss;
        if (instr) {
            for (auto& [_, op] : instr.value()->operands_) {
                if (op.name_ == operand && op.type_ == OperandType::ADDRESS) {
                    MemoryModelModifiers m;
                    m.populateWithDefaults(instr.value());
                    inst_ss = m.ss_;
                }
            }
        }
        if (inst_ss.rfind("shared", 0) == 0 ||
            (inst_ss == "generic" && instr.value()->opcode_ == "mbarrier")) {
            space = "shared::cta";
        }
        if (space == "global" && inst_ss != "global") {
            WARNING("Assuming " + quote(operand) + " is a " + space + " u" +
                    std::to_string(bits) +
                    " object (have you declared or used it?)");
        }
        auto [it, inserted] = program()->objects_.insert(
            {operand, Object(space, "u" + std::to_string(bits), 1, operand)});
        if (inserted) it->second.declared_ = false;
        z3::expr addr =
            ctx().bv_const(operand.c_str(), spaceAddressSizeBits(space));
        if (space == "shared::cta") {
            addr = program_to_model_->amap_->ctaWindow(ctaRank()) + addr;
        }
        if (inst_ss == "generic") {
            return program_to_model_->amap_->toGeneric(space, addr);
        }
        return addr;
    }

    std::string msg = instrFailMsg(
        instr, "Unknown object " + quote(operand),
        "an object previous declared and initialised",
        "an object " + quote(operand) + " that has not been initialised",
        "Make sure all objects are appropriately declared and "
        "initialised before use.");
    ASSERT_MSG(false, msg);
}

bool ThreadExecutor::isObject(const std::string& operand) {
    auto i = program()->objects_.find(operand);
    return i != program()->objects_.end() && i->second.declared_;
}

bool ThreadExecutor::isLiteral(std::optional<const Instruction*> i,
                               std::string operand) {
    return Operand::isLiteral(operand);
}

z3::expr ThreadExecutor::operandContents(
    std::string operand, unsigned bits, std::optional<const Instruction*> instr,
    bool is_address) {
    // integer constant
    if (isLiteral(instr, operand)) {
        int base = intLiteralBase(operand);
        size_t pos = 0;
        int64_t value = stollOrUnsigned(operand, &pos, base);
        std::string snip =
            (instr) ? "\n" + snippet(instr.value()->string_, pos) : "";
        std::string msg =
            instrFailMsg(instr, "Bad operand literal " + operand,
                         "Operand is a valid integer or hex literal",
                         quote(operand), "Make valid literal" + snip);
        ASSERT_MSG(pos == operand.size(), msg);
        // Any nonzero integer is a true predicate
        if (bits == 1) {
            return ctx().bool_val(value != 0);
        }
        return ctx().bv_val(value, bits);
    }

    // globaltimer
    if (operand == "%globaltimer") {
        return ctx().bv_const((thread_id_.threadName() + "_globaltimer_" +
                               std::to_string(globaltimer_accesses++))
                                  .c_str(),
                              64);
    }

    // Named operands
    z3::expr contents = namedOperandContents(operand, bits, instr);

    if (contents.is_bool()) {
        std::string msg = instrFailMsg(
            instr,
            "Predicate " + operand + " is passed to non-predicate instruction",
            "operand size " + std::to_string(bits), "0 or 1",
            "Operand contents size must match instruction's operand size");
        ASSERT_MSG(bits <= 1, msg);
    } else if (bits == 1) {
        std::string msg = instrFailMsg(
            instr,
            "Non-predicate " + operand +
                " is passed to predicate argument to instruction",
            "argument size is " + std::to_string(bits),
            "non-predicate argument contents",
            "Operand contents size must match instruction's operand size");
        ASSERT_MSG(contents.is_bool(), msg);
    } else {
        if (bits < contents.get_sort().bv_size() && instr) {
            // PTX allows implicit truncation
            // https://docs.nvidia.com/cuda/parallel-thread-execution/#operand-size-exceeding-instruction-type-size
            contents = contents.extract(bits - 1, 0);
        } else if (bits > contents.get_sort().bv_size()) {
            std::string msg = instrFailMsg(
                instr,
                "Unexpected widening of address operand " + quote(operand),
                "Instruction type size is " + std::to_string(bits),
                "address size is " +
                    std::to_string(contents.get_sort().bv_size()),
                "The instruction state space does not match the state space of "
                "the address");
            ASSERT_MSG(!is_address, msg);
            WARNING("Implicitly sign-extending operand " + quote(operand) +
                    " of " + positionInfo(instr.value()) + " " +
                    quote(instr.value()->string_));

            bool operand_has_type = instr.value()->modifiers_.find("type") !=
                                    instr.value()->modifiers_.end();
            msg = instrFailMsg(
                instr, "Operand " + quote(operand) + " has no type",
                "The instruction form has a type modifier",
                "The form has no type, or the type is hard-coded: " +
                    instr.value()->form_->string_,
                "This is an internal error; report it as a bug to NVLitmus "
                "Developers (nvlitmus_devs@nvidia.com)");
            ASSERT_MSG(operand_has_type, msg);
            std::string type = instr.value()->modifiers_.at("type");
            if (typeIsUnsigned(type)) {
                contents =
                    z3::zext(contents, bits - contents.get_sort().bv_size());
            } else {
                contents =
                    z3::sext(contents, bits - contents.get_sort().bv_size());
            }
        }
    }

    return contents;
}

unsigned ThreadExecutor::returnSizeBits(const Instruction* i) {
    auto t = i->modifiers_.find("type");
    if (t != i->modifiers_.end()) {
        return ptx::typeSizeBits(t->second);
    }

    for (auto& t : type_size_bits_) {
        if (i->modifiers_.find(t.first) != i->modifiers_.end()) {
            return t.second;
        }
    }

    std::string msg = instrFailMsg(
        i, "Unknown return type",
        "argument is a valid type in the PTX ISA for this instruction",
        "type is " + i->modifiers_.at("type"),
        "Make sure the instruction follows the forms laid out in the PTX ISA");
    ASSERT_MSG(false, msg);
}

static bool compatibleStateSpaces(const std::string& a, const std::string& b) {
    if (a == b) return true;
    if (a == "generic" || b == "generic") return true;
    if (a == "shared") return b.rfind("shared", 0) == 0;
    if (b == "shared") return a.rfind("shared", 0) == 0;
    if (a == "shared::cluster" && b == "shared::cta") return true;
    if (a == "shared::cta" && b == "shared::cluster") return true;
    return false;
}

z3::expr ThreadExecutor::addressOperandContents(const Instruction* i,
                                                std::string operand,
                                                unsigned bits) {
    std::string obj_name = operand;
    auto op_it = i->operands_.find(operand);
    if (op_it != i->operands_.end()) obj_name = op_it->second.name_;

    auto obj_it = program()->objects_.find(obj_name);
    if (obj_it != program()->objects_.end()) {
        std::string obj_ss = obj_it->second.space_;
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        std::string inst_ss = m.ss_;

        bool compatible_state_spaces = compatibleStateSpaces(inst_ss, obj_ss);
        std::string msg = instrFailMsg(
            i,
            "Accessing " + quote(obj_ss) + " object " + quote(obj_name) +
                " through " + quote(inst_ss) +
                " state space is undefined behavior",
            "instruction state space to be compatible with the object "
            "declaration",
            "object " + quote(obj_name) + " is declared " + quote(obj_ss) +
                " but accessed via " + quote(inst_ss),
            "Use the correct state space for the access, or use generic");
        ASSERT_MSG(compatible_state_spaces, msg);

        // Named-space operand via generic addressing (PTX ISA 9.4, "Generic
        // Addressing"): read at obj_ss width, then widen via toGeneric.
        if (inst_ss == "generic" && obj_ss != "generic" &&
            spaceAddressSizeBits(obj_ss) < bits) {
            z3::expr narrow = operandContents(
                i, operand, spaceAddressSizeBits(obj_ss), false, true);
            return program_to_model_->amap_->toGeneric(obj_ss, narrow);
        }
    }

    // the same as operand contents but with some args filled in
    // addresses cannot be silently extended so is_address=true
    // are not implicitly sizes so implicit_size = false
    return operandContents(i, operand, bits, false, true);
}

z3::expr ThreadExecutor::operandContents(const Instruction* i,
                                         std::string operand, unsigned bits,
                                         bool implicit_size, bool is_address) {
    // the size operand of cp.async(.bulk) is implicitly 32-bits - it is not
    // encoded in an explicit type modifier which returnSizeBits looks for, in
    // cases where the size is implicit, we skip this check and take the given
    // bits as correct if implicit_size is false, and default bits are given
    // then we do this check as normal.
    if (bits == 0 && !implicit_size) {
        bits = returnSizeBits(i);
    }

    const Operand& op = i->operands_.at(operand);
    // An FP literal immediate is not an integer literal; rewrite it to its
    // bit pattern.  atype first: an immediate is always a source operand.
    // Registers are the common case, so this copies nothing for them.
    const std::string* name = &op.name_;
    std::string rewritten;
    if (looksLikeFpLiteral(op.name_)) {
        const std::string* type = nullptr;
        for (const char* key : {"type", "ftype", "atype", "dtype"}) {
            auto mod = i->modifiers_.find(key);
            if (mod != i->modifiers_.end() && isFloatType(mod->second)) {
                type = &mod->second;
                break;
            }
        }
        // ex2.approx.f32 and friends carry the type as the modifier key
        // itself, the same fallback returnSizeBits uses.
        if (type == nullptr) {
            for (auto& mod : i->modifiers_) {
                if (isFloatType(mod.first)) {
                    type = &mod.first;
                    break;
                }
            }
        }
        if (type != nullptr) {
            rewritten = op.name_;
            convertFpInitializer(rewritten, *type);
            name = &rewritten;
        }
    }
    z3::expr contents = operandContents(*name, bits, i, is_address);
    if (!contents.is_bool()) {
        contents = contents + op.offset_;
    }
    // An array element a[r] at register index r (PTX ISA 9.4, "Arrays as
    // Operands").
    if (!op.index_.empty()) {
        unsigned n = contents.get_sort().bv_size();
        z3::expr r = namedOperandContents(op.index_, n, i);
        unsigned w = r.is_bv() ? r.get_sort().bv_size() : 0;
        ASSERT_MSG(w > 0, instrFailMsg(i,
                                       "Array index " + quote(op.index_) +
                                           " is not a register",
                                       "an integer register", op.index_,
                                       "Index the array with an integer"));
        r = w < n ? z3::zext(r, n - w) : r.extract(n - 1, 0);
        unsigned size = typeSizeBytes(program()->objects_.at(op.name_).type_);
        contents = contents + r * ctx().bv_val(size, n);
    }
    return contents;
}

std::string ThreadExecutor::positionInfo(const Instruction* i) {
    // only print CUDA line if > 0 else print PTX line number
    std::string line =
        ":line " + (i->cuda_line_ > 0 ? std::to_string(i->cuda_line_)
                                      : std::to_string(i->ptx_line_));
    return "thread " + thread_id_.threadName() + line;
}

std::string ThreadExecutor::getGlobalValue(const Operand& op,
                                           const Instruction* i) {
    z3::expr op_value = getParamValue(op, i);

    for (auto& g : program()->objects_) {
        if (g.second.space_ != "global") {
            continue;
        }
        z3::expr g_vaddr = program_to_model_->objectGenericAddress(g.second, 0);
        if (op_value.get_sort().bv_size() != g_vaddr.get_sort().bv_size()) {
            continue;
        }
        if ((op_value == g_vaddr).simplify().is_true()) {
            return g.second.initial_value_;
        }
    }

    return "(unknown)";
}

std::string ThreadExecutor::getGlobalValue(std::string name,
                                           const Instruction* i) {
    return getGlobalValue(Operand{name}, i);
}

ThreadToAxiomaticModel::ThreadToAxiomaticModel(ProgramToAxiomaticModel* ptm,
                                               Grid* grid, ThreadID tid,
                                               unsigned& inst_num)
    : ThreadExecutor(ptm, grid, tid, inst_num),
      ptam_(ptm),
      dot_sync_op_count_max_(0) {}

void ThreadExecutor::MemoryModelModifiers::populateWithDefaults(
    const Instruction* i) {
    auto it = i->modifiers_.find("sem");
    if (it == i->modifiers_.end()) {
        if (i->modifiers_.find("relaxed") != i->modifiers_.end()) {
            sem_ = "relaxed";
        } else if (i->modifiers_.find("acquire") != i->modifiers_.end()) {
            sem_ = "acquire";
        } else if (i->modifiers_.find("release") != i->modifiers_.end()) {
            sem_ = "release";
        } else if (i->modifiers_.find("acq_rel") != i->modifiers_.end()) {
            sem_ = "acq_rel";
        } else if (i->modifiers_.find("seq_cst") != i->modifiers_.end()) {
            sem_ = "sc";
        }
    } else {
        sem_ = it->second;
    }

    if (auto it = i->modifiers_.find("scope"); it != i->modifiers_.end()) {
        scope_ = it->second;
    } else if (auto it = i->modifiers_.find("weak");
               it != i->modifiers_.end()) {
        scope_ = "weak";
    } else if (auto it = i->modifiers_.find("cta"); it != i->modifiers_.end()) {
        scope_ = "cta";
    } else if (auto it = i->modifiers_.find("cluster");
               it != i->modifiers_.end()) {
        scope_ = "cluster";
    } else if (auto it = i->modifiers_.find("gpu"); it != i->modifiers_.end()) {
        scope_ = "gpu";
    } else if (auto it = i->modifiers_.find("sys"); it != i->modifiers_.end()) {
        scope_ = "sys";
    } else if (auto it = i->modifiers_.find("volatile");
               it != i->modifiers_.end()) {
        scope_ = "sys";
    }

    if (auto it = i->modifiers_.find("proxykind"); it != i->modifiers_.end()) {
        proxy_ = it->second;
        if (proxy_.substr(0, 7) == "proxy::") {
            proxy_ = proxy_.substr(7);
        }
    } else if (i->opcode_ == "ld") {
        proxy_ = "generic";
    } else if (i->opcode_ == "st") {
        proxy_ = "generic";
    } else if (i->opcode_ == "atom") {
        proxy_ = "generic";
    } else if (i->opcode_ == "red") {
        proxy_ = "generic";
    } else if (i->opcode_ == "cp") {
        if (i->modifiers_.find("bulk") == i->modifiers_.end()) {
            proxy_ = "generic";
        } else {
            proxy_ = "async";
        }
    } else if (i->opcode_ == "wgmma") {
        proxy_ = "async";
    }

    if (auto it = i->modifiers_.find("space"); it != i->modifiers_.end()) {
        ss_ = it->second.empty() ? "generic" : it->second;
    } else if (auto it = i->modifiers_.find("ss"); it != i->modifiers_.end()) {
        ss_ = it->second.empty() ? "generic" : it->second;
    } else if (auto it = i->modifiers_.find("global");
               it != i->modifiers_.end()) {
        ss_ = it->second.empty() ? "generic" : "global";
    } else if (auto it = i->modifiers_.find("shared");
               it != i->modifiers_.end()) {
        ss_ = it->second.empty() ? "generic" : "shared";
    } else if (auto it = i->modifiers_.find("shared::cta");
               it != i->modifiers_.end()) {
        ss_ = it->second.empty() ? "generic" : "shared::cta";
    } else if (auto it = i->modifiers_.find("shared::cluster");
               it != i->modifiers_.end()) {
        ss_ = it->second.empty() ? "generic" : "shared::cluster";
    } else {
        ss_ = "generic";
    }
}

void ThreadToAxiomaticModel::defaultSemHandler(std::string name,
                                               const MemoryModelModifiers& m,
                                               const Instruction* i) {
    if (m.sem_ == "") {
    } else if (m.sem_ == "weak" || m.sem_ == "relaxed") {
    } else if (m.sem_ == "acquire") {
        axiomaticModel()->r("Acquire").add(name, inst_condition_);
    } else if (m.sem_ == "release") {
        axiomaticModel()->r("Release").add(name, inst_condition_);
    } else if (m.sem_ == "acq_rel") {
        axiomaticModel()->r("Acquire").add(name, inst_condition_);
        axiomaticModel()->r("Release").add(name, inst_condition_);
    } else if (m.sem_ == "sc") {
        axiomaticModel()->r("Acquire").add(name, inst_condition_);
        axiomaticModel()->r("Release").add(name, inst_condition_);
        axiomaticModel()->r("SeqCst").add(name, inst_condition_);
    } else {
        std::string msg =
            BOLD("Instruction: ") + quote(i->string_) + ".\n" + BOLD("Line: ") +
            positionInfo(i) + ".\n" + BOLD("Problem: ") +
            "Illegal sem modifier" + ".\n" + BOLD("Expected: ") +
            "sem is weak, relaced, acquire, release, acq_rel, or sc.\n" +
            BOLD("Actual: ") + "sem modifier is " + quote(m.sem_) + ".\n" +
            BOLD("Fix: ") + std::string("Use a legal sem modifier.");
        UNREACHABLE(msg);
    }
}

void ThreadToAxiomaticModel::defaultScopeHandler(std::string name,
                                                 const MemoryModelModifiers& m,
                                                 const Instruction* i) {
    if (m.scope_.empty()) {
    } else if (m.scope_ == "weak") {
        axiomaticModel()->r("scope").add({name, currentThread()},
                                         inst_condition_);
    } else if (m.scope_ == "thread") {
        axiomaticModel()->r("scope").add({name, currentThread()},
                                         inst_condition_);
    } else if (m.scope_ == "cta") {
        axiomaticModel()->r("scope").add({name, thread_id_.blockName()},
                                         inst_condition_);
    } else if (m.scope_ == "cluster") {
        axiomaticModel()->r("scope").add({name, thread_id_.clusterName()},
                                         inst_condition_);
    } else if (m.scope_ == "gpu") {
        axiomaticModel()->r("scope").add({name, thread_id_.deviceName()},
                                         inst_condition_);
    } else if (m.scope_ == "sys") {
        axiomaticModel()->r("scope").add({name, "System"}, inst_condition_);
    } else {
        std::string msg =
            BOLD("Instruction: ") + quote(i->string_) + ".\n" + BOLD("Line: ") +
            positionInfo(i) + ".\n" + BOLD("Problem: ") +
            "Illegal scope modifier" + ".\n" + BOLD("Expected: ") +
            "scope is weak, thread, cta, cluster, gpu, or sys.\n" +
            BOLD("Actual: ") + "scope is " + quote(m.scope_) + ".\n" +
            BOLD("Fix: ") + std::string("Use a legal scope modifier.");
        UNREACHABLE(msg);
    }
}

std::string ThreadToAxiomaticModel::proxyName(
    const std::string& proxy, std::optional<const Instruction*> i) {
    auto it = ptam_->proxy_names_.find(proxy);
    std::string msg = instrFailMsg(
        i, "Unknown proxy " + proxy,
        "proxy is a valid option for this instruction according to the PTX "
        "ISA",
        "proxy is " + proxy,
        "Either the test syntax is wrong or there is a bug in NVLitmus");
    ASSERT_MSG(it != ptam_->proxy_names_.end(), msg);
    return it->second;
}

void ThreadToAxiomaticModel::defaultProxyHandler(std::string name,
                                                 const MemoryModelModifiers& m,
                                                 const Instruction* i) {
    if (m.proxy_.empty()) {
        return;
    }

    axiomaticModel()->r("proxy").add({name, proxyName(m.proxy_, i)},
                                     inst_condition_);
}

void ThreadToAxiomaticModel::defaultModifierHandlers(
    std::string name, const MemoryModelModifiers& m, const Instruction* i) {
    defaultSemHandler(name, m, i);
    defaultScopeHandler(name, m, i);
    defaultProxyHandler(name, m, i);
}

std::string ThreadExecutor::currentThread() {
    return async_thread_.empty() ? thread_id_.threadName() : async_thread_;
}

void ThreadToAxiomaticModel::updateProgramOrder(
    std::vector<std::string> names) {
    ASSERT(!names.empty());

    std::string thread = currentThread();

    for (auto& i : po_prev_[thread]) {
        for (auto& name : names) {
            ASSERT(i.first != name);
            axiomaticModel()->r("po").add({i.first, name},
                                          i.second && inst_condition_);
        }
    }
    for (auto& name : names) {
        po_prev_[thread].push_back({name, inst_condition_});
    }
}

void ThreadExecutor::execute(bool simpleptx) {
    labels_.insert({"@entry", ctx().bool_val(true)});

    ASSERT(!grid_->execution_order_.empty());
    for (auto& bb_name : grid_->execution_order_) {
        basic_block_name_ = bb_name;
        if (dump_analysis_) {
            out() << "- Basic block '" << basic_block_name_ << "'\n";
        }
        auto it = labels_.find(bb_name);
        if (it == labels_.end()) {
            if (dump_analysis_) {
                out() << "- Basic block " << quote(basic_block_name_)
                      << " not reachable by this thread\n";
            }
            continue;
        }
        current_condition_ = it->second;
        if (dump_analysis_) {
            out() << "- New current condition is " << current_condition_
                  << "\n";
        }

        BasicBlock& bb = grid_->basic_blocks_.at(bb_name);

        for (auto& i : bb.insts_) {
            if (current_condition_.is_false()) {
                if (dump_analysis_) {
                    out() << "- Current condition is now false; skipping "
                             "rest of basic block\n";
                }
                break;
            }

            inst_name_ = nextInstructionName();

            if (dump_analysis_) {
                out() << "- line " << i->ptx_line_ << ", Instruction "
                      << inst_name_ << " " << quote(i->string_);
            }

            if (!i->predicate_.empty()) {
                bool negated = i->predicate_[0] == '!';
                z3::expr p(ctx());
                if (negated) {
                    p = !operandContents(
                        i->predicate_.substr(1, i->predicate_.size()));
                } else {
                    p = operandContents(i->predicate_);
                }

                Bool condition = (current_condition_ && p).simplify();
                if (condition.is_false()) {
                    if (dump_analysis_) {
                        out() << "- Skipping predicated-off instruction\n";
                    }
                    continue;
                }
                inst_condition_ = condition;
            } else {
                inst_condition_ = current_condition_;
            }

            executeInstruction(i.get());
        }

        if (bb.fallthrough_successor_.empty() &&
            !current_condition_.is_false()) {
            static bool warned = false;
            if (!warned && !simpleptx) {
                // since we look after simpleptx we implicitly
                // allow this. Real-world ptx programs should not.
                WARNING("falling through past end of program (Missing ret?)");
                warned = true;
            }
            exit_condition_ =
                (exit_condition_ || current_condition_).simplify();
        }

        if (!bb.fallthrough_successor_.empty() &&
            !current_condition_.is_false()) {
            if (dump_analysis_) {
                out() << "- Falling through to " << bb.fallthrough_successor_
                      << " with condition " << current_condition_ << "\n";
            }
            auto it = labels_.find(bb.fallthrough_successor_);
            if (it == labels_.end()) {
                it =
                    labels_
                        .insert({bb.fallthrough_successor_, current_condition_})
                        .first;
            } else {
                it->second = (it->second || current_condition_).simplify();
            }
            if (dump_analysis_) {
                out() << "- Label " << bb.fallthrough_successor_
                      << " condition is now " << it->second << "\n";
            }
        }
    }
}

void ThreadExecutor::executeInstruction(const Instruction* i) {
    auto it = inst_handlers_.find(i->form_->string_);
    if (it != inst_handlers_.end()) {
        it->second(i);
        if (dump_analysis_) {
            out() << ", handled " << quote(i->opcode_) << ".\n";
        }
        return;
    }

    std::string msg =
        instrFailMsg(i, "No handler for instruction",
                     "a valid PTX instruction supported by the NVLitmus parser",
                     "instruction " + quote(i->string_),
                     "Either the instruction isn't implemented, the parsers "
                     "have a bug, or the input program has a bug");
    it = inst_handlers_.find(i->opcode_);
    if (it != inst_handlers_.end()) {
        try {
            it->second(i);
        } catch (std::out_of_range& e) {
            ASSERT_MSG(false, msg);
        }
        if (dump_analysis_) {
            out() << ", handled " << quote(i->opcode_) << ".\n";
        }
        return;
    }

    ASSERT_MSG(it != inst_handlers_.end(), msg);
}

void ThreadToAxiomaticModel::executeInstruction(const Instruction* i) {
    axiomaticModel()->labels_[inst_name_] = i->string_;
    std::string metadata = positionInfo(i) + " " + quote(i->string_);
    if (!quiet_ && cuda_ && i->cuda_line_ > 0) {
        metadata = positionInfo(i) + " " +
                   quote(trim(getCudaCodeAtLine(i->cuda_line_ - 1)));
    }
    ptam_->positions_[inst_name_] = metadata;
    trackDotSyncOp(i);
    ThreadExecutor::executeInstruction(i);
}

void ThreadToAxiomaticModel::trackDotSyncOp(const Instruction* i) {
    if (i->modifiers_.find("sync") == i->modifiers_.end()) return;

    // Try to parse the membermask, if any.
    std::optional<z3::expr> mask;
    std::string mask_str;
    auto m_it = i->operands_.find("membermask");
    if (m_it != i->operands_.end()) {
        mask_str = m_it->second.name_;
        try {
            uint64_t v = std::stoull(mask_str, nullptr, 0);
            mask = ctx().bv_val(v, 32);
        } catch (...) {
            WARNING("Non-literal membermask " + quote(mask_str) + " on " +
                    i->string_ +
                    "; warp .sync queries will skip this op. The instruction "
                    "handler should raise a more specific error if it needs "
                    "the value.");
        }
    }

    // Bucket by (warpName, mask) so divergent control flow that takes
    // different bar.warp.sync masks doesn't pool participants together
    // and produce false-positive participation violations. For non-mask
    // .sync ops (barrier.cta.sync etc.), bucket by warpName alone; the
    // queries are gated on populated-mask anyway.
    std::string key = thread_id_.warpName();
    unsigned expected = thread_id_.warpSize();
    if (mask.has_value()) {
        key += ":" + mask_str;
        expected = __builtin_popcountll(std::stoull(mask_str, nullptr, 0));
    }

    // PTX: the only threads that may call bar.warp.sync M are those whose
    // lane bit is set in M. Catch a thread calling with its lane absent
    // from the mask.
    if (mask.has_value()) {
        uint64_t mask_val = std::stoull(mask_str, nullptr, 0);
        unsigned lane = thread_id_.threadIdx_x_ % 32;
        if (((mask_val >> lane) & 1) == 0) {
            std::string qname = "Lane " + std::to_string(lane) + " not in " +
                                mask_str + " for " + thread_id_.threadName() +
                                "'s " + i->string_;
            std::string inst_string = i->string_;
            std::string position = positionInfo(i);
            axiomaticModel()->queries_[qname].push_back(Query(
                qname, inst_condition_, true, false, true,
                [lane, mask_str, position, inst_string](z3::model& solution) {
                    (void)solution;
                    return BOLD("Instruction: ") + quote(inst_string) + ".\n" +
                           BOLD("Line: ") + position + ".\n" +
                           BOLD("Problem: ") +
                           "Thread's lane is not named by the membermask"
                           ".\n" +
                           BOLD("Expected: ") + "lane bit set in membermask " +
                           mask_str + ".\n" + BOLD("Actual: ") + "lane " +
                           std::to_string(lane) + " absent from " + mask_str +
                           ".\n" + BOLD("Fix: ") +
                           "Only threads whose lane bit is set in the "
                           "membermask may call bar.warp.sync.";
                }));
        }
    }

    auto it = ptam_->dot_sync_ops_.find(key);
    if (it == ptam_->dot_sync_ops_.end()) {
        it = ptam_->dot_sync_ops_.insert({key, {expected, 0}}).first;
    } else {
        ASSERT(expected == it->second.warp_size_);
    }

    // Per-mask step counter for this thread. A thread that calls bar.warp.sync
    // with different masks (e.g. an ISA2 chain) maintains independent step
    // numbering per mask so the participation check at step N aligns within
    // each (warp, mask) bucket.
    z3::expr& count = syncCounter(dot_sync_op_count_, key);

    it->second.ops_.push_back({inst_name_, i->form_->string_, positionInfo(i),
                               i->string_, inst_condition_, count, mask});
    dot_sync_op_count_max_++;
    it->second.max_sync_op_count_ =
        std::max(it->second.max_sync_op_count_, dot_sync_op_count_max_);

    // Increment count only on truly warp-scoped .sync ops (those carrying a
    // membermask). CTA-level .sync ops (barrier.cta.sync, wgmma...sync.aligned)
    // share these buckets today, but they have no warp-divergence semantics
    // and shouldn't advance the per-warp .sync step number.
    if (mask.has_value()) {
        count = z3::ite(inst_condition_, count + 1, count).simplify();
    }
}

ThreadToAxiomaticModel::AsyncOps& ThreadToAxiomaticModel::asyncOps(
    std::string type) {
    auto i = async_ops_.find(type);
    if (i == async_ops_.end()) {
        i = async_ops_.insert({type, AsyncOps(ctx())}).first;
    }
    return i->second;
}

void ThreadToAxiomaticModel::commitAsyncOps(std::string type) {
    auto& tracker = asyncOps(type);

    tracker.commit_groups_.push_back(
        AsyncOpCommitGroup(tracker.commit_group_count_, inst_condition_));
    auto& commit_group = tracker.commit_groups_.back();
    tracker.commit_group_count_ =
        z3::ite(inst_condition_, tracker.commit_group_count_ + 1,
                tracker.commit_group_count_)
            .simplify();

    for (auto& i : tracker.all_ops_) {
        TrackedAsyncOp t = i;
        t.committed_condition_ =
            (i.execute_condition_ && !i.committed_condition_ && inst_condition_)
                .simplify();
        commit_group.ops_.push_back(t);

        i.committed_condition_ =
            (i.committed_condition_ && !inst_condition_).simplify();
    }
}

void ThreadToAxiomaticModel::waitOnAsyncOps(const Instruction* i,
                                            std::vector<std::string> types,
                                            std::vector<std::string> proxies,
                                            std::string edge_type, unsigned n,
                                            std::string label) {
    ASSERT(!types.empty());

    // Emit the fence node(s) once; each tracker drains its ops against the
    // shared fence so multiple tracker types share a single po position.
    addNode(i, inst_name_, "ImplicitFlagSyncRestrictFence",
            {"acquire", "cta", "generic"}, inst_name_, label);
    addEdge("from_proxy", inst_name_, "GenericProxy");
    addEdge("to_proxy", inst_name_, "GenericProxy");

    for (auto& proxy : proxies) {
        std::string proxy_name = proxyName(proxy, i);
        addNode(i, inst_name_ + "_" + proxy, "ImplicitFlagSyncRestrictFence",
                {"acquire", "cta", proxy}, inst_name_, label);
        addEdge("from_proxy", inst_name_ + "_" + proxy, proxy_name);
        addEdge("to_proxy", inst_name_ + "_" + proxy, proxy_name);
    }

    for (auto& type : types) {
        auto& tracker = asyncOps(type);
        for (auto& g : tracker.commit_groups_) {
            z3::expr wait = inst_condition_ && g.commit_condition_ &&
                            !g.waited_on_condition_ &&
                            asyncGroupOutsideWaitWindow(
                                g.count_, tracker.commit_group_count_, n);
            g.waited_on_condition_ =
                (g.waited_on_condition_ || wait).simplify();

            for (auto& i : g.ops_) {
                z3::expr wait_i = (wait && i.committed_condition_).simplify();

                axiomaticModel()->r(edge_type).add({i.op_, inst_name_}, wait_i);
                for (auto& proxy : proxies) {
                    axiomaticModel()->r(edge_type).add(
                        {i.op_ + proxy, inst_name_ + "_" + proxy}, wait_i);
                }

                if (i.reg_write_.has_value()) {
                    assign(i.reg_write_->reg_,
                           z3::ite(wait_i, i.reg_write_->value_,
                                   operandContents(i.reg_write_->reg_, 0)));
                }
            }
        }
    }
}

void ProgramToAxiomaticModel::init() {
    // .b1024 variables need --experimental; .tma.b1024 tensor maps do not
    auto checkExperimentalType = [](const Object& o) {
        if (o.type_ != "b1024") return;
        std::string msg =
            BOLD("Declaration: ") +
            quote("." + o.space_ + " ." + o.type_ + " " + o.name_) + ".\n" +
            BOLD("Line: ") + "line " + std::to_string(o.line_) + ".\n" +
            BOLD("Problem: ") + "a .b1024 variable is experimental.\n" +
            BOLD("Expected: ") +
            "when --experimental is not set, a type of at most 64 bits, or "
            ".tma.b1024 for a tensor map.\n" +
            BOLD("Actual: ") + "flag is not set and " + quote(o.name_) +
            " is .b1024.\n" + BOLD("Fix: ") +
            "change your program, or re-run NVLitmus with --experimental.";
        ASSERT_MSG(experimental_, msg);
    };
    for (const auto& [name, o] : program_->objects_) {
        checkExperimentalType(o);
    }
    for (auto& g : program_->grids_) {
        for (const auto& [name, o] : g.params_) {
            checkExperimentalType(o);
        }
        for (auto& i : g.insts_) {
            ThreadExecutor::MemoryModelModifiers m;
            m.populateWithDefaults(i.get());
            if (!m.proxy_.empty() && m.proxy_ != "generic") {
                non_generic_proxies_.insert(m.proxy_);
            }
        }
    }
}

void ProgramToAxiomaticModel::finish() {
    AxiomaticModel* m = axiomatic_model_.get();

    if (dump_analysis_) {
        out() << "Adding program relations to model\n";
        out() << "- Adding program barrier ops to model\n";
    }
    Relation access_same_proxy = axiomatic_model_->join("proxy", "~proxy");
    for (auto& b : barrier_ops_) {
        for (auto& i : b.second) {
            for (auto& j : b.second) {
                if (i.is_arrive_ && !j.is_arrive_) {
                    m->r("constructed_sync")
                        .add({i.name_, j.name_},
                             i.condition_ && j.condition_ &&
                                 i.count_ == j.count_ &&
                                 access_same_proxy.get({i.name_, j.name_}));
                }
            }
        }
    }

    // Warp-level .sync divergence and under-participation queries. Only emit
    // them for warps that contain at least one .sync op carrying a populated
    // membermask (i.e. true warp-level synchronization like bar.warp.sync).
    // CTA-level .sync ops (barrier.cta.sync, wgmma...sync.aligned, etc.) are
    // also tracked in dot_sync_ops_ but have no warp-divergence semantics.
    for (auto& s : dot_sync_ops_) {
        bool has_mask = false;
        for (auto& op : s.second.ops_) {
            if (op.membermask_.has_value()) {
                has_mask = true;
                break;
            }
        }

        if (!has_mask) continue;

        // For populated-mask buckets, warp_size_ was set to popcount(mask)
        // by trackDotSyncOp, which is the PTX-required participant count.
        unsigned expected_participants = s.second.warp_size_;

        // If two different threads in a warp don't agree on what the
        // Nth .sync operation executed is, that's a violation.
        z3::expr_vector v(ctx());
        for (auto& i : s.second.ops_) {
            for (auto& j : s.second.ops_) {
                if (i.form_ != j.form_) {
                    v.push_back(i.count_ == j.count_ &&
                                i.condition_ == j.condition_);
                }
            }
        }
        std::string warp_inconsistent_name =
            "Warp " + s.first + " .sync op inconsistent";
        axiomatic_model_->queries_[warp_inconsistent_name].push_back(
            Query(warp_inconsistent_name, z3::mk_or(v), true, false, true));

        // Under-participation is a soft warning, not a hard failure: PTX
        // allows threads to satisfy a bar.warp.sync by exiting before they
        // reach it, so a static count below popcount(mask) only signals a
        // potential issue (genuine under-participation deadlocks if the
        // missing thread is stuck somewhere else, but is fine if it
        // exited). Over-participation by lanes outside the mask is caught
        // by the lane-in-mask check at trackDotSyncOp time.
        if (s.second.ops_.size() < expected_participants) {
            WARNING(s.second.ops_.front().string_ + " at " +
                    s.second.ops_.front().position_ + ": only " +
                    std::to_string(s.second.ops_.size()) + " of " +
                    std::to_string(expected_participants) +
                    " (= popcount(membermask)) threads have a static call to " +
                    "this barrier; the others must reach it or have already "
                    "exited.");
        }
    }

    if (dump_analysis_) {
        out() << "- Adding program po, fence, ops, nodes to model\n";
    }
    m->r("po").add(m->tc("po"));
    m->r("Fence").add(
        m->union_({"PlainFence", "DataSyncRestrictFence",
                   "FlagSyncRestrictFence", "ImplicitFlagSyncRestrictFence"}));
    m->r("Op").add(m->union_({"Read", "Write", "Fence"}));
    m->r("Node").add(m->union_({"Op"}));

    if (dump_analysis_) {
        out() << "- Constraining object addresses\n";
    }
    constrainObjects();

    if (dump_analysis_) {
        out() << "- Adding program assertions to model\n";
    }
    for (auto& a : assertions_) {
        // groups queries as they are inserted
        m->queries_[a.name_].push_back(Query(a.name_, a.expr_, false,
                                             a.expect_reachable_,
                                             !a.expect_reachable_));
    }

    if (dump_analysis_) {
        out() << "- Processing allow/forbid statements\n";
    }
    for (auto& stmt : program_->compound_asserts_) {
        std::string qname = "assertion: line " + std::to_string(stmt.line) +
                            " " + quote(stmt.source);
        ASSERT_MSG(
            !stmt.clauses.empty(),
            "No clauses in allow/forbid statement " + quote(stmt.source));

        auto failMsg = [&](const std::string& problem, const std::string& exp,
                           const std::string& act, const std::string& fix) {
            std::string line = "line " + std::to_string(stmt.line);
            std::string msg = BOLD("Line: ") + line + ".\n";
            msg += BOLD("Problem: ") + problem + ".\n";
            msg += BOLD("Expected: ") + exp + ".\n";
            msg += BOLD("Actual: ") + act + ".\n";
            msg += BOLD("Fix: ") + fix + ".";
            return msg;
        };

        auto resolveLocExpr = [&](const std::string& name) -> z3::expr {
            auto obj_it = program_->objects_.find(name);
            ASSERT_MSG(obj_it != program_->objects_.end(),
                       failMsg("Unknown memory location " + quote(name) +
                                   " in allow/forbid statement",
                               "a declared global or shared variable",
                               quote(name) + " is not declared",
                               "Use a declared global or shared variable"));
            auto& obj = obj_it->second;
            std::string type = obj.type_;
            unsigned bits = typeSizeBits(type);
            auto& fs = m->attr("final_state");
            if (fs.find(name) == fs.end()) {
                z3::expr fv = ctx().bv_const((name + "_final").c_str(), bits);
                fs.insert({name, fv});
                z3::expr addr = objectGenericAddress(obj, 0);
                m->attr("final_state_addr").insert({name, addr});
            }
            return fs.at(name);
        };

        auto resolveRegExpr = [&](const std::string& name) -> z3::expr {
            std::string fs_key = qname + ":" + name;
            auto& fs = m->attr("final_state");
            auto it = fs.find(fs_key);
            ASSERT_MSG(it != fs.end(),
                       failMsg("Register " + quote(name) +
                                   " in allow/forbid statement was not "
                                   "assigned in any thread",
                               "a register that is assigned a value in a "
                               "thread",
                               quote(name) + " is never assigned",
                               "Use a register that is assigned a value in a "
                               "thread"));
            return it->second;
        };

        z3::expr disjunction = ctx().bool_val(false);
        for (auto& clause : stmt.clauses) {
            z3::expr conjunction = ctx().bool_val(true);

            for (auto& expr : clause) {
                z3::expr lhs_val = expr.lhs_kind == ExprKind::Loc
                                       ? resolveLocExpr(expr.lhs)
                                       : resolveRegExpr(expr.lhs);

                auto resolveRhs = [&]() -> z3::expr {
                    if (expr.rhs_kind == ExprKind::Loc)
                        return resolveLocExpr(expr.rhs);
                    if (expr.rhs_kind == ExprKind::Reg)
                        return resolveRegExpr(expr.rhs);
                    unsigned bits = lhs_val.get_sort().bv_size();
                    std::string lit = expr.rhs;
                    // FP literal -> bit-pattern at the comparison width (float
                    // subtype inferred from width: 16=f16, 8=e4m3).
                    if (looksLikeFpLiteral(lit)) {
                        // Prefer the LHS location's declared float type (exact,
                        // e.g. e5m2 / f16x2). Otherwise infer a scalar type
                        // from the width -- ambiguous for e5m2 and packed
                        // 32-bit types, which need a 0f/0d bit literal.
                        std::string fp_type;
                        if (expr.lhs_kind == ExprKind::Loc) {
                            auto oit = program_->objects_.find(expr.lhs);
                            if (oit != program_->objects_.end() &&
                                isFloatType(oit->second.type_)) {
                                fp_type = oit->second.type_;
                            }
                        }
                        if (fp_type.empty()) {
                            static const std::map<unsigned, std::string> w2f = {
                                {64, "f64"},
                                {32, "f32"},
                                {16, "f16"},
                                {8, "e4m3"}};
                            auto it = w2f.find(bits);
                            ASSERT_MSG(
                                it != w2f.end(),
                                failMsg("FP literal " + quote(expr.rhs) +
                                            " compared to an operand whose "
                                            "width (" +
                                            std::to_string(bits) +
                                            " bits) is not a float width",
                                        "an 8/16/32/64-bit operand "
                                        "(e4m3/e5m2/f16/bf16/f32/f64)",
                                        std::to_string(bits) + "-bit operand",
                                        "compare the FP literal against a "
                                        "float-typed register, or use an "
                                        "integer literal"));
                            fp_type = it->second;
                        }
                        convertFpInitializer(lit, fp_type);
                    }
                    int base = intLiteralBase(lit);
                    ASSERT_MSG(
                        integerLiteralFits(lit, base, bits),
                        failMsg("Literal " + quote(expr.rhs) +
                                    " does not fit in the " +
                                    std::to_string(bits) + "-bit operand",
                                "a literal that fits in the operand's width",
                                quote(expr.rhs), "use a smaller literal"));
                    return ctx().bv_val(stollOrUnsigned(lit, nullptr, base),
                                        bits);
                };
                z3::expr rhs_val = resolveRhs();

                auto compare = [&]() -> z3::expr {
                    if (expr.op == "eq") return lhs_val == rhs_val;
                    if (expr.op == "ne") return lhs_val != rhs_val;
                    if (expr.op == "lt") return z3::ult(lhs_val, rhs_val);
                    if (expr.op == "le") return z3::ule(lhs_val, rhs_val);
                    if (expr.op == "gt") return z3::ugt(lhs_val, rhs_val);
                    if (expr.op == "ge") return z3::uge(lhs_val, rhs_val);
                    UNREACHABLE("Unknown comparison operator " +
                                quote(expr.op) + " in " + quote(stmt.source));
                };

                conjunction = conjunction && compare();
            }

            disjunction = disjunction || conjunction;
        }
        bool allow = !stmt.is_forbid;
        m->queries_[qname].push_back(
            Query(qname, disjunction, false, allow, !allow));
    }

    if (dump_analysis_) {
        out() << "Adding program relations finished\n";
    }
}

z3::expr ProgramToModel::objectAddress(const Object& o) {
    return ctx().bv_const(o.name_.c_str(), spaceAddressSizeBits(o.space_));
}

z3::expr ProgramToModel::objectGenericAddress(const Object& o, unsigned cta) {
    z3::expr addr = objectAddress(o);
    if (o.space_ == "shared" || o.space_ == "shared::cta" ||
        o.space_ == "shared::cluster") {
        addr = amap_->ctaWindow(addr.ctx().bv_val(cta, 32)) + addr;
    }
    return amap_->toGeneric(o.space_, addr);
}

z3::expr ProgramToAxiomaticModel::operandConstant(const Object& o) {
    std::string type = o.type_;
    if (type == "mbarrier.b64") type = "b64";
    std::string value = o.initial_value_as_string();

    std::string msg =
        "Expected operand type not given.\n"
        "Expected: a non-zero type string, "
        "Actual: an empty string.\n"
        "Fix: pass non-empty strings to operandConstant.";
    ASSERT_MSG(!type.empty(), msg);
    // 128-bit scalar literals (.b128/.u128/.s128) aren't supported yet, so
    // reject them with the informative UNIMPLEMENTED before the wide-path
    // gate.
    if ((type[0] == 's' || type[0] == 'u' || type[0] == 'b') &&
        type.substr(1) == "128") {
        std::string m =
            BOLD("Declaration: ") + quote(o.to_string()) + ".\n" +
            BOLD("Line: ") + "line " + std::to_string(o.line_) + ".\n" +
            BOLD("Problem: ") + "128b constant parsing not implemented.\n" +
            BOLD("Expected: ") +
            "scalar literal in a 64-bit-or-narrower type (or .tma.b1024 "
            "named-field).\n" +
            BOLD("Actual: ") + "128-bit literal for type ." + type + ".\n" +
            BOLD("Fix: ") + "Use a vector.";
        UNIMPLEMENTED(m);
    }
    // >64-bit initial values go through z3's string numeral path
    // (Z3_mk_numeral accepts decimal only).
    if (typeSizeBits(type) > 64) {
        unsigned bits = typeSizeBits(type);
        z3::expr packed = [&]() {
            int base = intLiteralBase(value);
            const char* start = value.c_str();
            char* end = nullptr;
            errno = 0;
            unsigned long long uv = std::strtoull(start, &end, base);
            if (end != start && (size_t)(end - start) == value.size() &&
                errno != ERANGE) {
                return ctx().bv_val((int64_t)uv, bits);
            }
            ASSERT_MSG(
                base == 10,
                std::string("Wide hex literals are not supported for ") + type +
                    "; pass as decimal, or use a named-field initialiser.");
            return ctx().bv_val(value.c_str(), bits);
        }();
        if (!o.tma_vaddr_var_.empty()) {
            auto it = program_->objects_.find(o.tma_vaddr_var_);
            ASSERT_MSG(it != program_->objects_.end(),
                       std::string("Internal error: tma_vaddr_var '") +
                           o.tma_vaddr_var_ +
                           "' not found in program objects.");
            Tensormap descriptor(packed);
            descriptor.set(Tensormap::Field::GlobalAddress,
                           objectAddress(it->second));
            packed = descriptor.contents_;
        }
        return packed;
    }
    // Integer / float bit-pattern types (floats reach here as their integer
    // bit-pattern via convertFpInitializer; prefixes 'f','e','b'). 128b handled
    // above.
    if (type[0] == 's' || type[0] == 'u' || type[0] == 'b' || type[0] == 'f' ||
        type[0] == 'e') {
        unsigned bits = typeSizeBits(type);
        int base = intLiteralBase(value);
        // stollOrUnsigned parses to int64, so literals up to 64 bits fit.
        size_t pos = 0;
        z3::expr val = ctx().bv_val(stollOrUnsigned(value, &pos, base), bits);

        std::string msg =
            BOLD("Declaration: ") + quote(o.to_string()) + "." +
            BOLD("\nLine: ") + "line " + std::to_string(o.line_) + "." +
            BOLD("\nProblem: ") + "Bad operand literal. " +
            BOLD("\nExpected: ") +
            "Integer or hex literal (FP literals need a float type)." +
            BOLD("\nActual: ") + quote(value) + "." + BOLD("\nFix:") +
            "Make valid literal.";
        ASSERT_MSG(pos == value.size(), msg);
        return val;
    } else {
        std::string msg = BOLD("Declaration: ") + quote(o.to_string()) + "." +
                          BOLD("\nLine: ") + "line " + std::to_string(o.line_) +
                          "." + BOLD("\nProblem: ") + "constant parsing of " +
                          quote(o.type_) + " types not implemented." +
                          BOLD("\nFix:") + " Set the value at runtime instead.";
        UNIMPLEMENTED(msg);
    }
}

// Constrain object allocations, alignment and initial values.
// Before registering virtual allocations for AxiomaticModel, this method must
// guarantee that they are pairwise disjoint and do not wrap around. Pairwise
// virtual nonoverlap constraints establish disjointness, and
// base < base + size excludes address wraparound. Only declared, non-shared
// objects whose sizes fit the int-sized constants used by these constraints are
// registered.
void ProgramToAxiomaticModel::constrainObjects() {
    unsigned g_bits = spaceAddressSizeBits("generic");
    unsigned s_bits = spaceAddressSizeBits("shared");
    z3::expr cluster_end = amap_->shared_size_;
    solver_->addFact(
        z3::ult(amap_->shared_base_, amap_->shared_base_ + cluster_end),
        "The shared window does not wrap around");
    solver_->addFact(
        z3::ule(cluster_end, ctx().bv_val((uint64_t)1 << s_bits, g_bits)),
        "The shared window is no larger than a shared address can reach");

    z3::expr cta_size = z3::zext(amap_->cta_window_size_, g_bits - s_bits);
    for (size_t a = 0; a < amap_->cta_windows_.size(); a++) {
        z3::expr start_a = z3::zext(amap_->cta_windows_[a], g_bits - s_bits);
        solver_->addFact(z3::ule(start_a + cta_size, cluster_end),
                         "The window of CTA " + std::to_string(a) +
                             " is in the cluster window");
        for (size_t b = 0; b < a; b++) {
            z3::expr start_b =
                z3::zext(amap_->cta_windows_[b], g_bits - s_bits);
            solver_->addFact(z3::ule(start_a + cta_size, start_b) ||
                                 z3::ule(start_b + cta_size, start_a),
                             "The windows of CTAs " + std::to_string(b) +
                                 " and " + std::to_string(a) +
                                 " do not overlap");
        }
    }

    /* Constrain the memory allocations */
    if (dump_init_) {
        out() << "====Initial State====\n";
    }
    std::set<unsigned> ctas;
    for (auto& grid : program_->grids_) {
        for (auto& tid : grid.thread_ids_) {
            ctas.insert(tid.ctaID());
        }
    }
    for (auto& g1 : program_->objects_) {
        z3::expr g1_vaddr = objectGenericAddress(g1.second, 0);
        std::string g1_vaddr_str = g1_vaddr.simplify().to_string();
        z3::expr g1_addr = g1_vaddr.simplify();

        /* Make sure the address is properly aligned */
        z3::expr vmask = ctx().bv_val(g1.second.alignment_ - 1,
                                      g1_vaddr.get_sort().bv_size());
        solver_->addFact((g1_vaddr & vmask) == 0,
                         g1.first + " virtual aligment");

        /* Make sure this address doesn't wrap around */
        solver_->addFact(
            z3::ult(g1_vaddr, g1_vaddr + (int)g1.second.sizeBytes()),
            "No wrap " + g1.first);

        if (g1.second.space_ == "shared" || g1.second.space_ == "shared::cta") {
            solver_->addFact(
                z3::ule(z3::zext(objectAddress(g1.second), g_bits - s_bits) +
                            (int)g1.second.sizeBytes(),
                        cta_size),
                g1.first + " is in its CTA's window");
            for (unsigned cta = 1; cta < amap_->cta_windows_.size(); cta++) {
                solver_->addFact(
                    (objectGenericAddress(g1.second, cta) & vmask) == 0,
                    g1.first + " is aligned in CTA " + std::to_string(cta));
            }
        } else if (g1.second.space_ == "shared::cluster") {
            solver_->addFact(amap_->isShared(g1_vaddr),
                             g1.first + " is a shared::cluster object address");
            solver_->addFact(
                amap_->isShared(g1_vaddr + (int)g1.second.sizeBytes() - 1),
                g1_vaddr_str + " + " +
                    std::to_string(g1.second.sizeBytes() - 1) +
                    " is a shared::cluster object address");
        } else {
            solver_->addFact(amap_->isGlobal(g1_vaddr),
                             g1.first + " is global object address");
            solver_->addFact(
                amap_->isGlobal(g1_vaddr + (int)g1.second.sizeBytes() - 1),
                g1_vaddr_str + " + " +
                    std::to_string(g1.second.sizeBytes() - 1) +
                    " < global object address max");
        }

        /* Define initial values, in each CTA's copy of a .shared object */
        std::vector<z3::expr> g1_addrs = {g1_addr};
        if (g1.second.space_ == "shared" || g1.second.space_ == "shared::cta") {
            for (unsigned cta : ctas) {
                if (cta != 0) {
                    g1_addrs.push_back(objectGenericAddress(g1.second, cta));
                }
            }
        }
        if (g1.second.length_ <= 1) {
            z3::expr val = operandConstant(g1.second);
            if (dump_init_) {
                out() << "{ " << g1.second.to_string()
                      << ", addr: " << g1_addr.to_string()
                      << ", solver_val: " << val.to_string() << " }\n";
            }
            for (auto& addr : g1_addrs) {
                axiomatic_model_->initial_values_.push_back({addr, val});
            }
        } else {
            for (unsigned i = 0; i < g1.second.length_; i++) {
                // PTX objects without an explicit initializer are
                // zero-initialized. Array initializers may also omit
                // trailing elements, which are zero-initialized too.
                z3::expr val = ctx().bv_val(g1.second.element(i),
                                            typeSizeBits(g1.second.type_));
                if (dump_init_) {
                    out() << "{ " << g1.second.to_string() << ", addr: "
                          << (g1_addr +
                              (int)(i * typeSizeBytes(g1.second.type_)))
                                 .simplify()
                                 .to_string()
                          << ", solver_val: " << val.to_string() << " }\n";
                }
                for (auto& addr : g1_addrs) {
                    axiomatic_model_->initial_values_.push_back(
                        {addr + (int)(i * typeSizeBytes(g1.second.type_)),
                         val});
                }
            }
        }

        // Make sure this object doesn't overlap with others. The virtual
        // nonoverlap constraints provide the disjointness guarantee relied on
        // by AxiomaticModel::registerVirtualObject().
        for (auto& g2 : program_->objects_) {
            if (&g1 == &g2) {
                break;
            }

            z3::expr g2_vaddr = objectGenericAddress(g2.second, 0);
            solver_->addFact(
                g1_vaddr != g2_vaddr,
                "Distinct virtual addresses " + g1.first + " and " + g2.first);
            solver_->addFact(
                z3::ule(g1_vaddr + (int)g1.second.sizeBytes(), g2_vaddr) ||
                    z3::ule(g2_vaddr + (int)g2.second.sizeBytes(), g1_vaddr),
                "No virtual address overlap of " + g1.first + " and " +
                    g2.first);
        }
    }

    // Register the allocations whose base addresses are constrained above to
    // be pairwise disjoint, so that accesses to different allocations are told
    // apart statically. Shared allocations are left out: their disjointness is
    // not constrained over their generic addresses. Accesses to them, and
    // pointer arithmetic that cannot be resolved within a registered
    // allocation, stay unresolved and are compared by the solver.
    for (const auto& [name, object] : program_->objects_) {
        const bool shared = object.space_ == "shared" ||
                            object.space_ == "shared::cta" ||
                            object.space_ == "shared::cluster";
        // Allocation lengths are encoded through int-sized constants above.
        if (object.declared_ && !shared && object.sizeBytes() <= INT_MAX) {
            axiomatic_model_->registerVirtualObject(
                objectGenericAddress(object, 0), object.sizeBytes());
        }
    }
    if (dump_init_) {
        out() << "====End Initial State====\n";
    }

    // Each access covers the bytes of its data.
    auto& bytes = axiomatic_model_->attr("num_bytes");
    for (auto& i : axiomatic_model_->attr("data")) {
        bytes.insert({i.first, ctx().bv_val(i.second.get_sort().bv_size() / 8,
                                            spaceAddressSizeBits("generic"))});
    }
}
void ThreadExecutor::assign(std::string reg, z3::expr value) {
    auto i = regs_.find(reg);
    if (inst_condition_.is_true() || i == regs_.end()) {
        if (i != regs_.end()) {
            i->second.value_ = value;
        } else {
            Reg r("", reg);
            r.value_ = value;
            regs_.insert({reg, r});
        }
    } else {
        z3::expr old = *i->second.value_;
        // Redeclared in a {} scope with another type (PTX ISA 9.4, {})
        if (!z3::eq(old.get_sort(), value.get_sort())) {
            std::string name = inst_name_ + "_" + reg;
            old = value.is_bool() ? ctx().bool_const(name.c_str())
                                  : ctx().bv_const(name.c_str(),
                                                   value.get_sort().bv_size());
        }
        i->second.value_ = z3::ite(inst_condition_, value, old).simplify();
    }
}

void ThreadExecutor::assign(const Instruction* i, std::string reg,
                            z3::expr value) {
    const auto& op = i->operands_.at(reg);
    auto reg_name = op.name_;
    if (reg_name.find(',') != std::string::npos) {
        std::string token;
        auto flush = [&]() {
            size_t b = token.find_first_not_of(" \t");
            size_t e = token.find_last_not_of(" \t");
            if (b != std::string::npos) {
                assign(token.substr(b, e - b + 1), value);
            }
            token.clear();
        };
        for (char c : reg_name) {
            if (c == ',')
                flush();
            else
                token += c;
        }
        flush();
        return;
    }
    assign(reg_name, extendToRegister(i, reg_name, value));
    auto it = i->modifiers_.find("type");
    if (it != i->modifiers_.end() && !it->second.empty() &&
        value.get_sort().is_bv() &&
        typeSizeBits(it->second) == value.get_sort().bv_size()) {
        regs_.at(reg_name).type_ = it->second;
    }
}

// An ld or cvt result is sign-extended to a wider destination register for a
// signed integer type, zero-extended otherwise (PTX ISA 9.4, "Operand Size
// Exceeding Instruction-Type Size").
z3::expr ThreadExecutor::extendToRegister(const Instruction* i,
                                          const std::string& reg,
                                          z3::expr value) {
    if (!value.is_bv() || (i->opcode_ != "ld" && i->opcode_ != "cvt")) {
        return value;
    }
    for (const Reg& r : grid_->regs_) {
        if (r.name_ != reg) continue;
        unsigned n = value.get_sort().bv_size();
        if (r.vec_ != 1 || typeSizeBits(r.type_) <= n) return value;
        auto t = i->modifiers_.find("dtype");
        if (t == i->modifiers_.end()) t = i->modifiers_.find("type");
        n = typeSizeBits(r.type_) - n;
        bool s = t != i->modifiers_.end() && !typeIsUnsigned(t->second);
        return s ? z3::sext(value, n) : z3::zext(value, n);
    }
    return value;
}

void ThreadExecutor::assignParam(std::string name, int offset, z3::expr value,
                                 const Instruction* i) {
    // FIXME overlapping writes to a param slot are not merged; predicated
    // stores are rejected below.
    bool is_predicated = i != nullptr && !i->predicate_.empty();
    ASSERT_MSG(!is_predicated,
               instrFailMsg(i, "Predicated write to parameter " + quote(name),
                            "an unpredicated store",
                            "the store only happens when " +
                                quote(i->predicate_) + " holds",
                            "Store to the parameter unpredicated"));

    auto p = grid_->local_params_.find(name);
    ASSERT_MSG(p != grid_->local_params_.end(),
               instrFailMsg(i, "Write to undeclared parameter " + quote(name),
                            "a .param variable declared in this function",
                            quote(name) + " is not declared here",
                            "Declare it before storing to it"));

    unsigned bytes =
        value.get_sort().is_bv() ? value.get_sort().bv_size() / 8 : 0;
    unsigned size = p->second.sizeBytes();
    ASSERT_MSG(offset >= 0 && (unsigned)offset + bytes <= size,
               instrFailMsg(i, "Parameter write out of range",
                            "a write within " + quote(name) + ", which is " +
                                std::to_string(size) + " bytes",
                            std::to_string(bytes) + " bytes at offset " +
                                std::to_string(offset),
                            "Write within the declared parameter"));

    auto address = std::make_pair(name, offset);
    param_memory_.erase(address);
    param_memory_.insert({address, value});
}

z3::expr ThreadExecutor::getParamValue(const Operand& op,
                                       const Instruction* i) {
    auto it = param_memory_.find({op.name_, op.offset_});
    ASSERT_MSG(
        it != param_memory_.end(),
        instrFailMsg(i ? std::optional<const Instruction*>(i) : std::nullopt,
                     "No value for parameter " + quote(op.name_) +
                         " at offset " + std::to_string(op.offset_),
                     "the slot to have been written by an earlier st.param",
                     "nothing was stored there",
                     "Store to the slot before passing it to the call"));
    return it->second;
}

z3::expr ThreadExecutor::paramValue(const Instruction* i, const Operand& op,
                                    unsigned bits) {
    auto it = param_memory_.find({op.name_, op.offset_});
    if (it != param_memory_.end()) {
        return it->second;
    }

    auto p = grid_->params_.find(op.name_);
    ASSERT_MSG(p != grid_->params_.end(),
               instrFailMsg(i, "Read of unknown parameter " + quote(op.name_),
                            "a parameter of this function, or a slot written "
                            "by an earlier st.param",
                            quote(op.name_) + " is neither",
                            "Declare it in the parameter list"));

    unsigned bytes = bits / 8;
    unsigned size = p->second.sizeBytes();
    ASSERT_MSG(op.offset_ >= 0 && (unsigned)op.offset_ + bytes <= size,
               instrFailMsg(i, "Parameter access out of range",
                            "an access within " + quote(op.name_) +
                                ", which is " + std::to_string(size) + " bytes",
                            std::to_string(bytes) + " bytes at offset " +
                                std::to_string(op.offset_),
                            "Access within the declared parameter"));

    // An unwritten parameter is unknown byte by byte, so accesses that overlap
    // agree on the bytes they share. A kernel's parameters are shared by every
    // thread in the grid; a device function's are per-thread (PTX ISA 9.4,
    // "Parameter State Space").
    std::optional<z3::expr> v;
    for (unsigned b = 0; b < bytes; b++) {
        int offset = op.offset_ + b;
        std::string slot = op.name_ + "_" + std::to_string(offset);
        if (!grid_->kernel_) {
            slot = currentThread() + "_" + slot;
        }
        z3::expr byte = ctx().bv_const(slot.c_str(), 8);
        // little-endian: the byte at the lowest offset is least significant
        v = v.has_value() ? z3::concat(byte, *v) : byte;
    }
    return *v;
}

z3::expr ThreadExecutor::getParamValue(std::string name, const Instruction* i) {
    return getParamValue(Operand{name}, i);
}

z3::expr ThreadToAxiomaticModel::returnValue(const Instruction* i,
                                             std::string name, unsigned bits) {
    if (name.empty()) {
        name = inst_name_;
    }
    if (bits == 0) {
        bits = returnSizeBits(i);
    }
    return ctx().bv_const((name + "_retval").c_str(), bits);
}

void ThreadToAxiomaticModel::addNode(const Instruction* i, std::string name,
                                     std::string op, MemoryModelModifiers m,
                                     std::string parent, std::string label,
                                     bool program_order) {
    axiomaticModel()->r(op).add(name, inst_condition_);
    defaultModifierHandlers(name, m, i);
    if (program_order) {
        updateProgramOrder({name});
    }

    std::string thread = currentThread();

    axiomaticModel()->r("issued").add({name, thread}, inst_condition_);
    axiomaticModel()->r("parent").add({name, parent}, inst_condition_);

    if (!label.empty()) {
        axiomaticModel()->labels_[name] = label;
    }
}

void ThreadToAxiomaticModel::addEdge(std::string edge, std::string src,
                                     std::string dst,
                                     std::optional<z3::expr> condition) {
    if (condition.has_value()) {
        axiomaticModel()->r(edge).add({src, dst},
                                      inst_condition_ && *condition);
    } else {
        axiomaticModel()->r(edge).add({src, dst}, inst_condition_);
    }
}

void ThreadToAxiomaticModel::addAttr(std::string attr, std::string node,
                                     z3::expr value) {
    axiomaticModel()->attr(attr).insert({node, value});
}

void ThreadToAxiomaticModel::addGenericAddress(std::string node,
                                               z3::expr address) {
    axiomaticModel()->setMemoryAddress(node,
                                       Address::generic(std::move(address)));
}

void ThreadToAxiomaticModel::addStateSpaceRange(std::string node,
                                                std::string space) {
    GenericAddressMap& amap = *program_to_model_->amap_;
    unsigned g_bits = spaceAddressSizeBits("generic");
    unsigned s_bits = spaceAddressSizeBits("shared");
    if (space == "shared::cta") {
        addGenericAddress(node,
                          amap.toGeneric(space, amap.ctaWindow(ctaRank())));
        addAttr("num_bytes", node,
                z3::zext(amap.cta_window_size_, g_bits - s_bits));
    } else {
        addGenericAddress(node, amap.toGeneric(space, ctx().bv_val(0, s_bits)));
        addAttr("num_bytes", node, amap.shared_size_);
    }
}

z3::expr ThreadToAxiomaticModel::lookup(std::string attr, std::string key) {
    auto it = axiomaticModel()->attr(attr).find(key);
    if (it == axiomaticModel()->attr(attr).end()) {
        std::string msg =
            instrFailMsg(std::nullopt, "Unknown key in attribute",
                         "that the key " + quote(key) +
                             " appears in attribute " + quote(attr),
                         "the key does not appear",
                         "pass valid key and attribute to the lookup function");
        ASSERT_MSG(false, msg);
    }
    return it->second;
}

void ProgramToAxiomaticModel::trackVar(
    const std::string& type, const std::string& name,
    const std::string& metadata, int ptx_line, int cuda_line, bool is_location,
    const z3::expr& value, std::optional<std::string> memory_read_node,
    std::optional<z3::expr> path_cond) {
    auto& fs = axiomatic_model_->attr("final_state");
    if (is_location) {
        if (fs.find(name) == fs.end()) {
            unsigned bits = typeSizeBits(type);
            z3::expr fv = ctx().bv_const((name + "_final").c_str(), bits);
            fs.insert({name, fv});
            auto& obj = program_->objects_.at(name);
            z3::expr addr = objectGenericAddress(obj, 0);
            axiomatic_model_->attr("final_state_addr").insert({name, addr});
        }
    } else {
        std::string fs_key = metadata + ":" + name;
        if (fs.find(fs_key) == fs.end()) {
            // final_state holds bit-vectors only, so that allow/forbid
            // comparisons and outcome printing do not need to special-case
            // .pred registers, which are z3 Bools. A true/false .pred becomes
            // the 1-bit value 1/0.
            fs.insert({fs_key, value.is_bool()
                                   ? z3::ite(value, ctx().bv_val(1, 1),
                                             ctx().bv_val(0, 1))
                                   : value});
        }
    }

    Reg var(type, name, metadata, ptx_line, cuda_line, is_location);
    if (memory_read_node.has_value()) {
        var.memory_read_node_ = memory_read_node.value();
    }
    if (path_cond.has_value()) {
        var.path_cond_ = path_cond;
    }
    program_->assertion_regs_.insert(var);
}

void ThreadToAxiomaticModel::trackAssertLoc(const Instruction* i,
                                            std::string operand, z3::expr a,
                                            std::optional<z3::expr> path_cond) {
    if (isLiteral(i, operand)) return;

    std::string type = i->modifiers_.at("type");
    std::string metadata = positionInfo(i) + " " + quote(i->string_);
    int pline = i->ptx_line_;
    int cline = i->cuda_line_;
    if (!quiet_ && cuda_ && cline > 0) {
        metadata = positionInfo(i) + " " +
                   quote(trim(getCudaCodeAtLine(i->cuda_line_ - 1)));
    }

    std::optional<std::string> node = std::nullopt;
    for (const auto& pair : axiomaticModel()->attr("data")) {
        if (pair.second.get_sort().is_bv() && a.get_sort().is_bv() &&
            pair.second.get_sort().bv_size() == a.get_sort().bv_size() &&
            (pair.second == a).simplify().is_true()) {
            node = pair.first;
        }
    }

    ptam_->trackVar(type, operand, metadata, pline, cline, isObject(operand), a,
                    node, path_cond);
}

z3::expr ThreadToAxiomaticModel::objectFinalStateAddress(const Object& obj) {
    return program_to_model_->objectGenericAddress(obj, 0);
}

z3::expr ThreadToAxiomaticModel::resolveAssertOperand(const Instruction* i,
                                                      const std::string& key) {
    std::string name = i->operands_.at(key).name_;
    z3::expr val = operandContents(i, key);
    if (!isObject(name)) return val;

    auto& fs = axiomaticModel()->attr("final_state");
    if (fs.find(name) == fs.end()) {
        auto& obj = program()->objects_.at(name);
        std::string type = i->modifiers_.at("type");
        z3::expr fv =
            ctx().bv_const((name + "_final").c_str(), typeSizeBits(type));
        fs.insert({name, fv});
        axiomaticModel()
            ->attr("final_state_addr")
            .insert({name, objectFinalStateAddress(obj)});
    }
    return fs.at(name);
}

void ThreadToAxiomaticModel::addToExisting(std::string rel, std::string name,
                                           z3::expr value) {
    axiomaticModel()->r(rel).add(name, value);
}

ProgramToAxiomaticModel::ProgramToAxiomaticModel(std::shared_ptr<Solver> solver,
                                                 Program* program)
    : ProgramToModel(std::move(solver), program),
      axiomatic_model_(std::make_shared<AxiomaticModel>(solver_, amap_)),
      exit_condition_(ctx().bool_val(true)) {
    // clang-format off
    proxy_names_ = {
        {"generic", "GenericProxy"},
        {"async", "AsyncProxy"},
        {"surface", "SurfaceProxy"},
        {"texture", "TextureProxy"},
        {"tensormap", "TensormapProxy"},
        {"proxyA", "proxyA"},
        {"proxyB", "proxyB"},
        {"proxyC", "proxyC"},
    };
    // clang-format on
}

void ProgramToAxiomaticModel::executeGrid(Grid* grid, unsigned& inst_num,
                                          bool simpleptx) {
    for (auto& tid : grid->thread_ids_) {
        ThreadToAxiomaticModel s(this, grid, tid, inst_num);
        s.init();
        s.thread_handler_(grid, tid);
        s.execute(simpleptx);

        for (auto& stmt : program_->compound_asserts_) {
            std::string qname = "assertion: line " + std::to_string(stmt.line) +
                                " " + quote(stmt.source);
            for (auto& clause : stmt.clauses) {
                for (auto& expr : clause) {
                    auto track = [&](const std::string& name, ExprKind kind) {
                        if (kind == ExprKind::Loc) {
                            auto& obj = program_->objects_.at(name);
                            trackVar(obj.type_, name, qname, (int)stmt.line, -1,
                                     true, ctx().bool_val(false));
                        } else if (kind == ExprKind::Reg) {
                            auto it = s.regs_.find(name);
                            if (it == s.regs_.end()) return;
                            z3::expr a = *it->second.value_;
                            std::string type = it->second.type_;
                            if (type.empty()) {
                                for (const auto& reg : grid->regs_) {
                                    if (reg.name_ == name) {
                                        type = reg.type_;
                                        break;
                                    }
                                }
                            }
                            if (type.empty()) {
                                unsigned bits = a.get_sort().is_bool()
                                                    ? 1
                                                    : a.get_sort().bv_size();
                                type = (bits == 1)
                                           ? "pred"
                                           : ("b" + std::to_string(bits));
                            }
                            trackVar(type, name, qname, (int)stmt.line, -1,
                                     false, a);
                        }
                    };
                    track(expr.lhs, expr.lhs_kind);
                    if (expr.rhs_kind != ExprKind::Literal)
                        track(expr.rhs, expr.rhs_kind);
                }
            }
        }

        exit_condition_ = (exit_condition_ && s.exit_condition_).simplify();
        if (dump_analysis_) {
            out() << "Thread exit condition is "
                  << toOneLineString(s.exit_condition_) << "\n";
            out() << "All threads' exit condition is "
                  << toOneLineString(exit_condition_) << "\n";
        }
    }
}

void ProgramToModel::execute(bool simpleptx) {
    unsigned inst_num = 0;
    for (auto& g : program_->grids_) {
        executeGrid(&g, inst_num, simpleptx);
    }
    finish();
}

}  // namespace ptx
}  // namespace rubigi
