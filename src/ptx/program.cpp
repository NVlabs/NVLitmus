// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/program.h"

#include <climits>
#include <regex>

namespace rubigi {
namespace ptx {

ThreadID::ThreadID(std::string name, std::string layout)
    : threadIdx_x_(0),
      blockDim_x_(1),
      blockIdx_x_(0),
      clusterDim_x_(1),
      clusterIdx_x_(0),
      gridDim_x_(1),
      device_(0),
      grid_id_(0) {
    // New way

    std::string demangled = name;
    if (name.substr(0, 2) == "_Z" && isdigit(name[2])) {
        size_t pos = 2;
        auto len = std::stoi(name.substr(pos));
        ASSERT_MSG(len > 0,
                   "Parsing mangled ThreadID name " + name +
                       " failed.\nHas the compiler name mangling changed?");
        while (isdigit(name[pos])) {
            pos++;
        }
        demangled = name.substr(pos, len);
    }

    // --layout reuses the suffix parser below.
    if (!layout.empty()) {
        demangled += "_" + layout;
    }

    while (true) {
        if (demangled.size() > 8 &&
            demangled.substr(demangled.size() - 7) == "threads") {
            size_t pos = demangled.size() - 7;
            while (pos > 0 && isdigit(demangled[pos - 1])) {
                pos--;
            }
            // stollOrUnsigned + bound: std::stoi aborted on non-numeric/huge.
            int64_t threads = stollOrUnsigned(demangled.substr(pos));
            ASSERT_MSG(
                threads >= 1 && threads <= INT_MAX,
                BOLD("Problem: ") + "the --layout threads-per-block count is " +
                    "not a usable size.\n" + BOLD("Expected: ") +
                    "an integer in 1.." + std::to_string(INT_MAX) + ".\n" +
                    BOLD("Actual: ") + std::to_string(threads) + ".\n" +
                    BOLD("Fix: ") + "give e.g. --layout 2blocks_2threads.");
            blockDim_x_ = threads;

            if (pos <= 1) {
                return;
            }
            demangled = demangled.substr(0, pos - 1);
        } else if (demangled.size() > 7 &&
                   demangled.substr(demangled.size() - 6) == "blocks") {
            size_t pos = demangled.size() - 6;
            while (pos > 0 && isdigit(demangled[pos - 1])) {
                pos--;
            }
            int64_t blocks = stollOrUnsigned(demangled.substr(pos));
            ASSERT_MSG(
                blocks >= 1 && blocks <= INT_MAX,
                BOLD("Problem: ") + "the --layout blocks count is not a " +
                    "usable size.\n" + BOLD("Expected: ") +
                    "an integer in 1.." + std::to_string(INT_MAX) + ".\n" +
                    BOLD("Actual: ") + std::to_string(blocks) + ".\n" +
                    BOLD("Fix: ") + "give e.g. --layout 2blocks_2threads.");
            clusterDim_x_ = blocks;

            if (pos <= 1) {
                return;
            }
            demangled = demangled.substr(0, pos - 1);
        } else {
            break;
        }
    }

    // Old way
    // TODO: refactor this
    const std::regex no_cluster("_Z[-0-9]+d([0-9]+)_b([0-9]+)_t([0-9]+)v");
    const std::regex no_cluster_demangled("d([0-9]+)_b([0-9]+)_t([0-9]+)");
    const std::regex domain(
        "_Z[-0-9]+d([0-9]+)_s([0-9]+)_b([0-9]+)_t([0-9]+)v");
    const std::regex domain_demangled(
        "d([0-9]+)_s([0-9]+)_b([0-9]+)_t([0-9]+)");
    const std::regex cluster(
        "_Z[-0-9]+d([0-9]+)_c([0-9]+)_b([0-9]+)_t([0-9]+)v");
    const std::regex cluster_demangled(
        "d([0-9]+)_c([0-9]+)_b([0-9]+)_t([0-9]+)");
    const std::regex grid(
        "_Z[-0-9]+d([0-9]+)_g([0-9]+)_c([0-9]+)_b([0-9]+)_t([0-9]+)v");
    const std::regex grid_demangled(
        "d([0-9]+)_g([0-9]+)_c([0-9]+)_b([0-9]+)_t([0-9]+)");
    const std::regex grid_no_cluster(
        "_Z[-0-9]+d([0-9]+)_g([0-9]+)_b([0-9]+)_t([0-9]+)v");
    const std::regex grid_no_cluster_demangled(
        "d([0-9]+)_g([0-9]+)_b([0-9]+)_t([0-9]+)");
    const std::regex device("_Z[-0-9]+d([0-9]+)_.*");
    const std::regex no_device_no_cluster(
        "_Z[-0-9]+g([0-9]+)_b([0-9]+)_t([0-9]+)v");
    const std::regex no_device_no_cluster_demangled(
        "g([0-9]+)_b([0-9]+)_t([0-9]+)");
    std::smatch match;
    if (std::regex_match(name, match, no_cluster)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
        blockIdx_x_ = std::stoi(match[2]);
        threadIdx_x_ = std::stoi(match[3]);
    } else if (std::regex_match(name, match, domain_demangled)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
        blockIdx_x_ = std::stoi(match[3]);
        threadIdx_x_ = std::stoi(match[4]);
    } else if (std::regex_match(name, match, domain)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
        blockIdx_x_ = std::stoi(match[3]);
        threadIdx_x_ = std::stoi(match[4]);
    } else if (std::regex_match(name, match, no_cluster_demangled)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
        blockIdx_x_ = std::stoi(match[2]);
        threadIdx_x_ = std::stoi(match[3]);
    } else if (std::regex_match(name, match, cluster)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
        clusterIdx_x_ = std::stoi(match[2]);
        blockIdx_x_ = std::stoi(match[3]);
        threadIdx_x_ = std::stoi(match[4]);
    } else if (std::regex_match(name, match, cluster_demangled)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
        clusterIdx_x_ = std::stoi(match[2]);
        blockIdx_x_ = std::stoi(match[3]);
        threadIdx_x_ = std::stoi(match[4]);
    } else if (std::regex_match(name, match, no_device_no_cluster)) {
        grid_id_ = std::stoi(match[1]);
        blockIdx_x_ = std::stoi(match[2]);
        threadIdx_x_ = std::stoi(match[3]);
    } else if (std::regex_match(name, match, no_device_no_cluster_demangled)) {
        grid_id_ = std::stoi(match[1]);
        blockIdx_x_ = std::stoi(match[2]);
        threadIdx_x_ = std::stoi(match[3]);
    } else if (std::regex_match(name, match, grid)) {
        device_ = std::stoi(match[1]);
        grid_id_ = std::stoi(match[2]);
        clusterIdx_x_ = std::stoi(match[3]);
        blockIdx_x_ = std::stoi(match[4]);
        threadIdx_x_ = std::stoi(match[5]);
    } else if (std::regex_match(name, match, grid_demangled)) {
        device_ = std::stoi(match[1]);
        grid_id_ = std::stoi(match[2]);
        clusterIdx_x_ = std::stoi(match[3]);
        blockIdx_x_ = std::stoi(match[4]);
        threadIdx_x_ = std::stoi(match[5]);
    } else if (std::regex_match(name, match, grid_no_cluster)) {
        device_ = std::stoi(match[1]);
        grid_id_ = std::stoi(match[2]);
        blockIdx_x_ = std::stoi(match[3]);
        threadIdx_x_ = std::stoi(match[4]);
    } else if (std::regex_match(name, match, grid_no_cluster_demangled)) {
        device_ = std::stoi(match[1]);
        grid_id_ = std::stoi(match[2]);
        blockIdx_x_ = std::stoi(match[3]);
        threadIdx_x_ = std::stoi(match[4]);
    } else if (std::regex_match(name, match, device)) {
        device_ = std::stoi(match[1]);
        grid_id_ = device_;
    } else if (simpleptx_) {
        RAISE(std::string("Parser Error! Bad thread ID.\n") +
              BOLD("Problem: ") + "id " + quote(name) +
              " does not match thread ID format.\n" + BOLD("Expected: ") +
              "d[i]_s[j]_g[k]_c[l]_b[m]_t[n] where s,g, and c are optional.\n" +
              BOLD("Actual: ") + quote(name) + ".\n");
    }
}

std::string ThreadID::deviceName() {
    return "d" + std::to_string(device_);
}

std::string ThreadID::gridName() {
    return deviceName() + "_g" + std::to_string(grid_id_);
}

std::string ThreadID::clusterName() {
    return gridName() + "_c" + std::to_string(clusterIdx_x_);
}

std::string ThreadID::blockName() {
    return clusterName() + "_b" + std::to_string(blockIdx_x_);
}

std::string ThreadID::warpGroupName() {
    return clusterName() + "_wg" + std::to_string(blockIdx_x_ / 4 * 4);
}

std::string ThreadID::warpName() {
    return blockName() + "_w" + std::to_string(threadIdx_x_ / 32 * 32);
}

std::string ThreadID::threadName() {
    return blockName() + "_t" + std::to_string(threadIdx_x_);
}

unsigned ThreadID::warpSize() {
    unsigned warp_thread = threadIdx_x_ / 32 * 32;
    unsigned total = block_threads_ ? block_threads_ : blockDim_x_;
    return std::min(32u, total - warp_thread);
}

bool ThreadID::operator==(const ThreadID& other) const {
    return threadIdx_x_ == other.threadIdx_x_ &&
           blockDim_x_ == other.blockDim_x_ &&
           blockIdx_x_ == other.blockIdx_x_ &&
           clusterDim_x_ == other.clusterDim_x_ &&
           clusterIdx_x_ == other.clusterIdx_x_ && grid_id_ == other.grid_id_ &&
           gridDim_x_ == other.gridDim_x_ && device_ == other.device_;
}

ThreadIDs::ThreadIDs(ThreadID first) : first_(first) {}

ThreadIDs::Iterator ThreadIDs::begin() {
    return Iterator(this);
}

ThreadIDs::Iterator ThreadIDs::end() {
    return Iterator(nullptr);
}

ThreadIDs::Iterator::Iterator(ThreadIDs* parent)
    : self_(parent ? std::make_shared<ThreadID>(parent->first_) : nullptr) {}

ThreadIDs::Iterator& ThreadIDs::Iterator::operator++() {
    self_->threadIdx_x_++;
    if (self_->threadIdx_x_ < self_->blockDim_x_) {
        return *this;
    }
    self_->threadIdx_x_ = 0;

    self_->blockIdx_x_++;
    if (self_->blockIdx_x_ < self_->clusterDim_x_) {
        return *this;
    }
    self_->blockIdx_x_ = 0;

    self_->clusterIdx_x_++;
    if (self_->clusterIdx_x_ < self_->gridDim_x_) {
        return *this;
    }

    self_.reset();
    return *this;
}

ThreadID& ThreadIDs::Iterator::operator*() {
    return *self_;
}

bool ThreadIDs::Iterator::operator==(const ThreadIDs::Iterator& other) const {
    return (!self_ && !other.self_) ||
           (self_ && other.self_ && *self_ == *other.self_);
}

bool ThreadIDs::Iterator::operator!=(const ThreadIDs::Iterator& other) const {
    return !(*this == other);
}

Grid::Grid(std::string name, std::string layout)
    : name_(name), thread_ids_(ThreadID(name, layout)) {}

std::string printable(std::string s) {
    for (auto& c : s) {
        if (!isalnum(c)) {
            c = '_';
        }
    }
    return s;
}

void Grid::calculateBasicBlocks() {
    std::map<std::string, BasicBlock>::iterator current_basic_block_ =
        basic_blocks_.insert({"@entry", {}}).first;

    if (dump_analysis_) {
        out() << "digraph for grid " + name_ + " {\n";
    }
    bool ctrl_flow = false;

    for (auto& i : insts_) {
        if (i->opcode_ == "label") {
            // drop the ':'
            std::string label = i->string_.substr(0, i->string_.size() - 1);

            if (dump_analysis_) {
                ctrl_flow = true;
                out() << "  " << printable(label) << " [label=\"" << label
                      << "\"];\n";
            }

            if (current_basic_block_ != basic_blocks_.end()) {
                current_basic_block_->second.successors_.insert(label);
                current_basic_block_->second.fallthrough_successor_ = label;
                if (dump_analysis_) {
                    ctrl_flow = true;
                    out() << "  " << printable(current_basic_block_->first)
                          << " -> " << printable(label)
                          << " [label=\"fallthrough\"];\n";
                }
            }

            auto r = basic_blocks_.insert({label, {}});
            ASSERT_MSG(r.second, "Duplicate basic block " + label);
            current_basic_block_ = r.first;
        } else if (current_basic_block_ == basic_blocks_.end()) {
            // After an unconditional bra or ret and before any label: never
            // executed (PTX ISA 9.4, bra and ret), so dropped below
            i.reset();
        } else {
            current_basic_block_->second.insts_.push_back(i);

            bool is_control_flow = false;
            if (i->opcode_ == "bra") {
                std::string target = i->operands_.at("tgt").name_;
                current_basic_block_->second.successors_.insert(target);
                is_control_flow = true;
                if (dump_analysis_) {
                    ctrl_flow = true;
                    out() << "  " << printable(current_basic_block_->first)
                          << " -> " << printable(target)
                          << " [label=\"branch\"];\n";
                }
            } else if (i->opcode_ == "ret") {
                is_control_flow = true;
            }

            if (is_control_flow && i->predicate_.empty()) {
                current_basic_block_ = basic_blocks_.end();
                if (dump_analysis_) {
                    ctrl_flow = true;
                    out() << "  // unconditional control flow change\n";
                }
            }
        }
    }

    if (dump_analysis_) {
        if (!ctrl_flow) {
            out() << "  " << "<empty - no control flow/loops>;\n";
        }
        out() << "}\n";
    }

    insts_.erase(std::remove(insts_.begin(), insts_.end(), nullptr),
                 insts_.end());

    // Translate successors into predecessors
    for (auto& [name, bb] : basic_blocks_) {
        for (auto& s : bb.successors_) {
            basic_blocks_.at(s).predecessors_.insert(name);
        }
    }
}

void Grid::calculateDominators() {
    // TODO Lengauer and Tarjan for an almost-linear version of this

    for (auto& [n1, bb1] : basic_blocks_) {
        for (auto& [n2, bb2] : basic_blocks_) {
            dominators_[n1].insert(n2);
        }
    }
    dominators_["@entry"] = {"@entry"};

    bool changes = true;
    while (changes) {
        changes = false;
        for (auto& [name, bb] : basic_blocks_) {
            std::set<std::string> to_remove;
            for (auto& p : bb.predecessors_) {
                for (auto& d : dominators_[name]) {
                    if (d != name &&
                        dominators_[p].find(d) == dominators_[p].end()) {
                        changes = true;
                        to_remove.insert(d);
                    }
                }
            }

            for (auto& i : to_remove) {
                dominators_[name].erase(dominators_[name].find(i));
            }
        }
    }
}

void Grid::calculateBackedges() {
    for (auto& [name, bb] : basic_blocks_) {
        for (auto& s : bb.successors_) {
            if (dominators_[name].find(s) != dominators_[name].end()) {
                backedges_.insert({name, s});
            }
        }
    }

    if (dump_analysis_) {
        for (auto& i : backedges_) {
            out() << "Backedge: " << i.first << " -> " << i.second << "\n";
        }
    }
}

void Grid::calculateExecutionOrder() {
    // DFS topsort, skipping backedges
    std::set<std::string> temp, perm;
    std::function<void(std::string)> visit;
    visit = [&](std::string n) {
        if (perm.find(n) != perm.end()) {
            return;
        }
        ASSERT_MSG(temp.find(n) == temp.end(), "Cyclic unstructured CFG?");
        temp.insert(n);
        for (auto& s : basic_blocks_.at(n).successors_) {
            if (backedges_.find({n, s}) == backedges_.end()) {
                visit(s);
            }
        }
        temp.erase(n);
        perm.insert(n);
        execution_order_.push_back(n);
    };

    for (auto& i : basic_blocks_) {
        if (perm.find(i.first) != perm.end()) {
            continue;
        }
        if (temp.find(i.first) != temp.end()) {
            continue;
        }
        visit(i.first);
    }

    ASSERT_MSG(execution_order_.size() == basic_blocks_.size(),
               "The number of basic blocks must match the number of permuted "
               "executions.");

    std::reverse(execution_order_.begin(), execution_order_.end());

    if (dump_analysis_) {
        for (auto& i : execution_order_) {
            out() << "Execution order: " << i << "\n";
        }
    }
}

void Grid::calculate() {
    calculateBasicBlocks();
    calculateDominators();
    calculateBackedges();
    calculateExecutionOrder();
}

void Program::calculate() {
    // Record the total thread count per block on each sibling ThreadID.
    // Don't touch blockDim_x_: the ThreadIDs::Iterator uses blockDim_x_
    // to expand one Grid into N instances (the cuda-derived path), and
    // sptx tests have one Grid per thread function (blockDim_x_=1).
    // warpSize() and the warp-.sync queries read block_threads_ to see
    // the real thread count for the block, so derived warp_id and
    // lane_id are sane: warp_id = threadIdx_x_ / 32, lane_id = % 32.
    std::map<std::string, unsigned> max_tidx_per_block;
    for (auto& g : grids_) {
        g.calculate();
        auto& tid = g.thread_ids_.first_;
        std::string key = tid.blockName();
        max_tidx_per_block[key] =
            std::max(max_tidx_per_block[key], tid.threadIdx_x_ + 1);
    }
    for (auto& g : grids_) {
        auto& tid = g.thread_ids_.first_;
        tid.block_threads_ = max_tidx_per_block[tid.blockName()];
    }
}

}  // namespace ptx
}  // namespace rubigi
