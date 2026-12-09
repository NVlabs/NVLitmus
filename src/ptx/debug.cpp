// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/debug.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "graphviz.h"
#include "ptx/model.h"
#include "ptx/program.h"
#include "relation.h"

namespace rubigi {
namespace ptx {

namespace {

// We use the facts coming from the solver solution to compute the derived
// relations that we might want to show in the graphs. This guarantees
// consistency between the solution from the simulation and the witness graph.
using EdgeSet = std::set<std::pair<Atom, Atom>>;

// The pairs of the binary relation name that hold in the model, which is
// already solved: the conditions of its relations are constants.
EdgeSet holdingPairs(AxiomaticModel& m, const std::string& name) {
    EdgeSet pairs;
    for (auto s : m.r(name)) {
        if (s.arity() != 2) {
            continue;
        }
        if (s.condition().is_true()) {
            pairs.insert({s.keys().at(0), s.keys().at(1)});
        }
    }
    return pairs;
}

EdgeSet union_(EdgeSet a, const EdgeSet& b) {
    a.insert(b.begin(), b.end());
    return a;
}

EdgeSet difference(const EdgeSet& a, const EdgeSet& b) {
    EdgeSet result;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(),
                        std::inserter(result, result.begin()));
    return result;
}

// The pairs (x, z) such that (x, y) is in a and (y, z) is in b for some y.
EdgeSet join(const EdgeSet& a, const EdgeSet& b) {
    std::map<Atom, std::vector<Atom>> successors;
    for (const auto& [from, to] : b) {
        successors[from].push_back(to);
    }
    EdgeSet result;
    for (const auto& [x, y] : a) {
        auto it = successors.find(y);
        if (it == successors.end()) {
            continue;
        }
        for (const Atom& z : it->second) {
            result.insert({x, z});
        }
    }
    return result;
}

// Adds the pairs reachable in one more step until there are none to add.
EdgeSet transitiveClosure(const EdgeSet& edges) {
    EdgeSet closure = edges;
    while (true) {
        const size_t size = closure.size();
        closure = union_(closure, join(closure, edges));
        if (closure.size() == size) {
            return closure;
        }
    }
}

EdgeSet patternPairs(AxiomaticModel& m) {
    return union_(holdingPairs(m, "release_pattern"),
                  holdingPairs(m, "acquire_pattern"));
}

// The pattern edges that are not implied by other pattern edges:
//   patterns \ (patterns ; tc(patterns))
EdgeSet patternsWithoutImplied(AxiomaticModel& m) {
    const EdgeSet patterns = patternPairs(m);
    return difference(patterns, join(patterns, transitiveClosure(patterns)));
}

// The "sync" edges the graphs draw (red):
//   cause = rel_acq_pairs ∪ patterns ∪ constructed_sync ∪ sc
//   sync  = rel_acq_pairs \ po \ constructed_sync \ (cause ; tc(cause))
EdgeSet syncEdges(AxiomaticModel& m) {
    const EdgeSet rel_acq_pairs = holdingPairs(m, "rel_acq_pairs");
    const EdgeSet constructed_sync = holdingPairs(m, "constructed_sync");
    const EdgeSet cause =
        union_(union_(rel_acq_pairs, patternPairs(m)),
               union_(constructed_sync, holdingPairs(m, "sc")));
    return difference(
        difference(difference(rel_acq_pairs, holdingPairs(m, "po")),
                   constructed_sync),
        join(cause, transitiveClosure(cause)));
}

// A relation holding exactly the given pairs, for GVGraph::labelEdges.
Relation toRelation(AxiomaticModel& m, const EdgeSet& pairs) {
    Relation r(&m, 2);
    for (const auto& [from, to] : pairs) {
        r.add(Atoms{from, to});
    }
    return r;
}

}  // namespace

AxiomaticModelDebug::~AxiomaticModelDebug() = default;

void AxiomaticModelDebug::debugMbarrierUse() {
    // Helper relations used to capture common memory model-related bugs such as
    // double mbarrier init errors.
    Relation(parent_, "double_init", {"Op", "Op"});
    Relation(parent_, "double_inval", {"Op", "Op"});
    Relation(parent_, "access_mbar_during_lifetime", {"Op", "Op"});
    Relation(parent_, "access_mbar_before_lifetime", {"Op", "Op"});
    Relation(parent_, "access_mbar_after_lifetime", {"Op", "Op"});
    Relation(parent_, "access_mbar_no_init", {"Op"});

    // so we can debug when barriers are misused
    AxiomaticModel& m = *parent_;
    auto InterveningWrite = [&m](RelationOrString d, RelationOrString w,
                                 RelationOrString r) {
        Relation validRel = m.join({"cause_loc", w, "cause_loc"});
        Relation invalidRel = m.domain_range(d, "cause_loc", r);

        // ie there are no exeuctions d -cause-> r that are otherwise valid due
        // to an intervening w
        return m.difference(
            {invalidRel, validRel, m.invert(validRel), m.iden()});
    };
    // forbid init;init chains
    Relation di = m.r("double_init");
    di.add(InterveningWrite("InitWrite", "[InvalWrite]", "InitWrite"));

    // forbid inval;inval chains
    Relation div = m.r("double_inval");
    div.add(InterveningWrite("InvalWrite", "[InitWrite]", "InvalWrite"));

    Relation plain_accesses = m.difference({"Op", "MBarrierOp"});
    // forbid init;ld/st;inval chains - 3+ ops
    Relation life = m.r("access_mbar_during_lifetime");
    life.add(InterveningWrite("InitWrite", "[InvalWrite]", plain_accesses));

    // forbid non-mbar being accessed via mbar ops
    Relation mbarOpsLessInits = m.difference("MBarrierOp", "InitWrite");
    Relation mbarOpsLessInvals = m.difference("MBarrierOp", "InvalWrite");
    // No mbar ops outside mbar lifetime
    Relation before = m.r("access_mbar_before_lifetime");
    Relation after = m.r("access_mbar_after_lifetime");
    before.add(
        InterveningWrite(mbarOpsLessInvals, "[InvalWrite]", "InitWrite"));
    after.add(InterveningWrite("InvalWrite", "[InitWrite]", mbarOpsLessInits));

    Relation mbar_users =
        m.difference("MBarrierOp", m.union_("InitWrite", "InvalWrite"));
    Relation users_with_preceding_init = m.intersect(
        mbar_users,
        m.join("InitWrite",
               m.intersect({"cause", "same_va", m.join("proxy", "~proxy")})));
    m.r("access_mbar_no_init")
        .add(m.difference(mbar_users, users_with_preceding_init));
}

GVGraph AxiomaticModelDebug::graph(bool dynamic_edges) {
    bool draw_scope_hierarchy = false;
    bool draw_patterns = true;
    bool draw_patterns_short = true;
    AxiomaticModel& m = *parent_;

    GVGraph g;
    m.labelNodes(g, {},
                 {"Proxy", "GenericProxy", "Node", "Op", "MemoryOp", "Fence",
                  "Scope", "System"});

    if (draw_scope_hierarchy) {
        m.labelNodes(g, {"Scope"});
        m.labelEdges(g, {"subscope"}, "green", true);
        g.labelEdges(m.difference("~issued", m.join("~issued", "po")), "start",
                     "green", true);
    }

    auto po_red = m.difference({"po", m.join("po", "po")});
    auto patterns = m.union_("release_pattern", "acquire_pattern");

    if (draw_patterns) {
        g.labelEdges(toRelation(m, patternsWithoutImplied(m)), "pattern", "",
                     true);
        g.labelEdges(m.difference(po_red, patterns), "po", "gray", true);
    } else {
        if (draw_patterns_short) {
            g.labelEdges(m.intersect(po_red, patterns), "pattern", "", true);
            g.labelEdges(m.difference(po_red, patterns), "po", "gray", true);
        } else {
            g.labelEdges(po_red, "po", "", true);
        }
    }

    g.labelEdges(toRelation(m, syncEdges(m)), "sync", "red");
    g.labelEdges(m.difference("sc", "po"), "sc", "red", true);
    g.labelEdges(m.difference("constructed_sync", "po"), "constructed_sync",
                 "blue", true);
    m.labelEdges(g, {"rmw"}, "green", true);
    m.labelAttrs(g, "Op", {"scope", "proxy"});
    m.labelAttrs(g, "Fence", {"from_proxy", "to_proxy"});

    Relation Thread = m.difference("Scope", m.join("Scope", "~subscope"));
    g.labelClusters(m.range("issued", Thread));

    std::unordered_map<Atom, std::string> mb_data;
    std::unordered_map<Atom, std::string> width;
    Relation mb = m.r("MBarrierOp");
    for (auto i : mb) {
        auto it = m.attr("data").find(i.key());
        if (it != m.attr("data").end()) {
            mb_data[i.key()] = TransactionBarrier(it->second).toString();
        }
    }
    std::unordered_map<Atom, std::string> tm_data;
    Relation tm = m.r("TensormapOp");
    for (auto i : tm) {
        auto it = m.attr("data").find(i.key());
        if (it != m.attr("data").end()) {
            tm_data[i.key()] = Tensormap(it->second).toString();
        }
    }
    // A 128-byte value is a tensor-map, shown by its fields.
    std::unordered_map<Atom, std::string> data;
    Relation plain = m.r("MemoryOp - MBarrierOp - TensormapOp");
    for (auto i : plain) {
        const z3::expr& d = m.attr("data").at(i.key());
        data[i.key()] = d.get_sort().bv_size() == 1024 ? Tensormap(d).toString()
                                                       : toShortString(d);
    }

    if (dynamic_edges) {
        std::unordered_map<Atom, std::string> addresses;
        for (const auto& [node, address] : m.memory_addresses_) {
            addresses[node] = m.address_semantics_.toString(address);
        }
        g.labelAttr(m.r("MemoryOp + DataSyncRestrictFence + "
                        "FlagSyncRestrictFence"),
                    addresses, "vaddr");
        g.labelAttr(m.r("MemoryOp + DataSyncRestrictFence"),
                    m.attr("num_bytes"), "num_bytes");
        g.labelAttr(plain, data, "data");
        g.labelAttr(m.r("MemoryOp & MBarrierOp"), mb_data, "bar_data");
        g.labelAttr(m.r("MemoryOp & TensormapOp"), tm_data, "tensormap_data");
        g.labelNodes(m.r("~rf"), "rf");
        g.labelNodes(m.r("rf"), "rf");
    }

    g.labelSubclusters(m.r("parent"), m.labels_);

    return g;
}

void AxiomaticModelDebug::toHTML(
    std::string title, std::string outcome_str,
    std::unordered_map<std::string, const std::string&> fields) {
    AxiomaticModel& m = *parent_;
    std::string svg_file = graph(true).dumpSVG();

    ASSERT_MSG(!outputPath().empty(),
               "Failed to set up path for dumping HTML: either "
               "NVLITMUS_OUTPUT_PATH or TMPDIR is not set.");
    svg_file = svg_file.substr(outputPath().size() + 1);

    std::string html = R"(
<!DOCTYPE html>
<html lang="en">
    <head>
        <meta charset="UTF-8" />
        <title>NVLitmus Execution</title>
        <style type="text/css">
            table, th, td {
                border: 1px solid;
            }
        </style>
    </head>
    <body>
        <p>)" + title + R"(</p>
        <p>)" + outcome_str +
                       R"(</p>
        <div class="svg-container">
)";
    html += "        <img src=\"" + svg_file + "\" />\n";
    html += "      </div>\n";
    html += "      <div class=\"expansion\">\n";

    for (auto& i : fields) {
        html += "        <details><summary>" + i.first + "</summary><p>\n";
        html += "<pre>" + i.second + "</pre></p></details>\n";
    }
    html += "        <details><summary>Relations</summary><p>\n";
    html += m.relationsHTML();
    html += "        </p></details>\n";
    html += R"(
    </body>
</html>)";

    std::string filename = tempFile("html", "Web-page of results");
    std::ofstream of(filename);
    bool open_file = of.good();
    ASSERT_MSG(open_file, "Could not open tmpfile " + filename);
    of << html;
    bool write_file = of.good();
    ASSERT_MSG(write_file, "Could not write to tmpfile " + filename);
    of.close();

    const char* c = getenv("NVLITMUS_SERVER");
    if (c) {
        std::string server(c);
        std::string gvfile = filename.substr(outputPath().size());
        out() << "See execution graph: " << server << gvfile << "\n";
    } else {
        out() << "See execution graph: " << filename << "\n";
    }
}

// Object name -> state space, for the "statespace" field.
static std::map<std::string, std::string> buildAddrSpaces(
    const Program* program) {
    std::map<std::string, std::string> spaces;
    if (program) {
        for (auto& obj : program->objects_) {
            spaces[obj.first] = obj.second.space_;
        }
    }
    return spaces;
}

// Object (generic) virtual address -> source name, for graph node labels.
// Direct for non-shared, per-CTA toGeneric for shared (mirrors
// lookup_cuda_name).
static std::map<std::string, std::string> buildAddrNames(const Program* program,
                                                         AxiomaticModel& m,
                                                         const z3::model* sol) {
    std::map<std::string, std::string> names;
    if (!program || !sol) {
        return names;
    }
    for (auto& obj : program->objects_) {
        const auto& o = obj.second;
        z3::expr base =
            m.ctx().bv_const(o.name_.c_str(), spaceAddressSizeBits(o.space_));
        if (o.space_ == "shared" || o.space_ == "shared::cta" ||
            o.space_ == "shared::cluster") {
            for (unsigned cta = 0; cta < m.amap_->cta_windows_.size(); cta++) {
                z3::expr g = sol->eval(
                    m.amap_->toGeneric(
                        o.space_,
                        m.amap_->ctaWindow(m.ctx().bv_val(cta, 32)) + base),
                    true);
                names[toShortString(g)] = obj.first;
            }
        } else {
            z3::expr g = sol->eval(base, true);
            if (g.get_sort().bv_size() == 32) {
                g = z3::zext(g, 32);
            }
            names[toShortString(g)] = obj.first;
        }
    }
    return names;
}

// Emit one witnessed execution as execution-graph JSON.
void AxiomaticModelDebug::toJSON(
    std::string title, std::string outcome_str,
    std::unordered_map<std::string, const std::string&> fields,
    const Program* program, const z3::model* solution) {
    AxiomaticModel& m = *parent_;
    std::map<std::string, std::string> addrNames =
        buildAddrNames(program, m, solution);
    std::map<std::string, std::string> addrSpaces = buildAddrSpaces(program);
    ASSERT_MSG(
        !outputPath().empty(),
        BOLD("Problem: ") + "no output directory for the --json graph.\n" +
            BOLD("Expected: ") +
            "NVLITMUS_OUTPUT_PATH or TMPDIR to name a writable directory.\n" +
            BOLD("Actual: ") +
            "neither is set, so the output path is empty.\n" + BOLD("Fix: ") +
            "set NVLITMUS_OUTPUT_PATH=<dir>.");

    auto jstr = [](const std::string& s) {
        return "\"" + jsonEscape(s) + "\"";
    };

    auto present = [&](const std::string& rel) {
        std::set<std::string> ids;
        if (m.relations_.find(rel) == m.relations_.end()) {
            return ids;
        }
        for (auto s : m.r(rel)) {
            if (s.arity() == 1 && s.condition().is_true()) {
                ids.insert(s.key());
            }
        }
        return ids;
    };

    std::set<std::string> ops = present("Op");
    std::set<std::string> reads = present("Read");
    std::set<std::string> writes = present("Write");
    std::set<std::string> mbar = present("MBarrierOp");
    std::set<std::string> tmap = present("TensormapOp");
    std::set<std::string> memops = present("MemoryOp");
    std::set<std::string> initw = present("InitWrite");
    std::set<std::string> invalw = present("InvalWrite");
    std::set<std::string> redread = present("RedRead");
    std::set<std::string> plainF = present("PlainFence");
    std::set<std::string> asyncOpR = present("AsyncOpRestrict");
    std::set<std::string> flagF = present("FlagSyncRestrictFence");
    std::set<std::string> implSyncF = present("ImplicitFlagSyncRestrictFence");
    std::set<std::string> dataF = present("DataSyncRestrictFence");
    std::set<std::string> acq = present("Acquire");
    std::set<std::string> rel = present("Release");
    std::set<std::string> seqcst = present("SeqCst");

    auto typeOf = [&](const std::string& id) -> std::string {
        if (writes.count(id) || initw.count(id) || invalw.count(id)) {
            return "write";
        }
        if (reads.count(id) || redread.count(id)) {
            return "read";
        }
        return "fence";
    };
    auto kindOf = [&](const std::string& id) -> std::string {
        std::vector<std::string> k;
        if (mbar.count(id)) {
            k.push_back("MBarrierOp");
        }
        if (tmap.count(id)) {
            k.push_back("TensormapOp");
        }
        if (initw.count(id)) {
            k.push_back("InitWrite");
        }
        if (invalw.count(id)) {
            k.push_back("InvalWrite");
        }
        if (redread.count(id)) {
            k.push_back("RedRead");
        }
        if (plainF.count(id)) {
            k.push_back("PlainFence");
        }
        if (flagF.count(id)) {
            k.push_back("FlagSyncRestrictFence");
        }
        if (implSyncF.count(id)) {
            k.push_back("ImplicitFlagSyncRestrictFence");
        }
        if (asyncOpR.count(id)) {
            k.push_back("AsyncOpRestrict");
        }
        if (dataF.count(id)) {
            k.push_back("DataSyncRestrictFence");
        }
        std::string out;
        for (size_t i = 0; i < k.size(); i++) {
            if (i) {
                out += ", ";
            }
            out += k[i];
        }
        return out;
    };
    auto rawOrdering = [&](const std::string& id) -> std::string {
        if (seqcst.count(id)) {
            return "sc";
        }
        bool a = acq.count(id), r = rel.count(id);
        if (a && r) {
            return "acq_rel";
        }
        if (a) {
            return "acquire";
        }
        if (r) {
            return "release";
        }
        return "";  // not acq/rel/sc; semOf derives weak vs relaxed from scope
    };
    auto baseOf = [](const std::string& id) {
        auto us = id.find('_');
        return us == std::string::npos ? id : id.substr(0, us);
    };
    // Ordering shown on a node: reads/writes are weak/relaxed (acquire/release
    // live on the separate sync fence nvlitmus splits them into); a scoped
    // access is relaxed, an unscoped/.weak one weak.
    auto semOf = [&](const std::string& id) -> std::string {
        if (std::string o = rawOrdering(id); !o.empty()) {
            return o;
        }
        std::string ty = typeOf(id);
        if (ty != "read" && ty != "write") {
            return "";  // e.g. a proxy fence
        }
        bool scoped = false;
        if (auto lit = m.labels_.find(baseOf(id)); lit != m.labels_.end()) {
            std::string head = lit->second.substr(0, lit->second.find(' '));
            for (size_t p = 0; p <= head.size();) {
                size_t dot = head.find('.', p);
                std::string t = head.substr(
                    p, dot == std::string::npos ? std::string::npos : dot - p);
                if (t == "weak") {
                    return "weak";
                }
                if (t == "relaxed") {
                    return "relaxed";
                }
                if (t == "volatile" || t == "mmio") {
                    return t;
                }
                if (t == "sys" || t == "gpu" || t == "cta" || t == "cluster") {
                    scoped = true;
                }
                if (dot == std::string::npos) {
                    break;
                }
                p = dot + 1;
            }
        }
        return scoped ? "relaxed" : "weak";
    };

    // Scope-instance atom -> PTX level name by deepest component
    // (b=cta, c=cluster, g/d=gpu, t/i=thread); "System" -> "sys".
    auto scopeLevel = [](const std::string& s) -> std::string {
        if (s == "System") {
            return "sys";
        }
        size_t u = s.rfind('_');
        char c = (u == std::string::npos) ? (s.empty() ? '?' : s[0]) : s[u + 1];
        switch (c) {
        case 'b':
            return "cta";
        case 'c':
            return "cluster";
        case 'g':  // gpu within a device
        case 'd':  // whole device == PTX .gpu scope
            return "gpu";
        case 't':
        case 'i':
            return "thread";
        default:
            return s;  // unrecognised form: keep the raw atom
        }
    };

    std::unordered_map<std::string, std::string> scopeOf, proxyOf, threadOf,
        fromProxyOf, toProxyOf;
    if (m.relations_.count("scope")) {
        for (auto s : m.r("scope")) {
            if (s.arity() == 2 && s.condition().is_true()) {
                scopeOf[s.keys().at(0)] = scopeLevel(s.keys().at(1));
            }
        }
    }
    if (m.relations_.count("proxy")) {
        for (auto s : m.r("proxy")) {
            if (s.arity() == 2 && s.condition().is_true()) {
                proxyOf[s.keys().at(0)] = s.keys().at(1);
            }
        }
    }
    if (m.relations_.count("from_proxy")) {
        for (auto s : m.r("from_proxy")) {
            if (s.arity() == 2 && s.condition().is_true()) {
                fromProxyOf[s.keys().at(0)] = s.keys().at(1);
            }
        }
    }
    if (m.relations_.count("to_proxy")) {
        for (auto s : m.r("to_proxy")) {
            if (s.arity() == 2 && s.condition().is_true()) {
                toProxyOf[s.keys().at(0)] = s.keys().at(1);
            }
        }
    }
    if (m.relations_.count("issued")) {
        for (auto s : m.r("issued")) {
            if (s.arity() == 2 && s.condition().is_true()) {
                threadOf[s.keys().at(0)] = s.keys().at(1);
            }
        }
    }

    Attribute& width = m.attr("num_bytes");
    Attribute& data = m.attr("data");

    const std::map<std::string, std::string>& addrToName = addrNames;

    // Evaluate an attribute against the solution and render compactly (else a
    // write of 2 prints as the bitvector literal "#x00000002").
    auto solved = [&](const z3::expr& e) {
        return toShortString(solution ? solution->eval(e, true) : e);
    };

    std::unordered_map<std::string, Address> evaluated_addresses;
    for (const auto& [node, address] : m.memory_addresses_) {
        evaluated_addresses.emplace(
            node, solution ? address.evaluated(*solution) : address);
    }

    auto evaluatedAddress = [&](const std::string& id) -> const Address* {
        auto address = evaluated_addresses.find(id);
        return address == evaluated_addresses.end() ? nullptr
                                                    : &address->second;
    };

    auto addrNum = [&](const std::string& id) -> std::string {
        const Address* address = evaluatedAddress(id);
        if (!address) {
            return "";
        }
        if (address->isGeneric()) {
            return toShortString(address->genericAddress());
        }
        return m.address_semantics_.toString(*address);
    };

    // Parse a decimal string to u64 (errno-based, no exceptions for -fno-rtti).
    auto parseU64 = [](const std::string& s, uint64_t& out) -> bool {
        if (s.empty() ||
            s.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        errno = 0;
        char* end = nullptr;
        out = std::strtoull(s.c_str(), &end, 10);
        return errno == 0 && *end == '\0';
    };
    std::vector<std::pair<uint64_t, std::string>> baseAddrs;
    for (auto& kv : addrToName) {
        uint64_t v;
        if (parseU64(kv.first, v)) {
            baseAddrs.emplace_back(v, kv.second);
        }
    }

    auto resolveAddr = [&](const std::string& id) -> std::string {
        const Address* address = evaluatedAddress(id);
        if (!address) {
            return "";
        }
        if (address->isTmem()) {
            return m.address_semantics_.toString(*address);
        }

        std::string num = toShortString(address->genericAddress());
        if (auto nit = addrToName.find(num); nit != addrToName.end()) {
            return nit->second;
        }
        uint64_t n;
        if (parseU64(num, n)) {
            const std::string* nm = nullptr;
            uint64_t best = 0;
            for (auto& p : baseAddrs) {
                if (p.first <= n && (!nm || p.first > best)) {
                    best = p.first;
                    nm = &p.second;
                }
            }
            // Cap the offset so a far-below base isn't mis-attributed.
            if (nm && n - best > 0 && n - best <= 65536) {
                return *nm + "+" + std::to_string(n - best);
            }
        }
        return m.address_semantics_.toString(*address);
    };

    auto nodeLabel = [&](const std::string& id) {
        std::string ty = typeOf(id);
        std::string out = (ty == "read")    ? "Read"
                          : (ty == "write") ? "Write"
                                            : "Fence";
        if (std::string a = resolveAddr(id); !a.empty()) {
            out += "[" + a + "]";
        }
        // mbarrier/tensormap fields go on a separate row; omit the scalar here.
        bool objFields = (ty == "read" || ty == "write") &&
                         (mbar.count(id) || tmap.count(id));
        if ((ty == "read" || ty == "write") && !objFields) {
            if (auto it = data.find(id); it != data.end()) {
                std::string v = solved(it->second);
                out += "=" + (v.size() > 3 ? std::string("#BIG") : v);
            }
        }
        std::vector<std::string> annot;
        if (ty == "fence") {
            std::string ftag = plainF.count(id)      ? "plain"
                               : dataF.count(id)     ? "data"
                               : flagF.count(id)     ? "flag"
                               : implSyncF.count(id) ? "implicit"
                                                     : "";
            if (!ftag.empty()) {
                annot.push_back(ftag);
            }
            if (asyncOpR.count(id)) {
                annot.push_back("asyncoprestrict");
            }
        }
        std::string ord = semOf(id);
        if (!ord.empty()) {
            annot.push_back(ord);
        }
        if (fromProxyOf.count(id) && toProxyOf.count(id)) {
            annot.push_back(fromProxyOf.at(id) + "->" + toProxyOf.at(id));
        } else if (proxyOf.count(id)) {
            annot.push_back(proxyOf.at(id));
        }
        if (scopeOf.count(id)) {
            annot.push_back(scopeOf.at(id));
        }
        if (!annot.empty()) {
            out += " (";
            for (size_t k = 0; k < annot.size(); k++) {
                if (k) {
                    out += ", ";
                }
                out += annot[k];
            }
            out += ")";
        }
        return out;
    };

    std::stringstream events;
    bool first = true;
    for (const std::string& id : ops) {
        if (!first) {
            events << ",\n";
        }
        first = false;
        events << "    {\"id\": " << jstr(id)
               << ", \"type\": " << jstr(typeOf(id));
        if (std::string k = kindOf(id); !k.empty()) {
            events << ", \"kind\": " << jstr(k);
        }
        std::string ord = semOf(id);
        if (!ord.empty()) {
            events << ", \"ordering\": " << jstr(ord);
        }
        events << ", \"label\": " << jstr(nodeLabel(id));
        if (const Address* address = evaluatedAddress(id); address) {
            std::string num = addrNum(id);
            if (address->isGeneric()) {
                events << ", \"vaddr\": " << jstr(num);
                if (std::string a = resolveAddr(id); !a.empty()) {
                    events << ", \"address\": " << jstr(a);
                    // State space of the accessed declared object. `a` is its
                    // source name, optionally followed by a byte offset.
                    std::string base = a.substr(0, a.find('+'));
                    if (auto sp = addrSpaces.find(base);
                        sp != addrSpaces.end()) {
                        events << ", \"statespace\": " << jstr(sp->second);
                    }
                }
            } else {
                events << ", \"tmem_address\": " << jstr(num)
                       << ", \"address\": " << jstr(num);
            }
        }
        if (std::string ty = typeOf(id); ty == "read" || ty == "write") {
            if (auto it = data.find(id); it != data.end()) {
                z3::expr c =
                    solution ? solution->eval(it->second, true) : it->second;
                // mbarrier/tensormap: emit decoded struct fields as a 2nd row.
                std::string fields, prefix;
                if (mbar.count(id)) {
                    fields = TransactionBarrier(c).toString();
                    prefix = "mbarrier data: ";
                } else if (tmap.count(id) || c.get_sort().bv_size() == 1024) {
                    fields = Tensormap(c).toString();
                    prefix = "TMA descriptor: ";
                    // Resolve the descriptor's vaddr field to a source name.
                    if (size_t vp = fields.find("vaddr:");
                        vp != std::string::npos) {
                        size_t ns = vp + 6;
                        size_t ne = fields.find(',', ns);
                        if (ne == std::string::npos) {
                            ne = fields.size();
                        }
                        std::string num = fields.substr(ns, ne - ns);
                        size_t a = num.find_first_not_of(" \t\n");
                        size_t b = num.find_last_not_of(" \t\n");
                        if (a != std::string::npos) {
                            num = num.substr(a, b - a + 1);
                        }
                        if (auto nit = addrToName.find(num);
                            nit != addrToName.end()) {
                            fields = fields.substr(0, ns) + nit->second +
                                     fields.substr(ne);
                        }
                    }
                }
                if (!fields.empty()) {
                    // collapse to a single row.
                    std::string flat = prefix;
                    for (char ch : fields) {
                        char o = (ch == '\n' || ch == '\t') ? ' ' : ch;
                        if (o == ' ' && (flat.empty() || flat.back() == ' ')) {
                            continue;
                        }
                        flat += o;
                    }
                    events << ", \"fields\": " << jstr(flat);
                } else {
                    events << ", \"value\": " << jstr(solved(it->second));
                }
            }
        }
        if (auto it = width.find(id); it != width.end() && memops.count(id)) {
            events << ", \"size\": " << jstr(toShortString(it->second));
        }
        if (scopeOf.count(id)) {
            events << ", \"scope\": " << jstr(scopeOf.at(id));
        }
        if (proxyOf.count(id)) {
            events << ", \"proxy\": " << jstr(proxyOf.at(id));
        }
        if (fromProxyOf.count(id)) {
            events << ", \"from_proxy\": " << jstr(fromProxyOf.at(id));
        }
        if (toProxyOf.count(id)) {
            events << ", \"to_proxy\": " << jstr(toProxyOf.at(id));
        }
        if (threadOf.count(id)) {
            events << ", \"thread\": " << jstr(threadOf.at(id));
        }
        events << "}";
    }

    // relations (edges): emit every arity-2 relation with present event-event
    // tuples; non-event endpoints drop out via the filter. Core relations are
    // visible by default, the rest hidden toggles.
    static const std::set<std::string> kDefaultVisible = {
        "release_pattern", "acquire_pattern", "constructed_sync", "sync",
        "rmw"};
    // Edge colours mirror graph() (the HTML graph) as {light, dark}; relations
    // graph() does not colour have no entry here.
    static const std::map<std::string, std::pair<std::string, std::string>>
        kEdgeColor = {
            {"release_pattern", {"#000", "#ccc"}},   // graph(): "" (black)
            {"acquire_pattern", {"#000", "#ccc"}},   // graph(): "" (black)
            {"po", {"gray", "#888"}},                // graph(): gray
            {"sc", {"red", "#f66"}},                 // graph(): red
            {"sync", {"red", "#f66"}},               // graph(): "sync" red
            {"constructed_sync", {"blue", "#6af"}},  // graph(): blue
            {"rmw", {"green", "#6d6"}},              // graph(): green
    };
    std::stringstream relations;
    bool firstRel = true;
    // List every relation, empty ones included (stable sidebar toggles).
    auto emitPairs = [&](const std::string& name, const std::string& pairsStr,
                         unsigned count) {
        (void)count;
        if (!firstRel) {
            relations << ",\n";
        }
        firstRel = false;
        relations << "    {\"name\": " << jstr(name) << ", \"pairs\": ["
                  << pairsStr << "]";
        relations << (kDefaultVisible.count(name) ? ", \"visible\": true"
                                                  : ", \"visible\": false");
        if (auto cit = kEdgeColor.find(name); cit != kEdgeColor.end()) {
            relations << ", \"color\": " << jstr(cit->second.first)
                      << ", \"colorDark\": " << jstr(cit->second.second);
        }
        relations << "}";
    };
    // Solution-true event-event tuples of a named relation.
    auto truePairs = [&](const std::string& name) {
        std::vector<std::pair<std::string, std::string>> out;
        if (!m.relations_.count(name)) {
            return out;
        }
        for (auto s : m.r(name)) {
            if (s.arity() != 2) {
                continue;
            }
            z3::expr cond =
                solution ? solution->eval(s.condition(), true) : s.condition();
            if (!cond.is_true()) {
                continue;
            }
            Atoms k = s.keys();
            if (ops.count(k.at(0)) && ops.count(k.at(1))) {
                out.emplace_back(k.at(0), k.at(1));
            }
        }
        return out;
    };
    auto emitRel = [&](const std::string& name) {
        std::stringstream pairs;
        bool firstPair = true;
        unsigned count = 0;
        std::set<std::string> rfTargets;
        for (auto& [a, b] : truePairs(name)) {
            if (name == "parent" && a == b) {
                continue;
            }
            if (!firstPair) {
                pairs << ", ";
            }
            firstPair = false;
            pairs << "[" << jstr(a) << ", " << jstr(b) << "]";
            count++;
            if (name == "rf") {
                rfTargets.insert(b);
            }
        }
        // rf: a read with no source observes the initial value -> "init" edge
        // (an initial-value arrow). 'ops' is sorted -> deterministic.
        if (name == "rf") {
            for (const std::string& id : ops) {
                if (typeOf(id) != "read" || rfTargets.count(id)) {
                    continue;
                }
                if (!firstPair) {
                    pairs << ", ";
                }
                firstPair = false;
                pairs << "[" << jstr("init") << ", " << jstr(id) << "]";
                count++;
            }
        }
        emitPairs(name, pairs.str(), count);
    };
    // Derived "sync" relation the HTML graph() draws (red), see syncEdges().
    std::string syncPairs;
    unsigned syncCount = 0;
    {
        std::stringstream pairs;
        bool firstPair = true;
        for (const auto& [from, to] : syncEdges(m)) {
            if (!(ops.count(from) && ops.count(to))) {
                continue;
            }
            if (!firstPair) {
                pairs << ", ";
            }
            firstPair = false;
            pairs << "[" << jstr(from) << ", " << jstr(to) << "]";
            syncCount++;
        }
        syncPairs = pairs.str();
    }

    // Emit every arity-2 relation the model provides, plus the derived "sync",
    // alphabetically (deterministic; m.relations_ iterates in hash order).
    // internal helpers, not useful in the graph
    const std::set<std::string> exceptions = {"co_inv", "rf_inv", "sc_inv",
                                              "proxy_in", "proxy_out"};
    std::set<std::string> relNames;
    for (auto& kv : m.relations_) {
        if (kv.second.arity() == 2 && !exceptions.count(kv.first)) {
            relNames.insert(kv.first);
        }
    }
    relNames.insert("sync");
    for (const std::string& name : relNames) {
        if (name == "sync") {
            emitPairs("sync", syncPairs, syncCount);
        } else {
            emitRel(name);
        }
    }

    // groupings: box each source instruction's sub-events ("iN", "iN_r", ...).
    std::map<std::string, std::vector<std::string>> groups;
    for (const std::string& id : ops) {
        auto us = id.find('_');
        groups[us == std::string::npos ? id : id.substr(0, us)].push_back(id);
    }
    std::stringstream groupings;
    bool firstGroup = true;
    for (auto& [base, ids] : groups) {
        std::string name = m.labels_.count(base) ? m.labels_.at(base) : base;
        if (!firstGroup) {
            groupings << ",\n";
        }
        firstGroup = false;
        groupings << "    {\"name\": " << jstr(name) << ", \"events\": [";
        bool firstE = true;
        for (const std::string& id : ids) {
            if (!firstE) {
                groupings << ", ";
            }
            firstE = false;
            groupings << jstr(id);
        }
        groupings << "]}";
    }

    std::stringstream json;
    json << "{\n";
    json << "  \"tool\": {\"name\": \"nvlitmus\", \"command\": "
         << jstr("nvlitmus --json") << "},\n";
    json << "  \"result\": " << jstr(title) << ",\n";
    // Outcome text (PASS/FAIL + outcomes), flattened from the HTML markup.
    {
        std::string plain;
        for (size_t i = 0; i < outcome_str.size(); i++) {
            if (outcome_str[i] == '<') {
                size_t j = outcome_str.find('>', i);
                std::string tag = outcome_str.substr(
                    i + 1,
                    (j == std::string::npos ? outcome_str.size() : j) - i - 1);
                if (tag == "br" || tag == "br/" || tag == "/p" || tag == "p") {
                    if (!plain.empty() && plain.back() != '\n') {
                        plain += '\n';
                    }
                }
                i = (j == std::string::npos) ? outcome_str.size() : j;
            } else {
                plain += outcome_str[i];
            }
        }
        size_t b = plain.find_first_not_of("\n ");
        size_t e = plain.find_last_not_of("\n ");
        if (b != std::string::npos) {
            plain = plain.substr(b, e - b + 1);
        }
        if (!plain.empty()) {
            json << "  \"outcome\": " << jstr(plain) << ",\n";
        }
    }
    if (fields.count("PTX")) {
        json << "  \"source\": " << jstr(fields.at("PTX")) << ",\n";
    }
    json << "  \"events\": [\n" << events.str() << "\n  ],\n";
    json << "  \"relations\": [\n" << relations.str() << "\n  ]";
    if (!groupings.str().empty()) {
        json << ",\n  \"groupings\": [\n" << groupings.str() << "\n  ]";
    }
    json << "\n}\n";

    std::string filename = tempFile("json", "JSON of results");
    std::ofstream of(filename);
    bool open_file = of.good();
    ASSERT_MSG(open_file, "Could not open tmpfile " + filename);
    of << json.str();
    bool write_file = of.good();
    ASSERT_MSG(write_file, "Could not write to tmpfile " + filename);
    of.close();

    const char* c = getenv("NVLITMUS_SERVER");
    if (c) {
        std::string server(c);
        std::string jsonfile = filename.substr(outputPath().size());
        out() << "See execution graph: " << server << jsonfile << "\n";
    } else {
        out() << "See execution JSON: " << filename << "\n";
    }
}

}  // namespace ptx
}  // namespace rubigi
