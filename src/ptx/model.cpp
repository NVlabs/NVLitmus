// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/model.h"

#include <utility>

namespace rubigi {
namespace ptx {

AxiomaticModel::AxiomaticModel(std::shared_ptr<Solver> solver,
                               std::shared_ptr<GenericAddressMap> amap)
    : RelationalModel(solver),
      amap_(amap),
      address_semantics_(amap_),
      debug_(std::make_unique<AxiomaticModelDebug>(this)) {
    Relation Node(this, "Node", 1);
    Node.subdivide({"Op"});
    r("Op").subdivide({"Read", "Write", "Fence"});
    r("Fence").subdivide({
        // Unrestricted. e.g. fence.release.cta;
        "PlainFence",
        // Restricted to an address range: [addr, addr+len), or a state space's
        // addresses. e.g.
        //   fence.proxy.tensormap::generic.acquire.gpu [tmap], 128;
        //   fence.acquire.sync_restrict::shared::cluster.cluster;
        "DataSyncRestrictFence",
        // Restricted to a specific sync-variable VA; synthesized from
        // ld.acquire/st.release. e.g. st.release.cta.u32 [flag], 1;
        "FlagSyncRestrictFence",
        // Restricted to an implicit, unnamed sync variable (barriers, async
        // commit/wait). e.g. cp.async.wait_all;
        "ImplicitFlagSyncRestrictFence",
    });
    // Restricted to the earlier ops of its async thread. e.g. st.async's
    // completion fence.
    Relation(this, "AsyncOpRestrict", {"ImplicitFlagSyncRestrictFence"});

    Relation(this, "MBarrierOp", {"Op"});
    Relation(this, "TensormapOp", {"Op"});

    Relation(this, "Scope", 1);
    Relation(this, "System", {"Scope"});
    Relation Proxy(this, "Proxy", 1);

    Relation RedRead(this, "RedRead", {"Read"});
    Relation InitWrite(this, "InitWrite", {"Write"});
    Relation InvalWrite(this, "InvalWrite", {"Write"});
    Relation(this, "init_on_declared_mb", {"InitWrite"});
    Relation(this, "MBarrierUndefined", {"Write"});

    Relation(this, "Acquire", {"Op"});
    Relation(this, "Release", {"Op"});
    Relation(this, "SeqCst", {"Fence"});

    Relation(this, "po", {"Node", "Node"});
    Relation(this, "constructed_sync", {"Node", "Node"});
    Relation(this, "async_fork", {"Node", "Node"});

    Relation(this, "rmw", {"Read", "Write"});

    Relation(this, "parent", {"Node", "Node"});
    Relation(this, "subscope", {"Scope", "Scope"});
    Relation(this, "scope", {"Op", "Scope"});
    Relation(this, "issued", {"Node", "Scope"});
    Relation(this, "proxy", {"Op", "Proxy"});
    Relation(this, "from_proxy", {"Fence", "Proxy"});
    Relation(this, "to_proxy", {"Fence", "Proxy"});

    addAttribute("num_bytes");
    addAttribute("data");
    addAttribute("final_state");  // location/register name -> symbolic final
                                  // value (z3::expr)
    addAttribute("final_state_addr");  // location name -> generic virtual
                                       // address (z3::expr)

    Relation GenericProxy(this, "GenericProxy", {"Proxy"});
    GenericProxy.add("GenericProxy");
    Proxy.add("GenericProxy");
    Proxy.add("AsyncProxy");
    Proxy.add("TextureProxy");
    Proxy.add("SurfaceProxy");
    Proxy.add("TensormapProxy");  // for TMA descriptors aka tensormaps
    // Illustrative proxies for docs and tests; not PTX.
    Proxy.add("proxyA");
    Proxy.add("proxyB");
    Proxy.add("proxyC");
}

AxiomaticModel::AxiomaticModel(const AxiomaticModel& other)
    : RelationalModel(other),
      amap_(other.amap_),
      address_semantics_(amap_),
      memory_addresses_(other.memory_addresses_),
      initial_values_(other.initial_values_),
      declared_mb_decl_lines_(other.declared_mb_decl_lines_),
      debug_(std::make_shared<AxiomaticModelDebug>(this)),
      virtual_objects_(other.virtual_objects_) {}

void AxiomaticModel::setMemoryAddress(const std::string& node,
                                      Address address) {
    memory_addresses_.insert_or_assign(node, std::move(address));
}

const Address* AxiomaticModel::getMemoryAddress(const std::string& node) const {
    auto address = memory_addresses_.find(node);
    return address == memory_addresses_.end() ? nullptr : &address->second;
}

// Register one virtual allocation so that accesses to it can be told apart
// from accesses to other allocations without the solver. This relies on the
// registered allocations being pairwise disjoint and not wrapping around the
// address space, which ProgramToAxiomaticModel::constrainObjects() asserts for
// the base addresses it registers. Disjointness holds in every model through
// those constraints over symbolic bases, so only the size is checked here.
void AxiomaticModel::registerVirtualObject(z3::expr base, unsigned size_bytes) {
    ASSERT_MSG(base.is_bv() &&
                   base.get_sort().bv_size() == spaceAddressSizeBits("generic"),
               "Virtual-object bases must be generic addresses.");
    if (size_bytes == 0) return;
    virtual_objects_.push_back({base.simplify(), size_bytes});
}

// Given an address, it resolves the accessed registered virtual allocation and
// a constant byte offset from its base address, only if it lies within it.
// Returns nullopt for non generic or unresolved addresses, unknown or negative
// offsets, and out-of-bounds accesses. Relies on the guarantees documented in
// registerVirtualObject().
std::optional<AxiomaticModel::VirtualLocation>
AxiomaticModel::resolveVirtualLocation(const Address& address) const {
    if (!address.isGeneric()) return std::nullopt;

    const auto& addr = address.genericAddress();
    for (size_t i = 0; i < virtual_objects_.size(); ++i) {
        const auto& object = virtual_objects_[i];
        z3::expr from_base = (addr - object.base).simplify();
        // Skip this object unless the access is a constant offset from its
        // base. Whether that offset lies within the object is checked below.
        if (!from_base.is_numeral()) continue;
        uint64_t offset = from_base.get_numeral_uint64();
        if (offset < object.size_bytes) {
            return VirtualLocation{i, offset};
        }
    }
    return std::nullopt;
}

bool AxiomaticModel::distinctVirtualAddresses(const std::string& a,
                                              const std::string& b) {
    auto location = [this](const std::string& node) {
        auto it = virtual_locations_.find(node);
        if (it == virtual_locations_.end()) {
            const Address* address = getMemoryAddress(node);
            it = virtual_locations_
                     .emplace(node, address ? resolveVirtualLocation(*address)
                                            : std::nullopt)
                     .first;
        }
        return it->second;
    };
    const auto lhs = location(a);
    const auto rhs = location(b);
    return lhs && rhs && !(*lhs == *rhs);
}

const Address& AxiomaticModel::assertMemoryAddress(
    const std::string& node) const {
    const Address* address = getMemoryAddress(node);
    ASSERT_MSG(address, "No memory address for node " + node);
    return *address;
}

std::shared_ptr<AxiomaticModel> AxiomaticModel::solvedCopy(
    const z3::model& solution) {
    auto model = std::make_shared<AxiomaticModel>(*this);
    RelationalModel::solved(model.get(), solution);
    model->memory_addresses_.clear();
    for (const auto& [node, address] : memory_addresses_) {
        model->memory_addresses_.insert_or_assign(node,
                                                  address.evaluated(solution));
    }
    return model;
}

Bool AxiomaticModel::properlyAligned() {
    z3::expr_vector v(ctx());

    auto& bytes = attr("num_bytes");
    auto& data = attr("data");

    for (auto i : r("MemoryOp")) {
        const Address& address = assertMemoryAddress(i.key());

        z3::expr i_bytes = bytes.at(i.key());
        z3::expr fact1 = address_semantics_.properlyAligned(address, i_bytes);
        z3::expr fact2 = address_semantics_.accessWidthMatchesData(
            address, i_bytes, data.at(i.key()).get_sort().bv_size());
        if (dump_analysis_) {
            // simplify sub expressions only when debugging - slow
            fact1 =
                address_semantics_.properlyAligned(address, i_bytes).simplify();
            fact2 =
                address_semantics_
                    .accessWidthMatchesData(
                        address, i_bytes, data.at(i.key()).get_sort().bv_size())
                    .simplify();
            if (fact1.simplify().is_false()) {
                out() << "Bad alignment constraint for node " + i.key() +
                             " (should be true):\n"
                      << fact1.to_string() << "\n";
            }
            if (fact2.simplify().is_false()) {
                out() << "Bad alignment constraint for node " + i.key() +
                             " (should be true):\n"
                      << fact2.to_string() << "\n";
            }
        }
        v.push_back(z3::implies(i.condition(), fact1));
        v.push_back(z3::implies(i.condition(), fact2));
    }

    z3::expr r = z3::mk_and(v).simplify();
    bool alignment_check = !r.is_false();  // not trivially false
    ASSERT_MSG(alignment_check,
               "Alignment check failed! Program using unaligned addresses.");

    return r;
}

// Defines base relations and constraints that must apply
void AxiomaticModel::defineBaseRelations() {
    // Base relations and communicating relations
    addRelation("rf", subset("Write * Read"));
    addRelation("co", subset("Write * Write"));
    Relation FenceSC = intersect("Fence", "SeqCst");
    Relation sc_base = difference(cross(FenceSC, FenceSC), iden());
    addRelation("sc", subset(sc_base));
    addRelation("co_inv", invert("co"));
    addRelation("rf_inv", invert("rf"));
    addRelation("sc_inv", invert("sc"));
    Relation ReadInit = difference("Read", join("Write", "rf"));
    addRelation("MemoryOp", "Read + Write");
    auto MemoryOp2 = cross("MemoryOp", "MemoryOp");

    // Shared memory and TMEM are CTA-local, so accesses from different
    // clusters are never to the same location. A shared address names a
    // location in the issuer's CTA or, via .shared::cluster, in another CTA
    // of the issuer's cluster; it cannot name another cluster. A TMEM
    // address is likewise relative to a CTA of the issuer's cluster (the
    // issuer's CTA or its peer). Exclude cross-cluster pairs from same_va.
    Relation op_to_cluster = join({"issued", "~subscope", "~subscope"});
    Relation same_cluster = join(op_to_cluster, invert(op_to_cluster));
    Relation both_cta_local = filter(MemoryOp2, [this](Singleton s) {
        const Address* a = getMemoryAddress(s.keys()[0]);
        const Address* b = getMemoryAddress(s.keys()[1]);
        if (!a || !b) {
            return ctx().bool_val(false);
        }
        return (address_semantics_.ownerIsClusterRelative(*a) &&
                address_semantics_.ownerIsClusterRelative(*b))
            .simplify();
    });
    addRelation("cross_cluster_cta_local",
                difference(both_cta_local, same_cluster));

    addRelation("same_thread", join("issued", "~issued"));
    addRelation("same_parent", join("parent", "~parent"));
    defineSameVA();
    addRelation("fr", union_(join("~rf", "co"),
                             domain_range(ReadInit, "same_va", "Write")));

    Relation GpuConverging(this, 1);
    GpuConverging.add("GenericProxy");
    GpuConverging.add("AsyncProxy");
    Relation SysConverging(this, 1);
    SysConverging.add("GenericProxy");
    SysConverging.add("AsyncProxy");
    SysConverging.add("TensormapProxy");
    SysConverging.add("proxyA");
    SysConverging.add("proxyB");
    SysConverging.add("proxyC");
    auto in_proxy_reconvergence_set = [this](Relation set) {
        return join({"proxy", cross(set, set), "~proxy"});
    };
    auto both_in_scope = [this](Relation levels) {
        return join({"scope", cross(levels, levels), "~scope"});
    };
    Relation Devices = join("System", "subscope");
    Relation GpuLevels = union_(r("System"), Devices);
    Relation SysLevels = r("System");
    Relation converged =
        union_(intersect({in_proxy_reconvergence_set(GpuConverging), "same_va",
                          both_in_scope(GpuLevels)}),
               intersect({in_proxy_reconvergence_set(SysConverging), "same_va",
                          both_in_scope(SysLevels)}));
    Relation same_proxy_access = intersect("access_same_proxy", "same_va");
    r("same_proxy_or_converged").add(union_(same_proxy_access, converged));
    r("morally_strong")
        .add(intersect("mutual_scope_incl",
                       union_(same_proxy_access, converged)));

    addRelation("strong_rf", intersect("morally_strong", "rf"));
    // Exclude Read->Read
    addRelation("com", union_({"rf", "co", "fr", join("co", "strong_rf"),
                               join("fr", "strong_rf")}));

    for (auto i : r("MemoryOp")) {
        assertMemoryAddress(i.key());
        ASSERT_MSG(attr("num_bytes").count(i.key()),
                   "No num_bytes for node " + i.key());
    }

    // basic constraints on the relations
    addFact(transitive("po"), "po is transitive");
    addFact(irreflexive("po"), "po is irreflexive");

    addFact(in("po", "same_thread"), "po in issued");
    addFact(empty(join("issued", "subscope")), "issued join subscope is empty");
    addFact(empty(range("subscope", "System")), "subscope range not System");

    // Issued by the same thread, generated from different instructions =>
    // related by po in one order or the other
    addFact(in(difference("same_thread", "same_parent"), union_("po", "~po")),
            "related by po in one order or the other");

    addFact(in("rf", "same_va"), "rf nodes have same va");
    addFact(in("co", "same_va"), "co nodes have same va");
    addFact(transitive("co"), "co is transitive");
    addFact(acyclic("co"), "co is acyclic");
    addFact(acyclic("sc"), "sc is acyclic");

    addFact(atomicity(),
            "rmw connects nodes immediately adjacent in program order");

    addFact(isTree("Scope", "subscope"), "subscope is tree");
    addFact(empty(range("subscope", "System")), "system is not a subscope");
    addFact(
        forAll("Node",
               [this](Singleton i) { return exactlyOne(join(i, "issued")); }),
        "all nodes are issued exactly once");
    addFact(in(domain("Op", "issued"), join("scope", rtc("subscope"))),
            "issued ops are reachable in scope");

    addFact(
        forAll("Op",
               [this](Singleton i) { return exactlyOne(join(i, "scope")); }),
        "All Ops are in exactly one scope");
    addFact(
        forAll("Op",
               [this](Singleton i) { return exactlyOne(join(i, "proxy")); }),
        "all Ops are in exactly one proxy");
    addFact(forAll("Fence",
                   [this](Singleton i) {
                       return exactlyOne(join(i, "to_proxy")) &&
                              exactlyOne(join(i, "from_proxy"));
                   }),
            "All fences have exactly one to_proxy and from_proxy");
    addFact(in(domain("Fence & Release", "from_proxy"), "proxy"),
            "release fences have a from_proxy");
    addFact(in(domain("Fence & Acquire", "to_proxy"), "proxy"),
            "acquire fences have a to_proxy");

    addFact(in(join("rf", "~rf"), iden()), "rf is idempotent");
    addFact(forAll(difference("Write * Write", iden()),
                   [this](Singleton s) {
                       return z3::implies(
                           in(s, "same_va") && isMorallyStrong(s),
                           in(s, "co") || in(s, "co_inv"));
                   }),
            "same_va and moral strength => in co");

    Relation fsc_fsc = cross("Fence & SeqCst", "Fence & SeqCst");
    addFact(in("sc", fsc_fsc), "sc domain and codomain are sc fences");
    addFact(forAll(fsc_fsc,
                   [this](Singleton s) {
                       return z3::implies(
                           isMorallyStrong(s),
                           in(s, iden()) || in(s, "sc") || in(s, "sc_inv"));
                   }),
            "morally strength => sc, ~sc, or idempotence");

    addFact(
        forAll("Read",
               [this](Singleton r) {
                   return forAll("Write", [this, r](Singleton w) {
                       z3::expr rd = attr("data", r);
                       z3::expr wd = attr("data", w);
                       Relation wr = cross(w, r);
                       if (rd.get_sort().bv_size() == wd.get_sort().bv_size()) {
                           return z3::implies(in(wr, "rf"),
                                              in(wr, "same_va") && rd == wd);
                       } else {
                           return !in(wr, "rf");
                       }
                   });
               }),
        "all read -> writes in rf have the same location and data");
    addFact(forAll("Read",
                   [this](Singleton r) {
                       const Address& address = assertMemoryAddress(r.key());
                       z3::expr data = attr("data", r);
                       if (!address_semantics_.hasDeclaredObjects(address)) {
                           // Address kinds without declared initial objects
                           // remain unconstrained. TODO: tcgen05
                           // allocation/deallocation must diagnose reads
                           // outside a valid TMEM lifetime.
                           return ctx().bool_val(true);
                       }
                       z3::expr va = address.genericAddress().simplify();

                       // The initial value is the value specified in the PTX
                       // file, or zero by default for uninitialized constants
                       z3::expr_vector v_match(ctx());
                       z3::expr_vector v_no_match(ctx());
                       for (auto& i : initial_values_) {
                           bool same_width = data.get_sort().bv_size() ==
                                             i.second.get_sort().bv_size();
                           if (!same_width) {
                               // PTX permits e.g. b8 lds of b64 types.
                               // it is a 'mixed-size' access of the LSBs.
                               // Initial values are not writes, so such a
                               // read does not see the initial value.
                               continue;
                           }
                           v_match.push_back(
                               z3::implies(va == i.first, data == i.second));
                           v_no_match.push_back(va != i.first);
                       }
                       return z3::implies(
                           empty(join(r, "rf_inv")),
                           z3::mk_and(v_match) &&
                               z3::implies(z3::mk_and(v_no_match), data == 0));
                   }),
            "all reads have an initial value");

    addFact(in("SeqCst", "Release & Acquire"), "sc is also release acquire");

    addFact(properlyAligned(), "All addresses are properly aligned");

    checkBounds();
}

// Thread-local program order pairs and related events with
// the same virtual address
void AxiomaticModel::defineSameVA() {
    Relation same_va_base = filter(cross("Op", "Op"), [this](Singleton s) {
        return sameVirtualAddress(s);
    });

    // Exclude cross-cluster shared/TMEM pairs, which are never the same
    // location (see defineBaseRelations)
    same_va_base = difference(same_va_base, "cross_cluster_cta_local");
    addRelation("same_va_base", same_va_base);

    addRelation("same_va", domain_range("MemoryOp", same_va_base, "MemoryOp"));

    addRelation("po_same_va", intersect("po", same_va_base));
    Relation po_same_proxy = addRelation(
        "po_same_proxy", intersect("po", join("proxy_out", "~proxy_in")));
    addRelation("po_same_va_proxy", intersect(po_same_proxy, same_va_base));
    addRelation("po_loc", r("po & same_va & access_same_proxy"));
}

void AxiomaticModel::defineRelAndAcqPatterns() {
    // Release legs: po, optionally continued across one async_fork.
    Relation po_maybe_fork =
        join("po", optional(join("async_fork", optional("po"))));

    addRelation(
        "release_pattern",
        union_(
            {domain_range("PlainFence & Release", po_maybe_fork, "Write"),
             domain_range("DataSyncRestrictFence & Release", po_maybe_fork,
                          "Write"),
             domain_range("AsyncOpRestrict & Release", po_maybe_fork, "Write"),
             domain_range("FlagSyncRestrictFence & Release",
                          intersect(po_maybe_fork, "same_va_base"), "Write")}));

    Relation StrongAsyncRead =
        intersect("Read - RedRead", join({"Node", "async_fork", "po"}));
    addRelation(
        "acquire_pattern",
        union_({domain_range("Read - RedRead", "po", "PlainFence & Acquire"),
                domain_range("Read - RedRead", "po",
                             "DataSyncRestrictFence & Acquire"),
                domain_range("Read - RedRead", "po_same_va",
                             "FlagSyncRestrictFence & Acquire"),
                join({domain_range(StrongAsyncRead, "po", "MBarrierOp & Write"),
                      "obs",
                      union_({domain_range("MBarrierOp & Read", "po",
                                           "PlainFence & Acquire"),
                              domain_range("MBarrierOp & Read", "po",
                                           "DataSyncRestrictFence & Acquire"),
                              domain_range(
                                  "MBarrierOp & Read", "po_same_va",
                                  "FlagSyncRestrictFence & Acquire")})})}));
}

void AxiomaticModel::defineFenceSync() {
    // Unidirectional cross-proxy fences
    // In general, so-called "roach motel" reerdering of a release fence and a
    // later acquire fence is permitted (at least from a memory model
    // perspective.  It can sometimes introduce deadlock, so it's not
    // common, but technically it's not the memory model forbidding this.)
    // However, if we want to manually construct intra-thread cross-proxy
    // synchronization using uni-directional proxy fences, we need to maintain
    // release-acquire ordering specifically on those matching fence pairs.
    addRelation("fence_sync",
                join(difference(iden("Fence"), join("from_proxy", "~to_proxy")),
                     "po & fence_same_proxy"));
}

void AxiomaticModel::definePrePostCause() {
    Relation sp = r("access_same_proxy");

    // op_restrict: the ops each restricted fence orders.
    Relation op_restrict(this, 2);
    op_restrict.add(filter(cross("DataSyncRestrictFence", "Op"),
                           [this](Singleton s) { return inAddressRange(s); }));
    // Completion fences: the earlier ops of their async thread.
    op_restrict.add(intersect(cross(r("AsyncOpRestrict"), r("Op")), "~po"));
    addRelation("op_restrict", op_restrict);

    addRelation("acq_rel_hop",
                domain_range("Fence & Acquire",
                             intersect("po", join("to_proxy", "~from_proxy")),
                             "Fence & Release"));

    addRelation(
        "cause_pre",
        union_(
            {range(intersect("po", sp),
                   intersect(union_({"PlainFence", "FlagSyncRestrictFence",
                                     "ImplicitFlagSyncRestrictFence"}),
                             "Release")),
             range(intersect({"po", sp, invert(op_restrict)}),
                   "DataSyncRestrictFence & Release"),
             range(intersect("po", invert(op_restrict)), "AsyncOpRestrict")}));
    addRelation(
        "cause_post",
        union_({domain(intersect(union_({"PlainFence", "FlagSyncRestrictFence",
                                         "ImplicitFlagSyncRestrictFence"}),
                                 "Acquire"),
                       intersect("po", sp)),
                domain("DataSyncRestrictFence & Acquire",
                       intersect({"po", sp, op_restrict}))}));
}

void AxiomaticModel::defineSW() {
    addRelation(
        "rel_acq_pairs",
        intersect({"morally_strong", "fence_same_proxy",
                   join({"release_pattern", "obs", "acquire_pattern"})}));

    Relation sw =
        union_({"rel_acq_pairs", "constructed_sync", "sc", "fence_sync"});

    definePrePostCause();
    // A chain from x crosses a DataSyncRestrictFence only if x is in its
    // range (PTX ISA 9.4, membar / fence), and an AsyncOpRestrict fence only
    // if x is an earlier operation of its async thread. With
    //   acq_rel_hop[x] = [Fence & Acquire & ((Fence \ (DataSyncRestrictFence
    //                    | AsyncOpRestrict)) | x ; ~op_restrict)]
    //                    ; (po & to_proxy ; ~from_proxy)
    //                    ; [Fence & Release & ((Fence \ (DataSyncRestrictFence
    //                    | AsyncOpRestrict)) | x ; ~op_restrict)]
    //   cause_base     = { (x, y) | (x, y) in cause_pre? ; (sw ;
    //   acq_rel_hop[x]?)*
    //                    ; sw ; cause_post? }
    // every x in no DataSyncRestrictFence's range has the same row.
    auto acq_rel_hop_x = [&](const Relation& crossable) {
        return domain_range(intersect("Fence & Acquire", crossable),
                            intersect("po", join("to_proxy", "~from_proxy")),
                            intersect("Fence & Release", crossable));
    };
    auto cause_from = [&](const Relation& hop) {
        return join({optional("cause_pre"), rtc(join(sw, optional(hop))), sw,
                     optional("cause_post")});
    };
    Relation unrestricted =
        difference("Fence", "DataSyncRestrictFence + AsyncOpRestrict");
    addRelation("cause_base", cause_from(acq_rel_hop_x(unrestricted)));
    // An x in a range has a row of its own only if a DataSyncRestrictFence
    // ends an acq_rel_hop.
    Relation range_ends = union_(domain("DataSyncRestrictFence", "acq_rel_hop"),
                                 range("acq_rel_hop", "DataSyncRestrictFence"));
    if (range_ends.begin() != range_ends.end()) {
        for (auto x : join("DataSyncRestrictFence", "op_restrict")) {
            r("cause_base")
                .add(domain(x, cause_from(acq_rel_hop_x(union_(
                                   unrestricted, join(x, "~op_restrict"))))));
        }
    }

    addRelation("cause",
                intersect("same_va",
                          union_("cause_base",
                                 join("obs", union_("cause_base", "po_loc")))));

    addRelation("cause_loc", union_("cause", "po_loc"));
}

void AxiomaticModel::analyze() {
    if (dump_analysis_) {
        out() << "Constructing communicating relations and checks in model\n";
        out() << "- Defining morally strong operations\n";
    }
    defineMorallyStrong();
    if (dump_analysis_) {
        out() << "- Defining base program relations\n";
    }
    defineBaseRelations();

    // An rmw extends obs to any po-later same-address event.
    addRelation("obs",
                join("strong_rf",
                     rtc(join(join("rmw", optional("po_loc")), "strong_rf"))));

    defineRelAndAcqPatterns();
    defineFenceSync();

    defineSW();

    // Find all improperly-synchronized same-address pairs
    addRelation("racy", difference({"same_va", iden(), "Read * Read",
                                    "morally_strong", "cause", "~cause"}));
    defineFinalState();

    if (dump_analysis_) {
        out() << "Constructing communicating relations finished\n";
    }
}

void AxiomaticModel::defineFinalState() {
    auto& fs = attr("final_state");
    if (fs.empty()) return;

    auto& fs_addr = attr("final_state_addr");
    auto& data = attr("data");

    for (auto& fs_entry : fs) {
        const std::string& loc_name = fs_entry.first;
        z3::expr& final_val = fs_entry.second;

        auto it = fs_addr.find(loc_name);
        if (it == fs_addr.end()) continue;
        z3::expr loc_addr = it->second;

        // Writes whose virtual address matches this declared location. TMEM
        // has no declarable objects and therefore cannot match.
        Address location_address = Address::generic(loc_addr);
        Relation writes_at_loc = filter("Write", [&](Singleton w) {
            const Address* write_address = getMemoryAddress(w.key());
            if (!write_address) {
                return ctx().bool_val(false);
            }
            return address_semantics_.sameVirtualAddress(*write_address,
                                                         location_address);
        });

        // Co-maximal write determines the final value:
        //   forall w in writes_at_loc:
        //     (no co-successor of w in writes_at_loc) => final_val == data(w)
        addFact(forAll(writes_at_loc,
                       [&](Singleton w) {
                           z3::expr is_co_max =
                               empty(intersect(join(w, "co"), writes_at_loc));
                           z3::expr w_data = data.at(w.key());
                           if (final_val.get_sort().bv_size() !=
                               w_data.get_sort().bv_size())
                               return ctx().bool_val(true);
                           return z3::implies(is_co_max, final_val == w_data);
                       }),
                "final value of " + loc_name + " is " +
                    final_val.simplify().to_string());

        // No writes: final value equals the initial value.
        z3::expr loc_va = location_address.genericAddress().simplify();
        for (auto& iv_pair : initial_values_) {
            if (iv_pair.first.get_sort().bv_size() ==
                    loc_va.get_sort().bv_size() &&
                (iv_pair.first == loc_va).simplify().is_true() &&
                final_val.get_sort().bv_size() ==
                    iv_pair.second.get_sort().bv_size()) {
                addFact(z3::implies(empty(writes_at_loc),
                                    final_val == iv_pair.second),
                        "the final value of " + loc_name +
                            " is its initial value " +
                            iv_pair.second.simplify().to_string());
                break;
            }
        }
    }
}

void AxiomaticModel::defineMorallyStrong() {
    addRelation("proxy_out", union_("proxy", "to_proxy"));
    addRelation("proxy_in", union_("proxy", "from_proxy"));
    addRelation("access_same_proxy", join("proxy", "~proxy"));
    addRelation("fence_same_proxy",
                intersect(join("to_proxy", "~to_proxy"),
                          join("from_proxy", "~from_proxy")));
    addRelation("same_proxy", union_("access_same_proxy", "fence_same_proxy"));
    // A copy: the access pairs added later must not grow fence_same_proxy.
    Relation same_proxy_or_converged(this, "same_proxy_or_converged", 2);
    same_proxy_or_converged.add(r("fence_same_proxy"));

    Relation incl =
        addRelation("in_scope", join({"scope", rtc("subscope"), "~issued"}));
    addRelation("mutual_scope_incl", intersect(incl, invert(incl)));
    addRelation("morally_strong",
                intersect("mutual_scope_incl", same_proxy_or_converged));
}

Relation AxiomaticModel::morallyStrong(RelationOrString a) {
    return intersect({a, "morally_strong"});
}

Bool AxiomaticModel::sameVirtualAddress(Singleton s) {
    if (distinctVirtualAddresses(s.keys()[0], s.keys()[1])) {
        return ctx().bool_val(false);
    }
    const Address* a = getMemoryAddress(s.keys()[0]);
    const Address* b = getMemoryAddress(s.keys()[1]);
    if (!a || !b) {
        return ctx().bool_val(false);
    }
    return address_semantics_.sameVirtualAddress(*a, *b);
}

// Whether the second node's address lies in the first's address range.
Bool AxiomaticModel::inAddressRange(Singleton s) {
    const Address* range = getMemoryAddress(s.keys()[0]);
    const Address* a = getMemoryAddress(s.keys()[1]);
    if (!range || !a) {
        return ctx().bool_val(false);
    }
    return address_semantics_.inRange(*range, attr("num_bytes").at(s.keys()[0]),
                                      *a);
}

Bool AxiomaticModel::scperlocation() {
    return irreflexive(join("com", "po_loc"));
}

Bool AxiomaticModel::coherence() {
    return in(join({"[Write]", "cause", "[Write]"}), "co");
}

Bool AxiomaticModel::fencesc() {
    return irreflexive(join("sc", "cause"));
}

Bool AxiomaticModel::causality() {
    return irreflexive(join(optional("com"), "cause"));
}

Bool AxiomaticModel::atomicity() {
    return empty(
        intersect("rmw", join(morallyStrong("fr"), morallyStrong("co"))));
}

Bool AxiomaticModel::noMbarrierRaces() {
    return mbarrierLifetimeOk() && empty("MBarrierUndefined");
}

Bool AxiomaticModel::mbarrierUndefinedUpdate() {
    return atLeastOne("MBarrierUndefined") && scperlocation() && coherence() &&
           fencesc() && causality() && atomicity() && mbarrierLifetimeOk();
}

Bool AxiomaticModel::mbarrierLifetimeOk() {
    auto noInterveningWrite = [this](RelationOrString d, RelationOrString w,
                                     RelationOrString r) {
        Relation validRel = join({"cause_loc", w, "cause_loc"});
        Relation invalidRel = domain_range(d, "cause_loc", r);

        // ie there are no executions d -cause-> r that are otherwise valid due
        // to an intervening w
        return empty(
            difference({invalidRel, validRel, invert(validRel), iden()}));
    };
    // forbid init;init chains
    Bool noDoubleInit =
        noInterveningWrite("InitWrite", "[InvalWrite]", "InitWrite");
    // forbid inval;inval chains
    Bool noDoubleInval =
        noInterveningWrite("InvalWrite", "[InitWrite]", "InvalWrite");
    Relation plain_accesses = difference({"Op", "MBarrierOp"});
    // forbid init;ld/st;inval chains - 3+ ops
    Bool noOpDuringMbarLifetime =
        noInterveningWrite("InitWrite", "[InvalWrite]", plain_accesses);
    // forbid non-mbar being accessed via mbar ops
    Relation mbarOpsLessInits = difference("MBarrierOp", "InitWrite");
    Relation mbarOpsLessInvals = difference("MBarrierOp", "InvalWrite");
    // No mbar ops outside mbar lifetime
    Bool noMbarOpsAfterInval =
        noInterveningWrite("InvalWrite", "[InitWrite]", mbarOpsLessInits);
    Bool noMbarOpsBeforeInit =
        noInterveningWrite(mbarOpsLessInvals, "[InvalWrite]", "InitWrite");
    // declared mbarrier with a runtime init and no intervening inval
    Relation invalBeforeDeclInit = intersect(
        cross(r("InvalWrite"), r("init_on_declared_mb")), "cause_loc");
    Bool noRuntimeInitOnDeclaredMbarrier = empty(
        difference(r("init_on_declared_mb"), join("Op", invalBeforeDeclInit)));
    return noDoubleInit && noDoubleInval && noOpDuringMbarLifetime &&
           noMbarOpsAfterInval && noMbarOpsBeforeInit &&
           noRuntimeInitOnDeclaredMbarrier;
}

Bool AxiomaticModel::ptxConsistent() {
    // The latest PTX model, has features including:
    // - PTX 6.0 (Volta)  = ld, st, fence, atom, red, bar
    // - PTX 7.0 (Ampere) = PTX 6.0 + async (generic proxy, non-bulk) +
    // mbarrier + mapa
    // - PTX 7.5          = PTX7 + proxies + fence.proxy
    // - PTX 8.0 (Hopper) = PTX7.5 + async bulk + tensormap + dshmem
    // The features behind --experimental are not PTX; doc/experimental.md
    // lists them.
    //
    // Note: we support some of the mma ops, but not many.
    return scperlocation() && coherence() && fencesc() && causality() &&
           atomicity() && noMbarrierRaces();
}

Bool AxiomaticModel::ptx6Consistent() {
    // PTX 6.0, Volta model, otherwise known as
    // the ASPLOS(19) model, the original formulation of the MM.
    // research.nvidia.com/publication/2019-04_formal-analysis-nvidia-ptx-memory-consistency-model

    // Features:
    // 1) instructions = { ld, st, fence, atom, red }
    // 2) sem = { weak, relaxed, release, acquire, acq_rel, sc }
    // 3) scope = { .cta, .gpu, .sys }.
    // 4) overlapping accesses per location (mixed-size unsupported)
    // 5) morally strong ops
    // 6) 3 forms of synchronizes-with
    //    - morally_strong release acquire pairs
    //    - barrier sync
    //    - sc fences
    // 7) transitive base causality and causality axiom
    // that guarantees cumulativity by composing sw hops.
    //
    // type, vec, ss, cop, and volatile are omitted in the paper
    // even if we require them in NVLitmus

    // checks and balances to flag unsupported features.
    addFact(in("Fence", union_({"PlainFence", "FlagSyncRestrictFence"})),
            "All fences are PlainFence or FlagSyncRestrictFence (other "
            "fence categories such as "
            "DataSyncRestrictFence/ImplicitFlagSyncRestrictFence are "
            "unsupported in ptx6)");
    addFact(
        in(join("Op", "proxy"), "GenericProxy"),
        "All Ops are via generic proxy (other proxies unsupported in ptx6)");
    addFact(in(join("Op", "from_proxy"), "GenericProxy"),
            "All from_proxies are generic proxy (other proxies unsupported in "
            "ptx6)");
    addFact(
        in(join("Op", "to_proxy"), "GenericProxy"),
        "all to_proxies are generic proxy (other proxies unsupported in ptx6)");

    // The model relations. The FlagSyncRestrictFence of st.release or
    // ld.acquire only orders accesses to its address.
    Relation release_pattern =
        union_({domain_range("Write & Release", optional("po_loc"), "Write"),
                domain_range("PlainFence & Release", "po", "Write"),
                domain_range("FlagSyncRestrictFence & Release", "po_same_va",
                             "Write")});
    Relation obs = join("strong_rf", rtc(join("rmw", "strong_rf")));
    Relation acquire_pattern =
        union_({domain_range("Read", optional("po_loc"), "Read & Acquire"),
                domain_range("Read", "po", "PlainFence & Acquire"),
                domain_range("Read", "po_same_va",
                             "FlagSyncRestrictFence & Acquire")});

    Relation sw = union_({
        intersect("morally_strong",
                  join({release_pattern, obs, acquire_pattern})),
        "constructed_sync",
        "sc",
    });

    Relation cause_base = tc(join({optional("po"), sw, optional("po")}));
    Relation cause =
        union_(cause_base, join(obs, union_(cause_base, "po_loc")));

    // The axioms. Coherence is in([W];cause;[W] & same_va, co), which is
    // equivalent to empty([W];cause;[W] & same_va \ co).
    Bool coherence = empty(difference(
        intersect("same_va", join({"[Write]", cause, "[Write]"})), "co"));
    Bool fencesc = irreflexive(join("sc", cause));
    Bool atomicity = empty(intersect(join(intersect("morally_strong", "fr"),
                                          intersect("morally_strong", "co")),
                                     "rmw"));
    Bool sc_per_loc = acyclic(
        intersect("morally_strong", union_({"rf", "co", "fr", "po_loc"})));
    Bool causality = irreflexive(join(union_("rf", "fr"), cause));

    return coherence && fencesc && atomicity && sc_per_loc && causality;

    // Notes about this formulation
    // 1. constructed_sync == sync_barrier
    // constructed_sync is the more general form of sync_barrier.
    // It went from supporting bar ops in ptx6 to account for async
    // ops later. We use the general term here.
    //
    // 2. recursive == closure forms of relations
    // Relation obs = join(strong_rf, rtc(join("rmw", strong_rf)));
    // This is the closure form A = B; rtc(C; B)
    // The paper uses the equivalant form A = B U (A; C; A)
    //
    // 3. FlagSyncRestrictFence for release st and ld
    // acquire addFact(in("Fence", union_({"PlainFence",
    // "FlagSyncRestrictFence"})), while flag fences are a new feature,
    // ld.acq/st.rel use them in order to minimize branching semantics in
    // instructions.cpp and to be able to run and compare the same tests on
    // different models, we allow them here, restricted to their address
    //
    // 5. By legalising data races in PTX we allow edge cases:
    // - compiler introducing benign reads, knowing it doesn't fault
    // and doesn't see synchronization it needs and can thus discard a read
    // - Using HW races as an escape hatch on higher-level concepts
    // that can't be modelled at that level. Keeping races 'well-defined'
    // for some def. of 'well-defined' enables this.
    //
    // 6. We do not include the no-thin-air axiom
    // dep doesn't mean much if an optimising compiler removes deps
    // since no-thin-air = acyclic(rf U dep), this axiom also doesn't mean
    // much. No point including it until we can define a dep that respects
    // compilers - not easy! As a result running Figure8 in the paper
    // in NVLitmus using --all will spin for (almost) forever.
}

}  // namespace ptx
}  // namespace rubigi
