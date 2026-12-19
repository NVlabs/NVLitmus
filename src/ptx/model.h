// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <optional>
#include <set>
#include <vector>

#include "common.h"
#include "ptx/debug.h"
#include "ptx/ptx.h"
#include "relation.h"

namespace rubigi {
namespace ptx {

class AxiomaticModel : public RelationalModel {
  public:
    AxiomaticModel(std::shared_ptr<Solver> solver,
                   std::shared_ptr<GenericAddressMap> amap);
    // Copy relational state; new AxiomaticModelDebug so parent_ matches this
    // instance (required after make_shared<AxiomaticModel>(*model) + solved).
    AxiomaticModel(const AxiomaticModel& other);
    std::shared_ptr<AxiomaticModel> solvedCopy(const z3::model& solution);

    void analyze();

    Bool coherence();
    Bool scperlocation();
    Bool fencesc();
    Bool causality();
    Bool atomicity();
    Bool noMbarrierRaces();
    Bool mbarrierUndefinedUpdate();
    Bool ptxConsistent();

    Bool ptx6Consistent();

    std::shared_ptr<GenericAddressMap> amap_;
    AddressSemantics address_semantics_;
    std::unordered_map<std::string, Address> memory_addresses_;
    void setMemoryAddress(const std::string& node, Address address);
    const Address* getMemoryAddress(const std::string& node) const;
    void registerVirtualObject(z3::expr base, unsigned size_bytes);
    std::vector<std::pair<z3::expr, z3::expr>> initial_values_;
    std::unordered_map<std::string, unsigned> declared_mb_decl_lines_;

    // A class with tools to debug programs when e.g. races occur
    std::shared_ptr<AxiomaticModelDebug> debug_;

    // Constrains symbolic final values in final_state using co-maximal writes.
    void defineFinalState();

  private:
    Bool mbarrierLifetimeOk();

    struct VirtualObject {
        z3::expr base;
        unsigned size_bytes;
    };
    // The first byte of an access, as a constant offset in a registered object.
    struct VirtualLocation {
        size_t object_index;
        uint64_t offset;
        bool operator==(const VirtualLocation& other) const {
            return object_index == other.object_index && offset == other.offset;
        }
    };
    std::vector<VirtualObject> virtual_objects_;
    std::unordered_map<std::string, std::optional<VirtualLocation>>
        virtual_locations_;
    std::optional<VirtualLocation> resolveVirtualLocation(
        const Address& address) const;
    // Whether two memory nodes are statically known to have different virtual
    // addresses.
    bool distinctVirtualAddresses(const std::string& a, const std::string& b);

    const Address& assertMemoryAddress(const std::string& node) const;
    void defineBaseRelations();

    Bool sameVirtualAddress(Singleton s);
    Bool inAddressRange(Singleton s);
    Bool properlyAligned();

    void defineSameVA();
    void defineRelAndAcqPatterns();
    void defineFenceSync();
    void definePrePostCause();
    void defineSW();

    void defineMorallyStrong();
    Relation morallyStrong(RelationOrString a);
    Bool isMorallyStrong(Singleton s) {
        return atLeastOne(morallyStrong(s));
    }
};

}  // namespace ptx
}  // namespace rubigi
