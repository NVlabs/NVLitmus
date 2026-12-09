// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "common.h"
#include "solver.h"

namespace rubigi {
namespace ptx {

extern std::map<std::string, unsigned> type_size_bits_;
unsigned spaceAddressSizeBits(std::string space);
unsigned typeSizeBits(std::string type);
inline unsigned typeSizeBytes(std::string type) {
    return typeSizeBits(type) / 8;
}
bool typeIsUnsigned(std::string type);
bool isFloatType(const std::string& type);
bool looksLikeFpLiteral(const std::string& value);
// Rewrites a float initializer literal to its integer bit-pattern, in place.
void convertFpInitializer(std::string& value, const std::string& type);

inline constexpr unsigned TMEM_ADDRESS_BITS = 32;
inline constexpr unsigned TMEM_OWNER_BITS = 32;
inline constexpr unsigned TMEM_COMPONENT_BITS = 16;

class Address {
  public:
    struct Generic {
        z3::expr addr;
    };
    struct TMEM {
        z3::expr cta;
        z3::expr row;
        z3::expr col;
    };
    using Value = std::variant<Generic, TMEM>;

    static Address generic(z3::expr address);
    static Address tmem(z3::expr cta, z3::expr row, z3::expr col);

    bool isGeneric() const {
        return std::holds_alternative<Generic>(value_);
    }
    bool isTmem() const {
        return std::holds_alternative<TMEM>(value_);
    }
    const z3::expr& genericAddress() const;
    const TMEM& tmemAddress() const;
    z3::context& ctx() const;
    Address evaluated(const z3::model& solution) const;

    template <typename Visitor>
    decltype(auto) visit(Visitor&& visitor) const {
        return std::visit(std::forward<Visitor>(visitor), value_);
    }

    template <typename Visitor>
    static decltype(auto) visit2(Visitor&& visitor, const Address& lhs,
                                 const Address& rhs) {
        return std::visit(std::forward<Visitor>(visitor), lhs.value_,
                          rhs.value_);
    }

  private:
    explicit Address(Generic address) : value_(std::move(address)) {}
    explicit Address(TMEM address) : value_(std::move(address)) {}

    Value value_;
};

// Decode an architectural 32-bit TMEM address into its owning CTA, row, and
// column. TMEM is not generic-addressable and does not use GenericAddressMap.
Address decodeTmemAddress(z3::expr taddr, z3::expr owner_cta);

// Floating point: PTX float types are modeled by converting to and from the
// host double, so an operation folds to its exact IEEE result.
bool fpTypeFields(const std::string& type, int& ebits, int& mbits);
double bitsToFpValue(uint64_t bits, const std::string& type);
uint64_t fpValueToBits(double v, const std::string& type);
uint64_t fpValueToBitsRounded(double v, const std::string& type,
                              const std::string& frnd);
uint64_t fpApplyFrnd(uint64_t nearest, double residual, const std::string& type,
                     const std::string& frnd);
double flushToZero(double v, const std::string& type);
double applyIrnd(double v, const std::string& irnd);
uint64_t saturateToInt(double v, unsigned bits, bool is_unsigned);
double fpSaturate01(double v);
double fpTranscendental(const std::string& op, double v);
uint64_t fpMulBits(double a, double b, const std::string& type,
                   const std::string& frnd);

struct GenericAddressMap {
    explicit GenericAddressMap(Solver* solver);

    z3::expr shared_base_;
    z3::expr shared_size_;
    std::vector<z3::expr> cta_windows_;
    z3::expr cta_window_size_;

    // TODO: local

    void setCtasPerCluster(unsigned ctas);
    z3::expr ctaWindow(z3::expr cta);
    z3::expr mapa(z3::expr addr, z3::expr cta,
                  std::optional<z3::expr> addr_cta = std::nullopt);
    z3::expr toGeneric(std::string space, z3::expr addr);
    z3::expr fromGeneric(std::string space, z3::expr addr,
                         std::string instr_line_info);
    z3::expr isShared(z3::expr va);
    z3::expr inCtaWindow(z3::expr va, z3::expr cta);
    z3::expr isGlobal(z3::expr va);
    std::string toString(z3::expr addr);
    std::string toString(z3::model& solution);
};

// Dispatches operations to the algebra for each concrete address kind while
// keeping the resulting address constraints symbolic in Z3.
class AddressSemantics {
  public:
    explicit AddressSemantics(
        std::shared_ptr<GenericAddressMap> generic_address_map)
        : generic_address_map_(std::move(generic_address_map)) {}

    z3::expr sameVirtualAddress(const Address& lhs, const Address& rhs) const;
    // Whether address lies in [base, base + bytes).
    z3::expr inRange(const Address& base, const z3::expr& bytes,
                     const Address& address) const;
    z3::expr properlyAligned(const Address& address,
                             const z3::expr& bytes) const;
    z3::expr accessWidthMatchesData(const Address& address,
                                    const z3::expr& bytes,
                                    unsigned data_bits) const;
    z3::expr isShared(const Address& address) const;
    z3::expr ownerIsClusterRelative(const Address& address) const;

    bool hasDeclaredObjects(const Address& address) const;
    std::string toString(const Address& address) const;

  private:
    std::shared_ptr<GenericAddressMap> generic_address_map_;
};

// Abstract model of a tensor-map (TMA descriptor) object.
//
// The PTX ISA leaves the layout of the 128-byte tensor-map opaque: it can
// only be created and changed through the CUDA driver API or
// tensormap.replace, and read by the instructions that take a tensor-map
// operand. The model tracks the fields that nvlitmus supports. Each field is
// as wide as the new_val operand of tensormap.replace for it; how the fields
// are packed into the 1024-bit memory value is private to ptx.cpp: no code
// outside this struct may depend on a bit position.
struct Tensormap {
    static constexpr unsigned SIZE_BITS = 1024;

    // In the order of the field table in ptx.cpp.
    enum class Field {
        Rank,
        Elemtype,
        GlobalDim,
        BoxDim,
        ElementStride,
        GlobalAddress,
    };

    // The field's name in PTX (e.g. "box_dim"), and the field with that name.
    static std::string fieldName(Field field);
    static std::optional<Field> fieldByName(const std::string& name);

    // The width of the field: that of tensormap.replace's new_val operand
    // for it, .b64 for the global address and .b32 otherwise.
    static unsigned fieldBits(Field field);

    // The elemtype field holds the PTX ISA's integer code for the element
    // type. `elemtypeCode` maps a type name (with or without a leading '.') to
    // its code; `elemtypeName` gives the name of a code in [0, NUM_ELEMTYPES).
    static constexpr unsigned NUM_ELEMTYPES = 16;
    static std::optional<unsigned> elemtypeCode(const std::string& name);
    static std::string elemtypeName(unsigned code);

    // The 1024-bit memory value, in decimal, of a declared tensor-map whose
    // fields are set to `values` and all others are 0. A declared global
    // address is symbolic: set it on the model value with set().
    static std::string declaredValue(
        const std::vector<std::pair<Field, uint64_t>>& values);

    explicit Tensormap(z3::expr contents) : contents_(contents) {}

    z3::expr get(Field field) const;
    // Sets `field` to `value`, zero-extended or truncated to the field width.
    void set(Field field, const z3::expr& value);

    std::string toString() const;

    z3::expr contents_;
};

// Abstract model of an mbarrier object.
//
// The PTX ISA leaves the encoding of an mbarrier opaque. It specifies only
// what the object holds (the current phase, the pending and expected arrival
// counts, and the tx-count) and the ranges of the counts. The field widths
// follow the ISA ranges, and how the fields are packed into the 64-bit memory
// value is private to ptx.cpp: no code outside this struct may depend on a bit
// position.
//
// An update with a count of 0, or one that takes a count out of its range, is
// undefined behaviour. It is recorded in `undefined_`, which the caller
// reports as an mbarrier misuse. The barrier contents after such an update
// are unspecified.
struct TransactionBarrier {
    // The phase: the model only tracks its parity.
    static constexpr unsigned PHASE_BITS = 1;
    // The pending arrival count ranges over [0, 2^20 - 1].
    static constexpr unsigned PENDING_BITS = 20;
    // The expected arrival count ranges over [0, 2^20 - 1].
    static constexpr unsigned EXPECTED_BITS = 20;
    // The tx-count ranges over [-(2^20 - 1), 2^20 - 1].
    static constexpr unsigned TX_BITS = 21;

    explicit TransactionBarrier(z3::expr contents);

    // The state mbarrier.init leaves: phase 0, and both the pending and the
    // expected arrival counts set to `count`. A `count` above the range of the
    // arrival counts is recorded in `undefined_`.
    static TransactionBarrier init(z3::expr count);

    // The concrete 64-bit memory value of a barrier with the given fields,
    // used for declared barriers. `tx` is the tx-count in two's complement,
    // TX_BITS wide.
    static uint64_t packed(uint64_t phase, uint64_t pending, uint64_t tx,
                           uint64_t expected);

    std::string toString();

    void arrive(z3::expr count);
    void arrive_expect_tx(z3::expr count);
    void expect_tx(z3::expr count);
    void complete_tx(z3::expr count);

    // The `state` operand mbarrier.arrive returns. PTX leaves its concrete
    // value implementation-defined: it only captures the phase before the
    // arrive, for a later wait on the same barrier. A wait only needs to
    // distinguish the current phase from the immediately preceding one, so
    // the model returns that phase's parity, as a 64-bit 0 or 1.
    z3::expr arrive_state();

    // Whether the phase recorded in `state` (an arrive's `state` or a
    // `phaseParity` operand) has completed, i.e. differs from the current
    // phase.
    z3::expr completed(z3::expr state);

    z3::expr contents_;
    z3::expr undefined_;

  private:
    struct Fields {
        explicit Fields(z3::expr contents);

        z3::expr phase_;     // PHASE_BITS
        z3::expr pending_;   // PENDING_BITS
        z3::expr tx_;        // TX_BITS
        z3::expr expected_;  // EXPECTED_BITS

        z3::expr pack();
        void completePhaseIfDone();
    };

    // Store `f`, recording whether the update was `undefined`.
    void update(Fields f, z3::expr undefined);
};

}  // namespace ptx
}  // namespace rubigi
