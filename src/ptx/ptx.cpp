// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/ptx.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

namespace rubigi {
namespace ptx {

// Bit width of each type; FP values are modeled via the host double (ptx.h).
std::map<std::string, unsigned> type_size_bits_ = {
    {"b128", 128},   {"s128", 128}, {"u128", 128}, {"b64", 64},
    {"s64", 64},     {"u64", 64},   {"b32", 32},   {"s32", 32},
    {"u32", 32},     {"b16", 16},   {"s16", 16},   {"u16", 16},
    {"b8", 8},       {"s8", 8},     {"u8", 8},     {"pred", 1},
    {"b1024", 1024}, {"f16", 16},   {"bf16", 16},  {"f32", 32},
    {"f64", 64},     {"e4m3", 8},   {"e5m2", 8},   {"f16x2", 32},
    {"bf16x2", 32},
};

static std::map<std::string, bool> type_unsigned_ = {
    {"s8", false},    {"u8", true},   {"b8", true},   {"s16", false},
    {"u16", true},    {"b16", true},  {"s32", false}, {"u32", true},
    {"b32", true},    {"s64", false}, {"u64", true},  {"b64", true},
    {"s128", false},  {"u128", true}, {"b128", true}, {"b1024", true},
    {"pred", true},   {"f16", true},  {"bf16", true}, {"f32", true},
    {"f64", true},    {"e4m3", true}, {"e5m2", true}, {"f16x2", true},
    {"bf16x2", true},
};

static std::map<std::string, unsigned> space_address_size_bits_ = {
    {"generic", 64}, {"global", 64},      {"param", 32},
    {"shared", 32},  {"shared::cta", 32}, {"shared::cluster", 32},
};

unsigned typeSizeBits(std::string type) {
    if (type == "mbarrier.b64") {
        type = "b64";
    }
    if (type == "tma.b1024") {
        type = "b1024";
    }
    auto it = type_size_bits_.find(type);
    ASSERT_MSG(it != type_size_bits_.end(),
               BOLD("Problem: ") + "Unknown or unsupported type " +
                   quote(type) + ".\n" + BOLD("Expected: ") +
                   "a type registered in type_size_bits_.\n" +
                   BOLD("Actual: ") + quote(type) + " is not registered.\n" +
                   BOLD("Fix: ") +
                   "use a supported type, or add it to type_size_bits_ in "
                   "src/ptx/ptx.cpp.");
    return it->second;
}

unsigned spaceAddressSizeBits(std::string space) {
    auto it = space_address_size_bits_.find(space);
    ASSERT_MSG(it != space_address_size_bits_.end(),
               "Unknown space " + quote(space));
    return it->second;
}

bool typeIsUnsigned(std::string type) {
    if (type == "mbarrier.b64") {
        type = "b64";
    }
    if (type == "tma.b1024") {
        type = "b1024";
    }
    auto it = type_unsigned_.find(type);
    ASSERT_MSG(it != type_unsigned_.end(),
               BOLD("Problem: ") + "Unknown or unsupported type " +
                   quote(type) + ".\n" + BOLD("Expected: ") +
                   "a type registered in type_unsigned_.\n" + BOLD("Actual: ") +
                   quote(type) + " is not registered.\n" + BOLD("Fix: ") +
                   "use a supported type, or add it to type_unsigned_ in "
                   "src/ptx/ptx.cpp.");
    return it->second;
}

bool isFloatType(const std::string& type) {
    return type == "f16" || type == "bf16" || type == "f32" || type == "f64" ||
           type == "e4m3" || type == "e5m2" || type == "f16x2" ||
           type == "bf16x2";
}

// Best-effort RNE conversion of a finite value into a (ebits, mbits)
// IEEE-style field (bias 2^(ebits-1)-1); used for f16/bf16/e4m3/e5m2. No
// Inf/NaN handling.
static uint64_t doubleToFpField(double v, int ebits, int mbits) {
    int bias = (1 << (ebits - 1)) - 1;
    uint64_t maxexp = (1ull << ebits) - 1;
    uint64_t sign = std::signbit(v) ? 1ull : 0ull;
    double a = std::fabs(v);
    if (!(a > 0.0)) return sign << (ebits + mbits);  // +/-0 (or NaN -> 0)
    int exp;
    std::frexp(a, &exp);
    exp -= 1;  // a in [2^exp, 2^(exp+1))
    int E = exp + bias;
    if (E <= 0) {                                       // subnormal / underflow
        double scaled = a / std::ldexp(1.0, 1 - bias);  // a / 2^emin
        uint64_t r = (uint64_t)std::nearbyint(scaled * std::ldexp(1.0, mbits));
        if (r >= (1ull << mbits)) {  // rounded up to the smallest normal
            return (sign << (ebits + mbits)) | (1ull << mbits);
        }
        return (sign << (ebits + mbits)) | r;
    }
    double mant = a / std::ldexp(1.0, exp);  // in [1, 2)
    uint64_t r =
        (uint64_t)std::nearbyint((mant - 1.0) * std::ldexp(1.0, mbits));
    if (r == (1ull << mbits)) {  // mantissa carry on rounding
        r = 0;
        E++;
    }
    if ((uint64_t)E >= maxexp) {  // overflow -> clamp to max field
        E = (int)maxexp;
        r = 0;
    }
    return (sign << (ebits + mbits)) | ((uint64_t)E << mbits) | r;
}

bool fpTypeFields(const std::string& type, int& ebits, int& mbits) {
    if (type == "f64") {
        ebits = 11, mbits = 52;
    } else if (type == "f32") {
        ebits = 8, mbits = 23;
    } else if (type == "f16") {
        ebits = 5, mbits = 10;
    } else if (type == "bf16") {
        ebits = 8, mbits = 7;
    } else if (type == "e4m3") {
        ebits = 4, mbits = 3;
    } else if (type == "e5m2") {
        ebits = 5, mbits = 2;
    } else {
        return false;
    }
    return true;
}

double bitsToFpValue(uint64_t bits, const std::string& type) {
    // f32/f64 are native, so round-trip them exactly rather than by field.
    if (type == "f64") {
        double d;
        uint64_t b = bits;
        std::memcpy(&d, &b, sizeof(double));
        return d;
    }
    if (type == "f32") {
        float f;
        uint32_t b = (uint32_t)bits;
        std::memcpy(&f, &b, sizeof(float));
        return (double)f;
    }
    int ebits = 0, mbits = 0;
    if (!fpTypeFields(type, ebits, mbits)) return 0.0;
    uint64_t mmask = (1ull << mbits) - 1;
    uint64_t emask = (1ull << ebits) - 1;
    uint64_t mant = bits & mmask;
    uint64_t exp = (bits >> mbits) & emask;
    double sign = ((bits >> (ebits + mbits)) & 1ull) ? -1.0 : 1.0;
    int bias = (1 << (ebits - 1)) - 1;
    if (exp == 0) {  // zero or subnormal
        return sign * std::ldexp((double)mant, 1 - bias - mbits);
    }
    if (exp == emask) {  // inf or NaN
        return mant ? std::nan("") : sign * HUGE_VAL;
    }
    double frac = 1.0 + (double)mant / std::ldexp(1.0, mbits);
    return sign * std::ldexp(frac, (int)exp - bias);
}

uint64_t fpValueToBits(double v, const std::string& type) {
    if (type == "f64") {
        uint64_t b = 0;
        std::memcpy(&b, &v, sizeof(double));
        return b;
    }
    if (type == "f32") {
        float f = (float)v;
        uint32_t b = 0;
        std::memcpy(&b, &f, sizeof(float));
        return b;
    }
    int ebits = 0, mbits = 0;
    if (!fpTypeFields(type, ebits, mbits)) return 0;
    return doubleToFpField(v, ebits, mbits);
}

// Step one ulp of magnitude; IEEE magnitude order matches integer order.
static uint64_t fpMagnitudeStep(uint64_t bits, const std::string& type,
                                bool away) {
    int ebits = 0, mbits = 0;
    if (!fpTypeFields(type, ebits, mbits)) {
        return bits;
    }
    uint64_t sign = 1ull << (ebits + mbits);
    uint64_t mag = bits & (sign - 1);
    if (away) {
        mag += 1;
    } else if (mag > 0) {
        mag -= 1;
    }
    return (bits & sign) | mag;
}

uint64_t fpApplyFrnd(uint64_t nearest, double residual, const std::string& type,
                     const std::string& frnd) {
    if (frnd.empty() || frnd == "rn" || residual == 0.0 ||
        std::isnan(residual)) {
        return nearest;
    }
    // residual is exact - nearest, so its sign says which side we landed on.
    bool neg = std::signbit(bitsToFpValue(nearest, type));
    if (frnd == "rz" && ((residual < 0.0) != neg)) {
        return fpMagnitudeStep(nearest, type, false);
    }
    if (frnd == "rm" && residual < 0.0) {
        return fpMagnitudeStep(nearest, type, neg);
    }
    if (frnd == "rp" && residual > 0.0) {
        return fpMagnitudeStep(nearest, type, !neg);
    }
    return nearest;
}

uint64_t fpValueToBitsRounded(double v, const std::string& type,
                              const std::string& frnd) {
    uint64_t bits = fpValueToBits(v, type);
    if (frnd.empty() || frnd == "rn" || std::isnan(v) || std::isinf(v)) {
        return bits;
    }
    return fpApplyFrnd(bits, v - bitsToFpValue(bits, type), type, frnd);
}

double flushToZero(double v, const std::string& type) {
    int ebits = 0, mbits = 0;
    if (!fpTypeFields(type, ebits, mbits)) return v;
    int bias = (1 << (ebits - 1)) - 1;
    double tiny = std::ldexp(1.0, 1 - bias);  // smallest normal
    if (v != 0.0 && std::fabs(v) < tiny && !std::isnan(v)) {
        return std::signbit(v) ? -0.0 : 0.0;
    }
    return v;
}

double applyIrnd(double v, const std::string& irnd) {
    if (irnd == "rni") {
        return std::nearbyint(v);  // ties to even
    }
    if (irnd == "rpi") {
        return std::ceil(v);
    }
    if (irnd == "rmi") {
        return std::floor(v);
    }
    return std::trunc(v);  // rzi, and the lenient default
}

uint64_t saturateToInt(double v, unsigned bits, bool is_unsigned) {
    if (std::isnan(v)) {
        return 0;
    }
    // ldexp(1.0, 63) - 1.0 rounds back to 2^63, which is not representable as
    // an int64_t, so the 64-bit bounds are compared against the powers of two
    // themselves rather than against max/min.
    if (is_unsigned) {
        if (v <= 0.0) {
            return 0;
        }
        if (bits >= 64) {
            return v >= std::ldexp(1.0, 64) ? ~0ull : (uint64_t)v;
        }
        if (v >= std::ldexp(1.0, (int)bits) - 1.0) {
            return (1ull << bits) - 1;
        }
        return (uint64_t)v;
    }
    if (bits >= 64) {
        if (v >= std::ldexp(1.0, 63)) {
            return (uint64_t)INT64_MAX;
        }
        if (v <= -std::ldexp(1.0, 63)) {
            return (uint64_t)INT64_MIN;
        }
        return (uint64_t)(int64_t)v;
    }
    double hi = std::ldexp(1.0, (int)bits - 1) - 1.0;
    double lo = -std::ldexp(1.0, (int)bits - 1);
    if (v <= lo) {
        v = lo;
    }
    if (v >= hi) {
        v = hi;
    }
    uint64_t mask = (bits >= 64) ? ~0ull : ((1ull << bits) - 1);
    return (uint64_t)(int64_t)v & mask;
}

double fpSaturate01(double v) {
    return std::isnan(v) ? 0.0 : std::fmin(std::fmax(v, 0.0), 1.0);
}

double fpTranscendental(const std::string& op, double v) {
    return (double)(op == "ex2" ? std::exp2((float)v) : std::log2((float)v));
}

uint64_t fpMulBits(double a, double b, const std::string& type,
                   const std::string& frnd) {
    if (type == "f32") {
        // f32 x f32 is exact in a double, so round only once.
        return fpValueToBitsRounded((double)(float)a * (double)(float)b, type,
                                    frnd);
    }
    // The f64 product needs 106 bits; round off the fma residual instead.
    double hi = a * b;
    return fpApplyFrnd(fpValueToBits(hi, type), std::fma(a, b, -hi), type,
                       frnd);
}

// A floating-point literal: decimal/scientific (1.0, -2.5, 1e3) or PTX hex
// float (0f.., 0d..). Plain integer / 0x.. literals are not FP literals.
bool looksLikeFpLiteral(const std::string& v) {
    // Called for every operand, so index rather than copy.
    size_t b = (!v.empty() && (v[0] == '-' || v[0] == '+')) ? 1 : 0;
    // Literals start with a digit or a dot; identifiers do not, and many
    // contain an 'e'.
    if (b >= v.size() || !(std::isdigit((unsigned char)v[b]) || v[b] == '.')) {
        return false;
    }
    if (v.size() - b > 2 && v[b] == '0' &&
        (v[b + 1] == 'f' || v[b + 1] == 'F' || v[b + 1] == 'd' ||
         v[b + 1] == 'D'))
        return true;
    bool hex =
        v.size() - b > 1 && v[b] == '0' && (v[b + 1] == 'x' || v[b + 1] == 'X');
    return v.find('.', b) != std::string::npos ||
           ((v.find('e', b) != std::string::npos ||
             v.find('E', b) != std::string::npos) &&
            !hex);
}

// Rewrite a float-typed FP literal (decimal, or PTX 0f../0d.. hex) to its
// integer bit-pattern in place. Plain integer/0x.. literals are untouched.
void convertFpInitializer(std::string& value, const std::string& type) {
    if (!isFloatType(type) || value.empty()) return;

    // WARNING dedups identical messages, so this fires once per type.
    if (type == "e4m3") {
        WARNING(BOLD("Problem: ") +
                "e4m3 is non-IEEE (no infinities; OCP encoding) and its "
                "decimal->bits conversion is best-effort.\n" +
                BOLD("Expected: ") + "IEEE floating-point semantics.\n" +
                BOLD("Actual: ") +
                "an opaque 8-bit value; FP arithmetic is not modeled.\n" +
                BOLD("Fix: ") + "treat the value as opaque bits.");
    } else {
        WARNING(BOLD("Problem: ") + "floating-point type " + quote(type) +
                " is modeled as an opaque bit-vector.\n" + BOLD("Expected: ") +
                "IEEE floating-point semantics.\n" + BOLD("Actual: ") +
                "opaque bits; FP arithmetic is not modeled.\n" + BOLD("Fix: ") +
                "treat the value as opaque bits.");
    }

    if (!looksLikeFpLiteral(value)) return;

    std::string s = value;
    bool had_sign = !s.empty() && (s[0] == '-' || s[0] == '+');
    if (had_sign) s = s.substr(1);
    // 0f../0d.. encode the raw bits directly. The bit pattern already carries
    // the sign, so a leading +/- on it is ambiguous and rejected.
    if (s.size() > 2 && s[0] == '0' &&
        (s[1] == 'f' || s[1] == 'F' || s[1] == 'd' || s[1] == 'D')) {
        ASSERT_MSG(!had_sign,
                   BOLD("Problem: ") + "raw FP-bit literal " + quote(value) +
                       " has a sign prefix, but the bit pattern already "
                       "encodes the sign.\n" +
                       BOLD("Expected: ") +
                       "an unsigned 0f/0d bit literal (e.g. 0fBF800000 for "
                       "-1.0).\n" +
                       BOLD("Actual: ") + quote(value) + ".\n" + BOLD("Fix: ") +
                       "drop the sign, or use a signed decimal literal.");
        bool is_d = (s[1] == 'd' || s[1] == 'D');
        std::string hex = s.substr(2);
        char* end = nullptr;
        uint64_t bits = std::strtoull(hex.c_str(), &end, 16);
        ASSERT_MSG(
            hex.size() == (is_d ? 16u : 8u) && *end == '\0',
            BOLD("Problem: ") + "malformed raw FP-bit literal " + quote(value) +
                ".\n" + BOLD("Expected: ") +
                "0f + exactly 8 hex digits (f32) or 0d + exactly 16 (f64).\n" +
                BOLD("Actual: ") + quote(value) + ".\n" + BOLD("Fix: ") +
                "use the right number of hex digits, all 0-9/a-f.");
        value = std::to_string(bits);
        return;
    }

    // Packed float types (f16x2/bf16x2) have no scalar decimal form; a decimal
    // literal here would silently collapse, so require a 0f/0d bit pattern.
    ASSERT_MSG(type != "f16x2" && type != "bf16x2",
               BOLD("Problem: ") + "packed float type " + quote(type) +
                   " has no scalar decimal literal (got " + quote(value) +
                   ").\n" + BOLD("Expected: ") +
                   "a 0f<8 hex digits> bit-pattern literal (the two packed "
                   "lanes).\n" +
                   BOLD("Actual: ") + "decimal literal " + quote(value) +
                   ".\n" + BOLD("Fix: ") + "use a 0f/0d bit-pattern literal.");

    char* dend = nullptr;
    errno = 0;
    double v = std::strtod(value.c_str(), &dend);
    ASSERT_MSG(*dend == '\0' &&
                   !(errno == ERANGE && (v == HUGE_VAL || v == -HUGE_VAL)),
               BOLD("Problem: ") + "malformed or out-of-range FP literal " +
                   quote(value) + ".\n" + BOLD("Expected: ") +
                   "a well-formed decimal float (e.g. 1.0, -2.5, 1e-3).\n" +
                   BOLD("Actual: ") + quote(value) + ".\n" + BOLD("Fix: ") +
                   "remove trailing characters or use an in-range value.");
    value = std::to_string(fpValueToBits(v, type));
}

Address Address::generic(z3::expr address) {
    ASSERT_MSG(address.is_bv() && address.get_sort().bv_size() ==
                                      spaceAddressSizeBits("generic"),
               "Generic addresses must be 64-bit values.");
    return Address(Generic{std::move(address)});
}

Address Address::tmem(z3::expr cta, z3::expr row, z3::expr col) {
    ASSERT_MSG(cta.is_bv() && cta.get_sort().bv_size() == TMEM_OWNER_BITS,
               "TMEM owner CTA must be a 32-bit value.");
    ASSERT_MSG(row.is_bv() && row.get_sort().bv_size() == TMEM_COMPONENT_BITS,
               "TMEM row must be a 16-bit value.");
    ASSERT_MSG(col.is_bv() && col.get_sort().bv_size() == TMEM_COMPONENT_BITS,
               "TMEM column must be a 16-bit value.");
    return Address(TMEM{std::move(cta), std::move(row), std::move(col)});
}

const z3::expr& Address::genericAddress() const {
    ASSERT_MSG(isGeneric(), "Address is not a generic address.");
    return std::get<Generic>(value_).addr;
}

const Address::TMEM& Address::tmemAddress() const {
    ASSERT_MSG(isTmem(), "Address is not a TMEM address.");
    return std::get<TMEM>(value_);
}

z3::context& Address::ctx() const {
    return visit([](const auto& value) -> z3::context& {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Generic>) {
            return value.addr.ctx();
        } else {
            return value.cta.ctx();
        }
    });
}

Address Address::evaluated(const z3::model& solution) const {
    return visit([&solution](const auto& value) -> Address {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Generic>) {
            return Address::generic(solution.eval(value.addr, true));
        } else {
            return Address::tmem(solution.eval(value.cta, true),
                                 solution.eval(value.row, true),
                                 solution.eval(value.col, true));
        }
    });
}

Address decodeTmemAddress(z3::expr taddr, z3::expr owner_cta) {
    ASSERT_MSG(taddr.is_bv() && taddr.get_sort().bv_size() == TMEM_ADDRESS_BITS,
               "TMEM addresses must be 32-bit values.");
    ASSERT_MSG(
        owner_cta.is_bv() && owner_cta.get_sort().bv_size() == TMEM_OWNER_BITS,
        "TMEM owner CTA must be a 32-bit value.");
    return Address::tmem(owner_cta, taddr.extract(31, 16),
                         taddr.extract(15, 0));
}

namespace {

z3::expr sameTmemCell(const Address::TMEM& lhs, const Address::TMEM& rhs) {
    return (lhs.cta == rhs.cta && lhs.row == rhs.row && lhs.col == rhs.col)
        .simplify();
}

}  // namespace

GenericAddressMap::GenericAddressMap(Solver* solver)
    : shared_base_(solver->ctx_.bv_const("shared_base",
                                         spaceAddressSizeBits("generic"))),
      shared_size_(solver->ctx_.bv_const("shared_size",
                                         spaceAddressSizeBits("generic"))),
      cta_window_size_(solver->ctx_.bv_const("cta_window_size",
                                             spaceAddressSizeBits("shared"))) {}

void GenericAddressMap::setCtasPerCluster(unsigned ctas) {
    cta_windows_.clear();
    for (unsigned cta = 0; cta < ctas; cta++) {
        cta_windows_.push_back(cta_window_size_.ctx().bv_const(
            ("cta_window_" + std::to_string(cta)).c_str(),
            spaceAddressSizeBits("shared")));
    }
}

z3::expr GenericAddressMap::ctaWindow(z3::expr cta) {
    ASSERT_MSG(!cta_windows_.empty(), "The CTAs of a cluster have no windows.");
    z3::expr window = cta_windows_.back();
    for (size_t rank = cta_windows_.size() - 1; rank-- > 0;) {
        window = z3::ite(cta == (int)rank, cta_windows_[rank], window);
    }
    return window.simplify();
}

// The address in CTA cta's window at addr's offset in its own window. As an
// NVLitmus optimisation, a caller that knows addr's CTA passes it as addr_cta.
z3::expr GenericAddressMap::mapa(z3::expr addr, z3::expr cta,
                                 std::optional<z3::expr> addr_cta) {
    if (addr_cta) {
        return (ctaWindow(cta) + (addr - ctaWindow(*addr_cta))).simplify();
    }
    z3::expr offset = addr - cta_windows_.back();
    for (size_t rank = cta_windows_.size() - 1; rank-- > 0;) {
        z3::expr from_start = addr - cta_windows_[rank];
        offset =
            z3::ite(z3::ult(from_start, cta_window_size_), from_start, offset);
    }
    return ctaWindow(cta) + offset;
}

z3::expr AddressSemantics::sameVirtualAddress(const Address& lhs,
                                              const Address& rhs) const {
    return Address::visit2(
        [&lhs](const auto& lhs_value, const auto& rhs_value) -> z3::expr {
            using Lhs = std::decay_t<decltype(lhs_value)>;
            using Rhs = std::decay_t<decltype(rhs_value)>;
            if constexpr (std::is_same_v<Lhs, Address::Generic> &&
                          std::is_same_v<Rhs, Address::Generic>) {
                return (lhs_value.addr == rhs_value.addr).simplify();
            } else if constexpr (std::is_same_v<Lhs, Address::TMEM> &&
                                 std::is_same_v<Rhs, Address::TMEM>) {
                return sameTmemCell(lhs_value, rhs_value);
            } else {
                return lhs.ctx().bool_val(false);
            }
        },
        lhs, rhs);
}

z3::expr AddressSemantics::inRange(const Address& base, const z3::expr& bytes,
                                   const Address& address) const {
    return Address::visit2(
        [&base, &bytes](const auto& base_value, const auto& value) -> z3::expr {
            using Base = std::decay_t<decltype(base_value)>;
            using Value = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Base, Address::Generic> &&
                          std::is_same_v<Value, Address::Generic>) {
                return z3::ult(value.addr - base_value.addr, bytes).simplify();
            } else {
                return base.ctx().bool_val(false);
            }
        },
        base, address);
}

z3::expr AddressSemantics::properlyAligned(const Address& address,
                                           const z3::expr& bytes) const {
    return address.visit([&address, &bytes](const auto& value) -> z3::expr {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Address::Generic>) {
            ASSERT_MSG(bytes.is_bv() && bytes.get_sort().bv_size() ==
                                            value.addr.get_sort().bv_size(),
                       "Access width must be as wide as the address.");
            return (value.addr & (bytes - 1)) == 0;
        } else {
            // A one-cell TMEM event is naturally 32-bit-cell aligned.
            return address.ctx().bool_val(true);
        }
    });
}

z3::expr AddressSemantics::accessWidthMatchesData(const Address& address,
                                                  const z3::expr& bytes,
                                                  unsigned data_bits) const {
    return address.visit([&bytes, data_bits](const auto& value) -> z3::expr {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Address::Generic>) {
            return bytes * 8 == static_cast<int>(data_bits);
        } else {
            // The addressing layer represents one 32-bit cell per event.
            // Wide tcgen05 operations must emit one event for each cell.
            ASSERT_MSG(data_bits == 32,
                       "TMEM events must contain one 32-bit cell; split "
                       "wide tcgen05 accesses into per-cell events.");
            return bytes == 4;
        }
    });
}

z3::expr AddressSemantics::isShared(const Address& address) const {
    return address.visit([this, &address](const auto& value) -> z3::expr {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Address::Generic>) {
            return generic_address_map_->isShared(value.addr);
        } else {
            return address.ctx().bool_val(false);
        }
    });
}

z3::expr AddressSemantics::ownerIsClusterRelative(
    const Address& address) const {
    return address.visit([this, &address](const auto& value) -> z3::expr {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Address::Generic>) {
            return generic_address_map_->isShared(value.addr);
        } else {
            return address.ctx().bool_val(true);
        }
    });
}

bool AddressSemantics::hasDeclaredObjects(const Address& address) const {
    return address.isGeneric();
}

std::string AddressSemantics::toString(const Address& address) const {
    return address.visit([this](const auto& value) {
        using Kind = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Kind, Address::Generic>) {
            return generic_address_map_->toString(value.addr);
        } else {
            return "TMEM(cta=" + toShortString(value.cta) +
                   ", row=" + toShortString(value.row) +
                   ", col=" + toShortString(value.col) + ")";
        }
    });
}

z3::expr GenericAddressMap::toGeneric(std::string space, z3::expr addr) {
    if (space != "shared" && space != "shared::cluster" &&
        space != "shared::cta") {
        return addr;
    }

    unsigned g_bits = spaceAddressSizeBits("generic");
    unsigned s_bits = spaceAddressSizeBits("shared");
    if (g_bits == s_bits) {
        return shared_base_ + addr;
    }
    // Wider operands are truncated (PTX ISA 9.4, Addresses as Operands).
    z3::expr shared =
        addr.get_sort().bv_size() > s_bits ? addr.extract(s_bits - 1, 0) : addr;
    return shared_base_ + z3::zext(shared, g_bits - s_bits);
}

z3::expr GenericAddressMap::fromGeneric(std::string space, z3::expr addr,
                                        std::string instr_line_info) {
    unsigned g_bits = spaceAddressSizeBits("generic");
    unsigned s_bits = spaceAddressSizeBits(space);

    if (space == "shared" || space == "shared::cta" ||
        space == "shared::cluster") {
        if (g_bits == s_bits) {
            return addr - shared_base_;
        } else {
            return (addr - shared_base_).extract(s_bits - 1, 0);
        }
    } else if (space == "global") {
        ASSERT_MSG(g_bits == s_bits,
                   "number of generic address bits(" + std::to_string(g_bits) +
                       ") and given space bits (" + std::to_string(s_bits) +
                       ") should match. On " + instr_line_info);
        return addr;
    } else {
        UNIMPLEMENTED("fromGeneric " + space + " on " + instr_line_info);
    }
}

z3::expr GenericAddressMap::isShared(z3::expr va) {
    return z3::ult(va - shared_base_, shared_size_);
}

z3::expr GenericAddressMap::inCtaWindow(z3::expr va, z3::expr cta) {
    unsigned g_bits = spaceAddressSizeBits("generic");
    unsigned s_bits = spaceAddressSizeBits("shared");
    return z3::ult(va - toGeneric("shared::cluster", ctaWindow(cta)),
                   z3::zext(cta_window_size_, g_bits - s_bits));
}

z3::expr GenericAddressMap::isGlobal(z3::expr va) {
    return !isShared(va);
}

std::string GenericAddressMap::toString(z3::expr addr) {
    return toShortString(addr.simplify());
}

std::string GenericAddressMap::toString(z3::model& solution) {
    std::stringstream s;
    s << "shared_base=" << solution.eval(shared_base_, true) << "\n";
    return s.str();
}

// ---------------------------------------------------------------------------
// Helpers for opaque objects (tensor-maps and mbarriers) whose fields are
// slices of one bit-vector.
// ---------------------------------------------------------------------------

namespace {
// The `width` bits of `e` starting at bit `lo`.
z3::expr field(const z3::expr& e, unsigned lo, unsigned width) {
    return e.extract(lo + width - 1, lo);
}

// `e` zero-extended or truncated to `width` bits.
z3::expr resize(const z3::expr& e, unsigned width) {
    unsigned w = e.get_sort().bv_size();
    if (w < width) return z3::zext(e, width - w);
    if (w > width) return e.extract(width - 1, 0);
    return e;
}
}  // namespace

// ---------------------------------------------------------------------------
// Tensormap
//
// The packing below is the only place that knows where each field lives in
// the 1024-bit memory value. Fields are packed from bit 0 upwards with no
// gaps, in the order of FIELDS. Each position follows from the widths before
// it; the bits above the last field are 0.
// ---------------------------------------------------------------------------

namespace {
using TM = Tensormap;

struct FieldInfo {
    TM::Field field;
    const char* name;
    unsigned bits;
};

// In packing order, which is also the order of the Field enum: FIELDS[k]
// describes the field whose enum value is k. The widths are those of
// tensormap.replace's new_val.
constexpr FieldInfo FIELDS[] = {
    {TM::Field::Rank, "rank", 32},
    {TM::Field::Elemtype, "elemtype", 32},
    {TM::Field::GlobalDim, "global_dim", 32},
    {TM::Field::BoxDim, "box_dim", 32},
    {TM::Field::ElementStride, "element_stride", 32},
    {TM::Field::GlobalAddress, "global_address", 64},
};
constexpr size_t NUM_FIELDS = sizeof(FIELDS) / sizeof(FIELDS[0]);

constexpr size_t index(TM::Field field) {
    return static_cast<size_t>(field);
}

constexpr bool indexedByField() {
    for (size_t k = 0; k < NUM_FIELDS; ++k) {
        if (index(FIELDS[k].field) != k) return false;
    }
    return true;
}
static_assert(indexedByField(), "FIELDS must follow the order of Field");
static_assert(NUM_FIELDS == index(TM::Field::GlobalAddress) + 1,
              "FIELDS must list every Field");

constexpr const FieldInfo& info(TM::Field field) {
    return FIELDS[index(field)];
}

// The lowest bit of `field` in the memory value.
constexpr unsigned offset(TM::Field field) {
    unsigned lo = 0;
    for (size_t k = 0; k < index(field); ++k) lo += FIELDS[k].bits;
    return lo;
}

constexpr unsigned usedBits() {
    unsigned bits = 0;
    for (const FieldInfo& f : FIELDS) bits += f.bits;
    return bits;
}

static_assert(usedBits() <= TM::SIZE_BITS, "tensormap fields exceed 1024 bits");
static_assert(offset(TM::Field::GlobalAddress) % 8 == 0,
              "the tensormap global address must start on a byte boundary");

// Indexed by elemtype code: PTX ISA, tensormap.replace, "Tensormap new_val
// validity". These codes are not the CUtensorMapDataType values.
const char* const ELEMTYPE_NAMES[] = {
    "u8",       "u16",   "u32",       "s32",      "u64",  "s64",
    "f16",      "f32",   "f32.ftz",   "f64",      "bf16", "tf32",
    "tf32.ftz", "b4x16", "b4x16_p64", "b6x16_p32"};
static_assert(sizeof(ELEMTYPE_NAMES) / sizeof(ELEMTYPE_NAMES[0]) ==
                  TM::NUM_ELEMTYPES,
              "every elemtype code has a name");

// A constant field value, or nullopt if `e` is symbolic.
std::optional<uint64_t> constant(const z3::expr& e) {
    z3::expr v = e.simplify();
    if (!v.is_numeral()) return std::nullopt;
    return v.get_numeral_uint64();
}

// How a field prints: what a constant value means, followed by the value;
// the value alone if it means nothing; the expression if it is symbolic.
std::string rankToString(const z3::expr& e) {
    std::optional<uint64_t> code = constant(e);
    if (!code) return toSignedOrString(e);
    if (*code > 4) return std::to_string(*code);
    return std::to_string(*code + 1) + "D(" + std::to_string(*code) + ")";
}

std::string elemtypeToString(const z3::expr& e) {
    std::optional<uint64_t> code = constant(e);
    if (!code) return toSignedOrString(e);
    if (*code >= TM::NUM_ELEMTYPES) return std::to_string(*code);
    return TM::elemtypeName(*code) + "(" + std::to_string(*code) + ")";
}
}  // namespace

std::string Tensormap::fieldName(Field field) {
    return info(field).name;
}

std::optional<Tensormap::Field> Tensormap::fieldByName(
    const std::string& name) {
    for (const FieldInfo& f : FIELDS) {
        if (name == f.name) return f.field;
    }
    return std::nullopt;
}

unsigned Tensormap::fieldBits(Field field) {
    return info(field).bits;
}

std::optional<unsigned> Tensormap::elemtypeCode(const std::string& name) {
    std::string n = !name.empty() && name[0] == '.' ? name.substr(1) : name;
    if (n == "b6p2x16") {  // the ISA's alternative name for b6x16_p32
        n = "b6x16_p32";
    }
    for (unsigned code = 0; code < NUM_ELEMTYPES; ++code) {
        if (n == ELEMTYPE_NAMES[code]) return code;
    }
    return std::nullopt;
}

std::string Tensormap::elemtypeName(unsigned code) {
    ASSERT_MSG(code < NUM_ELEMTYPES,
               "tensormap elemtype code " + std::to_string(code) +
                   " is out of range [0, " + std::to_string(NUM_ELEMTYPES - 1) +
                   "]");
    return ELEMTYPE_NAMES[code];
}

std::string Tensormap::declaredValue(
    const std::vector<std::pair<Field, uint64_t>>& values) {
    z3::context c;
    Tensormap d(c.bv_val(0, SIZE_BITS));
    for (const auto& [f, value] : values) {
        d.set(f, c.bv_val(value, 64));
    }
    std::string decimal;
    ASSERT_MSG(d.contents_.simplify().is_numeral(decimal),
               "a declared tensormap must be a constant");
    return decimal;
}

z3::expr Tensormap::get(Field f) const {
    return field(contents_, offset(f), info(f).bits).simplify();
}

void Tensormap::set(Field f, const z3::expr& value) {
    unsigned lo = offset(f);
    unsigned hi = lo + info(f).bits;
    z3::expr_vector v(contents_.ctx());  // most significant first
    if (hi < SIZE_BITS) v.push_back(field(contents_, hi, SIZE_BITS - hi));
    v.push_back(resize(value, info(f).bits));
    if (lo > 0) v.push_back(field(contents_, 0, lo));
    contents_ = z3::concat(v).simplify();
}

std::string Tensormap::toString() const {
    std::stringstream s;
    s << "{\n  vaddr:" << toShortString(get(Field::GlobalAddress)) << ",\n";
    s << "  rank:" << rankToString(get(Field::Rank)) << ",\n";
    s << "  gdim:" << toSignedOrString(get(Field::GlobalDim)) << ", ";
    s << "  bdim:" << toSignedOrString(get(Field::BoxDim)) << ",\n";
    s << "  etype:" << elemtypeToString(get(Field::Elemtype)) << ", ";
    s << "  estride:" << toSignedOrString(get(Field::ElementStride)) << " }";
    return s.str();
}

// ---------------------------------------------------------------------------
// TransactionBarrier
//
// The packing below is the only place that knows where each field lives in
// the 64-bit memory value. Fields are packed from bit 0 upwards with no gaps,
// in the order the PTX ISA lists them: phase, pending count, expected count,
// tx-count. Each position follows from the widths before it; the bits above
// the last field are 0.
// ---------------------------------------------------------------------------

namespace {
using TB = TransactionBarrier;
constexpr unsigned PHASE_LO = 0;
constexpr unsigned PENDING_LO = PHASE_LO + TB::PHASE_BITS;
constexpr unsigned EXPECTED_LO = PENDING_LO + TB::PENDING_BITS;
constexpr unsigned TX_LO = EXPECTED_LO + TB::EXPECTED_BITS;
constexpr unsigned USED_BITS = TX_LO + TB::TX_BITS;
static_assert(USED_BITS <= 64, "mbarrier fields exceed 64 bits");

uint64_t mask(unsigned width) {
    return (1ull << width) - 1;
}

// Counts are 32-bit operands. A count is in range iff, read as unsigned, it
// fits in `bits` bits.
z3::expr countInRange(const z3::expr& count, unsigned bits) {
    return z3::ult(count, count.ctx().bv_val(uint64_t{1} << bits, 32));
}

// A count of 0 is undefined for arrive-on, expect-tx and complete-tx.
z3::expr nonZero(const z3::expr& count) {
    return count != count.ctx().bv_val(0, 32);
}

// The tx-count must stay within [-(2^20 - 1), 2^20 - 1].
z3::expr txInRange(const z3::expr& tx32) {
    const int64_t max = (1ll << (TransactionBarrier::TX_BITS - 1)) - 1;
    z3::context& c = tx32.ctx();
    return tx32 <= c.bv_val(max, 32) && tx32 >= c.bv_val(-max, 32);
}
}  // namespace

TransactionBarrier::TransactionBarrier(z3::expr contents)
    : contents_(contents), undefined_(contents.ctx().bool_val(false)) {}

TransactionBarrier::Fields::Fields(z3::expr e)
    : phase_(field(e, PHASE_LO, PHASE_BITS)),
      pending_(field(e, PENDING_LO, PENDING_BITS)),
      tx_(field(e, TX_LO, TX_BITS)),
      expected_(field(e, EXPECTED_LO, EXPECTED_BITS)) {}

z3::expr TransactionBarrier::Fields::pack() {
    z3::context& c = phase_.ctx();
    z3::expr_vector v(c);  // most significant first
    if (USED_BITS < 64) v.push_back(c.bv_val(0, 64 - USED_BITS));
    v.push_back(tx_);
    v.push_back(expected_);
    v.push_back(pending_);
    v.push_back(phase_);
    return z3::concat(v);
}

uint64_t TransactionBarrier::packed(uint64_t phase, uint64_t pending,
                                    uint64_t tx, uint64_t expected) {
    return ((phase & mask(PHASE_BITS)) << PHASE_LO) |
           ((pending & mask(PENDING_BITS)) << PENDING_LO) |
           ((expected & mask(EXPECTED_BITS)) << EXPECTED_LO) |
           ((tx & mask(TX_BITS)) << TX_LO);
}

TransactionBarrier TransactionBarrier::init(z3::expr count) {
    ASSERT_MSG(count.get_sort().bv_size() == 32,
               "mbarrier count must be a 32-bit integer.");
    z3::context& c = count.ctx();
    Fields f(c.bv_val(0, 64));
    f.pending_ = resize(count, PENDING_BITS);
    f.expected_ = resize(count, EXPECTED_BITS);
    TransactionBarrier b(f.pack());
    // A count the arrival counts cannot hold is undefined.
    b.undefined_ = !countInRange(count, PENDING_BITS);
    return b;
}

std::string TransactionBarrier::toString() {
    Fields f(contents_);
    std::stringstream s;
    s << "{p:" << toSignedOrString(f.phase_) << ", ";
    s << "a:" << toSignedOrString(f.pending_) << ", ";
    s << "t:" << toSignedOrString(f.tx_) << ", ";
    s << "e:" << toSignedOrString(f.expected_) << "}";
    return s.str();
}

void TransactionBarrier::update(Fields f, z3::expr undefined) {
    f.completePhaseIfDone();
    contents_ = f.pack();
    undefined_ = undefined_ || undefined;
}

// When no arrivals and no transactions are pending, the current phase
// completes: the phase advances and the pending count is re-armed.
// When both the arrival and transaction become zero, and before any
// thread observes completion of the current barrier phase,
// the phase completion step runs, atomically performing:
// - advancing the phase (by incrementing it by 1),
// - re-initialization of arrival count to the expected arrival count,
// - transaction count remains zero.
void TransactionBarrier::Fields::completePhaseIfDone() {
    z3::expr done = pending_ == 0 && tx_ == 0;
    phase_ = z3::ite(done, phase_ + 1, phase_);
    pending_ = z3::ite(done, resize(expected_, PENDING_BITS), pending_);
}

void TransactionBarrier::arrive(z3::expr count) {
    ASSERT_MSG(count.get_sort().bv_size() == 32,
               "mbarrier count must be a 32-bit integer.");
    Fields f(contents_);
    // Arriving for no thread, or for more threads than are pending, is
    // undefined.
    z3::expr ok = nonZero(count) && z3::ule(count, resize(f.pending_, 32));
    f.pending_ = f.pending_ - resize(count, PENDING_BITS);
    update(f, !ok);
}

void TransactionBarrier::expect_tx(z3::expr count) {
    ASSERT_MSG(count.get_sort().bv_size() == 32,
               "mbarrier count must be a 32-bit integer.");
    Fields f(contents_);
    z3::expr tx = z3::sext(f.tx_, 32 - TX_BITS) + count;
    z3::expr ok =
        nonZero(count) && countInRange(count, TX_BITS - 1) && txInRange(tx);
    f.tx_ = tx.extract(TX_BITS - 1, 0);
    update(f, !ok);
}

void TransactionBarrier::complete_tx(z3::expr count) {
    ASSERT_MSG(count.get_sort().bv_size() == 32,
               "mbarrier count must be a 32-bit integer.");
    Fields f(contents_);
    z3::expr tx = z3::sext(f.tx_, 32 - TX_BITS) - count;
    z3::expr ok =
        nonZero(count) && countInRange(count, TX_BITS - 1) && txInRange(tx);
    f.tx_ = tx.extract(TX_BITS - 1, 0);
    update(f, !ok);
}

// expect-tx by `count`, then arrive once, as a single atomic update: the
// phase can only complete after both. Unlike a standalone expect-tx, a
// `count` of 0 is allowed: the update is then a plain arrive.
void TransactionBarrier::arrive_expect_tx(z3::expr count) {
    ASSERT_MSG(count.get_sort().bv_size() == 32,
               "mbarrier count must be a 32-bit integer.");
    Fields f(contents_);
    z3::expr tx = z3::sext(f.tx_, 32 - TX_BITS) + count;
    z3::expr ok =
        countInRange(count, TX_BITS - 1) && txInRange(tx) && f.pending_ != 0;
    f.tx_ = tx.extract(TX_BITS - 1, 0);
    f.pending_ = f.pending_ - 1;
    update(f, !ok);
}

z3::expr TransactionBarrier::arrive_state() {
    return resize(Fields(contents_).phase_.extract(0, 0), 64);
}

z3::expr TransactionBarrier::completed(z3::expr state) {
    // `state` names a phase by its parity, i.e. its lowest bit.
    return state.extract(0, 0) != Fields(contents_).phase_.extract(0, 0);
}

}  // namespace ptx
}  // namespace rubigi
