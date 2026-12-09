// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "ptx/inst.h"
#include "ptx/program_to_model.h"

namespace rubigi {
namespace ptx {

// PTX ISA 9.4, "Generic Addressing" and "Shared State Space": a .global
// address is outside the shared window, a .shared::cta address is in the
// executing CTA's window, and a .shared::cluster address is in the shared
// window.
z3::expr ThreadExecutor::genericAddress(const Instruction* i,
                                        const std::string& ss, z3::expr a,
                                        const std::string& operand) {
    z3::expr va = program_to_model_->amap_->toGeneric(ss, a);
    // A declared .shared variable lies in its window already.
    const std::string& name = i->operands_.at(operand).name_;
    if (isObject(name) && regs_.find(name) == regs_.end()) {
        const std::string& obj_ss = program()->objects_.at(name).space_;
        if (obj_ss == "shared" || obj_ss == "shared::cta" ||
            obj_ss == "shared::cluster") {
            return va;
        }
    }
    if (ss == "global") {
        program_to_model_->solver_->addFact(
            z3::implies(inst_condition_,
                        program_to_model_->amap_->isGlobal(va)),
            positionInfo(i) +
                ": a .global address is outside the shared window");
    } else if (ss == "shared" || ss == "shared::cta") {
        program_to_model_->solver_->addFact(
            z3::implies(inst_condition_,
                        program_to_model_->amap_->inCtaWindow(va, ctaRank())),
            positionInfo(i) +
                ": a .shared::cta address is in the executing CTA's window");
    } else if (ss == "shared::cluster") {
        program_to_model_->solver_->addFact(
            z3::implies(inst_condition_,
                        program_to_model_->amap_->isShared(va)),
            positionInfo(i) +
                ": a .shared::cluster address is in the shared window");
    }
    return va;
}

// shl's and shr's 32-bit b, clamped to a's width and sized to a (PTX ISA 9.4,
// shl and shr).
static z3::expr shiftAmount(const z3::expr& a, z3::expr b) {
    unsigned n = a.get_sort().bv_size();
    z3::expr width = a.ctx().bv_val(n, 32);
    b = z3::ite(z3::ugt(b, width), width, b);
    return n > 32 ? z3::zext(b, n - 32) : b.extract(n - 1, 0);
}

void InstructionForm::init() {
    ASSERT_MSG(forms_.empty(), "InstructionForm::init() is called twice");
    // .sat only valid for .s32 (enforced in the handler)
    registerInstructionForms(R"(
add{.sat}.type d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64,
          .u16x2, .s16x2 };
)");

    registerInstructionForms(R"(
and.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
)");

    registerInstructionForms(R"(
not.type d, a;

.type = { .b16, .b32, .b64, .pred };
)");

    // merging the forms together
    // .op/.space/.sem/.scope may appear in any order (handled by the parser)
    // FP-add types (f16/bf16/f16x2/bf16x2/f32/f64) and .noftz are parsed for
    // memory-model analysis only; their add is a raw bit-vector add.
    registerInstructionForms(R"(
atom{.sem}{.scope}{.space}.op{.noftz}{.level::cache_hint}.type d, [a], b{, cache-policy};

.space =              { .global, .shared{::cta, ::cluster} };
.sem =                { .relaxed, .acquire, .release, .acq_rel };
.scope =              { .cta, .cluster, .gpu, .sys };

.op =                 { .and, .or, .xor,
                        .cas, .exch,
                        .add, .inc, .dec,
                        .min, .max,
                        .add };
.level::cache_hint =  { .L2::cache_hint };
.type =               { .b32, .b64, .b128, .u32, .u64, .s32, .s64,
                        .f16, .f16x2, .bf16, .bf16x2, .f32, .f64 };
)");

    registerInstructionForms(R"(
red{.sem}{.scope}{.space}.op{.noftz}{.level::cache_hint}.type          [a], b{, cache-policy};

.space =              { .global, .shared{::cta, ::cluster} };
.sem =                {.relaxed, .release};
.scope =              {.cta, .cluster, .gpu, .sys};

.op =                 { .and, .or, .xor,
                        .add, .inc, .dec,
                        .min, .max };
.level::cache_hint =  { .L2::cache_hint };
.type =               { .b32, .b64, .u32, .u64, .s32, .s64,
                        .f16, .f16x2, .bf16, .bf16x2, .f32, .f64 };
)");

    // ignoring MIN, MAX, INC, DEC, AND, OR, XOR, and MMIO
    registerInstructionForms(R"(
red.async.sem.scope{.ss}.completion_mechanism.op.type [a], b, [mbar];

.sem  = { .relaxed };
.scope = { .cluster };
.ss   = { .shared::cluster };
.type = { .u32, .s32, .u64 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };
.op = { .add };
)");

    // variant that doesn't have a completion mechanism
    registerInstructionForms(R"(
red.async.release.scope{.ss}.op.type [a], b;

.scope = { .gpu, .sys };
.ss   = { .global };
.op   = { .add };
.type = { .u32, .s32, .u64, .s64 };
)");

    // leaving out the .red variants
    registerInstructionForms(R"(
barrier{.cta}.sync{.aligned}      {a}{, b};
barrier{.cta}.arrive{.aligned}    a, b;

bar{.cta}.sync      {a}{, b};
bar{.cta}.arrive    a, b;

bar.warp.sync {membermask};
)");

    registerInstructionForms(R"(
barrier.cluster.arrive{.sem}{.aligned};
barrier.cluster.wait{.acquire}{.aligned};

.sem = {.release, .relaxed}
)");

    // PTX lists the predicated branch separately
    registerInstructionForms(R"(
bra{.uni}  tgt;
)");

    registerInstructionForms(R"(
// direct call to named function, func is a symbol
call{.uni} (ret-param), func, (param-list);
call{.uni} func, (param-list);
call{.uni} func;
)");

    // Merged the .cg and .ca forms together into .cop
    // Used .dst and .src instead of hard-coding (for easier parsing)
    // Remove the cp-size option (for easier parsing)
    registerInstructionForms(R"(
cp.async.cop.dst.src{.sem}{.scope}{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], cp-size{, src-size}{, cache-policy} ;

.dst =                   { .shared{::cta} }
.src =                   { .global }
.sem =                   { .relaxed };
.scope =                 { .cta, .cluster, .gpu, .sys };
.cop =                   { .ca, .cg }
.level::cache_hint =     { .L2::cache_hint }
.level::prefetch_size =  { .L2::64B, .L2::128B, .L2::256B }
)");

    registerInstructionForms(R"(
cp.async.commit_group;
cp.async.wait_group N;
cp.async.wait_all;
)");

    // no multicast
    registerInstructionForms(R"(
cp.async.bulk.dst.src.completion_mechanism{.level::cache_hint}{.sem}{.scope}{.type}
                      [dstMem], [srcMem], size, [mbar] {, cache-policy};
.dst =                  { .shared::cluster, .shared::cta }
.src =                  { .global, .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.level::cache_hint =    { .L2::cache_hint }
.scope =                { .sys }
.sem  =                 { .relaxed }
.type =                 { .b32, .b128 }
)");

    registerInstructionForms(R"(
cp.async.bulk.dst.src.completion_mechanism{.level::cache_hint}{.sem}{.scope}{.type} [dstMem], [srcMem], size{, cache-policy};

.dst =                  { .global }
.src =                  { .shared{::cta} }
.completion_mechanism = { .bulk_group }
.level::cache_hint =    { .L2::cache_hint }
.sem =                  { .relaxed }
.scope =                { .cta, .cluster, .gpu, .sys }
.type =                 { .u32, .b128 }
)");

    // only 1d tile tensor cp bulk group, with tensorCoords of 0
    registerInstructionForms(R"(
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.level::cache_hint}
                                   [tensorMap, {tensorCoords}], [srcMem] {, cache-policy};

.dst =                  { .global }
.src =                  { .shared{::cta} }
.dim =                  { .1d }
.completion_mechanism = { .bulk_group }
.load_mode =            { .tile }
.level::cache_hint =    { .L2::cache_hint }
)");

    registerInstructionForms(R"(
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.level::cache_hint}
                                   [dstMem], [tensorMap, {tensorCoords}], [mbar];

.dst =                  { .shared{::cta}, .shared::cluster }
.src =                  { .global }
.dim =                  { .1d }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.load_mode =            { .tile }
.level::cache_hint =    { .L2::cache_hint }
)");

    registerInstructionForms(R"(
cp.async.mbarrier.arrive{.noinc}{.ss}.b64 [addr];

.ss = { .shared{::cta}};
)");

    registerInstructionForms(R"(
cp.async.bulk.commit_group;
cp.async.bulk.wait_group{.read} N;
)");

    // .irnd rounds float -> int, .frnd the other way; never both at once.
    registerInstructionForms(R"(
cvt{.irnd}{.frnd}{.ftz}{.sat}.dtype.atype  d, a;

.irnd  = { .rni, .rzi, .rmi, .rpi };
.frnd  = { .rn, .rz, .rm, .rp };
.dtype = { .u8, .u16, .u32, .u64,
           .s8, .s16, .s32, .s64,
           .f16, .f32, .f64 };
.atype = { .u8, .u16, .u32, .u64,
           .s8, .s16, .s32, .s64,
           .f16, .f32, .f64 };
)");

    // Transcendentals; folded when the operand is constant.
    registerInstructionForms(R"(
ex2.approx{.ftz}.f32  d, a;
)");

    registerInstructionForms(R"(
lg2.approx{.ftz}.f32  d, a;
)");

    // Non-16x2 subset
    // .relu not supported
    registerInstructionForms(R"(
min.type          d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    // ditto
    registerInstructionForms(R"(
max.type          d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
abs.type  d, a;

.type = { .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
rem.type  d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
div.type  d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
neg.type  d, a;

.type = { .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
sad.type  d, a, b, c;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
// convert const, global, local, or shared address to generic address
// the ISA uses 'size' instead of 'type', they are equivalent
// for our needs
cvta.space.type  p, a;        // source address in register a
cvta.space.type  p, var;      // get generic address of var
cvta.space.type  p, var+imm;  // generic address of var+offset

// convert generic address to const, global, local, or shared address
cvta.to.space.type  p, generic_addr;

.space = { .const, .global, .local, .shared{::cta, ::cluster}, .param{::entry} };
.type  = { .u32, .u64 };
)");

    // Modified to avoid the period in .proxykind
    // Modified to add surface and texture proxykinds
    registerInstructionForms(R"(
fence{.sem}.scope;
fence.op_restrict.release.cluster;
fence.acquire.sync_restrict.cluster;
fence.release.sync_restrict.cluster;
fence.proxy.proxykind{.ss};
membar.level;
membar.proxy.proxykind{.ss};

.sem       = { .sc, .acquire, .release, .acq_rel };
.scope     = { .cta, .cluster, .gpu, .sys };
.level     = { .cta, .gl, .sys };
.proxykind = { .async, .surface, .texture, .proxyA, .proxyB, .proxyC };
.ss        = { .global, .shared::{cta, cluster} };
.op_restrict = { .mbarrier_init };
.sync_restrict = { .sync_restrict::shared::cta, .sync_restrict::shared::cluster };
)");

    registerInstructionForms(R"(
ld{.weak}{.ss}{.cop}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{.unified}{, cache-policy};

ld{.weak}{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{.unified}{, cache-policy};

ld.volatile{.ss}{.level::prefetch_size}{.vec}.type  d, [a];

ld.relaxed.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};
ld.relaxed{.proxykind}.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};

ld.acquire.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};
ld.acquire{.proxykind}.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};

.proxykind =                { .proxy::proxyA, .proxy::proxyB, .proxy::proxyC,
                              .proxy::tensormap, .proxy::texture, .proxy::surface,
                              .proxy::async };
.ss =                       { .const, .global, .local, .param, .shared{::cta, ::cluster} };
.cop =                      { .ca, .cg, .cs, .lu, .cv };
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level::cache_hint =        { .L2::cache_hint };
.level::prefetch_size =     { .L2::64B, .L2::128B, .L2::256B }
.scope =                    { .cta, .cluster, .gpu, .sys };
.vec =                      { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64, .b1024 };
)");

    // no .sat
    registerInstructionForms(R"(
mad.mode.type  d, a, b, c;

.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
mapa{.space}.type          d, a, b;

.space = { .shared::cluster }
.type  = { .u32, .u64 }
)");

    // split out the .ss for parsing convenienve
    registerInstructionForms(R"(
mbarrier.init{.ss}.b64 [addr], count;

.ss = { .shared{::cta}};
)");

    registerInstructionForms(R"(
mbarrier.inval{.ss}.b64 [addr];

.ss = { .shared{::cta}};
)");

    // splitting into shared::cta forms and shared::cluster forms for parsing
    // convenience
    // add relaxed form
    registerInstructionForms(R"(
mbarrier.arrive{.sem}{.scope}{.ss}.b64           state, [addr]{, count};
mbarrier.arrive.expect_tx{.sem}{.scope}{.ss}.b64 state, [addr], txCount;
mbarrier.arrive.noComplete{.sem}{.cta}{.ss}.b64  state, [addr], count;

.ss    = { .shared{::cta} }
.sem   = { .relaxed, .release }
.scope = { .cta, .cluster }
)");

    // add relaxed form
    registerInstructionForms(R"(
mbarrier.arrive{.sem}{.scope}{.ss}.b64         _, [addr] {,count};
mbarrier.arrive.expect_tx{.sem}{.scope}{.ss}.b64   _, [addr], txCount;

.ss    = { .shared{::cta}, .shared::cluster }
.sem   = { .relaxed, .release }
.scope = { .cta, .cluster }
)");

    // add relaxed forms
    // the ISA hardcodes the type as b64, but we must specify the type
    // as operandContents looks for this modifier
    registerInstructionForms(R"(
mbarrier.test_wait{.sem}{.scope}{.ss}.type        waitComplete, [addr], state;
mbarrier.test_wait.parity{.sem}{.scope}{.ss}.type waitComplete, [addr], phaseParity;

mbarrier.try_wait{.sem}{.scope}{.ss}.type         waitComplete, [addr], state
                                                               {, suspendTimeHint};

mbarrier.try_wait.parity{.sem}{.scope}{.ss}.type  waitComplete, [addr], phaseParity
                                                               {, suspendTimeHint};

.type  = { .b64 }
.ss    = { .shared{::cta} }
.sem   = { .relaxed, .acquire }
.scope = { .cta, .cluster }
    )");

    registerInstructionForms(R"(
mov.type  d, a;
mov.type  d, sreg;
mov.type  d, avar;       // get address of variable
mov.type  d, avar+imm;   // get address of variable with offset
mov.u32   d, fname;      // get address of device function
mov.u64   d, fname;      // get address of device function
mov.u32   d, kernel;     // get address of entry function
mov.u64   d, kernel;     // get address of entry function

.type = { .pred,
          .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };
)");

    registerInstructionForms(R"(
mul.mode.type                 d, a, b;
mul{.frnd}{.ftz}{.sat}.ftype  d, a, b;

.mode  = { .hi, .lo, .wide };
.type  = { .u16, .u32, .u64,
           .s16, .s32, .s64 };
.frnd  = { .rn, .rz, .rm, .rp };
.ftype = { .f32, .f64 };
)");

    registerInstructionForms(R"(
mul24.mode.type  d, a, b;

.mode = { .hi, .lo };
.type = { .u32, .s32 };
)");

    // saturation not supported
    registerInstructionForms(R"(
mad24.mode.type  d, a, b, c;

.mode = { .hi, .lo };
.type = { .u32, .s32 };
)");

    registerInstructionForms(R"(
nanosleep.u32 t;
)");

    registerInstructionForms(R"(
or.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
)");

    registerInstructionForms(R"(
xor.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
)");

    registerInstructionForms("ret{.uni};");

    // do not handle condition
    // also do not handle all cmpops or boolops or ftz
    // or floats
    registerInstructionForms(R"(
set.CmpOp.dtype.stype         d, a, b;

.CmpOp  = { eq, ne, lt, le, gt, ge };
.BoolOp = { and, or };
.dtype  = { .u32, .s32 };
.stype  = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64 };
)");
    registerInstructionForms(R"(
selp.type d, a, b, c;

.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };
    )");

    registerInstructionForms(R"(
setp.CmpOp{.ftz}.type         p, a, b;
setp.CmpOp.BoolOp{.ftz}.type  p, a, b, {!}c;
setp.CmpOp{.ftz}.type.BoolOp  p, a, b, {!}c;
setp.type.CmpOp               p, a, b;
setp.type.CmpOp.BoolOp        p, a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.type   = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
                  .f32, .f64 };
)");

    registerInstructionForms(R"(
shl.type d, a, b;

.type = { .b16, .b32, .b64 };
)");

    registerInstructionForms(R"(
shr.type d, a, b;

.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    registerInstructionForms(R"(
st{.weak}{.ss}{.cop}{.level::cache_hint}{.vec}.type   [a], b{, cache-policy};
st{.weak}{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.volatile{.ss}{.vec}.type                           [a], b;
st.relaxed.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.relaxed{.proxykind}.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.release.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.release{.proxykind}.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.mmio.relaxed.sys{.global}.type              [mmio_addr], b;

.proxykind =                { .proxy::proxyA, .proxy::proxyB, .proxy::proxyC,
                              .proxy::tensormap, .proxy::texture, .proxy::surface,
                              .proxy::async };
.ss =                       { .global, .local, .param, .shared{::cta, ::cluster} };
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level::cache_hint =        { .L2::cache_hint };
.cop =                      { .wb, .cg, .cs, .wt };
.sem =                      { .relaxed, .release };
.scope =                    { .cta, .cluster, .gpu, .sys };
.vec =                      { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64,.b1024 };
)");

    registerInstructionForms(R"(
st.async{.sem}{.scope}{.ss}{.completion_mechanism}{.vec}.type [a], b, [mbar];

.ss   =                 { .shared::cluster, global };
.sem =                  { .weak, .release, .relaxed };
.scope =                { .cta, .cluster, .gpu, .sys };
.type =                 { .b32, .b64,
                          .u32, .u64,
                          .s32, .s64,
                          .f32, .f64 };
.vec  =                 { .v2, .v4 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };
)");

    // skipping .sat
    registerInstructionForms(R"(
sub.type       d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
)");

    // Custom instructions

    registerInstructionForms(R"(
ld{.weak}{.ss}{.proxykind}.type   d, [a];
st{.weak}{.ss}{.proxykind}.type   [a], b;

.ss = { .global, .shared{::cta, ::cluster} };
.proxykind = { .proxy::surface, .proxy::texture, .proxy::generic, .proxy::async,
               .proxy::proxyA, .proxy::proxyB, .proxy::proxyC,  };
.type = { .b8, .b16, .b32, .b64,
          .u8, .u16, .u32, .u64,
          .s8, .s16, .s32, .s64,
          .f32, .f64 };
)");

    // fence.proxy forms. The acquire without [addr], size, and every pair other
    // than tensormap::generic, are not PTX: their handlers require
    // --experimental.
    registerInstructionForms(R"(
fence.proxy.to_proxykind::from_proxykind.release.scope;
fence.proxy.to_proxykind::from_proxykind.acquire.scope;
fence.proxy.to_proxykind::from_proxykind.acquire.scope  [addr], size;
fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;
fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;

.scope     = { .cta, .cluster, .gpu, .sys };
.to_proxykind::from_proxykind    = {
             .tensormap{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
             .surface{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
             .generic{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
             .texture{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
             .proxyA{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
             .proxyB{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
             .proxyC{ ::tensormap, ::surface, ::generic,
               ::texture, ::proxyA, ::proxyB, ::proxyC },
};
)");
    // ^ For some reason the parser does not like two clean lists
    // for to_proxykind and from_proxykind. This seems to be the
    // most methodical way to list them without a massive list

    // the ISA has field1,field2, and field3 forms.
    // we merge field1 and field3 forms as they have the same
    // structure. .global_address has its own form so new_addr can be an
    // address.
    registerInstructionForms(R"(
tensormap.replace.tile.field1{.ss}.b1024.type [addr], new_val;
tensormap.replace.tile.field2{.ss}.b1024.type [addr], ord, new_val;
// new_addr is an address only for .global_address.
tensormap.replace.tile.global_address{.ss}.b1024.type [addr], new_addr;

.field1  = { .rank, .elemtype, .interleave_layout,
             .swizzle_mode, .swizzle_atomicity, .fill_mode };
.field2  = { .box_dim, .global_dim, .global_stride, .element_stride  };
.ss      = { .global, .shared::cta };
.type    = { .b32, .b64 };
)");

    registerInstructionForms(R"(
tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.scope.sync.aligned  [dst], [src], size;

.scope                 = { .cta, .cluster, .gpu, .sys };
)");

    registerInstructionForms(R"(
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned N;
    )");

    registerInstructionForms(R"(
assert.CmpOp.type         a, b;

.CmpOp  = { eq, ne, lt, le, gt, ge };
.type   = { .b8, .b16, .b32, .b64,
            .u8, .u16, .u32, .u64,
            .s8, .s16, .s32, .s64,
            .f32, .f64,.b1024, .pred };
)");

    registerInstructionForms(R"(
assume.CmpOp.type         a, b;

.CmpOp  = { eq, ne, lt, le, gt, ge };
.type   = { .b8, .b16, .b32, .b64,
            .u8, .u16, .u32, .u64,
            .s8, .s16, .s32, .s64,
            .f32, .f64,.b1024, .pred };
)");

    registerInstructionForms(R"(
permit.CmpOp.type         a, b;

.CmpOp  = { eq, ne, lt, le, gt, ge };
.type   = { .b8, .b16, .b32, .b64,
            .u8, .u16, .u32, .u64,
            .s8, .s16, .s32, .s64,
            .f32, .f64,.b1024, .pred };
)");
}

void ThreadExecutor::checkExperimentalProxy(const Instruction* i,
                                            const std::string& proxy) {
    bool experimental_proxy = proxy == "surface" || proxy == "texture" ||
                              proxy == "proxyA" || proxy == "proxyB" ||
                              proxy == "proxyC";
    if (experimental_proxy) {
        std::string msg = instrFailMsg(
            i, "the " + proxy + " proxy is experimental",
            "the --experimental flag",
            "flag is not set and the " + proxy + " proxy is used",
            "change your program, or re-run NVLitmus with --experimental");
        ASSERT_MSG(experimental_, msg);
    }
}

void ThreadExecutor::checkExperimentalType(const Instruction* i) {
    auto type = i->modifiers_.find("type");
    if (type != i->modifiers_.end() && type->second == "b1024") {
        std::string msg = instrFailMsg(
            i, i->opcode_ + ".b1024 is experimental",
            "when --experimental is not set, " + i->opcode_ +
                " with a type of at most 64 bits",
            "flag is not set and the type is .b1024",
            "change your program, or re-run NVLitmus with --experimental");
        ASSERT_MSG(experimental_, msg);
    }
}

z3::expr ThreadExecutor::cmpOp(z3::expr a, z3::expr b, std::string cmpop,
                               std::string type, const Instruction* i) {
    bool is_unsigned = typeIsUnsigned(type);
    // lo, ls, hi and hs are lt, le, gt and ge on unsigned values (PTX ISA 9.4,
    // setp).
    for (auto [u, op] : {std::pair{"lo", "lt"}, std::pair{"ls", "le"},
                         std::pair{"hi", "gt"}, std::pair{"hs", "ge"}}) {
        if (cmpop == u) {
            cmpop = op;
            is_unsigned = true;
        }
    }
    // Floats are opaque bit-vectors: comparison is on raw bits, not IEEE.
    // (WARNING dedups identical messages, so this is effectively once per
    // op/type.)
    if (isFloatType(type)) {
        WARNING(BOLD("Problem: ") + (i ? i->opcode_ : std::string("setp")) +
                "." + cmpop + " on floating-point type " + quote(type) +
                " is modeled on raw bits, not IEEE.\n" + BOLD("Expected: ") +
                "an IEEE comparison (NaN- and +-0-aware, true ordering).\n" +
                BOLD("Actual: ") +
                "a bit-vector compare (eq/ne bit-exact; ordering unsigned).\n" +
                BOLD("Fix: ") +
                "treat the result as opaque; memory-ordering is unaffected.");
    }
    if (cmpop == "eq") {
        return a == b;
    } else if (cmpop == "ne") {
        return a != b;
    } else if (cmpop == "lt") {
        if (is_unsigned) {
            return z3::ult(a, b);
        } else {
            return a < b;
        }
    } else if (cmpop == "le") {
        if (is_unsigned) {
            return z3::ule(a, b);
        } else {
            return a <= b;
        }
    } else if (cmpop == "gt") {
        if (is_unsigned) {
            return z3::ugt(a, b);
        } else {
            return a > b;
        }
    } else if (cmpop == "ge") {
        if (is_unsigned) {
            return z3::uge(a, b);
        } else {
            return a >= b;
        }
    } else {
        std::string msg = instrFailMsg(i, "Illegal comparison modifier",
                                       "cmpop to be eq, ne, lt, le, gt, or ge",
                                       "cmpop is " + quote(cmpop),
                                       "Use legal comparison modifier");
        UNREACHABLE(msg);
    }
}

void ThreadExecutor::init() {
    inst_handlers_["add"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        bool sat =
            i->modifiers_.count("sat") && !i->modifiers_.at("sat").empty();
        if (!sat) {
            assign(i, "d", a + b);
        } else {
            // add.sat is only defined for .s32: clamp to [INT_MIN, INT_MAX]
            std::string type = i->modifiers_.at("type");
            if (type != "s32") {
                std::string msg = instrFailMsg(
                    i, "add.sat is only defined for .s32", "add.sat.s32",
                    quote(i->string_),
                    "Use add.sat.s32, or drop .sat for other types");
                UNIMPLEMENTED(msg);
            }
            unsigned bits = typeSizeBits(type);
            // widen so the add can't wrap before clamping
            z3::expr sum = z3::sext(a, bits) + z3::sext(b, bits);
            z3::expr imax = ctx().bv_val((int64_t)INT32_MAX, bits * 2);
            z3::expr imin = ctx().bv_val((int64_t)INT32_MIN, bits * 2);
            z3::expr clamped = z3::ite(z3::sgt(sum, imax), imax,
                                       z3::ite(z3::slt(sum, imin), imin, sum));
            assign(i, "d", clamped.extract(bits - 1, 0));
        }
    };

    inst_handlers_["and"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        if (i->modifiers_.at("type") == "pred") {
            assign(i, "d", a && b);
        } else {
            assign(i, "d", a & b);
        }
    };

    inst_handlers_["min"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned a_bits = typeSizeBits(type);
        bool is_unsigned = typeIsUnsigned(type);
        z3::expr a = operandContents(i, "a", a_bits);
        z3::expr b = operandContents(i, "b", a_bits);
        if (is_unsigned) {
            assign(i, "d", z3::ite(z3::ult(a, b), a, b));
        } else {
            assign(i, "d", z3::ite(z3::slt(a, b), a, b));
        }
    };

    inst_handlers_["max"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned a_bits = typeSizeBits(type);
        bool is_unsigned = typeIsUnsigned(type);
        z3::expr a = operandContents(i, "a", a_bits);
        z3::expr b = operandContents(i, "b", a_bits);
        if (is_unsigned) {
            assign(i, "d", z3::ite(z3::ult(a, b), b, a));
        } else {
            assign(i, "d", z3::ite(z3::slt(a, b), b, a));
        }
    };

    inst_handlers_["abs"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned t_bits = typeSizeBits(type);
        z3::expr a = operandContents(i, "a", t_bits);
        assign(i, "d", z3::ite(z3::slt(a, 0), -a, a));
    };

    // Division by zero is unspecified (PTX ISA 9.4, div and rem).
    inst_handlers_["rem"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned t_bits = typeSizeBits(type);
        z3::expr a = operandContents(i, "a", t_bits);
        z3::expr b = operandContents(i, "b", t_bits);
        assign(i, "d",
               z3::ite(b == 0,
                       ctx().bv_const((inst_name_ + "_rem").c_str(), t_bits),
                       typeIsUnsigned(type) ? z3::urem(a, b) : z3::srem(a, b)));
    };

    inst_handlers_["div"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned t_bits = typeSizeBits(type);
        z3::expr a = operandContents(i, "a", t_bits);
        z3::expr b = operandContents(i, "b", t_bits);
        assign(i, "d",
               z3::ite(b == 0,
                       ctx().bv_const((inst_name_ + "_div").c_str(), t_bits),
                       typeIsUnsigned(type) ? z3::udiv(a, b) : a / b));
    };

    inst_handlers_["neg"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned t_bits = typeSizeBits(type);
        z3::expr a = operandContents(i, "a", t_bits);
        assign(i, "d", -a);
    };

    inst_handlers_["sad"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        unsigned t_bits = typeSizeBits(type);
        bool is_unsigned = typeIsUnsigned(type);
        z3::expr a = operandContents(i, "a", t_bits);
        z3::expr b = operandContents(i, "b", t_bits);
        z3::expr c = operandContents(i, "c", t_bits);
        if (is_unsigned) {
            assign(i, "d", c + (z3::ite(z3::ult(a, b), b - a, a - b)));
        } else {
            assign(i, "d", c + (z3::ite(z3::slt(a, b), b - a, a - b)));
        }
    };

    inst_handlers_["bra"] = [this](const Instruction* i) {
        std::string target = i->operands_.at("tgt").name_;
        bool backward = grid_->backedges_.find({basic_block_name_, target}) !=
                        grid_->backedges_.end();
        if (backward) {
            std::string msg =
                positionInfo(i) + ": Assuming backward branches are not taken";

            static bool warned = false;
            if (!warned) {
                WARNING(msg);
                warned = true;
            }
            program_to_model_->solver_->addFact(!inst_condition_, msg);
        } else {
            if (dump_analysis_) {
                out() << "Branching to " << target << " with condition "
                      << inst_condition_ << "\n";
            }
            auto it = labels_.find(target);
            if (it == labels_.end()) {
                it = labels_.insert({target, inst_condition_}).first;
            } else {
                it->second = (it->second || inst_condition_).simplify();
            }

            current_condition_ =
                (current_condition_ && !inst_condition_).simplify();
            if (dump_analysis_) {
                out() << "Label " << target << " condition is now "
                      << it->second << "\n";
                out() << "Current condition is now " << current_condition_
                      << "\n";
            }
        }
    };

    inst_handlers_["call"] = [this](const Instruction* i) {
        std::string func = i->operands_.at("func").name_;

        auto it = i->operands_.find("param-list");
        if (it == i->operands_.end()) {
            std::string msg =
                instrFailMsg(i, "calls without param-list not supported",
                             "function call with param-list", quote(i->string_),
                             "Use call with a param-list");
            UNIMPLEMENTED(msg);
        }

        std::string arg_list = it->second.name_;
        std::vector<std::string> args;
        unsigned pos = 0;
        while (true) {
            auto n = arg_list.find(',', pos);
            if (n == std::string::npos) {
                args.push_back(arg_list.substr(pos));
                break;
            }
            args.push_back(arg_list.substr(pos, n - pos));
            pos = n + 1;
        }

        /* Interpret the function */
        if (func == "__assertfail" || func == "__assert_fail" ||
            func == "__permit") {
            std::string cuda_code = "call " + func;
            if (!quiet_ && cuda_) {
                cuda_code = trim(getCudaCodeAtLine(i->cuda_line_ - 1));
            }

            /* To interpret the call as an assertion checked by the solver,
             * extract the argument values */
            if (args.size() == 6) {
                Assertion a{positionInfo(i) + " " + quote(cuda_code),
                            current_condition_,
                            /* assertion */ getGlobalValue(args[0], i),
                            /* file */ getGlobalValue(args[1], i),
                            /* line */
                            (unsigned)getParamValue(args[2], i).as_uint64(),
                            /* function */ getGlobalValue(args[3], i),
                            /* charsize */
                            (unsigned)getParamValue(args[4], i).as_uint64(),
                            /* expect_reachable */ func == "__permit"};
                std::string msg = instrFailMsg(
                    i, "Incorrect number of chars", "char size is 1",
                    std::to_string(a.charsize_), "fix charsize");
                ASSERT_MSG(a.charsize_ == 1, msg);
                program_to_model_->assertions_.push_back(a);
            } else if (args.size() == 4) {
                // asserts on local variables - triggered by -G
                Assertion a{positionInfo(i) + " " + quote("call " + cuda_code),
                            current_condition_,
                            /* assertion */ getGlobalValue(args[0], i),
                            /* file */ getGlobalValue(args[1], i),
                            /* line */
                            (unsigned)getParamValue(args[2], i).as_uint64(),
                            /* function */ "(unknown)",
                            /* charsize */ 1,
                            /* expect_reachable */ func == "__permit"};
                program_to_model_->assertions_.push_back(a);
            } else {
                std::string msg = instrFailMsg(
                    i, "Incorrect number of args to func call",
                    "func " + func + " should take 5 arguments",
                    "func takes " + std::to_string(args.size()) + " arguments",
                    "fix number of args");
                ASSERT_MSG(args.size() == 5, msg);
                Assertion a{positionInfo(i) + " " + quote(cuda_code),
                            current_condition_,
                            /* assertion */ getGlobalValue(args[0], i),
                            /* file */ getGlobalValue(args[1], i),
                            /* line */
                            (unsigned)getParamValue(args[2], i).as_uint64(),
                            /* function */ getGlobalValue(args[3], i),
                            /* charsize */ 1,
                            /* expect_reachable */ func == "__permit"};
                program_to_model_->assertions_.push_back(a);
            }
        } else if (func == "__unreachable") {
            solver()->addFact(!current_condition_,
                              positionInfo(i) + ": assumption");
        } else {
            std::string msg = instrFailMsg(
                i, "Arbitrary function calls are not supported",
                "__assertfail, __assert_fail, or __permit functions",
                "function " + quote(func), "Inline your code");
            UNIMPLEMENTED(msg);
        }
    };

    inst_handlers_["cvt"] = [this](const Instruction* i) {
        // .sat clamps: [0.0, 1.0] for a float result, the destination
        // range for an integer one.
        bool sat =
            i->modifiers_.count("sat") && !i->modifiers_.at("sat").empty();

        // A cvt touching a float type converts the value, not the bits.
        std::string dt = i->modifiers_.at("dtype");
        std::string at = i->modifiers_.at("atype");
        if (isFloatType(dt) || isFloatType(at)) {
            unsigned db = typeSizeBits(dt), abits = typeSizeBits(at);
            bool ftz =
                i->modifiers_.count("ftz") && !i->modifiers_.at("ftz").empty();
            std::string irnd = i->modifiers_.count("irnd")
                                   ? i->modifiers_.at("irnd")
                                   : std::string();
            z3::expr av = operandContents(i, "a", abits).simplify();
            uint64_t raw = 0;
            if (av.is_numeral_u64(raw)) {
                double v;
                if (isFloatType(at)) {
                    v = bitsToFpValue(raw, at);
                    if (ftz) {
                        v = flushToZero(v, at);
                    }
                } else if (typeIsUnsigned(at)) {
                    v = (double)raw;
                } else {  // sign-extend the source before converting
                    uint64_t m = (abits >= 64) ? ~0ull : ((1ull << abits) - 1);
                    uint64_t x = raw & m;
                    if (abits < 64 && (x >> (abits - 1)) & 1ull) {
                        x |= ~m;
                    }
                    v = (double)(int64_t)x;
                }
                uint64_t out;
                if (isFloatType(dt)) {
                    if (ftz) {
                        v = flushToZero(v, dt);
                    }
                    if (sat) {
                        v = fpSaturate01(v);
                    }
                    std::string frnd = i->modifiers_.count("frnd")
                                           ? i->modifiers_.at("frnd")
                                           : std::string();
                    out = fpValueToBitsRounded(v, dt, frnd);
                } else {
                    out = saturateToInt(applyIrnd(v, irnd), db,
                                        typeIsUnsigned(dt));
                }
                assign(i, "d", ctx().bv_val(out, db));
            } else {
                WARNING(instrFailMsg(
                    i,
                    "cvt from " + quote(at) + " to " + quote(dt) +
                        " has a non-constant operand",
                    "a value-preserving IEEE conversion",
                    "an unconstrained result",
                    "use a constant operand if the result matters"));
                assign(
                    i, "d",
                    ctx().bv_const((inst_name_ + "_cvt_retval").c_str(), db));
            }
            return;
        }

        unsigned d_bits = typeSizeBits(dt);
        unsigned a_bits = typeSizeBits(at);
        z3::expr a = operandContents(i, "a", a_bits);
        z3::expr d(ctx());
        if (sat) {
            // Widen by a bit so the bounds cannot overflow; a widened
            // unsigned source stays non-negative, so compare signed.
            unsigned w = std::max(a_bits, d_bits) + 1;
            z3::expr av = typeIsUnsigned(at) ? z3::zext(a, w - a_bits)
                                             : z3::sext(a, w - a_bits);
            // 1ull << 64 and 1ll << 63 are undefined, so spell the 64-bit
            // limits out.  The unsigned bound does not fit in an int64_t, so
            // build it unsigned and let z3 zero-extend.
            z3::expr hi(ctx()), lo(ctx());
            if (typeIsUnsigned(dt)) {
                uint64_t hi_u = d_bits >= 64 ? ~0ull : ((1ull << d_bits) - 1);
                uint64_t lo_u = 0;
                lo = ctx().bv_val(lo_u, w);
                hi = ctx().bv_val(hi_u, w);
            } else {
                int64_t hi_s =
                    d_bits >= 64 ? INT64_MAX : ((1ll << (d_bits - 1)) - 1);
                int64_t lo_s =
                    d_bits >= 64 ? INT64_MIN : -(1ll << (d_bits - 1));
                hi = ctx().bv_val(hi_s, w);
                lo = ctx().bv_val(lo_s, w);
            }
            av = z3::ite(z3::sgt(av, hi), hi, z3::ite(z3::slt(av, lo), lo, av));
            d = av.extract(d_bits - 1, 0);
        } else if (d_bits > a_bits) {
            if (typeIsUnsigned(at)) {
                d = z3::zext(a, d_bits - a_bits);
            } else {
                d = z3::sext(a, d_bits - a_bits);
            }
        } else if (d_bits == a_bits) {
            d = a;
        } else {
            d = a.extract(d_bits - 1, 0);
        }
        assign(i, "d", d);
    };

    inst_handlers_["ex2"] = [this](const Instruction* i) {
        bool ftz =
            i->modifiers_.count("ftz") && !i->modifiers_.at("ftz").empty();
        z3::expr a = operandContents(i, "a", 32).simplify();
        uint64_t raw = 0;
        if (!a.is_numeral_u64(raw)) {
            WARNING(instrFailMsg(i, "ex2.approx.f32 has a non-constant operand",
                                 "a bounded-error exponential",
                                 "an unconstrained result",
                                 "use a constant operand if the result "
                                 "matters"));
            assign(i, "d",
                   ctx().bv_const((inst_name_ + "_r_retval").c_str(), 32));
            return;
        }
        double v = bitsToFpValue(raw, "f32");
        if (ftz) {
            v = flushToZero(v, "f32");
        }
        // .approx is bounded-error in hardware; this is exact.
        double r = fpTranscendental("ex2", v);
        if (ftz) {
            r = flushToZero(r, "f32");
        }
        assign(i, "d", ctx().bv_val(fpValueToBits(r, "f32"), 32));
    };

    inst_handlers_["lg2"] = [this](const Instruction* i) {
        bool ftz =
            i->modifiers_.count("ftz") && !i->modifiers_.at("ftz").empty();
        z3::expr a = operandContents(i, "a", 32).simplify();
        uint64_t raw = 0;
        if (!a.is_numeral_u64(raw)) {
            WARNING(instrFailMsg(i, "lg2.approx.f32 has a non-constant operand",
                                 "a bounded-error logarithm",
                                 "an unconstrained result",
                                 "use a constant operand if the result "
                                 "matters"));
            assign(i, "d",
                   ctx().bv_const((inst_name_ + "_r_retval").c_str(), 32));
            return;
        }
        double v = bitsToFpValue(raw, "f32");
        if (ftz) {
            v = flushToZero(v, "f32");
        }
        // .approx is bounded-error in hardware; this is exact.
        double r = fpTranscendental("lg2", v);
        if (ftz) {
            r = flushToZero(r, "f32");
        }
        assign(i, "d", ctx().bv_val(fpValueToBits(r, "f32"), 32));
    };

    inst_handlers_["cvta.space.type  p, a"] = [this](const Instruction* i) {
        std::string space = i->modifiers_.at("space");
        if (space != "global" && space != "shared" && space != "shared::cta" &&
            space != "shared::cluster") {
            UNIMPLEMENTED(instrFailMsg(
                i, "cvta with the ." + space + " state space is not modelled",
                "the .global, .shared, .shared::cta or .shared::cluster state "
                "space",
                "the ." + space + " state space",
                "Use cvta with a .global or .shared address"));
        }
        const std::string& type = i->modifiers_.at("type");
        if (type != "u64") {
            UNIMPLEMENTED(instrFailMsg(i, "cvta." + type + " is not modelled",
                                       ".u64", "." + type, "Use .u64"));
        }
        unsigned from_bits = spaceAddressSizeBits("generic");

        z3::expr a(ctx());
        auto it = i->operands_.find("a");
        // The source is an address in .space, so a narrower operand (e.g. a
        // .shared symbol under cvta.global) is a state-space mismatch.
        if (it == i->operands_.end()) {
            a = operandContents(i, "var", from_bits, false, true);
        } else {
            a = operandContents(i, "a", from_bits, false, true);
        }

        assign(i, "p", program_to_model_->amap_->toGeneric(space, a));
    };

    inst_handlers_["cvta.to.space.type  p, generic_addr"] =
        [this](const Instruction* i) {
            std::string space = i->modifiers_.at("space");
            if (space != "global" && space != "shared" &&
                space != "shared::cta" && space != "shared::cluster") {
                UNIMPLEMENTED(instrFailMsg(
                    i,
                    "cvta with the ." + space + " state space is not modelled",
                    "the .global, .shared, .shared::cta or .shared::cluster "
                    "state space",
                    "the ." + space + " state space",
                    "Use cvta with a .global or .shared address"));
            }
            const std::string& type = i->modifiers_.at("type");
            if (type != "u64") {
                UNIMPLEMENTED(instrFailMsg(i,
                                           "cvta." + type + " is not modelled",
                                           ".u64", "." + type, "Use .u64"));
            }
            unsigned from_bits = spaceAddressSizeBits("generic");
            z3::expr a = operandContents(i, "generic_addr", from_bits);
            z3::expr p = program_to_model_->amap_->fromGeneric(space, a,
                                                               positionInfo(i));
            auto to_bits = p.get_sort().bv_size();
            if (from_bits != to_bits) {
                p = z3::zext(p, from_bits - to_bits);
            }
            assign(i, "p", p);
        };

    inst_handlers_["mad"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");

        if (typeIsUnsigned(i->modifiers_.at("type"))) {
            a = z3::zext(a, a.get_sort().bv_size());
            b = z3::zext(b, b.get_sort().bv_size());
        } else {
            a = z3::sext(a, a.get_sort().bv_size());
            b = z3::sext(b, b.get_sort().bv_size());
        }
        z3::expr d = a * b;

        std::string mode = i->modifiers_.at("mode");
        if (mode == "hi") {
            d = d.extract(d.get_sort().bv_size() - 1,
                          d.get_sort().bv_size() / 2);
        } else if (mode == "lo") {
            d = d.extract(d.get_sort().bv_size() / 2 - 1, 0);
        } else {
            // Parser ensures it is always hi, lo, or wide
            std::string msg =
                instrFailMsg(i, "Incorrect mode modifier", "hi, lo, or wide",
                             mode, "Use hi, lo, or wide");
            ASSERT_MSG(mode == "wide", msg);
        }

        z3::expr c = operandContents(i, "c", d.get_sort().bv_size());
        d = d + c;

        assign(i, "d", d);
    };

    inst_handlers_["mov"] = [this](const Instruction* i) {
        assign(i, "d", operandContents(i, "a"));
    };

    inst_handlers_["mul"] = [this](const Instruction* i) {
        // Float mul carries .ftype and no .mode.
        if (i->modifiers_.count("ftype")) {
            std::string ftype = i->modifiers_.at("ftype");
            unsigned bits = typeSizeBits(ftype);
            bool ftz =
                i->modifiers_.count("ftz") && !i->modifiers_.at("ftz").empty();
            bool sat =
                i->modifiers_.count("sat") && !i->modifiers_.at("sat").empty();
            z3::expr fa = operandContents(i, "a", bits).simplify();
            z3::expr fb = operandContents(i, "b", bits).simplify();
            uint64_t ab = 0, bb = 0;
            if (fa.is_numeral_u64(ab) && fb.is_numeral_u64(bb)) {
                double va = bitsToFpValue(ab, ftype);
                double vb = bitsToFpValue(bb, ftype);
                if (ftz) {
                    va = flushToZero(va, ftype);
                    vb = flushToZero(vb, ftype);
                }
                std::string frnd = i->modifiers_.count("frnd")
                                       ? i->modifiers_.at("frnd")
                                       : std::string();
                uint64_t rb;
                if (ftype == "f32") {
                    rb = fpMulBits(va, vb, ftype, frnd);
                } else {
                    rb = fpMulBits(va, vb, ftype, frnd);
                }
                double r = bitsToFpValue(rb, ftype);
                if (ftz) {
                    r = flushToZero(r, ftype);
                    rb = fpValueToBits(r, ftype);
                }
                if (sat) {
                    r = fpSaturate01(r);
                    rb = fpValueToBits(r, ftype);
                }
                assign(i, "d", ctx().bv_val(rb, bits));
            } else {
                WARNING(instrFailMsg(
                    i,
                    i->opcode_ + " on " + quote(ftype) +
                        " has a non-constant operand",
                    "an IEEE multiply", "an unconstrained result",
                    "use constant operands if the result matters"));
                assign(
                    i, "d",
                    ctx().bv_const((inst_name_ + "_mul_retval").c_str(), bits));
            }
            return;
        }
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");

        if (typeIsUnsigned(i->modifiers_.at("type"))) {
            a = z3::zext(a, a.get_sort().bv_size());
            b = z3::zext(b, b.get_sort().bv_size());
        } else {
            a = z3::sext(a, a.get_sort().bv_size());
            b = z3::sext(b, b.get_sort().bv_size());
        }
        z3::expr d = a * b;

        std::string mode = i->modifiers_.at("mode");
        if (mode == "hi") {
            d = d.extract(d.get_sort().bv_size() - 1,
                          d.get_sort().bv_size() / 2);
        } else if (mode == "lo") {
            d = d.extract(d.get_sort().bv_size() / 2 - 1, 0);
        } else {
            std::string msg =
                instrFailMsg(i, "Incorrect mode modifier", "hi, lo, or wide",
                             mode, "Use hi, lo, or wide");
            ASSERT_MSG(mode == "wide", msg);
        }

        assign(i, "d", d);
    };

    inst_handlers_["mul24"] = [this](const Instruction* i) {
        // the same as mul but on 24-bits
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");

        // the low 24 bits, extended to 48 (PTX ISA 9.4, mul24)
        if (typeIsUnsigned(i->modifiers_.at("type"))) {
            a = z3::zext(a.extract(23, 0), 24);
            b = z3::zext(b.extract(23, 0), 24);
        } else {
            a = z3::sext(a.extract(23, 0), 24);
            b = z3::sext(b.extract(23, 0), 24);
        }
        z3::expr d = a * b;

        std::string mode = i->modifiers_.at("mode");
        if (mode == "hi") {
            d = d.extract(47, 16);
        } else if (mode == "lo") {
            d = d.extract(31, 0);
        }

        assign(i, "d", d);
    };

    inst_handlers_["mad24"] = [this](const Instruction* i) {
        // same as mul24, but we add c afterwards
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        z3::expr c = operandContents(i, "c");

        // the low 24 bits, extended to 48 (PTX ISA 9.4, mad24)
        if (typeIsUnsigned(i->modifiers_.at("type"))) {
            a = z3::zext(a.extract(23, 0), 24);
            b = z3::zext(b.extract(23, 0), 24);
        } else {
            a = z3::sext(a.extract(23, 0), 24);
            b = z3::sext(b.extract(23, 0), 24);
        }
        z3::expr d = a * b;

        std::string mode = i->modifiers_.at("mode");
        if (mode == "hi") {
            d = c + d.extract(47, 16);
        } else if (mode == "lo") {
            d = c + d.extract(31, 0);
        }

        assign(i, "d", d);
    };

    inst_handlers_["nanosleep"] = [](const Instruction* i) {};

    inst_handlers_["or"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        assign(i, "d", a | b);
    };

    inst_handlers_["xor"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        if (i->modifiers_.at("type") == "pred") {
            assign(i, "d", a != b);
        } else {
            assign(i, "d", a ^ b);
        }
    };

    inst_handlers_["not"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        z3::expr a = operandContents(i, "a", typeSizeBits(type));
        if (type == "pred") {
            assign(i, "d", !a);
        } else {
            assign(i, "d", ~a);
        }
    };

    inst_handlers_["ret"] = [this](const Instruction* i) {
        exit_condition_ = (exit_condition_ || current_condition_).simplify();
        current_condition_ =
            (current_condition_ && !inst_condition_).simplify();
        if (dump_analysis_) {
            out() << "Thread exit condition is now "
                  << toOneLineString(exit_condition_) << "\n";
        }
    };

    inst_handlers_["set"] = [this](const Instruction* i) {
        std::string stype = i->modifiers_.at("stype");
        unsigned s_bits = typeSizeBits(stype);
        std::string dtype = i->modifiers_.at("dtype");
        unsigned d_bits = typeSizeBits(dtype);
        z3::expr a = operandContents(i, "a", s_bits);
        z3::expr b = operandContents(i, "b", s_bits);
        // Compared in the source type (PTX ISA 9.4, set)
        assign(i, "d",
               z3::ite(cmpOp(a, b, i->modifiers_.at("CmpOp"), stype, i),
                       ctx().bv_val(0xffffffff, d_bits),
                       ctx().bv_val(0x00000000, d_bits)));
    };

    inst_handlers_["selp"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        z3::expr c = operandContents(i, "c", 1);
        if (i->operands_.at("c").negated_) {
            c = !c;
        }
        assign(i, "d", z3::ite(c, a, b));
    };

    inst_handlers_["shl"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = shiftAmount(a, operandContents(i, "b", 32));
        assign(i, "d", z3::shl(a, b));
    };

    inst_handlers_["shr"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = shiftAmount(a, operandContents(i, "b", 32));
        if (typeIsUnsigned(i->modifiers_.at("type"))) {
            assign(i, "d", z3::lshr(a, b));
        } else {
            assign(i, "d", z3::ashr(a, b));
        }
    };

    inst_handlers_["sub"] = [this](const Instruction* i) {
        z3::expr a = operandContents(i, "a");
        z3::expr b = operandContents(i, "b");
        assign(i, "d", a - b);
    };
}

namespace {
// For each mbarrier `op` that atom() accepts, the TransactionBarrier method
// that computes the barrier's new value from the value read.
using MbarrierUpdate = void (TransactionBarrier::*)(z3::expr);
const std::map<std::string, MbarrierUpdate> MBARRIER_UPDATES = {
    {"mbarrier_arrive", &TransactionBarrier::arrive},
    {"mbarrier_arrive_expect_tx", &TransactionBarrier::arrive_expect_tx},
    {"mbarrier_expect_tx", &TransactionBarrier::expect_tx},
    {"mbarrier_complete_tx", &TransactionBarrier::complete_tx},
};
}  // namespace

std::vector<std::string> ThreadToAxiomaticModel::atom(
    const Instruction* i, std::string name, std::string parent,
    MemoryModelModifiers m, z3::expr va, std::string op, z3::expr b,
    std::string result, bool implicit_mbarrier) {
    std::string msg = instrFailMsg(
        i, "Virtual Address is not 64 bits wide", "va is 64 bits",
        "va is " + std::to_string(va.get_sort().bv_size()) + " bits",
        "Ensure the input address to " + op + " is the right size");
    ASSERT_MSG(va.get_sort().bv_size() == 64, msg);

    if (parent.empty()) {
        parent = name + "_r";
    }

    std::vector<std::string> ops;

    MemoryModelModifiers m_rw(m);
    m_rw.sem_ = "relaxed";
    // Externalised fences: atom.acq_rel = fence.rel; atom.rlx; fence.acq.
    if (m.sem_ == "release" || m.sem_ == "acq_rel") {
        MemoryModelModifiers m_rel(m);
        m_rel.sem_ = "release";
        auto f_ops = fence(i, name + "_rel", m_rel, parent, "", va);
        ops.insert(ops.end(), f_ops.begin(), f_ops.end());
    }
    addNode(i, name + "_r", "Read", m_rw, parent, i->string_);
    if (i->opcode_ == "red") {
        addToExisting("RedRead", name + "_r", inst_condition_);
    }
    addNode(i, name + "_w", "Write", m_rw, parent);
    addGenericAddress(name + "_r", va);
    addGenericAddress(name + "_w", va);
    ops.push_back(name + "_r");
    ops.push_back(name + "_w");
    if (m.sem_ == "acquire" || m.sem_ == "acq_rel") {
        MemoryModelModifiers m_acq(m);
        m_acq.sem_ = "acquire";
        auto f_ops = fence(i, name + "_acq", m_acq, parent, "", va);
        ops.insert(ops.end(), f_ops.begin(), f_ops.end());
    }

    unsigned bits = 0;
    if (implicit_mbarrier) {
        bits = 64;  // the return value of the implicit read within the mbarrier
                    // update, regardless of whether it's returned all the way
                    // to the programmer
    }
    z3::expr d = returnValue(i, name + "_r", bits);
    addAttr("data", name + "_r", d);
    auto mbar_update = MBARRIER_UPDATES.find(op);
    const bool is_mbarrier_op = mbar_update != MBARRIER_UPDATES.end();
    if (!result.empty()) {
        // An mbarrier update returns its opaque `state`, not the contents.
        assign(i, result,
               is_mbarrier_op ? TransactionBarrier(d).arrive_state() : d);
    }

    z3::expr write_data(ctx());
    if (op == "add") {
        if (i->modifiers_.count("type") &&
            isFloatType(i->modifiers_.at("type"))) {
            WARNING(
                BOLD("Problem: ") + i->opcode_ +
                ".add on floating-point type " +
                quote(i->modifiers_.at("type")) +
                " is modeled on raw bits, not IEEE.\n" + BOLD("Expected: ") +
                "an IEEE add (rounding and subnormals).\n" + BOLD("Actual: ") +
                "a two's-complement bit-vector add.\n" + BOLD("Fix: ") +
                "treat the result as opaque; memory-ordering is "
                "unaffected.");
        }
        write_data = d + b;
    } else if (op == "exch") {
        // Stores the operand and returns the old value, so the value written
        // does not depend on the value read.
        write_data = b;
    } else if (op == "or") {
        write_data = d | b;
    } else if (op == "xor") {
        write_data = d ^ b;
    } else if (is_mbarrier_op) {
        TransactionBarrier bar(d);
        (bar.*mbar_update->second)(b);
        write_data = bar.contents_;
        addToExisting("MBarrierUndefined", name + "_w",
                      inst_condition_ && bar.undefined_);
    } else {
        std::string msg = instrFailMsg(
            i, "Atom operand " + quote(op) + " is not supported",
            "A handler for " + quote(op), "Operand" + quote(op) + "not handled",
            "Use atom.add, atom.exch, atom.or or atom.xor");
        UNIMPLEMENTED(msg);
    }

    addAttr("data", name + "_w", write_data);

    addEdge("rmw", name + "_r", name + "_w");

    return ops;
}

std::vector<std::string> ThreadToAxiomaticModel::fence(
    const Instruction* i, std::string name, MemoryModelModifiers m,
    std::string parent, std::string label, std::optional<z3::expr> sync_vaddr) {
    std::vector<std::string> ops;

    m.proxy_ = "generic";
    if (sync_vaddr.has_value()) {
        addNode(i, name, "FlagSyncRestrictFence", m, parent, label, false);
    } else {
        addNode(i, name, "PlainFence", m, parent, label, false);
    }
    addEdge("from_proxy", name, "GenericProxy");
    addEdge("to_proxy", name, "GenericProxy");
    if (sync_vaddr.has_value()) {
        addGenericAddress(name, *sync_vaddr);
    }
    ops.push_back(name);

    m.scope_ = "cta";
    if (m.sem_ == "sc") {
        m.sem_ = "acq_rel";
    }
    for (auto& p : ptam_->non_generic_proxies_) {
        std::string name_p = name + "_" + p;
        m.proxy_ = p;
        std::string proxy_name = proxyName(p);
        if (sync_vaddr.has_value()) {
            addNode(i, name_p, "FlagSyncRestrictFence", m, parent, "", false);
            addGenericAddress(name_p, *sync_vaddr);
        } else {
            addNode(i, name_p, "PlainFence", m, parent, "", false);
        }
        addEdge("from_proxy", name_p, proxy_name);
        addEdge("to_proxy", name_p, proxy_name);
        ops.push_back(name_p);
    }

    updateProgramOrder(ops);

    return ops;
}

std::vector<std::string> ThreadToAxiomaticModel::proxyFence(
    std::string name, std::string proxykind, std::string scope,
    std::string direction, std::string parent, std::string label,
    const Instruction* i) {
    bool to = true;
    bool from = true;
    if (direction == "to") {
        from = false;
    } else if (direction == "from") {
        to = false;
    } else if (direction == "both") {
    } else {
        std::string msg = instrFailMsg(i, "Incorrect proxy fence direction",
                                       "to, from, or both", direction,
                                       "Use to, from, or both");
        ASSERT_MSG(false, msg);
    }
    std::vector<std::string> ops;

    if (parent.empty()) {
        if (from) {
            parent = name + "_rpg";
        } else {
            parent = name + "_rgp";
        }
    }

    // Model the proxy fence as a release/acquire fence pair per direction:
    // release and then acquire generic<-Proxy at the given scope
    // release and then acquire Proxy<-generic at the given scope

    std::string generic = ptam_->proxy_names_.at("generic");
    std::string proxy_name = proxyName(proxykind);

    if (from) {
        std::string name_r = name + "_rpg";
        addNode(i, name_r, "PlainFence", {"release", scope, proxykind}, parent,
                label, false);
        addEdge("from_proxy", name_r, proxy_name);
        addEdge("to_proxy", name_r, generic);
        ops.push_back(name_r);

        std::string name_a = name + "_apg";
        addNode(i, name_a, "PlainFence", {"acquire", scope, "generic"}, parent,
                "", false);
        addEdge("from_proxy", name_a, proxy_name);
        addEdge("to_proxy", name_a, generic);
        ops.push_back(name_a);

        addEdge("po", name_r, name_a);
    }

    if (to) {
        std::string name_r = name + "_rgp";
        addNode(i, name_r, "PlainFence", {"release", scope, "generic"}, parent,
                label, false);
        addEdge("from_proxy", name_r, generic);
        addEdge("to_proxy", name_r, proxy_name);
        ops.push_back(name_r);

        std::string name_a = name + "_agp";
        addNode(i, name_a, "PlainFence", {"acquire", scope, proxykind}, parent,
                "", false);
        addEdge("from_proxy", name_a, generic);
        addEdge("to_proxy", name_a, proxy_name);
        ops.push_back(name_a);

        addEdge("po", name_r, name_a);
    }

    updateProgramOrder(ops);

    return ops;
}

void ThreadToAxiomaticModel::forkAsyncThreadInCTA(
    const Instruction* i, std::vector<std::string> proxies) {
    addNode(i, inst_name_, "ImplicitFlagSyncRestrictFence",
            {"release", "cta", "generic"}, inst_name_, i->string_);
    addEdge("from_proxy", inst_name_, "GenericProxy");
    addEdge("to_proxy", inst_name_, "GenericProxy");

    for (auto& proxy : proxies) {
        std::string proxy_name = proxyName(proxy, i);
        addNode(i, inst_name_ + "_" + proxy, "ImplicitFlagSyncRestrictFence",
                {"release", "cta", proxy}, inst_name_, i->string_);
        addEdge("from_proxy", inst_name_ + "_" + proxy, proxy_name);
        addEdge("to_proxy", inst_name_ + "_" + proxy, proxy_name);
    }

    ASSERT(async_thread_.empty());
    async_thread_ = thread_id_.blockName() + "_" + inst_name_;
    axiomaticModel()->r("Scope").add(async_thread_, inst_condition_);
    addEdge("subscope", thread_id_.blockName(), async_thread_);

    addNode(i, inst_name_ + "_l", "ImplicitFlagSyncRestrictFence",
            {"acquire", "cta", "generic"}, inst_name_ + "_l", i->string_);
    addEdge("from_proxy", inst_name_ + "_l", "GenericProxy");
    addEdge("to_proxy", inst_name_ + "_l", "GenericProxy");
    addEdge("constructed_sync", inst_name_, inst_name_ + "_l");
    addEdge("async_fork", inst_name_, inst_name_ + "_l");

    for (auto& proxy : proxies) {
        std::string proxy_name = proxyName(proxy, i);
        addNode(i, inst_name_ + "_l" + proxy, "ImplicitFlagSyncRestrictFence",
                {"acquire", "cta", proxy}, inst_name_ + "_l", i->string_);
        addEdge("from_proxy", inst_name_ + "_l" + proxy, proxy_name);
        addEdge("to_proxy", inst_name_ + "_l" + proxy, proxy_name);
        addEdge("constructed_sync", inst_name_ + "_" + proxy,
                inst_name_ + "_l" + proxy);
        addEdge("async_fork", inst_name_ + "_" + proxy,
                inst_name_ + "_l" + proxy);
    }
}

void ThreadToAxiomaticModel::finishAsyncThread(
    const Instruction* i, std::string category, bool fence,
    std::vector<std::string> proxies,
    std::optional<TrackedAsyncOp::RegisterWrite> w) {
    if (fence) {
        asyncOpFence(i, inst_name_ + "_f", "cta", "generic", inst_name_ + "_l");
        for (auto& proxy : proxies) {
            asyncOpFence(i, inst_name_ + "_f" + proxy, "cta", proxy,
                         inst_name_ + "_l");
        }
    }

    if (!category.empty()) {
        asyncOps(category).all_ops_.push_back(
            {inst_name_ + "_f", inst_condition_, ctx().bool_val(false), w,
             async_thread_});
    }

    ASSERT(!async_thread_.empty());
    async_thread_.clear();
}

void ThreadToAxiomaticModel::asyncOpFence(const Instruction* i,
                                          const std::string& name,
                                          const std::string& scope,
                                          const std::string& proxy,
                                          const std::string& parent) {
    std::string proxy_name = proxyName(proxy, i);
    addNode(i, name, "ImplicitFlagSyncRestrictFence", {"release", scope, proxy},
            parent);
    addEdge("from_proxy", name, proxy_name);
    addEdge("to_proxy", name, proxy_name);
    axiomaticModel()->r("AsyncOpRestrict").add(name, inst_condition_);
}

z3::expr ThreadToAxiomaticModel::sizeOperand(const Instruction* i,
                                             const std::string& operand) {
    z3::expr size = operandContents(i, operand, 32, true).simplify();
    const std::string& name = i->operands_.at(operand).name_;
    std::string msg = instrFailMsg(
        i, operand + " is the address of " + quote(name),
        operand + " is a constant or a register",
        operand + " is " + quote(name), "Use a constant or a register");
    ASSERT_MSG(!program_to_model_->program_->objects_.count(name), msg);
    if (size.is_numeral()) {
        int64_t value = static_cast<int32_t>(size.get_numeral_uint64());
        std::string actual = operand + " is " + quote(name);
        if (name != std::to_string(value)) {
            actual += " (" + std::to_string(value) + ")";
        }
        msg =
            instrFailMsg(i, operand + " is negative", operand + " is 0 or more",
                         actual, "Use a " + operand + " of 0 or more");
        ASSERT_MSG(value >= 0, msg);
    }
    return size;
}

void ThreadToAxiomaticModel::checkBulkCopySize(const Instruction* i,
                                               const z3::expr& size_e) {
    // PTX ISA 9.4, cp.async.bulk: a size that is not a multiple of 16 is
    // undefined. Smaller copies are still modelled, behind --experimental.
    if (!size_e.is_numeral()) {
        return;
    }
    uint64_t size = size_e.get_numeral_uint64();
    const std::string& name = i->operands_.at("size").name_;
    std::string actual = "size is " + quote(name);
    if (name != std::to_string(size)) {
        actual += " (" + std::to_string(size) + " bytes)";
    }
    std::string msg = instrFailMsg(
        i, "cp.async.bulk size must be a multiple of 16",
        "size is a multiple of 16", actual,
        "Use a multiple of 16, or re-run nvlitmus with --experimental");
    ASSERT_MSG(size % 16 == 0 || experimental_, msg);
    if (size > 128) {
        msg = instrFailMsg(
            i, "cp.async.bulk of more than 128 bytes not supported",
            "size is at most 128", actual, "Use at most 128 bytes");
        UNIMPLEMENTED(msg);
    }
}

void ThreadToAxiomaticModel::checkCopyBounds(const Instruction* i,
                                             const std::string& operand,
                                             uint64_t bytes) {
    const Operand& op = i->operands_.at(operand);
    const auto& objects = program_to_model_->program_->objects_;
    auto object = objects.find(op.name_);
    // The address names no variable (e.g. a register), so nothing to check.
    if (object == objects.end()) {
        return;
    }
    int64_t var_bytes = object->second.sizeBytes();
    std::string msg = instrFailMsg(
        i, "copy runs past the end of " + quote(op.name_),
        std::to_string(bytes) + " bytes from offset " +
            std::to_string(op.offset_) + " fit in " + quote(op.name_),
        quote(op.name_) + " is " + std::to_string(var_bytes) + " bytes",
        "Copy fewer bytes, or declare " + quote(op.name_) + " to be larger");
    ASSERT_MSG(op.offset_ >= 0 &&
                   op.offset_ + static_cast<int64_t>(bytes) <= var_bytes,
               msg);
}

std::optional<uint64_t> ThreadToAxiomaticModel::bytesLeftInVariable(
    const Instruction* i, const std::string& operand) {
    const Operand& op = i->operands_.at(operand);
    const auto& objects = program_to_model_->program_->objects_;
    auto object = objects.find(op.name_);
    if (object == objects.end()) {
        return std::nullopt;
    }
    int64_t var_bytes = object->second.sizeBytes();
    return op.offset_ < 0 ? 0 : std::max<int64_t>(var_bytes - op.offset_, 0);
}

namespace {
// The destination fields of a vector access: an explicit brace tuple names
// them, otherwise they are the .x/.y/.z/.w fields of the named register.
std::vector<std::string> vectorDestFields(const std::string& dst_name,
                                          unsigned vec_n) {
    std::vector<std::string> parts;
    if (dst_name.find(',') != std::string::npos) {
        std::string tok;
        auto flush = [&]() {
            auto b = tok.find_first_not_of(" \t");
            auto e = tok.find_last_not_of(" \t");
            if (b != std::string::npos) {
                parts.push_back(tok.substr(b, e - b + 1));
            }
            tok.clear();
        };
        for (char c : dst_name) {
            if (c == ',') {
                flush();
            } else {
                tok += c;
            }
        }
        flush();
    } else {
        static const char* kFields[] = {".x", ".y", ".z", ".w"};
        for (unsigned k = 0; k < vec_n; ++k) {
            parts.push_back(dst_name + kFields[k]);
        }
    }
    return parts;
}

unsigned vectorWidth(const Instruction* i) {
    auto it = i->modifiers_.find("vec");
    if (it == i->modifiers_.end()) return 0;
    if (it->second == "v2") return 2;
    if (it->second == "v4") return 4;
    return 0;
}
}  // namespace

unsigned ThreadToAxiomaticModel::pendingGroupCount(const Instruction* i) {
    const auto& operand = i->operands_.at("N").name_;
    size_t pos = 0;
    errno = 0;
    const auto n = stollOrUnsigned(operand, &pos, intLiteralBase(operand));
    ASSERT_MSG(
        !operand.empty() && pos == operand.size(),
        instrFailMsg(i, "Pending-group count is not an integer literal",
                     "an integer literal pending-group count", operand,
                     "Use an integer literal as the pending-group count"));
    const bool negative = operand.front() == '-';
    ASSERT_MSG(!(negative && n < 0),
               instrFailMsg(i, "Negative pending-group count",
                            "a nonnegative pending-group count", operand,
                            "Use a pending-group count of zero or greater"));
    ASSERT_MSG(
        errno != ERANGE && n >= 0 && n <= std::numeric_limits<unsigned>::max(),
        instrFailMsg(i, "Pending-group count exceeds unsigned range",
                     "a pending-group count no greater than " +
                         std::to_string(std::numeric_limits<unsigned>::max()),
                     operand, "Use a count within the unsigned range"));
    return static_cast<unsigned>(n);
}

void ThreadToAxiomaticModel::init() {
    ThreadExecutor::init();

    thread_handler_ = [this](Grid* grid, ThreadID& tid) {
        std::string system = "System";
        axiomaticModel()->r("System").add(system);
        axiomaticModel()->r("Scope").add(system);

        std::string current_device = tid.deviceName();
        axiomaticModel()->r("Scope").add(current_device);
        std::string current_cluster = tid.clusterName();
        axiomaticModel()->r("Scope").add(current_cluster);
        std::string current_block = tid.blockName();
        axiomaticModel()->r("Scope").add(current_block);
        std::string current_thread = tid.threadName();
        axiomaticModel()->r("Scope").add(current_thread);

        axiomaticModel()->r("subscope").add({system, current_device});
        axiomaticModel()->r("subscope").add({current_device, current_cluster});
        axiomaticModel()->r("subscope").add({current_cluster, current_block});
        axiomaticModel()->r("subscope").add({current_block, current_thread});

        if (dump_analysis_) {
            out() << "Analysing thread " << quote(tid.threadName()) << "\n";
        }

        /* Pre-assign the special registers */
        assign("%tid.x", ctx().bv_val(tid.threadIdx_x_, 32));
        assign("%tid.y", ctx().bv_val(0, 32));
        assign("%tid.z", ctx().bv_val(0, 32));
        assign("%ctaid.x", ctx().bv_val(tid.blockIdx_x_, 32));

        // TODO: ID within a grid

        assign("%ntid.x", ctx().bv_val(tid.blockDim_x_, 32));
        assign("%ntid.y", ctx().bv_val(1, 32));
        assign("%ntid.z", ctx().bv_val(1, 32));

        assign("%clusterid.x", ctx().bv_val(tid.clusterIdx_x_, 32));
        assign("%cluster_ctaid.x", ctx().bv_val(tid.blockIdx_x_, 32));
        assign("%cluster_ctarank", ctx().bv_val(tid.blockIdx_x_, 32));

        /* Apply top-level register initial values for this thread */
        for (auto& reg : grid->regs_) {
            if (reg.initial_value_) {
                int base = intLiteralBase(*reg.initial_value_);
                int64_t val = 0;
                std::string decl = ".reg ." + reg.type_ + " " + grid->name_ +
                                   ":" + reg.name_ + " = " +
                                   *reg.initial_value_ + ";";
                // errno-based: catch (const T&) is unreliable under -fno-rtti
                // on Homebrew clang + macOS libc++. stollOrUnsigned never
                // throws; classify failure via pos/errno.
                size_t pos = 0;
                errno = 0;
                val = stollOrUnsigned(*reg.initial_value_, &pos, base);
                if (pos == 0 || pos != reg.initial_value_->size()) {
                    std::string msg =
                        BOLD("Declaration: ") + quote(decl) + ".\n" +
                        instrFailMsg(std::nullopt,
                                     "Invalid initial value for register " +
                                         quote(reg.name_) + " in thread " +
                                         quote(grid->name_),
                                     "A valid integer literal (base " +
                                         std::to_string(base) + ")",
                                     quote(*reg.initial_value_),
                                     "Use a valid integer literal");
                    ASSERT_MSG(false, msg);
                } else if (errno == ERANGE) {
                    std::string msg =
                        BOLD("Declaration: ") + quote(decl) + ".\n" +
                        instrFailMsg(
                            std::nullopt,
                            "Initial value for register " + quote(reg.name_) +
                                " in thread " + quote(grid->name_) +
                                " is out of range for a 64-bit integer",
                            "An integer within the range of int64_t (base " +
                                std::to_string(base) + ")",
                            quote(*reg.initial_value_),
                            "Use a smaller integer");
                    ASSERT_MSG(false, msg);
                }
                Reg r(reg.type_, reg.name_);
                r.value_ = ctx().bv_val(val, typeSizeBits(reg.type_));
                regs_.erase(reg.name_);
                regs_.insert({reg.name_, r});
            }
        }

        /* The thread starts out executing unconditionally.  It may
         * eventually take different paths depending on branch
         * conditions etc */
        current_condition_ = ctx().bool_val(true);
    };

    // p|q gives q from the complement of the compare (PTX ISA 9.4, setp).
    auto setp = [this](const Instruction* i, const z3::expr& t, auto bop) {
        std::string pq = i->operands_.at("p").name_;
        size_t bar = pq.find('|');
        if (bar == std::string::npos) return assign(i, "p", bop(t));
        if (pq.substr(0, bar) != "_") assign(pq.substr(0, bar), bop(t));
        if (pq.substr(bar + 1) != "_") assign(pq.substr(bar + 1), bop(!t));
    };
    inst_handlers_["setp.CmpOp{.ftz}.type         p, a, b"] =
        [this, setp](const Instruction* i) {
            z3::expr a = operandContents(i, "a");
            z3::expr b = operandContents(i, "b");

            // Cuda assert(...) stmts are compiled to a series of setp
            // instrs, which need to be tracked for asserts to work
            // sptx code with setp is not affected
            // also we don't care about setp loops from whiles
            // - too verbose
            if (!quiet_ && cuda_ && i->cuda_line_ > 0) {
                std::string cuda_code = getCudaCodeAtLine(i->cuda_line_ - 1);
                if (cuda_code.find("while") == std::string::npos) {
                    trackAssertLoc(i, i->operands_.at("a").name_,
                                   resolveAssertOperand(i, "a"),
                                   current_condition_);
                    trackAssertLoc(i, i->operands_.at("b").name_,
                                   resolveAssertOperand(i, "b"),
                                   current_condition_);
                }
            }

            setp(i,
                 cmpOp(a, b, i->modifiers_.at("CmpOp"),
                       i->modifiers_.at("type"), i),
                 [](const z3::expr& t) { return t; });
        };

    inst_handlers_["setp.CmpOp.BoolOp{.ftz}.type  p, a, b, {!}c"] =
        [this, setp](const Instruction* i) {
            z3::expr a = operandContents(i, "a");
            z3::expr b = operandContents(i, "b");
            z3::expr cmp = cmpOp(a, b, i->modifiers_.at("CmpOp"),
                                 i->modifiers_.at("type"), i);
            z3::expr c = operandContents(i, "c", 1);  // predicate operand
            if (i->operands_.at("c").negated_) {
                c = !c;
            }
            const std::string& boolop = i->modifiers_.at("BoolOp");
            setp(i, cmp, [&](const z3::expr& t) {
                return boolop == "and"  ? t && c
                       : boolop == "or" ? t || c
                                        : t ^ c;  // xor
            });
        };
    inst_handlers_["setp.CmpOp{.ftz}.type.BoolOp  p, a, b, {!}c"] =
        [this](const Instruction* i) {
            // same semantics, only the modifier order differs
            inst_handlers_.at("setp.CmpOp.BoolOp{.ftz}.type  p, a, b, {!}c")(i);
        };
    // type-first orderings (e.g. setp.u32.ge) delegate to canonical handlers
    inst_handlers_["setp.type.CmpOp               p, a, b"] =
        [this](const Instruction* i) {
            inst_handlers_.at("setp.CmpOp{.ftz}.type         p, a, b")(i);
        };
    inst_handlers_["setp.type.CmpOp.BoolOp        p, a, b, {!}c"] =
        [this](const Instruction* i) {
            inst_handlers_.at("setp.CmpOp.BoolOp{.ftz}.type  p, a, b, {!}c")(i);
        };

    inst_handlers_["assert.CmpOp.type         a, b"] =
        [this](const Instruction* i) {
            z3::expr a = resolveAssertOperand(i, "a");
            z3::expr b = resolveAssertOperand(i, "b");

            if (!quiet_) {
                trackAssertLoc(i, i->operands_.at("a").name_, a);
                trackAssertLoc(i, i->operands_.at("b").name_, b);
            }

            z3::expr r = cmpOp(a, b, i->modifiers_.at("CmpOp"),
                               i->modifiers_.at("type"), i);

            Assertion as{positionInfo(i) + " " + quote(i->string_),
                         current_condition_ && !r,
                         /* assertion */ "",
                         /* file */ "",
                         /* line */ 0,
                         /* function */ "",
                         /* charsize */ 1,
                         /* expect_reachable */ false};
            program_to_model_->assertions_.push_back(as);
        };

    inst_handlers_["assume.CmpOp.type         a, b"] =
        [this](const Instruction* i) {
            z3::expr a = resolveAssertOperand(i, "a");
            z3::expr b = resolveAssertOperand(i, "b");

            if (!quiet_) {
                trackAssertLoc(i, i->operands_.at("a").name_, a);
                trackAssertLoc(i, i->operands_.at("b").name_, b);
            }

            z3::expr c = cmpOp(a, b, i->modifiers_.at("CmpOp"),
                               i->modifiers_.at("type"), i);
            // since an assume requires that a state is possible
            // in the first place, it is also a permit
            // thus add to assertions to check this and fail out
            // if state is unreachable
            Assertion as{positionInfo(i) + " " + quote(i->string_),
                         current_condition_ && c,
                         /* assertion */ "",
                         /* file */ "",
                         /* line */ 0,
                         /* function */ "",
                         /* charsize */ 1,
                         /* expect_reachable */ true};
            program_to_model_->assertions_.push_back(as);
            program_to_model_->solver_->addFact(
                z3::implies(inst_condition_, c),
                positionInfo(i) + ": assume instruction");
        };

    inst_handlers_["permit.CmpOp.type         a, b"] =
        [this](const Instruction* i) {
            z3::expr a = resolveAssertOperand(i, "a");
            if (!quiet_) {
                trackAssertLoc(i, i->operands_.at("a").name_, a);
            }
            auto ty = i->modifiers_.at("type");
            auto cmpop = i->modifiers_.at("CmpOp");

            // permit.op.ty rn, 0|1|2|...;
            // we cannot simply 'or' all permit a=0|1|2 queries together
            // as the solver does one query at a time, and given a program
            // where 2 is not observed or'ing permit a=0|1|2 will pass
            // but permit a=0; permit a=1; permit a=2; will fail
            // instead we 'groupBy' query name here and run groups together
            // grouping is also the basis of 'check' statements where a
            // property P is checked by collectively ensuring a group of
            // asserts/assumes/permits hold.
            size_t pos;
            std::string s = i->operands_.at("b").name_;
            std::string b_str;

            while ((pos = s.find("|")) != std::string::npos) {
                b_str = s.substr(0, pos);
                z3::expr b = operandContents(b_str, returnSizeBits(i), i);
                if (!quiet_) {
                    trackAssertLoc(i, b_str, b);
                }
                z3::expr r = cmpOp(a, b, cmpop, ty, i);
                Assertion as{positionInfo(i) + " " + quote(i->string_),
                             current_condition_ && r,
                             /* assertion */ "",
                             /* file */ "",
                             /* line */ 0,
                             /* function */ "",
                             /* charsize */ 1,
                             /* expect_reachable */ true};
                program_to_model_->assertions_.push_back(as);
                s.erase(0, pos + 1);
            }
            b_str = s;
            z3::expr b = operandContents(b_str, returnSizeBits(i), i);
            if (!quiet_) {
                trackAssertLoc(i, b_str, b);
            }
            z3::expr r = cmpOp(a, b, cmpop, ty, i);

            Assertion as{positionInfo(i) + " " + quote(i->string_),
                         current_condition_ && r,
                         /* assertion */ "",
                         /* file */ "",
                         /* line */ 0,
                         /* function */ "",
                         /* charsize */ 1,
                         /* expect_reachable */ true};
            program_to_model_->assertions_.push_back(as);
        };

    inst_handlers_["atom"] = [this](const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);

        z3::expr a =
            addressOperandContents(i, "a", spaceAddressSizeBits(m.ss_));
        z3::expr va = genericAddress(i, m.ss_, a, "a");

        z3::expr b = operandContents(i, "b");

        if (m.sem_.empty()) {
            m.sem_ = "relaxed";
        }
        if (m.scope_.empty()) {
            m.scope_ = "gpu";
        }

        atom(i, inst_name_, "", m, va, i->modifiers_.at("op"), b, "d");
    };

    inst_handlers_["red"] = [this](const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);

        z3::expr a =
            addressOperandContents(i, "a", spaceAddressSizeBits(m.ss_));
        z3::expr va = genericAddress(i, m.ss_, a, "a");

        z3::expr b = operandContents(i, "b");

        bool is_async = false;
        if (i->modifiers_.find("async") != i->modifiers_.end()) {
            is_async = true;
        }

        if (m.ss_.empty()) {
            m.ss_ = "shared::cta";
        }
        if (m.sem_.empty()) {
            m.sem_ = "relaxed";
        }
        if (m.scope_.empty()) {
            m.scope_ = "gpu";
        }

        if (is_async) {
            forkAsyncThreadInCTA(i);

            atom(i, inst_name_, inst_name_ + "_l", m, va,
                 i->modifiers_.at("op"), b, "");
            // async release reds do not have a completion mechanism
            if (i->modifiers_.find("completion_mechanism") !=
                    i->modifiers_.end() &&
                m.sem_ != "release") {
                asyncOpFence(i, inst_name_ + "_rel", "cluster", "generic",
                             inst_name_ + "_l");

                z3::expr mbar =
                    operandContents(i, "mbar", spaceAddressSizeBits(m.ss_));
                mbar = genericAddress(i, m.ss_, mbar, "mbar");

                // completion mechanism on mbar
                unsigned size = typeSizeBytes(i->modifiers_.at("type"));
                atom(i, inst_name_ + "_mb", inst_name_ + "_l",
                     {"relaxed", "cluster", "generic"}, mbar,
                     "mbarrier_complete_tx", ctx().bv_val(size, 32), "", true);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(inst_name_ + "_mb_r", inst_condition_);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(inst_name_ + "_mb_w", inst_condition_);
            }
            finishAsyncThread(i, "red.async", false);
        } else {
            atom(i, inst_name_, "", m, va, i->modifiers_.at("op"), b, "");
        }
    };

    inst_handlers_["bar"] = [this](const Instruction* i) {
        // Barrier id 'a' is ISA-required (9.7.15.1); operand-less needs
        // --experimental.
        ASSERT_MSG(
            experimental_ || i->hasOperand("a"),
            instrFailMsg(
                i, "bar/barrier without a barrier-id operand is non-ISA",
                "an explicit barrier-resource id, e.g. 'barrier.cta.sync 0;', "
                "or --experimental",
                "no barrier-id operand 'a' was supplied",
                "add a barrier-id operand (e.g. 0), or re-run NVLitmus with "
                "--experimental"));

        if (i->hasOperand("b")) {
            std::string msg =
                instrFailMsg(i, "Bar with b operand is not supported",
                             "bar{.cta}.sync a (bar.arrive and the b operand "
                             "are not supported)",
                             i->form_->string_, "Remove the b operand");
            UNIMPLEMENTED(msg);
        }

        std::string a = i->operands_.at("a").name_;
        std::string bar = thread_id_.blockName() + "_cta_bar" + a;

        z3::expr& count = syncCounter(barrier_count_, bar);

        // Arrive
        auto ops =
            fence(i, inst_name_, {"release", "cta"}, inst_name_, i->string_);
        for (auto& op : ops) {
            ptam_->barrier_ops_[bar].push_back(
                {op, inst_condition_, count, true});
        }

        // Wait
        if (i->modifiers_.find("sync") != i->modifiers_.end()) {
            ops = fence(i, inst_name_ + "_w", {"acquire", "cta"}, inst_name_,
                        i->string_);
            for (auto& op : ops) {
                ptam_->barrier_ops_[bar].push_back(
                    {op, inst_condition_, count, false});
            }
        }

        count = z3::ite(inst_condition_, count + 1, count).simplify();
    };

    inst_handlers_["barrier{.cta}.sync{.aligned}      {a}{, b}"] =
        [this](const Instruction* i) { inst_handlers_.at("bar")(i); };

    inst_handlers_["bar.warp.sync {membermask}"] = [this](
                                                       const Instruction* i) {
        // membermask is ISA-required (9.7.15.2); operand-less needs
        // --experimental.
        ASSERT_MSG(
            experimental_ || i->hasOperand("membermask"),
            instrFailMsg(
                i, "bar.warp.sync without a membermask operand is non-ISA",
                "an explicit membermask, e.g. 'bar.warp.sync 0xffffffff;', "
                "or --experimental",
                "no membermask operand was supplied",
                "add a membermask operand, or re-run NVLitmus with "
                "--experimental"));

        const std::string& mask_str = i->operands_.at("membermask").name_;
        try {
            (void)std::stoull(mask_str, nullptr, 0);
        } catch (...) {
            // Non-literal mask (register / variable). The handler only
            // uses mask_str as the barrier-name suffix; trackDotSyncOp
            // parses the mask independently and degrades gracefully when
            // non-literal. Resolve via operandContents so a typo surfaces
            // a clean error.
            (void)operandContents(i, "membermask", 32);
        }

        // Per-warp barrier counter, distinguished by mask so threads
        // calling with different masks don't accidentally synchronize.
        std::string bar = thread_id_.warpName() + "_warp_bar" + mask_str;

        z3::expr& count = syncCounter(barrier_count_, bar);

        // Arrive: release.cta
        auto ops =
            fence(i, inst_name_, {"release", "cta"}, inst_name_, i->string_);
        for (auto& op : ops) {
            ptam_->barrier_ops_[bar].push_back(
                {op, inst_condition_, count, true});
        }

        // Wait: acquire.cta. bar.warp.sync has no arrive-only variant —
        // every call both arrives and waits.
        ops = fence(i, inst_name_ + "_w", {"acquire", "cta"}, inst_name_,
                    i->string_);
        for (auto& op : ops) {
            ptam_->barrier_ops_[bar].push_back(
                {op, inst_condition_, count, false});
        }

        count = z3::ite(inst_condition_, count + 1, count).simplify();
    };

    inst_handlers_["barrier.cluster.arrive{.sem}{.aligned}"] =
        [this](const Instruction* i) {
            std::string bar = thread_id_.clusterName();

            z3::expr count = syncCounter(barrier_count_, bar);

            // Arrive
            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            if (m.sem_.empty()) {
                m.sem_ = "release";
            }

            auto ops = fence(i, inst_name_, m, inst_name_, i->string_);
            for (auto& op : ops) {
                ptam_->barrier_ops_[bar].push_back(
                    {op, inst_condition_, count, true});
            }
        };

    inst_handlers_["barrier.cluster.wait{.acquire}{.aligned}"] =
        [this](const Instruction* i) {
            std::string bar = thread_id_.clusterName();

            auto it = barrier_count_.find(bar);
            std::string msg = instrFailMsg(
                i, "barrier.cluster.wait with no preceding arrive",
                "a barrier.cluster.arrive earlier in this thread",
                "no arrive on cluster barrier " + quote(bar),
                "add a matching barrier.cluster.arrive before the wait");
            ASSERT_MSG(it != barrier_count_.end(), msg);
            z3::expr& count = it->second;

            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            if (m.sem_.empty()) {
                m.sem_ = "acquire";
            }

            auto ops = fence(i, inst_name_, m, inst_name_, i->string_);
            for (auto& op : ops) {
                ptam_->barrier_ops_[bar].push_back(
                    {op, inst_condition_, count, false});
            }

            count = z3::ite(inst_condition_, count + 1, count).simplify();
        };

    inst_handlers_["cp"] = [this](const Instruction* i) {
        if (i->modifiers_.find("bulk") != i->modifiers_.end()) {
            if (i->modifiers_.find("wait_group") != i->modifiers_.end()) {
                inst_handlers_["cp.async.bulk.wait_group"](i);
            } else if (i->modifiers_.find("tensor") != i->modifiers_.end()) {
                inst_handlers_["cp.async.bulk.tensor"](i);
            } else {
                inst_handlers_["cp.async.bulk"](i);
            }
        } else {
            if (i->modifiers_.find("wait_group") != i->modifiers_.end()) {
                // handles wait_group N case which otherwise falls through
                inst_handlers_["cp.async.wait_group"](i);
            } else {
                inst_handlers_["cp.async"](i);
            }
        }
    };

    inst_handlers_["cp.async"] = [this](const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        std::string dst_space = i->modifiers_.at("dst");
        std::string msg = instrFailMsg(i, "Incorrect dst state space modifier",
                                       "shared or shared::cta state space",
                                       dst_space, "Use shared or shared::cta");
        ASSERT_MSG(dst_space == "shared" || dst_space == "shared::cta", msg);
        std::string src_space = i->modifiers_.at("src");
        msg = instrFailMsg(i, "Incorrect src state space modifier", "global",
                           src_space, "Use global");
        ASSERT_MSG(src_space == "global", msg);

        bool strong = (!m.sem_.empty()) || !m.scope_.empty();

        z3::expr src =
            addressOperandContents(i, "src", spaceAddressSizeBits(src_space));
        src = genericAddress(i, src_space, src, "src");
        z3::expr dst =
            addressOperandContents(i, "dst", spaceAddressSizeBits(dst_space));
        dst = genericAddress(i, dst_space, dst, "dst");

        // PTX ISA 9.4, cp.async: cp-size is 4, 8 or 16 (16 for .cg); the
        // first src-size bytes are copied and the rest of dst is zero-filled.
        z3::expr cp_size_e = sizeOperand(i, "cp-size");
        // PTX ISA 9.4: cp-size is an integer constant.
        msg = instrFailMsg(
            i, "cp-size must be a constant", "cp-size is a constant",
            "cp-size is " + quote(i->operands_.at("cp-size").name_),
            "Use 4, 8 or 16");
        ASSERT_MSG(cp_size_e.is_numeral(), msg);
        uint64_t cp_size = cp_size_e.get_numeral_uint64();
        msg = instrFailMsg(
            i, "cp-size must be 4, 8 or 16", "cp-size is 4, 8 or 16",
            "cp-size is " + quote(i->operands_.at("cp-size").name_),
            "Use 4, 8 or 16");
        ASSERT_MSG(cp_size == 4 || cp_size == 8 || cp_size == 16, msg);
        msg = instrFailMsg(i, "cp.async.cg must copy 16 bytes", "cp-size is 16",
                           "cp-size is " + std::to_string(cp_size),
                           "Use 16, or .ca");
        ASSERT_MSG(i->modifiers_.at("cop") != "cg" || cp_size == 16, msg);
        z3::expr src_size = ctx().bv_val(cp_size, 32);
        if (i->hasOperand("src-size")) {
            // PTX ISA 9.4: src-size is a 32-bit integer.
            src_size = sizeOperand(i, "src-size");
            if (src_size.is_numeral()) {
                uint64_t n = src_size.get_numeral_uint64();
                // PTX ISA 9.4: a src-size larger than cp-size is undefined.
                msg = instrFailMsg(
                    i, "src-size is larger than cp-size",
                    "src-size is at most " + std::to_string(cp_size),
                    "src-size is " + std::to_string(n),
                    "Use a src-size of at most cp-size");
                ASSERT_MSG(n <= cp_size, msg);
                // Not from the ISA: the copy is modelled in 4-byte pieces.
                if (n % 4 != 0) {
                    msg = instrFailMsg(
                        i, "src-size other than a multiple of 4 not supported",
                        "src-size is a multiple of 4",
                        "src-size is " + std::to_string(n),
                        "Use a multiple of 4");
                    UNIMPLEMENTED(msg);
                }
            }
        }
        checkCopyBounds(i, "dst", cp_size);
        uint64_t max_read_bytes = cp_size;
        if (src_size.is_numeral()) {
            checkCopyBounds(i, "src", src_size.get_numeral_uint64());
        } else {
            if (std::optional<uint64_t> left = bytesLeftInVariable(i, "src")) {
                max_read_bytes = std::min(max_read_bytes, *left);
            }
            WARNING(positionInfo(i) +
                    ": cp.async src-size is not a constant, so it is not "
                    "statically checked against the size rules; at most " +
                    std::to_string(max_read_bytes) + " bytes are copied");
        }
        WARNING(positionInfo(i) +
                ": cp.async is modelled as 4-byte reads and writes, an "
                "NVLitmus implementation convenience that is not part of the "
                "PTX ISA");

        forkAsyncThreadInCTA(i);

        MemoryModelModifiers mods{"weak", "thread", "generic"};
        if (strong) {
            std::string msg =
                instrFailMsg(i, "strong cp.async is experimental",
                             "when --experimental is not set, cp.async "
                             "with no modifier",
                             "flag is not set and cp.async is strong",
                             "change your program, or re-run NVLitmus with "
                             "--experimental");
            ASSERT_MSG(!strong || experimental_, msg);
            msg = instrFailMsg(
                i, "strong cp.async scope modifier not set",
                "for strong async ops the scope modifier must be set",
                "modifier is not set", "Add scope modifier");
            ASSERT_MSG((!m.scope_.empty() && m.sem_ != "weak"), msg);
            msg = instrFailMsg(
                i, "strong cp.async sem modifier not set",
                "for strong async ops the sem modifier must be set",
                "sem modifier not set", "Add sem modifier");
            ASSERT_MSG(!m.sem_.empty(), msg);
            mods = {m.sem_, m.scope_, "generic"};
        }

        unsigned g_bits = spaceAddressSizeBits("generic");
        for (uint64_t offset = 0; offset < cp_size; offset += 4) {
            std::string k = offset == 0 ? "" : std::to_string(offset / 4);
            z3::expr shift = ctx().bv_val(offset, g_bits);
            z3::expr data = ctx().bv_val(0, 32);
            z3::expr copied =
                offset < max_read_bytes
                    ? z3::ult(ctx().bv_val(offset, 32), src_size).simplify()
                    : ctx().bool_val(false);
            if (!copied.is_false()) {
                z3::expr condition = inst_condition_;
                inst_condition_ = (condition && copied).simplify();
                addNode(i, inst_name_ + "_r" + k, "Read", mods,
                        inst_name_ + "_l");
                addGenericAddress(inst_name_ + "_r" + k,
                                  offset == 0 ? src : src + shift);
                z3::expr read = returnValue(i, inst_name_ + "_r" + k, 32);
                addAttr("data", inst_name_ + "_r" + k, read);
                inst_condition_ = condition;
                data = z3::ite(copied, read, data).simplify();
            }
            addNode(i, inst_name_ + "_w" + k, "Write", mods, inst_name_ + "_l");
            addGenericAddress(inst_name_ + "_w" + k,
                              offset == 0 ? dst : dst + shift);
            addAttr("data", inst_name_ + "_w" + k, data);
        }

        finishAsyncThread(i, "cp.async");
    };

    inst_handlers_["cp.async.bulk.tensor"] = [this](const Instruction* i) {
        std::string dst_space = i->modifiers_.at("dst");
        std::string src_space = i->modifiers_.at("src");
        std::string cm = i->modifiers_.at("completion_mechanism");

        bool dst_is_shared = (dst_space.rfind("shared", 0) == 0);
        std::string shared_op = dst_is_shared ? "dstMem" : "srcMem";
        std::string shared_ss = dst_is_shared ? dst_space : src_space;

        z3::expr shared_addr =
            operandContents(i, shared_op, spaceAddressSizeBits(shared_ss));
        shared_addr = genericAddress(i, shared_ss, shared_addr, shared_op);

        // Descriptor is in global regardless of data direction.
        z3::expr desc_addr =
            operandContents(i, "tensorMap", spaceAddressSizeBits("global"));
        desc_addr = genericAddress(i, "global", desc_addr, "tensorMap");

        std::string msg = instrFailMsg(
            i, "cp.async.bulk.tensor tensorCoords operand must be a tensor",
            "1d tensor (other tensors are not supported)",
            i->operands_.at("tensorCoords").name_,
            "tensor "
            "syntax {x}");
        ASSERT_MSG(i->operands_.at("tensorCoords").type_ == OperandType::VECTOR,
                   msg);
        // only a 1d coord, ie {one_element_vector} offset == 0
        z3::expr tensorCoords =
            operandContents(i, "tensorCoords", 32, true) * ctx().bv_val(8, 32);

        bool tensor_coords_are_zero =
            (tensorCoords == ctx().bv_val(0, 32)).simplify().is_true();
        std::string tc_msg = instrFailMsg(
            i, "cp.async.bulk.tensor tensorCoords value is not supported",
            "tensorCoords == {0}", i->operands_.at("tensorCoords").name_,
            "Use {0} tensorCoords");
        ASSERT_MSG(tensor_coords_are_zero, tc_msg);

        forkAsyncThreadInCTA(i, {"async", "tensormap"});

        addNode(i, inst_name_ + "_rd", "Read", {"weak", "thread", "tensormap"},
                inst_name_ + "_l");
        addGenericAddress(inst_name_ + "_rd", desc_addr);
        z3::expr descriptor = returnValue(i, inst_name_ + "_rd", 1024);
        addAttr("data", inst_name_ + "_rd", descriptor);
        axiomaticModel()
            ->r("TensormapOp")
            .add(inst_name_ + "_rd", inst_condition_);
        // wait_group.read drains these; each read gets an async-proxy
        // completion node (cf. _f/_fasync) so the wait can order it
        // cross-proxy.
        auto track_read = [this, i](const std::string& rname) {
            std::string a = rname + "async";
            addNode(i, a, "ImplicitFlagSyncRestrictFence",
                    {"release", "cta", "async"}, inst_name_ + "_l");
            addEdge("from_proxy", a, ptam_->proxy_names_.at("async"));
            addEdge("to_proxy", a, ptam_->proxy_names_.at("async"));
            addEdge("constructed_sync", rname, a);
            asyncOps("cp.async.bulk.tensor.read")
                .all_ops_.push_back({rname, inst_condition_,
                                     ctx().bool_val(false), std::nullopt});
        };
        track_read(inst_name_ + "_rd");

        auto d = Tensormap(descriptor);
        z3::expr global_addr = d.get(Tensormap::Field::GlobalAddress);

        unsigned elem_bits = 16;
        unsigned elem_count = 1;
        unsigned elem_stride_bytes = 2;
        auto shared_obj =
            program()->objects_.find(i->operands_.at(shared_op).name_);
        if (shared_obj != program()->objects_.end()) {
            elem_bits = typeSizeBits(shared_obj->second.type_);
            elem_count = shared_obj->second.length_;
            elem_stride_bytes = typeSizeBytes(shared_obj->second.type_);
        }

        for (unsigned k = 0; k < elem_count; k++) {
            std::string suf = (elem_count > 1 ? std::to_string(k) : "");
            std::string rs_name = inst_name_ + "_rs" + suf;
            std::string w_name = inst_name_ + "_w" + suf;
            z3::expr off = ctx().bv_val((int)(k * elem_stride_bytes),
                                        spaceAddressSizeBits("generic"));

            z3::expr read_va =
                dst_is_shared ? (global_addr + off) : (shared_addr + off);
            z3::expr write_va =
                dst_is_shared ? (shared_addr + off) : (global_addr + off);
            program_to_model_->solver_->addFact(
                z3::implies(inst_condition_, program_to_model_->amap_->isGlobal(
                                                 global_addr + off)),
                positionInfo(i) +
                    ": a .global address is outside the shared window");

            addNode(i, rs_name, "Read", {"weak", "thread", "async"},
                    inst_name_ + "_l");
            addGenericAddress(rs_name, read_va);
            z3::expr tensor_data = returnValue(i, rs_name, elem_bits);
            addAttr("data", rs_name, tensor_data);
            // Track the source read (not the write below) for wait_group.read.
            track_read(rs_name);

            addNode(i, w_name, "Write", {"weak", "thread", "async"},
                    inst_name_ + "_l");
            addGenericAddress(w_name, write_va);
            addAttr("data", w_name, tensor_data);
        }

        // proxy fence to end
        proxyFence(inst_name_ + "_f", "async", "thread", "from",
                   inst_name_ + "_l", "", i);

        if (cm == "bulk_group") {
            std::string dir_msg = instrFailMsg(
                i,
                "bulk_group completion requires .dst=global, "
                ".src=shared{::cta}",
                ".dst=global, .src=shared{::cta}",
                ".dst=" + dst_space + ", .src=" + src_space,
                "Use .completion_mechanism=mbarrier::complete_tx::bytes for "
                ".dst=shared{::cta,::cluster}, .src=global");
            ASSERT_MSG(!dst_is_shared, dir_msg);
            finishAsyncThread(i, "cp.async.bulk.tensor", true,
                              {"async", "tensormap"});
        } else if (cm == "mbarrier::complete_tx::bytes") {
            std::string dir_msg = instrFailMsg(
                i,
                "mbarrier::complete_tx::bytes completion requires "
                ".dst=shared{::cta,::cluster}, .src=global",
                ".dst=shared{::cta,::cluster}, .src=global",
                ".dst=" + dst_space + ", .src=" + src_space,
                "Use .completion_mechanism=bulk_group for .dst=global, "
                ".src=shared{::cta}");
            ASSERT_MSG(dst_is_shared, dir_msg);

            z3::expr mbar =
                operandContents(i, "mbar", spaceAddressSizeBits(dst_space));
            mbar = genericAddress(i, dst_space, mbar, "mbar");

            z3::expr total_bytes =
                ctx().bv_val((int)(elem_count * elem_stride_bytes), 32);
            asyncOpFence(i, inst_name_ + "_rel", "cluster", "generic",
                         inst_name_ + "_l");
            asyncOpFence(i, inst_name_ + "_rel_2", "cta", "async",
                         inst_name_ + "_l");
            atom(i, inst_name_ + "_mb", inst_name_,
                 {"relaxed", "cluster", "generic"}, mbar,
                 "mbarrier_complete_tx", total_bytes, "", true);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_mb_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_mb_w", inst_condition_);

            finishAsyncThread(i, "cp.async.bulk.tensor", true,
                              {"async", "tensormap"});
        } else {
            std::string cm_msg =
                instrFailMsg(i, "Unsupported completion_mechanism",
                             "bulk_group or mbarrier::complete_tx::bytes", cm,
                             "Use one of the supported completion mechanisms");
            ASSERT_MSG(false, cm_msg);
        }
    };

    inst_handlers_["cp.async.bulk"] = [this](const Instruction* i) {
        std::string dst_space = i->modifiers_.at("dst");
        std::string src_space = i->modifiers_.at("src");
        std::string scope = "thread";
        unsigned num_bits = 32;
        std::string sem = "weak";
        std::string cm = i->modifiers_.at("completion_mechanism");

        if (i->modifiers_.find("scope") != i->modifiers_.end() &&
            !i->modifiers_.at("scope").empty()) {
            scope = i->modifiers_.at("scope");
        }
        if (i->modifiers_.find("sem") != i->modifiers_.end() &&
            !i->modifiers_.at("sem").empty()) {
            sem = i->modifiers_.at("sem");
        }
        if (i->modifiers_.find("type") != i->modifiers_.end() &&
            !i->modifiers_.at("type").empty()) {
            num_bits = typeSizeBits(i->modifiers_.at("type"));
        }

        z3::expr src = addressOperandContents(i, "srcMem",
                                              spaceAddressSizeBits(src_space));
        src = genericAddress(i, src_space, src, "srcMem");
        z3::expr dst = addressOperandContents(i, "dstMem",
                                              spaceAddressSizeBits(dst_space));
        dst = genericAddress(i, dst_space, dst, "dstMem");

        std::string type = i->modifiers_.find("type") != i->modifiers_.end()
                               ? i->modifiers_.at("type")
                               : "";
        bool weak_has_no_type = sem != "weak" || type.empty();
        std::string msg = instrFailMsg(
            i, "weak cp.async.bulk has a type", "a type only with .relaxed",
            "type ." + type + " without .relaxed", "Remove the type");
        ASSERT_MSG(weak_has_no_type, msg);
        if (sem != "weak" && type != "b128") {
            msg = instrFailMsg(
                i, "strong cp.async.bulk without .b128 is experimental",
                "when --experimental is not set, strong cp.async.bulk with "
                ".b128",
                "flag is not set and the type is " +
                    (type.empty() ? std::string("not set") : "." + type),
                "use .b128, or re-run NVLitmus with --experimental");
            ASSERT_MSG(experimental_, msg);
        }
        bool cta_to_cluster =
            dst_space == "shared::cluster" && src_space == "shared::cta";
        bool cta_to_cluster_is_weak = !cta_to_cluster || sem == "weak";
        msg = instrFailMsg(
            i, "strong cp.async.bulk from shared::cta to shared::cluster",
            "a weak copy", "sem is ." + sem,
            type.empty() ? std::string("Remove .sem and .scope")
                         : "Remove .sem, .scope and ." + type);
        ASSERT_MSG(cta_to_cluster_is_weak, msg);
        bool cta_to_cluster_has_no_hint =
            !cta_to_cluster ||
            (i->modifiers_.find("level::cache_hint") == i->modifiers_.end() ||
             i->modifiers_.at("level::cache_hint").empty());
        msg = instrFailMsg(
            i,
            "cache hint on cp.async.bulk from shared::cta to shared::cluster",
            "no .L2::cache_hint or cache-policy", ".L2::cache_hint is set",
            "Remove .L2::cache_hint and cache-policy");
        ASSERT_MSG(cta_to_cluster_has_no_hint, msg);
        if (sem != "weak" || scope != "thread") {
            std::string msg = instrFailMsg(
                i, "strong cp.async.bulk scope modifier not set",
                "for strong async ops the scope modifier must be set",
                "modifier is not set", "Add scope modifier");
            ASSERT_MSG(scope != "thread", msg);
            msg = instrFailMsg(
                i, "strong cp.async.bulk sem modifier not set",
                "for strong async ops the sem modifier must be set",
                "sem modifier not set", "Add sem modifier");
            ASSERT_MSG(sem != "weak", msg);
        }

        unsigned chunk_bytes = num_bits / 8;
        z3::expr size = sizeOperand(i, "size");
        checkBulkCopySize(i, size);
        uint64_t max_size = 128;
        if (size.is_numeral()) {
            max_size = size.get_numeral_uint64();
            checkCopyBounds(i, "dstMem", max_size);
            checkCopyBounds(i, "srcMem", max_size);
        } else {
            for (const char* mem : {"dstMem", "srcMem"}) {
                if (std::optional<uint64_t> left =
                        bytesLeftInVariable(i, mem)) {
                    max_size = std::min(max_size, *left);
                }
            }
            WARNING(positionInfo(i) +
                    ": cp.async.bulk size is not a constant, so it is not "
                    "statically checked against the size rules; at most " +
                    std::to_string(max_size) + " bytes are copied");
        }
        bool typed =
            i->modifiers_.count("type") && !i->modifiers_.at("type").empty();
        if (!typed && max_size > 0) {
            WARNING(positionInfo(i) +
                    ": cp.async.bulk is modelled as 4-byte reads and writes, "
                    "an NVLitmus implementation convenience that is not part "
                    "of the PTX ISA");
        }

        forkAsyncThreadInCTA(i, {"async"});

        MemoryModelModifiers read_mods{"weak", "thread", "async"};
        MemoryModelModifiers write_mods{"weak", "thread", "async"};
        if (cm == "mbarrier::complete_tx::bytes" && src_space == "global" &&
            (dst_space == "shared::cta" || dst_space == "shared")) {
            // Element-wise async-bulk copy from global to shared.
            // The granularity of the reads is type and their .sem.sco is
            // .sem and scope. The writes to shared memory are .weak
            read_mods = {sem, scope, "async"};
        }
        if (cm == "bulk_group" &&
            (src_space == "shared::cta" || src_space == "shared") &&
            dst_space == "global") {
            // Element-wise async-bulk copy from shared to global.
            // The granularity of the writes is type, and their .sem.sco is
            // .sem and scope. The reads from shared memory are .weak.
            write_mods = {sem, scope, "async"};
        }
        unsigned g_bits = spaceAddressSizeBits("generic");
        z3::expr condition = inst_condition_;
        for (uint64_t offset = 0; offset < max_size; offset += chunk_bytes) {
            std::string k =
                offset == 0 ? "" : std::to_string(offset / chunk_bytes);
            z3::expr shift = ctx().bv_val(offset, g_bits);
            inst_condition_ =
                (condition && z3::ult(ctx().bv_val(offset, 32), size))
                    .simplify();
            addNode(i, inst_name_ + "_r" + k, "Read", read_mods,
                    inst_name_ + "_l");
            addGenericAddress(inst_name_ + "_r" + k,
                              offset == 0 ? src : src + shift);
            z3::expr data = returnValue(i, inst_name_ + "_r" + k, num_bits);
            addAttr("data", inst_name_ + "_r" + k, data);
            addNode(i, inst_name_ + "_w" + k, "Write", write_mods,
                    inst_name_ + "_l");
            addGenericAddress(inst_name_ + "_w" + k,
                              offset == 0 ? dst : dst + shift);
            addAttr("data", inst_name_ + "_w" + k, data);
        }
        inst_condition_ = condition;

        proxyFence(inst_name_ + "_pf", "async", "thread", "from",
                   inst_name_ + "_l", "", i);

        if (cm == "mbarrier::complete_tx::bytes") {
            // mbarrier-based completion mechanism have 3 valid combos of ss
            // catching here, rather than at parse time allows for better error
            // messages
            bool ss_is_cta_global =
                dst_space == "shared::cta" && src_space == "global";
            bool cluster_global =
                dst_space == "shared::cluster" && src_space == "global";
            bool cluster_cta =
                dst_space == "shared::cluster" && src_space == "shared::cta";
            std::string msg = instrFailMsg(
                i, "Incorrect dst/src state space modifiers",
                "dst=shared::cta,src=global or dst=shared::cluster,src=global "
                "or dst=shared::cluster,shared::cta",
                "dst=" + dst_space + ",src=" + src_space,
                "Use one of the allowed dst/src combinations");
            ASSERT_MSG(ss_is_cta_global || cluster_global || cluster_cta, msg);

            z3::expr mbar =
                operandContents(i, "mbar", spaceAddressSizeBits(dst_space));
            mbar = genericAddress(i, dst_space, mbar, "mbar");

            asyncOpFence(i, inst_name_ + "_rel", "cluster", "generic",
                         inst_name_ + "_l");
            asyncOpFence(i, inst_name_ + "_rel_2", "cta", "async",
                         inst_name_ + "_l");
            atom(i, inst_name_ + "_mb", inst_name_ + "_l",
                 {"relaxed", "cluster", "generic"}, mbar,
                 "mbarrier_complete_tx", size, "", true);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_mb_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_mb_w", inst_condition_);

            finishAsyncThread(i, "", false, {"async"});
        } else {
            std::string msg = instrFailMsg(
                i, "Completion mechanism should be " + quote("bulk_group"),
                "bulk_group", cm,
                "change the completion mechanism to be bulk group");
            ASSERT_MSG(cm == "bulk_group", msg);
            finishAsyncThread(i, "cp.async.bulk", true, {"async"});
        }
    };

    inst_handlers_["cp.async.mbarrier.arrive{.noinc}{.ss}.b64 [addr]"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr mbar =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            mbar = genericAddress(i, m.ss_, mbar, "addr");

            bool noinc = !i->modifiers_.at("noinc").empty();
            // All prior cp.async operations of this thread, possibly none (PTX
            // ISA 9.4, cp.async.mbarrier.arrive).
            auto& prior = asyncOps("cp.async").all_ops_;
            if (prior.empty()) {
                if (!noinc) {
                    atom(i, inst_name_ + "_inc", inst_name_,
                         {"relaxed", "cluster", "generic"}, mbar,
                         "mbarrier_expect_tx", ctx().bv_val(1, 32), "", true);
                    axiomaticModel()
                        ->r("MBarrierOp")
                        .add(inst_name_ + "_inc_r", inst_condition_);
                    axiomaticModel()
                        ->r("MBarrierOp")
                        .add(inst_name_ + "_inc_w", inst_condition_);
                }

                forkAsyncThreadInCTA(i, {"async"});

                asyncOpFence(i, inst_name_ + "_rel", "cluster", "generic",
                             inst_name_ + "_l");

                atom(i, inst_name_ + "_mb", inst_name_ + "_l",
                     {"relaxed", "cluster", "generic"}, mbar,
                     noinc ? "mbarrier_arrive" : "mbarrier_complete_tx",
                     ctx().bv_val(1, 32), "", true);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(inst_name_ + "_mb_r", inst_condition_);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(inst_name_ + "_mb_w", inst_condition_);

                finishAsyncThread(i, "", false);
                return;
            }

            // With .noinc the last copy arrives instead of completing a
            // transaction.
            unsigned tx = static_cast<unsigned>(prior.size()) - (noinc ? 1 : 0);
            if (tx > 0) {
                atom(i, inst_name_ + "_inc", inst_name_,
                     {"relaxed", "cluster", "generic"}, mbar,
                     "mbarrier_expect_tx", ctx().bv_val(tx, 32), "", true);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(inst_name_ + "_inc_r", inst_condition_);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(inst_name_ + "_inc_w", inst_condition_);
            }

            addNode(i, inst_name_, "ImplicitFlagSyncRestrictFence",
                    {"release", "cta", "generic"}, inst_name_, i->string_);
            addEdge("from_proxy", inst_name_, "GenericProxy");
            addEdge("to_proxy", inst_name_, "GenericProxy");

            std::string outer_thread = async_thread_;
            for (size_t k = 0; k < prior.size(); k++) {
                std::string sfx = prior.size() == 1 ? "" : std::to_string(k);
                std::string acq = inst_name_ + "_l" + sfx;
                std::string rel = inst_name_ + "_rel" + sfx;
                std::string mb = inst_name_ + "_mb" + sfx;

                async_thread_ = prior[k].async_thread_;

                addNode(i, acq, "ImplicitFlagSyncRestrictFence",
                        {"acquire", "cta", "generic"}, acq, i->string_);
                addEdge("from_proxy", acq, "GenericProxy");
                addEdge("to_proxy", acq, "GenericProxy");
                addEdge("constructed_sync", inst_name_, acq);

                asyncOpFence(i, rel, "cluster", "generic", acq);

                atom(i, mb, acq, {"relaxed", "cluster", "generic"}, mbar,
                     noinc && k + 1 == prior.size() ? "mbarrier_arrive"
                                                    : "mbarrier_complete_tx",
                     ctx().bv_val(1, 32), "", true);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(mb + "_r", inst_condition_);
                axiomaticModel()
                    ->r("MBarrierOp")
                    .add(mb + "_w", inst_condition_);
            }
            async_thread_ = outer_thread;
        };

    inst_handlers_["cp.async.commit_group"] = [this](const Instruction* i) {
        commitAsyncOps("cp.async");
    };

    inst_handlers_["cp.async.bulk.commit_group"] =
        [this](const Instruction* i) {
            commitAsyncOps("cp.async.bulk.tensor");
            commitAsyncOps("cp.async.bulk.tensor.read");
            commitAsyncOps("cp.async.bulk");
        };

    inst_handlers_["cp.async.wait_group"] = [this](const Instruction* i) {
        unsigned n = pendingGroupCount(i);
        waitOnAsyncOps(i, "cp.async", {}, "constructed_sync", n, i->string_);
    };

    inst_handlers_["cp.async.bulk.wait_group"] = [this](const Instruction* i) {
        unsigned n = pendingGroupCount(i);
        // {.read} is present-but-empty when absent; test its value.
        auto read_it = i->modifiers_.find("read");
        bool read_only =
            read_it != i->modifiers_.end() && !read_it->second.empty();
        if (read_only) {
            // Reads group only; plain cp.async.bulk falls back to its full _f.
            waitOnAsyncOps(i,
                           std::vector<std::string>{"cp.async.bulk.tensor.read",
                                                    "cp.async.bulk"},
                           {"async"}, "constructed_sync", n, i->string_);
        } else {
            waitOnAsyncOps(i,
                           std::vector<std::string>{"cp.async.bulk.tensor",
                                                    "cp.async.bulk"},
                           {"async"}, "constructed_sync", n, i->string_);
        }
    };

    inst_handlers_["cp.async.wait_all"] = [this](const Instruction* i) {
        inst_handlers_.at("cp.async.commit_group")(i);

        Instruction w(*i);
        w.operands_["N"] = {"0"};
        inst_handlers_.at("cp.async.wait_group")(&w);
    };

    inst_handlers_["fence{.sem}.scope"] = [this](const Instruction* i) {
        // The default is acq_rel
        MemoryModelModifiers m;
        m.sem_ = "acq_rel";
        m.populateWithDefaults(i);

        fence(i, inst_name_, m, inst_name_);
    };

    inst_handlers_["fence.acquire.sync_restrict.cluster"] =
        [this](const Instruction* i) {
            std::string sr = i->modifiers_.at("sync_restrict");
            std::string msg = instrFailMsg(
                i,
                "fence.acquire.sync_restrict requires "
                "sync_restrict::shared::cluster",
                "sync_restrict::shared::cluster", sr,
                "Use fence.acquire.sync_restrict::shared::cluster.cluster");
            ASSERT_MSG(sr == "sync_restrict::shared::cluster", msg);

            MemoryModelModifiers m;
            m.sem_ = "acquire";
            m.scope_ = "cluster";
            m.proxy_ = "generic";
            addNode(i, inst_name_, "DataSyncRestrictFence", m, inst_name_, "",
                    false);
            addStateSpaceRange(inst_name_, "shared::cluster");
            addEdge("from_proxy", inst_name_, "GenericProxy");
            addEdge("to_proxy", inst_name_, "GenericProxy");
            updateProgramOrder({inst_name_});
        };

    inst_handlers_["fence.release.sync_restrict.cluster"] =
        [this](const Instruction* i) {
            std::string sr = i->modifiers_.at("sync_restrict");
            std::string msg = instrFailMsg(
                i,
                "fence.release.sync_restrict requires "
                "sync_restrict::shared::cta",
                "sync_restrict::shared::cta", sr,
                "Use fence.release.sync_restrict::shared::cta.cluster");
            ASSERT_MSG(sr == "sync_restrict::shared::cta", msg);

            MemoryModelModifiers m;
            m.sem_ = "release";
            m.scope_ = "cluster";
            m.proxy_ = "generic";
            addNode(i, inst_name_, "DataSyncRestrictFence", m, inst_name_, "",
                    false);
            addStateSpaceRange(inst_name_, "shared::cta");
            addEdge("from_proxy", inst_name_, "GenericProxy");
            addEdge("to_proxy", inst_name_, "GenericProxy");
            updateProgramOrder({inst_name_});
        };

    inst_handlers_["fence.proxy.proxykind{.ss}"] = [this](
                                                       const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        checkExperimentalProxy(i, m.proxy_);

        std::string proxykind = i->modifiers_.at("proxykind");
        proxyFence(inst_name_, proxykind, "thread", "both", "", i->string_, i);
    };

    inst_handlers_
        ["fence.proxy.to_proxykind::from_proxykind.acquire.scope  [addr], "
         "size"] = [this](const Instruction* i) {
            inst_handlers_
                ["fence.proxy.to_proxykind::from_proxykind.acquire.scope"](i);
        };

    inst_handlers_["fence.proxy.to_proxykind::from_proxykind.acquire.scope"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            std::string pair = i->modifiers_.at("to_proxykind::from_proxykind");
            bool experimental_proxy_pair = pair != "tensormap::generic";
            if (experimental_proxy_pair) {
                std::string msg = instrFailMsg(
                    i, "fence.proxy." + pair + " is experimental",
                    "when --experimental is not set, "
                    "fence.proxy.tensormap::generic",
                    "flag is not set and the proxy pair is " + pair,
                    "change your program, or re-run NVLitmus with "
                    "--experimental");
                ASSERT_MSG(experimental_, msg);
            }

            std::string proxykinds =
                i->modifiers_.at("to_proxykind::from_proxykind");
            auto colon = proxykinds.find(':');
            std::string msg = instrFailMsg(
                i, ": is not a character in instruction string",
                "fence.proxy.from::to proxies separated by ::", i->string_,
                "fix the instruction string to match the syntax in the PTX "
                "ISA");
            ASSERT_MSG(colon != std::string::npos, msg);
            std::string to_proxykind = proxykinds.substr(0, colon);
            std::string from_proxykind = proxykinds.substr(colon + 2);

            m.proxy_ = to_proxykind;

            if (i->operands_.find("addr") != i->operands_.end()) {
                addNode(i, inst_name_, "DataSyncRestrictFence", m, inst_name_,
                        i->string_);
                z3::expr addr = addressOperandContents(
                    i, "addr", spaceAddressSizeBits("generic"));
                addGenericAddress(inst_name_, addr);
                // The only supported value for the size operand is 128 Bytes,
                // which must be a constant integer literal implicitly sized arg
                z3::expr size = operandContents(i, "size", 32, true);
                std::string msg = instrFailMsg(
                    i, "fence.proxy.proxykind size must be 128 byte literal",
                    "128", std::to_string(size.simplify().get_numeral_uint64()),
                    "Use 128");
                bool is_128_literal =
                    (size == ctx().bv_val(128, 32)).simplify().is_true();
                ASSERT_MSG(is_128_literal, msg);
                addAttr("num_bytes", inst_name_,
                        ctx().bv_val(128, spaceAddressSizeBits("generic")));
            } else {
                std::string msg = instrFailMsg(
                    i,
                    "fence.proxy." + pair +
                        ".acquire without [addr], size "
                        "is experimental",
                    "when --experimental is not set, fence.proxy." + pair +
                        ".acquire with [addr], 128",
                    "flag is not set and the fence has no [addr], size",
                    "add [addr], 128, or re-run NVLitmus with --experimental");
                ASSERT_MSG(experimental_, msg);
                addNode(i, inst_name_, "PlainFence", m, inst_name_, i->string_);
            }

            addEdge("from_proxy", inst_name_, proxyName(from_proxykind, i));
            addEdge("to_proxy", inst_name_, proxyName(to_proxykind, i));
        };

    inst_handlers_["fence.proxy.to_proxykind::from_proxykind.release.scope"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            std::string pair = i->modifiers_.at("to_proxykind::from_proxykind");
            bool experimental_proxy_pair = pair != "tensormap::generic";
            if (experimental_proxy_pair) {
                std::string msg = instrFailMsg(
                    i, "fence.proxy." + pair + " is experimental",
                    "when --experimental is not set, "
                    "fence.proxy.tensormap::generic",
                    "flag is not set and the proxy pair is " + pair,
                    "change your program, or re-run NVLitmus with "
                    "--experimental");
                ASSERT_MSG(experimental_, msg);
            }

            std::string proxykinds =
                i->modifiers_.at("to_proxykind::from_proxykind");
            auto colon = proxykinds.find(':');
            std::string msg = instrFailMsg(
                i, ": is not a character in instruction string",
                "fence.proxy.from::to proxies separated by ::", i->string_,
                "fix the instruction string to match the syntax in the PTX "
                "ISA");
            ASSERT_MSG(colon != std::string::npos, msg);
            std::string to_proxykind = proxykinds.substr(0, colon);
            std::string from_proxykind = proxykinds.substr(colon + 2);

            m.proxy_ = from_proxykind;

            addNode(i, inst_name_, "PlainFence", m, inst_name_, i->string_);
            addEdge("from_proxy", inst_name_, proxyName(from_proxykind, i));
            addEdge("to_proxy", inst_name_, proxyName(to_proxykind, i));
        };

    inst_handlers_
        ["fence.proxy.async::generic.acquire.sync_restrict::shared::cluster."
         "cluster"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            m.proxy_ = "async";

            addNode(i, inst_name_, "DataSyncRestrictFence", m, inst_name_,
                    i->string_);
            addStateSpaceRange(inst_name_, "shared::cluster");
            addEdge("from_proxy", inst_name_,
                    ptam_->proxy_names_.at("generic"));
            addEdge("to_proxy", inst_name_, ptam_->proxy_names_.at("async"));
        };

    inst_handlers_
        ["fence.proxy.async::generic.release.sync_restrict::shared::cta."
         "cluster"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            m.proxy_ = "generic";

            addNode(i, inst_name_, "DataSyncRestrictFence", m, inst_name_,
                    i->string_);
            addStateSpaceRange(inst_name_, "shared::cta");
            addEdge("from_proxy", inst_name_,
                    ptam_->proxy_names_.at("generic"));
            addEdge("to_proxy", inst_name_, ptam_->proxy_names_.at("async"));
        };

    // tensormap.replace sets one field of the tensor-map at [addr]. From the
    // memory model perspective, it is a weak memory operation on the whole
    // 1024-bit object; it is modelled as a weak read of the object and a weak
    // write of the updated object.
    auto tensormap_replace = [this](const Instruction* i,
                                    const std::string& field_name) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        const std::string type = i->modifiers_.at("type");

        const bool wide_field =
            field_name == "global_address" || field_name == "global_stride";
        bool type_check = (type == "b64") == wide_field;
        ASSERT_MSG(
            type_check,
            instrFailMsg(
                i,
                "tensormap.replace type modifier must be b64 "
                "when field is global_address or "
                "global_stride, else type must be b32",
                std::string("type == ") + (wide_field ? "'b64'" : "'b32'") +
                    " for field " + quote(field_name),
                "type == " + quote(type) + " for field " + quote(field_name),
                std::string("Use .") + (wide_field ? "b64" : "b32") +
                    " for field " + quote(field_name)));

        std::optional<Tensormap::Field> field =
            Tensormap::fieldByName(field_name);
        bool implemented_field = field.has_value();
        ASSERT_MSG(implemented_field,
                   instrFailMsg(i,
                                "tensormap.replace field modifier " +
                                    quote(field_name) + " is unimplemented",
                                "field is global_address, rank, elemtype, "
                                "global_dim, box_dim, or element_stride",
                                "field is " + quote(field_name),
                                "Use a supported field"));

        // A constant as an unsigned decimal, for error messages.
        auto show = [](const z3::expr& e) {
            std::string s;
            return e.simplify().is_numeral(s) ? s : toShortString(e);
        };

        if (i->operands_.count("ord")) {
            z3::expr ord = operandContents(i, "ord", 32);
            bool dimension_zero =
                (ord == ctx().bv_val(0, 32)).simplify().is_true();
            ASSERT_MSG(dimension_zero,
                       instrFailMsg(i,
                                    "tensormap.replace ord > 0 is "
                                    "unimplemented",
                                    "ord is 0", "ord is " + show(ord),
                                    "Use ord 0 (only 1-D tensors are "
                                    "implemented)"));
        }

        if (*field == Tensormap::Field::GlobalAddress) {
            const std::string& operand = i->operands_.at("new_val").name_;
            auto object = program()->objects_.find(operand);
            bool global_variable = object == program()->objects_.end() ||
                                   object->second.space_ == "global";
            ASSERT_MSG(global_variable,
                       instrFailMsg(i,
                                    "tensormap.replace global_address must "
                                    "be the address of a .global variable",
                                    ".global variable",
                                    "." + object->second.space_ + " variable " +
                                        quote(operand),
                                    "Declare " + quote(operand) +
                                        " in .global; the tensor a tensormap "
                                        "describes is in global memory"));
        }

        z3::expr addr =
            addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
        z3::expr va = genericAddress(i, m.ss_, addr, "addr");
        z3::expr new_val =
            operandContents(i, "new_val", typeSizeBits(type), false,
                            *field == Tensormap::Field::GlobalAddress);

        // Whether new_val is a constant in [lo, hi].
        auto in_range = [&](uint64_t lo, uint64_t hi) {
            unsigned bits = new_val.get_sort().bv_size();
            return (z3::uge(new_val, ctx().bv_val(lo, bits)) &&
                    z3::ule(new_val, ctx().bv_val(hi, bits)))
                .simplify()
                .is_true();
        };
        switch (*field) {
        case Tensormap::Field::Rank: {
            bool rank_check = in_range(0, 4);
            ASSERT_MSG(rank_check,
                       instrFailMsg(i,
                                    "tensormap.replace rank field not in "
                                    "range [0, 4]",
                                    "rank is in [0, 4] (the number of "
                                    "dimensions minus one)",
                                    "rank is " + show(new_val),
                                    "Use 0 for a 1-D tensor"));
            bool one_d_tensor_only = in_range(0, 0);
            ASSERT_MSG(one_d_tensor_only,
                       instrFailMsg(i,
                                    "tensormap.replace rank > 0 is "
                                    "unimplemented",
                                    "rank is 0 (a 1-D tensor)",
                                    "rank is " + show(new_val), "Use rank 0"));
            break;
        }
        case Tensormap::Field::Elemtype: {
            const std::string range =
                "[0, " + std::to_string(Tensormap::NUM_ELEMTYPES - 1) + "]";
            bool valid_elemtype = in_range(0, Tensormap::NUM_ELEMTYPES - 1);
            ASSERT_MSG(valid_elemtype,
                       instrFailMsg(i,
                                    "tensormap.replace elemtype not in "
                                    "range " +
                                        range,
                                    "elemtype is in " + range,
                                    "elemtype is " + show(new_val),
                                    "Use an elemtype code in " + range));
            break;
        }
        case Tensormap::Field::ElementStride: {
            bool element_stride_is_one = in_range(1, 1);
            ASSERT_MSG(
                element_stride_is_one,
                instrFailMsg(i,
                             "tensormap.replace element_stride "
                             "other than 1 is unimplemented",
                             "element_stride is 1",
                             "element_stride is " + show(new_val), "Use 1"));
            break;
        }
        case Tensormap::Field::GlobalAddress:
        case Tensormap::Field::GlobalDim:
        case Tensormap::Field::BoxDim:
            break;
        }

        addNode(i, inst_name_ + "_r", "Read", {"weak", "thread", "generic"},
                inst_name_ + "_r", i->string_);
        addGenericAddress(inst_name_ + "_r", va);
        z3::expr descriptor =
            returnValue(i, inst_name_ + "_r", Tensormap::SIZE_BITS);
        addAttr("data", inst_name_ + "_r", descriptor);
        axiomaticModel()
            ->r("TensormapOp")
            .add(inst_name_ + "_r", inst_condition_);

        Tensormap d(descriptor);
        d.set(*field, new_val);

        addNode(i, inst_name_ + "_w", "Write", {"weak", "thread", "generic"},
                inst_name_ + "_r", i->string_);
        addGenericAddress(inst_name_ + "_w", va);
        addAttr("data", inst_name_ + "_w", d.contents_);
        axiomaticModel()
            ->r("TensormapOp")
            .add(inst_name_ + "_w", inst_condition_);
    };

    inst_handlers_
        ["tensormap.replace.tile.field1{.ss}.b1024.type [addr], new_val"] =
            [tensormap_replace](const Instruction* i) {
                tensormap_replace(i, i->modifiers_.at("field1"));
            };

    inst_handlers_
        ["tensormap.replace.tile.global_address{.ss}.b1024.type [addr], "
         "new_addr"] = [tensormap_replace](const Instruction* i) {
            Instruction adapted(*i);
            adapted.operands_["new_val"] = adapted.operands_.at("new_addr");
            tensormap_replace(&adapted, "global_address");
        };

    inst_handlers_
        ["tensormap.replace.tile.field2{.ss}.b1024.type [addr], ord, "
         "new_val"] = [tensormap_replace](const Instruction* i) {
            tensormap_replace(i, i->modifiers_.at("field2"));
        };

    inst_handlers_
        ["tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic."
         "release.scope.sync.aligned  [dst], [src], size"] =
            [this](const Instruction* i) {
                std::string from_ss = "shared::cta";
                std::string to_ss = "global";
                std::string to_proxy = "tensormap";
                std::string from_proxy = "generic";
                std::string scope = i->modifiers_.at("scope");

                z3::expr dst =
                    operandContents(i, "dst", spaceAddressSizeBits(to_ss));
                dst = genericAddress(i, to_ss, dst, "dst");
                z3::expr src =
                    operandContents(i, "src", spaceAddressSizeBits(from_ss));
                src = genericAddress(i, from_ss, src, "src");

                // The only supported value for the size operand is 128 Bytes,
                // which must be a constant integer literal implicitly sized arg
                z3::expr size = operandContents(i, "size", 32, true);
                std::string msg = instrFailMsg(
                    i, "tensormap.cp_fenceproxy size must be 128 byte literal",
                    "128", std::to_string(size.simplify().get_numeral_uint64()),
                    "Use 128");
                bool is_128_literal =
                    (size == ctx().bv_val(128, 32)).simplify().is_true();
                ASSERT_MSG(is_128_literal, msg);

                // Read descriptor from src
                addNode(i, inst_name_ + "_r", "Read",
                        {"weak", scope, from_proxy}, inst_name_ + "_r",
                        i->string_);
                addGenericAddress(inst_name_ + "_r", src);
                z3::expr r_tmp = returnValue(i, inst_name_ + "_r", 1024);
                addAttr("data", inst_name_ + "_r", r_tmp);

                // Write descriptor from src to dst
                addNode(i, inst_name_ + "_w", "Write",
                        {"weak", scope, "generic"}, inst_name_ + "_r",
                        i->string_);
                addGenericAddress(inst_name_ + "_w", dst);
                addAttr("data", inst_name_ + "_w", r_tmp);

                // proxy sync restrict fence on dst, 128 bytes
                addNode(i, inst_name_ + "_f", "DataSyncRestrictFence",
                        {"release", scope, from_proxy}, inst_name_ + "_r",
                        i->string_);
                addGenericAddress(inst_name_ + "_f", dst);
                addAttr("num_bytes", inst_name_ + "_f",
                        ctx().bv_val(128, spaceAddressSizeBits("generic")));
                addEdge("from_proxy", inst_name_ + "_f",
                        ptam_->proxy_names_.at(from_proxy));
                addEdge("to_proxy", inst_name_ + "_f",
                        ptam_->proxy_names_.at(to_proxy));
            };

    inst_handlers_["ld"] = [this](const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        checkExperimentalProxy(i, m.proxy_);
        auto proxykind = i->modifiers_.find("proxykind");
        bool proxy_qualifier = proxykind != i->modifiers_.end() &&
                               proxykind->second.rfind("proxy::", 0) == 0;
        if (proxy_qualifier) {
            std::string msg = instrFailMsg(
                i, i->opcode_ + "." + proxykind->second + " is experimental",
                "when --experimental is not set, " + i->opcode_ +
                    " without a proxy qualifier",
                "flag is not set and the instruction has ." + proxykind->second,
                "change your program, or re-run NVLitmus with --experimental");
            ASSERT_MSG(experimental_, msg);
        }
        checkExperimentalType(i);

        if (m.ss_ == "param") {
            const Operand& a_op = i->operands_.at("a");
            unsigned elem_bits = returnSizeBits(i);
            const std::string& dst_name = i->operands_.at("d").name_;
            unsigned vec_n = vectorWidth(i);
            if (vec_n > 1 || dst_name.find(',') != std::string::npos) {
                // each field reads the next element-sized slot along
                auto parts = vectorDestFields(dst_name, vec_n);
                z3::expr first = paramValue(i, a_op, elem_bits);
                for (size_t k = 0; k < parts.size(); ++k) {
                    Operand elem = a_op;
                    elem.offset_ = a_op.offset_ + (int)(k * elem_bits / 8);
                    assign(
                        parts[k],
                        extendToRegister(
                            i, parts[k],
                            (k == 0) ? first : paramValue(i, elem, elem_bits)));
                }
                if (dst_name.find(',') == std::string::npos) {
                    assign(dst_name, first);
                }
                return;
            }
            assign(i, "d", paramValue(i, a_op, elem_bits));
            return;
        }

        z3::expr a =
            addressOperandContents(i, "a", spaceAddressSizeBits(m.ss_));
        z3::expr va = genericAddress(i, m.ss_, a, "a");

        const std::string& dst_name = i->operands_.at("d").name_;
        bool is_brace = dst_name.find(',') != std::string::npos;
        unsigned vec_n = 0;
        auto vec_it = i->modifiers_.find("vec");
        if (vec_it != i->modifiers_.end()) {
            if (vec_it->second == "v2")
                vec_n = 2;
            else if (vec_it->second == "v4")
                vec_n = 4;
        }
        if (is_brace || vec_n > 1) {
            auto parts = vectorDestFields(dst_name, vec_n);
            unsigned elem_bits = returnSizeBits(i);
            unsigned elem_bytes = elem_bits / 8;
            unsigned addr_bits = spaceAddressSizeBits("generic");
            MemoryModelModifiers sub_m = m;
            if (sub_m.sem_ == "acquire") sub_m.sem_ = "relaxed";
            z3::expr first_data = ctx().bv_val(0, elem_bits);
            for (size_t k = 0; k < parts.size(); ++k) {
                std::string sub = inst_name_ + "_e" + std::to_string(k);
                addNode(i, sub, "Read", sub_m, sub, i->string_);
                z3::expr sub_va =
                    (k == 0)
                        ? va
                        : (va + ctx().bv_val((int)(k * elem_bytes), addr_bits));
                addGenericAddress(sub, sub_va);
                z3::expr sub_data = returnValue(i, sub, elem_bits);
                addAttr("data", sub, sub_data);
                assign(parts[k], extendToRegister(i, parts[k], sub_data));
                if (k == 0) first_data = sub_data;
            }
            if (!is_brace) {
                assign(dst_name, first_data);
            }
            if (m.sem_ == "acquire") {
                fence(i, inst_name_ + "_acq", m, inst_name_, "", va);
            }
            return;
        }

        if (m.sem_ == "acquire") {
            m.sem_ = "relaxed";
            addNode(i, inst_name_, "Read", m, inst_name_, i->string_);
            m.sem_ = "acquire";
            fence(i, inst_name_ + "_acq", m, inst_name_, "", va);
        } else {
            addNode(i, inst_name_, "Read", m, inst_name_, i->string_);
        }

        addGenericAddress(inst_name_, va);

        z3::expr d = returnValue(i);
        addAttr("data", inst_name_, d);
        assign(i, "d", d);
    };

    // Maps address a into CTA b: shared with .shared::cluster, else generic.
    inst_handlers_["mapa"] = [this](const Instruction* i) {
        std::string type = i->modifiers_.at("type");
        std::string msg =
            instrFailMsg(i, "Unsupported mapa type", "type is u32 or u64",
                         "type is " + quote(type), "Use supported type");
        ASSERT_MSG(type == "u32" || type == "u64", msg);
        unsigned bits = typeSizeBits(type);
        z3::expr b = addressOperandContents(i, "b", 32);

        if (!i->modifiers_.at("space").empty()) {
            z3::expr a =
                operandContents(i, "a", spaceAddressSizeBits("shared"));
            const std::string& name = i->operands_.at("a").name_;
            // A declared variable is in the executing CTA's window.
            std::optional<z3::expr> a_cta;
            if (isObject(name) && regs_.find(name) == regs_.end()) {
                a_cta = ctaRank();
            }
            z3::expr d = program_to_model_->amap_->mapa(a, b, a_cta);
            assign(i, "d", z3::zext(d, bits - d.get_sort().bv_size()));
        } else {
            z3::expr a = operandContents(i, "a");
            a = z3::zext(
                a, spaceAddressSizeBits("generic") - a.get_sort().bv_size());
            z3::expr a_s = program_to_model_->amap_->fromGeneric(
                "shared", a, positionInfo(i));
            z3::expr d = program_to_model_->amap_->toGeneric(
                "shared", program_to_model_->amap_->mapa(a_s, b));
            assign(i, "d", d.extract(bits - 1, 0));
        }
    };

    inst_handlers_["mbarrier.init{.ss}.b64 [addr], count"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr count = operandContents(i, "count", 32);
            program_to_model_->solver_->addFact(
                z3::implies(inst_condition_, count != ctx().bv_val(0, 32)),
                positionInfo(i) + ": init count should not be 0");

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            addNode(i, inst_name_, "Write", {"weak", "thread", "generic"},
                    inst_name_, i->string_);
            addToExisting("InitWrite", inst_name_, inst_condition_);
            axiomaticModel()->r("MBarrierOp").add(inst_name_, inst_condition_);
            addGenericAddress(inst_name_, va);

            const std::string& addr_name = i->operands_.at("addr").name_;
            auto obj_it = program_to_model_->program_->objects_.find(addr_name);
            if (obj_it != program_to_model_->program_->objects_.end() &&
                obj_it->second.type_ == "mbarrier.b64" &&
                !obj_it->second.initial_value_.empty()) {
                addToExisting("init_on_declared_mb", inst_name_,
                              inst_condition_);
                axiomaticModel()->declared_mb_decl_lines_[inst_name_] =
                    obj_it->second.line_;
            }

            auto b = TransactionBarrier::init(count);
            addAttr("data", inst_name_, b.contents_);
            addToExisting("MBarrierUndefined", inst_name_,
                          inst_condition_ && b.undefined_);
        };

    inst_handlers_["mbarrier.inval{.ss}.b64 [addr]"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            addNode(i, inst_name_, "Write", {"weak", "thread", "generic"},
                    inst_name_, i->string_);
            addToExisting("InvalWrite", inst_name_, inst_condition_);
            addGenericAddress(inst_name_, va);
            axiomaticModel()->r("MBarrierOp").add(inst_name_, inst_condition_);
            addAttr("data", inst_name_, ctx().bv_val(0, 64));
        };

    inst_handlers_
        ["mbarrier.arrive{.sem}{.scope}{.ss}.b64           state, [addr]{, "
         "count}"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);
            std::string msg =
                instrFailMsg(i, "Incorrect state space modifier",
                             "state space is " + quote("shared{::cta}") +
                                 " or " + quote("generic"),
                             "state space is " + quote(m.ss_),
                             "use .shared{::cta} or a generic address");
            ASSERT_MSG(m.ss_ == "shared" || m.ss_ == "shared::cta" ||
                           m.ss_ == "generic",
                       msg);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr count(ctx());
            if (i->operands_.at("count").name_.empty()) {
                count = ctx().bv_val(1, 32);
            } else {
                count = operandContents(i, "count", 32);
            }

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            if (m.sem_.empty()) {
                m.sem_ = "release";
            }
            if (m.scope_.empty()) {
                m.scope_ = "cta";
            }
            m.proxy_ = "generic";

            atom(i, inst_name_, "", m, va, "mbarrier_arrive", count, "state");
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_w", inst_condition_);
        };

    inst_handlers_
        ["mbarrier.arrive{.sem}{.scope}{.ss}.b64         _, "
         "[addr] {,count}"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr count(ctx());
            if (i->operands_.at("count").name_.empty()) {
                count = ctx().bv_val(1, 32);
            } else {
                count = operandContents(i, "count", 32);
            }

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            if (m.sem_.empty()) {
                m.sem_ = "release";
            }
            if (m.scope_.empty()) {
                m.scope_ = "cta";
            }
            m.proxy_ = "generic";

            atom(i, inst_name_, "", m, va, "mbarrier_arrive", count, "");
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_w", inst_condition_);
        };

    inst_handlers_
        ["mbarrier.arrive.expect_tx{.sem}{.scope}{.ss}.b64 state, [addr], "
         "txCount"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr txCount = operandContents(i, "txCount", 32);

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            if (m.sem_.empty()) {
                m.sem_ = "release";
            }
            if (m.scope_.empty()) {
                m.scope_ = "cta";
            }
            m.proxy_ = "generic";

            atom(i, inst_name_, "", m, va, "mbarrier_arrive_expect_tx", txCount,
                 "state");
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_w", inst_condition_);
        };

    inst_handlers_
        ["mbarrier.arrive.expect_tx{.sem}{.scope}{.ss}.b64   _, "
         "[addr], txCount"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr txCount = operandContents(i, "txCount", 32);

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            if (m.sem_.empty()) {
                m.sem_ = "release";
            }
            if (m.scope_.empty()) {
                m.scope_ = "cta";
            }
            m.proxy_ = "generic";

            atom(i, inst_name_, "", m, va, "mbarrier_arrive_expect_tx", txCount,
                 "");
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_w", inst_condition_);
        };

    inst_handlers_[
        R"(mbarrier.try_wait.parity{.sem}{.scope}{.ss}.type  waitComplete, [addr], phaseParity
                                                               {, suspendTimeHint})"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr state = operandContents(i, "phaseParity");

            bool phase_check =
                (state >= ctx().bv_val(0, 64) && state < ctx().bv_val(2, 64))
                    .simplify()
                    .is_true();
            std::string msg = instrFailMsg(
                i, "try_wait.parity phaseParity arg is not in 0 or 1",
                "Arg is 0 or 1",
                "Arg is " + quote(i->operands_.at("phaseParity").name_),
                "Ensure arg is "
                "0 or 1");
            ASSERT_MSG(phase_check, msg);

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            if (m.sem_.empty()) {
                m.sem_ = "acquire";
            }
            if (m.scope_.empty()) {
                m.scope_ = "cta";
            }
            m.proxy_ = "generic";

            if (m.sem_ == "acquire") {
                m.sem_ = "relaxed";
                addNode(i, inst_name_, "Read", m, inst_name_, i->string_);
                m.sem_ = "acquire";
                fence(i, inst_name_ + "_acq", m, inst_name_, "", va);
            } else {
                addNode(i, inst_name_, "Read", m, inst_name_, i->string_);
            }
            axiomaticModel()->r("MBarrierOp").add(inst_name_, inst_condition_);

            addGenericAddress(inst_name_, va);

            z3::expr d = returnValue(i);
            addAttr("data", inst_name_, d);

            TransactionBarrier bar(d);

            static bool wait_always_succeeds =
                getenv("NVLITMUS_MBARRIER_WAIT") != nullptr;
            if (wait_always_succeeds) {
                WARNING(
                    "assuming try_wait always succeeds!\n"
                    "Unset NVLITMUS_MBARRIER_WAIT env var to disable.");
                assign(i, "waitComplete", ctx().bool_val(true));
            } else {
                assign(i, "waitComplete", bar.completed(state));
            }
        };

    inst_handlers_[
        R"(mbarrier.try_wait{.sem}{.scope}{.ss}.type         waitComplete, [addr], state
                                                               {, suspendTimeHint})"] =
        [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "addr", spaceAddressSizeBits(m.ss_));
            z3::expr state = operandContents(i, "state");

            z3::expr va = genericAddress(i, m.ss_, a, "addr");

            if (m.sem_.empty()) {
                m.sem_ = "acquire";
            }
            if (m.scope_.empty()) {
                m.scope_ = "cta";
            }
            m.proxy_ = "generic";

            if (m.sem_ == "acquire") {
                m.sem_ = "relaxed";
                addNode(i, inst_name_, "Read", m, inst_name_, i->string_);
                m.sem_ = "acquire";
                fence(i, inst_name_ + "_acq", m, inst_name_, "", va);
            } else {
                addNode(i, inst_name_, "Read", m, inst_name_, i->string_);
            }
            axiomaticModel()->r("MBarrierOp").add(inst_name_, inst_condition_);

            addGenericAddress(inst_name_, va);

            z3::expr d = returnValue(i);
            addAttr("data", inst_name_, d);

            TransactionBarrier bar(d);

            static bool wait_always_succeeds =
                getenv("NVLITMUS_MBARRIER_WAIT") != nullptr;
            if (wait_always_succeeds) {
                WARNING(
                    "assuming try_wait always succeeds!\n"
                    "Unset NVLITMUS_MBARRIER_WAIT env var to disable.");
                assign(i, "waitComplete", ctx().bool_val(true));
            } else {
                assign(i, "waitComplete", bar.completed(state));
            }
        };

    inst_handlers_["membar"] = [this](const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        checkExperimentalProxy(i, m.proxy_);

        Instruction f(*i);

        // Convert into equivalent fence

        f.opcode_ = "fence";
        f.modifiers_.insert({"sem", "sc"});
        std::string level = i->modifiers_.at("level");
        if (level == "gl") {
            f.modifiers_.insert({"scope", "gpu"});
        } else {
            f.modifiers_.insert({"scope", level});
        }
        f.modifiers_.erase("level");

        f.form_ = InstructionForm::forms_.at("fence{.sem}.scope");
        inst_handlers_.at(f.form_->string_)(&f);
    };

    inst_handlers_["st"] = [this](const Instruction* i) {
        MemoryModelModifiers m;
        m.populateWithDefaults(i);
        checkExperimentalProxy(i, m.proxy_);
        auto proxykind = i->modifiers_.find("proxykind");
        bool proxy_qualifier = proxykind != i->modifiers_.end() &&
                               proxykind->second.rfind("proxy::", 0) == 0;
        if (proxy_qualifier) {
            std::string msg = instrFailMsg(
                i, i->opcode_ + "." + proxykind->second + " is experimental",
                "when --experimental is not set, " + i->opcode_ +
                    " without a proxy qualifier",
                "flag is not set and the instruction has ." + proxykind->second,
                "change your program, or re-run NVLitmus with --experimental");
            ASSERT_MSG(experimental_, msg);
        }
        checkExperimentalType(i);

        z3::expr b = operandContents(i, "b");
        if (m.ss_ == "param") {
            const Operand& a_op = i->operands_.at("a");
            // an input parameter is read-only; only the .param variables
            // declared in this function may be written
            bool is_input_param =
                grid_->params_.find(a_op.name_) != grid_->params_.end();
            ASSERT_MSG(
                !is_input_param,
                instrFailMsg(i, "Write to input parameter " + quote(a_op.name_),
                             "a .param variable declared in this function for "
                             "passing call arguments",
                             quote(a_op.name_) +
                                 " is an input parameter, which is read-only",
                             "Read it with ld.param instead"));
            assignParam(a_op.name_, a_op.offset_, b, i);
            return;
        }

        const std::string address_operand =
            i->operands_.count("mmio_addr") ? "mmio_addr" : "a";
        z3::expr a = addressOperandContents(i, address_operand,
                                            spaceAddressSizeBits(m.ss_));
        z3::expr va = genericAddress(i, m.ss_, a, address_operand);

        if (m.sem_ == "release") {
            fence(i, inst_name_ + "_rel", m, inst_name_, i->string_, va);
            m.sem_ = "relaxed";
        }
        addNode(i, inst_name_, "Write", m, inst_name_, i->string_);

        addGenericAddress(inst_name_, va);
        addAttr("data", inst_name_, b);
    };

    inst_handlers_
        ["st.async{.sem}{.scope}{.ss}{.completion_mechanism}{.vec}"
         ".type "
         "[a], b, "
         "[mbar]"] = [this](const Instruction* i) {
            MemoryModelModifiers m;
            m.populateWithDefaults(i);

            z3::expr a =
                addressOperandContents(i, "a", spaceAddressSizeBits(m.ss_));
            z3::expr va = genericAddress(i, m.ss_, a, "a");

            z3::expr b = operandContents(i, "b");

            bool strong =
                (!m.sem_.empty() && m.sem_ != "weak") || !m.scope_.empty();

            std::string ss_msg = instrFailMsg(
                i, "st.async with an mbarrier cannot use the global ss",
                "st.async with an mbarrier uses the shared::cluster ss",
                "ss is global", "Use .shared::cluster");
            ASSERT_MSG(m.ss_ != "global", ss_msg);

            forkAsyncThreadInCTA(i);

            if (strong) {
                std::string msg =
                    instrFailMsg(i, "strong st.async is experimental",
                                 "when --experimental is not set, st.async "
                                 "with no, or 'weak' "
                                 "modifier",
                                 "flag is not set and st.async is strong",
                                 "change your program, or re-run NVLitmus with "
                                 "--experimental");
                ASSERT_MSG(experimental_, msg);
                msg = instrFailMsg(
                    i, "strong st.async scope modifier not set",
                    "for strong async ops the scope modifier must be set",
                    "modifier is not set", "Add scope modifier");
                ASSERT_MSG(!m.scope_.empty(), msg);
                msg = instrFailMsg(
                    i, "strong st.async sem modifier not set",
                    "for strong async ops the sem modifier must be set",
                    "sem modifier not set", "Add sem modifier");
                ASSERT_MSG(!m.sem_.empty() && m.sem_ != "weak", msg);
                addNode(i, inst_name_ + "_w", "Write",
                        {m.sem_, m.scope_, "generic"}, inst_name_ + "_l");
            } else {
                auto cm = i->modifiers_.find("completion_mechanism");
                bool has_cm = cm != i->modifiers_.end() && !cm->second.empty();
                std::string msg = instrFailMsg(
                    i,
                    "weak st.async without a completion mechanism is "
                    "experimental",
                    "when --experimental is not set, st.async with "
                    ".mbarrier::complete_tx::bytes",
                    "flag is not set and st.async has no completion mechanism",
                    "add .mbarrier::complete_tx::bytes, or re-run NVLitmus "
                    "with --experimental");
                ASSERT_MSG(experimental_ || has_cm, msg);
                addNode(i, inst_name_ + "_w", "Write",
                        {"weak", "thread", "generic"}, inst_name_ + "_l");
            }
            addGenericAddress(inst_name_ + "_w", va);
            addAttr("data", inst_name_ + "_w", b);

            asyncOpFence(i, inst_name_ + "_rel", "cluster", "generic",
                         inst_name_ + "_l");

            z3::expr mbar =
                operandContents(i, "mbar", spaceAddressSizeBits(m.ss_));
            mbar = genericAddress(i, m.ss_, mbar, "mbar");

            unsigned size = typeSizeBytes(i->modifiers_.at("type"));
            atom(i, inst_name_ + "_mb", inst_name_ + "_l",
                 {"relaxed", "cluster", "generic"}, mbar,
                 "mbarrier_complete_tx", ctx().bv_val(size, 32), "", true);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_mb_r", inst_condition_);
            axiomaticModel()
                ->r("MBarrierOp")
                .add(inst_name_ + "_mb_w", inst_condition_);

            finishAsyncThread(i, "", false);
        };

    inst_handlers_["wgmma.commit_group.sync.aligned"] =
        [this](const Instruction* i) { commitAsyncOps("wgmma"); };

    inst_handlers_["wgmma.wait_group.sync.aligned N"] =
        [this](const Instruction* i) {
            unsigned n = pendingGroupCount(i);
            waitOnAsyncOps(i, "wgmma", {"async"}, "constructed_sync", n,
                           i->string_);
        };
}

}  // namespace ptx
}  // namespace rubigi
