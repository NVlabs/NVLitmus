<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SimplePTX Syntax Reference

A tour of the SimplePTX (`.sptx`) input format.

SimplePTX is PTX written in a form that's convenient for nvlitmus, plus the litmus-test syntax below. The features listed in [experimental features](experimental.md), such as `.b1024` declarations, are not PTX and need `--experimental`.

## Grammar

EBNF syntax: `{ X }` is zero or more `X`, `[ X ]` is an optional `X`, `(X | Y)` groups alternatives, _italics_ are nonterminals, and ``` `…` ``` are terminals.

| Nonterminal       |     | Production                                                                                       |
|:------------------|:---:|:-------------------------------------------------------------------------------------------------|
| _test_            | ::= | { _decl_ } { _thread_function_ } { _post_assertion_ }                                            |
| _decl_            | ::= | _location_decl_ \| _register_decl_ \| _barrier_decl_                                             |
| _location_decl_   | ::= | _state_space_ `.` _int_type_ _id_ [ { `=` _id_ } `=` _int_ ] `;`                                 |
|                   | \|  | _state_space_ `.` _fp_type_ _id_ [ { `=` _id_ } `=` _fp_ ] `;`                                   |
| _register_decl_   | ::= | `.reg` `.` _int_type_ _thread_reg_ { `=` _thread_reg_ } `=` _int_ `;`                            |
|                   | \|  | `.reg` `.` _fp_type_ _thread_reg_ { `=` _thread_reg_ } `=` _fp_ `;`                              |
| _barrier_decl_    | ::= | _mbarrier_decl_ \| _tensormap_decl_                                                              |
| _mbarrier_decl_   | ::= | _shared_ `.mbarrier.b64` _id_ `=` `(` _field_ { `,` _field_ } `)` `;`                            |
| _tensormap_decl_  | ::= | _tma_space_ `.tma.b1024` _id_ `=` `(` _tma_field_ { `,` _tma_field_ } `)` `;`                    |
| _state_space_     | ::= | `.global` \| `.shared` \| `.shared::cta`                                                        |
| _shared_          | ::= | `.shared` \| `.shared::cta`                                                                      |
| _tma_space_       | ::= | `.global` \| `.shared::cta`                                                                      |
| _thread_reg_      | ::= | _thread_name_ `:` _id_                                                                           |
| _thread_name_     | ::= | `d` _int_ [ `_s` _int_ \| `_c` _int_ \| `_g` _int_ `_c` _int_ ] `_b` _int_ `_t` _int_ \| `g` _int_ `_b` _int_ `_t` _int_ |
| _field_           | ::= | ( `expectedCount` \| `arriveCount` \| `phase` \| `txCount` ) `=` _int_                           |
| _tma_field_       | ::= | _tma_vaddr_field_ \| _tma_elemtype_field_ \| _tma_int_field_                                     |
| _tma_vaddr_field_ | ::= | `global_address` `=` _id_                                                                        |
| _tma_elemtype_field_ | ::= | `elemtype` `=` ( _int_ \| [ `.` ] _id_ )                                                     |
| _tma_int_field_   | ::= | ( `rank` \| `global_dim` \| `box_dim` \| `element_stride` ) `=` _int_                           |
| _thread_function_ | ::= | _thread_name_ [ `(` `)` ] `{` { _statement_ } `}`                                                |
| _statement_       | ::= | [ _id_ `:` ] ( _ptx_instruction_ `;` \| _while_macro_ \| _inline_check_ \| _macro_check_ )       |
| _while_macro_     | ::= | `while` `(` _load_instruction_ `;` _cmpop_ _int_ `)` `;`                                     |
| _macro_check_     | ::= | _check_ `.` _cmpop_ `.` _type_ _operand_ `,` ( _int_ \| _fp_ \| _operand_ ) `;`                      |
| _inline_check_    | ::= | _check_ `(` _load_instruction_ `;` _cmpop_ ( _int_ \| _fp_ ) { \| ( _int_ \| _fp_ ) } `)` `;`                            |
| _check_           | ::= | `assert` \| `assume` \| `permit`                                                                 |
| _operand_         | ::= | _id_                                                                                             |
| _post_assertion_  | ::= | ( `allow` \| `forbid` ) `(` _bool_expr_ `)`                                                      |
| _bool_expr_       | ::= | _cmp_expr_ { ( `&&` \| <code>&#124;&#124;</code> ) _cmp_expr_ }                                  |
| _cmp_expr_        | ::= | _operand_ _cmpop_ ( _operand_ \| _int_ \| _fp_ )                                                     |
| _cmpop_           | ::= | `==` \| `!=` \| `<` \| `<=` \| `>` \| `>=`                                                       |
| _id_              | ::= | ( `a`–`z` \| `A`–`Z` \| `_` ) { `a`–`z` \| `A`–`Z` \| `0`–`9` \| `_` }                           |
| _int_             | ::= | _digit_ { _digit_ } \| `0x` _hex_digit_ { _hex_digit_ }                                          |
| _digit_           | ::= | `0` \| `1` \| `2` \| `3` \| `4` \| `5` \| `6` \| `7` \| `8` \| `9`                               |
| _hex_digit_       | ::= | _digit_ \| `a` \| `b` \| `c` \| `d` \| `e` \| `f` \| `A` \| `B` \| `C` \| `D` \| `E` \| `F`      |
| _type_            | ::= | _int_type_ \| _fp_type_                                                                          |
| _int_type_        | ::= | ( `b` \| `s` \| `u` ) ( `8` \| `16` \| `32` \| `64` ) \| `b1024` \| `pred`                       |
| _fp_type_         | ::= | `f16` \| `bf16` \| `f32` \| `f64` \| `e4m3` \| `e5m2` \| `f16x2` \| `bf16x2`                     |
| _fp_              | ::= | [ `-` ] _digit_ { _digit_ } ( `.` { _digit_ } [ _exp_ ] \| _exp_ )                               |
|                   | \|  | ( `0f` \| `0F` ) _hex_digit_×8                                                                   |
|                   | \|  | ( `0d` \| `0D` ) _hex_digit_×16                                                                  |
| _exp_             | ::= | ( `e` \| `E` ) [ `+` \| `-` ] _digit_ { _digit_ }                                                |
| _ptx_instruction_ | ::= | any instruction in the PTX ISA                                                                   |
| _load_instruction_ | ::= | any `ld.*` instruction in the PTX ISA                                                           |

Each section below expands one production with examples.

## File structure

A SimplePTX test is, in order:

1. **Initial-state declarations** — `.global`, `.shared`, `.reg`, `.mbarrier.b64` lines.
2. **Thread functions** — one block per thread, named by grid coordinates.
3. **Optional assertions** — zero or more `allow(...)` / `forbid(...)` lines, outside any thread.

These three components broadly describe a _litmus test_.

An example:

```nvlitmus
// Message Passing Example

// Initially
.global .u32 data = flag = 0;

// Producer, 'device 0, block 0, thread 0'
d0_b0_t0 {
    st.weak.u32 [data], 1;
    st.release.gpu.u32 [flag], 1;
}

// Consumer, 'device 0, block 0, thread 1'
d0_b0_t1 {
    while(ld.acquire.gpu.u32 r0, [flag]; == 0);
    ld.weak.u32 r1, [data];
    // Is data correctly synchronised?
    assert.eq.u32 r1, 1;
}
```

Notes:
- Thread functions need no `ret` and no parameter list (`d0_b0_t0 { ... }` and `d0_b0_t0() { ... }` are equivalent).
- Statements are `;`-separated; instructions follow the PTX ISA except for a few SimplePTX-only forms below.

---

## Initial state — locations

Locations are declared at file top with PTX state-space + type + name + `=` + initial value.

### Single variable

```nvlitmus
.global .u32 x = 0;
```

### Multiple variable

Multiple variables can share the same state space, type, and initial value via chained `=`:

```nvlitmus
.global .u32 data = flag = 0;
```

### Accepted state spaces

Top-level declarations accept these state spaces:

| State space | Notes |
|---|---|
| `.global` | most common |
| `.shared` | shared, scope unspecified |
| `.shared::cta` | per-CTA shared |

`.local`, `.const`, and `.param` are **not** accepted at file top level.

---

## Initial state — registers

Registers are tied to a specific thread using `thread:reg` syntax.

### Single register

```nvlitmus
.reg .u32 d0_b0_t0:r0 = 42;

d0_b0_t0() {
    assert.eq.u32 r0, 42;
}
```

### Multiple register

Several `thread:reg` pairs can share a single initial value and type via chained `=`:

```nvlitmus
.reg .u32 d0_b0_t0:r0 = d0_b0_t1:r0 = 0;

d0_b0_t0() { assert.eq.u32 r0, 0; }
d0_b0_t1() { assert.eq.u32 r0, 0; }
```

---

## Floating-point types

`f16`, `bf16`, `f32`, `f64`, `e4m3`, `e5m2`, and the packed `f16x2`/`bf16x2` may
type a location or register declaration. They are modeled as **opaque
bit-vectors** of the corresponding width (16/16/32/64/8/8/32/32 bits) — nvlitmus
reasons about their bit patterns, not floating-point arithmetic.

> **SimplePTX extension:** only `f16`, `f32`, `f64` (and packed `f16x2`) are
> fundamental scalar types in PTX. `bf16`/`tf32` ride in `.b16`/`.b32`, and the
> FP8 formats (`e4m3`/`e5m2`/…) appear only as *packed* instruction types
> (`.e4m3x2`, …) carried in `.b8`/`.b16`. SimplePTX accepts `bf16`/`e4m3`/`e5m2`
> as scalar declaration types for convenience; this is not standard PTX.

Initializers and assertion comparisons accept floating-point literals — decimal
(`1.0`, `-2.5`, `1e-3`, `-4.25e+2`) or PTX hex floats (`0f3F800000`, `0d…`) — converted to
the type's bit pattern:

```nvlitmus
.global .f32 x = 1.0;          // stored as 0x3F800000
d0_b0_t0() {
    assert(ld.global.f32 r0, [x]; == 1.0);
}
allow(r0 == 1.0)
```

Notes:
- A declaration's initializer must match its type: integer types take integer
  literals, float types take float literals — they do not mix.
- Packed `f16x2`/`bf16x2` have no scalar decimal form; initialize them with a
  `0f`/`0d` bit-pattern literal (e.g. `.global .f16x2 x = 0f3C003C00;`), not a
  decimal.
- In `allow`/`forbid`, a decimal FP literal compared to a *declared float
  location* uses that location's type. Compared to a *register* (loaded as
  bits, so it has no float type to recover) the subtype is inferred from width
  (8 → `e4m3`, 16 → `f16`, 32 → `f32`, 64 → `f64`); this is ambiguous for
  `e5m2`/`bf16`/packed, so write the exact `0f`/`0d` bit pattern there
  (e.g. `forbid(r == 0f0000003C)`).
- `e4m3` is non-IEEE (no infinities; OCP encoding); its decimal→bits conversion
  is best-effort and warns.
- Floating-point *arithmetic* is not modeled: compute ops (`add.f32`, `fma`,
  `mma`, `cvt`) are unsupported, and FP atomics (`atom.add`/`red.add` on
  `f16`/`bf16`/`f16x2`/`bf16x2`/`f32`/`f64`) are accepted but their add is a
  bit-vector RMW, not IEEE addition.

---

## Initial state — mbarriers (`.mbarrier.b64`)

mbarriers can be declared using named fields, removing the need for a runtime setup of its state.
The memory encoding of an mbarrier is opaque, so a program should observe a
declared barrier only through mbarrier operations, not by loading it.

### Minimal setup

`expectedCount` is the only required field. `arriveCount` defaults to `expectedCount`; the rest default to 0.

```nvlitmus
.shared::cta .mbarrier.b64 bar = ( expectedCount = 1 );

d0_b0_t0 () {
    mbarrier.arrive.release.cta.shared.b64 _, [bar];
wait: mbarrier.try_wait.parity.acquire.cta.shared.b64 done, [bar], 0;
    @!done bra wait;
}
```

### All fields, in any order

```nvlitmus
.shared::cta .mbarrier.b64 bar = ( txCount = 0, expectedCount = 2, phase = 1, arriveCount = 1 );

d0_b0_t0 () {
    mbarrier.arrive.release.cta.shared.b64 _, [bar];
wait: mbarrier.try_wait.parity.acquire.cta.shared.b64 done, [bar], 1;
    @!done bra wait;
}
```

| Field | Range | Default | Notes |
|---|---|---|---|
| `expectedCount` | 1–1,048,575 | required | expected arrivals, as `mbarrier.init`'s count |
| `arriveCount` | 0–1,048,575 | `expectedCount` | pending arrivals; must be ≤ `expectedCount` |
| `phase` | 0–1 | 0 | barrier phase |
| `txCount` | −1,048,575–1,048,575 | 0 | transaction count; may be negative |

Constraints:
- The state space must be **shared** (`.shared` or `.shared::cta`). `.global` and `.shared::cluster` are rejected.
- A declared mbarrier may not be re-initialised using `mbarrier.init` without an intervening `mbarrier.inval`.

---

## Initial state — tensormap descriptors (`.tma.b1024`)

Tensormap (TMA) descriptors can be declared with a named-field initialiser, equivalent to running a sequence of `tensormap.replace` ops before the program starts.
The memory encoding of a tensormap is opaque, so a program should observe a
declared descriptor only through the instructions that use it (or by comparing
it with another descriptor), not by inspecting the loaded bits.

### Minimal setup

At least one field is required:

```nvlitmus
.global .u8 x[2] = {1, 2};
.global .tma.b1024 desc = ( global_address = x );
```

Empty `()` is rejected.

### All fields, in any order

```nvlitmus
.global .u8 x[2] = {1, 2};
.global .tma.b1024 desc = ( global_address = x, rank = 0, elemtype = s64, global_dim = 4, box_dim = 7, element_stride = 1 );
```

### Supported fields

The accepted values follow the operand rules of `tensormap.replace`; how the
fields are stored in the descriptor is not specified.

| Field            | Accepted values                                                  |
|------------------|------------------------------------------------------------------|
| `global_address` | a previously-declared `.global` variable name (not a literal)    |
| `rank`           | 0, i.e. a 1-D tensor (the value is the rank minus one); 1–4 (2-D to 5-D) are not implemented |
| `elemtype`       | a type name or a code 0–15 (see below)                           |
| `global_dim`     | 0–2³²−1: the size of the tensor                                  |
| `box_dim`        | 0–2³²−1: the bounding-box size                                   |
| `element_stride` | 1: the traversal stride                                          |

Of these fields, `cp.async.bulk.tensor` only uses `global_address`: it copies
the whole shared-memory object named in the instruction, taking the element
size from its type and the number of elements from its length. The other
fields are checked and stored, but do not affect the copy.

Constraints:
- The state space must be `.global` or `.shared::cta`. `.shared`, `.shared::cluster`, `.local`, and `.param` are rejected.
- Each field may appear at most once.
- All values are non-negative integer literals, except `elemtype`, which may also be a type name, and `global_address`, which **must** be a previously-declared variable name (virtual addresses are symbolic in nvlitmus). The variable's symbolic address becomes the descriptor's global address at model-construction time.

### Element types

`elemtype` is the tensor's element type. `tensormap.replace` takes it as an
integer code, numbered as in the PTX ISA (`tensormap.replace`, table "Tensormap
new_val validity"). A declaration also accepts the type name, with or without
a leading `.`:

| Code | Name        | Code | Name        |
|------|-------------|------|-------------|
| 0    | `u8`        | 8    | `f32.ftz`   |
| 1    | `u16`       | 9    | `f64`       |
| 2    | `u32`       | 10   | `bf16`      |
| 3    | `s32`       | 11   | `tf32`      |
| 4    | `u64`       | 12   | `tf32.ftz`  |
| 5    | `s64`       | 13   | `b4x16`     |
| 6    | `f16`       | 14   | `b4x16_p64` |
| 7    | `f32`       | 15   | `b6x16_p32` (or `b6p2x16`) |

### Unsupported fields

`global_stride`, `interleave_layout`, `swizzle_mode`, `swizzle_atomicity`, and `fill_mode` are not implemented in `tensormap.replace`, so the declarative form does not accept them either.

---

## Threads and grid names

A thread function is named by its position in the grid. The canonical form is

```
d<dev>_g<grid>_c<cluster>_b<block>_t<thread>
```

Short forms are expanded automatically. Common ones:

| Short form | Expands to |
|---|---|
| `d0_b0_t0` | `d0_g0_c0_b0_t0` |
| `d0_c0_b0_t0` | `d0_g0_c0_b0_t0` |
| `g0_b0_t0` | `d0_g0_c0_b0_t0` |
| `d0_g0_c0_b0_t0` | (canonical, identity) |

Warp ID is derived from the thread index within the block: `warp_id = t / 32`.

---

## The `while` macro

`while(<load-instr>; <cmpop> <literal>)` lowers to a load + backward branch, and nvlitmus assumes backward branches are not taken — so the analysed executions are exactly those in which the load returned a value satisfying the loop-**exit** condition (the negation of `<cmpop> <literal>`). It is an `assume` on the load result. The destination register and `.type` are inferred from the load instruction.

```nvlitmus
// Initial state of global x and y
.global .u32 x = 0;
.global .u32 y = 0;

// device 0, block 0, thread 0
d0_b0_t0() {
    st.u32 [x], 42;
    st.release.gpu.u32 [flag], 1;
}

// ... block 1, thread 0
d0_b1_t0() {
    while(ld.acquire.gpu.u32 r1, [flag]; < 1) {}
    assert(ld.u32 r2, [x]; == 42);
}
```

Comparison operators: `==`, `!=`, `<`, `<=`, `>`, `>=`. In CUDA inputs the simpler form `while(x == 1);` is also accepted.

---

## In-thread assertions: `assert` / `assume` / `permit`

Three keywords, three solver semantics:

| Keyword | Solver behavior |
|---|---|
| `assert` | Fails if any execution violates the condition. |
| `assume` | Restricts the search to executions where the condition holds. |
| `permit` | Fails if no execution satisfies the condition. |

All three accept both **register** and **location** operands, and come in two surface forms.

`<keyword>.<cmpop>.<type> <var>, <value>;` — checks the value of a register or location directly. Comparison suffixes: `.eq`, `.ne`, `.lt`, `.le`, `.gt`, `.ge`.

Accepted `<type>` modifiers: `.b8` / `.s8` / `.u8`, `.b16` / `.s16` / `.u16`, `.b32` / `.s32` / `.u32`, `.b64` / `.s64` / `.u64`, `.b1024`, `.pred`, and `.f32` / `.f64`. Comparisons on `.s*` types are signed; `.u*`, `.b*`, `.pred`, and the FP types are compared as unsigned bit-vectors (FP comparisons are not IEEE). The narrower floats (`f16`/`bf16`/`e4m3`/`e5m2`/packed) have no direct check form, since `ld` only loads `.f32`/`.f64` (or bit types) — compare them via their `.b16`/`.b8`/`.b32` bit type.

For a **register** operand the check is on the register's final value. For a **location** operand the check is on the **co-maximal** write to that location — i.e., the last write in coherence order, which is the value the location settles to in the final state. Assertions do not perform a load: no observation is performed at the program point where the assertion appears, so memory ordering is irrelevant.

Register example (from the reg-init test above):

```nvlitmus
assert.eq.u32 r0, 42;
```

Location example — `assert.eq.u32 a, 0;` asserts that the co-maximal write to `a` is `0`:

```nvlitmus
.global .u32 a = 0;
.global .u32 b = 0;
.shared::cta .u32 c = 1;

d0_b0_t0 () {
    mov.u32 r0, 0;
    assert.eq.u32 a, 0;
    assert.eq.u32 0, a;
    assert.eq.u32 a, a;
    assert.eq.u32 r0, a;
    assert.eq.u32 a, r0;
    assert.eq.u32 a, b;
}
```

### Inline-load form

`<keyword>(<load-instr>; <cmpop> <value>)` packages a load and a check. This macro is unrolled into the load followed by the assertion in program order.

```nvlitmus
assert(ld.u32 r2, [x]; == 42);
```

### Grouped expected values (`permit` only)

`permit(<load>; == v1|v2|...)` expects all of the listed values. The pipe `|` is `permit`-specific

```nvlitmus
.global .u32 data = 0;
.global .u32 flag1 = 0;
.global .u32 flag2 = 0;

d0_b0_t0() {
  st.weak.u32 [data], 42;
  st.release.cta.u32 [flag1], 1;
}

d0_b0_t1() {
  ld.acquire.cta.u32 r1, [flag1];
  assume.eq.u32 r1, 1;

  // should be release
  st.relaxed.cta.u32 [flag2], 1;
}

d0_b0_t3() {
  ld.acquire.cta.u32 r2, [flag2];
  assume.eq.u32 r2, 1;

  permit(ld.weak.u32 r3, [data]; == 0|42);
}
```

---

## Cross-thread assertions: `allow` / `forbid`

`allow(<expr>)` and `forbid(<expr>)` are placed **outside** any thread, after all thread bodies. Unlike inline `assert`/`permit`, they can name any thread's registers and any location and use a convenience boolean operator syntax.

| Keyword | State must be |
|---|---|
| `allow` | reachable in at least one execution |
| `forbid` | reachable in no execution |

Operators: `==`, `!=`, `<`, `<=`, `>`, `>=`, combined with `&&` (binds tighter) and `||`.

Each `allow` or `forbid` statement checks its entire expression as one condition. For example, `allow(A || B)` passes if an execution satisfies either disjunction; it does not require an execution for each of them. Use separate `allow` statements to require both conditions to be reachable. `forbid(A || B)` passes only if neither condition is reachable. Empty expressions such as `allow()` are invalid.

### `allow`

```nvlitmus
// Initially
.global .u32 data = flag = 0;

// Producer
d0_b0_t0 {
    st.weak.u32 [data], 1;
    st.weak.u32 [flag], 1;
}

// Consumer
d0_b0_t1 {
    while(ld.weak.u32 r0, [flag]; == 0);
    ld.weak.u32 r1, [data];
}

allow(r0 == 1 && r1 == 0)
```

### `forbid`

```nvlitmus
.global .u32 x = 0;

d0_b0_t0 {
    st.weak.u32 [x], 1;
}

forbid(x == 99 || x == 98)
```

### Operator precedence

`&&` binds tighter than `||`, so `allow(a && b || c && d)` parses as `(a && b) || (c && d)`:

```nvlitmus
.global .u32 x = 0;
.global .u32 y = 0;

d0_b0_t0 {
    st.weak.u32 [x], 1;
    st.weak.u32 [y], 1;
}

d0_b0_t1 {
    ld.weak.u32 r0, [x];
    ld.weak.u32 r1, [y];
}

allow(r0 == 0 && r1 == 1 || r0 == 1 && r1 == 0)
```
