#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime
import sys
import os

# REUSE-IgnoreStart
SPDX_HEADER = (
    f"// SPDX-FileCopyrightText: Copyright (c) {datetime.date.today().year} NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    "// SPDX-License-Identifier: Apache-2.0\n"
)
# REUSE-IgnoreEnd

# The proxies the generated tests use, and the letter for each in test names.
PROXY_LETTERS = {"generic": "g", "proxyA": "a", "proxyB": "b"}


def letter(proxy):
    return PROXY_LETTERS[proxy]


# Produce right type decl based on input type
def conv_ty_to_c(type):
    if type == "s16":
        return "int16_t"
    elif type == "u16":
        return "uint16_t"
    elif type == "s32":
        return "int"
    elif type == "u32":
        return "uint32_t"
    elif type == "s64":
        return "int64_t"
    elif type == "u64":
        return "uint64_t"
    else:
        raise Exception(f"Type {type} not supported.")


# Produce right inline asm constraint based on input type
def conv_ty_to_constraint(type):
    if type == "s16" or type == "u16":
        return "h"
    elif type == "s32" or type == "u32":
        return "r"
    elif type == "s64" or type == "u64":
        return "l"
    else:
        raise Exception(f"Type {type} not supported.")


def ld_ty(dst, obj, type="u32", sem="weak", scope="weak", proxy="generic"):
    txt = f"    {conv_ty_to_c(type)} {dst};\n"
    txt += '    asm("ld'
    if sem and sem != "weak":
        txt += "." + sem
    if scope == "weak" or scope == "thread":
        txt += ".weak"
    else:
        txt += "." + scope
    if proxy != "generic":
        txt += ".proxy::" + proxy
    txt += f".{type}"
    txt += f' %0, [%1];" : "={conv_ty_to_constraint(type)}"({dst}) : "l"(&{obj}) : "memory");\n'
    return txt


def st_ty(obj, data, type="u32", sem="weak", scope="weak", proxy="generic"):
    txt = "    {\n"
    txt += f"    {conv_ty_to_c(type)} val = {data};\n"
    txt += '    asm("st'
    if sem and sem != "weak":
        txt += "." + sem
    if scope == "weak" or scope == "thread":
        txt += ".weak"
    else:
        txt += "." + scope
    if proxy != "generic":
        txt += ".proxy::" + proxy
    txt += f".{type}"
    txt += f' [%0], %1;" ::"l"(&{obj}), "{conv_ty_to_constraint(type)}"(val) : "memory");\n'
    txt += "    }\n"
    return txt


def proxy_fence(proxy="", sem="", scope=""):
    if proxy and proxy != "generic":
        if sem:
            return f'    asm("fence.proxy.{proxy}.{sem}.{scope};" ::: "memory");\n'
        else:
            return f'    asm("fence.proxy.{proxy};" ::: "memory");\n'
    else:
        return ""


def mk_write(val, var, proxy):
    return f"Writes the value {val} to {var} via proxy {proxy}"


def mk_read(var, proxy, reg):
    return f"Reads {var} via proxy {proxy} into register {reg}"


def mk_fence(proxy):
    return f"Emits a fence via the {proxy} proxy"


def mk_thread(s):
    return {
        "cta": "On a different thread in the same CTA/block (d0_b0_t1)",
        "gpu": "On a different thread in a different CTA/block, but the same device (d0_b1_t0)",
        "sys": "On a different thread in a different CTA/block and different device (d1_b0_t0)",
    }[s]


def mk_desc(s, type, vs, ops, assertions):
    txt = f"// {s} Test\n"
    txt += f"// Operates on {len(vs)} shared {'variables' if len(vs) > 1 else 'variable'} of type {type}, which are zero-initialised\n"
    txt += "// The first thread\n"
    for op in ops:
        txt += "// " + op + "\n"
    txt += f"// The assertions check if {assertions}\n\n"
    return txt


def CoWR(path, type="u32", with_annotations=False):
    path += os.sep + "CoWR"
    os.makedirs(path, exist_ok=True)

    for w in ["generic", "proxyA"]:
        for f1 in ["generic", "proxyA", "proxyB"]:
            for f2 in ["generic", "proxyA", "proxyB"]:
                for r in ["generic", "proxyA", "proxyB"]:
                    if f1 and f1 == f2:
                        continue
                    if (not f1) and f2:
                        continue

                    # Test Name with descriptive pattern
                    label = (
                        letter(w)
                        + (letter(f1) if f1 else "")
                        + (letter(f2) if f2 else "")
                        + letter(r)
                        + type
                    )

                    # Test description for AIs
                    title = "Coherent Write Read (CoWR)"
                    vs = ["data"]
                    ops = [
                        mk_write("data", "42", w),
                        mk_fence(f1),
                        mk_fence(f2),
                        mk_read("data", r, "r0"),
                    ]
                    assertions = "r0 == 42"
                    desc = mk_desc(title, type, vs, ops, assertions)

                    # ======== PREAMBLE ========
                    if with_annotations:
                        txt = f"// Test CoWR_{label}\n\n"
                        txt += desc
                    else:
                        txt = ""

                    txt += "#include <cuda/atomic>\n"
                    txt += f"__device__ {conv_ty_to_c(type)} data;\n\n"
                    txt += f"__device__ void CoWR_{label}() {{\n"

                    # ======== THREAD 1 ========
                    txt += st_ty("data", "42", proxy=w, type=type)
                    txt += proxy_fence(f1)
                    txt += proxy_fence(f2)
                    txt += ld_ty("r0", "data", proxy=r, type=type)

                    # ======== ASSERTION CHECKING ========
                    valid = False
                    if w == r:
                        valid = True
                    elif w == "generic" and (f1 == r or f2 == r):
                        valid = True
                    elif (w == f1 or w == f2) and r == "generic":
                        valid = True
                    elif w == f1 and f2 == r:
                        valid = True

                    if valid:
                        txt += f"    assert({assertions});\n"
                    else:
                        txt += f"    permit(!{assertions});\n"

                    txt += "}\n"

                    with open(path + os.path.sep + label + ".cu", "w") as f:
                        f.write(SPDX_HEADER + txt)


def MP(path, type="u32", with_annotations=False):
    path += os.sep + "MP"
    os.makedirs(path, exist_ok=True)

    def fence_label(x):
        if not x:
            return ""
        colon = x.find("::")
        if colon >= 0:
            return f"_{letter(x[:colon])}{letter(x[colon + 2:])}_"
        else:
            return f"_{letter(x)}_"

    for s in ["cta", "gpu", "sys"]:
        for w in ["generic", "proxyA"]:
            for f1 in [
                "generic",
                "proxyA",
                "proxyA::generic",
                "generic::proxyA",
                "proxyA::proxyA",
            ]:
                for f2 in [
                    "generic",
                    "proxyA",
                    "proxyA::generic",
                    "generic::proxyA",
                    "proxyA::proxyA",
                ]:
                    for r in ["generic", "proxyA"]:
                        if f1 and f1 == f2 and ":" not in f1:
                            continue

                        # Test Name with descriptive pattern
                        label = (
                            s
                            + "_"
                            + letter(w)
                            + fence_label(f1)
                            + "_T_"
                            + fence_label(f2)
                            + letter(r)
                            + "_"
                            + type
                        ).replace("__", "_")

                        # Test description for AIs
                        title = "Message Passing (MP)"
                        vs = ["data", "flag"]
                        ops = [
                            mk_write("data", "42", w),
                            mk_fence(f1),
                            mk_write("flag", "1", "generic"),
                            mk_thread(s),
                            mk_read("flag", "generic", "r0"),
                            mk_fence(f2),
                            mk_read("data", r, "r1"),
                        ]
                        assertions = "r0 == 42 && r1 == 0"
                        desc = mk_desc(title, type, vs, ops, assertions)

                        # ======== PREAMBLE ========
                        if with_annotations:
                            txt = f"// Test MP_{label}\n\n"
                            txt += desc
                        else:
                            txt = ""

                        txt += "#include <cuda/atomic>\n"
                        txt += f"__device__ {conv_ty_to_c(type)} data;\n"
                        txt += (
                            f"__device__ cuda::atomic<{conv_ty_to_c(type)}> flag;\n\n"
                        )

                        # ======== THREAD 1 ========
                        txt += "__device__ void d0_b0_t0() {\n"
                        txt += st_ty("data", "42", proxy=w, type=type)
                        txt += proxy_fence(
                            f1, sem="release" if ":" in f1 else "", scope=s
                        )
                        txt += st_ty(
                            "flag",
                            "1",
                            sem="relaxed" if ":" in f1 else "release",
                            scope=s,
                            type=type,
                        )
                        txt += "}\n"

                        # ======== THREAD 2 ========
                        c = {
                            "cta": "d0_b0_t1",
                            "gpu": "d0_b1_t0",
                            "sys": "d1_b0_t0",
                        }[s]
                        d = {
                            "cta": "__device__",
                            "gpu": "__device__",
                            "sys": "__global__",
                        }[s]
                        txt += f"{d} void {c}() {{\n"
                        txt += ld_ty(
                            "r0",
                            "flag",
                            sem="relaxed" if ":" in f2 else "acquire",
                            scope=s,
                            type=type,
                        )
                        txt += "    assume(r0 == 1);\n"
                        txt += proxy_fence(
                            f2, sem="acquire" if ":" in f2 else "", scope=s
                        )
                        txt += ld_ty("r1", "data", proxy=r, type=type)

                        # ======== ASSERTION CHECKING ========
                        valid = None
                        acqrel = ("::" in f1 and "::" in f2) or (
                            "::" not in f1 and "::" not in f2
                        )
                        if (
                            w == "generic"
                            and r == "generic"
                            and "::" not in f1
                            and "::" not in f2
                        ):
                            valid = "gg"
                        elif w == "generic" and f2 == r and acqrel:
                            valid = "g_pf"
                        elif w == f1 and r == "generic" and acqrel:
                            valid = "pf_g"
                        elif (
                            (f1 == r + "::" + w or f1 == w)
                            and (f2 == r + "::" + w or f2 == r)
                            and acqrel
                        ):
                            valid = "pf_ra"
                        elif s == "cta" and "::" not in f1 and "::" not in f2:
                            if w == r:
                                valid = "cta_p"
                            elif f1 == r or f2 == w:
                                valid = "cta_pf"
                        # A few weird corner cases that are otherwise hard to categorize
                        elif label in [
                            f"cta_a_aa_T_a_g_{type}",
                            f"cta_a_aa_T_a_a_{type}",
                            f"cta_a_aa_T_g_a_{type}",
                            f"cta_g_a_T_aa_a_{type}",
                            f"cta_a_a_T_aa_a_{type}",
                            f"cta_a_g_T_aa_a_{type}",
                        ]:
                            valid = "cta_pff"

                        if valid:
                            txt += f"    assert(r1 == 42); // {valid}\n"
                        else:
                            txt += "    permit(r1 != 42);\n"

                        txt += "}\n"

                        with open(path + os.path.sep + label + ".cu", "w") as f:
                            f.write(SPDX_HEADER + txt)


def LB(path, type="u32", with_annotations=False):
    path += os.sep + "LB"
    os.makedirs(path, exist_ok=True)

    def fence_label(x):
        if not x:
            return ""
        colon = x.find("::")
        if colon >= 0:
            return f"_{letter(x[:colon])}{letter(x[colon + 2:])}_"
        else:
            return f"_{letter(x)}_"

    for s in ["cta", "gpu", "sys"]:
        for w in ["generic", "proxyA"]:
            for f1 in [
                "generic",
                "proxyA",
                "proxyA::generic",
                "generic::proxyA",
                "proxyA::proxyA",
            ]:
                for f2 in [
                    "generic",
                    "proxyA",
                    "proxyA::generic",
                    "generic::proxyA",
                    "proxyA::proxyA",
                ]:
                    for r in ["generic", "proxyA"]:
                        if f1 and f1 == f2 and ":" not in f1:
                            continue

                        # Test Name with descriptive pattern
                        label = (
                            s
                            + "_"
                            + letter(w)
                            + fence_label(f1)
                            + "_T_"
                            + fence_label(f2)
                            + letter(r)
                            + "_"
                            + type
                        ).replace("__", "_")

                        # Test description for AIs
                        title = "Load Buffering (LB)"
                        vs = ["data", "flag"]
                        ops = [
                            mk_read("data", r, "r0"),
                            mk_fence(f1),
                            mk_write("flag", "42", "generic"),
                            mk_thread(s),
                            mk_read("flag", "generic", "r1"),
                            mk_fence(f2),
                            mk_write("data", "42", r),
                        ]
                        assertions = "r0 == 42 && r1 == 42"
                        desc = mk_desc(title, type, vs, ops, assertions)

                        # ======== PREAMBLE ========
                        if with_annotations:
                            txt = f"// Test LB_{label}\n\n"
                            txt += desc
                        else:
                            txt = ""

                        txt += "#include <cuda/atomic>\n"
                        txt += f"__device__ {conv_ty_to_c(type)} data;\n"
                        txt += (
                            f"__device__ cuda::atomic<{conv_ty_to_c(type)}> flag;\n\n"
                        )

                        # ======== THREAD 1 ========
                        txt += "__device__ void d0_b0_t0() {\n"
                        txt += ld_ty("r0", "data", proxy=r, type=type)
                        txt += proxy_fence(
                            f1, sem="acquire" if ":" in f1 else "", scope=s
                        )
                        txt += st_ty(
                            "flag",
                            "42",
                            sem="relaxed" if ":" in f1 else "release",
                            scope=s,
                            type=type,
                        )

                        # ======== ASSERTION CHECKING ========
                        valid = None
                        acqrel = ("::" in f1 and "::" in f2) or (
                            "::" not in f1 and "::" not in f2
                        )
                        if (
                            w == "generic"
                            and r == "generic"
                            and "::" not in f1
                            and "::" not in f2
                        ):
                            valid = "gg"
                        elif w == "generic" and f2 == r and acqrel:
                            valid = "g_pf"
                        elif w == f1 and r == "generic" and acqrel:
                            valid = "pf_g"
                        elif (
                            (f1 == r + "::" + w or f1 == w)
                            and (f2 == r + "::" + w or f2 == r)
                            and acqrel
                        ):
                            valid = "pf_ra"
                        elif s == "cta" and "::" not in f1 and "::" not in f2:
                            if w == r:
                                valid = "cta_p"
                            elif f1 == r or f2 == w:
                                valid = "cta_pf"

                        if valid:
                            txt += f"    assume(r0 == 42); // {valid}\n"
                        else:
                            txt += "    permit(r0 != 42);\n"

                        txt += "}\n"

                        # ======== THREAD 2 ========
                        c = {
                            "cta": "d0_b0_t1",
                            "gpu": "d0_b1_t0",
                            "sys": "d1_b0_t0",
                        }[s]
                        d = {
                            "cta": "__device__",
                            "gpu": "__device__",
                            "sys": "__global__",
                        }[s]
                        txt += f"{d} void {c}() {{\n"
                        txt += ld_ty(
                            "r1",
                            "flag",
                            sem="relaxed" if ":" in f2 else "acquire",
                            scope=s,
                            type=type,
                        )
                        txt += proxy_fence(
                            f2, sem="acquire" if ":" in f2 else "", scope=s
                        )
                        txt += st_ty("data", 42, proxy=r, type=type)

                        valid = None
                        acqrel = ("::" in f1 and "::" in f2) or (
                            "::" not in f1 and "::" not in f2
                        )
                        if (
                            w == "generic"
                            and r == "generic"
                            and "::" not in f1
                            and "::" not in f2
                        ):
                            valid = "gg"
                        elif w == "generic" and f2 == r and acqrel:
                            # writing through the generic
                            # proxy, reading through another proxy
                            # permits LB reordering.
                            valid = None
                        elif w == f1 and r == "generic" and acqrel:
                            valid = "pf_g"
                        elif (
                            (f1 == r + "::" + w or f1 == w)
                            and (f2 == r + "::" + w or f2 == r)
                            and acqrel
                        ):
                            # lding through the non-generic proxy
                            # storing through generic
                            # allows LB reordering
                            valid = None
                        elif s == "cta" and "::" not in f1 and "::" not in f2:
                            if w == r:
                                valid = "cta_p"
                            elif f1 == r or f2 == w:
                                valid = "cta_pf"
                        # A few weird corner cases that are otherwise hard to categorize
                        if label in [f"cta_g_g_T_a_a_{type}"]:
                            valid = "Release allows reordeing"

                        if valid:
                            txt += f"    assert(r1 != 42); // {valid}\n"
                        else:
                            txt += "    permit(r1 == 42);\n"

                        txt += "}\n"

                        with open(path + os.path.sep + label + ".cu", "w") as f:
                            f.write(SPDX_HEADER + txt)


def SB(path, type="u32", with_annotations=False):
    path += os.sep + "SB"
    os.makedirs(path, exist_ok=True)

    def fence_label(x):
        if not x:
            return ""
        colon = x.find("::")
        if colon >= 0:
            return f"_{letter(x[:colon])}{letter(x[colon + 2:])}_"
        else:
            return f"_{letter(x)}_"

    for s in ["cta", "gpu", "sys"]:
        for w in ["generic", "proxyA"]:
            for f1 in [
                "generic",
                "proxyA",
                "proxyA::generic",
                "generic::proxyA",
                "proxyA::proxyA",
            ]:
                for f2 in [
                    "generic",
                    "proxyA",
                    "proxyA::generic",
                    "generic::proxyA",
                    "proxyA::proxyA",
                ]:
                    for r in ["generic", "proxyA"]:
                        if f1 and f1 == f2 and ":" not in f1:
                            continue

                        # Test Name with descriptive pattern
                        label = (
                            s
                            + "_"
                            + letter(w)
                            + fence_label(f1)
                            + "_T_"
                            + fence_label(f2)
                            + letter(r)
                            + "_"
                            + type
                        ).replace("__", "_")

                        # Test description for AIs
                        title = "Store Buffering (SB)"
                        vs = ["data", "flag"]
                        ops = [
                            mk_write("flag", "42", "generic"),
                            mk_fence(f1),
                            mk_read("data", r, "r0"),
                            mk_thread(s),
                            mk_write("data", "42", r),
                            mk_read("flag", "generic", "r1"),
                            mk_fence(f2),
                        ]
                        assertions = "r0 == 0 && r1 == 0"
                        desc = mk_desc(title, type, vs, ops, assertions)

                        # ======== PREAMBLE ========
                        if with_annotations:
                            txt = f"// Test SB_{label}\n\n"
                            txt += desc
                        else:
                            txt = ""

                        txt += "#include <cuda/atomic>\n"
                        txt += f"__device__ {conv_ty_to_c(type)} data;\n"
                        txt += (
                            f"__device__ cuda::atomic<{conv_ty_to_c(type)}> flag;\n\n"
                        )

                        # ======== THREAD 1 ========
                        txt += "__device__ void d0_b0_t0() {\n"
                        txt += st_ty(
                            "flag",
                            "42",
                            sem="relaxed" if ":" in f1 else "release",
                            scope=s,
                            type=type,
                        )
                        txt += proxy_fence(
                            f1, sem="release" if ":" in f1 else "", scope=s
                        )
                        txt += ld_ty("r0", "data", proxy=r, type=type)

                        # ======== ASSERTION CHECKING ========
                        valid = None
                        acqrel = ("::" in f1 and "::" in f2) or (
                            "::" not in f1 and "::" not in f2
                        )
                        if (
                            w == "generic"
                            and r == "generic"
                            and "::" not in f1
                            and "::" not in f2
                        ):
                            valid = "gg"
                        elif w == "generic" and f2 == r and acqrel:
                            valid = "g_pf"
                        elif w == f1 and r == "generic" and acqrel:
                            valid = "pf_g"
                        elif (
                            (f1 == r + "::" + w or f1 == w)
                            and (f2 == r + "::" + w or f2 == r)
                            and acqrel
                        ):
                            valid = "pf_ra"
                        elif s == "cta" and "::" not in f1 and "::" not in f2:
                            if w == r:
                                valid = "cta_p"
                            elif f1 == r or f2 == w:
                                valid = "cta_pf"
                        # A few weird corner cases that are otherwise hard to categorize
                        elif label in []:
                            valid = "cta_pff"

                        if valid:
                            txt += f"    assume(r0 == 0); // {valid}\n"
                        else:
                            txt += "    permit(r0 != 0);\n"

                        txt += "}\n"

                        # ======== THREAD 2 ========
                        c = {
                            "cta": "d0_b0_t1",
                            "gpu": "d0_b1_t0",
                            "sys": "d1_b0_t0",
                        }[s]
                        d = {
                            "cta": "__device__",
                            "gpu": "__device__",
                            "sys": "__global__",
                        }[s]
                        txt += f"{d} void {c}() {{\n"
                        txt += st_ty("data", 42, proxy=r, type=type)
                        txt += proxy_fence(
                            f2, sem="acquire" if ":" in f2 else "", scope=s
                        )
                        txt += ld_ty(
                            "r1",
                            "flag",
                            sem="relaxed" if ":" in f2 else "acquire",
                            scope=s,
                            type=type,
                        )

                        # ======== ASSERTION CHECKING ========
                        valid = None
                        acqrel = ("::" in f1 and "::" in f2) or (
                            "::" not in f1 and "::" not in f2
                        )
                        if (
                            w == "generic"
                            and r == "generic"
                            and "::" not in f1
                            and "::" not in f2
                        ):
                            if acqrel:
                                valid = None
                            else:
                                valid = "gg"
                        elif w == "generic" and f2 == r and acqrel:
                            # writing through the generic
                            # proxy, reading through another proxy
                            # permits LB reordering.
                            valid = None
                        elif w == f1 and r == "generic" and acqrel and len(f2) != 0:
                            valid = "pf_g"
                        elif (
                            (f1 == r + "::" + w or f1 == w)
                            and (f2 == r + "::" + w or f2 == r)
                            and acqrel
                        ):
                            # lding through the non-generic proxy
                            # storing through generic
                            # allows LB reordering
                            valid = None
                        elif s == "cta" and "::" not in f1 and "::" not in f2:
                            if w == r and not acqrel:
                                valid = "cta_p"
                            elif f1 == r or f2 == w and not acqrel:
                                valid = "cta_pf"
                        # A few weird corner cases that are otherwise hard to categorize
                        if label in [
                            f"cta_a_a_T_g_a_{type}",
                            f"{s}_a_a_T_g_g_{type}",
                            f"cta_g_ag_T_g_a_{type}",
                            f"cta_g_a_T_g_a_{type}",
                            f"cta_a_g_T_a_g_{type}",
                        ]:
                            valid = None

                        if valid:
                            txt += f"    assert(r1 != 0); // {valid}\n"
                        else:
                            txt += "    permit(r1 == 0);\n"

                        txt += "}\n"

                        with open(path + os.path.sep + label + ".cu", "w") as f:
                            f.write(SPDX_HEADER + txt)


if __name__ == "__main__":
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        sys.stderr.write("Usage: ./generate.py <path> [--with-annotations]")
        sys.exit(1)
    with_annotations = False
    if len(sys.argv) == 3 and sys.argv[2] == "--with-annotations":
        with_annotations = True

    # (u|s)(16|32|64) types pass; other types throw errors.
    for t in ["u32", "s32"]:  # Catches a decent amount
        CoWR(sys.argv[1], t, with_annotations)
        MP(sys.argv[1], t, with_annotations)
        LB(sys.argv[1], t, with_annotations)
        SB(sys.argv[1], t, with_annotations)
