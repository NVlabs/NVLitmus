# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# These definitions are injected into the namespace where template control
# scripts are evaluated -- the //% lines at the top of the files.


# These defs let us not have to put strings in template files, which in turn
# makes typos easier to spot at their source.
weak = "weak"
relaxed = "relaxed"
acquire = "acquire"
release = "release"
acq_rel = "acq_rel"
seq_cst = "seq_cst"
sc = "sc"

cta = "cta"
cluster = "cluster"
gpu = "gpu"
sys = "sys"

ptx_load_mos = ["relaxed", "acquire"]
xptx_load_mos = ["weak", "relaxed", "acquire"]

ptx_store_mos = ["relaxed", "release"]
xptx_store_mos = ["weak", "relaxed", "release"]

ptx_fence_mos = ["acquire", "release", "acq_rel", "sc"]
xptx_fence_mos = ["relaxed", "acquire", "release", "acq_rel", "sc"]

ptx_scopes = ["cta", "cluster", "gpu", "sys"]
xptx_scopes = ptx_scopes

canonical_memory_orders = ["weak", "relaxed", "acquire", "release", "acq_rel", "seq_cst"]

# Test names: each varying instruction's opcode and memory order.
MO_NAMES = {
    weak: "weak",
    relaxed: "rlx",
    acquire: "acq",
    release: "rel",
    acq_rel: "acqrel",
    sc: "sc",
}


def st_name(mo):
    return "st" + MO_NAMES[mo]


def ld_name(mo):
    return "ld" + MO_NAMES[mo]


def fence_name(mo):
    # xptx_fence renders a relaxed fence as no fence.
    return "" if mo == relaxed else "f" + MO_NAMES[mo]


def test_name(*threads):
    # Each thread's instructions in program order; _T_ separates threads.
    return "_T_".join("_".join(n for n in thread if n) for thread in threads)

# I.e. standardize on c++-y names (ptx uses ".sc"; lets us be generic w.r.t.
# cuda or ptx)
def canonicalize_mo(mo):
    if mo == "sc":
        return "seq_cst"
    return mo

def memory_order_le(left, right):
    left = canonicalize_mo(left)
    right = canonicalize_mo(right)
    assert left in canonical_memory_orders and right in canonical_memory_orders
    if left == "weak":
        return True
    if left == "relaxed":
        return right != "weak"
    if left == "acquire":
        return right == "acquire" or right == "acq_rel" or right == "seq_cst"
    if left == "release":
        return right == "release" or right == "acq_rel" or right == "seq_cst"
    if left == "acq_rel":
        return right == "acq_rel" or right == "seq_cst"
    if left == "seq_cst":
        return right == "seq_cst"

def memory_order_lt(left, right):
    return memory_order_le(left, right) and left != right

def memory_order_ge(left, right):
    return memory_order_le(right, left)

def memory_order_gt(left, right):
    return memory_order_lt(right, left)

def scope_le(left, right):
    return ptx_scopes.index(left) <= ptx_scopes.index(right)

def scope_lt(left, right):
    return ptx_scopes.index(left) < ptx_scopes.index(right)

def scope_ge(left, right):
    return ptx_scopes.index(left) >= ptx_scopes.index(right)

def scope_gt(left, right):
    return ptx_scopes.index(left) > ptx_scopes.index(right)

def doc_write(sem, val, var, proxy):
    pval = f"via proxy {proxy}" if proxy else ""
    return f"Does a {sem} write of {val} to {var}{pval}"

def doc_read(sem, var, proxy, reg):
    pval = f"via proxy {proxy}" if proxy else ""
    return f"Does a {sem} read of {var} into register {reg}{pval}"

def doc_fence(sem):
    s = "" if sem == "relaxed" else f"Has a {sem} fence"
    return s

def doc_thread(thd="d0_b0_t1"):
    # TODO more interesting thread comments when handling scopes.
    return f"On a different thread in the same CTA/block ({thd})"

def doc_test(s, type, vs, ops, assertions):
    txt = f"// {s} Test\n"
    txt += f"// Operates on {len(vs)} shared {'variables' if len(vs) > 1 else 'variable'} of type {type}, which are zero-initialised\n"
    txt += "// The first thread\n"
    for op in ops:
        if op:
            txt += "// " + op + "\n"
    txt += f"// The assertions check if {assertions}\n\n"
    return txt

