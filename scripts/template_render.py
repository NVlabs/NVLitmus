# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# These definitions are injected into the namespace where template rendering
# occurs; i.e. they're callable from within {{ }} evaluations

def xptx_ld(mo, scope, inttype, dst, src):
    if mo == "weak":
        return f"ld.weak.{inttype} {dst}, [{src}];"
    return f"ld.{mo}.{scope}.{inttype} {dst}, [{src}];"

def xptx_st(mo, scope, inttype, dst, src):
    if mo == "weak":
        return f"st.weak.{inttype} [{dst}], {src};"
    return f"st.{mo}.{scope}.{inttype} [{dst}], {src};"

def xptx_fence(mo, scope):
    if mo == "relaxed":
        return "// No fence"
    return f"fence.{mo}.{scope};"
