#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime
import re
import textwrap
from types import SimpleNamespace
import argparse
import tempfile
import os
import sys

import jinja2

import template_control
import template_render

# REUSE-IgnoreStart
def spdx_header(comment):
    year = datetime.date.today().year
    return (f"{comment} SPDX-FileCopyrightText: Copyright (c) {year} NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            f"{comment} SPDX-License-Identifier: Apache-2.0\n")
# REUSE-IgnoreEnd

def compile_template(path, contents):
    directive_lines = []
    literal_lines = []

    for line in contents.splitlines():
        if line.startswith("// SPDX-"):
            continue
        m = re.match(r'\s*//%(.*)$', line)
        if m:
            # Keep the python after //% exactly; we'll dedent the whole block later.
            directive_lines.append(m.group(1))
        else:
            literal_lines.append(line)

    template_str = (
            spdx_header("//")
            + f"// Generated from {path}\n"
            +  "\n".join(literal_lines))
    
    # Build the Jinja2 template; control code renders it with template.render()
    env = jinja2.Environment()
    env.globals.update(template_render.__dict__)
    template = env.from_string(template_str)
    body = textwrap.dedent("\n".join(directive_lines)).rstrip()

    # Build the generator function source.
    source = """
import itertools
def _gen(template):
    # Make _gen a generator even if there are no directive lines
    if False:
        yield None
"""
    # The user's control lines become the body
    if body.strip():
        source += textwrap.indent(body + "\n", "    ")

    ns = template_control.__dict__.copy()
    ns.setdefault("__builtins__", __builtins__)
    exec(source, ns, ns)
    # We only actually need the generator and template, but keeping everything
    # else around is handy for debugging.
    return SimpleNamespace(
        generator=ns["_gen"],
        template=template,
        template_str=template_str,
        source=source,
        directives=directive_lines,
    )

def compile_template_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return compile_template(path, f.read())

def main():
    print("""Note: template generation is experimental; its output may change between versions.""")
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to the template file")
    parser.add_argument("-o", "--output_dir", help="Output directory for generated templates (default: create temp dir in /tmp)")
    parser.add_argument("-v", "--verbose", help="Include verbose output")
    args = parser.parse_args()
    
    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        created_temp = False
    else:
        output_dir = tempfile.mkdtemp(prefix="rubigi_template_", dir="/tmp")
        created_temp = True
    
    # Compile the template
    compiled_test = compile_template_file(args.path)
    
    # Generate and write output files
    basename = os.path.splitext(os.path.basename(args.path))[0]
    family = basename.split(".")[0]
    extension = os.path.splitext(args.path)[1]
    
    file_count = 0
    names = set()
    for expect_success, name, test_contents in compiled_test.generator(compiled_test.template):
        test_name = f"{family}_{name}"
        if test_name in names:
            raise ValueError(f"{args.path} generates two tests named {test_name}")
        names.add(test_name)
        suffix = extension
        if not expect_success:
            suffix += ".fail"
        
        output_path = os.path.join(output_dir, f"{test_name}{suffix}")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(test_contents)
        
        if args.verbose:
            sys.stderr.write(f"Generated: {output_path}")
        file_count += 1
    
    if created_temp:
        print(f"\nCreated {file_count} files in temporary directory: {output_dir}")
    else:
        if args.verbose:
            sys.stderr.write(f"\nCreated {file_count} files in: {output_dir}")

if __name__ == "__main__":
    main()
