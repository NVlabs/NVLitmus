#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import os
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_helpers import (  # noqa: E402
    install_sigint_killpg_handler,
    is_interrupted,
    run_with_killpg,
    shutdown_executor_on_interrupt,
)

parser = argparse.ArgumentParser()
parser.add_argument("-d", dest="dry_run", action="store_true")
parser.add_argument("-t", dest="tests_dir", nargs="*")
parser.add_argument("-v", dest="verbose", action="store_true")
parser.add_argument("-n", dest="nvlitmus", default="nvlitmus", help="path to nvlitmus")
parser.add_argument(
    "-nc",
    dest="nocolor",
    action="store_true",
    default="False",
    help="Does not use color in the stdout (default: False)",
)
args = parser.parse_args()

tests = []


if args.tests_dir:
    for dir in args.tests_dir:
        for root, subdirs, files in os.walk(dir):
            for file in files:
                tests.append(os.path.join(root, file))


def run(cmd):
    cmd_str = " ".join(cmd)

    if args.dry_run:
        rc = 0
    elif is_interrupted():
        rc = 130
    else:
        cp = run_with_killpg(cmd, capture_output=True)
        rc = cp.returncode

    return cmd_str, rc


def mk_cmd(cmd, suf, test, cmd2):
    if suf in test:
        return cmd + cmd2
    else:
        return cmd


install_sigint_killpg_handler()
x = ThreadPoolExecutor()
try:
    futures = []
    for test in tests:
        # absolute path makes reproducing tests easy!
        test = os.path.abspath(test)
        # tweak nvlitmus command based on input type
        cmd = [
            args.nvlitmus,
            test,
            "-r",
            "--disable-race-check",
            "-q",
            "--experimental",
        ]  # defaults
        cmd = mk_cmd(cmd, ".sptx", test, ["--simpleptx"])
        cmd = mk_cmd(cmd, ".ptx", test, ["--ptx"])

        # ignore ".swp" files, and other scripts in testing
        ext = os.path.splitext(test)[1]
        if ext in (".swp", ".sh", ".py", ".md", ".dnf") or ".template" in test:
            continue

        if args.verbose:
            sys.stderr.write(f"# {cmd} # {len(futures) + 1}\n")
        futures.append(x.submit(run, cmd))
    if not futures:
        print("(No tests to run)")

    print(f"# Waiting for {len(futures)} results")
    i = 1
    tests_pass = True
    for r in concurrent.futures.as_completed(futures):
        cmd, res = r.result()
        res_str = "PASS!"
        test_failed = False
        # Tests fail if either:
        # 1) they pass and they were meant to fail (marked ".fail")
        # XOR
        # 2) they fail and they were meant to pass (res != 0)
        if (res != 0 and ".fail" not in cmd) or (res == 0 and ".fail" in cmd):
            if args.nocolor is True:
                res_str = "FAIL!"
                test_failed = True
            else:
                res_str = "\033[91m" + "FAIL!" + "\033[0m"
                test_failed = True
            tests_pass = False

        s = f'Running: "{cmd}", Exit Code: {res}, {res_str}'
        i += 1
        # by default only print failing tests so as not to swamp user
        # can print all if verbose flag given
        if test_failed or args.verbose:
            print(s)
except KeyboardInterrupt:
    shutdown_executor_on_interrupt(x)
    sys.exit(130)
finally:
    x.shutdown(wait=True)

if tests_pass:
    print("Tests Passed!")
    sys.exit(0)
else:
    print("Tests Failed!")
    sys.exit(2)
