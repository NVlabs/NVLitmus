# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run each test's RUN directive through filecheck and validate the output.

See `doc/filecheck_directives.md` for how the directives work.
"""

import os
import re
import argparse
import sys
import shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from subprocess import TimeoutExpired

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_helpers import (  # noqa: E402
    install_sigint_killpg_handler,
    run_with_killpg,
    shutdown_executor_on_interrupt,
)

# ANSI color codes for terminal output
RED, ENDC = '\033[91m', '\033[0m'

# Define constants
EXCLUDED = ('.py', '.sh', '.md', '.cpp', '.swp', '.dnf')
DEFAULT_TIMEOUT_SECONDS = 60

# --- Worker Setup ---

def get_default_workers():
    """Returns the CPU core count or 4 as a safe default."""
    return os.cpu_count() or 4

# --- RUN line ---

def extract_run_command(fp: Path):
    """First // RUN: line in the file, or None if missing."""
    try:
        with fp.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.lstrip()
                if stripped.startswith("// RUN:"):
                    return stripped.split("// RUN:", 1)[1].strip()
    except OSError:
        return None
    return None


def nvlitmus_shell_cmd_from_run(fp: Path):
    """
    Build a command from the file's // RUN: line.
    Replaces any argument whose basename matches this file with fp.resolve()
    so paths stay correct regardless of cwd.
    Returns (shell_cmd_string, err_msg). err_msg is set on failure.
    """
    run_line = extract_run_command(fp)
    if not run_line:
        return None, "No // RUN: line found"

    try:
        parts = shlex.split(run_line, posix=True)
    except ValueError as e:
        return None, f"Could not parse // RUN: line: {e}"

    if not parts:
        return None, "Empty // RUN: command"

    name = fp.name
    resolved = str(fp.resolve())
    new_parts = []
    replaced = False
    for tok in parts:
        if os.path.basename(tok) == name:
            new_parts.append(resolved)
            replaced = True
        else:
            new_parts.append(tok)

    if not replaced:
        return shlex.join(parts) + " 2>&1", None

    return shlex.join(new_parts) + " 2>&1", None


def run_requests_quiet_placeholder(cmd_without_redirect: str) -> bool:
    """True if RUN uses -q / --quiet (success path often prints nothing; FileCheck needs stdin)."""
    s = cmd_without_redirect
    return bool(
        re.search(r"(^|\s)-q(\s|$)", s) or re.search(r"(^|\s)--quiet(\s|$)", s)
    )


# --- Core Logic ---

def check_file(fp, timeout_seconds):
    """Execute the file's // RUN: command and check its output."""
    fn = fp.name
    nvlitmus_shell_cmd, run_err = nvlitmus_shell_cmd_from_run(fp)
    if run_err:
        return ("ERROR", f"{RED}[ERROR]{ENDC} {fn}: {run_err}")

    filecheck_command = ["filecheck", str(fp)]
    nvlitmus_display = nvlitmus_shell_cmd
    if nvlitmus_display.endswith(" 2>&1"):
        nvlitmus_display = nvlitmus_display[: -len(" 2>&1")]
    cmd_str = nvlitmus_display + " | " + " ".join(
        shlex.quote(x) for x in filecheck_command
    )

    try:
        r1 = run_with_killpg(
            nvlitmus_shell_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )

        fc_input = (r1.stdout or "") + (r1.stderr or "")
        if (not fc_input.strip()) and run_requests_quiet_placeholder(
            nvlitmus_display
        ):
            fc_input = "__NVLITMUS_FILECHECK_QUIET_PLACEHOLDER__\n"

        r2 = run_with_killpg(
            filecheck_command,
            input=fc_input,
            capture_output=True,
            text=True,
        )

        if r2.returncode != 0:
            output = r2.stderr + r2.stdout
            msg = f'{RED}[FAIL]{ENDC} Command: "{cmd_str}"\n{output.strip()}'
            return ("FAILURE", msg)

        return ("SUCCESS", None)

    except TimeoutExpired:
        msg = f'{RED}[FAIL]{ENDC}: Timeout after {timeout_seconds} seconds on Command "{cmd_str}"'
        return ("FAILURE", msg)

    except FileNotFoundError:
        return ("ERROR", f"{RED}[ERROR]{ENDC} Command missing. (File: {fn})")
    except Exception as e:
        return ("ERROR", f"{RED}[ERROR]{ENDC} Error for {fn}: {e}")

# --- Main Processor ---

def process_files_recursively(root_dirs, max_workers, timeout_seconds):
    print(f"--- Starting parallel check using {max_workers} workers ---")
    print(f"--- Timeout set to {timeout_seconds} seconds per file. ---")

    files_to_check = []
    for root_dir in root_dirs:
        root_path = Path(root_dir)
        if not root_path.is_dir():
            print(f"Error: Directory not found: {root_dir}", file=sys.stderr)
            return 1

        for dp, _, fns in os.walk(root_path):
            for fn in fns:
                fp = Path(dp) / fn

                should_skip = fp.suffix in EXCLUDED
                if should_skip:
                    continue

                # nvlitmus reads CUDA unless given --sptx or --ptx.
                run = extract_run_command(fp) or ""
                if (os.environ.get("RUBIGI_NO_CUDA")
                        and re.search(r"\bnvlitmus\b", run)
                        and "--sptx" not in run and "--ptx" not in run):
                    print(f"[SKIP] {fp}: needs CUDA")
                    continue
                files_to_check.append(fp)

    total = len(files_to_check)
    print(f"Found {total} files to check...")
    if total == 0:
        return 0

    install_sigint_killpg_handler()
    fail_count = 0
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [executor.submit(check_file, fp, timeout_seconds) for fp in files_to_check]
        for future in as_completed(futures):
            status, msg = future.result()
            if status != "SUCCESS":
                print(msg)
                fail_count += 1
    except KeyboardInterrupt:
        shutdown_executor_on_interrupt(executor)
        sys.exit(130)
    finally:
        executor.shutdown(wait=True)

    print("-" * 40)
    print(f"Processing Complete. Failures: {fail_count}/{total}")

    return fail_count

# --- Execution ---

if __name__ == "__main__":
    default_workers = get_default_workers()

    parser = argparse.ArgumentParser(
        description="Parallel file checker (each file's // RUN: command | filecheck)."
    )
    parser.add_argument(
        "target_directories",
        type=str,
        nargs="+",
        help="Root directories to recursively check."
    )
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=default_workers,
        help=f"Number of worker threads (default: {default_workers})."
    )
    parser.add_argument(
        "-t", "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Maximum execution time for each command in seconds (default: {DEFAULT_TIMEOUT_SECONDS}s)."
    )
    args = parser.parse_args()

    final_failure_count = process_files_recursively(args.target_directories, args.workers, args.timeout)

    sys.exit(final_failure_count)
