# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Annotate test sources with // RUN and // CHECK lines.

Must be run with the current working directory set to this script's directory
(i.e. the repo's scripts/), so paths like ../src/tests/... in arguments and in
emitted // RUN lines stay consistent.
"""
import os
import subprocess
import argparse
import sys
from glob import glob
from multiprocessing import Pool, Lock

RUN_PREFIX        = "// RUN: "
CHECK_PREFIX      = "// CHECK: "
COLOR_FAIL        = "\033[91m[FAIL]\033[0m"
TIMEOUT_ERROR_MSG = "Command timed out."
# Exclude by extension only. Substring checks on the basename wrongly skip names like
# read_shared.cu because 'sh' appears inside 'read_shared'.
EXCLUDED_EXTENSIONS = frozenset({".dnf", ".sh", ".md", ".cpp", ".py"})
print_lock        = Lock()

def get_proc_count():
    try:
        result = subprocess.run(['nproc'], capture_output=True, text=True, check=True)
        return int(result.stdout.strip())
    except Exception:
        return os.cpu_count() or 1

def clean_file(filepath):
    """Removes existing RUN/CHECK lines AND trailing newlines from the file."""
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        filtered_lines = [
            line for line in lines if not (
                line.lstrip().startswith(RUN_PREFIX) or
                line.lstrip().startswith(CHECK_PREFIX)
            )
        ]

        if filtered_lines:
            filtered_lines[-1] = filtered_lines[-1].rstrip('\r\n')

        with open(filepath, 'w') as f:
            f.writelines(filtered_lines)

    except Exception as e:
        print_lock.acquire()
        print(f"File cleaning failure for {filepath}: {e}")
        print_lock.release()

def append_output(filepath, command_to_run, result, error_msg=None):
    """Formats and writes raw tool output, omitting blank lines."""
    # do not print stderr for cuda runs as the compiler output is liable to change
    if "--sptx" in command_to_run or "--ptx" in command_to_run:
        output_text = (result.stderr + result.stdout) if result else ""
    else:
        output_text = (result.stdout) if result else ""

    if error_msg:
        output_text += "\n" + error_msg

    output_text = output_text.rstrip()

    output = [f"\n{RUN_PREFIX}{command_to_run.rstrip()}\n"]

    if output_text:
        for line in output_text.splitlines():
            stripped_line = line.rstrip()
            if stripped_line:
                output.append(f"{CHECK_PREFIX}{stripped_line}\n")

    with open(filepath, 'a') as f:
        f.writelines(output)

def process_file_and_append(data):
    filepath, cmd_template, timeout = data
    clean_file(filepath)

    if 'sptx' in filepath:
        cmd_template = cmd_template.replace('{filepath}', '{filepath} --sptx')
    command_to_run = cmd_template.format(filepath=filepath)
    try:
        result = subprocess.run(command_to_run, shell=True, capture_output=True, text=True, timeout=timeout)
        append_output(filepath, command_to_run, result)
    except subprocess.TimeoutExpired:
        print_lock.acquire()
        print(f"   {COLOR_FAIL} Timeout after {timeout} seconds on command: \"{command_to_run}\"")
        print_lock.release()
        append_output(filepath, command_to_run, None, TIMEOUT_ERROR_MSG)
    except Exception as e:
        print_lock.acquire()
        print(f"Write/Process failure for {filepath}: {e}")
        print_lock.release()

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.abspath(os.getcwd()) != script_dir:
        sys.exit(
            "add_check.py must be run from the scripts directory, e.g.:\n"
            "  cd scripts && python3 ./add_check.py ../src/tests/... ...\n"
            f"(cwd is {os.getcwd()!r}, expected {script_dir!r})"
        )

    default_p = get_proc_count()
    parser = argparse.ArgumentParser(description="Parallel file processor.")
    parser.add_argument('target_directory', help='Directory to process.')
    parser.add_argument('-c', '--command', default='cat < "{filepath}"', help='Command template.')
    parser.add_argument('-p', '--processes', type=int, default=default_p, help=f'Workers (Default: {default_p}).')
    parser.add_argument('-t', '--timeout', type=float, default=None, help='Command timeout in seconds.')
    args = parser.parse_args()
    if not os.path.isdir(args.target_directory):
        sys.exit(f"Error: Directory '{args.target_directory}' does not exist.")
    search_path = os.path.join(args.target_directory, '**', '*')

    filepaths = []
    for f in glob(search_path, recursive=True):
        if os.path.isfile(f):
            filename = os.path.basename(f)
            _, ext = os.path.splitext(filename)

            if ext.lower() not in EXCLUDED_EXTENSIONS:
                filepaths.append(f)

    total = len(filepaths)
    if not total:
        print("No files found or all files excluded.")
        return
    print(f"Found {total} files. Using {args.processes} workers.")
    pool_data = [(filepath, args.command, args.timeout) for filepath in filepaths]
    try:
        with Pool(processes=args.processes) as pool:
            async_results = [pool.apply_async(process_file_and_append, args=(d,)) for d in pool_data]
            count = 0
            for res in async_results:
                res.get(timeout=9999999)
                count += 1
                sys.stdout.write(f"\rProgress: {count} / {total}")
                sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n\nUser interrupt received. Terminating workers...")
        pool.terminate()
        pool.join()
        sys.exit(1)
    print("\n" + "-" * 30)
    print("Script finished.")

if __name__ == "__main__":
    main()
