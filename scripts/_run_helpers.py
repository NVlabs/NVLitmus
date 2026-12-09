# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess + Ctrl+C cleanup helpers shared by run_tests.py and filecheck_runner.py.

Each spawned child gets its own session (`start_new_session=True`), so the test
runner can kill the whole subtree (e.g. `nvlitmus` -> `nvcc` -> `cc1`/`ptxas`)
with a single `os.killpg`, so Ctrl+C or a timeout leaves no orphan compilers.
"""

import os
import signal
import subprocess
import sys
import threading
from subprocess import CompletedProcess, Popen, TimeoutExpired

_live_procs: "set[Popen]" = set()
_lock = threading.Lock()
_interrupted = threading.Event()
_handler_installed = False
_handler_lock = threading.Lock()

def is_interrupted() -> bool:
    return _interrupted.is_set()


def _kill_group(p: Popen, sig: int) -> None:
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:
        pass


def _drain_and_reap(p: Popen, grace: float = 2.0):
    """SIGTERM the group, wait briefly, SIGKILL stragglers, drain pipes."""
    _kill_group(p, signal.SIGTERM)
    try:
        return p.communicate(timeout=grace)
    except TimeoutExpired:
        _kill_group(p, signal.SIGKILL)
        return p.communicate()


def run_with_killpg(
    cmd,
    *,
    shell: bool = False,
    timeout=None,
    capture_output: bool = True,
    text: bool = False,
    input=None,
) -> CompletedProcess:
    """Drop-in-ish replacement for `subprocess.run` that puts the child in its
    own session and kills the whole group on Ctrl+C or timeout.

    Re-raises `subprocess.TimeoutExpired` so callers (e.g. filecheck_runner)
    can keep their existing exception path.
    """
    if _interrupted.is_set():
        return CompletedProcess(args=cmd, returncode=130, stdout=None, stderr=None)

    stdout = subprocess.PIPE if capture_output else None
    stderr = subprocess.PIPE if capture_output else None
    stdin = subprocess.PIPE if input is not None else None

    p = Popen(
        cmd,
        shell=shell,
        stdout=stdout,
        stderr=stderr,
        stdin=stdin,
        text=text,
        start_new_session=True,
    )
    with _lock:
        _live_procs.add(p)
    try:
        try:
            out, err = p.communicate(input=input, timeout=timeout)
        except TimeoutExpired:
            _drain_and_reap(p)
            raise
        if _interrupted.is_set() and p.returncode is None:
            _drain_and_reap(p)
        return CompletedProcess(
            args=cmd, returncode=p.returncode, stdout=out, stderr=err
        )
    finally:
        with _lock:
            _live_procs.discard(p)


def _sigint_handler(signum, frame):
    _interrupted.set()
    with _lock:
        victims = list(_live_procs)
    for p in victims:
        _kill_group(p, signal.SIGTERM)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    raise KeyboardInterrupt


def install_sigint_killpg_handler() -> None:
    """Install once per process; subsequent calls are no-ops."""
    global _handler_installed
    with _handler_lock:
        if _handler_installed:
            return
        signal.signal(signal.SIGINT, _sigint_handler)
        _handler_installed = True


def shutdown_executor_on_interrupt(executor) -> None:
    """Best-effort cancel of pending futures and SIGKILL escalation for
    survivors. Call from `except KeyboardInterrupt:` after the main loop."""
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        executor.shutdown(wait=False)
    with _lock:
        survivors = list(_live_procs)
    for p in survivors:
        _kill_group(p, signal.SIGKILL)
    sys.stderr.write("Interrupted; killed running tests.\n")
