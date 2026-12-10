# =============================================================================
# benchmarks/lib/supervisor.py — POSIX Process-Group Safety & Watchdog Runner
# =============================================================================
#
# Enforces Tier-1 zero-overhead safety guardrails for all RockSQL benchmark
# subprocesses (`rocksql_bench_*`, `rocksql-server`, `pgbench`, `sample`):
#   - Pre-flight free disk space check (`ABORTED_LOW_DISK`).
#   - Isolated POSIX process groups (`start_new_session=True`) with optional
#     `nice` adjustment for `--safe` background throttling.
#   - Two-stage `SIGTERM -> 3s grace -> SIGKILL` (`os.killpg`) teardown on
#     timeouts (`ABORTED_TIMEOUT`), `SIGINT`/`SIGTERM` (`ABORTED_SIGINT` /
#     `ABORTED_SIGTERM`, escalating immediately on a repeated signal), and
#     runaway watchdogs.
#   - Lightweight 1 Hz watchdog polling aggregate process-group RSS
#     (`ABORTED_RSS_LIMIT`) and scratch directory byte usage
#     (`ABORTED_DISK_LIMIT`).
#   - `ManagedScratchDir` context manager + `atexit` registry guaranteeing
#     unconditional temp directory cleanup.
#
# Strictly Python stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import atexit
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BYTES_PER_KIB = 1024
_BYTES_PER_MIB = 1024 * 1024
_BYTES_PER_GIB = 1024 * 1024 * 1024
_WATCHDOG_INTERVAL_SEC = 1.0

_STATE_LOCK = threading.Lock()
_ACTIVE_PGIDS: set[int] = set()
_ACTIVE_SCRATCH_DIRS: set[Path] = set()


class GuardrailAbort(RuntimeError):
    """Structured abort raised when a safety guardrail halts a benchmark run."""

    def __init__(self, reason: str, message: str | None = None) -> None:
        self.reason = reason
        super().__init__(message or reason)


@dataclass(slots=True)
class GuardrailConfig:
    """Configuration governing pre-flight checks, timeouts, and watchdogs."""

    resource_profile: str = "full"
    min_free_disk_gb: float = 5.0
    timeout_sec: float = 600.0
    rss_hard_limit_mb: float | None = None
    scratch_limit_gb: float = 16.0
    nice_increment: int = 0


def register_active_pgid(pgid: int) -> None:
    """Register a child process group ID for emergency `atexit` cleanup."""
    with _STATE_LOCK:
        _ACTIVE_PGIDS.add(pgid)


def unregister_active_pgid(pgid: int) -> None:
    """Unregister a child process group ID after confirmed termination."""
    with _STATE_LOCK:
        _ACTIVE_PGIDS.discard(pgid)


def _cleanup_registered_resources() -> None:
    """Best-effort interpreter-exit teardown for active pgids and scratch dirs."""
    with _STATE_LOCK:
        pgids = list(_ACTIVE_PGIDS)
        scratch_dirs = list(_ACTIVE_SCRATCH_DIRS)
        _ACTIVE_PGIDS.clear()
        _ACTIVE_SCRATCH_DIRS.clear()

    for pgid in pgids:
        terminate_process_group(pgid, grace_sec=1.0, pgid=pgid)

    for scratch_path in scratch_dirs:
        shutil.rmtree(scratch_path, ignore_errors=True)


atexit.register(_cleanup_registered_resources)


def detect_host_ram_bytes() -> int:
    """Return physical host memory in bytes across macOS and Linux (0 if unknown)."""
    system = platform.system()
    if system == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                val = int(proc.stdout.strip())
                if val > 0:
                    return val
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    elif system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                text = meminfo.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"^MemTotal:\s+(\d+)\s+kB$", text, re.MULTILINE)
                if match:
                    return int(match.group(1)) * _BYTES_PER_KIB
            except (OSError, ValueError):
                pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except (AttributeError, OSError, ValueError):
        pass
    return 0


def effective_rss_limit_mb(guardrails: GuardrailConfig) -> float | None:
    """Resolve the emergency RSS hard limit in MiB (default: 75% of host RAM)."""
    if guardrails.rss_hard_limit_mb is not None:
        return (
            float(guardrails.rss_hard_limit_mb)
            if guardrails.rss_hard_limit_mb > 0.0
            else None
        )
    host_ram = detect_host_ram_bytes()
    if host_ram <= 0:
        return None
    return (0.75 * float(host_ram)) / float(_BYTES_PER_MIB)


def check_free_disk_space(path: Path, min_free_gb: float) -> None:
    """Verify at least `min_free_gb` GiB free on the filesystem containing `path`."""
    if min_free_gb <= 0.0:
        return

    probe = Path(path)
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    if not probe.exists():
        probe = Path("/")

    usage = shutil.disk_usage(probe)
    free_gb = float(usage.free) / float(_BYTES_PER_GIB)
    if free_gb < min_free_gb:
        raise GuardrailAbort(
            "ABORTED_LOW_DISK",
            f"Insufficient free disk space at {probe}: "
            f"{free_gb:.2f} GiB available < {min_free_gb:.2f} GiB required",
        )


def _try_reap_pid(pid: int) -> None:
    """Reap a direct child PID non-blockingly so zombies do not keep pgid alive."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    except OSError:
        pass


def _pgid_alive(pgid: int, leader_pid: int) -> bool:
    """Return True if any live process remains in `pgid`."""
    _try_reap_pid(leader_pid)
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_process_group(
    pid: int,
    grace_sec: float = 3.0,
    *,
    pgid: int | None = None,
    abort_event: threading.Event | None = None,
) -> None:
    """Terminate an entire POSIX process group with `SIGTERM -> grace -> SIGKILL`.

    Note: If the session/group leader `pid` already exited and was reaped while
    grandchild processes remain alive in its process group, `os.getpgid(pid)`
    raises `ProcessLookupError` even though `pgid == pid` still holds active
    descendants; falling back to `pgid = pid` ensures those grandchildren are
    killed too.
    """
    if pgid is not None:
        target_pgid = pgid
    else:
        try:
            target_pgid = os.getpgid(pid)
        except ProcessLookupError:
            target_pgid = pid

    if target_pgid <= 0:
        return

    if not _pgid_alive(target_pgid, pid):
        unregister_active_pgid(target_pgid)
        return

    try:
        os.killpg(target_pgid, signal.SIGTERM)
    except ProcessLookupError:
        _try_reap_pid(pid)
        unregister_active_pgid(target_pgid)
        return
    except PermissionError:
        pass

    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        if not _pgid_alive(target_pgid, pid):
            unregister_active_pgid(target_pgid)
            return
        if abort_event is not None and abort_event.is_set():
            break
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    if _pgid_alive(target_pgid, pid):
        try:
            os.killpg(target_pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass
        kill_deadline = time.monotonic() + 1.0
        while time.monotonic() < kill_deadline:
            if not _pgid_alive(target_pgid, pid):
                break
            time.sleep(0.02)

    _try_reap_pid(pid)
    unregister_active_pgid(target_pgid)


def _measure_pgid_rss_mb(pgid: int) -> float:
    """Measure aggregate RSS in MiB across all processes belonging to `pgid`."""
    try:
        proc = subprocess.run(
            ["ps", "-o", "pid=,pgid=,rss=", "-ax"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0

    if proc.returncode != 0:
        return 0.0

    total_kib = 0
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            row_pgid = int(parts[1])
            row_rss_kib = int(parts[2])
        except ValueError:
            continue
        if row_pgid == pgid and row_rss_kib > 0:
            total_kib += row_rss_kib

    return float(total_kib) / 1024.0


def _measure_dir_size_bytes(root: Path) -> int:
    """Compute cumulative regular-file bytes under `root`, ignoring races."""
    if not root.exists():
        return 0

    total = 0
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


class ManagedScratchDir:
    """Context manager creating `.tmp_run_<pid>_<nonce>/` and cleaning unconditionally."""

    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        prefix: str = ".tmp_run_",
    ) -> None:
        root = (
            Path(base_dir)
            if base_dir is not None
            else (_REPO_ROOT / "benchmarks" / "results")
        )
        root.mkdir(parents=True, exist_ok=True)
        nonce = secrets.token_hex(4)
        self.path = root / f"{prefix}{os.getpid()}_{nonce}"
        self.path.mkdir(parents=True, exist_ok=True)
        with _STATE_LOCK:
            _ACTIVE_SCRATCH_DIRS.add(self.path)

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Unconditionally remove the scratch directory and unregister it."""
        with _STATE_LOCK:
            _ACTIVE_SCRATCH_DIRS.discard(self.path)
        shutil.rmtree(self.path, ignore_errors=True)


def _drain_stream(stream: Any, chunks: list[str]) -> None:
    """Read `stream` to EOF on a background thread to prevent OS pipe deadlock."""
    try:
        data = stream.read()
        if data:
            chunks.append(data)
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def run_supervised(
    cmd: Sequence[str],
    *,
    guardrails: GuardrailConfig,
    scratch_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    capture_output: bool = False,
    cleanup_scratch_on_abort: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute `cmd` in an isolated process group under Tier-1 safety guardrails.

    Invariants:
      - `start_new_session=True` places the child and all descendants in a
        dedicated process group (`pgid == proc.pid`) so `SIGTERM`/`SIGKILL`
        never leaks orphaned grandchildren.
      - When `capture_output=True`, daemon reader threads drain stdout/stderr
        continuously so large outputs never stall on a full 64 KiB pipe while the
        1 Hz watchdog is polling.
      - First `SIGINT` or `SIGTERM` triggers `SIGTERM` + up to 3s grace; a
        repeated signal during teardown escalates immediately to `SIGKILL`.
    """
    cmd_list = [str(part) for part in cmd]
    proc_env = dict(os.environ) if env is not None else None
    if proc_env is not None and env is not None:
        proc_env.update({str(k): str(v) for k, v in env.items()})

    abort_signal_event = threading.Event()
    force_kill_event = threading.Event()
    abort_signal_num = 0
    signal_count = 0

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint_handler: Any = None
    prev_sigterm_handler: Any = None

    def _handle_abort_signal(signum: int, _frame: Any) -> None:
        nonlocal abort_signal_num, signal_count
        signal_count += 1
        if abort_signal_num == 0:
            abort_signal_num = signum
        abort_signal_event.set()
        if signal_count >= 2:
            force_kill_event.set()

    if is_main_thread:
        prev_sigint_handler = signal.getsignal(signal.SIGINT)
        prev_sigterm_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_abort_signal)
        signal.signal(signal.SIGTERM, _handle_abort_signal)

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    stdout_thread: threading.Thread | None = None
    stderr_thread: threading.Thread | None = None
    proc: subprocess.Popen[str] | None = None
    pgid = 0
    aborted = False

    try:
        proc = subprocess.Popen(
            cmd_list,
            cwd=str(cwd) if cwd is not None else None,
            env=proc_env,
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        pgid = proc.pid
        register_active_pgid(pgid)

        if guardrails.nice_increment > 0:
            try:
                cur_prio = os.getpriority(os.PRIO_PGRP, pgid)
                os.setpriority(
                    os.PRIO_PGRP,
                    pgid,
                    min(19, cur_prio + guardrails.nice_increment),
                )
            except OSError:
                pass

        if capture_output:
            if proc.stdout is not None:
                stdout_thread = threading.Thread(
                    target=_drain_stream,
                    args=(proc.stdout, stdout_chunks),
                    daemon=True,
                )
                stdout_thread.start()
            if proc.stderr is not None:
                stderr_thread = threading.Thread(
                    target=_drain_stream,
                    args=(proc.stderr, stderr_chunks),
                    daemon=True,
                )
                stderr_thread.start()

        start_ts = time.monotonic()
        timeout_deadline = (
            start_ts + guardrails.timeout_sec
            if guardrails.timeout_sec > 0.0
            else float("inf")
        )
        next_watchdog_ts = start_ts + _WATCHDOG_INTERVAL_SEC

        rss_limit_mb = effective_rss_limit_mb(guardrails)
        required_rss_breaches = 2 if guardrails.rss_hard_limit_mb is None else 1
        rss_breach_count = 0

        scratch_limit_bytes = (
            int(guardrails.scratch_limit_gb * float(_BYTES_PER_GIB))
            if (scratch_dir is not None and guardrails.scratch_limit_gb > 0.0)
            else 0
        )

        returncode: int | None = None
        while True:
            if abort_signal_event.is_set():
                aborted = True
                terminate_process_group(
                    proc.pid,
                    grace_sec=3.0,
                    pgid=pgid,
                    abort_event=force_kill_event,
                )
                if abort_signal_num == signal.SIGTERM:
                    raise GuardrailAbort(
                        "ABORTED_SIGTERM",
                        f"Interrupted by SIGTERM while running {cmd_list[0]}",
                    )
                raise GuardrailAbort(
                    "ABORTED_SIGINT",
                    f"Interrupted by SIGINT while running {cmd_list[0]}",
                )

            now = time.monotonic()
            if now >= timeout_deadline:
                aborted = True
                terminate_process_group(proc.pid, grace_sec=3.0, pgid=pgid)
                raise GuardrailAbort(
                    "ABORTED_TIMEOUT",
                    f"Command exceeded timeout of {guardrails.timeout_sec:.1f}s: "
                    f"{cmd_list[0]}",
                )

            if now >= next_watchdog_ts:
                next_watchdog_ts = now + _WATCHDOG_INTERVAL_SEC
                if rss_limit_mb is not None:
                    rss_mb = _measure_pgid_rss_mb(pgid)
                    if rss_mb > rss_limit_mb:
                        rss_breach_count += 1
                        if rss_breach_count >= required_rss_breaches:
                            aborted = True
                            terminate_process_group(proc.pid, grace_sec=3.0, pgid=pgid)
                            raise GuardrailAbort(
                                "ABORTED_RSS_LIMIT",
                                f"Process group {pgid} RSS {rss_mb:.1f} MiB "
                                f"exceeded hard limit {rss_limit_mb:.1f} MiB",
                            )
                    else:
                        rss_breach_count = 0

                if scratch_dir is not None and scratch_limit_bytes > 0:
                    used_bytes = _measure_dir_size_bytes(scratch_dir)
                    if used_bytes > scratch_limit_bytes:
                        aborted = True
                        terminate_process_group(proc.pid, grace_sec=3.0, pgid=pgid)
                        used_mb = used_bytes / float(_BYTES_PER_MIB)
                        limit_mb = scratch_limit_bytes / float(_BYTES_PER_MIB)
                        raise GuardrailAbort(
                            "ABORTED_DISK_LIMIT",
                            f"Scratch dir {scratch_dir} used {used_mb:.1f} MiB "
                            f"> limit {limit_mb:.1f} MiB",
                        )

            slice_sec = min(
                0.1,
                max(0.01, timeout_deadline - now),
                max(0.01, next_watchdog_ts - now),
            )
            try:
                returncode = proc.wait(timeout=slice_sec)
                break
            except subprocess.TimeoutExpired:
                continue
            except KeyboardInterrupt as exc:
                aborted = True
                terminate_process_group(
                    proc.pid,
                    grace_sec=3.0,
                    pgid=pgid,
                    abort_event=force_kill_event,
                )
                raise GuardrailAbort(
                    "ABORTED_SIGINT",
                    f"Interrupted by KeyboardInterrupt while running {cmd_list[0]}",
                ) from exc

        if stdout_thread is not None:
            stdout_thread.join(timeout=2.0)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)

        unregister_active_pgid(pgid)
        return subprocess.CompletedProcess(
            args=cmd_list,
            returncode=returncode if returncode is not None else 0,
            stdout="".join(stdout_chunks) if capture_output else "",
            stderr="".join(stderr_chunks) if capture_output else "",
        )
    except BaseException:
        aborted = True
        if proc is not None:
            terminate_process_group(
                proc.pid,
                grace_sec=3.0,
                pgid=pgid or proc.pid,
                abort_event=force_kill_event,
            )
        if stdout_thread is not None:
            stdout_thread.join(timeout=1.0)
        if stderr_thread is not None:
            stderr_thread.join(timeout=1.0)
        raise
    finally:
        if pgid:
            unregister_active_pgid(pgid)
        if aborted and cleanup_scratch_on_abort and scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        if is_main_thread:
            if prev_sigint_handler is not None:
                signal.signal(signal.SIGINT, prev_sigint_handler)
            if prev_sigterm_handler is not None:
                signal.signal(signal.SIGTERM, prev_sigterm_handler)
