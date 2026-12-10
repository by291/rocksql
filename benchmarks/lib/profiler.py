# =============================================================================
# benchmarks/lib/profiler.py — EXPLAIN & macOS sample / Linux perf Profiler
# =============================================================================
#
# Captures operator-level `EXPLAIN (ANALYZE, BUFFERS)` bottlenecks and steady-
# state CPU call-tree samples for Layer 1 (`micro`), Layer 2 (`macro`), and
# Layer 3 (`wire`) RockSQL benchmarks:
#   - For `macro`: runs `--explain --warmup 1 --runs 1 --json-out` first
#     (seeding `.data_cache` via `--reuse-data`), then launches `--steady-seconds`
#     so OS sampling hits pure query execution instead of setup.
#   - For `micro`: probes `rocksql_bench_*` binaries via `--benchmark_list_tests`
#     and launches the matching binary with `--benchmark_min_time`.
#   - For `wire`: starts `_ManagedWireServer` (reusing `.data_cache/wire` when
#     fingerprints match, or loading `wire_accounts` into scratch; allocating a
#     short `/tmp` UDS dir for UDS cases), runs `pgbench` steady load, and
#     attaches `/usr/bin/sample` (with reactor/worker/RocksDB thread-role
#     breakdown) or `perf` to `rocksql-server`.
#   - Attaches `/usr/bin/sample` on macOS (or `perf record`/`perf report` on
#     Linux), saves raw traces under `benchmarks/results/profiles/`, parses
#     Top-15 hot C++ self-sampled frames highlighting `rocksql::` symbols, and
#     degrades gracefully when OS profiling tools are absent.
#
# Strictly Python stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import contextlib
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.lib.supervisor import (
    GuardrailConfig,
    ManagedScratchDir,
    register_active_pgid,
    run_supervised,
    terminate_process_group,
    unregister_active_pgid,
)
from benchmarks.lib.wire_runner import (
    _SCALE_SETTINGS,
    _WIRE_DIR,
    _build_server_resource_flags,
    _initialize_wire_dataset,
    _ManagedWireServer,
    _read_pgbench_log_latencies_ms,
    _WireCaseSpec,
    find_pgbench_binary,
    match_wire_cases,
    parse_pgbench_output,
)

_MICRO_BINARIES = (
    "rocksql_bench_storage_runtime",
    "rocksql_bench_columnar_exec",
    "rocksql_bench_txn_engine",
)

_CALLGRAPH_LINE_RE = re.compile(r"^([ +!:|]*?)(\d+)\s+(.+?)\s*$")
_TOP_OF_STACK_RE = re.compile(r"^\s*(.+?)\s{2,}(\d+)\s*$")
_TOTAL_STACK_RE = re.compile(r"^\s*(\d+)\s+(.+?)\s*$")
_PERF_LINE_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)%\s+(\d+)\s+\S+\s+\S+\s+\[.\]\s+(.+?)\s*$"
)
_MAIN_FRAME_RE = re.compile(r"\bmain\b")
_THREAD_ROLE_ORDER = ("reactor", "worker", "rocksdb_bg", "main", "other")
_ENTRY_FRAME_DEPTH_LIMIT = 8

# Idle synchronization / kernel-wait frames that dominate sleeping worker
# threads in `CooperativeScheduler` / RocksDB thread pools.
_IDLE_FRAME_PREFIXES = (
    "__psynch_cvwait",
    "__psynch_mutexwait",
    "_pthread_cond_wait",
    "kevent",
    "mach_msg",
    "semaphore_wait",
    "__semwait_signal",
    "__workq_kernreturn",
    "swtch_pri",
    "nanosleep",
    "__select",
    "poll",
    "???",
)


def find_profiler_tool() -> tuple[str, Path] | None:
    """Locate macOS `/usr/bin/sample` or Linux `perf`, or return `None`."""
    system = platform.system()
    if system == "Darwin":
        for candidate in (
            Path("/usr/bin/sample"),
            *([Path(p)] if (p := shutil.which("sample")) is not None else []),
        ):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return ("sample", candidate)
        return None

    if system == "Linux":
        perf_bin = shutil.which("perf")
        if perf_bin:
            path = Path(perf_bin)
            if path.is_file() and os.access(path, os.X_OK):
                return ("perf", path)
        return None

    return None


def _clean_sample_symbol(raw_frame: str) -> str:
    """Strip macOS `(in <binary>) + <offset> [0xaddr] file:line` suffixes."""
    cleaned = re.sub(r"\s+\(in\s+[^)]+\).*$", "", raw_frame).strip()
    return cleaned or raw_frame.strip()


def _is_idle_or_unknown_frame(symbol: str) -> bool:
    """Return True if `symbol` is an idle OS wait syscall or unresolved frame."""
    return any(symbol.startswith(prefix) for prefix in _IDLE_FRAME_PREFIXES)


def _rank_hot_frames(
    counts: dict[str, int],
    *,
    top_n: int,
) -> list[tuple[int, str]]:
    """Sort frame counts descending, filtering idle wait frames unless empty."""
    if not counts or top_n <= 0:
        return []

    non_idle = [
        (cnt, sym)
        for sym, cnt in counts.items()
        if cnt > 0 and not _is_idle_or_unknown_frame(sym)
    ]
    items = (
        non_idle if non_idle else [(cnt, sym) for sym, cnt in counts.items() if cnt > 0]
    )
    items.sort(key=lambda item: (-item[0], item[1]))
    return items[:top_n]


def _parse_callgraph_self_counts(lines: list[str]) -> dict[str, int]:
    """Compute exclusive self-sample counts from a macOS `Call graph:` section.

    `sample` formats call trees with fixed 2-char indentation per call depth
    using `[ +!:|]` tree connectors and inclusive sample counts. Maintaining an
    active depth stack lets us attribute `node_count - sum(child_counts)`
    directly to each frame, capturing both `< 5` and `>= 5` hot frames across
    threads.
    """
    # Stack entries: [depth, count, symbol, is_thread_header, children_sum]
    stack: list[list[Any]] = []
    self_counts: dict[str, int] = {}

    def _pop_one() -> None:
        node = stack.pop()
        depth, count, symbol, is_thread, children_sum = node
        del depth
        if not is_thread and symbol:
            self_val = max(0, count - children_sum)
            if self_val > 0:
                self_counts[symbol] = self_counts.get(symbol, 0) + self_val

    for raw_line in lines:
        if not raw_line.strip():
            continue
        match = _CALLGRAPH_LINE_RE.match(raw_line)
        if not match:
            continue
        prefix, count_str, raw_frame = match.groups()
        depth = len(prefix)
        count = int(count_str)
        is_thread = raw_frame.startswith("Thread_")
        symbol = "" if is_thread else _clean_sample_symbol(raw_frame)

        while stack and stack[-1][0] >= depth:
            _pop_one()
        if stack:
            stack[-1][4] += count
        stack.append([depth, count, symbol, is_thread, 0])

    while stack:
        _pop_one()

    return self_counts


def parse_macos_sample_hot_frames(
    sample_text: str,
    top_n: int = 15,
) -> list[tuple[int, str]]:
    """Extract top self-sampled C++ frames from `/usr/bin/sample` output."""
    section = ""
    callgraph_lines: list[str] = []
    top_of_stack_counts: dict[str, int] = {}
    total_stack_counts: dict[str, int] = {}

    for line in sample_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Call graph:"):
            section = "callgraph"
            continue
        if stripped.startswith("Total number in stack"):
            section = "total_stack"
            continue
        if stripped.startswith("Sort by top of stack"):
            section = "top_of_stack"
            continue
        if stripped.startswith("Binary Images:"):
            section = "binary_images"
            continue

        if section == "callgraph":
            callgraph_lines.append(line)
        elif section == "top_of_stack":
            match = _TOP_OF_STACK_RE.match(line)
            if match:
                sym = _clean_sample_symbol(match.group(1))
                cnt = int(match.group(2))
                top_of_stack_counts[sym] = top_of_stack_counts.get(sym, 0) + cnt
        elif section == "total_stack":
            match = _TOTAL_STACK_RE.match(line)
            if match:
                cnt = int(match.group(1))
                sym = _clean_sample_symbol(match.group(2))
                total_stack_counts[sym] = total_stack_counts.get(sym, 0) + cnt

    if callgraph_lines:
        callgraph_counts = _parse_callgraph_self_counts(callgraph_lines)
        ranked = _rank_hot_frames(callgraph_counts, top_n=top_n)
        if ranked:
            return ranked

    if top_of_stack_counts:
        ranked = _rank_hot_frames(top_of_stack_counts, top_n=top_n)
        if ranked:
            return ranked

    return _rank_hot_frames(total_stack_counts, top_n=top_n)


def _extract_callgraph_lines(sample_text: str) -> list[str]:
    """Return lines belonging to the `Call graph:` section of `/usr/bin/sample`."""
    in_callgraph = False
    callgraph_lines: list[str] = []
    for line in sample_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Call graph:"):
            in_callgraph = True
            continue
        if stripped.startswith(
            ("Total number in stack", "Sort by top of stack", "Binary Images:")
        ):
            if in_callgraph:
                break
            continue
        if in_callgraph:
            callgraph_lines.append(line)
    return callgraph_lines


def _classify_thread_role(header: str, entry_frames: list[str]) -> str:
    """Classify a macOS sample thread strictly from its header and top entry frames.

    Worker threads running `RunOnScheduler` frequently contain `asio::io_context`
    or `asio::post` (and `rocksdb::`) in deep call frames, so classification
    inspects only the thread header and the first `_ENTRY_FRAME_DEPTH_LIMIT`
    frames after `thread_start` / `_pthread_start`.
    """
    if "com.apple.main-thread" in header:
        return "main"
    for frame in entry_frames:
        if (
            "PgServer" in frame
            or "asio::detail::scheduler::run" in frame
            or "kqueue_reactor" in frame
        ):
            return "reactor"
    for frame in entry_frames:
        if "CooperativeScheduler" in frame:
            return "worker"
    for frame in entry_frames:
        if "rocksdb::" in frame:
            return "rocksdb_bg"
    if any(
        "com.apple.main-thread" in frame or _MAIN_FRAME_RE.search(frame)
        for frame in entry_frames
    ):
        return "main"
    return "other"


def parse_macos_sample_thread_roles(sample_text: str) -> list[dict[str, Any]]:
    """Parse per-thread roles and active/idle sample counts from `sample` Call graph."""
    callgraph_lines = _extract_callgraph_lines(sample_text)
    if not callgraph_lines:
        return []

    threads: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    # Stack entries: [indent_depth, count, symbol, is_thread, children_sum]
    stack: list[list[Any]] = []

    def _pop_one() -> None:
        node = stack.pop()
        _depth, count, symbol, is_thread, children_sum = node
        if not is_thread and symbol and current is not None:
            self_val = max(0, count - children_sum)
            if self_val > 0:
                if _is_idle_or_unknown_frame(symbol):
                    current["idle_samples"] += self_val
                else:
                    current["active_samples"] += self_val

    def _finalize_current() -> None:
        while stack:
            _pop_one()
        if current is None:
            return
        total = current["total_samples"]
        active = current["active_samples"]
        idle = current["idle_samples"]
        role = _classify_thread_role(
            current["header"],
            current["entry_frames"],
        )
        threads.append(
            {
                "thread_id": current["thread_id"],
                "role": role,
                "total_samples": total,
                "active_samples": active,
                "idle_samples": idle,
                "busy_pct": (100.0 * active / total) if total > 0 else 0.0,
            }
        )

    for raw_line in callgraph_lines:
        if not raw_line.strip():
            continue
        match = _CALLGRAPH_LINE_RE.match(raw_line)
        if not match:
            continue
        prefix, count_str, raw_frame = match.groups()
        indent_depth = len(prefix)
        count = int(count_str)
        is_thread = raw_frame.startswith("Thread_")

        if is_thread:
            _finalize_current()
            thread_id = raw_frame.split(None, 1)[0]
            current = {
                "thread_id": thread_id,
                "header": raw_frame,
                "total_samples": count,
                "active_samples": 0,
                "idle_samples": 0,
                "anchor_tree_depth": 0,
                "entry_frames": [],
            }
            stack.append([indent_depth, count, "", True, 0])
            continue

        if current is None:
            continue

        while stack and stack[-1][0] >= indent_depth:
            _pop_one()
        if stack:
            stack[-1][4] += count

        tree_depth = len(stack)
        symbol = _clean_sample_symbol(raw_frame)
        head_tok = symbol.split(None, 1)[0] if symbol else ""
        if tree_depth <= 4 and head_tok in ("thread_start", "_pthread_start"):
            current["anchor_tree_depth"] = tree_depth
        elif (
            current["anchor_tree_depth"]
            < tree_depth
            <= current["anchor_tree_depth"] + _ENTRY_FRAME_DEPTH_LIMIT
        ):
            current["entry_frames"].append(symbol)

        stack.append([indent_depth, count, symbol, False, 0])

    _finalize_current()
    return threads


def parse_linux_perf_hot_frames(
    perf_text: str,
    top_n: int = 15,
) -> list[tuple[int, str]]:
    """Extract top sampled symbols from `perf report --stdio -n` output."""
    counts: dict[str, int] = {}
    for line in perf_text.splitlines():
        if line.lstrip().startswith("#") or not line.strip():
            continue
        match = _PERF_LINE_RE.match(line)
        if not match:
            continue
        samples = int(match.group(2))
        symbol = match.group(3).strip()
        if samples > 0 and symbol:
            counts[symbol] = counts.get(symbol, 0) + samples
    return _rank_hot_frames(counts, top_n=top_n)


def _resolve_micro_binary(
    *,
    build_dir: Path,
    filter_regex: str,
    guardrails: GuardrailConfig,
) -> Path:
    """Find which Layer 1 micro benchmark binary contains tests matching `filter_regex`."""
    existing_bins: list[Path] = []
    for name in _MICRO_BINARIES:
        candidate = build_dir / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            existing_bins.append(candidate)

    if not existing_bins:
        raise FileNotFoundError(
            f"No compiled micro benchmark binaries found under {build_dir}"
        )

    for binary in existing_bins:
        proc = run_supervised(
            [
                str(binary),
                f"--benchmark_filter={filter_regex}",
                "--benchmark_list_tests=true",
            ],
            guardrails=guardrails,
            capture_output=True,
        )
        if proc.returncode == 0:
            tests = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if tests:
                return binary

    raise ValueError(
        f"No micro benchmark matched filter {filter_regex!r} across "
        f"{[b.name for b in existing_bins]}"
    )


def _format_explain_section(explain_results: list[dict[str, Any]]) -> str:
    """Render a readable terminal summary of EXPLAIN operators and counters."""
    lines: list[str] = ["=== EXPLAIN (ANALYZE, BUFFERS) Operator Breakdown ==="]
    for item in explain_results:
        bench_id = str(item.get("id", "unknown"))
        stats = item.get("stats") or {}
        counters = item.get("counters") or {}
        median = float(stats.get("median", 0.0)) if isinstance(stats, dict) else 0.0
        unit = str(item.get("unit", "ms"))
        lines.append(f"Case: {bench_id} ({median:.2f} {unit})")

        interesting_counters = [
            f"{k}={counters[k]:.0f}"
            if k.endswith("_bytes")
            else f"{k}={counters[k]:.2f}"
            for k in (
                "pax_bytes",
                "storage_read_bytes",
                "spill_bytes",
                "peak_mem_bytes",
                "io_wait_ms",
                "cache_hit_ratio",
            )
            if isinstance(counters, dict) and k in counters
        ]
        if interesting_counters:
            lines.append(f"  Counters: {', '.join(interesting_counters)}")

        top_ops = item.get("explain_top_ops") or []
        if top_ops:
            lines.append("  Top-5 Slowest Operators:")
            for idx, op in enumerate(top_ops[:5], start=1):
                op_name = str(op.get("op", ""))
                time_ms = float(op.get("time_ms", 0.0))
                rows = int(op.get("rows", 0))
                lines.append(
                    f"    {idx}. {time_ms:8.2f} ms | rows={rows:<10d} | {op_name}"
                )
        else:
            lines.append("  (No per-operator EXPLAIN timing captured)")
    return "\n".join(lines)


def _format_thread_roles_section(thread_roles: list[dict[str, Any]]) -> str:
    """Summarize per-role thread count, active samples, CPU share %, and reactor busy %."""
    lines: list[str] = ["=== Thread Role Breakdown (macOS sample) ==="]
    if not thread_roles:
        lines.append("  (No thread call-graph data parsed from trace)")
        return "\n".join(lines)

    total_active = sum(int(t.get("active_samples", 0)) for t in thread_roles)
    by_role: dict[str, list[dict[str, Any]]] = {}
    for entry in thread_roles:
        role = str(entry.get("role", "other"))
        by_role.setdefault(role, []).append(entry)

    ordered_roles = [r for r in _THREAD_ROLE_ORDER if r in by_role]
    for role in sorted(by_role):
        if role not in ordered_roles:
            ordered_roles.append(role)

    for role in ordered_roles:
        entries = by_role[role]
        role_active = sum(int(e.get("active_samples", 0)) for e in entries)
        role_idle = sum(int(e.get("idle_samples", 0)) for e in entries)
        cpu_share = (100.0 * role_active / total_active) if total_active > 0 else 0.0
        lines.append(
            f"  {role:<11s} | threads={len(entries):2d} | active={role_active:6d} | "
            f"idle={role_idle:6d} | cpu_share={cpu_share:5.1f}%"
        )

    reactors = by_role.get("reactor", [])
    if reactors:
        lines.append("Reactor Per-Thread Busy %:")
        for idx, entry in enumerate(reactors, start=1):
            tid = str(entry.get("thread_id", f"reactor_{idx}"))
            active = int(entry.get("active_samples", 0))
            total = int(entry.get("total_samples", 0))
            busy_pct = float(
                entry.get(
                    "busy_pct",
                    (100.0 * active / total) if total > 0 else 0.0,
                )
            )
            lines.append(
                f"  {idx:2d}. {tid:<16s} busy={busy_pct:5.1f}% "
                f"({active}/{total} samples)"
            )
    return "\n".join(lines)


def _format_pgbench_summary_section(
    pgbench_summary: dict[str, Any],
    *,
    case: _WireCaseSpec,
) -> str:
    """Render concise `pgbench` TPS and latency summary for `profile wire`."""
    stats = pgbench_summary.get("stats") or {}
    counters = pgbench_summary.get("counters") or {}
    tps = float(stats.get("mean", 0.0)) if isinstance(stats, dict) else 0.0
    lat_avg = float(counters.get("latency_avg_ms", 0.0))
    p50_ms = float(counters.get("p50_ms", lat_avg))
    p99_ms = float(counters.get("p99_ms", lat_avg))
    txns = int(float(counters.get("transactions", 0.0)))
    errors = int(float(counters.get("error_count", 0.0)))
    wal_mode = "sync" if case.sync_wal else "async"
    return "\n".join(
        [
            "=== Wire Workload Summary ===",
            (
                f"Case: {case.bench_id} (transport={case.transport}, "
                f"protocol={case.protocol}, clients={case.clients}, wal={wal_mode})"
            ),
            (
                f"  TPS={tps:.2f} | lat_avg={lat_avg:.3f} ms | "
                f"p50={p50_ms:.3f} ms | p99={p99_ms:.3f} ms | "
                f"txns={txns} | errors={errors}"
            ),
        ]
    )


def _format_hot_frames_section(
    hot_frames: list[tuple[int, str]],
    *,
    tool_name: str,
    trace_path: Path,
) -> str:
    """Render Top-15 sampled CPU frames, marking `rocksql::` symbols."""
    lines: list[str] = [
        f"=== CPU Hotspot Profile ({tool_name}) ===",
        f"Trace saved: {trace_path}",
    ]
    if not hot_frames:
        lines.append("  (No hot frames parsed from trace)")
        return "\n".join(lines)

    total_shown = sum(cnt for cnt, _ in hot_frames)
    lines.append("Top-15 Hot C++ Frames (self samples):")
    for idx, (cnt, sym) in enumerate(hot_frames, start=1):
        pct = (100.0 * cnt / total_shown) if total_shown > 0 else 0.0
        tag = "[rocksql]" if "rocksql::" in sym else "         "
        lines.append(f"  {idx:2d}. {cnt:5d} ({pct:5.1f}%) {tag} {sym}")
    return "\n".join(lines)


def _drain_pipe_lines(pipe: Any, out: list[str]) -> None:
    """Continuously drain child stderr so steady-state target never pipe-blocks."""
    try:
        data = pipe.read()
        if data:
            out.append(data)
    except OSError:
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def _sample_target_pid(
    *,
    pid: int,
    tool_name: str,
    tool_bin: Path,
    duration_sec: int,
    trace_path: Path,
    profiles_dir: Path,
    ts_slug: str,
    slug_clean: str,
    guardrails: GuardrailConfig,
) -> tuple[
    list[tuple[int, str]],
    list[tuple[int, str]],
    list[dict[str, Any]],
    str | None,
]:
    """Attach macOS `sample` or Linux `perf` to `pid` and parse hotspots/roles."""
    sample_guardrails = GuardrailConfig(
        resource_profile=guardrails.resource_profile,
        min_free_disk_gb=guardrails.min_free_disk_gb,
        timeout_sec=max(guardrails.timeout_sec, float(duration_sec + 30)),
        rss_hard_limit_mb=guardrails.rss_hard_limit_mb,
        scratch_limit_gb=guardrails.scratch_limit_gb,
        nice_increment=0,
    )

    if tool_name == "sample":
        sample_proc = run_supervised(
            [
                str(tool_bin),
                str(pid),
                str(duration_sec),
                "-mayDie",
                "-file",
                str(trace_path),
            ],
            guardrails=sample_guardrails,
            capture_output=True,
        )
        if sample_proc.returncode != 0 and not trace_path.is_file():
            raise RuntimeError(
                f"/usr/bin/sample failed (rc={sample_proc.returncode}):\n"
                f"{sample_proc.stdout}\n{sample_proc.stderr}"
            )
        trace_text = trace_path.read_text(encoding="utf-8", errors="replace")
        all_frames = parse_macos_sample_hot_frames(trace_text, top_n=200)
        thread_roles = parse_macos_sample_thread_roles(trace_text)
        return all_frames, all_frames[:15], thread_roles, None

    perf_data = profiles_dir / f"{ts_slug}_{slug_clean}.perf.data"
    try:
        rec_proc = run_supervised(
            [
                str(tool_bin),
                "record",
                "-F",
                "99",
                "-g",
                "-p",
                str(pid),
                "-o",
                str(perf_data),
                "--",
                "sleep",
                str(duration_sec),
            ],
            guardrails=sample_guardrails,
            capture_output=True,
        )
        if rec_proc.returncode != 0:
            raise RuntimeError(
                f"perf record failed (rc={rec_proc.returncode}):\n{rec_proc.stderr}"
            )
        rep_proc = run_supervised(
            [
                str(tool_bin),
                "report",
                "--stdio",
                "-n",
                "--no-children",
                "-i",
                str(perf_data),
            ],
            guardrails=sample_guardrails,
            capture_output=True,
        )
        if rep_proc.returncode != 0:
            detail = (rep_proc.stderr or rep_proc.stdout).strip()
            err_msg = (
                f"perf report failed (rc={rep_proc.returncode}): {detail}"
                if detail
                else f"perf report failed (rc={rep_proc.returncode})"
            )
            return [], [], [], err_msg

        trace_text = rep_proc.stdout
        trace_path.write_text(trace_text, encoding="utf-8")
        all_frames = parse_linux_perf_hot_frames(trace_text, top_n=200)
        return all_frames, all_frames[:15], [], None
    finally:
        perf_data.unlink(missing_ok=True)


def _run_wire_pgbench_and_sample(
    *,
    pgbench_bin: Path,
    pgbench_host: str,
    port: int,
    server_pid: int,
    case: _WireCaseSpec,
    scale_rows: int,
    duration_sec: int,
    log_prefix: Path,
    tool: tuple[str, Path] | None,
    trace_path: Path,
    profiles_dir: Path,
    ts_slug: str,
    slug_clean: str,
    guardrails: GuardrailConfig,
) -> tuple[
    dict[str, Any],
    list[tuple[int, str]],
    list[tuple[int, str]],
    list[dict[str, Any]],
    str | None,
]:
    """Launch `pgbench`, attach profiler after 1s warmup, and collect results."""
    hw_cores = os.cpu_count() or 4
    jobs = min(case.clients, max(1, min(8, hw_cores)))
    pgbench_duration = duration_sec + 2 if tool is not None else duration_sec
    pgbench_cmd = [
        str(pgbench_bin),
        "-n",
        "-h",
        pgbench_host,
        "-p",
        str(port),
        "-U",
        "rocksql",
        "-d",
        "rocksql",
        "-D",
        f"scale_rows={scale_rows}",
        "-D",
        f"nclients={case.clients}",
        "-M",
        case.protocol,
        "-c",
        str(case.clients),
        "-j",
        str(jobs),
        "-T",
        str(pgbench_duration),
        "-P",
        "1",
        "-l",
        "--log-prefix",
        str(log_prefix),
        "--sampling-rate",
        str(case.sampling_rate),
        "-f",
        str(_WIRE_DIR / case.script_name),
    ]

    all_frames: list[tuple[int, str]] = []
    hot_frames: list[tuple[int, str]] = []
    thread_roles: list[dict[str, Any]] = []
    perf_report_error: str | None = None

    pg_proc: subprocess.Popen[str] | None = None
    pg_pgid = 0
    pg_stdout_chunks: list[str] = []
    pg_stderr_chunks: list[str] = []
    pg_out_thread: threading.Thread | None = None
    pg_err_thread: threading.Thread | None = None

    try:
        pg_env = os.environ.copy()
        pg_env["PGSSLMODE"] = "disable"
        pg_proc = subprocess.Popen(
            pgbench_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=pg_env,
            start_new_session=True,
        )
        pg_pgid = pg_proc.pid
        register_active_pgid(pg_pgid)

        if pg_proc.stdout is not None:
            pg_out_thread = threading.Thread(
                target=_drain_pipe_lines,
                args=(pg_proc.stdout, pg_stdout_chunks),
                daemon=True,
            )
            pg_out_thread.start()
        if pg_proc.stderr is not None:
            pg_err_thread = threading.Thread(
                target=_drain_pipe_lines,
                args=(pg_proc.stderr, pg_stderr_chunks),
                daemon=True,
            )
            pg_err_thread.start()

        if tool is not None:
            time.sleep(1.0)
            early_rc = pg_proc.poll()
            if early_rc is not None:
                if pg_out_thread is not None:
                    pg_out_thread.join(timeout=1.0)
                if pg_err_thread is not None:
                    pg_err_thread.join(timeout=1.0)
                raise RuntimeError(
                    f"pgbench exited early (rc={early_rc}) before profiling "
                    f"attached:\nstdout:\n{''.join(pg_stdout_chunks)}\n"
                    f"stderr:\n{''.join(pg_stderr_chunks)}"
                )

            tool_name, tool_bin = tool
            all_frames, hot_frames, thread_roles, perf_report_error = (
                _sample_target_pid(
                    pid=server_pid,
                    tool_name=tool_name,
                    tool_bin=tool_bin,
                    duration_sec=duration_sec,
                    trace_path=trace_path,
                    profiles_dir=profiles_dir,
                    ts_slug=ts_slug,
                    slug_clean=slug_clean,
                    guardrails=guardrails,
                )
            )

        pg_rc = pg_proc.wait(timeout=max(20.0, float(pgbench_duration) + 15.0))
        if pg_out_thread is not None:
            pg_out_thread.join(timeout=2.0)
        if pg_err_thread is not None:
            pg_err_thread.join(timeout=2.0)

        pg_stdout = "".join(pg_stdout_chunks)
        pg_stderr = "".join(pg_stderr_chunks)
        if pg_rc != 0:
            raise RuntimeError(
                f"pgbench failed for {case.bench_id} (rc={pg_rc}):\n"
                f"stdout:\n{pg_stdout}\nstderr:\n{pg_stderr}"
            )

        latencies_ms = _read_pgbench_log_latencies_ms(log_prefix)
        pgbench_summary = parse_pgbench_output(
            pg_stdout,
            pg_stderr,
            bench_id=case.bench_id,
            log_latencies_ms=latencies_ms,
        )
        return pgbench_summary, all_frames, hot_frames, thread_roles, perf_report_error
    finally:
        if pg_proc is not None:
            if pg_proc.poll() is None:
                terminate_process_group(
                    pg_proc.pid,
                    grace_sec=3.0,
                    pgid=pg_pgid or pg_proc.pid,
                )
            if pg_out_thread is not None:
                pg_out_thread.join(timeout=2.0)
            if pg_err_thread is not None:
                pg_err_thread.join(timeout=2.0)
            for pipe in (pg_proc.stdout, pg_proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        if pg_pgid:
            unregister_active_pgid(pg_pgid)
        for leftover in glob.glob(f"{log_prefix}*"):
            Path(leftover).unlink(missing_ok=True)


def _profile_wire(
    *,
    filter_regex: str,
    build_root: Path,
    profiles_dir: Path,
    data_cache_dir: Path,
    results_root: Path,
    duration_sec: int,
    scale: str,
    guardrails: GuardrailConfig,
) -> dict[str, Any]:
    """Profile a Layer 3 `pgbench` wire workload against `_ManagedWireServer`."""
    if scale not in _SCALE_SETTINGS:
        raise ValueError(f"Unsupported wire scale {scale!r}")

    matched_cases = [
        case for case in match_wire_cases(filter_regex) if case.kind == "pgbench"
    ]
    if not matched_cases:
        raise ValueError(f"No wire pgbench case matched filter {filter_regex!r}")
    case = matched_cases[0]
    if len(matched_cases) > 1:
        print(
            f"NOTE: Filter {filter_regex!r} matched {len(matched_cases)} wire "
            f"cases; profiling {case.bench_id}.",
            file=sys.stderr,
        )

    server_bin = build_root / "rocksql-server"
    if not server_bin.is_file() or not os.access(server_bin, os.X_OK):
        raise FileNotFoundError(
            f"rocksql-server binary not found or not executable at {server_bin}"
        )

    pgbench_bin = find_pgbench_binary()
    if pgbench_bin is None:
        raise FileNotFoundError(
            "pgbench binary not found on host "
            "(install PostgreSQL client tools, e.g. `brew install postgresql@18`)."
        )

    tool = find_profiler_tool()
    scale_rows = _SCALE_SETTINGS[scale]["scale_rows"]
    fingerprint = f"wire_v1:scale={scale}:rows={scale_rows}"
    cached_wire_dir = data_cache_dir / "wire"
    fp_file = cached_wire_dir / ".wire_bench_fingerprint"
    reuse_cached = False
    if fp_file.is_file():
        try:
            reuse_cached = fp_file.read_text(encoding="utf-8").strip() == fingerprint
        except OSError:
            reuse_cached = False

    server_flags = _build_server_resource_flags(
        scale=scale,
        resource_profile=guardrails.resource_profile,
        max_cores=0,
        max_memory_mb=0,
    )

    slug_clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", filter_regex).strip("_") or "wire"
    ts_slug = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    trace_path = profiles_dir / f"{ts_slug}_{slug_clean}.txt"

    with contextlib.ExitStack() as stack:
        log_scratch = stack.enter_context(ManagedScratchDir(results_root))
        if reuse_cached:
            wire_data_dir = cached_wire_dir
        else:
            db_scratch = stack.enter_context(ManagedScratchDir(results_root))
            wire_data_dir = db_scratch / "wire"
            wire_data_dir.mkdir(parents=True, exist_ok=True)

        if case.transport == "uds":
            # Keep socket path short under `/tmp` for macOS 104-byte `sun_path` limit.
            uds_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="rsql_uds_", dir="/tmp")
            )
        else:
            uds_dir = ""

        pgbench_host = uds_dir if case.transport == "uds" else "127.0.0.1"

        with _ManagedWireServer(
            server_bin=server_bin,
            data_dir=wire_data_dir,
            sync_wal=case.sync_wal,
            extra_args=server_flags,
            unix_socket_dir=uds_dir,
            nice_increment=guardrails.nice_increment,
        ) as srv:
            if not reuse_cached:
                _initialize_wire_dataset(
                    port=srv.port,
                    scale_rows=scale_rows,
                    guardrails=guardrails,
                    scratch_dir=log_scratch,
                )

            server_pid = (
                srv.pid
                if hasattr(srv, "pid")
                else (srv._proc.pid if srv._proc is not None else 0)
            )
            if tool is not None and server_pid <= 0:
                raise RuntimeError(
                    "Managed rocksql-server did not expose a valid PID for profiling"
                )

            safe_slug = case.bench_id.replace("/", "_")
            log_prefix = log_scratch / f"pglog_{safe_slug}_{os.getpid()}"
            (
                pgbench_summary,
                all_frames,
                hot_frames,
                thread_roles,
                perf_report_error,
            ) = _run_wire_pgbench_and_sample(
                pgbench_bin=pgbench_bin,
                pgbench_host=pgbench_host,
                port=srv.port,
                server_pid=server_pid,
                case=case,
                scale_rows=scale_rows,
                duration_sec=duration_sec,
                log_prefix=log_prefix,
                tool=tool,
                trace_path=trace_path,
                profiles_dir=profiles_dir,
                ts_slug=ts_slug,
                slug_clean=slug_clean,
                guardrails=guardrails,
            )

    print(_format_pgbench_summary_section(pgbench_summary, case=case))

    if tool is None:
        warning = (
            "WARNING: No CPU profiler binary found (expected `/usr/bin/sample` "
            "on macOS or `perf` on Linux); returning wire summary only."
        )
        print(warning, file=sys.stderr)
        return {
            "status": "degraded_no_profiler",
            "warning": warning,
            "layer": "wire",
            "filter": filter_regex,
            "profiler_tool": None,
            "trace_path": None,
            "pgbench_summary": pgbench_summary,
            "thread_roles": [],
            "hot_frames": [],
            "rocksql_hot_frames": [],
        }

    tool_name = tool[0]
    if perf_report_error is not None:
        print(f"WARNING: {perf_report_error}", file=sys.stderr)
        return {
            "status": "degraded_profiler_error",
            "warning": perf_report_error,
            "error": perf_report_error,
            "layer": "wire",
            "filter": filter_regex,
            "profiler_tool": tool_name,
            "trace_path": None,
            "pgbench_summary": pgbench_summary,
            "thread_roles": [],
            "hot_frames": [],
            "rocksql_hot_frames": [],
        }

    if tool_name == "sample":
        print(_format_thread_roles_section(thread_roles))

    rocksql_hot_frames = [(cnt, sym) for cnt, sym in all_frames if "rocksql::" in sym][
        :15
    ]
    print(
        _format_hot_frames_section(
            hot_frames, tool_name=tool_name, trace_path=trace_path
        )
    )

    return {
        "status": "ok",
        "layer": "wire",
        "filter": filter_regex,
        "profiler_tool": tool_name,
        "trace_path": str(trace_path),
        "pgbench_summary": pgbench_summary,
        "thread_roles": thread_roles,
        "hot_frames": hot_frames,
        "rocksql_hot_frames": rocksql_hot_frames,
    }


def profile_benchmark(
    *,
    layer: str,
    filter_regex: str,
    build_dir: Path,
    results_dir: Path,
    duration_sec: int,
    scale: str,
    guardrails: GuardrailConfig,
) -> dict[str, Any]:
    """Run EXPLAIN/pgbench summary + OS CPU sampling (`sample`/`perf`)."""
    if layer not in ("micro", "macro", "wire"):
        raise ValueError(
            f"Unsupported profile layer {layer!r}; expected micro|macro|wire"
        )
    if duration_sec < 1:
        raise ValueError(f"duration_sec must be >= 1, got {duration_sec}")

    build_root = Path(build_dir)
    results_root = Path(results_dir)
    profiles_dir = results_root / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    data_cache_dir = results_root / ".data_cache"

    if layer == "wire":
        return _profile_wire(
            filter_regex=filter_regex,
            build_root=build_root,
            profiles_dir=profiles_dir,
            data_cache_dir=data_cache_dir,
            results_root=results_root,
            duration_sec=duration_sec,
            scale=scale,
            guardrails=guardrails,
        )

    explain_results: list[dict[str, Any]] = []
    explain_top_ops: list[dict[str, Any]] = []
    explain_output = ""

    if layer == "macro":
        target_bin = build_root / "rocksql_bench_macro"
        if not target_bin.is_file() or not os.access(target_bin, os.X_OK):
            raise FileNotFoundError(
                f"rocksql_bench_macro not found or not executable at {target_bin}"
            )

        with ManagedScratchDir(results_root) as scratch_dir:
            explain_json = scratch_dir / "explain_profile.json"
            explain_cmd = [
                str(target_bin),
                "--scale",
                scale,
                "--filter",
                filter_regex,
                "--explain",
                "--warmup",
                "1",
                "--runs",
                "1",
                "--data-dir",
                str(data_cache_dir),
                "--reuse-data",
                "--resource-profile",
                guardrails.resource_profile,
                "--json-out",
                str(explain_json),
            ]
            proc = run_supervised(
                explain_cmd,
                guardrails=guardrails,
                scratch_dir=scratch_dir,
                capture_output=True,
                cleanup_scratch_on_abort=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"rocksql_bench_macro --explain failed (rc={proc.returncode}):\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            if explain_json.is_file():
                raw = json.loads(explain_json.read_text(encoding="utf-8"))
                explain_results = list(raw.get("results", []))

        if not explain_results:
            raise ValueError(f"No macro benchmarks matched filter {filter_regex!r}")

        for item in explain_results:
            ops = item.get("explain_top_ops")
            if isinstance(ops, list):
                for op in ops:
                    if isinstance(op, dict):
                        explain_top_ops.append(dict(op))
        explain_top_ops.sort(key=lambda op: float(op.get("time_ms", 0.0)), reverse=True)
        explain_top_ops = explain_top_ops[:5]

        explain_output = _format_explain_section(explain_results)
        print(explain_output)
    else:
        target_bin = _resolve_micro_binary(
            build_dir=build_root,
            filter_regex=filter_regex,
            guardrails=guardrails,
        )

    tool = find_profiler_tool()
    if tool is None:
        warning = (
            "WARNING: No CPU profiler binary found (expected `/usr/bin/sample` "
            "on macOS or `perf` on Linux); returning EXPLAIN telemetry only."
        )
        print(warning, file=sys.stderr)
        return {
            "status": "degraded_no_profiler",
            "warning": warning,
            "layer": layer,
            "filter": filter_regex,
            "profiler_tool": None,
            "trace_path": None,
            "explain_output": explain_output,
            "explain_results": explain_results,
            "explain_top_ops": explain_top_ops,
            "hot_frames": [],
            "rocksql_hot_frames": [],
        }

    tool_name, tool_bin = tool
    steady_sec = duration_sec + 3
    if layer == "macro":
        target_cmd = [
            str(target_bin),
            "--scale",
            scale,
            "--filter",
            filter_regex,
            "--no-explain",
            "--warmup",
            "1",
            "--steady-seconds",
            str(steady_sec),
            "--data-dir",
            str(data_cache_dir),
            "--reuse-data",
            "--resource-profile",
            guardrails.resource_profile,
        ]
    else:
        target_cmd = [
            str(target_bin),
            f"--benchmark_filter={filter_regex}",
            f"--benchmark_min_time={steady_sec}s",
            "--benchmark_repetitions=1",
        ]

    slug_clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", filter_regex).strip("_") or layer
    ts_slug = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    trace_path = profiles_dir / f"{ts_slug}_{slug_clean}.txt"

    target_proc: subprocess.Popen[str] | None = None
    target_pgid = 0
    stderr_lines: list[str] = []
    stderr_thread: threading.Thread | None = None
    all_frames: list[tuple[int, str]] = []
    hot_frames: list[tuple[int, str]] = []
    perf_report_error: str | None = None

    try:
        target_proc = subprocess.Popen(
            target_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        target_pgid = target_proc.pid
        register_active_pgid(target_pgid)

        if guardrails.nice_increment > 0:
            try:
                cur_prio = os.getpriority(os.PRIO_PGRP, target_pgid)
                os.setpriority(
                    os.PRIO_PGRP,
                    target_pgid,
                    min(19, cur_prio + guardrails.nice_increment),
                )
            except OSError:
                pass

        if target_proc.stderr is not None:
            stderr_thread = threading.Thread(
                target=_drain_pipe_lines,
                args=(target_proc.stderr, stderr_lines),
                daemon=True,
            )
            stderr_thread.start()

        # Give the target brief time to finish opening DB/cache and enter steady loop.
        time.sleep(0.4)
        rc = target_proc.poll()
        if rc is not None:
            if stderr_thread is not None:
                stderr_thread.join(timeout=1.0)
            raise RuntimeError(
                f"Target {target_bin.name} exited early (code {rc}) before "
                f"sampling attached:\n{''.join(stderr_lines)}"
            )

        all_frames, hot_frames, _thread_roles, perf_report_error = _sample_target_pid(
            pid=target_proc.pid,
            tool_name=tool_name,
            tool_bin=tool_bin,
            duration_sec=duration_sec,
            trace_path=trace_path,
            profiles_dir=profiles_dir,
            ts_slug=ts_slug,
            slug_clean=slug_clean,
            guardrails=guardrails,
        )
    finally:
        if target_proc is not None:
            terminate_process_group(
                target_proc.pid,
                grace_sec=3.0,
                pgid=target_pgid or target_proc.pid,
            )
            if stderr_thread is not None:
                stderr_thread.join(timeout=2.0)
            if target_proc.stderr is not None:
                try:
                    target_proc.stderr.close()
                except OSError:
                    pass
        if target_pgid:
            unregister_active_pgid(target_pgid)

    if perf_report_error is not None:
        print(f"WARNING: {perf_report_error}", file=sys.stderr)
        return {
            "status": "degraded_profiler_error",
            "warning": perf_report_error,
            "error": perf_report_error,
            "layer": layer,
            "filter": filter_regex,
            "profiler_tool": tool_name,
            "trace_path": None,
            "explain_output": explain_output,
            "explain_results": explain_results,
            "explain_top_ops": explain_top_ops,
            "hot_frames": [],
            "rocksql_hot_frames": [],
        }

    rocksql_hot_frames = [(cnt, sym) for cnt, sym in all_frames if "rocksql::" in sym][
        :15
    ]
    print(
        _format_hot_frames_section(
            hot_frames, tool_name=tool_name, trace_path=trace_path
        )
    )

    return {
        "status": "ok",
        "layer": layer,
        "filter": filter_regex,
        "profiler_tool": tool_name,
        "trace_path": str(trace_path),
        "explain_output": explain_output,
        "explain_results": explain_results,
        "explain_top_ops": explain_top_ops,
        "hot_frames": hot_frames,
        "rocksql_hot_frames": rocksql_hot_frames,
    }
