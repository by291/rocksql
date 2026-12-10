# =============================================================================
# benchmarks/lib/profiler.py — EXPLAIN & macOS sample / Linux perf Profiler
# =============================================================================
#
# Captures operator-level `EXPLAIN (ANALYZE, BUFFERS)` bottlenecks and steady-
# state CPU call-tree samples for Layer 1 (`micro`) and Layer 2 (`macro`)
# RockSQL benchmarks:
#   - For `macro`: runs `--explain --warmup 1 --runs 1 --json-out` first
#     (seeding `.data_cache` via `--reuse-data`), then launches `--steady-seconds`
#     so OS sampling hits pure query execution instead of setup.
#   - For `micro`: probes `rocksql_bench_*` binaries via `--benchmark_list_tests`
#     and launches the matching binary with `--benchmark_min_time`.
#   - Attaches `/usr/bin/sample` on macOS (or `perf record`/`perf report` on
#     Linux), saves raw traces under `benchmarks/results/profiles/`, parses
#     Top-15 hot C++ self-sampled frames highlighting `rocksql::` symbols, and
#     degrades gracefully when OS profiling tools are absent.
#
# Strictly Python stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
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
    """Run EXPLAIN breakdown (macro) + OS CPU sampling (`sample`/`perf`)."""
    if layer not in ("micro", "macro"):
        raise ValueError(f"Unsupported profile layer {layer!r}; expected micro|macro")
    if duration_sec < 1:
        raise ValueError(f"duration_sec must be >= 1, got {duration_sec}")

    build_root = Path(build_dir)
    results_root = Path(results_dir)
    profiles_dir = results_root / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    data_cache_dir = results_root / ".data_cache"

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
                    str(target_proc.pid),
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
            hot_frames = all_frames[:15]
        else:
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
                        str(target_proc.pid),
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
                        f"perf record failed (rc={rec_proc.returncode}):\n"
                        f"{rec_proc.stderr}"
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
                    perf_report_error = (
                        f"perf report failed (rc={rep_proc.returncode}): {detail}"
                        if detail
                        else f"perf report failed (rc={rep_proc.returncode})"
                    )
                else:
                    trace_text = rep_proc.stdout
                    trace_path.write_text(trace_text, encoding="utf-8")
                    all_frames = parse_linux_perf_hot_frames(trace_text, top_n=200)
                    hot_frames = all_frames[:15]
            finally:
                perf_data.unlink(missing_ok=True)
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
