#!/usr/bin/env python3
# =============================================================================
# benchmarks/bench.py — Unified RockSQL 3-Layer Benchmark & Profiler CLI
# =============================================================================
#
# Single developer entrypoint orchestrating RockSQL's three benchmark layers:
#   - Layer 1 (Micro): core `rocksql_bench_storage_runtime`,
#     `rocksql_bench_columnar_exec`, and `rocksql_bench_txn_engine` (`--suite micro`),
#     plus specialized suites `vector` (`rocksql_bench_vector_hnsw`), `text`
#     (`rocksql_bench_bm25_search`), `graph` (`rocksql_bench_graph_csr`),
#     `document` (`rocksql_bench_document_db`), `spatial`
#     (`rocksql_bench_spatial_htap`), `columnar`
#     (`rocksql_bench_partition_columnar`), `timeseries`
#     (`rocksql_bench_pax_ts_codecs`, `rocksql_bench_timeseries`), and `kv`
#     (`rocksql_bench_kv`)
#   - Layer 2 (Macro): `rocksql_bench_macro` (embedded OLTP, external `.sql`
#     OLAP Row vs. Columnar, Spill, and concurrent HTAP isolation)
#   - Layer 3 (Wire): Live TCP `rocksql-server` + `pgbench` + `psycopg3`
#
# Subcommands:
#   - `run`           : Execute selected suites, save Schema v1 JSON, optional `--save`/`--compare`
#   - `list`          : Display named baselines and recent run results
#   - `save-baseline` : Promote a run reference to `benchmarks/baselines/<name>.json`
#   - `compare`       : Noise-aware regression diff (`--markdown`, `--fail-on-regression`)
#   - `profile`       : EXPLAIN (ANALYZE, BUFFERS) + macOS `sample` / Linux `perf`
#   - `clean`         : Sweep `.tmp_*`, `.data_cache/`, and optionally (`--all`) results/profiles
#
# Strictly Python 3 stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.lib.compare import (
    compare_runs,
    format_markdown_report,
    format_terminal_table,
)
from benchmarks.lib.profiler import profile_benchmark
from benchmarks.lib.schema import (
    adapt_google_benchmark,
    adapt_macro_json,
    build_run_document,
    collect_metadata,
    load_run,
    resolve_result_ref,
    save_run,
)
from benchmarks.lib.supervisor import (
    GuardrailAbort,
    GuardrailConfig,
    ManagedScratchDir,
    check_free_disk_space,
    run_supervised,
)
from benchmarks.lib.wire_runner import run_wire_suite

_RESULTS_DIR = _SCRIPT_DIR / "results"
_BASELINES_DIR = _SCRIPT_DIR / "baselines"

_PRESET_BUILD_DIRS: dict[str, Path] = {
    "bench": _REPO_ROOT / "build-bench",
    "default": _REPO_ROOT / "build",
}

_MICRO_SUITES: tuple[tuple[str, str], ...] = (
    ("storage_runtime", "rocksql_bench_storage_runtime"),
    ("columnar_exec", "rocksql_bench_columnar_exec"),
    ("txn_engine", "rocksql_bench_txn_engine"),
)

_VECTOR_SUITES: tuple[tuple[str, str], ...] = (
    ("vector_hnsw", "rocksql_bench_vector_hnsw"),
)

_TEXT_SUITES: tuple[tuple[str, str], ...] = (
    ("bm25_search", "rocksql_bench_bm25_search"),
)

_GRAPH_SUITES: tuple[tuple[str, str], ...] = (
    ("graph_csr", "rocksql_bench_graph_csr"),
)

_DOCUMENT_SUITES: tuple[tuple[str, str], ...] = (
    ("document_db", "rocksql_bench_document_db"),
)

_SPATIAL_SUITES: tuple[tuple[str, str], ...] = (
    ("spatial_htap", "rocksql_bench_spatial_htap"),
)

_COLUMNAR_SUITES: tuple[tuple[str, str], ...] = (
    ("partition_columnar", "rocksql_bench_partition_columnar"),
)

_TIMESERIES_SUITES: tuple[tuple[str, str], ...] = (
    ("pax_ts_codecs", "rocksql_bench_pax_ts_codecs"),
    ("timeseries", "rocksql_bench_timeseries"),
)

_KV_SUITES: tuple[tuple[str, str], ...] = (("kv", "rocksql_bench_kv"),)

# Named specialized Layer 1 micro suites dispatched individually via `--suite`
# (kept separate from `_MICRO_SUITES` so `--suite micro` and `--suite all` stay
# focused on the core three micro binaries unless explicitly requested).
_SPECIALIZED_MICRO_SUITES: dict[str, tuple[tuple[str, str], ...]] = {
    "vector": _VECTOR_SUITES,
    "text": _TEXT_SUITES,
    "graph": _GRAPH_SUITES,
    "document": _DOCUMENT_SUITES,
    "spatial": _SPATIAL_SUITES,
    "columnar": _COLUMNAR_SUITES,
    "timeseries": _TIMESERIES_SUITES,
    "kv": _KV_SUITES,
}

_MICRO_SCALE_SETTINGS: dict[str, tuple[str, int]] = {
    "quick": ("0.1s", 3),
    "standard": ("0.5s", 5),
    "large": ("1.0s", 7),
}

_SCALE_GUARDRAILS: dict[str, dict[str, float]] = {
    "quick": {
        "timeout_sec": 180.0,
        "min_free_disk_gb": 5.0,
        "scratch_limit_gb": 16.0,
    },
    "standard": {
        "timeout_sec": 600.0,
        "min_free_disk_gb": 5.0,
        "scratch_limit_gb": 16.0,
    },
    "large": {
        "timeout_sec": 1800.0,
        "min_free_disk_gb": 10.0,
        "scratch_limit_gb": 32.0,
    },
}

_BASELINE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _use_color() -> bool:
    """Return True when stdout supports ANSI colors."""
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _validate_regex(pattern: str | None, flag_name: str = "--filter") -> str | None:
    """Validate optional regex syntax upfront so typos fail fast."""
    if pattern is None:
        return None
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid {flag_name} regex {pattern!r}: {exc}") from exc
    return pattern


def _validate_baseline_name(raw_name: str) -> str:
    """Validate and normalize a baseline name (without `.json` suffix)."""
    name = raw_name.strip().removesuffix(".json")
    if (
        not name
        or name in (".", "..", "latest", "prev")
        or not _BASELINE_NAME_RE.fullmatch(name)
    ):
        raise ValueError(
            f"Invalid baseline name {raw_name!r}: use only [A-Za-z0-9._-], "
            "and avoid 'latest', 'prev', or path separators."
        )
    return name


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` using a temp sibling and `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _is_executable(path: Path) -> bool:
    """Return True if `path` exists and is executable."""
    return path.is_file() and os.access(path, os.X_OK)


def _required_binaries_for_suite(suite: str) -> list[str]:
    """Return executable filenames required to run `suite`."""
    bins: list[str] = []
    if suite in ("micro", "all"):
        bins.extend(binary for _, binary in _MICRO_SUITES)
    if suite in _SPECIALIZED_MICRO_SUITES:
        bins.extend(binary for _, binary in _SPECIALIZED_MICRO_SUITES[suite])
    if suite in ("macro", "all"):
        bins.append("rocksql_bench_macro")
    if suite in ("wire", "all"):
        bins.append("rocksql-server")
    return bins


def _missing_binaries(build_dir: Path, required_bins: Sequence[str]) -> list[str]:
    """Return required executable names missing or non-executable in `build_dir`."""
    return [name for name in required_bins if not _is_executable(build_dir / name)]


def _satisfies_binaries(
    build_dir: Path,
    required_bins: Sequence[str],
    *,
    require_all: bool,
) -> bool:
    """Return True if `build_dir` has all (or any, when `require_all=False`) bins."""
    if not required_bins:
        return True
    if require_all:
        return not _missing_binaries(build_dir, required_bins)
    return any(_is_executable(build_dir / name) for name in required_bins)


def _build_benchmarks(
    preset: str, build_dir: Path, guardrails: GuardrailConfig
) -> None:
    """Configure (if needed) and build `rocksql_benchmarks` via CMake."""
    build_guardrails = GuardrailConfig(
        resource_profile=guardrails.resource_profile,
        min_free_disk_gb=guardrails.min_free_disk_gb,
        timeout_sec=max(guardrails.timeout_sec, 1800.0),
        rss_hard_limit_mb=guardrails.rss_hard_limit_mb,
        scratch_limit_gb=guardrails.scratch_limit_gb,
        nice_increment=guardrails.nice_increment,
    )
    cache_file = build_dir / "CMakeCache.txt"
    if not cache_file.is_file():
        print(f"==> Configuring CMake preset '{preset}'...", flush=True)
        cfg_proc = run_supervised(
            ["cmake", "--preset", preset],
            guardrails=build_guardrails,
            cwd=_REPO_ROOT,
            capture_output=False,
        )
        if cfg_proc.returncode != 0:
            raise RuntimeError(
                f"cmake --preset {preset} failed with exit code {cfg_proc.returncode}"
            )

    print(
        f"==> Building target 'rocksql_benchmarks' in {build_dir.name}/...",
        flush=True,
    )
    build_proc = run_supervised(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "rocksql_benchmarks",
            "-j",
        ],
        guardrails=build_guardrails,
        cwd=_REPO_ROOT,
        capture_output=False,
    )
    if build_proc.returncode != 0:
        raise RuntimeError(
            f"cmake --build {build_dir} --target rocksql_benchmarks failed "
            f"with exit code {build_proc.returncode}"
        )


def _resolve_build_context(
    *,
    requested_preset: str | None,
    required_bins: Sequence[str],
    do_build: bool,
    guardrails: GuardrailConfig,
    require_all: bool = True,
) -> tuple[str, Path]:
    """Resolve effective CMake preset and build directory, optionally building first."""
    preset = requested_preset or "bench"
    build_dir = _PRESET_BUILD_DIRS[preset]

    if do_build:
        _build_benchmarks(preset, build_dir, guardrails)
        if not _satisfies_binaries(build_dir, required_bins, require_all=require_all):
            missing = _missing_binaries(build_dir, required_bins)
            raise FileNotFoundError(
                f"Target build completed in {build_dir}, but binaries are still "
                f"missing: {', '.join(missing)}"
            )
        return preset, build_dir

    if _satisfies_binaries(build_dir, required_bins, require_all=require_all):
        return preset, build_dir

    missing = _missing_binaries(build_dir, required_bins)

    # When `--preset` was not explicitly forced, fall back to `build/` if built.
    if requested_preset is None:
        fallback_dir = _PRESET_BUILD_DIRS["default"]
        if _satisfies_binaries(fallback_dir, required_bins, require_all=require_all):
            print(
                f"WARNING: Preset 'bench' ({build_dir.name}/) is missing "
                f"[{', '.join(missing)}]; falling back to 'default' "
                f"({fallback_dir.name}/). Build with "
                "`cmake --preset bench && cmake --build build-bench "
                "--target rocksql_benchmarks -j` for -O3 benchmarks.",
                file=sys.stderr,
            )
            return "default", fallback_dir

    raise FileNotFoundError(
        f"Missing compiled benchmark binaries in {build_dir}: {', '.join(missing)}. "
        f"Build them via `cmake --preset {preset} && cmake --build "
        f"{build_dir.name} --target rocksql_benchmarks -j` or pass `--build`."
    )


def _build_guardrail_config(
    *,
    scale: str,
    resource_profile: str,
    timeout_override: float | None = None,
    min_free_disk_override: float | None = None,
) -> GuardrailConfig:
    """Construct Tier-1/Tier-2 `GuardrailConfig` from scale and resource profile."""
    defaults = _SCALE_GUARDRAILS[scale]
    timeout_sec = (
        float(timeout_override)
        if timeout_override is not None
        else defaults["timeout_sec"]
    )
    min_free_disk_gb = (
        float(min_free_disk_override)
        if min_free_disk_override is not None
        else defaults["min_free_disk_gb"]
    )
    nice_increment = 10 if resource_profile == "safe" else 0
    return GuardrailConfig(
        resource_profile=resource_profile,
        min_free_disk_gb=min_free_disk_gb,
        timeout_sec=timeout_sec,
        rss_hard_limit_mb=None,
        scratch_limit_gb=defaults["scratch_limit_gb"],
        nice_increment=nice_increment,
    )


def _run_micro_suite(
    *,
    build_dir: Path,
    scale: str,
    filter_regex: str | None,
    repeat: int | None,
    scratch_dir: Path,
    guardrails: GuardrailConfig,
    suites: tuple[tuple[str, str], ...] = _MICRO_SUITES,
) -> list[dict[str, Any]]:
    """Run Layer 1 Google Benchmark binaries and normalize to Schema v1."""
    min_time, default_reps = _MICRO_SCALE_SETTINGS[scale]
    reps = repeat if repeat is not None else default_reps

    entries: list[dict[str, Any]] = []
    for suite_name, binary_name in suites:
        binary_path = build_dir / binary_name
        out_path = scratch_dir / f"micro_{suite_name}.json"
        out_path.unlink(missing_ok=True)

        cmd = [
            str(binary_path),
            "--benchmark_format=json",
            f"--benchmark_out={out_path}",
            f"--benchmark_repetitions={reps}",
            f"--benchmark_min_time={min_time}",
        ]
        if filter_regex:
            cmd.append(f"--benchmark_filter={filter_regex}")

        print(f"==> [micro/{suite_name}] Running {binary_name}...", flush=True)
        proc = run_supervised(
            cmd,
            guardrails=guardrails,
            scratch_dir=scratch_dir,
            capture_output=True,
            cleanup_scratch_on_abort=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{binary_name} failed (rc={proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )

        if not out_path.is_file():
            if filter_regex:
                continue
            raise RuntimeError(
                f"{binary_name} did not produce expected JSON output at {out_path}"
            )

        raw_text = out_path.read_text(encoding="utf-8", errors="replace").strip()
        out_path.unlink(missing_ok=True)

        # Google Benchmark exits 0 and writes a 0-byte `--benchmark_out` file
        # when `--benchmark_filter` matches zero cases in that binary.
        if not raw_text:
            if filter_regex:
                continue
            raise RuntimeError(f"{binary_name} produced empty JSON output")

        raw_json = json.loads(raw_text)
        adapted = adapt_google_benchmark(raw_json, suite_name=suite_name)
        entries.extend(adapted)
        print(
            f"    -> {len(adapted)} benchmark(s) recorded",
            flush=True,
        )

    return entries


def _run_macro_suite(
    *,
    build_dir: Path,
    results_dir: Path,
    scale: str,
    filter_regex: str | None,
    repeat: int | None,
    reuse_data: bool,
    explain: bool,
    resource_profile: str,
    max_cores: int,
    max_memory_mb: int,
    scratch_dir: Path,
    guardrails: GuardrailConfig,
) -> list[dict[str, Any]]:
    """Run Layer 2 embedded C++ `rocksql_bench_macro` and normalize to Schema v1."""
    macro_bin = build_dir / "rocksql_bench_macro"
    macro_json = scratch_dir / "macro_results.json"
    macro_json.unlink(missing_ok=True)

    cmd = [
        str(macro_bin),
        "--suite",
        "all",
        "--scale",
        scale,
        "--resource-profile",
        resource_profile,
        "--json-out",
        str(macro_json),
        "--explain" if explain else "--no-explain",
    ]
    if filter_regex:
        cmd.extend(["--filter", filter_regex])
    if repeat is not None:
        cmd.extend(["--runs", str(repeat)])
    if reuse_data:
        data_cache_dir = results_dir / ".data_cache"
        data_cache_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--data-dir", str(data_cache_dir), "--reuse-data"])
    else:
        cmd.extend(["--data-dir", str(scratch_dir / "macro_data")])
    if max_cores > 0:
        cmd.extend(["--max-cores", str(max_cores)])
    if max_memory_mb > 0:
        cmd.extend(["--max-memory-mb", str(max_memory_mb)])

    print("==> [macro] Running rocksql_bench_macro...", flush=True)
    proc = run_supervised(
        cmd,
        guardrails=guardrails,
        scratch_dir=scratch_dir,
        capture_output=True,
        cleanup_scratch_on_abort=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"rocksql_bench_macro failed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )

    if not macro_json.is_file():
        raise RuntimeError(
            f"rocksql_bench_macro did not produce JSON output at {macro_json}"
        )

    raw_macro = json.loads(macro_json.read_text(encoding="utf-8"))
    macro_json.unlink(missing_ok=True)
    adapted = adapt_macro_json(raw_macro)
    print(f"    -> {len(adapted)} benchmark(s) recorded", flush=True)
    return adapted


def _format_num(val: float, unit: str) -> str:
    """Format a metric value with its unit cleanly."""
    if math.isnan(val):
        text = "n/a"
    elif math.isinf(val):
        text = "+inf" if val > 0 else "-inf"
    elif abs(val) >= 1000.0:
        text = f"{val:,.1f}"
    else:
        text = f"{val:,.2f}"
    return f"{text} {unit}".strip() if unit else text


def _format_p99_cell(entry: dict[str, Any]) -> str:
    """Extract a concise P99 string from counters (`p99_ms`) or `stats.p99`."""
    counters = entry.get("counters") or {}
    if isinstance(counters, dict) and "p99_ms" in counters:
        return f"{float(counters['p99_ms']):,.2f} ms"
    stats = entry.get("stats") or {}
    if isinstance(stats, dict) and "p99" in stats:
        unit = str(entry.get("unit", ""))
        return _format_num(float(stats["p99"]), unit)
    return "-"


def _format_run_notes(entry: dict[str, Any]) -> str:
    """Format key secondary counters (PAX/storage/spill/errors) for run summary."""
    counters = entry.get("counters") or {}
    if not isinstance(counters, dict):
        return ""

    notes: list[str] = []
    for key in (
        "pax_bytes",
        "storage_read_bytes",
        "spill_bytes",
        "bytes_per_second",
        "items_per_second",
    ):
        if key not in counters:
            continue
        val = float(counters[key])
        if key == "spill_bytes" and val <= 0.0:
            continue
        if key in ("bytes_per_second", "items_per_second"):
            notes.append(f"{key}={val:,.0f}")
        else:
            notes.append(f"{key}={val:.0f}")

    err_cnt = float(counters.get("error_count", 0.0))
    if err_cnt > 0.0:
        notes.append(f"error_count={int(err_cnt)}")
    return "; ".join(notes)


def _print_run_summary(
    doc: dict[str, Any],
    *,
    saved_path: Path,
    baseline_path: Path | None = None,
) -> None:
    """Print a concise aligned summary table for a completed benchmark run."""
    meta = doc.get("metadata") or {}
    benchmarks = doc.get("benchmarks") or []

    sha = str(meta.get("git_sha", "unknown"))[:7]
    preset = str(meta.get("build_preset", "?"))
    scale = str(meta.get("scale", "?"))
    profile = str(meta.get("resource_profile", "?"))

    print()
    print(
        f"RockSQL Benchmark Run Summary ({len(benchmarks)} cases | "
        f"sha={sha}, preset={preset}, scale={scale}, profile={profile})"
    )
    print(f"Saved result: {saved_path}")
    if baseline_path is not None:
        print(f"Saved baseline: {baseline_path}")
    print()

    if not benchmarks:
        print("No benchmarks recorded.")
        return

    headers = ("Benchmark", "Layer", "Suite", "Primary", "P99", "CV%", "Notes")
    rows: list[tuple[str, ...]] = []
    for entry in benchmarks:
        stats = entry.get("stats") or {}
        metric_name = str(entry.get("primary_metric", "median"))
        primary_val = float(stats.get(metric_name, stats.get("median", 0.0)))
        unit = str(entry.get("unit", ""))
        cv_pct = float(stats.get("cv_pct", 0.0))
        rows.append(
            (
                str(entry.get("id", "")),
                str(entry.get("layer", "")),
                str(entry.get("suite", "")),
                _format_num(primary_val, unit),
                _format_p99_cell(entry),
                f"{cv_pct:.1f}%",
                _format_run_notes(entry),
            )
        )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]
    right_align = {3, 4, 5}

    def _pad(text: str, idx: int) -> str:
        return (
            text.rjust(widths[idx]) if idx in right_align else text.ljust(widths[idx])
        )

    print("  ".join(_pad(h, i) for i, h in enumerate(headers)))
    print("  ".join("-" * w for w in widths))
    for cells in rows:
        print("  ".join(_pad(cell, i) for i, cell in enumerate(cells)).rstrip())
    print()


def _resolve_pointer_target_name(pointer_path: Path) -> str | None:
    """Resolve `latest.json` / `prev.json` target basename if present."""
    if pointer_path.is_symlink():
        try:
            raw = Path(os.readlink(pointer_path))
            target = raw if raw.is_absolute() else (pointer_path.parent / raw)
            if target.is_file():
                return target.name
        except OSError:
            return None
    return None


def _summarize_run_file(path: Path) -> tuple[str, str, str, str, str, str]:
    """Extract display fields `(timestamp, sha, preset, scale, profile, count)`."""
    try:
        doc = load_run(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return ("<invalid>", "-", "-", "-", "-", "-")

    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
    benchmarks = doc.get("benchmarks")
    count_str = str(len(benchmarks)) if isinstance(benchmarks, list) else "-"
    ts = str(meta.get("timestamp_utc", "-"))
    sha = str(meta.get("git_sha", "-"))[:7]
    preset = str(meta.get("build_preset", "-"))
    scale = str(meta.get("scale", "-"))
    profile = str(meta.get("resource_profile", "-"))
    return (ts, sha, preset, scale, profile, count_str)


def _print_simple_table(
    title: str,
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    *,
    right_align: set[int] | None = None,
) -> None:
    """Print a clean aligned plain-text table."""
    print(title)
    if not rows:
        print("  (none)")
        print()
        return

    right_cols = right_align or set()
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]

    def _pad(text: str, idx: int) -> str:
        return text.rjust(widths[idx]) if idx in right_cols else text.ljust(widths[idx])

    print("  ".join(_pad(h, i) for i, h in enumerate(headers)))
    print("  ".join("-" * w for w in widths))
    for cells in rows:
        print("  ".join(_pad(c, i) for i, c in enumerate(cells)).rstrip())
    print()


def _cmd_run(args: argparse.Namespace, raw_argv: Sequence[str]) -> int:
    """Handle `bench.py run`."""
    try:
        filter_regex = _validate_regex(args.filter, "--filter")
        baseline_name = (
            _validate_baseline_name(args.save) if args.save is not None else None
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.repeat is not None and args.repeat < 1:
        print("ERROR: --repeat must be >= 1", file=sys.stderr)
        return 1
    if args.max_cores is not None and args.max_cores < 0:
        print("ERROR: --max-cores must be >= 0", file=sys.stderr)
        return 1
    if args.max_memory_mb is not None and args.max_memory_mb < 0:
        print("ERROR: --max-memory-mb must be >= 0", file=sys.stderr)
        return 1
    if args.timeout is not None and args.timeout <= 0.0:
        print("ERROR: --timeout must be > 0", file=sys.stderr)
        return 1
    if args.min_free_disk_gb is not None and args.min_free_disk_gb < 0.0:
        print("ERROR: --min-free-disk-gb must be >= 0", file=sys.stderr)
        return 1

    resource_profile = "safe" if args.safe else (args.resource_profile or "full")
    guardrails = _build_guardrail_config(
        scale=args.scale,
        resource_profile=resource_profile,
        timeout_override=args.timeout,
        min_free_disk_override=args.min_free_disk_gb,
    )

    compare_base_doc: dict[str, Any] | None = None
    if args.compare is not None:
        try:
            compare_base_path = resolve_result_ref(
                args.compare, _RESULTS_DIR, _BASELINES_DIR
            )
            compare_base_doc = load_run(compare_base_path)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"ERROR: Cannot resolve --compare {args.compare!r}: {exc}",
                file=sys.stderr,
            )
            return 1

    try:
        check_free_disk_space(_RESULTS_DIR, guardrails.min_free_disk_gb)
    except GuardrailAbort as exc:
        print(f"ERROR [{exc.reason}]: {exc}", file=sys.stderr)
        return 1

    required_bins = _required_binaries_for_suite(args.suite)
    try:
        effective_preset, build_dir = _resolve_build_context(
            requested_preset=args.preset,
            required_bins=required_bins,
            do_build=bool(args.build),
            guardrails=guardrails,
        )
    except GuardrailAbort as exc:
        print(f"ERROR [{exc.reason}]: {exc}", file=sys.stderr)
        return 130 if exc.reason == "ABORTED_SIGINT" else 1
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    max_cores = int(args.max_cores or 0)
    max_memory_mb = int(args.max_memory_mb or 0)
    all_benchmarks: list[dict[str, Any]] = []

    try:
        with ManagedScratchDir(_RESULTS_DIR) as scratch_dir:
            if args.suite in ("micro", "all"):
                all_benchmarks.extend(
                    _run_micro_suite(
                        build_dir=build_dir,
                        scale=args.scale,
                        filter_regex=filter_regex,
                        repeat=args.repeat,
                        scratch_dir=scratch_dir,
                        guardrails=guardrails,
                    )
                )
            if args.suite in _SPECIALIZED_MICRO_SUITES:
                all_benchmarks.extend(
                    _run_micro_suite(
                        build_dir=build_dir,
                        scale=args.scale,
                        filter_regex=filter_regex,
                        repeat=args.repeat,
                        scratch_dir=scratch_dir,
                        guardrails=guardrails,
                        suites=_SPECIALIZED_MICRO_SUITES[args.suite],
                    )
                )

            if args.suite in ("macro", "all"):
                all_benchmarks.extend(
                    _run_macro_suite(
                        build_dir=build_dir,
                        results_dir=_RESULTS_DIR,
                        scale=args.scale,
                        filter_regex=filter_regex,
                        repeat=args.repeat,
                        reuse_data=bool(args.reuse_data),
                        explain=bool(args.explain),
                        resource_profile=resource_profile,
                        max_cores=max_cores,
                        max_memory_mb=max_memory_mb,
                        scratch_dir=scratch_dir,
                        guardrails=guardrails,
                    )
                )

            if args.suite in ("wire", "all"):
                print("==> [wire] Running Layer 3 live TCP wire suite...", flush=True)
                wire_entries = run_wire_suite(
                    server_bin=build_dir / "rocksql-server",
                    scale=args.scale,
                    resource_profile=resource_profile,
                    guardrails=guardrails,
                    data_dir=(_RESULTS_DIR / ".data_cache")
                    if args.reuse_data
                    else None,
                    reuse_data=bool(args.reuse_data),
                    filter_regex=filter_regex,
                    max_cores=max_cores,
                    max_memory_mb=max_memory_mb,
                )
                print(
                    f"    -> {len(wire_entries)} benchmark(s) recorded",
                    flush=True,
                )
                all_benchmarks.extend(wire_entries)
    except GuardrailAbort as exc:
        print(f"ERROR [{exc.reason}]: {exc}", file=sys.stderr)
        if exc.reason == "ABORTED_SIGINT":
            return 130
        if exc.reason == "ABORTED_SIGTERM":
            return 143
        return 1
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not all_benchmarks:
        print(
            "ERROR: No benchmarks matched or executed. "
            "Check `--filter`, `--suite`, or host tooling (`pgbench`).",
            file=sys.stderr,
        )
        return 1

    command_str = shlex.join(["bench.py", *raw_argv])
    metadata = collect_metadata(
        build_preset=effective_preset,
        scale=args.scale,
        resource_profile=resource_profile,
        command=command_str,
        repo_root=_REPO_ROOT,
    )
    doc = build_run_document(metadata, all_benchmarks)
    saved_path = save_run(doc, _RESULTS_DIR)

    baseline_path: Path | None = None
    if baseline_name is not None:
        baseline_path = _BASELINES_DIR / f"{baseline_name}.json"
        _atomic_copy_file(saved_path, baseline_path)

    _print_run_summary(doc, saved_path=saved_path, baseline_path=baseline_path)

    if compare_base_doc is not None:
        report = compare_runs(
            compare_base_doc,
            doc,
            filter_regex=filter_regex,
        )
        print(format_terminal_table(report, color=_use_color()), end="")

    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    """Handle `bench.py list`."""
    baseline_rows: list[tuple[str, ...]] = []
    if _BASELINES_DIR.is_dir():
        for path in sorted(_BASELINES_DIR.glob("*.json")):
            if not path.is_file():
                continue
            ts, sha, preset, scale, profile, cnt = _summarize_run_file(path)
            baseline_rows.append((path.stem, ts, sha, preset, scale, profile, cnt))

    _print_simple_table(
        f"Named Baselines ({_BASELINES_DIR}):",
        ("Name", "Timestamp (UTC)", "SHA", "Preset", "Scale", "Profile", "Cases"),
        baseline_rows,
        right_align={6},
    )

    run_rows: list[tuple[str, ...]] = []
    if _RESULTS_DIR.is_dir():
        latest_name = _resolve_pointer_target_name(_RESULTS_DIR / "latest.json")
        prev_name = _resolve_pointer_target_name(_RESULTS_DIR / "prev.json")

        candidates = [
            path
            for path in _RESULTS_DIR.glob("*.json")
            if path.is_file() and path.name not in ("latest.json", "prev.json")
        ]
        candidates.sort(key=lambda p: p.name, reverse=True)
        for path in candidates:
            tags: list[str] = []
            if path.name == latest_name:
                tags.append("latest")
            if path.name == prev_name:
                tags.append("prev")
            tag_str = ",".join(tags) if tags else "-"
            ts, sha, preset, scale, profile, cnt = _summarize_run_file(path)
            run_rows.append((path.name, tag_str, ts, sha, preset, scale, profile, cnt))

    _print_simple_table(
        f"Recent Runs ({_RESULTS_DIR}):",
        (
            "File",
            "Tag",
            "Timestamp (UTC)",
            "SHA",
            "Preset",
            "Scale",
            "Profile",
            "Cases",
        ),
        run_rows,
        right_align={7},
    )
    return 0


def _cmd_save_baseline(args: argparse.Namespace) -> int:
    """Handle `bench.py save-baseline <name> [ref]`."""
    try:
        baseline_name = _validate_baseline_name(args.name)
        src_path = resolve_result_ref(args.ref, _RESULTS_DIR, _BASELINES_DIR)
        doc = load_run(src_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    dst_path = _BASELINES_DIR / f"{baseline_name}.json"
    _atomic_copy_file(src_path, dst_path)
    count = len(doc.get("benchmarks") or [])
    print(
        f"Saved baseline '{baseline_name}' -> {dst_path} "
        f"(from {src_path.name}, {count} benchmarks)"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Handle `bench.py compare <base> <cand>`."""
    try:
        filter_regex = _validate_regex(args.filter, "--filter")
        base_path = resolve_result_ref(args.base, _RESULTS_DIR, _BASELINES_DIR)
        cand_path = resolve_result_ref(args.cand, _RESULTS_DIR, _BASELINES_DIR)
        base_doc = load_run(base_path)
        cand_doc = load_run(cand_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    report = compare_runs(
        base_doc,
        cand_doc,
        threshold_pct=args.threshold,
        noise_cv_pct=args.noise_cv,
        filter_regex=filter_regex,
    )
    print(format_terminal_table(report, color=_use_color()), end="")

    if args.markdown is not None:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_markdown_report(report), encoding="utf-8")
        print(f"Markdown report written: {md_path}")

    if args.fail_on_regression and report.regression_count > 0:
        return 1
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    """Handle `bench.py profile <micro|macro|wire> <filter>`."""
    try:
        filter_regex = _validate_regex(args.filter, "<filter>")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    assert filter_regex is not None

    if args.duration < 1:
        print("ERROR: --duration must be >= 1", file=sys.stderr)
        return 1

    guardrails = _build_guardrail_config(
        scale=args.scale,
        resource_profile="full",
        timeout_override=max(
            _SCALE_GUARDRAILS[args.scale]["timeout_sec"],
            float(args.duration + 60),
        ),
    )

    try:
        check_free_disk_space(_RESULTS_DIR, guardrails.min_free_disk_gb)
    except GuardrailAbort as exc:
        print(f"ERROR [{exc.reason}]: {exc}", file=sys.stderr)
        return 1

    required_bins = _required_binaries_for_suite(args.layer)
    try:
        # Micro profiling accepts partial single-target builds; `profile_benchmark`
        # validates that `--filter` matches one of the compiled binaries.
        _preset, build_dir = _resolve_build_context(
            requested_preset=args.preset,
            required_bins=required_bins,
            do_build=False,
            guardrails=guardrails,
            require_all=args.layer != "micro",
        )
        report = profile_benchmark(
            layer=args.layer,
            filter_regex=filter_regex,
            build_dir=build_dir,
            results_dir=_RESULTS_DIR,
            duration_sec=args.duration,
            scale=args.scale,
            guardrails=guardrails,
        )
    except GuardrailAbort as exc:
        print(f"ERROR [{exc.reason}]: {exc}", file=sys.stderr)
        if exc.reason == "ABORTED_SIGINT":
            return 130
        if exc.reason == "ABORTED_SIGTERM":
            return 143
        return 1
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    status = str(report.get("status", "unknown"))
    rocksql_frames = report.get("rocksql_hot_frames") or []
    trace_path = report.get("trace_path")
    if status == "ok":
        print(
            f"Profile complete: tool={report.get('profiler_tool')}, "
            f"rocksql_frames={len(rocksql_frames)}, trace={trace_path}"
        )
        return 0
    if status == "degraded_no_profiler":
        if args.layer == "wire":
            print(
                "Profile completed without CPU sampling (wire workload summary only)."
            )
        elif args.layer == "macro":
            print("Profile completed without CPU sampling (EXPLAIN telemetry only).")
        else:
            print("Profile completed without CPU sampling.")
        return 0
    return 1


def _cmd_clean(args: argparse.Namespace) -> int:
    """Handle `bench.py clean [--all]`."""
    removed: list[Path] = []
    if _RESULTS_DIR.is_dir():
        for tmp_entry in sorted(_RESULTS_DIR.glob(".tmp_*")):
            if tmp_entry.is_dir() and not tmp_entry.is_symlink():
                shutil.rmtree(tmp_entry, ignore_errors=True)
            else:
                tmp_entry.unlink(missing_ok=True)
            removed.append(tmp_entry)

        data_cache = _RESULTS_DIR / ".data_cache"
        if data_cache.exists() or data_cache.is_symlink():
            if data_cache.is_dir() and not data_cache.is_symlink():
                shutil.rmtree(data_cache, ignore_errors=True)
            else:
                data_cache.unlink(missing_ok=True)
            removed.append(data_cache)

        if args.all:
            for json_entry in sorted(_RESULTS_DIR.glob("*.json")):
                if json_entry.is_dir() and not json_entry.is_symlink():
                    shutil.rmtree(json_entry, ignore_errors=True)
                else:
                    json_entry.unlink(missing_ok=True)
                removed.append(json_entry)

            profiles_dir = _RESULTS_DIR / "profiles"
            if profiles_dir.exists() or profiles_dir.is_symlink():
                if profiles_dir.is_dir() and not profiles_dir.is_symlink():
                    shutil.rmtree(profiles_dir, ignore_errors=True)
                else:
                    profiles_dir.unlink(missing_ok=True)
                removed.append(profiles_dir)

    if removed:
        print(f"Cleaned {len(removed)} item(s) under {_RESULTS_DIR}.")
    else:
        print("Nothing to clean.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser for `benchmarks/bench.py`."""
    parser = argparse.ArgumentParser(
        prog="bench.py",
        description="Unified RockSQL 3-layer benchmark, diff, and hotspot profiler CLI",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    run_p = subparsers.add_parser(
        "run",
        help="Execute Micro, Macro, and/or Wire benchmarks and save Schema v1 JSON",
    )
    run_p.add_argument(
        "--suite",
        choices=(
            "micro",
            "vector",
            "text",
            "graph",
            "document",
            "spatial",
            "columnar",
            "timeseries",
            "kv",
            "macro",
            "wire",
            "all",
        ),
        default="all",
        help="Benchmark layer(s) to run (default: all)",
    )
    run_p.add_argument(
        "--scale",
        choices=("quick", "standard", "large"),
        default="standard",
        help="Dataset & iteration scale preset (default: standard)",
    )
    run_p.add_argument(
        "--filter",
        default=None,
        help="Optional regex filter matched against benchmark IDs",
    )
    run_p.add_argument(
        "--preset",
        choices=("bench", "default"),
        default=None,
        help="CMake build preset to execute (default: bench, fallback to default)",
    )
    run_p.add_argument(
        "--build",
        action="store_true",
        help="Configure (if needed) and build `rocksql_benchmarks` before running",
    )
    run_p.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="Override repetition/run count for Micro and Macro suites",
    )
    run_p.add_argument(
        "--reuse-data",
        action="store_true",
        help="Reuse preloaded Macro/Wire dataset cache when fingerprints match",
    )
    run_p.add_argument(
        "--explain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture EXPLAIN (ANALYZE, BUFFERS) telemetry in Macro (default: on)",
    )
    run_p.add_argument(
        "--safe",
        action="store_true",
        help="Shorthand for `--resource-profile safe` (background throttled mode)",
    )
    run_p.add_argument(
        "--resource-profile",
        choices=("full", "safe"),
        default=None,
        help="Host resource governance profile (default: full)",
    )
    run_p.add_argument(
        "--max-cores",
        type=int,
        default=None,
        help="Override worker thread cap for Macro/Wire (0 = profile default)",
    )
    run_p.add_argument(
        "--max-memory-mb",
        type=int,
        default=None,
        help="Override total memory budget in MiB for Macro/Wire (0 = profile default)",
    )
    run_p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Override per-process wall-clock timeout in seconds",
    )
    run_p.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=None,
        help="Override pre-flight minimum free disk space threshold in GiB",
    )
    run_p.add_argument(
        "--save",
        metavar="NAME",
        default=None,
        help="Also save run result as named baseline `benchmarks/baselines/<NAME>.json`",
    )
    run_p.add_argument(
        "--compare",
        metavar="REF",
        default=None,
        help="Immediately diff this run against baseline/run REF (`latest`, name, path)",
    )

    subparsers.add_parser(
        "list",
        help="List named baselines and recent benchmark run files",
    )

    save_p = subparsers.add_parser(
        "save-baseline",
        help="Save a run reference (default: latest) as a named baseline",
    )
    save_p.add_argument("name", help="Baseline name (saved as `<name>.json`)")
    save_p.add_argument(
        "ref",
        nargs="?",
        default="latest",
        help="Result reference (`latest`, `prev`, baseline name, or JSON path)",
    )

    cmp_p = subparsers.add_parser(
        "compare",
        help="Compare two benchmark runs with noise-aware regression detection",
    )
    cmp_p.add_argument("base", help="Baseline reference (`latest`, `prev`, name, path)")
    cmp_p.add_argument(
        "cand", help="Candidate reference (`latest`, `prev`, name, path)"
    )
    cmp_p.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="Percentage delta threshold for REGRESSION/IMPROVEMENT (default: 5.0)",
    )
    cmp_p.add_argument(
        "--noise-cv",
        type=float,
        default=10.0,
        help="CV%% threshold above which a benchmark is classified NOISY (default: 10.0)",
    )
    cmp_p.add_argument(
        "--filter",
        default=None,
        help="Optional regex filter restricting compared benchmark IDs",
    )
    cmp_p.add_argument(
        "--markdown",
        default=None,
        help="Write a shareable GitHub-Flavored Markdown report to this file",
    )
    cmp_p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if one or more regressions are detected",
    )

    prof_p = subparsers.add_parser(
        "profile",
        help="Run EXPLAIN/wire summary + OS CPU hotspot sampling (`sample`/`perf`)",
    )
    prof_p.add_argument(
        "layer",
        choices=("micro", "macro", "wire"),
        help="Target benchmark layer (`micro`, `macro`, or `wire`)",
    )
    prof_p.add_argument(
        "filter",
        help="Regex matching the single benchmark or workload to profile",
    )
    prof_p.add_argument(
        "--duration",
        type=int,
        default=5,
        help="OS CPU sampling duration in seconds (default: 5)",
    )
    prof_p.add_argument(
        "--scale",
        choices=("quick", "standard", "large"),
        default="standard",
        help="Dataset scale for Macro/Wire profiling (default: standard)",
    )
    prof_p.add_argument(
        "--preset",
        choices=("bench", "default"),
        default=None,
        help="CMake build preset containing debug symbols (default: bench)",
    )

    clean_p = subparsers.add_parser(
        "clean",
        help="Remove temporary scratch directories and reusable dataset caches",
    )
    clean_p.add_argument(
        "--all",
        action="store_true",
        help="Also delete historical run JSONs and saved CPU profile traces",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.subcommand == "run":
        return _cmd_run(args, raw_argv)
    if args.subcommand == "list":
        return _cmd_list(args)
    if args.subcommand == "save-baseline":
        return _cmd_save_baseline(args)
    if args.subcommand == "compare":
        return _cmd_compare(args)
    if args.subcommand == "profile":
        return _cmd_profile(args)
    if args.subcommand == "clean":
        return _cmd_clean(args)

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
