# =============================================================================
# benchmarks/lib/schema.py — Unified Schema v1 Adapters & Run Metadata Store
# =============================================================================
#
# Normalizes all three benchmark layers (Layer 1 Google Benchmark Micro,
# Layer 2 C++ Macro `rocksql_bench_macro`, and Layer 3 Wire `pgbench`/`psycopg`)
# into self-contained Schema v1 JSON run documents, collects deterministic host
# and git metadata, persists timestamped runs with `latest.json` / `prev.json`
# pointers, and resolves named baselines or explicit result file references.
#
# Strictly Python stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# Canonical Layer 1 micro benchmark suites shared by `bench.py` and
# `profiler.py` so binary discovery cannot drift from `CMakeLists.txt`.
CORE_MICRO_SUITES: tuple[tuple[str, str], ...] = (
    ("storage_runtime", "rocksql_bench_storage_runtime"),
    ("columnar_exec", "rocksql_bench_columnar_exec"),
    ("txn_engine", "rocksql_bench_txn_engine"),
)

# Named specialized Layer 1 micro suites dispatched individually via `--suite`
# (kept separate from `CORE_MICRO_SUITES` so `--suite micro` and `--suite all`
# stay focused on the core three micro binaries unless explicitly requested).
SPECIALIZED_MICRO_SUITES: dict[str, tuple[tuple[str, str], ...]] = {
    "vector": (("vector_hnsw", "rocksql_bench_vector_hnsw"),),
    "text": (("bm25_search", "rocksql_bench_bm25_search"),),
    "graph": (("graph_csr", "rocksql_bench_graph_csr"),),
    "document": (("document_db", "rocksql_bench_document_db"),),
    "spatial": (("spatial_htap", "rocksql_bench_spatial_htap"),),
    "columnar": (("partition_columnar", "rocksql_bench_partition_columnar"),),
    "timeseries": (
        ("pax_ts_codecs", "rocksql_bench_pax_ts_codecs"),
        ("timeseries", "rocksql_bench_timeseries"),
    ),
    "kv": (("kv", "rocksql_bench_kv"),),
}

ALL_MICRO_BINARIES: tuple[str, ...] = (
    *(binary for _, binary in CORE_MICRO_SUITES),
    *(binary for suites in SPECIALIZED_MICRO_SUITES.values() for _, binary in suites),
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Built-in Google Benchmark JSON entry keys that are structural metadata or
# primary timing fields rather than rate/user counters.
_GBENCH_BUILTIN_FIELDS = frozenset(
    {
        "name",
        "family_index",
        "per_family_instance_index",
        "run_name",
        "run_type",
        "repetitions",
        "repetition_index",
        "threads",
        "iterations",
        "real_time",
        "cpu_time",
        "time_unit",
        "aggregate_name",
        "aggregate_unit",
        "error_occurred",
        "error_message",
        "label",
        "big_o",
        "rms",
    }
)


def _run_cmd_stdout(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = 5.0,
) -> str | None:
    """Run a short metadata probe command and return stripped stdout on success."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _detect_compiler(repo_root: Path, build_preset: str) -> str:
    """Detect the C++ compiler version string for metadata provenance."""
    cache_dir = "build" if build_preset == "default" else f"build-{build_preset}"
    cache_file = repo_root / cache_dir / "CMakeCache.txt"
    compiler_bin = os.environ.get("CXX") or "c++"

    if cache_file.is_file():
        try:
            for line in cache_file.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.startswith("CMAKE_CXX_COMPILER:FILEPATH="):
                    val = line.split("=", 1)[1].strip()
                    if val:
                        compiler_bin = val
                    break
        except OSError:
            pass

    output = _run_cmd_stdout([compiler_bin, "--version"])
    if not output:
        return "unknown"

    first_line = output.splitlines()[0].strip()
    apple_match = re.search(r"Apple clang version\s+([0-9]+(?:\.[0-9]+)*)", first_line)
    if apple_match:
        return f"AppleClang {apple_match.group(1)}"

    clang_match = re.search(r"clang version\s+([0-9]+(?:\.[0-9]+)*)", first_line)
    if clang_match:
        return f"Clang {clang_match.group(1)}"

    gcc_match = re.search(r"g\+\+.*?\s+([0-9]+(?:\.[0-9]+)+)$", first_line)
    if gcc_match:
        return f"GCC {gcc_match.group(1)}"

    return first_line


def _detect_os_name() -> str:
    """Return a concise host OS string (e.g. `macOS-27.2.1` or `Linux-...`)."""
    system = platform.system()
    if system == "Darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            return f"macOS-{mac_ver}"
        sw_ver = _run_cmd_stdout(["sw_vers", "-productVersion"])
        if sw_ver:
            return f"macOS-{sw_ver}"
        return "macOS"
    if system == "Linux":
        return f"Linux-{platform.release()}"
    return platform.platform()


def _detect_cpu_brand() -> str:
    """Return the host CPU brand string across macOS and Linux."""
    system = platform.system()
    if system == "Darwin":
        brand = _run_cmd_stdout(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    if line.lower().startswith("model name") and ":" in line:
                        return line.split(":", 1)[1].strip()
            except OSError:
                pass
    return platform.processor() or platform.machine() or "unknown"


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Convert `value` to a finite float, substituting `default` otherwise."""
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _median_sorted(sorted_vals: list[float]) -> float:
    """Compute exact median from an already-sorted non-empty list."""
    count = len(sorted_vals)
    if count == 0:
        return 0.0
    mid = count // 2
    if count % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def _percentile_sorted(sorted_vals: list[float], q: float) -> float:
    """Compute nearest-rank percentile matching `ComputeStats` in C++ harness."""
    count = len(sorted_vals)
    if count == 0:
        return 0.0
    rank = math.ceil(q * count)
    idx = 0 if rank <= 0 else min(count - 1, rank - 1)
    return sorted_vals[idx]


def _sample_stddev(values: list[float], mean_val: float) -> float:
    """Compute sample standard deviation (N - 1 denominator)."""
    if len(values) <= 1:
        return 0.0
    sq_sum = sum((v - mean_val) ** 2 for v in values)
    return math.sqrt(sq_sum / float(len(values) - 1))


def _resolve_gbench_base_name(entry: dict[str, Any], agg_name: str) -> str:
    """Extract the base benchmark name from a Google Benchmark record."""
    run_name = entry.get("run_name")
    if isinstance(run_name, str) and run_name:
        return run_name

    name = str(entry.get("name", ""))
    if agg_name and name.endswith(f"_{agg_name}"):
        return name[: -(len(agg_name) + 1)]
    return name


def _extract_gbench_counters(entry: dict[str, Any]) -> dict[str, float]:
    """Extract throughput rates and custom user counters from a GBench record."""
    counters: dict[str, float] = {}
    for key, val in entry.items():
        if key in _GBENCH_BUILTIN_FIELDS:
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            counters[str(key)] = _finite_float(val)
    if entry.get("error_occurred"):
        counters["error_count"] = 1.0
    return counters


def collect_metadata(
    build_preset: str,
    scale: str,
    resource_profile: str,
    command: str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Collect Schema v1 run provenance metadata for the current host and repo."""
    root = repo_root if repo_root is not None else _REPO_ROOT

    git_sha = _run_cmd_stdout(["git", "rev-parse", "HEAD"], cwd=root) or "unknown"
    git_branch = (
        _run_cmd_stdout(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
        or "unknown"
    )
    dirty_out = _run_cmd_stdout(["git", "status", "--porcelain"], cwd=root)
    git_dirty = bool(dirty_out) if dirty_out is not None else False

    return {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "build_preset": str(build_preset),
        "compiler": _detect_compiler(root, build_preset),
        "os": _detect_os_name(),
        "arch": platform.machine() or "unknown",
        "cpu_brand": _detect_cpu_brand(),
        "cpu_cores": int(os.cpu_count() or 1),
        "scale": str(scale),
        "resource_profile": str(resource_profile),
        "command": str(command),
    }


def _extract_dict_list(
    raw_json: Any,
    key: str,
    label: str,
) -> list[dict[str, Any]]:
    """Validate that `raw_json[key]` is a JSON array of objects."""
    if not isinstance(raw_json, dict) or key not in raw_json:
        raise ValueError(f"Malformed {label} JSON: missing '{key}' key")

    items = raw_json[key]
    if not isinstance(items, list):
        raise ValueError(  # noqa: TRY004 - schema validation consistently raises ValueError
            f"Malformed {label} JSON: '{key}' must be a list"
        )

    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004 - schema validation consistently raises ValueError
                f"Malformed {label} entry at index {idx}: expected dict"
            )
    return items


def _build_gbench_entry(
    base_name: str,
    suite_name: str,
    iters: list[dict[str, Any]],
    aggs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build one normalized Schema v1 entry from grouped GBench records."""
    iter_times = sorted(_finite_float(item.get("real_time", 0.0)) for item in iters)

    if aggs:
        primary_agg = (
            aggs.get("median") or aggs.get("mean") or next(iter(aggs.values()))
        )
        median_val = (
            _finite_float(aggs["median"].get("real_time", 0.0))
            if "median" in aggs
            else (
                _median_sorted(iter_times)
                if iter_times
                else _finite_float(primary_agg.get("real_time", 0.0))
            )
        )
        mean_val = (
            _finite_float(aggs["mean"].get("real_time", 0.0))
            if "mean" in aggs
            else (
                sum(iter_times) / float(len(iter_times)) if iter_times else median_val
            )
        )
        stddev_val = (
            _finite_float(aggs["stddev"].get("real_time", 0.0))
            if "stddev" in aggs
            else _sample_stddev(iter_times, mean_val)
        )
        if "cv" in aggs:
            # Google Benchmark emits CV as a fraction (e.g. 0.038 == 3.8%).
            cv_pct = _finite_float(aggs["cv"].get("real_time", 0.0)) * 100.0
        else:
            cv_pct = (stddev_val / mean_val * 100.0) if mean_val > 0.0 else 0.0

        min_val = iter_times[0] if iter_times else median_val
        max_val = iter_times[-1] if iter_times else median_val
        p95_val = _percentile_sorted(iter_times, 0.95) if iter_times else median_val
        p99_val = _percentile_sorted(iter_times, 0.99) if iter_times else median_val
        unit = str(primary_agg.get("time_unit", "ns"))
        iterations_count = int(primary_agg.get("iterations") or len(iter_times) or 1)
        counter_source = (
            aggs.get("median")
            or aggs.get("mean")
            or (iters[0] if iters else primary_agg)
        )
    else:
        ref_entry = iters[0]
        unit = str(ref_entry.get("time_unit", "ns"))
        median_val = _median_sorted(iter_times)
        mean_val = sum(iter_times) / float(len(iter_times))
        stddev_val = _sample_stddev(iter_times, mean_val)
        cv_pct = (stddev_val / mean_val * 100.0) if mean_val > 0.0 else 0.0
        min_val = iter_times[0]
        max_val = iter_times[-1]
        p95_val = _percentile_sorted(iter_times, 0.95)
        p99_val = _percentile_sorted(iter_times, 0.99)
        iterations_count = (
            int(ref_entry.get("iterations", 1))
            if len(iter_times) == 1
            else len(iter_times)
        )
        counter_source = ref_entry

    counters = _extract_gbench_counters(counter_source)
    if any(bool(it.get("error_occurred")) for it in iters):
        counters["error_count"] = max(counters.get("error_count", 0.0), 1.0)

    return {
        "id": base_name,
        "layer": "micro",
        "suite": suite_name,
        "unit": unit,
        "primary_metric": "median",
        "lower_is_better": True,
        "stats": {
            "median": median_val,
            "mean": mean_val,
            "p50": median_val,
            "p95": p95_val,
            "p99": p99_val,
            "min": min_val,
            "max": max_val,
            "stddev": stddev_val,
            "cv_pct": cv_pct,
            "iterations": iterations_count,
        },
        "counters": counters,
        "explain_top_ops": [],
    }


def adapt_google_benchmark(
    raw_json: dict[str, Any],
    suite_name: str,
) -> list[dict[str, Any]]:
    """Normalize Google Benchmark JSON output into unified Schema v1 entries.

    Handles both multi-repetition runs (collapsing `median`/`mean`/`stddev`/`cv`
    aggregate records and converting Google Benchmark's fractional `cv` such as
    `0.038` into `cv_pct = 3.8`) and single-run invocations (`repetitions == 1`).
    Custom counters and `bytes_per_second`/`items_per_second` are preserved from
    the `median`/`mean`/iteration record so `stddev`/`cv` zero-counters never
    clobber actual measurements.
    """
    raw_benchmarks = _extract_dict_list(raw_json, "benchmarks", "Google Benchmark")
    if not raw_benchmarks:
        return []

    groups: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw_benchmarks):
        if "name" not in entry or (
            "real_time" not in entry and not entry.get("error_occurred")
        ):
            raise ValueError(
                f"Malformed Google Benchmark entry at index {idx}: "
                "missing 'name' or 'real_time'"
            )

        run_type = entry.get("run_type")
        if run_type is None:
            run_type = "aggregate" if "aggregate_name" in entry else "iteration"

        if run_type == "aggregate":
            agg_name = str(entry.get("aggregate_name", "")).strip()
            base_name = _resolve_gbench_base_name(entry, agg_name)
            grp = groups.setdefault(base_name, {"iterations": [], "aggregates": {}})
            if agg_name:
                grp["aggregates"][agg_name] = entry
        elif run_type == "iteration":
            base_name = _resolve_gbench_base_name(entry, "")
            grp = groups.setdefault(base_name, {"iterations": [], "aggregates": {}})
            grp["iterations"].append(entry)
        else:
            raise ValueError(
                f"Unsupported Google Benchmark run_type {run_type!r} for {entry['name']!r}"
            )

    return [
        _build_gbench_entry(base_name, suite_name, grp["iterations"], grp["aggregates"])
        for base_name, grp in groups.items()
        if grp["aggregates"] or grp["iterations"]
    ]


def adapt_macro_json(raw_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize `rocksql_bench_macro` `--json-out` output to Schema v1 entries."""
    if (
        isinstance(raw_json, dict)
        and "suite_layer" in raw_json
        and raw_json["suite_layer"] != "macro"
    ):
        raise ValueError(
            f"Unexpected suite_layer {raw_json['suite_layer']!r} in Macro JSON"
        )

    results = _extract_dict_list(raw_json, "results", "Macro benchmark")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(results):
        if "id" not in item or not isinstance(item.get("stats"), dict):
            raise ValueError(
                f"Malformed Macro entry at index {idx}: missing 'id' or 'stats'"
            )

        raw_stats = item["stats"]
        median_val = _finite_float(raw_stats.get("median", 0.0))
        mean_val = _finite_float(raw_stats.get("mean", median_val))
        stats = {
            "median": median_val,
            "mean": mean_val,
            "p50": _finite_float(raw_stats.get("p50", median_val)),
            "p95": _finite_float(raw_stats.get("p95", median_val)),
            "p99": _finite_float(raw_stats.get("p99", median_val)),
            "min": _finite_float(raw_stats.get("min", median_val)),
            "max": _finite_float(raw_stats.get("max", median_val)),
            "stddev": _finite_float(raw_stats.get("stddev", 0.0)),
            "cv_pct": _finite_float(raw_stats.get("cv_pct", 0.0)),
            "iterations": int(raw_stats.get("iterations", 1)),
        }

        raw_counters = item.get("counters", {})
        counters: dict[str, float] = {}
        if isinstance(raw_counters, dict):
            for key, val in raw_counters.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    counters[str(key)] = _finite_float(val)

        raw_ops = item.get("explain_top_ops", [])
        explain_ops: list[dict[str, Any]] = []
        if isinstance(raw_ops, list):
            for op in raw_ops:
                if isinstance(op, dict):
                    explain_ops.append(
                        {
                            "op": str(op.get("op", "")),
                            "time_ms": _finite_float(op.get("time_ms", 0.0)),
                            "rows": int(op.get("rows", 0)),
                        }
                    )

        bench_id = str(item["id"])
        suite = str(item.get("suite") or bench_id.split("/", 1)[0])
        normalized.append(
            {
                "id": bench_id,
                "layer": "macro",
                "suite": suite,
                "unit": str(item.get("unit", "ms")),
                "primary_metric": str(item.get("primary_metric", "median")),
                "lower_is_better": bool(item.get("lower_is_better", True)),
                "stats": stats,
                "counters": counters,
                "explain_top_ops": explain_ops,
            }
        )

    return normalized


def build_run_document(
    metadata: dict[str, Any],
    benchmarks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a complete Schema v1 run document from metadata and benchmarks."""
    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": dict(metadata),
        "benchmarks": [dict(entry) for entry in benchmarks],
    }


def _format_run_filename(metadata: dict[str, Any]) -> str:
    """Build `<YYYYMMDD-HHMMSS>_<shortsha>_<scale>.json` from run metadata."""
    ts_raw = str(metadata.get("timestamp_utc", ""))
    dt: datetime | None = None
    if ts_raw:
        try:
            dt = datetime.fromisoformat(ts_raw)
        except ValueError:
            dt = None
    if dt is None:
        dt = datetime.now(UTC)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ts_slug = dt.astimezone(UTC).strftime("%Y%m%d-%H%M%S")

    sha_clean = re.sub(r"[^a-zA-Z0-9_-]", "", str(metadata.get("git_sha", "")))
    short_sha = sha_clean[:7] if sha_clean else "unknown"

    scale_clean = re.sub(r"[^a-zA-Z0-9_-]", "", str(metadata.get("scale", "")))
    scale_slug = scale_clean or "unknown"

    return f"{ts_slug}_{short_sha}_{scale_slug}.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically using a temporary sibling file and `os.replace`."""
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    serialized = json.dumps(payload, indent=2) + "\n"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _update_pointer(pointer_path: Path, target: Path) -> None:
    """Atomically point `pointer_path` to `target` via relative symlink (or copy)."""
    tmp_link = pointer_path.parent / f".{pointer_path.name}.tmp.{os.getpid()}"
    tmp_link.unlink(missing_ok=True)
    link_target: str | Path = (
        target.name if target.parent == pointer_path.parent else target
    )
    try:
        tmp_link.symlink_to(link_target)
        os.replace(tmp_link, pointer_path)
    except OSError:
        tmp_link.unlink(missing_ok=True)
        shutil.copy2(target, tmp_link)
        os.replace(tmp_link, pointer_path)


def save_run(doc: dict[str, Any], results_dir: Path) -> Path:
    """Persist a run document and rotate `latest.json` and `prev.json` pointers."""
    results_dir.mkdir(parents=True, exist_ok=True)
    metadata = doc.get("metadata", {})
    base_name = _format_run_filename(metadata if isinstance(metadata, dict) else {})
    out_path = results_dir / base_name

    if out_path.exists():
        stem = out_path.stem
        suffix = 1
        while (results_dir / f"{stem}_{suffix}.json").exists():
            suffix += 1
        out_path = results_dir / f"{stem}_{suffix}.json"

    _atomic_write_json(out_path, doc)

    latest_path = results_dir / "latest.json"
    prev_path = results_dir / "prev.json"
    if latest_path.is_symlink():
        try:
            old_link = Path(os.readlink(latest_path))
            old_target = (
                old_link if old_link.is_absolute() else (results_dir / old_link)
            )
            if old_target.is_file():
                _update_pointer(prev_path, old_target)
        except OSError:
            pass
    elif latest_path.is_file():
        tmp_prev = results_dir / f".prev.json.tmp.{os.getpid()}"
        try:
            shutil.copy2(latest_path, tmp_prev)
            os.replace(tmp_prev, prev_path)
        finally:
            tmp_prev.unlink(missing_ok=True)

    _update_pointer(latest_path, out_path)
    return out_path


def _resolve_pointer_file(pointer_path: Path) -> Path:
    """Resolve a pointer file (`latest.json` / `prev.json`), following symlinks."""
    if pointer_path.is_symlink():
        raw_target = Path(os.readlink(pointer_path))
        resolved = (
            raw_target
            if raw_target.is_absolute()
            else (pointer_path.parent / raw_target)
        )
        if resolved.is_file():
            return resolved
        raise FileNotFoundError(
            f"Broken benchmark pointer {pointer_path} -> {resolved}"
        )
    if pointer_path.is_file():
        return pointer_path
    raise FileNotFoundError(f"Benchmark pointer does not exist: {pointer_path}")


def resolve_result_ref(ref: str, results_dir: Path, baselines_dir: Path) -> Path:
    """Resolve `latest`, `prev`, a baseline name, or an explicit JSON path."""
    if not ref:
        raise FileNotFoundError("Empty benchmark result reference")

    if ref in ("latest", "prev"):
        return _resolve_pointer_file(results_dir / f"{ref}.json")

    explicit = Path(ref)
    if explicit.is_file():
        return explicit

    baseline_name = ref.removesuffix(".json")
    baseline_path = baselines_dir / f"{baseline_name}.json"
    if baseline_path.is_file():
        return baseline_path

    in_results = results_dir / ref
    if in_results.is_file():
        return in_results
    in_results_json = results_dir / f"{ref}.json"
    if in_results_json.is_file():
        return in_results_json

    raise FileNotFoundError(
        f"Could not resolve benchmark result reference {ref!r} "
        f"(checked explicit path, {baselines_dir}, and {results_dir})"
    )


def load_run(path: Path) -> dict[str, Any]:
    """Load and lightly validate a Schema v1 benchmark JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "benchmarks" not in data:
        raise ValueError(f"Invalid benchmark run file (missing 'benchmarks'): {path}")
    return data
