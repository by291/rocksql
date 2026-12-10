# =============================================================================
# benchmarks/lib/wire_runner.py — Layer 3 Live TCP/UDS Server & pgbench Orchestrator
# =============================================================================
#
# Manages an isolated `rocksql-server` process on loopback (`127.0.0.1`) with
# OS-assigned ephemeral port (`--port 0`) and optional short `/tmp` Unix Domain
# Socket (`--unix-socket-dir`), non-blocking background stderr draining waiting
# for `server_started ... port=<N>`, standard-SQL OLTP dataset initialization
# (`benchmarks/wire/init_oltp.sql`) with `--reuse-data` fingerprinting,
# `pgbench -n -f` sweeps (`simple` + `prepared` + TCP `c32` + UDS `c4`/`c16`
# + striped `READ COMMITTED` RW), `psycopg3` streaming (`streaming_bench.py`),
# and a single clean restart onto `--sync-wal true` on the same data directory
# for durable group-commit measurement (`wire/pgbench_oltp_rw_sync_c16`).
#
# Strictly Python stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import contextlib
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from benchmarks.lib.supervisor import (
    GuardrailConfig,
    ManagedScratchDir,
    detect_host_ram_bytes,
    register_active_pgid,
    run_supervised,
    terminate_process_group,
    unregister_active_pgid,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WIRE_DIR = _REPO_ROOT / "benchmarks" / "wire"
_SERVER_STARTED_RE = re.compile(r"server_started\b.*\bport=(\d+)")

_SCALE_SETTINGS: dict[str, dict[str, int]] = {
    "quick": {
        "scale_rows": 50_000,
        "pgbench_duration_sec": 2,
        "stream_rows": 100_000,
        "stream_warmup": 1,
        "stream_runs": 2,
    },
    "standard": {
        "scale_rows": 200_000,
        "pgbench_duration_sec": 5,
        "stream_rows": 100_000,
        "stream_warmup": 1,
        "stream_runs": 3,
    },
    "large": {
        "scale_rows": 1_000_000,
        "pgbench_duration_sec": 10,
        "stream_rows": 100_000,
        "stream_warmup": 1,
        "stream_runs": 5,
    },
}

_PGBENCH_TPS_RE = re.compile(
    r"tps\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*\(without initial connection time\)"
)
_PGBENCH_TPS_FALLBACK_RE = re.compile(r"tps\s*=\s*([0-9]+(?:\.[0-9]+)?)")
_PGBENCH_LAT_AVG_RE = re.compile(r"latency average\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms")
_PGBENCH_LAT_STDDEV_RE = re.compile(r"latency stddev\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms")
_PGBENCH_TXNS_RE = re.compile(r"number of transactions actually processed:\s*([0-9]+)")
_PGBENCH_FAILED_RE = re.compile(r"number of failed transactions:\s*([0-9]+)")
_PGBENCH_PROGRESS_RE = re.compile(
    r"progress:\s*[0-9]+(?:\.[0-9]+)?\s*s,\s*([0-9]+(?:\.[0-9]+)?)\s*tps,"
    r"\s*lat\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*stddev\s*([0-9]+(?:\.[0-9]+)?),"
    r"\s*([0-9]+)\s*failed"
)


@dataclass(frozen=True, slots=True)
class _WireCaseSpec:
    bench_id: str
    kind: str  # "pgbench" | "streaming"
    script_name: str
    protocol: str
    clients: int
    sync_wal: bool
    sampling_rate: float
    transport: str = "tcp"  # "tcp" | "uds"


_WIRE_CASES: tuple[_WireCaseSpec, ...] = (
    _WireCaseSpec(
        bench_id="wire/pgbench_pk_select_simple_c4",
        kind="pgbench",
        script_name="pgbench_pk_select.sql",
        protocol="simple",
        clients=4,
        sync_wal=False,
        sampling_rate=0.1,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_pk_select_prepared_c4",
        kind="pgbench",
        script_name="pgbench_pk_select.sql",
        protocol="prepared",
        clients=4,
        sync_wal=False,
        sampling_rate=0.1,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_pk_select_prepared_c16",
        kind="pgbench",
        script_name="pgbench_pk_select.sql",
        protocol="prepared",
        clients=16,
        sync_wal=False,
        sampling_rate=0.1,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_pk_select_prepared_c32",
        kind="pgbench",
        script_name="pgbench_pk_select.sql",
        protocol="prepared",
        clients=32,
        sync_wal=False,
        sampling_rate=0.1,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_pk_select_uds_c4",
        kind="pgbench",
        script_name="pgbench_pk_select.sql",
        protocol="prepared",
        clients=4,
        sync_wal=False,
        sampling_rate=0.1,
        transport="uds",
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_pk_select_uds_c16",
        kind="pgbench",
        script_name="pgbench_pk_select.sql",
        protocol="prepared",
        clients=16,
        sync_wal=False,
        sampling_rate=0.1,
        transport="uds",
    ),
    # Run streaming fetch before RW update cases so it scans clean rows rather
    # than un-GC'd MVCC versions produced under `--gc-interval-ms 0`.
    _WireCaseSpec(
        bench_id="wire/streaming_fetch_100k",
        kind="streaming",
        script_name="streaming_bench.py",
        protocol="extended",
        clients=1,
        sync_wal=False,
        sampling_rate=1.0,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_oltp_rw_async_c4",
        kind="pgbench",
        script_name="pgbench_oltp_rw.sql",
        protocol="prepared",
        clients=4,
        sync_wal=False,
        sampling_rate=0.5,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_oltp_rw_async_c16",
        kind="pgbench",
        script_name="pgbench_oltp_rw.sql",
        protocol="prepared",
        clients=16,
        sync_wal=False,
        sampling_rate=0.5,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_oltp_rw_async_c32",
        kind="pgbench",
        script_name="pgbench_oltp_rw.sql",
        protocol="prepared",
        clients=32,
        sync_wal=False,
        sampling_rate=0.5,
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_oltp_rw_uds_c16",
        kind="pgbench",
        script_name="pgbench_oltp_rw.sql",
        protocol="prepared",
        clients=16,
        sync_wal=False,
        sampling_rate=0.5,
        transport="uds",
    ),
    _WireCaseSpec(
        bench_id="wire/pgbench_oltp_rw_sync_c16",
        kind="pgbench",
        script_name="pgbench_oltp_rw.sql",
        protocol="prepared",
        clients=16,
        sync_wal=True,
        sampling_rate=1.0,
    ),
)


def match_wire_cases(filter_regex: str | None) -> list[_WireCaseSpec]:
    """Return Layer 3 wire cases matching `filter_regex` (or all cases if None)."""
    pattern = re.compile(filter_regex) if filter_regex else None
    return [
        case
        for case in _WIRE_CASES
        if pattern is None or pattern.search(case.bench_id) is not None
    ]


def find_pgbench_binary() -> Path | None:
    """Locate a PostgreSQL `pgbench` executable on the host, or return None."""
    discovered = shutil.which("pgbench")
    if discovered:
        path = Path(discovered)
        if path.is_file() and os.access(path, os.X_OK):
            return path

    candidates = (
        Path("/opt/homebrew/opt/postgresql@18/bin/pgbench"),
        Path("/usr/local/opt/postgresql@18/bin/pgbench"),
        Path("/opt/homebrew/bin/pgbench"),
        Path("/usr/local/bin/pgbench"),
        Path("/usr/bin/pgbench"),
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def _find_psql_binary() -> Path | None:
    """Locate `psql` as a fallback SQL initializer when `.venv` lacks `psycopg`."""
    discovered = shutil.which("psql")
    if discovered:
        path = Path(discovered)
        if path.is_file() and os.access(path, os.X_OK):
            return path

    for path in (
        Path("/opt/homebrew/opt/postgresql@18/bin/psql"),
        Path("/usr/local/opt/postgresql@18/bin/psql"),
        Path("/opt/homebrew/bin/psql"),
        Path("/usr/local/bin/psql"),
        Path("/usr/bin/psql"),
    ):
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def _find_venv_python() -> Path:
    """Locate the repo `.venv` Python interpreter containing `psycopg`."""
    venv_py = _REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return venv_py
    return Path(sys.executable)


def _compute_stats(samples: Sequence[float]) -> dict[str, Any]:
    """Compute unified Schema v1 summary stats matching `schema.py`."""
    if not samples:
        return {
            "median": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
            "stddev": 0.0,
            "cv_pct": 0.0,
            "iterations": 0,
        }

    ordered = sorted(float(v) for v in samples)
    count = len(ordered)
    mid = count // 2
    median = ordered[mid] if count % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
    mean = sum(ordered) / float(count)

    def _pct(q: float) -> float:
        rank = math.ceil(q * count)
        idx = 0 if rank <= 0 else min(count - 1, rank - 1)
        return ordered[idx]

    if count > 1:
        sq_sum = sum((v - mean) ** 2 for v in ordered)
        stddev = math.sqrt(sq_sum / float(count - 1))
    else:
        stddev = 0.0
    cv_pct = (stddev / mean * 100.0) if mean > 0.0 else 0.0

    return {
        "median": median,
        "mean": mean,
        "p50": median,
        "p95": _pct(0.95),
        "p99": _pct(0.99),
        "min": ordered[0],
        "max": ordered[-1],
        "stddev": stddev,
        "cv_pct": cv_pct,
        "iterations": count,
    }


def _compute_latency_counters(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compute latency percentile counters from per-operation durations in ms."""
    if not latencies_ms:
        return {}
    ordered = sorted(float(v) for v in latencies_ms)
    count = len(ordered)

    def _pct(q: float) -> float:
        rank = math.ceil(q * count)
        idx = 0 if rank <= 0 else min(count - 1, rank - 1)
        return ordered[idx]

    return {
        "p50_ms": _pct(0.50),
        "p95_ms": _pct(0.95),
        "p99_ms": _pct(0.99),
        "max_ms": ordered[-1],
    }


def _read_pgbench_log_latencies_ms(log_prefix: Path) -> list[float]:
    """Parse microsecond latencies from `pgbench -l` log files and clean them up."""
    latencies_ms: list[float] = []
    for path_str in sorted(glob.glob(f"{log_prefix}*")):
        log_file = Path(path_str)
        try:
            with log_file.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    try:
                        # pgbench log format: client_id txn_no time_us ...
                        lat_us = int(parts[2])
                    except ValueError:
                        continue
                    if lat_us >= 0:
                        latencies_ms.append(float(lat_us) / 1000.0)
        finally:
            log_file.unlink(missing_ok=True)
    return latencies_ms


def parse_pgbench_output(
    stdout: str,
    stderr: str = "",
    *,
    bench_id: str,
    log_latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Normalize `pgbench` stdout/stderr and optional log latencies into Schema v1."""
    tps_match = _PGBENCH_TPS_RE.search(stdout) or _PGBENCH_TPS_FALLBACK_RE.search(
        stdout
    )
    if not tps_match:
        raise ValueError(
            f"Could not parse 'tps =' from pgbench output for {bench_id!r}:\n{stdout}"
        )
    overall_tps = float(tps_match.group(1))

    lat_avg_match = _PGBENCH_LAT_AVG_RE.search(stdout)
    lat_avg_ms = float(lat_avg_match.group(1)) if lat_avg_match else 0.0

    lat_std_match = _PGBENCH_LAT_STDDEV_RE.search(stdout)
    lat_stddev_ms = float(lat_std_match.group(1)) if lat_std_match else 0.0

    txns_match = _PGBENCH_TXNS_RE.search(stdout)
    txns_count = float(int(txns_match.group(1))) if txns_match else 0.0

    failed_match = _PGBENCH_FAILED_RE.search(stdout)
    failed_count = float(int(failed_match.group(1))) if failed_match else 0.0

    progress_tps: list[float] = []
    progress_lat_stddevs: list[float] = []
    for match in _PGBENCH_PROGRESS_RE.finditer(f"{stdout}\n{stderr}"):
        progress_tps.append(float(match.group(1)))
        progress_lat_stddevs.append(float(match.group(3)))

    if lat_stddev_ms == 0.0 and progress_lat_stddevs:
        lat_stddev_ms = sum(progress_lat_stddevs) / float(len(progress_lat_stddevs))

    samples = progress_tps if len(progress_tps) >= 2 else [overall_tps]
    stats = _compute_stats(samples)
    # Use the authoritative full-run TPS reported by pgbench as `mean`.
    stats["mean"] = overall_tps

    counters: dict[str, float] = {
        "latency_avg_ms": lat_avg_ms,
        "latency_stddev_ms": lat_stddev_ms,
        "transactions": txns_count,
        "error_count": failed_count,
    }
    if log_latencies_ms:
        counters.update(_compute_latency_counters(log_latencies_ms))
    else:
        counters.setdefault("p50_ms", lat_avg_ms)
        counters.setdefault("p95_ms", lat_avg_ms)
        counters.setdefault("p99_ms", lat_avg_ms)
        counters.setdefault("max_ms", lat_avg_ms)

    return {
        "id": bench_id,
        "layer": "wire",
        "suite": "wire",
        "unit": "tps",
        "primary_metric": "mean",
        "lower_is_better": False,
        "stats": stats,
        "counters": counters,
        "explain_top_ops": [],
    }


def _normalize_streaming_result(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize `streaming_bench.py` JSON payload into a Schema v1 entry."""
    rps_samples = [float(v) for v in payload.get("rows_per_sec_samples", [])]
    ms_samples = [float(v) for v in payload.get("elapsed_ms_samples", [])]
    stats = _compute_stats(rps_samples)
    ms_stats = _compute_stats(ms_samples)

    counters: dict[str, float] = {
        "median_ms": float(ms_stats["median"]),
        "mean_ms": float(ms_stats["mean"]),
        "p50_ms": float(ms_stats["p50"]),
        "p95_ms": float(ms_stats["p95"]),
        "p99_ms": float(ms_stats["p99"]),
        "max_ms": float(ms_stats["max"]),
        "rows_fetched": float(payload.get("rows_fetched", 0)),
        "error_count": float(payload.get("error_count", 0)),
    }

    return {
        "id": str(payload.get("id", "wire/streaming_fetch_100k")),
        "layer": "wire",
        "suite": "wire",
        "unit": "rows/s",
        "primary_metric": "median",
        "lower_is_better": False,
        "stats": stats,
        "counters": counters,
        "explain_top_ops": [],
    }


def _build_server_resource_flags(
    *,
    scale: str,
    resource_profile: str,
    max_cores: int,
    max_memory_mb: int,
) -> list[str]:
    """Build `rocksql-server` resource governance CLI flags matching Macro profiles."""
    flags: list[str] = [
        "--gc-interval-ms",
        "0",
        "--auto-analyze-interval-ms",
        "0",
        "--slow-query-ms",
        "0",
        # `server_started ... port=<N>` is emitted at info severity.
        "--log-level",
        "info",
        "--statement-timeout-ms",
        "180000" if scale == "large" else "60000",
    ]

    host_ram_bytes = detect_host_ram_bytes()
    host_ram_mb = host_ram_bytes // (1024 * 1024) if host_ram_bytes > 0 else 0

    def _clamp_mem_mb(mb: int) -> int:
        return max(32, min(147_456, mb))

    if resource_profile == "safe":
        hw_cores = os.cpu_count() or 2
        safe_cores = max_cores if max_cores > 0 else min(8, max(2, hw_cores // 2))
        olap_cores = max(1, safe_cores // 2)
        bg_jobs = min(4, safe_cores)
        if max_memory_mb > 0:
            mem_mb = _clamp_mem_mb(max_memory_mb)
        elif host_ram_mb > 0:
            mem_mb = _clamp_mem_mb(min(2048, host_ram_mb // 4))
        else:
            mem_mb = 512

        flags.extend(
            [
                "--worker-threads",
                str(safe_cores),
                "--olap-max-cores",
                str(olap_cores),
                "--max-parallel-workers-per-gather",
                str(olap_cores),
                "--rocksdb-background-jobs",
                str(bg_jobs),
                "--rocksdb-rate-limit-bytes-per-sec",
                "200mb",
                "--total-memory-budget",
                f"{mem_mb}mb",
                "--temp-file-limit",
                "2gb",
            ]
        )
    else:
        if max_cores > 0:
            flags.extend(["--worker-threads", str(max_cores)])
        if max_memory_mb > 0:
            flags.extend(["--total-memory-budget", f"{_clamp_mem_mb(max_memory_mb)}mb"])
        flags.extend(
            [
                "--rocksdb-rate-limit-bytes-per-sec",
                "0",
                "--temp-file-limit",
                "8gb",
            ]
        )
    return flags


class _ManagedWireServer:
    """Managed live `rocksql-server` subprocess using `--port 0` and stderr drain."""

    def __init__(
        self,
        *,
        server_bin: Path,
        data_dir: Path,
        sync_wal: bool,
        extra_args: Sequence[str],
        unix_socket_dir: str = "",
        nice_increment: int = 0,
        start_timeout: float = 15.0,
    ) -> None:
        self.server_bin = Path(server_bin)
        self.data_dir = Path(data_dir)
        self.sync_wal = sync_wal
        self.extra_args = list(extra_args)
        self.unix_socket_dir = unix_socket_dir
        self.nice_increment = nice_increment
        self.start_timeout = start_timeout

        self.port: int = 0
        self._proc: subprocess.Popen[str] | None = None
        self._pgid: int = 0
        self._reader_thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._stderr_lines: list[str] = []
        self._stderr_eof = False

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        """Drain stderr continuously so spdlog pipe writes never deadlock server."""
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                match = _SERVER_STARTED_RE.search(line)
                with self._cond:
                    self._stderr_lines.append(line)
                    if match and self.port == 0:
                        self.port = int(match.group(1))
                        self._cond.notify_all()
        finally:
            with self._cond:
                self._stderr_eof = True
                self._cond.notify_all()

    def start(self) -> None:
        """Launch `rocksql-server` in its own pgid and wait for bound port."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._cond:
            self.port = 0
            self._stderr_lines.clear()
            self._stderr_eof = False

        cmd = [
            str(self.server_bin),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--data-dir",
            str(self.data_dir),
            "--sync-wal",
            "true" if self.sync_wal else "false",
            # Always pass `--unix-socket-dir` explicitly so TCP-only runs
            # override the CLI default (`/tmp`) and never create socket files.
            "--unix-socket-dir",
            self.unix_socket_dir,
            *self.extra_args,
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        self._proc = proc
        self._pgid = proc.pid
        register_active_pgid(self._pgid)

        try:
            if self.nice_increment > 0:
                try:
                    cur_prio = os.getpriority(os.PRIO_PGRP, self._pgid)
                    os.setpriority(
                        os.PRIO_PGRP,
                        self._pgid,
                        min(19, cur_prio + self.nice_increment),
                    )
                except OSError:
                    pass

            reader = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                name=f"rocksql-wire-stderr-{proc.pid}",
                daemon=True,
            )
            self._reader_thread = reader
            reader.start()

            deadline = time.monotonic() + self.start_timeout
            with self._cond:
                while self.port == 0 and not self._stderr_eof:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._cond.wait(timeout=min(remaining, 0.1))

            if self.port == 0:
                logs = self.stderr_log()
                rc = proc.poll()
                self.stop()
                if rc is not None:
                    raise RuntimeError(
                        f"rocksql-server exited prematurely with code {rc} "
                        f"before reporting bound port.\n--- stderr ---\n{logs}"
                    )
                raise TimeoutError(
                    f"rocksql-server did not emit `server_started ... port=<N>` "
                    f"within {self.start_timeout:.1f}s.\n--- stderr ---\n{logs}"
                )
        except BaseException:
            self.stop()
            raise

    def stderr_log(self) -> str:
        """Return captured server stderr text safely."""
        with self._cond:
            return "".join(self._stderr_lines)

    def stop(self) -> None:
        """Cleanly terminate the server process group via SIGTERM -> SIGKILL."""
        proc = self._proc
        if proc is None:
            return
        try:
            terminate_process_group(
                proc.pid,
                grace_sec=8.0,
                pgid=self._pgid or proc.pid,
            )
            if self._reader_thread is not None:
                self._reader_thread.join(timeout=2.0)
        finally:
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            if self._pgid:
                unregister_active_pgid(self._pgid)
            self._proc = None
            self._reader_thread = None
            self._pgid = 0
            self.port = 0


def _build_init_statements(init_sql_path: Path, scale_rows: int) -> list[str]:
    """Expand `init_oltp.sql`, batching large `generate_series` inserts safely."""
    raw_sql = init_sql_path.read_text(encoding="utf-8")
    # Strip `--` line comments before splitting into SQL statements.
    clean_lines = [
        line for line in raw_sql.splitlines() if not line.lstrip().startswith("--")
    ]
    clean_sql = "\n".join(clean_lines)

    statements: list[str] = []
    batch_size = 50_000
    for chunk in clean_sql.split(";"):
        stmt = chunk.strip()
        if not stmt:
            continue
        if "generate_series(1, :scale_rows)" in stmt and scale_rows > batch_size:
            for start in range(1, scale_rows + 1, batch_size):
                end = min(scale_rows, start + batch_size - 1)
                statements.append(
                    stmt.replace(
                        "generate_series(1, :scale_rows)",
                        f"generate_series({start}, {end})",
                    )
                )
        else:
            statements.append(stmt.replace(":scale_rows", str(scale_rows)))
    return statements


def _initialize_wire_dataset(
    *,
    port: int,
    scale_rows: int,
    guardrails: GuardrailConfig,
    scratch_dir: Path,
) -> None:
    """Load `wire_accounts` over TCP via `.venv/bin/python` (or `psql` fallback)."""
    init_sql_path = _WIRE_DIR / "init_oltp.sql"
    statements = _build_init_statements(init_sql_path, scale_rows)

    venv_py = _find_venv_python()
    script_file = scratch_dir / "init_loader.py"
    stmts_json_file = scratch_dir / "init_stmts.json"
    stmts_json_file.write_text(json.dumps(statements), encoding="utf-8")

    # Pass statements via file read inside loader to keep argv small and clean.
    file_loader = (
        "import json, pathlib, sys, psycopg\n"
        "port = int(sys.argv[1])\n"
        "stmts = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
        "with psycopg.connect(\n"
        "    host='127.0.0.1', port=port, user='rocksql', dbname='rocksql',\n"
        "    autocommit=True, sslmode='disable'\n"
        ") as conn:\n"
        "    for sql in stmts:\n"
        "        conn.execute(sql)\n"
    )
    script_file.write_text(file_loader, encoding="utf-8")
    try:
        res = run_supervised(
            [str(venv_py), str(script_file), str(port), str(stmts_json_file)],
            guardrails=guardrails,
            scratch_dir=scratch_dir,
            capture_output=True,
            cleanup_scratch_on_abort=False,
        )
        if res.returncode == 0:
            return
        loader_err = f"{res.stdout}\n{res.stderr}".strip()
    finally:
        script_file.unlink(missing_ok=True)
        stmts_json_file.unlink(missing_ok=True)

    psql_bin = _find_psql_binary()
    if psql_bin is not None:
        sql_script = ";\n".join(statements) + ";\n"
        sql_file = scratch_dir / "init_expanded.sql"
        sql_file.write_text(sql_script, encoding="utf-8")
        try:
            res = run_supervised(
                [
                    str(psql_bin),
                    "-X",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-h",
                    "127.0.0.1",
                    "-p",
                    str(port),
                    "-U",
                    "rocksql",
                    "-d",
                    "rocksql",
                    "-f",
                    str(sql_file),
                ],
                guardrails=guardrails,
                scratch_dir=scratch_dir,
                env={"PGSSLMODE": "disable"},
                capture_output=True,
                cleanup_scratch_on_abort=False,
            )
            if res.returncode == 0:
                return
            loader_err = f"{res.stdout}\n{res.stderr}".strip()
        finally:
            sql_file.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to initialize wire_accounts dataset: {loader_err}")


def _check_or_prepare_data_dir(
    wire_dir: Path,
    *,
    fingerprint: str,
    reuse_data: bool,
) -> bool:
    """Validate `.wire_bench_fingerprint` or wipe `wire_dir` for clean reload."""
    fp_file = wire_dir / ".wire_bench_fingerprint"
    if reuse_data and fp_file.is_file():
        try:
            if fp_file.read_text(encoding="utf-8").strip() == fingerprint:
                return True
        except OSError:
            pass

    shutil.rmtree(wire_dir, ignore_errors=True)
    wire_dir.mkdir(parents=True, exist_ok=True)
    return False


def _run_pgbench_case(
    *,
    pgbench_bin: Path,
    host: str = "127.0.0.1",
    port: int,
    case: _WireCaseSpec,
    scale_rows: int,
    duration_sec: int,
    thread_cap: int,
    log_scratch: Path,
    guardrails: GuardrailConfig,
) -> dict[str, Any]:
    """Execute one `pgbench -n -f` benchmark case under safety guardrails."""
    script_path = _WIRE_DIR / case.script_name
    jobs = min(case.clients, max(1, min(8, thread_cap)))
    safe_slug = case.bench_id.replace("/", "_")
    log_prefix = log_scratch / f"pglog_{safe_slug}_{os.getpid()}"

    cmd = [
        str(pgbench_bin),
        "-n",
        "-h",
        host,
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
        str(duration_sec),
        "-P",
        "1",
        "-l",
        "--log-prefix",
        str(log_prefix),
        "--sampling-rate",
        str(case.sampling_rate),
        "-f",
        str(script_path),
    ]

    try:
        proc = run_supervised(
            cmd,
            guardrails=guardrails,
            scratch_dir=log_scratch,
            env={"PGSSLMODE": "disable"},
            capture_output=True,
            cleanup_scratch_on_abort=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"pgbench failed for {case.bench_id} (rc={proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        latencies_ms = _read_pgbench_log_latencies_ms(log_prefix)
        return parse_pgbench_output(
            proc.stdout,
            proc.stderr,
            bench_id=case.bench_id,
            log_latencies_ms=latencies_ms,
        )
    finally:
        for leftover in glob.glob(f"{log_prefix}*"):
            Path(leftover).unlink(missing_ok=True)


def _run_streaming_case(
    *,
    port: int,
    rows: int,
    warmup: int,
    runs: int,
    scratch_dir: Path,
    guardrails: GuardrailConfig,
) -> dict[str, Any]:
    """Execute `streaming_bench.py` via `.venv/bin/python` under guardrails."""
    venv_py = _find_venv_python()
    script_path = _WIRE_DIR / "streaming_bench.py"
    cmd = [
        str(venv_py),
        str(script_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--rows",
        str(rows),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
    ]
    proc = run_supervised(
        cmd,
        guardrails=guardrails,
        scratch_dir=scratch_dir,
        capture_output=True,
        cleanup_scratch_on_abort=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"streaming_bench.py failed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    payload = json.loads(proc.stdout.strip())
    return _normalize_streaming_result(payload)


def run_wire_suite(
    *,
    server_bin: Path,
    scale: str,
    resource_profile: str,
    guardrails: GuardrailConfig,
    data_dir: Path | None,
    reuse_data: bool,
    filter_regex: str | None = None,
    max_cores: int = 0,
    max_memory_mb: int = 0,
) -> list[dict[str, Any]]:
    """Run Layer 3 live TCP/UDS Wire suite against a managed `rocksql-server`."""
    if scale not in _SCALE_SETTINGS:
        raise ValueError(f"Unsupported wire scale {scale!r}")
    if resource_profile not in ("full", "safe"):
        raise ValueError(f"Unsupported resource_profile {resource_profile!r}")

    matched_cases = match_wire_cases(filter_regex)
    if not matched_cases:
        return []

    pgbench_bin = find_pgbench_binary()
    if pgbench_bin is None:
        if any(c.kind == "pgbench" for c in matched_cases):
            print(
                "WARNING: pgbench binary not found; skipping pgbench wire cases "
                "(install PostgreSQL client tools, e.g. `brew install postgresql@18`).",
                file=sys.stderr,
            )
        matched_cases = [c for c in matched_cases if c.kind != "pgbench"]

    if not matched_cases:
        return []

    server_path = Path(server_bin)
    if not server_path.is_file() or not os.access(server_path, os.X_OK):
        raise FileNotFoundError(
            f"rocksql-server binary not found or not executable at {server_path}"
        )

    scale_cfg = _SCALE_SETTINGS[scale]
    scale_rows = scale_cfg["scale_rows"]
    duration_sec = scale_cfg["pgbench_duration_sec"]
    fingerprint = f"wire_v1:scale={scale}:rows={scale_rows}"

    hw_cores = os.cpu_count() or 4
    if resource_profile == "safe":
        thread_cap = max_cores if max_cores > 0 else min(8, max(2, hw_cores // 2))
    else:
        thread_cap = max_cores if max_cores > 0 else hw_cores

    server_flags = _build_server_resource_flags(
        scale=scale,
        resource_profile=resource_profile,
        max_cores=max_cores,
        max_memory_mb=max_memory_mb,
    )

    phase_a_cases = [c for c in matched_cases if not c.sync_wal]
    phase_b_cases = [c for c in matched_cases if c.sync_wal]

    results: list[dict[str, Any]] = []
    with contextlib.ExitStack() as stack:
        log_scratch = stack.enter_context(ManagedScratchDir())
        if any(c.transport == "uds" for c in matched_cases):
            # Allocate a short `/tmp` directory so `<dir>/.s.PGSQL.<port>` stays
            # safely below macOS's 104-byte `sockaddr_un.sun_path` limit.
            uds_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="rsql_uds_", dir="/tmp")
            )
        else:
            uds_dir = ""

        if data_dir is None:
            db_scratch = stack.enter_context(ManagedScratchDir())
            wire_data_dir = db_scratch / "wire"
            ephemeral_data = True
        else:
            wire_data_dir = Path(data_dir) / "wire"
            ephemeral_data = False

        reused = _check_or_prepare_data_dir(
            wire_data_dir,
            fingerprint=fingerprint,
            reuse_data=(reuse_data and not ephemeral_data),
        )

        # Phase A (`--sync-wal false`): initialize table (unless reused) and
        # run point-select, async-WAL RW, UDS, and psycopg3 streaming benchmarks.
        if not reused or phase_a_cases:
            phase_a_uds = (
                uds_dir if any(c.transport == "uds" for c in phase_a_cases) else ""
            )
            with _ManagedWireServer(
                server_bin=server_path,
                data_dir=wire_data_dir,
                sync_wal=False,
                extra_args=server_flags,
                unix_socket_dir=phase_a_uds,
                nice_increment=guardrails.nice_increment,
            ) as srv:
                if not reused:
                    _initialize_wire_dataset(
                        port=srv.port,
                        scale_rows=scale_rows,
                        guardrails=guardrails,
                        scratch_dir=log_scratch,
                    )
                    (wire_data_dir / ".wire_bench_fingerprint").write_text(
                        f"{fingerprint}\n",
                        encoding="utf-8",
                    )

                for case in phase_a_cases:
                    if case.kind == "pgbench":
                        assert pgbench_bin is not None
                        results.append(
                            _run_pgbench_case(
                                pgbench_bin=pgbench_bin,
                                host=uds_dir
                                if case.transport == "uds"
                                else "127.0.0.1",
                                port=srv.port,
                                case=case,
                                scale_rows=scale_rows,
                                duration_sec=duration_sec,
                                thread_cap=thread_cap,
                                log_scratch=log_scratch,
                                guardrails=guardrails,
                            )
                        )
                    else:
                        results.append(
                            _run_streaming_case(
                                port=srv.port,
                                rows=scale_cfg["stream_rows"],
                                warmup=scale_cfg["stream_warmup"],
                                runs=scale_cfg["stream_runs"],
                                scratch_dir=log_scratch,
                                guardrails=guardrails,
                            )
                        )

        # Phase B (`--sync-wal true`): cleanly restart server once on the same
        # preloaded data directory to measure durable TCP group-commit TPS.
        if phase_b_cases:
            phase_b_uds = (
                uds_dir if any(c.transport == "uds" for c in phase_b_cases) else ""
            )
            with _ManagedWireServer(
                server_bin=server_path,
                data_dir=wire_data_dir,
                sync_wal=True,
                extra_args=server_flags,
                unix_socket_dir=phase_b_uds,
                nice_increment=guardrails.nice_increment,
            ) as srv_sync:
                for case in phase_b_cases:
                    assert pgbench_bin is not None
                    results.append(
                        _run_pgbench_case(
                            pgbench_bin=pgbench_bin,
                            host=uds_dir if case.transport == "uds" else "127.0.0.1",
                            port=srv_sync.port,
                            case=case,
                            scale_rows=scale_rows,
                            duration_sec=duration_sec,
                            thread_cap=thread_cap,
                            log_scratch=log_scratch,
                            guardrails=guardrails,
                        )
                    )

    return results
