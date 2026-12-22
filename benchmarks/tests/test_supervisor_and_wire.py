# =============================================================================
# benchmarks/tests/test_supervisor_and_wire.py — Supervisor, Wire & Profiler Tests
# =============================================================================
#
# Unit tests pinning:
#   - Tier-1 zero-overhead safety guardrails (`benchmarks/lib/supervisor.py`):
#     pre-flight disk checks, process-group timeout termination, two-stage
#     SIGINT kill + scratch cleanup, and 1 Hz RSS / scratch disk watchdogs.
#   - Layer 3 live wire runner (`benchmarks/lib/wire_runner.py`): graceful
#     skip when `pgbench` is missing and `pgbench` output parsing.
#   - Hotspot profiler (`benchmarks/lib/profiler.py`): macOS `sample` call-tree
#     frame extraction and graceful fallback when OS profiler tools are missing.
# =============================================================================

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Self

import pytest

from benchmarks.lib.supervisor import (
    GuardrailAbort,
    GuardrailConfig,
    ManagedScratchDir,
    check_free_disk_space,
    run_supervised,
)


def _assert_pid_dead(pid: int, timeout: float = 2.0) -> None:
    """Assert that `pid` has exited and is no longer signaled by `os.kill(pid, 0)`."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"Process {pid} is still alive after {timeout:.1f}s")


def test_preflight_low_disk_aborts_cleanly(tmp_path: Path) -> None:
    """Pre-flight disk check passes for realistic threshold and aborts if too high."""
    nested_missing = tmp_path / "does" / "not" / "exist"
    check_free_disk_space(nested_missing, min_free_gb=0.001)

    with pytest.raises(GuardrailAbort) as exc_info:
        check_free_disk_space(nested_missing, min_free_gb=1e9)
    assert exc_info.value.reason == "ABORTED_LOW_DISK"


def test_timeout_kills_process_group(tmp_path: Path) -> None:
    """Timeout must terminate both the direct child and any spawned grandchild."""
    pid_file = tmp_path / "pids.txt"
    child_script = (
        "import os, pathlib, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(f'{{os.getpid()}}\\n{{gc.pid}}\\n')\n"
        "time.sleep(30)\n"
    )

    with pytest.raises(GuardrailAbort) as exc_info:
        run_supervised(
            [sys.executable, "-c", child_script],
            guardrails=GuardrailConfig(timeout_sec=0.5),
            capture_output=True,
        )

    assert exc_info.value.reason == "ABORTED_TIMEOUT"
    pids = [int(line) for line in pid_file.read_text(encoding="utf-8").splitlines()]
    assert len(pids) == 2
    for pid in pids:
        _assert_pid_dead(pid)


def test_sigint_kills_process_group_and_cleans_scratch(tmp_path: Path) -> None:
    """SIGINT terminates the child process group and removes ManagedScratchDir."""
    pid_file = tmp_path / "sigint_pids.txt"
    child_script = (
        "import os, pathlib, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(f'{{os.getpid()}}\\n{{gc.pid}}\\n')\n"
        "time.sleep(30)\n"
    )

    def _deliver_sigint() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (
                pid_file.is_file()
                and len(pid_file.read_text(encoding="utf-8").splitlines()) >= 2
            ):
                break
            time.sleep(0.02)
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=_deliver_sigint, daemon=True)
    sender.start()

    created_scratch: Path | None = None
    with (
        pytest.raises(GuardrailAbort) as exc_info,
        ManagedScratchDir(tmp_path) as scratch_dir,
    ):
        created_scratch = scratch_dir
        assert scratch_dir.is_dir()
        assert scratch_dir.name.startswith(".tmp_run_")
        run_supervised(
            [sys.executable, "-c", child_script],
            guardrails=GuardrailConfig(timeout_sec=10.0),
            scratch_dir=scratch_dir,
        )

    sender.join(timeout=2.0)
    assert exc_info.value.reason == "ABORTED_SIGINT"
    assert created_scratch is not None and not created_scratch.exists()

    pids = [int(line) for line in pid_file.read_text(encoding="utf-8").splitlines()]
    assert len(pids) == 2
    for pid in pids:
        _assert_pid_dead(pid)


def test_watchdog_scratch_limit_aborts_and_cleans(tmp_path: Path) -> None:
    """Exceeding scratch_limit_gb triggers ABORTED_DISK_LIMIT and deletes scratch dir."""
    scratch_dir = tmp_path / "scratch_overflow"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    pid_file = tmp_path / "disk_limit_pid.txt"

    child_script = (
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        f"target = pathlib.Path({str(scratch_dir / 'big.bin')!r})\n"
        "target.write_bytes(b'x' * (2 * 1024 * 1024))\n"
        "time.sleep(30)\n"
    )

    with pytest.raises(GuardrailAbort) as exc_info:
        run_supervised(
            [sys.executable, "-c", child_script],
            guardrails=GuardrailConfig(timeout_sec=10.0, scratch_limit_gb=0.001),
            scratch_dir=scratch_dir,
        )

    assert exc_info.value.reason == "ABORTED_DISK_LIMIT"
    assert not scratch_dir.exists()
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    _assert_pid_dead(pid)


def test_watchdog_rss_limit_aborts_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sustained pgid RSS over rss_hard_limit_mb aborts with ABORTED_RSS_LIMIT."""
    import benchmarks.lib.supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod, "_measure_pgid_rss_mb", lambda _pgid: 4096.0)

    with pytest.raises(GuardrailAbort) as exc_info:
        run_supervised(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            guardrails=GuardrailConfig(timeout_sec=10.0, rss_hard_limit_mb=512.0),
        )

    assert exc_info.value.reason == "ABORTED_RSS_LIMIT"


def test_run_supervised_success_captures_output(tmp_path: Path) -> None:
    """Verify normal completion captures stdout/stderr and preserves scratch_dir."""
    with ManagedScratchDir(tmp_path) as scratch_dir:
        res = run_supervised(
            [sys.executable, "-c", "print('hello_supervised')"],
            guardrails=GuardrailConfig(timeout_sec=5.0),
            scratch_dir=scratch_dir,
            capture_output=True,
        )
        assert res.returncode == 0
        assert "hello_supervised" in res.stdout
    assert not scratch_dir.exists()


def test_second_sigint_escalates_to_sigkill_without_grace_wait(
    tmp_path: Path,
) -> None:
    """A second SIGINT bypasses the 3s SIGTERM grace period via immediate SIGKILL."""
    pid_file = tmp_path / "stubborn_pid.txt"
    # Child deliberately ignores SIGTERM so only SIGKILL can stop it quickly.
    child_script = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )

    def _send_two_sigints() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pid_file.is_file():
            time.sleep(0.02)
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=_send_two_sigints, daemon=True)
    sender.start()

    t0 = time.monotonic()
    with pytest.raises(GuardrailAbort) as exc_info:
        run_supervised(
            [sys.executable, "-c", child_script],
            guardrails=GuardrailConfig(timeout_sec=10.0),
        )
    elapsed = time.monotonic() - t0
    sender.join(timeout=2.0)

    assert exc_info.value.reason == "ABORTED_SIGINT"
    assert elapsed < 1.8, f"Expected immediate SIGKILL escalation, took {elapsed:.2f}s"
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    _assert_pid_dead(pid)


def test_wire_skips_pgbench_gracefully_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing pgbench emits an actionable warning and skips pgbench cases cleanly."""
    import benchmarks.lib.wire_runner as wire_runner_mod

    monkeypatch.setattr(wire_runner_mod, "find_pgbench_binary", lambda: None)

    dummy_server = tmp_path / "rocksql-server"
    dummy_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    dummy_server.chmod(0o755)

    results = wire_runner_mod.run_wire_suite(
        server_bin=dummy_server,
        scale="quick",
        resource_profile="full",
        guardrails=GuardrailConfig(timeout_sec=10.0),
        data_dir=None,
        reuse_data=False,
        filter_regex=r"^wire/pgbench_",
    )

    assert results == []
    captured = capsys.readouterr()
    combined = f"{captured.out}\n{captured.err}".lower()
    assert "pgbench" in combined
    assert "skip" in combined


def test_parse_pgbench_output_extracts_schema_v1_metrics() -> None:
    """Verify pgbench stdout, -P 1 progress samples, and log latencies normalize cleanly."""
    from benchmarks.lib.wire_runner import parse_pgbench_output

    stdout = """pgbench (18.7 (Homebrew), server 16.0 (RockSQL 0.2.0))
transaction type: pgbench_pk_select.sql
scaling factor: 1
query mode: prepared
number of clients: 4
number of threads: 2
maximum number of tries: 1
duration: 3 s
number of transactions actually processed: 171054
number of failed transactions: 0 (0.000%)
latency average = 0.069 ms
latency stddev = 0.018 ms
initial connection time = 1.826 ms
tps = 56884.227259 (without initial connection time)
"""
    stderr = """progress: 1.0 s, 56000.0 tps, lat 0.071 ms stddev 0.019, 0 failed
progress: 2.0 s, 57000.0 tps, lat 0.069 ms stddev 0.017, 0 failed
progress: 3.0 s, 58000.0 tps, lat 0.068 ms stddev 0.018, 0 failed
"""

    entry = parse_pgbench_output(
        stdout,
        stderr,
        bench_id="wire/pgbench_pk_select_prepared_c4",
        log_latencies_ms=[0.05, 0.06, 0.07, 0.09, 0.12],
    )
    assert entry["id"] == "wire/pgbench_pk_select_prepared_c4"
    assert entry["layer"] == "wire"
    assert entry["suite"] == "wire"
    assert entry["unit"] == "tps"
    assert entry["primary_metric"] == "mean"
    assert entry["lower_is_better"] is False
    assert entry["stats"]["mean"] == pytest.approx(56884.227259)
    assert entry["stats"]["median"] == pytest.approx(57000.0)
    assert entry["stats"]["iterations"] == 3
    assert entry["stats"]["cv_pct"] > 0.0
    assert entry["counters"]["latency_avg_ms"] == pytest.approx(0.069)
    assert entry["counters"]["latency_stddev_ms"] == pytest.approx(0.018)
    assert entry["counters"]["p50_ms"] == pytest.approx(0.07)
    assert entry["counters"]["p99_ms"] == pytest.approx(0.12)
    assert entry["counters"]["transactions"] == pytest.approx(171054.0)
    assert entry["counters"]["error_count"] == pytest.approx(0.0)
    assert entry["explain_top_ops"] == []


def test_parse_macos_sample_hot_frames() -> None:
    """Extract sorted top self-sampled C++ and `rocksql::` frames from sample text."""
    from benchmarks.lib.profiler import parse_macos_sample_hot_frames

    sample_fixture = """Analysis of sampling rocksql_bench_macro (pid 12345) every 1 millisecond
Call graph:
    200 Thread_9001   DispatchQueue_1: com.apple.main-thread  (serial)
    + 200 start  (in dyld) + 6652  [0x183b30d7c]
    +   200 rocksql::Pipeline::Execute()  (in rocksql_bench_macro) + 120  [0x1001000]  pipeline.cpp:100
    +     140 rocksql::ColumnarScanSession::NextChunk(unsigned long, rocksql::DataChunk*)  (in rocksql_bench_macro) + 412  [0x1002000]  columnar_scan_session.cpp:368
    +     ! 95 rocksql::DecodePaxMiniBlockToVector(rocksql::MiniBlockMeta const&, rocksql::Vector*)  (in rocksql_bench_macro) + 200  [0x1003000]  pax_codec.cpp:420
    +     ! 45 rocksql::EvalPushedPredicateOnVector(rocksql::Vector const&)  (in rocksql_bench_macro) + 88  [0x1004000]  table_scan_session.cpp:346
    +     60 rocksql::HashAggregateSink::Sink(rocksql::DataChunk const&)  (in rocksql_bench_macro) + 50  [0x1005000]  hash_agg.cpp:210
    +       25 rocksql::SwissHashTable::FindOrInsert(unsigned long long)  (in rocksql_bench_macro) + 64  [0x1006000]  hash_table.hpp:180
    +       10 std::__1::vector<int>::push_back(int const&)  (in rocksql_bench_macro) + 16  [0x1007000]
    50 Thread_9002
    + 50 _pthread_start  (in libsystem_pthread.dylib) + 136
    +   50 __psynch_cvwait  (in libsystem_kernel.dylib) + 0

Sort by top of stack, same collapsed (when >= 5):
        rocksql::DecodePaxMiniBlockToVector(rocksql::MiniBlockMeta const&, rocksql::Vector*)  (in rocksql_bench_macro)        95
        __psynch_cvwait  (in libsystem_kernel.dylib)        50
        rocksql::EvalPushedPredicateOnVector(rocksql::Vector const&)  (in rocksql_bench_macro)        45
        rocksql::HashAggregateSink::Sink(rocksql::DataChunk const&)  (in rocksql_bench_macro)        25
        rocksql::SwissHashTable::FindOrInsert(unsigned long long)  (in rocksql_bench_macro)        25
        std::__1::vector<int>::push_back(int const&)  (in rocksql_bench_macro)        10

Binary Images:
"""
    frames = parse_macos_sample_hot_frames(sample_fixture, top_n=15)
    assert frames
    # Idle `__psynch_cvwait` must be filtered out when CPU frames are present.
    assert all("__psynch_cvwait" not in sym for _, sym in frames)
    # Counts must be sorted descending and exact self-samples match call tree.
    counts = [cnt for cnt, _ in frames]
    assert counts == sorted(counts, reverse=True)
    assert frames[0][0] == 95
    assert "rocksql::DecodePaxMiniBlockToVector" in frames[0][1]
    assert frames[1][0] == 45
    assert "rocksql::EvalPushedPredicateOnVector" in frames[1][1]
    rocksql_frames = [(cnt, sym) for cnt, sym in frames if "rocksql::" in sym]
    assert len(rocksql_frames) == 4
    # Verify internal frame self-time (`HashAggregateSink`: 60 - (25 + 10) = 25).
    sink_matches = [cnt for cnt, sym in rocksql_frames if "HashAggregateSink" in sym]
    assert sink_matches == [25]

    # Fallback when only `Sort by top of stack` is provided.
    top_only = """Sort by top of stack, same collapsed (when >= 5):
        rocksql::Alpha()  (in rocksql_bench_macro)        30
        rocksql::Beta()  (in rocksql_bench_macro)        12
"""
    assert parse_macos_sample_hot_frames(top_only, top_n=5) == [
        (30, "rocksql::Alpha()"),
        (12, "rocksql::Beta()"),
    ]

    # Verify Linux `perf report --stdio -n` parser too.
    from benchmarks.lib.profiler import parse_linux_perf_hot_frames

    perf_sample = """# Overhead  Samples  Command  Shared Object  Symbol
    42.10%      421  macro    macro          [.] rocksql::PaxScan()
    18.50%      185  macro    macro          [.] rocksql::FilterVec()
"""
    assert parse_linux_perf_hot_frames(perf_sample, top_n=5) == [
        (421, "rocksql::PaxScan()"),
        (185, "rocksql::FilterVec()"),
    ]


def test_profiler_handles_missing_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing `sample`/`perf` returns degraded report while preserving EXPLAIN output."""
    import json

    import benchmarks.lib.profiler as profiler_mod

    monkeypatch.setattr(profiler_mod, "find_profiler_tool", lambda: None)

    build_dir = tmp_path / "build-bench"
    build_dir.mkdir()
    results_dir = tmp_path / "results"

    fake_macro = build_dir / "rocksql_bench_macro"
    fake_macro.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out_idx = args.index('--json-out') + 1\n"
        "payload = {\n"
        "    'suite_layer': 'macro',\n"
        "    'results': [{\n"
        "        'id': 'olap/tpch_q06/columnar',\n"
        "        'suite': 'olap',\n"
        "        'unit': 'ms',\n"
        "        'primary_metric': 'median',\n"
        "        'lower_is_better': True,\n"
        "        'stats': {'median': 1.4, 'mean': 1.4, 'p50': 1.4, 'p95': 1.4, 'p99': 1.4, 'min': 1.4, 'max': 1.4, 'stddev': 0.0, 'cv_pct': 0.0, 'iterations': 1},\n"
        "        'counters': {'pax_bytes': 113226.0},\n"
        "        'explain_top_ops': [\n"
        "            {'op': 'ColumnarScan on lineitem', 'time_ms': 1.12, 'rows': 33192},\n"
        "            {'op': 'Filter', 'time_ms': 0.25, 'rows': 2283},\n"
        "        ],\n"
        "    }],\n"
        "}\n"
        "pathlib.Path(args[out_idx]).write_text(json.dumps(payload), encoding='utf-8')\n"
        "print('olap/tpch_q06/columnar 1.40 ms')\n",
        encoding="utf-8",
    )
    fake_macro.chmod(0o755)

    report = profiler_mod.profile_benchmark(
        layer="macro",
        filter_regex=r"olap/tpch_q06/columnar",
        build_dir=build_dir,
        results_dir=results_dir,
        duration_sec=2,
        scale="quick",
        guardrails=GuardrailConfig(timeout_sec=10.0),
    )

    assert report["status"] == "degraded_no_profiler"
    assert report["trace_path"] is None
    assert report["hot_frames"] == []
    assert len(report["explain_top_ops"]) == 2
    assert report["explain_top_ops"][0]["op"] == "ColumnarScan on lineitem"
    assert report["explain_top_ops"][0]["time_ms"] == pytest.approx(1.12)
    assert json.loads(json.dumps(report))["status"] == "degraded_no_profiler"

    captured = capsys.readouterr()
    assert "ColumnarScan on lineitem" in captured.out
    assert "sample" in captured.err.lower() or "perf" in captured.err.lower()


def test_sigterm_kills_process_group_and_cleans_scratch(tmp_path: Path) -> None:
    """SIGTERM unwinds cleanly, kills child/grandchild pgid, and deletes scratch."""
    pid_file = tmp_path / "sigterm_pids.txt"
    child_script = (
        "import os, pathlib, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(f'{{os.getpid()}}\\n{{gc.pid}}\\n')\n"
        "time.sleep(30)\n"
    )

    def _deliver_sigterm() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (
                pid_file.is_file()
                and len(pid_file.read_text(encoding="utf-8").splitlines()) >= 2
            ):
                break
            time.sleep(0.02)
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGTERM)

    sender = threading.Thread(target=_deliver_sigterm, daemon=True)
    sender.start()

    created_scratch: Path | None = None
    with (
        pytest.raises(GuardrailAbort) as exc_info,
        ManagedScratchDir(tmp_path) as scratch_dir,
    ):
        created_scratch = scratch_dir
        run_supervised(
            [sys.executable, "-c", child_script],
            guardrails=GuardrailConfig(timeout_sec=10.0),
            scratch_dir=scratch_dir,
        )

    sender.join(timeout=2.0)
    assert exc_info.value.reason == "ABORTED_SIGTERM"
    assert created_scratch is not None and not created_scratch.exists()

    pids = [int(line) for line in pid_file.read_text(encoding="utf-8").splitlines()]
    assert len(pids) == 2
    for pid in pids:
        _assert_pid_dead(pid)


def test_managed_wire_server_cleans_up_on_startup_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interruption during `_ManagedWireServer.start()` terminates the child."""
    from benchmarks.lib.wire_runner import _ManagedWireServer

    pid_file = tmp_path / "server_pid.txt"
    fake_server = tmp_path / "rocksql-server"
    fake_server.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake_server.chmod(0o755)

    srv = _ManagedWireServer(
        server_bin=fake_server,
        data_dir=tmp_path / "wire_data",
        sync_wal=False,
        extra_args=(),
        start_timeout=5.0,
    )

    def _interrupt_wait(*_args: object, **_kwargs: object) -> bool:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not pid_file.is_file():
            time.sleep(0.02)
        raise KeyboardInterrupt("simulated startup interrupt")

    monkeypatch.setattr(srv._cond, "wait", _interrupt_wait)

    with pytest.raises(KeyboardInterrupt, match="simulated startup interrupt"), srv:
        pass

    assert srv._proc is None
    assert srv.port == 0
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    _assert_pid_dead(pid)


def test_profiler_handles_perf_report_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-zero `perf report` surfaces stderr and returns degraded status."""
    import benchmarks.lib.profiler as profiler_mod

    build_dir = tmp_path / "build-bench"
    build_dir.mkdir()
    results_dir = tmp_path / "results"

    fake_macro = build_dir / "rocksql_bench_macro"
    fake_macro.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys, time\n"
        "args = sys.argv[1:]\n"
        "if '--json-out' in args:\n"
        "    out_idx = args.index('--json-out') + 1\n"
        "    payload = {\n"
        "        'suite_layer': 'macro',\n"
        "        'results': [{\n"
        "            'id': 'olap/tpch_q06/columnar',\n"
        "            'suite': 'olap',\n"
        "            'unit': 'ms',\n"
        "            'primary_metric': 'median',\n"
        "            'lower_is_better': True,\n"
        "            'stats': {'median': 1.4, 'mean': 1.4, 'p50': 1.4, 'p95': 1.4, 'p99': 1.4, 'min': 1.4, 'max': 1.4, 'stddev': 0.0, 'cv_pct': 0.0, 'iterations': 1},\n"
        "            'counters': {'pax_bytes': 113226.0},\n"
        "            'explain_top_ops': [{'op': 'ColumnarScan on lineitem', 'time_ms': 1.12, 'rows': 33192}],\n"
        "        }],\n"
        "    }\n"
        "    pathlib.Path(args[out_idx]).write_text(json.dumps(payload), encoding='utf-8')\n"
        "else:\n"
        "    time.sleep(10)\n",
        encoding="utf-8",
    )
    fake_macro.chmod(0o755)

    fake_perf = tmp_path / "perf"
    fake_perf.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "sub = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "if sub == 'record':\n"
        "    out_idx = sys.argv.index('-o') + 1\n"
        "    pathlib.Path(sys.argv[out_idx]).write_bytes(b'fakeperf')\n"
        "    sys.exit(0)\n"
        "sys.stderr.write('perf.data corrupted or unsupported\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_perf.chmod(0o755)

    monkeypatch.setattr(profiler_mod, "find_profiler_tool", lambda: ("perf", fake_perf))

    report = profiler_mod.profile_benchmark(
        layer="macro",
        filter_regex=r"olap/tpch_q06/columnar",
        build_dir=build_dir,
        results_dir=results_dir,
        duration_sec=1,
        scale="quick",
        guardrails=GuardrailConfig(timeout_sec=10.0),
    )

    assert report["status"] == "degraded_profiler_error"
    assert report["trace_path"] is None
    assert report["hot_frames"] == []
    assert report["profiler_tool"] == "perf"
    assert "perf.data corrupted or unsupported" in report["warning"]
    assert "perf.data corrupted or unsupported" in report["error"]
    assert len(report["explain_top_ops"]) == 1
    assert report["explain_top_ops"][0]["op"] == "ColumnarScan on lineitem"

    captured = capsys.readouterr()
    assert "perf.data corrupted or unsupported" in captured.err


def test_measure_pgid_rss_uses_posix_ps_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_measure_pgid_rss_mb` uses POSIX `ps -A -o pid=,pgid=,rss=` flags."""
    import subprocess

    import benchmarks.lib.supervisor as supervisor_mod

    seen_cmds: list[list[str]] = []

    def _fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="  101   101  2048\n  102   101  4096\n  200   200  9999\n",
            stderr="",
        )

    monkeypatch.setattr(supervisor_mod.subprocess, "run", _fake_run)
    rss_mb = supervisor_mod._measure_pgid_rss_mb(101)
    assert seen_cmds == [["ps", "-A", "-o", "pid=,pgid=,rss="]]
    assert rss_mb == pytest.approx(6.0)


def test_profile_micro_allows_partial_bench_build_without_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Partial single-target `build-bench/` micro build must not fall back to `build/`."""
    import benchmarks.bench as bench_mod
    import benchmarks.lib.profiler as profiler_mod

    bench_dir = tmp_path / "build-bench"
    default_dir = tmp_path / "build"
    results_dir = tmp_path / "results"
    bench_dir.mkdir()
    default_dir.mkdir()
    results_dir.mkdir()

    # Create all 3 micro binaries in `build/` (default -O2), but only 1 in `build-bench/`.
    for name in (
        "rocksql_bench_storage_runtime",
        "rocksql_bench_columnar_exec",
        "rocksql_bench_txn_engine",
    ):
        script = default_dir / name
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if '--benchmark_list_tests=true' in sys.argv:\n"
            "    print('FallbackDefault/ShouldNotBeUsed')\n",
            encoding="utf-8",
        )
        script.chmod(0o755)

    partial_bin = bench_dir / "rocksql_bench_columnar_exec"
    partial_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--benchmark_list_tests=true' in sys.argv:\n"
        "    filt = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--benchmark_filter=')][0]\n"
        "    if 'ColumnarFilter' in filt:\n"
        "        print('ColumnarExec/ColumnarFilter')\n",
        encoding="utf-8",
    )
    partial_bin.chmod(0o755)

    monkeypatch.setattr(
        bench_mod,
        "_PRESET_BUILD_DIRS",
        {"bench": bench_dir, "default": default_dir},
    )
    monkeypatch.setattr(bench_mod, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(profiler_mod, "find_profiler_tool", lambda: None)

    recorded_build_dirs: list[Path] = []
    real_profile = profiler_mod.profile_benchmark

    def _spy_profile(**kwargs: object) -> dict[str, object]:
        build_arg = kwargs["build_dir"]
        assert isinstance(build_arg, Path)
        recorded_build_dirs.append(build_arg)
        return real_profile(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(bench_mod, "profile_benchmark", _spy_profile)

    rc = bench_mod.main(["profile", "micro", "ColumnarFilter", "--duration", "1"])
    assert rc == 0
    assert recorded_build_dirs == [bench_dir]
    captured = capsys.readouterr()
    assert "falling back" not in captured.err.lower()

    # Unmatched filter still fails clearly against `build-bench/` instead of falling back.
    rc_miss = bench_mod.main(["profile", "micro", "MissingTxnBench", "--duration", "1"])
    assert rc_miss == 1
    assert recorded_build_dirs == [bench_dir, bench_dir]
    captured_miss = capsys.readouterr()
    assert "No micro benchmark matched filter" in captured_miss.err
    assert "falling back" not in captured_miss.err.lower()


def test_wire_cases_include_c32_and_uds() -> None:
    """Verify `_WIRE_CASES` includes all 7 legacy + 5 new c32/UDS cases and transports."""
    from benchmarks.lib.wire_runner import _WIRE_CASES, match_wire_cases

    expected_tcp_ids = {
        "wire/pgbench_pk_select_simple_c4",
        "wire/pgbench_pk_select_prepared_c4",
        "wire/pgbench_pk_select_prepared_c16",
        "wire/pgbench_pk_select_prepared_c32",
        "wire/pgbench_oltp_rw_async_c4",
        "wire/pgbench_oltp_rw_async_c16",
        "wire/pgbench_oltp_rw_async_c32",
        "wire/streaming_fetch_100k",
        "wire/pgbench_oltp_rw_sync_c16",
    }
    expected_uds_ids = {
        "wire/pgbench_pk_select_uds_c4",
        "wire/pgbench_pk_select_uds_c16",
        "wire/pgbench_oltp_rw_uds_c16",
    }

    by_id = {case.bench_id: case for case in _WIRE_CASES}
    assert set(by_id.keys()) == expected_tcp_ids | expected_uds_ids
    for bench_id in expected_tcp_ids:
        assert by_id[bench_id].transport == "tcp"
    for bench_id in expected_uds_ids:
        assert by_id[bench_id].transport == "uds"

    assert len(match_wire_cases(None)) == 12
    uds_matched = match_wire_cases(r"_uds_")
    assert {case.bench_id for case in uds_matched} == expected_uds_ids

    ordered_ids = [case.bench_id for case in _WIRE_CASES]
    assert ordered_ids == [
        "wire/pgbench_pk_select_simple_c4",
        "wire/pgbench_pk_select_prepared_c4",
        "wire/pgbench_pk_select_prepared_c16",
        "wire/pgbench_pk_select_prepared_c32",
        "wire/pgbench_pk_select_uds_c4",
        "wire/pgbench_pk_select_uds_c16",
        "wire/streaming_fetch_100k",
        "wire/pgbench_oltp_rw_async_c4",
        "wire/pgbench_oltp_rw_async_c16",
        "wire/pgbench_oltp_rw_async_c32",
        "wire/pgbench_oltp_rw_uds_c16",
        "wire/pgbench_oltp_rw_sync_c16",
    ]


def test_pgbench_cmd_uses_uds_host_and_scales_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_run_pgbench_case` passes `-h <uds_dir>` for UDS and scales `-j` for c32."""
    import subprocess

    import benchmarks.lib.wire_runner as wire_runner_mod

    seen_cmds: list[list[str]] = []

    def _fake_run_supervised(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=(
                "latency average = 0.100 ms\n"
                "latency stddev = 0.010 ms\n"
                "number of transactions actually processed: 1000\n"
                "number of failed transactions: 0 (0.000%)\n"
                "tps = 50000.0 (without initial connection time)\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(wire_runner_mod, "run_supervised", _fake_run_supervised)

    by_id = {case.bench_id: case for case in wire_runner_mod._WIRE_CASES}
    fake_pgbench = tmp_path / "pgbench"
    log_scratch = tmp_path / "logs"
    log_scratch.mkdir()
    guardrails = GuardrailConfig(timeout_sec=10.0)

    # 1. TCP c32 case with thread_cap=16 -> -h 127.0.0.1 and -j 8 (capped at 8, >= 4)
    wire_runner_mod._run_pgbench_case(
        pgbench_bin=fake_pgbench,
        port=54321,
        case=by_id["wire/pgbench_pk_select_prepared_c32"],
        scale_rows=50_000,
        duration_sec=2,
        thread_cap=16,
        log_scratch=log_scratch,
        guardrails=guardrails,
    )
    tcp_cmd = seen_cmds[-1]
    assert tcp_cmd[tcp_cmd.index("-h") + 1] == "127.0.0.1"
    assert tcp_cmd[tcp_cmd.index("-c") + 1] == "32"
    assert int(tcp_cmd[tcp_cmd.index("-j") + 1]) == 8

    # 2. TCP c32 case with thread_cap=4 -> -j 4
    wire_runner_mod._run_pgbench_case(
        pgbench_bin=fake_pgbench,
        port=54321,
        case=by_id["wire/pgbench_oltp_rw_async_c32"],
        scale_rows=50_000,
        duration_sec=2,
        thread_cap=4,
        log_scratch=log_scratch,
        guardrails=guardrails,
    )
    c32_cap4_cmd = seen_cmds[-1]
    assert c32_cap4_cmd[c32_cap4_cmd.index("-h") + 1] == "127.0.0.1"
    assert int(c32_cap4_cmd[c32_cap4_cmd.index("-j") + 1]) == 4

    # 3. UDS c16 case -> -h <uds_dir>
    uds_dir = "/tmp/rsql_uds_test"
    wire_runner_mod._run_pgbench_case(
        pgbench_bin=fake_pgbench,
        host=uds_dir,
        port=54321,
        case=by_id["wire/pgbench_pk_select_uds_c16"],
        scale_rows=50_000,
        duration_sec=2,
        thread_cap=16,
        log_scratch=log_scratch,
        guardrails=guardrails,
    )
    uds_cmd = seen_cmds[-1]
    assert uds_cmd[uds_cmd.index("-h") + 1] == uds_dir
    assert uds_cmd[uds_cmd.index("-c") + 1] == "16"
    assert int(uds_cmd[uds_cmd.index("-j") + 1]) == 8


def test_managed_wire_server_passes_explicit_unix_socket_dir(tmp_path: Path) -> None:
    """Verify `_ManagedWireServer` passes `--unix-socket-dir` explicitly."""
    import json

    from benchmarks.lib.wire_runner import _ManagedWireServer

    argv_file = tmp_path / "server_argv.json"
    fake_server = tmp_path / "rocksql-server"
    fake_server.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys, time\n"
        f"pathlib.Path({str(argv_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "sys.stderr.write('server_started host=127.0.0.1 port=54321\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake_server.chmod(0o755)

    # Default omits UDS via explicit `--unix-socket-dir ""`.
    with _ManagedWireServer(
        server_bin=fake_server,
        data_dir=tmp_path / "data_default",
        sync_wal=False,
        extra_args=(),
        start_timeout=5.0,
    ):
        pass
    default_argv = json.loads(argv_file.read_text(encoding="utf-8"))
    idx_default = default_argv.index("--unix-socket-dir")
    assert default_argv[idx_default + 1] == ""

    # Explicit `unix_socket_dir` passes that directory.
    uds_dir = str(tmp_path / "uds_sock")
    with _ManagedWireServer(
        server_bin=fake_server,
        data_dir=tmp_path / "data_uds",
        sync_wal=False,
        extra_args=(),
        unix_socket_dir=uds_dir,
        start_timeout=5.0,
    ):
        pass
    uds_argv = json.loads(argv_file.read_text(encoding="utf-8"))
    idx_uds = uds_argv.index("--unix-socket-dir")
    assert uds_argv[idx_uds + 1] == uds_dir


def test_run_wire_suite_allocates_uds_dir_only_when_needed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `run_wire_suite` allocates `/tmp/rsql_uds_*` only when UDS cases match."""
    import benchmarks.lib.wire_runner as wire_runner_mod

    dummy_server = tmp_path / "rocksql-server"
    dummy_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    dummy_server.chmod(0o755)
    dummy_pgbench = tmp_path / "pgbench"
    dummy_pgbench.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    dummy_pgbench.chmod(0o755)

    recorded_server_uds: list[str] = []
    recorded_pgbench_hosts: list[tuple[str, str]] = []

    class _FakeServer:
        def __init__(self, **kwargs: object) -> None:
            uds = kwargs.get("unix_socket_dir")
            assert isinstance(uds, str)
            recorded_server_uds.append(uds)
            self.port = 54321

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def _fake_init_dataset(**_kwargs: object) -> None:
        return None

    def _fake_run_pgbench(**kwargs: object) -> dict[str, object]:
        case = kwargs["case"]
        host = kwargs["host"]
        assert isinstance(host, str)
        recorded_pgbench_hosts.append((case.bench_id, host))  # type: ignore[attr-defined]
        return {"id": case.bench_id}  # type: ignore[attr-defined]

    monkeypatch.setattr(wire_runner_mod, "find_pgbench_binary", lambda: dummy_pgbench)
    monkeypatch.setattr(wire_runner_mod, "_ManagedWireServer", _FakeServer)
    monkeypatch.setattr(wire_runner_mod, "_initialize_wire_dataset", _fake_init_dataset)
    monkeypatch.setattr(wire_runner_mod, "_run_pgbench_case", _fake_run_pgbench)

    # 1. TCP-only filter: unix_socket_dir is "", host is 127.0.0.1.
    wire_runner_mod.run_wire_suite(
        server_bin=dummy_server,
        scale="quick",
        resource_profile="full",
        guardrails=GuardrailConfig(timeout_sec=10.0),
        data_dir=None,
        reuse_data=False,
        filter_regex=r"^wire/pgbench_pk_select_prepared_c32$",
    )
    assert recorded_server_uds == [""]
    assert recorded_pgbench_hosts == [
        ("wire/pgbench_pk_select_prepared_c32", "127.0.0.1")
    ]

    # 2. UDS filter: allocates short /tmp/rsql_uds_* dir, passes it, and cleans up.
    recorded_server_uds.clear()
    recorded_pgbench_hosts.clear()
    wire_runner_mod.run_wire_suite(
        server_bin=dummy_server,
        scale="quick",
        resource_profile="full",
        guardrails=GuardrailConfig(timeout_sec=10.0),
        data_dir=None,
        reuse_data=False,
        filter_regex=r"^wire/pgbench_pk_select_uds_c4$",
    )
    assert len(recorded_server_uds) == 1
    uds_path = recorded_server_uds[0]
    assert uds_path.startswith(("/tmp/rsql_uds_", "/private/tmp/rsql_uds_"))
    assert recorded_pgbench_hosts == [("wire/pgbench_pk_select_uds_c4", uds_path)]
    assert not Path(uds_path).exists()


def test_parse_macos_sample_thread_roles_distinguishes_reactor_and_worker() -> None:
    """Classify threads by top entry frames so workers using asio::post stay workers."""
    from benchmarks.lib.profiler import parse_macos_sample_thread_roles

    sample_fixture = """Analysis of sampling rocksql-server (pid 4242) every 1 millisecond
Call graph:
    200 Thread_1001   DispatchQueue_1: com.apple.main-thread  (serial)
    + 200 start  (in dyld) + 2840
    +   200 main  (in rocksql-server) + 412
    +     200 __psynch_cvwait  (in libsystem_kernel.dylib) + 0
    200 Thread_2001
    + 200 thread_start  (in libsystem_pthread.dylib) + 8
    +   200 _pthread_start  (in libsystem_pthread.dylib) + 136
    +     200 void* std::__1::__thread_proxy<void>(void*)  (in rocksql-server) + 64
    +       200 rocksql::PgServer::Impl::Start()::$_0::operator()() const  (in rocksql-server) + 48
    +         200 asio::io_context::run()  (in rocksql-server) + 32
    +           200 asio::detail::scheduler::run(std::error_code&)  (in rocksql-server) + 216
    +             130 asio::detail::kqueue_reactor::run(long, asio::detail::op_queue<asio::detail::scheduler_operation>&)  (in rocksql-server) + 280
    +             ! 130 kevent  (in libsystem_kernel.dylib) + 8
    +             45 asio::detail::reactive_socket_recv_op_base::do_perform()  (in rocksql-server) + 44
    +             ! 45 __recvfrom  (in libsystem_kernel.dylib) + 8
    +             25 asio::detail::reactive_socket_send_op_base::do_perform()  (in rocksql-server) + 44
    +               25 __sendto  (in libsystem_kernel.dylib) + 8
    200 Thread_29727124: rsql-io-0
    + 200 thread_start  (in libsystem_pthread.dylib) + 8
    +   200 _pthread_start  (in libsystem_pthread.dylib) + 136
    +     200 void* std::__1::__thread_proxy<void>(void*)  (in rocksql-server) + 64
    +       200 kevent  (in libsystem_kernel.dylib) + 8
    200 Thread_3001
    + 200 thread_start  (in libsystem_pthread.dylib) + 8
    +   200 _pthread_start  (in libsystem_pthread.dylib) + 136
    +     200 void* std::__1::__thread_proxy<void>(void*)  (in rocksql-server) + 64
    +       200 rocksql::CooperativeScheduler::WorkerLoop(unsigned long long)  (in rocksql-server) + 120
    +         160 rocksql::CooperativeScheduler::RunNextTask()  (in rocksql-server) + 88
    +         ! 160 rocksql::RunOnScheduler::Execute()  (in rocksql-server) + 64
    +         !   160 rocksql::PgConnection::ExecuteStatement()  (in rocksql-server) + 96
    +         !     160 rocksql::Session::Execute()  (in rocksql-server) + 112
    +         !       160 rocksql::PointExecutor::Lookup()  (in rocksql-server) + 80
    +         !         160 rocksql::StorageEngine::Get()  (in rocksql-server) + 44
    +         !           100 rocksdb::DBImpl::Get()  (in rocksql-server) + 180
    +         !           60 rocksql::PgConnection::FlushOutbound()  (in rocksql-server) + 52
    +         !             60 asio::post(asio::io_context&, rocksql::SendBatch)  (in rocksql-server) + 24
    +         40 __psynch_cvwait  (in libsystem_kernel.dylib) + 0
    200 Thread_3002
    + 200 thread_start  (in libsystem_pthread.dylib) + 8
    +   200 _pthread_start  (in libsystem_pthread.dylib) + 136
    +     200 void* std::__1::__thread_proxy<void>(void*)  (in rocksql-server) + 64
    +       200 rocksql::CooperativeScheduler::GeneralWorkerLoop(unsigned long)  (in rocksql-server) + 120
    +         200 rocksql::CooperativeScheduler::RunNextTask()  (in rocksql-server) + 88
    +           200 rocksql::PgConnection::ResumeReactorWrite()  (in rocksql-server) + 64
    +             200 rocksql::wire_async::BufferedAsyncStream::WakeWrite()  (in rocksql-server) + 48
    +               200 asio::detail::scheduler::post_immediate_completion()  (in rocksql-server) + 40
    +                 200 asio::detail::kqueue_reactor::interrupt()  (in rocksql-server) + 16
    200 Thread_4001
    + 200 thread_start  (in libsystem_pthread.dylib) + 8
    +   200 _pthread_start  (in libsystem_pthread.dylib) + 136
    +     200 void* std::__1::__thread_proxy<void>(void*)  (in rocksql-server) + 64
    +       200 rocksdb::ThreadPoolImpl::Impl::BGThreadWrapper(void*)  (in rocksql-server) + 92
    +         180 __psynch_cvwait  (in libsystem_kernel.dylib) + 0
    +         20 rocksdb::CompactionJob::Run()  (in rocksql-server) + 210

Binary Images:
"""
    roles = parse_macos_sample_thread_roles(sample_fixture)
    by_id = {entry["thread_id"]: entry for entry in roles}
    assert set(by_id.keys()) == {
        "Thread_1001",
        "Thread_2001",
        "Thread_29727124",
        "Thread_3001",
        "Thread_3002",
        "Thread_4001",
    }

    assert by_id["Thread_1001"]["role"] == "main"
    assert by_id["Thread_1001"]["total_samples"] == 200
    assert by_id["Thread_1001"]["active_samples"] == 0
    assert by_id["Thread_1001"]["idle_samples"] == 200

    assert by_id["Thread_2001"]["role"] == "reactor"
    assert by_id["Thread_2001"]["total_samples"] == 200
    assert by_id["Thread_2001"]["active_samples"] == 70
    assert by_id["Thread_2001"]["idle_samples"] == 130

    assert by_id["Thread_29727124"]["role"] == "reactor"
    assert by_id["Thread_29727124"]["total_samples"] == 200
    assert by_id["Thread_29727124"]["active_samples"] == 0
    assert by_id["Thread_29727124"]["idle_samples"] == 200

    assert by_id["Thread_3001"]["role"] == "worker"
    assert by_id["Thread_3001"]["total_samples"] == 200
    assert by_id["Thread_3001"]["active_samples"] == 160
    assert by_id["Thread_3001"]["idle_samples"] == 40

    assert by_id["Thread_3002"]["role"] == "worker"
    assert by_id["Thread_3002"]["total_samples"] == 200
    assert by_id["Thread_3002"]["active_samples"] == 200
    assert by_id["Thread_3002"]["idle_samples"] == 0

    assert by_id["Thread_4001"]["role"] == "rocksdb_bg"
    assert by_id["Thread_4001"]["total_samples"] == 200
    assert by_id["Thread_4001"]["active_samples"] == 20
    assert by_id["Thread_4001"]["idle_samples"] == 180


def test_bench_profile_accepts_wire_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `bench.py profile wire <filter>` parses cleanly and requires rocksql-server."""
    import benchmarks.bench as bench_mod

    args = bench_mod.build_parser().parse_args(
        ["profile", "wire", "pgbench_oltp_rw_async_c16"]
    )
    assert args.subcommand == "profile"
    assert args.layer == "wire"
    assert args.filter == "pgbench_oltp_rw_async_c16"
    assert bench_mod._required_binaries_for_suite("wire") == ["rocksql-server"]

    bench_dir = tmp_path / "build-bench"
    default_dir = tmp_path / "build"
    results_dir = tmp_path / "results"
    bench_dir.mkdir()
    default_dir.mkdir()
    results_dir.mkdir()

    monkeypatch.setattr(
        bench_mod,
        "_PRESET_BUILD_DIRS",
        {"bench": bench_dir, "default": default_dir},
    )
    monkeypatch.setattr(bench_mod, "_RESULTS_DIR", results_dir)

    # Missing rocksql-server in both presets fails clearly.
    rc_missing = bench_mod.main(["profile", "wire", "pgbench_oltp_rw_async_c16"])
    assert rc_missing == 1
    assert "rocksql-server" in capsys.readouterr().err

    # Present rocksql-server invokes profile_benchmark with layer='wire'.
    fake_server = bench_dir / "rocksql-server"
    fake_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_server.chmod(0o755)

    captured_calls: list[dict[str, object]] = []

    def _fake_profile_benchmark(**kwargs: object) -> dict[str, object]:
        captured_calls.append(dict(kwargs))
        return {
            "status": "ok",
            "profiler_tool": "sample",
            "trace_path": str(results_dir / "profiles" / "trace.txt"),
            "rocksql_hot_frames": [(10, "rocksql::PgServer::Impl")],
        }

    monkeypatch.setattr(bench_mod, "profile_benchmark", _fake_profile_benchmark)
    rc_ok = bench_mod.main(
        ["profile", "wire", "pgbench_oltp_rw_async_c16", "--duration", "3"]
    )
    assert rc_ok == 0
    assert len(captured_calls) == 1
    assert captured_calls[0]["layer"] == "wire"
    assert captured_calls[0]["filter_regex"] == "pgbench_oltp_rw_async_c16"
    assert captured_calls[0]["build_dir"] == bench_dir
    assert captured_calls[0]["duration_sec"] == 3


def test_profile_wire_end_to_end_tcp_cache_and_uds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise `profile_benchmark(..., layer='wire')` for TCP cache reuse and UDS."""
    import benchmarks.lib.profiler as profiler_mod

    build_dir = tmp_path / "build-bench"
    build_dir.mkdir()
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    fake_server_bin = build_dir / "rocksql-server"
    fake_server_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_server_bin.chmod(0o755)

    # Fake pgbench emits valid TPS/latency lines after sleeping briefly so sample attaches.
    fake_pgbench = tmp_path / "pgbench"
    fake_pgbench.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys, time\n"
        "args = sys.argv[1:]\n"
        "host = args[args.index('-h') + 1]\n"
        "port = args[args.index('-p') + 1]\n"
        "sys.stderr.write(f'host={host} port={port}\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(1.3)\n"
        "sys.stdout.write(\n"
        "    'latency average = 0.250 ms\\n'\n"
        "    'latency stddev = 0.050 ms\\n'\n"
        "    'number of transactions actually processed: 40000\\n'\n"
        "    'number of failed transactions: 0 (0.000%)\\n'\n"
        "    'tps = 40000.0 (without initial connection time)\\n'\n"
        ")\n",
        encoding="utf-8",
    )
    fake_pgbench.chmod(0o755)

    sample_fixture = """Analysis of sampling rocksql-server (pid 9999) every 1 millisecond
Call graph:
    100 Thread_5001
    + 100 thread_start
    +   100 _pthread_start
    +     100 rocksql::PgServer::Impl::Start()
    +       100 asio::detail::scheduler::run()
    +         60 kevent
    +         40 __recvfrom
    100 Thread_5002
    + 100 thread_start
    +   100 _pthread_start
    +     100 rocksql::CooperativeScheduler::WorkerLoop()
    +       80 rocksql::PointExecutor::Lookup()
    +       ! 50 asio::post(asio::io_context&)
    +       20 __psynch_cvwait

Binary Images:
"""
    fake_sample = tmp_path / "sample"
    fake_sample.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "out_path = pathlib.Path(sys.argv[sys.argv.index('-file') + 1])\n"
        f"out_path.write_text({sample_fixture!r}, encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_sample.chmod(0o755)

    seen_servers: list[dict[str, object]] = []
    init_calls: list[int] = []

    class _FakeManagedServer:
        def __init__(self, **kwargs: object) -> None:
            seen_servers.append(dict(kwargs))
            self.port = 54321
            self.pid = 9999

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(profiler_mod, "find_pgbench_binary", lambda: fake_pgbench)
    monkeypatch.setattr(
        profiler_mod, "find_profiler_tool", lambda: ("sample", fake_sample)
    )
    monkeypatch.setattr(profiler_mod, "_ManagedWireServer", _FakeManagedServer)
    monkeypatch.setattr(
        profiler_mod,
        "_initialize_wire_dataset",
        lambda **kwargs: init_calls.append(int(kwargs["port"])),
    )

    # 1. TCP with matching `.data_cache/wire` fingerprint reuses cache (skips init).
    cached_wire = results_dir / ".data_cache" / "wire"
    cached_wire.mkdir(parents=True)
    (cached_wire / ".wire_bench_fingerprint").write_text(
        "wire_v1:scale=quick:rows=50000\n",
        encoding="utf-8",
    )

    tcp_report = profiler_mod.profile_benchmark(
        layer="wire",
        filter_regex=r"^wire/pgbench_oltp_rw_async_c16$",
        build_dir=build_dir,
        results_dir=results_dir,
        duration_sec=1,
        scale="quick",
        guardrails=GuardrailConfig(timeout_sec=15.0),
    )
    assert tcp_report["status"] == "ok"
    assert tcp_report["pgbench_summary"]["stats"]["mean"] == pytest.approx(40000.0)
    assert len(tcp_report["thread_roles"]) == 2
    assert tcp_report["thread_roles"][0]["role"] == "reactor"
    assert tcp_report["thread_roles"][1]["role"] == "worker"
    assert tcp_report["hot_frames"]
    assert any("rocksql::" in sym for _, sym in tcp_report["rocksql_hot_frames"])
    assert Path(tcp_report["trace_path"]).is_file()
    assert init_calls == []
    assert seen_servers[-1]["data_dir"] == cached_wire
    assert seen_servers[-1]["unix_socket_dir"] == ""

    tcp_out = capsys.readouterr().out
    assert "Wire Workload Summary" in tcp_out
    assert "Thread Role Breakdown" in tcp_out
    assert "Reactor Per-Thread Busy %" in tcp_out

    # 2. UDS without matching cache initializes into scratch & cleans `/tmp/rsql_uds_*`.
    (cached_wire / ".wire_bench_fingerprint").unlink()
    uds_report = profiler_mod.profile_benchmark(
        layer="wire",
        filter_regex=r"^wire/pgbench_pk_select_uds_c4$",
        build_dir=build_dir,
        results_dir=results_dir,
        duration_sec=1,
        scale="quick",
        guardrails=GuardrailConfig(timeout_sec=15.0),
    )
    assert uds_report["status"] == "ok"
    assert init_calls == [54321]
    uds_arg = str(seen_servers[-1]["unix_socket_dir"])
    assert uds_arg.startswith(("/tmp/rsql_uds_", "/private/tmp/rsql_uds_"))
    assert not Path(uds_arg).exists()
    assert seen_servers[-1]["data_dir"] != cached_wire

    # 3. Unmatched filter raises ValueError cleanly.
    with pytest.raises(ValueError, match="No wire pgbench case matched"):
        profiler_mod.profile_benchmark(
            layer="wire",
            filter_regex=r"^wire/does_not_exist$",
            build_dir=build_dir,
            results_dir=results_dir,
            duration_sec=1,
            scale="quick",
            guardrails=GuardrailConfig(timeout_sec=15.0),
        )


def test_bench_suite_choices_cover_all_benchmark_binaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 13 CMake benchmark targets are wired into `bench.py` suites."""
    import re

    import benchmarks.bench as bench_mod

    expected_suite_bins: dict[str, list[str]] = {
        "micro": [
            "rocksql_bench_storage_runtime",
            "rocksql_bench_columnar_exec",
            "rocksql_bench_txn_engine",
        ],
        "vector": ["rocksql_bench_vector_hnsw"],
        "text": ["rocksql_bench_bm25_search"],
        "graph": ["rocksql_bench_graph_csr"],
        "document": ["rocksql_bench_document_db"],
        "spatial": ["rocksql_bench_spatial_htap"],
        "columnar": ["rocksql_bench_partition_columnar"],
        "timeseries": [
            "rocksql_bench_pax_ts_codecs",
            "rocksql_bench_timeseries",
        ],
        "kv": ["rocksql_bench_kv"],
        "macro": ["rocksql_bench_macro"],
        "wire": ["rocksql-server"],
        "all": [
            "rocksql_bench_storage_runtime",
            "rocksql_bench_columnar_exec",
            "rocksql_bench_txn_engine",
            "rocksql_bench_macro",
            "rocksql-server",
        ],
    }

    parser = bench_mod.build_parser()
    for suite, expected_bins in expected_suite_bins.items():
        args = parser.parse_args(["run", "--suite", suite, "--scale", "quick"])
        assert args.suite == suite
        assert bench_mod._required_binaries_for_suite(suite) == expected_bins

    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--suite", "nonexistent"])

    # Cross-check against CMake `add_executable(rocksql_bench_...)` and
    # `rocksql_add_micro_benchmark(rocksql_bench_...)` so newly added benchmark
    # binaries cannot silently go unwired in `bench.py` or `profiler.py`.
    cmake_text = (Path(__file__).resolve().parents[2] / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )
    cmake_bench_targets = set(
        re.findall(
            r"(?:add_executable|rocksql_add_micro_benchmark)\(\s*(rocksql_bench_[A-Za-z0-9_]+)\b",
            cmake_text,
        )
    )
    wired_bench_targets = {
        binary
        for suite in expected_suite_bins
        for binary in bench_mod._required_binaries_for_suite(suite)
        if binary.startswith("rocksql_bench_")
    }
    assert len(cmake_bench_targets) == 13
    assert wired_bench_targets == cmake_bench_targets

    # Verify `profiler._MICRO_BINARIES` covers every micro target in CMake
    # (all `rocksql_bench_*` targets except `rocksql_bench_macro`).
    import benchmarks.lib.profiler as profiler_mod

    expected_micro_targets = cmake_bench_targets - {"rocksql_bench_macro"}
    assert len(expected_micro_targets) == 12
    assert set(profiler_mod._MICRO_BINARIES) == expected_micro_targets
    assert len(profiler_mod._MICRO_BINARIES) == len(expected_micro_targets)

    # Verify `_cmd_run` dispatches every specialized micro suite through
    # `_run_micro_suite` with its exact suite tuple.
    bench_dir = tmp_path / "build-bench"
    results_dir = tmp_path / "results"
    baselines_dir = tmp_path / "baselines"
    bench_dir.mkdir()
    results_dir.mkdir()
    baselines_dir.mkdir()

    for binary in wired_bench_targets:
        fake_bin = bench_dir / binary
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)

    monkeypatch.setattr(
        bench_mod,
        "_PRESET_BUILD_DIRS",
        {"bench": bench_dir, "default": tmp_path / "build"},
    )
    monkeypatch.setattr(bench_mod, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(bench_mod, "_BASELINES_DIR", baselines_dir)

    dispatched: list[tuple[tuple[str, str], ...]] = []

    def _fake_run_micro_suite(**kwargs: object) -> list[dict[str, object]]:
        suites_arg = kwargs["suites"]
        assert isinstance(suites_arg, tuple)
        dispatched.append(suites_arg)
        return [
            {
                "id": f"{suites_arg[0][0]}/smoke",
                "layer": "micro",
                "suite": suites_arg[0][0],
                "unit": "us",
                "primary_metric": "median",
                "lower_is_better": True,
                "stats": {
                    "median": 1.0,
                    "mean": 1.0,
                    "p50": 1.0,
                    "p95": 1.0,
                    "p99": 1.0,
                    "min": 1.0,
                    "max": 1.0,
                    "stddev": 0.0,
                    "cv_pct": 0.0,
                    "iterations": 1,
                },
                "counters": {},
                "explain_top_ops": [],
            }
        ]

    monkeypatch.setattr(bench_mod, "_run_micro_suite", _fake_run_micro_suite)

    for suite_name, expected_tuple in bench_mod._SPECIALIZED_MICRO_SUITES.items():
        dispatched.clear()
        rc = bench_mod.main(
            [
                "run",
                "--suite",
                suite_name,
                "--scale",
                "quick",
                "--min-free-disk-gb",
                "0",
            ]
        )
        assert rc == 0, f"--suite {suite_name} exited with {rc}"
        assert dispatched == [expected_tuple]
