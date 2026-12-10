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

    stdout = """pgbench (18.7 (Homebrew), server 16.0 (RockSQL))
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
