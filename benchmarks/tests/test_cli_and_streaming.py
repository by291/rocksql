# =============================================================================
# benchmarks/tests/test_cli_and_streaming.py — CLI & Streaming Bench Unit Tests
# =============================================================================
#
# Unit tests covering:
#   - `benchmarks/wire/streaming_bench.py`: CLI argument parsing, validation,
#     and `run_streaming_benchmark()` payload generation with mocked `psycopg`.
#   - `benchmarks/bench.py`: `list`, `save-baseline`, `compare` (including
#     `--markdown` and `--fail-on-regression`), and `clean` (`--all` vs default)
#     against isolated tmp directories and synthetic Schema v1 JSON documents.
# =============================================================================

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Self

import pytest

import benchmarks.bench as bench_mod
import benchmarks.wire.streaming_bench as streaming_mod


def _make_run_doc(
    *,
    timestamp_utc: str,
    git_sha: str,
    median_ms: float,
    cv_pct: float = 1.0,
    resource_profile: str = "full",
) -> dict[str, object]:
    """Construct a minimal valid Schema v1 run document for CLI unit tests."""
    return {
        "schema_version": 1,
        "metadata": {
            "timestamp_utc": timestamp_utc,
            "git_sha": git_sha,
            "git_dirty": False,
            "build_preset": "bench",
            "build_type": "Release",
            "scale": "quick",
            "resource_profile": resource_profile,
            "command": "bench.py run --suite micro --scale quick",
        },
        "benchmarks": [
            {
                "id": "olap/tpch_q06/columnar",
                "layer": "macro",
                "suite": "olap",
                "unit": "ms",
                "primary_metric": "median",
                "lower_is_better": True,
                "stats": {
                    "median": median_ms,
                    "mean": median_ms,
                    "p50": median_ms,
                    "p95": median_ms,
                    "p99": median_ms,
                    "min": median_ms,
                    "max": median_ms,
                    "stddev": median_ms * (cv_pct / 100.0),
                    "cv_pct": cv_pct,
                    "iterations": 5,
                },
                "counters": {},
                "explain_top_ops": [],
            }
        ],
    }


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _patch_bench_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, Path]:
    results_dir = tmp_path / "results"
    baselines_dir = tmp_path / "baselines"
    results_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bench_mod, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(bench_mod, "_BASELINES_DIR", baselines_dir)
    return results_dir, baselines_dir


# -----------------------------------------------------------------------------
# `benchmarks/wire/streaming_bench.py`
# -----------------------------------------------------------------------------


def test_streaming_bench_parse_args_defaults_and_overrides() -> None:
    """Verify defaults, explicit overrides, and required `--port` validation."""
    args = streaming_mod._parse_args(["--port", "5432"])
    assert args.host == "127.0.0.1"
    assert args.port == 5432
    assert args.user == "rocksql"
    assert args.dbname == "rocksql"
    assert args.rows == 100_000
    assert args.warmup == 1
    assert args.runs == 3
    assert args.fetch_size == 2048

    custom = streaming_mod._parse_args(
        [
            "--host",
            "127.0.0.2",
            "--port",
            "6543",
            "--user",
            "tester",
            "--dbname",
            "benchdb",
            "--rows",
            "500",
            "--warmup",
            "2",
            "--runs",
            "4",
            "--fetch-size",
            "128",
        ]
    )
    assert custom.host == "127.0.0.2"
    assert custom.port == 6543
    assert custom.user == "tester"
    assert custom.dbname == "benchdb"
    assert custom.rows == 500
    assert custom.warmup == 2
    assert custom.runs == 4
    assert custom.fetch_size == 128

    with pytest.raises(SystemExit):
        streaming_mod._parse_args([])


def test_streaming_bench_main_emits_json_and_rejects_empty_table(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise `streaming_bench.main()` with mocked `psycopg.connect`."""
    stream_calls: list[tuple[str, tuple[int, ...], int]] = []
    connect_kwargs: list[dict[str, object]] = []
    row_batches = [10, 10, 10]

    class _FakeCursor:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def stream(
            self, sql: str, params: tuple[int, ...], *, size: int
        ) -> Iterator[tuple[int, int, str]]:
            stream_calls.append((sql, params, size))
            count = row_batches.pop(0)
            for idx in range(count):
                yield (idx, 100, "x")

    class _FakeConn:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    def _fake_connect(**kwargs: object) -> _FakeConn:
        connect_kwargs.append(dict(kwargs))
        return _FakeConn()

    monkeypatch.setattr(streaming_mod.psycopg, "connect", _fake_connect)

    rc = streaming_mod.main(
        [
            "--port",
            "7777",
            "--rows",
            "10",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--fetch-size",
            "4",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "wire/streaming_fetch_100k"
    assert payload["rows_requested"] == 10
    assert payload["rows_fetched"] == 10
    assert payload["fetch_size"] == 4
    assert len(payload["elapsed_ms_samples"]) == 2
    assert len(payload["rows_per_sec_samples"]) == 2
    assert payload["error_count"] == 0
    assert len(stream_calls) == 3
    assert all(params == (10,) and size == 4 for _, params, size in stream_calls)
    assert connect_kwargs[0]["port"] == 7777
    assert connect_kwargs[0]["sslmode"] == "disable"

    # Empty result during warmup must fail loudly.
    row_batches.extend([0])
    with pytest.raises(RuntimeError, match="0 rows during streaming warmup"):
        streaming_mod.run_streaming_benchmark(
            host="127.0.0.1",
            port=7777,
            user="rocksql",
            dbname="rocksql",
            rows=10,
            warmup=1,
            runs=1,
            fetch_size=4,
        )


# -----------------------------------------------------------------------------
# `benchmarks/bench.py` subcommands: `list`, `save-baseline`, `compare`, `clean`
# -----------------------------------------------------------------------------


def test_bench_list_displays_baselines_pointers_and_invalid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `bench.py list` prints baselines, latest/prev tags, and bad JSON safely."""
    results_dir, baselines_dir = _patch_bench_dirs(monkeypatch, tmp_path)

    _write_json(
        baselines_dir / "main.json",
        _make_run_doc(
            timestamp_utc="2026-12-20T00:00:00Z",
            git_sha="aaaaaaa1111111",
            median_ms=10.0,
        ),
    )
    run_old = _write_json(
        results_dir / "20261221_000000.json",
        _make_run_doc(
            timestamp_utc="2026-12-21T00:00:00Z",
            git_sha="bbbbbbb2222222",
            median_ms=10.0,
        ),
    )
    run_new = _write_json(
        results_dir / "20261222_000000.json",
        _make_run_doc(
            timestamp_utc="2026-12-22T00:00:00Z",
            git_sha="ccccccc3333333",
            median_ms=9.0,
        ),
    )
    (results_dir / "20261222_010000_bad.json").write_text("{broken", encoding="utf-8")
    os.symlink(run_new.name, results_dir / "latest.json")
    os.symlink(run_old.name, results_dir / "prev.json")

    rc = bench_mod.main(["list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "main" in out
    assert "aaaaaaa" in out
    assert "20261222_000000.json" in out
    assert "latest" in out
    assert "20261221_000000.json" in out
    assert "prev" in out
    assert "<invalid>" in out


def test_bench_save_baseline_and_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `save-baseline` copies atomically and rejects invalid names/refs."""
    results_dir, baselines_dir = _patch_bench_dirs(monkeypatch, tmp_path)
    run_file = _write_json(
        results_dir / "20261222_000000.json",
        _make_run_doc(
            timestamp_utc="2026-12-22T00:00:00Z",
            git_sha="1234567890abcd",
            median_ms=8.5,
        ),
    )
    os.symlink(run_file.name, results_dir / "latest.json")

    assert bench_mod.main(["save-baseline", "v020_base", "latest"]) == 0
    saved = baselines_dir / "v020_base.json"
    assert saved.is_file()
    assert json.loads(saved.read_text(encoding="utf-8"))["metadata"]["git_sha"] == (
        "1234567890abcd"
    )
    assert "Saved baseline 'v020_base'" in capsys.readouterr().out

    # Reserved or unsafe names fail cleanly.
    assert bench_mod.main(["save-baseline", "latest", "latest"]) == 1
    assert "Invalid baseline name" in capsys.readouterr().err

    # Missing ref fails cleanly.
    assert bench_mod.main(["save-baseline", "good_name", "nonexistent_ref"]) == 1
    assert capsys.readouterr().err.strip() != ""


def test_bench_compare_markdown_and_fail_on_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `compare` writes Markdown and honors `--fail-on-regression`."""
    results_dir, baselines_dir = _patch_bench_dirs(monkeypatch, tmp_path)
    _write_json(
        baselines_dir / "base.json",
        _make_run_doc(
            timestamp_utc="2026-12-21T00:00:00Z",
            git_sha="1111111aaaaaaa",
            median_ms=10.0,
        ),
    )
    _write_json(
        results_dir / "fast.json",
        _make_run_doc(
            timestamp_utc="2026-12-22T00:00:00Z",
            git_sha="2222222bbbbbbb",
            median_ms=8.0,
        ),
    )
    _write_json(
        results_dir / "slow.json",
        _make_run_doc(
            timestamp_utc="2026-12-22T01:00:00Z",
            git_sha="3333333ccccccc",
            median_ms=15.0,
        ),
    )

    md_path = tmp_path / "reports" / "diff.md"
    rc_ok = bench_mod.main(
        [
            "compare",
            "base",
            str(results_dir / "fast.json"),
            "--threshold",
            "5.0",
            "--markdown",
            str(md_path),
            "--fail-on-regression",
        ]
    )
    assert rc_ok == 0
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "olap/tpch_q06/columnar" in md_text
    assert "IMPROVEMENT" in md_text
    capsys.readouterr()

    rc_reg = bench_mod.main(
        [
            "compare",
            "base",
            str(results_dir / "slow.json"),
            "--threshold",
            "5.0",
            "--fail-on-regression",
        ]
    )
    assert rc_reg == 1
    assert "REGRESSION" in capsys.readouterr().out


def test_bench_clean_default_vs_all_preserves_baselines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `clean` preserves run JSONs/baselines while `--all` clears runs/profiles."""
    results_dir, baselines_dir = _patch_bench_dirs(monkeypatch, tmp_path)
    baseline_file = _write_json(
        baselines_dir / "keep.json",
        _make_run_doc(
            timestamp_utc="2026-12-20T00:00:00Z",
            git_sha="abcdef01234567",
            median_ms=5.0,
        ),
    )
    tmp_run = results_dir / ".tmp_run_999"
    tmp_run.mkdir()
    (tmp_run / "scratch.bin").write_bytes(b"abc")
    cache_dir = results_dir / ".data_cache"
    cache_dir.mkdir()
    run_json = _write_json(
        results_dir / "20261222_000000.json",
        _make_run_doc(
            timestamp_utc="2026-12-22T00:00:00Z",
            git_sha="abcdef01234567",
            median_ms=5.0,
        ),
    )
    profiles_dir = results_dir / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "trace.txt").write_text("sample", encoding="utf-8")

    # Default clean removes `.tmp_*` and `.data_cache` only.
    assert bench_mod.main(["clean"]) == 0
    assert not tmp_run.exists()
    assert not cache_dir.exists()
    assert run_json.is_file()
    assert profiles_dir.is_dir()
    assert baseline_file.is_file()
    assert "Cleaned 2 item(s)" in capsys.readouterr().out

    # `--all` removes run JSONs and `profiles/`, never `baselines/`.
    assert bench_mod.main(["clean", "--all"]) == 0
    assert not run_json.exists()
    assert not profiles_dir.exists()
    assert baseline_file.is_file()
    assert "Cleaned 2 item(s)" in capsys.readouterr().out

    # Idempotent when empty.
    assert bench_mod.main(["clean", "--all"]) == 0
    assert "Nothing to clean." in capsys.readouterr().out
