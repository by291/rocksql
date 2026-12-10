# =============================================================================
# benchmarks/tests/test_schema_and_compare.py — Schema & Comparator Unit Tests
# =============================================================================
#
# Unit tests pinning the Python unified benchmark Schema v1 adapters, run
# persistence / pointer resolution (`benchmarks/lib/schema.py`), and noise-aware
# regression comparator / formatters (`benchmarks/lib/compare.py`).
# =============================================================================

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from benchmarks.lib.compare import (
    ComparisonReport,
    ComparisonRow,
    compare_runs,
    format_markdown_report,
    format_terminal_table,
)
from benchmarks.lib.schema import (
    SCHEMA_VERSION,
    adapt_google_benchmark,
    adapt_macro_json,
    build_run_document,
    collect_metadata,
    load_run,
    resolve_result_ref,
    save_run,
)


def _make_bench_entry(
    bench_id: str,
    *,
    layer: str = "macro",
    suite: str = "olap",
    unit: str = "ms",
    primary_metric: str = "median",
    lower_is_better: bool = True,
    val: float = 10.0,
    cv_pct: float = 1.0,
    p99: float | None = None,
    counters: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Construct a normalized Schema v1 benchmark entry for comparator tests."""
    return {
        "id": bench_id,
        "layer": layer,
        "suite": suite,
        "unit": unit,
        "primary_metric": primary_metric,
        "lower_is_better": lower_is_better,
        "stats": {
            "median": val,
            "mean": val,
            "p50": val,
            "p95": val * 1.05,
            "p99": val * 1.1 if p99 is None else p99,
            "min": val * 0.95,
            "max": val * 1.1,
            "stddev": val * (cv_pct / 100.0),
            "cv_pct": cv_pct,
            "iterations": 5,
        },
        "counters": dict(counters or {}),
        "explain_top_ops": [],
    }


def _make_doc(
    benchmarks: list[dict[str, Any]],
    *,
    scale: str = "standard",
    resource_profile: str = "full",
    build_preset: str = "bench",
    cpu_brand: str = "Apple M4 Pro",
    git_sha: str = "abc1234deadbeef",
    timestamp_utc: str = "2026-12-10T01:30:00Z",
) -> dict[str, Any]:
    """Construct a complete Schema v1 run document for tests."""
    return build_run_document(
        metadata={
            "timestamp_utc": timestamp_utc,
            "git_sha": git_sha,
            "git_branch": "main",
            "git_dirty": False,
            "build_preset": build_preset,
            "compiler": "AppleClang 21.0.0",
            "os": "macOS-27.2.1",
            "arch": "arm64",
            "cpu_brand": cpu_brand,
            "cpu_cores": 14,
            "scale": scale,
            "resource_profile": resource_profile,
            "command": "bench.py run --suite all --scale standard",
        },
        benchmarks=benchmarks,
    )


def test_adapt_google_benchmark_repetitions_and_single_run() -> None:
    """Verify aggregate collapsing, CV fraction->pct conversion, and single-run mode."""
    raw_json = {
        "context": {"library_version": "v1.9.5"},
        "benchmarks": [
            # Multi-repetition benchmark (note: stddev/cv emit 0.0 for constant counters)
            {
                "name": "PaxSegment/FullScan",
                "run_name": "PaxSegment/FullScan",
                "run_type": "iteration",
                "repetitions": 3,
                "repetition_index": 0,
                "threads": 1,
                "iterations": 70,
                "real_time": 190.0,
                "cpu_time": 189.0,
                "time_unit": "ns",
                "bytes_per_second": 140000000.0,
                "items_per_second": 108000000.0,
                "pax_bytes": 26639.0,
            },
            {
                "name": "PaxSegment/FullScan",
                "run_name": "PaxSegment/FullScan",
                "run_type": "iteration",
                "repetitions": 3,
                "repetition_index": 1,
                "threads": 1,
                "iterations": 70,
                "real_time": 180.0,
                "cpu_time": 179.0,
                "time_unit": "ns",
                "bytes_per_second": 147000000.0,
                "items_per_second": 114000000.0,
                "pax_bytes": 26639.0,
            },
            {
                "name": "PaxSegment/FullScan",
                "run_name": "PaxSegment/FullScan",
                "run_type": "iteration",
                "repetitions": 3,
                "repetition_index": 2,
                "threads": 1,
                "iterations": 70,
                "real_time": 200.0,
                "cpu_time": 199.0,
                "time_unit": "ns",
                "bytes_per_second": 133000000.0,
                "items_per_second": 103000000.0,
                "pax_bytes": 26639.0,
            },
            {
                "name": "PaxSegment/FullScan_mean",
                "run_name": "PaxSegment/FullScan",
                "run_type": "aggregate",
                "repetitions": 3,
                "threads": 1,
                "aggregate_name": "mean",
                "aggregate_unit": "time",
                "iterations": 3,
                "real_time": 190.0,
                "cpu_time": 189.0,
                "time_unit": "ns",
                "bytes_per_second": 140000000.0,
                "items_per_second": 108333333.0,
                "pax_bytes": 26639.0,
            },
            {
                "name": "PaxSegment/FullScan_median",
                "run_name": "PaxSegment/FullScan",
                "run_type": "aggregate",
                "repetitions": 3,
                "threads": 1,
                "aggregate_name": "median",
                "aggregate_unit": "time",
                "iterations": 3,
                "real_time": 190.0,
                "cpu_time": 189.0,
                "time_unit": "ns",
                "bytes_per_second": 141000000.0,
                "items_per_second": 108500000.0,
                "pax_bytes": 26639.0,
            },
            {
                "name": "PaxSegment/FullScan_stddev",
                "run_name": "PaxSegment/FullScan",
                "run_type": "aggregate",
                "repetitions": 3,
                "threads": 1,
                "aggregate_name": "stddev",
                "aggregate_unit": "time",
                "iterations": 3,
                "real_time": 7.22,
                "cpu_time": 7.1,
                "time_unit": "ns",
                "bytes_per_second": 500000.0,
                "items_per_second": 400000.0,
                "pax_bytes": 0.0,
            },
            {
                "name": "PaxSegment/FullScan_cv",
                "run_name": "PaxSegment/FullScan",
                "run_type": "aggregate",
                "repetitions": 3,
                "threads": 1,
                "aggregate_name": "cv",
                "aggregate_unit": "percentage",
                "iterations": 3,
                "real_time": 0.038,
                "cpu_time": 0.037,
                "time_unit": "ns",
                "bytes_per_second": 0.0035,
                "items_per_second": 0.0036,
                "pax_bytes": 0.0,
            },
            # Single-run benchmark (repetitions == 1, no aggregate records)
            {
                "name": "PaxCodec/Encode/RLE/ZSTD",
                "run_name": "PaxCodec/Encode/RLE/ZSTD",
                "run_type": "iteration",
                "repetitions": 1,
                "repetition_index": 0,
                "threads": 1,
                "iterations": 1200,
                "real_time": 42.5,
                "cpu_time": 42.1,
                "time_unit": "us",
                "bytes_per_second": 770000000.0,
                "compression_ratio": 12.4,
            },
        ],
    }

    entries = adapt_google_benchmark(raw_json, suite_name="columnar_exec")
    assert len(entries) == 2

    multi, single = entries
    assert multi["id"] == "PaxSegment/FullScan"
    assert multi["layer"] == "micro"
    assert multi["suite"] == "columnar_exec"
    assert multi["unit"] == "ns"
    assert multi["primary_metric"] == "median"
    assert multi["lower_is_better"] is True
    assert multi["stats"]["median"] == pytest.approx(190.0)
    assert multi["stats"]["mean"] == pytest.approx(190.0)
    assert multi["stats"]["stddev"] == pytest.approx(7.22)
    assert multi["stats"]["cv_pct"] == pytest.approx(3.8)
    assert multi["stats"]["min"] == pytest.approx(180.0)
    assert multi["stats"]["max"] == pytest.approx(200.0)
    assert multi["counters"]["pax_bytes"] == pytest.approx(26639.0)
    assert multi["counters"]["bytes_per_second"] == pytest.approx(141000000.0)
    assert multi["counters"]["items_per_second"] == pytest.approx(108500000.0)

    assert single["id"] == "PaxCodec/Encode/RLE/ZSTD"
    assert single["layer"] == "micro"
    assert single["suite"] == "columnar_exec"
    assert single["unit"] == "us"
    assert single["lower_is_better"] is True
    assert single["stats"]["median"] == pytest.approx(42.5)
    assert single["stats"]["mean"] == pytest.approx(42.5)
    assert single["stats"]["stddev"] == pytest.approx(0.0)
    assert single["stats"]["cv_pct"] == pytest.approx(0.0)
    assert single["stats"]["iterations"] == 1200
    assert single["counters"]["bytes_per_second"] == pytest.approx(770000000.0)
    assert single["counters"]["compression_ratio"] == pytest.approx(12.4)


def test_adapt_google_benchmark_handles_empty_or_malformed() -> None:
    """Missing or non-list 'benchmarks' raises ValueError; empty list returns []."""
    with pytest.raises(ValueError, match="benchmarks"):
        adapt_google_benchmark({}, suite_name="storage_runtime")

    with pytest.raises(ValueError, match="benchmarks"):
        adapt_google_benchmark(
            {"benchmarks": "not-a-list"}, suite_name="storage_runtime"
        )

    assert (
        adapt_google_benchmark({"benchmarks": []}, suite_name="storage_runtime") == []
    )


def test_adapt_macro_json_matches_cpp_schema() -> None:
    """Verify WriteMacroJson shape adapts cleanly to unified Schema v1 entries."""
    raw_macro = {
        "suite_layer": "macro",
        "results": [
            {
                "id": "olap/tpch_q06/columnar",
                "suite": "olap",
                "unit": "ms",
                "primary_metric": "median",
                "lower_is_better": True,
                "stats": {
                    "median": 1.34,
                    "mean": 1.35,
                    "p50": 1.34,
                    "p95": 1.40,
                    "p99": 1.40,
                    "min": 1.30,
                    "max": 1.40,
                    "stddev": 0.04,
                    "cv_pct": 2.96,
                    "iterations": 3,
                },
                "counters": {
                    "pax_bytes": 113226.0,
                    "storage_read_bytes": 0.0,
                },
                "explain_top_ops": [
                    {"op": "ColumnarScan on lineitem", "time_ms": 0.91, "rows": 33192}
                ],
            }
        ],
    }

    adapted = adapt_macro_json(raw_macro)
    assert len(adapted) == 1
    entry = adapted[0]
    assert entry["layer"] == "macro"
    assert entry["suite"] == "olap"
    assert entry["id"] == "olap/tpch_q06/columnar"
    assert entry["stats"]["median"] == pytest.approx(1.34)
    assert entry["counters"]["pax_bytes"] == pytest.approx(113226.0)
    assert entry["explain_top_ops"][0]["rows"] == 33192

    with pytest.raises(ValueError, match="results"):
        adapt_macro_json({"suite_layer": "macro"})


def test_compare_detects_regression_improvement_and_noisy() -> None:
    """Verify regression/improvement directionality, CV noise gate, and counter notes."""
    base_doc = _make_doc(
        [
            _make_bench_entry(
                "olap/q_lat_regress",
                unit="ms",
                lower_is_better=True,
                val=10.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "oltp/q_tps_improve",
                suite="oltp",
                unit="ops/s",
                primary_metric="mean",
                lower_is_better=False,
                val=1000.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "oltp/q_tps_regress",
                suite="oltp",
                unit="ops/s",
                primary_metric="mean",
                lower_is_better=False,
                val=1000.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "olap/q_noisy",
                unit="ms",
                lower_is_better=True,
                val=10.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "olap/q_counter_warn",
                unit="ms",
                lower_is_better=True,
                val=10.0,
                cv_pct=1.0,
                p99=10.0,
                counters={"pax_bytes": 1000.0, "p99_ms": 10.0},
            ),
        ]
    )

    cand_doc = _make_doc(
        [
            _make_bench_entry(
                "olap/q_lat_regress",
                unit="ms",
                lower_is_better=True,
                val=12.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "oltp/q_tps_improve",
                suite="oltp",
                unit="ops/s",
                primary_metric="mean",
                lower_is_better=False,
                val=1200.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "oltp/q_tps_regress",
                suite="oltp",
                unit="ops/s",
                primary_metric="mean",
                lower_is_better=False,
                val=800.0,
                cv_pct=2.0,
            ),
            _make_bench_entry(
                "olap/q_noisy",
                unit="ms",
                lower_is_better=True,
                val=15.0,
                cv_pct=12.5,
            ),
            _make_bench_entry(
                "olap/q_counter_warn",
                unit="ms",
                lower_is_better=True,
                val=10.2,
                cv_pct=1.0,
                p99=12.0,
                counters={"pax_bytes": 1200.0, "p99_ms": 12.0},
            ),
        ]
    )

    report = compare_runs(base_doc, cand_doc, threshold_pct=5.0, noise_cv_pct=10.0)
    assert isinstance(report, ComparisonReport)
    assert report.warnings == []
    assert report.regression_count == 2
    assert report.improvement_count == 1
    assert report.noisy_count == 1

    rows_by_id: dict[str, ComparisonRow] = {row.id: row for row in report.rows}
    assert rows_by_id["olap/q_lat_regress"].status == "REGRESSION"
    assert rows_by_id["olap/q_lat_regress"].delta_pct == pytest.approx(20.0)

    assert rows_by_id["oltp/q_tps_improve"].status == "IMPROVEMENT"
    assert rows_by_id["oltp/q_tps_improve"].delta_pct == pytest.approx(20.0)

    assert rows_by_id["oltp/q_tps_regress"].status == "REGRESSION"
    assert rows_by_id["oltp/q_tps_regress"].delta_pct == pytest.approx(-20.0)

    assert rows_by_id["olap/q_noisy"].status == "NOISY"
    assert rows_by_id["olap/q_noisy"].cand_cv == pytest.approx(12.5)

    warn_row = rows_by_id["olap/q_counter_warn"]
    assert warn_row.status == "UNCHANGED"
    notes_joined = " ".join(warn_row.counter_notes)
    assert "pax_bytes" in notes_joined
    assert "p99" in notes_joined


def test_compare_mismatched_metadata_and_partial_sets() -> None:
    """Verify metadata mismatch warnings, partial benchmark sets, and zero base_val."""
    base_doc = _make_doc(
        [
            _make_bench_entry("bench/common_zero", val=0.0, cv_pct=0.0),
            _make_bench_entry("bench/common_zero_to_pos", val=0.0, cv_pct=0.0),
            _make_bench_entry("bench/only_base", val=5.0, cv_pct=0.0),
        ],
        scale="quick",
        resource_profile="full",
    )
    cand_doc = _make_doc(
        [
            _make_bench_entry("bench/common_zero", val=0.0, cv_pct=0.0),
            _make_bench_entry("bench/common_zero_to_pos", val=5.0, cv_pct=0.0),
            _make_bench_entry("bench/only_cand", val=7.0, cv_pct=0.0),
        ],
        scale="standard",
        resource_profile="safe",
    )

    report = compare_runs(base_doc, cand_doc)
    warnings_text = "\n".join(report.warnings)
    assert "resource_profile" in warnings_text
    assert "scale" in warnings_text
    assert report.only_in_base == ["bench/only_base"]
    assert report.only_in_cand == ["bench/only_cand"]

    rows_by_id = {row.id: row for row in report.rows}
    assert rows_by_id["bench/common_zero"].delta_pct == pytest.approx(0.0)
    assert rows_by_id["bench/common_zero"].status == "UNCHANGED"
    assert (
        math.isinf(rows_by_id["bench/common_zero_to_pos"].delta_pct)
        or rows_by_id["bench/common_zero_to_pos"].delta_pct == 0.0
    )

    term_plain = format_terminal_table(report, color=False)
    assert "\033[" not in term_plain
    assert "resource_profile" in term_plain
    assert "scale" in term_plain
    assert "bench/only_base" in term_plain
    assert "bench/only_cand" in term_plain

    term_color = format_terminal_table(report, color=True)
    assert "\033[" in term_color

    md = format_markdown_report(report)
    assert "| Benchmark |" in md
    assert "resource_profile" in md
    assert "bench/only_base" in md


def test_resolve_result_ref_latest_prev_baseline_and_path(tmp_path: Path) -> None:
    """Verify save_run pointers and resolve_result_ref for all reference forms."""
    results_dir = tmp_path / "results"
    baselines_dir = tmp_path / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)

    doc1 = _make_doc(
        [_make_bench_entry("olap/q1", val=10.0)],
        scale="quick",
        git_sha="1111111aaaa",
        timestamp_utc="2026-12-10T01:00:00Z",
    )
    doc2 = _make_doc(
        [_make_bench_entry("olap/q1", val=9.5)],
        scale="quick",
        git_sha="2222222bbbb",
        timestamp_utc="2026-12-10T02:00:00Z",
    )

    path1 = save_run(doc1, results_dir)
    assert path1.name == "20261210-010000_1111111_quick.json"
    assert path1.is_file()
    assert (
        json.loads(path1.read_text(encoding="utf-8"))["schema_version"]
        == SCHEMA_VERSION
    )
    assert (
        resolve_result_ref("latest", results_dir, baselines_dir).resolve()
        == path1.resolve()
    )

    path2 = save_run(doc2, results_dir)
    assert path2.name == "20261210-020000_2222222_quick.json"
    assert (
        resolve_result_ref("latest", results_dir, baselines_dir).resolve()
        == path2.resolve()
    )
    assert (
        resolve_result_ref("prev", results_dir, baselines_dir).resolve()
        == path1.resolve()
    )

    baseline_main = baselines_dir / "main.json"
    baseline_main.write_text(path1.read_text(encoding="utf-8"), encoding="utf-8")
    assert resolve_result_ref("main", results_dir, baselines_dir) == baseline_main

    explicit_file = tmp_path / "custom_run.json"
    explicit_file.write_text(path2.read_text(encoding="utf-8"), encoding="utf-8")
    assert (
        resolve_result_ref(str(explicit_file), results_dir, baselines_dir)
        == explicit_file
    )

    with pytest.raises(FileNotFoundError):
        resolve_result_ref("does_not_exist", results_dir, baselines_dir)


def test_collect_metadata_populates_required_schema_fields() -> None:
    """Verify collect_metadata populates all Schema v1 metadata keys cleanly."""
    meta = collect_metadata(
        build_preset="bench",
        scale="quick",
        resource_profile="full",
        command="bench.py run --suite micro --scale quick",
    )
    for key in (
        "timestamp_utc",
        "git_sha",
        "git_branch",
        "git_dirty",
        "build_preset",
        "compiler",
        "os",
        "arch",
        "cpu_brand",
        "cpu_cores",
        "scale",
        "resource_profile",
        "command",
    ):
        assert key in meta
    assert meta["build_preset"] == "bench"
    assert meta["scale"] == "quick"
    assert meta["resource_profile"] == "full"
    assert isinstance(meta["cpu_cores"], int) and meta["cpu_cores"] >= 1
    assert isinstance(meta["git_dirty"], bool)


def test_adapt_google_benchmark_suffix_fallback_and_errors() -> None:
    """Verify aggregate suffix stripping when run_name is omitted and error tracking."""
    raw_json = {
        "benchmarks": [
            {
                "name": "RowCodec/Decode_median",
                "run_type": "aggregate",
                "aggregate_name": "median",
                "real_time": 50.0,
                "time_unit": "ns",
                "iterations": 3,
                "error_occurred": True,
            },
            {
                "name": "RowCodec/Decode_mean",
                "run_type": "aggregate",
                "aggregate_name": "mean",
                "real_time": 52.0,
                "time_unit": "ns",
                "iterations": 3,
            },
            {
                "name": "RowCodec/Decode_stddev",
                "run_type": "aggregate",
                "aggregate_name": "stddev",
                "real_time": 2.6,
                "time_unit": "ns",
                "iterations": 3,
            },
        ]
    }
    adapted = adapt_google_benchmark(raw_json, suite_name="storage_runtime")
    assert len(adapted) == 1
    entry = adapted[0]
    assert entry["id"] == "RowCodec/Decode"
    assert entry["stats"]["median"] == pytest.approx(50.0)
    assert entry["stats"]["cv_pct"] == pytest.approx(5.0)
    assert entry["counters"]["error_count"] == pytest.approx(1.0)


def test_save_run_collision_and_three_run_rotation(tmp_path: Path) -> None:
    """Verify same-timestamp filename disambiguation and 3-run latest/prev rotation."""
    results_dir = tmp_path / "results"
    baselines_dir = tmp_path / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)

    doc1 = _make_doc(
        [_make_bench_entry("olap/q1", val=10.0)],
        scale="quick",
        git_sha="aaaaaaa",
        timestamp_utc="2026-12-10T03:00:00Z",
    )
    doc2 = _make_doc(
        [_make_bench_entry("olap/q1", val=9.0)],
        scale="quick",
        git_sha="aaaaaaa",
        timestamp_utc="2026-12-10T03:00:00Z",
    )
    doc3 = _make_doc(
        [_make_bench_entry("olap/q1", val=8.0)],
        scale="quick",
        git_sha="bbbbbbb",
        timestamp_utc="2026-12-10T04:00:00Z",
    )

    p1 = save_run(doc1, results_dir)
    p2 = save_run(doc2, results_dir)
    p3 = save_run(doc3, results_dir)

    assert p1.name == "20261210-030000_aaaaaaa_quick.json"
    assert p2.name == "20261210-030000_aaaaaaa_quick_1.json"
    assert p3.name == "20261210-040000_bbbbbbb_quick.json"

    assert (
        resolve_result_ref("latest", results_dir, baselines_dir).resolve()
        == p3.resolve()
    )
    assert (
        resolve_result_ref("prev", results_dir, baselines_dir).resolve() == p2.resolve()
    )
    loaded = load_run(p3)
    assert loaded["benchmarks"][0]["stats"]["median"] == pytest.approx(8.0)


def test_compare_filter_regex_and_extra_counter_notes() -> None:
    """Verify filter_regex, spill_bytes/cache_hit_ratio/error_count notes, and invalid macro."""
    base_doc = _make_doc(
        [
            _make_bench_entry(
                "olap/spill_sort",
                val=20.0,
                cv_pct=1.0,
                counters={"spill_bytes": 0.0, "cache_hit_ratio": 0.95},
            ),
            _make_bench_entry("oltp/skip_me", val=100.0, cv_pct=1.0),
        ]
    )
    cand_doc = _make_doc(
        [
            _make_bench_entry(
                "olap/spill_sort",
                val=20.1,
                cv_pct=1.0,
                counters={
                    "spill_bytes": 102400.0,
                    "cache_hit_ratio": 0.70,
                    "error_count": 2.0,
                },
            ),
            _make_bench_entry("oltp/skip_new", val=100.0, cv_pct=1.0),
        ]
    )

    report = compare_runs(base_doc, cand_doc, filter_regex=r"^olap/")
    assert len(report.rows) == 1
    assert report.only_in_base == []
    assert report.only_in_cand == []
    notes = " ".join(report.rows[0].counter_notes)
    assert "spill_bytes" in notes
    assert "cache_hit_ratio" in notes
    assert "error_count=2" in notes

    with pytest.raises(ValueError, match="suite_layer"):
        adapt_macro_json({"suite_layer": "micro", "results": []})


def test_compare_flags_unexpected_spill_absent_in_baseline() -> None:
    """Absent `spill_bytes` in baseline is treated as 0.0 when candidate spills."""
    base_doc = _make_doc(
        [
            _make_bench_entry(
                "olap/tpch_q06/columnar",
                val=10.0,
                cv_pct=1.0,
                counters={"pax_bytes": 1000.0, "peak_mem_bytes": 4096.0},
            ),
            _make_bench_entry(
                "olap/tpch_q01/columnar",
                val=15.0,
                cv_pct=1.0,
                counters={"pax_bytes": 2000.0, "peak_mem_bytes": 4096.0},
            ),
        ]
    )
    cand_doc = _make_doc(
        [
            _make_bench_entry(
                "olap/tpch_q06/columnar",
                val=10.1,
                cv_pct=1.0,
                counters={
                    "pax_bytes": 1000.0,
                    "peak_mem_bytes": 4096.0,
                    "spill_bytes": 65536.0,
                },
            ),
            _make_bench_entry(
                "olap/tpch_q01/columnar",
                val=15.1,
                cv_pct=1.0,
                counters={
                    "pax_bytes": 2000.0,
                    "peak_mem_bytes": 4096.0,
                    "spill_bytes": 0.0,
                },
            ),
        ]
    )

    report = compare_runs(base_doc, cand_doc)
    rows_by_id = {row.id: row for row in report.rows}
    assert "spill_bytes 0->65536" in rows_by_id["olap/tpch_q06/columnar"].counter_notes
    assert rows_by_id["olap/tpch_q01/columnar"].counter_notes == []
