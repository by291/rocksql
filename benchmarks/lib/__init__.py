# =============================================================================
# benchmarks/lib/__init__.py — RockSQL Benchmark Framework Python Library
# =============================================================================
#
# Stdlib-only package implementing unified Schema v1 adapters, run persistence,
# noise-aware regression diffing, subprocess safety supervision, live PG wire
# orchestration, and hotspot profiling helpers for `benchmarks/bench.py`.
# =============================================================================

from __future__ import annotations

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

__all__ = [
    "SCHEMA_VERSION",
    "ComparisonReport",
    "ComparisonRow",
    "adapt_google_benchmark",
    "adapt_macro_json",
    "build_run_document",
    "collect_metadata",
    "compare_runs",
    "format_markdown_report",
    "format_terminal_table",
    "load_run",
    "resolve_result_ref",
    "save_run",
]
