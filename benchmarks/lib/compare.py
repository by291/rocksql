# =============================================================================
# benchmarks/lib/compare.py — Noise-Aware Regression Diff & Report Formatters
# =============================================================================
#
# Compares two unified Schema v1 benchmark documents (`base_doc` vs `cand_doc`),
# emitting metadata comparability warnings, detecting directional regressions and
# improvements gated by coefficient-of-variation (CV%) noise thresholds,
# flagging secondary counter regressions (`pax_bytes`, `storage_read_bytes`,
# `spill_bytes`, `peak_mem_bytes`, `p99`), and rendering aligned ANSI terminal
# tables and GitHub-Flavored Markdown reports.
#
# Strictly Python stdlib only — zero third-party dependencies.
# =============================================================================

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

# Metadata fields that directly govern benchmark comparability.
_COMPARABLE_METADATA_KEYS = (
    "build_preset",
    "scale",
    "resource_profile",
    "cpu_brand",
    "os",
    "arch",
    "cpu_cores",
)

# Byte/resource counters where an increase > 10% warrants a warning note.
_RESOURCE_COUNTER_KEYS = (
    "pax_bytes",
    "storage_read_bytes",
    "spill_bytes",
    "peak_mem_bytes",
)

# Tail-latency / wait counters where an increase > 15% warrants a warning note.
_LATENCY_COUNTER_KEYS = (
    "p99_ms",
    "p99",
    "io_wait_ms",
)

# Hit-ratio counters where a drop > 0.10 (10 percentage points) warrants a note.
_HIT_RATIO_COUNTER_KEYS = (
    "cache_hit_ratio",
    "block_cache_hit_ratio",
)

_ANSI_RESET = "\033[0m"
_ANSI_BOLD = "\033[1m"
_ANSI_DIM = "\033[2m"
_ANSI_RED = "\033[31m"
_ANSI_GREEN = "\033[32m"
_ANSI_YELLOW = "\033[33m"


@dataclass(slots=True)
class ComparisonRow:
    """Single matched benchmark comparison row between baseline and candidate."""

    id: str
    layer: str
    unit: str
    base_val: float
    cand_val: float
    delta_pct: float
    base_cv: float
    cand_cv: float
    status: str
    counter_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ComparisonReport:
    """Full diff report produced by `compare_runs`."""

    base_meta: dict[str, Any]
    cand_meta: dict[str, Any]
    warnings: list[str]
    rows: list[ComparisonRow]
    only_in_base: list[str]
    only_in_cand: list[str]
    regression_count: int
    improvement_count: int
    noisy_count: int

    @property
    def unchanged_count(self) -> int:
        """Number of matched rows classified as `UNCHANGED`."""
        return sum(1 for row in self.rows if row.status == "UNCHANGED")


def _as_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric input to a finite float when possible."""
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _extract_primary_value(entry: dict[str, Any]) -> float:
    """Extract the configured primary metric value from a benchmark entry."""
    stats = entry.get("stats")
    if not isinstance(stats, dict):
        return 0.0
    metric = str(entry.get("primary_metric", "median"))
    if metric in stats:
        return _as_float(stats[metric])
    if "median" in stats:
        return _as_float(stats["median"])
    if "mean" in stats:
        return _as_float(stats["mean"])
    return 0.0


def _compute_delta_pct(base_val: float, cand_val: float) -> float:
    """Compute signed percentage change, handling zero `base_val` safely."""
    if base_val == 0.0:
        if cand_val == 0.0:
            return 0.0
        return math.inf if cand_val > 0.0 else -math.inf
    return ((cand_val - base_val) / abs(base_val)) * 100.0


def _classify_status(
    *,
    delta_pct: float,
    base_cv: float,
    cand_cv: float,
    lower_is_better: bool,
    threshold_pct: float,
    noise_cv_pct: float,
) -> str:
    """Classify a matched benchmark into NOISY / REGRESSION / IMPROVEMENT / UNCHANGED."""
    if base_cv > noise_cv_pct or cand_cv > noise_cv_pct:
        return "NOISY"

    if lower_is_better:
        if delta_pct > threshold_pct:
            return "REGRESSION"
        if delta_pct < -threshold_pct:
            return "IMPROVEMENT"
        return "UNCHANGED"

    if delta_pct < -threshold_pct:
        return "REGRESSION"
    if delta_pct > threshold_pct:
        return "IMPROVEMENT"
    return "UNCHANGED"


def _collect_counter_notes(
    base_entry: dict[str, Any],
    cand_entry: dict[str, Any],
    *,
    lower_is_better: bool,
) -> list[str]:
    """Detect secondary counter regressions (`pax_bytes`, `p99`, spills, errors)."""
    notes: list[str] = []
    base_counters = base_entry.get("counters") or {}
    cand_counters = cand_entry.get("counters") or {}
    base_stats = base_entry.get("stats") or {}
    cand_stats = cand_entry.get("stats") or {}

    if not isinstance(base_counters, dict):
        base_counters = {}
    if not isinstance(cand_counters, dict):
        cand_counters = {}

    counter_thresholds = [
        *((key, 10.0) for key in _RESOURCE_COUNTER_KEYS),
        *((key, 15.0) for key in _LATENCY_COUNTER_KEYS),
    ]
    p99_noted = False
    for key, pct_limit in counter_thresholds:
        if key not in cand_counters:
            continue
        # `macro_harness.cpp` omits `spill_bytes` when zero; treat an absent
        # baseline key as 0.0 so unexpected candidate spills are flagged.
        if key not in base_counters and key != "spill_bytes":
            continue
        b_val = _as_float(base_counters.get(key, 0.0))
        c_val = _as_float(cand_counters[key])
        if b_val > 0.0:
            pct = ((c_val - b_val) / b_val) * 100.0
            if pct > pct_limit:
                notes.append(f"{key} +{pct:.1f}%")
                if key in ("p99", "p99_ms"):
                    p99_noted = True
        elif b_val == 0.0 and c_val > 0.0 and key == "spill_bytes":
            notes.append(f"spill_bytes 0->{c_val:.0f}")

    # For latency-oriented benchmarks (`lower_is_better=True`), `stats.p99` is a
    # latency tail percentile even if `counters["p99_ms"]` is absent.
    if (
        not p99_noted
        and lower_is_better
        and isinstance(base_stats, dict)
        and isinstance(cand_stats, dict)
        and "p99" in base_stats
        and "p99" in cand_stats
    ):
        b_p99 = _as_float(base_stats["p99"])
        c_p99 = _as_float(cand_stats["p99"])
        if b_p99 > 0.0:
            pct = ((c_p99 - b_p99) / b_p99) * 100.0
            if pct > 15.0:
                notes.append(f"p99 +{pct:.1f}%")

    for key in _HIT_RATIO_COUNTER_KEYS:
        if key in base_counters and key in cand_counters:
            b_ratio = _as_float(base_counters[key])
            c_ratio = _as_float(cand_counters[key])
            if (b_ratio - c_ratio) > 0.10:
                notes.append(f"{key} {b_ratio:.2f}->{c_ratio:.2f}")

    b_err = _as_float(base_counters.get("error_count", 0.0))
    c_err = _as_float(cand_counters.get("error_count", 0.0))
    if c_err > 0.0 and c_err > b_err:
        notes.append(f"error_count={int(c_err)}")

    return notes


def _collect_metadata_warnings(
    base_meta: dict[str, Any],
    cand_meta: dict[str, Any],
) -> list[str]:
    """Generate warnings when baseline and candidate run environments differ."""
    warnings: list[str] = []
    for key in _COMPARABLE_METADATA_KEYS:
        if key not in base_meta and key not in cand_meta:
            continue
        b_val = base_meta.get(key)
        c_val = cand_meta.get(key)
        if b_val != c_val:
            warnings.append(
                f"Metadata mismatch for '{key}': base={b_val!r} vs cand={c_val!r}"
            )
    return warnings


def compare_runs(
    base_doc: dict[str, Any],
    cand_doc: dict[str, Any],
    *,
    threshold_pct: float = 5.0,
    noise_cv_pct: float = 10.0,
    filter_regex: str | None = None,
) -> ComparisonReport:
    """Compare two Schema v1 run documents with noise-aware status classification."""
    base_meta = dict(base_doc.get("metadata") or {})
    cand_meta = dict(cand_doc.get("metadata") or {})
    warnings = _collect_metadata_warnings(base_meta, cand_meta)

    pattern = re.compile(filter_regex) if filter_regex else None

    def _index_benchmarks(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for entry in doc.get("benchmarks") or []:
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            bench_id = str(entry["id"])
            if pattern is not None and pattern.search(bench_id) is None:
                continue
            indexed[bench_id] = entry
        return indexed

    base_by_id = _index_benchmarks(base_doc)
    cand_by_id = _index_benchmarks(cand_doc)

    only_in_base = [bid for bid in base_by_id if bid not in cand_by_id]
    only_in_cand = [cid for cid in cand_by_id if cid not in base_by_id]

    rows: list[ComparisonRow] = []
    for bench_id, base_entry in base_by_id.items():
        if bench_id not in cand_by_id:
            continue
        cand_entry = cand_by_id[bench_id]

        base_unit = str(base_entry.get("unit", ""))
        cand_unit = str(cand_entry.get("unit", ""))
        if base_unit and cand_unit and base_unit != cand_unit:
            warnings.append(
                f"Unit mismatch for '{bench_id}': base={base_unit!r} vs cand={cand_unit!r}"
            )

        base_val = _extract_primary_value(base_entry)
        cand_val = _extract_primary_value(cand_entry)
        delta_pct = _compute_delta_pct(base_val, cand_val)

        base_stats = base_entry.get("stats") or {}
        cand_stats = cand_entry.get("stats") or {}
        base_cv = _as_float(
            base_stats.get("cv_pct", 0.0) if isinstance(base_stats, dict) else 0.0
        )
        cand_cv = _as_float(
            cand_stats.get("cv_pct", 0.0) if isinstance(cand_stats, dict) else 0.0
        )

        lower_is_better = bool(
            cand_entry.get(
                "lower_is_better",
                base_entry.get("lower_is_better", True),
            )
        )
        status = _classify_status(
            delta_pct=delta_pct,
            base_cv=base_cv,
            cand_cv=cand_cv,
            lower_is_better=lower_is_better,
            threshold_pct=threshold_pct,
            noise_cv_pct=noise_cv_pct,
        )
        counter_notes = _collect_counter_notes(
            base_entry,
            cand_entry,
            lower_is_better=lower_is_better,
        )

        rows.append(
            ComparisonRow(
                id=bench_id,
                layer=str(cand_entry.get("layer") or base_entry.get("layer", "")),
                unit=cand_unit or base_unit,
                base_val=base_val,
                cand_val=cand_val,
                delta_pct=delta_pct,
                base_cv=base_cv,
                cand_cv=cand_cv,
                status=status,
                counter_notes=counter_notes,
            )
        )

    regression_count = sum(1 for r in rows if r.status == "REGRESSION")
    improvement_count = sum(1 for r in rows if r.status == "IMPROVEMENT")
    noisy_count = sum(1 for r in rows if r.status == "NOISY")

    return ComparisonReport(
        base_meta=base_meta,
        cand_meta=cand_meta,
        warnings=warnings,
        rows=rows,
        only_in_base=only_in_base,
        only_in_cand=only_in_cand,
        regression_count=regression_count,
        improvement_count=improvement_count,
        noisy_count=noisy_count,
    )


def _format_value(val: float, unit: str) -> str:
    """Format a primary metric value alongside its unit cleanly."""
    if math.isnan(val):
        num = "n/a"
    elif math.isinf(val):
        num = "+inf" if val > 0 else "-inf"
    elif abs(val) >= 1000.0:
        num = f"{val:,.1f}"
    else:
        num = f"{val:,.2f}"
    return f"{num} {unit}".strip() if unit else num


def _format_delta(delta_pct: float) -> str:
    """Format signed percentage delta, handling infinity/NaN safely."""
    if math.isnan(delta_pct):
        return "n/a"
    if math.isinf(delta_pct):
        return "+inf%" if delta_pct > 0 else "-inf%"
    return f"{delta_pct:+.1f}%"


def _meta_label(meta: dict[str, Any]) -> str:
    """Build a concise one-line label for metadata headers."""
    sha = str(meta.get("git_sha", "unknown"))[:7]
    preset = str(meta.get("build_preset", "?"))
    scale = str(meta.get("scale", "?"))
    profile = str(meta.get("resource_profile", "?"))
    return f"{sha} (preset={preset}, scale={scale}, profile={profile})"


def _style(text: str, ansi_code: str, *, color: bool) -> str:
    """Wrap `text` in ANSI color codes only when `color` is enabled."""
    if not color or not ansi_code:
        return text
    return f"{ansi_code}{text}{_ANSI_RESET}"


def _status_ansi(status: str) -> str:
    """Map comparison status to ANSI SGR color code."""
    return {
        "REGRESSION": _ANSI_RED,
        "IMPROVEMENT": _ANSI_GREEN,
        "NOISY": _ANSI_YELLOW,
        "UNCHANGED": _ANSI_DIM,
    }.get(status, "")


def format_terminal_table(report: ComparisonReport, *, color: bool = True) -> str:
    """Render an aligned terminal summary and table for `ComparisonReport`."""
    lines: list[str] = [
        _style("RockSQL Benchmark Comparison", _ANSI_BOLD, color=color),
        f"Base: {_meta_label(report.base_meta)}",
        f"Cand: {_meta_label(report.cand_meta)}",
    ]

    if report.warnings:
        lines.append("")
        for warn in report.warnings:
            lines.append(_style(f"WARNING: {warn}", _ANSI_YELLOW, color=color))

    lines.append("")
    if not report.rows:
        lines.append("No matching benchmarks found.")
    else:
        headers = (
            "Benchmark",
            "Layer",
            "Base",
            "Cand",
            "Delta",
            "CV (B/C)",
            "Status",
            "Notes",
        )
        raw_rows: list[tuple[str, ...]] = []
        for row in report.rows:
            raw_rows.append(
                (
                    row.id,
                    row.layer,
                    _format_value(row.base_val, row.unit),
                    _format_value(row.cand_val, row.unit),
                    _format_delta(row.delta_pct),
                    f"{row.base_cv:.1f}%/{row.cand_cv:.1f}%",
                    row.status,
                    "; ".join(row.counter_notes),
                )
            )

        widths = [
            max(len(headers[i]), *(len(r[i]) for r in raw_rows))
            for i in range(len(headers))
        ]
        right_align = {2, 3, 4, 5}

        def _pad(val: str, idx: int) -> str:
            return (
                val.rjust(widths[idx]) if idx in right_align else val.ljust(widths[idx])
            )

        header_line = "  ".join(_pad(h, i) for i, h in enumerate(headers))
        sep_line = "  ".join("-" * w for w in widths)
        lines.append(_style(header_line, _ANSI_BOLD, color=color))
        lines.append(sep_line)

        for row, cells in zip(report.rows, raw_rows, strict=True):
            padded = [_pad(cell, i) for i, cell in enumerate(cells)]
            status_code = _status_ansi(row.status)
            if status_code:
                padded[4] = _style(padded[4], status_code, color=color)
                padded[6] = _style(padded[6], status_code, color=color)
            if cells[7]:
                padded[7] = _style(padded[7], _ANSI_YELLOW, color=color)
            lines.append("  ".join(padded).rstrip())

    lines.append("")
    lines.append(
        f"Summary: {len(report.rows)} matched | "
        f"REGRESSION={report.regression_count} | "
        f"IMPROVEMENT={report.improvement_count} | "
        f"NOISY={report.noisy_count} | "
        f"UNCHANGED={report.unchanged_count}"
    )

    if report.only_in_base:
        lines.append(
            f"Only in base ({len(report.only_in_base)}): {', '.join(report.only_in_base)}"
        )
    if report.only_in_cand:
        lines.append(
            f"Only in cand ({len(report.only_in_cand)}): {', '.join(report.only_in_cand)}"
        )

    return "\n".join(lines) + "\n"


def _escape_md_cell(text: str) -> str:
    """Escape Markdown table pipe delimiters."""
    return text.replace("|", "\\|")


def format_markdown_report(report: ComparisonReport) -> str:
    """Render a shareable GitHub-Flavored Markdown report for `ComparisonReport`."""
    lines: list[str] = [
        "# Benchmark Comparison Report",
        "",
        f"- **Base:** `{_meta_label(report.base_meta)}`",
        f"- **Candidate:** `{_meta_label(report.cand_meta)}`",
        (
            f"- **Summary:** {len(report.rows)} matched | "
            f"**Regressions:** {report.regression_count} | "
            f"**Improvements:** {report.improvement_count} | "
            f"**Noisy:** {report.noisy_count} | "
            f"**Unchanged:** {report.unchanged_count}"
        ),
    ]

    if report.warnings:
        lines.extend(["", "> [!WARNING]"])
        for warn in report.warnings:
            lines.append(f"> - {warn}")

    lines.append("")
    if not report.rows:
        lines.append("_No matching benchmarks found._")
    else:
        lines.extend(
            [
                "| Benchmark | Layer | Base | Cand | Delta | CV (Base / Cand) | Status | Notes |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for row in report.rows:
            notes = _escape_md_cell("; ".join(row.counter_notes))
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{_escape_md_cell(row.id)}`",
                        _escape_md_cell(row.layer),
                        _escape_md_cell(_format_value(row.base_val, row.unit)),
                        _escape_md_cell(_format_value(row.cand_val, row.unit)),
                        _format_delta(row.delta_pct),
                        f"{row.base_cv:.1f}% / {row.cand_cv:.1f}%",
                        f"**{row.status}**",
                        notes,
                    ]
                )
                + " |"
            )

    if report.only_in_base:
        lines.extend(["", "## Only in Base", ""])
        for bench_id in report.only_in_base:
            lines.append(f"- `{bench_id}`")

    if report.only_in_cand:
        lines.extend(["", "## Only in Candidate", ""])
        for bench_id in report.only_in_cand:
            lines.append(f"- `{bench_id}`")

    return "\n".join(lines) + "\n"
