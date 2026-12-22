# =============================================================================
# tests/e2e/helpers.py — Shared E2E EXPLAIN & Concurrency Polling Helpers
# =============================================================================
#
# Centralizes common helpers reused across `tests/e2e/test_*.py` suites so
# query-plan inspection and `pg_stat_activity`/`pg_locks` synchronization share
# consistent formatting, timeouts, and error diagnostics:
#   - `explain_lines` / `explain_text`: execute `EXPLAIN`, `EXPLAIN ANALYZE`,
#     or `EXPLAIN (<options>)` via either a `psycopg.Cursor` or `Connection`.
#   - `wait_until`: monotonic-clock polling loop with diagnostic timeout errors.
#   - `wait_for_session_state`: poll `pg_catalog.pg_stat_activity` for a PID's
#     state, optional query substring, and optional wait event.
#   - `wait_for_lock`: poll `pg_catalog.pg_locks` for a PID's lock grant state,
#     optional lock mode, and optional lock type.
#   - `wait_for_session_absent`: poll `pg_catalog.pg_stat_activity` until a
#     terminated or disconnected PID disappears.
# =============================================================================

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import psycopg

QueryExecutor = psycopg.Cursor[Any] | psycopg.Connection[Any]

_DEFAULT_POLL_TIMEOUT = 5.0
_DEFAULT_POLL_INTERVAL = 0.02

_SESSION_STATE_SQL = (
    "SELECT pid, state, query, xact_start, backend_xid, "
    "       wait_event_type, wait_event, workload_tier, backend_xmin "
    "FROM pg_catalog.pg_stat_activity WHERE pid = %t"
)


def explain_lines(
    cur: QueryExecutor,
    sql: str,
    *,
    analyze: bool = False,
    options: str | None = None,
) -> list[str]:
    """Execute `EXPLAIN` for `sql` and return each plan line as a string.

    Accepts either a `psycopg.Cursor` or `psycopg.Connection`. When both
    `analyze=True` and `options` are supplied, `ANALYZE` is prepended to the
    parenthesized option list unless already present.
    """
    if options is not None and options.strip():
        normalized = options.strip()
        if analyze and "ANALYZE" not in normalized.upper():
            prefix = f"EXPLAIN (ANALYZE, {normalized}) "
        else:
            prefix = f"EXPLAIN ({normalized}) "
    elif analyze:
        prefix = "EXPLAIN ANALYZE "
    else:
        prefix = "EXPLAIN "

    rows = cur.execute(prefix + sql).fetchall()
    return [str(row[0]) for row in rows]


def explain_text(
    cur: QueryExecutor,
    sql: str,
    *,
    analyze: bool = False,
    options: str | None = None,
) -> str:
    """Execute `EXPLAIN` for `sql` and return the plan joined with newlines."""
    return "\n".join(explain_lines(cur, sql, analyze=analyze, options=options))


def wait_until(
    predicate: Callable[[], Any],
    *,
    timeout: float = _DEFAULT_POLL_TIMEOUT,
    interval: float = _DEFAULT_POLL_INTERVAL,
    message: str = "condition timed out",
) -> Any:
    """Poll `predicate()` until it returns a truthy value or `timeout` elapses.

    Raises `TimeoutError` including the elapsed budget and `message` so failed
    synchronization waits immediately identify the stalled invariant.
    """
    deadline = time.monotonic() + timeout
    while True:
        val = predicate()
        if val:
            return val
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out after {timeout:.1f}s: {message}")
        time.sleep(interval)


def wait_for_session_state(
    observer: psycopg.Connection[Any],
    target_pid: int,
    expected_state: str,
    *,
    query_substring: str | None = None,
    expected_wait_event: str | None = None,
    timeout: float = _DEFAULT_POLL_TIMEOUT,
    interval: float = _DEFAULT_POLL_INTERVAL,
) -> tuple[Any, ...]:
    """Wait until `pg_stat_activity` reports `target_pid` in `expected_state`.

    Returns the full 9-column snapshot `(pid, state, query, xact_start,
    backend_xid, wait_event_type, wait_event, workload_tier, backend_xmin)`.
    """

    def _matches() -> tuple[Any, ...] | None:
        row = observer.execute(_SESSION_STATE_SQL, (target_pid,)).fetchone()
        if row is None or row[1] != expected_state:
            return None
        if query_substring is not None and query_substring not in (row[2] or ""):
            return None
        if expected_wait_event is not None and row[6] != expected_wait_event:
            return None
        return row

    details = f"pid={target_pid} state={expected_state!r}"
    if query_substring is not None:
        details += f" query~={query_substring!r}"
    if expected_wait_event is not None:
        details += f" wait_event={expected_wait_event!r}"

    res = wait_until(
        _matches,
        timeout=timeout,
        interval=interval,
        message=details,
    )
    assert res is not None
    return res


def wait_for_lock(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    granted: bool,
    mode: str | None = None,
    locktype: str | None = None,
    timeout: float = _DEFAULT_POLL_TIMEOUT,
    interval: float = _DEFAULT_POLL_INTERVAL,
) -> None:
    """Wait until `pg_catalog.pg_locks` exposes a matching lock for `target_pid`."""
    clauses = ["pid = %t", "granted = %t"]
    params: list[Any] = [target_pid, granted]
    details = f"pid={target_pid} lock granted={granted}"

    if mode is not None:
        clauses.append("mode = %t")
        params.append(mode)
        details += f" mode={mode}"

    if locktype is not None:
        clauses.append("locktype = %t")
        params.append(locktype)
        details += f" locktype={locktype}"

    sql = f"SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE {' AND '.join(clauses)}"

    def _present() -> bool:
        row = observer.execute(sql, tuple(params)).fetchone()
        return row is not None and row[0] > 0

    wait_until(
        _present,
        timeout=timeout,
        interval=interval,
        message=details,
    )


def wait_for_session_absent(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    timeout: float = _DEFAULT_POLL_TIMEOUT,
    interval: float = _DEFAULT_POLL_INTERVAL,
) -> None:
    """Wait until `target_pid` is no longer present in `pg_stat_activity`."""

    def _is_gone() -> bool:
        row = observer.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_stat_activity WHERE pid = %t",
            (target_pid,),
        ).fetchone()
        return row == (0,)

    wait_until(
        _is_gone,
        timeout=timeout,
        interval=interval,
        message=f"pid={target_pid} removal from pg_stat_activity",
    )
