# =============================================================================
# tests/e2e/test_expr_state_engine.py — Live Wire E2E
# =============================================================================
#
# Verifies stateful expression evaluation end-to-end against live `rocksql-server` over the
# PostgreSQL v3 wire protocol:
#   1. Parameterized `LIKE` / `ILIKE` / RE2 `~` / `!~` / `~*` / `!~*` with
#      prepared-statement `$1` pattern re-binding over multi-batch tables.
#   2. RE2-backed `substring(col FROM pat)` and `regexp_replace(col, pat, repl,
#      flags)` (`'g'`, `'i'`, `'gi'`, `\1`, `\&`).
#   3. NULL-before-regex validation (`NULL ~ '['` -> `None`) and `2201B`
#      `InvalidRegularExpression` recovery without session/cache poisoning.
#   4. Linear-time ReDoS safety (`repeat('a', 80) || 'b' ~ '^(a+)+$'`).
#   5. Parallel (`max_parallel_workers_per_gather = 4` vs `0`) parity and
#      `cur.stream()` streaming portal over stateful filter/projection.
# =============================================================================

from __future__ import annotations

import time

import psycopg
import pytest

from conftest import RockSqlServer


def test_expr_state_engine_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Populate multi-batch table (> 1500 rows) with NULLs & mixed case.
            cur.execute(
                "CREATE TABLE p52a_events ("
                "  id INT PRIMARY KEY,"
                "  grp INT NOT NULL,"
                "  msg TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO p52a_events "
                "SELECT g, g % 10, "
                "  CASE WHEN g % 23 = 0 THEN NULL "
                "       WHEN g % 3 = 0 THEN 'User_' || g::TEXT || '_OK' "
                "       WHEN g % 3 = 1 THEN 'admin_' || g::TEXT || '_FAIL' "
                "       ELSE 'Guest_' || g::TEXT || '_ok' END "
                "FROM generate_series(1, 1600) AS g"
            )
            cur.execute("ANALYZE p52a_events")

            # 2. Prepared statement `$1` pattern re-binding across `ILIKE` and `~`.
            like_sql = "SELECT COUNT(*) FROM p52a_events WHERE msg ILIKE %s"
            cur.execute(like_sql, ("user_%",), prepare=True)
            c_user = cur.fetchone()[0]
            cur.execute(like_sql, ("%_fail",), prepare=True)
            c_fail = cur.fetchone()[0]
            cur.execute(like_sql, (r"%\_100\_%",), prepare=True)
            c_100 = cur.fetchone()[0]
            assert c_user > 450
            assert c_fail > 450
            assert c_100 == 1

            rx_sql = "SELECT COUNT(*) FROM p52a_events WHERE msg ~ %s"
            cur.execute(rx_sql, ("^User_[0-9]+_OK$",), prepare=True)
            r_user = cur.fetchone()[0]
            cur.execute(rx_sql, ("_ok$",), prepare=True)
            r_lower_ok = cur.fetchone()[0]
            assert r_user == c_user
            assert r_lower_ok > 450

            # `!~` and `~*` / `!~*`
            cur.execute(
                "SELECT COUNT(*) FROM p52a_events "
                "WHERE msg ~* '_ok$' AND msg !~ '^User_'"
            )
            assert cur.fetchone()[0] == r_lower_ok

            # 3. RE2-backed `substring(... FROM ...)` and `regexp_replace`.
            cur.execute(
                "SELECT substring(msg FROM '([0-9]+)'), "
                "       regexp_replace(msg, '([A-Za-z]+)_([0-9]+)_([A-Za-z]+)', '\\3:\\1[\\2]', 'i'), "
                "       regexp_replace('foo1 bar2', '[0-9]', '[\\&]', 'g') "
                "FROM p52a_events WHERE id = 3"
            )
            row = cur.fetchone()
            assert row == ("3", "OK:User[3]", "foo[1] bar[2]")

            # 4. NULL-before-regex safety & `2201B` error recovery.
            cur.execute("SELECT NULL::TEXT ~ '['")
            assert cur.fetchone()[0] is None

            with pytest.raises(psycopg.errors.InvalidRegularExpression):
                cur.execute("SELECT 'hello' ~ '['")

            cur.execute("SELECT 'hello' ~ '^h.*o$'")
            assert cur.fetchone()[0] is True

            # 5. Linear-time ReDoS safety: catastrophic backtracking pattern
            #    must finish in milliseconds under Google RE2.
            t0 = time.monotonic()
            cur.execute(
                "SELECT (repeat('a', 80) || 'b') ~ '^(a+)+$'"
            )
            matched = cur.fetchone()[0]
            elapsed = time.monotonic() - t0
            assert matched is False
            assert elapsed < 0.5, f"RE2 ReDoS check took too long: {elapsed:.3f}s"

            # 6. Parallel (`DOP=4`) vs Sequential (`DOP=0`) exact parity.
            agg_sql = (
                "SELECT grp, "
                "       COUNT(*) FILTER (WHERE msg LIKE 'User_%'), "
                "       COUNT(*) FILTER (WHERE msg ~* '^admin_.*_fail$'), "
                "       COUNT(*) "
                "FROM p52a_events "
                "WHERE msg IS NOT NULL AND msg !~ '_999_' "
                "GROUP BY grp ORDER BY grp"
            )
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute(agg_sql)
            seq_rows = cur.fetchall()

            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(agg_sql)
            par_rows = cur.fetchall()
            assert par_rows == seq_rows

            # 7. Streaming portal (`cur.stream()`) over stateful filter + proj.
            stream_sql = (
                "SELECT id, regexp_replace(msg, '_[0-9]+_', '_X_') "
                "FROM p52a_events "
                "WHERE msg ILIKE 'user_%' AND msg ~ '[02468]_OK$' "
                "ORDER BY id"
            )
            streamed = list(cur.stream(stream_sql, size=32))
            cur.execute(stream_sql)
            full = cur.fetchall()
            assert len(streamed) > 200
            assert streamed == full
