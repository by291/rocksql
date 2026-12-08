# =============================================================================
# tests/e2e/test_analytics.py — Analytical Joins, CBO & EXPLAIN ANALYZE E2E
# =============================================================================
#
# Migrated from `tests/integration/psql_m3_e2e_test.cpp` (`AnalyticalJoinAggSort
# LimitAnalyzeExplainAnalyzeViaPsql` and `ExplainAnalyzeDmlCommitRollbackAnd
# ErrorStateViaPsql`), exercising both live `psql` and native `psycopg`
# (psycopg3):
#   1. Typed schemas (`NUMERIC(10, 2)`, `DATE`, `TIMESTAMP`, `NULL`),
#      `ANALYZE` statistics updating `EXPLAIN` row estimates, multi-table
#      `LEFT JOIN` + `GROUP BY` + `HAVING` + `ORDER BY` + `LIMIT`/`OFFSET` +
#      `DISTINCT`, `EXPLAIN ANALYZE` operator timing/row counts, and CBO
#      `HashJoin` build-side flipping (`LEFT`/`build_first=true` -> `RIGHT`/
#      `build_first=false`).
#   2. `EXPLAIN ANALYZE INSERT/UPDATE/DELETE` auto-commit, explicit
#      `BEGIN ... ROLLBACK`, explicit `BEGIN ... COMMIT`, and runtime error
#      transitioning into aborted `'E'` (`25P02`) state.
# =============================================================================

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import psycopg
import pytest
from conftest import RockSqlServer
from psycopg.pq import TransactionStatus


def test_analytical_join_agg_sort_limit_analyze_explain_analyze(
    server: RockSqlServer,
) -> None:
    """Verify typed columns, joins, aggs, ANALYZE, and CBO join flipping."""
    # 1. Create typed tables (NUMERIC(10,2), DATE, TIMESTAMP), insert rows
    #    including NULLs, and verify exact PG wire text formatting via psql
    #    and typed deserialization via psycopg3.
    rc1, out1 = server.run_psql(
        "CREATE TABLE customers ("
        "  id INT PRIMARY KEY,"
        "  name TEXT,"
        "  tier TEXT,"
        "  signup_ts TIMESTAMP"
        ");\n"
        "CREATE TABLE orders ("
        "  id INT PRIMARY KEY,"
        "  cust_id INT,"
        "  amount NUMERIC(10, 2),"
        "  order_date DATE"
        ");\n"
        "INSERT INTO customers VALUES "
        "  (1, 'Alice', 'gold', '2025-01-15 09:30:00'),"
        "  (2, 'Bob', NULL, '2025-02-20 14:15:30.5'),"
        "  (3, 'Charlie', 'silver', '2025-03-10 08:00:00'),"
        "  (4, 'Diana', 'gold', '2025-04-01 18:45:00'),"
        "  (5, 'eve', 'bronze', NULL);\n"
        "INSERT INTO orders VALUES "
        "  (101, 1, 120.50, '2026-01-05'),"
        "  (102, 1, 79.50, '2026-01-10'),"
        "  (103, 2, NULL, '2026-02-01'),"
        "  (104, 2, 50.00, '2026-02-15'),"
        "  (105, 3, 15.00, '2026-03-01'),"
        "  (106, 4, 300.00, '2026-03-20'),"
        "  (107, 4, 100.00, '2026-03-21');\n"
        "SELECT id, name, tier, signup_ts FROM customers ORDER BY id;\n"
        "SELECT id, cust_id, amount, order_date FROM orders "
        "WHERE id IN (101, 103) ORDER BY id;"
    )
    assert rc1 == 0, out1
    assert (
        "1|Alice|gold|2025-01-15 09:30:00\n"
        "2|Bob||2025-02-20 14:15:30.5\n"
        "3|Charlie|silver|2025-03-10 08:00:00\n"
        "4|Diana|gold|2025-04-01 18:45:00\n"
        "5|eve|bronze|\n"
    ) in out1, out1
    assert "101|1|120.50|2026-01-05\n103|2||2026-02-01\n" in out1, out1

    with server.connect(autocommit=True) as conn:
        assert conn.execute(
            "SELECT id, name, tier, signup_ts FROM customers ORDER BY id"
        ).fetchall() == [
            (1, "Alice", "gold", dt.datetime(2025, 1, 15, 9, 30, 0)),
            (2, "Bob", None, dt.datetime(2025, 2, 20, 14, 15, 30, 500000)),
            (3, "Charlie", "silver", dt.datetime(2025, 3, 10, 8, 0, 0)),
            (4, "Diana", "gold", dt.datetime(2025, 4, 1, 18, 45, 0)),
            (5, "eve", "bronze", None),
        ]
        assert conn.execute(
            "SELECT id, cust_id, amount, order_date FROM orders "
            "WHERE id IN (101, 103) ORDER BY id"
        ).fetchall() == [
            (101, 1, Decimal("120.50"), dt.date(2026, 1, 5)),
            (103, 2, None, dt.date(2026, 2, 1)),
        ]

    # 2. Run ANALYZE and verify Catalog stats drive EXPLAIN row estimates.
    rc2, out2 = server.run_psql(
        "ANALYZE;\nEXPLAIN SELECT id FROM customers;\nEXPLAIN SELECT id FROM orders;"
    )
    assert rc2 == 0, out2
    assert "ANALYZE" in out2, out2
    assert "SeqScan on customers" in out2, out2
    assert "rows=5)" in out2, out2
    assert "SeqScan on orders" in out2, out2
    assert "rows=7)" in out2, out2

    # 3. Multi-table LEFT JOIN + GROUP BY + HAVING + ORDER BY + LIMIT + OFFSET
    #    + CASE WHEN + COALESCE + LIKE/ILIKE + DISTINCT matching PG18 semantics.
    analytical_sql = (
        "SELECT "
        "  c.name,"
        "  COALESCE(c.tier, 'none') AS tier_label,"
        "  CASE WHEN SUM(o.amount) >= 200 THEN 'vip' ELSE 'std' END AS bucket,"
        "  COUNT(*) AS order_rows,"
        "  COALESCE(SUM(o.amount), 0) AS total_amt,"
        "  MAX(o.order_date) AS latest_dt "
        "FROM customers c "
        "LEFT JOIN orders o ON c.id = o.cust_id "
        "WHERE c.name ILIKE 'a%' OR c.name LIKE 'B%' "
        "   OR c.name LIKE 'D%' OR c.name = 'eve' "
        "GROUP BY c.id, c.name, c.tier "
        "HAVING COUNT(*) >= 1 "
        "ORDER BY total_amt DESC NULLS LAST, c.name ASC "
        "LIMIT 3 OFFSET 1"
    )
    distinct_sql = (
        "SELECT DISTINCT COALESCE(c.tier, 'none') AS tier_label "
        "FROM customers c LEFT JOIN orders o ON c.id = o.cust_id "
        "ORDER BY tier_label ASC"
    )

    rc3, out3 = server.run_psql(f"{analytical_sql};\n{distinct_sql};")
    assert rc3 == 0, out3
    assert (
        "Alice|gold|vip|2|200.00|2026-01-10\n"
        "Bob|none|std|2|50.00|2026-02-15\n"
        "eve|bronze|std|1|0.00|\n"
    ) in out3, out3
    assert "bronze\ngold\nnone\nsilver\n" in out3, out3

    with server.connect(autocommit=True) as conn:
        assert conn.execute(analytical_sql).fetchall() == [
            ("Alice", "gold", "vip", 2, Decimal("200.00"), dt.date(2026, 1, 10)),
            ("Bob", "none", "std", 2, Decimal("50.00"), dt.date(2026, 2, 15)),
            ("eve", "bronze", "std", 1, Decimal("0.00"), None),
        ]
        assert conn.execute(distinct_sql).fetchall() == [
            ("bronze",),
            ("gold",),
            ("none",),
            ("silver",),
        ]

    # 4. EXPLAIN ANALYZE over multi-pipeline query reports actual rows and
    #    per-operator + total timing across TopN/HashAgg/HashJoin
    #    (constraint rewrites eliminate the redundant `Distinct` above `GROUP BY tier_label`),
    #    while a genuinely non-unique `SELECT DISTINCT` preserves `Distinct`
    #    telemetry.
    explain_analyze_sql = (
        "EXPLAIN ANALYZE "
        "SELECT DISTINCT "
        "  COALESCE(c.tier, 'none') AS tier_label,"
        "  COUNT(*) AS cnt,"
        "  COALESCE(SUM(o.amount), 0) AS total_amt "
        "FROM customers c "
        "LEFT JOIN orders o ON c.id = o.cust_id "
        "GROUP BY COALESCE(c.tier, 'none') "
        "HAVING COUNT(*) >= 1 "
        "ORDER BY total_amt DESC NULLS LAST, tier_label ASC "
        "LIMIT 3;"
    )

    rc4, out4 = server.run_psql(explain_analyze_sql)
    assert rc4 == 0, out4
    assert "Distinct" not in out4, out4
    for expected in (
        "TopN",
        "HashAgg",
        "HashJoin",
        "actual rows=",
        "time=",
        "Execution Time:",
        "actual rows=3 ",
    ):
        assert expected in out4, out4

    with server.connect(autocommit=True) as conn:
        ea_text = "\n".join(
            row[0] for row in conn.execute(explain_analyze_sql).fetchall()
        )
        assert "Distinct" not in ea_text, ea_text
        for expected in (
            "TopN",
            "HashAgg",
            "HashJoin",
            "actual rows=3 ",
            "Execution Time:",
        ):
            assert expected in ea_text, ea_text

        ea_distinct_text = "\n".join(
            row[0]
            for row in conn.execute(f"EXPLAIN ANALYZE {distinct_sql}").fetchall()
        )
        for expected in (
            "Distinct",
            "actual rows=4 ",
            "time=",
            "Execution Time:",
        ):
            assert expected in ea_distinct_text, ea_distinct_text

    # 5. ANALYZE CBO statistics drive HashJoin build-side selection: before
    #    ANALYZE both tables share the default 1000-row estimate (keeping LEFT
    #    with build_first=true); after ANALYZE (20 vs 2 rows) CBO flips to
    #    RIGHT with build_first=false.
    values_sql = ", ".join(f"({i}, {(i % 2) + 1})" for i in range(1, 21))
    rc5a, out5a = server.run_psql(
        "CREATE TABLE big_items (id INT PRIMARY KEY, grp INT);\n"
        "CREATE TABLE tiny_groups (id INT PRIMARY KEY, label TEXT);\n"
        f"INSERT INTO big_items VALUES {values_sql};\n"
        "INSERT INTO tiny_groups VALUES (1, 'g1'), (2, 'g2');\n"
        "EXPLAIN SELECT b.id, g.label "
        "FROM big_items b LEFT JOIN tiny_groups g ON b.grp = g.id;"
    )
    assert rc5a == 0, out5a
    assert "HashJoin [LEFT]" in out5a, out5a
    assert "build_first=true" in out5a, out5a

    cbo_ea_sql = (
        "EXPLAIN ANALYZE SELECT b.id, g.label "
        "FROM big_items b LEFT JOIN tiny_groups g ON b.grp = g.id;"
    )
    cbo_limit_sql = (
        "EXPLAIN ANALYZE SELECT b.id, g.label "
        "FROM big_items b LEFT JOIN tiny_groups g ON b.grp = g.id "
        "ORDER BY b.id LIMIT 5;"
    )
    rc5b, out5b = server.run_psql(
        f"ANALYZE big_items;\nANALYZE tiny_groups;\n{cbo_ea_sql}"
    )
    assert rc5b == 0, out5b
    for expected in (
        "HashJoin [RIGHT]",
        "build_first=false",
        "rows=2)",
        "rows=20)",
        "actual rows=20 ",
    ):
        assert expected in out5b, out5b

    with server.connect(autocommit=True) as conn:
        cbo_ea_text = "\n".join(row[0] for row in conn.execute(cbo_ea_sql).fetchall())
        for expected in (
            "HashJoin [RIGHT]",
            "build_first=false",
            "actual rows=20 ",
        ):
            assert expected in cbo_ea_text, cbo_ea_text

        # With `ORDER BY b.id LIMIT 5`, the unified property-enforced physical
        # optimizer eliminates `Sort` via streaming `IndexNestedLoopJoin [LEFT]`
        # over PK-ordered `big_items`.
        cbo_limit_text = "\n".join(
            row[0] for row in conn.execute(cbo_limit_sql).fetchall()
        )
        for expected in (
            "IndexNestedLoopJoin [LEFT]",
            "actual rows=5 ",
        ):
            assert expected in cbo_limit_text, cbo_limit_text
        assert "Sort" not in cbo_limit_text, cbo_limit_text


def test_explain_analyze_dml_commit_rollback_and_error_state(
    server: RockSqlServer,
) -> None:
    """Verify EXPLAIN ANALYZE DML auto-commit, explicit rollback, and errors."""
    # 1. Auto-commit EXPLAIN ANALYZE INSERT persists rows and emits plan stats.
    rc1, out1 = server.run_psql(
        "CREATE TABLE ledger (id INT PRIMARY KEY, amt NUMERIC(10, 2));\n"
        "EXPLAIN ANALYZE INSERT INTO ledger VALUES (1, 10.50), (2, 20.25);\n"
        "SELECT id, amt FROM ledger ORDER BY id;"
    )
    assert rc1 == 0, out1
    assert "Insert into ledger" in out1, out1
    assert "actual rows=2 " in out1, out1
    assert "time=" in out1, out1
    assert "1|10.50\n2|20.25\n" in out1, out1

    # 2. Auto-commit EXPLAIN ANALYZE UPDATE / DELETE commit immediately.
    rc2, out2 = server.run_psql(
        "EXPLAIN ANALYZE UPDATE ledger SET amt = 99.99 WHERE id = 1;\n"
        "EXPLAIN ANALYZE DELETE FROM ledger WHERE id = 2;\n"
        "SELECT id, amt FROM ledger ORDER BY id;"
    )
    assert rc2 == 0, out2
    assert "Update ledger" in out2, out2
    assert "Delete from ledger" in out2, out2
    assert "actual rows=1 " in out2, out2
    assert "1|99.99\n" in out2, out2
    assert "2|20.25" not in out2, out2

    # 3. Inside explicit BEGIN ... ROLLBACK, EXPLAIN ANALYZE DML mutations are
    #    visible mid-txn and cleanly reverted by ROLLBACK.
    rc3, out3 = server.run_psql(
        "BEGIN;\n"
        "EXPLAIN ANALYZE INSERT INTO ledger VALUES (3, 30.00);\n"
        "EXPLAIN ANALYZE UPDATE ledger SET amt = 0.00 WHERE id = 1;\n"
        "SELECT id, amt FROM ledger ORDER BY id;\n"
        "ROLLBACK;\n"
        "SELECT id, amt FROM ledger ORDER BY id;"
    )
    assert rc3 == 0, out3
    assert "1|0.00\n3|30.00\n" in out3, out3
    assert "1|99.99\n" in out3, out3
    rb_pos = out3.find("ROLLBACK")
    assert rb_pos != -1, out3
    assert "3|30.00" not in out3[rb_pos:], out3

    # 4. Inside explicit BEGIN ... COMMIT, EXPLAIN ANALYZE DML persists.
    rc4, out4 = server.run_psql(
        "BEGIN;\n"
        "EXPLAIN ANALYZE INSERT INTO ledger VALUES (4, 40.00);\n"
        "COMMIT;\n"
        "SELECT id, amt FROM ledger ORDER BY id;"
    )
    assert rc4 == 0, out4
    assert "1|99.99\n4|40.00\n" in out4, out4

    # 5. Runtime error during EXPLAIN ANALYZE inside BEGIN transitions session
    #    to aborted state ('E' / 25P02) and rolls back uncommitted mutations.
    rc5, out5 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "BEGIN;\n"
        "INSERT INTO ledger VALUES (5, 50.00);\n"
        "EXPLAIN ANALYZE INSERT INTO ledger VALUES (1, 11.11);\n"
        "SELECT 1;\n"
        "ROLLBACK;\n"
        "SELECT id, amt FROM ledger ORDER BY id;"
    )
    assert rc5 == 0, out5
    assert "23505" in out5, out5
    assert "25P02" in out5, out5
    assert "current transaction is aborted" in out5, out5
    assert "5|50.00" not in out5, out5

    # 6. Mirror EXPLAIN ANALYZE DML + transaction state checks via psycopg3.
    with server.connect(autocommit=True) as conn:
        conn.execute("BEGIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        ea_ins = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN ANALYZE INSERT INTO ledger VALUES (6, 60.00)"
            ).fetchall()
        )
        assert "Insert into ledger" in ea_ins, ea_ins
        assert "actual rows=1 " in ea_ins, ea_ins

        with pytest.raises(psycopg.errors.UniqueViolation) as dup_exc:
            conn.execute(
                "EXPLAIN ANALYZE INSERT INTO ledger VALUES (1, 11.11)"
            ).fetchall()
        assert dup_exc.value.sqlstate == "23505"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        with pytest.raises(psycopg.errors.InFailedSqlTransaction) as fail_exc:
            conn.execute("SELECT 1")
        assert fail_exc.value.sqlstate == "25P02"

        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute("SELECT id, amt FROM ledger ORDER BY id").fetchall() == [
            (1, Decimal("99.99")),
            (4, Decimal("40.00")),
        ]
