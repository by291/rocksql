# =============================================================================
# tests/e2e/test_pg_ecosystem.py — Meta-Commands, Bind & Subqueries/CTEs E2E
# =============================================================================
#
# Migrated from `tests/integration/psql_m4_e2e_test.cpp` (`PsqlMetaCommandsDtD
# AndDi`, `PsqlExtendedQueryBindAndParameterizedDml`, and `PsqlSubqueriesCtes
# AndDecorrelatedExplain`), exercising live PostgreSQL `psql` and native
# `psycopg` (psycopg3):
#   1. `psql` aligned meta-commands `\dt`, `\d <table>`, and `\di` backed by
#      virtual `pg_catalog` relations and PostgreSQL metadata functions.
#   2. Parameterized Extended Query DML via both `psql \bind` and native
#      `psycopg3` (`%t` text parameters, wire `NULL` binding via `None`,
#      `BEGIN ... ROLLBACK / COMMIT`, plus verifying `%s` binary `int` rejects
#      cleanly with `0A000` without poisoning the session).
#   3. Chained/reused `WITH` CTEs, derived tables, correlated scalar & `EXISTS`
#      subqueries, NULL-safe `NOT IN`, and `EXPLAIN ANALYZE` (`HashJoin [SEMI]`,
#      `HashJoin [ANTI]`, `actual rows=`).
# =============================================================================

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from pathlib import Path

import psycopg
import pytest
from conftest import RockSqlServer
from psycopg.pq import TransactionStatus


def test_psql_meta_commands_dt_d_and_di(server: RockSqlServer) -> None:
    """Verify live `psql` aligned output for `\\dt`, `\\d <table>`, and `\\di`."""
    rc_ddl, out_ddl = server.run_psql(
        "CREATE TABLE customers ("
        "  id INT PRIMARY KEY,"
        "  name TEXT NOT NULL,"
        "  balance NUMERIC(10, 2),"
        "  joined DATE"
        ");\n"
        "CREATE TABLE orders ("
        "  id INT PRIMARY KEY,"
        "  cust_id INT,"
        "  amount NUMERIC(10, 2),"
        "  created_at TIMESTAMP"
        ");\n"
        "CREATE INDEX idx_orders_cust ON orders (cust_id);\n"
        "CREATE UNIQUE INDEX idx_cust_name ON customers (name);"
    )
    assert rc_ddl == 0, out_ddl

    # 1. `\dt`: lists public.customers and public.orders with standard headers.
    rc_dt, out_dt = server.run_psql("\\dt", aligned=True)
    assert rc_dt == 0, out_dt
    assert "ERROR" not in out_dt, out_dt
    for expected in (
        "Schema",
        "Name",
        "Type",
        "public",
        "customers",
        "orders",
        "table",
    ):
        assert expected in out_dt, out_dt

    # 2. `\d customers`: columns, formatted types, Nullable, PK & index footer.
    rc_d, out_d = server.run_psql("\\d customers", aligned=True)
    assert rc_d == 0, out_d
    assert "ERROR" not in out_d, out_d
    for expected in (
        "Column",
        "Type",
        "Nullable",
        "id",
        "integer",
        "not null",
        "name",
        "text",
        "balance",
        "numeric(10,2)",
        "joined",
        "date",
        "Indexes:",
        "customers_pkey",
        "PRIMARY KEY",
        "idx_cust_name",
        "UNIQUE",
    ):
        assert expected in out_d, out_d

    # 3. `\di`: lists secondary and primary key indexes.
    rc_di, out_di = server.run_psql("\\di", aligned=True)
    assert rc_di == 0, out_di
    assert "ERROR" not in out_di, out_di
    for expected in ("idx_orders_cust", "idx_cust_name"):
        assert expected in out_di, out_di


def test_psql_verbose_meta_commands(server: RockSqlServer) -> None:
    """Verify live `psql` verbose meta-commands (`\\d+`, `\\dt+`, `\\di+`, `\\dv+`, `\\ds+`, `\\dn+`)."""
    rc_ddl, out_ddl = server.run_psql(
        "CREATE TABLE parent_t (id INT PRIMARY KEY);\n"
        "CREATE TABLE plain_t ("
        "  id INT PRIMARY KEY,"
        "  parent_id INT REFERENCES parent_t(id),"
        "  name TEXT NOT NULL DEFAULT 'anon',"
        "  score INT CHECK (score >= 0)"
        ");\n"
        "CREATE INDEX idx_plain_name ON plain_t (name);\n"
        "CREATE TABLE col_t ("
        "  id BIGINT PRIMARY KEY,"
        "  val DOUBLE PRECISION"
        ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
        "        columnar_row_group_rows = 32768);\n"
        "CREATE VIEW v_plain AS SELECT id, name FROM plain_t;\n"
        "CREATE SEQUENCE seq_standalone START 10;\n"
        "CREATE TABLE serial_t (id SERIAL PRIMARY KEY, label TEXT);"
    )
    assert rc_ddl == 0, out_ddl

    # 1. `\d+ plain_t`: storage, compression, stats target, description, constraints.
    rc_d1, out_d1 = server.run_psql("\\d+ plain_t", aligned=True)
    assert rc_d1 == 0, out_d1
    assert "ERROR" not in out_d1, out_d1
    for expected in (
        'Table "public.plain_t"',
        "Storage",
        "Description",
        "plain_t_pkey",
        "idx_plain_name",
        "plain_t_score_check",
        "plain_t_parent_id_fkey",
        "Access method: heap",
    ):
        assert expected in out_d1, out_d1

    # 2. `\d+ col_t`: prints columnar replica `Options:` from `pg_class.reloptions`.
    rc_d2, out_d2 = server.run_psql("\\d+ col_t", aligned=True)
    assert rc_d2 == 0, out_d2
    assert "ERROR" not in out_d2, out_d2
    assert (
        "Options: columnar_mode=replica, columnar_compression=zstd, "
        "columnar_row_group_rows=32768" in out_d2
    ), out_d2

    # 3. `\d+ v_plain`, `\d+ seq_standalone`, `\d+ serial_t_id_seq`.
    rc_dv1, out_dv1 = server.run_psql("\\d+ v_plain", aligned=True)
    assert rc_dv1 == 0 and "ERROR" not in out_dv1, out_dv1
    assert 'View "public.v_plain"' in out_dv1, out_dv1

    rc_ds1, out_ds1 = server.run_psql("\\d+ seq_standalone", aligned=True)
    assert rc_ds1 == 0 and "ERROR" not in out_ds1, out_ds1
    assert 'Sequence "public.seq_standalone"' in out_ds1, out_ds1
    assert "10" in out_ds1, out_ds1

    rc_ds2, out_ds2 = server.run_psql("\\d+ serial_t_id_seq", aligned=True)
    assert rc_ds2 == 0 and "ERROR" not in out_ds2, out_ds2
    assert "Owned by: public.serial_t.id" in out_ds2, out_ds2

    # 4. List-style verbose commands: `\d+`, `\dt+`, `\di+`, `\dv+`, `\ds+`, `\dn+`.
    for cmd, must_contain in (
        ("\\d+", ("plain_t", "col_t", "v_plain", "seq_standalone", "0 bytes")),
        ("\\dt+", ("plain_t", "col_t", "0 bytes")),
        ("\\di+", ("idx_plain_name", "plain_t_pkey", "0 bytes")),
        ("\\dv+", ("v_plain", "0 bytes")),
        ("\\ds+", ("seq_standalone", "serial_t_id_seq", "0 bytes")),
        ("\\dn+", ("public", "Access privileges", "Description")),
    ):
        rc_cmd, out_cmd = server.run_psql(cmd, aligned=True)
        assert rc_cmd == 0, f"{cmd}: {out_cmd}"
        assert "ERROR" not in out_cmd, f"{cmd}: {out_cmd}"
        for expected in must_contain:
            assert expected in out_cmd, f"{cmd} missing {expected!r}: {out_cmd}"


def test_extended_query_parameterized_dml_and_bind(
    server: RockSqlServer,
) -> None:
    """Verify Extended Query DML via both `psql \\bind` and native `psycopg3`."""
    rc_seed, out_seed = server.run_psql(
        "CREATE TABLE customers ("
        "  id INT PRIMARY KEY,"
        "  name TEXT NOT NULL,"
        "  balance NUMERIC(10, 2),"
        "  joined DATE"
        ");\n"
        "INSERT INTO customers VALUES "
        "  (1, 'Alice', 100.50, '2026-01-15'),"
        "  (2, 'Bob', 25.00, '2026-02-20');"
    )
    assert rc_seed == 0, out_seed

    # 1. Parameterized SELECT and INSERT via `psql \bind` (Extended Query).
    rc_bind1, out_bind1 = server.run_psql(
        "SELECT id, name, balance FROM customers "
        "WHERE id = $1 AND balance >= $2 \\bind 1 50.00 \\g\n"
        "INSERT INTO customers VALUES ($1, $2, $3, $4) "
        "\\bind 99 'Zoe' 12.34 '2026-11-27' \\g\n"
        "SELECT id, name, balance, joined FROM customers "
        "WHERE id = $1 \\bind 99 \\g"
    )
    assert rc_bind1 == 0, out_bind1
    assert "1|Alice|100.50\n" in out_bind1, out_bind1
    assert "INSERT 0 1" in out_bind1, out_bind1
    assert "99|Zoe|12.34|2026-11-27\n" in out_bind1, out_bind1

    # 2. NULL parameter handling via `psql \bind` (`psql` sends slash tokens
    #    as text strings, so `NULLIF($n, '')` maps empty tokens to SQL NULL).
    rc_null, out_null = server.run_psql(
        "INSERT INTO customers VALUES "
        "($1, $2, NULLIF($3, '')::NUMERIC(10, 2), NULLIF($4, '')::DATE) "
        "\\bind 100 'NullRow' '' '' \\g\n"
        "SELECT id, name, balance, joined FROM customers "
        "WHERE id = $1 AND balance IS NULL \\bind 100 \\g"
    )
    assert rc_null == 0, out_null
    assert "100|NullRow||\n" in out_null, out_null

    # 3. Explicit BEGIN ... \bind ... ROLLBACK and BEGIN ... \bind ... COMMIT.
    rc_txn, out_txn = server.run_psql(
        "BEGIN;\n"
        "INSERT INTO customers VALUES ($1, $2, $3, $4) "
        "\\bind 201 'Temp' 5.00 '2026-11-27' \\g\n"
        "SELECT id, name FROM customers WHERE id = $1 \\bind 201 \\g\n"
        "ROLLBACK;\n"
        "SELECT COUNT(*) FROM customers WHERE id = $1 \\bind 201 \\g\n"
        "BEGIN;\n"
        "INSERT INTO customers VALUES ($1, $2, $3, $4) "
        "\\bind 202 'Committed' 77.77 '2026-11-27' \\g\n"
        "COMMIT;\n"
        "SELECT id, name, balance FROM customers WHERE id = $1 \\bind 202 \\g"
    )
    assert rc_txn == 0, out_txn
    assert "201|Temp\n" in out_txn, out_txn
    assert "ROLLBACK\n0\n" in out_txn, out_txn
    assert "202|Committed|77.77\n" in out_txn, out_txn

    # 4. Native `psycopg3` Extended Query parameterized SELECT / INSERT / NULL /
    #    BEGIN-ROLLBACK-COMMIT. Uses `%t` (`PyFormat.TEXT`) because RockSQL
    #    implements PG v3 text wire format (0), whereas `%s` (`PyFormat.AUTO`)
    #    picks binary format (1) for Python `int`/`bool`/`float`.
    with server.connect(autocommit=True) as conn:
        assert conn.execute(
            "SELECT id, name, balance FROM customers WHERE id = %t AND balance >= %t",
            (1, Decimal("50.00")),
        ).fetchall() == [(1, "Alice", Decimal("100.50"))]

        conn.execute(
            "INSERT INTO customers VALUES (%t, %t, %t, %t)",
            (102, "PyParam", Decimal("45.67"), dt.date(2026, 11, 28)),
        )
        assert conn.execute(
            "SELECT id, name, balance, joined FROM customers WHERE id = %t",
            (102,),
        ).fetchone() == (
            102,
            "PyParam",
            Decimal("45.67"),
            dt.date(2026, 11, 28),
        )

        # Wire-level SQL NULL (`None` -> length -1 in Bind) round-trip.
        conn.execute(
            "INSERT INTO customers VALUES (%t, %t, %t, %t)",
            (103, "PyNull", None, None),
        )
        assert conn.execute(
            "SELECT id, name, balance, joined FROM customers "
            "WHERE id = %t AND balance IS NULL",
            (103,),
        ).fetchone() == (103, "PyNull", None, None)

        # Explicit BEGIN / parameterized INSERT / ROLLBACK vs COMMIT.
        conn.execute("BEGIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        conn.execute(
            "INSERT INTO customers VALUES (%t, %t, %t, %t)",
            (301, "PyTemp", Decimal("5.00"), dt.date(2026, 11, 28)),
        )
        assert conn.execute(
            "SELECT id, name FROM customers WHERE id = %t",
            (301,),
        ).fetchone() == (301, "PyTemp")
        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute(
            "SELECT COUNT(*) FROM customers WHERE id = %t",
            (301,),
        ).fetchone() == (0,)

        conn.execute("BEGIN")
        conn.execute(
            "INSERT INTO customers VALUES (%t, %t, %t, %t)",
            (302, "PyCommitted", Decimal("88.88"), dt.date(2026, 11, 28)),
        )
        conn.execute("COMMIT")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute(
            "SELECT id, name, balance FROM customers WHERE id = %t",
            (302,),
        ).fetchone() == (302, "PyCommitted", Decimal("88.88"))

        # Passing an `int` with `%s` emits binary parameter format (1), which
        # RockSQL must reject cleanly with `0A000` (`FeatureNotSupported`)
        # without dropping the live session.
        with pytest.raises(psycopg.errors.FeatureNotSupported) as bin_exc:
            conn.execute("SELECT id FROM customers WHERE id = %s", (1,))
        assert bin_exc.value.sqlstate == "0A000"
        assert conn.execute(
            "SELECT id FROM customers WHERE id = %t", (1,)
        ).fetchone() == (1,)


def test_subqueries_ctes_and_decorrelated_explain(
    server: RockSqlServer,
) -> None:
    """Verify CTEs, derived tables, correlated/ANTI subqueries, and EXPLAIN."""
    rc_seed, out_seed = server.run_psql(
        "CREATE TABLE customers ("
        "  id INT PRIMARY KEY,"
        "  name TEXT NOT NULL,"
        "  tier TEXT"
        ");\n"
        "CREATE TABLE orders ("
        "  id INT PRIMARY KEY,"
        "  cust_id INT,"
        "  amount NUMERIC(10, 2)"
        ");\n"
        "INSERT INTO customers VALUES "
        "  (1, 'Alice', 'gold'),"
        "  (2, 'Bob', 'silver'),"
        "  (3, 'Carol', 'bronze'),"
        "  (4, 'Diana', 'gold');\n"
        "INSERT INTO orders VALUES "
        "  (10, 1, 150.00),"
        "  (11, 1, 50.00),"
        "  (12, 2, 80.00),"
        "  (13, NULL, 999.00);"
    )
    assert rc_seed == 0, out_seed

    cte_sql = (
        "WITH cust_spend AS ("
        "  SELECT c.id, c.name, c.tier, COALESCE(SUM(o.amount), 0) AS total "
        "  FROM customers c LEFT JOIN orders o ON o.cust_id = c.id "
        "  GROUP BY c.id, c.name, c.tier"
        "), "
        "vip AS ("
        "  SELECT id, name, total FROM cust_spend WHERE total >= 80.00"
        ") "
        "SELECT v1.name, v2.name, sub.cnt "
        "FROM vip v1 "
        "JOIN vip v2 ON v1.id < v2.id "
        "JOIN (SELECT COUNT(*) AS cnt FROM cust_spend WHERE total = 0) AS sub "
        "  ON true "
        "ORDER BY v1.id, v2.id"
    )

    # 1. Chained & reused WITH CTEs + derived table.
    rc_cte, out_cte = server.run_psql(f"{cte_sql};")
    assert rc_cte == 0, out_cte
    assert "Alice|Bob|2\n" in out_cte, out_cte

    # 2. Correlated scalar subquery, correlated EXISTS, and NULL-safe NOT IN.
    scalar_exists_sql = (
        "SELECT c.name, "
        "  (SELECT COALESCE(SUM(o.amount), 0) FROM orders o "
        "   WHERE o.cust_id = c.id) AS total_amt "
        "FROM customers c "
        "WHERE EXISTS (SELECT 1 FROM orders o "
        "              WHERE o.cust_id = c.id AND o.amount >= 80.00) "
        "ORDER BY c.id"
    )
    not_in_sql = (
        "SELECT COUNT(*) AS not_in_cnt FROM customers c "
        "WHERE c.id NOT IN (SELECT o.cust_id FROM orders o)"
    )

    rc_sub, out_sub = server.run_psql(f"{scalar_exists_sql};\n{not_in_sql};")
    assert rc_sub == 0, out_sub
    assert "Alice|200.00\nBob|80.00\n" in out_sub, out_sub
    # Because `orders` contains (13, NULL, 999.00), SQL 3-valued NOT IN returns 0.
    assert "\n0\n" in out_sub, out_sub

    # 3. EXPLAIN ANALYZE verifying decorrelated HashJoin [SEMI] and [ANTI].
    semi_ea_sql = (
        "EXPLAIN ANALYZE "
        "SELECT c.name FROM customers c "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
        "ORDER BY c.id"
    )
    anti_ea_sql = (
        "EXPLAIN ANALYZE "
        "SELECT c.name FROM customers c "
        "WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
        "ORDER BY c.id"
    )

    rc_exp, out_exp = server.run_psql(f"{semi_ea_sql};\n{anti_ea_sql};")
    assert rc_exp == 0, out_exp
    assert "HashJoin [SEMI]" in out_exp or "MergeJoin [SEMI]" in out_exp, out_exp
    assert "HashJoin [ANTI]" in out_exp or "MergeJoin [ANTI]" in out_exp, out_exp
    assert "actual rows=" in out_exp, out_exp

    # 4. Verify all subquery/CTE queries & plans cleanly via psycopg3.
    with server.connect(autocommit=True) as conn:
        assert conn.execute(cte_sql).fetchall() == [("Alice", "Bob", 2)]
        assert conn.execute(scalar_exists_sql).fetchall() == [
            ("Alice", Decimal("200.00")),
            ("Bob", Decimal("80.00")),
        ]
        assert conn.execute(not_in_sql).fetchone() == (0,)

        semi_plan = "\n".join(row[0] for row in conn.execute(semi_ea_sql).fetchall())
        anti_plan = "\n".join(row[0] for row in conn.execute(anti_ea_sql).fetchall())
        assert (
            "HashJoin [SEMI]" in semi_plan or "MergeJoin [SEMI]" in semi_plan
        ), semi_plan
        assert "actual rows=" in semi_plan, semi_plan
        assert "HashJoin [ANTI]" in anti_plan, anti_plan
        assert "actual rows=" in anti_plan, anti_plan


def test_parameterized_index_scans_and_limit_offset(
    server: RockSqlServer,
) -> None:
    """Verify parameterized IndexScan, EXPLAIN, LIMIT/OFFSET, and correlated inner index lookup over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE products ("
            "  id INT PRIMARY KEY,"
            "  price INT,"
            "  title TEXT"
            ")"
        )
        conn.execute("CREATE INDEX idx_price ON products (price)")
        conn.execute("CREATE TABLE empty_tbl (id INT PRIMARY KEY)")
        conn.execute("CREATE TABLE lookup_keys (id INT PRIMARY KEY, prod_id INT)")

        for i in range(1, 21):
            conn.execute(
                "INSERT INTO products VALUES (%t, %t, %t)",
                (i, i * 10, f"item_{i}"),
            )
        conn.execute(
            "INSERT INTO lookup_keys VALUES (1, 5), (2, 12), (3, NULL), (4, 999)"
        )
        conn.execute("ANALYZE products")

        # 1. EXPLAIN over extended query confirms PK IndexScan with `$1`
        #    and Limit with `$1` / `$2`.
        pk_plan = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT title FROM products WHERE id = %t", (5,)
            ).fetchall()
        )
        assert "IndexScan on products using PRIMARY" in pk_plan, pk_plan
        assert "cond=[id = $1]" in pk_plan, pk_plan

        lim_plan = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT id FROM products ORDER BY id LIMIT %t OFFSET %t",
                (3, 2),
            ).fetchall()
        )
        assert "Limit (" in lim_plan, lim_plan
        assert "limit=" in lim_plan and "$1" in lim_plan, lim_plan
        assert "offset=" in lim_plan and "$2" in lim_plan, lim_plan

        # 2. Repeated PK lookup with hit, miss, and NULL (`None`) parameter.
        assert conn.execute(
            "SELECT title FROM products WHERE id = %t", (7,)
        ).fetchall() == [("item_7",)]
        assert conn.execute(
            "SELECT title FROM products WHERE id = %t", (999,)
        ).fetchall() == []
        assert conn.execute(
            "SELECT title FROM products WHERE id = %t", (None,)
        ).fetchall() == []

        # 3. Parameterized secondary range scan + dynamic LIMIT/OFFSET slices.
        range_sql = (
            "SELECT id FROM products "
            "WHERE price >= %t AND price <= %t "
            "ORDER BY id LIMIT %t OFFSET %t"
        )
        assert conn.execute(range_sql, (50, 120, 3, 2)).fetchall() == [
            (7,),
            (8,),
            (9,),
        ]
        assert conn.execute(range_sql, (50, 120, 0, 0)).fetchall() == []
        assert conn.execute(range_sql, (50, 80, None, 1)).fetchall() == [
            (6,),
            (7,),
            (8,),
        ]
        assert conn.execute(range_sql, (50, 80, 2, None)).fetchall() == [
            (5,),
            (6,),
        ]

        # 4. Negative dynamic LIMIT/OFFSET on empty table raises DataError (22003)
        #    and leaves the live session healthy.
        with pytest.raises(psycopg.errors.DataError) as neg_lim_exc:
            conn.execute("SELECT id FROM empty_tbl LIMIT %t", (-1,))
        assert neg_lim_exc.value.sqlstate == "22003"

        with pytest.raises(psycopg.errors.DataError) as neg_off_exc:
            conn.execute("SELECT id FROM empty_tbl OFFSET %t", (-3,))
        assert neg_off_exc.value.sqlstate == "22003"

        # 5. Correlated scalar subquery hitting inner PK index lookup over wire.
        corr_rows = conn.execute(
            "SELECT k.id, (SELECT p.title FROM products p WHERE p.id = k.prod_id) "
            "FROM lookup_keys k ORDER BY k.id"
        ).fetchall()
        assert corr_rows == [
            (1, "item_5"),
            (2, "item_12"),
            (3, None),
            (4, None),
        ]


def test_aggregate_and_table_function_registries(
    server: RockSqlServer,
) -> None:
    """Verify unified AggregateFunction & TableFunction registries over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE p1_3_flags ("
            "  id INT PRIMARY KEY,"
            "  grp TEXT,"
            "  flag BOOLEAN"
            ")"
        )
        conn.execute("CREATE TABLE p1_3_empty (flag BOOLEAN)")

        conn.execute(
            "INSERT INTO p1_3_flags VALUES "
            "(1, 'all_true', true), (2, 'all_true', true), (3, 'all_true', NULL), "
            "(4, 'mixed', true), (5, 'mixed', false), (6, 'mixed', NULL), "
            "(7, 'all_false', false), (8, 'all_false', NULL), "
            "(9, 'all_null', NULL), (10, 'all_null', NULL)"
        )

        # 1. Grouped `bool_and`, `every` alias, and `bool_or` over all edge cases
        #    plus 0-row ungrouped NULL return semantics.
        grouped = conn.execute(
            "SELECT grp, bool_and(flag), every(flag), bool_or(flag) "
            "FROM p1_3_flags GROUP BY grp ORDER BY grp"
        ).fetchall()
        assert grouped == [
            ("all_false", False, False, False),
            ("all_null", None, None, None),
            ("all_true", True, True, True),
            ("mixed", False, False, True),
        ]

        empty_agg = conn.execute(
            "SELECT bool_and(flag), every(flag), bool_or(flag) FROM p1_3_empty"
        ).fetchall()
        assert empty_agg == [(None, None, None)]

        # 2. EXPLAIN formatting shows canonical aggregate names (`BOOL_AND`,
        #    `BOOL_OR`) and `FunctionScan on generate_series`.
        agg_plan = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT grp, bool_and(flag), bool_or(flag) "
                "FROM p1_3_flags GROUP BY grp"
            ).fetchall()
        )
        assert "BOOL_AND(flag)" in agg_plan, agg_plan
        assert "BOOL_OR(flag)" in agg_plan, agg_plan

        tvf_plan = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT v FROM generate_series(1, 5) AS g(v)"
            ).fetchall()
        )
        assert "FunctionScan on generate_series" in tvf_plan, tvf_plan

        # 3. Parameterized `generate_series` over extended query protocol.
        series = conn.execute(
            "SELECT v FROM generate_series(%t, %t, %t) AS g(v)",
            (1, 9, 2),
        ).fetchall()
        assert series == [(1,), (3,), (5,), (7,), (9,)]

        # 4. Unknown table function fails with 0A000 (FeatureNotSupported) and
        #    excess column aliases fail with 42601 (SyntaxError), leaving the
        #    session healthy for subsequent queries.
        with pytest.raises(psycopg.errors.FeatureNotSupported) as unknown_tvf_exc:
            conn.execute("SELECT * FROM unknown_tvf(1)")
        assert unknown_tvf_exc.value.sqlstate == "0A000"

        with pytest.raises(psycopg.errors.SyntaxError) as alias_exc:
            conn.execute("SELECT * FROM generate_series(1, 3) AS g(a, b)")
        assert alias_exc.value.sqlstate == "42601"

        assert conn.execute("SELECT 42").fetchall() == [(42,)]


def test_planner_subquery_preplanning_and_nested_explain(
    server: RockSqlServer,
) -> None:
    """Verify eager subquery pre-planning and nested InitPlan/SubPlan EXPLAIN ANALYZE over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE p1_4_outer (id INT PRIMARY KEY, ref_id INT)"
        )
        conn.execute(
            "CREATE TABLE p1_4_inner (id INT PRIMARY KEY, label TEXT)"
        )
        conn.execute(
            "CREATE TABLE p1_4_empty (id INT PRIMARY KEY, ref_id INT)"
        )
        conn.execute(
            "INSERT INTO p1_4_outer VALUES (1, 10), (2, 20), (3, NULL), (4, 99)"
        )
        conn.execute(
            "INSERT INTO p1_4_inner VALUES (10, 'ten'), (20, 'twenty')"
        )

        # 1. EXPLAIN on correlated scalar subquery (pinned to `SubPlan` via
        #    `OFFSET 0`) exposes `SCALAR(SubPlan 1)` and the inner PK
        #    `IndexScan on p1_4_inner using PRIMARY`.
        explain_corr = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT o.id, "
                "  (SELECT i.label FROM p1_4_inner i "
                "   WHERE i.id = o.ref_id OFFSET 0) "
                "FROM p1_4_outer o ORDER BY o.id"
            ).fetchall()
        )
        assert "SCALAR(SubPlan 1)" in explain_corr, explain_corr
        assert "SubPlan 1" in explain_corr, explain_corr
        assert "IndexScan on p1_4_inner using PRIMARY" in explain_corr, (
            explain_corr
        )
        assert "cond=[id = outer#ref_id]" in explain_corr, explain_corr

        # 2. EXPLAIN ANALYZE reports correlated `loops=4` and summed `actual rows=2`.
        analyze_corr = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN ANALYZE SELECT o.id, "
                "  (SELECT i.label FROM p1_4_inner i "
                "   WHERE i.id = o.ref_id OFFSET 0) "
                "FROM p1_4_outer o ORDER BY o.id"
            ).fetchall()
        )
        assert "SubPlan 1" in analyze_corr, analyze_corr
        assert "loops=4)" in analyze_corr, analyze_corr
        assert "actual rows=2 " in analyze_corr, analyze_corr

        # 3. EXPLAIN ANALYZE on constant-LHS uncorrelated `NOT IN` exposes
        #    `InitPlan 1` with `loops=1` (cached once per statement).
        analyze_init = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN ANALYZE SELECT id FROM p1_4_outer "
                "WHERE 1 NOT IN (SELECT id FROM p1_4_inner)"
            ).fetchall()
        )
        assert "InitPlan 1" in analyze_init, analyze_init
        assert "loops=1)" in analyze_init, analyze_init

        # 4. EXPLAIN ANALYZE on empty outer table reports `(never executed)`.
        analyze_empty = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN ANALYZE SELECT e.id, "
                "  (SELECT i.label FROM p1_4_inner i "
                "   WHERE i.id = e.ref_id OFFSET 0) "
                "FROM p1_4_empty e"
            ).fetchall()
        )
        assert "SubPlan 1" in analyze_empty, analyze_empty
        assert "(never executed)" in analyze_empty, analyze_empty

        # 5. Parameterized correlated subquery over extended query protocol.
        rows = conn.execute(
            "SELECT o.id, "
            "  (SELECT i.label FROM p1_4_inner i "
            "   WHERE i.id = o.ref_id AND i.id >= %t) "
            "FROM p1_4_outer o ORDER BY o.id",
            (15,),
        ).fetchall()
        assert rows == [(1, None), (2, "twenty"), (3, None), (4, None)]


def test_insert_select_and_dml_returning(server: RockSqlServer) -> None:
    """Verify INSERT... SELECT and INSERT/UPDATE/DELETE... RETURNING over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE p2_1a_src (id INT PRIMARY KEY, label TEXT)"
        )
        conn.execute(
            "CREATE TABLE p2_1a_dst (id INT PRIMARY KEY, label TEXT)"
        )
        conn.execute(
            "INSERT INTO p2_1a_src VALUES (1, 'a'), (2, 'b'), (3, 'c')"
        )

        # 1. Parameterized `INSERT ... SELECT ... RETURNING` over Extended Query.
        cur = conn.execute(
            "INSERT INTO p2_1a_dst (id, label) "
            "SELECT id, label FROM p2_1a_src WHERE id >= %t "
            "RETURNING id, label",
            (2,),
        )
        assert [col.name for col in cur.description] == ["id", "label"]
        assert cur.fetchall() == [(2, "b"), (3, "c")]
        assert cur.statusmessage == "INSERT 0 2"

        # 2. Halloween-safe self-insert `INSERT INTO dst SELECT ... FROM dst RETURNING`.
        cur_self = conn.execute(
            "INSERT INTO p2_1a_dst "
            "SELECT id + 10, label FROM p2_1a_dst "
            "RETURNING id"
        )
        assert sorted(r[0] for r in cur_self.fetchall()) == [12, 13]
        assert cur_self.statusmessage == "INSERT 0 2"

        # 3. Fast-path non-PK `UPDATE ... RETURNING`.
        cur_fast = conn.execute(
            "UPDATE p2_1a_dst SET label = label || '_fast' "
            "WHERE id = %t RETURNING id, label",
            (2,),
        )
        assert cur_fast.fetchall() == [(2, "b_fast")]
        assert cur_fast.statusmessage == "UPDATE 1"

        # 4. Slow-path PK-shifting `UPDATE ... RETURNING` with parameter.
        cur_slow = conn.execute(
            "UPDATE p2_1a_dst SET id = id + 100, label = label || '!' "
            "WHERE id < %t RETURNING id, label",
            (10,),
        )
        assert sorted(cur_slow.fetchall()) == [
            (102, "b_fast!"),
            (103, "c!"),
        ]
        assert cur_slow.statusmessage == "UPDATE 2"

        # 5. `DELETE ... RETURNING` with parameter and authentic `DELETE N` tag.
        cur_del = conn.execute(
            "DELETE FROM p2_1a_dst WHERE id > %t RETURNING id",
            (100,),
        )
        assert sorted(r[0] for r in cur_del.fetchall()) == [102, 103]
        assert cur_del.statusmessage == "DELETE 2"

        # 6. `EXPLAIN ANALYZE INSERT ... RETURNING *` renders `returning=true`
        #    and `actual rows=1`.
        ea_text = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN ANALYZE INSERT INTO p2_1a_dst VALUES (50, 'ea') "
                "RETURNING *"
            ).fetchall()
        )
        assert "Insert into p2_1a_dst (returning=true)" in ea_text, ea_text
        assert "actual rows=1" in ea_text, ea_text

        # 7. Aggregates in `RETURNING` fail cleanly with `42803` leaving the
        #    connection healthy.
        with pytest.raises(psycopg.errors.GroupingError) as grp_exc:
            conn.execute(
                "INSERT INTO p2_1a_dst VALUES (51, 'bad') RETURNING COUNT(*)"
            )
        assert grp_exc.value.sqlstate == "42803"
        assert conn.execute("SELECT 1").fetchall() == [(1,)]


def test_upsert_and_update_from_delete_using(
    server: RockSqlServer,
) -> None:
    """Verify UPSERT (ON CONFLICT), UPDATE FROM, DELETE USING, and WITH DML over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE p2_1b_users ("
            "id INT PRIMARY KEY, email TEXT, score INT)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX uq_p2_1b_email ON p2_1b_users (email)"
        )

        # 1. `ON CONFLICT DO NOTHING` (omitted arbiter) catches both PK and
        #    unique secondary index conflicts and emits authentic `INSERT 0 N`.
        cur_dn = conn.execute(
            "INSERT INTO p2_1b_users VALUES "
            "(1, 'a@x', 10), (2, 'b@x', 20), (1, 'dup@x', 99), (3, 'a@x', 88) "
            "ON CONFLICT DO NOTHING RETURNING id, email, score"
        )
        assert [col.name for col in cur_dn.description] == [
            "id",
            "email",
            "score",
        ]
        assert cur_dn.fetchall() == [(1, "a@x", 10), (2, "b@x", 20)]
        assert cur_dn.statusmessage == "INSERT 0 2"

        # 2. Parameterized `ON CONFLICT (id) DO UPDATE ... WHERE ... RETURNING`
        #    over Extended Query (`%t`): inserts id=3, updates id=1, skips id=2.
        cur_up = conn.execute(
            "INSERT INTO p2_1b_users VALUES (1, 'a@x', %t), (2, 'b@x', 1), "
            "(3, 'c@x', 30) "
            "ON CONFLICT (id) DO UPDATE "
            "SET score = p2_1b_users.score + EXCLUDED.score "
            "WHERE p2_1b_users.score < %t "
            "RETURNING id, score",
            (5, 15),
        )
        assert sorted(cur_up.fetchall()) == [(1, 15), (3, 30)]
        assert cur_up.statusmessage == "INSERT 0 2"

        # 3. `ON CONFLICT ON CONSTRAINT <unique_idx> DO UPDATE ... RETURNING`.
        cur_uq = conn.execute(
            "INSERT INTO p2_1b_users VALUES (99, 'b@x', 25) "
            "ON CONFLICT ON CONSTRAINT uq_p2_1b_email DO UPDATE "
            "SET score = EXCLUDED.score "
            "RETURNING id, email, score"
        )
        assert cur_uq.fetchall() == [(2, "b@x", 25)]
        assert cur_uq.statusmessage == "INSERT 0 1"

        # 4. `UPDATE ... FROM ... RETURNING` (with duplicate FROM row dedup and
        #    parameterized predicate) + `WITH ... UPDATE ... FROM`.
        conn.execute(
            "CREATE TABLE p2_1b_deltas (uid INT, delta INT, tag TEXT)"
        )
        conn.execute(
            "INSERT INTO p2_1b_deltas VALUES "
            "(1, 100, 'first'), (1, 999, 'dup'), (3, 50, 'boost')"
        )
        cur_uf = conn.execute(
            "UPDATE p2_1b_users AS u "
            "SET score = u.score + d.delta "
            "FROM p2_1b_deltas AS d "
            "WHERE u.id = d.uid AND d.delta >= %t "
            "RETURNING u.id, u.score, d.tag",
            (50,),
        )
        uf_rows = sorted(cur_uf.fetchall())
        assert len(uf_rows) == 2
        assert uf_rows[0][0] == 1 and uf_rows[0][1] in (115, 1014)
        assert uf_rows[1] == (3, 80, "boost")
        assert cur_uf.statusmessage == "UPDATE 2"

        # 5. Slow-path PK-shifting `UPDATE ... FROM ... RETURNING` with `WITH`
        #    CTE feeding the FROM relation.
        cur_cte_upd = conn.execute(
            "WITH shifts(old_id, new_id, note) AS ("
            "  VALUES (2, 20, 'moved')"
            ") "
            "UPDATE p2_1b_users AS u "
            "SET id = s.new_id "
            "FROM shifts AS s "
            "WHERE u.id = s.old_id "
            "RETURNING u.id, u.email, s.note"
        )
        assert cur_cte_upd.fetchall() == [(20, "b@x", "moved")]
        assert cur_cte_upd.statusmessage == "UPDATE 1"

        # 6. `DELETE ... USING ... RETURNING` with duplicate USING rows.
        conn.execute(
            "CREATE TABLE p2_1b_rm (uid INT, reason TEXT)"
        )
        conn.execute(
            "INSERT INTO p2_1b_rm VALUES (3, 'obsolete'), (3, 'dup_rm'), "
            "(20, 'archived')"
        )
        cur_du = conn.execute(
            "DELETE FROM p2_1b_users AS u "
            "USING p2_1b_rm AS r "
            "WHERE u.id = r.uid "
            "RETURNING u.id, r.reason"
        )
        du_rows = sorted(cur_du.fetchall())
        assert len(du_rows) == 2
        assert du_rows[0][0] == 3
        assert du_rows[1] == (20, "archived")
        assert cur_du.statusmessage == "DELETE 2"

        # 7. Error SQLSTATEs (`42P10` unmatched arbiter, `21000` double-affect)
        #    surface cleanly and leave the connection healthy.
        with pytest.raises(psycopg.errors.InvalidColumnReference) as arb_exc:
            conn.execute(
                "INSERT INTO p2_1b_users VALUES (10, 'z@x', 1) "
                "ON CONFLICT (score) DO NOTHING"
            )
        assert arb_exc.value.sqlstate == "42P10"

        with pytest.raises(psycopg.errors.CardinalityViolation) as card_exc:
            conn.execute(
                "INSERT INTO p2_1b_users VALUES (1, 'a@x', 1), (1, 'a@x', 2) "
                "ON CONFLICT (id) DO UPDATE SET score = EXCLUDED.score"
            )
        assert card_exc.value.sqlstate == "21000"

        assert conn.execute("SELECT id FROM p2_1b_users").fetchall() == [(1,)]


def test_sequences_defaults_check_unique(server: RockSqlServer) -> None:
    """Verify sequences, SERIAL/IDENTITY, DEFAULT, CHECK, UNIQUE, and
    live pg_catalog metadata over live PostgreSQL v3 Simple & Extended Query."""
    with server.connect(autocommit=True) as conn:
        # 1. `CREATE TABLE` with SERIAL, GENERATED ALWAYS AS IDENTITY, DEFAULT
        #    expressions, named CHECK, and inline + table-level UNIQUE.
        conn.execute(
            "CREATE TABLE p2_2a_items ("
            "  id SERIAL PRIMARY KEY,"
            "  seq_code INT GENERATED ALWAYS AS IDENTITY (START WITH 100 INCREMENT BY 10),"
            "  sku TEXT UNIQUE,"
            "  qty INT DEFAULT 5 CHECK (qty > 0),"
            "  tag TEXT DEFAULT 'std',"
            "  CONSTRAINT chk_qty_cap CHECK (qty <= 1000)"
            ")"
        )

        # 2. `INSERT ... DEFAULT VALUES RETURNING *` and `VALUES (..., DEFAULT)`.
        r1 = conn.execute(
            "INSERT INTO p2_2a_items DEFAULT VALUES "
            "RETURNING id, seq_code, sku, qty, tag"
        ).fetchall()
        assert r1 == [(1, 100, None, 5, "std")]

        r2 = conn.execute(
            "INSERT INTO p2_2a_items (sku, qty, tag) "
            "VALUES (%t, DEFAULT, %t) RETURNING id, seq_code, sku, qty, tag",
            ("sku-1", "vip"),
        ).fetchall()
        assert r2 == [(2, 110, "sku-1", 5, "vip")]

        # `OVERRIDING SYSTEM VALUE` via Extended Query.
        r3 = conn.execute(
            "INSERT INTO p2_2a_items (seq_code, sku, qty) "
            "OVERRIDING SYSTEM VALUE VALUES (%t, %t, %t) "
            "RETURNING id, seq_code, sku, qty, tag",
            (999, "sku-2", 25),
        ).fetchall()
        assert r3 == [(3, 999, "sku-2", 25, "std")]

        # `UPDATE ... SET col = DEFAULT RETURNING *`.
        r_upd = conn.execute(
            "UPDATE p2_2a_items SET qty = DEFAULT, tag = DEFAULT "
            "WHERE id = %t RETURNING qty, tag",
            (3,),
        ).fetchall()
        assert r_upd == [(5, "std")]

        # 3. `CHECK` violation (`23514`) on plain `INSERT` AND BEFORE
        #    `ON CONFLICT DO NOTHING` probing, plus `428C9` (`GeneratedAlways`).
        with pytest.raises(psycopg.errors.CheckViolation) as chk_exc:
            conn.execute(
                "INSERT INTO p2_2a_items (sku, qty) VALUES (%t, %t)",
                ("sku-bad", -1),
            )
        assert chk_exc.value.sqlstate == "23514"

        with pytest.raises(psycopg.errors.CheckViolation) as oc_chk_exc:
            conn.execute(
                "INSERT INTO p2_2a_items (id, sku, qty) VALUES (%t, %t, %t) "
                "ON CONFLICT (id) DO NOTHING",
                (1, "sku-1", 5000),
            )
        assert oc_chk_exc.value.sqlstate == "23514"

        with pytest.raises(psycopg.errors.GeneratedAlways) as gen_exc:
            conn.execute(
                "INSERT INTO p2_2a_items (seq_code, sku) VALUES (%t, %t)",
                (555, "sku-3"),
            )
        assert gen_exc.value.sqlstate == "428C9"

        # 4. Standalone `CREATE/ALTER/DROP SEQUENCE` + `nextval`/`currval`/
        #    `setval`/`lastval` + `pg_get_serial_sequence` + live `pg_attrdef`
        #    & `pg_constraint` + `pg_get_constraintdef`.
        conn.execute("CREATE SEQUENCE p2_2a_seq START WITH 50 INCREMENT BY 5")
        assert conn.execute("SELECT nextval('p2_2a_seq')").fetchone() == (50,)
        assert conn.execute("SELECT currval('p2_2a_seq')").fetchone() == (50,)
        assert conn.execute("SELECT lastval()").fetchone() == (50,)
        assert conn.execute("SELECT setval('p2_2a_seq', 80, false)").fetchone() == (80,)
        assert conn.execute("SELECT nextval('p2_2a_seq'::regclass)").fetchone() == (80,)
        conn.execute("ALTER SEQUENCE p2_2a_seq RESTART WITH 1")
        assert conn.execute("SELECT nextval('p2_2a_seq')").fetchone() == (1,)
        conn.execute("DROP SEQUENCE p2_2a_seq")

        assert conn.execute(
            "SELECT pg_get_serial_sequence('p2_2a_items', 'id')"
        ).fetchone() == ("public.p2_2a_items_id_seq",)

        cons = conn.execute(
            "SELECT c.conname, c.contype, pg_catalog.pg_get_constraintdef(c.oid) "
            "FROM pg_catalog.pg_constraint c "
            "JOIN pg_catalog.pg_class r ON r.oid = c.conrelid "
            "WHERE r.relname = 'p2_2a_items' "
            "ORDER BY c.contype, c.conname"
        ).fetchall()
        con_types = [row[1] for row in cons]
        assert con_types == ["c", "c", "p", "u"]
        assert cons[2][2] == "PRIMARY KEY (id)"
        assert cons[3][2] == "UNIQUE (sku)"

        defs = conn.execute(
            "SELECT a.attname, pg_catalog.pg_get_expr(d.adbin, d.adrelid) "
            "FROM pg_catalog.pg_attribute a "
            "JOIN pg_catalog.pg_class r ON r.oid = a.attrelid "
            "JOIN pg_catalog.pg_attrdef d "
            "  ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
            "WHERE r.relname = 'p2_2a_items' "
            "ORDER BY a.attnum"
        ).fetchall()
        assert [row[0] for row in defs] == ["id", "qty", "tag"]
        assert "nextval" in defs[0][1]
        assert defs[1][1] == "5"
        assert defs[2][1] == "'std'"

        # Connection stays completely healthy after error checks.
        assert conn.execute("SELECT COUNT(*) FROM p2_2a_items").fetchone() == (3,)


def test_alter_truncate_ctas_and_foreign_keys(
    server: RockSqlServer,
) -> None:
    """Verify ALTER TABLE, TRUNCATE, CREATE TABLE AS, FOREIGN KEY, and
    pg_constraint FK introspection over live PostgreSQL v3 wire protocol."""
    with server.connect(autocommit=True) as conn:
        # 1. `ALTER TABLE` full lifecycle + transactional rollback.
        conn.execute(
            "CREATE TABLE p2_2b_raw ("
            "  id INT PRIMARY KEY, "
            "  price INT CHECK (price > 0), "
            "  note TEXT"
            ")"
        )
        conn.execute(
            "INSERT INTO p2_2b_raw VALUES (1, 10, 'a'), (2, 20, 'b')"
        )
        conn.execute("ALTER TABLE p2_2b_raw RENAME TO p2_2b_prod")
        conn.execute("ALTER TABLE p2_2b_prod RENAME COLUMN price TO cost")
        conn.execute(
            "ALTER TABLE p2_2b_prod "
            "  ADD COLUMN qty INT DEFAULT 5 NOT NULL CHECK (qty >= 0), "
            "  ALTER COLUMN cost TYPE BIGINT USING cost * 100"
        )
        assert conn.execute(
            "SELECT id, cost, qty FROM p2_2b_prod ORDER BY id"
        ).fetchall() == [(1, 1000, 5), (2, 2000, 5)]

        conn.execute("ALTER TABLE p2_2b_prod DROP COLUMN note")
        conn.execute(
            "ALTER TABLE p2_2b_prod ADD CONSTRAINT uq_prod_cost UNIQUE (cost)"
        )
        conn.execute("ALTER TABLE p2_2b_prod DROP CONSTRAINT uq_prod_cost")

        # Transactional ALTER TABLE rollback leaves schema untouched.
        conn.execute("BEGIN")
        conn.execute("ALTER TABLE p2_2b_prod ADD COLUMN temp_col TEXT DEFAULT 'tmp'")
        assert conn.execute(
            "SELECT temp_col FROM p2_2b_prod WHERE id = 1"
        ).fetchone() == ("tmp",)
        conn.execute("ROLLBACK")
        with pytest.raises(psycopg.errors.UndefinedColumn):
            conn.execute("SELECT temp_col FROM p2_2b_prod")

        # 2. `CREATE TABLE AS` (normal, `WITH NO DATA`, `IF NOT EXISTS`) + wire
        #    `SELECT <n>` command tags.
        cur_ctas = conn.execute(
            "CREATE TABLE p2_2b_snap (pid, total) AS "
            "SELECT id, cost * qty FROM p2_2b_prod ORDER BY id"
        )
        assert cur_ctas.statusmessage == "SELECT 2"
        assert conn.execute(
            "SELECT pid, total FROM p2_2b_snap ORDER BY pid"
        ).fetchall() == [(1, 5000), (2, 10000)]

        cur_nodata = conn.execute(
            "CREATE TABLE p2_2b_empty AS SELECT * FROM p2_2b_snap WITH NO DATA"
        )
        assert cur_nodata.statusmessage == "SELECT 0"
        assert conn.execute("SELECT COUNT(*) FROM p2_2b_empty").fetchone() == (0,)

        cur_ine = conn.execute(
            "CREATE TABLE IF NOT EXISTS p2_2b_snap AS SELECT 999 AS x"
        )
        assert cur_ine.statusmessage == "SELECT 0"
        assert conn.execute("SELECT COUNT(*) FROM p2_2b_snap").fetchone() == (2,)

        # 3. `FOREIGN KEY` runtime actions (`ON DELETE CASCADE`, `SET NULL`,
        #    `SET DEFAULT`, `ON UPDATE CASCADE`, `23503`) + `TRUNCATE ...
        #    RESTART IDENTITY CASCADE` + rollback.
        conn.execute(
            "CREATE TABLE p2_2b_parent ("
            "  id SERIAL PRIMARY KEY, "
            "  label TEXT"
            ")"
        )
        conn.execute(
            "INSERT INTO p2_2b_parent (label) VALUES ('zero'), ('one'), ('two')"
        )
        conn.execute(
            "CREATE TABLE p2_2b_child_cas ("
            "  id INT PRIMARY KEY, "
            "  pid INT REFERENCES p2_2b_parent(id) ON DELETE CASCADE ON UPDATE CASCADE"
            ")"
        )
        conn.execute(
            "CREATE TABLE p2_2b_child_sn ("
            "  id INT PRIMARY KEY, "
            "  pid INT REFERENCES p2_2b_parent(id) ON DELETE SET NULL"
            ")"
        )
        conn.execute(
            "CREATE TABLE p2_2b_child_sd ("
            "  id INT PRIMARY KEY, "
            "  pid INT DEFAULT 1 REFERENCES p2_2b_parent(id) ON DELETE SET DEFAULT"
            ")"
        )

        conn.execute("INSERT INTO p2_2b_child_cas VALUES (10, 2), (20, 3)")
        conn.execute("INSERT INTO p2_2b_child_sn VALUES (10, 2)")
        conn.execute("INSERT INTO p2_2b_child_sd VALUES (10, 2)")

        # Invalid FK insert fails with `23503` (`ForeignKeyViolation`).
        with pytest.raises(psycopg.errors.ForeignKeyViolation) as fk_exc:
            conn.execute("INSERT INTO p2_2b_child_cas VALUES (99, 999)")
        assert fk_exc.value.sqlstate == "23503"

        # `ON UPDATE CASCADE` propagates parent PK change to child.
        conn.execute("UPDATE p2_2b_parent SET id = 30 WHERE id = 3")
        assert conn.execute(
            "SELECT pid FROM p2_2b_child_cas WHERE id = 20"
        ).fetchone() == (30,)

        # `DELETE` triggers `CASCADE`, `SET NULL`, and `SET DEFAULT` simultaneously!
        cur_del = conn.execute("DELETE FROM p2_2b_parent WHERE id = 2")
        assert cur_del.statusmessage == "DELETE 1"
        assert conn.execute(
            "SELECT COUNT(*) FROM p2_2b_child_cas WHERE id = 10"
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT pid FROM p2_2b_child_sn WHERE id = 10"
        ).fetchone() == (None,)
        assert conn.execute(
            "SELECT pid FROM p2_2b_child_sd WHERE id = 10"
        ).fetchone() == (1,)

        # 4. Live `pg_constraint` (`contype = 'f'`) + `pg_get_constraintdef`.
        fk_meta = conn.execute(
            "SELECT c.contype, c.confupdtype, c.confdeltype, c.confmatchtype, "
            "       pg_catalog.pg_get_constraintdef(c.oid) "
            "FROM pg_catalog.pg_constraint c "
            "JOIN pg_catalog.pg_class r ON r.oid = c.conrelid "
            "WHERE r.relname = 'p2_2b_child_cas' AND c.contype = 'f'"
        ).fetchall()
        assert len(fk_meta) == 1
        assert fk_meta[0][:4] == ("f", "c", "c", "s")
        assert fk_meta[0][4] == (
            "FOREIGN KEY (pid) REFERENCES public.p2_2b_parent(id) "
            "ON UPDATE CASCADE ON DELETE CASCADE"
        )

        # 5. `TRUNCATE ... RESTART IDENTITY CASCADE` + transactional rollback.
        with pytest.raises(psycopg.errors.FeatureNotSupported):
            conn.execute("TRUNCATE TABLE p2_2b_parent")

        conn.execute("BEGIN")
        conn.execute("TRUNCATE TABLE p2_2b_parent RESTART IDENTITY CASCADE")
        assert conn.execute("SELECT COUNT(*) FROM p2_2b_parent").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM p2_2b_child_cas").fetchone() == (0,)
        conn.execute("ROLLBACK")
        assert conn.execute("SELECT COUNT(*) FROM p2_2b_parent").fetchone() == (2,)

        conn.execute("TRUNCATE TABLE p2_2b_parent RESTART IDENTITY CASCADE")
        conn.execute("INSERT INTO p2_2b_parent (label) VALUES ('fresh')")
        assert conn.execute("SELECT id FROM p2_2b_parent").fetchone() == (1,)


def test_views_multi_schema_search_path_and_pg_catalog(
    server: RockSqlServer,
) -> None:
    """Verify multi-schema DDL, session search_path, read-only VIEWs,
    dependency enforcement, and live pg_catalog views/functions over live PG wire."""
    with server.connect(autocommit=True) as conn:
        # 1. Multi-schema lifecycle & `search_path` GUC (`SET`, `SET LOCAL`, `SHOW`, `RESET`).
        assert conn.execute("SHOW search_path").fetchone() == ('"$user", public',)
        assert conn.execute("SELECT current_schema()").fetchone() == ("public",)
        assert conn.execute("SELECT current_schemas(true)").fetchone() == (
            ["pg_catalog", "public"],
        )

        assert conn.execute("CREATE SCHEMA app").statusmessage == "CREATE SCHEMA"
        assert conn.execute("CREATE SCHEMA analytics").statusmessage == "CREATE SCHEMA"

        conn.execute("CREATE TABLE public.accounts (id INT PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO public.accounts VALUES (1, 'public_acc')")

        conn.execute("SET search_path = app, public")
        assert conn.execute("SHOW search_path").fetchone() == ("app, public",)
        assert conn.execute("SELECT current_schema()").fetchone() == ("app",)
        assert conn.execute("SELECT current_schemas(false)").fetchone() == (
            ["app", "public"],
        )

        # Unqualified CREATE TABLE / VIEW land in `app`, shadowing `public.accounts`.
        conn.execute(
            "CREATE TABLE accounts ("
            "  id INT PRIMARY KEY, "
            "  name TEXT NOT NULL, "
            "  balance INT NOT NULL, "
            "  note TEXT"
            ")"
        )
        conn.execute(
            "INSERT INTO accounts VALUES "
            "(10, 'Alice', 500, 'vip'), (20, 'Bob', 50, 'std')"
        )
        assert conn.execute(
            "CREATE VIEW vip_accounts (aid, aname, abal) AS "
            "SELECT id, name, balance FROM accounts WHERE balance >= 100"
        ).statusmessage == "CREATE VIEW"

        # Parameterized query (`%t`) through inline-expanded view + CBO PK IndexScan!
        assert conn.execute(
            "SELECT aid, aname, abal FROM vip_accounts WHERE aid = %t",
            (10,),
        ).fetchall() == [(10, "Alice", 500)]
        exp = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN SELECT aname FROM vip_accounts WHERE aid = 10"
            ).fetchall()
        )
        assert "IndexScan" in exp, exp

        # `search_path` isolation: switching to `public` still binds `app.vip_accounts`
        # to `app.accounts`, while `pg_table_is_visible` tracks live shadowing.
        assert conn.execute(
            "SELECT pg_table_is_visible('app.accounts'::regclass), "
            "       pg_table_is_visible('public.accounts'::regclass)"
        ).fetchone() == (True, False)

        conn.execute("SET search_path = analytics, public")
        assert conn.execute(
            "SELECT aid, aname FROM app.vip_accounts ORDER BY aid"
        ).fetchall() == [(10, "Alice")]
        assert conn.execute(
            "SELECT pg_table_is_visible('app.accounts'::regclass), "
            "       pg_table_is_visible('public.accounts'::regclass)"
        ).fetchone() == (False, True)

        # Nested view & `CREATE OR REPLACE VIEW` appending a column.
        conn.execute(
            "CREATE VIEW analytics.vip_names AS SELECT aname FROM app.vip_accounts"
        )
        assert conn.execute(
            "CREATE OR REPLACE VIEW app.vip_accounts (aid, aname, abal, anote) AS "
            "SELECT id, name, balance, note FROM app.accounts WHERE balance >= 100"
        ).statusmessage == "CREATE VIEW"
        assert conn.execute(
            "SELECT aid, anote FROM app.vip_accounts"
        ).fetchall() == [(10, "vip")]

        # Live `pg_catalog`: `pg_namespace`, `pg_class` (`relkind='v'`), `pg_views`,
        # and `pg_get_viewdef`.
        ns_names = [
            r[0]
            for r in conn.execute(
                "SELECT nspname FROM pg_catalog.pg_namespace ORDER BY nspname"
            ).fetchall()
        ]
        assert ns_names == ["analytics", "app", "pg_catalog", "public"]

        view_rows = conn.execute(
            "SELECT v.schemaname, v.viewname, "
            "       pg_get_viewdef(c.oid), "
            "       pg_get_viewdef(v.schemaname || '.' || v.viewname) "
            "FROM pg_catalog.pg_views v "
            "JOIN pg_catalog.pg_namespace n ON n.nspname = v.schemaname "
            "JOIN pg_catalog.pg_class c "
            "  ON c.relnamespace = n.oid AND c.relname = v.viewname AND c.relkind = 'v' "
            "ORDER BY v.schemaname, v.viewname"
        ).fetchall()
        assert [r[:2] for r in view_rows] == [
            ("analytics", "vip_names"),
            ("app", "vip_accounts"),
        ]
        assert all("SELECT" in r[2] and r[2] == r[3] for r in view_rows)

        # Read-only view DML (`0A000`), wrong object type (`42809`), and dependency
        # enforcement (`2BP01` RESTRICT vs transactional CASCADE rollback).
        with pytest.raises(psycopg.errors.FeatureNotSupported) as dml_exc:
            conn.execute("DELETE FROM app.vip_accounts WHERE aid = 10")
        assert dml_exc.value.sqlstate == "0A000"

        with pytest.raises(psycopg.errors.WrongObjectType) as wot_exc:
            conn.execute("DROP TABLE app.vip_accounts")
        assert wot_exc.value.sqlstate == "42809"

        with pytest.raises(psycopg.errors.DependentObjectsStillExist) as dep_exc:
            conn.execute("ALTER TABLE app.accounts DROP COLUMN balance")
        assert dep_exc.value.sqlstate == "2BP01"

        conn.execute("BEGIN")
        conn.execute("SET LOCAL search_path = app")
        assert conn.execute("SELECT current_schema()").fetchone() == ("app",)
        conn.execute("DROP SCHEMA app CASCADE")
        assert conn.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_views"
        ).fetchone() == (0,)
        conn.execute("ROLLBACK")
        # Both schemas & views restored cleanly on ROLLBACK; search_path restored too.
        assert conn.execute("SELECT current_schema()").fetchone() == ("analytics",)
        assert conn.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_views"
        ).fetchone() == (2,)

        # `ALTER VIEW RENAME TO` & `DROP SCHEMA CASCADE` final cleanup.
        assert conn.execute(
            "ALTER VIEW analytics.vip_names RENAME TO vip_labels"
        ).statusmessage == "ALTER VIEW"
        assert conn.execute("SELECT aname FROM analytics.vip_labels").fetchall() == [
            ("Alice",)
        ]
        assert conn.execute("DROP SCHEMA app CASCADE").statusmessage == "DROP SCHEMA"
        assert conn.execute("DROP SCHEMA analytics").statusmessage == "DROP SCHEMA"
        conn.execute("RESET search_path")
        assert conn.execute("SHOW search_path").fetchone() == ('"$user", public',)


def test_native_vector_hnsw_psql_and_psycopg(server: RockSqlServer) -> None:
    """Verify live psql (\\d+, \\di+) and psycopg3 parameterized HNSW vector search over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE vec_docs ("
            "  id INT PRIMARY KEY,"
            "  title TEXT NOT NULL,"
            "  emb VECTOR(8) NOT NULL"
            ")"
        )

        # Insert 200 deterministic unit vectors spanning the 8D sphere + 1 exact
        # target row (`id = 42`).
        import math

        rows_sql = []
        for i in range(1, 201):
            if i == 42:
                vec = "[1,0,0,0,0,0,0,0]"
            else:
                raw = [math.sin(i * (d + 1) * 1.37 + d * 0.73) for d in range(8)]
                norm = math.sqrt(sum(x * x for x in raw)) or 1.0
                vec = "[" + ",".join(f"{x / norm:.5f}" for x in raw) + "]"
            rows_sql.append(f"({i}, 'doc_{i}', '{vec}')")
        conn.execute("INSERT INTO vec_docs VALUES " + ", ".join(rows_sql))

        conn.execute(
            "CREATE INDEX idx_vec_docs_hnsw ON vec_docs USING hnsw "
            "(emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)"
        )
        conn.execute("ANALYZE vec_docs")

        # 1. Verify `psql` `\d+ vec_docs` and `\di+` display `vector(8)` & `hnsw`.
        rc_d, out_d = server.run_psql("\\d+ vec_docs", aligned=True)
        assert rc_d == 0, out_d
        assert "vector(8)" in out_d, out_d
        assert "idx_vec_docs_hnsw" in out_d, out_d
        assert "hnsw" in out_d, out_d

        rc_di, out_di = server.run_psql("\\di+", aligned=True)
        assert rc_di == 0, out_di
        assert "idx_vec_docs_hnsw" in out_di, out_di

        # 2. Verify `hnsw.*` GUC updates and `pg_catalog.rocksql_vector_indexes`.
        conn.execute("SET hnsw.ef_search = 64")
        assert conn.execute("SHOW hnsw.ef_search").fetchone() == ("64",)
        conn.execute("SET hnsw.rerank_factor = 4")
        assert conn.execute("SHOW hnsw.rerank_factor").fetchone() == ("4",)

        tel = conn.execute(
            "SELECT index_name, metric, dim, state, lag_ts, quantization, reload_count "
            "FROM pg_catalog.rocksql_vector_indexes "
            "WHERE index_name = 'idx_vec_docs_hnsw'"
        ).fetchall()
        assert tel == [("idx_vec_docs_hnsw", "cosine", 8, "READY", 0, "none", 0)]

        # 3. Verify `EXPLAIN (ANALYZE, BUFFERS)` chooses `VectorIndexScan`.
        ea = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN (ANALYZE, BUFFERS) "
                "SELECT id, title, emb <=> '[1,0,0,0,0,0,0,0]' AS dist "
                "FROM vec_docs ORDER BY dist LIMIT 5"
            ).fetchall()
        )
        assert "VectorIndexScan on vec_docs using idx_vec_docs_hnsw" in ea, ea
        assert "(vector: hnsw_visited=" in ea, ea
        assert "fallback=exact" not in ea, ea

        # 4. Verify quantized SQ8 HNSW index creation, `\d+` output, EXPLAIN
        #    `quant=sq8`, and exact float32 reranked Extended Query search.
        conn.execute("DROP INDEX idx_vec_docs_hnsw")
        conn.execute(
            "CREATE INDEX idx_vec_docs_sq8 ON vec_docs USING hnsw "
            "(emb vector_cosine_ops) "
            "WITH (m = 12, ef_construction = 48, quantization = 'sq8')"
        )
        rc_dq, out_dq = server.run_psql("\\d+ vec_docs", aligned=True)
        assert rc_dq == 0, out_dq
        assert "quantization='sq8'" in out_dq, out_dq

        tel_sq8 = conn.execute(
            "SELECT index_name, quantization, reload_count, state "
            "FROM pg_catalog.rocksql_vector_indexes "
            "WHERE index_name = 'idx_vec_docs_sq8'"
        ).fetchall()
        assert tel_sq8 == [("idx_vec_docs_sq8", "sq8", 0, "READY")]

        ea_sq8 = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN (ANALYZE) "
                "SELECT id, title, emb <=> '[1,0,0,0,0,0,0,0]' AS dist "
                "FROM vec_docs ORDER BY dist LIMIT 5"
            ).fetchall()
        )
        assert "quant=sq8" in ea_sq8, ea_sq8
        assert "fallback=exact" not in ea_sq8, ea_sq8

        # 5. Verify Extended Query parameterized vector search (`%t`).
        top = conn.execute(
            "SELECT id, title, emb <=> %t::vector AS dist "
            "FROM vec_docs ORDER BY dist LIMIT 3",
            ("[1,0,0,0,0,0,0,0]",),
        ).fetchall()
        assert len(top) == 3
        assert top[0][0] == 42
        assert top[0][1] == "doc_42"
        assert abs(top[0][2]) < 1e-6

        # 6. Cleanup.
        conn.execute("RESET hnsw.rerank_factor")
        conn.execute("DROP INDEX idx_vec_docs_sq8")
        conn.execute("DROP TABLE vec_docs")


def test_native_bm25_fulltext_and_hybrid_rrf_psql_and_psycopg(
    server: RockSqlServer,
) -> None:
    """Verify live psql (\\d+, \\di+) and psycopg3 parameterized BM25F + Hybrid RRF search."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE hybrid_docs ("
            "  id INT PRIMARY KEY,"
            "  title TEXT NOT NULL,"
            "  body TEXT NOT NULL,"
            "  emb VECTOR(8) NOT NULL"
            ")"
        )

        import math

        rows_sql = []
        for i in range(1, 201):
            raw = [math.sin(i * (d + 1) * 1.19 + d * 0.41) for d in range(8)]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vec = "[" + ",".join(f"{x / norm:.5f}" for x in raw) + "]"
            rows_sql.append(
                f"({i}, 'Archive {i}', 'ordinary baseline report {i}', '{vec}')"
            )
        conn.execute("INSERT INTO hybrid_docs VALUES " + ", ".join(rows_sql))

        conn.execute(
            "INSERT INTO hybrid_docs VALUES "
            "(1001, 'Hybrid Vector BM25 Architecture', "
            " 'RockSQL fuses SQ8 HNSW vector search with native BM25F ranking.', "
            " '[0.98,0.19,0,0,0,0,0,0]'),"
            "(1002, 'Dense Embedding Notes', "
            " 'Pure neural similarity with zero lexical overlap.', "
            " '[1,0,0,0,0,0,0,0]'),"
            "(1003, 'Hybrid Vector BM25 BM25 Lexical Guide', "
            " 'Hybrid vector bm25 fulltext inverted posting lists.', "
            " '[0,0,0,0,0,0,0,1]')"
        )

        conn.execute(
            "CREATE INDEX idx_hd_vec_sq8 ON hybrid_docs USING hnsw "
            "(emb vector_cosine_ops) "
            "WITH (m = 12, ef_construction = 48, quantization = 'sq8')"
        )
        conn.execute(
            "CREATE INDEX idx_hd_bm25f ON hybrid_docs USING bm25 (title, body) "
            "WITH (tokenizer = 'english', weights = '2.0,1.0')"
        )
        conn.execute("ANALYZE hybrid_docs")

        # 1. Verify `psql` `\d+ hybrid_docs` and `\di+` display `bm25` index metadata.
        rc_d, out_d = server.run_psql("\\d+ hybrid_docs", aligned=True)
        assert rc_d == 0, out_d
        assert "idx_hd_bm25f" in out_d, out_d
        assert "bm25" in out_d, out_d
        assert "tokenizer='english'" in out_d, out_d

        rc_di, out_di = server.run_psql("\\di+", aligned=True)
        assert rc_di == 0, out_di
        assert "idx_hd_bm25f" in out_di, out_di

        # 2. Verify `bm25.catchup_timeout_ms` GUC and `pg_catalog.rocksql_text_indexes`.
        conn.execute("SET bm25.catchup_timeout_ms = 3000")
        assert conn.execute("SHOW bm25.catchup_timeout_ms").fetchone() == ("3000",)

        tel = conn.execute(
            "SELECT index_name, tokenizer, state, lag_ts, reload_count "
            "FROM pg_catalog.rocksql_text_indexes "
            "WHERE index_name = 'idx_hd_bm25f'"
        ).fetchall()
        assert tel == [("idx_hd_bm25f", "english", "READY", 0, 0)]

        # 3. Verify Extended Query parameterized BM25F search (`%t`) & `EXPLAIN (ANALYZE)`.
        ea_bm25 = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN (ANALYZE, BUFFERS) "
                "SELECT id, ROUND(bm25_score(title, body, 'hybrid vector bm25')::numeric, 4) AS s "
                "FROM hybrid_docs "
                "WHERE bm25_match(title, body, 'hybrid vector bm25') "
                "ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC LIMIT 5"
            ).fetchall()
        )
        assert "Bm25IndexScan on hybrid_docs using idx_hd_bm25f" in ea_bm25, ea_bm25
        assert "(bm25:" in ea_bm25, ea_bm25
        assert "fallback=exact" not in ea_bm25, ea_bm25

        param_hits = conn.execute(
            "SELECT id, title, bm25_snippet(body, %t, 80, '<b>', '</b>') "
            "FROM hybrid_docs "
            "WHERE bm25_match(title, body, %t) "
            "ORDER BY bm25_score(title, body, %t) DESC LIMIT 5",
            ("hybrid vector bm25", "hybrid vector bm25", "hybrid vector bm25"),
        ).fetchall()
        hit_ids = [r[0] for r in param_hits]
        assert 1001 in hit_ids and 1003 in hit_ids, param_hits
        assert "<b>" in param_hits[0][2] and "</b>" in param_hits[0][2], param_hits

        # 4. Verify Hybrid Vector (`SQ8` HNSW) + Full-Text (`BM25F`) RRF 2-level CTE.
        hybrid_sql = (
            "WITH vec_hits AS ("
            "  SELECT id, ROW_NUMBER() OVER () AS rk "
            "  FROM ("
            "    SELECT id FROM hybrid_docs "
            "    ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 20"
            "  ) v"
            "), "
            "txt_hits AS ("
            "  SELECT id, ROW_NUMBER() OVER () AS rk "
            "  FROM ("
            "    SELECT id FROM hybrid_docs "
            "    WHERE bm25_match(title, body, 'hybrid vector bm25') "
            "    ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC LIMIT 20"
            "  ) t"
            ") "
            "SELECT d.id, d.title, rrf_score(v.rk, t.rk, 60) AS rrf "
            "FROM hybrid_docs d "
            "LEFT JOIN vec_hits v ON d.id = v.id "
            "LEFT JOIN txt_hits t ON d.id = t.id "
            "WHERE v.rk IS NOT NULL OR t.rk IS NOT NULL "
            "ORDER BY rrf DESC LIMIT 5"
        )
        ex_hybrid = "\n".join(
            row[0] for row in conn.execute("EXPLAIN " + hybrid_sql).fetchall()
        )
        assert "VectorIndexScan on hybrid_docs using idx_hd_vec_sq8" in ex_hybrid, ex_hybrid
        assert "Bm25IndexScan on hybrid_docs using idx_hd_bm25f" in ex_hybrid, ex_hybrid

        rrf_rows = conn.execute(hybrid_sql).fetchall()
        assert len(rrf_rows) >= 3
        assert rrf_rows[0][0] == 1001
        assert rrf_rows[0][2] > rrf_rows[1][2]

        # 5. Execute the full `examples/10_hybrid_search_rag.sql` demo via live
        #    `psql` with `ON_ERROR_STOP` to guarantee zero regressions in the
        #    user-facing showcase.
        from pathlib import Path

        ex_path = Path(__file__).resolve().parents[2] / "examples" / "10_hybrid_search_rag.sql"
        ex_sql = "\\set ON_ERROR_STOP on\n" + ex_path.read_text(encoding="utf-8")
        rc_ex, out_ex = server.run_psql(ex_sql, aligned=True, timeout=30.0)
        assert rc_ex == 0, out_ex
        assert "Bm25IndexScan on articles using idx_art_bm25f" in out_ex, out_ex
        assert "VectorIndexScan on articles using idx_art_vec_sq8" in out_ex, out_ex

        # 6. Cleanup.
        conn.execute("RESET bm25.catchup_timeout_ms")
        conn.execute("DROP INDEX idx_hd_bm25f")
        conn.execute("DROP INDEX idx_hd_vec_sq8")
        conn.execute("DROP TABLE hybrid_docs")


def test_native_listen_notify_async_push_psql_and_psycopg(
    server: RockSqlServer,
) -> None:
    """Verify native transactional LISTEN/NOTIFY async push via psycopg3, psql, and demo."""
    import subprocess
    import sys
    import threading
    import time
    from pathlib import Path

    # 1. Setup test table for commit-before-notify MVCC visibility verification.
    with server.connect(autocommit=True) as setup:
        setup.execute("DROP TABLE IF EXISTS e2e_notify_jobs")
        setup.execute(
            "CREATE TABLE e2e_notify_jobs (id INT PRIMARY KEY, body TEXT)"
        )

    # 2. Real-time async push to an idle psycopg3 listener WITHOUT client polling,
    #    combined with commit-before-notify MVCC row visibility & savepoint rollback.
    with (
        server.connect(autocommit=True) as listener,
        server.connect(autocommit=True) as publisher,
    ):
        pub_pid = publisher.info.backend_pid
        listener.execute("LISTEN job_events")
        assert listener.execute(
            "SELECT * FROM pg_listening_channels()"
        ).fetchall() == [("job_events",)]

        def publish_txn() -> None:
            time.sleep(0.08)
            # Rolled-back transaction must NEVER notify.
            publisher.execute("BEGIN")
            publisher.execute("NOTIFY job_events, 'must-not-deliver'")
            publisher.execute("ROLLBACK")

            # Savepoint rollback cancels inner notify, outer commit delivers
            # both the committed row and parameterized `pg_notify` payload.
            publisher.execute("BEGIN")
            publisher.execute(
                "INSERT INTO e2e_notify_jobs VALUES (101, 'committed-payload')"
            )
            publisher.execute("SAVEPOINT sp1")
            publisher.execute("NOTIFY job_events, 'rolled-back-sp'")
            publisher.execute("ROLLBACK TO SAVEPOINT sp1")
            res = publisher.execute(
                "SELECT pg_notify(%t, %t)", ("job_events", "job:101")
            ).fetchone()
            assert res == ("",)
            publisher.execute("COMMIT")

        t = threading.Thread(target=publish_txn, daemon=True)
        t.start()

        received = []
        for notif in listener.notifies(timeout=3.0, stop_after=1):
            received.append(notif)
        t.join(timeout=3.0)

        assert len(received) == 1
        assert received[0].pid == pub_pid
        assert received[0].channel == "job_events"
        assert received[0].payload == "job:101"

        # Commit-before-notify MVCC visibility: row 101 is immediately visible.
        assert listener.execute(
            "SELECT id, body FROM e2e_notify_jobs WHERE id = 101"
        ).fetchall() == [(101, "committed-payload")]

        # Live telemetry virtual catalog view `pg_catalog.rocksql_notify_stats`.
        stats = listener.execute(
            "SELECT active_channels, active_listeners, total_published, "
            "total_delivered, total_dropped "
            "FROM pg_catalog.rocksql_notify_stats"
        ).fetchone()
        assert stats is not None
        assert stats[0] >= 1  # active_channels
        assert stats[1] >= 1  # active_listeners
        assert stats[2] >= 1  # total_published
        assert stats[3] >= 1  # total_delivered
        assert stats[4] == 0  # total_dropped

        # `UNLISTEN *` removes all subscriptions cleanly.
        listener.execute("UNLISTEN *")
        assert (
            listener.execute(
                "SELECT * FROM pg_listening_channels()"
            ).fetchall()
            == []
        )

    # 3. Verify `psql` renders PostgreSQL's native `Asynchronous notification`
    #    banner when a self-notification arrives before `ReadyForQuery`.
    rc_psql, out_psql = server.run_psql(
        "LISTEN psql_ch;\nNOTIFY psql_ch, 'hello_from_psql';\n",
        aligned=True,
    )
    assert rc_psql == 0, out_psql
    assert 'Asynchronous notification "psql_ch"' in out_psql, out_psql
    assert "hello_from_psql" in out_psql, out_psql

    # 4. Run the user-facing `examples/11_listen_notify_pubsub.py` showcase live
    #    against this server to guarantee zero example regressions.
    demo_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "11_listen_notify_pubsub.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(demo_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
        ],
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"11_listen_notify_pubsub.py failed:\nSTDOUT:\n{proc.stdout}\n"
        f"STDERR:\n{proc.stderr}"
    )
    assert "ALL DEMOS PASSED" in proc.stdout, proc.stdout

    # 5. Cleanup.
    with server.connect(autocommit=True) as cleanup:
        cleanup.execute("DROP TABLE IF EXISTS e2e_notify_jobs")


def test_extended_copy_protocol_text_csv_jsonl_xlsx(
    server: RockSqlServer, tmp_path: Path
) -> None:
    """Verify live psql \\copy and psycopg3 cur.copy() for TEXT, CSV, JSONL, and XLSX."""
    import io
    import json
    import subprocess
    import sys
    import xml.etree.ElementTree as ET
    import zipfile

    with server.connect(autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS e2e_copy_items")
        conn.execute("DROP TABLE IF EXISTS e2e_copy_roundtrip")
        conn.execute(
            "CREATE TABLE e2e_copy_items ("
            "  id INT PRIMARY KEY,"
            "  name TEXT,"
            "  price NUMERIC(10, 2),"
            "  sale_date DATE,"
            "  active BOOLEAN"
            ")"
        )
        conn.execute(
            "CREATE TABLE e2e_copy_roundtrip ("
            "  id INT PRIMARY KEY,"
            "  name TEXT,"
            "  price NUMERIC(10, 2),"
            "  sale_date DATE,"
            "  active BOOLEAN"
            ")"
        )

        # 1. Server-side file COPY is disabled by default (SQLSTATE 42501).
        blocked_file = tmp_path / "blocked.csv"
        with pytest.raises(psycopg.errors.InsufficientPrivilege) as priv_exc:
            conn.execute(f"COPY e2e_copy_items TO '{blocked_file}'")
        assert priv_exc.value.sqlstate == "42501"

        # 2. psycopg3 `cur.copy()` streaming CSV IN (with HEADER + ON_ERROR 'ignore'
        #    + WHERE) and JSONL OUT.
        with conn.cursor() as cur:
            with cur.copy(
                "COPY e2e_copy_items FROM STDIN "
                "WITH (FORMAT csv, HEADER true, ON_ERROR 'ignore') "
                "WHERE price >= 10.00"
            ) as copy:
                copy.write(
                    "id,name,price,sale_date,active\n"
                    "1,Alpha,99.95,2026-06-15,true\n"
                    "bad_id,Broken,12.00,2026-06-15,true\n"
                    "2,Cheap,5.00,2026-06-16,false\n"
                    "3,\"Beta, Inc.\",250.00,2026-06-17,false\n"
                )
        assert conn.execute(
            "SELECT id, name, price::text, sale_date::text, active "
            "FROM e2e_copy_items ORDER BY id"
        ).fetchall() == [
            (1, "Alpha", "99.95", "2026-06-15", True),
            (3, "Beta, Inc.", "250.00", "2026-06-17", False),
        ]

        # JSONL export via psycopg3 `cur.copy()`.
        jsonl_chunks: list[bytes] = []
        with conn.cursor() as cur:
            with cur.copy(
                "COPY (SELECT id, name, active FROM e2e_copy_items ORDER BY id) "
                "TO STDOUT WITH (FORMAT jsonl)"
            ) as copy:
                for chunk in copy:
                    jsonl_chunks.append(bytes(chunk))
        parsed_jsonl = [
            json.loads(line)
            for line in b"".join(jsonl_chunks).decode("utf-8").splitlines()
        ]
        assert parsed_jsonl == [
            {"id": 1, "name": "Alpha", "active": True},
            {"id": 3, "name": "Beta, Inc.", "active": False},
        ]

        # 3. Binary Excel `.xlsx` COPY OUT + COPY IN via psycopg3 `cur.copy()`!
        xlsx_chunks: list[bytes] = []
        with conn.cursor() as cur:
            with cur.copy(
                "COPY (SELECT id, name, price, sale_date, active "
                "FROM e2e_copy_items ORDER BY id) "
                "TO STDOUT WITH (FORMAT xlsx, HEADER true, SHEET 'Orders')"
            ) as copy:
                for chunk in copy:
                    xlsx_chunks.append(bytes(chunk))
        xlsx_bytes = b"".join(xlsx_chunks)
        assert xlsx_bytes[:2] == b"PK"

        with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
            wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
            sheets = [
                el.attrib.get("name")
                for el in wb_xml.iter()
                if el.tag.endswith("}sheet")
            ]
            assert sheets == ["Orders"]

        with conn.cursor() as cur:
            with cur.copy(
                "COPY e2e_copy_roundtrip FROM STDIN "
                "WITH (FORMAT xlsx, HEADER true, SHEET 'Orders')"
            ) as copy:
                copy.write(xlsx_bytes)
        assert conn.execute(
            "SELECT id, name, price::text, sale_date::text, active "
            "FROM e2e_copy_roundtrip ORDER BY id"
        ).fetchall() == [
            (1, "Alpha", "99.95", "2026-06-15", True),
            (3, "Beta, Inc.", "250.00", "2026-06-17", False),
        ]

        # 4. Transactional COPY IN rollback via psycopg3.
        with server.connect(autocommit=False) as tx_conn:
            with tx_conn.cursor() as cur:
                with cur.copy(
                    "COPY e2e_copy_roundtrip FROM STDIN WITH (FORMAT csv)"
                ) as copy:
                    copy.write("99,Temp,1.00,2026-01-01,true\n")
            assert tx_conn.execute(
                "SELECT count(*) FROM e2e_copy_roundtrip"
            ).fetchone() == (3,)
            tx_conn.rollback()
        assert conn.execute(
            "SELECT count(*) FROM e2e_copy_roundtrip"
        ).fetchone() == (2,)

    # 5. Live `psql \copy` for TEXT, CSV, JSONL, AND native binary `.xlsx`!
    psql_csv = tmp_path / "psql_out.csv"
    psql_xlsx = tmp_path / "psql_out.xlsx"
    psql_script = (
        f"\\copy (SELECT id, name, price, sale_date, active FROM e2e_copy_items ORDER BY id) "
        f"TO '{psql_csv}' WITH (FORMAT csv, HEADER true)\n"
        f"\\copy (SELECT id, name, price, sale_date, active FROM e2e_copy_items ORDER BY id) "
        f"TO '{psql_xlsx}' WITH (FORMAT xlsx, HEADER true, SHEET 'PsqlSheet')\n"
        f"DELETE FROM e2e_copy_roundtrip;\n"
        f"\\copy e2e_copy_roundtrip FROM '{psql_xlsx}' "
        f"WITH (FORMAT xlsx, HEADER true, SHEET 'PsqlSheet')\n"
        f"SELECT count(*) FROM e2e_copy_roundtrip;\n"
    )
    rc_psql, out_psql = server.run_psql(psql_script, aligned=False)
    assert rc_psql == 0, out_psql
    assert psql_csv.exists() and "Beta, Inc." in psql_csv.read_text(encoding="utf-8")
    assert psql_xlsx.exists() and psql_xlsx.read_bytes()[:2] == b"PK"
    assert "COPY 2" in out_psql, out_psql
    assert "2" in out_psql.splitlines()[-1], out_psql

    # 6. Run the user-facing `examples/12_copy_csv_jsonl_excel.py` demo live.
    demo_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "12_copy_csv_jsonl_excel.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(demo_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
        ],
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"12_copy_csv_jsonl_excel.py failed:\nSTDOUT:\n{proc.stdout}\n"
        f"STDERR:\n{proc.stderr}"
    )
    assert "ALL DEMOS PASSED" in proc.stdout, proc.stdout

    # 7. Verify telemetry & clean up.
    with server.connect(autocommit=True) as cleanup:
        stats = cleanup.execute(
            "SELECT total_copy_in, total_copy_out, total_rows_imported, "
            "total_rows_exported, total_rows_skipped, active_copy_sessions "
            "FROM pg_catalog.rocksql_copy_stats"
        ).fetchone()
        assert stats is not None
        assert stats[0] >= 5
        assert stats[1] >= 5
        assert stats[4] >= 2
        assert stats[5] == 0
        cleanup.execute("DROP TABLE IF EXISTS e2e_copy_items")
        cleanup.execute("DROP TABLE IF EXISTS e2e_copy_roundtrip")


def test_native_trigram_index_like_regex_similarity_psql_and_psycopg(
    server: RockSqlServer,
) -> None:
    """Verify native USING trigram LIKE/ILIKE/regex/similarity via psycopg3 and psql demo."""
    from pathlib import Path

    with server.connect(autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS e2e_trgm_logs")
        conn.execute(
            "CREATE TABLE e2e_trgm_logs (id INT PRIMARY KEY, body TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO e2e_trgm_logs "
            "SELECT g, 'bg_worker_line_' || g::TEXT "
            "FROM generate_series(1, 300) AS g"
        )
        conn.execute(
            "INSERT INTO e2e_trgm_logs VALUES "
            "(1001, 'RockSQL Native Trigram Engine'), "
            "(1002, '配送中心：北京市海淀区中关村'), "
            "(1003, 'order_paid_2026 kernel_hook.c')"
        )
        conn.execute("ANALYZE e2e_trgm_logs")
        conn.execute(
            "CREATE INDEX idx_e2e_trgm ON e2e_trgm_logs USING trigram (body)"
        )

        # 1. Parameterized Extended Query (`%s` -> `$1`) across LIKE, CJK, and regex.
        like_rows = conn.execute(
            "SELECT id FROM e2e_trgm_logs WHERE body ILIKE %s ORDER BY id",
            ("%trigram%",),
        ).fetchall()
        assert like_rows == [(1001,)]

        cjk_rows = conn.execute(
            "SELECT id FROM e2e_trgm_logs WHERE body LIKE %s ORDER BY id",
            ("%北京%",),
        ).fetchall()
        assert cjk_rows == [(1002,)]

        rx_rows = conn.execute(
            "SELECT id FROM e2e_trgm_logs WHERE body ~ %s ORDER BY id",
            ("order_(paid|shipped)_[0-9]{4}",),
        ).fetchall()
        assert rx_rows == [(1003,)]

        # 2. Similarity filter + Top-K + `show_trgm`.
        sim_rows = conn.execute(
            "SELECT id FROM e2e_trgm_logs "
            "WHERE similarity(body, %s) >= 0.25 "
            "ORDER BY similarity(body, %s) DESC LIMIT 3",
            ("RockSQL Native Trigram", "RockSQL Native Trigram"),
        ).fetchall()
        assert len(sim_rows) >= 1 and sim_rows[0][0] == 1001

        trgms = conn.execute("SELECT show_trgm('RockSQL')").fetchone()
        assert trgms is not None and len(trgms[0]) > 0

        # 3. Verify `pg_catalog.rocksql_text_indexes.access_method` & `pg_am`.
        meta = conn.execute(
            "SELECT access_method, state FROM pg_catalog.rocksql_text_indexes "
            "WHERE index_name = 'idx_e2e_trgm'"
        ).fetchone()
        assert meta == ("trigram", "READY")

        # 4. Run the full `examples/13_trigram_like_regex_similarity.sql` demo
        #    live via `psql` with `ON_ERROR_STOP`.
        ex_path = (
            Path(__file__).resolve().parents[2]
            / "examples"
            / "13_trigram_like_regex_similarity.sql"
        )
        ex_sql = "\\set ON_ERROR_STOP on\n" + ex_path.read_text(encoding="utf-8")
        rc_ex, out_ex = server.run_psql(ex_sql, aligned=True, timeout=30.0)
        assert rc_ex == 0, out_ex
        assert "TrigramIndexScan on service_logs using idx_logs_msg_trgm" in out_ex, out_ex

        conn.execute("DROP TABLE e2e_trgm_logs")




