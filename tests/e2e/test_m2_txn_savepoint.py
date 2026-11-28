# =============================================================================
# tests/e2e/test_m2_txn_savepoint.py — M2 Transactions, Savepoints & Restart E2E
# =============================================================================
#
# Migrated from `tests/integration/psql_m2_e2e_test.cpp` (`TransactionsIndexes
# ExplainDmlVacuumAndRestart` and `PsqlSavepointsReadOnlyAndChainE2E`) and
# expanded to exercise both native `psycopg` (psycopg3) driver behavior and
# live `psql` command-tag/output compatibility:
#   1. Explicit `BEGIN`/`COMMIT`/`ROLLBACK`, unique secondary indexes, covering
#      `IndexScan` plans via `EXPLAIN`, `UPDATE`/`DELETE`, `VACUUM`, `25P02`
#      aborted-transaction recovery, and durability across `server.restart()`.
#   2. Savepoint rollback & release (`23505`, `3B001`), `READ ONLY` enforcement
#      (`25006`), `SET TRANSACTION` ordering guard (`25001`), `SET SESSION
#      CHARACTERISTICS`, and `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN` verified
#      with both `psycopg3` (`sqlstate`, `TransactionStatus`) and `psql`.
# =============================================================================

from __future__ import annotations

from collections.abc import Sequence

import psycopg
import pytest
from conftest import RockSqlServer
from psycopg.pq import TransactionStatus


def _assert_has_sequence(output: str, tokens: Sequence[str]) -> None:
    """Verify every expected token appears in `output` strictly in order."""
    pos = 0
    for token in tokens:
        found = output.find(token, pos)
        assert found != -1, (
            f"Missing token {token!r} after offset {pos} in output:\n{output}"
        )
        pos = found + len(token)


def test_transactions_indexes_explain_dml_vacuum_and_restart(
    server: RockSqlServer,
) -> None:
    """Verify transactions, unique indexes, EXPLAIN, DML, VACUUM, and restart.

    Exercises both `psql` (preserving every check from the original C++ E2E
    test) and `psycopg3` (verifying `TransactionStatus` transitions and native
    SQLSTATE error classes) across a full server stop/restart cycle on the
    same RocksDB `data_dir`.
    """
    # 1. Schema + unique index + EXPLAIN verifying covering IndexScan via psql.
    rc1, out1 = server.run_psql(
        "CREATE TABLE u (id INT PRIMARY KEY, email TEXT);\n"
        "CREATE UNIQUE INDEX idx_email ON u (email);\n"
        "EXPLAIN SELECT id FROM u WHERE email = 'a@b.com';"
    )
    assert rc1 == 0, out1
    assert "IndexScan" in out1, out1
    assert "idx_email" in out1, out1
    assert "covering=true" in out1, out1

    # 2. Explicit BEGIN / INSERT / ROLLBACK leaves 0 rows (psql + psycopg3).
    rc2, out2 = server.run_psql(
        "BEGIN;\n"
        "INSERT INTO u VALUES (1, 'a@b.com');\n"
        "ROLLBACK;\n"
        "SELECT id, email FROM u;"
    )
    assert rc2 == 0, out2
    assert "a@b.com" not in out2, out2

    with server.connect(autocommit=True) as conn:
        assert conn.info.transaction_status == TransactionStatus.IDLE
        conn.execute("BEGIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        conn.execute("INSERT INTO u VALUES (1, 'a@b.com')")
        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute("SELECT id, email FROM u").fetchall() == []

    # 3. Explicit BEGIN / INSERT / UPDATE / COMMIT persists row & index entry.
    rc3, out3 = server.run_psql(
        "BEGIN;\n"
        "INSERT INTO u VALUES (1, 'a@b.com');\n"
        "UPDATE u SET email = 'b@b.com' WHERE id = 1;\n"
        "COMMIT;\n"
        "SELECT id, email FROM u WHERE email = 'b@b.com';"
    )
    assert rc3 == 0, out3
    assert "1|b@b.com" in out3, out3

    # 4. Failed statement inside BEGIN enters aborted state ('E' / 25P02)
    #    until ROLLBACK restores healthy IDLE ('I') state.
    rc4, out4 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "BEGIN;\n"
        "SELECT missing_col FROM u;\n"
        "SELECT 1;\n"
        "ROLLBACK;\n"
        "SELECT id FROM u WHERE email = 'b@b.com';"
    )
    assert rc4 == 0, out4
    assert "25P02" in out4, out4
    assert "current transaction is aborted" in out4, out4
    assert "1\n" in out4, out4

    with server.connect(autocommit=True) as conn:
        conn.execute("BEGIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS

        with pytest.raises(psycopg.errors.UndefinedColumn) as missing_exc:
            conn.execute("SELECT missing_col FROM u")
        assert missing_exc.value.sqlstate == "42703"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        with pytest.raises(psycopg.errors.InFailedSqlTransaction) as aborted_exc:
            conn.execute("SELECT 1")
        assert aborted_exc.value.sqlstate == "25P02"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute(
            "SELECT id, email FROM u WHERE email = 'b@b.com'"
        ).fetchall() == [(1, "b@b.com")]

    # 5. DELETE + VACUUM + durable committed row for restart verification.
    rc5, out5 = server.run_psql(
        "DELETE FROM u WHERE email = 'b@b.com';\n"
        "VACUUM;\n"
        "BEGIN;\n"
        "INSERT INTO u VALUES (2, 'persisted@b.com');\n"
        "COMMIT;"
    )
    assert rc5 == 0, out5

    # 6. Restart rocksql-server against the same data_dir and verify both the
    #    unique index plan and persisted row survive across process boundaries.
    server.restart()

    rc6, out6 = server.run_psql(
        "EXPLAIN SELECT id FROM u WHERE email = 'persisted@b.com';\n"
        "SELECT id, email FROM u WHERE email = 'persisted@b.com';"
    )
    assert rc6 == 0, out6
    assert "IndexScan" in out6, out6
    assert "idx_email" in out6, out6
    assert "2|persisted@b.com" in out6, out6

    with server.connect(autocommit=True) as conn:
        plan_lines = [
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT id FROM u WHERE email = 'persisted@b.com'"
            ).fetchall()
        ]
        plan_text = "\n".join(plan_lines)
        assert "IndexScan" in plan_text, plan_text
        assert "idx_email" in plan_text, plan_text
        assert conn.execute(
            "SELECT id, email FROM u WHERE email = 'persisted@b.com'"
        ).fetchall() == [(2, "persisted@b.com")]


def test_savepoints_read_only_and_chain(server: RockSqlServer) -> None:
    """Verify savepoints, READ ONLY modes, SET TRANSACTION, and AND CHAIN.

    Covers both native `psycopg3` protocol/driver semantics (exact SQLSTATEs
    `23505`, `25006`, `25001`, `3B001`, and `conn.info.transaction_status`)
    and `psql` command tags (`SAVEPOINT`, `ROLLBACK`, `RELEASE`, `SET`,
    `COMMIT`).
    """
    # =========================================================================
    # Part A: Native `psycopg3` verification (explicit transaction control)
    # =========================================================================
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE sp_items_drv (id INT PRIMARY KEY, label TEXT NOT NULL)"
        )

        # A1. Savepoint recovery from duplicate-key violation (`23505`) plus
        #     invalid savepoint (`3B001`) handling inside an aborted txn block.
        conn.execute("BEGIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        conn.execute("INSERT INTO sp_items_drv VALUES (1, 'one')")
        conn.execute("SAVEPOINT s1")
        conn.execute("INSERT INTO sp_items_drv VALUES (90, 'discarded')")

        with pytest.raises(psycopg.errors.UniqueViolation) as dup_exc:
            conn.execute("INSERT INTO sp_items_drv VALUES (1, 'dup')")
        assert dup_exc.value.sqlstate == "23505"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        # Missing savepoint raises `3B001` and keeps the transaction aborted.
        with pytest.raises(psycopg.errors.InvalidSavepointSpecification) as bad_sp_exc:
            conn.execute("ROLLBACK TO SAVEPOINT no_such_sp")
        assert bad_sp_exc.value.sqlstate == "3B001"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        # Rolling back to valid savepoint `s1` clears the aborted state ('E' -> 'T').
        conn.execute("ROLLBACK TO SAVEPOINT s1")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        conn.execute("INSERT INTO sp_items_drv VALUES (2, 'two')")
        conn.execute("RELEASE SAVEPOINT s1")
        conn.execute("COMMIT")
        assert conn.info.transaction_status == TransactionStatus.IDLE

        assert conn.execute(
            "SELECT id, label FROM sp_items_drv ORDER BY id"
        ).fetchall() == [(1, "one"), (2, "two")]

        # RELEASE SAVEPOINT on a non-existent savepoint also raises `3B001`.
        conn.execute("BEGIN")
        with pytest.raises(psycopg.errors.InvalidSavepointSpecification) as rel_exc:
            conn.execute("RELEASE SAVEPOINT missing_rel")
        assert rel_exc.value.sqlstate == "3B001"
        assert conn.info.transaction_status == TransactionStatus.INERROR
        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE

        # A2. BEGIN READ ONLY allows reads, rejects writes with `25006`.
        conn.execute("BEGIN READ ONLY")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        assert conn.execute(
            "SELECT id, label FROM sp_items_drv ORDER BY id"
        ).fetchall() == [(1, "one"), (2, "two")]

        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction) as ro_exc:
            conn.execute("INSERT INTO sp_items_drv VALUES (99, 'ro_fail')")
        assert ro_exc.value.sqlstate == "25006"
        assert conn.info.transaction_status == TransactionStatus.INERROR
        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE

        # A3. SET TRANSACTION READ ONLY before any query enforces `25006`;
        #     calling SET TRANSACTION after a query rejects with `25001`.
        conn.execute("BEGIN")
        conn.execute("SET TRANSACTION READ ONLY")
        assert conn.execute("SELECT COUNT(*) FROM sp_items_drv").fetchone() == (2,)
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction) as ro_exc2:
            conn.execute("INSERT INTO sp_items_drv VALUES (98, 'set_txn_ro')")
        assert ro_exc2.value.sqlstate == "25006"
        assert conn.info.transaction_status == TransactionStatus.INERROR
        conn.execute("ROLLBACK")

        conn.execute("BEGIN")
        conn.execute("SELECT COUNT(*) FROM sp_items_drv")
        with pytest.raises(psycopg.errors.ActiveSqlTransaction) as active_exc:
            conn.execute("SET TRANSACTION READ ONLY")
        assert active_exc.value.sqlstate == "25001"
        assert conn.info.transaction_status == TransactionStatus.INERROR
        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE

        # A4. SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY / READ WRITE.
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction) as sess_ro:
            conn.execute("INSERT INTO sp_items_drv VALUES (97, 'sess_ro')")
        assert sess_ro.value.sqlstate == "25006"
        assert conn.info.transaction_status == TransactionStatus.IDLE

        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
        conn.execute("INSERT INTO sp_items_drv VALUES (3, 'three')")
        assert conn.execute(
            "SELECT id, label FROM sp_items_drv ORDER BY id"
        ).fetchall() == [(1, "one"), (2, "two"), (3, "three")]

        # A5. COMMIT AND CHAIN and ROLLBACK AND CHAIN inherit READ ONLY.
        conn.execute("BEGIN ISOLATION LEVEL READ COMMITTED, READ ONLY")
        conn.execute("COMMIT AND CHAIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction) as chain_ro1:
            conn.execute("INSERT INTO sp_items_drv VALUES (96, 'chain_ro_1')")
        assert chain_ro1.value.sqlstate == "25006"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        conn.execute("ROLLBACK AND CHAIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction) as chain_ro2:
            conn.execute("INSERT INTO sp_items_drv VALUES (95, 'chain_ro_2')")
        assert chain_ro2.value.sqlstate == "25006"
        conn.execute("ROLLBACK")
        assert conn.info.transaction_status == TransactionStatus.IDLE

        # A6. Write-bearing COMMIT AND CHAIN + ROLLBACK AND CHAIN:
        #     first write commits on COMMIT AND CHAIN and is visible inside the
        #     chained txn; second write is undone by ROLLBACK AND CHAIN while the
        #     first stays durable; third write commits on final COMMIT.
        conn.execute("BEGIN READ WRITE")
        conn.execute("INSERT INTO sp_items_drv VALUES (4, 'chain_w1')")
        conn.execute("COMMIT AND CHAIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        assert conn.execute(
            "SELECT id, label FROM sp_items_drv WHERE id = 4"
        ).fetchone() == (4, "chain_w1")

        conn.execute("INSERT INTO sp_items_drv VALUES (5, 'chain_w2_aborted')")
        conn.execute("ROLLBACK AND CHAIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        assert conn.execute("SELECT id FROM sp_items_drv WHERE id = 5").fetchall() == []

        conn.execute("INSERT INTO sp_items_drv VALUES (6, 'chain_w3')")
        conn.execute("COMMIT")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute(
            "SELECT id, label FROM sp_items_drv ORDER BY id"
        ).fetchall() == [
            (1, "one"),
            (2, "two"),
            (3, "three"),
            (4, "chain_w1"),
            (6, "chain_w3"),
        ]

    # =========================================================================
    # Part B: Live `psql` command-tag & output sequence parity
    # =========================================================================
    # B1. Savepoint recovery from duplicate-key violation (`23505`).
    rc1, out1 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "CREATE TABLE sp_items (id INT PRIMARY KEY, label TEXT NOT NULL);\n"
        "BEGIN;\n"
        "INSERT INTO sp_items VALUES (1, 'one');\n"
        "SAVEPOINT s1;\n"
        "INSERT INTO sp_items VALUES (90, 'discarded');\n"
        "INSERT INTO sp_items VALUES (1, 'dup');\n"
        "ROLLBACK TO SAVEPOINT s1;\n"
        "INSERT INTO sp_items VALUES (2, 'two');\n"
        "RELEASE SAVEPOINT s1;\n"
        "COMMIT;\n"
        "SELECT id, label FROM sp_items ORDER BY id;\n"
        "SELECT COUNT(*) FROM sp_items;"
    )
    assert rc1 == 0, out1
    _assert_has_sequence(
        out1,
        [
            "CREATE TABLE",
            "BEGIN",
            "INSERT 0 1",
            "SAVEPOINT",
            "INSERT 0 1",
            "23505",
            "ROLLBACK",
            "INSERT 0 1",
            "RELEASE",
            "COMMIT",
            "1|one\n2|two\n",
            "2\n",
        ],
    )
    assert "90|discarded" not in out1, out1
    assert "1|dup" not in out1, out1

    # B2. BEGIN READ ONLY -> 25006 -> ROLLBACK.
    rc2, out2 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "BEGIN READ ONLY;\n"
        "SELECT id, label FROM sp_items ORDER BY id;\n"
        "INSERT INTO sp_items VALUES (99, 'ro_fail');\n"
        "ROLLBACK;\n"
        "SELECT COUNT(*) FROM sp_items;"
    )
    assert rc2 == 0, out2
    _assert_has_sequence(
        out2,
        [
            "BEGIN",
            "1|one\n2|two\n",
            "25006",
            "cannot execute INSERT in a read-only transaction",
            "ROLLBACK",
            "2\n",
        ],
    )

    # B3. SET TRANSACTION READ ONLY emits SET and enforces 25006.
    rc3, out3 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "BEGIN;\n"
        "SET TRANSACTION READ ONLY;\n"
        "SELECT id, label FROM sp_items ORDER BY id;\n"
        "INSERT INTO sp_items VALUES (98, 'set_txn_ro');\n"
        "ROLLBACK;\n"
        "SELECT COUNT(*) FROM sp_items;"
    )
    assert rc3 == 0, out3
    _assert_has_sequence(
        out3,
        [
            "BEGIN",
            "SET",
            "1|one\n2|two\n",
            "25006",
            "cannot execute INSERT in a read-only transaction",
            "ROLLBACK",
            "2\n",
        ],
    )

    # B4. SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY / READ WRITE.
    rc4, out4 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;\n"
        "INSERT INTO sp_items VALUES (97, 'sess_ro');\n"
        "SELECT id, label FROM sp_items ORDER BY id;\n"
        "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE;\n"
        "INSERT INTO sp_items VALUES (3, 'three');\n"
        "SELECT id, label FROM sp_items ORDER BY id;"
    )
    assert rc4 == 0, out4
    _assert_has_sequence(
        out4,
        [
            "SET",
            "25006",
            "cannot execute INSERT in a read-only transaction",
            "1|one\n2|two\n",
            "SET",
            "INSERT 0 1",
            "1|one\n2|two\n3|three\n",
        ],
    )

    # B5. COMMIT AND CHAIN and ROLLBACK AND CHAIN inheriting READ ONLY.
    rc5, out5 = server.run_psql(
        "\\set VERBOSITY verbose\n"
        "BEGIN ISOLATION LEVEL READ COMMITTED, READ ONLY;\n"
        "SELECT id, label FROM sp_items ORDER BY id;\n"
        "COMMIT AND CHAIN;\n"
        "INSERT INTO sp_items VALUES (96, 'chain_ro_1');\n"
        "ROLLBACK AND CHAIN;\n"
        "SELECT id, label FROM sp_items ORDER BY id;\n"
        "INSERT INTO sp_items VALUES (95, 'chain_ro_2');\n"
        "ROLLBACK;\n"
        "SELECT COUNT(*) FROM sp_items;"
    )
    assert rc5 == 0, out5
    _assert_has_sequence(
        out5,
        [
            "BEGIN",
            "1|one\n2|two\n3|three\n",
            "COMMIT",
            "25006",
            "cannot execute INSERT in a read-only transaction",
            "ROLLBACK",
            "1|one\n2|two\n3|three\n",
            "25006",
            "cannot execute INSERT in a read-only transaction",
            "ROLLBACK",
            "3\n",
        ],
    )

    # B6. Write-bearing COMMIT AND CHAIN via psql.
    rc6, out6 = server.run_psql(
        "BEGIN READ WRITE;\n"
        "INSERT INTO sp_items VALUES (4, 'chain_w1');\n"
        "COMMIT AND CHAIN;\n"
        "SELECT id, label FROM sp_items WHERE id = 4;\n"
        "INSERT INTO sp_items VALUES (5, 'chain_w2');\n"
        "COMMIT;\n"
        "SELECT id, label FROM sp_items ORDER BY id;"
    )
    assert rc6 == 0, out6
    _assert_has_sequence(
        out6,
        [
            "BEGIN",
            "INSERT 0 1",
            "COMMIT",
            "4|chain_w1\n",
            "INSERT 0 1",
            "COMMIT",
            "1|one\n2|two\n3|three\n4|chain_w1\n5|chain_w2\n",
        ],
    )
