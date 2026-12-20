// =============================================================================
// tests/integration/partition_ddl_test.cpp — Declarative Partitioning DDL Suite
// =============================================================================
//
// End-to-end integration tests for Stage 1A declarative partitioning:
//   1. RANGE (multi-col + MINVALUE/MAXVALUE + DEFAULT), LIST (+ NULL), HASH
//      creation and direct child INSERT / UPDATE bound enforcement (`23514`)
//   2. Existing `DEFAULT` partition conflict rejects `CREATE PARTITION` and
//      `ATTACH PARTITION` (`23514`) without mutating catalog
//   3. `ATTACH PARTITION` with shifted `col_id`s (prior DROP/ADD COLUMN) +
//      parent CHECK / outgoing FK validation + cascading `ALTER TABLE parent`
//      and `CREATE INDEX ON parent`
//   4. `GENERATED ALWAYS AS IDENTITY` parent + `DETACH PARTITION` + `DROP TABLE
//      parent` leaves zero dangling `identity_seq_id` across reopen
//   5. Logical parent zero-storage invariant (`columnar_mode = 'replica'`,
//      B-Tree + BM25 sidecar cascading indexes) + cascading `DROP INDEX`,
//      `TRUNCATE TABLE parent`, and `DROP TABLE parent`
//   6. Child structural guards (`42809` / `2BP01`), `DETACH` unlinking, and
//      sidecar explicit-transaction guard (`25001`)
// =============================================================================

#include <gtest/gtest.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

extern char** environ;

namespace rocksql {
namespace {

struct PartitionTestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit PartitionTestDb(std::string_view suffix) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_part_ddl_" + std::string(suffix) + "_" +
           std::to_string(ts));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    Open();
  }

  ~PartitionTestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  void Open() {
    session.reset();
    db.reset();
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db = std::move(db_res).value();
    session = db->CreateSession();
  }

  QueryResult MustExec(std::string_view sql) {
    auto res = session->Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecStatus(std::string_view sql) {
    auto res = session->Execute(sql);
    return res.ok() ? Status::Ok() : res.status();
  }
};

TEST(PartitionDdlTest, RangeListHashCreatePartitionAndDirectBoundEnforcement) {
  PartitionTestDb t("bounds");

  // 1. Multi-column `RANGE` parent with `MINVALUE` / `MAXVALUE` and `DEFAULT`.
  t.MustExec(
      "CREATE TABLE events (ts INT NOT NULL, dev INT NOT NULL, val TEXT, "
      "PRIMARY KEY (ts, dev)) PARTITION BY RANGE (ts, dev)");
  t.MustExec(
      "CREATE TABLE events_p1 PARTITION OF events "
      "FOR VALUES FROM (MINVALUE, 0) TO (100, 50)");
  t.MustExec(
      "CREATE TABLE events_p2 PARTITION OF events "
      "FOR VALUES FROM (100, 50) TO (200, MAXVALUE)");
  t.MustExec("CREATE TABLE events_def PARTITION OF events DEFAULT");

  // Stage 1A parent direct query/DML/ANALYZE gate -> 0A000.
  EXPECT_EQ(t.ExecStatus("SELECT * FROM events").sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(t.ExecStatus("INSERT INTO events VALUES (10, 1, 'a')").sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(t.ExecStatus("ANALYZE events").sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Direct child `INSERT` / `UPDATE` bound checks.
  t.MustExec("INSERT INTO events_p1 VALUES (50, 10, 'ok1')");
  t.MustExec("INSERT INTO events_p2 VALUES (100, 50, 'ok2')");
  t.MustExec("INSERT INTO events_def VALUES (500, 1, 'def_ok')");

  // Out-of-range insert on `p1` -> `23514`.
  EXPECT_EQ(
      t.ExecStatus("INSERT INTO events_p1 VALUES (100, 50, 'oob')").sql_state(),
      SqlState::CHECK_VIOLATION);
  // Row belonging to `p1` inserted into `DEFAULT` -> `23514`!
  EXPECT_EQ(
      t.ExecStatus("INSERT INTO events_def VALUES (50, 10, 'belongs_p1')")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  // `UPDATE` moving a row out of `p1`'s bound -> `23514`.
  EXPECT_EQ(
      t.ExecStatus("UPDATE events_p1 SET ts = 150 WHERE ts = 50").sql_state(),
      SqlState::CHECK_VIOLATION);

  auto qr = t.MustExec("SELECT ts, dev, val FROM events_p1");
  ASSERT_EQ(qr.rows.size(), 1u);
  EXPECT_EQ(qr.rows[0][0].GetInt4(), 50);

  // 2. `LIST` parent with `NULL` bucket.
  t.MustExec(
      "CREATE TABLE reg (region TEXT, id INT) PARTITION BY LIST (region)");
  t.MustExec(
      "CREATE TABLE reg_us PARTITION OF reg FOR VALUES IN ('us', NULL)");
  t.MustExec("CREATE TABLE reg_def PARTITION OF reg DEFAULT");

  t.MustExec("INSERT INTO reg_us VALUES ('us', 1), (NULL, 2)");
  EXPECT_EQ(t.ExecStatus("INSERT INTO reg_us VALUES ('eu', 3)").sql_state(),
            SqlState::CHECK_VIOLATION);
  t.MustExec("INSERT INTO reg_def VALUES ('eu', 3)");
  EXPECT_EQ(t.ExecStatus("INSERT INTO reg_def VALUES (NULL, 4)").sql_state(),
            SqlState::CHECK_VIOLATION);

  // 3. `HASH` parent with 2 remainders (plus overlap rejection `42P17`).
  t.MustExec("CREATE TABLE sess (uid BIGINT) PARTITION BY HASH (uid)");
  t.MustExec(
      "CREATE TABLE sess_0 PARTITION OF sess "
      "FOR VALUES WITH (MODULUS 2, REMAINDER 0)");
  t.MustExec(
      "CREATE TABLE sess_1 PARTITION OF sess "
      "FOR VALUES WITH (MODULUS 2, REMAINDER 1)");
  EXPECT_EQ(t.ExecStatus("CREATE TABLE sess_dup PARTITION OF sess "
                         "FOR VALUES WITH (MODULUS 4, REMAINDER 0)")
                .sql_state(),
            SqlState::INVALID_OBJECT_DEFINITION);

  // Every integer routes cleanly to either `sess_0` or `sess_1`, never both!
  int inserted_0 = 0;
  int inserted_1 = 0;
  for (int i = 0; i < 8; ++i) {
    Status s0 =
        t.ExecStatus("INSERT INTO sess_0 VALUES (" + std::to_string(i) + ")");
    Status s1 =
        t.ExecStatus("INSERT INTO sess_1 VALUES (" + std::to_string(i) + ")");
    EXPECT_NE(s0.ok(), s1.ok()) << "key=" << i;
    if (s0.ok()) {
      ++inserted_0;
    } else {
      EXPECT_EQ(s0.sql_state(), SqlState::CHECK_VIOLATION);
      ++inserted_1;
    }
  }
  EXPECT_EQ(inserted_0 + inserted_1, 8);
}

TEST(PartitionDdlTest, DefaultPartitionConflictRejectsAttachAndCreate) {
  PartitionTestDb t("default_conflict");

  t.MustExec("CREATE TABLE logs (ts INT, msg TEXT) PARTITION BY RANGE (ts)");
  t.MustExec("CREATE TABLE logs_def PARTITION OF logs DEFAULT");
  t.MustExec("INSERT INTO logs_def VALUES (50, 'in_default')");

  // Creating a sibling covering `[0, 100)` MUST fail with `23514` because
  // `logs_def` already contains `ts = 50`!
  EXPECT_EQ(t.ExecStatus("CREATE TABLE logs_p1 PARTITION OF logs "
                         "FOR VALUES FROM (0) TO (100)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  EXPECT_FALSE(t.db->catalog()->GetTable("public", "logs_p1").ok());

  // Attaching a standalone table covering `[0, 100)` MUST also fail with
  // `23514`!
  t.MustExec("CREATE TABLE logs_stage (ts INT, msg TEXT)");
  t.MustExec("INSERT INTO logs_stage VALUES (25, 'staged')");
  EXPECT_EQ(t.ExecStatus("ALTER TABLE logs ATTACH PARTITION logs_stage "
                         "FOR VALUES FROM (0) TO (100)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  auto stage_after_fail = t.db->catalog()->GetTable("public", "logs_stage");
  ASSERT_TRUE(stage_after_fail.ok());
  EXPECT_FALSE(stage_after_fail.value()->IsPartitionChild());

  // Once the conflicting row is removed from `DEFAULT`, `ATTACH` succeeds!
  t.MustExec("DELETE FROM logs_def WHERE ts = 50");
  t.MustExec(
      "ALTER TABLE logs ATTACH PARTITION logs_stage "
      "FOR VALUES FROM (0) TO (100)");
  auto stage_after_ok = t.db->catalog()->GetTable("public", "logs_stage");
  ASSERT_TRUE(stage_after_ok.ok());
  EXPECT_TRUE(stage_after_ok.value()->IsPartitionChild());
}

TEST(PartitionDdlTest, AttachShiftedColIdAndAlterParent) {
  PartitionTestDb t("attach_shifted");

  // Outgoing FK target table.
  t.MustExec("CREATE TABLE tenants (tid INT PRIMARY KEY)");
  t.MustExec("INSERT INTO tenants VALUES (1), (2)");

  // Partitioned parent with CHECK, outgoing FK, and secondary index.
  t.MustExec(
      "CREATE TABLE orders (ts INT NOT NULL, tid INT NOT NULL, val TEXT, "
      "extra INT, PRIMARY KEY (ts, tid), CHECK (extra >= 0), "
      "FOREIGN KEY (tid) REFERENCES tenants (tid)) PARTITION BY RANGE (ts)");
  t.MustExec("CREATE INDEX idx_orders_val ON orders (val)");

  // Standalone table whose physical `col_id`s are shifted via prior DROP+ADD.
  t.MustExec(
      "CREATE TABLE orders_stage (ts INT NOT NULL, obsolete TEXT, "
      "tid INT NOT NULL, val TEXT, PRIMARY KEY (ts, tid))");
  t.MustExec("ALTER TABLE orders_stage DROP COLUMN obsolete");
  t.MustExec("ALTER TABLE orders_stage ADD COLUMN extra INT");
  t.MustExec("INSERT INTO orders_stage VALUES (10, 1, 'alpha', 5)");

  // Violating FK row rejects ATTACH with `23503`.
  t.MustExec("INSERT INTO orders_stage VALUES (20, 999, 'bad_fk', 1)");
  EXPECT_EQ(t.ExecStatus("ALTER TABLE orders ATTACH PARTITION orders_stage "
                         "FOR VALUES FROM (0) TO (100)")
                .sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);
  t.MustExec("DELETE FROM orders_stage WHERE tid = 999");

  // Violating CHECK row rejects ATTACH with `23514`.
  t.MustExec("INSERT INTO orders_stage VALUES (30, 2, 'bad_chk', -5)");
  EXPECT_EQ(t.ExecStatus("ALTER TABLE orders ATTACH PARTITION orders_stage "
                         "FOR VALUES FROM (0) TO (100)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  t.MustExec("DELETE FROM orders_stage WHERE extra < 0");

  // Out-of-bound row rejects ATTACH with `23514`.
  t.MustExec("INSERT INTO orders_stage VALUES (500, 2, 'oob', 1)");
  EXPECT_EQ(t.ExecStatus("ALTER TABLE orders ATTACH PARTITION orders_stage "
                         "FOR VALUES FROM (0) TO (100)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  t.MustExec("DELETE FROM orders_stage WHERE ts >= 100");

  // Clean ATTACH succeeds, links/backfills `idx_orders_val`, and marks parent
  // CHECK/FK as `is_inherited = true`!
  t.MustExec(
      "ALTER TABLE orders ATTACH PARTITION orders_stage "
      "FOR VALUES FROM (0) TO (100)");

  auto attached = t.db->catalog()->GetTable("public", "orders_stage").value();
  EXPECT_TRUE(attached->IsPartitionChild());
  ASSERT_EQ(attached->indexes.size(), 1u);
  EXPECT_NE(attached->indexes[0].parent_index_id, 0u);
  ASSERT_EQ(attached->check_constraints.size(), 1u);
  EXPECT_TRUE(attached->check_constraints[0].is_inherited);
  ASSERT_EQ(attached->foreign_keys.size(), 1u);
  EXPECT_TRUE(attached->foreign_keys[0].is_inherited);

  // Verify `ALTER TABLE parent` cascades cleanly onto the shifted-`col_id`
  // child!
  t.MustExec("ALTER TABLE orders ADD COLUMN tag TEXT DEFAULT 'v1'");
  t.MustExec("ALTER TABLE orders RENAME COLUMN val TO note");
  t.MustExec("ALTER TABLE orders ALTER COLUMN extra TYPE BIGINT");
  t.MustExec("CREATE INDEX idx_orders_note ON orders (note)");

  t.MustExec("INSERT INTO orders_stage VALUES (40, 2, 'beta', 9999999999, 'v2')");
  auto qr = t.MustExec(
      "SELECT ts, tid, note, extra, tag FROM orders_stage ORDER BY ts");
  ASSERT_EQ(qr.rows.size(), 2u);
  EXPECT_EQ(qr.rows[0][2].GetText(), "alpha");
  EXPECT_EQ(qr.rows[0][3].GetInt8(), 5);
  EXPECT_EQ(qr.rows[0][4].GetText(), "v1");
  EXPECT_EQ(qr.rows[1][2].GetText(), "beta");
  EXPECT_EQ(qr.rows[1][3].GetInt8(), 9999999999LL);
  EXPECT_EQ(qr.rows[1][4].GetText(), "v2");
}

TEST(PartitionDdlTest, IdentityDetachDropParentNoDanglingSeq) {
  PartitionTestDb t("identity_detach");

  t.MustExec(
      "CREATE TABLE items (id INT GENERATED ALWAYS AS IDENTITY, "
      "ts INT NOT NULL, PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE items_p1 PARTITION OF items FOR VALUES FROM (0) TO (100)");

  auto child_before = t.db->catalog()->GetTable("public", "items_p1").value();
  EXPECT_EQ(child_before->columns[0].identity, IdentityKind::NONE);
  EXPECT_EQ(child_before->columns[0].identity_seq_id, 0u);

  t.MustExec("INSERT INTO items_p1 VALUES (1, 10)");
  t.MustExec("ALTER TABLE items DETACH PARTITION items_p1");
  t.MustExec("DROP TABLE items");

  // Reopen database and verify detached `items_p1` survives with zero dangling
  // sequence references and accepts new rows cleanly!
  t.Open();
  EXPECT_FALSE(t.db->catalog()->GetTable("public", "items").ok());
  auto child_after = t.db->catalog()->GetTable("public", "items_p1").value();
  EXPECT_FALSE(child_after->IsPartitionChild());
  EXPECT_EQ(child_after->columns[0].identity, IdentityKind::NONE);
  EXPECT_EQ(child_after->columns[0].identity_seq_id, 0u);

  t.MustExec("INSERT INTO items_p1 VALUES (2, 500)");
  auto qr = t.MustExec("SELECT id, ts FROM items_p1 ORDER BY id");
  ASSERT_EQ(qr.rows.size(), 2u);
  EXPECT_EQ(qr.rows[1][1].GetInt4(), 500);
}

TEST(PartitionDdlTest, PartitionedParentZeroPhysicalStorageAndReplica) {
  PartitionTestDb t("zero_storage");

  t.MustExec(
      "CREATE TABLE docs (ts INT, title TEXT, body TEXT) "
      "PARTITION BY RANGE (ts) "
      "WITH (columnar_mode = 'replica', columnar_compression = 'lz4')");
  t.MustExec(
      "CREATE TABLE docs_p1 PARTITION OF docs FOR VALUES FROM (0) TO (100)");
  t.MustExec("INSERT INTO docs_p1 VALUES (10, 'hello', 'rocksql partitioning')");

  // Create both B-Tree and BM25 sidecar indexes on parent.
  t.MustExec("CREATE INDEX idx_docs_title ON docs (title)");
  t.MustExec("CREATE INDEX idx_docs_bm25 ON docs USING bm25 (body)");

  auto parent = t.db->catalog()->GetTable("public", "docs").value();
  auto child = t.db->catalog()->GetTable("public", "docs_p1").value();

  // Logical parent invariants: zero replica_id, HasReadyColumnarReplica()==false,
  // zero sidecar_artifact_id on parent indexes!
  EXPECT_TRUE(parent->IsPartitionedParent());
  ASSERT_TRUE(parent->columnar_replica.has_value());
  EXPECT_EQ(parent->columnar_replica->replica_id, 0u);
  EXPECT_FALSE(parent->HasReadyColumnarReplica());
  ASSERT_EQ(parent->indexes.size(), 2u);
  EXPECT_EQ(parent->indexes[0].sidecar_artifact_id, 0u);
  EXPECT_EQ(parent->indexes[1].sidecar_artifact_id, 0u);
  if (t.db->columnar_manager() != nullptr) {
    EXPECT_EQ(t.db->columnar_manager()->GetReplica(parent->table_id), nullptr);
  }

  // Concrete child invariants: owns real replica_id and linked child indexes!
  ASSERT_TRUE(child->columnar_replica.has_value());
  EXPECT_NE(child->columnar_replica->replica_id, 0u);
  EXPECT_TRUE(child->HasReadyColumnarReplica());
  ASSERT_EQ(child->indexes.size(), 2u);
  EXPECT_EQ(child->indexes[0].parent_index_id, parent->indexes[0].index_id);
  EXPECT_EQ(child->indexes[1].parent_index_id, parent->indexes[1].index_id);
  EXPECT_NE(child->indexes[1].sidecar_artifact_id, 0u);

  // Linked child index cannot be dropped directly (`2BP01`).
  EXPECT_EQ(t.ExecStatus("DROP INDEX " + child->indexes[0].index_name)
                .sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Dropping parent index cascades to all linked child indexes!
  t.MustExec("DROP INDEX idx_docs_title");
  auto child_after_drop = t.db->catalog()->GetTable("public", "docs_p1").value();
  ASSERT_EQ(child_after_drop->indexes.size(), 1u);

  // `TRUNCATE TABLE parent` clears all children cleanly!
  t.MustExec("TRUNCATE TABLE docs");
  auto qr = t.MustExec("SELECT COUNT(*) FROM docs_p1");
  ASSERT_EQ(qr.rows.size(), 1u);
  EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);

  // `DROP TABLE parent` drops all children atomically!
  t.MustExec("DROP TABLE docs");
  EXPECT_FALSE(t.db->catalog()->GetTable("public", "docs").ok());
  EXPECT_FALSE(t.db->catalog()->GetTable("public", "docs_p1").ok());
}

TEST(PartitionDdlTest, ChildGuardsDetachUnlinkingAndSidecarTxnBlockGuard) {
  PartitionTestDb t("guards");

  t.MustExec(
      "CREATE TABLE t_p (ts INT, doc TEXT, CONSTRAINT chk_ts CHECK (ts >= 0)) "
      "PARTITION BY RANGE (ts)");

  // Sidecar `CREATE INDEX ON parent` inside explicit txn rejects `25001` even
  // when parent has 0 children!
  t.MustExec("BEGIN");
  EXPECT_EQ(t.ExecStatus("CREATE INDEX idx_tx ON t_p USING bm25 (doc)")
                .sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  t.MustExec("ROLLBACK");

  t.MustExec(
      "CREATE TABLE t_c PARTITION OF t_p FOR VALUES FROM (0) TO (100)");

  // Child structural ALTER & inherited CHECK drop rejected (`42809`).
  EXPECT_EQ(t.ExecStatus("ALTER TABLE t_c ADD COLUMN x INT").sql_state(),
            SqlState::WRONG_OBJECT_TYPE);
  EXPECT_EQ(t.ExecStatus("ALTER TABLE t_c DROP CONSTRAINT chk_ts").sql_state(),
            SqlState::WRONG_OBJECT_TYPE);

  // Parent `ADD PRIMARY KEY` and `DROP COLUMN` on partition key rejected
  // (`0A000`).
  EXPECT_EQ(
      t.ExecStatus("ALTER TABLE t_p ADD PRIMARY KEY (ts)").sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(t.ExecStatus("ALTER TABLE t_p DROP COLUMN ts").sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // After `DETACH`, previously inherited constraint becomes independent and
  // can be dropped cleanly!
  t.MustExec("ALTER TABLE t_p DETACH PARTITION t_c");
  t.MustExec("ALTER TABLE t_c DROP CONSTRAINT chk_ts");
  t.MustExec("ALTER TABLE t_c ADD COLUMN x INT");
}

TEST(PartitionDdlTest, PgCatalogIntrospectionAcrossLifecycle) {
  PartitionTestDb t("pg_catalog");

  // 1. `pg_am` exposes both `heap` (OID 2) and `pax` (OID 3301) with
  //    `amtype = 't'`.
  {
    auto am_qr = t.MustExec(
        "SELECT oid, amname, amtype FROM pg_catalog.pg_am "
        "WHERE amtype = 't' ORDER BY oid");
    ASSERT_EQ(am_qr.rows.size(), 2u);
    EXPECT_EQ(am_qr.rows[0][0].GetInt8(), 2);
    EXPECT_EQ(am_qr.rows[0][1].GetText(), "heap");
    EXPECT_EQ(am_qr.rows[1][0].GetInt8(), 3301);
    EXPECT_EQ(am_qr.rows[1][1].GetText(), "pax");
  }

  // 2. Create partitioned parent + RANGE child + DEFAULT child + cascading
  //    index and verify `pg_class`, `pg_inherits`, and `pg_partitioned_table`.
  t.MustExec(
      "CREATE TABLE sales (ts INT NOT NULL, region TEXT NOT NULL, amt INT, "
      "PRIMARY KEY (ts, region)) PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE sales_p1 PARTITION OF sales FOR VALUES FROM (0) TO (100)");
  t.MustExec("CREATE TABLE sales_def PARTITION OF sales DEFAULT");
  t.MustExec("CREATE INDEX idx_sales_amt ON sales (amt)");

  // `pg_class`: parent has `relkind = 'p'`, `relam = 0`, `relhassubclass = true`,
  // `relispartition = false`; parent index has `relkind = 'I'`; children have
  // `relkind = 'r'`, `relam = 2`, `relispartition = true`, non-NULL `relpartbound`.
  {
    auto cls_qr = t.MustExec(
        "SELECT relname, relkind, relam, relispartition, relhassubclass, "
        "relpartbound FROM pg_catalog.pg_class "
        "WHERE relname IN ('sales', 'sales_p1', 'sales_def', 'idx_sales_amt', "
        "'sales_p1_idx_sales_amt') ORDER BY relname");
    ASSERT_EQ(cls_qr.rows.size(), 5u);

    // Row 0: `idx_sales_amt` (logical partitioned parent index)
    EXPECT_EQ(cls_qr.rows[0][0].GetText(), "idx_sales_amt");
    EXPECT_EQ(cls_qr.rows[0][1].GetText(), "I");
    EXPECT_FALSE(cls_qr.rows[0][3].GetBool());

    // Row 1: `sales` (partitioned parent)
    EXPECT_EQ(cls_qr.rows[1][0].GetText(), "sales");
    EXPECT_EQ(cls_qr.rows[1][1].GetText(), "p");
    EXPECT_EQ(cls_qr.rows[1][2].GetInt8(), 0);
    EXPECT_FALSE(cls_qr.rows[1][3].GetBool());
    EXPECT_TRUE(cls_qr.rows[1][4].GetBool());
    EXPECT_TRUE(cls_qr.rows[1][5].IsNull());

    // Row 2: `sales_def` (`DEFAULT` child)
    EXPECT_EQ(cls_qr.rows[2][0].GetText(), "sales_def");
    EXPECT_EQ(cls_qr.rows[2][1].GetText(), "r");
    EXPECT_EQ(cls_qr.rows[2][2].GetInt8(), 2);
    EXPECT_TRUE(cls_qr.rows[2][3].GetBool());
    EXPECT_EQ(cls_qr.rows[2][5].GetText(), "DEFAULT");

    // Row 3: `sales_p1` (`RANGE` child)
    EXPECT_EQ(cls_qr.rows[3][0].GetText(), "sales_p1");
    EXPECT_EQ(cls_qr.rows[3][1].GetText(), "r");
    EXPECT_TRUE(cls_qr.rows[3][3].GetBool());
    EXPECT_EQ(cls_qr.rows[3][5].GetText(), "FOR VALUES FROM (0) TO (100)");

    // Row 4: `sales_p1_idx_sales_amt` (linked child index)
    EXPECT_EQ(cls_qr.rows[4][0].GetText(), "sales_p1_idx_sales_amt");
    EXPECT_EQ(cls_qr.rows[4][1].GetText(), "i");
    EXPECT_TRUE(cls_qr.rows[4][3].GetBool());
  }

  // `pg_partitioned_table`: strategy `'r'`, 1 key col (`partattrs = '1'`),
  // `partdefid` pointing to `sales_def`'s OID!
  {
    auto pt_qr = t.MustExec(
        "SELECT c.relname, pt.partstrat, pt.partnatts, d.relname, pt.partattrs "
        "FROM pg_catalog.pg_partitioned_table pt "
        "JOIN pg_catalog.pg_class c ON c.oid = pt.partrelid "
        "JOIN pg_catalog.pg_class d ON d.oid = pt.partdefid");
    ASSERT_EQ(pt_qr.rows.size(), 1u);
    EXPECT_EQ(pt_qr.rows[0][0].GetText(), "sales");
    EXPECT_EQ(pt_qr.rows[0][1].GetText(), "r");
    EXPECT_EQ(pt_qr.rows[0][2].GetInt4(), 1);
    EXPECT_EQ(pt_qr.rows[0][3].GetText(), "sales_def");
    EXPECT_EQ(pt_qr.rows[0][4].GetText(), "1");
  }

  // `pg_inherits`: lists both child tables, their PKs, and their linked
  // secondary indexes; after `DETACH PARTITION sales_p1`, `sales_p1`'s table
  // and index inheritance rows disappear cleanly!
  {
    auto inh_before = t.MustExec(
        "SELECT c.relname, p.relname FROM pg_catalog.pg_inherits i "
        "JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid "
        "JOIN pg_catalog.pg_class p ON p.oid = i.inhparent "
        "WHERE p.relname = 'sales' ORDER BY c.relname");
    ASSERT_EQ(inh_before.rows.size(), 2u);
    EXPECT_EQ(inh_before.rows[0][0].GetText(), "sales_def");
    EXPECT_EQ(inh_before.rows[1][0].GetText(), "sales_p1");

    t.MustExec("ALTER TABLE sales DETACH PARTITION sales_p1");

    auto inh_after = t.MustExec(
        "SELECT c.relname FROM pg_catalog.pg_inherits i "
        "JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid "
        "JOIN pg_catalog.pg_class p ON p.oid = i.inhparent "
        "WHERE p.relname = 'sales'");
    ASSERT_EQ(inh_after.rows.size(), 1u);
    EXPECT_EQ(inh_after.rows[0][0].GetText(), "sales_def");
  }
}

namespace {

std::string ResolveCurrentExePath() {
#if defined(__APPLE__)
  uint32_t sz = 0;
  (void)::_NSGetExecutablePath(nullptr, &sz);
  std::string buf(sz, '\0');
  if (::_NSGetExecutablePath(buf.data(), &sz) == 0) {
    return std::string(buf.c_str());
  }
#elif defined(__linux__)
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    return std::string(buf);
  }
#endif
  return {};
}

}  // namespace

TEST(PartitionDdlTest,
     SigkillCrashRecoveryRestoresPartitionTopologyAndPgInherits) {
  constexpr const char* kEnvFlag = "ROCKSQL_PART_SIGKILL_CHILD";
  constexpr const char* kEnvDir = "ROCKSQL_PART_SIGKILL_DIR";

  if (const char* flag = std::getenv(kEnvFlag);
      flag != nullptr && std::strcmp(flag, "1") == 0) {
    const char* dir_str = std::getenv(kEnvDir);
    if (dir_str == nullptr) {
      ::_exit(91);
    }
    DbConfig cfg;
    cfg.data_dir = dir_str;
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ::_exit(92);
    }
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    const char* stmts[] = {
        "CREATE TABLE k_events (ts INT NOT NULL, id INT NOT NULL, note TEXT, "
        "PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts)",
        "CREATE TABLE k_events_p1 PARTITION OF k_events "
        "FOR VALUES FROM (0) TO (100)",
        "CREATE TABLE k_events_def PARTITION OF k_events DEFAULT",
        "CREATE INDEX idx_k_note ON k_events (note)",
        "INSERT INTO k_events_p1 VALUES (10, 1, 'persisted')",
        "INSERT INTO k_events_def VALUES (500, 2, 'default_row')",
        "CREATE TABLE k_stage (ts INT NOT NULL, id INT NOT NULL, note TEXT, "
        "PRIMARY KEY (ts, id))",
        "INSERT INTO k_stage VALUES (150, 3, 'attached_row')",
        "ALTER TABLE k_events ATTACH PARTITION k_stage "
        "FOR VALUES FROM (100) TO (200)",
    };
    for (const char* sql : stmts) {
      if (!s->Execute(sql).ok()) {
        ::_exit(93);
      }
    }
    // Real abrupt crash without closing `Database` or flushing in-memory state!
    ::raise(SIGKILL);
    ::_exit(94);
  }

  const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path crash_dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_part_sigkill_" + std::to_string(ts));
  std::error_code ec;
  std::filesystem::remove_all(crash_dir, ec);
  std::filesystem::create_directories(crash_dir, ec);

  const std::string exe_path = ResolveCurrentExePath();
  ASSERT_FALSE(exe_path.empty());

  std::vector<std::string> env_storage;
  for (char** ep = environ; ep != nullptr && *ep != nullptr; ++ep) {
    if (std::strncmp(*ep, kEnvFlag, std::strlen(kEnvFlag)) == 0 ||
        std::strncmp(*ep, kEnvDir, std::strlen(kEnvDir)) == 0) {
      continue;
    }
    env_storage.emplace_back(*ep);
  }
  env_storage.push_back(std::string(kEnvFlag) + "=1");
  env_storage.push_back(std::string(kEnvDir) + "=" + crash_dir.string());
  std::vector<char*> envp;
  envp.reserve(env_storage.size() + 1u);
  for (std::string& s : env_storage) {
    envp.push_back(s.data());
  }
  envp.push_back(nullptr);

  std::string filter_arg =
      "--gtest_filter=PartitionDdlTest."
      "SigkillCrashRecoveryRestoresPartitionTopologyAndPgInherits";
  std::string arg0 = exe_path;
  char* argv[] = {arg0.data(), filter_arg.data(), nullptr};

  const pid_t pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    ::execve(exe_path.c_str(), argv, envp.data());
    ::_exit(99);
  }

  int wstatus = 0;
  ASSERT_EQ(::waitpid(pid, &wstatus, 0), pid);
  ASSERT_TRUE(WIFSIGNALED(wstatus)) << "expected SIGKILL, wstatus=" << wstatus;
  EXPECT_EQ(WTERMSIG(wstatus), SIGKILL);

  // Reopen the crashed directory and verify complete recovery of parent,
  // children, PartitionDirectory, cascading indexes, `pg_inherits`, and
  // direct bound enforcement!
  {
    DbConfig cfg;
    cfg.data_dir = crash_dir.string();
    cfg.gc_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    auto parent = db->catalog()->GetTable("public", "k_events").value();
    EXPECT_TRUE(parent->IsPartitionedParent());
    auto dir = db->catalog()->GetPartitionDirectory(parent->table_id);
    ASSERT_NE(dir, nullptr);
    EXPECT_EQ(dir->PartitionCount(), 3u);
    EXPECT_NE(dir->default_partition_id(), 0u);

    auto inh = s->Execute(
        "SELECT c.relname FROM pg_catalog.pg_inherits i "
        "JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid "
        "JOIN pg_catalog.pg_class p ON p.oid = i.inhparent "
        "WHERE p.relname = 'k_events' ORDER BY c.relname");
    ASSERT_TRUE(inh.ok()) << inh.status().message();
    ASSERT_EQ(inh.value().back().rows.size(), 3u);
    EXPECT_EQ(inh.value().back().rows[0][0].GetText(), "k_events_def");
    EXPECT_EQ(inh.value().back().rows[1][0].GetText(), "k_events_p1");
    EXPECT_EQ(inh.value().back().rows[2][0].GetText(), "k_stage");

    // Bound checks & recovered rows work immediately after SIGKILL recovery!
    auto oob = s->Execute("INSERT INTO k_stage VALUES (50, 99, 'oob')");
    ASSERT_FALSE(oob.ok());
    EXPECT_EQ(oob.status().sql_state(), SqlState::CHECK_VIOLATION);

    auto rows = s->Execute("SELECT note FROM k_stage");
    ASSERT_TRUE(rows.ok());
    ASSERT_EQ(rows.value().back().rows.size(), 1u);
    EXPECT_EQ(rows.value().back().rows[0][0].GetText(), "attached_row");
  }

  std::filesystem::remove_all(crash_dir, ec);
}

TEST(PartitionDdlTest, ConcurrentTopologyDdlAndRepeatableReadSiblingDml) {
  PartitionTestDb t("concurrency_rr");

  t.MustExec(
      "CREATE TABLE stream_events (ts INT NOT NULL, seq INT NOT NULL, "
      "payload TEXT, PRIMARY KEY (ts, seq)) PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE stream_hot PARTITION OF stream_events "
      "FOR VALUES FROM (0) TO (1000)");
  t.MustExec("CREATE INDEX idx_stream_payload ON stream_events (payload)");

  std::atomic<bool> stop{false};
  std::atomic<int> rr_commits{0};
  std::atomic<int> spurious_40001{0};
  std::atomic<int> other_errors{0};

  // Worker 1 & 2: continuous `REPEATABLE READ` writers/readers on sibling
  // `stream_hot` (`[0, 1000)`). Because peer partition topology DDL bumps ONLY
  // `parent.topology_epoch` (never `parent.schema_epoch` or `stream_hot`'s
  // epochs) and acquires only `SHARE_UPDATE_EXCLUSIVE` on parent, these
  // transactions MUST see ZERO `40001` aborts and ZERO deadlocks!
  auto rr_worker = [&](int worker_id) {
    auto s = t.db->CreateSession();
    int seq = worker_id * 10000;
    while (!stop.load(std::memory_order_relaxed)) {
      ++seq;
      auto b = s->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ");
      if (!b.ok()) {
        other_errors.fetch_add(1);
        continue;
      }
      auto ins = s->Execute("INSERT INTO stream_hot VALUES (" +
                            std::to_string(seq % 900) + ", " +
                            std::to_string(seq) + ", 'w" +
                            std::to_string(worker_id) + "')");
      if (!ins.ok()) {
        if (ins.status().sql_state() == SqlState::SERIALIZATION_FAILURE) {
          spurious_40001.fetch_add(1);
        } else {
          other_errors.fetch_add(1);
        }
        (void)s->Execute("ROLLBACK");
        continue;
      }
      auto sel = s->Execute("SELECT COUNT(*) FROM stream_hot WHERE seq = " +
                            std::to_string(seq));
      if (!sel.ok()) {
        other_errors.fetch_add(1);
        (void)s->Execute("ROLLBACK");
        continue;
      }
      auto c = s->Execute("COMMIT");
      if (!c.ok()) {
        if (c.status().sql_state() == SqlState::SERIALIZATION_FAILURE) {
          spurious_40001.fetch_add(1);
        } else {
          other_errors.fetch_add(1);
        }
        (void)s->Execute("ROLLBACK");
        continue;
      }
      rr_commits.fetch_add(1);
    }
  };

  std::thread w1(rr_worker, 1);
  std::thread w2(rr_worker, 2);

  // Topology DDL thread: create, detach, re-attach, and drop disjoint sibling
  // partitions `[1000*k, 1000*(k+1))` while `w1`/`w2` hammer `stream_hot`.
  auto ddl_sess = t.db->CreateSession();
  for (int k = 1; k <= 8; ++k) {
    const std::string pname = "stream_p" + std::to_string(k);
    const int lo = k * 1000;
    const int hi = (k + 1) * 1000;

    auto s1 = ddl_sess->Execute("CREATE TABLE " + pname +
                                " PARTITION OF stream_events FOR VALUES FROM (" +
                                std::to_string(lo) + ") TO (" +
                                std::to_string(hi) + ")");
    EXPECT_TRUE(s1.ok()) << s1.status().message();

    auto s2 = ddl_sess->Execute(
        "ALTER TABLE stream_events DETACH PARTITION " + pname);
    EXPECT_TRUE(s2.ok()) << s2.status().message();

    auto s3 = ddl_sess->Execute(
        "ALTER TABLE stream_events ATTACH PARTITION " + pname +
        " FOR VALUES FROM (" + std::to_string(lo) + ") TO (" +
        std::to_string(hi) + ")");
    EXPECT_TRUE(s3.ok()) << s3.status().message();

    auto s4 = ddl_sess->Execute("DROP TABLE " + pname);
    EXPECT_TRUE(s4.ok()) << s4.status().message();
  }

  stop.store(true, std::memory_order_relaxed);
  w1.join();
  w2.join();

  EXPECT_GT(rr_commits.load(), 0);
  EXPECT_EQ(spurious_40001.load(), 0);
  EXPECT_EQ(other_errors.load(), 0);
}

TEST(PartitionDdlTest,
     AlterParentFullRewritePreservesZeroStorageAndIndexLinks) {
  PartitionTestDb t("alter_parent_rewrite");
  t.MustExec(
      "CREATE TABLE metrics ("
      "ts INT NOT NULL, val INT, body TEXT, PRIMARY KEY (ts)) "
      "PARTITION BY RANGE (ts) WITH (columnar_replica = on)");
  t.MustExec(
      "CREATE TABLE metrics_p1 PARTITION OF metrics "
      "FOR VALUES FROM (0) TO (100)");
  t.MustExec("INSERT INTO metrics_p1 VALUES (10, 42, 'hello partition world')");
  t.MustExec("CREATE INDEX idx_metrics_val ON metrics (val)");
  t.MustExec("CREATE INDEX idx_metrics_body ON metrics USING bm25 (body)");

  // Full-table rewrite on parent (`ALTER COLUMN val TYPE BIGINT`) AND O(1)
  // `ADD COLUMN` must BOTH keep parent `replica_id == 0`, parent
  // `sidecar_artifact_id == 0`, zero physical `ColumnarManager` replica on
  // parent, AND keep child `parent_index_id` links intact so cascading
  // `DROP INDEX` succeeds cleanly afterward!
  t.MustExec("ALTER TABLE metrics ALTER COLUMN val TYPE BIGINT");
  t.MustExec("ALTER TABLE metrics ADD COLUMN tag TEXT DEFAULT 'v1'");

  auto parent_tbl = t.db->catalog()->GetTable("public", "metrics").value();
  auto child_tbl = t.db->catalog()->GetTable("public", "metrics_p1").value();
  ASSERT_TRUE(parent_tbl->columnar_replica.has_value());
  EXPECT_EQ(parent_tbl->columnar_replica->replica_id, 0u);
  EXPECT_EQ(t.db->columnar_manager()->GetReplica(parent_tbl->table_id),
            nullptr);
  ASSERT_TRUE(child_tbl->columnar_replica.has_value());
  EXPECT_GT(child_tbl->columnar_replica->replica_id, 0u);

  ASSERT_EQ(parent_tbl->indexes.size(), 2u);
  ASSERT_EQ(child_tbl->indexes.size(), 2u);
  for (const IndexCatalogEntry& pidx : parent_tbl->indexes) {
    EXPECT_EQ(pidx.sidecar_artifact_id, 0u);
    bool linked = false;
    for (const IndexCatalogEntry& cidx : child_tbl->indexes) {
      if (cidx.parent_index_id == pidx.index_id) {
        linked = true;
        break;
      }
    }
    EXPECT_TRUE(linked) << "missing linked child index for " << pidx.index_name;
  }

  // Cascading `DROP INDEX` on parent must drop both parent & child indexes.
  t.MustExec("DROP INDEX idx_metrics_val");
  t.MustExec("DROP INDEX idx_metrics_body");
  child_tbl = t.db->catalog()->GetTable("public", "metrics_p1").value();
  EXPECT_TRUE(child_tbl->indexes.empty());

  auto qr = t.MustExec("SELECT ts, val, tag FROM metrics_p1");
  ASSERT_EQ(qr.rows.size(), 1u);
  EXPECT_EQ(qr.rows[0][1].GetInt8(), 42);
  EXPECT_EQ(qr.rows[0][2].GetText(), "v1");
}

TEST(PartitionDdlTest,
     AlterParentAddColumnIdentitySerialAndConstraintDropCascade) {
  PartitionTestDb t("alter_parent_add_col_constraints");
  t.MustExec(
      "CREATE TABLE orders (ts INT NOT NULL, amt INT, PRIMARY KEY (ts)) "
      "PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE orders_p1 PARTITION OF orders "
      "FOR VALUES FROM (0) TO (100)");
  t.MustExec("INSERT INTO orders_p1 VALUES (10, 50), (20, 60)");

  // Inline `PRIMARY KEY` and `UNIQUE` on `ADD COLUMN` must reject (`0A000`).
  EXPECT_EQ(
      t.ExecStatus("ALTER TABLE orders ADD COLUMN bad_pk INT PRIMARY KEY")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      t.ExecStatus("ALTER TABLE orders ADD COLUMN bad_uq INT UNIQUE")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);

  // `ADD COLUMN ... GENERATED ALWAYS AS IDENTITY`: parent owns the sequence,
  // existing child rows are backfilled from parent's sequence, and child
  // keeps `identity == NONE` & `identity_seq_id == 0` (PG-exact)!
  t.MustExec(
      "ALTER TABLE orders ADD COLUMN id INT GENERATED ALWAYS AS IDENTITY");
  auto parent_tbl = t.db->catalog()->GetTable("public", "orders").value();
  auto child_tbl = t.db->catalog()->GetTable("public", "orders_p1").value();
  const auto p_id_idx = parent_tbl->FindColumnIndex("id");
  const auto c_id_idx = child_tbl->FindColumnIndex("id");
  ASSERT_TRUE(p_id_idx.has_value());
  ASSERT_TRUE(c_id_idx.has_value());
  EXPECT_EQ(parent_tbl->columns[*p_id_idx].identity, IdentityKind::ALWAYS);
  EXPECT_GT(parent_tbl->columns[*p_id_idx].identity_seq_id, 0u);
  EXPECT_EQ(child_tbl->columns[*c_id_idx].identity, IdentityKind::NONE);
  EXPECT_EQ(child_tbl->columns[*c_id_idx].identity_seq_id, 0u);
  EXPECT_FALSE(child_tbl->columns[*c_id_idx].nullable);

  auto id_qr = t.MustExec("SELECT ts, id FROM orders_p1 ORDER BY ts");
  ASSERT_EQ(id_qr.rows.size(), 2u);
  EXPECT_EQ(id_qr.rows[0][1].GetInt4(), 1);
  EXPECT_EQ(id_qr.rows[1][1].GetInt4(), 2);

  // `ADD COLUMN ... SERIAL`: child shares parent's sequence (no duplicate
  // per-child sequence created).
  t.MustExec("ALTER TABLE orders ADD COLUMN seq_no SERIAL");
  EXPECT_TRUE(
      t.db->catalog()->ListOwnedSequences(child_tbl->table_id).empty());

  // Unnamed `ADD CHECK` and `ATTACH` with standalone unique index both drop
  // cleanly via parent `ALTER TABLE ... DROP CONSTRAINT`!
  t.MustExec("ALTER TABLE orders ADD CHECK (amt > 0)");
  t.MustExec("ALTER TABLE orders DROP CONSTRAINT orders_check");

  t.MustExec(
      "ALTER TABLE orders ADD CONSTRAINT uq_orders_ts_amt UNIQUE (ts, amt)");
  t.MustExec(
      "CREATE TABLE orders_stage ("
      "ts INT NOT NULL, amt INT, id INT NOT NULL, seq_no INT NOT NULL, "
      "PRIMARY KEY (ts))");
  t.MustExec(
      "CREATE UNIQUE INDEX idx_stage_ts_amt ON orders_stage (ts, amt)");
  t.MustExec(
      "ALTER TABLE orders ATTACH PARTITION orders_stage "
      "FOR VALUES FROM (100) TO (200)");
  t.MustExec("ALTER TABLE orders DROP CONSTRAINT uq_orders_ts_amt");
  auto stage_tbl = t.db->catalog()->GetTable("public", "orders_stage").value();
  EXPECT_TRUE(stage_tbl->indexes.empty());
}

TEST(PartitionDdlTest, CreatePartitionIfNotExistsIsIdempotent) {
  PartitionTestDb t("create_if_not_exists");
  t.MustExec(
      "CREATE TABLE logs (ts INT NOT NULL, PRIMARY KEY (ts)) "
      "PARTITION BY RANGE (ts)");
  t.MustExec(
      "CREATE TABLE IF NOT EXISTS logs_p1 PARTITION OF logs "
      "FOR VALUES FROM (0) TO (100)");
  // Re-running with `IF NOT EXISTS` must succeed as a no-op (not fail 42P17).
  t.MustExec(
      "CREATE TABLE IF NOT EXISTS logs_p1 PARTITION OF logs "
      "FOR VALUES FROM (0) TO (100)");
  auto qr = t.MustExec("SELECT COUNT(*) FROM logs_p1");
  ASSERT_EQ(qr.rows.size(), 1u);
  EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);
}

TEST(PartitionDdlTest, DefaultPartitionFencesStaleRepeatableReadWriter) {
  PartitionTestDb t("default_rr_fence");
  t.MustExec(
      "CREATE TABLE ev (ts INT NOT NULL, PRIMARY KEY (ts)) "
      "PARTITION BY RANGE (ts)");
  t.MustExec("CREATE TABLE ev_p1 PARTITION OF ev FOR VALUES FROM (0) TO (100)");
  t.MustExec("CREATE TABLE ev_def PARTITION OF ev DEFAULT");

  auto s_rr = t.db->CreateSession();
  auto s_ddl = t.db->CreateSession();

  // Pin a `REPEATABLE READ` snapshot before `[100, 200)` exists.
  ASSERT_TRUE(s_rr->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  ASSERT_TRUE(s_rr->Execute("SELECT COUNT(*) FROM ev_def").ok());

  // Concurrent DDL creates `[100, 200)` (bumping `ev_def.schema_epoch`).
  ASSERT_TRUE(s_ddl
                  ->Execute("CREATE TABLE ev_p2 PARTITION OF ev "
                            "FOR VALUES FROM (100) TO (200)")
                  .ok());

  // Stale RR writer attempting to insert `150` into `ev_def` must abort with
  // `40001 SERIALIZATION_FAILURE` rather than sneaking a violating row into
  // `DEFAULT`!
  auto ins = s_rr->Execute("INSERT INTO ev_def VALUES (150)");
  ASSERT_FALSE(ins.ok());
  EXPECT_EQ(ins.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(s_rr->Execute("ROLLBACK").ok());

  auto qr = t.MustExec("SELECT COUNT(*) FROM ev_def");
  ASSERT_EQ(qr.rows.size(), 1u);
  EXPECT_EQ(qr.rows[0][0].GetInt8(), 0);
}

}  // namespace
}  // namespace rocksql
