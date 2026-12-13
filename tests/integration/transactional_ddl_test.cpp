// =============================================================================
// tests/integration/transactional_ddl_test.cpp — Transactional DDL
// =============================================================================
//
// Embedded end-to-end integration tests for Transactional DDL
// (`CREATE/DROP TABLE`, `CREATE/DROP [UNIQUE] INDEX` inside `BEGIN ... COMMIT`):
//
//   1. Area 1 — Atomic Commit & Restart Durability:
//      `CREATE TABLE` + `INSERT` + `CREATE UNIQUE INDEX` + `IndexScan` query +
//      post-index `INSERT` inside one uncommitted transaction (zero RocksDB
//      persistence before `COMMIT`), atomic `COMMIT`, and close/reopen survival.
//   2. Area 2 — Full Rollback Zero Disk Residue:
//      Rolling back mixed `CREATE/DROP TABLE` + `INSERT` + `CREATE/DROP INDEX`
//      preserves baseline schema & rows and leaves `cf_meta` and `cf_data`
//      byte-for-byte identical across DB close & reopen.
//   3. Area 3 — Nested & Shadowed Savepoints Across Mixed DDL + DML:
//      Pre-savepoint `UPDATE` preserved across `DROP TABLE` -> `ROLLBACK TO`,
//      `CREATE UNIQUE INDEX` `23505` error recovery via `ROLLBACK TO`, shadowed
//      savepoint names (`SAVEPOINT a; ... SAVEPOINT a; ...`), and pre-DDL
//      savepoints (`SAVEPOINT sp0; CREATE TABLE ...; ROLLBACK TO sp0;`).
//   4. Area 4 — Same-Name Recreate, Same-Txn Drop Filtering, & Keyless `_rowid`:
//      Same-name `DROP TABLE` + `CREATE TABLE` with a new schema, same-name
//      `DROP INDEX` + `CREATE INDEX` on a different surviving table, same-txn
//      create-then-drop & insert-then-drop leaving zero orphan `cf_data` keys,
//      and keyless `_rowid` monotonicity across savepoints, commit, and reopen.
//   5. Area 5 — Live Transactional `pg_catalog` Visibility:
//      `pg_class`, `pg_attribute`, `pg_index`, `'t'::regclass`, and
//      `pg_get_indexdef` inside `BEGIN` and invisibility on `ROLLBACK TO` /
//      `ROLLBACK`.
//   6. Area 6 — Concurrency, Lock Upgrade, Deadlocks, `lock_timeout`, Cancel:
//      Reader-drain upgrade blocking new readers while keeping lock-free admin
//      views (`pg_stat_activity`, `pg_locks`) unblocked, symmetric dual-session
//      upgrade deadlock (`40P01`), cross-lock `RowLock <-> SchemaLock`
//      deadlocks (`40P01`) in BOTH orders, `lock_timeout` (`55P03`), and
//      `pg_cancel_backend` (`57014`).
//   7. Area 7 — Isolation Interactions & Edge Cases:
//      `READ ONLY` (`25006`), `SET TRANSACTION` after DDL (`25001`),
//      `REPEATABLE READ` / `SERIALIZABLE` `CREATE INDEX` (`40001`) vs
//      `READ COMMITTED` success, `SERIALIZABLE` `DROP TABLE` conflict & doomed
//      pure-DDL commit (`40001` with zero persisted metadata),
//      `SERIALIZABLE READ ONLY DEFERRABLE` + concurrent `SERIALIZABLE` DDL both
//      succeeding without deadlock, `COMMIT/ROLLBACK AND CHAIN`, and
//      `VACUUM`/`ANALYZE` (`0A000`).
// =============================================================================

#include <gtest/gtest.h>
#include <rocksdb/comparator.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

DbConfig MakeTestDbConfig(const std::filesystem::path& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  return cfg;
}

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

std::string ExplainText(Session* sess, std::string_view sql) {
  QueryResult qr =
      MustExecOne(sess, std::string("EXPLAIN ") + std::string(sql));
  std::string out;
  for (size_t i = 0; i < qr.rows.size(); ++i) {
    if (i > 0) {
      out.push_back('\n');
    }
    if (!qr.rows[i].empty()) {
      out.append(qr.rows[i][0].GetText());
    }
  }
  return out;
}

int32_t QueryInt4Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt4();
}

int64_t QueryInt8Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt8();
}

std::string QueryTextScalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
}

// Captures an ordered full key->value snapshot of a RocksDB column family so
// rollback and doomed-commit tests can prove zero orphan key residue byte-for-byte.
std::map<std::string, std::string> SnapshotColumnFamily(
    const RocksEngine* eng, rocksdb::ColumnFamilyHandle* cf) {
  std::map<std::string, std::string> snapshot;
  std::string max_ts_buf;
  rocksdb::Slice max_ts_slice;
  rocksdb::ReadOptions ro;
  if (cf == RocksEngineTestAccess::CfData(eng) ||
      cf == RocksEngineTestAccess::CfIndex(eng) ||
      cf == RocksEngineTestAccess::CfMeta(eng)) {
    rocksdb::EncodeU64Ts(std::numeric_limits<uint64_t>::max(), &max_ts_buf);
    max_ts_slice = rocksdb::Slice(max_ts_buf);
    ro.timestamp = &max_ts_slice;
  }
  std::unique_ptr<rocksdb::Iterator> it(
      RocksEngineTestAccess::Db(eng)->NewIterator(ro, cf));
  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    snapshot.emplace(it->key().ToString(), it->value().ToString());
  }
  EXPECT_TRUE(it->status().ok()) << it->status().ToString();
  return snapshot;
}

int CountDataKeysInPrefix(const RocksEngine* eng, std::string_view prefix) {
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);
  auto it = eng->NewStorageIterator(
      prefix, std::numeric_limits<uint64_t>::max(), prefix, upper);
  int count = 0;
  for (it->Seek(prefix); it->Valid(); it->Next()) {
    ++count;
  }
  EXPECT_TRUE(it->status().ok()) << it->status().message();
  return count;
}

std::vector<int64_t> CollectCommittedKeylessRowIds(const RocksEngine* eng,
                                                   uint32_t table_id) {
  const std::string prefix = KeyCodec::EncodeTablePrefix(table_id);
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);
  auto it = eng->NewStorageIterator(
      prefix, std::numeric_limits<uint64_t>::max(), prefix, upper);
  std::vector<int64_t> rowids;
  const std::vector<LogicalType> pk_types{LogicalType{TypeId::INT8}};
  for (it->Seek(prefix); it->Valid(); it->Next()) {
    auto pk = KeyCodec::DecodeTablePkValues(it->Key(), pk_types);
    EXPECT_TRUE(pk.ok()) << pk.status().message();
    if (pk.ok() && !pk.value().empty()) {
      rowids.push_back(pk.value()[0].GetInt8());
    }
  }
  EXPECT_TRUE(it->status().ok()) << it->status().message();
  return rowids;
}

// Polls lock-free `pg_catalog.pg_locks` until `target_pid` exposes at least one
// lock entry matching `(mode, granted)`.
bool WaitForLockEntry(Session* observer, uint32_t target_pid,
                      std::string_view mode, bool granted) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::string sql = "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                    std::to_string(target_pid) +
                    " AND granted = " + (granted ? "true" : "false");
  if (!mode.empty()) {
    sql += " AND mode = '" + std::string(mode) + "'";
  }
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = observer->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty()) {
      if (res.value()[0].rows[0][0].GetInt8() > 0) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

// Polls `SsiManager::DeferrableWaiterCount()` until at least `min_waiters`
// `READ ONLY DEFERRABLE` sessions have pinned their candidate snapshot `S` and
// entered `AcquireSafeSnapshot()`'s `cv` wait.
bool WaitForDeferrableWaiters(SsiManager* ssi_mgr, size_t min_waiters) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (ssi_mgr != nullptr && ssi_mgr->DeferrableWaiterCount() >= min_waiters) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

// =============================================================================
// Area 1: Atomic Commit & Restart Durability
// =============================================================================

TEST(TransactionalDdlTest,
     Area1AtomicCommitInTxnIndexScanAndRestartDurability) {
  ScopedTempDir tmp("rocksql_p23_area1_commit_restart_test");

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    const auto baseline_meta = SnapshotColumnFamily(
        db->engine(), RocksEngineTestAccess::CfMeta(db->engine()));
    auto s = db->CreateSession();

    ASSERT_TRUE(s->Execute("BEGIN").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');

    EXPECT_EQ(
        MustExecOne(
            s.get(),
            "CREATE TABLE t (id INT PRIMARY KEY, k INT NOT NULL, name TEXT)")
            .command_tag,
        "CREATE TABLE");
    EXPECT_EQ(
        MustExecOne(s.get(), "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b')")
            .command_tag,
        "INSERT 0 2");
    EXPECT_EQ(
        MustExecOne(s.get(), "CREATE UNIQUE INDEX idx_t_k ON t(k)").command_tag,
        "CREATE INDEX");

    // Zero RocksDB metadata or data writes may hit disk before `COMMIT` so a
    // crash mid-transaction leaves zero partial DDL state.
    EXPECT_EQ(SnapshotColumnFamily(db->engine(),
                                   RocksEngineTestAccess::CfMeta(db->engine())),
              baseline_meta);
    EXPECT_TRUE(SnapshotColumnFamily(
                    db->engine(), RocksEngineTestAccess::CfData(db->engine()))
                    .empty());

    // Inside the SAME uncommitted transaction, the planner sees `idx_t_k` via
    // `Catalog::active_txn_overlay_` and queries read uncommitted backfilled
    // index entries seamlessly.
    const std::string in_txn_plan =
        ExplainText(s.get(), "SELECT name FROM t WHERE k = 20");
    EXPECT_NE(in_txn_plan.find("IndexScan"), std::string::npos) << in_txn_plan;
    EXPECT_NE(in_txn_plan.find("idx_t_k"), std::string::npos) << in_txn_plan;
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT name FROM t WHERE k = 20"), "b");

    // Subsequent DML inside the same transaction maintains the uncommitted
    // unique index (`idx_t_k`).
    ASSERT_TRUE(s->Execute("INSERT INTO t VALUES (3, 30, 'c')").ok());
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT name FROM t WHERE k = 30"), "c");

    // Atomic single-`WriteBatch` `COMMIT` flushes table JSON, index JSON,
    // sequences, rows, and index entries together.
    EXPECT_EQ(MustExecOne(s.get(), "COMMIT").command_tag, "COMMIT");
    EXPECT_EQ(s->TransactionStatusChar(), 'I');
  }

  // Reopen Database from disk and verify table, index, and all 3 rows survive
  // across BOTH `SeqScan` and `IndexScan`.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    const std::string idx_plan =
        ExplainText(s.get(), "SELECT name FROM t WHERE k = 20");
    EXPECT_NE(idx_plan.find("IndexScan"), std::string::npos) << idx_plan;
    EXPECT_NE(idx_plan.find("idx_t_k"), std::string::npos) << idx_plan;
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT name FROM t WHERE k = 10"), "a");
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT name FROM t WHERE k = 20"), "b");
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT name FROM t WHERE k = 30"), "c");

    const std::string seq_plan =
        ExplainText(s.get(), "SELECT id, k, name FROM t ORDER BY id");
    EXPECT_NE(seq_plan.find("SeqScan"), std::string::npos) << seq_plan;

    QueryResult rows =
        MustExecOne(s.get(), "SELECT id, k, name FROM t ORDER BY id");
    ASSERT_EQ(rows.rows.size(), 3u);
    EXPECT_EQ(rows.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(rows.rows[0][2].GetText(), "a");
    EXPECT_EQ(rows.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(rows.rows[1][1].GetInt4(), 20);
    EXPECT_EQ(rows.rows[1][2].GetText(), "b");
    EXPECT_EQ(rows.rows[2][0].GetInt4(), 3);
    EXPECT_EQ(rows.rows[2][1].GetInt4(), 30);
    EXPECT_EQ(rows.rows[2][2].GetText(), "c");
  }
}

// =============================================================================
// Area 2: Full Rollback Zero Disk Residue
// =============================================================================

TEST(TransactionalDdlTest, Area2FullRollbackLeavesZeroDiskResidueAcrossReopen) {
  ScopedTempDir tmp("rocksql_p23_area2_rollback_residue_test");
  std::map<std::string, std::string> baseline_meta;
  std::map<std::string, std::string> baseline_data;

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE base_tbl (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO base_tbl VALUES (1, 100)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_base_v ON base_tbl(v)").ok());

    baseline_meta = SnapshotColumnFamily(
        db->engine(), RocksEngineTestAccess::CfMeta(db->engine()));
    baseline_data = SnapshotColumnFamily(
        db->engine(), RocksEngineTestAccess::CfData(db->engine()));
    ASSERT_FALSE(baseline_meta.empty());
    ASSERT_FALSE(baseline_data.empty());

    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE temp_t (id INT PRIMARY KEY, a INT)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO temp_t VALUES (1, 1)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_temp_a ON temp_t(a)").ok());
    ASSERT_TRUE(s->Execute("DROP INDEX idx_base_v").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE base_tbl").ok());

    // While staged in `Catalog`'s overlay, `cf_meta` and `cf_data` must stay
    // byte-for-byte identical to the committed baseline.
    EXPECT_EQ(SnapshotColumnFamily(db->engine(),
                                   RocksEngineTestAccess::CfMeta(db->engine())),
              baseline_meta);
    EXPECT_EQ(SnapshotColumnFamily(db->engine(),
                                   RocksEngineTestAccess::CfData(db->engine())),
              baseline_data);

    EXPECT_EQ(MustExecOne(s.get(), "ROLLBACK").command_tag, "ROLLBACK");
    EXPECT_EQ(s->TransactionStatusChar(), 'I');

    // Dropped temp objects must be completely gone (`42P01` / `42704`), while
    // `base_tbl`, `idx_base_v`, and `(1, 100)` remain completely intact.
    EXPECT_EQ(s->Execute("SELECT * FROM temp_t").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(s->Execute("DROP INDEX idx_temp_a").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);

    const std::string plan =
        ExplainText(s.get(), "SELECT id FROM base_tbl WHERE v = 100");
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_base_v"), std::string::npos) << plan;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM base_tbl WHERE v = 100"),
              1);
  }

  // Reopen Database from disk and verify ZERO orphan keys in `cf_meta` or
  // `cf_data`.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    EXPECT_EQ(SnapshotColumnFamily(db->engine(),
                                   RocksEngineTestAccess::CfMeta(db->engine())),
              baseline_meta);
    EXPECT_EQ(SnapshotColumnFamily(db->engine(),
                                   RocksEngineTestAccess::CfData(db->engine())),
              baseline_data);
    EXPECT_EQ(s->Execute("SELECT * FROM temp_t").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM base_tbl WHERE v = 100"),
              1);
  }
}

// =============================================================================
// Area 3: Nested & Shadowed Savepoints Across Mixed DDL + DML
// =============================================================================

TEST(TransactionalDdlTest, Area3NestedShadowedAndPreDdlSavepoints) {
  ScopedTempDir tmp("rocksql_p23_area3_savepoints_test");

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE up_tbl (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO up_tbl VALUES (1, 10)").ok());

    // 1. Pre-savepoint `UPDATE` on an existing table survives `DROP TABLE` ->
    //    `ROLLBACK TO SAVEPOINT sp1` -> `COMMIT` cleanly (verifying that `DROP
    //    TABLE` did not prematurely discard earlier buffered DML writes).
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("UPDATE up_tbl SET v = 99 WHERE id = 1").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp1").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE up_tbl").ok());
    EXPECT_EQ(QueryInt8Scalar(
                  s.get(),
                  "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = "
                  "'up_tbl'"),
              0);
    ASSERT_TRUE(s->Execute("ROLLBACK TO sp1").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM up_tbl WHERE id = 1"),
              99);

    // 2. Mixed DDL + DML savepoint recovery from `CREATE UNIQUE INDEX` `23505`
    //    in `'E'`, nested `sp2`, `DROP TABLE`, `ROLLBACK TO sp2`, and `RELEASE`.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE sp_t (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO sp_t VALUES (1, 10)").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp1").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO sp_t VALUES (2, 10)").ok());

    auto dup_idx = s->Execute("CREATE UNIQUE INDEX idx_dup ON sp_t(v)");
    EXPECT_FALSE(dup_idx.ok());
    EXPECT_EQ(dup_idx.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_EQ(s->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s->Execute("ROLLBACK TO sp1").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM sp_t"), 1);
    EXPECT_EQ(QueryInt8Scalar(
                  s.get(),
                  "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = "
                  "'idx_dup'"),
              0);

    ASSERT_TRUE(s->Execute("INSERT INTO sp_t VALUES (2, 20)").ok());
    ASSERT_TRUE(s->Execute("CREATE UNIQUE INDEX idx_dup ON sp_t(v)").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp2").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE sp_t").ok());
    ASSERT_TRUE(s->Execute("ROLLBACK TO sp2").ok());
    ASSERT_TRUE(s->Execute("RELEASE SAVEPOINT sp1").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    QueryResult rows =
        MustExecOne(s.get(), "SELECT id, v FROM sp_t ORDER BY id");
    ASSERT_EQ(rows.rows.size(), 2u);
    EXPECT_EQ(rows.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(rows.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(rows.rows[1][1].GetInt4(), 20);

    const std::string idx_plan =
        ExplainText(s.get(), "SELECT id FROM sp_t WHERE v = 20");
    EXPECT_NE(idx_plan.find("IndexScan"), std::string::npos) << idx_plan;
    EXPECT_NE(idx_plan.find("idx_dup"), std::string::npos) << idx_plan;
    EXPECT_EQ(
        s->Execute("INSERT INTO sp_t VALUES (3, 20)").status().sql_state(),
        SqlState::UNIQUE_VIOLATION);

    // 3. Shadowed savepoint names across mixed DDL + DML (`SAVEPOINT a` ->
    //    `INSERT` + `CREATE INDEX` -> `SAVEPOINT a` -> `DROP INDEX` + `DROP
    //    TABLE` -> unwind inner `a`, release inner `a`, unwind outer `a`).
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE sh_t (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT a").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO sh_t VALUES (1, 10)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_sh ON sh_t(v)").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT a").ok());
    ASSERT_TRUE(s->Execute("DROP INDEX idx_sh").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE sh_t").ok());

    ASSERT_TRUE(s->Execute("ROLLBACK TO a").ok());
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM sh_t WHERE id = 1"), 10);
    EXPECT_EQ(QueryInt8Scalar(
                  s.get(),
                  "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = "
                  "'idx_sh'"),
              1);

    ASSERT_TRUE(s->Execute("RELEASE a").ok());
    ASSERT_TRUE(s->Execute("ROLLBACK TO a").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM sh_t"), 0);
    EXPECT_EQ(s->Execute("DROP INDEX idx_sh").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);

    // 4. Pre-DDL `SAVEPOINT sp0`: proves `EnsureTxnOverlayLocked` pre-pads
    //    `savepoint_states` so rolling back a pre-DDL savepoint cleanly undoes
    //    DDL created strictly after `sp0`.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp0").ok());
    ASSERT_TRUE(s->Execute("CREATE TABLE pre_ddl (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO pre_ddl VALUES (1)").ok());
    ASSERT_TRUE(s->Execute("ROLLBACK TO sp0").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    EXPECT_EQ(s->Execute("SELECT * FROM pre_ddl").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
  }

  // Reopen DB and confirm persisted savepoint outcomes survived intact.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM up_tbl WHERE id = 1"),
              99);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM sp_t"), 2);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM sh_t"), 0);
    EXPECT_EQ(s->Execute("SELECT * FROM pre_ddl").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
  }
}

// =============================================================================
// Area 4: Same-Name Recreate, Same-Txn Drop Filtering, & Keyless `_rowid`
// =============================================================================

TEST(TransactionalDdlTest,
     Area4SameNameRecreateDropFilteringAndKeylessRowIdStaging) {
  ScopedTempDir tmp("rocksql_p23_area4_recreate_filter_rowid_test");

  uint32_t old_t_tid = 0;
  uint32_t old_t_iid = 0;
  uint32_t src_tid = 0;
  uint32_t old_src_iid = 0;
  uint32_t victim_tid = 0;
  uint32_t ephem_tid = 0;
  uint32_t kl_gone_tid = 0;
  uint32_t keyless_tid = 0;

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    // Seed baseline tables for same-name recreate & same-txn drop filtering.
    ASSERT_TRUE(s->Execute("CREATE TABLE t (id INT PRIMARY KEY, a INT)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO t VALUES (1, 10), (2, 20)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_same ON t(a)").ok());
    old_t_tid = db->catalog()->GetTable("public", "t").value()->table_id;
    old_t_iid = db->catalog()->GetIndex("public", "idx_same").value().index_id;

    ASSERT_TRUE(
        s->Execute("CREATE TABLE src_tbl (id INT PRIMARY KEY, x INT)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO src_tbl VALUES (1, 11)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_reuse ON src_tbl(x)").ok());
    src_tid = db->catalog()->GetTable("public", "src_tbl").value()->table_id;
    old_src_iid =
        db->catalog()->GetIndex("public", "idx_reuse").value().index_id;

    ASSERT_TRUE(
        s->Execute("CREATE TABLE other_tbl (id INT PRIMARY KEY, x INT)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO other_tbl VALUES (1, 22)").ok());

    ASSERT_TRUE(s->Execute("CREATE TABLE victim (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO victim VALUES (1)").ok());
    victim_tid = db->catalog()->GetTable("public", "victim").value()->table_id;

    // 1. Same-name `DROP TABLE t; CREATE TABLE t (different schema); INSERT;`
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE t").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE t (id INT PRIMARY KEY, b TEXT NOT NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO t VALUES (1, 'new')").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    const uint32_t new_t_tid =
        db->catalog()->GetTable("public", "t").value()->table_id;
    EXPECT_GT(new_t_tid, old_t_tid);
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(),
                                    KeyCodec::EncodeTablePrefix(old_t_tid)),
              0);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), KeyCodec::EncodeIndexPrefix(
                                                      old_t_tid, old_t_iid)),
              0);
    EXPECT_EQ(s->Execute("DROP INDEX idx_same").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);

    QueryResult new_t_rows =
        MustExecOne(s.get(), "SELECT id, b FROM t ORDER BY id");
    ASSERT_EQ(new_t_rows.rows.size(), 1u);
    EXPECT_EQ(new_t_rows.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(new_t_rows.rows[0][1].GetText(), "new");

    // 2. Same-name `DROP INDEX idx_reuse; CREATE INDEX idx_reuse ON other_tbl;`
    //    (reusing an index name on a DIFFERENT surviving table in one txn).
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("DROP INDEX idx_reuse").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_reuse ON other_tbl(x)").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), KeyCodec::EncodeIndexPrefix(
                                                      src_tid, old_src_iid)),
              0);
    EXPECT_TRUE(db->catalog()->GetTableById(src_tid).value()->indexes.empty());
    const std::string reuse_plan =
        ExplainText(s.get(), "SELECT id FROM other_tbl WHERE x = 22");
    EXPECT_NE(reuse_plan.find("IndexScan"), std::string::npos) << reuse_plan;
    EXPECT_NE(reuse_plan.find("idx_reuse"), std::string::npos) << reuse_plan;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM other_tbl WHERE x = 22"),
              1);

    // 3. Same-txn create-then-drop (`ephemeral`) AND
    //    insert-then-drop (`victim`) must leave ZERO orphan `cf_data` keys!
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("CREATE TABLE ephemeral (id INT PRIMARY KEY)").ok());
    ephem_tid = db->catalog()
                    ->View(s->active_txn())
                    .GetTable("public", "ephemeral")
                    .value()
                    ->table_id;
    ASSERT_TRUE(s->Execute("INSERT INTO ephemeral VALUES (1), (2)").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE ephemeral").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO victim VALUES (99)").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE victim").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    EXPECT_EQ(CountDataKeysInPrefix(db->engine(),
                                    KeyCodec::EncodeTablePrefix(ephem_tid)),
              0);
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(),
                                    KeyCodec::EncodeTablePrefix(victim_tid)),
              0);
    std::string raw_meta_val;
    EXPECT_FALSE(db->engine()
                     ->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(ephem_tid),
                                      std::numeric_limits<uint64_t>::max(),
                                      &raw_meta_val)
                     .value());
    EXPECT_FALSE(db->engine()
                     ->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(victim_tid),
                                      std::numeric_limits<uint64_t>::max(),
                                      &raw_meta_val)
                     .value());

    // 4. Keyless `_rowid` staging inside `BEGIN`:
    //    - Rolled-back keyless table `kl_gone` writes ZERO `seq:rowid:<tid>`
    //      even after `COMMIT`.
    //    - Surviving keyless table `keyless` stages strictly monotonic
    //      `_rowid`s across `SAVEPOINT`/`ROLLBACK TO` (`1, 2, [3 rolled back],
    //      4`) without touching `cf_sys` until `COMMIT`.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp_kl_gone").ok());
    ASSERT_TRUE(s->Execute("CREATE TABLE kl_gone (a INT NOT NULL)").ok());
    kl_gone_tid = db->catalog()
                      ->View(s->active_txn())
                      .GetTable("public", "kl_gone")
                      .value()
                      ->table_id;
    ASSERT_TRUE(s->Execute("INSERT INTO kl_gone VALUES (1)").ok());
    EXPECT_FALSE(db->engine()
                     ->GetSys("seq:rowid:" + std::to_string(kl_gone_tid))
                     .value()
                     .has_value());
    ASSERT_TRUE(s->Execute("ROLLBACK TO sp_kl_gone").ok());
    ASSERT_TRUE(s->Execute("RELEASE sp_kl_gone").ok());

    ASSERT_TRUE(s->Execute("CREATE TABLE keyless (a INT NOT NULL)").ok());
    keyless_tid = db->catalog()
                      ->View(s->active_txn())
                      .GetTable("public", "keyless")
                      .value()
                      ->table_id;
    ASSERT_TRUE(s->Execute("INSERT INTO keyless VALUES (10), (20)").ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp_kl").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO keyless VALUES (30)").ok());
    ASSERT_TRUE(s->Execute("ROLLBACK TO sp_kl").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO keyless VALUES (40)").ok());

    // Zero `seq:rowid:<keyless_tid>` in `cf_sys` before `COMMIT`.
    EXPECT_FALSE(db->engine()
                     ->GetSys("seq:rowid:" + std::to_string(keyless_tid))
                     .value()
                     .has_value());
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    EXPECT_FALSE(db->engine()
                     ->GetSys("seq:rowid:" + std::to_string(kl_gone_tid))
                     .value()
                     .has_value());
    EXPECT_EQ(db->engine()
                  ->GetSys("seq:rowid:" + std::to_string(keyless_tid))
                  .value()
                  .value(),
              std::to_string(Catalog::kRowIdChunkSize));
    EXPECT_EQ(CollectCommittedKeylessRowIds(db->engine(), keyless_tid),
              (std::vector<int64_t>{1, 2, 4}));
  }

  // Reopen DB from disk: recreated `t` survives, `idx_reuse` survives,
  // `keyless` resumes strictly past persisted HWM (`kRowIdChunkSize -> +1`)
  // with zero `_rowid` collision.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT b FROM t WHERE id = 1"), "new");
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM other_tbl WHERE x = 22"),
              1);

    ASSERT_TRUE(s->Execute("INSERT INTO keyless VALUES (50)").ok());
    EXPECT_EQ(CollectCommittedKeylessRowIds(db->engine(), keyless_tid),
              (std::vector<int64_t>{1, 2, 4, Catalog::kRowIdChunkSize + 1}));

    QueryResult kl_rows =
        MustExecOne(s.get(), "SELECT a FROM keyless ORDER BY a");
    ASSERT_EQ(kl_rows.rows.size(), 4u);
    EXPECT_EQ(kl_rows.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(kl_rows.rows[1][0].GetInt4(), 20);
    EXPECT_EQ(kl_rows.rows[2][0].GetInt4(), 40);
    EXPECT_EQ(kl_rows.rows[3][0].GetInt4(), 50);
  }
}

// =============================================================================
// Area 5: Live Transactional `pg_catalog` Visibility
// =============================================================================

TEST(TransactionalDdlTest, Area5LiveTransactionalPgCatalogVisibility) {
  ScopedTempDir tmp("rocksql_p23_area5_pg_catalog_vis_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("BEGIN").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE vis_t (id INT PRIMARY KEY, score INT)").ok());
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_vis_score ON vis_t(score)").ok());

  // 1. `pg_class` exposes uncommitted `vis_t`, `vis_t_pkey`, and `idx_vis_score`.
  QueryResult cls =
      MustExecOne(s.get(),
                  "SELECT relname, relkind, relhasindex, relnatts "
                  "FROM pg_catalog.pg_class "
                  "WHERE relname IN ('vis_t', 'vis_t_pkey', 'idx_vis_score') "
                  "ORDER BY relname");
  ASSERT_EQ(cls.rows.size(), 3u);
  EXPECT_EQ(cls.rows[0][0].GetText(), "idx_vis_score");
  EXPECT_EQ(cls.rows[0][1].GetText(), "i");
  EXPECT_EQ(cls.rows[1][0].GetText(), "vis_t");
  EXPECT_EQ(cls.rows[1][1].GetText(), "r");
  EXPECT_TRUE(cls.rows[1][2].GetBool());
  EXPECT_EQ(cls.rows[1][3].GetInt4(), 2);
  EXPECT_EQ(cls.rows[2][0].GetText(), "vis_t_pkey");
  EXPECT_EQ(cls.rows[2][1].GetText(), "i");

  // 2. `'vis_t'::regclass` & `'idx_vis_score'::regclass` resolve uncommitted OIDs
  //    and match `pg_attribute`, `pg_index`, and `pg_get_indexdef`.
  const int64_t vis_oid = QueryInt8Scalar(s.get(), "SELECT 'vis_t'::regclass");
  EXPECT_GT(vis_oid, 16384);

  QueryResult attrs =
      MustExecOne(s.get(),
                  "SELECT attnum, attname, atttypid "
                  "FROM pg_catalog.pg_attribute "
                  "WHERE attrelid = 'vis_t'::regclass AND attnum > 0 "
                  "ORDER BY attnum");
  ASSERT_EQ(attrs.rows.size(), 2u);
  EXPECT_EQ(attrs.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(attrs.rows[0][1].GetText(), "id");
  EXPECT_EQ(attrs.rows[0][2].GetInt8(), 23);
  EXPECT_EQ(attrs.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(attrs.rows[1][1].GetText(), "score");
  EXPECT_EQ(attrs.rows[1][2].GetInt8(), 23);

  QueryResult idxs =
      MustExecOne(s.get(),
                  "SELECT c.relname, i.indisprimary, i.indisunique, "
                  "       pg_catalog.pg_get_indexdef(i.indexrelid, 0, true) "
                  "FROM pg_catalog.pg_index i "
                  "JOIN pg_catalog.pg_class c ON c.oid = i.indexrelid "
                  "WHERE i.indrelid = 'vis_t'::regclass "
                  "ORDER BY i.indisprimary DESC, c.relname");
  ASSERT_EQ(idxs.rows.size(), 2u);
  EXPECT_EQ(idxs.rows[0][0].GetText(), "vis_t_pkey");
  EXPECT_TRUE(idxs.rows[0][1].GetBool());
  EXPECT_EQ(idxs.rows[0][3].GetText(),
            "CREATE UNIQUE INDEX vis_t_pkey ON public.vis_t USING btree (id)");
  EXPECT_EQ(idxs.rows[1][0].GetText(), "idx_vis_score");
  EXPECT_FALSE(idxs.rows[1][1].GetBool());
  EXPECT_EQ(idxs.rows[1][3].GetText(),
            "CREATE INDEX idx_vis_score ON public.vis_t USING btree (score)");
  EXPECT_EQ(QueryTextScalar(
                s.get(),
                "SELECT pg_catalog.pg_get_indexdef('idx_vis_score'::regclass, "
                "0, true)"),
            "CREATE INDEX idx_vis_score ON public.vis_t USING btree (score)");

  // 3. `SAVEPOINT` -> `CREATE TABLE vis_t2` -> `ROLLBACK TO` removes `vis_t2`
  //    from `pg_class` while preserving `vis_t` and `idx_vis_score`.
  ASSERT_TRUE(s->Execute("SAVEPOINT sp_vis").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE vis_t2 (id INT PRIMARY KEY)").ok());
  EXPECT_EQ(QueryInt8Scalar(
                s.get(),
                "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = "
                "'vis_t2'"),
            1);
  ASSERT_TRUE(s->Execute("ROLLBACK TO sp_vis").ok());
  EXPECT_EQ(QueryInt8Scalar(
                s.get(),
                "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = "
                "'vis_t2'"),
            0);
  EXPECT_EQ(QueryInt8Scalar(
                s.get(),
                "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = "
                "'vis_t'"),
            1);

  // 4. Full `ROLLBACK` removes `vis_t` & `idx_vis_score` from all `pg_catalog`
  //    views completely.
  ASSERT_TRUE(s->Execute("ROLLBACK").ok());
  EXPECT_EQ(QueryInt8Scalar(
                s.get(),
                "SELECT COUNT(*) FROM pg_catalog.pg_class "
                "WHERE relname IN ('vis_t', 'vis_t_pkey', 'idx_vis_score')"),
            0);
  EXPECT_EQ(QueryInt8Scalar(s.get(),
                            "SELECT COUNT(*) FROM pg_catalog.pg_attribute "
                            "WHERE attrelid = " +
                                std::to_string(vis_oid)),
            0);
  EXPECT_EQ(QueryInt8Scalar(s.get(),
                            "SELECT COUNT(*) FROM pg_catalog.pg_index "
                            "WHERE indrelid = " +
                                std::to_string(vis_oid)),
            0);
  EXPECT_EQ(s->Execute("SELECT 'vis_t'::regclass").status().sql_state(),
            SqlState::UNDEFINED_TABLE);
}

// =============================================================================
// Area 6: Concurrency, Lock Upgrade, Deadlocks, `lock_timeout`, Cancel
// =============================================================================

TEST(TransactionalDdlTest,
     Area6LockUpgradeAdminViewsDeadlocksTimeoutAndCancel) {
  ScopedTempDir tmp("rocksql_p23_area6_concurrency_deadlocks_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession(
      SessionInitInfo{0, 0, "rocksql", "rocksql", "ddl_s1", ""});
  auto s2 = db->CreateSession(
      SessionInitInfo{0, 0, "rocksql", "rocksql", "ddl_s2", ""});
  auto s3 = db->CreateSession(
      SessionInitInfo{0, 0, "rocksql", "rocksql", "ddl_s3", ""});
  auto obs = db->CreateSession(
      SessionInitInfo{0, 0, "rocksql", "rocksql", "ddl_obs", ""});

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE upg_base (id INT PRIMARY KEY, v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO upg_base VALUES (1, 10)").ok());

  // 1. Writer-drain table MDL upgrade (`RowExclusiveLock` ->
  //    `ShareRowExclusiveLock`) + lock-free admin views (`pg_stat_activity`,
  //    `pg_locks`) unblocked both while `s2` waits on `s1` AND while `s2` holds
  //    `ShareRowExclusiveLock` MDL on `upg_base` (new `SELECT`s also stay
  //    unblocked online while new `UPDATE`s block with `55P03`).
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s1->Execute("DELETE FROM upg_base WHERE id = -1").ok());

    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    std::promise<Result<std::vector<QueryResult>>> upg_promise;
    auto upg_future = upg_promise.get_future();
    std::thread upg_thread([&]() {
      upg_promise.set_value(
          s2->Execute("CREATE INDEX idx_upg_v ON upg_base (v)"));
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(),
                                 "ShareRowExclusiveLock", false));

    // Lock-free admin views remain immediately readable while `s2` awaits
    // `s1`'s `RowExclusiveLock` drain.
    const auto t_admin_wait = std::chrono::steady_clock::now();
    QueryResult act = MustExecOne(
        obs.get(),
        "SELECT state, query FROM pg_catalog.pg_stat_activity WHERE pid = " +
            std::to_string(s2->conn_id()));
    ASSERT_EQ(act.rows.size(), 1u);
    EXPECT_EQ(act.rows[0][0].GetText(), "active");
    EXPECT_NE(act.rows[0][1].GetText().find("idx_upg_v"), std::string::npos);
    EXPECT_GE(
        QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
        2);
    EXPECT_LT(std::chrono::steady_clock::now() - t_admin_wait,
              std::chrono::milliseconds(2000));

    // `s2` cannot finish upgrading while `s1` holds `RowExclusiveLock`.
    EXPECT_EQ(upg_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    // Draining `s1` (`COMMIT`) wakes `s2` promptly.
    const auto t_drain = std::chrono::steady_clock::now();
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    auto upg_res = upg_future.get();
    upg_thread.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t_drain,
              std::chrono::milliseconds(2000));
    ASSERT_TRUE(upg_res.ok()) << upg_res.status().message();
    EXPECT_EQ(s2->TransactionStatusChar(), 'T');

    // While `s2` holds `ShareRowExclusiveLock` on `upg_base`, lock-free admin
    // views AND online `SELECT`s (`s3`) stay immediately readable, while
    // conflicting writes (`UPDATE` -> `RowExclusiveLock`) block (`55P03`)!
    const auto t_admin_held = std::chrono::steady_clock::now();
    EXPECT_EQ(QueryTextScalar(
                  obs.get(),
                  "SELECT state FROM pg_catalog.pg_stat_activity WHERE pid = " +
                      std::to_string(s2->conn_id())),
              "idle in transaction");
    EXPECT_GE(
        QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
        2);
    EXPECT_LT(std::chrono::steady_clock::now() - t_admin_held,
              std::chrono::milliseconds(2000));

    ASSERT_TRUE(s3->Execute("SET lock_timeout = '40ms'").ok());
    EXPECT_EQ(QueryInt4Scalar(s3.get(), "SELECT v FROM upg_base WHERE id = 1"),
              10);
    auto blocked_w = s3->Execute("UPDATE upg_base SET v = 11 WHERE id = 1");
    EXPECT_FALSE(blocked_w.ok());
    EXPECT_EQ(blocked_w.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);
    ASSERT_TRUE(s3->Execute("RESET lock_timeout").ok());

    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    ASSERT_TRUE(s3->Execute("INSERT INTO upg_base VALUES (7, 70)").ok());
    EXPECT_EQ(QueryInt4Scalar(s3.get(), "SELECT id FROM upg_base WHERE v = 70"),
              7);
  }

  // 2. Symmetric dual-session MDL upgrade deadlock (`s1` & `s2` both hold
  //    `RowExclusiveLock` on `upg_base` via disjoint rows, both attempt
  //    `CREATE INDEX ... ON upg_base` -> `ShareRowExclusiveLock` concurrently):
  //    strictly ONE receives `40P01`, rolls back, and the OTHER upgrades.
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(s1->Execute("UPDATE upg_base SET v = 10 WHERE id = 1").ok());
    ASSERT_TRUE(s2->Execute("UPDATE upg_base SET v = 70 WHERE id = 7").ok());

    std::promise<void> go_p;
    std::shared_future<void> go_sf = go_p.get_future().share();
    std::promise<void> ready1_p;
    std::promise<void> ready2_p;

    auto f1 = std::async(std::launch::async, [&]() {
      ready1_p.set_value();
      go_sf.wait();
      return s1->Execute("CREATE INDEX dual_idx_1 ON upg_base (v)");
    });
    auto f2 = std::async(std::launch::async, [&]() {
      ready2_p.set_value();
      go_sf.wait();
      return s2->Execute("CREATE INDEX dual_idx_2 ON upg_base (v)");
    });

    ready1_p.get_future().wait();
    ready2_p.get_future().wait();
    go_p.set_value();

    // Poll until one of the two upgraders immediately returns `40P01`.
    int first_done = 0;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (std::chrono::steady_clock::now() < deadline) {
      if (f1.wait_for(std::chrono::milliseconds(2)) ==
          std::future_status::ready) {
        first_done = 1;
        break;
      }
      if (f2.wait_for(std::chrono::milliseconds(2)) ==
          std::future_status::ready) {
        first_done = 2;
        break;
      }
    }
    ASSERT_NE(first_done, 0);

    Session* loser = (first_done == 1) ? s1.get() : s2.get();
    Session* winner = (first_done == 1) ? s2.get() : s1.get();
    auto loser_res = (first_done == 1) ? f1.get() : f2.get();
    auto& winner_fut = (first_done == 1) ? f2 : f1;

    EXPECT_FALSE(loser_res.ok());
    EXPECT_EQ(loser_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(loser->TransactionStatusChar(), 'E');

    ASSERT_TRUE(loser->Execute("ROLLBACK").ok());
    auto winner_res = winner_fut.get();
    ASSERT_TRUE(winner_res.ok()) << winner_res.status().message();
    ASSERT_TRUE(winner->Execute("COMMIT").ok());

    const char* win_idx = (first_done == 1) ? "dual_idx_2" : "dual_idx_1";
    const char* lose_idx = (first_done == 1) ? "dual_idx_1" : "dual_idx_2";
    ASSERT_TRUE(obs->Execute(std::string("DROP INDEX ") + win_idx).ok());
    EXPECT_EQ(obs->Execute(std::string("DROP INDEX ") + lose_idx)
                  .status()
                  .sql_state(),
              SqlState::UNDEFINED_OBJECT);
  }

  // 3. Cross-lock `RowLock <-> Table MDL` deadlock in BOTH orders:
  //    Order 1: `s1` holds row lock on `upg_base(1)`, `s2` (`BEGIN`) blocks in
  //    `LockManager` on `upg_base(1)` first, THEN `s1` runs `CREATE INDEX` on
  //    `upg_base` -> `s1` immediately hits `40P01`.
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s1->Execute("SELECT id FROM upg_base WHERE id = 1 FOR UPDATE").ok());

    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    std::promise<Result<std::vector<QueryResult>>> upd_promise;
    auto upd_future = upd_promise.get_future();
    std::thread upd_thread([&]() {
      upd_promise.set_value(
          s2->Execute("UPDATE upg_base SET v = 55 WHERE id = 1"));
    });

    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    const auto t0 = std::chrono::steady_clock::now();
    auto ddl_res = s1->Execute("CREATE INDEX cl1_idx ON upg_base (v)");
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(ddl_res.ok());
    EXPECT_EQ(ddl_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(s1->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
    auto upd_res = upd_future.get();
    upd_thread.join();
    ASSERT_TRUE(upd_res.ok()) << upd_res.status().message();
    ASSERT_TRUE(s2->Execute("COMMIT").ok());

    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM upg_base WHERE id = 1"),
              55);
    EXPECT_EQ(obs->Execute("DROP INDEX cl1_idx").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);
  }

  //    Order 2: `s1` holds row lock on `upg_base(1)`, `s2` holds
  //    `RowExclusiveLock` MDL on `upg_base` (via row 7), `s1` enters
  //    `CREATE INDEX cl2_idx ON upg_base` FIRST (blocking on `s2` for
  //    `ShareRowExclusiveLock`), THEN `s2` runs `UPDATE upg_base SET v = 99
  //    WHERE id = 1` -> unified `LockManager` WFG detects `s2 -> s1 -> s2`
  //    immediately with `40P01` on `s2`, and rolling back `s2` lets `s1` finish!
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s1->Execute("SELECT id FROM upg_base WHERE id = 1 FOR UPDATE").ok());
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(s2->Execute("UPDATE upg_base SET v = 70 WHERE id = 7").ok());

    std::promise<Result<std::vector<QueryResult>>> ddl_promise;
    auto ddl_future = ddl_promise.get_future();
    std::thread ddl_thread([&]() {
      ddl_promise.set_value(
          s1->Execute("CREATE INDEX cl2_idx ON upg_base (v)"));
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s1->conn_id(),
                                 "ShareRowExclusiveLock", false));
    EXPECT_EQ(ddl_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    const auto t0 = std::chrono::steady_clock::now();
    auto upd_res = s2->Execute("UPDATE upg_base SET v = 99 WHERE id = 1");
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(upd_res.ok());
    EXPECT_EQ(upd_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    auto ddl_res = ddl_future.get();
    ddl_thread.join();
    ASSERT_TRUE(ddl_res.ok()) << ddl_res.status().message();
    ASSERT_TRUE(s1->Execute("COMMIT").ok());

    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM upg_base WHERE id = 1"),
              55);
    ASSERT_TRUE(obs->Execute("DROP INDEX cl2_idx").ok());
  }

  // 4. `lock_timeout = '60ms'` aborts blocked same-table DDL with `55P03` while
  //    preserving `s2`'s transaction block in `'E'` until `ROLLBACK`.
  {
    ASSERT_TRUE(
        s1->Execute("BEGIN; UPDATE upg_base SET v = v WHERE id = 1;").ok());
    ASSERT_TRUE(s2->Execute("SET lock_timeout = '60ms'").ok());
    ASSERT_TRUE(s2->Execute("BEGIN").ok());

    const auto t0 = std::chrono::steady_clock::now();
    auto lt_res = s2->Execute("CREATE INDEX lt_ddl_idx ON upg_base (v)");
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(lt_res.ok());
    EXPECT_EQ(lt_res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);
    EXPECT_LT(elapsed, std::chrono::milliseconds(2000));
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    ASSERT_TRUE(s2->Execute("RESET lock_timeout").ok());
    ASSERT_TRUE(s1->Execute("COMMIT").ok());

    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(s2->Execute("CREATE INDEX lt_ddl_idx ON upg_base (v)").ok());
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    ASSERT_TRUE(obs->Execute("DROP INDEX lt_ddl_idx").ok());
  }

  // 5. `pg_cancel_backend` aborts a blocked same-table DDL upgrade with `57014`.
  {
    ASSERT_TRUE(
        s1->Execute("BEGIN; UPDATE upg_base SET v = v WHERE id = 1;").ok());
    ASSERT_TRUE(s2->Execute("BEGIN").ok());

    std::promise<Result<std::vector<QueryResult>>> cancel_promise;
    auto cancel_future = cancel_promise.get_future();
    std::thread cancel_thread([&]() {
      cancel_promise.set_value(
          s2->Execute("CREATE INDEX cancel_ddl_idx ON upg_base (v)"));
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(),
                                 "ShareRowExclusiveLock", false));
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(obs->Execute("SELECT pg_cancel_backend(" +
                             std::to_string(s2->conn_id()) + ")")
                    .ok());

    auto cancel_res = cancel_future.get();
    cancel_thread.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(cancel_res.ok());
    EXPECT_EQ(cancel_res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_EQ(obs->Execute("DROP INDEX cancel_ddl_idx").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);
  }
}

// =============================================================================
// Area 7: Isolation Interactions & Edge Cases
// =============================================================================

TEST(TransactionalDdlTest,
     Area7IsolationReadOnlySsiConflictsDeferrableChainingAndMaintenance) {
  ScopedTempDir tmp("rocksql_p23_area7_isolation_edge_cases_test");

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();
    auto s3 = db->CreateSession();
    auto s_ro = db->CreateSession();
    auto obs = db->CreateSession();

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE ro_base (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(s1->Execute("CREATE INDEX idx_ro_v ON ro_base(v)").ok());

    // 1. `BEGIN READ ONLY` rejects all 4 DDL kinds with `25006` BEFORE
    //    attempting to upgrade `schema_lock_` (never blocks on a concurrent
    //    shared reader).
    {
      ASSERT_TRUE(s2->Execute("BEGIN; SELECT * FROM ro_base;").ok());
      for (const char* ddl_sql : {
               "CREATE TABLE ro_t (id INT PRIMARY KEY)",
               "DROP TABLE ro_base",
               "CREATE INDEX idx_ro_bad ON ro_base(v)",
               "DROP INDEX idx_ro_v",
           }) {
        ASSERT_TRUE(s1->Execute("BEGIN READ ONLY").ok());
        const auto t0 = std::chrono::steady_clock::now();
        auto ro_res = s1->Execute(ddl_sql);
        EXPECT_LT(std::chrono::steady_clock::now() - t0,
                  std::chrono::milliseconds(2000));
        EXPECT_FALSE(ro_res.ok()) << ddl_sql;
        EXPECT_EQ(ro_res.status().sql_state(),
                  SqlState::READ_ONLY_SQL_TRANSACTION)
            << ddl_sql;
        EXPECT_EQ(s1->TransactionStatusChar(), 'E');
        ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
      }
      ASSERT_TRUE(s2->Execute("COMMIT").ok());
    }

    // 2. Running DDL inside `BEGIN` marks `query_executed_` so subsequent
    //    `SET TRANSACTION` fails with `25001`.
    {
      ASSERT_TRUE(s1->Execute("BEGIN").ok());
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE after_ddl (id INT PRIMARY KEY)").ok());
      auto st_res =
          s1->Execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED");
      EXPECT_FALSE(st_res.ok());
      EXPECT_EQ(st_res.status().sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
      EXPECT_EQ(s1->TransactionStatusChar(), 'E');
      ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
      EXPECT_EQ(obs->Execute("SELECT * FROM after_ddl").status().sql_state(),
                SqlState::UNDEFINED_TABLE);
    }

    // 3. `REPEATABLE READ` and `SERIALIZABLE` `CREATE INDEX`
    //    must reject concurrent post-snapshot DML on pre-existing tables with
    //    `40001`, while `READ COMMITTED` refreshes its snapshot and indexes all
    //    committed rows.
    {
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE rr_t (id INT PRIMARY KEY, v INT NOT NULL)")
              .ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO rr_t VALUES (1, 100)").ok());

      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM rr_t WHERE id = 1"),
                100);
      ASSERT_TRUE(s2->Execute("INSERT INTO rr_t VALUES (2, 200)").ok());

      auto rr_idx = s1->Execute("CREATE INDEX idx_rr ON rr_t(v)");
      EXPECT_FALSE(rr_idx.ok());
      EXPECT_EQ(rr_idx.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
      EXPECT_EQ(s1->TransactionStatusChar(), 'E');
      ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
      EXPECT_EQ(obs->Execute("DROP INDEX idx_rr").status().sql_state(),
                SqlState::UNDEFINED_OBJECT);

      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM rr_t WHERE id = 1"),
                100);
      ASSERT_TRUE(s2->Execute("INSERT INTO rr_t VALUES (3, 300)").ok());
      auto ser_idx = s1->Execute("CREATE INDEX idx_ser ON rr_t(v)");
      EXPECT_FALSE(ser_idx.ok());
      EXPECT_EQ(ser_idx.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
      ASSERT_TRUE(s1->Execute("ROLLBACK").ok());

      // `READ COMMITTED` succeeds and indexes ALL 3 rows (`100`, `200`, `300`).
      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
      EXPECT_EQ(QueryInt8Scalar(s1.get(), "SELECT COUNT(*) FROM rr_t"), 3);
      ASSERT_TRUE(s2->Execute("INSERT INTO rr_t VALUES (4, 400)").ok());
      ASSERT_TRUE(s1->Execute("CREATE INDEX idx_rc ON rr_t(v)").ok());
      ASSERT_TRUE(s1->Execute("COMMIT").ok());

      const std::string rc_plan =
          ExplainText(obs.get(), "SELECT id FROM rr_t WHERE v = 400");
      EXPECT_NE(rc_plan.find("IndexScan"), std::string::npos) << rc_plan;
      EXPECT_NE(rc_plan.find("idx_rc"), std::string::npos) << rc_plan;
      for (int i = 1; i <= 4; ++i) {
        EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT id FROM rr_t WHERE v = " +
                                                 std::to_string(i * 100)),
                  i);
      }
    }

    // 4. `SERIALIZABLE` `DROP TABLE` conflicting with a
    //    retained committed `SERIALIZABLE` reader (`T3 -> T_ro -> T1(DROP
    //    TABLE)` -> `40001`, table remains intact!).
    {
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE acct (id INT PRIMARY KEY, v INT NOT NULL)")
              .ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (1, 100)").ok());
      ASSERT_TRUE(
          s1->Execute(
                "CREATE TABLE drop_victim (id INT PRIMARY KEY, v INT NOT NULL)")
              .ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO drop_victim VALUES (1, 10)").ok());

      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM acct WHERE id = 1"),
                100);

      ASSERT_TRUE(s3->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      ASSERT_TRUE(s3->Execute("UPDATE acct SET v = 200 WHERE id = 1").ok());
      ASSERT_TRUE(s3->Execute("COMMIT").ok());

      ASSERT_TRUE(
          s_ro->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY").ok());
      EXPECT_EQ(
          QueryInt4Scalar(s_ro.get(), "SELECT v FROM drop_victim WHERE id = 1"),
          10);
      EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT v FROM acct WHERE id = 1"),
                200);
      ASSERT_TRUE(s_ro->Execute("COMMIT").ok());

      ASSERT_TRUE(s1->Execute("DROP TABLE drop_victim").ok());
      auto c1 = s1->Execute("COMMIT");
      EXPECT_FALSE(c1.ok());
      EXPECT_EQ(c1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
      EXPECT_EQ(s1->TransactionStatusChar(), 'I');

      // Table and its data must remain completely intact!
      EXPECT_EQ(
          QueryInt4Scalar(obs.get(), "SELECT v FROM drop_victim WHERE id = 1"),
          10);
    }

    // 5. `SERIALIZABLE READ ONLY DEFERRABLE` + concurrent
    //    `SERIALIZABLE` DDL both succeed with ZERO deadlock (`40P01`)!
    {
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE def_t (id INT PRIMARY KEY, v INT NOT NULL)")
              .ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO def_t VALUES (1, 10)").ok());

      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM def_t WHERE id = 1"),
                10);

      ASSERT_TRUE(
          s_ro->Execute(
                  "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE")
              .ok());
      std::promise<Result<std::vector<QueryResult>>> def_promise;
      auto def_future = def_promise.get_future();
      std::thread def_thread([&]() {
        def_promise.set_value(
            s_ro->Execute("SELECT v FROM def_t WHERE id = 1"));
      });

      ASSERT_TRUE(
          WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));

      // `s_ro` released its shared `schema_lock_` while waiting on
      // `SsiManager::State::cv`, so `s1`'s DDL upgrades immediately!
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE ser_ddl (id INT PRIMARY KEY, x INT)").ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO ser_ddl VALUES (1, 42)").ok());
      ASSERT_TRUE(s1->Execute("COMMIT").ok());
      EXPECT_LT(std::chrono::steady_clock::now() - t0,
                std::chrono::milliseconds(2000));

      auto def_res = def_future.get();
      def_thread.join();
      ASSERT_TRUE(def_res.ok()) << def_res.status().message();
      EXPECT_EQ(def_res.value()[0].rows[0][0].GetInt4(), 10);
      ASSERT_TRUE(s_ro->Execute("COMMIT").ok());
      EXPECT_EQ(
          QueryInt4Scalar(obs.get(), "SELECT x FROM ser_ddl WHERE id = 1"), 42);
    }

    // 6. `COMMIT AND CHAIN` and `ROLLBACK AND CHAIN` after transactional DDL
    //    transition cleanly back to a fresh shared `txn_schema_lock_` (never
    //    leaking exclusive lock ownership into the chained transaction).
    {
      ASSERT_TRUE(s1->Execute("BEGIN").ok());
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE chain_t (id INT PRIMARY KEY)").ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO chain_t VALUES (1)").ok());
      ASSERT_TRUE(s1->Execute("COMMIT AND CHAIN").ok());
      EXPECT_EQ(s1->TransactionStatusChar(), 'T');

      // Concurrent reader `s2` must succeed immediately without blocking!
      const auto t_read = std::chrono::steady_clock::now();
      EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT id FROM chain_t"), 1);
      EXPECT_LT(std::chrono::steady_clock::now() - t_read,
                std::chrono::milliseconds(2000));

      ASSERT_TRUE(
          s1->Execute("CREATE TABLE chain_rb (id INT PRIMARY KEY)").ok());
      ASSERT_TRUE(s1->Execute("ROLLBACK AND CHAIN").ok());
      EXPECT_EQ(s1->TransactionStatusChar(), 'T');

      EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT id FROM chain_t"), 1);
      ASSERT_TRUE(s1->Execute("COMMIT").ok());
      EXPECT_EQ(obs->Execute("SELECT * FROM chain_rb").status().sql_state(),
                SqlState::UNDEFINED_TABLE);
    }

    // 7. `VACUUM` and `ANALYZE` remain rejected inside `BEGIN` with `0A000`.
    {
      ASSERT_TRUE(s1->Execute("BEGIN").ok());
      EXPECT_EQ(s1->Execute("VACUUM").status().sql_state(),
                SqlState::FEATURE_NOT_SUPPORTED);
      EXPECT_EQ(s1->TransactionStatusChar(), 'E');
      ASSERT_TRUE(s1->Execute("ROLLBACK").ok());

      ASSERT_TRUE(s1->Execute("BEGIN").ok());
      EXPECT_EQ(s1->Execute("ANALYZE chain_t").status().sql_state(),
                SqlState::FEATURE_NOT_SUPPORTED);
      EXPECT_EQ(s1->TransactionStatusChar(), 'E');
      ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
    }

    // 8. Doomed pure-DDL commit: prepare a `SERIALIZABLE`
    //    Pattern C doomed pure-DDL transaction (`CREATE TABLE doomed_t`) and
    //    verify `COMMIT` returns `40001` BEFORE writing `cf_meta`, leaving zero
    //    metadata residue across DB close & reopen.
    {
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE doom_a (id INT PRIMARY KEY, v INT)").ok());
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE doom_b (id INT PRIMARY KEY, v INT)").ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO doom_a VALUES (1, 10)").ok());
      ASSERT_TRUE(s1->Execute("INSERT INTO doom_b VALUES (1, 20)").ok());

      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM doom_a WHERE id = 1"),
                10);

      ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT v FROM doom_b WHERE id = 1"),
                20);
      ASSERT_TRUE(s2->Execute("UPDATE doom_a SET v = 11 WHERE id = 1").ok());
      ASSERT_TRUE(s2->Execute("COMMIT").ok());

      ASSERT_TRUE(s3->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      ASSERT_TRUE(s3->Execute("UPDATE doom_b SET v = 21 WHERE id = 1").ok());
      ASSERT_TRUE(s3->Execute("COMMIT").ok());

      // `s1` is now doomed; run pure DDL (`CREATE TABLE doomed_t`) and
      // `COMMIT` -> must fail `40001` BEFORE touching `cf_meta`.
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE doomed_t (id INT PRIMARY KEY)").ok());
      const uint32_t doomed_tid = db->catalog()
                                      ->View(s1->active_txn())
                                      .GetTable("public", "doomed_t")
                                      .value()
                                      ->table_id;

      auto doomed_commit = s1->Execute("COMMIT");
      EXPECT_FALSE(doomed_commit.ok());
      EXPECT_EQ(doomed_commit.status().sql_state(),
                SqlState::SERIALIZATION_FAILURE);
      EXPECT_EQ(s1->TransactionStatusChar(), 'I');
      std::string raw_meta_val;
      EXPECT_FALSE(db->engine()
                       ->GetAtTimestamp(
                           KeyCodec::EncodeMetaTableKey(doomed_tid),
                           std::numeric_limits<uint64_t>::max(), &raw_meta_val)
                       .value());
    }

    // 9. Spec 4.5 edge cases:
    //    (a) `IF NOT EXISTS` / `IF EXISTS` across all 4 DDL kinds inside
    //        `BEGIN`, plus same-table `DROP INDEX idx; CREATE INDEX idx ...;`.
    //    (b) Extended Query (`Parse` / `Bind` / `ExecutePortal`) inside an
    //        uncommitted DDL transaction while holding `txn_schema_excl_lock_`
    //        (exercises `Session::Parse`'s `!HoldsAnyTxnSchemaLock()` guard).
    //    (c) Cancelled `DEFERRABLE` safe-snapshot wait recovering via
    //        `ROLLBACK TO SAVEPOINT` (re-acquires `txn_schema_lock_` cleanly).
    //    (d) `~Session()` disconnect cleanup while holding exclusive
    //        `txn_schema_excl_lock_` and an uncommitted DDL overlay.
    {
      // 9a. `IF NOT EXISTS` / `IF EXISTS` & same-table index name reuse.
      ASSERT_TRUE(s1->Execute("BEGIN").ok());
      ASSERT_TRUE(
          s1->Execute("CREATE TABLE IF NOT EXISTS ro_base (id INT PRIMARY KEY)")
              .ok());
      ASSERT_TRUE(s1->Execute("DROP TABLE IF EXISTS nonexistent_tbl").ok());
      ASSERT_TRUE(
          s1->Execute("CREATE INDEX IF NOT EXISTS idx_ro_v ON ro_base(v)")
              .ok());
      ASSERT_TRUE(s1->Execute("DROP INDEX IF EXISTS nonexistent_idx").ok());

      ASSERT_TRUE(
          s1->Execute("INSERT INTO ro_base VALUES (1, 10), (2, 20)").ok());
      ASSERT_TRUE(s1->Execute("DROP INDEX idx_ro_v").ok());
      ASSERT_TRUE(
          s1->Execute("CREATE UNIQUE INDEX idx_ro_v ON ro_base(v)").ok());
      ASSERT_TRUE(s1->Execute("COMMIT").ok());

      EXPECT_EQ(
          QueryInt4Scalar(obs.get(), "SELECT id FROM ro_base WHERE v = 20"), 2);

      // 9b. Extended Query inside an uncommitted DDL txn (zero self-deadlock).
      ASSERT_TRUE(s1->Execute("BEGIN").ok());
      ASSERT_TRUE(
          s1->Execute(
                "CREATE TABLE ext_ddl (id INT PRIMARY KEY, k INT NOT NULL)")
              .ok());
      ASSERT_TRUE(s1->Execute("CREATE INDEX idx_ext_k ON ext_ddl(k)").ok());
      ASSERT_TRUE(
          s1->Execute("INSERT INTO ext_ddl VALUES (1, 77), (2, 88)").ok());

      ASSERT_TRUE(
          s1->Parse("q_ext_ddl", "SELECT id FROM ext_ddl WHERE k = $1", {})
              .ok());
      ASSERT_TRUE(s1->BindText("p_ext_ddl", "q_ext_ddl", {"88"}).ok());
      auto ext_res = s1->ExecutePortal("p_ext_ddl", 0);
      ASSERT_TRUE(ext_res.ok()) << ext_res.status().message();
      ASSERT_EQ(ext_res.value().rows.size(), 1u);
      EXPECT_EQ(ext_res.value().rows[0][0].GetInt4(), 2);
      ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
      EXPECT_EQ(obs->Execute("SELECT * FROM ext_ddl").status().sql_state(),
                SqlState::UNDEFINED_TABLE);

      // 9c. Cancelled `DEFERRABLE` safe-snapshot wait + `ROLLBACK TO SAVEPOINT`
      //     recovery re-acquiring shared `txn_schema_lock_`.
      ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM def_t WHERE id = 1"),
                10);

      ASSERT_TRUE(
          s_ro->Execute(
                  "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE")
              .ok());
      ASSERT_TRUE(s_ro->Execute("SAVEPOINT sp_def_recover").ok());

      std::promise<Result<std::vector<QueryResult>>> cancel_def_p;
      auto cancel_def_f = cancel_def_p.get_future();
      std::thread cancel_def_t([&]() {
        cancel_def_p.set_value(
            s_ro->Execute("SELECT v FROM def_t WHERE id = 1"));
      });
      ASSERT_TRUE(
          WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
      ASSERT_TRUE(obs->Execute("SELECT pg_cancel_backend(" +
                               std::to_string(s_ro->conn_id()) + ")")
                      .ok());
      auto cancel_def_res = cancel_def_f.get();
      cancel_def_t.join();
      EXPECT_FALSE(cancel_def_res.ok());
      EXPECT_EQ(cancel_def_res.status().sql_state(), SqlState::QUERY_CANCELED);
      EXPECT_EQ(s_ro->TransactionStatusChar(), 'E');

      // `ROLLBACK TO SAVEPOINT` recovers `'E' -> 'T'` and re-acquires shared
      // `txn_schema_lock_`; once `s1` finishes, `s_ro`'s query succeeds.
      ASSERT_TRUE(s_ro->Execute("ROLLBACK TO SAVEPOINT sp_def_recover").ok());
      EXPECT_EQ(s_ro->TransactionStatusChar(), 'T');
      ASSERT_TRUE(s1->Execute("COMMIT").ok());
      EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT v FROM def_t WHERE id = 1"),
                10);
      ASSERT_TRUE(s_ro->Execute("COMMIT").ok());

      // 9d. Abrupt `~Session()` disconnect while holding exclusive
      //     `txn_schema_excl_lock_` with an uncommitted DDL overlay cleans up
      //     both the overlay and exclusive lock immediately.
      {
        auto ephemeral_sess = db->CreateSession();
        ASSERT_TRUE(ephemeral_sess->Execute("BEGIN").ok());
        ASSERT_TRUE(
            ephemeral_sess->Execute("CREATE TABLE disc_t (id INT PRIMARY KEY)")
                .ok());
        ASSERT_TRUE(
            ephemeral_sess->Execute("INSERT INTO disc_t VALUES (1)").ok());
      }  // `~Session()` runs here without explicit `ROLLBACK`.

      EXPECT_EQ(obs->Execute("SELECT * FROM disc_t").status().sql_state(),
                SqlState::UNDEFINED_TABLE);
      EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM def_t WHERE id = 1"),
                10);
    }
  }

  // Reopen DB and confirm `doomed_t` was NEVER persisted to disk.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();
    EXPECT_EQ(s->Execute("SELECT * FROM doomed_t").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
  }
}

TEST(TransactionalDdlTest,
     MvccCatalogRepeatableReadReadsAcrossDdlWriteFencingAndPlanCacheBypass) {
  ScopedTempDir tmp("rocksql_mvcc_catalog_rr_reads_and_fencing_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s_ddl = db->CreateSession();
  auto s_rr = db->CreateSession();

  ASSERT_TRUE(s_ddl->Execute("CREATE TABLE anchor (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO anchor VALUES (1)").ok());

  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE t_alt (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO t_alt VALUES (1, 10), (2, 20)").ok());

  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE t_drop (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO t_drop VALUES (1, 100)").ok());

  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE t_trunc (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO t_trunc VALUES (1, 200)").ok());

  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE t_ren (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO t_ren VALUES (1, 300)").ok());

  // Prepare a cached query on `s_rr` BEFORE pinning the historical snapshot so
  // we can verify `PlanCacheManager` bypasses shared `PlanCacheState` (zero
  // cache mutation/invalidation) while `s_rr` runs on a historical snapshot.
  ASSERT_TRUE(
      s_rr->Parse("q_alt", "SELECT v FROM t_alt WHERE id = $1", {}).ok());
  {
    ASSERT_TRUE(s_rr->BindText("", "q_alt", {"1"}).ok());
    auto r0 = s_rr->ExecutePortal("", 0);
    ASSERT_TRUE(r0.ok()) << r0.status().message();
    ASSERT_EQ(r0.value().rows.size(), 1u);
    EXPECT_EQ(r0.value().rows[0][0].GetInt4(), 10);
  }
  const auto pre_hist_stats = s_rr->GetPreparedStatementStats("q_alt");
  ASSERT_TRUE(pre_hist_stats.has_value());

  // Pin `s_rr` under `REPEATABLE READ` via unrelated `anchor` (no MDL on the
  // target tables).
  ASSERT_TRUE(s_rr->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  EXPECT_EQ(QueryInt8Scalar(s_rr.get(), "SELECT COUNT(*) FROM anchor"), 1);

  // Execute all 5 concurrent DDLs on `s_ddl` strictly after `s_rr.read_ts()`.
  ASSERT_TRUE(
      s_ddl->Execute("ALTER TABLE t_alt ADD COLUMN extra TEXT DEFAULT 'z'")
          .ok());
  ASSERT_TRUE(s_ddl->Execute("CREATE INDEX idx_t_alt_v ON t_alt (v)").ok());
  ASSERT_TRUE(s_ddl->Execute("DROP TABLE t_drop").ok());
  ASSERT_TRUE(s_ddl->Execute("TRUNCATE TABLE t_trunc").ok());
  ASSERT_TRUE(s_ddl->Execute("ALTER TABLE t_ren RENAME TO t_ren2").ok());

  EXPECT_GT(db->catalog()->SnapshotHistorySize(), 1u);

  // 1. Read-only `SELECT`s in `s_rr` succeed cleanly across ALL 5 DDLs with
  //    exact pre-DDL schemas and pre-DDL rows!
  {
    auto r_alt = s_rr->Execute("SELECT * FROM t_alt ORDER BY id");
    ASSERT_TRUE(r_alt.ok()) << r_alt.status().message();
    ASSERT_EQ(r_alt.value()[0].columns.size(), 2u);
    ASSERT_EQ(r_alt.value()[0].rows.size(), 2u);
    EXPECT_EQ(r_alt.value()[0].rows[0][1].GetInt4(), 10);
    EXPECT_EQ(r_alt.value()[0].rows[1][1].GetInt4(), 20);
  }
  EXPECT_EQ(QueryInt4Scalar(s_rr.get(), "SELECT v FROM t_drop WHERE id = 1"),
            100);
  EXPECT_EQ(QueryInt4Scalar(s_rr.get(), "SELECT v FROM t_trunc WHERE id = 1"),
            200);
  EXPECT_EQ(QueryInt4Scalar(s_rr.get(), "SELECT v FROM t_ren WHERE id = 1"),
            300);

  // 2. Prepared statement executed on the historical `REPEATABLE READ`
  //    snapshot succeeds AND bypasses shared `PlanCacheState` (neither
  //    invalidating nor bumping generic/custom counters).
  {
    ASSERT_TRUE(s_rr->BindText("", "q_alt", {"2"}).ok());
    auto rh = s_rr->ExecutePortal("", 0);
    ASSERT_TRUE(rh.ok()) << rh.status().message();
    ASSERT_EQ(rh.value().rows.size(), 1u);
    EXPECT_EQ(rh.value().rows[0][0].GetInt4(), 20);

    const auto post_hist_stats = s_rr->GetPreparedStatementStats("q_alt");
    ASSERT_TRUE(post_hist_stats.has_value());
    EXPECT_EQ(post_hist_stats->cache_invalidations,
              pre_hist_stats->cache_invalidations);
    EXPECT_EQ(post_hist_stats->generic_plan_executions,
              pre_hist_stats->generic_plan_executions);
    EXPECT_EQ(post_hist_stats->custom_plan_executions,
              pre_hist_stats->custom_plan_executions);
  }

  // 3. Post-DDL `REPEATABLE READ` DML writes (`INSERT`, `UPDATE`, `DELETE`,
  //    `SELECT ... FOR UPDATE`) MUST all fail with `40001
  //    SERIALIZATION_FAILURE`.
  const std::vector<std::string> fenced_dmls = {
      "INSERT INTO t_alt VALUES (3, 30)",
      "UPDATE t_alt SET v = 99 WHERE id = 1",
      "DELETE FROM t_alt WHERE id = 1",
      "SELECT id FROM t_alt WHERE id = 1 FOR UPDATE",
      "INSERT INTO t_drop VALUES (2, 200)",
      "UPDATE t_trunc SET v = 201 WHERE id = 1",
      "DELETE FROM t_ren WHERE id = 1",
  };
  for (const std::string& dml : fenced_dmls) {
    ASSERT_TRUE(s_rr->Execute("SAVEPOINT sp_fenced").ok());
    auto res = s_rr->Execute(dml);
    ASSERT_FALSE(res.ok()) << "Expected 40001 for: " << dml;
    EXPECT_EQ(res.status().sql_state(), SqlState::SERIALIZATION_FAILURE)
        << "SQL: " << dml << " msg: " << res.status().message();
    ASSERT_TRUE(s_rr->Execute("ROLLBACK TO SAVEPOINT sp_fenced").ok());
  }

  ASSERT_TRUE(s_rr->Execute("COMMIT").ok());

  // 4. Once the long reader finishes, `RunVacuum()` prunes `committed_history_`
  //    back down to strictly 1 snapshot without requiring another DDL commit.
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_EQ(db->catalog()->SnapshotHistorySize(), 1u);
}

TEST(TransactionalDdlTest,
     ReadCommittedFreshnessHistoricalRenameDualMdlAndSchemaHistoryCap) {
  ScopedTempDir tmp("rocksql_mvcc_rc_fresh_rename_mdl_cap_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s_ddl = db->CreateSession();
  auto s_rc = db->CreateSession();
  auto s_rr = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(s_ddl->Execute("CREATE TABLE base_rc (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO base_rc VALUES (1)").ok());
  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE ren_rc (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO ren_rc VALUES (1, 77)").ok());

  // 1. Explicit `READ COMMITTED` transaction sees DDL (`CREATE TABLE` and
  //    `RENAME TABLE`) committed between Statement 1 and Statement 2 across
  //    Simple Query, plain `EXPLAIN`, `EXPLAIN ANALYZE`, and Extended Query
  //    (`Parse`/`Bind`/`Execute`).
  ASSERT_TRUE(s_rc->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  EXPECT_EQ(QueryInt8Scalar(s_rc.get(), "SELECT COUNT(*) FROM base_rc"), 1);

  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE new_rc (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO new_rc VALUES (1, 42)").ok());
  ASSERT_TRUE(s_ddl->Execute("ALTER TABLE ren_rc RENAME TO ren_rc_new").ok());

  // Plain `EXPLAIN` (before `BeginStatement()` refreshes `read_ts_`) MUST bind
  // against `LatestSnapshotWithRyow(active_txn)` and succeed on `new_rc`!
  auto exp_new = s_rc->Execute("EXPLAIN SELECT v FROM new_rc WHERE id = 1");
  ASSERT_TRUE(exp_new.ok()) << exp_new.status().message();
  ASSERT_FALSE(exp_new.value().empty());
  ASSERT_FALSE(exp_new.value()[0].rows.empty());

  auto exp_analyze_new =
      s_rc->Execute("EXPLAIN ANALYZE SELECT v FROM new_rc WHERE id = 1");
  ASSERT_TRUE(exp_analyze_new.ok()) << exp_analyze_new.status().message();

  EXPECT_EQ(QueryInt4Scalar(s_rc.get(), "SELECT v FROM new_rc WHERE id = 1"),
            42);
  EXPECT_EQ(
      QueryInt4Scalar(s_rc.get(), "SELECT v FROM ren_rc_new WHERE id = 1"), 77);
  ASSERT_TRUE(
      s_rc->Parse("p_new_rc", "SELECT v FROM new_rc WHERE id = $1", {}).ok());
  ASSERT_TRUE(s_rc->BindText("", "p_new_rc", {"1"}).ok());
  auto ext_rc = s_rc->ExecutePortal("", 0);
  ASSERT_TRUE(ext_rc.ok()) << ext_rc.status().message();
  ASSERT_EQ(ext_rc.value().rows.size(), 1u);
  EXPECT_EQ(ext_rc.value().rows[0][0].GetInt4(), 42);
  ASSERT_TRUE(s_rc->Execute("COMMIT").ok());

  // 2. Historical `REPEATABLE READ` `SELECT` after `RENAME orig_t -> moved_t`
  //    acquires `ACCESS_SHARE` MDL on `moved_t` (strictly in canonical order)
  //    fencing concurrent `DROP TABLE moved_t` until `s_rr` finishes!
  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE orig_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO orig_t VALUES (1, 555)").ok());

  ASSERT_TRUE(s_rr->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  EXPECT_EQ(QueryInt8Scalar(s_rr.get(), "SELECT COUNT(*) FROM base_rc"), 1);

  ASSERT_TRUE(s_ddl->Execute("ALTER TABLE orig_t RENAME TO moved_t").ok());

  EXPECT_EQ(QueryInt4Scalar(s_rr.get(), "SELECT v FROM orig_t WHERE id = 1"),
            555);

  std::promise<Result<std::vector<QueryResult>>> drop_promise;
  auto drop_future = drop_promise.get_future();
  std::thread drop_thread(
      [&]() { drop_promise.set_value(s_ddl->Execute("DROP TABLE moved_t")); });

  // `s_ddl`'s `DROP TABLE moved_t` MUST block on `AccessExclusiveLock` because
  // `s_rr` dual-locked `moved_t` with `AccessShareLock`.
  ASSERT_TRUE(WaitForLockEntry(obs.get(), s_ddl->conn_id(),
                               "AccessExclusiveLock", /*granted=*/false));
  EXPECT_EQ(drop_future.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);

  ASSERT_TRUE(s_rr->Execute("COMMIT").ok());
  auto drop_res = drop_future.get();
  drop_thread.join();
  ASSERT_TRUE(drop_res.ok()) << drop_res.status().message();

  // 3. `schema_history` cap (`kMaxSchemaHistoryVersions = 256`): on the 257th
  //    metadata-only evolution without an intervening rewrite, `ALTER TABLE`
  //    forces a full rewrite, resetting `schema_history` cleanly while
  //    preserving existing rows; and `TRUNCATE TABLE` also clears
  //    `schema_history`.
  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE cap_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s_ddl->Execute("INSERT INTO cap_t VALUES (1, 9)").ok());

  for (size_t i = 0; i < 129; ++i) {
    const std::string col = "c_" + std::to_string(i);
    ASSERT_TRUE(
        s_ddl->Execute("ALTER TABLE cap_t ADD COLUMN " + col + " INT DEFAULT 1")
            .ok());
    ASSERT_TRUE(s_ddl->Execute("ALTER TABLE cap_t DROP COLUMN " + col).ok());
    auto tbl_now = db->catalog()->GetTable("public", "cap_t").value();
    EXPECT_LE(tbl_now->schema_history.size(), kMaxSchemaHistoryVersions);
  }
  // 129 ADD + 129 DROP = 258 evolutions: 257th triggered forced rewrite, so
  // `schema_history` holds at most 1 entry (`258 - 257 = 1`) and row `(1, 9)`
  // survived intact.
  EXPECT_LE(
      db->catalog()->GetTable("public", "cap_t").value()->schema_history.size(),
      1u);
  EXPECT_EQ(QueryInt4Scalar(s_ddl.get(), "SELECT v FROM cap_t WHERE id = 1"),
            9);

  ASSERT_TRUE(
      s_ddl->Execute("ALTER TABLE cap_t ADD COLUMN extra INT DEFAULT 3").ok());
  EXPECT_FALSE(db->catalog()
                   ->GetTable("public", "cap_t")
                   .value()
                   ->schema_history.empty());
  ASSERT_TRUE(s_ddl->Execute("TRUNCATE TABLE cap_t").ok());
  EXPECT_TRUE(db->catalog()
                  ->GetTable("public", "cap_t")
                  .value()
                  ->schema_history.empty());

  // 4. Concurrent `REPEATABLE READ` prepared queries running alongside a
  //    concurrent DDL thread creating/dropping unrelated tables and adding an
  //    index on `pc_t`: `PlanCacheManager` never poisons cached plans or
  //    corrupts query results, and post-DDL fresh executions adopt the new
  //    index cleanly.
  ASSERT_TRUE(
      s_ddl->Execute("CREATE TABLE pc_t (id INT PRIMARY KEY, k INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s_ddl
          ->Execute(
              "INSERT INTO pc_t SELECT g, g FROM generate_series(1, 500) AS g")
          .ok());
  ASSERT_TRUE(s_ddl->Execute("ANALYZE pc_t").ok());

  auto s_q = db->CreateSession();
  ASSERT_TRUE(s_q->Parse("q_pc", "SELECT id FROM pc_t WHERE k = $1", {}).ok());

  std::atomic<bool> ddl_done{false};
  std::thread ddl_worker([&]() {
    auto s_bg = db->CreateSession();
    for (int i = 0; i < 6; ++i) {
      const std::string t = "bg_ddl_" + std::to_string(i);
      EXPECT_TRUE(
          s_bg->Execute("CREATE TABLE " + t + " (id INT PRIMARY KEY)").ok());
      if (i == 3) {
        EXPECT_TRUE(s_bg->Execute("CREATE INDEX idx_pc_t_k ON pc_t (k)").ok());
      }
      EXPECT_TRUE(s_bg->Execute("DROP TABLE " + t).ok());
    }
    ddl_done.store(true, std::memory_order_release);
  });

  // Repeatedly run `q_pc` inside short `REPEATABLE READ` blocks while
  // `ddl_worker` concurrently bumps `ddl_epoch` and creates `idx_pc_t_k`.
  for (int iter = 0; iter < 15 || !ddl_done.load(std::memory_order_acquire);
       ++iter) {
    ASSERT_TRUE(s_q->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
    const int target_k = (iter % 500) + 1;
    ASSERT_TRUE(s_q->BindText("", "q_pc", {std::to_string(target_k)}).ok());
    auto qr = s_q->ExecutePortal("", 0);
    ASSERT_TRUE(qr.ok()) << qr.status().message();
    ASSERT_EQ(qr.value().rows.size(), 1u);
    EXPECT_EQ(qr.value().rows[0][0].GetInt4(), target_k);
    ASSERT_TRUE(s_q->Execute("COMMIT").ok());
    if (iter > 200) {
      break;
    }
  }
  ddl_worker.join();

  // After all concurrent DDL finishes, executing `q_pc` on a fresh snapshot
  // still returns exact results and `EXPLAIN` utilizes `idx_pc_t_k`.
  ASSERT_TRUE(s_q->BindText("", "q_pc", {"42"}).ok());
  auto final_qr = s_q->ExecutePortal("", 0);
  ASSERT_TRUE(final_qr.ok()) << final_qr.status().message();
  ASSERT_EQ(final_qr.value().rows.size(), 1u);
  EXPECT_EQ(final_qr.value().rows[0][0].GetInt4(), 42);
  auto exp_idx = s_q->Execute("EXPLAIN SELECT id FROM pc_t WHERE k = 42");
  ASSERT_TRUE(exp_idx.ok()) << exp_idx.status().message();
  std::string exp_text;
  for (const auto& row : exp_idx.value()[0].rows) {
    exp_text += row[0].GetText();
    exp_text.push_back('\n');
  }
  EXPECT_NE(exp_text.find("idx_pc_t_k"), std::string::npos) << exp_text;
}

}  // namespace
