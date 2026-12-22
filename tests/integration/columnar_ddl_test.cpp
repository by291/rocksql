// =============================================================================
// tests/integration/columnar_ddl_test.cpp — Native PAX Columnar Replica DDL
// =============================================================================
//
// End-to-end integration tests covering PostgreSQL-native manual columnar
// replica DDL (`CREATE TABLE ... WITH (...)`, `ALTER TABLE ... SET/RESET (...)`)
// and full DDL lifecycle integration:
//   1. `CREATE TABLE ... WITH (columnar_mode = 'replica', ...)` across autocommit,
//      multi-statement `BEGIN ... INSERT ... COMMIT`, `ROLLBACK` zero-orphan
//      guarantees, savepoints, and same-txn create-then-drop.
//   2. Online non-blocking `ALTER TABLE ... SET (columnar_mode = 'replica')`
//      backfill under concurrent `REPEATABLE READ` OLTP `INSERT`/`UPDATE`
//      writers (asserting zero `40001` aborts, zero `schema_epoch` bumps, and
//      100% row parity) plus online reconfiguration (`compression` /
//      `row_group_rows`).
//   3. `ALTER TABLE ... SET (columnar_mode = 'none')` & `RESET (...)`,
//      `PlanCacheManager` invalidation via `replica_epoch`, idempotent no-ops,
//      and `VACUUM` directory reclamation through `DeferredDropQueue`.
//   4. Strict option validation (`22023`), explicit-transaction rejection
//      (`25001`), and `SHARE_UPDATE_EXCLUSIVE` vs `EXCLUSIVE` MDL
//      classification.
//   5. Complete DDL lifecycle on a replica-enabled table: O(1) `ADD COLUMN` &
//      `DROP COLUMN`, all full-table rewrites (`ALTER COLUMN TYPE`, `DROP
//      PRIMARY KEY`, `ADD PRIMARY KEY`, `ADD COLUMN ... SERIAL`, `DROP COLUMN
//      <pk> CASCADE`), `TRUNCATE TABLE`, `RESYNC_REQUIRED` historical MVCC
//      fallback, `DROP TABLE`, and `pg_catalog.rocksql_columnar_replicas`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/mdl_extractor.hpp"
#include "server/plan_cache_manager.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
  fs::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(fs::temp_directory_path() /
             (name + "_" + std::to_string(next_id_++))) {
    std::error_code ec;
    fs::remove_all(path, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }

 private:
  static inline std::atomic<uint64_t> next_id_{1};
};

DbConfig MakeTestConfig(const fs::path& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  return cfg;
}

QueryResult MustExec(Session* sess, const std::string& sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  ["
                        << SqlStateCode(res.status().sql_state()) << "] "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

void ExpectSqlError(Session* sess, const std::string& sql, SqlState expected) {
  auto res = sess->Execute(sql);
  ASSERT_FALSE(res.ok()) << "Expected SQL error " << SqlStateCode(expected)
                         << " for: " << sql;
  EXPECT_EQ(res.status().sql_state(), expected)
      << "SQL: " << sql << "\n  actual: ["
      << SqlStateCode(res.status().sql_state()) << "] "
      << res.status().message();
}

// Counts subdirectories under `<data_dir>/columnar/`.
size_t CountReplicaDirs(const Database& db) {
  const fs::path root(db.columnar_manager()->ColumnarRootDir());
  std::error_code ec;
  if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    if (!ec && entry.is_directory(ec)) {
      ++count;
    }
  }
  return count;
}

// Scans all visible user columns of `table_name` directly through
// `ColumnarScanSession` in a fresh read-only transaction.
std::vector<std::vector<Value>> ScanAllViaColumnar(
    Database* db, const std::string& table_name) {
  auto tbl_res = db->catalog()->GetTable("public", table_name);
  EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  if (!tbl_res.ok()) {
    return {};
  }
  const std::shared_ptr<const TableCatalogEntry> table = tbl_res.value();

  EXPECT_TRUE(db->columnar_manager()->SyncTableNow(table->table_id).ok());

  auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                      AccessMode::READ_ONLY);
  EXPECT_NE(txn, nullptr);

  TableScanRequest req;
  req.table = table;
  req.txn = txn.get();
  const size_t user_cols = table->has_hidden_rowid ? (table->columns.size() - 1)
                                                   : table->columns.size();
  req.projected_col_indices.reserve(user_cols);
  for (size_t i = 0; i < user_cols; ++i) {
    req.projected_col_indices.push_back(static_cast<uint32_t>(i));
  }

  ColumnarScanSession sess(db->columnar_manager());
  Status open_st = sess.Open(req);
  EXPECT_TRUE(open_st.ok()) << open_st.message();
  EXPECT_FALSE(sess.NeedsRowStoreFallback());

  std::vector<std::vector<Value>> rows;
  if (open_st.ok() && !sess.NeedsRowStoreFallback()) {
    EXPECT_TRUE(sess.OpenWorker(0, 1).ok());
    DataChunk chunk;
    for (;;) {
      Status st = sess.NextChunk(0, &chunk);
      EXPECT_TRUE(st.ok()) << st.message();
      if (!st.ok() || chunk.size() == 0) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        std::vector<Value> row;
        row.reserve(chunk.column_count());
        for (size_t c = 0; c < chunk.column_count(); ++c) {
          row.push_back(chunk.data(c).GetValue(r));
        }
        rows.push_back(std::move(row));
      }
    }
    sess.CloseWorker(0);
    sess.Close();
  }

  db->txn_manager()->Abort(txn.get());
  return rows;
}

}  // namespace

// =============================================================================
// 1. CREATE TABLE ... WITH (columnar_mode = 'replica', ...): Autocommit, Multi-Stmt
//    Transaction, Savepoints, Create-Then-Drop, and Rollback Zero-Orphan Check
// =============================================================================

TEST(ColumnarDdlTest,
     CreateTableWithReloptionsAutocommitTransactionalAndRollback) {
  ScopedTempDir tmp("col_ddl_create");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1a. Autocommit `CREATE TABLE ... WITH (...)`.
  MustExec(sess.get(),
           "CREATE TABLE t_auto (id INT PRIMARY KEY, v TEXT) "
           "WITH (columnar_mode = 'replica', columnar_compression = 'lz4', "
           "columnar_row_group_rows = 4096)");

  auto t_auto_res = db->catalog()->GetTable("public", "t_auto");
  ASSERT_TRUE(t_auto_res.ok());
  const auto& t_auto = *t_auto_res.value();
  ASSERT_TRUE(t_auto.HasReadyColumnarReplica());
  ASSERT_TRUE(t_auto.columnar_options.has_value());
  EXPECT_GT(t_auto.columnar_replica->replica_id, 0u);
  EXPECT_EQ(t_auto.columnar_options->compression, ColumnarCompression::LZ4);
  EXPECT_EQ(t_auto.columnar_options->row_group_target_rows, 4096u);

  const uint64_t auto_rid = t_auto.columnar_replica->replica_id;
  ASSERT_NE(db->columnar_manager()->GetReplica(t_auto.table_id), nullptr);

  // `CREATE TABLE IF NOT EXISTS` on an already existing table must be a no-op
  // and preserve the existing replica ID and options untouched.
  MustExec(sess.get(),
           "CREATE TABLE IF NOT EXISTS t_auto (id INT PRIMARY KEY, v TEXT) "
           "WITH (columnar_mode = 'replica', columnar_compression = 'none')");
  auto t_auto_after = db->catalog()->GetTable("public", "t_auto");
  ASSERT_TRUE(t_auto_after.ok());
  EXPECT_EQ(t_auto_after.value()->columnar_replica->replica_id, auto_rid);
  ASSERT_TRUE(t_auto_after.value()->columnar_options.has_value());
  EXPECT_EQ(t_auto_after.value()->columnar_options->compression,
            ColumnarCompression::LZ4);

  // Insert rows and verify live ChangeStream sync + ColumnarScanSession parity.
  MustExec(sess.get(),
           "INSERT INTO t_auto VALUES (1, 'one'), (2, 'two'), (3, 'three')");
  auto rows_auto = ScanAllViaColumnar(db.get(), "t_auto");
  ASSERT_EQ(rows_auto.size(), 3u);
  std::sort(rows_auto.begin(), rows_auto.end(),
            [](const auto& a, const auto& b) {
              return a[0].GetInt4() < b[0].GetInt4();
            });
  EXPECT_EQ(rows_auto[0][1].GetText(), "one");
  EXPECT_EQ(rows_auto[2][1].GetText(), "three");

  // Verify `pg_catalog.rocksql_columnar_replicas` reports accurate telemetry.
  QueryResult view_qr = MustExec(
      sess.get(),
      "SELECT table_name, replica_id, state, compression, "
      "row_group_target_rows "
      "FROM pg_catalog.rocksql_columnar_replicas WHERE table_name = 't_auto'");
  ASSERT_EQ(view_qr.rows.size(), 1u);
  EXPECT_EQ(view_qr.rows[0][0].GetText(), "t_auto");
  EXPECT_EQ(static_cast<uint64_t>(view_qr.rows[0][1].GetInt8()), auto_rid);
  EXPECT_EQ(view_qr.rows[0][2].GetText(), "READY");
  EXPECT_EQ(view_qr.rows[0][3].GetText(), "lz4");
  EXPECT_EQ(view_qr.rows[0][4].GetInt4(), 4096);

  // 1b. Multi-statement `BEGIN; CREATE TABLE ... WITH (columnar_mode = 'replica');
  //     INSERT ...; COMMIT;` captures 100% of same-txn inserts strictly on
  //     commit (and creates zero replica before commit).
  const size_t replicas_before_tx =
      db->columnar_manager()->ActiveReplicaCount();
  const size_t dirs_before_tx = CountReplicaDirs(*db);

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(),
           "CREATE TABLE t_txn (id INT PRIMARY KEY, v TEXT) "
           "WITH (columnar_mode = 'replica')");
  MustExec(
      sess.get(),
      "INSERT INTO t_txn VALUES (10, 'alpha'), (20, 'beta'), (30, 'gamma')");
  EXPECT_EQ(db->columnar_manager()->ActiveReplicaCount(), replicas_before_tx);
  EXPECT_EQ(CountReplicaDirs(*db), dirs_before_tx);
  MustExec(sess.get(), "COMMIT");

  auto t_txn_res = db->catalog()->GetTable("public", "t_txn");
  ASSERT_TRUE(t_txn_res.ok());
  ASSERT_TRUE(t_txn_res.value()->HasReadyColumnarReplica());
  EXPECT_NE(db->columnar_manager()->GetReplica(t_txn_res.value()->table_id),
            nullptr);

  auto rows_txn = ScanAllViaColumnar(db.get(), "t_txn");
  ASSERT_EQ(rows_txn.size(), 3u);
  std::sort(rows_txn.begin(), rows_txn.end(), [](const auto& a, const auto& b) {
    return a[0].GetInt4() < b[0].GetInt4();
  });
  EXPECT_EQ(rows_txn[0][0].GetInt4(), 10);
  EXPECT_EQ(rows_txn[1][0].GetInt4(), 20);
  EXPECT_EQ(rows_txn[2][0].GetInt4(), 30);

  // 1c. `ROLLBACK` leaves zero live replicas and zero orphan directories.
  const size_t replicas_before_rb =
      db->columnar_manager()->ActiveReplicaCount();
  const size_t dirs_before_rb = CountReplicaDirs(*db);

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(),
           "CREATE TABLE t_rb (id INT PRIMARY KEY, v TEXT) "
           "WITH (columnar_mode = 'replica')");
  MustExec(sess.get(), "INSERT INTO t_rb VALUES (1, 'ghost')");
  MustExec(sess.get(), "ROLLBACK");

  EXPECT_FALSE(db->catalog()->GetTable("public", "t_rb").ok());
  EXPECT_EQ(db->columnar_manager()->ActiveReplicaCount(), replicas_before_rb);
  EXPECT_EQ(CountReplicaDirs(*db), dirs_before_rb);

  // 1d. Savepoint unwinding: `DROP TABLE` rolled back to savepoint preserves
  //     post-commit columnar replica activation.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(),
           "CREATE TABLE t_sp (id INT PRIMARY KEY) "
           "WITH (columnar_mode = 'replica')");
  MustExec(sess.get(), "SAVEPOINT sp1");
  MustExec(sess.get(), "DROP TABLE t_sp");
  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT sp1");
  MustExec(sess.get(), "INSERT INTO t_sp VALUES (99)");
  MustExec(sess.get(), "COMMIT");

  auto rows_sp = ScanAllViaColumnar(db.get(), "t_sp");
  ASSERT_EQ(rows_sp.size(), 1u);
  EXPECT_EQ(rows_sp[0][0].GetInt4(), 99);

  // 1e. Same-transaction create-then-drop commits with zero orphan replica.
  const size_t replicas_before_ctd =
      db->columnar_manager()->ActiveReplicaCount();
  const size_t dirs_before_ctd = CountReplicaDirs(*db);

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(),
           "CREATE TABLE t_ctd (id INT PRIMARY KEY) "
           "WITH (columnar_mode = 'replica')");
  MustExec(sess.get(), "DROP TABLE t_ctd");
  MustExec(sess.get(), "COMMIT");

  EXPECT_EQ(db->columnar_manager()->ActiveReplicaCount(), replicas_before_ctd);
  EXPECT_EQ(CountReplicaDirs(*db), dirs_before_ctd);
}

// =============================================================================
// 2. Online Non-Blocking `ALTER TABLE SET (columnar_mode = 'replica')` Backfill
//    Under Concurrent `REPEATABLE READ` OLTP Writers (Zero `40001` Aborts)
// =============================================================================

TEST(ColumnarDdlTest,
     AlterTableOnlineBackfillConcurrentRepeatableReadAndReconfigure) {
  ScopedTempDir tmp("col_ddl_online_backfill");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto ddl_sess = db->CreateSession();

  MustExec(ddl_sess.get(),
           "CREATE TABLE orders (id INT PRIMARY KEY, amount INT, tag TEXT)");

  // Seed 1,500 initial rows before enabling the columnar replica.
  {
    std::string sql = "INSERT INTO orders VALUES ";
    for (int i = 1; i <= 1500; ++i) {
      if (i > 1)
        sql += ",";
      sql += "(" + std::to_string(i) + "," + std::to_string(i * 10) +
             ",'seed_" + std::to_string(i % 16) + "')";
    }
    MustExec(ddl_sess.get(), sql);
  }

  auto tbl_before = db->catalog()->GetTable("public", "orders");
  ASSERT_TRUE(tbl_before.ok());
  const uint32_t tid = tbl_before.value()->table_id;
  const uint64_t schema_epoch_before = db->catalog()->GetTableSchemaEpoch(tid);
  const uint64_t replica_epoch_before =
      db->catalog()->GetTableReplicaEpoch(tid);

  // Open a `REPEATABLE READ` OLTP writer strictly BEFORE `ALTER TABLE` starts,
  // execute an `INSERT` + `UPDATE`, and commit it strictly AFTER `ALTER TABLE`
  // finishes — proving zero `40001` abort from `replica_only = true`!
  auto span_rr_sess = db->CreateSession();
  MustExec(span_rr_sess.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  MustExec(span_rr_sess.get(),
           "INSERT INTO orders VALUES (900001, 777, 'spanning_rr')");
  MustExec(span_rr_sess.get(), "UPDATE orders SET amount = 99999 WHERE id = 1");

  // Concurrently hammer `orders` with `REPEATABLE READ` `INSERT`/`UPDATE`
  // transactions while `ALTER TABLE orders SET (columnar_mode = 'replica', ...)`
  // runs online backfill under `SHARE_UPDATE_EXCLUSIVE` MDL!
  std::atomic<bool> stop_writers{false};
  std::atomic<int> serialization_errors{0};
  std::atomic<int> other_errors{0};
  std::atomic<int> committed_writes{0};

  std::thread oltp_writer([&]() {
    auto w_sess = db->CreateSession();
    int seq = 0;
    while (!stop_writers.load(std::memory_order_acquire) || seq < 40) {
      ++seq;
      const int new_id = 100000 + seq;
      const int upd_id = 2 + (seq % 200);

      auto b = w_sess->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ");
      if (!b.ok()) {
        ++other_errors;
        continue;
      }
      auto ins = w_sess->Execute("INSERT INTO orders VALUES (" +
                                 std::to_string(new_id) + "," +
                                 std::to_string(seq) + ",'concurrent')");
      auto upd =
          w_sess->Execute("UPDATE orders SET amount = amount + 1 WHERE id = " +
                          std::to_string(upd_id));
      if (!ins.ok() || !upd.ok()) {
        const Status err = !ins.ok() ? ins.status() : upd.status();
        if (err.sql_state() == SqlState::SERIALIZATION_FAILURE) {
          ++serialization_errors;
        } else {
          ++other_errors;
        }
        (void)w_sess->Execute("ROLLBACK");
        continue;
      }
      auto c = w_sess->Execute("COMMIT");
      if (!c.ok()) {
        if (c.status().sql_state() == SqlState::SERIALIZATION_FAILURE) {
          ++serialization_errors;
        } else {
          ++other_errors;
        }
        (void)w_sess->Execute("ROLLBACK");
        continue;
      }
      ++committed_writes;
      if (seq >= 200) {
        break;
      }
    }
  });

  // Run online non-blocking backfill while concurrent OLTP writes are active!
  MustExec(ddl_sess.get(),
           "ALTER TABLE orders SET (columnar_mode = 'replica', "
           "columnar_compression = 'zstd', columnar_row_group_rows = 2048)");

  stop_writers.store(true, std::memory_order_release);
  oltp_writer.join();

  // Commit the spanning `REPEATABLE READ` writer opened before `ALTER TABLE`.
  MustExec(span_rr_sess.get(), "COMMIT");

  EXPECT_EQ(serialization_errors.load(), 0);
  EXPECT_EQ(other_errors.load(), 0);
  EXPECT_GE(committed_writes.load(), 40);

  // `schema_epoch` MUST remain untouched while `replica_epoch` incremented!
  EXPECT_EQ(db->catalog()->GetTableSchemaEpoch(tid), schema_epoch_before);
  EXPECT_EQ(db->catalog()->GetTableReplicaEpoch(tid), replica_epoch_before + 1);

  auto tbl_enabled = db->catalog()->GetTableById(tid);
  ASSERT_TRUE(tbl_enabled.ok());
  ASSERT_TRUE(tbl_enabled.value()->HasReadyColumnarReplica());
  const uint64_t rid1 = tbl_enabled.value()->columnar_replica->replica_id;
  ASSERT_NE(db->columnar_manager()->GetReplica(tid), nullptr);

  // Assert exact 100% row-by-row parity between `ColumnarScanSession` and SQL
  // RowStore `SELECT` (zero missed concurrent inserts or updates!).
  QueryResult sql_rows = MustExec(
      ddl_sess.get(), "SELECT id, amount, tag FROM orders ORDER BY id");
  auto col_rows = ScanAllViaColumnar(db.get(), "orders");
  std::sort(col_rows.begin(), col_rows.end(), [](const auto& a, const auto& b) {
    return a[0].GetInt4() < b[0].GetInt4();
  });

  ASSERT_EQ(col_rows.size(), sql_rows.rows.size());
  for (size_t i = 0; i < sql_rows.rows.size(); ++i) {
    ASSERT_EQ(col_rows[i].size(), 3u);
    EXPECT_EQ(col_rows[i][0], sql_rows.rows[i][0]) << "row " << i << " col 0";
    EXPECT_EQ(col_rows[i][1], sql_rows.rows[i][1]) << "row " << i << " col 1";
    EXPECT_EQ(col_rows[i][2], sql_rows.rows[i][2]) << "row " << i << " col 2";
  }

  // Online reconfiguration (`compression` + `row_group_rows` change on enabled
  // replica) rotates `replica_id`, preserves all rows, and retires `rid1`.
  const std::string rid1_dir = db->columnar_manager()->ReplicaDirPath(rid1);
  ASSERT_TRUE(fs::exists(rid1_dir));

  MustExec(ddl_sess.get(),
           "ALTER TABLE orders SET (columnar_compression = 'lz4', "
           "columnar_row_group_rows = 4096)");

  auto tbl_reconf = db->catalog()->GetTableById(tid);
  ASSERT_TRUE(tbl_reconf.ok());
  ASSERT_TRUE(tbl_reconf.value()->HasReadyColumnarReplica());
  const uint64_t rid2 = tbl_reconf.value()->columnar_replica->replica_id;
  EXPECT_GT(rid2, rid1);
  ASSERT_TRUE(tbl_reconf.value()->columnar_options.has_value());
  EXPECT_EQ(tbl_reconf.value()->columnar_options->compression,
            ColumnarCompression::LZ4);
  EXPECT_EQ(tbl_reconf.value()->columnar_options->row_group_target_rows, 4096u);
  EXPECT_EQ(db->catalog()->GetTableSchemaEpoch(tid), schema_epoch_before);

  auto col_rows_reconf = ScanAllViaColumnar(db.get(), "orders");
  EXPECT_EQ(col_rows_reconf.size(), sql_rows.rows.size());

  // `VACUUM` reclaims the retired `rid1` directory via `DeferredDropQueue`.
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(rid1_dir));
  EXPECT_TRUE(fs::exists(db->columnar_manager()->ReplicaDirPath(rid2)));

  // `RESET (columnar_compression)` resets back to default `'zstd'`.
  MustExec(ddl_sess.get(), "ALTER TABLE orders RESET (columnar_compression)");
  auto tbl_reset_comp = db->catalog()->GetTableById(tid);
  ASSERT_TRUE(tbl_reset_comp.ok());
  ASSERT_TRUE(tbl_reset_comp.value()->columnar_options.has_value());
  EXPECT_EQ(tbl_reset_comp.value()->columnar_options->compression,
            ColumnarCompression::ZSTD);
  EXPECT_GT(tbl_reset_comp.value()->columnar_replica->replica_id, rid2);
}

// =============================================================================
// 3. Disable (`SET (columnar_mode = 'none')` / `RESET (columnar_mode)`),
//    `PlanCacheManager` Invalidation, and `VACUUM` Reclamation
// =============================================================================

TEST(ColumnarDdlTest,
     AlterTableDisableResetPlanCacheInvalidationAndVacuumReclaim) {
  ScopedTempDir tmp("col_ddl_disable_reset");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE items (id INT PRIMARY KEY, price INT) "
           "WITH (columnar_mode = 'replica')");
  MustExec(sess.get(), "INSERT INTO items VALUES (1, 100), (2, 200)");

  auto tbl_res = db->catalog()->GetTable("public", "items");
  ASSERT_TRUE(tbl_res.ok());
  const uint32_t tid = tbl_res.value()->table_id;
  const uint64_t rid1 = tbl_res.value()->columnar_replica->replica_id;
  const std::string rid1_dir = db->columnar_manager()->ReplicaDirPath(rid1);
  ASSERT_TRUE(fs::exists(rid1_dir));

  // Build a `PlanDependencySet` capturing `{schema_epoch, replica_epoch}`
  // (the exact mechanism `PlanCacheManager` validates on cached plans).
  const CatalogView cat_view(db->catalog(), nullptr);
  PlanDependencySet dep_set;
  dep_set.validated_ddl_epoch = cat_view.ddl_epoch();
  dep_set.tables.push_back(TableEpochDep{
      tid,
      cat_view.GetTableSchemaEpoch(tid),
      cat_view.GetTableReplicaEpoch(tid),
  });
  ASSERT_TRUE(PlanCacheManager::ValidateDependencies(cat_view, &dep_set));

  const uint64_t schema_epoch_before = db->catalog()->GetTableSchemaEpoch(tid);

  // Disable via `ALTER TABLE ... SET (columnar_mode = 'none')`.
  MustExec(sess.get(), "ALTER TABLE items SET (columnar_mode = 'none')");

  EXPECT_EQ(db->catalog()->GetTableSchemaEpoch(tid), schema_epoch_before);
  EXPECT_FALSE(PlanCacheManager::ValidateDependencies(cat_view, &dep_set));
  EXPECT_EQ(db->columnar_manager()->GetReplica(tid), nullptr);

  QueryResult view_qr = MustExec(
      sess.get(), "SELECT * FROM pg_catalog.rocksql_columnar_replicas");
  EXPECT_TRUE(view_qr.rows.empty());

  // Idempotent no-op when already disabled.
  MustExec(sess.get(), "ALTER TABLE items SET (columnar_mode = 'none')");
  MustExec(sess.get(), "ALTER TABLE items RESET (columnar_mode)");

  // `VACUUM` physically reclaims `<data_dir>/columnar/r_<rid1>/`.
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(rid1_dir));

  // Re-enable and disable via `ALTER TABLE ... RESET (columnar_mode)`.
  MustExec(sess.get(), "ALTER TABLE items SET (columnar_mode = 'replica')");
  auto tbl_re = db->catalog()->GetTableById(tid);
  ASSERT_TRUE(tbl_re.ok());
  ASSERT_TRUE(tbl_re.value()->HasReadyColumnarReplica());
  const uint64_t rid2 = tbl_re.value()->columnar_replica->replica_id;
  const std::string rid2_dir = db->columnar_manager()->ReplicaDirPath(rid2);
  ASSERT_TRUE(fs::exists(rid2_dir));

  MustExec(sess.get(), "ALTER TABLE items RESET (columnar_mode)");
  EXPECT_EQ(db->columnar_manager()->GetReplica(tid), nullptr);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(rid2_dir));
}

// =============================================================================
// 4. Option Validation (`22023`), Explicit-Txn Rejection (`25001`), Canonical
//    `'replica'` / `'none'` Forms, and MDL Classification
//    (`SHARE_UPDATE_EXCLUSIVE` vs `EXCLUSIVE`)
// =============================================================================

TEST(ColumnarDdlTest, ReloptionsValidationMdlClassificationAndInTxnRejection) {
  ScopedTempDir tmp("col_ddl_validation");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Unknown option on `CREATE TABLE` (`22023`).
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad1 (id INT) WITH (unknown_opt = on)",
                 SqlState::INVALID_PARAMETER_VALUE);

  // Duplicate/conflicting keys (`22023`).
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad2 (id INT) "
                 "WITH (columnar_mode = 'replica', columnar_mode = 'none')",
                 SqlState::INVALID_PARAMETER_VALUE);

  // Invalid `columnar_mode` values (`22023`).
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad3 (id INT) WITH (columnar_mode = 'maybe')",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad4 (id INT) WITH (columnar_mode = 2)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad5 (id INT) WITH (columnar_mode = 1.5)",
                 SqlState::INVALID_PARAMETER_VALUE);

  // Invalid compression codec & wrong type (`22023`).
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad6 (id INT) "
                 "WITH (columnar_mode = 'replica', columnar_compression = 'gzip')",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad7 (id INT) "
                 "WITH (columnar_mode = 'replica', columnar_compression = 123)",
                 SqlState::INVALID_PARAMETER_VALUE);

  // Out-of-range and wrong-type `columnar_row_group_rows` (`22023`).
  ExpectSqlError(sess.get(),
                 "CREATE TABLE bad8 (id INT) "
                 "WITH (columnar_mode = 'replica', columnar_row_group_rows = 512)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(
      sess.get(),
      "CREATE TABLE bad9 (id INT) "
      "WITH (columnar_mode = 'replica', columnar_row_group_rows = 2000000)",
      SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(
      sess.get(),
      "CREATE TABLE bad10 (id INT) "
      "WITH (columnar_mode = 'replica', columnar_row_group_rows = '4096')",
      SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(
      sess.get(),
      "CREATE TABLE bad11 (id INT) "
      "WITH (columnar_mode = 'replica', columnar_row_group_rows = 4096.5)",
      SqlState::INVALID_PARAMETER_VALUE);

  // Configuring compression without enabling replica (`22023`).
  ExpectSqlError(
      sess.get(),
      "CREATE TABLE bad12 (id INT) WITH (columnar_compression = 'lz4')",
      SqlState::INVALID_PARAMETER_VALUE);

  // Removed legacy SQL `columnar_replica` option is rejected (`22023`).
  ExpectSqlError(
      sess.get(),
      "CREATE TABLE bad_legacy (id INT) WITH (columnar_replica = on)",
      SqlState::INVALID_PARAMETER_VALUE);

  // Canonical `columnar_mode` forms (`'replica'` vs `'none'`, case-insensitive).
  MustExec(sess.get(),
           "CREATE TABLE b_true (id INT PRIMARY KEY) "
           "WITH (columnar_mode = 'replica')");
  MustExec(sess.get(),
           "CREATE TABLE b_one (id INT PRIMARY KEY) "
           "WITH (columnar_mode = 'REPLICA')");
  MustExec(sess.get(),
           "CREATE TABLE b_off (id INT PRIMARY KEY) "
           "WITH (columnar_mode = 'none')");
  MustExec(sess.get(),
           "CREATE TABLE b_false (id INT PRIMARY KEY) "
           "WITH (columnar_mode = 'NONE')");
  MustExec(sess.get(),
           "CREATE TABLE b_zero (id INT PRIMARY KEY)");

  EXPECT_TRUE(db->catalog()
                  ->GetTable("public", "b_true")
                  .value()
                  ->HasReadyColumnarReplica());
  EXPECT_TRUE(db->catalog()
                  ->GetTable("public", "b_one")
                  .value()
                  ->HasReadyColumnarReplica());
  EXPECT_FALSE(db->catalog()
                   ->GetTable("public", "b_off")
                   .value()
                   ->HasReadyColumnarReplica());
  EXPECT_FALSE(db->catalog()
                   ->GetTable("public", "b_false")
                   .value()
                   ->HasReadyColumnarReplica());
  EXPECT_FALSE(db->catalog()
                   ->GetTable("public", "b_zero")
                   .value()
                   ->HasReadyColumnarReplica());

  // `ALTER TABLE SET` / `RESET` validation errors (`22023`).
  ExpectSqlError(sess.get(), "ALTER TABLE b_off SET (bogus = 1)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(), "ALTER TABLE b_off RESET (bogus)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(), "ALTER TABLE b_off SET (columnar_replica = on)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(), "ALTER TABLE b_true RESET (columnar_replica)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(),
                 "ALTER TABLE b_off RESET (columnar_mode, columnar_mode)",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(),
                 "ALTER TABLE b_off SET (columnar_compression = 'lz4')",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlError(sess.get(),
                 "ALTER TABLE b_true SET (columnar_mode = 'none', "
                 "columnar_compression = 'lz4')",
                 SqlState::INVALID_PARAMETER_VALUE);

  // `ALTER TABLE SET/RESET (columnar_mode ...)` inside explicit `BEGIN`
  // MUST fail with `25001 ACTIVE_SQL_TRANSACTION`.
  MustExec(sess.get(), "BEGIN");
  ExpectSqlError(sess.get(), "ALTER TABLE b_off SET (columnar_mode = 'replica')",
                 SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(sess.get(), "ROLLBACK");

  MustExec(sess.get(), "BEGIN");
  ExpectSqlError(sess.get(), "ALTER TABLE b_true RESET (columnar_mode)",
                 SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(sess.get(), "ROLLBACK");

  // MDL classification check: pure reloptions -> `SHARE_UPDATE_EXCLUSIVE`,
  // mixed schema + reloptions -> `EXCLUSIVE` (`ACCESS_EXCLUSIVE`).
  const CatalogView cat_view(db->catalog(), nullptr);
  {
    auto parsed =
        Parser::Parse("ALTER TABLE b_off SET (columnar_mode = 'replica')");
    ASSERT_TRUE(parsed.ok());
    const auto targets = ExtractMdlTargets(*parsed.value()[0], cat_view);
    bool found_table = false;
    for (const MdlLockTarget& t : targets) {
      if (t.domain == MdlObjectDomain::TABLE && t.name == "b_off") {
        found_table = true;
        EXPECT_EQ(t.mode, RowLockMode::SHARE_UPDATE_EXCLUSIVE);
      }
    }
    EXPECT_TRUE(found_table);
  }
  {
    auto parsed = Parser::Parse("ALTER TABLE b_true RESET (columnar_mode)");
    ASSERT_TRUE(parsed.ok());
    const auto targets = ExtractMdlTargets(*parsed.value()[0], cat_view);
    bool found_table = false;
    for (const MdlLockTarget& t : targets) {
      if (t.domain == MdlObjectDomain::TABLE && t.name == "b_true") {
        found_table = true;
        EXPECT_EQ(t.mode, RowLockMode::SHARE_UPDATE_EXCLUSIVE);
      }
    }
    EXPECT_TRUE(found_table);
  }
  {
    auto parsed = Parser::Parse(
        "ALTER TABLE b_off ADD COLUMN extra INT DEFAULT 5, "
        "SET (columnar_mode = 'replica')");
    ASSERT_TRUE(parsed.ok());
    const auto targets = ExtractMdlTargets(*parsed.value()[0], cat_view);
    bool found_table = false;
    for (const MdlLockTarget& t : targets) {
      if (t.domain == MdlObjectDomain::TABLE && t.name == "b_off") {
        found_table = true;
        EXPECT_EQ(t.mode, RowLockMode::EXCLUSIVE);
      }
    }
    EXPECT_TRUE(found_table);
  }

  // Execute mixed `ALTER TABLE` (`ADD COLUMN` + `SET (columnar_mode = 'replica')`)
  // and verify the post-commit replica includes the new column with default!
  MustExec(sess.get(), "INSERT INTO b_off VALUES (1), (2)");
  MustExec(sess.get(),
           "ALTER TABLE b_off ADD COLUMN extra INT DEFAULT 5, "
           "SET (columnar_mode = 'replica')");
  auto mixed_rows = ScanAllViaColumnar(db.get(), "b_off");
  ASSERT_EQ(mixed_rows.size(), 2u);
  for (const auto& r : mixed_rows) {
    ASSERT_EQ(r.size(), 2u);
    EXPECT_EQ(r[1].GetInt4(), 5);
  }
}

// =============================================================================
// 5. Complete DDL Lifecycle on a Replica-Enabled Table: O(1) ADD/DROP COLUMN,
//    All 5 Full-Table Rewrite Paths, TRUNCATE, RESYNC_REQUIRED Fallback & DROP
// =============================================================================

TEST(ColumnarDdlTest,
     FullDdlLifecycleEvolutionRewritesTruncateDropAndResyncFallback) {
  ScopedTempDir tmp("col_ddl_lifecycle");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE evo (id INT PRIMARY KEY, a INT, b TEXT) "
           "WITH (columnar_mode = 'replica', columnar_compression = 'none', "
           "columnar_row_group_rows = 1024)");
  MustExec(sess.get(),
           "INSERT INTO evo VALUES (1, 10, 'x'), (2, 20, 'y'), (3, 30, 'z')");
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  auto get_rid = [&]() -> uint64_t {
    auto r = db->catalog()->GetTable("public", "evo");
    EXPECT_TRUE(r.ok());
    EXPECT_TRUE(r.value()->HasReadyColumnarReplica());
    return r.value()->columnar_replica->replica_id;
  };
  const uint32_t tid =
      db->catalog()->GetTable("public", "evo").value()->table_id;

  const uint64_t rid_init = get_rid();

  // 5a. O(1) metadata-only `ADD COLUMN`: keeps exact same `replica_id`, and
  //     same-transaction O(1) `ADD COLUMN` + `INSERT` preserves `ChangeStream`
  //     capture!
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "ALTER TABLE evo ADD COLUMN c INT DEFAULT 77");
  MustExec(sess.get(), "INSERT INTO evo VALUES (4, 40, 'w', 88)");
  MustExec(sess.get(), "COMMIT");
  EXPECT_EQ(get_rid(), rid_init);
  {
    auto rows = ScanAllViaColumnar(db.get(), "evo");
    ASSERT_EQ(rows.size(), 4u);
    std::sort(rows.begin(), rows.end(), [](const auto& x, const auto& y) {
      return x[0].GetInt4() < y[0].GetInt4();
    });
    EXPECT_EQ(rows[0][3].GetInt4(), 77);
    EXPECT_EQ(rows[3][3].GetInt4(), 88);
  }

  // 5b. O(1) metadata-only `DROP COLUMN`: keeps exact same `replica_id`!
  MustExec(sess.get(), "ALTER TABLE evo DROP COLUMN b");
  EXPECT_EQ(get_rid(), rid_init);
  {
    auto rows = ScanAllViaColumnar(db.get(), "evo");
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0].size(), 3u);  // (id, a, c)
  }

  // 5c. Rewrite #1: `ALTER COLUMN TYPE` -> rotates `replica_id`, old dir
  //     reclaimed on `VACUUM`.
  const std::string dir_init = db->columnar_manager()->ReplicaDirPath(rid_init);
  MustExec(sess.get(), "ALTER TABLE evo ALTER COLUMN a TYPE BIGINT");
  const uint64_t rid_after_type = get_rid();
  EXPECT_GT(rid_after_type, rid_init);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_init));
  {
    auto rows = ScanAllViaColumnar(db.get(), "evo");
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0][1].Type().id, TypeId::INT8);
  }

  // 5d. Rewrite #2: `DROP CONSTRAINT evo_pkey` (PK -> keyless) -> rotates
  //     `replica_id`.
  const std::string dir_type =
      db->columnar_manager()->ReplicaDirPath(rid_after_type);
  MustExec(sess.get(), "ALTER TABLE evo DROP CONSTRAINT evo_pkey");
  const uint64_t rid_after_drop_pk = get_rid();
  EXPECT_GT(rid_after_drop_pk, rid_after_type);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_type));
  EXPECT_EQ(ScanAllViaColumnar(db.get(), "evo").size(), 4u);

  // 5e. Rewrite #3: `ADD PRIMARY KEY (id)` (keyless -> PK) -> rotates
  //     `replica_id`.
  const std::string dir_drop_pk =
      db->columnar_manager()->ReplicaDirPath(rid_after_drop_pk);
  MustExec(sess.get(), "ALTER TABLE evo ADD PRIMARY KEY (id)");
  const uint64_t rid_after_add_pk = get_rid();
  EXPECT_GT(rid_after_add_pk, rid_after_drop_pk);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_drop_pk));
  EXPECT_EQ(ScanAllViaColumnar(db.get(), "evo").size(), 4u);

  // 5f. Rewrite #4: `ADD COLUMN d SERIAL` -> rotates `replica_id`.
  const std::string dir_add_pk =
      db->columnar_manager()->ReplicaDirPath(rid_after_add_pk);
  MustExec(sess.get(), "ALTER TABLE evo ADD COLUMN d SERIAL");
  const uint64_t rid_after_serial = get_rid();
  EXPECT_GT(rid_after_serial, rid_after_add_pk);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_add_pk));
  {
    auto rows = ScanAllViaColumnar(db.get(), "evo");
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0].size(), 4u);  // (id, a, c, d)
  }

  // 5g. Rewrite #5: `DROP COLUMN id CASCADE` (PK drop rewrite) -> rotates
  //     `replica_id`.
  const std::string dir_serial =
      db->columnar_manager()->ReplicaDirPath(rid_after_serial);
  MustExec(sess.get(), "ALTER TABLE evo DROP COLUMN id CASCADE");
  const uint64_t rid_after_drop_pk_col = get_rid();
  EXPECT_GT(rid_after_drop_pk_col, rid_after_serial);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_serial));
  {
    auto rows = ScanAllViaColumnar(db.get(), "evo");
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0].size(), 3u);  // (a, c, d)
  }

  // 5h. `RESYNC_REQUIRED` full rebuild hardening: open a historical
  //     `REPEATABLE READ` snapshot BEFORE a delete + `PublishOversized` full
  //     rebuild, and confirm `ColumnarScanSession` cleanly requests RowStore
  //     fallback (`NeedsRowStoreFallback() == true`) rather than losing the
  //     deleted historical row!
  auto hist_rr = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                          AccessMode::READ_ONLY);
  MustExec(sess.get(), "DELETE FROM evo WHERE a = 10");
  const uint64_t after_del_ts = db->txn_manager()->CurrentTimestamp();
  db->change_stream()->PublishOversized(after_del_ts, after_del_ts);
  ASSERT_TRUE(db->columnar_manager()->SyncTableNow(tid).ok());
  {
    auto tbl_now = db->catalog()->GetTableById(tid);
    ASSERT_TRUE(tbl_now.ok());
    TableScanRequest req;
    req.table = tbl_now.value();
    req.txn = hist_rr.get();
    req.projected_col_indices = {0, 1};
    ColumnarScanSession col_sess(db->columnar_manager());
    ASSERT_TRUE(col_sess.Open(req).ok());
    EXPECT_TRUE(col_sess.NeedsRowStoreFallback());
  }
  db->txn_manager()->Abort(hist_rr.get());

  // 5i. `TRUNCATE TABLE`: rotates `replica_id`, initializes empty replica with
  //     `live_rows = 0`, accepts subsequent inserts, and reclaims old dir.
  const std::string dir_before_trunc =
      db->columnar_manager()->ReplicaDirPath(rid_after_drop_pk_col);
  MustExec(sess.get(), "TRUNCATE TABLE evo");
  const uint64_t rid_after_trunc = get_rid();
  EXPECT_GT(rid_after_trunc, rid_after_drop_pk_col);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_before_trunc));

  EXPECT_TRUE(ScanAllViaColumnar(db.get(), "evo").empty());
  QueryResult trunc_view = MustExec(
      sess.get(),
      "SELECT replica_id, live_rows FROM pg_catalog.rocksql_columnar_replicas "
      "WHERE table_name = 'evo'");
  ASSERT_EQ(trunc_view.rows.size(), 1u);
  EXPECT_EQ(static_cast<uint64_t>(trunc_view.rows[0][0].GetInt8()),
            rid_after_trunc);
  EXPECT_EQ(trunc_view.rows[0][1].GetInt8(), 0);

  MustExec(sess.get(), "INSERT INTO evo (a, c) VALUES (500, 999)");
  auto post_trunc_rows = ScanAllViaColumnar(db.get(), "evo");
  ASSERT_EQ(post_trunc_rows.size(), 1u);
  EXPECT_EQ(post_trunc_rows[0][0].GetInt8(), 500);
  EXPECT_EQ(post_trunc_rows[0][1].GetInt4(), 999);

  // 5j. `DROP TABLE`: detaches live replica immediately and reclaims on-disk
  //     directory on `VACUUM`.
  const std::string dir_final =
      db->columnar_manager()->ReplicaDirPath(rid_after_trunc);
  ASSERT_TRUE(fs::exists(dir_final));

  MustExec(sess.get(), "DROP TABLE evo");
  EXPECT_EQ(db->columnar_manager()->GetReplica(tid), nullptr);
  QueryResult drop_view = MustExec(
      sess.get(), "SELECT * FROM pg_catalog.rocksql_columnar_replicas");
  EXPECT_TRUE(drop_view.rows.empty());

  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(dir_final));
}

// =============================================================================
// 6. Mixed Explicit-Txn Rollback, Savepoint Unwinding of TRUNCATE/DROP, and
//    Same-Txn Rewrite + O(1) ADD COLUMN ChangeStream Suppression Coalescing
// =============================================================================

TEST(ColumnarDdlTest,
     ExplicitTxnMixedAlterRollbackSavepointTruncateDropAndRewriteCoalescing) {
  ScopedTempDir tmp("col_ddl_review_regressions");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 6a. Mixed `ALTER TABLE t ADD COLUMN ..., SET (columnar_mode = 'replica')`
  //     inside an explicit transaction MUST fail with `25001` AND cleanly roll
  //     back the preceding `ADD COLUMN` action!
  MustExec(sess.get(), "CREATE TABLE mixed_tx (id INT PRIMARY KEY, v INT)");
  MustExec(sess.get(), "INSERT INTO mixed_tx VALUES (1, 10)");

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "SAVEPOINT before_mixed");
  ExpectSqlError(sess.get(),
                 "ALTER TABLE mixed_tx ADD COLUMN ghost INT DEFAULT 7, "
                 "SET (columnar_mode = 'replica')",
                 SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT before_mixed");
  MustExec(sess.get(), "COMMIT");

  auto mixed_tbl = db->catalog()->GetTable("public", "mixed_tx");
  ASSERT_TRUE(mixed_tbl.ok());
  EXPECT_FALSE(mixed_tbl.value()->HasReadyColumnarReplica());
  EXPECT_FALSE(mixed_tbl.value()->FindColumnIndex("ghost").has_value());
  EXPECT_EQ(db->columnar_manager()->GetReplica(mixed_tbl.value()->table_id),
            nullptr);

  // 6b. Savepoint rollback of `TRUNCATE` and `DROP TABLE` on a replica-enabled
  //     table MUST preserve the original live replica intact on `COMMIT`!
  MustExec(sess.get(),
           "CREATE TABLE sp_tbl (id INT PRIMARY KEY, v INT) "
           "WITH (columnar_mode = 'replica')");
  MustExec(sess.get(), "INSERT INTO sp_tbl VALUES (1, 100), (2, 200)");
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  auto sp_tbl_before = db->catalog()->GetTable("public", "sp_tbl");
  ASSERT_TRUE(sp_tbl_before.ok());
  const uint32_t sp_tid = sp_tbl_before.value()->table_id;
  const uint64_t sp_rid = sp_tbl_before.value()->columnar_replica->replica_id;
  ASSERT_NE(db->columnar_manager()->GetReplica(sp_tid), nullptr);

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "SAVEPOINT s1");
  MustExec(sess.get(), "TRUNCATE TABLE sp_tbl");
  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT s1");
  MustExec(sess.get(), "SAVEPOINT s2");
  MustExec(sess.get(), "DROP TABLE sp_tbl");
  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT s2");
  MustExec(sess.get(), "INSERT INTO sp_tbl VALUES (3, 300)");
  MustExec(sess.get(), "COMMIT");

  auto sp_tbl_after = db->catalog()->GetTableById(sp_tid);
  ASSERT_TRUE(sp_tbl_after.ok());
  ASSERT_TRUE(sp_tbl_after.value()->HasReadyColumnarReplica());
  EXPECT_EQ(sp_tbl_after.value()->columnar_replica->replica_id, sp_rid);
  auto sp_rep = db->columnar_manager()->GetReplica(sp_tid);
  ASSERT_NE(sp_rep, nullptr);
  EXPECT_EQ(sp_rep->replica_id(), sp_rid);

  auto sp_rows = ScanAllViaColumnar(db.get(), "sp_tbl");
  ASSERT_EQ(sp_rows.size(), 3u);

  // 6c. Same-transaction full-table rewrite (`ALTER COLUMN v TYPE BIGINT`)
  //     followed by O(1) `ADD COLUMN` MUST keep bulk-rewrite `ChangeStream`
  //     capture suppressed across the coalesced `first_old_rid != final_new_rid`
  //     transition, while rebuilding the new replica cleanly post-commit!
  ChangeStream::Subscription probe_sub =
      db->change_stream()->Subscribe({sp_tid});

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "ALTER TABLE sp_tbl ALTER COLUMN v TYPE BIGINT");
  MustExec(sess.get(), "ALTER TABLE sp_tbl ADD COLUMN tag TEXT DEFAULT 'ok'");
  MustExec(sess.get(), "COMMIT");

  std::vector<ChangeBatch> batches;
  uint64_t resync_ts = 0;
  const ChangePollStatus poll_st = db->change_stream()->Poll(
      &probe_sub, /*timeout_ms=*/0, &batches, &resync_ts);
  EXPECT_EQ(poll_st, ChangePollStatus::TIMEOUT);
  EXPECT_TRUE(batches.empty());

  auto sp_tbl_rewritten = db->catalog()->GetTableById(sp_tid);
  ASSERT_TRUE(sp_tbl_rewritten.ok());
  ASSERT_TRUE(sp_tbl_rewritten.value()->HasReadyColumnarReplica());
  EXPECT_GT(sp_tbl_rewritten.value()->columnar_replica->replica_id, sp_rid);

  auto rw_rows = ScanAllViaColumnar(db.get(), "sp_tbl");
  ASSERT_EQ(rw_rows.size(), 3u);
  for (const auto& r : rw_rows) {
    ASSERT_EQ(r.size(), 3u);
    EXPECT_EQ(r[1].Type().id, TypeId::INT8);
    EXPECT_EQ(r[2].GetText(), "ok");
  }
}

// =============================================================================
// 7. End-to-End Live SQL Execution via `ColumnarScan`, Dual-Path Routing,
//    `enable_columnar_scan` GUC & PlanCache Invalidation, and EXPLAIN Telemetry
// =============================================================================

TEST(ColumnarDdlTest,
     EndToEndColumnarScanExecutionRoutingGucInvalidationAndExplainTelemetry) {
  ScopedTempDir tmp("col_e2e_scan_routing");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE ap_wide ("
           "  id INT PRIMARY KEY,"
           "  grp INT NOT NULL,"
           "  val INT NOT NULL,"
           "  idx_k INT NOT NULL,"
           "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT,"
           "  p5 TEXT, p6 TEXT, p7 TEXT, p8 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_row_group_rows = 1024)");
  MustExec(sess.get(), "CREATE INDEX idx_ap_wide_k ON ap_wide (idx_k)");
  MustExec(sess.get(),
           "CREATE TABLE dim_grp (grp INT PRIMARY KEY, label TEXT NOT NULL)");

  // Populate 3,500 rows across 4 distinct RowGroups (`grp = (id - 1) / 1024`)
  // so single-group predicates prune >= 2 RowGroups cleanly via ZoneMaps!
  MustExec(sess.get(),
           "INSERT INTO ap_wide "
           "SELECT g, (g - 1) / 1024, g * 3, g, "
           "  repeat('a', 100), repeat('b', 100), repeat('c', 100), "
           "  repeat('d', 100), repeat('e', 100), repeat('f', 100), "
           "  repeat('g', 100), repeat('h', 100) "
           "FROM generate_series(1, 3500) g");
  MustExec(sess.get(),
           "INSERT INTO dim_grp VALUES (0, 'g0'), (1, 'g1'), (2, 'g2'), "
           "(3, 'g3')");
  MustExec(sess.get(), "ANALYZE ap_wide");
  MustExec(sess.get(), "ANALYZE dim_grp");
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  auto explain_text = [&](const std::string& sql) -> std::string {
    QueryResult qr = MustExec(sess.get(), sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!out.empty()) {
        out.push_back('\n');
      }
      if (!row.empty()) {
        out.append(row[0].ToPgText());
      }
    }
    return out;
  };

  auto check_col_vs_row_parity = [&](const std::string& sql) {
    MustExec(sess.get(), "SET enable_columnar_scan = on");
    QueryResult col_qr = MustExec(sess.get(), sql);
    MustExec(sess.get(), "SET enable_columnar_scan = off");
    QueryResult row_qr = MustExec(sess.get(), sql);
    MustExec(sess.get(), "SET enable_columnar_scan = on");

    ASSERT_EQ(col_qr.rows.size(), row_qr.rows.size()) << sql;
    for (size_t i = 0; i < col_qr.rows.size(); ++i) {
      ASSERT_EQ(col_qr.rows[i].size(), row_qr.rows[i].size()) << sql;
      for (size_t c = 0; c < col_qr.rows[i].size(); ++c) {
        EXPECT_EQ(col_qr.rows[i][c], row_qr.rows[i][c])
            << sql << " row=" << i << " col=" << c;
      }
    }
  };

  // 1. Single-column filtered scan (`SELECT grp FROM ap_wide WHERE grp = 2`):
  //    relaxes `IsFilterSafeForSeqScanFusion` for `COLUMNAR_PAX` so ZoneMaps
  //    prune non-matching RowGroups!
  {
    check_col_vs_row_parity("SELECT grp FROM ap_wide WHERE grp = 2");
    const std::string ex = explain_text(
        "EXPLAIN (ANALYZE, BUFFERS) SELECT grp FROM ap_wide WHERE grp = 2");
    EXPECT_NE(ex.find("ColumnarScan on ap_wide [columnar_replica]"),
              std::string::npos)
        << ex;
    EXPECT_NE(ex.find("row_groups="), std::string::npos) << ex;
    EXPECT_NE(ex.find("mini_blocks_skipped="), std::string::npos) << ex;
    EXPECT_NE(ex.find("pax_bytes="), std::string::npos) << ex;
    EXPECT_EQ(ex.find("fallback=row_store"), std::string::npos) << ex;
  }

  // 2. Zero-column filtered COUNT(*) (`SELECT COUNT(*) FROM ap_wide WHERE grp = 2`):
  {
    check_col_vs_row_parity("SELECT COUNT(*) FROM ap_wide WHERE grp = 2");
    const std::string ex = explain_text(
        "EXPLAIN (ANALYZE, BUFFERS) SELECT COUNT(*) FROM ap_wide WHERE grp = "
        "2");
    EXPECT_NE(ex.find("ColumnarScan on ap_wide [columnar_replica]"),
              std::string::npos)
        << ex;
    EXPECT_NE(ex.find("row_groups="), std::string::npos) << ex;
    EXPECT_NE(ex.find("pax_bytes="), std::string::npos) << ex;
  }

  // 3. Wide-table aggregation combining `BETWEEN`, `IN`, `IS NOT NULL`, and a
  //    complex residual filter (`val % 5 = 0`).
  check_col_vs_row_parity(
      "SELECT grp, COUNT(*), SUM(val) FROM ap_wide "
      "WHERE grp BETWEEN 1 AND 2 AND grp IN (1, 2, 3) AND p1 IS NOT NULL "
      "  AND (val % 5 = 0) "
      "GROUP BY grp ORDER BY grp");

  // 4. Join with RuntimeFilter pushdown onto `ColumnarScan`: filtering
  //    `dim_grp` on its non-join column (`d.label = 'g1'`) builds a HashJoin
  //    RuntimeFilter on `d.grp` that pushes into `ColumnarScan` and prunes
  //    3/4 RowGroups via `row_groups=4/0/3`!
  {
    const std::string join_sql =
        "SELECT d.label, a.val "
        "FROM ap_wide a JOIN dim_grp d ON a.grp = d.grp "
        "WHERE d.label = 'g1' ORDER BY a.id";
    check_col_vs_row_parity(join_sql);
    const std::string ex =
        explain_text("EXPLAIN (ANALYZE, BUFFERS) " + join_sql);
    EXPECT_NE(ex.find("ColumnarScan on ap_wide [columnar_replica]"),
              std::string::npos)
        << ex;
    EXPECT_NE(ex.find("rf=["), std::string::npos) << ex;
    EXPECT_NE(ex.find("row_groups=4/0/3"), std::string::npos) << ex;
    EXPECT_NE(ex.find("pax_bytes="), std::string::npos) << ex;
  }

  // 5. OLTP / ordered / DML routing invariants (NEVER `ColumnarScan`):
  {
    const std::string ex_pk =
        explain_text("EXPLAIN SELECT val FROM ap_wide WHERE id = 42");
    EXPECT_EQ(ex_pk.find("ColumnarScan"), std::string::npos) << ex_pk;
    EXPECT_NE(ex_pk.find("IndexScan"), std::string::npos) << ex_pk;

    const std::string ex_idx =
        explain_text("EXPLAIN SELECT val FROM ap_wide WHERE idx_k = 42");
    EXPECT_EQ(ex_idx.find("ColumnarScan"), std::string::npos) << ex_idx;
    EXPECT_NE(ex_idx.find("IndexScan"), std::string::npos) << ex_idx;

    const std::string ex_ord = explain_text(
        "EXPLAIN SELECT id, val FROM ap_wide ORDER BY id LIMIT 10");
    EXPECT_EQ(ex_ord.find("ColumnarScan"), std::string::npos) << ex_ord;

    const std::string ex_upd =
        explain_text("EXPLAIN UPDATE ap_wide SET val = val + 1 WHERE grp = 1");
    EXPECT_EQ(ex_upd.find("ColumnarScan"), std::string::npos) << ex_upd;

    const std::string ex_del =
        explain_text("EXPLAIN DELETE FROM ap_wide WHERE grp = 999");
    EXPECT_EQ(ex_del.find("ColumnarScan"), std::string::npos) << ex_del;

    const std::string ex_lock = explain_text(
        "EXPLAIN SELECT id, val FROM ap_wide WHERE grp = 1 FOR UPDATE");
    EXPECT_EQ(ex_lock.find("ColumnarScan"), std::string::npos) << ex_lock;
  }

  // 6. `SET enable_columnar_scan = off` immediately invalidates cached
  //    prepared statements (via `OptimizerToggles::enable_columnar_scan` and
  //    `ComputePhysicalPlanShapeHash` mixing `scan_format`) and switches
  //    execution from `ColumnarScan` to RowStore `SeqScan` (and back on RESET).
  {
    QueryResult show_on = MustExec(sess.get(), "SHOW enable_columnar_scan");
    ASSERT_EQ(show_on.rows.size(), 1u);
    EXPECT_EQ(show_on.rows[0][0].ToPgText(), "on");

    MustExec(sess.get(), "SET plan_cache_mode = force_generic_plan");
    ASSERT_TRUE(
        sess->Parse("q_col_plan",
                    "SELECT COUNT(*), SUM(val) FROM ap_wide WHERE grp = $1",
                    {23})
            .ok());

    auto exec_prepared = [&](const std::string& p) -> PortalExecuteResult {
      EXPECT_TRUE(sess->BindText("p_col_plan", "q_col_plan", {p}).ok());
      auto res = sess->ExecutePortal("p_col_plan", 0);
      EXPECT_TRUE(res.ok()) << res.status().message();
      EXPECT_TRUE(sess->ClosePortal("p_col_plan").ok());
      return res.ok() ? res.value() : PortalExecuteResult{};
    };

    const auto r1 = exec_prepared("2");
    const auto r2 = exec_prepared("2");
    ASSERT_EQ(r1.rows.size(), 1u);
    ASSERT_EQ(r2.rows.size(), 1u);
    const int64_t expected_cnt = r1.rows[0][0].GetInt8();
    const int64_t expected_sum = r1.rows[0][1].GetInt8();
    EXPECT_EQ(expected_cnt, 1024);
    EXPECT_EQ(r2.rows[0][1].GetInt8(), expected_sum);

    auto st = sess->GetPreparedStatementStats("q_col_plan");
    ASSERT_TRUE(st.has_value());
    EXPECT_TRUE(st->has_cached_generic_plan);
    EXPECT_EQ(st->cache_invalidations, 0u);
    EXPECT_EQ(st->generic_plan_executions, 2u);

    const std::string ex_on = explain_text(
        "EXPLAIN SELECT COUNT(*), SUM(val) FROM ap_wide WHERE grp = 2");
    EXPECT_NE(ex_on.find("ColumnarScan on ap_wide [columnar_replica]"),
              std::string::npos)
        << ex_on;

    MustExec(sess.get(), "SET enable_columnar_scan = off");
    QueryResult show_off = MustExec(sess.get(), "SHOW enable_columnar_scan");
    EXPECT_EQ(show_off.rows[0][0].ToPgText(), "off");

    const auto r3 = exec_prepared("2");
    ASSERT_EQ(r3.rows.size(), 1u);
    EXPECT_EQ(r3.rows[0][0].GetInt8(), expected_cnt);
    EXPECT_EQ(r3.rows[0][1].GetInt8(), expected_sum);
    st = sess->GetPreparedStatementStats("q_col_plan");
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->cache_invalidations, 1u);

    const std::string ex_off = explain_text(
        "EXPLAIN SELECT COUNT(*), SUM(val) FROM ap_wide WHERE grp = 2");
    EXPECT_EQ(ex_off.find("ColumnarScan"), std::string::npos) << ex_off;
    EXPECT_NE(ex_off.find("SeqScan on ap_wide"), std::string::npos) << ex_off;

    MustExec(sess.get(), "RESET enable_columnar_scan");
    const auto r4 = exec_prepared("2");
    ASSERT_EQ(r4.rows.size(), 1u);
    EXPECT_EQ(r4.rows[0][0].GetInt8(), expected_cnt);
    EXPECT_EQ(r4.rows[0][1].GetInt8(), expected_sum);
    st = sess->GetPreparedStatementStats("q_col_plan");
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->cache_invalidations, 2u);

    const std::string ex_back = explain_text(
        "EXPLAIN SELECT COUNT(*), SUM(val) FROM ap_wide WHERE grp = 2");
    EXPECT_NE(ex_back.find("ColumnarScan on ap_wide [columnar_replica]"),
              std::string::npos)
        << ex_back;

    EXPECT_TRUE(sess->CloseStatement("q_col_plan").ok());
    MustExec(sess.get(), "RESET plan_cache_mode");
  }

  // 7. Zero-column EXISTS / cross-join parity with pre-DPhyp column pruning:
  check_col_vs_row_parity(
      "SELECT COUNT(*) FROM dim_grp d WHERE EXISTS (SELECT 1 FROM ap_wide a)");

  // 8. PostgreSQL 3VL short-circuit fault-ordering parity on `ColumnarScan`:
  //    On row `(a = NULL, b = 0)`, `WHERE a = 1 AND (10 / b > 1)` evaluates
  //    `NULL AND (10 / 0 > 1)` which MUST raise SQLSTATE `22012` identically
  //    under both `enable_columnar_scan = on` and `off` (nullable predicate `a =
  //    1` must NOT be pushed ahead of trailing faulting `10 / b > 1`).
  //    Meanwhile `WHERE a IS NOT NULL AND (10 / b > 1)` evaluates `FALSE AND
  //    (10 / 0 > 1)` and cleanly skips `(NULL, 0)` without error!
  {
    MustExec(sess.get(),
             "CREATE TABLE fault_3vl ("
             "  id INT PRIMARY KEY,"
             "  a INT,"
             "  b INT NOT NULL,"
             "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT, p5 TEXT, p6 TEXT"
             ") WITH (columnar_mode = 'replica', columnar_row_group_rows = 1024)");
    MustExec(sess.get(),
             "INSERT INTO fault_3vl "
             "SELECT g, CASE WHEN g = 1 THEN NULL ELSE g END, "
             "  CASE WHEN g = 1 THEN 0 ELSE g END, "
             "  repeat('x', 80), repeat('x', 80), repeat('x', 80), "
             "  repeat('x', 80), repeat('x', 80), repeat('x', 80) "
             "FROM generate_series(1, 50) g");
    MustExec(sess.get(), "ANALYZE fault_3vl");
    ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

    MustExec(sess.get(), "SET enable_columnar_scan = on");
    const std::string ex_fault = explain_text(
        "EXPLAIN SELECT id FROM fault_3vl WHERE a = 1 AND (10 / b > 1)");
    EXPECT_NE(ex_fault.find("ColumnarScan on fault_3vl [columnar_replica]"),
              std::string::npos)
        << ex_fault;

    ExpectSqlError(sess.get(),
                   "SELECT id FROM fault_3vl WHERE a = 1 AND (10 / b > 1)",
                   SqlState::DIVISION_BY_ZERO);

    MustExec(sess.get(), "SET enable_columnar_scan = off");
    ExpectSqlError(sess.get(),
                   "SELECT id FROM fault_3vl WHERE a = 1 AND (10 / b > 1)",
                   SqlState::DIVISION_BY_ZERO);

    MustExec(sess.get(), "SET enable_columnar_scan = on");
    check_col_vs_row_parity(
        "SELECT id FROM fault_3vl WHERE a IS NOT NULL AND (10 / b > 1) "
        "ORDER BY id");
  }
}
