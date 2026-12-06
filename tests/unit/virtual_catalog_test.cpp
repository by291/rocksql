// =============================================================================
// tests/unit/virtual_catalog_test.cpp — Virtual pg_catalog Registry Unit Tests
// =============================================================================
//
// Verifies the self-contained `VirtualTable` descriptor contract, central
// `VirtualCatalogRegistry` singleton invariants, always-active atomic
// `TryRegisterTable` validation (including under `-DNDEBUG`), row-count
// estimation fidelity, schema-to-row column alignment, and null-pointer safety.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/config.hpp"
#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

const VirtualColumnDef kSampleCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"name", LogicalType{TypeId::TEXT}},
};

const VirtualColumnDef kDupCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"oid", LogicalType{TypeId::TEXT}},
};

const VirtualColumnDef kEmptyNameCol[] = {
    {"", LogicalType{TypeId::INT8}},
};

}  // namespace

TEST(VirtualCatalogTest, AllBuiltinsRegisteredAndAligned) {
  const VirtualCatalogRegistry& registry = VirtualCatalogRegistry::Instance();
  const auto& all = registry.AllTables();

  // All 24 PostgreSQL compatibility virtual relations must be registered
  // (including live `pg_namespace`, `pg_views`, `pg_statistic_ext`, and
  // `pg_stats_ext`).
  EXPECT_EQ(all.size(), 24u);

  std::unordered_set<std::string_view> seen_tables;
  for (const auto& table : all) {
    ASSERT_NE(table, nullptr);
    EXPECT_FALSE(table->name.empty());
    EXPECT_FALSE(table->columns.empty()) << table->name;
    EXPECT_TRUE(seen_tables.insert(table->name).second) << table->name;
    EXPECT_EQ(registry.Lookup(table->name), table.get()) << table->name;
    EXPECT_EQ(LookupVirtualCatalogTable(table->name), table.get())
        << table->name;

    // Column names within each table must be non-empty and unique.
    std::unordered_set<std::string_view> seen_cols;
    for (const VirtualColumnDef& col : table->columns) {
      EXPECT_FALSE(col.name.empty()) << table->name;
      EXPECT_TRUE(seen_cols.insert(col.name).second)
          << table->name << "." << col.name;
    }

    // For static non-empty tables (materializable without live `Catalog*`),
    // verify full-projection rows match `columns.size()` and every column type.
    std::vector<uint32_t> full_proj(table->columns.size());
    std::iota(full_proj.begin(), full_proj.end(), 0u);
    auto rows = MaterializeVirtualTableRows(table.get(), CatalogView{}, full_proj);
    for (const auto& row : rows) {
      ASSERT_EQ(row.size(), table->columns.size()) << table->name;
      for (size_t c = 0; c < row.size(); ++c) {
        if (!row[c].IsNull()) {
          EXPECT_EQ(row[c].Type().id, table->columns[c].type.id)
              << table->name << "." << table->columns[c].name;
        }
      }
    }
  }
}

TEST(VirtualCatalogTest, TryRegisterTableValidatesAtomically) {
  VirtualCatalogRegistry reg;

  // Empty table name.
  EXPECT_FALSE(reg.TryRegisterTable(VirtualTable{"", kSampleCols}).ok());

  // Empty column span.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"empty_cols", {}}).ok());

  // Empty column name.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"empty_col_name", kEmptyNameCol}).ok());

  // Duplicate column names inside one table.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"dup_cols", kDupCols}).ok());

  EXPECT_TRUE(reg.AllTables().empty());

  // Valid registration succeeds; subsequent duplicate table name fails
  // atomically without mutating the registry.
  ASSERT_TRUE(
      reg.TryRegisterTable(VirtualTable{"my_virtual", kSampleCols}).ok());
  EXPECT_EQ(reg.AllTables().size(), 1u);
  ASSERT_NE(reg.Lookup("my_virtual"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"my_virtual", kSampleCols}).ok());
  EXPECT_EQ(reg.AllTables().size(), 1u);
}

TEST(VirtualCatalogTest, EstimatesAndNullSafety) {
  // Exact row estimates preserved for static, live, and empty virtual tables.
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_namespace"),
                               CatalogView{}),
      2.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_am"), CatalogView{}),
      2.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_collation"),
                               CatalogView{}),
      1.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_type"), CatalogView{}),
      31.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_roles"), CatalogView{}),
      1.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_attrdef"),
                               CatalogView{}),
      16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_constraint"),
                               CatalogView{}),
      16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_inherits"),
                               CatalogView{}),
      0.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_class"), CatalogView{}),
      16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_stat_activity"),
                               CatalogView{}),
      1.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_locks"), CatalogView{}),
      1.0);

  // Unknown lookup & nullptr table safety.
  EXPECT_EQ(LookupVirtualCatalogTable("pg_nonexistent"), nullptr);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(nullptr, CatalogView{}), 0.0);
  EXPECT_TRUE(MaterializeVirtualTableRows(nullptr, CatalogView{}, {}).empty());
}

namespace {

struct ScopedVirtualTestDir {
  std::filesystem::path path;

  explicit ScopedVirtualTestDir(const std::string& suffix)
      : path(std::filesystem::temp_directory_path() / suffix) {
    std::filesystem::remove_all(path);
  }

  ~ScopedVirtualTestDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

TEST(VirtualCatalogTest, PgLocksSchemaEstimateAndLiveMaterialization) {
  const VirtualTable* pg_locks = LookupVirtualCatalogTable("pg_locks");
  ASSERT_NE(pg_locks, nullptr);
  ASSERT_EQ(pg_locks->columns.size(), 8u);

  EXPECT_EQ(pg_locks->columns[0].name, "locktype");
  EXPECT_EQ(pg_locks->columns[0].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(pg_locks->columns[1].name, "database");
  EXPECT_EQ(pg_locks->columns[1].type, LogicalType{TypeId::INT8});
  EXPECT_EQ(pg_locks->columns[2].name, "relation");
  EXPECT_EQ(pg_locks->columns[2].type, LogicalType{TypeId::INT8});
  EXPECT_EQ(pg_locks->columns[3].name, "transactionid");
  EXPECT_EQ(pg_locks->columns[3].type, LogicalType{TypeId::INT8});
  EXPECT_EQ(pg_locks->columns[4].name, "pid");
  EXPECT_EQ(pg_locks->columns[4].type, LogicalType{TypeId::INT4});
  EXPECT_EQ(pg_locks->columns[5].name, "mode");
  EXPECT_EQ(pg_locks->columns[5].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(pg_locks->columns[6].name, "granted");
  EXPECT_EQ(pg_locks->columns[6].type, LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(pg_locks->columns[7].name, "waitstart");
  EXPECT_EQ(pg_locks->columns[7].type, LogicalType{TypeId::TIMESTAMP});

  ScopedVirtualTestDir dir("rocksql_pg_locks_unit_test");
  auto engine = RocksEngine::Open(dir.path.string()).value();
  auto cat = Catalog::Load(engine.get(), false).value();
  LockManager lm;
  cat->SetLockManager(&lm);

  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(pg_locks, cat->View()), 1.0);
  std::vector<uint32_t> full_proj(pg_locks->columns.size());
  std::iota(full_proj.begin(), full_proj.end(), 0u);
  EXPECT_TRUE(
      MaterializeVirtualTableRows(pg_locks, cat->View(), full_proj).empty());

  // Acquire one EXCLUSIVE lock (with pid=101) and one SHARE lock (pid=0 ->
  // SQL NULL), then queue a blocked EXCLUSIVE waiter on a background thread.
  ASSERT_TRUE(lm.Acquire(/*txn_id=*/10, /*session_pid=*/101, /*table_id=*/3,
                         "row1", RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK)
                  .ok());
  ASSERT_TRUE(lm.Acquire(/*txn_id=*/11, /*session_pid=*/0, /*table_id=*/5,
                         "row2", RowLockMode::SHARE, LockWaitPolicy::BLOCK)
                  .ok());

  Result<LockAcquireOutcome> waiter_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread waiter([&]() {
    waiter_res =
        lm.Acquire(/*txn_id=*/12, /*session_pid=*/102, /*table_id=*/3, "row1",
                   RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK);
  });

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline &&
         lm.Snapshot().size() < 3u) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(lm.Snapshot().size(), 3u);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(pg_locks, cat->View()), 3.0);

  auto rows = MaterializeVirtualTableRows(pg_locks, cat->View(), full_proj);
  ASSERT_EQ(rows.size(), 3u);

  // Snapshot is deterministically ordered by (txn_id, table_id, !granted).
  EXPECT_EQ(rows[0][0].GetText(), "tuple");
  EXPECT_EQ(rows[0][1].GetInt8(), 16384);
  EXPECT_EQ(rows[0][2].GetInt8(), PgTableOid(3));
  EXPECT_EQ(rows[0][3].GetInt8(), 10);
  EXPECT_EQ(rows[0][4].GetInt4(), 101);
  EXPECT_EQ(rows[0][5].GetText(), "ExclusiveLock");
  EXPECT_TRUE(rows[0][6].GetBool());
  EXPECT_TRUE(rows[0][7].IsNull());

  EXPECT_EQ(rows[1][0].GetText(), "tuple");
  EXPECT_EQ(rows[1][1].GetInt8(), 16384);
  EXPECT_EQ(rows[1][2].GetInt8(), PgTableOid(5));
  EXPECT_EQ(rows[1][3].GetInt8(), 11);
  EXPECT_TRUE(rows[1][4].IsNull());
  EXPECT_EQ(rows[1][5].GetText(), "ShareLock");
  EXPECT_TRUE(rows[1][6].GetBool());
  EXPECT_TRUE(rows[1][7].IsNull());

  EXPECT_EQ(rows[2][0].GetText(), "tuple");
  EXPECT_EQ(rows[2][1].GetInt8(), 16384);
  EXPECT_EQ(rows[2][2].GetInt8(), PgTableOid(3));
  EXPECT_EQ(rows[2][3].GetInt8(), 12);
  EXPECT_EQ(rows[2][4].GetInt4(), 102);
  EXPECT_EQ(rows[2][5].GetText(), "ExclusiveLock");
  EXPECT_FALSE(rows[2][6].GetBool());
  EXPECT_FALSE(rows[2][7].IsNull());
  EXPECT_EQ(rows[2][7].Type().id, TypeId::TIMESTAMP);

  // Verify column projection pruning (subset and 0-column COUNT(*) projection).
  const uint32_t subset_cols[] = {0u, 5u, 6u};
  auto subset_rows =
      MaterializeVirtualTableRows(pg_locks, cat->View(), subset_cols);
  ASSERT_EQ(subset_rows.size(), 3u);
  ASSERT_EQ(subset_rows[2].size(), 3u);
  EXPECT_EQ(subset_rows[2][0].GetText(), "tuple");
  EXPECT_EQ(subset_rows[2][1].GetText(), "ExclusiveLock");
  EXPECT_FALSE(subset_rows[2][2].GetBool());

  auto empty_proj_rows = MaterializeVirtualTableRows(pg_locks, cat->View(), {});
  ASSERT_EQ(empty_proj_rows.size(), 3u);
  EXPECT_TRUE(empty_proj_rows[0].empty());

  lm.ReleaseAll(10);
  waiter.join();
  ASSERT_TRUE(waiter_res.ok());
  lm.ReleaseAll(11);
  lm.ReleaseAll(12);
}

TEST(VirtualCatalogTest, LockTimeoutGucAndLockFreePgLocksSessionIntegration) {
  ScopedVirtualTestDir dir("rocksql_lock_timeout_pg_locks_sess_test");
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.lock_timeout_ms = 2500;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();

  auto show_lock_timeout = [](Session* s) -> std::string {
    auto res = s->Execute("SHOW lock_timeout");
    EXPECT_TRUE(res.ok()) << res.status().message();
    if (!res.ok() || res.value().empty() || res.value()[0].rows.empty()) {
      return {};
    }
    return res.value()[0].rows[0][0].GetText();
  };

  // 1. `DbConfig::lock_timeout_ms` baseline, `SET [LOCAL]`, savepoint
  //    rollback, `RESET`, `RESET ALL`, and invalid duration rejection (`22023`).
  EXPECT_EQ(show_lock_timeout(s1.get()), "2500ms");
  ASSERT_TRUE(s1->Execute("SET lock_timeout = '3s'").ok());
  EXPECT_EQ(show_lock_timeout(s1.get()), "3s");

  ASSERT_TRUE(s1->Execute("BEGIN; SAVEPOINT sp1;").ok());
  ASSERT_TRUE(s1->Execute("SET LOCAL lock_timeout = '120ms'").ok());
  EXPECT_EQ(show_lock_timeout(s1.get()), "120ms");
  ASSERT_TRUE(s1->Execute("ROLLBACK TO sp1").ok());
  EXPECT_EQ(show_lock_timeout(s1.get()), "3s");
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  ASSERT_TRUE(s1->Execute("RESET lock_timeout").ok());
  EXPECT_EQ(show_lock_timeout(s1.get()), "2500ms");

  ASSERT_TRUE(s1->Execute("SET lock_timeout = '90ms'").ok());
  ASSERT_TRUE(s1->Execute("RESET ALL").ok());
  EXPECT_EQ(show_lock_timeout(s1.get()), "2500ms");

  EXPECT_EQ(s1->Execute("SET lock_timeout = -1").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(s1->Execute("SET lock_timeout = '25d'").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Extended Query `SET` / `SHOW` for `lock_timeout`.
  ASSERT_TRUE(s1->Parse("st_set", "SET lock_timeout = '40ms'", {}).ok());
  ASSERT_TRUE(s1->BindText("p_set", "st_set", {}).ok());
  ASSERT_TRUE(s1->ExecutePortal("p_set", 0).ok());
  ASSERT_TRUE(s1->Parse("st_show", "SHOW lock_timeout", {}).ok());
  ASSERT_TRUE(s1->BindText("p_show", "st_show", {}).ok());
  auto show_ext = s1->ExecutePortal("p_show", 0);
  ASSERT_TRUE(show_ext.ok());
  ASSERT_EQ(show_ext.value().rows.size(), 1u);
  EXPECT_EQ(show_ext.value().rows[0][0].GetText(), "40ms");

  // 2. Same-table DDL blocked on `AccessShareLock` MDL respects `lock_timeout`
  //    (`55P03`) AND `pg_catalog.pg_locks` executes lock-free while a DDL
  //    writer queues.
  ASSERT_TRUE(s1->Execute("CREATE TABLE items (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(s1->Execute("BEGIN; SELECT * FROM items;").ok());

  // `s1` holds `AccessShareLock` on `items`; DDL on `items` hits `55P03`,
  // while unrelated `CREATE TABLE` succeeds immediately.
  ASSERT_TRUE(s2->Execute("SET lock_timeout = '30ms'").ok());
  ASSERT_TRUE(s2->Execute("CREATE TABLE unrelated_a (id INT PRIMARY KEY)").ok());
  auto ddl_timeout = s2->Execute("DROP TABLE items");
  EXPECT_FALSE(ddl_timeout.ok());
  EXPECT_EQ(ddl_timeout.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  // Now queue `s2` on `items`'s MDL with `lock_timeout = 0` and verify `s3`
  // can query `pg_catalog.pg_locks` lock-free and observe live tuple and
  // relation locks wired through `Database::Open`.
  ASSERT_TRUE(s2->Execute("SET lock_timeout = 0").ok());
  ASSERT_TRUE(db->txn_manager()
                  ->lock_manager()
                  ->Acquire(/*txn_id=*/777, s1->conn_id(), /*table_id=*/1,
                            "k_test", RowLockMode::EXCLUSIVE,
                            LockWaitPolicy::BLOCK)
                  .ok());

  Result<std::vector<QueryResult>> ddl_thread_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread ddl_waiter(
      [&]() { ddl_thread_res = s2->Execute("DROP TABLE items"); });

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    auto act = s3->Execute(
        "SELECT state FROM pg_catalog.pg_stat_activity WHERE pid = " +
        std::to_string(s2->conn_id()));
    if (act.ok() && !act.value().empty() && !act.value()[0].rows.empty() &&
        act.value()[0].rows[0][0].GetText() == "active") {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  auto locks_res = s3->Execute(
      "SELECT locktype, database, relation, transactionid, pid, mode, granted, "
      "waitstart FROM pg_catalog.pg_locks WHERE locktype = 'tuple'");
  ASSERT_TRUE(locks_res.ok()) << locks_res.status().message();
  ASSERT_EQ(locks_res.value().size(), 1u);
  ASSERT_EQ(locks_res.value()[0].rows.size(), 1u);
  const auto& row = locks_res.value()[0].rows[0];
  EXPECT_EQ(row[0].GetText(), "tuple");
  EXPECT_EQ(row[1].GetInt8(), 16384);
  EXPECT_EQ(row[2].GetInt8(), PgTableOid(1));
  EXPECT_EQ(row[3].GetInt8(), 777);
  EXPECT_EQ(row[4].GetInt4(), static_cast<int32_t>(s1->conn_id()));
  EXPECT_EQ(row[5].GetText(), "ExclusiveLock");
  EXPECT_TRUE(row[6].GetBool());
  EXPECT_TRUE(row[7].IsNull());

  db->txn_manager()->lock_manager()->ReleaseAll(777);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  ddl_waiter.join();
  ASSERT_TRUE(ddl_thread_res.ok()) << ddl_thread_res.status().message();
}
