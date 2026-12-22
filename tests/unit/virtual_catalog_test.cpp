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

#include <array>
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
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/obs/session_activity.hpp"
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

constexpr std::array<std::string_view, 44> kExpectedVirtualTables = {
    // Live PostgreSQL schema metadata relations (12).
    "pg_namespace",
    "pg_type",
    "pg_class",
    "pg_attribute",
    "pg_index",
    "pg_attrdef",
    "pg_constraint",
    "pg_views",
    "pg_sequence",
    "pg_depend",
    "pg_inherits",
    "pg_partitioned_table",
    // Live runtime stats & RockSQL telemetry views (21).
    "pg_stat_activity",
    "pg_locks",
    "pg_statistic_ext",
    "pg_stats_ext",
    "rocksql_memory_pools",
    "rocksql_storage_stats",
    "rocksql_spill_stats",
    "rocksql_scheduler_stats",
    "rocksql_columnar_replicas",
    "rocksql_columnar_tables",
    "rocksql_pax_encoding_stats",
    "rocksql_continuous_aggregates",
    "rocksql_kv_stats",
    "rocksql_vector_indexes",
    "rocksql_text_indexes",
    "rocksql_graph_indexes",
    "rocksql_spatial_indexes",
    "rocksql_notify_stats",
    "rocksql_copy_stats",
    "rocksql_log_stats",
    "rocksql_flight_recorder",
    // Static built-in relations (3).
    "pg_am",
    "pg_collation",
    "pg_roles",
    // Schema-only PostgreSQL compatibility views (8).
    "pg_tablespace",
    "pg_publication",
    "pg_publication_namespace",
    "pg_publication_rel",
    "pg_policy",
    "pg_rewrite",
    "pg_trigger",
    "pg_rules",
};

const VirtualColumnDef kEmptyNameCol[] = {
    {"", LogicalType{TypeId::INT8}},
};

}  // namespace

TEST(VirtualCatalogTest, AllBuiltinsRegisteredAndAligned) {
  const VirtualCatalogRegistry& registry = VirtualCatalogRegistry::Instance();
  const auto& all = registry.AllTables();

  // All expected PostgreSQL compatibility and telemetry virtual relations
  // must be registered (allowing future additions without failing on an exact
  // magic total count).
  EXPECT_GE(all.size(), kExpectedVirtualTables.size());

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
    auto rows =
        MaterializeVirtualTableRows(table.get(), CatalogView{}, full_proj);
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

  std::string missing_tables;
  for (std::string_view expected : kExpectedVirtualTables) {
    if (!seen_tables.contains(expected)) {
      if (!missing_tables.empty()) {
        missing_tables.append(", ");
      }
      missing_tables.append(expected);
    }
  }
  EXPECT_TRUE(missing_tables.empty())
      << "Missing virtual catalog tables: " << missing_tables;
}

TEST(VirtualCatalogTest, TryRegisterTableValidatesAtomically) {
  VirtualCatalogRegistry reg;

  // Empty table name.
  EXPECT_FALSE(reg.TryRegisterTable(VirtualTable{"", kSampleCols}).ok());

  // Empty column span.
  EXPECT_FALSE(reg.TryRegisterTable(VirtualTable{"empty_cols", {}}).ok());

  // Empty column name.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"empty_col_name", kEmptyNameCol}).ok());

  // Duplicate column names inside one table.
  EXPECT_FALSE(reg.TryRegisterTable(VirtualTable{"dup_cols", kDupCols}).ok());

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
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_am"),
                                            CatalogView{}),
                   9.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_collation"),
                               CatalogView{}),
      1.0);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(
                       LookupVirtualCatalogTable("pg_type"), CatalogView{}),
                   37.0);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(
                       LookupVirtualCatalogTable("pg_roles"), CatalogView{}),
                   1.0);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(
                       LookupVirtualCatalogTable("pg_attrdef"), CatalogView{}),
                   16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_constraint"),
                               CatalogView{}),
      16.0);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(
                       LookupVirtualCatalogTable("pg_inherits"), CatalogView{}),
                   16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(
          LookupVirtualCatalogTable("pg_partitioned_table"), CatalogView{}),
      16.0);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(
                       LookupVirtualCatalogTable("pg_class"), CatalogView{}),
                   16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_stat_activity"),
                               CatalogView{}),
      1.0);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(
                       LookupVirtualCatalogTable("pg_locks"), CatalogView{}),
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
  ASSERT_TRUE(
      s2->Execute("CREATE TABLE unrelated_a (id INT PRIMARY KEY)").ok());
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

TEST(SqlTelemetryViews, MemoryStorageAndSpillViewsReturnLiveRows) {
  const VirtualCatalogRegistry& registry = VirtualCatalogRegistry::Instance();

  const VirtualTable* mem_tbl = registry.Lookup("rocksql_memory_pools");
  const VirtualTable* stg_tbl = registry.Lookup("rocksql_storage_stats");
  const VirtualTable* spl_tbl = registry.Lookup("rocksql_spill_stats");
  ASSERT_NE(mem_tbl, nullptr);
  ASSERT_NE(stg_tbl, nullptr);
  ASSERT_NE(spl_tbl, nullptr);

  // Verify exact column schemas against specification.
  const std::vector<std::pair<std::string_view, TypeId>> expected_mem_cols = {
      {"pool_name", TypeId::TEXT},
      {"used_bytes", TypeId::INT8},
      {"peak_bytes", TypeId::INT8},
      {"limit_bytes", TypeId::INT8},
      {"active_spillable_groups", TypeId::INT4},
      {"elastic_block_cache_bytes", TypeId::INT8},
  };
  ASSERT_EQ(mem_tbl->columns.size(), expected_mem_cols.size());
  for (size_t i = 0; i < expected_mem_cols.size(); ++i) {
    EXPECT_EQ(mem_tbl->columns[i].name, expected_mem_cols[i].first);
    EXPECT_EQ(mem_tbl->columns[i].type.id, expected_mem_cols[i].second);
  }

  const std::vector<std::pair<std::string_view, TypeId>> expected_stg_cols = {
      {"block_cache_capacity_bytes", TypeId::INT8},
      {"block_cache_min_bytes", TypeId::INT8},
      {"block_cache_max_bytes", TypeId::INT8},
      {"block_cache_usage_bytes", TypeId::INT8},
      {"block_cache_hits", TypeId::INT8},
      {"block_cache_misses", TypeId::INT8},
      {"write_buffer_capacity_bytes", TypeId::INT8},
      {"write_buffer_usage_bytes", TypeId::INT8},
      {"l0_file_count", TypeId::INT8},
      {"pending_compaction_bytes", TypeId::INT8},
      {"is_write_stopped", TypeId::BOOLEAN},
      {"delayed_write_rate_bps", TypeId::INT8},
      {"total_sst_bytes", TypeId::INT8},
      {"current_ts", TypeId::INT8},
      {"oldest_active_read_ts", TypeId::INT8},
      {"full_history_ts_low", TypeId::INT8},
      {"pending_deferred_drops", TypeId::INT8},
  };
  ASSERT_EQ(stg_tbl->columns.size(), expected_stg_cols.size());
  for (size_t i = 0; i < expected_stg_cols.size(); ++i) {
    EXPECT_EQ(stg_tbl->columns[i].name, expected_stg_cols[i].first);
    EXPECT_EQ(stg_tbl->columns[i].type.id, expected_stg_cols[i].second);
  }

  const std::vector<std::pair<std::string_view, TypeId>> expected_spl_cols = {
      {"active_blocks", TypeId::INT8},
      {"resident_blocks", TypeId::INT8},
      {"pinned_blocks", TypeId::INT8},
      {"resident_bytes", TypeId::INT8},
      {"live_disk_bytes", TypeId::INT8},
      {"max_disk_bytes", TypeId::INT8},
      {"total_spilled_bytes_disk", TypeId::INT8},
      {"total_spilled_bytes_raw", TypeId::INT8},
      {"eviction_count", TypeId::INT8},
      {"reload_count", TypeId::INT8},
      {"active_stream_files", TypeId::INT8},
      {"active_sorted_files", TypeId::INT8},
      {"write_rate_limit_bps", TypeId::INT8},
  };
  ASSERT_EQ(spl_tbl->columns.size(), expected_spl_cols.size());
  for (size_t i = 0; i < expected_spl_cols.size(); ++i) {
    EXPECT_EQ(spl_tbl->columns[i].name, expected_spl_cols[i].first);
    EXPECT_EQ(spl_tbl->columns[i].type.id, expected_spl_cols[i].second);
  }

  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  ScopedVirtualTestDir dir("rocksql_telemetry_views_test");
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.total_memory_budget_bytes = 64ULL * kMiB;
  cfg.temp_file_limit_bytes = 256ULL * kMiB;
  cfg.spill_io_limit_bytes_per_sec = 50ULL * kMiB;
  cfg.rocksdb_rate_limit_bytes_per_sec = 100ULL * kMiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE tel_t (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO tel_t VALUES (1, 'alpha')").ok());
  ASSERT_TRUE(sess->Execute("SELECT v FROM tel_t WHERE id = 1").ok());

  // 1. pg_catalog.rocksql_memory_pools -> 10 tier rows.
  auto mem_res = sess->Execute("SELECT * FROM pg_catalog.rocksql_memory_pools");
  ASSERT_TRUE(mem_res.ok()) << mem_res.status().message();
  ASSERT_EQ(mem_res.value().size(), 1u);
  const auto& mem_rows = mem_res.value()[0].rows;
  ASSERT_EQ(mem_rows.size(), 10u);

  const std::vector<std::string> expected_tiers = {
      "root",        "oltp_shielded",  "olap_spillable", "non_spillable",
      "txn_write",   "columnar_cache", "vector_index",   "text_index",
      "graph_index", "spatial_index",
  };
  for (size_t i = 0; i < expected_tiers.size(); ++i) {
    ASSERT_EQ(mem_rows[i].size(), 6u);
    EXPECT_EQ(mem_rows[i][0].GetText(), expected_tiers[i]);
    EXPECT_FALSE(mem_rows[i][1].IsNull());
    EXPECT_FALSE(mem_rows[i][2].IsNull());
    EXPECT_FALSE(mem_rows[i][3].IsNull());
    EXPECT_FALSE(mem_rows[i][4].IsNull());
    EXPECT_FALSE(mem_rows[i][5].IsNull());
  }
  EXPECT_EQ(mem_rows[0][3].GetInt8(), static_cast<int64_t>(32ULL * kMiB));
  EXPECT_EQ(mem_rows[0][5].GetInt8(), static_cast<int64_t>(32ULL * kMiB));

  // 2. pg_catalog.rocksql_storage_stats -> 1 summary row with live bounds.
  auto stg_res =
      sess->Execute("SELECT * FROM pg_catalog.rocksql_storage_stats");
  ASSERT_TRUE(stg_res.ok()) << stg_res.status().message();
  ASSERT_EQ(stg_res.value().size(), 1u);
  ASSERT_EQ(stg_res.value()[0].rows.size(), 1u);
  const auto& stg_row = stg_res.value()[0].rows[0];
  ASSERT_EQ(stg_row.size(), 17u);
  for (size_t i = 0; i < stg_row.size(); ++i) {
    EXPECT_FALSE(stg_row[i].IsNull()) << "column " << i;
  }
  EXPECT_EQ(stg_row[0].GetInt8(), static_cast<int64_t>(32ULL * kMiB));
  EXPECT_EQ(stg_row[1].GetInt8(), static_cast<int64_t>(16ULL * kMiB));
  EXPECT_EQ(stg_row[2].GetInt8(), static_cast<int64_t>(32ULL * kMiB));
  EXPECT_GT(stg_row[13].GetInt8(), 0);  // current_ts > 0 after DDL/DML

  // 3. pg_catalog.rocksql_spill_stats -> 1 summary row.
  auto spl_res = sess->Execute("SELECT * FROM pg_catalog.rocksql_spill_stats");
  ASSERT_TRUE(spl_res.ok()) << spl_res.status().message();
  ASSERT_EQ(spl_res.value().size(), 1u);
  ASSERT_EQ(spl_res.value()[0].rows.size(), 1u);
  const auto& spl_row = spl_res.value()[0].rows[0];
  ASSERT_EQ(spl_row.size(), 13u);
  for (size_t i = 0; i < spl_row.size(); ++i) {
    EXPECT_FALSE(spl_row[i].IsNull()) << "column " << i;
  }
  EXPECT_EQ(spl_row[5].GetInt8(), static_cast<int64_t>(256ULL * kMiB));
  EXPECT_EQ(spl_row[12].GetInt8(), static_cast<int64_t>(50ULL * kMiB));

  // 4. POSTMASTER_RO SHOW GUCs & 55P02 rejection on SET.
  auto check_show = [&](const std::string& guc) -> std::string {
    auto r = sess->Execute("SHOW " + guc);
    EXPECT_TRUE(r.ok()) << guc << ": " << (r.ok() ? "" : r.status().message());
    if (!r.ok() || r.value().empty() || r.value()[0].rows.empty()) {
      return {};
    }
    return r.value()[0].rows[0][0].GetText();
  };

  EXPECT_EQ(check_show("block_cache_bytes"), "32MB");
  EXPECT_EQ(check_show("temp_file_limit"), "256MB");
  EXPECT_EQ(check_show("rocksdb_rate_limit_bytes_per_sec"),
            std::to_string(100ULL * kMiB));
  EXPECT_EQ(check_show("spill_io_limit_bytes_per_sec"),
            std::to_string(50ULL * kMiB));
  EXPECT_FALSE(check_show("rocksdb_write_buffer_bytes").empty());
  EXPECT_EQ(check_show("rocksdb_max_background_jobs"), "0");
  EXPECT_EQ(check_show("gc_interval_ms"), "0");
  EXPECT_EQ(check_show("auto_analyze_interval_ms"), "0");

  for (const char* ro_guc : {
           "block_cache_bytes",
           "rocksdb_write_buffer_bytes",
           "rocksdb_max_background_jobs",
           "rocksdb_rate_limit_bytes_per_sec",
           "temp_file_limit",
           "spill_io_limit_bytes_per_sec",
           "gc_interval_ms",
           "auto_analyze_interval_ms",
       }) {
    auto set_res = sess->Execute(std::string("SET ") + ro_guc + " = '1'");
    ASSERT_FALSE(set_res.ok()) << ro_guc;
    EXPECT_EQ(set_res.status().sql_state(), SqlState::CANT_CHANGE_RUNTIME_PARAM)
        << ro_guc;
  }

  // 5. `pg_catalog.rocksql_graph_indexes` 21-column schema & `graph.*` GUCs.
  const VirtualTable* graph_tbl = registry.Lookup("rocksql_graph_indexes");
  ASSERT_NE(graph_tbl, nullptr);
  const std::vector<std::pair<std::string_view, TypeId>> expected_graph_cols = {
      {"index_id", TypeId::INT4},
      {"schema_name", TypeId::TEXT},
      {"table_name", TypeId::TEXT},
      {"index_name", TypeId::TEXT},
      {"state", TypeId::TEXT},
      {"key_type", TypeId::TEXT},
      {"directed", TypeId::BOOLEAN},
      {"has_weights", TypeId::BOOLEAN},
      {"has_labels", TypeId::BOOLEAN},
      {"node_count", TypeId::INT8},
      {"live_edge_count", TypeId::INT8},
      {"deleted_edge_count", TypeId::INT8},
      {"delta_edge_count", TypeId::INT8},
      {"segment_gen", TypeId::INT8},
      {"resident_bytes", TypeId::INT8},
      {"applied_ts", TypeId::INT8},
      {"durable_applied_ts", TypeId::INT8},
      {"lag_ts", TypeId::INT8},
      {"evict_count", TypeId::INT8},
      {"reload_count", TypeId::INT8},
      {"last_error", TypeId::TEXT},
  };
  ASSERT_EQ(graph_tbl->columns.size(), expected_graph_cols.size());
  for (size_t i = 0; i < expected_graph_cols.size(); ++i) {
    EXPECT_EQ(graph_tbl->columns[i].name, expected_graph_cols[i].first);
    EXPECT_EQ(graph_tbl->columns[i].type.id, expected_graph_cols[i].second);
  }

  auto graph_res =
      sess->Execute("SELECT * FROM pg_catalog.rocksql_graph_indexes");
  ASSERT_TRUE(graph_res.ok()) << graph_res.status().message();
  EXPECT_TRUE(graph_res.value()[0].rows.empty());

  EXPECT_EQ(check_show("graph.sync_wait_timeout_ms"), "5000");
  EXPECT_EQ(check_show("graph.max_hops"), "32");
  EXPECT_EQ(check_show("graph.max_visited_nodes"), "1000000");
  ASSERT_TRUE(sess->Execute("SET graph.sync_wait_timeout_ms = 2500").ok());
  ASSERT_TRUE(sess->Execute("SET graph.max_hops = 64").ok());
  ASSERT_TRUE(sess->Execute("SET graph.max_visited_nodes = 50000").ok());
  EXPECT_EQ(check_show("graph.sync_wait_timeout_ms"), "2500");
  EXPECT_EQ(check_show("graph.max_hops"), "64");
  EXPECT_EQ(check_show("graph.max_visited_nodes"), "50000");
  EXPECT_FALSE(sess->Execute("SET graph.max_hops = 0").ok());
  EXPECT_FALSE(sess->Execute("SET graph.max_visited_nodes = 100").ok());
  ASSERT_TRUE(sess->Execute("RESET ALL").ok());
  EXPECT_EQ(check_show("graph.sync_wait_timeout_ms"), "5000");
  EXPECT_EQ(check_show("graph.max_hops"), "32");
  EXPECT_EQ(check_show("graph.max_visited_nodes"), "1000000");

  // 6. `pg_catalog.rocksql_spatial_indexes` 19-column schema & `spatial.*` GUCs.
  const VirtualTable* spatial_tbl = registry.Lookup("rocksql_spatial_indexes");
  ASSERT_NE(spatial_tbl, nullptr);
  const std::vector<std::pair<std::string_view, TypeId>> expected_spatial_cols =
      {
          {"table_id", TypeId::INT4},       {"index_id", TypeId::INT4},
          {"schema_name", TypeId::TEXT},    {"table_name", TypeId::TEXT},
          {"index_name", TypeId::TEXT},     {"artifact_id", TypeId::INT8},
          {"state", TypeId::TEXT},          {"opclass", TypeId::TEXT},
          {"node_capacity", TypeId::INT4},  {"applied_ts", TypeId::INT8},
          {"visible_ts", TypeId::INT8},     {"lag_ts", TypeId::INT8},
          {"live_items", TypeId::INT8},     {"empty_items", TypeId::INT8},
          {"delta_versions", TypeId::INT8}, {"index_bytes", TypeId::INT8},
          {"uniform_srid", TypeId::INT4},   {"compaction_count", TypeId::INT8},
          {"reload_count", TypeId::INT8},
  };
  ASSERT_EQ(spatial_tbl->columns.size(), expected_spatial_cols.size());
  for (size_t i = 0; i < expected_spatial_cols.size(); ++i) {
    EXPECT_EQ(spatial_tbl->columns[i].name, expected_spatial_cols[i].first);
    EXPECT_EQ(spatial_tbl->columns[i].type.id, expected_spatial_cols[i].second);
  }

  auto spatial_res =
      sess->Execute("SELECT * FROM pg_catalog.rocksql_spatial_indexes");
  ASSERT_TRUE(spatial_res.ok()) << spatial_res.status().message();
  EXPECT_TRUE(spatial_res.value()[0].rows.empty());

  // Verify materialization from EngineTelemetryProvider::GetSpatialIndexStats().
  {
    class MockSpatialTelemetry final : public EngineTelemetryProvider {
     public:
      std::vector<MemoryPoolSnapshotRow> SnapshotMemoryPools() const override {
        return {};
      }
      StorageStatsSnapshot SnapshotStorageStats() const override { return {}; }
      SpillStatsSnapshot SnapshotSpillStats() const override { return {}; }
      SchedulerStatsSnapshot SnapshotSchedulerStats() const override {
        return {};
      }
      std::vector<ColumnarReplicaTelemetryRow> GetColumnarReplicaStats()
          const override {
        return {};
      }
      std::vector<SpatialIndexTelemetryRow> GetSpatialIndexStats()
          const override {
        return {SpatialIndexTelemetryRow{
            .table_id = 7,
            .index_id = 19,
            .schema_name = "public",
            .table_name = "places",
            .index_name = "idx_places_geom",
            .artifact_id = 404,
            .state = "READY",
            .opclass = "gist_geometry_ops_2d",
            .node_capacity = 32,
            .applied_ts = 100,
            .visible_ts = 105,
            .lag_ts = 5,
            .live_items = 1000,
            .empty_items = 3,
            .delta_versions = 12,
            .index_bytes = 65536,
            .uniform_srid = 4326,
            .compaction_count = 2,
            .reload_count = 1,
        }};
      }
    };

    ScopedVirtualTestDir mdir("rocksql_spatial_tel_mock_test");
    auto meng = RocksEngine::Open(mdir.path.string()).value();
    auto mcat = Catalog::Load(meng.get(), false).value();
    MockSpatialTelemetry mock_tel;
    mcat->SetTelemetryProvider(&mock_tel);
    std::vector<uint32_t> full_proj(spatial_tbl->columns.size());
    std::iota(full_proj.begin(), full_proj.end(), 0u);
    auto mrows =
        MaterializeVirtualTableRows(spatial_tbl, mcat->View(), full_proj);
    ASSERT_EQ(mrows.size(), 1u);
    ASSERT_EQ(mrows[0].size(), 19u);
    EXPECT_EQ(mrows[0][0].GetInt4(), 7);
    EXPECT_EQ(mrows[0][1].GetInt4(), 19);
    EXPECT_EQ(mrows[0][2].GetText(), "public");
    EXPECT_EQ(mrows[0][3].GetText(), "places");
    EXPECT_EQ(mrows[0][4].GetText(), "idx_places_geom");
    EXPECT_EQ(mrows[0][5].GetInt8(), 404);
    EXPECT_EQ(mrows[0][6].GetText(), "READY");
    EXPECT_EQ(mrows[0][7].GetText(), "gist_geometry_ops_2d");
    EXPECT_EQ(mrows[0][8].GetInt4(), 32);
    EXPECT_EQ(mrows[0][9].GetInt8(), 100);
    EXPECT_EQ(mrows[0][10].GetInt8(), 105);
    EXPECT_EQ(mrows[0][11].GetInt8(), 5);
    EXPECT_EQ(mrows[0][12].GetInt8(), 1000);
    EXPECT_EQ(mrows[0][13].GetInt8(), 3);
    EXPECT_EQ(mrows[0][14].GetInt8(), 12);
    EXPECT_EQ(mrows[0][15].GetInt8(), 65536);
    EXPECT_EQ(mrows[0][16].GetInt4(), 4326);
    EXPECT_EQ(mrows[0][17].GetInt8(), 2);
    EXPECT_EQ(mrows[0][18].GetInt8(), 1);
    mcat->SetTelemetryProvider(nullptr);
  }

  EXPECT_EQ(check_show("spatial.enable_indexscan"), "on");
  EXPECT_EQ(check_show("spatial.catchup_timeout_ms"), "200");
  EXPECT_EQ(check_show("spatial.knn_batch_size"), "64");
  ASSERT_TRUE(sess->Execute("SET spatial.enable_indexscan = off").ok());
  ASSERT_TRUE(sess->Execute("SET spatial.catchup_timeout_ms = 1500").ok());
  ASSERT_TRUE(sess->Execute("SET spatial.knn_batch_size = 128").ok());
  EXPECT_EQ(check_show("spatial.enable_indexscan"), "off");
  EXPECT_EQ(check_show("spatial.catchup_timeout_ms"), "1500");
  EXPECT_EQ(check_show("spatial.knn_batch_size"), "128");
  EXPECT_FALSE(sess->Execute("SET spatial.enable_indexscan = maybe").ok());
  EXPECT_FALSE(sess->Execute("SET spatial.catchup_timeout_ms = 60001").ok());
  EXPECT_FALSE(sess->Execute("SET spatial.knn_batch_size = 0").ok());
  EXPECT_FALSE(sess->Execute("SET spatial.knn_batch_size = 4097").ok());
  ASSERT_TRUE(sess->Execute("RESET ALL").ok());
  EXPECT_EQ(check_show("spatial.enable_indexscan"), "on");
  EXPECT_EQ(check_show("spatial.catchup_timeout_ms"), "200");
  EXPECT_EQ(check_show("spatial.knn_batch_size"), "64");
}
