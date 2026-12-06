// =============================================================================
// Unit tests for RockSQL Milestone 3 Task 4:
//   Persistent Table Statistics (TableStats / ColumnStats) & ANALYZE Collection
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <rocksdb/write_batch.h>

#include "catalog/catalog.hpp"
#include "catalog_test_helpers.hpp"
#include "catalog/catalog_codec.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

}  // namespace

TEST(StatsAnalyzeTest, AnalyzeComputesPersistsAndReloadsTableAndColumnStats) {
  auto tmp = FreshTestDir("rocksql_m3_stats_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  uint32_t tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();
    ASSERT_TRUE(
        s->Execute(
             "CREATE TABLE metrics (id INT PRIMARY KEY, grp INT, tag TEXT)")
            .ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO metrics VALUES "
                     "(1, 10, 'a'), (2, 10, 'b'), (3, 20, NULL), (4, 20, 'a')")
                    .ok());

    auto res = s->Execute("ANALYZE metrics");
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].command_tag, "ANALYZE");

    tid = db->catalog()->GetTable("public", "metrics").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->table_id, tid);
    EXPECT_EQ(st->row_count, 4u);
    ASSERT_EQ(st->column_stats.size(), 3u);
    EXPECT_EQ(st->column_stats[0].ndv, 4u);  // id: 4 distinct
    EXPECT_EQ(st->column_stats[1].ndv, 2u);  // grp: {10, 20}
    ASSERT_TRUE(st->column_stats[1].min_val.has_value());
    ASSERT_TRUE(st->column_stats[1].max_val.has_value());
    EXPECT_EQ(st->column_stats[1].min_val->GetInt4(), 10);
    EXPECT_EQ(st->column_stats[1].max_val->GetInt4(), 20);
    EXPECT_NEAR(st->column_stats[2].null_frac, 0.25, 1e-6);  // 1 of 4 NULL
    EXPECT_EQ(st->column_stats[2].ndv, 2u);                  // {'a', 'b'}
    ASSERT_TRUE(st->column_stats[2].min_val.has_value());
    ASSERT_TRUE(st->column_stats[2].max_val.has_value());
    EXPECT_EQ(st->column_stats[2].min_val->GetText(), "a");
    EXPECT_EQ(st->column_stats[2].max_val->GetText(), "b");
  }

  // Reload from disk: persisted stats survive restart.
  {
    auto db = Database::Open(cfg).value();
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->row_count, 4u);
    ASSERT_EQ(st->column_stats.size(), 3u);
    EXPECT_EQ(st->column_stats[1].ndv, 2u);
    EXPECT_EQ(st->column_stats[1].min_val->GetInt4(), 10);
    EXPECT_EQ(st->column_stats[1].max_val->GetInt4(), 20);
    EXPECT_NEAR(st->column_stats[2].null_frac, 0.25, 1e-6);
    EXPECT_EQ(st->column_stats[2].ndv, 2u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, EmptyTableAllNullColumnsAndHiddenRowIdExcluded) {
  auto tmp = FreshTestDir("rocksql_m3_stats_empty_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    // No explicit PRIMARY KEY -> table has hidden _rowid column internally,
    // which ANALYZE must exclude from column_stats.
    ASSERT_TRUE(s->Execute("CREATE TABLE events (name TEXT, note TEXT)").ok());
    const uint32_t tid =
        db->catalog()->GetTable("public", "events").value()->table_id;

    // Before ANALYZE, GetTableStats returns std::nullopt.
    EXPECT_FALSE(db->catalog()->GetTableStats(tid).has_value());

    // Empty table ANALYZE.
    auto r0 = s->Execute("ANALYZE events");
    ASSERT_TRUE(r0.ok()) << r0.status().message();
    EXPECT_EQ(r0.value()[0].command_tag, "ANALYZE");

    auto st0 = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st0.has_value());
    EXPECT_EQ(st0->row_count, 0u);
    ASSERT_EQ(st0->column_stats.size(), 2u);
    for (const ColumnStats& cs : st0->column_stats) {
      EXPECT_DOUBLE_EQ(cs.null_frac, 0.0);
      EXPECT_EQ(cs.ndv, 0u);
      EXPECT_FALSE(cs.min_val.has_value());
      EXPECT_FALSE(cs.max_val.has_value());
    }

    // All-NULL second column, non-NULL first column.
    ASSERT_TRUE(
        s->Execute(
             "INSERT INTO events VALUES ('alpha', NULL), ('beta', NULL), "
             "('alpha', NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("ANALYZE events").ok());

    auto st1 = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st1.has_value());
    EXPECT_EQ(st1->row_count, 3u);
    ASSERT_EQ(st1->column_stats.size(), 2u);
    EXPECT_DOUBLE_EQ(st1->column_stats[0].null_frac, 0.0);
    EXPECT_EQ(st1->column_stats[0].ndv, 2u);
    EXPECT_EQ(st1->column_stats[0].min_val->GetText(), "alpha");
    EXPECT_EQ(st1->column_stats[0].max_val->GetText(), "beta");

    EXPECT_DOUBLE_EQ(st1->column_stats[1].null_frac, 1.0);
    EXPECT_EQ(st1->column_stats[1].ndv, 0u);
    EXPECT_FALSE(st1->column_stats[1].min_val.has_value());
    EXPECT_FALSE(st1->column_stats[1].max_val.has_value());
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, AllEightTypesMinMaxNdvAndRestartRoundTrip) {
  auto tmp = FreshTestDir("rocksql_m3_stats_alltypes_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  uint32_t tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(s->Execute(
                     "CREATE TABLE all_types ("
                     "  id INT PRIMARY KEY,"
                     "  flag BOOLEAN,"
                     "  big BIGINT,"
                     "  flt DOUBLE PRECISION,"
                     "  txt TEXT,"
                     "  num NUMERIC(12, 2),"
                     "  dt DATE,"
                     "  ts TIMESTAMP"
                     ")")
                    .ok());

    // Include -0.0 / +0.0 / NaN for FLOAT8 (canonicalized by KeyCodec),
    // literal "NULL" / "" for TEXT, negative/positive NUMERIC(12,2), DATE,
    // and TIMESTAMP.
    ASSERT_TRUE(
        s->Execute(
             "INSERT INTO all_types VALUES "
             "(1, false, -100, '-0.0'::FLOAT8, 'NULL', -12.34, '1999-12-31', "
             "'2000-01-01 00:00:00.250000'),"
             "(2, true,  5000000000, '0.0'::FLOAT8, '', 0.00, '2026-11-27', "
             "'2026-11-27 12:34:56.789'),"
             "(3, true,  -100, 'NaN'::FLOAT8, 'zzz', 99.95, '2020-02-29', "
             "'2020-02-29 23:59:59'),"
             "(4, NULL,  NULL, 'NaN'::FLOAT8, NULL, NULL, NULL, NULL)")
            .ok());

    ASSERT_TRUE(s->Execute("ANALYZE all_types").ok());
    tid = db->catalog()->GetTable("public", "all_types").value()->table_id;
  }

  // Reload database and verify every type's stats round-tripped cleanly.
  {
    auto db = Database::Open(cfg).value();
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->row_count, 4u);
    ASSERT_EQ(st->column_stats.size(), 8u);

    // col 1: flag BOOLEAN -> {false, true}, 1/4 null
    EXPECT_NEAR(st->column_stats[1].null_frac, 0.25, 1e-6);
    EXPECT_EQ(st->column_stats[1].ndv, 2u);
    EXPECT_FALSE(st->column_stats[1].min_val->GetBool());
    EXPECT_TRUE(st->column_stats[1].max_val->GetBool());

    // col 2: big INT8 -> {-100, 5000000000}, 1/4 null
    EXPECT_NEAR(st->column_stats[2].null_frac, 0.25, 1e-6);
    EXPECT_EQ(st->column_stats[2].ndv, 2u);
    EXPECT_EQ(st->column_stats[2].min_val->GetInt8(), -100);
    EXPECT_EQ(st->column_stats[2].max_val->GetInt8(), 5000000000LL);

    // col 3: flt FLOAT8 -> {-0.0 == +0.0, NaN == NaN} => 2 distinct values!
    EXPECT_DOUBLE_EQ(st->column_stats[3].null_frac, 0.0);
    EXPECT_EQ(st->column_stats[3].ndv, 2u);
    EXPECT_DOUBLE_EQ(st->column_stats[3].min_val->GetFloat8(), 0.0);
    EXPECT_TRUE(std::isnan(st->column_stats[3].max_val->GetFloat8()));

    // col 4: txt TEXT -> {"", "NULL", "zzz"} (literal "NULL" != SQL NULL)
    EXPECT_NEAR(st->column_stats[4].null_frac, 0.25, 1e-6);
    EXPECT_EQ(st->column_stats[4].ndv, 3u);
    EXPECT_EQ(st->column_stats[4].min_val->GetText(), "");
    EXPECT_EQ(st->column_stats[4].max_val->GetText(), "zzz");

    // col 5: num NUMERIC(12, 2) -> {-12.34, 0.00, 99.95}
    EXPECT_NEAR(st->column_stats[5].null_frac, 0.25, 1e-6);
    EXPECT_EQ(st->column_stats[5].ndv, 3u);
    EXPECT_EQ(st->column_stats[5].min_val->Type(),
              LogicalType::Numeric(12, 2));
    EXPECT_EQ(st->column_stats[5].min_val->ToPgText(), "-12.34");
    EXPECT_EQ(st->column_stats[5].max_val->ToPgText(), "99.95");

    // col 6: dt DATE -> ['1999-12-31', '2026-11-27']
    EXPECT_EQ(st->column_stats[6].ndv, 3u);
    EXPECT_EQ(st->column_stats[6].min_val->ToPgText(), "1999-12-31");
    EXPECT_EQ(st->column_stats[6].max_val->ToPgText(), "2026-11-27");

    // col 7: ts TIMESTAMP -> ['2000-01-01 00:00:00.25', '2026-11-27 12:34:56.789']
    EXPECT_EQ(st->column_stats[7].ndv, 3u);
    EXPECT_EQ(st->column_stats[7].min_val->ToPgText(),
              "2000-01-01 00:00:00.25");
    EXPECT_EQ(st->column_stats[7].max_val->ToPgText(),
              "2026-11-27 12:34:56.789");
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, BareAnalyzeAllTablesRespectsMvccAndReanalyzeUpdates) {
  auto tmp = FreshTestDir("rocksql_m3_stats_bare_mvcc_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();

    // Bare ANALYZE on an empty catalog succeeds cleanly.
    auto empty_an = s1->Execute("ANALYZE;");
    ASSERT_TRUE(empty_an.ok()) << empty_an.status().message();
    EXPECT_EQ(empty_an.value()[0].command_tag, "ANALYZE");

    ASSERT_TRUE(s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(s1->Execute("CREATE TABLE t2 (k INT PRIMARY KEY)").ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO t1 VALUES (1, 100), (2, 200)").ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO t2 VALUES (10), (20), (30)").ok());

    // Start uncommitted writes in s2; ANALYZE in s1 must NOT see them.
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(s2->Execute("INSERT INTO t1 VALUES (3, 999)").ok());
    ASSERT_TRUE(s2->Execute("DELETE FROM t2 WHERE k = 10").ok());

    auto res = s1->Execute("ANALYZE");
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].command_tag, "ANALYZE");

    const uint32_t t1_id =
        db->catalog()->GetTable("public", "t1").value()->table_id;
    const uint32_t t2_id =
        db->catalog()->GetTable("public", "t2").value()->table_id;

    auto st1 = db->catalog()->GetTableStats(t1_id);
    auto st2 = db->catalog()->GetTableStats(t2_id);
    ASSERT_TRUE(st1.has_value());
    ASSERT_TRUE(st2.has_value());
    EXPECT_EQ(st1->row_count, 2u);
    EXPECT_EQ(st2->row_count, 3u);

    // Commit s2, then re-run ANALYZE on t1 and t2.
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    ASSERT_TRUE(s1->Execute("ANALYZE").ok());

    st1 = db->catalog()->GetTableStats(t1_id);
    st2 = db->catalog()->GetTableStats(t2_id);
    ASSERT_TRUE(st1.has_value());
    ASSERT_TRUE(st2.has_value());
    EXPECT_EQ(st1->row_count, 3u);
    EXPECT_EQ(st1->column_stats[1].max_val->GetInt4(), 999);
    EXPECT_EQ(st2->row_count, 2u);
    EXPECT_EQ(st2->column_stats[0].min_val->GetInt4(), 20);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, AnalyzeInTxnRejectedAndMissingTableErrors) {
  auto tmp = FreshTestDir("rocksql_m3_stats_txn_err_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE items (id INT PRIMARY KEY)").ok());

    // Missing table -> 42P01.
    auto missing = s->Execute("ANALYZE no_such_table");
    EXPECT_FALSE(missing.ok());
    EXPECT_EQ(missing.status().sql_state(), SqlState::UNDEFINED_TABLE);

    // Disallowed inside explicit BEGIN...COMMIT -> 0A000 and transitions to 'E'.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');
    auto in_txn = s->Execute("ANALYZE items");
    EXPECT_FALSE(in_txn.ok());
    EXPECT_EQ(in_txn.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
    EXPECT_EQ(s->TransactionStatusChar(), 'E');

    // Subsequent statement in failed block returns 25P02.
    auto ignored = s->Execute("SELECT 1");
    EXPECT_FALSE(ignored.ok());
    EXPECT_EQ(ignored.status().sql_state(),
              SqlState::IN_FAILED_SQL_TRANSACTION);

    ASSERT_TRUE(s->Execute("ROLLBACK").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'I');

    // Bare ANALYZE inside BEGIN is also disallowed.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    auto bare_in_txn = s->Execute("ANALYZE");
    EXPECT_FALSE(bare_in_txn.ok());
    EXPECT_EQ(bare_in_txn.status().sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);
    EXPECT_EQ(s->TransactionStatusChar(), 'E');
    ASSERT_TRUE(s->Execute("ROLLBACK").ok());
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, CatalogApiListDropPurgeOrphanAndCorruptJsonSafety) {
  auto tmp = FreshTestDir("rocksql_m3_stats_catalog_test");

  uint32_t t1_id = 0;
  uint32_t t2_id = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();

    t1_id = test_helpers::TestCreateTable(cat.get(), eng.get(),
                                          {"public",
                                           "b_tbl",
                                           {{0, "id", {TypeId::INT4}, false}},
                                           {"id"},
                                           false})
                .value()
                ->table_id;
    t2_id = test_helpers::TestCreateTable(cat.get(), eng.get(),
                                          {"public",
                                           "a_tbl",
                                           {{0, "id", {TypeId::INT4}, false}},
                                           {"id"},
                                           false})
                .value()
                ->table_id;

    // ListTables returns all tables sorted deterministically by table_id.
    auto tables = cat->ListTables();
    ASSERT_EQ(tables.size(), 2u);
    EXPECT_EQ(tables[0]->table_id, t1_id);
    EXPECT_EQ(tables[1]->table_id, t2_id);

    // UpdateTableStats on missing table_id returns 42P01.
    TableStats missing_stats;
    missing_stats.table_id = 999999u;
    auto missing_st = cat->UpdateTableStats(missing_stats);
    EXPECT_FALSE(missing_st.ok());
    EXPECT_EQ(missing_st.sql_state(), SqlState::UNDEFINED_TABLE);

    // Persist stats for both tables.
    TableStats s1;
    s1.table_id = t1_id;
    s1.row_count = 7;
    s1.column_stats = {{0, 0.0, 7, Value::MakeInt4(1), Value::MakeInt4(7)}};
    ASSERT_TRUE(cat->UpdateTableStats(s1).ok());

    TableStats s2;
    s2.table_id = t2_id;
    s2.row_count = 3;
    s2.column_stats = {{0, 0.0, 3, Value::MakeInt4(10), Value::MakeInt4(30)}};
    ASSERT_TRUE(cat->UpdateTableStats(s2).ok());

    ASSERT_TRUE(eng->GetSys("stats:" + std::to_string(t1_id)).value().has_value());

    // DropTable atomically deletes stats:<t1_id> from cf_sys and cache.
    ASSERT_TRUE(
        test_helpers::TestDropTable(cat.get(), eng.get(), "public", "b_tbl", false)
            .ok());
    EXPECT_FALSE(cat->GetTableStats(t1_id).has_value());
    EXPECT_FALSE(eng->GetSys("stats:" + std::to_string(t1_id)).value().has_value());
    EXPECT_TRUE(cat->GetTableStats(t2_id).has_value());

    // Orphaned stats key for a non-existent table_id is safely ignored on Load.
    TableStats orphan;
    orphan.table_id = 99999;
    orphan.row_count = 1;
    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutSys("stats:99999",
                 catalog_detail::SerializeTableStatsProto(orphan).value());
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());
  }

  // Reload succeeds, ignores orphaned stats:99999, and keeps t2 stats.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false);
    ASSERT_TRUE(cat.ok()) << cat.status().message();
    EXPECT_FALSE(cat.value()->GetTableStats(99999u).has_value());
    ASSERT_TRUE(cat.value()->GetTableStats(t2_id).has_value());
    EXPECT_EQ(cat.value()->GetTableStats(t2_id)->row_count, 3u);

    // Corrupt Protobuf bytes under stats:<t2_id> must NOT brick startup:
    // `Catalog::Load` logs a warning and skips the corrupt stats entry cleanly
    // so the database still opens and `ANALYZE` can rebuild stats.
    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutSys("stats:" + std::to_string(t2_id), "\xff\xff\xff\x01corrupt!");
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());
  }

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false);
    ASSERT_TRUE(cat.ok()) << cat.status().message();
    EXPECT_FALSE(cat.value()->GetTableStats(t2_id).has_value());
  }

  // Type-mismatched binary StatValuePb (e.g. TEXT min_val for an INT4 column)
  // is likewise warned and skipped cleanly on Load.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TableStats mismatched;
    mismatched.table_id = t2_id;
    mismatched.row_count = 3;
    ColumnStats bad_col;
    bad_col.col_id = 0;
    bad_col.null_frac = 0.0;
    bad_col.ndv = 3;
    bad_col.min_val = Value::MakeText("not_an_int");
    bad_col.max_val = Value::MakeInt4(30);
    mismatched.column_stats.push_back(std::move(bad_col));

    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutSys("stats:" + std::to_string(t2_id),
                 catalog_detail::SerializeTableStatsProto(mismatched).value());
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto cat = Catalog::Load(eng.get(), false);
    ASSERT_TRUE(cat.ok()) << cat.status().message();
    EXPECT_FALSE(cat.value()->GetTableStats(t2_id).has_value());
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, LargeCardinalityNdvExtrapolatesAndBoundsMemory) {
  auto tmp = FreshTestDir("rocksql_m3_stats_ndv_cap_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE big (id INT PRIMARY KEY)").ok());

    // Insert 70,000 unique rows in batches so exact hash set hits its 65,536
    // cap and exercises linear extrapolation bounded by row_count.
    constexpr int kTotalRows = 70000;
    constexpr int kBatchSize = 5000;
    for (int start = 1; start <= kTotalRows; start += kBatchSize) {
      std::string sql = "INSERT INTO big VALUES ";
      const int end = std::min(kTotalRows, start + kBatchSize - 1);
      for (int v = start; v <= end; ++v) {
        if (v > start) {
          sql.push_back(',');
        }
        sql.push_back('(');
        sql.append(std::to_string(v));
        sql.push_back(')');
      }
      ASSERT_TRUE(s->Execute(sql).ok());
    }

    ASSERT_TRUE(s->Execute("ANALYZE big").ok());
    const uint32_t tid =
        db->catalog()->GetTable("public", "big").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->row_count, static_cast<uint64_t>(kTotalRows));
    ASSERT_EQ(st->column_stats.size(), 1u);
    EXPECT_GE(st->column_stats[0].ndv, 65536u);
    EXPECT_LE(st->column_stats[0].ndv, static_cast<uint64_t>(kTotalRows));
    EXPECT_EQ(st->column_stats[0].ndv, static_cast<uint64_t>(kTotalRows));
    EXPECT_EQ(st->column_stats[0].min_val->GetInt4(), 1);
    EXPECT_EQ(st->column_stats[0].max_val->GetInt4(), kTotalRows);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     PinnedSnapshotWithConcurrentUpdatesVacuumAndZeroActiveTxns) {
  auto tmp = FreshTestDir("rocksql_m3_stats_concurrent_vacuum_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 2;

  {
    auto db = Database::Open(cfg).value();
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE snap_a (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE snap_b (id INT PRIMARY KEY, v INT)").ok());

    constexpr int kRows = 100;
    std::string ins_a = "INSERT INTO snap_a VALUES ";
    std::string ins_b = "INSERT INTO snap_b VALUES ";
    for (int i = 1; i <= kRows; ++i) {
      if (i > 1) {
        ins_a.push_back(',');
        ins_b.push_back(',');
      }
      const std::string pair =
          "(" + std::to_string(i) + "," + std::to_string(i) + ")";
      ins_a += pair;
      ins_b += pair;
    }
    ASSERT_TRUE(setup->Execute(ins_a).ok());
    ASSERT_TRUE(setup->Execute(ins_b).ok());

    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);
    ASSERT_TRUE(setup->Execute("ANALYZE").ok());
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);
    EXPECT_FALSE(setup->Execute("ANALYZE missing_rel").ok());
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);

    // Run concurrent UPDATEs, explicit VACUUM, and ANALYZE across threads
    // while background MvccGc also runs every 2 ms.
    std::atomic<bool> stop{false};
    std::atomic<int> failures{0};

    std::thread writer([&]() {
      auto s = db->CreateSession();
      for (int iter = 1; iter <= 40 && !stop.load(); ++iter) {
        // Atomically advance both tables inside one explicit transaction so
        // any snapshot pinned by ANALYZE observes a consistent row_count = 100
        // and clean MVCC versions without GC pulling out versions mid-scan.
        if (!s->Execute("BEGIN").ok() ||
            !s->Execute("UPDATE snap_a SET v = v + 1").ok() ||
            !s->Execute("UPDATE snap_b SET v = v + 1").ok() ||
            !s->Execute("COMMIT").ok()) {
          failures.fetch_add(1);
          stop.store(true);
          break;
        }
      }
    });

    std::thread vacuumer([&]() {
      auto s = db->CreateSession();
      for (int iter = 0; iter < 40 && !stop.load(); ++iter) {
        if (!s->Execute("VACUUM").ok()) {
          failures.fetch_add(1);
          stop.store(true);
          break;
        }
      }
    });

    std::thread analyzer([&]() {
      auto s = db->CreateSession();
      const uint32_t ta =
          db->catalog()->GetTable("public", "snap_a").value()->table_id;
      const uint32_t tb =
          db->catalog()->GetTable("public", "snap_b").value()->table_id;
      for (int iter = 0; iter < 30 && !stop.load(); ++iter) {
        auto r = s->Execute(iter % 2 == 0 ? "ANALYZE" : "ANALYZE snap_a");
        if (!r.ok()) {
          failures.fetch_add(1);
          stop.store(true);
          break;
        }
        auto sta = db->catalog()->GetTableStats(ta);
        auto stb = db->catalog()->GetTableStats(tb);
        if (!sta.has_value() || !stb.has_value() ||
            sta->row_count != static_cast<uint64_t>(kRows) ||
            stb->row_count != static_cast<uint64_t>(kRows)) {
          failures.fetch_add(1);
          stop.store(true);
          break;
        }
        // Phase 6.4a H9-a: bare `ANALYZE;` intentionally uses a separate
        // short-lived MVCC snapshot per table (unpinning `snap_a` before
        // scanning `snap_b` so GC is never pinned across the whole database).
        // Therefore each individual table's snapshot MUST be internally
        // consistent (`max - min == kRows - 1`, zero torn rows or reclaimed
        // versions), and since `snap_b` is scanned after `snap_a` in
        // canonical alphabetical order, `stb` observes a snapshot >= `sta`.
        const int32_t a_min = sta->column_stats[1].min_val->GetInt4();
        const int32_t a_max = sta->column_stats[1].max_val->GetInt4();
        const int32_t b_min = stb->column_stats[1].min_val->GetInt4();
        const int32_t b_max = stb->column_stats[1].max_val->GetInt4();
        if ((a_max - a_min) != (kRows - 1) ||
            (b_max - b_min) != (kRows - 1) ||
            (iter % 2 == 0 && b_min < a_min)) {
          failures.fetch_add(1);
          stop.store(true);
          break;
        }
      }
    });

    writer.join();
    vacuumer.join();
    analyzer.join();

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);

    // Final ANALYZE after all workers complete matches final committed values.
    ASSERT_TRUE(setup->Execute("ANALYZE").ok());
    EXPECT_EQ(db->txn_manager()->ActiveTxnCount(), 0u);

    const uint32_t ta =
        db->catalog()->GetTable("public", "snap_a").value()->table_id;
    const uint32_t tb =
        db->catalog()->GetTable("public", "snap_b").value()->table_id;
    auto sta = db->catalog()->GetTableStats(ta);
    auto stb = db->catalog()->GetTableStats(tb);
    ASSERT_TRUE(sta.has_value());
    ASSERT_TRUE(stb.has_value());
    EXPECT_EQ(sta->row_count, static_cast<uint64_t>(kRows));
    EXPECT_EQ(stb->row_count, static_cast<uint64_t>(kRows));
    EXPECT_EQ(sta->column_stats[1].min_val->GetInt4(), 41);
    EXPECT_EQ(sta->column_stats[1].max_val->GetInt4(), 140);
    EXPECT_EQ(stb->column_stats[1].min_val->GetInt4(), 41);
    EXPECT_EQ(stb->column_stats[1].max_val->GetInt4(), 140);
  }

  std::filesystem::remove_all(tmp);
}
