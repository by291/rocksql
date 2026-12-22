// =============================================================================
// Unit tests for RockSQL ANALYZE & statistics collection:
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
#include "catalog/catalog_codec.hpp"
#include "catalog/stats_manager.hpp"
#include "common/types/geometry_codec.hpp"
#include "execution/stats/spatial_stats_collector.hpp"
#include "execution/stats/stats_analyzer.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/catalog_test_helpers.hpp"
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
    ASSERT_TRUE(
        s->Execute("INSERT INTO metrics VALUES "
                   "(1, 10, 'a'), (2, 10, 'b'), (3, 20, NULL), (4, 20, 'a')")
            .ok());

    auto res = s->Execute("ANALYZE metrics");
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].command_tag, "ANALYZE");

    tid = db->catalog()->GetTable("public", "metrics").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_NE(st, nullptr);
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
    ASSERT_NE(st, nullptr);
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

    // Before ANALYZE, GetTableStats returns nullptr.
    EXPECT_EQ(db->catalog()->GetTableStats(tid), nullptr);

    // Empty table ANALYZE.
    auto r0 = s->Execute("ANALYZE events");
    ASSERT_TRUE(r0.ok()) << r0.status().message();
    EXPECT_EQ(r0.value()[0].command_tag, "ANALYZE");

    auto st0 = db->catalog()->GetTableStats(tid);
    ASSERT_NE(st0, nullptr);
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
        s->Execute("INSERT INTO events VALUES ('alpha', NULL), ('beta', NULL), "
                   "('alpha', NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("ANALYZE events").ok());

    auto st1 = db->catalog()->GetTableStats(tid);
    ASSERT_NE(st1, nullptr);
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

    ASSERT_TRUE(s->Execute("CREATE TABLE all_types ("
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
    ASSERT_NE(st, nullptr);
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
    EXPECT_EQ(st->column_stats[5].min_val->Type(), LogicalType::Numeric(12, 2));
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

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT)").ok());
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
    ASSERT_NE(st1, nullptr);
    ASSERT_NE(st2, nullptr);
    EXPECT_EQ(st1->row_count, 2u);
    EXPECT_EQ(st2->row_count, 3u);

    // Commit s2, then re-run ANALYZE on t1 and t2.
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    ASSERT_TRUE(s1->Execute("ANALYZE").ok());

    st1 = db->catalog()->GetTableStats(t1_id);
    st2 = db->catalog()->GetTableStats(t2_id);
    ASSERT_NE(st1, nullptr);
    ASSERT_NE(st2, nullptr);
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
    s1.column_stats = {ColumnStats{.col_id = 0,
                                   .null_frac = 0.0,
                                   .ndv = 7,
                                   .min_val = Value::MakeInt4(1),
                                   .max_val = Value::MakeInt4(7)}};
    ASSERT_TRUE(cat->UpdateTableStats(s1).ok());

    TableStats s2;
    s2.table_id = t2_id;
    s2.row_count = 3;
    s2.column_stats = {ColumnStats{.col_id = 0,
                                   .null_frac = 0.0,
                                   .ndv = 3,
                                   .min_val = Value::MakeInt4(10),
                                   .max_val = Value::MakeInt4(30)}};
    ASSERT_TRUE(cat->UpdateTableStats(s2).ok());

    ASSERT_TRUE(
        eng->GetSys("stats:" + std::to_string(t1_id)).value().has_value());

    // DropTable atomically deletes stats:<t1_id> from cf_sys and cache.
    ASSERT_TRUE(test_helpers::TestDropTable(cat.get(), eng.get(), "public",
                                            "b_tbl", false)
                    .ok());
    EXPECT_EQ(cat->GetTableStats(t1_id), nullptr);
    EXPECT_FALSE(
        eng->GetSys("stats:" + std::to_string(t1_id)).value().has_value());
    EXPECT_NE(cat->GetTableStats(t2_id), nullptr);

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
    EXPECT_EQ(cat.value()->GetTableStats(99999u), nullptr);
    ASSERT_NE(cat.value()->GetTableStats(t2_id), nullptr);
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
    EXPECT_EQ(cat.value()->GetTableStats(t2_id), nullptr);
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
    EXPECT_EQ(cat.value()->GetTableStats(t2_id), nullptr);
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
    ASSERT_NE(st, nullptr);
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
        if (sta == nullptr || stb == nullptr ||
            sta->row_count != static_cast<uint64_t>(kRows) ||
            stb->row_count != static_cast<uint64_t>(kRows)) {
          failures.fetch_add(1);
          stop.store(true);
          break;
        }
        // bare `ANALYZE;` intentionally uses a separate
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
        if ((a_max - a_min) != (kRows - 1) || (b_max - b_min) != (kRows - 1) ||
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
    ASSERT_NE(sta, nullptr);
    ASSERT_NE(stb, nullptr);
    EXPECT_EQ(sta->row_count, static_cast<uint64_t>(kRows));
    EXPECT_EQ(stb->row_count, static_cast<uint64_t>(kRows));
    EXPECT_EQ(sta->column_stats[1].min_val->GetInt4(), 41);
    EXPECT_EQ(sta->column_stats[1].max_val->GetInt4(), 140);
    EXPECT_EQ(stb->column_stats[1].min_val->GetInt4(), 41);
    EXPECT_EQ(stb->column_stats[1].max_val->GetInt4(), 140);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     ZeroCopyPointerIdentityPreEncodedCachesAndPgClassReltuples) {
  auto tmp = FreshTestDir("rocksql_stats_zerocopy_identity_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE items (id INT PRIMARY KEY, grp INT, tag TEXT)")
            .ok());
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 1; i <= 200; ++i) {
      const int grp = (i <= 120) ? 1 : (i % 20);
      ASSERT_TRUE(s->Execute("INSERT INTO items VALUES (" + std::to_string(i) +
                             ", " + std::to_string(grp) + ", 'tag_" +
                             std::to_string(i) + "')")
                      .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    ASSERT_TRUE(s->Execute("ANALYZE items").ok());

    const uint32_t tid =
        db->catalog()->GetTable("public", "items").value()->table_id;
    auto p1 = db->catalog()->GetTableStats(tid);
    auto p2 = db->catalog()->GetTableStats(tid);
    ASSERT_NE(p1, nullptr);
    ASSERT_NE(p2, nullptr);
    // Repeated lookups MUST share the exact immutable `TableStats` instance.
    EXPECT_EQ(p1.get(), p2.get());

    // O(1) lookup index and pre-encoded canonical byte caches are populated.
    EXPECT_EQ(p1->col_id_to_idx.size(), p1->column_stats.size());
    for (const ColumnStats& cs : p1->column_stats) {
      EXPECT_EQ(p1->FindColumnStats(cs.col_id), &cs);
      ASSERT_EQ(cs.encoded_mcv_keys.size(), cs.mcv.size());
      for (size_t i = 0; i < cs.mcv.size(); ++i) {
        std::string expected;
        KeyCodec::EncodeValueAsc(cs.mcv[i].value, &expected);
        EXPECT_EQ(cs.encoded_mcv_keys[i], expected);
      }
      ASSERT_EQ(cs.encoded_histogram_bounds.size(), cs.histogram_bounds.size());
      for (size_t i = 0; i < cs.histogram_bounds.size(); ++i) {
        std::string expected;
        KeyCodec::EncodeValueAsc(cs.histogram_bounds[i], &expected);
        EXPECT_EQ(cs.encoded_histogram_bounds[i], expected);
      }
      if (cs.min_val.has_value()) {
        std::string expected;
        KeyCodec::EncodeValueAsc(*cs.min_val, &expected);
        ASSERT_TRUE(cs.encoded_min_key.has_value());
        EXPECT_EQ(*cs.encoded_min_key, expected);
      }
      if (cs.max_val.has_value()) {
        std::string expected;
        KeyCodec::EncodeValueAsc(*cs.max_val, &expected);
        ASSERT_TRUE(cs.encoded_max_key.has_value());
        EXPECT_EQ(*cs.encoded_max_key, expected);
      }
    }

    // Insert 50 more rows post-`ANALYZE`: `LiveTableStatsView` reflects 250
    // effective rows immediately while `pg_class.reltuples` retains base 200.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 201; i <= 250; ++i) {
      ASSERT_TRUE(s->Execute("INSERT INTO items VALUES (" + std::to_string(i) +
                             ", 2, 'tag_" + std::to_string(i) + "')")
                      .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    const LiveTableStatsView live = db->catalog()->GetLiveTableStats(tid);
    ASSERT_NE(live.base, nullptr);
    EXPECT_EQ(live.base.get(), p1.get());
    EXPECT_EQ(live.base->row_count, 200u);
    EXPECT_EQ(live.live_row_delta, 50);
    EXPECT_EQ(live.EffectiveRowCount(), 250u);

    auto rel_res = s->Execute(
        "SELECT reltuples FROM pg_catalog.pg_class WHERE relname = 'items'");
    ASSERT_TRUE(rel_res.ok()) << rel_res.status().message();
    ASSERT_EQ(rel_res.value().size(), 1u);
    ASSERT_EQ(rel_res.value()[0].rows.size(), 1u);
    EXPECT_DOUBLE_EQ(rel_res.value()[0].rows[0][0].GetFloat8(), 200.0);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     ShardedMutationCountersPersistAcrossRestartAndCleanupOnDdl) {
  auto tmp = FreshTestDir("rocksql_stats_mut_persist_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  uint32_t keep_tid = 0;
  uint32_t drop_tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE keep_t (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE drop_t (id INT PRIMARY KEY, v INT)").ok());
    keep_tid = db->catalog()->GetTable("public", "keep_t").value()->table_id;
    drop_tid = db->catalog()->GetTable("public", "drop_t").value()->table_id;

    ASSERT_TRUE(s->Execute("INSERT INTO keep_t VALUES (1, 10), (2, 20)").ok());
    ASSERT_TRUE(s->Execute("ANALYZE keep_t").ok());
    ASSERT_TRUE(
        s->Execute("INSERT INTO keep_t VALUES (3, 30), (4, 40), (5, 50)").ok());
    ASSERT_TRUE(s->Execute("UPDATE keep_t SET v = 99 WHERE id = 1").ok());

    ASSERT_TRUE(s->Execute("INSERT INTO drop_t VALUES (1, 1), (2, 2)").ok());
    ASSERT_TRUE(db->catalog()->FlushDirtyMutationCounters().ok());
    ASSERT_TRUE(db->engine()
                    ->GetSys(StatsManager::StatsMutKey(drop_tid))
                    .value()
                    .has_value());

    // Dropping `drop_t` removes both `stats:<tid>` and `stats_mut:<tid>`.
    ASSERT_TRUE(s->Execute("DROP TABLE drop_t").ok());
    EXPECT_FALSE(db->engine()
                     ->GetSys(StatsManager::StatsMutKey(drop_tid))
                     .value()
                     .has_value());

    // Inject orphaned and corrupt `stats_mut:*` keys to verify startup
    // tolerance.
    ASSERT_TRUE(db->engine()
                    ->PutSys("stats_mut:99999", std::string(24, '\0'), false)
                    .ok());
    ASSERT_TRUE(
        db->engine()->PutSys("stats_mut:bad_id", "corrupt", false).ok());

    // Destructor flushes remaining dirty counters unconditionally.
  }

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    // Persisted modification counts & online `live_row_delta` survive reopen.
    EXPECT_EQ(db->catalog()->SnapshotTableModificationCount(keep_tid), 6u);
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(keep_tid), 4u);

    const LiveTableStatsView live = db->catalog()->GetLiveTableStats(keep_tid);
    ASSERT_NE(live.base, nullptr);
    EXPECT_EQ(live.base->row_count, 2u);
    EXPECT_EQ(live.live_row_delta, 3);
    EXPECT_EQ(live.EffectiveRowCount(), 5u);

    // `TRUNCATE` resets live delta and clears live bounds cleanly.
    ASSERT_TRUE(s->Execute("TRUNCATE TABLE keep_t").ok());
    EXPECT_EQ(db->catalog()->GetTableStats(keep_tid), nullptr);
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(keep_tid), 0u);
    ASSERT_TRUE(s->Execute("INSERT INTO keep_t VALUES (10, 100)").ok());
    ASSERT_TRUE(s->Execute("ANALYZE keep_t").ok());
    const LiveTableStatsView post_trunc =
        db->catalog()->GetLiveTableStats(keep_tid);
    ASSERT_NE(post_trunc.base, nullptr);
    EXPECT_EQ(post_trunc.base->row_count, 1u);
    EXPECT_EQ(post_trunc.live_row_delta, 0);
    EXPECT_EQ(post_trunc.EffectiveRowCount(), 1u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     SameTxnInsertDeleteNetZeroAndLinearizableAnalyzeHandoff) {
  auto tmp = FreshTestDir("rocksql_stats_linearizable_handoff_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE ledger (id INT PRIMARY KEY, amt INT)").ok());
    const uint32_t tid =
        db->catalog()->GetTable("public", "ledger").value()->table_id;

    // Seed 10 rows and ANALYZE -> base=10, delta=0.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 1; i <= 10; ++i) {
      ASSERT_TRUE(s->Execute("INSERT INTO ledger VALUES (" + std::to_string(i) +
                             ", 100)")
                      .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    ASSERT_TRUE(s->Execute("ANALYZE ledger").ok());
    EXPECT_EQ(db->catalog()->GetLiveTableStats(tid).live_row_delta, 0);

    // 1. Same-txn INSERT -> DELETE on a brand-new key MUST net 0 row delta.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO ledger VALUES (999, 1)").ok());
    ASSERT_TRUE(s->Execute("DELETE FROM ledger WHERE id = 999").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    EXPECT_EQ(db->catalog()->GetLiveTableStats(tid).live_row_delta, 0);

    // 2. Same-txn INSERT -> UPDATE on a new key nets +1; in-place UPDATE on
    //    existing row nets 0; DELETE on existing row nets -1; rolled-back
    //    INSERT nets 0.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO ledger VALUES (11, 50)").ok());
    ASSERT_TRUE(s->Execute("UPDATE ledger SET amt = 60 WHERE id = 11").ok());
    ASSERT_TRUE(s->Execute("UPDATE ledger SET amt = 200 WHERE id = 1").ok());
    ASSERT_TRUE(s->Execute("DELETE FROM ledger WHERE id = 2").ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    // +1 (id=11) + 0 (id=1) - 1 (id=2) = net 0.
    EXPECT_EQ(db->catalog()->GetLiveTableStats(tid).live_row_delta, 0);

    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO ledger VALUES (12, 1), (13, 1)").ok());
    ASSERT_TRUE(s->Execute("ROLLBACK").ok());
    EXPECT_EQ(db->catalog()->GetLiveTableStats(tid).live_row_delta, 0);

    // 3. Deterministic linearizable `ANALYZE` handoff test:
    //    - Start `AnalyzeStatsScope` BEFORE capturing `analyzed_read_ts = 100`.
    //    - A delayed callback with `commit_ts = 95 <= 100` arrives during
    //      ANALYZE (already included in `base = 10`).
    //    - A concurrent commit with `commit_ts = 105 > 100` inserts +7 rows
    //      with PK `500` during ANALYZE.
    //    - `UpdateTableStats(..., analyzed_read_ts = 100)` publishes `base = 10`
    //      and MUST retain strictly `+7` (NOT `12` and NOT `0`) and PK bound
    //      `500`.
    //    - A subsequent delayed callback with `commit_ts = 98 <= 100` arriving
    //      AFTER `UpdateTableStats` MUST be ignored for `live_row_delta` and
    //      live bounds (zero double-counting).
    std::string enc_500;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(500), &enc_500);
    std::string enc_9999;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(9999), &enc_9999);

    {
      AnalyzeStatsScope scope(db->catalog()->stats_manager(), tid);
      const uint64_t analyzed_read_ts = 100;

      TableCommitStatsDelta pre_snap_delayed;
      pre_snap_delayed.commit_ts = 95;
      pre_snap_delayed.total_modifications = 5;
      pre_snap_delayed.net_row_delta = 5;
      pre_snap_delayed.max_pk_prefix = enc_9999;
      db->catalog()->RecordCommittedTableMutations({{tid, pre_snap_delayed}});

      TableCommitStatsDelta concurrent_after;
      concurrent_after.commit_ts = 105;
      concurrent_after.total_modifications = 7;
      concurrent_after.net_row_delta = 7;
      concurrent_after.min_pk_prefix = enc_500;
      concurrent_after.max_pk_prefix = enc_500;
      db->catalog()->RecordCommittedTableMutations({{tid, concurrent_after}});

      TableStats fresh_stats = *db->catalog()->GetTableStats(tid);
      fresh_stats.row_count = 10;
      ASSERT_TRUE(db->catalog()
                      ->UpdateTableStats(fresh_stats, std::nullopt,
                                         /*force_bump_version=*/true,
                                         /*txn=*/nullptr, analyzed_read_ts)
                      .ok());
      scope.Disarm();
    }

    {
      const LiveTableStatsView live = db->catalog()->GetLiveTableStats(tid);
      ASSERT_NE(live.base, nullptr);
      EXPECT_EQ(live.base->row_count, 10u);
      EXPECT_EQ(live.live_row_delta, 7);
      EXPECT_EQ(live.EffectiveRowCount(), 17u);
      ASSERT_TRUE(live.live_max_pk_key.has_value());
      EXPECT_EQ(*live.live_max_pk_key, enc_500);
    }

    // Delayed callback with `commit_ts <= 100` arriving AFTER ANALYZE finishes
    // still increments `total_modifications` but MUST NOT touch `live_row_delta`
    // or live PK watermarks.
    const uint64_t mods_before =
        db->catalog()->SnapshotTableModificationCount(tid);
    TableCommitStatsDelta post_delayed;
    post_delayed.commit_ts = 98;
    post_delayed.total_modifications = 4;
    post_delayed.net_row_delta = 4;
    post_delayed.max_pk_prefix = enc_9999;
    db->catalog()->RecordCommittedTableMutations({{tid, post_delayed}});

    EXPECT_EQ(db->catalog()->SnapshotTableModificationCount(tid),
              mods_before + 4u);
    {
      const LiveTableStatsView live = db->catalog()->GetLiveTableStats(tid);
      EXPECT_EQ(live.live_row_delta, 7);
      ASSERT_TRUE(live.live_max_pk_key.has_value());
      EXPECT_EQ(*live.live_max_pk_key, enc_500);
    }

    // 4. Aborted `AnalyzeStatsScope` preserves `live_row_delta` intact and
    //    clears `pending_analyze_deltas` cleanly.
    {
      AnalyzeStatsScope aborted_scope(db->catalog()->stats_manager(), tid);
      TableCommitStatsDelta during_abort;
      during_abort.commit_ts = 110;
      during_abort.total_modifications = 3;
      during_abort.net_row_delta = 3;
      db->catalog()->RecordCommittedTableMutations({{tid, during_abort}});
      // Let `aborted_scope` destruct without `Disarm()`.
    }
    EXPECT_EQ(db->catalog()->GetLiveTableStats(tid).live_row_delta, 10);

    // 5. Out-of-order concurrent `ANALYZE`: an older snapshot (`read_ts = 90 <
    //    last_analyzed_read_ts = 100`) attempting to publish after a newer
    //    `ANALYZE` MUST be ignored without overwriting newer stats or
    //    corrupting `live_row_delta`.
    {
      AnalyzeStatsScope stale_scope(db->catalog()->stats_manager(), tid);
      TableStats stale_stats = *db->catalog()->GetTableStats(tid);
      stale_stats.row_count = 3;
      ASSERT_TRUE(db->catalog()
                      ->UpdateTableStats(stale_stats, std::nullopt,
                                         /*force_bump_version=*/true,
                                         /*txn=*/nullptr,
                                         /*analyzed_read_ts=*/90)
                      .ok());
      stale_scope.Disarm();
    }
    {
      const LiveTableStatsView live = db->catalog()->GetLiveTableStats(tid);
      ASSERT_NE(live.base, nullptr);
      EXPECT_EQ(live.base->row_count, 10u);
      EXPECT_EQ(live.live_row_delta, 10);
    }
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, ManualAnalyzePersistsResetMutationCountersBeforeClose) {
  auto tmp = FreshTestDir("rocksql_stats_manual_analyze_persist_mut_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE events (id INT PRIMARY KEY, v INT)").ok());
    const uint32_t tid =
        db->catalog()->GetTable("public", "events").value()->table_id;

    // Seed 10 rows and ANALYZE -> base=10, delta=0.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 1; i <= 10; ++i) {
      ASSERT_TRUE(
          s->Execute("INSERT INTO events VALUES (" + std::to_string(i) + ", 1)")
              .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    ASSERT_TRUE(s->Execute("ANALYZE events").ok());

    // Insert 25 more rows and flush `stats_mut:<tid>` so disk explicitly holds
    // a stale pre-ANALYZE `live_row_delta = 25`.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 11; i <= 35; ++i) {
      ASSERT_TRUE(
          s->Execute("INSERT INTO events VALUES (" + std::to_string(i) + ", 2)")
              .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    ASSERT_TRUE(db->catalog()->FlushDirtyMutationCounters().ok());

    {
      auto pre_reload = Catalog::Load(db->engine(), /*sync_wal=*/false);
      ASSERT_TRUE(pre_reload.ok()) << pre_reload.status().message();
      const LiveTableStatsView pre_live =
          pre_reload.value()->GetLiveTableStats(tid);
      ASSERT_NE(pre_live.base, nullptr);
      EXPECT_EQ(pre_live.base->row_count, 10u);
      EXPECT_EQ(pre_live.live_row_delta, 25);
      EXPECT_EQ(pre_live.EffectiveRowCount(), 35u);
    }

    // Run manual `ANALYZE events` WITHOUT calling `FlushDirtyMutationCounters`
    // or closing the DB. `UpdateTableStats()` MUST persist the reset
    // `stats_mut:<tid>` record immediately so a hard crash cannot reload
    // `live_row_delta = 25` on top of `base = 35` (double-counting 60 rows).
    ASSERT_TRUE(s->Execute("ANALYZE events").ok());

    const auto raw_mut =
        db->engine()->GetSys(StatsManager::StatsMutKey(tid)).value();
    ASSERT_TRUE(raw_mut.has_value());
    ASSERT_EQ(raw_mut->size(), StatsManager::kStatsMutRecordBytes);

    auto crash_reloaded = Catalog::Load(db->engine(), /*sync_wal=*/false);
    ASSERT_TRUE(crash_reloaded.ok()) << crash_reloaded.status().message();
    const LiveTableStatsView crash_live =
        crash_reloaded.value()->GetLiveTableStats(tid);
    ASSERT_NE(crash_live.base, nullptr);
    EXPECT_EQ(crash_live.base->row_count, 35u);
    EXPECT_EQ(crash_live.live_row_delta, 0);
    EXPECT_EQ(crash_live.EffectiveRowCount(), 35u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     PostAnalyzeMonotonicInsertsAvoidCatastrophicInljPlanFlip) {
  auto tmp = FreshTestDir("rocksql_stats_oob_plan_stability_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(
        s->Execute("CREATE TABLE customers (id INT PRIMARY KEY, name TEXT)")
            .ok());
    ASSERT_TRUE(
        s->Execute(
             "CREATE TABLE orders (id INT PRIMARY KEY, cust_id INT, amt INT)")
            .ok());

    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 1; i <= 2000; ++i) {
      ASSERT_TRUE(s->Execute("INSERT INTO customers VALUES (" +
                             std::to_string(i) + ", 'cust_" +
                             std::to_string(i) + "')")
                      .ok());
    }
    for (int i = 1; i <= 1000; ++i) {
      ASSERT_TRUE(s->Execute("INSERT INTO orders VALUES (" + std::to_string(i) +
                             ", " + std::to_string((i % 2000) + 1) + ", 10)")
                      .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    ASSERT_TRUE(s->Execute("ANALYZE customers").ok());
    ASSERT_TRUE(s->Execute("ANALYZE orders").ok());

    // Insert 1,500 fresh monotonic PK rows strictly beyond the analyzed max PK
    // (`1000`) WITHOUT running `ANALYZE`.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    for (int i = 1001; i <= 2500; ++i) {
      ASSERT_TRUE(s->Execute("INSERT INTO orders VALUES (" + std::to_string(i) +
                             ", " + std::to_string((i % 2000) + 1) + ", 20)")
                      .ok());
    }
    ASSERT_TRUE(s->Execute("COMMIT").ok());

    const uint32_t orders_tid =
        db->catalog()->GetTable("public", "orders").value()->table_id;
    const LiveTableStatsView live =
        db->catalog()->GetLiveTableStats(orders_tid);
    ASSERT_NE(live.base, nullptr);
    EXPECT_EQ(live.EffectiveRowCount(), 2500u);
    ASSERT_TRUE(live.live_max_pk_key.has_value());

    // Querying strictly past `histogram_bounds.back()` (`o.id > 1000`) MUST
    // recognize the ~1,500 newly inserted rows and choose `HashJoin` instead
    // of flipping to `IndexNestedLoopJoin` on a false 1-row estimate.
    auto explain_res = s->Execute(
        "EXPLAIN SELECT count(*) FROM orders o JOIN customers c "
        "ON o.cust_id = c.id WHERE o.id > 1000");
    ASSERT_TRUE(explain_res.ok()) << explain_res.status().message();
    ASSERT_EQ(explain_res.value().size(), 1u);

    std::string plan_text;
    for (const auto& row : explain_res.value()[0].rows) {
      if (!row.empty() && !row[0].IsNull()) {
        plan_text += row[0].GetText() + "\n";
      }
    }
    EXPECT_NE(plan_text.find("HashJoin"), std::string::npos) << plan_text;
    EXPECT_EQ(plan_text.find("IndexNestedLoopJoin"), std::string::npos)
        << plan_text;

    // Verify exact query result as well.
    auto cnt_res = s->Execute(
        "SELECT count(*) FROM orders o JOIN customers c "
        "ON o.cust_id = c.id WHERE o.id > 1000");
    ASSERT_TRUE(cnt_res.ok()) << cnt_res.status().message();
    ASSERT_EQ(cnt_res.value().size(), 1u);
    ASSERT_EQ(cnt_res.value()[0].rows.size(), 1u);
    EXPECT_EQ(cnt_res.value()[0].rows[0][0].GetInt8(), 1500);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     SampledAnalyzeMultiSstRowCountHaasStokesNdvMcvHistogramAndExtStats) {
  auto tmp = FreshTestDir("rocksql_sampled_analyze_multi_sst_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.analyze_sampling_threshold_bytes = 256ULL * 1024ULL;

  auto make_incompressible_ascii = [](uint32_t seed,
                                      size_t len) -> std::string {
    std::string s(len, 'a');
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(seed);
    for (size_t i = 0; i < len; ++i) {
      x ^= x >> 12;
      x ^= x << 25;
      x ^= x >> 27;
      s[i] = static_cast<char>(33 + ((x * 0x2545F4914F6CDD1DULL) >> 56) % 90);
    }
    return s;
  };

  {
    auto db = Database::Open(cfg).value();
    rocksdb::DB* raw_db = RocksEngineTestAccess::Db(db->engine());
    ASSERT_NE(raw_db, nullptr);
    ASSERT_TRUE(raw_db
                    ->SetOptions(RocksEngineTestAccess::CfData(db->engine()),
                                 {{"disable_auto_compactions", "true"}})
                    .ok());

    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE big_metrics ("
                           "  id INT PRIMARY KEY,"
                           "  low_card INT NOT NULL,"
                           "  zipf_col INT NOT NULL,"
                           "  region INT NOT NULL,"
                           "  city INT NOT NULL,"
                           "  nullable_tag TEXT,"
                           "  pad TEXT NOT NULL"
                           ")")
                    .ok());
    ASSERT_TRUE(s->Execute("CREATE STATISTICS big_metrics_ext (ndistinct) "
                           "ON region, city FROM big_metrics")
                    .ok());

    auto tbl_res = db->catalog()->GetTable("public", "big_metrics");
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    auto tbl = tbl_res.value();

    // Populate 60,000 rows across 20 separate flushed SST batches (3,000 rows
    // per SST x ~220B = ~13 MiB total) with mixed column cardinalities:
    //   - `id`: unique PK (60,000 distinct)
    //   - `low_card`: uniform 10 values (exact NDV = 10)
    //   - `zipf_col`: 50% hot values {1, 2, 3} + 50% tail across 2,000 values
    //   - `(region, city)`: 20 regions x 5 cities each => 100 correlated pairs
    //   - `nullable_tag`: 25% NULL, 75% across 5 tags
    constexpr int32_t kBatches = 20;
    constexpr int32_t kRowsPerBatch = 3000;
    constexpr int32_t kTotalRows = kBatches * kRowsPerBatch;

    rocksdb::FlushOptions fo;
    fo.wait = true;

    for (int32_t b = 0; b < kBatches; ++b) {
      auto txn = db->txn_manager()->Begin(IsolationLevel::READ_COMMITTED,
                                          AccessMode::READ_WRITE);
      ASSERT_NE(txn, nullptr);
      for (int32_t i = 0; i < kRowsPerBatch; ++i) {
        const int32_t id = b * kRowsPerBatch + i + 1;
        const uint32_t h = static_cast<uint32_t>(id) * 2654435761u;
        const int32_t low_card = id % 10;
        const int32_t zipf_col =
            ((h % 2u) == 0u) ? static_cast<int32_t>((h >> 1) % 3u + 1u)
                             : static_cast<int32_t>(100u + ((h >> 3) % 2000u));
        const int32_t region = static_cast<int32_t>((h >> 4) % 20u);
        const int32_t city = region * 5 + static_cast<int32_t>((h >> 9) % 5u);
        Value tag = ((id % 4) == 0)
                        ? Value::Null(TypeId::TEXT)
                        : Value::MakeText("t_" + std::to_string(id % 5));

        const std::vector<Value> row_vals = {
            Value::MakeInt4(id),
            Value::MakeInt4(low_card),
            Value::MakeInt4(zipf_col),
            Value::MakeInt4(region),
            Value::MakeInt4(city),
            std::move(tag),
            Value::MakeText(make_incompressible_ascii(id, 180)),
        };

        std::string lk = KeyCodec::EncodeTableLogicalKey(
            tbl->effective_storage_id(),
            std::vector<Value>{Value::MakeInt4(id)});
        std::string enc =
            RowCodec::EncodeLiveRow(tbl->schema_version, row_vals);
        ASSERT_TRUE(
            txn->BufferPut(std::move(lk), std::move(enc), WriteIntent::INSERT)
                .ok());
      }
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
      ASSERT_TRUE(
          raw_db->Flush(fo, RocksEngineTestAccess::CfData(db->engine())).ok());
    }

    // 1. Inspect Phase 1 `ScanAndSampleTable` directly to verify bounded
    //    scanned rows (`rows_scanned < 60,000`) and accurate row extrapolation.
    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      ASSERT_NE(rtxn, nullptr);
      auto sample_res = ScanAndSampleTable(
          *rtxn, *tbl, /*exec_ctx=*/nullptr,
          /*stop_flag=*/nullptr,
          /*workload_budget=*/nullptr, cfg.analyze_sampling_threshold_bytes);
      ASSERT_TRUE(db->txn_manager()->Commit(rtxn.get()).ok());
      ASSERT_TRUE(sample_res.ok()) << sample_res.status().message();

      const TableAnalyzeSample& sample = sample_res.value();
      EXPECT_TRUE(sample.is_sampled);
      EXPECT_GT(sample.rows_scanned, 10000u);
      EXPECT_LT(sample.rows_scanned, static_cast<uint64_t>(kTotalRows));
      EXPECT_GT(sample.scale_factor, 1.0);
      EXPECT_GE(sample.row_count, 45000u);
      EXPECT_LE(sample.row_count, 75000u);
    }

    // 2. Run end-to-end SQL `ANALYZE big_metrics` and verify persisted stats.
    auto analyze_res = s->Execute("ANALYZE big_metrics");
    ASSERT_TRUE(analyze_res.ok()) << analyze_res.status().message();

    auto st = db->catalog()->GetTableStats(tbl->table_id);
    ASSERT_NE(st, nullptr);
    EXPECT_GE(st->row_count, 45000u);
    EXPECT_LE(st->row_count, 75000u);
    ASSERT_EQ(st->column_stats.size(), 7u);

    // Unique PK (`id`): Haas-Stokes extrapolates near full `row_count` (not
    // stuck at `rows_scanned`).
    const ColumnStats& id_cs = st->column_stats[0];
    EXPECT_GE(id_cs.ndv, static_cast<uint64_t>(st->row_count * 0.85));
    EXPECT_LE(id_cs.ndv, st->row_count);
    EXPECT_FALSE(id_cs.histogram_bounds.empty());

    // Low-cardinality column (`low_card`): 0 singletons => exact NDV = 10.
    const ColumnStats& low_cs = st->column_stats[1];
    EXPECT_EQ(low_cs.ndv, 10u);
    EXPECT_EQ(low_cs.mcv.size(), 10u);

    // Zipfian column (`zipf_col`): hot MCVs {1, 2, 3} captured, histogram
    // populated for tail, and Haas-Stokes NDV near 2,003.
    const ColumnStats& zipf_cs = st->column_stats[2];
    EXPECT_GE(zipf_cs.ndv, 1500u);
    EXPECT_LE(zipf_cs.ndv, 2600u);
    ASSERT_GE(zipf_cs.mcv.size(), 3u);
    EXPECT_FALSE(zipf_cs.histogram_bounds.empty());
    int found_hot = 0;
    for (size_t i = 0; i < std::min<size_t>(5, zipf_cs.mcv.size()); ++i) {
      const int32_t v = zipf_cs.mcv[i].value.GetInt4();
      if (v >= 1 && v <= 3) {
        ++found_hot;
        EXPECT_GT(zipf_cs.mcv[i].freq, 0.10);
      }
    }
    EXPECT_EQ(found_hot, 3);

    // Nullable column (`nullable_tag`): `null_frac` stays ~0.25 (divided by
    // `rows_scanned`, NOT extrapolated `row_count`).
    const ColumnStats& tag_cs = st->column_stats[5];
    EXPECT_NEAR(tag_cs.null_frac, 0.25, 0.05);
    EXPECT_EQ(tag_cs.ndv, 5u);

    // Multi-column extended stats `(region, city)` `ndistinct` stays ~100.
    ASSERT_EQ(st->extended_stats.size(), 1u);
    ASSERT_EQ(st->extended_stats[0].ndistinct.size(), 1u);
    EXPECT_GE(st->extended_stats[0].ndistinct[0].ndv, 85u);
    EXPECT_LE(st->extended_stats[0].ndistinct[0].ndv, 115u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     SampledAnalyzeSingleSstFallbackAndZeroApproxSizeDefense) {
  auto tmp = FreshTestDir("rocksql_sampled_analyze_single_sst_zero_def_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.analyze_sampling_threshold_bytes = 128ULL * 1024ULL;

  auto make_incompressible_ascii = [](uint32_t seed,
                                      size_t len) -> std::string {
    std::string s(len, 'a');
    uint64_t x = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(seed);
    for (size_t i = 0; i < len; ++i) {
      x ^= x >> 12;
      x ^= x << 25;
      x ^= x >> 27;
      s[i] = static_cast<char>(33 + ((x * 0x2545F4914F6CDD1DULL) >> 56) % 90);
    }
    return s;
  };

  {
    auto db = Database::Open(cfg).value();
    rocksdb::DB* raw_db = RocksEngineTestAccess::Db(db->engine());
    ASSERT_NE(raw_db, nullptr);
    auto s = db->CreateSession();

    // Part A: Single flushed SST table (40,000 rows, ~6 MiB in 1 SST -> 0
    // interior SST boundaries -> midpoint-bisection fallback).
    ASSERT_TRUE(
        s->Execute(
             "CREATE TABLE single_sst_t (id INT PRIMARY KEY, grp INT NOT NULL, "
             "pad TEXT NOT NULL)")
            .ok());
    auto t1 = db->catalog()->GetTable("public", "single_sst_t").value();
    {
      auto txn = db->txn_manager()->Begin(IsolationLevel::READ_COMMITTED,
                                          AccessMode::READ_WRITE);
      ASSERT_NE(txn, nullptr);
      for (int32_t id = 1; id <= 40000; ++id) {
        std::string lk = KeyCodec::EncodeTableLogicalKey(
            t1->effective_storage_id(),
            std::vector<Value>{Value::MakeInt4(id)});
        std::string enc = RowCodec::EncodeLiveRow(
            t1->schema_version,
            std::vector<Value>{
                Value::MakeInt4(id), Value::MakeInt4(id % 12),
                Value::MakeText(make_incompressible_ascii(id, 140))});
        ASSERT_TRUE(
            txn->BufferPut(std::move(lk), std::move(enc), WriteIntent::INSERT)
                .ok());
      }
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());

      rocksdb::FlushOptions fo;
      fo.wait = true;
      ASSERT_TRUE(
          raw_db->Flush(fo, RocksEngineTestAccess::CfData(db->engine())).ok());
    }

    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      auto sample_res = ScanAndSampleTable(*rtxn, *t1, nullptr, nullptr,
                                           nullptr, 128ULL * 1024ULL);
      ASSERT_TRUE(db->txn_manager()->Commit(rtxn.get()).ok());
      ASSERT_TRUE(sample_res.ok()) << sample_res.status().message();
      EXPECT_TRUE(sample_res.value().is_sampled);
      EXPECT_LT(sample_res.value().rows_scanned, 40000u);
      EXPECT_GE(sample_res.value().row_count, 28000u);
      EXPECT_LE(sample_res.value().row_count, 52000u);

      auto stats_res =
          BuildTableStatsFromSample(*t1, std::move(sample_res.value()));
      ASSERT_TRUE(stats_res.ok()) << stats_res.status().message();
      EXPECT_GE(stats_res.value().column_stats[0].ndv,
                static_cast<uint64_t>(stats_res.value().row_count * 0.85));
      EXPECT_EQ(stats_res.value().column_stats[1].ndv, 12u);
    }

    // Part B: Heavily compressible table flushed + compacted to bottommost
    // ZSTD SST with tiny sampling threshold (exercises sub-block zero-size
    // defense so `scale_factor` stays finite and bounded with zero blowup).
    ASSERT_TRUE(s->Execute("CREATE TABLE compressed_t (id INT PRIMARY KEY, "
                           "body TEXT NOT NULL)")
                    .ok());
    auto t2 = db->catalog()->GetTable("public", "compressed_t").value();
    const std::string rep_body(512, 'Z');
    {
      auto txn = db->txn_manager()->Begin(IsolationLevel::READ_COMMITTED,
                                          AccessMode::READ_WRITE);
      ASSERT_NE(txn, nullptr);
      for (int32_t id = 1; id <= 4000; ++id) {
        std::string lk = KeyCodec::EncodeTableLogicalKey(
            t2->effective_storage_id(),
            std::vector<Value>{Value::MakeInt4(id)});
        std::string enc = RowCodec::EncodeLiveRow(
            t2->schema_version,
            std::vector<Value>{Value::MakeInt4(id), Value::MakeText(rep_body)});
        ASSERT_TRUE(
            txn->BufferPut(std::move(lk), std::move(enc), WriteIntent::INSERT)
                .ok());
      }
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
      ASSERT_TRUE(db->engine()->CompactData().ok());
    }

    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      auto sample_res = ScanAndSampleTable(*rtxn, *t2, nullptr, nullptr,
                                           nullptr, /*threshold=*/1u);
      ASSERT_TRUE(db->txn_manager()->Commit(rtxn.get()).ok());
      ASSERT_TRUE(sample_res.ok()) << sample_res.status().message();

      const TableAnalyzeSample& sample = sample_res.value();
      EXPECT_TRUE(std::isfinite(sample.scale_factor));
      EXPECT_GE(sample.scale_factor, 1.0);
      EXPECT_LE(sample.scale_factor, 16.0);
      EXPECT_GE(sample.row_count, sample.rows_scanned);
      EXPECT_LE(sample.row_count, 4000u * 4u);
    }
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     FlushDirtyMutationCountersSerializesWithAnalyzeClearAndDrop) {
  auto tmp = FreshTestDir("rocksql_stats_mut_race_resurrection_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  uint32_t drop_tid = 0;
  uint32_t trunc_tid = 0;
  uint32_t race_tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    // 1. Dropped table: `OnTableDropped` clears slot, deletes `stats_mut:<tid>`,
    //    and blocks delayed mutations / `FlushDirtyMutationCounters` from
    //    resurrecting `cf_sys["stats_mut:<tid>"]`.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE drop_mut_t (id INT PRIMARY KEY)").ok());
    drop_tid =
        db->catalog()->GetTable("public", "drop_mut_t").value()->table_id;
    ASSERT_TRUE(s->Execute("INSERT INTO drop_mut_t VALUES (1), (2), (3)").ok());
    ASSERT_TRUE(s->Execute("ANALYZE drop_mut_t").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO drop_mut_t VALUES (4), (5)").ok());
    ASSERT_TRUE(db->catalog()->FlushDirtyMutationCounters().ok());
    EXPECT_TRUE(db->engine()
                    ->GetSys(StatsManager::StatsMutKey(drop_tid))
                    .value()
                    .has_value());

    ASSERT_TRUE(s->Execute("INSERT INTO drop_mut_t VALUES (6)").ok());
    ASSERT_TRUE(s->Execute("DROP TABLE drop_mut_t").ok());

    // Simulate a delayed post-commit mutation callback arriving after drop.
    std::unordered_map<uint32_t, TableCommitStatsDelta> delayed;
    delayed[drop_tid] = TableCommitStatsDelta{
        .commit_ts = 999999, .total_modifications = 10, .net_row_delta = 10};
    db->catalog()->RecordCommittedTableMutations(delayed);
    ASSERT_TRUE(db->catalog()->FlushDirtyMutationCounters().ok());

    EXPECT_FALSE(db->engine()
                     ->GetSys(StatsManager::StatsKey(drop_tid))
                     .value()
                     .has_value());
    EXPECT_FALSE(db->engine()
                     ->GetSys(StatsManager::StatsMutKey(drop_tid))
                     .value()
                     .has_value());

    // 2. Truncated table (`OnStatsCleared`): `FlushDirtyMutationCounters` does
    //    not resurrect pre-`TRUNCATE` `live_row_delta` onto disk.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE trunc_mut_t (id INT PRIMARY KEY)").ok());
    trunc_tid =
        db->catalog()->GetTable("public", "trunc_mut_t").value()->table_id;
    ASSERT_TRUE(
        s->Execute(
             "INSERT INTO trunc_mut_t SELECT g FROM generate_series(1, 30) g")
            .ok());
    ASSERT_TRUE(s->Execute("ANALYZE trunc_mut_t").ok());
    ASSERT_TRUE(
        s->Execute(
             "INSERT INTO trunc_mut_t SELECT g FROM generate_series(31, 50) g")
            .ok());
    EXPECT_EQ(db->catalog()->GetLiveTableStats(trunc_tid).live_row_delta, 20);

    ASSERT_TRUE(s->Execute("TRUNCATE TABLE trunc_mut_t").ok());
    ASSERT_TRUE(db->catalog()->FlushDirtyMutationCounters().ok());

    EXPECT_EQ(db->catalog()->GetTableStats(trunc_tid), nullptr);
    EXPECT_EQ(db->catalog()->GetLiveTableStats(trunc_tid).live_row_delta, 0);
    EXPECT_FALSE(db->engine()
                     ->GetSys(StatsManager::StatsKey(trunc_tid))
                     .value()
                     .has_value());
    EXPECT_FALSE(db->engine()
                     ->GetSys(StatsManager::StatsMutKey(trunc_tid))
                     .value()
                     .has_value());

    // 3. Concurrent `FlushDirtyMutationCounters` vs `ANALYZE` + `TRUNCATE`
    //    stress loop: never overwrites post-`ANALYZE` zeroed `live_row_delta`
    //    or resurrects pre-`TRUNCATE` deltas.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE race_mut_t (id INT PRIMARY KEY)").ok());
    race_tid =
        db->catalog()->GetTable("public", "race_mut_t").value()->table_id;

    std::atomic<bool> stop{false};
    std::thread flusher([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        (void)db->catalog()->FlushDirtyMutationCounters();
      }
    });

    for (int iter = 0; iter < 15; ++iter) {
      ASSERT_TRUE(
          s->Execute(
               "INSERT INTO race_mut_t SELECT g FROM generate_series(1, 20) g")
              .ok());
      ASSERT_TRUE(s->Execute("ANALYZE race_mut_t").ok());
      ASSERT_TRUE(
          s->Execute(
               "INSERT INTO race_mut_t SELECT g FROM generate_series(21, 35) g")
              .ok());
      ASSERT_TRUE(s->Execute("TRUNCATE TABLE race_mut_t").ok());
    }

    // Final known state: 12 rows inserted and analyzed, zero subsequent deltas.
    ASSERT_TRUE(
        s->Execute(
             "INSERT INTO race_mut_t SELECT g FROM generate_series(1, 12) g")
            .ok());
    ASSERT_TRUE(s->Execute("ANALYZE race_mut_t").ok());

    stop.store(true, std::memory_order_release);
    flusher.join();

    ASSERT_TRUE(db->catalog()->FlushDirtyMutationCounters().ok());
    const LiveTableStatsView final_live =
        db->catalog()->GetLiveTableStats(race_tid);
    ASSERT_NE(final_live.base, nullptr);
    EXPECT_EQ(final_live.base->row_count, 12u);
    EXPECT_EQ(final_live.live_row_delta, 0);
    EXPECT_EQ(final_live.EffectiveRowCount(), 12u);
  }

  // Reopen from disk and verify zero resurrected pre-`TRUNCATE` or
  // pre-`ANALYZE` deltas.
  {
    auto db = Database::Open(cfg).value();
    EXPECT_EQ(db->catalog()->GetTableStats(trunc_tid), nullptr);
    EXPECT_EQ(db->catalog()->GetLiveTableStats(trunc_tid).live_row_delta, 0);

    const LiveTableStatsView reloaded =
        db->catalog()->GetLiveTableStats(race_tid);
    ASSERT_NE(reloaded.base, nullptr);
    EXPECT_EQ(reloaded.base->row_count, 12u);
    EXPECT_EQ(reloaded.live_row_delta, 0);
    EXPECT_EQ(reloaded.EffectiveRowCount(), 12u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest,
     HistoricalRepeatableReadSnapshotIsolatesPostDdlStatsAndExecutesCleanly) {
  auto tmp = FreshTestDir("rocksql_rr_historical_stats_isolation_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE rr_other (id INT PRIMARY KEY, x INT)").ok());
    ASSERT_TRUE(
        s1->Execute(
              "INSERT INTO rr_other SELECT g, g FROM generate_series(1, 10) g")
            .ok());
    ASSERT_TRUE(s1->Execute("ANALYZE rr_other").ok());
    const uint32_t other_tid =
        db->catalog()->GetTable("public", "rr_other").value()->table_id;

    // Part A: `REPEATABLE READ` snapshot across `TRUNCATE` + `INSERT 1` +
    // `ANALYZE`.
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE rr_trunc (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        s1->Execute(
              "INSERT INTO rr_trunc SELECT g, g FROM generate_series(1, 100) g")
            .ok());
    ASSERT_TRUE(s1->Execute("ANALYZE rr_trunc").ok());
    const uint32_t trunc_tid =
        db->catalog()->GetTable("public", "rr_trunc").value()->table_id;

    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
    // Establish `s1`'s MVCC snapshot without taking `MDL_SHARED` on `rr_trunc`
    // so `s2` can commit `TRUNCATE TABLE rr_trunc` concurrently.
    auto snap_pin = s1->Execute("SELECT COUNT(*) FROM rr_other");
    ASSERT_TRUE(snap_pin.ok()) << snap_pin.status().message();
    EXPECT_EQ(snap_pin.value()[0].rows[0][0].GetInt8(), 10);
    ASSERT_NE(s1->active_txn(), nullptr);

    // Concurrent session truncates, inserts 1 row, and runs `ANALYZE`.
    ASSERT_TRUE(s2->Execute("TRUNCATE TABLE rr_trunc").ok());
    ASSERT_TRUE(s2->Execute("INSERT INTO rr_trunc VALUES (999, 999)").ok());
    ASSERT_TRUE(s2->Execute("ANALYZE rr_trunc").ok());

    // Latest committed stats reflect the post-`TRUNCATE` single row.
    auto latest_trunc_stats = db->catalog()->GetTableStats(trunc_tid);
    ASSERT_NE(latest_trunc_stats, nullptr);
    EXPECT_EQ(latest_trunc_stats->row_count, 1u);

    // Historical `REPEATABLE READ` snapshot MUST NOT see post-`TRUNCATE` stats,
    // while unaffected tables remain visible.
    EXPECT_EQ(db->catalog()->GetTableStats(trunc_tid, s1->active_txn()),
              nullptr);
    EXPECT_EQ(
        db->catalog()->GetLiveTableStats(trunc_tid, s1->active_txn()).base,
        nullptr);
    ASSERT_NE(db->catalog()->GetTableStats(other_tid, s1->active_txn()),
              nullptr);
    EXPECT_EQ(
        db->catalog()->GetTableStats(other_tid, s1->active_txn())->row_count,
        10u);

    // Historical query executes cleanly and reads all 100 pre-`TRUNCATE` rows.
    auto hist_trunc_res = s1->Execute(
        "SELECT COUNT(*), MIN(v), MAX(v) FROM rr_trunc WHERE v >= 1");
    ASSERT_TRUE(hist_trunc_res.ok()) << hist_trunc_res.status().message();
    ASSERT_EQ(hist_trunc_res.value()[0].rows.size(), 1u);
    EXPECT_EQ(hist_trunc_res.value()[0].rows[0][0].GetInt8(), 100);
    EXPECT_EQ(hist_trunc_res.value()[0].rows[0][1].GetInt4(), 1);
    EXPECT_EQ(hist_trunc_res.value()[0].rows[0][2].GetInt4(), 100);
    ASSERT_TRUE(s1->Execute("COMMIT").ok());

    // Part B: `REPEATABLE READ` snapshot across `ALTER TABLE ALTER COLUMN TYPE`
    // + `ANALYZE`.
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE rr_alter (id INT PRIMARY KEY, val INT)")
            .ok());
    ASSERT_TRUE(
        s1->Execute(
              "INSERT INTO rr_alter SELECT g, g FROM generate_series(1, 50) g")
            .ok());
    ASSERT_TRUE(s1->Execute("ANALYZE rr_alter").ok());
    const uint32_t alter_tid =
        db->catalog()->GetTable("public", "rr_alter").value()->table_id;

    ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
    // Establish `s1`'s MVCC snapshot without taking `MDL_SHARED` on `rr_alter`
    // so `s2` can commit `ALTER TABLE rr_alter` concurrently.
    auto snap_pin2 = s1->Execute("SELECT COUNT(*) FROM rr_other");
    ASSERT_TRUE(snap_pin2.ok()) << snap_pin2.status().message();
    EXPECT_EQ(snap_pin2.value()[0].rows[0][0].GetInt8(), 10);
    ASSERT_NE(s1->active_txn(), nullptr);

    // Concurrent session alters `val` from `INT` to `TEXT` and runs `ANALYZE`,
    // publishing TEXT histogram/MCV bounds in `StatsManager`.
    auto alter_res = s2->Execute(
        "ALTER TABLE rr_alter ALTER COLUMN val TYPE TEXT USING val::TEXT");
    ASSERT_TRUE(alter_res.ok()) << alter_res.status().message();
    ASSERT_TRUE(s2->Execute("ANALYZE rr_alter").ok());

    // Latest committed stats have TEXT `val` stats, while the pre-DDL
    // `REPEATABLE READ` snapshot MUST see null/empty stats instead of
    // mismatched TEXT histogram bounds for its INT4 column schema.
    ASSERT_NE(db->catalog()->GetTableStats(alter_tid), nullptr);
    EXPECT_EQ(db->catalog()->GetTableStats(alter_tid, s1->active_txn()),
              nullptr);
    EXPECT_EQ(
        db->catalog()->GetLiveTableStats(alter_tid, s1->active_txn()).base,
        nullptr);

    // Executing a range predicate on `val` under the historical INT4 schema
    // succeeds cleanly without interpreting post-DDL TEXT histogram bytes.
    auto hist_alter_res = s1->Execute(
        "SELECT COUNT(*) FROM rr_alter WHERE val > 25 AND val <= 40");
    ASSERT_TRUE(hist_alter_res.ok()) << hist_alter_res.status().message();
    ASSERT_EQ(hist_alter_res.value()[0].rows.size(), 1u);
    EXPECT_EQ(hist_alter_res.value()[0].rows[0][0].GetInt8(), 15);
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, AnalyzeGeometryBuildsSpatialGridAndSkips1DStats) {
  auto tmp = FreshTestDir("rocksql_spatial_analyze_grid_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  uint32_t tid = 0;

  auto check_stats = [](const TableStats& st) {
    EXPECT_EQ(st.row_count, 210u);
    ASSERT_EQ(st.column_stats.size(), 2u);
    const ColumnStats& gcs = st.column_stats[1];

    // 1D MCV / histogram / min / max must be skipped on `GEOMETRY`.
    EXPECT_TRUE(gcs.mcv.empty());
    EXPECT_TRUE(gcs.histogram_bounds.empty());
    EXPECT_FALSE(gcs.min_val.has_value());
    EXPECT_FALSE(gcs.max_val.has_value());

    // Basic scalar summaries (`null_frac`, `avg_width`, `ndv`) still collected.
    EXPECT_NEAR(gcs.null_frac, 4.0 / 210.0, 1e-6);
    EXPECT_GT(gcs.avg_width, 0);
    EXPECT_GT(gcs.ndv, 1u);

    // 2D spatial grid histogram assertions.
    ASSERT_TRUE(gcs.spatial_stats.has_value());
    const SpatialColumnStats& ss = *gcs.spatial_stats;
    EXPECT_EQ(ss.sampled_non_empty, 201u);
    EXPECT_EQ(ss.sampled_empty, 5u);
    EXPECT_EQ(ss.uniform_srid, 4326);
    EXPECT_EQ(ss.grid_nx, 16u);
    EXPECT_EQ(ss.grid_ny, 16u);
    ASSERT_EQ(ss.cell_counts.size(), 256u);

    double total_mass = 0.0;
    for (float c : ss.cell_counts) {
      EXPECT_GE(c, 0.0f);
      total_mass += static_cast<double>(c);
    }
    EXPECT_NEAR(total_mass, static_cast<double>(ss.sampled_non_empty), 1e-2);

    // Raw `observed_extent` must include `(0, 0)` outlier and cluster max.
    EXPECT_LE(ss.observed_extent.min_x, 0.0);
    EXPECT_LE(ss.observed_extent.min_y, 0.0);
    EXPECT_GE(ss.observed_extent.max_x, 20.0);
    EXPECT_GE(ss.observed_extent.max_y, 40.0);

    // 1%-99% clamped `grid_extent` must exclude the single `(0, 0)` outlier.
    EXPECT_GT(ss.grid_extent.min_x, 5.0);
    EXPECT_GT(ss.grid_extent.min_y, 20.0);

    EXPECT_GT(ss.avg_bbox_width, 0.0);
    EXPECT_GT(ss.avg_bbox_height, 0.0);
  };

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();
    ASSERT_TRUE(
        s->Execute("CREATE TABLE places (id INT PRIMARY KEY, geom GEOMETRY)")
            .ok());

    // 180 clustered points in `[10.0, 20.0] x [30.0, 40.0]`, SRID=4326.
    ASSERT_TRUE(s->Execute("INSERT INTO places "
                           "SELECT g, ST_SetSRID(ST_MakePoint("
                           "  10.0 + (g % 18) * (10.0 / 17.0), "
                           "  30.0 + (g / 18) * (10.0 / 9.0)), 4326) "
                           "FROM generate_series(0, 179) AS g")
                    .ok());

    // 20 polygons inside `[10.0, 20.0] x [30.0, 40.0]`, SRID=4326.
    for (int i = 0; i < 20; ++i) {
      const double x0 = 10.0 + i * 0.4;
      const double y0 = 30.0 + (i % 10) * 0.8;
      const std::string sql =
          "INSERT INTO places VALUES (" + std::to_string(180 + i) +
          ", ST_GeomFromText('SRID=4326;POLYGON((" + std::to_string(x0) + " " +
          std::to_string(y0) + ", " + std::to_string(x0 + 1.0) + " " +
          std::to_string(y0) + ", " + std::to_string(x0 + 1.0) + " " +
          std::to_string(y0 + 1.0) + ", " + std::to_string(x0) + " " +
          std::to_string(y0 + 1.0) + ", " + std::to_string(x0) + " " +
          std::to_string(y0) + "))'))";
      ASSERT_TRUE(s->Execute(sql).ok()) << sql;
    }

    // 1 stray outlier at `(0, 0)`, 5 EMPTY geometries, 4 NULLs.
    ASSERT_TRUE(s->Execute("INSERT INTO places VALUES "
                           "(200, ST_GeomFromText('SRID=4326;POINT(0 0)')),"
                           "(201, ST_GeomFromText('SRID=4326;POINT EMPTY')),"
                           "(202, ST_GeomFromText('SRID=4326;POINT EMPTY')),"
                           "(203, ST_GeomFromText('SRID=4326;POINT EMPTY')),"
                           "(204, ST_GeomFromText('SRID=4326;POINT EMPTY')),"
                           "(205, ST_GeomFromText('SRID=4326;POINT EMPTY')),"
                           "(206, NULL), (207, NULL), (208, NULL), (209, NULL)")
                    .ok());

    auto an = s->Execute("ANALYZE places");
    ASSERT_TRUE(an.ok()) << an.status().message();

    tid = db->catalog()->GetTable("public", "places").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_NE(st, nullptr);
    check_stats(*st);
  }

  // Verify persistence across DB restart.
  {
    auto db = Database::Open(cfg).value();
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_NE(st, nullptr);
    check_stats(*st);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, AnalyzeGeometryDegenerateMixedSridAndReservoirCap) {
  auto tmp = FreshTestDir("rocksql_spatial_analyze_degen_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    // Degenerate single-point table -> 1x1 grid.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE one_pt (id INT PRIMARY KEY, geom GEOMETRY)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO one_pt SELECT g, "
                           "ST_GeomFromText('SRID=4326;POINT(7 9)') "
                           "FROM generate_series(1, 5) AS g")
                    .ok());
    ASSERT_TRUE(s->Execute("ANALYZE one_pt").ok());
    const uint32_t pt_tid =
        db->catalog()->GetTable("public", "one_pt").value()->table_id;
    auto pt_st = db->catalog()->GetTableStats(pt_tid);
    ASSERT_NE(pt_st, nullptr);
    ASSERT_TRUE(pt_st->column_stats[1].spatial_stats.has_value());
    const SpatialColumnStats& pt_ss = *pt_st->column_stats[1].spatial_stats;
    EXPECT_EQ(pt_ss.sampled_non_empty, 5u);
    EXPECT_EQ(pt_ss.grid_nx, 1u);
    EXPECT_EQ(pt_ss.grid_ny, 1u);
    ASSERT_EQ(pt_ss.cell_counts.size(), 1u);
    EXPECT_NEAR(pt_ss.cell_counts[0], 5.0f, 1e-4f);
    EXPECT_EQ(pt_ss.observed_extent, (BBox2D{7.0, 9.0, 7.0, 9.0}));
    EXPECT_EQ(pt_ss.uniform_srid, 4326);

    // All-EMPTY table -> empty grid with preserved SRID & `sampled_empty`.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE all_emp (id INT PRIMARY KEY, geom GEOMETRY)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO all_emp VALUES "
                           "(1, ST_GeomFromText('SRID=4326;POINT EMPTY')),"
                           "(2, ST_GeomFromText('SRID=4326;POLYGON EMPTY')),"
                           "(3, ST_GeomFromText('SRID=4326;LINESTRING EMPTY'))")
                    .ok());
    ASSERT_TRUE(s->Execute("ANALYZE all_emp").ok());
    const uint32_t emp_tid =
        db->catalog()->GetTable("public", "all_emp").value()->table_id;
    auto emp_st = db->catalog()->GetTableStats(emp_tid);
    ASSERT_NE(emp_st, nullptr);
    ASSERT_TRUE(emp_st->column_stats[1].spatial_stats.has_value());
    const SpatialColumnStats& emp_ss = *emp_st->column_stats[1].spatial_stats;
    EXPECT_EQ(emp_ss.sampled_non_empty, 0u);
    EXPECT_EQ(emp_ss.sampled_empty, 3u);
    EXPECT_EQ(emp_ss.grid_nx, 0u);
    EXPECT_EQ(emp_ss.grid_ny, 0u);
    EXPECT_TRUE(emp_ss.cell_counts.empty());
    EXPECT_EQ(emp_ss.uniform_srid, 4326);

    // Mixed SRIDs -> `uniform_srid == -1`.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE mix_srid (id INT PRIMARY KEY, geom GEOMETRY)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO mix_srid VALUES "
                           "(1, ST_GeomFromText('SRID=4326;POINT(1 1)')),"
                           "(2, ST_GeomFromText('SRID=3857;POINT(2 2)'))")
                    .ok());
    ASSERT_TRUE(s->Execute("ANALYZE mix_srid").ok());
    const uint32_t mix_tid =
        db->catalog()->GetTable("public", "mix_srid").value()->table_id;
    auto mix_st = db->catalog()->GetTableStats(mix_tid);
    ASSERT_NE(mix_st, nullptr);
    ASSERT_TRUE(mix_st->column_stats[1].spatial_stats.has_value());
    EXPECT_EQ(mix_st->column_stats[1].spatial_stats->uniform_srid, -1);
  }

  // Direct `SpatialStatsAccumulator` cap, determinism & reservation accounting.
  {
    RootMemoryPool root(1024ULL * 1024ULL);
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/0u,
                            /*is_spillable=*/false, MemoryClass::STANDARD);
    TrackedReservation res(&pool);

    SpatialStatsAccumulator acc1(7, 2);
    SpatialStatsAccumulator acc2(7, 2);
    for (int i = 0; i < 10000; ++i) {
      auto pt = geometry_codec::EncodePoint(static_cast<double>(i % 100),
                                            static_cast<double>(i / 100), 4326);
      ASSERT_TRUE(pt.ok());
      acc1.Observe(pt.value(), &res);
    }
    EXPECT_LE(res.reserved_bytes(), 256ULL * 1024ULL);
    const SpatialColumnStats s1 = acc1.Finalize(&res);
    EXPECT_EQ(res.reserved_bytes(), 0u);
    EXPECT_EQ(s1.sampled_non_empty, 10000u);
    EXPECT_EQ(s1.uniform_srid, 4326);

    double sum1 = 0.0;
    for (float c : s1.cell_counts) {
      sum1 += static_cast<double>(c);
    }
    EXPECT_NEAR(sum1, 10000.0, 1.0);

    for (int i = 0; i < 10000; ++i) {
      auto pt = geometry_codec::EncodePoint(static_cast<double>(i % 100),
                                            static_cast<double>(i / 100), 4326);
      ASSERT_TRUE(pt.ok());
      acc2.Observe(pt.value(), &res);
    }
    const SpatialColumnStats s2 = acc2.Finalize(&res);
    EXPECT_EQ(s1, s2);
    EXPECT_EQ(res.reserved_bytes(), 0u);
  }

  // Denied growth keeps reservoir bounded while preserving exact extent/counts.
  {
    RootMemoryPool root(4096ULL);
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/0u,
                            /*is_spillable=*/false, MemoryClass::STANDARD);
    TrackedReservation res(&pool);
    // Reserve almost everything so spatial reservoir growth is denied.
    ASSERT_TRUE(res.TryAdd(3900ULL).ok());

    SpatialStatsAccumulator acc(9, 1);
    for (int i = 0; i < 200; ++i) {
      auto pt = geometry_codec::EncodePoint(static_cast<double>(i),
                                            static_cast<double>(i * 2), 4326);
      ASSERT_TRUE(pt.ok());
      acc.Observe(pt.value(), &res);
    }
    EXPECT_LE(res.reserved_bytes(), 4096ULL);
    const SpatialColumnStats ss = acc.Finalize(&res);
    EXPECT_EQ(ss.sampled_non_empty, 200u);
    EXPECT_EQ(ss.observed_extent, (BBox2D{0.0, 0.0, 199.0, 398.0}));
    EXPECT_EQ(ss.uniform_srid, 4326);
    EXPECT_GE(ss.grid_nx, 1u);
    EXPECT_GE(ss.grid_ny, 1u);
    EXPECT_EQ(ss.cell_counts.size(), static_cast<size_t>(ss.grid_nx) *
                                         static_cast<size_t>(ss.grid_ny));
    double mass = 0.0;
    for (float c : ss.cell_counts) {
      mass += static_cast<double>(c);
    }
    EXPECT_NEAR(mass, 200.0, 1e-1);
    res.Release(3900ULL);
    EXPECT_EQ(res.reserved_bytes(), 0u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(StatsAnalyzeTest, SpatialStatsExtremeExtentsAnd1DSegments) {
  // 1. Overflowing extent `[-1e308, 1e308]` collapses to 1x1 without NaN.
  {
    SpatialStatsAccumulator acc(1, 1);
    auto big = geometry_codec::EncodeEnvelope(-1e308, -1e308, 1e308, 1e308, 0);
    ASSERT_TRUE(big.ok()) << big.status().message();
    auto pt = geometry_codec::EncodePoint(0.0, 0.0, 0);
    ASSERT_TRUE(pt.ok());
    acc.Observe(big.value(), nullptr);
    acc.Observe(pt.value(), nullptr);

    const SpatialColumnStats ss = acc.Finalize(nullptr);
    EXPECT_EQ(ss.sampled_non_empty, 2u);
    EXPECT_EQ(ss.grid_nx, 1u);
    EXPECT_EQ(ss.grid_ny, 1u);
    ASSERT_EQ(ss.cell_counts.size(), 1u);
    EXPECT_TRUE(std::isfinite(ss.cell_counts[0]));
    EXPECT_NEAR(ss.cell_counts[0], 2.0f, 1e-4f);
    EXPECT_TRUE(std::isfinite(ss.avg_bbox_width));
    EXPECT_TRUE(std::isfinite(ss.avg_bbox_height));
  }

  // 2. Huge finite extent `[-1e307, 1e307]` (where `extent_w * 15` overflows
  //    `DBL_MAX`) rasterizes onto 16x16 with finite mass conservation.
  {
    SpatialStatsAccumulator acc(2, 1);
    auto env = geometry_codec::EncodeEnvelope(-1e307, -1e307, 1e307, 1e307, 0);
    ASSERT_TRUE(env.ok()) << env.status().message();
    acc.Observe(env.value(), nullptr);

    const SpatialColumnStats ss = acc.Finalize(nullptr);
    EXPECT_EQ(ss.sampled_non_empty, 1u);
    EXPECT_EQ(ss.grid_nx, 16u);
    EXPECT_EQ(ss.grid_ny, 16u);
    ASSERT_EQ(ss.cell_counts.size(), 256u);
    double sum = 0.0;
    for (float c : ss.cell_counts) {
      ASSERT_TRUE(std::isfinite(c));
      EXPECT_GE(c, 0.0f);
      sum += static_cast<double>(c);
    }
    EXPECT_NEAR(sum, 1.0, 1e-4);
  }

  // 3. Horizontal and vertical 1D segments distribute mass across cells.
  {
    SpatialStatsAccumulator acc(3, 1);
    auto hseg = geometry_codec::ParseText("LINESTRING(0 5, 10 5)");
    auto vseg = geometry_codec::ParseText("LINESTRING(5 0, 5 10)");
    ASSERT_TRUE(hseg.ok()) << hseg.status().message();
    ASSERT_TRUE(vseg.ok()) << vseg.status().message();
    acc.Observe(hseg.value(), nullptr);
    acc.Observe(vseg.value(), nullptr);

    const SpatialColumnStats ss = acc.Finalize(nullptr);
    EXPECT_EQ(ss.sampled_non_empty, 2u);
    EXPECT_EQ(ss.grid_nx, 16u);
    EXPECT_EQ(ss.grid_ny, 16u);
    ASSERT_EQ(ss.cell_counts.size(), 256u);
    double sum = 0.0;
    size_t nonzero_cells = 0;
    for (float c : ss.cell_counts) {
      ASSERT_TRUE(std::isfinite(c));
      EXPECT_GE(c, 0.0f);
      if (c > 0.0f) {
        ++nonzero_cells;
      }
      sum += static_cast<double>(c);
    }
    EXPECT_NEAR(sum, 2.0, 1e-4);
    EXPECT_GE(nonzero_cells, 30u);
  }
}
