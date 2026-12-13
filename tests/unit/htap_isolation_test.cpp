// =============================================================================
// tests/unit/htap_isolation_test.cpp — HTAP Isolation Bleed-Stop Unit Tests
// =============================================================================
//
// Validates all four pillars:
//   - H1: RocksDB shared LRU Block Cache, independent WriteBufferManager,
//     CLI/env validation, and `ScanReadOptions` (`fill_cache = false`,
//     `auto_readahead = true`) protecting hot OLTP cache residency during
//     cold SeqScan, ANALYZE, and CREATE INDEX backfills.
//   - H2: Prefix-Bloom OLTP conflict checks (`NewPointDataIterator`), smart
//     `GcLoop` skipping wasted compactions while pinned by OLAP snapshots
//     (including deferred drops), and cooperative shutdown cancellation.
//   - H3: Runtime MLFQ workload demotion (`QueryExecutionBudget` on
//     `CooperativeScheduler`), atomic `QueryMemoryPool::ReparentToOlap()`,
//     dynamic `fill_cache = false` on unanalyzed tables, TVF/recursive-CTE/spill
//     demotion, `BEGIN; <OLAP>` non-starvation, and `L2_OLAP` `AUTO-ANALYZE`.
//   - H4: O(1) reverse FK index parity across DDL/overlay mutations, plus
//     non-blocking `Catalog::UpdateTableStats`, `CreateIndex`, `AllocateRowId`,
//     and `NextVal`/`SetVal` race & restart safety.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <rocksdb/advanced_cache.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/table_properties.h>

#include "catalog/catalog.hpp"
#include "runtime/observability/blocking_wait_scope.hpp"
#include "common/base/config.hpp"
#include "runtime/resource/cooperative_scheduler.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/observability/session_activity.hpp"
#include "runtime/resource/workload_budget.hpp"
#include "server/cli_config.hpp"
#include "server/concurrency_policy.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& tag) {
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_p6_1_" + tag + "_" + std::to_string(now));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string Path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

// Restores an environment variable to its prior value on scope exit so CLI
// validation tests never leak state across test cases.
class ScopedEnvVar {
 public:
  ScopedEnvVar(std::string name, const char* value) : name_(std::move(name)) {
    if (const char* old = std::getenv(name_.c_str()); old != nullptr) {
      had_old_ = true;
      old_val_ = old;
    }
    if (value != nullptr) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  ~ScopedEnvVar() {
    if (had_old_) {
      setenv(name_.c_str(), old_val_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_val_;
};

std::string ExplainText(Session* sess, const std::string& sql, bool analyze,
                        bool buffers = false) {
  std::string prefix = "EXPLAIN ";
  if (analyze && buffers) {
    prefix = "EXPLAIN (ANALYZE, BUFFERS) ";
  } else if (analyze) {
    prefix = "EXPLAIN ANALYZE ";
  }
  auto res = sess->Execute(prefix + sql);
  EXPECT_TRUE(res.ok()) << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  std::string out;
  for (const auto& row : res.value()[0].rows) {
    if (!row.empty() && !row[0].IsNull()) {
      out += row[0].GetText();
      out.push_back('\n');
    }
  }
  return out;
}

// =============================================================================
// H1: RocksDB Block Cache, WriteBufferManager, CLI Validation & Scan Isolation
// =============================================================================

TEST(HtapIsolationTest, H1RocksEngineConfigAndCliValidation) {
  TempDirGuard dir("h1_cfg");

  // 1. Verify `RocksEngine::Open` wires explicit block cache, write-buffer
  //    manager, and background job limits while keeping `max_subcompactions=1`.
  const RocksEngineOptions opts{
      .block_cache_bytes = 4ULL * 1024ULL * 1024ULL,
      .write_buffer_bytes = 8ULL * 1024ULL * 1024ULL,
      .max_background_jobs = 3,
  };
  auto eng_res = RocksEngine::Open(dir.Path(), opts);
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto eng = std::move(eng_res).value();

  ASSERT_NE(RocksEngineTestAccess::BlockCache(eng.get()), nullptr);
  ASSERT_NE(RocksEngineTestAccess::WriteBufferManager(eng.get()), nullptr);
  EXPECT_EQ(eng->BlockCacheCapacityBytes(), 4ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(eng->WriteBufferCapacityBytes(), 8ULL * 1024ULL * 1024ULL);

  const rocksdb::DBOptions db_opts =
      RocksEngineTestAccess::Db(eng.get())->GetDBOptions();
  EXPECT_EQ(db_opts.max_background_jobs, 3);
  EXPECT_EQ(db_opts.max_subcompactions, 1u);

  // 2. Verify CLI flag parsing and bounds validation (including `0` defaults).
  {
    const char* argv[] = {
        "rocksql-server",
        "--block-cache-bytes=16777216",
        "--rocksdb-write-buffer-bytes=33554432",
        "--rocksdb-background-jobs=4",
        "--olap-max-cores=3",
    };
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(5, argv, &cfg);
    ASSERT_EQ(parsed.status, CliParseStatus::OK) << parsed.message;
    EXPECT_EQ(cfg.block_cache_bytes, 16777216ULL);
    EXPECT_EQ(cfg.rocksdb_write_buffer_bytes, 33554432ULL);
    EXPECT_EQ(cfg.rocksdb_max_background_jobs, 4u);
    EXPECT_EQ(cfg.olap_max_cores, 3u);
  }

  // `0` is accepted for default auto-selection, while non-zero below minimum
  // fails loudly.
  {
    const char* argv[] = {
        "rocksql-server",
        "--block-cache-bytes=0",
        "--rocksdb-write-buffer-bytes=0",
    };
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(3, argv, &cfg);
    ASSERT_EQ(parsed.status, CliParseStatus::OK) << parsed.message;
    EXPECT_EQ(cfg.block_cache_bytes, 0ULL);
    EXPECT_EQ(cfg.rocksdb_write_buffer_bytes, 0ULL);
  }

  {
    const char* argv[] = {"rocksql-server", "--block-cache-bytes=512"};
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(2, argv, &cfg);
    EXPECT_EQ(parsed.status, CliParseStatus::ERROR);
  }

  {
    const char* argv[] = {"rocksql-server", "--rocksdb-write-buffer-bytes=1024"};
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(2, argv, &cfg);
    EXPECT_EQ(parsed.status, CliParseStatus::ERROR);
  }

  // 3. Verify `ValidateUnconsumedEnvVars` catches out-of-range env vars for
  //    all newly added HTAP flags instead of silently ignoring them.
  {
    ScopedEnvVar bad_bg("ROCKSQL_ROCKSDB_BACKGROUND_JOBS", "9999");
    const char* argv[] = {"rocksql-server"};
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(1, argv, &cfg);
    EXPECT_EQ(parsed.status, CliParseStatus::ERROR);
  }

  {
    ScopedEnvVar bad_olap("ROCKSQL_OLAP_MAX_CORES", "99999");
    const char* argv[] = {"rocksql-server"};
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(1, argv, &cfg);
    EXPECT_EQ(parsed.status, CliParseStatus::ERROR);
  }
}

TEST(HtapIsolationTest, H1OlapColdScanDoesNotEvictOltpBlockCache) {
  TempDirGuard dir("h1_cache_isolation");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.block_cache_bytes = 2ULL * 1024ULL * 1024ULL;  // 2 MiB tight LRU cache
  cfg.rocksdb_write_buffer_bytes = 8ULL * 1024ULL * 1024ULL;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Create a small hot OLTP table and a much larger cold OLAP table (~6 MiB of
  // SST data >> 2 MiB block cache).
  ASSERT_TRUE(
      sess->Execute(
              "CREATE TABLE hot_oltp (id INT PRIMARY KEY, payload TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "CREATE TABLE cold_olap (id INT PRIMARY KEY, grp INT, payload TEXT)")
          .ok());

  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO hot_oltp "
              "SELECT g, REPEAT('h', 512) FROM generate_series(1, 100) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO cold_olap "
              "SELECT g, g % 17, REPEAT(CAST(g AS TEXT) || 'x', 200) "
              "FROM generate_series(1, 3000) AS g")
          .ok());

  // Flush `cf_data` memtables to SSTs so reads exercise the RocksDB Block Cache.
  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
                  .ok());

  // Run `ANALYZE` on both tables (itself a cold `kOlapScanReadOptions` scan).
  ASSERT_TRUE(sess->Execute("ANALYZE hot_oltp").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE cold_olap").ok());

  // Warm `hot_oltp` blocks in the LRU cache via OLTP PK point lookups.
  for (int id = 1; id <= 100; ++id) {
    auto r = sess->Execute("SELECT payload FROM hot_oltp WHERE id = " +
                           std::to_string(id));
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 1u);
    ASSERT_EQ(r.value()[0].rows.size(), 1u);
  }

  // Confirm warm OLTP point lookup hits the cache with 0 misses.
  {
    const std::string warm_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 25, 50, 75, 100)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(warm_exp.find("cache_miss=0"), std::string::npos) << warm_exp;
  }

  // Execute a full-table OLAP SeqScan, a repeat `ANALYZE`, and a `CREATE INDEX`
  // backfill over `cold_olap` (~6 MiB > 2 MiB cache). None of these may evict
  // `hot_oltp` blocks from the LRU Block Cache!
  {
    auto olap_res = sess->Execute(
        "SELECT COUNT(*), SUM(grp) FROM cold_olap WHERE grp >= 0");
    ASSERT_TRUE(olap_res.ok()) << olap_res.status().message();
    ASSERT_EQ(olap_res.value().size(), 1u);
    ASSERT_EQ(olap_res.value()[0].rows.size(), 1u);
    EXPECT_EQ(olap_res.value()[0].rows[0][0].GetInt8(), 3000);
  }

  ASSERT_TRUE(sess->Execute("ANALYZE cold_olap").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_cold_grp ON cold_olap (grp)").ok());

  // Re-probe `hot_oltp`: because `cold_olap` scans ran with `fill_cache=false`,
  // `hot_oltp`'s data blocks remain resident in `block_cache` (`cache_miss=0`)!
  {
    const std::string after_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 25, 50, 75, 100)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(after_exp.find("cache_miss=0"), std::string::npos) << after_exp;
  }

  // A `LIMIT 5` sitting above a blocking/filtering operator (such as a Join or
  // HashAgg) MUST keep `fill_cache = false` on the underlying `cold_olap` scan
  // so it never evicts `hot_oltp` blocks from the LRU cache.
  {
    auto join_lim = sess->Execute(
        "SELECT c.id, h.id FROM cold_olap c "
        "JOIN hot_oltp h ON c.id = h.id + 2900 LIMIT 5");
    ASSERT_TRUE(join_lim.ok()) << join_lim.status().message();
    ASSERT_EQ(join_lim.value()[0].rows.size(), 5u);

    const std::string after_join_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 25, 50, 75, 100)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(after_join_exp.find("cache_miss=0"), std::string::npos)
        << after_join_exp;
  }

  // Unfiltered small `LIMIT 5` probe on `cold_olap` should opt back into
  // `fill_cache = true` (second probe hits cached leading blocks).
  {
    auto lim1 = sess->Execute("SELECT id, grp FROM cold_olap LIMIT 5");
    ASSERT_TRUE(lim1.ok()) << lim1.status().message();
    ASSERT_EQ(lim1.value().size(), 1u);
    ASSERT_EQ(lim1.value()[0].rows.size(), 5u);

    const std::string lim2_exp = ExplainText(
        sess.get(), "SELECT id, grp FROM cold_olap LIMIT 5",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(lim2_exp.find("cache_hit="), std::string::npos) << lim2_exp;
    EXPECT_EQ(lim2_exp.find("cache_hit=0 "), std::string::npos) << lim2_exp;
  }
}

// =============================================================================
// H2: Smart GcLoop Under Pinned OLAP Snapshots, Prefix-Bloom Conflicts & Cancel
// =============================================================================

TEST(HtapIsolationTest, H2SmartGcSkipsPinnedCompactionIncludingDeferredDrop) {
  TempDirGuard dir("h2_smart_gc");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 15;  // Fast ticks so wasted compactions show immediately

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  auto wait_until = [](auto pred, std::chrono::milliseconds timeout) -> bool {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      if (pred()) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
  };

  auto total_sst_entries = [&](rocksdb::ColumnFamilyHandle* cf) -> uint64_t {
    rocksdb::TablePropertiesCollection props;
    EXPECT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->GetPropertiesOfAllTables(cf, &props)
                    .ok());
    uint64_t sum = 0;
    for (const auto& [name, tp] : props) {
      (void)name;
      sum += tp->num_entries;
    }
    return sum;
  };

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE gc_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE drop_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO gc_t VALUES (1, 10)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO drop_t VALUES (1, 100)").ok());
  ASSERT_TRUE(sess->Execute("UPDATE gc_t SET v = 20 WHERE id = 1").ok());
  const uint64_t ts_after_update = db->txn_manager()->CurrentTimestamp();

  // Wait for initial background GC pass to advance `full_history_ts_low`
  // WITHOUT running full-DB compaction, then run explicit `VACUUM` to establish
  // the baseline 2 live SST entries across `gc_t` and `drop_t`.
  ASSERT_TRUE(wait_until(
      [&]() { return db->engine()->FullHistoryTsLow() > ts_after_update; },
      std::chrono::seconds(2)));
  EXPECT_EQ(db->engine()->manual_full_compactions(), 0u);
  EXPECT_EQ(db->engine()->targeted_range_compactions(), 0u);

  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_EQ(db->engine()->manual_full_compactions(), 1u);
  EXPECT_EQ(total_sst_entries(RocksEngineTestAccess::CfData(db->engine())), 2u);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  const uint64_t ts_low_baseline = db->engine()->FullHistoryTsLow();

  // Pin an OLAP snapshot (`safe_gc_ts` frozen at `last_gc_safe_ts_`).
  // Run heavy OLTP updates AND a deferred `DROP TABLE drop_t`: background GC
  // must skip both watermark advancement and deferred-drop reclamation while
  // pinned!
  auto olap_snap = db->txn_manager()->Begin();
  for (int i = 0; i < 20; ++i) {
    ASSERT_TRUE(sess->Execute("UPDATE gc_t SET v = " + std::to_string(30 + i) +
                              " WHERE id = 1")
                    .ok());
  }
  const uint32_t drop_tid =
      db->catalog()->GetTable("public", "drop_t").value()->table_id;
  const std::string drop_prefix = KeyCodec::EncodeTablePrefix(drop_tid);
  ASSERT_TRUE(sess->Execute("DROP TABLE drop_t").ok());
  const uint64_t ts_after_drop = db->txn_manager()->CurrentTimestamp();

  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  EXPECT_EQ(db->engine()->FullHistoryTsLow(), ts_low_baseline);
  EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
  EXPECT_EQ(db->engine()->manual_full_compactions(), 1u);
  EXPECT_EQ(db->engine()->targeted_range_compactions(), 0u);

  // Release the pinned OLAP snapshot: background GC wakes immediately,
  // advances `full_history_ts_low`, and reclaims `drop_t` via targeted range
  // compaction (`manual_full_compactions()` remains unchanged at 1).
  db->txn_manager()->Abort(olap_snap.get());
  olap_snap.reset();

  auto count_drop_keys = [&]() -> size_t {
    const std::string upper = KeyCodec::PrefixUpperBound(drop_prefix);
    auto it = db->engine()->NewStorageIterator(
        drop_prefix, std::numeric_limits<uint64_t>::max(), drop_prefix, upper);
    size_t count = 0;
    for (it->Seek(drop_prefix); it->Valid(); it->Next()) {
      ++count;
    }
    EXPECT_TRUE(it->status().ok());
    return count;
  };

  ASSERT_TRUE(wait_until(
      [&]() {
        return db->engine()->FullHistoryTsLow() > ts_after_drop &&
               db->catalog()->PendingDeferredDropCount() == 0u &&
               db->engine()->targeted_range_compactions() >= 1u &&
               count_drop_keys() == 0u;
      },
      std::chrono::seconds(2)));
  EXPECT_EQ(db->engine()->manual_full_compactions(), 1u);

  // Explicit `VACUUM` physically collapses the remaining 20 accumulated live-
  // table MVCC updates on `gc_t` down to 1 live SST entry.
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_EQ(db->engine()->manual_full_compactions(), 2u);
  EXPECT_EQ(total_sst_entries(RocksEngineTestAccess::CfData(db->engine())), 1u);
}

TEST(HtapIsolationTest, H2PrefixBloomConflictValidationAndCompactCancel) {
  TempDirGuard dir("h2_bloom_cancel");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE c_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO c_t VALUES (1, 10), (2, 20)").ok());

  // Flush to SST so `NewPointDataIterator()` conflict checks probe SST Prefix
  // Bloom filters on disk.
  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
                  .ok());

  // 1. Verify duplicate PK (`23505`) detected cleanly via Prefix Bloom.
  auto dup_res = s1->Execute("INSERT INTO c_t VALUES (1, 99)");
  ASSERT_FALSE(dup_res.ok());
  EXPECT_EQ(dup_res.status().sql_state(), SqlState::UNIQUE_VIOLATION);

  // 2. Verify REPEATABLE READ write-write conflict (`40001`) detected cleanly.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  ASSERT_TRUE(s1->Execute("SELECT * FROM c_t WHERE id = 2").ok());
  ASSERT_TRUE(s2->Execute("UPDATE c_t SET v = 21 WHERE id = 2").ok());
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  auto conflict_res = s1->Execute("UPDATE c_t SET v = 22 WHERE id = 2");
  if (conflict_res.ok()) {
    conflict_res = s1->Execute("COMMIT");
  }
  ASSERT_FALSE(conflict_res.ok());
  EXPECT_EQ(conflict_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  (void)s1->Execute("ROLLBACK");

  // 3. Verify cooperative cancellation flag aborts `CompactData` cleanly with
  //    `SqlState::QUERY_CANCELED`.
  std::atomic<bool> pre_canceled{true};
  Status cancel_st = db->engine()->CompactData(&pre_canceled);
  ASSERT_FALSE(cancel_st.ok());
  EXPECT_EQ(cancel_st.sql_state(), SqlState::QUERY_CANCELED);
}

TEST(SmartTwoModeGc, BackgroundTickAdvancesWatermarkWithoutFullDbCompaction) {
  TempDirGuard dir("smart_gc_bg_watermark_only");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE oltp_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO oltp_t VALUES (1, 0)").ok());

  for (int i = 1; i <= 500; ++i) {
    ASSERT_TRUE(sess->Execute("UPDATE oltp_t SET v = " + std::to_string(i) +
                              " WHERE id = 1")
                    .ok());
  }

  const uint64_t ts_after_updates = db->txn_manager()->CurrentTimestamp();
  const uint64_t ts_low_before = db->engine()->FullHistoryTsLow();

  auto gc_res = db->RunGcNow();
  ASSERT_TRUE(gc_res.ok()) << gc_res.status().message();

  EXPECT_GT(db->engine()->FullHistoryTsLow(), ts_low_before);
  EXPECT_GT(db->engine()->FullHistoryTsLow(), ts_after_updates);
  EXPECT_EQ(db->engine()->manual_full_compactions(), 0u);
  EXPECT_EQ(db->engine()->targeted_range_compactions(), 0u);

  auto sel = sess->Execute("SELECT v FROM oltp_t WHERE id = 1");
  ASSERT_TRUE(sel.ok()) << sel.status().message();
  ASSERT_EQ(sel.value()[0].rows.size(), 1u);
  EXPECT_EQ(sel.value()[0].rows[0][0].GetInt4(), 500);

  // Subsequent idle background GC tick must remain a zero-I/O no-op.
  const uint64_t settled_ts_low = db->engine()->FullHistoryTsLow();
  auto idle_gc = db->RunGcNow();
  ASSERT_TRUE(idle_gc.ok()) << idle_gc.status().message();
  EXPECT_EQ(db->engine()->FullHistoryTsLow(), settled_ts_low);
  EXPECT_EQ(db->engine()->manual_full_compactions(), 0u);
  EXPECT_EQ(db->engine()->targeted_range_compactions(), 0u);
}

TEST(SmartTwoModeGc, DeferredDropTriggersTargetedRangeCompactionOnly) {
  TempDirGuard dir("smart_gc_targeted_drop");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE keep_t (id INT PRIMARY KEY, v INT, pad TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO keep_t "
              "SELECT g, g, REPEAT('k', 64) FROM generate_series(1, 100) AS g")
          .ok());

  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
                  .ok());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE drop_t (id INT PRIMARY KEY, v INT, pad TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_drop_v ON drop_t (v)").ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO drop_t "
              "SELECT g, g % 100, REPEAT('d', 256) "
              "FROM generate_series(1, 1500) AS g")
          .ok());

  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
                  .ok());
  ASSERT_TRUE(
      RocksEngineTestAccess::Db(db->engine())
          ->Flush(flush_opts, RocksEngineTestAccess::CfIndex(db->engine()))
          .ok());

  const uint32_t drop_tid =
      db->catalog()->GetTable("public", "drop_t").value()->table_id;
  const uint32_t drop_iid =
      db->catalog()->GetIndex("public", "idx_drop_v").value().index_id;
  const std::string drop_data_prefix = KeyCodec::EncodeTablePrefix(drop_tid);
  const std::string drop_idx_prefix =
      KeyCodec::EncodeIndexPrefix(drop_tid, drop_iid);

  const uint64_t sst_bytes_before_drop =
      db->engine()->GetStorageStats().total_sst_bytes;
  ASSERT_GT(sst_bytes_before_drop, 0u);

  ASSERT_TRUE(sess->Execute("DROP TABLE drop_t").ok());
  EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);

  auto gc_res = db->RunGcNow();
  ASSERT_TRUE(gc_res.ok()) << gc_res.status().message();

  EXPECT_EQ(db->engine()->manual_full_compactions(), 0u);
  EXPECT_GE(db->engine()->targeted_range_compactions(), 1u);
  EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);

  // Dropped table data and secondary index SST bytes must be reclaimed.
  const uint64_t sst_bytes_after_gc =
      db->engine()->GetStorageStats().total_sst_bytes;
  EXPECT_LT(sst_bytes_after_gc, sst_bytes_before_drop);

  auto count_prefix_keys = [&](std::string_view prefix) -> size_t {
    const std::string upper = KeyCodec::PrefixUpperBound(prefix);
    auto it = db->engine()->NewStorageIterator(
        prefix, std::numeric_limits<uint64_t>::max(), prefix, upper);
    size_t count = 0;
    for (it->Seek(prefix); it->Valid(); it->Next()) {
      ++count;
    }
    EXPECT_TRUE(it->status().ok());
    return count;
  };
  EXPECT_EQ(count_prefix_keys(drop_data_prefix), 0u);
  EXPECT_EQ(count_prefix_keys(drop_idx_prefix), 0u);

  // Surviving table remains untouched and readable.
  auto keep_cnt = sess->Execute("SELECT COUNT(*) FROM keep_t");
  ASSERT_TRUE(keep_cnt.ok()) << keep_cnt.status().message();
  EXPECT_EQ(keep_cnt.value()[0].rows[0][0].GetInt8(), 100);
}

TEST(SmartTwoModeGc, ExplicitVacuumRunsNonExclusiveFullCompaction) {
  TempDirGuard dir("smart_gc_explicit_vacuum");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE vac_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_vac_v ON vac_t (v)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO vac_t VALUES (1, 10), (2, 20), (3, 30)").ok());
  for (int round = 1; round <= 10; ++round) {
    ASSERT_TRUE(sess->Execute("UPDATE vac_t SET v = v + 1 WHERE id = 1").ok());
  }
  ASSERT_TRUE(sess->Execute("DELETE FROM vac_t WHERE id = 3").ok());

  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                  ->Flush(flush_opts, RocksEngineTestAccess::CfData(db->engine()))
                  .ok());
  ASSERT_TRUE(
      RocksEngineTestAccess::Db(db->engine())
          ->Flush(flush_opts, RocksEngineTestAccess::CfIndex(db->engine()))
          .ok());

  // Background GC only advances the watermark without triggering full-DB
  // compaction.
  ASSERT_TRUE(db->RunGcNow().ok());
  EXPECT_EQ(db->engine()->manual_full_compactions(), 0u);
  EXPECT_EQ(db->engine()->targeted_range_compactions(), 0u);

  // Explicit SQL VACUUM triggers non-exclusive full compaction and physically
  // purges obsolete MVCC versions and point tombstones across CFs.
  ASSERT_TRUE(sess->Execute("VACUUM").ok());
  EXPECT_EQ(db->engine()->manual_full_compactions(), 1u);
  EXPECT_EQ(db->engine()->targeted_range_compactions(), 0u);

  auto count_sst = [&](rocksdb::ColumnFamilyHandle* cf) {
    rocksdb::TablePropertiesCollection props;
    EXPECT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->GetPropertiesOfAllTables(cf, &props)
                    .ok());
    uint64_t entries = 0;
    uint64_t deletions = 0;
    for (const auto& [name, tp] : props) {
      (void)name;
      entries += tp->num_entries;
      deletions += tp->num_deletions;
    }
    return std::pair<uint64_t, uint64_t>{entries, deletions};
  };

  const auto [data_entries, data_deletions] =
      count_sst(RocksEngineTestAccess::CfData(db->engine()));
  EXPECT_EQ(data_entries, 2u);
  EXPECT_EQ(data_deletions, 0u);

  const auto [idx_entries, idx_deletions] =
      count_sst(RocksEngineTestAccess::CfIndex(db->engine()));
  EXPECT_EQ(idx_entries, 2u);
  EXPECT_EQ(idx_deletions, 0u);

  auto sel = sess->Execute("SELECT id, v FROM vac_t ORDER BY id");
  ASSERT_TRUE(sel.ok()) << sel.status().message();
  ASSERT_EQ(sel.value()[0].rows.size(), 2u);
  EXPECT_EQ(sel.value()[0].rows[0][0].GetInt4(), 1);
  EXPECT_EQ(sel.value()[0].rows[0][1].GetInt4(), 20);
  EXPECT_EQ(sel.value()[0].rows[1][0].GetInt4(), 2);
  EXPECT_EQ(sel.value()[0].rows[1][1].GetInt4(), 20);
}

// =============================================================================
// Runtime MLFQ Workload Demotion, Dynamic Cache Bypass & AUTO-ANALYZE Isolation
// =============================================================================

TEST(RuntimeDemotionTest,
     UnanalyzedLargeScanDemotesL0ToL1ToL2ReparentsMemoryAndBypassesCache) {
  TempDirGuard dir("runtime_demotion_unanalyzed");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.block_cache_bytes = 1ULL * 1024ULL * 1024ULL;
  cfg.max_query_memory_bytes = 32ULL * 1024ULL * 1024ULL;
  cfg.worker_threads = 4;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_NE(db->scheduler(), nullptr);
  ASSERT_NE(db->memory_pool(), nullptr);

  // Create a hot OLTP table and a large UNANALYZED table (68,000 rows, zero
  // ANALYZE so planner sees default table cardinality).
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE hot_oltp (id INT PRIMARY KEY, pad TEXT)").ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO hot_oltp "
                  "SELECT g, repeat('H', 120) FROM generate_series(1, 32) AS g")
          .ok());
  ASSERT_TRUE(s1->Execute("ANALYZE hot_oltp").ok());

  ASSERT_TRUE(
      s1->Execute(
            "CREATE TABLE unanalyzed_big ("
            "id INT PRIMARY KEY, grp INT, v INT, pad TEXT)")
          .ok());
  // Insert in two batches so insert DML stays fast and leaves `unanalyzed_big`
  // completely unanalyzed.
  ASSERT_TRUE(
      s1->Execute("INSERT INTO unanalyzed_big "
                  "SELECT g, g % 20, g * 2, repeat('U', 40) "
                  "FROM generate_series(1, 34000) AS g")
          .ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO unanalyzed_big "
                  "SELECT g, g % 20, g * 2, repeat('U', 40) "
                  "FROM generate_series(34001, 68000) AS g")
          .ok());
  {
    rocksdb::FlushOptions flush_opts;
    flush_opts.wait = true;
    ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->Flush(flush_opts,
                            RocksEngineTestAccess::CfData(db->engine()))
                    .ok());
  }

  // 1. Short OLTP point lookup and `LIMIT 5` stay strictly in `L0_OLTP` with
  //    ZERO runtime demotions.
  const auto before_oltp = db->scheduler()->GetStats();
  {
    auto pt = s1->Execute("SELECT pad FROM hot_oltp WHERE id = 7");
    ASSERT_TRUE(pt.ok()) << pt.status().message();
    ASSERT_EQ(pt.value()[0].rows.size(), 1u);

    auto lim = s1->Execute("SELECT id, grp FROM unanalyzed_big LIMIT 5");
    ASSERT_TRUE(lim.ok()) << lim.status().message();
    ASSERT_EQ(lim.value()[0].rows.size(), 5u);
  }
  const auto after_oltp = db->scheduler()->GetStats();
  EXPECT_EQ(after_oltp.demotions_l0_to_l1, before_oltp.demotions_l0_to_l1);
  EXPECT_EQ(after_oltp.demotions_l1_to_l2, before_oltp.demotions_l1_to_l2);

  // 2. Stream an index range scan over the UNANALYZED table with a selective
  //    predicate so the scan starts with `L0_OLTP`, `OLTP_SHIELDED`, and
  //    `fill_cache = true`:
  //      - After fetching 500 rows: still `L0_OLTP`.
  //      - Past 4,096 scanned rows: demotes `L0 -> L1`, calls
  //        `QueryMemoryPool::ReparentToOlap()` (vacating `OltpShieldedBytes()`),
  //        and dynamically switches subsequent reads to `fill_cache = false`.
  //      - Past 65,536 scanned rows: demotes `L1 -> L2` and retains `L2_OLAP`
  //        on `ActiveStreamWorkloadTier()` with zero mid-stream `53300`.
  const auto before_stream = db->scheduler()->GetStats();
  ASSERT_TRUE(
      s1->Parse("p_unanalyzed",
                "SELECT id, grp, v FROM unanalyzed_big WHERE id > 0", {})
          .ok());
  ASSERT_TRUE(s1->BindText("portal_u", "p_unanalyzed", {}).ok());

  auto fetch_portal_page = [&](uint32_t page_limit, bool first_call,
                               uint64_t* out_rows,
                               bool* out_suspended) -> Status {
    uint64_t fetched = 0;
    bool is_first = first_call;
    while (true) {
      wire_detail::PgWireBatchSink sink;
      auto b = s1->ExecutePortalBatch("portal_u", page_limit, is_first,
                                      &fetched, sink);
      if (!b.ok()) {
        return b.status();
      }
      is_first = false;
      if (b.value().finished || b.value().suspended) {
        *out_rows = fetched;
        *out_suspended = b.value().suspended;
        return Status::Ok();
      }
    }
  };

  {
    uint64_t fetched = 0;
    bool suspended = false;
    Status st = fetch_portal_page(/*page_limit=*/500, /*first_call=*/true,
                                  &fetched, &suspended);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_TRUE(suspended);
    EXPECT_EQ(fetched, 500u);
    EXPECT_EQ(s1->PortalWorkloadTier("portal_u"), WorkloadTier::L0_OLTP);
    EXPECT_EQ(s1->ActiveStreamWorkloadTier(), WorkloadTier::L0_OLTP);
  }

  // Pull 4,600 more rows (total 5,100 > 4,096) -> must demote to at least L1,
  // vacate `OltpShieldedBytes()`, and switch iterator to `fill_cache = false`.
  {
    uint64_t fetched = 0;
    bool suspended = false;
    Status st = fetch_portal_page(/*page_limit=*/4600, /*first_call=*/false,
                                  &fetched, &suspended);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_TRUE(suspended);
    EXPECT_EQ(fetched, 4600u);
    EXPECT_GE(s1->PortalWorkloadTier("portal_u"), WorkloadTier::L1_INTERACTIVE);
    EXPECT_GE(s1->ActiveStreamWorkloadTier(), WorkloadTier::L1_INTERACTIVE);
    EXPECT_EQ(db->memory_pool()->OltpShieldedBytes(), 0u);
    EXPECT_GT(db->scheduler()->GetStats().demotions_l0_to_l1,
              before_stream.demotions_l0_to_l1);
  }

  // Warm `hot_oltp` into BlockCache, then drain the remaining ~63,000 rows of
  // the demoted unanalyzed scan -> demotes to `L2_OLAP` and hot OLTP lookup
  // stays cached (dynamic `fill_cache = false` prevents cache thrash).
  {
    for (int i = 1; i <= 32; ++i) {
      ASSERT_TRUE(
          s2->Execute("SELECT pad FROM hot_oltp WHERE id = " +
                      std::to_string(i))
              .ok());
    }
    const std::string warm_exp = ExplainText(
        s2.get(), "SELECT id, pad FROM hot_oltp WHERE id IN (1, 8, 16, 24, 32)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(warm_exp.find("cache_miss=0"), std::string::npos) << warm_exp;

    uint64_t total_rest = 0;
    while (true) {
      uint64_t fetched = 0;
      bool suspended = false;
      Status st = fetch_portal_page(/*page_limit=*/8192, /*first_call=*/false,
                                    &fetched, &suspended);
      ASSERT_TRUE(st.ok()) << st.message();
      total_rest += fetched;
      if (!suspended) {
        break;
      }
      if (5100u + total_rest >= 66000u) {
        EXPECT_EQ(s1->PortalWorkloadTier("portal_u"), WorkloadTier::L2_OLAP);
      }
    }
    EXPECT_EQ(5100u + total_rest, 68000u);
    EXPECT_GT(db->scheduler()->GetStats().demotions_l1_to_l2,
              before_stream.demotions_l1_to_l2);

    const std::string after_exp = ExplainText(
        s2.get(), "SELECT id, pad FROM hot_oltp WHERE id IN (1, 8, 16, 24, 32)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(after_exp.find("cache_miss=0"), std::string::npos) << after_exp;
  }

  ASSERT_TRUE(s1->ClosePortal("portal_u").ok());
  EXPECT_EQ(s1->ActiveStreamWorkloadTier(), WorkloadTier::L0_OLTP);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(RuntimeDemotionTest,
     GeneratorTvfRecursiveCteAndTightWorkMemSpillDemoteToL2Olap) {
  TempDirGuard dir("runtime_demotion_tvf_cte_spill");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.max_query_memory_bytes = 32ULL * 1024ULL * 1024ULL;
  cfg.worker_threads = 4;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Table-valued function `generate_series(1, 100000)` has ZERO table rows
  //    yet must demote `L0 -> L1 -> L2`.
  {
    const auto before = db->scheduler()->GetStats();
    auto res =
        sess->Execute("SELECT COUNT(*) FROM generate_series(1, 100000) AS g");
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 100000);

    const auto after = db->scheduler()->GetStats();
    EXPECT_GT(after.demotions_l0_to_l1, before.demotions_l0_to_l1);
    EXPECT_GT(after.demotions_l1_to_l2, before.demotions_l1_to_l2);
  }

  // 2. Recursive CTE with zero table scans must demote `L0 -> L1 -> L2`.
  {
    const auto before = db->scheduler()->GetStats();
    auto res = sess->Execute(
        "WITH RECURSIVE cnt(n) AS ("
        "  SELECT 1 "
        "  UNION ALL "
        "  SELECT n + 1 FROM cnt WHERE n < 70000"
        ") SELECT COUNT(*) FROM cnt");
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 70000);

    const auto after = db->scheduler()->GetStats();
    EXPECT_GT(after.demotions_l0_to_l1, before.demotions_l0_to_l1);
    EXPECT_GT(after.demotions_l1_to_l2, before.demotions_l1_to_l2);
  }

  // 3. Spill-triggered immediate demotion to `L2_OLAP` on a small row count
  //    (`< 4,096` rows!) when `work_mem` is tight on `Sort` and `HashAgg`.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE spill_small (id INT PRIMARY KEY, k INT, "
                    "payload TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO spill_small "
                    "SELECT g, g % 1500, repeat('S', 256) || g::TEXT "
                    "FROM generate_series(1, 1500) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());

  {
    const auto before = db->scheduler()->GetStats();
    auto sort_res = sess->Execute(
        "SELECT id, payload FROM spill_small ORDER BY payload DESC");
    ASSERT_TRUE(sort_res.ok()) << sort_res.status().message();
    EXPECT_EQ(sort_res.value()[0].rows.size(), 1500u);

    const auto after = db->scheduler()->GetStats();
    EXPECT_GT(after.demotions_l1_to_l2, before.demotions_l1_to_l2);
  }

  {
    const auto before = db->scheduler()->GetStats();
    auto agg_res = sess->Execute(
        "SELECT payload, COUNT(*) FROM spill_small GROUP BY payload");
    ASSERT_TRUE(agg_res.ok()) << agg_res.status().message();
    EXPECT_EQ(agg_res.value()[0].rows.size(), 1500u);

    const auto after = db->scheduler()->GetStats();
    EXPECT_GT(after.demotions_l1_to_l2, before.demotions_l1_to_l2);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(RuntimeDemotionTest,
     BeginExplicitTxnHeavyOlapDemotesAndDoesNotStarveOltpCommits) {
  TempDirGuard dir("runtime_demotion_in_txn_olap");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.worker_threads = 2;
  cfg.olap_max_cores = 1;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  CooperativeScheduler* sched = db->scheduler();
  ASSERT_NE(sched, nullptr);

  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE txn_oltp (id INT PRIMARY KEY, v INT)")
            .ok());
    ASSERT_TRUE(
        setup->Execute("INSERT INTO txn_oltp "
                       "SELECT g, 0 FROM generate_series(1, 20) AS g")
            .ok());
    ASSERT_TRUE(
        setup->Execute("CREATE TABLE txn_big (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        setup->Execute("INSERT INTO txn_big "
                       "SELECT g, g % 100 FROM generate_series(1, 20000) AS g")
            .ok());
  }

  const auto before = sched->GetStats();
  std::atomic<bool> olap_done{false};
  std::atomic<int> oltp_commits{0};
  std::atomic<bool> any_error{false};
  std::mutex done_mu;
  std::condition_variable done_cv;
  int completed_olap = 0;

  // Dispatch 2 concurrent `BEGIN; <heavy OLAP>; COMMIT;` sessions onto
  // `CooperativeScheduler` starting in `L0_TXN_CONTROL` (the exact priority
  // hijacking scenario). Both must demote out of L0 within 4,096 rows / 5ms
  // CPU and cooperatively yield to concurrent OLTP `COMMIT`s!
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(sched->TrySubmit(
                  WorkloadTier::L0_TXN_CONTROL,
                  [&]() {
                    auto s = db->CreateSession();
                    if (!s->Execute("BEGIN").ok()) {
                      any_error.store(true, std::memory_order_release);
                    }
                    auto r = s->Execute(
                        "SELECT COUNT(*), SUM(v) FROM txn_big "
                        "UNION ALL "
                        "SELECT COUNT(*), SUM(g) FROM generate_series(1, 80000) "
                        "AS g");
                    if (!r.ok()) {
                      any_error.store(true, std::memory_order_release);
                    }
                    if (!s->Execute("COMMIT").ok()) {
                      any_error.store(true, std::memory_order_release);
                    }
                    std::lock_guard<std::mutex> lk(done_mu);
                    if (++completed_olap == 2) {
                      olap_done.store(true, std::memory_order_release);
                      done_cv.notify_all();
                    }
                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }

  // Concurrently dispatch 10 short OLTP transactions (`BEGIN; UPDATE; COMMIT;`)
  // onto `L0_OLTP` / `L0_TXN_CONTROL` and verify every single one finishes
  // cleanly without starving behind the `BEGIN; <heavy OLAP>` sessions.
  std::atomic<int> oltp_finished{0};
  std::mutex oltp_mu;
  std::condition_variable oltp_cv;
  for (int i = 1; i <= 10; ++i) {
    ASSERT_EQ(sched->TrySubmit(
                  WorkloadTier::L0_OLTP,
                  [&, i]() {
                    auto s = db->CreateSession();
                    auto r = s->Execute("BEGIN; UPDATE txn_oltp SET v = v + 1 "
                                        "WHERE id = " +
                                        std::to_string(i) + "; COMMIT;");
                    if (r.ok()) {
                      oltp_commits.fetch_add(1, std::memory_order_relaxed);
                    } else {
                      any_error.store(true, std::memory_order_release);
                    }
                    if (oltp_finished.fetch_add(1, std::memory_order_acq_rel) +
                            1 ==
                        10) {
                      std::lock_guard<std::mutex> lk(oltp_mu);
                      oltp_cv.notify_all();
                    }
                  }),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
  }

  {
    std::unique_lock<std::mutex> lk(oltp_mu);
    ASSERT_TRUE(oltp_cv.wait_for(lk, std::chrono::seconds(10), [&]() {
      return oltp_finished.load(std::memory_order_acquire) == 10;
    }));
  }
  {
    std::unique_lock<std::mutex> lk(done_mu);
    ASSERT_TRUE(done_cv.wait_for(lk, std::chrono::seconds(10), [&]() {
      return olap_done.load(std::memory_order_acquire);
    }));
  }

  EXPECT_FALSE(any_error.load(std::memory_order_acquire));
  EXPECT_EQ(oltp_commits.load(std::memory_order_relaxed), 10);
  const auto after = sched->GetStats();
  EXPECT_GT(after.demotions_l0_to_l1, before.demotions_l0_to_l1);
  EXPECT_GT(after.demotions_l1_to_l2, before.demotions_l1_to_l2);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(RuntimeDemotionTest, AutoAnalyzeRunsAtL2OlapOnCooperativeScheduler) {
  TempDirGuard dir("runtime_demotion_auto_analyze");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 50;
  cfg.auto_analyze_threshold = 10;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 1;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  CooperativeScheduler* sched = db->scheduler();
  ASSERT_NE(sched, nullptr);
  EXPECT_EQ(sched->GetStats().olap_max_cores, 1u);

  // Verify `ResourceScheduler::RunAutoAnalyzeNow()` dispatches its tick onto
  // `CooperativeScheduler` at `WorkloadTier::L2_OLAP` (observing `active_l2 ==
  // 1` and `active_l2 <= olap_max_cores` while running).
  {
    DbConfig unit_cfg;
    unit_cfg.worker_threads = 4;
    unit_cfg.olap_max_cores = 1;
    unit_cfg.gc_interval_ms = 0;
    unit_cfg.auto_analyze_interval_ms = 0;
    ResourceScheduler rs(unit_cfg, ConcurrencyPolicy::Resolve(unit_cfg, 4));

    std::atomic<uint32_t> observed_l2{0};
    std::atomic<uint32_t> observed_cap{0};
    rs.StartMaintenance(nullptr, [&]() {
      const auto st = rs.scheduler()->GetStats();
      observed_l2.store(st.active_l2_threads, std::memory_order_release);
      observed_cap.store(st.olap_max_cores, std::memory_order_release);
    });
    rs.RunAutoAnalyzeNow();
    EXPECT_EQ(observed_l2.load(std::memory_order_acquire), 1u);
    EXPECT_EQ(observed_cap.load(std::memory_order_acquire), 1u);
    rs.Stop();
  }

  // Trigger real background `AUTO-ANALYZE` on a populated table and verify
  // stats arrive cleanly and `Database` teardown stops `auto_analyze_thread_`
  // strictly before `CooperativeScheduler::Stop()` without deadlocking.
  auto sess = db->CreateSession();
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE aa_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO aa_t "
                    "SELECT g, g % 50 FROM generate_series(1, 2000) AS g")
          .ok());

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool stats_ready = false;
  while (std::chrono::steady_clock::now() < deadline) {
    auto tbl_res = db->catalog()->GetTable("public", "aa_t");
    if (tbl_res.ok() && tbl_res.value()) {
      auto stats = db->catalog()->GetTableStats(tbl_res.value()->table_id);
      if (stats != nullptr && stats->row_count == 2000u) {
        stats_ready = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(stats_ready);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// H4: O(1) Reverse FK Index & Non-Blocking Catalog Stats / Index / Sequences
// =============================================================================

TEST(HtapIsolationTest, H4ReverseFkIndexParityAcrossDdlOverlayAndRestart) {
  TempDirGuard dir("h4_rev_fk");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  uint32_t parent_id = 0;
  uint32_t unref_id = 0;
  uint32_t child_a_id = 0;
  uint32_t child_c_id = 0;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();
    Catalog* cat = db->catalog();

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE parent_p (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(s1->Execute("CREATE TABLE unref_u (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE child_a ("
                    "id INT PRIMARY KEY, "
                    "pid INT REFERENCES parent_p(id))")
            .ok());
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE child_c (id INT PRIMARY KEY, pid INT)").ok());

    parent_id = cat->GetTable("public", "parent_p").value()->table_id;
    unref_id = cat->GetTable("public", "unref_u").value()->table_id;
    child_a_id = cat->GetTable("public", "child_a").value()->table_id;
    child_c_id = cat->GetTable("public", "child_c").value()->table_id;

    // 1. Unreferenced table hits O(1) empty fast path.
    EXPECT_TRUE(cat->ListReferencingForeignKeys(unref_id).empty());

    // 2. Committed `CREATE TABLE` FK is indexed immediately.
    {
      auto refs = cat->ListReferencingForeignKeys(parent_id);
      ASSERT_EQ(refs.size(), 1u);
      EXPECT_EQ(refs[0].first->table_id, child_a_id);
    }

    // 3. Transactional `ALTER TABLE ADD CONSTRAINT FOREIGN KEY` in `s1`
    //    (paired with a DML write so `commit_ts > 0` stamps
    //    `fk.created_commit_ts`): invisible to `s2` before `COMMIT`, visible
    //    with stamped `created_commit_ts > 0` in the reverse-FK index after
    //    `COMMIT`!
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO parent_p VALUES (1)").ok());
    ASSERT_TRUE(
        s1->Execute("ALTER TABLE child_c ADD CONSTRAINT fk_c_p "
                    "FOREIGN KEY (pid) REFERENCES parent_p(id)")
            .ok());
    {
      // `s2` (no overlay) still sees only `child_a`.
      auto refs_before = cat->ListReferencingForeignKeys(parent_id);
      ASSERT_EQ(refs_before.size(), 1u);
      EXPECT_EQ(refs_before[0].first->table_id, child_a_id);
    }
    ASSERT_TRUE(s1->Execute("COMMIT").ok());

    {
      auto refs_after = cat->ListReferencingForeignKeys(parent_id);
      ASSERT_EQ(refs_after.size(), 2u);
      EXPECT_EQ(refs_after[0].first->table_id, child_a_id);
      EXPECT_EQ(refs_after[1].first->table_id, child_c_id);
      EXPECT_GT(refs_after[1].second.created_commit_ts, 0u);
    }

    // 4. Transactional `DROP CONSTRAINT` + `ROLLBACK` leaves reverse FK intact;
    //    `DROP TABLE child_a` unindexes `child_a` cleanly.
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s1->Execute("ALTER TABLE child_c DROP CONSTRAINT fk_c_p").ok());
    ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
    EXPECT_EQ(cat->ListReferencingForeignKeys(parent_id).size(), 2u);

    ASSERT_TRUE(s1->Execute("DROP TABLE child_a").ok());
    {
      auto refs_post_drop = cat->ListReferencingForeignKeys(parent_id);
      ASSERT_EQ(refs_post_drop.size(), 1u);
      EXPECT_EQ(refs_post_drop[0].first->table_id, child_c_id);
    }
  }

  // 5. Reopen via `Catalog::Load()` and verify `RebuildReverseFkIndexLocked()`
  //    reconstructs the exact same reverse FK map.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto refs = db->catalog()->ListReferencingForeignKeys(parent_id);
    ASSERT_EQ(refs.size(), 1u);
    EXPECT_EQ(refs[0].first->table_id, child_c_id);
    EXPECT_TRUE(db->catalog()->ListReferencingForeignKeys(unref_id).empty());
  }
}

TEST(HtapIsolationTest, H4NonBlockingCreateIndexStatsAndPerObjectSequences) {
  TempDirGuard dir("h4_nonblocking_catalog");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto setup = db->CreateSession();

  ASSERT_TRUE(
      setup->Execute("CREATE TABLE idx_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      setup->Execute(
               "INSERT INTO idx_t "
               "SELECT g, (g * 31) % 997 FROM generate_series(1, 3000) AS g")
          .ok());
  ASSERT_TRUE(setup->Execute("CREATE TABLE keyless_t (v INT)").ok());
  ASSERT_TRUE(setup->Execute("CREATE SEQUENCE seq_a START 1").ok());
  ASSERT_TRUE(setup->Execute("CREATE SEQUENCE seq_b START 1000").ok());

  const uint32_t keyless_tid =
      db->catalog()->GetTable("public", "keyless_t").value()->table_id;
  const uint32_t seq_a_id =
      db->catalog()->GetSequence("public", "seq_a").value().seq_id;
  const uint32_t seq_b_id =
      db->catalog()->GetSequence("public", "seq_b").value().seq_id;

  // Run `CREATE INDEX`, `ANALYZE`, concurrent `GetTable`, concurrent `_rowid`
  // rollovers (> 3 * 64 chunk rollovers), and independent `NextVal` streams
  // simultaneously across threads.
  std::atomic<bool> failed{false};
  std::atomic<int> meta_reads{0};

  std::thread t_idx([&]() {
    auto s = db->CreateSession();
    if (!s->Execute("CREATE INDEX idx_t_v ON idx_t (v)").ok()) {
      failed.store(true, std::memory_order_release);
    }
  });

  std::thread t_analyze([&]() {
    auto s = db->CreateSession();
    if (!s->Execute("ANALYZE idx_t").ok()) {
      failed.store(true, std::memory_order_release);
    }
  });

  std::thread t_meta([&]() {
    for (int i = 0; i < 200; ++i) {
      if (!db->catalog()->GetTable("public", "keyless_t").ok()) {
        failed.store(true, std::memory_order_release);
        return;
      }
      meta_reads.fetch_add(1, std::memory_order_relaxed);
    }
  });

  std::vector<int64_t> rowids_1;
  std::vector<int64_t> rowids_2;
  std::thread t_r1([&]() {
    for (int i = 0; i < 150; ++i) {
      auto r = db->catalog()->AllocateRowId(keyless_tid);
      if (!r.ok()) {
        failed.store(true, std::memory_order_release);
        return;
      }
      rowids_1.push_back(r.value());
    }
  });
  std::thread t_r2([&]() {
    for (int i = 0; i < 150; ++i) {
      auto r = db->catalog()->AllocateRowId(keyless_tid);
      if (!r.ok()) {
        failed.store(true, std::memory_order_release);
        return;
      }
      rowids_2.push_back(r.value());
    }
  });

  std::vector<int64_t> vals_a;
  std::vector<int64_t> vals_b;
  std::thread t_sa([&]() {
    for (int i = 0; i < 150; ++i) {
      auto r = db->catalog()->NextVal(seq_a_id);
      if (!r.ok()) {
        failed.store(true, std::memory_order_release);
        return;
      }
      vals_a.push_back(r.value());
    }
  });
  std::thread t_sb([&]() {
    for (int i = 0; i < 150; ++i) {
      auto r = db->catalog()->NextVal(seq_b_id);
      if (!r.ok()) {
        failed.store(true, std::memory_order_release);
        return;
      }
      vals_b.push_back(r.value());
    }
  });

  t_idx.join();
  t_analyze.join();
  t_meta.join();
  t_r1.join();
  t_r2.join();
  t_sa.join();
  t_sb.join();

  ASSERT_FALSE(failed.load(std::memory_order_acquire));
  EXPECT_EQ(meta_reads.load(std::memory_order_relaxed), 200);

  // Verify 300 strictly unique `_rowid`s across both threads (`1..300`).
  std::vector<int64_t> all_rowids;
  all_rowids.insert(all_rowids.end(), rowids_1.begin(), rowids_1.end());
  all_rowids.insert(all_rowids.end(), rowids_2.begin(), rowids_2.end());
  std::sort(all_rowids.begin(), all_rowids.end());
  ASSERT_EQ(all_rowids.size(), 300u);
  EXPECT_EQ(all_rowids.front(), 1);
  EXPECT_EQ(all_rowids.back(), 300);
  EXPECT_EQ(std::unique(all_rowids.begin(), all_rowids.end()), all_rowids.end());

  // Verify independent sequences `seq_a` (`1..150`) and `seq_b` (`1000..1149`).
  ASSERT_EQ(vals_a.size(), 150u);
  EXPECT_EQ(vals_a.front(), 1);
  EXPECT_EQ(vals_a.back(), 150);
  ASSERT_EQ(vals_b.size(), 150u);
  EXPECT_EQ(vals_b.front(), 1000);
  EXPECT_EQ(vals_b.back(), 1149);

  // Verify index backfilled accurately.
  auto idx_q = setup->Execute("SELECT COUNT(*) FROM idx_t WHERE v = 31");
  ASSERT_TRUE(idx_q.ok()) << idx_q.status().message();
  EXPECT_GE(idx_q.value()[0].rows[0][0].GetInt8(), 1);
}

TEST(HtapIsolationTest, H4CatalogSequenceAlterDropAndStatsRaceReopenSafety) {
  TempDirGuard dir("h4_race_reopen");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(s->Execute("CREATE SEQUENCE race_seq START 1 MAXVALUE 10000").ok());
    ASSERT_TRUE(s->Execute("CREATE SEQUENCE drop_seq START 1").ok());
    ASSERT_TRUE(s->Execute("CREATE TABLE drop_rid_t (v INT)").ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE trunc_t (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        s->Execute("INSERT INTO trunc_t "
                   "SELECT g, g FROM generate_series(1, 200) AS g")
            .ok());

    const uint32_t race_sid =
        db->catalog()->GetSequence("public", "race_seq").value().seq_id;
    const uint32_t drop_sid =
        db->catalog()->GetSequence("public", "drop_seq").value().seq_id;
    const uint32_t drop_tid =
        db->catalog()->GetTable("public", "drop_rid_t").value()->table_id;

    // 1. Race `NextVal` against `ALTER SEQUENCE ... RESTART WITH 5 MAXVALUE 50`
    //    and `DROP SEQUENCE drop_seq`, plus `AllocateRowId` against
    //    `DROP TABLE drop_rid_t`.
    std::thread t_nv([&]() {
      for (int i = 0; i < 120; ++i) {
        (void)db->catalog()->NextVal(race_sid);
        (void)db->catalog()->NextVal(drop_sid);
        (void)db->catalog()->AllocateRowId(drop_tid);
      }
    });

    std::thread t_ddl([&]() {
      auto sd = db->CreateSession();
      (void)sd->Execute(
          "ALTER SEQUENCE race_seq RESTART WITH 5 MINVALUE 1 MAXVALUE 50");
      (void)sd->Execute("DROP SEQUENCE drop_seq");
      (void)sd->Execute("DROP TABLE drop_rid_t");
    });

    // 2. Race `ANALYZE trunc_t` against `TRUNCATE trunc_t`.
    std::thread t_stat([&]() {
      auto sa = db->CreateSession();
      for (int i = 0; i < 5; ++i) {
        (void)sa->Execute("ANALYZE trunc_t");
      }
    });
    std::thread t_trunc([&]() {
      auto st = db->CreateSession();
      (void)st->Execute("TRUNCATE trunc_t");
    });

    t_nv.join();
    t_ddl.join();
    t_stat.join();
    t_trunc.join();
  }

  // 3. Reopen the database via `Catalog::Load()`: MUST succeed cleanly with
  //    zero out-of-bounds `seq_val` errors and zero resurrected dropped objects!
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_FALSE(db->catalog()->GetSequence("public", "drop_seq").ok());
    EXPECT_FALSE(db->catalog()->GetTable("public", "drop_rid_t").ok());
    ASSERT_TRUE(db->catalog()->GetSequence("public", "race_seq").ok());
    ASSERT_TRUE(db->catalog()->GetTable("public", "trunc_t").ok());
  }
}

TEST(HtapIsolationTest, H4ReviewRegressionsTransactionalSeqBarrierOverlayStatsAndIne) {
  TempDirGuard dir("h4_review_regressions");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    // 1. Transactional `ALTER SEQUENCE` / `DROP SEQUENCE` barrier freeze raced
    //    against concurrent `NextVal`/`SetVal`: never persists out-of-bounds
    //    `seq_val`, never resurrects dropped `seq_val`, and never wedges on
    //    rollback.
    ASSERT_TRUE(
        s->Execute("CREATE SEQUENCE tx_seq START 1 MAXVALUE 10000").ok());
    ASSERT_TRUE(s->Execute("CREATE SEQUENCE tx_drop_seq START 1").ok());
    const uint32_t tx_sid =
        db->catalog()->GetSequence("public", "tx_seq").value().seq_id;
    const uint32_t tx_drop_sid =
        db->catalog()->GetSequence("public", "tx_drop_seq").value().seq_id;

    // Rollback case must cleanly unfreeze barriers if any were staged.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute("ALTER SEQUENCE tx_seq RESTART WITH 5 MAXVALUE 50").ok());
    ASSERT_TRUE(s->Execute("ROLLBACK").ok());
    auto post_rb = db->catalog()->NextVal(tx_sid);
    ASSERT_TRUE(post_rb.ok()) << post_rb.status().message();
    EXPECT_EQ(post_rb.value(), 1);

    std::atomic<bool> stop_workers{false};
    std::thread t_seq_worker([&]() {
      while (!stop_workers.load(std::memory_order_acquire)) {
        (void)db->catalog()->NextVal(tx_sid);
        (void)db->catalog()->NextVal(tx_drop_sid);
      }
    });

    std::thread t_tx_ddl([&]() {
      auto sd = db->CreateSession();
      (void)sd->Execute("BEGIN");
      (void)sd->Execute(
          "ALTER SEQUENCE tx_seq RESTART WITH 10 MINVALUE 1 MAXVALUE 60");
      (void)sd->Execute("DROP SEQUENCE tx_drop_seq");
      (void)sd->Execute("COMMIT");
    });

    t_tx_ddl.join();
    stop_workers.store(true, std::memory_order_release);
    t_seq_worker.join();

    // 2. `ANALYZE` on an uncommitted transactional DDL table MUST fail with
    //    `FEATURE_NOT_SUPPORTED` (`0A000`) and leave committed stats intact
    //    when rolled back.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE stat_ov_t (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        s->Execute("INSERT INTO stat_ov_t "
                   "SELECT g, g FROM generate_series(1, 50) AS g")
            .ok());
    ASSERT_TRUE(s->Execute("ANALYZE stat_ov_t").ok());
    const uint32_t stat_tid =
        db->catalog()->GetTable("public", "stat_ov_t").value()->table_id;
    ASSERT_NE(db->catalog()->GetTableStats(stat_tid), nullptr);
    EXPECT_EQ(db->catalog()->GetTableStats(stat_tid)->row_count, 50u);

    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute("ALTER TABLE stat_ov_t ADD COLUMN extra INT").ok());
    auto bad_an = s->Execute("ANALYZE stat_ov_t");
    ASSERT_FALSE(bad_an.ok());
    EXPECT_EQ(bad_an.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
    ASSERT_TRUE(s->Execute("ROLLBACK").ok());

    ASSERT_NE(db->catalog()->GetTableStats(stat_tid), nullptr);
    EXPECT_EQ(db->catalog()->GetTableStats(stat_tid)->row_count, 50u);

    // 3. Concurrent `CREATE INDEX IF NOT EXISTS` on the same table via two
    //    sessions must cleanly succeed instead of failing with `40001`.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE ine_t (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        s->Execute("INSERT INTO ine_t "
                   "SELECT g, g % 100 FROM generate_series(1, 1500) AS g")
            .ok());

    auto s_ine1 = db->CreateSession();
    auto s_ine2 = db->CreateSession();
    Result<std::vector<QueryResult>> r1 = Status::Ok();
    Result<std::vector<QueryResult>> r2 = Status::Ok();
    std::thread t_ine1([&]() {
      r1 = s_ine1->Execute("CREATE INDEX IF NOT EXISTS idx_ine_v ON ine_t (v)");
    });
    std::thread t_ine2([&]() {
      r2 = s_ine2->Execute("CREATE INDEX IF NOT EXISTS idx_ine_v ON ine_t (v)");
    });
    t_ine1.join();
    t_ine2.join();
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    ASSERT_TRUE(db->catalog()->GetIndex("public", "idx_ine_v").ok());
  }

  // Reopen via `Catalog::Load()`: MUST succeed with zero out-of-bounds
  // `seq_val` errors and zero resurrected `tx_drop_seq`.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_FALSE(db->catalog()->GetSequence("public", "tx_drop_seq").ok());
    auto seq_res = db->catalog()->GetSequence("public", "tx_seq");
    ASSERT_TRUE(seq_res.ok()) << seq_res.status().message();
    EXPECT_EQ(seq_res.value().max_value, 60);
  }
}

// =============================================================================
// Cache-Isolation Closure Tests: IndexScan, MultiIndexScan, DDL, FK, AQE-2
// =============================================================================

TEST(CacheIsolationClosure, WideAndParallelIndexScanBypassBlockCache) {
  TempDirGuard dir("cache_closure_idx");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.block_cache_bytes = 1ULL * 1024ULL * 1024ULL;  // 1 MiB tight LRU cache
  cfg.rocksdb_write_buffer_bytes = 8ULL * 1024ULL * 1024ULL;
  cfg.olap_max_cores = 4;
  cfg.max_parallel_workers_per_gather = 4;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto* eng = db->engine();
  auto sess = db->CreateSession();

  // Disable auto-compaction on cf_data & cf_index so flushing two batches
  // preserves 2+ SST files for multi-SST parallel IndexScan range morsels.
  auto* raw_db = RocksEngineTestAccess::Db(eng);
  ASSERT_TRUE(raw_db
                  ->SetOptions(RocksEngineTestAccess::CfData(eng),
                               {{"disable_auto_compactions", "true"}})
                  .ok());
  ASSERT_TRUE(raw_db
                  ->SetOptions(RocksEngineTestAccess::CfIndex(eng),
                               {{"disable_auto_compactions", "true"}})
                  .ok());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE hot_oltp (id INT PRIMARY KEY, payload TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO hot_oltp "
                      "SELECT g, REPEAT('h', 512) "
                      "FROM generate_series(1, 40) AS g")
                  .ok());

  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE cold_t ("
                      "id INT PRIMARY KEY, k INT NOT NULL, pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_cold_k ON cold_t (k)").ok());

  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  auto flush_data_and_idx = [&]() {
    ASSERT_TRUE(
        raw_db->Flush(flush_opts, RocksEngineTestAccess::CfData(eng)).ok());
    ASSERT_TRUE(
        raw_db->Flush(flush_opts, RocksEngineTestAccess::CfIndex(eng)).ok());
  };

  // Insert 5,000 rows across 2 flushed batches (~3.2 MiB uncompressed > 1 MiB).
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO cold_t "
                      "SELECT g, g, REPEAT(CAST(g AS TEXT) || 'c', 120) "
                      "FROM generate_series(1, 2500) AS g")
                  .ok());
  flush_data_and_idx();
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO cold_t "
                      "SELECT g, g, REPEAT(CAST(g AS TEXT) || 'c', 120) "
                      "FROM generate_series(2501, 5000) AS g")
                  .ok());
  flush_data_and_idx();

  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE bka_outer (id INT PRIMARY KEY, fk INT)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO bka_outer "
                      "SELECT g, ((g - 1) % 5000) + 1 "
                      "FROM generate_series(1, 1500) AS g")
                  .ok());
  flush_data_and_idx();

  ASSERT_TRUE(sess->Execute("ANALYZE hot_oltp").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE cold_t").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE bka_outer").ok());

  // Warm `hot_oltp` in the 1 MiB BlockCache and verify 0 misses on re-probe.
  for (int id = 1; id <= 40; ++id) {
    auto r = sess->Execute("SELECT payload FROM hot_oltp WHERE id = " +
                           std::to_string(id));
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value()[0].rows.size(), 1u);
  }
  {
    const std::string warm_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 20, 30, 40)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(warm_exp.find("cache_miss=0 "), std::string::npos) << warm_exp;
  }

  const uint64_t usage_baseline = eng->GetStorageStats().block_cache_usage_bytes;
  ASSERT_LT(usage_baseline, 512ULL * 1024ULL);

  auto verify_hot_still_cached = [&](std::string_view label) {
    const std::string after_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 20, 30, 40)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(after_exp.find("cache_miss=0 "), std::string::npos)
        << label << ":\n" << after_exp;
    const uint64_t usage_now = eng->GetStorageStats().block_cache_usage_bytes;
    EXPECT_LE(usage_now, usage_baseline + 256ULL * 1024ULL)
        << label << " usage_now=" << usage_now
        << " usage_baseline=" << usage_baseline;
  };

  // 1. Serial covering wide IndexScan (`estimated_rows >= 1000`).
  ASSERT_TRUE(sess->Execute("SET enable_seqscan = off").ok());
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    const std::string sql =
        "SELECT SUM(k) FROM cold_t WHERE k >= 1 AND k <= 5000";
    const std::string plan = ExplainText(sess.get(), sql, /*analyze=*/false);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 12502500);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    verify_hot_still_cached("serial covering wide IndexScan");
  }

  // 2. Serial non-covering wide IndexScan (`ScanRange` + `MultiGet`).
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    const uint64_t mgets_before =
        RocksEngineTestAccess::BypassCacheMultiGetCalls(eng);
    const std::string sql =
        "SELECT COUNT(*), SUM(LENGTH(pad)) FROM cold_t "
        "WHERE k >= 1 AND k <= 5000";
    const std::string plan = ExplainText(sess.get(), sql, /*analyze=*/false);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 5000);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheMultiGetCalls(eng),
              mgets_before);
    verify_hot_still_cached("serial non-covering wide IndexScan");
  }

  // 3. Parallel wide IndexScan (`RANGE_MORSELS` via `ScanRangeNoSsi` + `MultiGet`).
  ASSERT_TRUE(sess->Execute("RESET max_parallel_workers_per_gather").ok());
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    const uint64_t mgets_before =
        RocksEngineTestAccess::BypassCacheMultiGetCalls(eng);
    const std::string sql =
        "SELECT COUNT(*), SUM(LENGTH(pad)) FROM cold_t "
        "WHERE k >= 1 AND k <= 5000";
    const std::string exp = ExplainText(sess.get(), sql, /*analyze=*/true);
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
    EXPECT_NE(exp.find("workers="), std::string::npos) << exp;
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheMultiGetCalls(eng),
              mgets_before);
    verify_hot_still_cached("parallel non-covering wide IndexScan");
  }

  // 4. Parallel `IN` point lookup (`300 >= 256` keys -> `is_parallel = true`
  //    even though `estimated_rows < 1000`!).
  {
    std::string in_list;
    for (int i = 1; i <= 300; ++i) {
      if (i > 1) {
        in_list += ", ";
      }
      in_list += std::to_string(i * 15);
    }
    const std::string sql =
        "SELECT COUNT(*), SUM(LENGTH(pad)) FROM cold_t WHERE id IN (" +
        in_list + ")";
    const uint64_t mgets_before =
        RocksEngineTestAccess::BypassCacheMultiGetCalls(eng);
    const std::string exp = ExplainText(sess.get(), sql, /*analyze=*/true);
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
    EXPECT_NE(exp.find("workers="), std::string::npos) << exp;
    EXPECT_GT(RocksEngineTestAccess::BypassCacheMultiGetCalls(eng),
              mgets_before);
    verify_hot_still_cached("parallel IN point MultiGet");
  }

  // 5. Cold BKA INLJ (`MultiGet` over 1,500 outer rows joining `cold_t` by PK).
  ASSERT_TRUE(sess->Execute("SET enable_hashjoin = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(LENGTH(c.pad)) "
        "FROM bka_outer o JOIN cold_t c ON o.fk = c.id";
    const std::string plan = ExplainText(sess.get(), sql, /*analyze=*/false);
    EXPECT_NE(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;

    const uint64_t mgets_before =
        RocksEngineTestAccess::BypassCacheMultiGetCalls(eng);
    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 1500);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheMultiGetCalls(eng),
              mgets_before);
    verify_hot_still_cached("cold BKA MultiGet");
  }
  ASSERT_TRUE(sess->Execute("RESET enable_mergejoin").ok());
  ASSERT_TRUE(sess->Execute("RESET enable_hashjoin").ok());
  ASSERT_TRUE(sess->Execute("RESET enable_seqscan").ok());

  // 6. Hot single-row OLTP point lookup must NOT bypass BlockCache.
  {
    const uint64_t gets_before =
        RocksEngineTestAccess::BypassCacheGetCalls(eng);
    const uint64_t mgets_before =
        RocksEngineTestAccess::BypassCacheMultiGetCalls(eng);
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    auto r = sess->Execute("SELECT pad FROM cold_t WHERE id = 42");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value()[0].rows.size(), 1u);
    EXPECT_EQ(RocksEngineTestAccess::BypassCacheGetCalls(eng), gets_before);
    EXPECT_EQ(RocksEngineTestAccess::BypassCacheMultiGetCalls(eng),
              mgets_before);
    EXPECT_EQ(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
  }

  // 7. Direct `Transaction::Get(..., kOlapScanReadOptions)` propagates
  //    `fill_cache = false` to `RocksEngine::GetAtTimestamp`.
  {
    auto rtxn = db->txn_manager()->Begin();
    const std::vector<Value> cold_pk_vals = {Value::MakeInt4(100)};
    const std::string cold_pk = KeyCodec::EncodeTableLogicalKey(
        db->catalog()->GetTable("public", "cold_t").value()->table_id,
        cold_pk_vals);
    const uint64_t gets_before =
        RocksEngineTestAccess::BypassCacheGetCalls(eng);
    auto g_res = rtxn->Get(cold_pk, kOlapScanReadOptions);
    ASSERT_TRUE(g_res.ok()) << g_res.status().message();
    EXPECT_TRUE(g_res.value().has_value());
    EXPECT_EQ(RocksEngineTestAccess::BypassCacheGetCalls(eng), gets_before + 1);
    db->txn_manager()->Abort(rtxn.get());
    verify_hot_still_cached("Transaction::Get with kOlapScanReadOptions");
  }
}

TEST(CacheIsolationClosure, MultiIndexScanDdlFkAndAqe2BypassBlockCache) {
  TempDirGuard dir("cache_closure_misc");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.block_cache_bytes = 1ULL * 1024ULL * 1024ULL;  // 1 MiB tight LRU cache
  cfg.rocksdb_write_buffer_bytes = 8ULL * 1024ULL * 1024ULL;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto* eng = db->engine();
  auto* raw_db = RocksEngineTestAccess::Db(eng);
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE hot_oltp (id INT PRIMARY KEY, payload TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO hot_oltp "
                      "SELECT g, REPEAT('h', 512) "
                      "FROM generate_series(1, 40) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE hot_oltp").ok());

  // 1. MultiIndexScan table (5,000 rows, two secondary indexes -> BITMAP_OR).
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE mi_t ("
                      "id INT PRIMARY KEY, a INT NOT NULL, b INT NOT NULL, "
                      "pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_mi_a ON mi_t (a)").ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_mi_b ON mi_t (b)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO mi_t "
                      "SELECT g, g % 4, g % 4, "
                      "       REPEAT(CAST(g AS TEXT) || 'm', 110) "
                      "FROM generate_series(1, 5000) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE mi_t").ok());

  // 2. DDL target table (`ALTER TABLE ADD UNIQUE` + `TRUNCATE`).
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE ddl_t ("
                      "id INT PRIMARY KEY, u INT NOT NULL, pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_ddl_u ON ddl_t (u)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO ddl_t "
                      "SELECT g, g, REPEAT(CAST(g AS TEXT) || 'd', 110) "
                      "FROM generate_series(1, 3000) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE ddl_t").ok());

  // 3. FK tables: unindexed child vs indexed child.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE fk_parent_unidx (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE fk_child_unidx ("
                      "cid INT PRIMARY KEY, "
                      "pid INT REFERENCES fk_parent_unidx(id) ON DELETE CASCADE, "
                      "pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO fk_parent_unidx VALUES (1), (2)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO fk_child_unidx "
                      "SELECT g, 2, REPEAT(CAST(g AS TEXT) || 'f', 110) "
                      "FROM generate_series(1, 3000) AS g")
                  .ok());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE fk_parent_idx (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE fk_child_idx ("
                      "cid INT PRIMARY KEY, "
                      "pid INT REFERENCES fk_parent_idx(id) ON DELETE CASCADE, "
                      "pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_fk_child_pid ON fk_child_idx (pid)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO fk_parent_idx VALUES (1), (2)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO fk_child_idx "
                      "SELECT g, 2, REPEAT(CAST(g AS TEXT) || 'f', 110) "
                      "FROM generate_series(1, 3000) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE fk_parent_unidx").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE fk_parent_idx").ok());

  // 4. AQE-2 tables: tiny analyzed outer (1 row) -> grown to 2,500 rows
  //    without re-ANALYZE so `inlj_plan_node_->estimated_rows < 1000`, joining
  //    a 2,000-row inner table (`aqe_inner`, ~1.3 MiB > 1 MiB BlockCache).
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE aqe_outer (id INT PRIMARY KEY, k INT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE aqe_inner ("
                      "k INT PRIMARY KEY, payload TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO aqe_outer VALUES (1, 1)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO aqe_inner "
                      "SELECT g, REPEAT(CAST(g AS TEXT) || 'a', 130) "
                      "FROM generate_series(1, 2000) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE aqe_outer").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE aqe_inner").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO aqe_outer "
                      "SELECT g, ((g - 1) % 2000) + 1 "
                      "FROM generate_series(2, 2500) AS g")
                  .ok());
  db->catalog()->ResetTableMutations(
      db->catalog()->GetTable("public", "aqe_outer").value()->table_id);

  // Flush all CFs to SSTs so reads exercise RocksDB BlockCache.
  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  ASSERT_TRUE(
      raw_db->Flush(flush_opts, RocksEngineTestAccess::CfData(eng)).ok());
  ASSERT_TRUE(
      raw_db->Flush(flush_opts, RocksEngineTestAccess::CfIndex(eng)).ok());

  // Warm `hot_oltp` and verify 0 cache misses.
  for (int id = 1; id <= 40; ++id) {
    auto r = sess->Execute("SELECT payload FROM hot_oltp WHERE id = " +
                           std::to_string(id));
    ASSERT_TRUE(r.ok()) << r.status().message();
  }
  {
    const std::string warm_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 20, 30, 40)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(warm_exp.find("cache_miss=0 "), std::string::npos) << warm_exp;
  }

  auto verify_hot_still_cached = [&](std::string_view label) {
    const std::string after_exp = ExplainText(
        sess.get(),
        "SELECT id, payload FROM hot_oltp WHERE id IN (1, 10, 20, 30, 40)",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(after_exp.find("cache_miss=0 "), std::string::npos)
        << label << ":\n" << after_exp;
  };

  // A. MultiIndexScan (`BITMAP_OR` over `a = 1 OR b = 2`, ~2500 rows >= 1000).
  ASSERT_TRUE(sess->Execute("SET enable_seqscan = off").ok());
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(LENGTH(pad)) FROM mi_t WHERE a = 1 OR b = 2";
    const std::string plan = ExplainText(sess.get(), sql, /*analyze=*/false);
    EXPECT_NE(plan.find("MultiIndexScan"), std::string::npos) << plan;

    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    const uint64_t mgets_before =
        RocksEngineTestAccess::BypassCacheMultiGetCalls(eng);
    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 2500);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheMultiGetCalls(eng),
              mgets_before);
    verify_hot_still_cached("MultiIndexScan");
  }
  ASSERT_TRUE(sess->Execute("RESET enable_seqscan").ok());

  // B. DDL scans: `ALTER TABLE ADD UNIQUE` bypasses block cache while O(1)
  //    `TRUNCATE` swaps `storage_id` metadata with zero table/index scans.
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    ASSERT_TRUE(
        sess->Execute("ALTER TABLE ddl_t ADD CONSTRAINT uq_ddl_u UNIQUE (u)")
            .ok());
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    verify_hot_still_cached("ALTER TABLE ADD UNIQUE");
  }
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    ASSERT_TRUE(sess->Execute("TRUNCATE ddl_t").ok());
    EXPECT_EQ(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    verify_hot_still_cached("TRUNCATE");
  }

  // C. FkEnforcer: unindexed child full-table scan bypasses cache, whereas
  //    indexed FK prefix probe keeps `fill_cache = true`.
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    ASSERT_TRUE(
        sess->Execute("DELETE FROM fk_parent_unidx WHERE id = 1").ok());
    EXPECT_GE(RocksEngineTestAccess::BypassCacheIteratorCalls(eng) -
                  iters_before,
              1u);
    verify_hot_still_cached("FkEnforcer unindexed child delete scan");
  }
  {
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    ASSERT_TRUE(sess->Execute("DELETE FROM fk_parent_idx WHERE id = 1").ok());
    EXPECT_EQ(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
  }

  // D. AQE-2 fallback inner scan (`inlj_plan_node_->estimated_rows < 1000`,
  //    switched to `HashJoin` built via `PhysicalSeqScan`).
  ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_aqe = on").ok());
  {
    const std::string sql =
        "WITH o AS MATERIALIZED (SELECT id, k FROM aqe_outer) "
        "SELECT COUNT(*), SUM(LENGTH(i.payload)) "
        "FROM o JOIN aqe_inner i ON o.k = i.k";
    const uint64_t iters_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    const std::string exp = ExplainText(sess.get(), sql, /*analyze=*/true);
    EXPECT_NE(exp.find("aqe=[inlj-to-hashjoin]"), std::string::npos) << exp;
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              iters_before);
    verify_hot_still_cached("AQE-2 fallback inner scan");
  }
  ASSERT_TRUE(sess->Execute("RESET enable_mergejoin").ok());
}

TEST(RuntimeDemotionTest,
     ParallelSeqScanRespectsMidScanAndUpstreamDemotionCacheBypass) {
  TempDirGuard dir("runtime_demotion_parallel_seqscan");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.block_cache_bytes = 2ULL * 1024ULL * 1024ULL;
  cfg.max_query_memory_bytes = 32ULL * 1024ULL * 1024ULL;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 2;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto* eng = db->engine();
  auto* raw_db = RocksEngineTestAccess::Db(eng);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());

  // Seed a tiny analyzed table (`estimated_rows = 20 < 1000` so `PhysicalSeqScan`
  // initializes `read_opts_ = kOltpScanReadOptions` with `fill_cache = true`),
  // then grow it to 12,020 rows without re-`ANALYZE` across flushed SSTs.
  ASSERT_TRUE(sess->Execute(
                      "CREATE TABLE par_stale ("
                      "id INT PRIMARY KEY, grp INT, pad TEXT)")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO par_stale "
                      "SELECT g, g % 10, REPEAT('p', 220) "
                      "FROM generate_series(1, 20) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE par_stale").ok());

  rocksdb::FlushOptions flush_opts;
  flush_opts.wait = true;
  for (int batch = 0; batch < 4; ++batch) {
    const int lo = 21 + batch * 3000;
    const int hi = lo + 2999;
    ASSERT_TRUE(sess->Execute(
                        "INSERT INTO par_stale "
                        "SELECT g, g % 10, REPEAT('p', 220) "
                        "FROM generate_series(" +
                        std::to_string(lo) + ", " + std::to_string(hi) +
                        ") AS g")
                    .ok());
    ASSERT_TRUE(
        raw_db->Flush(flush_opts, RocksEngineTestAccess::CfData(eng)).ok());
  }

  // 1. Mid-scan demotion during parallel `SeqScan`: starts at `L0_OLTP` with
  //    `fill_cache = true` (due to stale `estimated_rows = 20`), crosses 4,096
  //    rows mid-scan, demotes `L0 -> L1`, and switches parallel iterators to
  //    `fill_cache = false` (Mode A and/or Mode B).
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(LENGTH(pad)) FROM par_stale";
    const auto sched_before = db->scheduler()->GetStats();
    const uint64_t bypass_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);

    const std::string exp = ExplainText(sess.get(), sql, /*analyze=*/true);
    EXPECT_NE(exp.find("workers="), std::string::npos) << exp;

    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 12020);
    EXPECT_EQ(res.value()[0].rows[0][1].GetInt8(), 12020LL * 220LL);

    EXPECT_GT(db->scheduler()->GetStats().demotions_l0_to_l1,
              sched_before.demotions_l0_to_l1);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              bypass_before);
  }

  // 2. Upstream pipeline already demoted BEFORE `CreateGlobalState` opens
  //    parallel `SeqScan`: even though `par_stale` still has `estimated_rows =
  //    20`, `CreateGlobalState` immediately sees `IsWorkloadDemoted() == true`
  //    and opens every Mode A / Mode B iterator with `fill_cache = false`.
  {
    const std::string sql =
        "WITH upstream AS MATERIALIZED ("
        "  SELECT g FROM generate_series(1, 5000) AS g"
        ") "
        "SELECT COUNT(*) FROM par_stale "
        "WHERE grp < (SELECT COUNT(*) FROM upstream)";
    const uint64_t bypass_before =
        RocksEngineTestAccess::BypassCacheIteratorCalls(eng);
    const std::string exp = ExplainText(sess.get(), sql, /*analyze=*/true);
    EXPECT_NE(exp.find("workers="), std::string::npos) << exp;

    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt8(), 12020);
    EXPECT_GT(RocksEngineTestAccess::BypassCacheIteratorCalls(eng),
              bypass_before);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(RuntimeDemotionTest,
     HighFanoutNestedLoopJoinDemotesAndReparentsMemoryViaResumeCheckpoint) {
  TempDirGuard dir("runtime_demotion_nlj_fanout");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.max_query_memory_bytes = 32ULL * 1024ULL * 1024ULL;
  cfg.worker_threads = 4;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Two tiny 100-row analyzed tables: neither input (nor their sum = 200 rows)
  // comes anywhere near the 4,096-row demotion threshold, while their cross
  // product emits 10,000 rows through `NestedLoopJoin` `HAVE_MORE_OUTPUT`
  // resumes in `PipelineDriver::StepChunk`.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nlj_a (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nlj_b (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO nlj_a "
                      "SELECT g, g FROM generate_series(1, 100) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO nlj_b "
                      "SELECT g, g FROM generate_series(1, 100) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE nlj_a").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE nlj_b").ok());

  const std::string sql =
      "SELECT a.id, b.id FROM nlj_a a CROSS JOIN nlj_b b";
  const std::string plan = ExplainText(sess.get(), sql, /*analyze=*/false);
  EXPECT_NE(plan.find("NestedLoopJoin"), std::string::npos) << plan;

  const auto before = db->scheduler()->GetStats();
  ASSERT_TRUE(sess->Parse("p_nlj", sql, {}).ok());
  ASSERT_TRUE(sess->BindText("portal_nlj", "p_nlj", {}).ok());

  auto fetch_page = [&](uint32_t page_limit, bool first_call,
                        uint64_t* out_rows, bool* out_suspended) -> Status {
    uint64_t fetched = 0;
    bool is_first = first_call;
    while (true) {
      wire_detail::PgWireBatchSink sink;
      auto b = sess->ExecutePortalBatch("portal_nlj", page_limit, is_first,
                                        &fetched, sink);
      if (!b.ok()) {
        return b.status();
      }
      is_first = false;
      if (b.value().finished || b.value().suspended) {
        *out_rows = fetched;
        *out_suspended = b.value().suspended;
        return Status::Ok();
      }
    }
  };

  // First 500 output rows remain in `L0_OLTP`.
  uint64_t total_rows = 0;
  {
    uint64_t fetched = 0;
    bool suspended = false;
    Status st = fetch_page(/*page_limit=*/500, /*first_call=*/true, &fetched,
                           &suspended);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_TRUE(suspended);
    EXPECT_EQ(fetched, 500u);
    total_rows += fetched;
    EXPECT_EQ(sess->PortalWorkloadTier("portal_nlj"), WorkloadTier::L0_OLTP);
  }

  // Next 5,000 output rows traverse `HAVE_MORE_OUTPUT` fan-out resumes past
  // 4,096 rows -> MUST demote `L0_OLTP -> L1_INTERACTIVE` and reparent query
  // memory out of `OLTP_SHIELDED` (`OltpShieldedBytes() == 0`).
  {
    uint64_t fetched = 0;
    bool suspended = false;
    Status st = fetch_page(/*page_limit=*/5000, /*first_call=*/false, &fetched,
                           &suspended);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_TRUE(suspended);
    EXPECT_EQ(fetched, 5000u);
    total_rows += fetched;
    EXPECT_GE(sess->PortalWorkloadTier("portal_nlj"),
              WorkloadTier::L1_INTERACTIVE);
    EXPECT_EQ(db->memory_pool()->OltpShieldedBytes(), 0u);
    EXPECT_GT(db->scheduler()->GetStats().demotions_l0_to_l1,
              before.demotions_l0_to_l1);
  }

  // Drain the remaining 4,500 rows to exact EOF.
  {
    uint64_t fetched = 0;
    bool suspended = false;
    Status st = fetch_page(/*page_limit=*/0, /*first_call=*/false, &fetched,
                           &suspended);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_FALSE(suspended);
    total_rows += fetched;
  }
  EXPECT_EQ(total_rows, 10000u);

  ASSERT_TRUE(sess->ClosePortal("portal_nlj").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
