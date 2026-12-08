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
//   - H3: `OlapAdmissionGate` concurrency cap, bounded waiter queue (`53300`),
//     `ScopedBlockingWait` coverage, nested subquery/CTE re-entrancy safety,
//     `PortalSuspended` burst release, `LIMIT` classification, and OLTP
//     responsiveness under an OLAP storm.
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
#include "common/blocking_wait_scope.hpp"
#include "common/config.hpp"
#include "common/session_activity.hpp"
#include "execution/olap_admission_gate.hpp"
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
        "--max-concurrent-olap-queries=3",
    };
    DbConfig cfg;
    const CliParseResult parsed = ParseServerConfig(5, argv, &cfg);
    ASSERT_EQ(parsed.status, CliParseStatus::OK) << parsed.message;
    EXPECT_EQ(cfg.block_cache_bytes, 16777216ULL);
    EXPECT_EQ(cfg.rocksdb_write_buffer_bytes, 33554432ULL);
    EXPECT_EQ(cfg.rocksdb_max_background_jobs, 4u);
    EXPECT_EQ(cfg.max_concurrent_olap_queries, 3u);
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
    ScopedEnvVar bad_olap("ROCKSQL_MAX_CONCURRENT_OLAP_QUERIES", "99999");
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
// H3: OlapAdmissionGate Concurrency, Waiter Cap, Cancel, Re-Entrancy & Portals
// =============================================================================

TEST(HtapIsolationTest, H3OlapAdmissionGateBoundsQueueCancelAndReentrancy) {
  OlapAdmissionGate gate(/*max_concurrent=*/1, /*max_queued_waiters=*/2);
  EXPECT_EQ(gate.waiting_count(), 0u);

  // 1. Acquire slot 1 on coordinator thread; verify both same-thread nested
  //    re-entry AND cross-thread `ExecContext::olap_slot_acquired` propagation
  //    return a no-op guard with zero deadlock.
  ExecContext outer_ctx;
  auto g1_res = gate.Acquire(&outer_ctx);
  ASSERT_TRUE(g1_res.ok()) << g1_res.status().message();
  EXPECT_TRUE(g1_res.value().holds_slot());
  EXPECT_TRUE(outer_ctx.state.olap_slot_acquired);
  EXPECT_EQ(gate.active_count(), 1u);

  {
    auto nested_same = gate.Acquire(&outer_ctx);
    ASSERT_TRUE(nested_same.ok());
    EXPECT_FALSE(nested_same.value().holds_slot());
    EXPECT_EQ(gate.active_count(), 1u);
  }

  {
    std::atomic<bool> helper_ok{false};
    std::thread helper([&]() {
      auto nested_worker = gate.Acquire(&outer_ctx);
      helper_ok.store(nested_worker.ok() && !nested_worker.value().holds_slot(),
                      std::memory_order_release);
    });
    helper.join();
    EXPECT_TRUE(helper_ok.load(std::memory_order_acquire));
  }

  // 2. Spawn 2 waiters (saturating `max_queued_waiters == 2`) with blocking
  //    wait hooks installed so we also verify `ScopedBlockingWait` fires.
  struct HookCounters {
    std::atomic<int> enters{0};
    std::atomic<int> exits{0};
  } counters;

  BlockingWaitHooks hooks{
      .on_enter =
          [](void* ctx) noexcept {
            static_cast<HookCounters*>(ctx)->enters.fetch_add(
                1, std::memory_order_acq_rel);
          },
      .on_exit =
          [](void* ctx) noexcept {
            static_cast<HookCounters*>(ctx)->exits.fetch_add(
                1, std::memory_order_acq_rel);
          },
      .ctx = &counters,
  };

  SessionActivity cancel_act(101, 1);
  cancel_act.BeginStatementExecution(/*statement_timeout_ms=*/0);
  ExecContext cancel_ctx;
  cancel_ctx.services.activity = &cancel_act;

  std::atomic<bool> w1_done{false};
  Status w1_status = Status::Ok();
  std::thread w1([&]() {
    ScopedBlockingWaitHooks install(hooks);
    auto res = gate.Acquire(&cancel_ctx);
    w1_status = res.ok() ? Status::Ok() : res.status();
    w1_done.store(true, std::memory_order_release);
  });

  std::atomic<bool> w2_acquired{false};
  std::thread w2([&]() {
    ScopedBlockingWaitHooks install(hooks);
    ExecContext ctx2;
    auto res = gate.Acquire(&ctx2);
    if (res.ok() && res.value().holds_slot()) {
      w2_acquired.store(true, std::memory_order_release);
    }
  });

  // Wait until both waiters have entered `ScopedBlockingWait`.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (counters.enters.load(std::memory_order_acquire) < 2 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_GE(counters.enters.load(std::memory_order_acquire), 2);
  EXPECT_EQ(gate.waiting_count(), 2u);

  // 3. A 3rd waiter exceeds `max_queued_waiters == 2` and fails immediately
  //    with PostgreSQL `53300` (`TOO_MANY_CONNECTIONS`) on a fresh thread.
  {
    Status overflow_st = Status::Ok();
    std::thread overflow([&]() {
      ExecContext ctx3;
      auto res = gate.Acquire(&ctx3);
      overflow_st = res.ok() ? Status::Ok() : res.status();
    });
    overflow.join();
    ASSERT_FALSE(overflow_st.ok());
    EXPECT_EQ(overflow_st.sql_state(), SqlState::TOO_MANY_CONNECTIONS);
    EXPECT_GE(gate.total_rejected(), 1u);
  }

  // 4. Cancel waiter 1: must wake within 10ms slice and exit with `57014`.
  cancel_act.RequestCancel();
  w1.join();
  EXPECT_TRUE(w1_done.load(std::memory_order_acquire));
  EXPECT_EQ(w1_status.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_EQ(gate.waiting_count(), 1u);

  // 5. Release slot 1: waiter 2 wakes up, acquires and releases cleanly, and
  //    every `on_enter` matches its `on_exit`.
  g1_res.value().Release();
  w2.join();
  EXPECT_TRUE(w2_acquired.load(std::memory_order_acquire));
  EXPECT_EQ(gate.active_count(), 0u);
  EXPECT_EQ(gate.waiting_count(), 0u);
  EXPECT_FALSE(outer_ctx.state.olap_slot_acquired);
  EXPECT_EQ(counters.enters.load(std::memory_order_acquire),
            counters.exits.load(std::memory_order_acquire));

  // 6. Verify proportional DOP cap scaling.
  {
    OlapAdmissionGate multi_gate(/*max_concurrent=*/4, /*max_queued_waiters=*/8);
    EXPECT_EQ(multi_gate.RecommendedWorkerCap(8), 8u);
    ExecContext c_a;
    ExecContext c_b;
    auto ga = multi_gate.Acquire(&c_a);
    ASSERT_TRUE(ga.ok());
    std::atomic<uint32_t> cap_at_two{0};
    std::thread t_b([&]() {
      auto gb = multi_gate.Acquire(&c_b);
      if (gb.ok()) {
        cap_at_two.store(multi_gate.RecommendedWorkerCap(8),
                         std::memory_order_release);
      }
    });
    t_b.join();
    EXPECT_EQ(cap_at_two.load(std::memory_order_acquire), 4u);
  }

  // 7. Verify `ResourceSchedulerSnapshot::olap_waiting_count` mirrors live
  //    `OlapAdmissionGate::waiting_count()` while a query waits and resets to 0.
  {
    DbConfig sched_cfg;
    sched_cfg.worker_threads = 2;
    sched_cfg.max_worker_threads = 4;
    sched_cfg.parallel_query_threads = 2;
    sched_cfg.max_concurrent_olap_queries = 1;
    sched_cfg.gc_interval_ms = 0;
    sched_cfg.auto_analyze_interval_ms = 0;

    const ConcurrencyPolicy policy = ConcurrencyPolicy::Resolve(sched_cfg, 4);
    ResourceScheduler scheduler(sched_cfg, policy);
    ASSERT_NE(scheduler.olap_gate(), nullptr);
    EXPECT_EQ(scheduler.GetSnapshot().olap_waiting_count, 0u);

    ExecContext holder_ctx;
    auto holder = scheduler.olap_gate()->Acquire(&holder_ctx);
    ASSERT_TRUE(holder.ok()) << holder.status().message();
    EXPECT_EQ(scheduler.olap_gate()->active_count(), 1u);

    std::atomic<bool> waiter_done{false};
    std::thread waiter([&]() {
      ExecContext waiter_ctx;
      auto g = scheduler.olap_gate()->Acquire(&waiter_ctx);
      waiter_done.store(g.ok() && g.value().holds_slot(),
                        std::memory_order_release);
    });

    const auto wait_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (scheduler.olap_gate()->waiting_count() < 1u &&
           std::chrono::steady_clock::now() < wait_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(scheduler.olap_gate()->waiting_count(), 1u);
    const ResourceSchedulerSnapshot waiting_snap = scheduler.GetSnapshot();
    EXPECT_EQ(waiting_snap.olap_active_count, 1u);
    EXPECT_EQ(waiting_snap.olap_waiting_count, 1u);

    holder.value().Release();
    waiter.join();
    EXPECT_TRUE(waiter_done.load(std::memory_order_acquire));
    const ResourceSchedulerSnapshot idle_snap = scheduler.GetSnapshot();
    EXPECT_EQ(idle_snap.olap_active_count, 0u);
    EXPECT_EQ(idle_snap.olap_waiting_count, 0u);
  }
}

TEST(HtapIsolationTest, H3OlapNestedSubqueryLimitAndPortalSuspendedBurstRelease) {
  TempDirGuard dir("h3_olap_exec");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_concurrent_olap_queries = 1;  // Strict single-slot stress test

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_NE(db->olap_gate(), nullptr);
  EXPECT_EQ(db->olap_gate()->max_concurrent(), 1u);

  ASSERT_TRUE(
      s1->Execute(
            "CREATE TABLE big_t (id INT PRIMARY KEY, grp INT, v INT)")
          .ok());
  ASSERT_TRUE(
      s1->Execute(
            "INSERT INTO big_t "
            "SELECT g, g % 20, g * 2 FROM generate_series(1, 5000) AS g")
          .ok());
  ASSERT_TRUE(s1->Execute("ANALYZE big_t").ok());

  const uint64_t admitted_before_limit = db->olap_gate()->total_admitted();

  // 1. Small unfiltered `LIMIT 5` and PK point lookup must NOT be classified
  //    as Heavy OLAP (zero `OlapAdmissionGate` acquisitions).
  {
    auto lim = s1->Execute("SELECT id, grp FROM big_t LIMIT 5");
    ASSERT_TRUE(lim.ok()) << lim.status().message();
    ASSERT_EQ(lim.value()[0].rows.size(), 5u);

    auto pt = s1->Execute("SELECT v FROM big_t WHERE id = 42");
    ASSERT_TRUE(pt.ok()) << pt.status().message();
    ASSERT_EQ(pt.value()[0].rows.size(), 1u);

    EXPECT_EQ(db->olap_gate()->total_admitted(), admitted_before_limit);
  }

  // 2. Heavy OLAP query with nested CTE + uncorrelated subquery MUST NOT
  //    self-deadlock when `max_concurrent_olap_queries == 1`.
  {
    auto nested_res = s1->Execute(
        "WITH big_cte AS (SELECT id, grp, v FROM big_t) "
        "SELECT COUNT(*) FROM big_cte "
        "WHERE grp IN (SELECT DISTINCT grp FROM big_t WHERE grp < 5)");
    ASSERT_TRUE(nested_res.ok()) << nested_res.status().message();
    ASSERT_EQ(nested_res.value()[0].rows.size(), 1u);
    EXPECT_EQ(nested_res.value()[0].rows[0][0].GetInt8(), 1250);
    EXPECT_GT(db->olap_gate()->total_admitted(), admitted_before_limit);
    EXPECT_EQ(db->olap_gate()->active_count(), 0u);
  }

  // 3. Extended Query `PortalSuspended` (`max_rows = 5`) on a Heavy OLAP query
  //    MUST release its `OlapAdmissionGate` slot before returning `suspended`,
  //    allowing `s2` to execute another Heavy OLAP query immediately without
  //    deadlocking even with `max_concurrent_olap_queries == 1`.
  {
    ASSERT_TRUE(s1->Parse("p_olap", "SELECT id, grp, v FROM big_t", {}).ok());
    ASSERT_TRUE(s1->BindText("portal_olap", "p_olap", {}).ok());

    uint64_t fetched = 0;
    wire_detail::PgWireBatchSink sink1;
    auto batch1 = s1->ExecutePortalBatch("portal_olap", /*max_rows=*/5,
                                         /*is_first_batch=*/true, &fetched,
                                         sink1);
    ASSERT_TRUE(batch1.ok()) << batch1.status().message();
    EXPECT_TRUE(batch1.value().suspended);
    EXPECT_EQ(fetched, 5u);

    // Crucial invariant: suspended portal holds ZERO OLAP admission slots!
    EXPECT_EQ(db->olap_gate()->active_count(), 0u);

    auto s2_olap = s2->Execute("SELECT COUNT(*), SUM(v) FROM big_t");
    ASSERT_TRUE(s2_olap.ok()) << s2_olap.status().message();
    EXPECT_EQ(s2_olap.value()[0].rows[0][0].GetInt8(), 5000);
    EXPECT_EQ(db->olap_gate()->active_count(), 0u);

    // Verify that a subsequent `ExecutePortalBatch` which drains the exact
    // residual rows of chunk 0 (`1024 - 5 = 1019`) and triggers ONLY the
    // chunk-boundary lookahead peek still acquires `OlapAdmissionGate`.
    {
      const uint64_t waited_before = db->olap_gate()->total_waited();
      ExecContext blocker_ctx;
      auto blocker = db->olap_gate()->Acquire(&blocker_ctx);
      ASSERT_TRUE(blocker.ok()) << blocker.status().message();

      std::atomic<bool> peek_done{false};
      uint64_t fetched2 = 0;
      Result<StreamBatchStatus> batch2 = Status::Ok();
      wire_detail::PgWireBatchSink sink2;
      std::thread t_peek([&]() {
        batch2 = s1->ExecutePortalBatch("portal_olap", /*max_rows=*/1019,
                                        /*is_first_batch=*/false, &fetched2,
                                        sink2);
        peek_done.store(true, std::memory_order_release);
      });

      const auto wait_deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (db->olap_gate()->total_waited() == waited_before &&
             !peek_done.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      EXPECT_GT(db->olap_gate()->total_waited(), waited_before);
      EXPECT_FALSE(peek_done.load(std::memory_order_acquire));

      blocker.value().Release();
      t_peek.join();

      ASSERT_TRUE(batch2.ok()) << batch2.status().message();
      EXPECT_TRUE(batch2.value().suspended);
      EXPECT_EQ(fetched2, 1019u);
      EXPECT_EQ(db->olap_gate()->active_count(), 0u);
    }

    // Cleanly close the suspended portal.
    ASSERT_TRUE(s1->ClosePortal("portal_olap").ok());
    EXPECT_EQ(db->olap_gate()->active_count(), 0u);
  }
}

TEST(HtapIsolationTest, H2OlapAdmissionGuardSafeAfterExecContextDestroyed) {
  OlapAdmissionGate gate(/*max_concurrent=*/1, /*max_queued_waiters=*/4);
  {
    auto ctx = std::make_shared<ExecContext>();
    auto guard_res = gate.Acquire(ctx);
    ASSERT_TRUE(guard_res.ok()) << guard_res.status().message();
    EXPECT_TRUE(guard_res.value().holds_slot());
    EXPECT_TRUE(ctx->state.olap_slot_acquired);
    EXPECT_EQ(gate.active_count(), 1u);

    // Destroy the `ExecContext` BEFORE `OlapAdmissionGuard` destructs (simulating
    // early `StreamingQueryState` / `PipelineExecutor` teardown on EOF or error).
    // `Release()` must lock its `std::weak_ptr<ExecContext>`, skip touching the
    // expired context, and still cleanly release the slot and thread depth.
    ctx.reset();
    guard_res.value().Release();
    EXPECT_EQ(gate.active_count(), 0u);
  }

  // Subsequent acquisition on the same thread must succeed (verifying thread
  // depth and gate slot counters were both restored cleanly).
  auto ctx2 = std::make_shared<ExecContext>();
  auto guard2 = gate.Acquire(ctx2);
  ASSERT_TRUE(guard2.ok()) << guard2.status().message();
  EXPECT_TRUE(guard2.value().holds_slot());
  EXPECT_EQ(gate.active_count(), 1u);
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
    ASSERT_TRUE(db->catalog()->GetTableStats(stat_tid).has_value());
    EXPECT_EQ(db->catalog()->GetTableStats(stat_tid)->row_count, 50u);

    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute("ALTER TABLE stat_ov_t ADD COLUMN extra INT").ok());
    auto bad_an = s->Execute("ANALYZE stat_ov_t");
    ASSERT_FALSE(bad_an.ok());
    EXPECT_EQ(bad_an.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
    ASSERT_TRUE(s->Execute("ROLLBACK").ok());

    ASSERT_TRUE(db->catalog()->GetTableStats(stat_tid).has_value());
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
  cfg.parallel_query_threads = 4;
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

  // B. DDL scans: `ALTER TABLE ADD UNIQUE` and `TRUNCATE` (table + index).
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
    EXPECT_GE(RocksEngineTestAccess::BypassCacheIteratorCalls(eng) -
                  iters_before,
              2u);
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

}  // namespace
}  // namespace rocksql
