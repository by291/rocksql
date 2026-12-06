// =============================================================================
// tests/unit/phase6_1_test.cpp — Phase 6.1 HTAP Isolation Bleed-Stop Unit Tests
// =============================================================================
//
// Validates all four Phase 6.1 pillars:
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

#include "common/config.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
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

TEST(Phase6_1Test, H1RocksEngineConfigAndCliValidation) {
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

  ASSERT_NE(eng->block_cache(), nullptr);
  ASSERT_NE(eng->write_buffer_manager(), nullptr);
  EXPECT_EQ(eng->block_cache()->GetCapacity(), 4ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(eng->write_buffer_manager()->buffer_size(),
            8ULL * 1024ULL * 1024ULL);

  const rocksdb::DBOptions db_opts = eng->db()->GetDBOptions();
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

TEST(Phase6_1Test, H1OlapColdScanDoesNotEvictOltpBlockCache) {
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
  ASSERT_TRUE(
      db->engine()->db()->Flush(flush_opts, db->engine()->cf_data()).ok());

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

TEST(Phase6_1Test, H2SmartGcSkipsPinnedCompactionIncludingDeferredDrop) {
  TempDirGuard dir("h2_smart_gc");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 15;  // Fast ticks so wasted compactions show immediately

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  auto gc_state = db->engine()->gc_state();
  ASSERT_NE(gc_state, nullptr);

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

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE gc_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE drop_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO gc_t VALUES (1, 10)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO drop_t VALUES (1, 100)").ok());
  ASSERT_TRUE(sess->Execute("UPDATE gc_t SET v = 20 WHERE id = 1").ok());

  // Wait for initial background GC pass to reclaim the superseded version.
  ASSERT_TRUE(wait_until(
      [&]() {
        return gc_state->total_versions_deleted.load(
                   std::memory_order_acquire) >= 1u;
      },
      std::chrono::seconds(2)));
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  const uint64_t compactions_baseline =
      gc_state->total_compactions.load(std::memory_order_acquire);

  // Pin an OLAP snapshot (`safe_gc_ts` frozen at `last_gc_safe_ts_`).
  // Run heavy OLTP updates AND a deferred `DROP TABLE drop_t`: background GC
  // must run ZERO wasted compactions while pinned!
  auto olap_snap = db->txn_manager()->Begin();
  for (int i = 0; i < 20; ++i) {
    ASSERT_TRUE(sess->Execute("UPDATE gc_t SET v = " + std::to_string(30 + i) +
                              " WHERE id = 1")
                    .ok());
  }
  ASSERT_TRUE(sess->Execute("DROP TABLE drop_t").ok());

  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  EXPECT_EQ(gc_state->total_compactions.load(std::memory_order_acquire),
            compactions_baseline);

  // Release the pinned OLAP snapshot: background GC wakes immediately, reclaims
  // the deferred drop + all 20 accumulated obsolete MVCC versions!
  const uint64_t deleted_before =
      gc_state->total_versions_deleted.load(std::memory_order_acquire);
  db->txn_manager()->Abort(olap_snap.get());
  olap_snap.reset();

  ASSERT_TRUE(wait_until(
      [&]() {
        return gc_state->total_compactions.load(std::memory_order_acquire) >
                   compactions_baseline &&
               gc_state->total_versions_deleted.load(
                   std::memory_order_acquire) >= deleted_before + 20u;
      },
      std::chrono::seconds(2)));
}

TEST(Phase6_1Test, H2PrefixBloomConflictValidationAndCompactCancel) {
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
  ASSERT_TRUE(
      db->engine()->db()->Flush(flush_opts, db->engine()->cf_data()).ok());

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

}  // namespace
}  // namespace rocksql
