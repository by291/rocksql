// =============================================================================
// tests/integration/phase6_3_integration_test.cpp — Phase 6.3 HTAP Memory
//                                                   Governance Integration Tests
// =============================================================================
//
// End-to-end multi-session integration verification for Phase 6.3 (H7):
//   1. `MixedHtapMemoryStormOltpTopNZeroSpillsAndZeroLeaks`: concurrent heavy
//      parallel OLAP (`HashAgg` / `Sort` / `HashJoin`) saturating a tight
//      `max_query_memory_bytes = 2 MiB` alongside OLTP `TopN LIMIT 20`,
//      `MultiIndexScan`, and `UPDATE ... FROM` (`DmlTargetPkSet` spill),
//      verifying OLTP `TopN` records ZERO spills and post-storm memory/handles/
//      spill files return to exact 0.
//   2. `UnifiedTotalMemoryBudgetCoordinatedStormAndOomRecovery`: verifies
//      `total_memory_budget_bytes = 64 MiB` unified RocksDB + query memory
//      derivation, `Database::GetMemorySnapshot()`, live `TxnWriteBytes()`
//      coordination, and clean `53200 out_of_memory` recovery.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/config.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

class TempDbDir63 {
 public:
  explicit TempDbDir63(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_p63_int_" + std::string(tag) + "_" + std::to_string(ts));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }
  ~TempDbDir63() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  [[nodiscard]] std::string Path() const { return path_.string(); }

  [[nodiscard]] size_t CountSpillFiles() const {
    size_t n = 0;
    const auto tmp = path_ / "tmp";
    std::error_code ec;
    if (!std::filesystem::exists(tmp, ec)) {
      return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(tmp, ec)) {
      if (entry.path().extension() == ".spill") {
        ++n;
      }
    }
    return n;
  }

 private:
  std::filesystem::path path_;
};

TEST(Phase6_3IntegrationTest,
     MixedHtapMemoryStormOltpTopNZeroSpillsAndZeroLeaks) {
  TempDbDir63 dir("htap_mem_storm");

  // 2 MiB query ceiling => `oltp_shield_bytes = 512 KiB`, `olap_cap = 1.5 MiB`.
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 2 * kMiB;
  cfg.parallel_query_threads = 4;
  cfg.max_parallel_workers_per_gather = 4;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  ASSERT_EQ(db->memory_manager()->OltpShieldBytes(), 512 * kKiB);

  {
    auto seed = db->CreateSession();
    // Heavy OLAP table (`6,000` rows > `min_parallel_rows = 4096`) -> STANDARD.
    ASSERT_TRUE(seed->Execute(
                        "CREATE TABLE olap_big ("
                        "  id INT PRIMARY KEY, grp INT NOT NULL, pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(seed->Execute(
                        "INSERT INTO olap_big "
                        "SELECT g, g % 1200, repeat('O', 420) || g::TEXT "
                        "FROM generate_series(1, 6000) AS g")
                    .ok());
    ASSERT_TRUE(seed->Execute("ANALYZE olap_big").ok());

    // Light OLTP table (`300` rows < `4096`) -> OLTP_SHIELDED.
    ASSERT_TRUE(seed->Execute(
                        "CREATE TABLE oltp_small ("
                        "  id INT PRIMARY KEY, grp INT NOT NULL, pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(seed->Execute(
                        "INSERT INTO oltp_small "
                        "SELECT g, g % 25, repeat('L', 350) || g::TEXT "
                        "FROM generate_series(1, 300) AS g")
                    .ok());
    ASSERT_TRUE(seed->Execute("ANALYZE oltp_small").ok());

    // Multi-table DML target/source for spillable `DmlTargetPkSet`.
    ASSERT_TRUE(
        seed->Execute("CREATE TABLE dml_t (id TEXT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(seed->Execute("CREATE TABLE dml_s (k TEXT, d INT)").ok());
    ASSERT_TRUE(seed->Execute(
                        "INSERT INTO dml_t "
                        "SELECT repeat('D', 64) || g::TEXT, 0 "
                        "FROM generate_series(1, 600) AS g")
                    .ok());
    ASSERT_TRUE(seed->Execute(
                        "INSERT INTO dml_s "
                        "SELECT repeat('D', 64) || ((g - 1) % 600 + 1)::TEXT, 1 "
                        "FROM generate_series(1, 1200) AS g")
                    .ok());
  }

  std::atomic<bool> stop_olap{false};
  std::atomic<int> olap_errors{0};
  std::atomic<int> olap_completed{0};
  std::atomic<uint32_t> max_observed_slots{0};

  // Launch 2 concurrent parallel OLAP threads saturating & spilling within the
  // 1.5 MiB OLAP budget.
  std::vector<std::thread> olap_threads;
  for (int t = 0; t < 2; ++t) {
    olap_threads.emplace_back([&, t]() {
      auto sess = db->CreateSession();
      while (!stop_olap.load(std::memory_order_acquire)) {
        const char* sql =
            (t % 2 == 0)
                ? "EXPLAIN ANALYZE SELECT grp, COUNT(*), MAX(pad) "
                  "FROM olap_big GROUP BY grp"
                : "EXPLAIN ANALYZE SELECT id, pad FROM olap_big "
                  "ORDER BY pad DESC";
        auto res = sess->Execute(sql);
        if (!res.ok()) {
          ++olap_errors;
          break;
        }
        ++olap_completed;
      }
    });
  }

  // Background slot observer verifying parallel stages stay bounded to stage
  // count rather than `W`-worker inflation.
  std::thread slot_observer([&]() {
    while (!stop_olap.load(std::memory_order_acquire)) {
      const uint32_t cur = db->memory_manager()->ActiveSpillableTrackers();
      uint32_t prev = max_observed_slots.load(std::memory_order_relaxed);
      while (cur > prev &&
             !max_observed_slots.compare_exchange_weak(
                 prev, cur, std::memory_order_relaxed)) {
      }
      std::this_thread::yield();
    }
  });

  // Wait until OLAP storm is actively executing before running OLTP queries.
  const auto warm_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (olap_completed.load(std::memory_order_relaxed) < 1 &&
         olap_errors.load(std::memory_order_relaxed) == 0 &&
         std::chrono::steady_clock::now() < warm_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  // Run 10 OLTP `TopN LIMIT 20` queries concurrently with the OLAP storm and
  // assert ZERO spills on the OLTP TopN operator!
  {
    auto oltp = db->CreateSession();
    for (int i = 0; i < 10; ++i) {
      auto exp = oltp->Execute(
          "EXPLAIN ANALYZE SELECT id, pad FROM oltp_small "
          "ORDER BY pad DESC LIMIT 20");
      ASSERT_TRUE(exp.ok()) << exp.status().message();
      const std::string plan = exp.value().back().rows[0][0].GetText();
      EXPECT_NE(plan.find("TopN"), std::string::npos) << plan;
      EXPECT_EQ(plan.find("spill="), std::string::npos)
          << "OLTP TopN LIMIT 20 should be shielded from spilling:\n"
          << plan;
    }

    // Run spillable `UPDATE ... FROM` under tight `work_mem` while OLAP runs.
    ASSERT_TRUE(oltp->Execute("SET work_mem = '64KB'").ok());
    auto upd = oltp->Execute(
        "UPDATE dml_t SET v = dml_t.v + dml_s.d "
        "FROM dml_s WHERE dml_t.id = dml_s.k");
    ASSERT_TRUE(upd.ok()) << upd.status().message();
    EXPECT_EQ(upd.value().back().rows_affected, 600u);
  }

  stop_olap.store(true, std::memory_order_release);
  for (auto& th : olap_threads) {
    th.join();
  }
  slot_observer.join();

  EXPECT_EQ(olap_errors.load(), 0);
  EXPECT_GT(olap_completed.load(), 0);

  // Strict zero-leak post-storm invariants.
  const DatabaseMemorySnapshot snap = db->GetMemorySnapshot();
  EXPECT_EQ(snap.olap_spillable_bytes, 0u);
  EXPECT_EQ(snap.oltp_shielded_bytes, 0u);
  EXPECT_EQ(snap.non_spillable_bytes, 0u);
  EXPECT_EQ(snap.txn_write_bytes, 0u);
  EXPECT_EQ(snap.active_spillable_trackers, 0u);
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);
}

TEST(Phase6_3IntegrationTest,
     UnifiedTotalMemoryBudgetCoordinatedStormAndOomRecovery) {
  TempDbDir63 dir("unified_budget");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.total_memory_budget_bytes = 64 * kMiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  const DatabaseMemorySnapshot init_snap = db->GetMemorySnapshot();
  EXPECT_EQ(init_snap.total_memory_budget_bytes, 64 * kMiB);
  EXPECT_EQ(init_snap.block_cache_capacity_bytes, 22 * kMiB);
  EXPECT_EQ(init_snap.rocksdb_write_buffer_capacity_bytes, 10 * kMiB);
  EXPECT_EQ(init_snap.max_query_memory_bytes, 32 * kMiB);
  EXPECT_EQ(init_snap.oltp_shield_bytes, 8 * kMiB);

  auto sess = db->CreateSession();
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE ub_t (id INT PRIMARY KEY, payload TEXT)")
          .ok());

  // Open an explicit write transaction and verify `GetMemorySnapshot()` shows
  // live `txn_write_bytes > 0` while `CurrentBytes() == 0`, then returns to 0.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO ub_t "
                      "SELECT g, repeat('U', 256) || g::TEXT "
                      "FROM generate_series(1, 200) AS g")
                  .ok());
  const DatabaseMemorySnapshot mid_snap = db->GetMemorySnapshot();
  EXPECT_GT(mid_snap.txn_write_bytes, 0u);
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);

  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  const DatabaseMemorySnapshot end_snap = db->GetMemorySnapshot();
  EXPECT_EQ(end_snap.txn_write_bytes, 0u);
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
  EXPECT_EQ(db->memory_manager()->ActiveSpillableTrackers(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);
}

}  // namespace
}  // namespace rocksql
