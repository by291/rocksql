// =============================================================================
// tests/integration/memory_governance_integration_test.cpp — HTAP Memory
//                                                   Governance Integration Tests
// =============================================================================
//
// End-to-end multi-session integration verification for unified memory governance:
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

#include "catalog/catalog.hpp"
#include "common/config.hpp"
#include "common/memory_pool.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/stats/stats_analyzer.hpp"
#include "execution/tuple_utils.hpp"
#include "function/function_registry.hpp"
#include "planner/physical_expr.hpp"
#include "runtime/data_chunk.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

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

TEST(MemoryGovernanceIntegrationTest,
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

  ASSERT_EQ(db->memory_pool()->OltpShieldBytes(), 512 * kKiB);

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

    // Light OLTP table (`300` rows < `4096`) -> OLTP_SHIELDED. Add two
    // secondary indexes (`grp`, `tag`) to exercise shielded `MultiIndexScan`.
    ASSERT_TRUE(seed->Execute(
                        "CREATE TABLE oltp_small ("
                        "  id INT PRIMARY KEY, grp INT NOT NULL, "
                        "  tag INT NOT NULL, pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(
        seed->Execute("CREATE INDEX idx_oltp_grp ON oltp_small (grp)").ok());
    ASSERT_TRUE(
        seed->Execute("CREATE INDEX idx_oltp_tag ON oltp_small (tag)").ok());
    ASSERT_TRUE(seed->Execute(
                        "INSERT INTO oltp_small "
                        "SELECT g, g % 25, g % 30, repeat('L', 350) || g::TEXT "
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
      const uint32_t cur = db->memory_pool()->ActiveSpillableGroups();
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

  // Run 10 OLTP `TopN LIMIT 20` and `MultiIndexScan` queries concurrently with
  // the OLAP storm and assert ZERO spills and ZERO `SeqScan` fallbacks across
  // all lines of each `EXPLAIN ANALYZE` output!
  {
    auto join_plan_lines = [](const QueryResult& qr) {
      std::string full;
      for (const auto& row : qr.rows) {
        if (!row.empty()) {
          full += row[0].GetText();
          full += '\n';
        }
      }
      return full;
    };

    auto oltp = db->CreateSession();
    for (int i = 0; i < 10; ++i) {
      auto exp = oltp->Execute(
          "EXPLAIN ANALYZE SELECT id, pad FROM oltp_small "
          "ORDER BY pad DESC LIMIT 20");
      ASSERT_TRUE(exp.ok()) << exp.status().message();
      const std::string plan = join_plan_lines(exp.value().back());
      EXPECT_NE(plan.find("TopN"), std::string::npos) << plan;
      EXPECT_EQ(plan.find("spill="), std::string::npos)
          << "OLTP TopN LIMIT 20 should be shielded from spilling:\n"
          << plan;

      // Also verify OLTP `MultiIndexScan` stays shielded and never falls back
      // to `SeqScan` while OLAP saturates the pool.
      auto mis = oltp->Execute(
          "EXPLAIN ANALYZE SELECT id FROM oltp_small "
          "WHERE grp = 1 OR tag = 2");
      ASSERT_TRUE(mis.ok()) << mis.status().message();
      const std::string mis_plan = join_plan_lines(mis.value().back());
      EXPECT_NE(mis_plan.find("MultiIndexScan"), std::string::npos) << mis_plan;
      EXPECT_EQ(mis_plan.find("SeqScan"), std::string::npos)
          << "OLTP MultiIndexScan should not fall back to SeqScan:\n"
          << mis_plan;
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
  // 2 parallel OLAP threads (4 workers each, collapsed via `SpillableStageGroup`
  // to <= 1 slot per pipeline stage: Partial/Final HashAgg + Sort) plus 1 OLTP
  // thread (`HashJoin` + `DmlTargetPkSet`) stay bounded (`<= 6` slots vs `10+`
  // without stage-group collapsing).
  EXPECT_LE(max_observed_slots.load(), 6u);

  // Strict zero-leak post-storm invariants.
  const DatabaseMemorySnapshot snap = db->GetMemorySnapshot();
  EXPECT_EQ(snap.olap_spillable_bytes, 0u);
  EXPECT_EQ(snap.oltp_shielded_bytes, 0u);
  EXPECT_EQ(snap.non_spillable_bytes, 0u);
  EXPECT_EQ(snap.txn_write_bytes, 0u);
  EXPECT_EQ(snap.active_spillable_groups, 0u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);
}

TEST(MemoryGovernanceIntegrationTest,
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
  EXPECT_EQ(init_snap.block_cache_capacity_bytes, 32 * kMiB);
  EXPECT_EQ(init_snap.block_cache_min_bytes, 16 * kMiB);
  EXPECT_EQ(init_snap.block_cache_max_bytes, 32 * kMiB);
  EXPECT_EQ(init_snap.rocksdb_write_buffer_capacity_bytes,
            ((64 * kMiB) * 15u) / 100u);
  EXPECT_EQ(init_snap.max_query_memory_bytes, 32 * kMiB);
  EXPECT_EQ(init_snap.oltp_shield_bytes, 8 * kMiB);

  auto sess = db->CreateSession();
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE ub_t (id INT PRIMARY KEY, payload TEXT)")
          .ok());

  // Open an explicit write transaction and verify `GetMemorySnapshot()` shows
  // live `txn_write_bytes > 0` while `QueryCurrentBytes() == 0`, then returns to 0.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO ub_t "
                      "SELECT g, repeat('U', 256) || g::TEXT "
                      "FROM generate_series(1, 200) AS g")
                  .ok());
  const DatabaseMemorySnapshot mid_snap = db->GetMemorySnapshot();
  EXPECT_GT(mid_snap.txn_write_bytes, 0u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  const DatabaseMemorySnapshot end_snap = db->GetMemorySnapshot();
  EXPECT_EQ(end_snap.txn_write_bytes, 0u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  // Concurrent analytical + write storm under the unified 64 MiB budget must
  // finish cleanly with zero errors and exact zero leaked bytes.
  {
    std::atomic<int> worker_errors{0};
    std::thread reader([&]() {
      auto s = db->CreateSession();
      for (int i = 0; i < 10; ++i) {
        auto r = s->Execute("SELECT COUNT(*), MAX(payload) FROM ub_t");
        if (!r.ok()) {
          ++worker_errors;
          break;
        }
      }
    });
    std::thread writer([&]() {
      auto s = db->CreateSession();
      for (int i = 0; i < 5; ++i) {
        auto r = s->Execute(
            "INSERT INTO ub_t VALUES (" + std::to_string(10000 + i) +
            ", repeat('W', 256))");
        if (!r.ok()) {
          ++worker_errors;
          break;
        }
      }
    });
    reader.join();
    writer.join();
    EXPECT_EQ(worker_errors.load(), 0);
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->TxnWriteBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);

  // Clean `53200 out_of_memory` recovery inside an explicit `BEGIN`
  // transaction on a tightly capped database (`max_query_memory_bytes = 256 KiB`).
  {
    TempDbDir63 oom_dir("unified_oom");
    DbConfig oom_cfg;
    oom_cfg.data_dir = oom_dir.Path();
    oom_cfg.sync_wal = false;
    oom_cfg.gc_interval_ms = 0;
    oom_cfg.max_query_memory_bytes = 256 * kKiB;

    auto oom_db_res = Database::Open(oom_cfg);
    ASSERT_TRUE(oom_db_res.ok()) << oom_db_res.status().message();
    auto oom_db = std::move(oom_db_res).value();
    auto oom_sess = oom_db->CreateSession();

    ASSERT_TRUE(
        oom_sess->Execute("CREATE TABLE oom_t (id INT PRIMARY KEY, body TEXT)")
            .ok());
    ASSERT_TRUE(oom_sess->Execute(
                            "INSERT INTO oom_t "
                            "SELECT g, repeat('X', 2000) || g::TEXT "
                            "FROM generate_series(1, 250) AS g")
                    .ok());

    ASSERT_TRUE(oom_sess->Execute("BEGIN").ok());
    auto oom_res = oom_sess->Execute(
        "SELECT 1 WHERE (SELECT ARRAY(SELECT body FROM oom_t)) IS NOT NULL");
    ASSERT_FALSE(oom_res.ok());
    EXPECT_EQ(oom_res.status().sql_state(), SqlState::OUT_OF_MEMORY);

    auto ignored = oom_sess->Execute("SELECT 1");
    ASSERT_FALSE(ignored.ok());
    EXPECT_EQ(ignored.status().sql_state(),
              SqlState::IN_FAILED_SQL_TRANSACTION);

    ASSERT_TRUE(oom_sess->Execute("ROLLBACK").ok());
    EXPECT_EQ(oom_db->memory_pool()->QueryCurrentBytes(), 0u);
    auto ok_after = oom_sess->Execute("SELECT COUNT(*) FROM oom_t");
    ASSERT_TRUE(ok_after.ok()) << ok_after.status().message();
    EXPECT_EQ(ok_after.value().back().rows[0][0].GetInt8(), 250);
  }
}

namespace {

class ScopedBlindSpotDir {
 public:
  explicit ScopedBlindSpotDir(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_blindspot_" + std::string(tag) + "_" + std::to_string(ts));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }
  ~ScopedBlindSpotDir() noexcept {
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

std::string JoinExplainLines(const QueryResult& qr) {
  std::string full;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      full += row[0].GetText();
      full += '\n';
    }
  }
  return full;
}

struct RootPoolReserveGuard {
  RootMemoryPool* pool = nullptr;
  uint64_t bytes = 0;
  MemoryPoolKind tier = MemoryPoolKind::OLAP_SPILLABLE;

  ~RootPoolReserveGuard() noexcept {
    if (pool != nullptr && bytes > 0) {
      pool->Release(bytes, tier);
    }
  }
};

}  // namespace

TEST(MemoryBlindSpots, NestedLoopJoinRightFullSpillsAndBuildEnforcesCap) {
  // 1. `RIGHT`/`FULL` NLJ with tight `work_mem` spills probe output chunks via
  //    `TupleDataCollection`/`SpillStream` without blowing `max_query_memory`.
  {
    ScopedBlindSpotDir dir("nlj_full_spill");
    DbConfig cfg;
    cfg.data_dir = dir.Path();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.work_mem_bytes = 64 * kKiB;
    cfg.max_query_memory_bytes = 512 * kKiB;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ASSERT_TRUE(sess->Execute(
                        "CREATE TABLE nlj_l (id INT PRIMARY KEY, v INT NOT NULL, "
                        "pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(sess->Execute(
                        "CREATE TABLE nlj_r (id INT PRIMARY KEY, v INT NOT NULL, "
                        "pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(sess->Execute(
                        "INSERT INTO nlj_l "
                        "SELECT g, g, repeat('L', 350) "
                        "FROM generate_series(1, 200) AS g")
                    .ok());
    ASSERT_TRUE(sess->Execute(
                        "INSERT INTO nlj_r "
                        "SELECT g, 1, repeat('R', 350) "
                        "FROM generate_series(1, 20) AS g")
                    .ok());

    db->memory_pool()->ResetQueryPeakBytes();
    auto exp = sess->Execute(
        "EXPLAIN ANALYZE SELECT l.id, r.id, l.pad, r.pad "
        "FROM nlj_l l FULL JOIN nlj_r r ON l.v + r.v >= 0");
    ASSERT_TRUE(exp.ok()) << exp.status().message();
    const std::string plan = JoinExplainLines(exp.value().back());
    EXPECT_NE(plan.find("NestedLoopJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("spill="), std::string::npos)
        << "FULL NLJ probe output should spill under 64 KiB work_mem:\n"
        << plan;
    EXPECT_LE(db->memory_pool()->QueryPeakBytes(), 512 * kKiB);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);

    // Also drain all rows through a streaming portal and check exact row count.
    ASSERT_TRUE(sess->Parse(
                        "st_nlj_full",
                        "SELECT l.id, r.id, l.pad, r.pad "
                        "FROM nlj_l l FULL JOIN nlj_r r ON l.v + r.v >= 0",
                        {})
                    .ok());
    ASSERT_TRUE(sess->BindText("p_nlj_full", "st_nlj_full", {}).ok());
    size_t total_rows = 0;
    while (true) {
      auto step = sess->ExecutePortal("p_nlj_full", /*max_rows=*/256);
      ASSERT_TRUE(step.ok()) << step.status().message();
      total_rows += step.value().rows.size();
      if (!step.value().suspended) {
        break;
      }
    }
    EXPECT_EQ(total_rows, 4000u);
    ASSERT_TRUE(sess->ClosePortal("p_nlj_full").ok());
    ASSERT_TRUE(sess->CloseStatement("st_nlj_full").ok());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
  }

  // 2. Oversized NLJ build fails cleanly with `53200 OUT_OF_MEMORY`.
  {
    ScopedBlindSpotDir dir("nlj_build_oom");
    {
      DbConfig seed_cfg;
      seed_cfg.data_dir = dir.Path();
      seed_cfg.sync_wal = false;
      seed_cfg.gc_interval_ms = 0;
      auto seed_db = Database::Open(seed_cfg);
      ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
      auto s = seed_db.value()->CreateSession();
      ASSERT_TRUE(s->Execute(
                       "CREATE TABLE nlj_big (id INT PRIMARY KEY, "
                       "v INT NOT NULL, pad TEXT NOT NULL)")
                      .ok());
      ASSERT_TRUE(s->Execute(
                       "INSERT INTO nlj_big "
                       "SELECT g, g, repeat('B', 1500) "
                       "FROM generate_series(1, 400) AS g")
                      .ok());
    }

    DbConfig cfg;
    cfg.data_dir = dir.Path();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.max_query_memory_bytes = 256 * kKiB;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    auto oom = sess->Execute(
        "SELECT SUM(octet_length(a.pad) + octet_length(b.pad)) "
        "FROM nlj_big a CROSS JOIN nlj_big b");
    ASSERT_FALSE(oom.ok());
    EXPECT_EQ(oom.status().sql_state(), SqlState::OUT_OF_MEMORY)
        << oom.status().message();
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }
}

TEST(MemoryBlindSpots, FkEnforcerCascadeEnforcesNonSpillableCap) {
  ScopedBlindSpotDir dir("fk_cascade_oom");
  {
    DbConfig seed_cfg;
    seed_cfg.data_dir = dir.Path();
    seed_cfg.sync_wal = false;
    seed_cfg.gc_interval_ms = 0;
    auto seed_db = Database::Open(seed_cfg);
    ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
    auto s = seed_db.value()->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE fk_p (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(
        s->Execute(
             "CREATE TABLE fk_c ("
             "  id INT PRIMARY KEY,"
             "  pid INT REFERENCES fk_p(id) ON DELETE CASCADE ON UPDATE CASCADE,"
             "  pad TEXT NOT NULL)")
            .ok());
    ASSERT_TRUE(
        s->Execute("INSERT INTO fk_p SELECT g FROM generate_series(1, 10) AS g")
            .ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO fk_c "
                     "SELECT g, ((g - 1) % 10) + 1, repeat('F', 1500) "
                     "FROM generate_series(1, 300) AS g")
                    .ok());
  }

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 256 * kKiB;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  auto del = sess->Execute("DELETE FROM fk_p");
  ASSERT_FALSE(del.ok());
  EXPECT_EQ(del.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << del.status().message();
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->TxnWriteBytes(), 0u);

  auto upd = sess->Execute("UPDATE fk_p SET id = id + 100");
  ASSERT_FALSE(upd.ok());
  EXPECT_EQ(upd.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << upd.status().message();
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->TxnWriteBytes(), 0u);

  auto cnt = sess->Execute("SELECT COUNT(*) FROM fk_c");
  ASSERT_TRUE(cnt.ok()) << cnt.status().message();
  EXPECT_EQ(cnt.value().back().rows[0][0].GetInt8(), 300);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(MemoryBlindSpots, ParallelGatherFallsBackToSerialWhenCapExhausted) {
  ScopedBlindSpotDir dir("parallel_gather_fallback");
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

  {
    auto seed = db->CreateSession();
    ASSERT_TRUE(seed->Execute(
                        "CREATE TABLE pg_wide ("
                        "  id INT PRIMARY KEY, grp INT NOT NULL, "
                        "  v1 BIGINT NOT NULL, v2 BIGINT NOT NULL, "
                        "  v3 BIGINT NOT NULL, v4 BIGINT NOT NULL, "
                        "  v5 BIGINT NOT NULL, v6 BIGINT NOT NULL, "
                        "  v7 BIGINT NOT NULL, v8 BIGINT NOT NULL, "
                        "  pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(seed->Execute(
                        "INSERT INTO pg_wide "
                        "SELECT g, g % 10, g, g * 2, g * 3, g * 4, "
                        "       g * 5, g * 6, g * 7, g * 8, repeat('P', 120) "
                        "FROM generate_series(1, 4096) AS g")
                    .ok());
    ASSERT_TRUE(seed->Execute("ANALYZE pg_wide").ok());
  }

  auto tbl_res = db->catalog()->GetTable("public", "pg_wide");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto tbl = tbl_res.value();

  auto run_gather_pipeline = [&](bool fill_olap_95, bool* out_used_parallel,
                                 uint64_t* out_rows) {
    *out_used_parallel = false;
    *out_rows = 0;

    RootPoolReserveGuard olap_fill;
    if (fill_olap_95) {
      const uint64_t fill_bytes = (db->memory_pool()->OlapCapBytes() * 95u) / 100u;
      db->memory_pool()->ForceReserve(fill_bytes, MemoryPoolKind::OLAP_SPILLABLE);
      olap_fill.pool = db->memory_pool();
      olap_fill.bytes = fill_bytes;
    }

    auto txn =
        db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                 AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);

    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.services.spill_engine = db->spill_engine();
    ctx.services.parallel_executor = db->parallel_executor();
    ctx.services.olap_gate = db->olap_gate();
    ctx.config.txn = txn.get();
    ctx.config.max_parallel_workers = 4;
    ctx.config.min_parallel_rows = 4096.0;
    ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    std::vector<uint32_t> cols(11);
    for (uint32_t c = 0; c < 11; ++c) {
      cols[c] = c;
    }
    auto scan = std::make_unique<PhysicalSeqScan>(
        tbl, cols, txn.get(), std::vector<RuntimeFilterProbeSpec>{}, &ctx);
    Pipeline pipe(std::move(scan), {}, nullptr, nullptr, {}, nullptr, nullptr,
                  &ctx);

    DataChunk chunk;
    chunk.Initialize(pipe.IsUsingParallelGather() ? std::vector<LogicalType>{}
                                                : ExtractSchemaTypes(
                                                      [&]() {
                                                        std::vector<ColumnSchema> s;
                                                        for (const auto& c : tbl->columns) {
                                                          s.push_back({c.name, c.type});
                                                        }
                                                        return s;
                                                      }()),
                     kStandardVectorSize);

    auto first_res = pipe.PullNextChunk(&chunk);
    ASSERT_TRUE(first_res.ok()) << first_res.status().message();
    *out_used_parallel = pipe.IsUsingParallelGather();
    if (first_res.value() == SourceResult::HAVE_MORE_OUTPUT) {
      *out_rows += chunk.size();
      while (true) {
        auto next_res = pipe.PullNextChunk(&chunk);
        ASSERT_TRUE(next_res.ok()) << next_res.status().message();
        if (next_res.value() == SourceResult::FINISHED) {
          break;
        }
        *out_rows += chunk.size();
      }
    }
    pipe.CloseStream();
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  };

  // Baseline under relaxed budget uses ParallelGather and accounts peak bytes.
  bool used_parallel_ok = false;
  uint64_t rows_ok = 0;
  db->memory_pool()->ResetQueryPeakBytes();
  run_gather_pipeline(/*fill_olap_95=*/false, &used_parallel_ok, &rows_ok);
  EXPECT_TRUE(used_parallel_ok);
  EXPECT_EQ(rows_ok, 4096u);
  EXPECT_GT(db->memory_pool()->QueryPeakBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // When OLAP headroom is 95% exhausted, ParallelGather reservation fails cleanly
  // and falls back to serial 1-chunk execution without raising `53200`.
  bool used_parallel_95 = true;
  uint64_t rows_95 = 0;
  run_gather_pipeline(/*fill_olap_95=*/true, &used_parallel_95, &rows_95);
  EXPECT_FALSE(used_parallel_95);
  EXPECT_EQ(rows_95, 4096u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Also verify SQL streaming Portal completes without `53200` under 95% fill.
  {
    const uint64_t fill_bytes = (db->memory_pool()->OlapCapBytes() * 95u) / 100u;
    db->memory_pool()->ForceReserve(fill_bytes, MemoryPoolKind::OLAP_SPILLABLE);
    RootPoolReserveGuard olap_fill{db->memory_pool(), fill_bytes,
                                   MemoryPoolKind::OLAP_SPILLABLE};

    auto sess = db->CreateSession();
    ASSERT_TRUE(sess->Parse(
                        "st_pg_fb",
                        "SELECT id, v1, v2, v3, v4, v5, v6, v7, v8, pad "
                        "FROM pg_wide",
                        {})
                    .ok());
    ASSERT_TRUE(sess->BindText("p_pg_fb", "st_pg_fb", {}).ok());
    size_t portal_rows = 0;
    while (true) {
      auto step = sess->ExecutePortal("p_pg_fb", /*max_rows=*/256);
      ASSERT_TRUE(step.ok()) << step.status().message();
      portal_rows += step.value().rows.size();
      if (!step.value().suspended) {
        break;
      }
    }
    EXPECT_EQ(portal_rows, 4096u);
    ASSERT_TRUE(sess->ClosePortal("p_pg_fb").ok());
    ASSERT_TRUE(sess->CloseStatement("st_pg_fb").ok());
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Verify spilled `HashAggSource` and `DistinctSource` never lose their
  // spilled partition queues when `TryInitParallelGather()` falls back to
  // serial execution under tight memory headroom.
  const auto* sum_fn = FunctionRegistry::Instance().LookupAggregate("sum");
  ASSERT_NE(sum_fn, nullptr);
  const int64_t expected_grp_sum = []() {
    int64_t s = 0;
    for (int64_t g = 1; g <= 4096; ++g) {
      s += (g % 10);
    }
    return s;
  }();

  for (bool exhaust_budget : {false, true}) {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);

    ExecContext build_ctx;
    build_ctx.services.catalog = db->catalog();
    build_ctx.services.memory_pool = db->memory_pool();
    build_ctx.services.spill_engine = db->spill_engine();
    build_ctx.config.txn = txn.get();
    build_ctx.config.work_mem_bytes = 16 * kKiB;
    build_ctx.config.spill_dir = db->spill_dir();
    build_ctx.config.max_parallel_workers = 1;
    build_ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    auto agg_state = std::make_shared<HashAggState>(&build_ctx);
    agg_state->output_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
        LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8},
        LogicalType{TypeId::TEXT}, LogicalType{TypeId::INT8},
    };
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
        0u, LogicalType{TypeId::INT4}, "id"));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
        2u, LogicalType{TypeId::INT8}, "v1"));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
        3u, LogicalType{TypeId::INT8}, "v2"));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
        4u, LogicalType{TypeId::INT8}, "v3"));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(
        5u, LogicalType{TypeId::TEXT}, "pad"));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT4}, "grp"));
      aggs.push_back(std::move(s));
    }

    {
      auto scan = std::make_unique<PhysicalSeqScan>(
          tbl, std::vector<uint32_t>{0u, 1u, 2u, 3u, 4u, 10u}, txn.get(),
          std::vector<RuntimeFilterProbeSpec>{}, &build_ctx);
      auto sink = std::make_unique<HashAggSink>(
          agg_state, std::move(gb), std::move(aggs), &build_ctx);
      Pipeline b_pipe(std::move(scan), {}, std::move(sink), nullptr, {},
                      nullptr, nullptr, &build_ctx);
      ASSERT_TRUE(b_pipe.Execute().ok());
    }
    ASSERT_TRUE(agg_state->spilled);
    ASSERT_GE(agg_state->pending_partitions.size(), 2u);

    RootPoolReserveGuard olap_fill;
    if (exhaust_budget) {
      const uint64_t olap_cap = db->memory_pool()->OlapCapBytes();
      const uint64_t fill_bytes =
          (olap_cap > 160 * kKiB) ? (olap_cap - 160 * kKiB) : 0u;
      if (fill_bytes > 0u) {
        db->memory_pool()->ForceReserve(fill_bytes,
                                        MemoryPoolKind::OLAP_SPILLABLE);
        olap_fill.pool = db->memory_pool();
        olap_fill.bytes = fill_bytes;
      }
    }

    ExecContext gather_ctx = build_ctx;
    gather_ctx.services.parallel_executor = db->parallel_executor();
    gather_ctx.services.olap_gate = db->olap_gate();
    gather_ctx.config.max_parallel_workers = 4;

    Pipeline g_pipe(
        std::make_unique<HashAggSource>(agg_state, agg_state->output_types),
        {}, nullptr, nullptr, {}, nullptr, nullptr, &gather_ctx);
    DataChunk chunk;
    chunk.Initialize(agg_state->output_types, kStandardVectorSize);

    auto first = g_pipe.PullNextChunk(&chunk);
    ASSERT_TRUE(first.ok()) << first.status().message();
    EXPECT_EQ(g_pipe.IsUsingParallelGather(), !exhaust_budget);

    uint64_t rows = 0;
    int64_t total_sum = 0;
    if (first.value() == SourceResult::HAVE_MORE_OUTPUT) {
      rows += chunk.size();
      for (size_t r = 0; r < chunk.size(); ++r) {
        total_sum += chunk.data(5).GetInt8(r);
      }
      while (true) {
        auto next = g_pipe.PullNextChunk(&chunk);
        ASSERT_TRUE(next.ok()) << next.status().message();
        if (next.value() == SourceResult::FINISHED) {
          break;
        }
        rows += chunk.size();
        for (size_t r = 0; r < chunk.size(); ++r) {
          total_sum += chunk.data(5).GetInt8(r);
        }
      }
    }
    g_pipe.CloseStream();
    agg_state.reset();
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());

    EXPECT_EQ(rows, 4096u);
    EXPECT_EQ(total_sum, expected_grp_sum);
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  for (bool exhaust_budget : {false, true}) {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);

    ExecContext build_ctx;
    build_ctx.services.catalog = db->catalog();
    build_ctx.services.memory_pool = db->memory_pool();
    build_ctx.services.spill_engine = db->spill_engine();
    build_ctx.config.txn = txn.get();
    build_ctx.config.work_mem_bytes = 16 * kKiB;
    build_ctx.config.spill_dir = db->spill_dir();
    build_ctx.config.max_parallel_workers = 1;
    build_ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    const std::vector<LogicalType> dist_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
        LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8},
        LogicalType{TypeId::INT8}, LogicalType{TypeId::TEXT},
    };
    auto dist_state = std::make_shared<DistinctState>(&build_ctx);
    {
      auto scan = std::make_unique<PhysicalSeqScan>(
          tbl, std::vector<uint32_t>{0u, 2u, 3u, 4u, 5u, 10u}, txn.get(),
          std::vector<RuntimeFilterProbeSpec>{}, &build_ctx);
      auto sink =
          std::make_unique<DistinctSink>(dist_state, dist_types, &build_ctx);
      Pipeline b_pipe(std::move(scan), {}, std::move(sink), nullptr, {},
                      nullptr, nullptr, &build_ctx);
      ASSERT_TRUE(b_pipe.Execute().ok());
    }
    ASSERT_TRUE(dist_state->spilled);
    ASSERT_GE(dist_state->pending_partitions.size(), 2u);

    RootPoolReserveGuard olap_fill;
    if (exhaust_budget) {
      const uint64_t olap_cap = db->memory_pool()->OlapCapBytes();
      const uint64_t fill_bytes =
          (olap_cap > 160 * kKiB) ? (olap_cap - 160 * kKiB) : 0u;
      if (fill_bytes > 0u) {
        db->memory_pool()->ForceReserve(fill_bytes,
                                        MemoryPoolKind::OLAP_SPILLABLE);
        olap_fill.pool = db->memory_pool();
        olap_fill.bytes = fill_bytes;
      }
    }

    ExecContext gather_ctx = build_ctx;
    gather_ctx.services.parallel_executor = db->parallel_executor();
    gather_ctx.services.olap_gate = db->olap_gate();
    gather_ctx.config.max_parallel_workers = 4;

    Pipeline g_pipe(std::make_unique<DistinctSource>(dist_state, dist_types),
                    {}, nullptr, nullptr, {}, nullptr, nullptr, &gather_ctx);
    DataChunk chunk;
    chunk.Initialize(dist_types, kStandardVectorSize);

    auto first = g_pipe.PullNextChunk(&chunk);
    ASSERT_TRUE(first.ok()) << first.status().message();
    EXPECT_EQ(g_pipe.IsUsingParallelGather(), !exhaust_budget);

    uint64_t rows = 0;
    if (first.value() == SourceResult::HAVE_MORE_OUTPUT) {
      rows += chunk.size();
      while (true) {
        auto next = g_pipe.PullNextChunk(&chunk);
        ASSERT_TRUE(next.ok()) << next.status().message();
        if (next.value() == SourceResult::FINISHED) {
          break;
        }
        rows += chunk.size();
      }
    }
    g_pipe.CloseStream();
    dist_state.reset();
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());

    EXPECT_EQ(rows, 4096u);
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(MemoryBlindSpots, SeqScanRawRowArenaAndIndexScanKeysTrackedAndShrink) {
  // 1. RawRowArena must cap retained bytes to <= 256 KiB and bill oversized
  //    rows through OperatorMemoryPool.
  EXPECT_LE(PhysicalSeqScan::RawRowArena::kMaxRetainedBytes, 256u * kKiB);

  {
    ScopedBlindSpotDir dir("seq_arena_cap");
    {
      DbConfig seed_cfg;
      seed_cfg.data_dir = dir.Path();
      seed_cfg.sync_wal = false;
      seed_cfg.gc_interval_ms = 0;
      auto seed_db = Database::Open(seed_cfg);
      ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
      auto s = seed_db.value()->CreateSession();
      ASSERT_TRUE(s->Execute(
                       "CREATE TABLE wide_scan ("
                       "  id INT PRIMARY KEY, tag INT NOT NULL, "
                       "  pad TEXT NOT NULL)")
                      .ok());
      ASSERT_TRUE(s->Execute(
                       "INSERT INTO wide_scan "
                       "SELECT g, g % 10, repeat('W', 4000) "
                       "FROM generate_series(1, 600) AS g")
                      .ok());
      ASSERT_TRUE(s->Execute(
                       "INSERT INTO wide_scan VALUES "
                       "(10000, 1, repeat('Z', 524288))")
                      .ok());
    }

    // Tight 1 MiB ceiling: a single oversized 512 KiB row exceeds the
    // shielded scan budget and fails cleanly with `53200`, while multi-row
    // 4 KB batches chunk within cap.
    {
      DbConfig tight_cfg;
      tight_cfg.data_dir = dir.Path();
      tight_cfg.sync_wal = false;
      tight_cfg.gc_interval_ms = 0;
      tight_cfg.max_query_memory_bytes = 1 * kMiB;
      auto db_res = Database::Open(tight_cfg);
      ASSERT_TRUE(db_res.ok()) << db_res.status().message();
      auto db = std::move(db_res).value();
      auto sess = db->CreateSession();

      auto oom = sess->Execute(
          "SELECT id, pad FROM wide_scan WHERE tag = 1");
      ASSERT_FALSE(oom.ok());
      EXPECT_EQ(oom.status().sql_state(), SqlState::OUT_OF_MEMORY)
          << oom.status().message();
      EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    }

    // Ample 8 MiB ceiling: succeeds on the 512 KiB row + 600 wide rows,
    // bills RawRowArena to QueryPeakBytes, and shrinks cleanly afterward.
    {
      DbConfig ok_cfg;
      ok_cfg.data_dir = dir.Path();
      ok_cfg.sync_wal = false;
      ok_cfg.gc_interval_ms = 0;
      ok_cfg.max_query_memory_bytes = 8 * kMiB;
      auto db_res = Database::Open(ok_cfg);
      ASSERT_TRUE(db_res.ok()) << db_res.status().message();
      auto db = std::move(db_res).value();
      auto sess = db->CreateSession();

      db->memory_pool()->ResetQueryPeakBytes();
      auto ok = sess->Execute(
          "SELECT id, pad FROM wide_scan WHERE tag = 1");
      ASSERT_TRUE(ok.ok()) << ok.status().message();
      EXPECT_EQ(ok.value().back().rows.size(), 61u);
      EXPECT_GE(db->memory_pool()->QueryPeakBytes(), 500 * kKiB);
      EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    }
  }

  // 2. PhysicalIndexScan bills `point_keys_` above 64 KiB via
  //    TrackedReservation while keeping small scans <= 64 KiB zero-overhead.
  {
    ScopedBlindSpotDir dir("index_scan_keys");
    DbConfig seed_cfg;
    seed_cfg.data_dir = dir.Path();
    seed_cfg.sync_wal = false;
    seed_cfg.gc_interval_ms = 0;
    auto db_res = Database::Open(seed_cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    {
      auto s = db->CreateSession();
      ASSERT_TRUE(
          s->Execute("CREATE TABLE idx_keys (id TEXT PRIMARY KEY, v INT NOT NULL)")
              .ok());
      ASSERT_TRUE(s->Execute("CREATE INDEX idx_keys_v ON idx_keys (v)").ok());
      ASSERT_TRUE(s->Execute(
                       "INSERT INTO idx_keys "
                       "SELECT repeat('K', 140) || g::TEXT, g "
                       "FROM generate_series(1, 2000) AS g")
                      .ok());
    }

    auto tbl_res = db->catalog()->GetTable("public", "idx_keys");
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    auto tbl = tbl_res.value();

    auto make_point_spec = [](size_t count) {
      PhysicalIndexScanSpec spec;
      spec.ranges.reserve(count);
      for (size_t i = 1; i <= count; ++i) {
        PhysicalIndexScanRange rng;
        rng.is_point_lookup = true;
        rng.eq_prefix_exprs.push_back(std::make_unique<PhysicalConstantExpr>(
            Value::MakeText(std::string(140, 'K') + std::to_string(i))));
        spec.ranges.push_back(std::move(rng));
      }
      return spec;
    };

    auto run_idx_scan = [&](size_t key_count, uint64_t pool_cap,
                            Status* out_status, uint64_t* out_rows,
                            uint64_t* out_peak) {
      RootMemoryPool pool(pool_cap);
      auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                          AccessMode::READ_ONLY);
      ASSERT_NE(txn, nullptr);
      ExecContext ctx;
      ctx.services.catalog = db->catalog();
      ctx.services.memory_pool = &pool;
      ctx.config.txn = txn.get();

      PhysicalIndexScan scan(tbl, make_point_spec(key_count), {0u, 1u},
                             txn.get(), &ctx);
      DataChunk chunk;
      chunk.Initialize(scan.OutputTypes(), kStandardVectorSize);
      *out_rows = 0;
      *out_status = Status::Ok();
      while (true) {
        auto res = scan.GetData(&chunk);
        if (!res.ok()) {
          *out_status = res.status();
          break;
        }
        if (res.value() == SourceResult::FINISHED) {
          break;
        }
        *out_rows += chunk.size();
      }
      scan.Close();
      *out_peak = pool.QueryPeakBytes();
      EXPECT_EQ(pool.QueryCurrentBytes(), 0u);
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    };

    // Small <= 64 KiB lookup pays zero TrackedReservation overhead.
    {
      Status st;
      uint64_t rows = 0;
      uint64_t peak = 0;
      run_idx_scan(/*key_count=*/200, /*pool_cap=*/256 * kKiB, &st, &rows,
                   &peak);
      ASSERT_TRUE(st.ok()) << st.message();
      EXPECT_EQ(rows, 200u);
      EXPECT_EQ(peak, 0u);
    }

    // 2,000 wide point keys (~320 KiB) under 256 KiB cap fails with `53200`.
    {
      Status st;
      uint64_t rows = 0;
      uint64_t peak = 0;
      run_idx_scan(/*key_count=*/2000, /*pool_cap=*/256 * kKiB, &st, &rows,
                   &peak);
      ASSERT_FALSE(st.ok());
      EXPECT_EQ(st.sql_state(), SqlState::OUT_OF_MEMORY) << st.message();
    }

    // Under 4 MiB cap, all 2,000 rows succeed and peak reflects > 64 KiB keys.
    {
      Status st;
      uint64_t rows = 0;
      uint64_t peak = 0;
      run_idx_scan(/*key_count=*/2000, /*pool_cap=*/4 * kMiB, &st, &rows, &peak);
      ASSERT_TRUE(st.ok()) << st.message();
      EXPECT_EQ(rows, 2000u);
      EXPECT_GT(peak, 200 * kKiB);
    }

    // Pre-reserve OOM BEFORE allocating 4,000 std::string slots (~96 KiB >
    // 64 KiB threshold) under an 80 KiB pool cap.
    {
      Status st;
      uint64_t rows = 0;
      uint64_t peak = 0;
      run_idx_scan(/*key_count=*/4000, /*pool_cap=*/80 * kKiB, &st, &rows,
                   &peak);
      ASSERT_FALSE(st.ok());
      EXPECT_EQ(st.sql_state(), SqlState::OUT_OF_MEMORY) << st.message();
      EXPECT_EQ(peak, 0u);
    }

    // Non-covering secondary index range scan collects PKs into
    // `batch_pk_keys_` inside `ExecuteRangeScanBatch` and syncs incrementally
    // so exceeding 128 KiB mid-batch fails cleanly with 0 leaked bytes.
    ASSERT_EQ(tbl->indexes.size(), 1u);
    auto run_range_idx_scan = [&](uint64_t pool_cap, Status* out_status,
                                  uint64_t* out_rows, uint64_t* out_peak) {
      RootMemoryPool pool(pool_cap);
      auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                          AccessMode::READ_ONLY);
      ASSERT_NE(txn, nullptr);
      ExecContext ctx;
      ctx.services.catalog = db->catalog();
      ctx.services.memory_pool = &pool;
      ctx.config.txn = txn.get();

      PhysicalIndexScanSpec spec;
      spec.index = tbl->indexes[0];
      spec.is_covering = false;
      PhysicalIndexScanRange rng;
      rng.range_low = IndexKeyBoundT<PhysicalExpr>{
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
          /*inclusive=*/true};
      spec.ranges.push_back(std::move(rng));

      PhysicalIndexScan scan(tbl, std::move(spec), {0u, 1u}, txn.get(), &ctx);
      DataChunk chunk;
      chunk.Initialize(scan.OutputTypes(), kStandardVectorSize);
      *out_rows = 0;
      *out_status = Status::Ok();
      while (true) {
        auto res = scan.GetData(&chunk);
        if (!res.ok()) {
          *out_status = res.status();
          break;
        }
        if (res.value() == SourceResult::FINISHED) {
          break;
        }
        *out_rows += chunk.size();
      }
      scan.Close();
      *out_peak = pool.QueryPeakBytes();
      EXPECT_EQ(pool.QueryCurrentBytes(), 0u);
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    };

    {
      Status st;
      uint64_t rows = 0;
      uint64_t peak = 0;
      run_range_idx_scan(/*pool_cap=*/128 * kKiB, &st, &rows, &peak);
      ASSERT_FALSE(st.ok());
      EXPECT_EQ(st.sql_state(), SqlState::OUT_OF_MEMORY) << st.message();
      EXPECT_LE(peak, 128 * kKiB);
    }

    {
      Status st;
      uint64_t rows = 0;
      uint64_t peak = 0;
      run_range_idx_scan(/*pool_cap=*/2 * kMiB, &st, &rows, &peak);
      ASSERT_TRUE(st.ok()) << st.message();
      EXPECT_EQ(rows, 2000u);
      EXPECT_GT(peak, 100 * kKiB);
    }
  }
}

TEST(MemoryBlindSpots, StatsAnalyzerWideVarlenDistinctKeysBounded) {
  ScopedBlindSpotDir dir("stats_wide_varlen");
  {
    DbConfig seed_cfg;
    seed_cfg.data_dir = dir.Path();
    seed_cfg.sync_wal = false;
    seed_cfg.gc_interval_ms = 0;
    auto seed_db = Database::Open(seed_cfg);
    ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
    auto s = seed_db.value()->CreateSession();
    ASSERT_TRUE(s->Execute(
                     "CREATE TABLE wide_stats (id INT PRIMARY KEY, "
                     "body TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO wide_stats "
                     "SELECT g, g::TEXT || '_' || repeat('S', 10200) "
                     "FROM generate_series(1, 5000) AS g")
                    .ok());
  }

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 8 * kMiB;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  db->memory_pool()->ResetQueryPeakBytes();
  auto res = sess->Execute("ANALYZE wide_stats");
  ASSERT_TRUE(res.ok()) << res.status().message();

  // 8-byte XXH3_64bits hashes for 5,000 keys occupy well under 1 MiB rather
  // than ~50 MiB of raw TEXT strings, while billing StatsAnalyzer reservoirs
  // cleanly through QueryMemoryPool.
  EXPECT_GT(db->memory_pool()->QueryPeakBytes(), 0u);
  EXPECT_LT(db->memory_pool()->QueryPeakBytes(), 4 * kMiB);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  auto tbl_res = db->catalog()->GetTable("public", "wide_stats");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto stats_opt = db->catalog()->GetTableStats(tbl_res.value()->table_id);
  ASSERT_TRUE(stats_opt.has_value());
  EXPECT_EQ(stats_opt->row_count, 5000u);
  EXPECT_EQ(stats_opt->column_stats[1].ndv, 5000u);
}

TEST(MemoryBlindSpots, MultiIndexScanWithoutFallbackSpillsOrFailsCleanly) {
  ScopedBlindSpotDir dir("multi_index_spill");
  {
    DbConfig seed_cfg;
    seed_cfg.data_dir = dir.Path();
    seed_cfg.sync_wal = false;
    seed_cfg.gc_interval_ms = 0;
    auto seed_db = Database::Open(seed_cfg);
    ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
    auto s = seed_db.value()->CreateSession();
    ASSERT_TRUE(s->Execute(
                     "CREATE TABLE mis_t ("
                     "  id TEXT PRIMARY KEY, grp INT NOT NULL, tag INT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_mis_grp ON mis_t (grp)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_mis_tag ON mis_t (tag)").ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO mis_t "
                     "SELECT repeat('M', 200) || g::TEXT, 1, 1 "
                     "FROM generate_series(1, 2000) AS g")
                    .ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO mis_t "
                     "SELECT repeat('Z', 200) || g::TEXT, 1, 2 "
                     "FROM generate_series(1, 1000) AS g")
                    .ok());
  }

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.work_mem_bytes = 32 * kKiB;
  cfg.max_query_memory_bytes = 256 * kKiB;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto tbl_res = db->catalog()->GetTable("public", "mis_t");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto tbl = tbl_res.value();
  ASSERT_EQ(tbl->indexes.size(), 2u);

  auto make_branches = [&]() {
    std::vector<PhysicalIndexScanSpec> branches;
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      PhysicalIndexScanSpec spec;
      spec.index = idx;
      PhysicalIndexScanRange rng;
      rng.eq_prefix_exprs.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));
      spec.ranges.push_back(std::move(rng));
      branches.push_back(std::move(spec));
    }
    return branches;
  };

  auto run_mis = [&](MultiIndexCombineOp op, bool with_spill_engine,
                     Status* out_status, uint64_t* out_rows,
                     uint64_t* out_peak) {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    db->memory_pool()->ResetQueryPeakBytes();

    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.services.spill_engine =
        with_spill_engine ? db->spill_engine() : nullptr;
    ctx.config.txn = txn.get();
    ctx.config.work_mem_bytes = 32 * kKiB;
    ctx.config.spill_dir = with_spill_engine ? db->spill_dir() : std::string{};
    ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    PhysicalMultiIndexScan scan(tbl, op, make_branches(), {0u},
                                /*fallback_predicate=*/nullptr, txn.get(),
                                &ctx);
    DataChunk chunk;
    chunk.Initialize(scan.OutputTypes(), kStandardVectorSize);
    *out_rows = 0;
    *out_status = Status::Ok();
    std::string prev_pk;
    while (true) {
      auto res = scan.GetData(&chunk);
      if (!res.ok()) {
        *out_status = res.status();
        break;
      }
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        const std::string cur_pk(chunk.data(0).GetText(r));
        EXPECT_GT(cur_pk, prev_pk);
        prev_pk = cur_pk;
      }
      *out_rows += chunk.size();
    }
    scan.Close();
    *out_peak = db->memory_pool()->QueryPeakBytes();
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  };

  // 1. BITMAP_OR without `fallback_predicate_` spills excess PKs and stays
  //    strictly below `max_query_memory_bytes` (`256 KiB`).
  {
    Status st;
    uint64_t rows = 0;
    uint64_t peak = 0;
    run_mis(MultiIndexCombineOp::BITMAP_OR, /*with_spill_engine=*/true, &st,
            &rows, &peak);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(rows, 3000u);
    EXPECT_LE(peak, 256 * kKiB);
  }

  // 2. BITMAP_AND without `fallback_predicate_` spills excess branch PKs and
  //    streams exact sorted intersection across asymmetric branches within cap.
  {
    Status st;
    uint64_t rows = 0;
    uint64_t peak = 0;
    run_mis(MultiIndexCombineOp::BITMAP_AND, /*with_spill_engine=*/true, &st,
            &rows, &peak);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(rows, 2000u);
    EXPECT_LE(peak, 256 * kKiB);
  }

  // 3. Without `fallback_predicate_` AND without `SpillEngine`, must fail
  //    cleanly with `53200 OUT_OF_MEMORY` (no silent `Reserve()` bypass).
  {
    Status st;
    uint64_t rows = 0;
    uint64_t peak = 0;
    run_mis(MultiIndexCombineOp::BITMAP_OR, /*with_spill_engine=*/false, &st,
            &rows, &peak);
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::OUT_OF_MEMORY) << st.message();
  }
}

TEST(MemoryBlindSpots, HashJoinSingleKeySkewBoundedByCap) {
  ScopedBlindSpotDir dir("hash_join_skew");
  {
    DbConfig seed_cfg;
    seed_cfg.data_dir = dir.Path();
    seed_cfg.sync_wal = false;
    seed_cfg.gc_interval_ms = 0;
    auto seed_db = Database::Open(seed_cfg);
    ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
    auto s = seed_db.value()->CreateSession();
    ASSERT_TRUE(s->Execute(
                     "CREATE TABLE hj_skew_b ("
                     "  id INT PRIMARY KEY, k INT NOT NULL, pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute(
                     "CREATE TABLE hj_skew_p ("
                     "  id INT PRIMARY KEY, k INT NOT NULL, pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO hj_skew_b "
                     "SELECT g, 42, repeat('B', 64) "
                     "FROM generate_series(1, 50000) AS g")
                    .ok());
    ASSERT_TRUE(s->Execute(
                     "INSERT INTO hj_skew_p "
                     "SELECT g, 42, repeat('P', 32) "
                     "FROM generate_series(1, 20) AS g")
                    .ok());
  }

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.work_mem_bytes = 64 * kKiB;
  cfg.max_query_memory_bytes = 1 * kMiB;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto build_tbl_res = db->catalog()->GetTable("public", "hj_skew_b");
  auto probe_tbl_res = db->catalog()->GetTable("public", "hj_skew_p");
  ASSERT_TRUE(build_tbl_res.ok());
  ASSERT_TRUE(probe_tbl_res.ok());
  auto build_tbl = build_tbl_res.value();
  auto probe_tbl = probe_tbl_res.value();

  auto run_skew_case = [&](uint64_t work_mem, uint64_t min_slice_rows,
                           uint64_t max_expected_peak) {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    db->memory_pool()->ResetQueryPeakBytes();

    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.services.spill_engine = db->spill_engine();
    ctx.config.txn = txn.get();
    ctx.config.work_mem_bytes = work_mem;
    ctx.config.spill_dir = db->spill_dir();
    ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::INNER;
    state->output_build_first = true;
    state->build_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::TEXT}};
    state->probe_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::TEXT}};
    state->output_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT},
    };

    std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
    build_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        1u, LogicalType{TypeId::INT4}, "k"));
    std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;
    probe_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        1u, LogicalType{TypeId::INT4}, "k"));

    {
      auto build_scan = std::make_unique<PhysicalSeqScan>(
          build_tbl, std::vector<uint32_t>{0u, 1u, 2u}, txn.get(),
          std::vector<RuntimeFilterProbeSpec>{}, &ctx);
      auto build_sink = std::make_unique<HashJoinBuildSink>(
          state, std::move(build_keys), &ctx);
      Pipeline build_pipe(std::move(build_scan), {}, std::move(build_sink),
                          nullptr, {}, nullptr, nullptr, &ctx);
      ASSERT_TRUE(build_pipe.Execute().ok());
    }

    ASSERT_TRUE(state->spilled);

    {
      auto probe_scan = std::make_unique<PhysicalSeqScan>(
          probe_tbl, std::vector<uint32_t>{0u, 1u, 2u}, txn.get(),
          std::vector<RuntimeFilterProbeSpec>{}, &ctx);
      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(std::make_unique<HashJoinProbeOp>(
          state, std::move(probe_keys), /*residual=*/nullptr, &ctx));
      Pipeline probe_pipe(std::move(probe_scan), std::move(ops), nullptr,
                          nullptr, {}, nullptr, nullptr, &ctx);

      DataChunk out;
      out.Initialize(state->output_types, kStandardVectorSize);
      uint64_t total_rows = 0;
      while (true) {
        auto pull = probe_pipe.PullNextChunk(&out);
        ASSERT_TRUE(pull.ok()) << pull.status().message();
        if (pull.value() == SourceResult::FINISHED) {
          break;
        }
        total_rows += out.size();
      }
      probe_pipe.CloseStream();
      EXPECT_EQ(total_rows, 50000ULL * 20ULL);
    }

    EXPECT_GT(state->skew_slice_count, 0u);
    EXPECT_GT(state->skew_max_build_rows, min_slice_rows);
    state.reset();
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());

    EXPECT_LE(db->memory_pool()->QueryPeakBytes(), max_expected_peak);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
  };

  // Tight `work_mem <= 128 KiB` fills already-allocated blocks instead of
  // breaking into 1-row build slices, while keeping peaks bounded.
  run_skew_case(/*work_mem=*/64 * kKiB, /*min_slice_rows=*/50u,
                /*max_expected_peak=*/512 * kKiB);
  run_skew_case(/*work_mem=*/128 * kKiB, /*min_slice_rows=*/100u,
                /*max_expected_peak=*/512 * kKiB);

  // When `work_mem > 128 KiB`, impending 64 KiB block allocations stop cleanly
  // before overshooting `max_query_memory_bytes`.
  run_skew_case(/*work_mem=*/4 * kMiB, /*min_slice_rows=*/100u,
                /*max_expected_peak=*/1 * kMiB);
}

}  // namespace
}  // namespace rocksql
