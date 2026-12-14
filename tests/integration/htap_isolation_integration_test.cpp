// =============================================================================
// tests/integration/htap_isolation_integration_test.cpp — HTAP Isolation
// =============================================================================
//
// Mixed-workload HTAP stress integration test exercising all four isolation
// pillars simultaneously:
//   - H1: Tight 4 MiB shared RocksDB Block Cache + 8 MiB WriteBufferManager +
//     cold `fill_cache = false` scans for OLAP, ANALYZE, AUTO-ANALYZE, and
//     CREATE INDEX backfills.
//   - H2: Background `GcLoop` (50ms ticks) running alongside pinned OLAP
//     snapshots and continuous OLTP updates + Prefix-Bloom conflict checks.
//   - H3: Unified `CooperativeScheduler` with runtime MLFQ demotion
//     (`L0_OLTP -> L1_INTERACTIVE -> L2_OLAP`), `olap_max_cores = 2`,
//     concurrent OLAP storm (analyzed + unanalyzed tables, `BEGIN; <OLAP>`,
//     `generate_series`), `PortalSuspended` streaming cursor with zero
//     mid-stream `53300`, and parallel `HashJoin`/`HashAgg`/`Sort` alongside
//     auto-commit OLTP threads.
//   - H4: O(1) reverse-FK lookups on OLTP `UPDATE`s, non-blocking `CREATE INDEX`
//     & `ANALYZE`, and per-object `_rowid` / `SEQUENCE` chunk rollovers.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

class TempDbDir {
 public:
  explicit TempDbDir(std::string_view prefix) {
    const auto tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + tag);
    std::filesystem::remove_all(path_);
  }

  ~TempDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

TEST(HtapIsolationIntegrationTest,
     MixedHtapStormOltpLatencyCacheGcAndCatalogNonBlocking) {
  TempDbDir tmp("rocksql_p6_1_htap_int");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 50;
  cfg.auto_analyze_interval_ms = 50;
  cfg.auto_analyze_threshold = 25;
  cfg.block_cache_bytes = 4ULL * 1024ULL * 1024ULL;
  cfg.rocksdb_write_buffer_bytes = 8ULL * 1024ULL * 1024ULL;
  cfg.rocksdb_max_background_jobs = 2;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 2;
  cfg.max_parallel_workers_per_gather = 4;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE oltp_acct ("
                              "id INT PRIMARY KEY, bal INT, tag TEXT)")
                    .ok());
    ASSERT_TRUE(
        setup
            ->Execute(
                "CREATE TABLE oltp_audit ("
                "aid INT PRIMARY KEY, acct_id INT REFERENCES oltp_acct(id))")
            .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO oltp_acct "
                              "SELECT g, 1000, 'acct_' || g::TEXT "
                              "FROM generate_series(1, 200) AS g")
                    .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO oltp_audit "
                              "SELECT g, g FROM generate_series(1, 200) AS g")
                    .ok());

    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE olap_dim ("
                              "dk INT PRIMARY KEY, grp INT, label TEXT)")
                    .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO olap_dim "
                              "SELECT g, g % 10, repeat('D', 64) || g::TEXT "
                              "FROM generate_series(1, 200) AS g")
                    .ok());

    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE olap_fact ("
                              "id INT PRIMARY KEY, dk INT, amt INT, pad TEXT)")
                    .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO olap_fact "
                              "SELECT g, ((g - 1) % 200) + 1, (g % 97) + 1, "
                              "       repeat('F', 180) || g::TEXT "
                              "FROM generate_series(1, 5000) AS g")
                    .ok());

    ASSERT_TRUE(
        setup->Execute("CREATE TABLE keyless_log (worker INT, seq_v BIGINT)")
            .ok());
    ASSERT_TRUE(setup->Execute("CREATE SEQUENCE ord_seq START 1").ok());

    ASSERT_TRUE(setup->Execute("ANALYZE oltp_acct").ok());
    ASSERT_TRUE(setup->Execute("ANALYZE olap_dim").ok());
    ASSERT_TRUE(setup->Execute("ANALYZE olap_fact").ok());
  }

  // Compute exact analytical baseline before starting the concurrent storm.
  int64_t expected_fact_count = 0;
  int64_t expected_fact_sum = 0;
  {
    auto base_sess = db->CreateSession();
    auto r = base_sess->Execute(
        "SELECT COUNT(*), SUM(f.amt) "
        "FROM olap_fact f JOIN olap_dim d ON f.dk = d.dk");
    ASSERT_TRUE(r.ok()) << r.status().message();
    expected_fact_count = r.value()[0].rows[0][0].GetInt8();
    expected_fact_sum = r.value()[0].rows[0][1].GetInt8();
    ASSERT_EQ(expected_fact_count, 5000);
    ASSERT_GT(expected_fact_sum, 0);
  }

  std::mutex err_mu;
  std::vector<std::string> errors;
  auto record_error = [&](const std::string& msg) {
    std::lock_guard<std::mutex> lk(err_mu);
    errors.push_back(msg);
  };

  std::atomic<int> oltp_ops_done{0};
  std::atomic<int> olap_ops_done{0};

  // 4 concurrent heavy OLAP workers saturating `olap_max_cores=2`.
  std::vector<std::thread> threads;
  for (int w = 0; w < 4; ++w) {
    threads.emplace_back([&, w]() {
      auto s = db->CreateSession();
      for (int iter = 0; iter < 5; ++iter) {
        const std::string sql =
            (iter % 2 == 0)
                ? "SELECT COUNT(*), SUM(f.amt) "
                  "FROM olap_fact f JOIN olap_dim d ON f.dk = d.dk"
                : "WITH agg AS ("
                  "  SELECT d.grp, COUNT(*) AS cnt, SUM(f.amt) AS s "
                  "  FROM olap_fact f JOIN olap_dim d ON f.dk = d.dk "
                  "  GROUP BY d.grp"
                  ") SELECT SUM(cnt), SUM(s) FROM agg";
        auto r = s->Execute(sql);
        if (!r.ok()) {
          record_error("OLAP worker " + std::to_string(w) + ": " +
                       r.status().message());
          return;
        }
        const int64_t cnt = r.value()[0].rows[0][0].GetInt8();
        const int64_t sum = r.value()[0].rows[0][1].GetInt8();
        if (cnt != expected_fact_count || sum != expected_fact_sum) {
          record_error("OLAP mismatch: cnt=" + std::to_string(cnt) +
                       " sum=" + std::to_string(sum));
          return;
        }
        olap_ops_done.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  // 1 streaming Extended Query `PortalSuspended` OLAP worker verifying burst
  // slot release across pauses.
  threads.emplace_back([&]() {
    auto s = db->CreateSession();
    if (Status st = s->Parse(
            "p_stream", "SELECT id, dk, amt FROM olap_fact ORDER BY id", {});
        !st.ok()) {
      record_error("Parse stream: " + st.message());
      return;
    }
    if (Status st = s->BindText("portal_s", "p_stream", {}); !st.ok()) {
      record_error("Bind stream: " + st.message());
      return;
    }
    uint64_t total = 0;
    for (int page = 0; page < 5; ++page) {
      uint64_t fetched = 0;
      wire_detail::PgWireBatchSink sink;
      auto b =
          s->ExecutePortalBatch("portal_s", /*max_rows=*/25,
                                /*is_first_batch=*/(page == 0), &fetched, sink);
      if (!b.ok()) {
        record_error("ExecutePortalBatch: " + b.status().message());
        return;
      }
      total += fetched;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (total != 125u) {
      record_error("Expected 125 streamed rows, got " + std::to_string(total));
    }
    (void)s->ClosePortal("portal_s");
  });

  // 1 concurrent DDL (`CREATE INDEX` + `ANALYZE`) thread on `olap_fact`.
  threads.emplace_back([&]() {
    auto s = db->CreateSession();
    if (auto r = s->Execute("CREATE INDEX idx_fact_dk ON olap_fact (dk)");
        !r.ok()) {
      record_error("CREATE INDEX: " + r.status().message());
      return;
    }
    if (auto r = s->Execute("ANALYZE olap_fact"); !r.ok()) {
      record_error("ANALYZE: " + r.status().message());
      return;
    }
  });

  // 3 concurrent OLTP threads executing PK point reads, PK point updates
  // (exercising O(1) reverse FK check against `oltp_audit`), keyless `_rowid`
  // inserts, and `nextval('ord_seq')` calls.
  for (int w = 0; w < 3; ++w) {
    threads.emplace_back([&, w]() {
      auto s = db->CreateSession();
      for (int i = 0; i < 40; ++i) {
        const int acct_id = 1 + ((w * 53 + i) % 200);
        auto sel = s->Execute("SELECT bal FROM oltp_acct WHERE id = " +
                              std::to_string(acct_id));
        if (!sel.ok() || sel.value()[0].rows.size() != 1u) {
          record_error("OLTP SELECT failed");
          return;
        }

        // Disjoint PK stripe per OLTP worker so updates never hit 40001.
        const int upd_id = 1 + w * 60 + (i % 50);
        auto upd = s->Execute("UPDATE oltp_acct SET bal = bal + 1 WHERE id = " +
                              std::to_string(upd_id));
        if (!upd.ok()) {
          record_error("OLTP UPDATE failed: " + upd.status().message());
          return;
        }

        auto ins = s->Execute("INSERT INTO keyless_log VALUES (" +
                              std::to_string(w) + ", nextval('ord_seq'))");
        if (!ins.ok()) {
          record_error("OLTP keyless+seq INSERT failed: " +
                       ins.status().message());
          return;
        }
        oltp_ops_done.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  ASSERT_TRUE(errors.empty()) << errors[0];
  EXPECT_EQ(oltp_ops_done.load(std::memory_order_relaxed), 120);
  EXPECT_EQ(olap_ops_done.load(std::memory_order_relaxed), 20);
  const CooperativeSchedulerStats sched_stats = db->scheduler()->GetStats();
  // Background `AUTO-ANALYZE` (`auto_analyze_interval_ms = 50`) may still be
  // executing a periodic `L2_OLAP` pass within `olap_max_cores` (briefly
  // holding its `StatsAnalyzer` query pool until the ~1 ms tick finishes).
  EXPECT_LE(sched_stats.active_compute_threads, sched_stats.compute_cores);
  EXPECT_EQ(sched_stats.active_l1_threads, 0u);
  EXPECT_LE(sched_stats.active_l2_threads, sched_stats.olap_max_cores);
  EXPECT_GT(sched_stats.demotions_l0_to_l1, 0u);
  {
    const auto idle_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (db->memory_pool()->QueryCurrentBytes() != 0u &&
           std::chrono::steady_clock::now() < idle_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Verify exact keyless insert + sequence integrity after the concurrent run.
  {
    auto verify = db->CreateSession();
    auto cnt = verify->Execute(
        "SELECT COUNT(*), COUNT(DISTINCT seq_v) FROM keyless_log");
    ASSERT_TRUE(cnt.ok()) << cnt.status().message();
    EXPECT_EQ(cnt.value()[0].rows[0][0].GetInt8(), 120);
    EXPECT_EQ(cnt.value()[0].rows[0][1].GetInt8(), 120);
  }
}

}  // namespace
}  // namespace rocksql
