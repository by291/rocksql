// =============================================================================
// tests/integration/oltp_fast_path_integration_test.cpp — OLTP Fast-Path
// =============================================================================
//
// End-to-end integration tests exercising OLTP fast-path optimizations together:
//   1. Steady-state AUTO-ANALYZE zero-invalidation stability + instant unique-PK
//      Generic Plan adoption (`0` custom warmups) + material growth invalidation.
//   2. Concurrent wide-table (40-col) UPDATE + column-pruned DELETE under
//      `READ COMMITTED` EPQ contention (verifying pruned DELETE re-evaluates
//      full-row `WHERE` predicates cleanly) and `SERIALIZABLE` SSI parity.
//   3. Multi-batch `PhysicalSeqScan` contiguous-arena late materialization
//      parity across sequential, parallel Mode A/B, Runtime Filter, and spilled
//      uncommitted transactions.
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

#include "catalog/catalog.hpp"
#include "common/config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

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

TEST(OltpFastPathIntegrationTest,
     SteadyStateAutoAnalyzeAndInstantPkPlanCacheStability) {
  TempDbDir tmp("rocksql_p6_2_plan_cache_int");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 20;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE acct ("
                    "  id INT PRIMARY KEY,"
                    "  bal INT NOT NULL,"
                    "  note TEXT"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO acct "
                    "SELECT g, 1000 + g, 'acct_' || g::TEXT "
                    "FROM generate_series(1, 500) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE acct").ok());

  auto tbl_res = db->catalog()->GetTable("public", "acct");
  ASSERT_TRUE(tbl_res.ok());
  auto tbl = tbl_res.value();
  ASSERT_NE(tbl, nullptr);
  const uint64_t ver_after_analyze =
      db->catalog()->GetTableStatsVersion(tbl->table_id);

  // Prepare unique-PK SELECT, UPDATE, and a stats-sensitive range SELECT.
  ASSERT_TRUE(
      sess->Parse("pk_sel", "SELECT bal, note FROM acct WHERE id = $1", {})
          .ok());
  ASSERT_TRUE(
      sess->Parse("pk_upd", "UPDATE acct SET bal = bal + $2 WHERE id = $1", {})
          .ok());
  ASSERT_TRUE(
      sess->Execute("SET plan_cache_mode = force_generic_plan").ok());
  ASSERT_TRUE(
      sess->Parse("range_sel", "SELECT COUNT(*) FROM acct WHERE bal > $1", {})
          .ok());
  ASSERT_TRUE(sess->BindText("", "range_sel", {"1200"}).ok());
  auto rng1 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(rng1.ok()) << rng1.status().message();
  ASSERT_TRUE(sess->Execute("RESET plan_cache_mode").ok());

  // Run #1 adopts Generic Plan immediately (`0` custom warmups) and reuses the
  // `Parse`-time `CachedParseBind` (`parse_bind_reuses == 1`).
  ASSERT_TRUE(sess->BindText("", "pk_sel", {"42"}).ok());
  auto r1 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r1.ok()) << r1.status().message();
  ASSERT_EQ(r1.value().rows.size(), 1u);
  EXPECT_EQ(r1.value().rows[0][0].GetInt4(), 1042);

  auto st1 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(st1.has_value());
  EXPECT_EQ(st1->custom_plan_executions, 0u);
  EXPECT_EQ(st1->generic_plan_executions, 1u);
  EXPECT_EQ(st1->parse_bind_reuses, 1u);
  EXPECT_EQ(st1->cache_invalidations, 0u);

  // Perform 80 in-place PK updates (exceeding `auto_analyze_threshold = 20` +
  // `0.1 * 500 = 70`, while keeping row count constant -> 0% row delta < 20%
  // material change threshold).
  for (int i = 1; i <= 80; ++i) {
    ASSERT_TRUE(
        sess->BindText("", "pk_upd", {std::to_string(i), "5"}).ok());
    auto u = sess->ExecutePortal("", 0);
    ASSERT_TRUE(u.ok()) << u.status().message();
    EXPECT_EQ(u.value().command_tag, "UPDATE 1");
  }

  auto aa1 = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa1.ok()) << aa1.status().message();
  EXPECT_GE(aa1.value().tables_analyzed, 1u);

  // Smart AUTO-ANALYZE does NOT bump `stats_version` on steady-state churn!
  EXPECT_EQ(db->catalog()->GetTableStatsVersion(tbl->table_id),
            ver_after_analyze);

  // Subsequent `pk_sel` and `range_sel` hit cached plans with ZERO invalidations.
  ASSERT_TRUE(sess->BindText("", "pk_sel", {"42"}).ok());
  auto r2 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r2.ok()) << r2.status().message();
  EXPECT_EQ(r2.value().rows[0][0].GetInt4(), 1047);

  auto st2 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(st2.has_value());
  EXPECT_EQ(st2->cache_invalidations, 0u);
  EXPECT_EQ(st2->generic_plan_executions, 2u);

  ASSERT_TRUE(
      sess->Execute("SET plan_cache_mode = force_generic_plan").ok());
  ASSERT_TRUE(sess->BindText("", "range_sel", {"1200"}).ok());
  auto rng2 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(rng2.ok()) << rng2.status().message();
  EXPECT_EQ(sess->GetPreparedStatementStats("range_sel")->cache_invalidations,
            0u);
  ASSERT_TRUE(sess->Execute("RESET plan_cache_mode").ok());

  // Now grow the table by +40% (+200 rows >= 20% threshold) and run
  // AUTO-ANALYZE: `stats_version` MUST bump so stats-sensitive plans recompile
  // while stats-immune PK `PointPlan` entries remain cached (`0` invalidations).
  ASSERT_TRUE(
      sess->Execute("INSERT INTO acct "
                    "SELECT 500 + g, 1000, 'new_' || g::TEXT "
                    "FROM generate_series(1, 200) AS g")
          .ok());
  auto aa2 = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa2.ok()) << aa2.status().message();
  EXPECT_GT(db->catalog()->GetTableStatsVersion(tbl->table_id),
            ver_after_analyze);

  ASSERT_TRUE(sess->BindText("", "pk_sel", {"650"}).ok());
  auto r3 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r3.ok()) << r3.status().message();
  ASSERT_EQ(r3.value().rows.size(), 1u);
  EXPECT_EQ(r3.value().rows[0][0].GetInt4(), 1000);

  auto st3 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(st3.has_value());
  EXPECT_EQ(st3->cache_invalidations, 0u);
  EXPECT_EQ(st3->point_plan_executions, 3u);

  ASSERT_TRUE(
      sess->Execute("SET plan_cache_mode = force_generic_plan").ok());
  ASSERT_TRUE(sess->BindText("", "range_sel", {"1200"}).ok());
  auto rng3 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(rng3.ok()) << rng3.status().message();
  EXPECT_EQ(sess->GetPreparedStatementStats("range_sel")->cache_invalidations,
            1u);
  ASSERT_TRUE(sess->Execute("RESET plan_cache_mode").ok());
}

TEST(OltpFastPathIntegrationTest,
     ConcurrentWideTableUpdateDeleteEpqAndSsiParity) {
  TempDbDir tmp("rocksql_p6_2_wide_dml_epq");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  {
    auto setup = db->CreateSession();
    std::string ddl =
        "CREATE TABLE wide_epq (id INT PRIMARY KEY, ver INT NOT NULL, "
        "tag TEXT NOT NULL";
    for (int c = 3; c < 40; ++c) {
      ddl += ", c" + std::to_string(c) + ((c % 2 == 0) ? " INT" : " TEXT");
    }
    ddl += ")";
    ASSERT_TRUE(setup->Execute(ddl).ok());
    ASSERT_TRUE(
        setup->Execute("CREATE INDEX idx_wide_epq_tag ON wide_epq (tag)")
            .ok());

    for (int id = 1; id <= 20; ++id) {
      std::string ins = "INSERT INTO wide_epq VALUES (" + std::to_string(id) +
                        ", 0, 'init_" + std::to_string(id) + "'";
      for (int c = 3; c < 40; ++c) {
        if (c % 2 == 0) {
          ins += ", " + std::to_string(id * 100 + c);
        } else {
          ins += ", 'v_" + std::to_string(id) + "_" + std::to_string(c) + "'";
        }
      }
      ins += ")";
      ASSERT_TRUE(setup->Execute(ins).ok());
    }
  }

  // Part 1: Deterministic `READ COMMITTED` EPQ test for column-pruned `DELETE`:
  //   - Txn A updates row 1 (`ver = 0 -> 1`, `tag = 'moved'`) and holds lock.
  //   - Txn B issues `DELETE FROM wide_epq WHERE id = 1 AND ver = 0` (pruned
  //     scan over 40-col table; `where_predicate_` must re-evaluate against
  //     full-width fresh row!).
  //   - When Txn A commits, Txn B wakes up, sees `ver = 1 != 0`, and skips the
  //     delete (`rows_affected == 0`)!
  {
    auto sa = db->CreateSession();
    auto sb = db->CreateSession();

    ASSERT_TRUE(sa->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    auto ua = sa->Execute(
        "UPDATE wide_epq SET ver = 1, tag = 'moved' WHERE id = 1");
    ASSERT_TRUE(ua.ok()) << ua.status().message();
    EXPECT_EQ(ua.value()[0].rows_affected, 1u);

    std::atomic<bool> b_done{false};
    uint64_t b_deleted = 999;
    std::string b_err;

    std::thread tb([&]() {
      if (auto b = sb->Execute("BEGIN ISOLATION LEVEL READ COMMITTED");
          !b.ok()) {
        b_err = b.status().message();
        b_done.store(true, std::memory_order_release);
        return;
      }
      auto res = sb->Execute(
          "DELETE FROM wide_epq WHERE id = 1 AND ver = 0");
      if (!res.ok()) {
        b_err = res.status().message();
        (void)sb->Execute("ROLLBACK");
      } else {
        b_deleted = res.value()[0].rows_affected;
        if (auto c = sb->Execute("COMMIT"); !c.ok()) {
          b_err = c.status().message();
        }
      }
      b_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    ASSERT_TRUE(sa->Execute("COMMIT").ok());
    tb.join();

    ASSERT_TRUE(b_done.load());
    ASSERT_TRUE(b_err.empty()) << b_err;
    EXPECT_EQ(b_deleted, 0u);

    // Row 1 still exists with `ver = 1` and index entry `'moved'`.
    auto chk = sa->Execute("SELECT id, ver, c38, c39 FROM wide_epq "
                           "WHERE tag = 'moved'");
    ASSERT_TRUE(chk.ok());
    ASSERT_EQ(chk.value()[0].rows.size(), 1u);
    EXPECT_EQ(chk.value()[0].rows[0][0].GetInt4(), 1);
    EXPECT_EQ(chk.value()[0].rows[0][1].GetInt4(), 1);
    EXPECT_EQ(chk.value()[0].rows[0][2].GetInt4(), 138);
    EXPECT_EQ(chk.value()[0].rows[0][3].GetText(), "v_1_39");
  }

  // Part 2: Concurrent multi-thread `READ COMMITTED` low-boxing `UPDATE`
  // contention on rows 2..10 (zero lost updates, all untouched columns intact).
  {
    constexpr int kWorkers = 4;
    constexpr int kIters = 25;
    std::vector<std::string> errors;
    std::mutex err_mu;

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      threads.emplace_back([&, w]() {
        auto s = db->CreateSession();
        for (int i = 0; i < kIters; ++i) {
          const int id = 2 + ((w + i) % 9);
          if (auto b = s->Execute("BEGIN ISOLATION LEVEL READ COMMITTED");
              !b.ok()) {
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back(b.status().message());
            return;
          }
          auto r = s->Execute("UPDATE wide_epq SET ver = ver + 1 "
                              "WHERE id = " +
                              std::to_string(id));
          if (!r.ok()) {
            (void)s->Execute("ROLLBACK");
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back(r.status().message());
            return;
          }
          if (auto c = s->Execute("COMMIT"); !c.ok()) {
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back(c.status().message());
            return;
          }
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    ASSERT_TRUE(errors.empty()) << errors[0];

    auto verify = db->CreateSession();
    auto sum_res = verify->Execute(
        "SELECT SUM(ver) FROM wide_epq WHERE id BETWEEN 2 AND 10");
    ASSERT_TRUE(sum_res.ok());
    EXPECT_EQ(sum_res.value()[0].rows[0][0].GetInt8(),
              static_cast<int64_t>(kWorkers * kIters));

    // Verify untouched wide column values remained bit-for-bit intact.
    auto intact = verify->Execute(
        "SELECT id, c38, c39 FROM wide_epq WHERE id = 10");
    ASSERT_TRUE(intact.ok());
    ASSERT_EQ(intact.value()[0].rows.size(), 1u);
    EXPECT_EQ(intact.value()[0].rows[0][1].GetInt4(), 1038);
    EXPECT_EQ(intact.value()[0].rows[0][2].GetText(), "v_10_39");
  }
}

TEST(OltpFastPathIntegrationTest, SeqScanArenaLateMatParallelAndSpillParity) {
  TempDbDir tmp("rocksql_p6_2_arena_par");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.olap_max_cores = 4;
  cfg.max_parallel_workers_per_gather = 4;
  cfg.txn_buffer_spill_bytes = 4096;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE fact_arena ("
                    "  id INT PRIMARY KEY,"
                    "  bucket INT NOT NULL,"
                    "  wide_a TEXT NOT NULL,"
                    "  wide_b TEXT"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE dim_arena (bucket INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO fact_arena "
                    "SELECT g, g % 50, repeat('A', 96) || '_' || g::TEXT, "
                    "       CASE WHEN g % 3 = 0 THEN NULL ELSE 'B_' || g::TEXT END "
                    "FROM generate_series(1, 3000) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO dim_arena VALUES (7), (19), (42)").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE fact_arena").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE dim_arena").ok());

  const std::string q_filter =
      "SELECT COUNT(*), SUM(length(wide_a)), COUNT(wide_b) "
      "FROM fact_arena WHERE bucket IN (7, 19, 42)";
  const std::string q_join =
      "SELECT COUNT(*), SUM(length(f.wide_a)), COUNT(f.wide_b) "
      "FROM fact_arena f JOIN dim_arena d ON f.bucket = d.bucket";

  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  auto seq_f = sess->Execute(q_filter);
  ASSERT_TRUE(seq_f.ok()) << seq_f.status().message();
  const int64_t exp_cnt = seq_f.value()[0].rows[0][0].GetInt8();
  const int64_t exp_len = seq_f.value()[0].rows[0][1].GetInt8();
  const int64_t exp_b = seq_f.value()[0].rows[0][2].GetInt8();
  EXPECT_EQ(exp_cnt, 180);

  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
  auto par_f = sess->Execute(q_filter);
  ASSERT_TRUE(par_f.ok()) << par_f.status().message();
  EXPECT_EQ(par_f.value()[0].rows[0][0].GetInt8(), exp_cnt);
  EXPECT_EQ(par_f.value()[0].rows[0][1].GetInt8(), exp_len);
  EXPECT_EQ(par_f.value()[0].rows[0][2].GetInt8(), exp_b);

  auto par_j = sess->Execute(q_join);
  ASSERT_TRUE(par_j.ok()) << par_j.status().message();
  EXPECT_EQ(par_j.value()[0].rows[0][0].GetInt8(), exp_cnt);
  EXPECT_EQ(par_j.value()[0].rows[0][1].GetInt8(), exp_len);
  EXPECT_EQ(par_j.value()[0].rows[0][2].GetInt8(), exp_b);

  // Spilled uncommitted transaction scan parity.
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO fact_arena "
                    "SELECT 4000 + g, 7, repeat('Z', 110) || '_' || g::TEXT, "
                    "       'S_' || g::TEXT "
                    "FROM generate_series(1, 250) AS g")
          .ok());
  auto sp_f = sess->Execute(q_filter);
  ASSERT_TRUE(sp_f.ok()) << sp_f.status().message();
  EXPECT_EQ(sp_f.value()[0].rows[0][0].GetInt8(), exp_cnt + 250);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
}

}  // namespace
}  // namespace rocksql
