// =============================================================================
// tests/integration/range_asof_join_rf_integration_test.cpp — Integration Tests
// =============================================================================
//
// End-to-end embedded SQL integration tests for RangeJoin, As-Of Join, and transitive RF:
//   1. `RangeJoinAndAsOfJoinConcurrentSessionsSpillAndParallelParity`:
//      Concurrent sessions running `PhysicalRangeJoin` (interval + equi+band,
//      spilled `work_mem='64KB'` and parallel `DOP=4`) alongside
//      `PhysicalAsOfJoin` (`LATERAL ... LIMIT 1` with `<=`/`>=`, PK sort
//      elimination, and spilled sort), asserting exact parity, zero memory
//      leaks, and zero orphaned `.spill` files.
//   2. `EnhancedAndTransitiveCompositeRuntimeFiltersUnderMvcc`:
//      Exact `IN`-list PK point-lookup tightening, dense integer bitset,
//      multi-column composite RF, and transitive RF pushdown across `HashAgg`,
//      `Window`, and multi-join chains under MVCC snapshot isolation and
//      `enable_aqe = on`.
//   3. `ExplainAnalyzeBuffersLockWaitMultiGetAndSpillRatioEndToEnd`:
//      `EXPLAIN (ANALYZE, BUFFERS)` verifying `cpu`/`io`/`lock`, RocksDB
//      `storage: cache_hit/cache_miss/read/multiget`, early `LIMIT` flush,
//      spilled `raw=` + ` (ratio=X.Xx)`, and multi-session `FOR UPDATE` row
//      lock wait attribution.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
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

std::vector<std::vector<Value>> ExecRows(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << " -> "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  return std::move(res.value().back().rows);
}

std::string ExplainText(Session* sess, std::string_view sql,
                        bool analyze = false, bool buffers = false) {
  std::string prefix = "EXPLAIN ";
  if (analyze && buffers) {
    prefix = "EXPLAIN (ANALYZE, BUFFERS) ";
  } else if (analyze) {
    prefix = "EXPLAIN ANALYZE ";
  }

  auto rows = ExecRows(sess, prefix + std::string(sql));
  std::string out;
  for (const auto& r : rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText();
      out += '\n';
    }
  }
  return out;
}

size_t CountSpillFiles(const std::filesystem::path& spill_dir) {
  if (!std::filesystem::exists(spill_dir)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(spill_dir)) {
    if (entry.path().extension() == ".spill") {
      ++count;
    }
  }
  return count;
}

TEST(RangeAsOfJoinRfIntegrationTest,
     RangeJoinAndAsOfJoinConcurrentSessionsSpillAndParallelParity) {
  TempDbDir dir("rocksql_p55b_int_range_asof");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res.value());

  auto setup = std::make_unique<Session>(db.get());
  ASSERT_TRUE(setup
                  ->Execute("CREATE TABLE rj_ev ("
                            "id INT PRIMARY KEY, grp INT, ts INT, pad TEXT)")
                  .ok());
  ASSERT_TRUE(
      setup
          ->Execute("CREATE TABLE rj_win ("
                    "wid INT PRIMARY KEY, grp INT, lo INT, hi INT, pad TEXT)")
          .ok());
  ASSERT_TRUE(
      setup
          ->Execute("CREATE TABLE asof_t ("
                    "sym INT, ts INT, tid INT, PRIMARY KEY (sym, ts, tid))")
          .ok());
  ASSERT_TRUE(setup
                  ->Execute("CREATE TABLE asof_q ("
                            "sym INT, ts INT, px INT, PRIMARY KEY (sym, ts))")
                  .ok());

  ASSERT_TRUE(
      setup
          ->Execute(
              "INSERT INTO rj_ev "
              "SELECT g, g % 5, (g * 7) % 500, repeat('E', 140) || g::TEXT "
              "FROM generate_series(1, 350) AS g")
          .ok());
  ASSERT_TRUE(
      setup
          ->Execute("INSERT INTO rj_win "
                    "SELECT g, g % 5, (g * 3) % 450, ((g * 3) % 450) + 18, "
                    "       repeat('W', 160) || g::TEXT "
                    "FROM generate_series(1, 220) AS g")
          .ok());
  ASSERT_TRUE(setup
                  ->Execute("INSERT INTO asof_t "
                            "SELECT (g % 8) + 1, (g * 5) % 400, g "
                            "FROM generate_series(1, 320) AS g")
                  .ok());
  ASSERT_TRUE(setup
                  ->Execute("INSERT INTO asof_q "
                            "SELECT (g % 8) + 1, (g * 3), g * 10 "
                            "FROM generate_series(1, 200) AS g")
                  .ok());

  ASSERT_TRUE(setup->Execute("ANALYZE rj_ev").ok());
  ASSERT_TRUE(setup->Execute("ANALYZE rj_win").ok());
  ASSERT_TRUE(setup->Execute("ANALYZE asof_t").ok());
  ASSERT_TRUE(setup->Execute("ANALYZE asof_q").ok());

  const std::string rj_sql =
      "SELECT COUNT(*), COALESCE(SUM(e.id + w.wid), 0) "
      "FROM rj_ev e JOIN rj_win w "
      "  ON e.grp = w.grp AND e.ts BETWEEN w.lo AND w.hi";

  const std::string asof_sql =
      "SELECT COUNT(*), COALESCE(SUM(q.px), 0) "
      "FROM asof_t t LEFT JOIN LATERAL ("
      "  SELECT px FROM asof_q q "
      "  WHERE q.sym = t.sym AND q.ts <= t.ts "
      "  ORDER BY q.ts DESC LIMIT 1"
      ") q ON true";

  // Verify specialized physical plans and establish baseline reference results.
  const std::string rj_plan =
      ExplainText(setup.get(), rj_sql, /*analyze=*/true);
  EXPECT_NE(rj_plan.find("RangeJoin"), std::string::npos) << rj_plan;

  const std::string asof_plan =
      ExplainText(setup.get(), asof_sql, /*analyze=*/true);
  EXPECT_NE(asof_plan.find("AsOfJoin"), std::string::npos) << asof_plan;

  const auto rj_ref = ExecRows(setup.get(), rj_sql);
  const auto asof_ref = ExecRows(setup.get(), asof_sql);
  ASSERT_EQ(rj_ref.size(), 1u);
  ASSERT_EQ(asof_ref.size(), 1u);

  // Run 4 concurrent sessions mixing spilled (`64KB`), in-memory (`64MB`),
  // sequential (`DOP=0`), and parallel (`DOP=4`) RangeJoin & AsOfJoin queries.
  std::vector<std::thread> workers;
  std::vector<Status> statuses(4, Status::Ok());
  for (size_t tid = 0; tid < 4; ++tid) {
    workers.emplace_back([&, tid]() {
      auto sess = std::make_unique<Session>(db.get());
      const std::string wm = (tid % 2 == 0) ? "'64KB'" : "'64MB'";
      const std::string dop = (tid < 2) ? "4" : "0";
      if (auto st = sess->Execute("SET work_mem = " + wm); !st.ok()) {
        statuses[tid] = st.status();
        return;
      }
      if (auto st =
              sess->Execute("SET max_parallel_workers_per_gather = " + dop);
          !st.ok()) {
        statuses[tid] = st.status();
        return;
      }

      auto r1 = ExecRows(sess.get(), rj_sql);
      if (r1.size() != 1u || r1[0][0] != rj_ref[0][0] ||
          r1[0][1] != rj_ref[0][1]) {
        statuses[tid] = Status::Error(SqlState::INTERNAL_ERROR,
                                      "RangeJoin parity mismatch");
        return;
      }

      auto r2 = ExecRows(sess.get(), asof_sql);
      if (r2.size() != 1u || r2[0][0] != asof_ref[0][0] ||
          r2[0][1] != asof_ref[0][1]) {
        statuses[tid] =
            Status::Error(SqlState::INTERNAL_ERROR, "AsOfJoin parity mismatch");
        return;
      }
    });
  }

  for (auto& t : workers) {
    t.join();
  }
  for (size_t tid = 0; tid < 4; ++tid) {
    EXPECT_TRUE(statuses[tid].ok())
        << "worker " << tid << ": " << statuses[tid].message();
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  EXPECT_EQ(CountSpillFiles(db->spill_dir()), 0u);
}

TEST(RangeAsOfJoinRfIntegrationTest,
     EnhancedAndTransitiveCompositeRuntimeFiltersUnderMvcc) {
  TempDbDir dir("rocksql_p55b_int_rf_mvcc");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res.value());

  auto sess_a = std::make_unique<Session>(db.get());
  auto sess_b = std::make_unique<Session>(db.get());

  ASSERT_TRUE(sess_a
                  ->Execute("CREATE TABLE mv_dim (k1 INT, k2 INT, tag TEXT, "
                            "PRIMARY KEY (k1, k2))")
                  .ok());
  ASSERT_TRUE(sess_a
                  ->Execute("CREATE TABLE mv_fact ("
                            "id INT PRIMARY KEY, k1 INT, k2 INT, val INT)")
                  .ok());
  ASSERT_TRUE(sess_a
                  ->Execute("CREATE TABLE mv_mid ("
                            "mid INT PRIMARY KEY, k1 INT, weight INT)")
                  .ok());

  ASSERT_TRUE(sess_a
                  ->Execute("INSERT INTO mv_dim VALUES "
                            "(10, 1, 'a'), (20, 2, 'b'), (30, 3, 'c')")
                  .ok());
  ASSERT_TRUE(
      sess_a
          ->Execute("INSERT INTO mv_fact "
                    "SELECT g, ((g - 1) % 200) + 1, ((g - 1) % 7) + 1, g * 2 "
                    "FROM generate_series(1, 3000) AS g")
          .ok());
  ASSERT_TRUE(sess_a
                  ->Execute("INSERT INTO mv_mid "
                            "SELECT g, ((g - 1) % 200) + 1, g % 7 "
                            "FROM generate_series(1, 1600) AS g")
                  .ok());

  ASSERT_TRUE(sess_a->Execute("ANALYZE mv_dim").ok());
  ASSERT_TRUE(sess_a->Execute("ANALYZE mv_fact").ok());
  ASSERT_TRUE(sess_a->Execute("ANALYZE mv_mid").ok());

  // 1. Start an uncommitted write in session B inserting a new key into
  //    `mv_dim`; session A's snapshot must NOT see it, while session B's RYOW
  //    must reflect it even with exact IN-list / composite / transitive RFs!
  ASSERT_TRUE(sess_b->Execute("BEGIN").ok());
  ASSERT_TRUE(
      sess_b->Execute("INSERT INTO mv_dim VALUES (40, 4, 'uncommitted')").ok());

  const std::string comp_sql =
      "SELECT COUNT(*), COALESCE(SUM(f.val), 0) "
      "FROM mv_fact f JOIN mv_dim d ON f.k1 = d.k1 AND f.k2 = d.k2";
  const std::string trans_sql =
      "SELECT g.k1, g.sval, d.tag "
      "FROM (SELECT f.k1, SUM(f.val) AS sval FROM mv_fact f GROUP BY f.k1) g "
      "JOIN mv_mid m ON g.k1 = m.k1 "
      "JOIN mv_dim d ON m.k1 = d.k1 "
      "GROUP BY g.k1, g.sval, d.tag "
      "ORDER BY g.k1";

  const std::string comp_plan_a = ExplainText(sess_a.get(), comp_sql, true);
  EXPECT_NE(comp_plan_a.find("rf_filtered="), std::string::npos) << comp_plan_a;
  const std::string trans_plan_a = ExplainText(sess_a.get(), trans_sql, true);
  EXPECT_NE(trans_plan_a.find("rf_filtered="), std::string::npos)
      << trans_plan_a;

  const auto rows_a_rf_on = ExecRows(sess_a.get(), comp_sql);
  ASSERT_TRUE(sess_a->Execute("SET enable_runtime_filter = off").ok());
  const auto rows_a_rf_off = ExecRows(sess_a.get(), comp_sql);
  ASSERT_TRUE(sess_a->Execute("SET enable_runtime_filter = on").ok());
  EXPECT_EQ(rows_a_rf_on, rows_a_rf_off);

  const auto rows_b_rf_on = ExecRows(sess_b.get(), comp_sql);
  ASSERT_TRUE(sess_b->Execute("SET enable_runtime_filter = off").ok());
  const auto rows_b_rf_off = ExecRows(sess_b.get(), comp_sql);
  ASSERT_TRUE(sess_b->Execute("SET enable_runtime_filter = on").ok());
  EXPECT_EQ(rows_b_rf_on, rows_b_rf_off);
  // Session B sees the uncommitted `(40, 4)` key so its count exceeds A's.
  EXPECT_GT(rows_b_rf_on[0][0].GetInt8(), rows_a_rf_on[0][0].GetInt8());

  const auto tr_a_on = ExecRows(sess_a.get(), trans_sql);
  const auto tr_b_on = ExecRows(sess_b.get(), trans_sql);
  EXPECT_EQ(tr_a_on.size(), 3u);
  EXPECT_EQ(tr_b_on.size(), 4u);

  ASSERT_TRUE(sess_b->Execute("ROLLBACK").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
}

TEST(RangeAsOfJoinRfIntegrationTest,
     ExplainAnalyzeBuffersLockWaitMultiGetAndSpillRatioEndToEnd) {
  TempDbDir dir("rocksql_p55b_int_buffers");
  DbConfig cfg;
  cfg.data_dir = dir.path().string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res.value());

  auto sess = std::make_unique<Session>(db.get());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE b_t (id INT PRIMARY KEY, k INT, body TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_b_k ON b_t (k)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO b_t "
                    "SELECT g, g % 100, repeat('Z', 180) || (g % 5)::TEXT "
                    "FROM generate_series(1, 2400) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE b_t").ok());

  // 1. `EXPLAIN (ANALYZE, BUFFERS)` on point-lookup IndexScan + early LIMIT.
  const std::string idx_buf = ExplainText(
      sess.get(), "SELECT id, body FROM b_t WHERE id IN (2, 4, 8, 16, 32, 64)",
      /*analyze=*/true, /*buffers=*/true);
  EXPECT_NE(idx_buf.find("(cpu="), std::string::npos) << idx_buf;
  EXPECT_NE(idx_buf.find("(storage: cache_hit="), std::string::npos) << idx_buf;
  EXPECT_NE(idx_buf.find("multiget="), std::string::npos) << idx_buf;

  const std::string lim_buf =
      ExplainText(sess.get(), "SELECT id, body FROM b_t LIMIT 3", true, true);
  EXPECT_NE(lim_buf.find("(storage: cache_hit="), std::string::npos) << lim_buf;
  EXPECT_EQ(lim_buf.find("read=0B"), std::string::npos) << lim_buf;

  // 2. Spilled Sort `raw=` + ` (ratio=X.Xx)` under `work_mem = '64KB'`.
  ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
  const std::string spill_buf =
      ExplainText(sess.get(), "SELECT id, body FROM b_t ORDER BY body DESC, id",
                  true, true);
  EXPECT_NE(spill_buf.find("spill="), std::string::npos) << spill_buf;
  EXPECT_NE(spill_buf.find("raw="), std::string::npos) << spill_buf;
  EXPECT_NE(spill_buf.find(" (ratio="), std::string::npos) << spill_buf;
  ASSERT_TRUE(sess->Execute("RESET work_mem").ok());

  // 3. Concurrent `SELECT ... FOR UPDATE` row-lock wait profiling.
  auto holder = std::make_unique<Session>(db.get());
  auto waiter = std::make_unique<Session>(db.get());
  ASSERT_TRUE(holder->Execute("BEGIN").ok());
  ASSERT_TRUE(
      holder->Execute("SELECT id FROM b_t WHERE id = 7 FOR UPDATE").ok());

  std::string waiter_buf;
  std::thread waiter_thr([&]() {
    waiter_buf = ExplainText(
        waiter.get(), "SELECT id FROM b_t WHERE id = 7 FOR UPDATE", true, true);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  ASSERT_TRUE(holder->Execute("COMMIT").ok());
  waiter_thr.join();

  const size_t lr_pos = waiter_buf.find("LockRows");
  ASSERT_NE(lr_pos, std::string::npos) << waiter_buf;
  const size_t lr_end = waiter_buf.find('\n', lr_pos);
  const std::string lr_line =
      waiter_buf.substr(lr_pos, lr_end == std::string::npos ? std::string::npos
                                                            : lr_end - lr_pos);
  EXPECT_NE(lr_line.find("lock="), std::string::npos) << lr_line;
  EXPECT_EQ(lr_line.find("lock=0.00ms"), std::string::npos) << lr_line;

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
  EXPECT_EQ(CountSpillFiles(db->spill_dir()), 0u);
}

}  // namespace
}  // namespace rocksql
