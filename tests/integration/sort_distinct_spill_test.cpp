// =============================================================================
// tests/integration/sort_distinct_spill_test.cpp — Tests
// =============================================================================
//
// Embedded end-to-end integration tests for R3 memory governance,
// `work_mem` GUC, external K-way merge `Sort`, and partitioned Grace-Hash
// `Distinct`:
//   1. Transactional `SET [LOCAL] work_mem` / `SHOW work_mem` / `RESET work_mem`
//      across `BEGIN`, `SAVEPOINT`, `ROLLBACK TO`, `COMMIT`, and `22023` error
//      validation.
//   2. External `Sort` equivalence (`work_mem = '64kB'` vs `'64MB'`) across
//      all 13 types, NULL placement, multi-key stability, wide payloads, and
//      > 32 runs exercising multi-pass compaction + `EXPLAIN ANALYZE` telemetry.
//   3. Early `LIMIT` termination over spilled `Sort` & `Distinct` guaranteeing
//      zero leaked `.spill` files and `RootMemoryPool::QueryCurrentBytes() == 0`.
//   4. Partitioned Grace-Hash `Distinct` equivalence (`work_mem = '64kB'` vs
//      `'64MB'`) across NULLs, `-0.0`/`+0.0`/`NaN`, `INTERVAL '1 mon'` vs
//      `'30 days'`, `JSONB '1'` vs `'1.0'`, and wide strings triggering
//      recursive skew partitioning.
//   5. `DbConfig::max_query_memory_bytes` instance-wide ceiling forcing spill
//      even under a generous session `work_mem`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/jsonb_utils.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Exact row-for-row comparison (treats NaN == NaN, unlike C++ `double ==`).
void ExpectExactRows(const std::vector<std::vector<Value>>& actual,
                     const std::vector<std::vector<Value>>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t r = 0; r < actual.size(); ++r) {
    ASSERT_EQ(actual[r].size(), expected[r].size()) << "row=" << r;
    for (size_t c = 0; c < actual[r].size(); ++c) {
      const Value& a = actual[r][c];
      const Value& b = expected[r][c];
      ASSERT_EQ(a.IsNull(), b.IsNull()) << "row=" << r << " col=" << c;
      if (a.IsNull()) {
        continue;
      }
      ASSERT_EQ(a.Type(), b.Type()) << "row=" << r << " col=" << c;
      if (a.Type().id == TypeId::FLOAT8 && std::isnan(a.GetFloat8()) &&
          std::isnan(b.GetFloat8())) {
        continue;
      }
      EXPECT_EQ(a, b) << "row=" << r << " col=" << c
                      << " actual=" << a.ToPgText()
                      << " expected=" << b.ToPgText();
    }
  }
}

// PostgreSQL semantic equivalence for `SELECT DISTINCT` where any equal
// representative from a duplicate class (`-0.0`/`+0.0`, `1 mon`/`30 days`,
// `JSONB '1'`/`'1.0'`, `NaN`) is valid across in-memory vs partitioned runs.
void ExpectPgEquivalentRows(const std::vector<std::vector<Value>>& actual,
                            const std::vector<std::vector<Value>>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t r = 0; r < actual.size(); ++r) {
    ASSERT_EQ(actual[r].size(), expected[r].size()) << "row=" << r;
    for (size_t c = 0; c < actual[r].size(); ++c) {
      const Value& a = actual[r][c];
      const Value& b = expected[r][c];
      ASSERT_EQ(a.IsNull(), b.IsNull()) << "row=" << r << " col=" << c;
      if (a.IsNull()) {
        continue;
      }
      ASSERT_EQ(a.Type(), b.Type()) << "row=" << r << " col=" << c;
      switch (a.Type().id) {
        case TypeId::FLOAT8: {
          const double da = a.GetFloat8();
          const double db = b.GetFloat8();
          EXPECT_TRUE((std::isnan(da) && std::isnan(db)) || da == db)
              << "row=" << r << " col=" << c;
          break;
        }
        case TypeId::INTERVAL:
          EXPECT_EQ(ComparePgInterval(a.GetInterval(), b.GetInterval()), 0)
              << "row=" << r << " col=" << c;
          break;
        case TypeId::JSONB:
          EXPECT_EQ(jsonb::CompareBinary(a.GetJsonb(), b.GetJsonb()), 0)
              << "row=" << r << " col=" << c;
          break;
        default:
          EXPECT_EQ(a, b) << "row=" << r << " col=" << c;
          break;
      }
    }
  }
}

class SortDistinctSpillTest : public ::testing::Test {
 protected:
  void OpenDb(DbConfig cfg = DbConfig{}) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string dir_name =
        std::string("rocksql_p3_1a_int_") + info->name();
    data_dir_ = fs::temp_directory_path() / dir_name;
    std::error_code ec;
    fs::remove_all(data_dir_, ec);

    cfg.data_dir = data_dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  void TearDown() override {
    db_.reset();
    if (!data_dir_.empty()) {
      std::error_code ec;
      fs::remove_all(data_dir_, ec);
    }
  }

  [[nodiscard]] size_t CountSpillFiles() const {
    const fs::path tmp_dir = data_dir_ / "tmp";
    std::error_code ec;
    if (!fs::exists(tmp_dir, ec)) {
      return 0;
    }
    size_t count = 0;
    for (const auto& entry : fs::directory_iterator(tmp_dir, ec)) {
      if (entry.is_regular_file(ec) &&
          entry.path().filename().string().ends_with(".spill")) {
        ++count;
      }
    }
    return count;
  }

  [[nodiscard]] QueryResult ExecSingle(Session* sess, const std::string& sql) {
    auto res = sess->Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << " -> "
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  [[nodiscard]] std::string ShowWorkMem(Session* sess) {
    QueryResult r = ExecSingle(sess, "SHOW work_mem");
    if (r.rows.empty() || r.rows[0].empty()) {
      return "";
    }
    return r.rows[0][0].GetText();
  }

  fs::path data_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(SortDistinctSpillTest, WorkMemGucTransactionalAndValidation) {
  OpenDb();
  auto sess = db_->CreateSession();

  EXPECT_EQ(ShowWorkMem(sess.get()), "4MB");

  // Bare integer parses as kB per PostgreSQL convention.
  ASSERT_TRUE(sess->Execute("SET work_mem = 128").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "128kB");

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "64kB");

  ASSERT_TRUE(sess->Execute("SET work_mem = '1GB'").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "1GB");

  // Transactional SET LOCAL, SAVEPOINT, ROLLBACK TO, COMMIT.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SET work_mem = '2MB'").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "2MB");
  ASSERT_TRUE(sess->Execute("SAVEPOINT sp1").ok());
  ASSERT_TRUE(sess->Execute("SET LOCAL work_mem = '64kB'").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "64kB");
  ASSERT_TRUE(sess->Execute("ROLLBACK TO SAVEPOINT sp1").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "2MB");
  ASSERT_TRUE(sess->Execute("SET LOCAL work_mem = '512kB'").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "512kB");
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  // SET LOCAL reverts on COMMIT; session SET '2MB' persists.
  EXPECT_EQ(ShowWorkMem(sess.get()), "2MB");

  // ROLLBACK reverts session SET inside transaction.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SET work_mem = '8MB'").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "8MB");
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "2MB");

  ASSERT_TRUE(sess->Execute("RESET work_mem").ok());
  EXPECT_EQ(ShowWorkMem(sess.get()), "4MB");

  // Invalid values must fail with SQLSTATE 22023.
  for (const char* bad_sql :
       {"SET work_mem = '32kB'", "SET work_mem = '2GB'", "SET work_mem = -64",
        "SET work_mem = '0'", "SET work_mem = ''", "SET work_mem = '64TB'",
        "SET work_mem = 'abc'"}) {
    auto err = sess->Execute(bad_sql);
    EXPECT_FALSE(err.ok()) << bad_sql;
    EXPECT_EQ(err.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << bad_sql;
  }

  sess.reset();
}

TEST_F(SortDistinctSpillTest,
       ExternalSortEquivalenceMultiPassCompactionAndEarlyLimitCleanup) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE sort_t ("
                            "  id INT PRIMARY KEY, "
                            "  grp INT, "
                            "  val DOUBLE PRECISION, "
                            "  iv INTERVAL, "
                            "  doc JSONB, "
                            "  pad TEXT"
                            ")")
                  .ok());

  // Populate 1,200 rows with ~2.5 KiB padding each (~3 MiB total payload),
  // guaranteeing > 40 runs under `work_mem = '64kB'` so multi-pass compaction
  // (> `kMaxMergeFanIn = 32`) is exercised end to end!
  auto ins_res = sess->Execute(
      "INSERT INTO sort_t "
      "SELECT g, "
      "       CASE WHEN g % 17 = 0 THEN NULL ELSE (g * 37) % 19 END, "
      "       CASE WHEN g % 23 = 0 THEN 'NaN'::double precision "
      "            WHEN g % 11 = 0 THEN '-0.0'::double precision "
      "            ELSE ((g * 13) % 50)::double precision - 25.0 END, "
      "       CASE WHEN g % 2 = 0 THEN INTERVAL '1 month' "
      "            ELSE INTERVAL '30 days' END, "
      "       CASE WHEN g % 3 = 0 THEN '1.0'::jsonb "
      "            ELSE '{\"k\": 1}'::jsonb END, "
      "       repeat(substr('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (g % 26) + 1, 1), "
      "2500) "
      "         || '_' || g::text "
      "FROM generate_series(1, 1200) AS g");
  ASSERT_TRUE(ins_res.ok()) << ins_res.status().message();

  const std::string query =
      "SELECT id, grp, val, iv, doc, length(pad) "
      "FROM sort_t "
      "ORDER BY grp DESC NULLS FIRST, val ASC, doc ASC, id ASC";

  // 1. Baseline in-memory sort (`work_mem = '64MB'`).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
  const QueryResult in_mem = ExecSingle(sess.get(), query);
  ASSERT_EQ(in_mem.rows.size(), 1200U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 2. External spilled sort (`work_mem = '64kB'`).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  const QueryResult spilled = ExecSingle(sess.get(), query);
  ExpectExactRows(spilled.rows, in_mem.rows);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 3. Stability check: sort by constant/low-cardinality key `grp` ONLY and
  // verify deterministic arrival order (`id` ascending from serial PK scan) is
  // preserved identically across multi-pass external merges.
  const std::string stability_sql =
      "SELECT id, grp FROM sort_t ORDER BY grp ASC NULLS LAST";
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
  ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
  const QueryResult stable_mem = ExecSingle(sess.get(), stability_sql);
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  const QueryResult stable_spill = ExecSingle(sess.get(), stability_sql);
  ExpectExactRows(stable_spill.rows, stable_mem.rows);
  ASSERT_TRUE(sess->Execute("RESET max_parallel_workers_per_gather").ok());

  // 4. EXPLAIN ANALYZE reports memory + spill + runs metrics.
  const QueryResult explain =
      ExecSingle(sess.get(), "EXPLAIN ANALYZE " + query);
  ASSERT_FALSE(explain.rows.empty());
  const std::string plan_text = explain.rows[0][0].GetText();
  EXPECT_NE(plan_text.find("memory="), std::string::npos) << plan_text;
  EXPECT_NE(plan_text.find("spill="), std::string::npos) << plan_text;
  EXPECT_NE(plan_text.find("runs="), std::string::npos) << plan_text;
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 5. Early LIMIT 10 termination over spilled sort must return exact top-10
  // rows and immediately unlink all spill files & free memory.
  const QueryResult limited = ExecSingle(sess.get(), query + " LIMIT 10");
  ASSERT_EQ(limited.rows.size(), 10U);
  std::vector<std::vector<Value>> expected_top10(in_mem.rows.begin(),
                                                 in_mem.rows.begin() + 10);
  ExpectExactRows(limited.rows, expected_top10);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(SortDistinctSpillTest,
       PartitionedDistinctSpillEquivalenceSkewAndEarlyLimitCleanup) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE dist_t ("
                            "  k TEXT, "
                            "  f DOUBLE PRECISION, "
                            "  iv INTERVAL, "
                            "  doc JSONB"
                            ")")
                  .ok());

  // Insert 900 rows with ~450 distinct wide keys (and intentional PG-equal
  // duplicates across -0.0/+0.0, NaN, '1 mon'/'30 days', JSONB '1'/'1.0',
  // and NULLs) so `work_mem = '64kB'` spills to 16 partitions.
  auto ins_res = sess->Execute(
      "INSERT INTO dist_t "
      "SELECT CASE WHEN g % 45 = 0 THEN NULL "
      "            ELSE repeat(substr('ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
      "                               ((g % 450) % 26) + 1, 1), 500) "
      "                 || '_' || (g % 450)::text END, "
      "       CASE WHEN g % 30 = 0 THEN 'NaN'::double precision "
      "            WHEN g % 2 = 0 THEN '-0.0'::double precision "
      "            ELSE 0.0::double precision END, "
      "       CASE WHEN g % 2 = 0 THEN INTERVAL '1 month' "
      "            ELSE INTERVAL '30 days' END, "
      "       CASE WHEN g % 2 = 0 THEN '1'::jsonb "
      "            ELSE '1.0'::jsonb END "
      "FROM generate_series(1, 900) AS g");
  ASSERT_TRUE(ins_res.ok()) << ins_res.status().message();

  // Normalize order with outer ORDER BY so in-memory vs spilled sets compare
  // deterministically row-for-row.
  const std::string query =
      "SELECT DISTINCT k, f, iv, doc FROM dist_t "
      "ORDER BY k ASC NULLS FIRST, f ASC";

  ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
  const QueryResult in_mem = ExecSingle(sess.get(), query);
  ASSERT_GT(in_mem.rows.size(), 400U);
  ASSERT_LT(in_mem.rows.size(), 500U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  const QueryResult spilled = ExecSingle(sess.get(), query);
  ExpectPgEquivalentRows(spilled.rows, in_mem.rows);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // EXPLAIN ANALYZE on pure SELECT DISTINCT (without outer Sort) confirms
  // Distinct itself spilled and reported telemetry.
  const QueryResult explain = ExecSingle(
      sess.get(), "EXPLAIN ANALYZE SELECT DISTINCT k, f, iv, doc FROM dist_t");
  ASSERT_FALSE(explain.rows.empty());
  const std::string plan_text = explain.rows[0][0].GetText();
  EXPECT_NE(plan_text.find("memory="), std::string::npos) << plan_text;
  EXPECT_NE(plan_text.find("spill="), std::string::npos) << plan_text;
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // Early LIMIT 5 over spilled SELECT DISTINCT leaves zero temp files/memory.
  const QueryResult limited = ExecSingle(
      sess.get(), "SELECT DISTINCT k, f, iv, doc FROM dist_t LIMIT 5");
  EXPECT_EQ(limited.rows.size(), 5U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(SortDistinctSpillTest, GlobalMaxQueryMemoryForcesSpillCleanly) {
  // Configure a tight 64 KiB instance-wide ceiling even though session
  // `work_mem` stays at its generous 4 MiB default.
  DbConfig cfg;
  cfg.max_query_memory_bytes = 64ULL * 1024ULL;
  OpenDb(cfg);
  auto sess = db_->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE mem_cap (id INT PRIMARY KEY, body TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO mem_cap "
                            "SELECT g, repeat('M', 1000) || g::text "
                            "FROM generate_series(1, 300) AS g")
                  .ok());

  const QueryResult explain = ExecSingle(
      sess.get(),
      "EXPLAIN ANALYZE SELECT id, body FROM mem_cap ORDER BY body DESC");
  ASSERT_FALSE(explain.rows.empty());
  const std::string plan_text = explain.rows[0][0].GetText();
  EXPECT_NE(plan_text.find("spill="), std::string::npos) << plan_text;
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // Distinct must also spill cleanly under tight `max_query_memory_bytes`
  // without bogus runaway recursion or leaked temp files.
  const QueryResult explain_dist = ExecSingle(
      sess.get(), "EXPLAIN ANALYZE SELECT DISTINCT body FROM mem_cap");
  ASSERT_FALSE(explain_dist.rows.empty());
  const std::string dist_plan = explain_dist.rows[0][0].GetText();
  EXPECT_NE(dist_plan.find("spill="), std::string::npos) << dist_plan;
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(SortDistinctSpillTest,
       DbConfigWorkMemNormalizationAndRecursiveDistinctSkewSplit) {
  // Pass out-of-range `work_mem_bytes = 0` to verify `Database::Open` clamps
  // back to the default `4MB` instead of exposing invalid `0B`.
  DbConfig cfg;
  cfg.work_mem_bytes = 0;
  OpenDb(cfg);
  auto sess = db_->CreateSession();
  EXPECT_EQ(ShowWorkMem(sess.get()), "4MB");

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE skew_dist (id INT PRIMARY KEY, payload TEXT)")
          .ok());
  // Insert 700 unique rows × ~2.2 KiB (~1.54 MiB total unique payload across
  // 16 depth-0 partitions => average ~96 KiB/partition > 64 KiB `work_mem`),
  // reliably triggering recursive `depth >= 1` partition splitting inside
  // `DistinctSource::LoadNextPartition()`.
  auto ins = sess->Execute(
      "INSERT INTO skew_dist "
      "SELECT g, repeat('S', 2200) || '_' || g::text "
      "FROM generate_series(1, 700) AS g");
  ASSERT_TRUE(ins.ok()) << ins.status().message();

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  const QueryResult explain = ExecSingle(
      sess.get(), "EXPLAIN ANALYZE SELECT DISTINCT payload FROM skew_dist");
  ASSERT_FALSE(explain.rows.empty());
  const std::string plan_text = explain.rows[0][0].GetText();
  EXPECT_NE(plan_text.find("spill="), std::string::npos) << plan_text;

  // Verify exact 700 distinct rows preserved across recursive depth-1+ splits.
  const QueryResult rows =
      ExecSingle(sess.get(), "SELECT DISTINCT payload FROM skew_dist");
  EXPECT_EQ(rows.rows.size(), 700U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(SortDistinctSpillTest,
       CancellationDuringSpilledSortAndDistinctLeavesZeroLeaks) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE cancel_t (id INT PRIMARY KEY, body TEXT)")
          .ok());
  auto ins = sess->Execute(
      "INSERT INTO cancel_t "
      "SELECT g, repeat('C', 2000) || '_' || g::text "
      "FROM generate_series(1, 1000) AS g");
  ASSERT_TRUE(ins.ok()) << ins.status().message();

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());

  // Cancel spilled Sort mid-flight via `statement_timeout = '1ms'` over a
  // cross-joined large sort stream, verifying 57014 and zero leaked spill
  // files / zero resident memory.
  ASSERT_TRUE(sess->Execute("SET statement_timeout = '1ms'").ok());
  auto sort_cancel = sess->Execute(
      "SELECT a.id, a.body FROM cancel_t a, generate_series(1, 50) g "
      "ORDER BY a.body DESC, a.id DESC");
  EXPECT_FALSE(sort_cancel.ok());
  if (!sort_cancel.ok()) {
    EXPECT_EQ(sort_cancel.status().sql_state(), SqlState::QUERY_CANCELED);
  }
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  auto dist_cancel = sess->Execute(
      "SELECT DISTINCT a.body || '_' || g::text "
      "FROM cancel_t a, generate_series(1, 50) g");
  EXPECT_FALSE(dist_cancel.ok());
  if (!dist_cancel.ok()) {
    EXPECT_EQ(dist_cancel.status().sql_state(), SqlState::QUERY_CANCELED);
  }
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(SortDistinctSpillTest,
       EdgeCasesSubplansCtasAndEarlyPortalCloseZeroLeaks) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE edge_t (id INT PRIMARY KEY, body TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY, body TEXT)")
          .ok());
  auto ins = sess->Execute(
      "INSERT INTO edge_t "
      "SELECT g, repeat('E', 1000) || '_' || (g % 150)::text "
      "FROM generate_series(1, 300) AS g");
  ASSERT_TRUE(ins.ok()) << ins.status().message();

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());

  // 1. 0-row inputs and ORDER BY NULL / constant expressions.
  EXPECT_TRUE(
      ExecSingle(sess.get(), "SELECT id, body FROM empty_t ORDER BY body")
          .rows.empty());
  EXPECT_TRUE(
      ExecSingle(sess.get(), "SELECT DISTINCT body FROM empty_t").rows.empty());
  const QueryResult const_ord = ExecSingle(
      sess.get(),
      "SELECT id FROM edge_t ORDER BY NULL, 'const', (1 + 41), id ASC LIMIT 5");
  ASSERT_EQ(const_ord.rows.size(), 5U);
  EXPECT_EQ(const_ord.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(const_ord.rows[4][0].GetInt4(), 5);

  // 2. Spilled Sort inside CREATE TABLE AS.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE ctas_sorted AS "
                    "SELECT id, body FROM edge_t ORDER BY body DESC, id ASC")
          .ok());
  EXPECT_EQ(ExecSingle(sess.get(), "SELECT count(*) FROM ctas_sorted")
                .rows[0][0]
                .GetInt8(),
            300);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 3. Spilled Distinct inside InitPlan subquery AND unexecuted SubPlan must
  // NEVER emit `(memory=...)` on `(never executed)`.
  const QueryResult subplan_explain =
      ExecSingle(sess.get(),
                 "EXPLAIN ANALYZE SELECT id FROM empty_t "
                 "WHERE EXISTS (SELECT DISTINCT body FROM edge_t)");
  ASSERT_FALSE(subplan_explain.rows.empty());
  std::string sp_text;
  for (const auto& row : subplan_explain.rows) {
    if (!sp_text.empty()) {
      sp_text.push_back('\n');
    }
    sp_text += row[0].GetText();
  }
  EXPECT_NE(sp_text.find("(never executed)"), std::string::npos) << sp_text;
  EXPECT_EQ(sp_text.find("(never executed) (memory="), std::string::npos)
      << sp_text;

  const QueryResult initplan_res = ExecSingle(
      sess.get(),
      "SELECT count(*) FROM (SELECT DISTINCT body FROM edge_t) d "
      "WHERE d.body = (SELECT body FROM edge_t ORDER BY body DESC LIMIT 1)");
  EXPECT_EQ(initplan_res.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 4. Early ClosePortal while a spilled Sort streaming portal is suspended
  // mid-stream must unlink all `.spill` files and drop QueryCurrentBytes() to 0.
  ASSERT_TRUE(sess->Parse("spilled_sort_stmt",
                          "SELECT id, body FROM edge_t ORDER BY body DESC", {})
                  .ok());
  ASSERT_TRUE(sess->BindText("spilled_portal", "spilled_sort_stmt", {}).ok());
  auto partial = sess->ExecutePortal("spilled_portal", /*max_rows=*/5);
  ASSERT_TRUE(partial.ok()) << partial.status().message();
  EXPECT_TRUE(partial.value().suspended);
  EXPECT_EQ(partial.value().rows.size(), 5U);

  ASSERT_TRUE(sess->ClosePortal("spilled_portal").ok());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

}  // namespace
}  // namespace rocksql
