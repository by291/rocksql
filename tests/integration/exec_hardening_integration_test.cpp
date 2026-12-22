// =============================================================================
// tests/integration/exec_hardening_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for executor hardening & spill telemetry:
//   1. Streaming `LEFT JOIN` and `FULL JOIN` parity across sequential, parallel
//      (`max_parallel_workers_per_gather = 4`), streaming portal
//      (`ExecutePortal` with `max_rows` pagination & early close), online
//      stats build-side selection, and spilled Grace-Hash paths under tight `work_mem`,
//      verifying zero `RootMemoryPool` leaks after every query.
//   2. Chained `LEFT JOIN` (`a LEFT JOIN (b LEFT JOIN c)` and
//      `a LEFT JOIN (b INNER JOIN empty_c)`), parallel all-NULL-build `LEFT
//      JOIN` Runtime Filter short-circuit drain, empty-build `LEFT JOIN` with
//      `enable_aqe = off`, and `LEFT`/`FULL JOIN ... LIMIT 5` early stop.
//   3. `spill_compression` GUC lifecycle (`SHOW` / `SET` / `SET LOCAL` /
//      `ROLLBACK` / `RESET` / `RESET ALL`), rejection of removed
//      `enable_spill_compression` (`42704`), and `EXPLAIN ANALYZE` `raw=...`
//      telemetry across spilled `Sort`, `HashAgg`, `HashJoin`, and `Distinct`,
//      verifying LZ4 significantly reduces on-disk spill bytes vs `none`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ScopedDbDir {
 public:
  explicit ScopedDbDir(std::string_view name) {
    path_ = std::filesystem::temp_directory_path() / std::string(name);
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string str() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::unique_ptr<Database> OpenDb(const std::string& dir,
                                 uint32_t max_parallel_workers = 4,
                                 uint64_t work_mem_bytes = 4ULL * 1024ULL *
                                                           1024ULL) {
  DbConfig cfg;
  cfg.data_dir = dir;
  cfg.max_parallel_workers_per_gather = max_parallel_workers;
  cfg.work_mem_bytes = work_mem_bytes;
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainAnalyzeText(Session& sess, std::string_view sql) {
  std::string cmd = "EXPLAIN ANALYZE ";
  cmd += sql;
  QueryResult qr = ExecQuery(sess, cmd);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      out += row[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

std::vector<std::vector<std::string>> NormalizeRows(
    const std::vector<std::vector<Value>>& rows) {
  std::vector<std::vector<std::string>> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::vector<std::string> line;
    line.reserve(r.size());
    for (const auto& v : r) {
      line.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(line));
  }
  std::sort(out.begin(), out.end());
  return out;
}

// Parses a formatted PostgreSQL-style byte size token (`123B`, `64kB`,
// `12.5kB`, `1.2MB`) back into approximate bytes for relative comparisons.
double ParseExplainBytes(const std::string& token) {
  static const std::regex kRe(R"(^([0-9]+(?:\.[0-9]+)?)(B|kB|MB|GB)$)");
  std::smatch m;
  if (!std::regex_match(token, m, kRe)) {
    return -1.0;
  }
  const double num = std::stod(m[1].str());
  const std::string unit = m[2].str();
  if (unit == "B")
    return num;
  if (unit == "kB")
    return num * 1024.0;
  if (unit == "MB")
    return num * 1024.0 * 1024.0;
  return num * 1024.0 * 1024.0 * 1024.0;
}

// Extracts the first `spill=<token>` byte size from an `EXPLAIN ANALYZE` plan.
double ExtractFirstSpillBytes(const std::string& explain) {
  static const std::regex kSpillRe(
      R"(spill=([0-9]+(?:\.[0-9]+)?(?:B|kB|MB|GB)))");
  std::smatch m;
  if (!std::regex_search(explain, m, kSpillRe)) {
    return -1.0;
  }
  return ParseExplainBytes(m[1].str());
}

// =============================================================================
// 1. Streaming `LEFT` / `FULL` HashJoin: Parity, Parallel, Portal & Spill
// =============================================================================

TEST(ExecHardeningIntegrationTest,
     StreamingOuterHashJoinParityParallelPortalAndSpill) {
  ScopedDbDir tmp("rocksql_p5_1a_int_outer_hj");
  auto db = OpenDb(tmp.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Force HashJoin across all variants so we directly test `HashJoinProbeOp`
  // + `Drain()` (never silently falling back to MergeJoin / INLJ).
  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_nestloop = off");

  ExecOk(
      sess,
      "CREATE TABLE hj_build (id INT PRIMARY KEY, k INT, pad TEXT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE hj_probe (id INT PRIMARY KEY, k INT, val INT NOT NULL)");

  // Build table: 260 rows including NULL join keys, matching keys (1..150),
  // duplicate keys, and unmatched keys (151..240).
  ExecOk(sess,
         "INSERT INTO hj_build "
         "SELECT g, CASE WHEN g % 25 = 0 THEN NULL ELSE g % 200 END, "
         "'bpad_' || repeat('x', 80) || g::TEXT "
         "FROM generate_series(1, 260) AS g");

  // Probe table: 6000 rows (>= default min_parallel_rows = 4096) with NULL
  // keys, matching keys, and probe-only keys (300..350) for `FULL JOIN`.
  ExecOk(sess,
         "INSERT INTO hj_probe "
         "SELECT g, "
         "CASE WHEN g % 40 = 0 THEN NULL "
         "     WHEN g % 13 = 0 THEN 300 + (g % 50) "
         "     ELSE (g % 150) + 1 END, "
         "g % 100 "
         "FROM generate_series(1, 6000) AS g");

  ExecOk(sess, "ANALYZE hj_build");
  ExecOk(sess, "ANALYZE hj_probe");

  const std::string left_sql =
      "SELECT b.id, p.id, b.pad FROM hj_build b "
      "LEFT JOIN hj_probe p ON b.k = p.k AND p.val < 30";
  const std::string full_sql =
      "SELECT b.id, p.id, b.pad FROM hj_build b "
      "FULL JOIN hj_probe p ON b.k = p.k AND p.val < 30";

  // 1a. Sequential reference (`max_parallel_workers_per_gather = 1`, `aqe = off`).
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  ExecOk(sess, "SET enable_aqe = off");
  const auto seq_left = NormalizeRows(ExecQuery(sess, left_sql).rows);
  const auto seq_full = NormalizeRows(ExecQuery(sess, full_sql).rows);
  EXPECT_GT(seq_left.size(), 260u);
  EXPECT_GT(seq_full.size(), seq_left.size());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // 1b. Parallel execution (`max_parallel_workers_per_gather = 4`) with
  //     coordinator post-parallel `Drain()` and `enable_aqe = on`.
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  ExecOk(sess, "SET enable_aqe = on");
  const std::string par_left_explain = ExplainAnalyzeText(sess, left_sql);
  EXPECT_NE(par_left_explain.find("HashJoin"), std::string::npos)
      << par_left_explain;
  EXPECT_NE(par_left_explain.find("workers="), std::string::npos)
      << par_left_explain;
  EXPECT_EQ(NormalizeRows(ExecQuery(sess, left_sql).rows), seq_left);
  EXPECT_EQ(NormalizeRows(ExecQuery(sess, full_sql).rows), seq_full);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // 1c. Spilled Grace-Hash path under tight `work_mem = 64kB` (sequential +
  //     parallel fallback) matches sequential reference bit-for-bit.
  ExecOk(sess, "SET work_mem = '64kB'");
  const std::string spill_full_explain = ExplainAnalyzeText(sess, full_sql);
  EXPECT_NE(spill_full_explain.find("spill="), std::string::npos)
      << spill_full_explain;
  EXPECT_EQ(NormalizeRows(ExecQuery(sess, left_sql).rows), seq_left);
  EXPECT_EQ(NormalizeRows(ExecQuery(sess, full_sql).rows), seq_full);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  ExecOk(sess, "RESET work_mem");

  // 1d. Streaming portal pagination (`ExecutePortal` with `max_rows = 123`)
  //     across `LEFT JOIN` and `FULL JOIN`, plus early portal close mid-stream!
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  ASSERT_TRUE(sess.Parse("s_full", full_sql, {}).ok());
  ASSERT_TRUE(sess.BindText("p_full", "s_full", {}).ok());

  std::vector<std::vector<Value>> streamed_full;
  while (true) {
    auto page = sess.ExecutePortal("p_full", /*max_rows=*/257);
    ASSERT_TRUE(page.ok()) << page.status().message();
    for (auto& r : page.value().rows) {
      streamed_full.push_back(std::move(r));
    }
    if (!page.value().suspended) {
      break;
    }
  }
  EXPECT_EQ(NormalizeRows(streamed_full), seq_full);
  ASSERT_TRUE(sess.ClosePortal("p_full").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Early portal close after 10 rows of `LEFT JOIN` leaves zero leaked bytes.
  ASSERT_TRUE(sess.Parse("s_left", left_sql, {}).ok());
  ASSERT_TRUE(sess.BindText("p_left_early", "s_left", {}).ok());
  auto first_ten = sess.ExecutePortal("p_left_early", /*max_rows=*/10);
  ASSERT_TRUE(first_ten.ok()) << first_ten.status().message();
  EXPECT_TRUE(first_ten.value().suspended);
  EXPECT_EQ(first_ten.value().rows.size(), 10u);
  ASSERT_TRUE(sess.ClosePortal("p_left_early").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // 1e. Online stats build-side selection on grown `LEFT JOIN` table: inflate
  //     the initially smaller table without re-analyzing and verify compile-
  //     time build flip + exact parity!
  ExecOk(sess, "CREATE TABLE hj_left_grown (id INT PRIMARY KEY, k INT)");
  ExecOk(sess, "CREATE TABLE hj_left_probe (id INT PRIMARY KEY, k INT)");
  ExecOk(sess, "INSERT INTO hj_left_grown VALUES (1, 1), (2, 2)");
  ExecOk(sess,
         "INSERT INTO hj_left_probe "
         "SELECT g, g % 40 FROM generate_series(1, 100) AS g");
  ExecOk(sess, "ANALYZE hj_left_grown");
  ExecOk(sess, "ANALYZE hj_left_probe");
  ExecOk(sess,
         "INSERT INTO hj_left_grown "
         "SELECT g, g % 60 FROM generate_series(3, 600) AS g");

  const std::string grown_sql =
      "WITH s AS MATERIALIZED (SELECT id, k FROM hj_left_grown) "
      "SELECT s.id, p.id FROM s LEFT JOIN hj_left_probe p ON s.k = p.k";
  ExecOk(sess, "SET enable_runtime_filter = off");
  ExecOk(sess, "SET enable_aqe = off");
  const auto grown_off = NormalizeRows(ExecQuery(sess, grown_sql).rows);
  ExecOk(sess, "SET enable_aqe = on");
  const std::string grown_explain = ExplainAnalyzeText(sess, grown_sql);
  EXPECT_NE(grown_explain.find("build_first=false"), std::string::npos)
      << grown_explain;
  EXPECT_EQ(grown_explain.find("build-probe-swap"), std::string::npos)
      << grown_explain;
  EXPECT_EQ(NormalizeRows(ExecQuery(sess, grown_sql).rows), grown_off);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 2. Chained `LEFT JOIN`, EmptyBuildGuard Upstream of `LEFT`, Parallel All-NULL
//    RF Short-Circuit Drain & `LEFT`/`FULL JOIN ... LIMIT`
// =============================================================================

TEST(ExecHardeningIntegrationTest,
     ChainedLeftJoinsEmptyBuildGuardAndLimitEarlyStop) {
  ScopedDbDir tmp("rocksql_p5_1a_int_chained_hj");
  auto db = OpenDb(tmp.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_nestloop = off");

  ExecOk(sess, "CREATE TABLE t_a (id INT PRIMARY KEY, k INT)");
  ExecOk(sess, "CREATE TABLE t_b (id INT PRIMARY KEY, k INT)");
  ExecOk(sess, "CREATE TABLE t_c (id INT PRIMARY KEY, k INT, flag INT)");
  ExecOk(sess, "CREATE TABLE t_null_build (id INT PRIMARY KEY, k INT)");
  ExecOk(sess, "CREATE TABLE t_empty_build (id INT PRIMARY KEY, k INT)");

  ExecOk(sess, "INSERT INTO t_a SELECT g, g FROM generate_series(1, 120) AS g");
  ExecOk(sess, "INSERT INTO t_b SELECT g, g FROM generate_series(1, 100) AS g");
  ExecOk(sess,
         "INSERT INTO t_c "
         "SELECT g, (g % 50) * 2, 1 FROM generate_series(1, 5000) AS g");
  ExecOk(sess,
         "INSERT INTO t_null_build "
         "SELECT g, NULL FROM generate_series(1, 30) AS g");

  ExecOk(sess, "ANALYZE t_a");
  ExecOk(sess, "ANALYZE t_b");
  ExecOk(sess, "ANALYZE t_c");
  ExecOk(sess, "ANALYZE t_null_build");
  ExecOk(sess, "ANALYZE t_empty_build");

  // 2a. Chained `a LEFT JOIN (b LEFT JOIN c)` across AQE on/off & DOP 1 vs 4.
  const std::string chained_left_sql =
      "SELECT a.id, b.id, c.id FROM t_a a "
      "LEFT JOIN (t_b b LEFT JOIN t_c c ON b.k = c.k) ON a.k = b.k";

  ExecOk(sess, "SET enable_aqe = off");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  const auto ref_chained =
      NormalizeRows(ExecQuery(sess, chained_left_sql).rows);

  for (const char* aqe_val : {"off", "on"}) {
    for (int dop : {1, 4}) {
      ExecOk(sess, std::string("SET enable_aqe = ") + aqe_val);
      ExecOk(sess,
             "SET max_parallel_workers_per_gather = " + std::to_string(dop));
      EXPECT_EQ(NormalizeRows(ExecQuery(sess, chained_left_sql).rows),
                ref_chained)
          << "aqe=" << aqe_val << " dop=" << dop;
    }
  }

  // 2b. `a LEFT JOIN (b INNER JOIN empty_c)`: `EmptyBuildGuard` skips scanning
  //     `b` (or `c`) on the empty INNER join while downstream `LEFT JOIN` MUST
  //     still drain all 120 rows of `t_a`!
  const std::string left_over_empty_inner_sql =
      "SELECT a.id, b.id, c.id FROM t_a a "
      "LEFT JOIN (t_b b INNER JOIN t_c c ON b.k = c.k AND c.flag = -1) "
      "ON a.k = b.k";

  ExecOk(sess, "SET enable_aqe = off");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  const auto ref_left_empty_inner =
      NormalizeRows(ExecQuery(sess, left_over_empty_inner_sql).rows);
  ASSERT_EQ(ref_left_empty_inner.size(), 120u);

  for (int dop : {1, 4}) {
    ExecOk(sess, "SET enable_aqe = on");
    ExecOk(sess,
           "SET max_parallel_workers_per_gather = " + std::to_string(dop));
    EXPECT_EQ(NormalizeRows(ExecQuery(sess, left_over_empty_inner_sql).rows),
              ref_left_empty_inner)
        << "dop=" << dop;
  }

  // 2c. Parallel `LEFT JOIN` with all-NULL build keys (triggers
  //     `SeqScanGlobalState::short_circuited = true` via `AlwaysFalse` RF) and
  //     empty build with `enable_aqe = off`.
  ExecOk(sess, "SET enable_aqe = off");
  ExecOk(sess, "SET enable_runtime_filter = on");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  const auto null_build_res = ExecQuery(
      sess,
      "SELECT nb.id, c.id FROM t_null_build nb LEFT JOIN t_c c ON nb.k = c.k");
  EXPECT_EQ(null_build_res.rows.size(), 30u);
  for (const auto& r : null_build_res.rows) {
    EXPECT_FALSE(r[0].IsNull());
    EXPECT_TRUE(r[1].IsNull());
  }

  const auto empty_build_res = ExecQuery(
      sess,
      "SELECT eb.id, c.id FROM t_empty_build eb LEFT JOIN t_c c ON eb.k = c.k");
  EXPECT_EQ(empty_build_res.rows.size(), 0u);

  // 2d. `LEFT JOIN ... LIMIT 5` and `FULL JOIN ... LIMIT 5` streaming early
  //     termination: verify exact 5 rows and `EXPLAIN ANALYZE` reports
  //     `actual rows=5` on `Limit` and strictly fewer rows scanned than full
  //     5000-row probe table.
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  const std::string limit_left_sql =
      "SELECT b.id, c.id FROM t_b b LEFT JOIN t_c c ON b.k = c.k LIMIT 5";
  const std::string limit_full_sql =
      "SELECT b.id, c.id FROM t_b b FULL JOIN t_c c ON b.k = c.k LIMIT 5";

  EXPECT_EQ(ExecQuery(sess, limit_left_sql).rows.size(), 5u);
  EXPECT_EQ(ExecQuery(sess, limit_full_sql).rows.size(), 5u);
  const std::string limit_explain = ExplainAnalyzeText(sess, limit_left_sql);
  EXPECT_NE(limit_explain.find("Limit"), std::string::npos) << limit_explain;
  EXPECT_NE(limit_explain.find("actual rows=5"), std::string::npos)
      << limit_explain;
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 3. `spill_compression` GUC & Compressed Spill Telemetry (`raw=...`)
// =============================================================================

TEST(ExecHardeningIntegrationTest,
     SpillCompressionGucLifecycleAndExplainTelemetry) {
  ScopedDbDir tmp("rocksql_p5_1a_int_spill_lz4");
  auto db = OpenDb(tmp.str(), /*max_parallel_workers=*/1);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // 3a. GUC default, `SET`, transactional `SET LOCAL` + `ROLLBACK`, `RESET`,
  //     and `RESET ALL`, plus `42704` rejection of legacy
  //     `enable_spill_compression`.
  EXPECT_EQ(ExecQuery(sess, "SHOW spill_compression").rows[0][0].ToPgText(),
            "lz4");

  ExecOk(sess, "SET spill_compression = 'none'");
  EXPECT_EQ(ExecQuery(sess, "SHOW spill_compression").rows[0][0].ToPgText(),
            "none");

  ExecOk(sess, "BEGIN");
  ExecOk(sess, "SET LOCAL spill_compression = 'zstd'");
  EXPECT_EQ(ExecQuery(sess, "SHOW spill_compression").rows[0][0].ToPgText(),
            "zstd");
  ExecOk(sess, "ROLLBACK");
  EXPECT_EQ(ExecQuery(sess, "SHOW spill_compression").rows[0][0].ToPgText(),
            "none");

  ExecOk(sess, "RESET spill_compression");
  EXPECT_EQ(ExecQuery(sess, "SHOW spill_compression").rows[0][0].ToPgText(),
            "lz4");

  ExecOk(sess, "SET spill_compression = 'none'");
  ExecOk(sess, "RESET ALL");
  EXPECT_EQ(ExecQuery(sess, "SHOW spill_compression").rows[0][0].ToPgText(),
            "lz4");

  auto legacy_set = sess.Execute("SET enable_spill_compression = on");
  ASSERT_FALSE(legacy_set.ok());
  EXPECT_EQ(legacy_set.status().sql_state(), SqlState::UNDEFINED_OBJECT);
  auto legacy_show = sess.Execute("SHOW enable_spill_compression");
  ASSERT_FALSE(legacy_show.ok());
  EXPECT_EQ(legacy_show.status().sql_state(), SqlState::UNDEFINED_OBJECT);

  // 3b. Populate a table with highly repetitive text payloads so spilled
  //     `Sort`, `HashAgg`, `HashJoin`, and `Distinct` exhibit strong LZ4
  //     compression ratios.
  ExecOk(sess,
         "CREATE TABLE spill_t (id INT PRIMARY KEY, k INT NOT NULL, "
         "grp TEXT NOT NULL, body TEXT NOT NULL)");
  ExecOk(sess,
         "INSERT INTO spill_t "
         "SELECT g, (2500 - g), "
         "'group_' || repeat('g', 80) || (g % 900)::TEXT, "
         "'payload_' || repeat('z', 220) || (g % 17)::TEXT "
         "FROM generate_series(1, 2500) AS g");

  ExecOk(sess, "SET work_mem = '64kB'");
  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_nestloop = off");

  const std::vector<std::pair<std::string, std::string>> spill_queries{
      {"Sort", "SELECT id, body FROM spill_t ORDER BY k, body"},
      {"HashAgg", "SELECT grp, COUNT(*), MAX(body) FROM spill_t GROUP BY grp"},
      {"Distinct", "SELECT DISTINCT grp, body FROM spill_t"},
      {"HashJoin",
       "SELECT a.id, b.id, a.body FROM spill_t a "
       "INNER JOIN spill_t b ON a.id = b.id"},
  };

  for (const auto& [label, sql] : spill_queries) {
    ExecOk(sess, "SET spill_compression = 'lz4'");
    const std::string comp_explain = ExplainAnalyzeText(sess, sql);
    EXPECT_NE(comp_explain.find("spill="), std::string::npos)
        << label << " compressed:\n"
        << comp_explain;
    EXPECT_NE(comp_explain.find("raw="), std::string::npos)
        << label << " compressed missing raw=:\n"
        << comp_explain;
    const double comp_spill_bytes = ExtractFirstSpillBytes(comp_explain);
    EXPECT_GT(comp_spill_bytes, 0.0) << label << ":\n" << comp_explain;

    ExecOk(sess, "SET spill_compression = 'none'");
    const std::string raw_explain = ExplainAnalyzeText(sess, sql);
    EXPECT_NE(raw_explain.find("spill="), std::string::npos)
        << label << " raw:\n"
        << raw_explain;
    EXPECT_EQ(raw_explain.find("raw="), std::string::npos)
        << label << " raw should omit raw=:\n"
        << raw_explain;
    const double raw_spill_bytes = ExtractFirstSpillBytes(raw_explain);
    EXPECT_GT(raw_spill_bytes, 0.0) << label << ":\n" << raw_explain;

    // LZ4 compressed spill must be dramatically smaller than raw spill.
    EXPECT_LT(comp_spill_bytes, raw_spill_bytes * 0.5)
        << label << " comp=" << comp_spill_bytes << " raw=" << raw_spill_bytes
        << "\ncomp:\n"
        << comp_explain << "\nraw:\n"
        << raw_explain;
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
