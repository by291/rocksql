// =============================================================================
// tests/integration/agg_join_spill_test.cpp — Spill Tests
// =============================================================================
//
// Embedded end-to-end integration tests for `HashAgg`, `HashJoin`,
// and `NestedLoopJoin` compact storage & partitioned spilling:
//   1. `HashAgg` Partition-Freeze spill equivalence (`64kB` vs `64MB`) across
//      all aggregate types (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`,
//      `BOOL_OR`, `STRING_AGG`), PG-equivalent keys (`-0.0`/`+0.0`/`NaN`,
//      `INTERVAL '1 mon'`/`'30 days'`, `JSONB '1'`/`'1.0'`, `NULL`), recursive
//      skew splits, 0-row grouped/ungrouped, early `LIMIT`, and `57014` cancel.
//   2. `HashJoin` Grace-Hash spill equivalence (`64kB` vs `64MB`) across ALL 6
//      join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), both
//      build/probe orientations, residual predicates (`ON ... AND ...`), NULL
//      join keys on both sides, duplicate/skewed keys + recursive split,
//      stacked two-level spilled joins (`(A JOIN B) JOIN C`), `LIMIT`,
//      suspended `ClosePortal()` abort, `statement_timeout` cancel, and
//      `DbConfig::max_query_memory_bytes`.
//   3. `NestedLoopJoin` (`CROSS`, `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`,
//      `ANTI`, 0-column pruned right side) correctness + telemetry + zero-leak
//      memory accounting.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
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
          EXPECT_TRUE((std::isnan(da) && std::isnan(db)) ||
                      std::fabs(da - db) <= 1e-9)
              << "row=" << r << " col=" << c << " a=" << da << " b=" << db;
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
          EXPECT_EQ(a, b) << "row=" << r << " col=" << c
                          << " actual=" << a.ToPgText()
                          << " expected=" << b.ToPgText();
          break;
      }
    }
  }
}

class AggJoinSpillTest : public ::testing::Test {
 protected:
  void OpenDb(DbConfig cfg = DbConfig{}) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    data_dir_ = fs::temp_directory_path() /
                (std::string("rocksql_p3_1b_int_") + info->name());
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

  [[nodiscard]] std::string ExecExplainText(Session* sess,
                                            const std::string& sql) {
    QueryResult r = ExecSingle(sess, "EXPLAIN ANALYZE " + sql);
    std::string out;
    for (const auto& row : r.rows) {
      if (!out.empty()) {
        out.push_back('\n');
      }
      out += row[0].GetText();
    }
    return out;
  }

  fs::path data_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(AggJoinSpillTest,
       HashAggPartitionFreezeSpillAllAggregatesSkewAndCleanup) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE agg_t ("
                            "  k TEXT, "
                            "  f DOUBLE PRECISION, "
                            "  iv INTERVAL, "
                            "  doc JSONB, "
                            "  v INT, "
                            "  flag BOOLEAN, "
                            "  tag TEXT"
                            ")")
                  .ok());

  // Populate 1,400 rows across ~700 wide unique keys (~2 KiB each => ~1.4 MiB
  // unique key footprint across 16 partitions > 64kB `work_mem` per partition,
  // exercising BOTH initial Partition-Freeze AND recursive `depth >= 1` splits!).
  auto ins = sess->Execute(
      "INSERT INTO agg_t "
      "SELECT CASE WHEN g % 70 = 0 THEN NULL "
      "            ELSE repeat('K', 2000) || '_' || (g % 700)::text END, "
      "       CASE WHEN g % 35 = 0 THEN 'NaN'::double precision "
      "            WHEN g % 2 = 0 THEN '-0.0'::double precision "
      "            ELSE 0.0::double precision END, "
      "       CASE WHEN g % 2 = 0 THEN INTERVAL '1 month' "
      "            ELSE INTERVAL '30 days' END, "
      "       CASE WHEN g % 2 = 0 THEN '1'::jsonb ELSE '1.0'::jsonb END, "
      "       (g % 100), "
      "       (g % 3 = 0), "
      "       't' || (g % 5)::text "
      "FROM generate_series(1, 1400) AS g");
  ASSERT_TRUE(ins.ok()) << ins.status().message();

  const std::string agg_sql =
      "SELECT k, f, iv, doc, COUNT(*), COUNT(v), SUM(v), AVG(v), "
      "       MIN(v), MAX(v), BOOL_AND(flag), BOOL_OR(flag), "
      "       LENGTH(STRING_AGG(tag, ',')) "
      "FROM agg_t "
      "GROUP BY k, f, iv, doc "
      "ORDER BY k ASC NULLS FIRST, f ASC";

  // 1. In-memory baseline (`64MB`).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
  const QueryResult in_mem = ExecSingle(sess.get(), agg_sql);
  ASSERT_GT(in_mem.rows.size(), 650U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 2. Spilled Partition-Freeze HashAgg (`64kB`).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  const QueryResult spilled = ExecSingle(sess.get(), agg_sql);
  ExpectPgEquivalentRows(spilled.rows, in_mem.rows);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 3. EXPLAIN ANALYZE on pure HashAgg confirms spill telemetry.
  const std::string plan = ExecExplainText(
      sess.get(), "SELECT k, COUNT(*), SUM(v) FROM agg_t GROUP BY k");
  EXPECT_NE(plan.find("HashAgg"), std::string::npos) << plan;
  EXPECT_NE(plan.find("memory="), std::string::npos) << plan;
  EXPECT_NE(plan.find("spill="), std::string::npos) << plan;
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 4. Early LIMIT 5 over spilled HashAgg cleans up completely.
  const QueryResult limited = ExecSingle(
      sess.get(), "SELECT k, COUNT(*) FROM agg_t GROUP BY k LIMIT 5");
  EXPECT_EQ(limited.rows.size(), 5U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 5. 0-row grouped vs ungrouped SQL semantics under tight work_mem.
  ASSERT_TRUE(sess->Execute("CREATE TABLE empty_agg (k TEXT, v INT)").ok());
  EXPECT_TRUE(
      ExecSingle(sess.get(), "SELECT k, COUNT(*) FROM empty_agg GROUP BY k")
          .rows.empty());
  const QueryResult global_zero =
      ExecSingle(sess.get(), "SELECT COUNT(*), SUM(v) FROM empty_agg");
  ASSERT_EQ(global_zero.rows.size(), 1U);
  EXPECT_EQ(global_zero.rows[0][0].GetInt8(), 0);
  EXPECT_TRUE(global_zero.rows[0][1].IsNull());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(AggJoinSpillTest,
       GraceHashJoinAllSixTypesResidualNullsSkewStackedAndCleanup) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE hj_a ("
                            "  id INT PRIMARY KEY, "
                            "  k TEXT, "
                            "  v INT, "
                            "  pad TEXT"
                            ")")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE hj_b ("
                            "  id INT PRIMARY KEY, "
                            "  k TEXT, "
                            "  v INT, "
                            "  pad TEXT"
                            ")")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE hj_c ("
                            "  id INT PRIMARY KEY, "
                            "  k TEXT, "
                            "  pad TEXT"
                            ")")
                  .ok());

  // `hj_a`: 420 rows × ~1.5 KiB (~630 KiB > 64 KiB `work_mem`), containing:
  //   - NULL keys (g % 20 == 0)
  //   - Duplicate keys matching `hj_b` (`k = 'K_' || (g % 180)`)
  //   - Unmatched keys (`k = 'A_ONLY_' || g` for g > 360)
  auto ins_a = sess->Execute(
      "INSERT INTO hj_a "
      "SELECT g, "
      "       CASE WHEN g % 20 = 0 THEN NULL "
      "            WHEN g > 360 THEN 'A_ONLY_' || g::text "
      "            ELSE 'K_' || (g % 180)::text END, "
      "       g % 50, "
      "       repeat('A', 1500) || '_' || g::text "
      "FROM generate_series(1, 420) AS g");
  ASSERT_TRUE(ins_a.ok()) << ins_a.status().message();

  // `hj_b`: 460 rows × ~1.5 KiB (~690 KiB > 64 KiB `work_mem`), containing:
  //   - NULL keys (g % 23 == 0)
  //   - Overlapping keys (`k = 'K_' || (g % 200)`)
  //   - Unmatched keys (`k = 'B_ONLY_' || g` for g > 400)
  auto ins_b = sess->Execute(
      "INSERT INTO hj_b "
      "SELECT g, "
      "       CASE WHEN g % 23 = 0 THEN NULL "
      "            WHEN g > 400 THEN 'B_ONLY_' || g::text "
      "            ELSE 'K_' || (g % 200)::text END, "
      "       g % 50, "
      "       repeat('B', 1500) || '_' || g::text "
      "FROM generate_series(1, 460) AS g");
  ASSERT_TRUE(ins_b.ok()) << ins_b.status().message();

  // `hj_c`: 300 rows × ~1.5 KiB for stacked 3-way spilled join `(A JOIN B) JOIN C`.
  auto ins_c = sess->Execute(
      "INSERT INTO hj_c "
      "SELECT g, 'K_' || (g % 120)::text, repeat('C', 1500) || '_' || g::text "
      "FROM generate_series(1, 300) AS g");
  ASSERT_TRUE(ins_c.ok()) << ins_c.status().message();

  auto verify_join_equivalence = [&](const std::string& label,
                                     const std::string& sql,
                                     bool require_spill) {
    SCOPED_TRACE(label);
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    const QueryResult mem = ExecSingle(sess.get(), sql);
    EXPECT_EQ(CountSpillFiles(), 0U);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

    ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
    const QueryResult spill = ExecSingle(sess.get(), sql);
    ExpectPgEquivalentRows(spill.rows, mem.rows);
    EXPECT_EQ(CountSpillFiles(), 0U);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

    if (require_spill) {
      const std::string plan = ExecExplainText(sess.get(), sql);
      EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
      EXPECT_NE(plan.find("spill="), std::string::npos) << plan;
      EXPECT_EQ(CountSpillFiles(), 0U);
      EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);
    }
  };

  // 1. INNER JOIN (with residual predicate).
  verify_join_equivalence(
      "INNER_RESIDUAL",
      "SELECT a.id, b.id, length(a.pad), length(b.pad) "
      "FROM hj_a a INNER JOIN hj_b b ON a.k = b.k AND a.v < b.v "
      "ORDER BY a.id, b.id",
      /*require_spill=*/true);

  // 2. LEFT OUTER JOIN (with residual predicate + NULL keys).
  verify_join_equivalence(
      "LEFT_RESIDUAL",
      "SELECT a.id, b.id, length(a.pad), length(b.pad) "
      "FROM hj_a a LEFT JOIN hj_b b ON a.k = b.k AND a.v <= b.v "
      "ORDER BY a.id ASC, b.id ASC NULLS LAST",
      /*require_spill=*/true);

  // 3. RIGHT OUTER JOIN (tests flipped `output_build_first == false`!).
  verify_join_equivalence(
      "RIGHT_RESIDUAL",
      "SELECT a.id, b.id, length(a.pad), length(b.pad) "
      "FROM hj_a a RIGHT JOIN hj_b b ON a.k = b.k AND a.v >= b.v "
      "ORDER BY b.id ASC, a.id ASC NULLS LAST",
      /*require_spill=*/true);

  // 4. FULL OUTER JOIN (tests `unmatched_probe_file`, `null_key_build_file`,
  //    AND unmatched build partitions!).
  verify_join_equivalence(
      "FULL_RESIDUAL",
      "SELECT a.id, b.id, length(a.pad), length(b.pad) "
      "FROM hj_a a FULL OUTER JOIN hj_b b ON a.k = b.k AND a.v = b.v "
      "ORDER BY a.id ASC NULLS LAST, b.id ASC NULLS LAST",
      /*require_spill=*/true);

  // 5. SEMI JOIN (`EXISTS` decorrelated to HashJoin SEMI with residual).
  verify_join_equivalence(
      "SEMI",
      "SELECT a.id, length(a.pad) FROM hj_a a "
      "WHERE EXISTS (SELECT 1 FROM hj_b b "
      "              WHERE b.k = a.k AND b.v > a.v AND length(b.pad) > 0) "
      "ORDER BY a.id",
      /*require_spill=*/true);

  // 6. ANTI JOIN (`NOT EXISTS` decorrelated to HashJoin ANTI with residual).
  verify_join_equivalence(
      "ANTI",
      "SELECT a.id, length(a.pad) FROM hj_a a "
      "WHERE NOT EXISTS (SELECT 1 FROM hj_b b "
      "                  WHERE b.k = a.k AND b.v > a.v AND length(b.pad) > 0) "
      "ORDER BY a.id",
      /*require_spill=*/true);

  // 7. Stacked two-level spilled join `(A INNER JOIN B) INNER JOIN C` (tests
  //    chained `Pipeline::Drain()` across two consecutive `HashJoinProbeOp`s!).
  verify_join_equivalence(
      "STACKED_TWO_LEVEL",
      "SELECT a.id, b.id, c.id, length(a.pad), length(b.pad), length(c.pad) "
      "FROM hj_a a INNER JOIN hj_b b ON a.k = b.k "
      "            INNER JOIN hj_c c ON b.k = c.k "
      "WHERE a.v < 12 AND b.v < 12 "
      "ORDER BY a.id, b.id, c.id",
      /*require_spill=*/true);

  // 8. Early LIMIT over spilled INNER & FULL joins + early `ClosePortal` on
  //    suspended streaming spilled `HashJoin` portal (tests `PullNextChunk`
  //    `Drain()` + immediate `.spill` cleanup!).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  const QueryResult lim_inner =
      ExecSingle(sess.get(),
                 "SELECT a.id, b.id, length(a.pad), length(b.pad) "
                 "FROM hj_a a INNER JOIN hj_b b ON a.k = b.k LIMIT 7");
  EXPECT_EQ(lim_inner.rows.size(), 7U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  const QueryResult lim_full =
      ExecSingle(sess.get(),
                 "SELECT a.id, b.id, length(a.pad), length(b.pad) "
                 "FROM hj_a a FULL JOIN hj_b b ON a.k = b.k LIMIT 7");
  EXPECT_EQ(lim_full.rows.size(), 7U);
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  ASSERT_TRUE(sess->Parse("spilled_hj_stmt",
                          "SELECT a.id, b.id, length(a.pad), length(b.pad) "
                          "FROM hj_a a INNER JOIN hj_b b ON a.k = b.k",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("spilled_hj_portal", "spilled_hj_stmt", {}).ok());
  auto partial = sess->ExecutePortal("spilled_hj_portal", /*max_rows=*/5);
  ASSERT_TRUE(partial.ok()) << partial.status().message();
  EXPECT_TRUE(partial.value().suspended);
  EXPECT_EQ(partial.value().rows.size(), 5U);
  ASSERT_TRUE(sess->ClosePortal("spilled_hj_portal").ok());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(AggJoinSpillTest,
       HashJoinRecursiveSkewGlobalMemoryCapAndNestedLoopJoinCompact) {
  DbConfig cfg;
  cfg.max_query_memory_bytes = 128ULL * 1024ULL;  // 128 KiB global cap
  OpenDb(cfg);
  auto sess = db_->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nlj_l (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nlj_r (id INT PRIMARY KEY, v INT, pad TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO nlj_l SELECT g, g FROM generate_series(1, 20) g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO nlj_r SELECT g, g * 2, repeat('N', 100) "
                    "FROM generate_series(1, 15) g")
          .ok());

  // NestedLoopJoin: CROSS, non-equi INNER, LEFT, RIGHT, FULL, and 0-column
  // pruned right side (`SELECT COUNT(*) FROM nlj_l CROSS JOIN nlj_r`).
  EXPECT_EQ(
      ExecSingle(sess.get(), "SELECT COUNT(*) FROM nlj_l CROSS JOIN nlj_r")
          .rows[0][0]
          .GetInt8(),
      300);

  const QueryResult nlj_full = ExecSingle(
      sess.get(),
      "SELECT l.id, r.id FROM nlj_l l FULL JOIN nlj_r r ON l.v > r.v + 25 "
      "ORDER BY l.id ASC NULLS LAST, r.id ASC NULLS LAST");
  EXPECT_EQ(nlj_full.rows.size(), 35U);

  // ordered inequality `l.v < r.v` lowers to `RangeJoin`, while
  // non-ordered `l.v <> r.v` continues to exercise compact `NestedLoopJoin`.
  const std::string nlj_plan = ExecExplainText(
      sess.get(),
      "SELECT l.id, r.id FROM nlj_l l LEFT JOIN nlj_r r ON l.v <> r.v");
  EXPECT_NE(nlj_plan.find("NestedLoopJoin"), std::string::npos) << nlj_plan;
  EXPECT_NE(nlj_plan.find("memory="), std::string::npos) << nlj_plan;

  const std::string rj_plan = ExecExplainText(
      sess.get(),
      "SELECT l.id, r.id FROM nlj_l l LEFT JOIN nlj_r r ON l.v < r.v");
  EXPECT_NE(rj_plan.find("RangeJoin"), std::string::npos) << rj_plan;
  EXPECT_NE(rj_plan.find("memory="), std::string::npos) << rj_plan;
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // Heavy build table forcing recursive `depth >= 1` Grace-Hash split + global
  // `max_query_memory_bytes` spilling even with default `work_mem = 4MB`!
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE big_b (id INT PRIMARY KEY, k INT, pad TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE big_p (id INT PRIMARY KEY, k INT, pad TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO big_b "
              "SELECT g, g, repeat('X', 2500) FROM generate_series(1, 1000) g")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO big_p "
              "SELECT g, g, repeat('Y', 200) FROM generate_series(1, 1000) g")
          .ok());

  const std::string join_sql =
      "SELECT COUNT(b.pad), COUNT(p.pad) "
      "FROM big_b b INNER JOIN big_p p ON b.k = p.k";
  const QueryResult cnt = ExecSingle(sess.get(), join_sql);
  EXPECT_EQ(cnt.rows[0][0].GetInt8(), 1000);
  EXPECT_EQ(cnt.rows[0][1].GetInt8(), 1000);

  const std::string hj_plan = ExecExplainText(sess.get(), join_sql);
  EXPECT_NE(hj_plan.find("spill="), std::string::npos) << hj_plan;
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(AggJoinSpillTest, CancellationDuringSpilledHashAggAndHashJoinZeroLeaks) {
  OpenDb();
  auto sess = db_->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE c_t (id INT PRIMARY KEY, k TEXT, v INT)")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO c_t "
                            "SELECT g, repeat('Q', 1500) || '_' || g::text, g "
                            "FROM generate_series(1, 600) g")
                  .ok());

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  ASSERT_TRUE(sess->Execute("SET statement_timeout = '1ms'").ok());

  auto agg_cancel = sess->Execute(
      "SELECT a.k || '_' || g::text, COUNT(*) "
      "FROM c_t a, generate_series(1, 50) g "
      "GROUP BY a.k || '_' || g::text");
  EXPECT_FALSE(agg_cancel.ok());
  if (!agg_cancel.ok()) {
    EXPECT_EQ(agg_cancel.status().sql_state(), SqlState::QUERY_CANCELED);
  }
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  auto join_cancel = sess->Execute(
      "SELECT a.id, b.id FROM c_t a INNER JOIN c_t b ON a.k = b.k, "
      "generate_series(1, 200) g");
  EXPECT_FALSE(join_cancel.ok());
  if (!join_cancel.ok()) {
    EXPECT_EQ(join_cancel.status().sql_state(), SqlState::QUERY_CANCELED);
  }
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

TEST_F(AggJoinSpillTest, FlippedOrientationEmptyPartitionsSkewErrorsAndNlj) {
  OpenDb();
  auto sess = db_->CreateSession();

  // 1. Spilled `HashJoin` with `output_build_first == false` on `LEFT`, `RIGHT`,
  //    and `FULL` (left table has 900 rows >> right table 200 rows, so CBO
  //    selects right as Build and left as Probe!).
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE big_l ("
                    "  id INT PRIMARY KEY, k1 INT, k2 TEXT, v INT, pad TEXT"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE small_r ("
                    "  id INT PRIMARY KEY, k1 INT, k2 TEXT, v INT, pad TEXT"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO big_l "
                    "SELECT g, g % 40, CASE WHEN g % 19 = 0 THEN NULL "
                    "                       ELSE 'K_' || (g % 25)::text END, "
                    "       g % 10, repeat('L', 800) "
                    "FROM generate_series(1, 900) g")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO small_r "
              "SELECT g, g % 40, CASE WHEN g % 17 = 0 THEN NULL "
              "                       ELSE 'K_' || (g % 20)::text END, "
              "       g % 10, repeat('R', 790) || '_' || (100000000 + g)::text "
              "FROM generate_series(1, 200) g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE big_l").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE small_r").ok());

  auto verify_equiv_and_plan = [&](const std::string& label,
                                   const std::string& sql,
                                   const std::string& required_plan_substr,
                                   bool sort_rows_for_compare = false) {
    SCOPED_TRACE(label);
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    QueryResult mem = ExecSingle(sess.get(), sql);

    ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
    QueryResult spill = ExecSingle(sess.get(), sql);
    if (sort_rows_for_compare) {
      auto row_key = [](const std::vector<Value>& row) {
        std::string key;
        for (size_t c = 0; c < row.size(); ++c) {
          if (c > 0) {
            key += '\x1F';
          }
          key += row[c].IsNull() ? "\x01NULL" : ("\x02" + row[c].ToPgText());
        }
        return key;
      };
      auto cmp = [&](const std::vector<Value>& a, const std::vector<Value>& b) {
        return row_key(a) < row_key(b);
      };
      std::sort(mem.rows.begin(), mem.rows.end(), cmp);
      std::sort(spill.rows.begin(), spill.rows.end(), cmp);
    }
    ExpectPgEquivalentRows(spill.rows, mem.rows);

    const std::string plan = ExecExplainText(sess.get(), sql);
    EXPECT_NE(plan.find("spill="), std::string::npos) << plan;
    if (!required_plan_substr.empty()) {
      EXPECT_NE(plan.find(required_plan_substr), std::string::npos) << plan;
    }
    EXPECT_EQ(CountSpillFiles(), 0U);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);
  };

  // Composite multi-column key `(k1, k2)` + residual + `build_first=false`.
  verify_equiv_and_plan("FLIPPED_LEFT_COMPOSITE",
                        "SELECT l.id, r.id, length(l.pad), length(r.pad) "
                        "FROM big_l l LEFT JOIN small_r r "
                        "  ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.v <= r.v "
                        "ORDER BY l.id ASC, r.id ASC NULLS LAST",
                        "build_first=false");

  verify_equiv_and_plan("FLIPPED_RIGHT_COMPOSITE",
                        "SELECT l.id, r.id, length(l.pad), length(r.pad) "
                        "FROM big_l l RIGHT JOIN small_r r "
                        "  ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.v >= r.v "
                        "ORDER BY r.id ASC, l.id ASC NULLS LAST",
                        "build_first=false");

  verify_equiv_and_plan("FLIPPED_FULL_COMPOSITE",
                        "SELECT l.id, r.id, length(l.pad), length(r.pad) "
                        "FROM big_l l FULL OUTER JOIN small_r r "
                        "  ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.v = r.v "
                        "ORDER BY l.id ASC NULLS LAST, r.id ASC NULLS LAST",
                        "build_first=false");

  // 2. Empty-probe and sparse-build partitions under spill (`INNER`, `LEFT`,
  //    `RIGHT`, `FULL`, `ANTI`), plus 0-column pruned probe side.
  ASSERT_TRUE(sess->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY, k1 INT, "
                            "k2 TEXT, pad TEXT)")
                  .ok());
  verify_equiv_and_plan(
      "EMPTY_PROBE_LEFT",
      "SELECT r.id, e.id, length(r.pad), length(e.pad) "
      "FROM small_r r LEFT JOIN empty_t e ON r.k1 = e.k1 AND r.k2 = e.k2 "
      "ORDER BY r.id",
      "");
  verify_equiv_and_plan(
      "EMPTY_PROBE_FULL",
      "SELECT r.id, e.id, length(r.pad), length(e.pad) "
      "FROM small_r r FULL OUTER JOIN empty_t e ON r.k1 = e.k1 AND r.k2 = e.k2 "
      "ORDER BY r.id",
      "");
  verify_equiv_and_plan(
      "EMPTY_PROBE_INNER",
      "SELECT r.id, e.id, length(r.pad), length(e.pad) "
      "FROM small_r r INNER JOIN empty_t e ON r.k1 = e.k1 AND r.k2 = e.k2 "
      "ORDER BY r.id",
      "");

  // Wide join-key SEMI (`build_types` carries only the join key `pad`, 0 extra
  // payload columns) exceeding `work_mem = '64kB'`!
  verify_equiv_and_plan("PRUNED_BUILD_SIDE_SEMI",
                        "SELECT l.id FROM big_l l "
                        "WHERE l.pad IN (SELECT r.pad FROM small_r r) "
                        "ORDER BY l.id",
                        "");

  // 3. Single-key extreme skew + `> 1024` fan-out with residual predicate and
  //    `probe_outer` (`RIGHT JOIN`) under `work_mem = '64kB'`.
  ASSERT_TRUE(sess->Execute("CREATE TABLE skew_b (id INT PRIMARY KEY, k TEXT, "
                            "v INT, pad TEXT)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE skew_p (id INT PRIMARY KEY, k TEXT, "
                            "v INT, pad TEXT)")
                  .ok());
  // 1100 identical-key rows (> kStandardVectorSize=1024 AND > 64 KiB work_mem!)
  ASSERT_TRUE(sess->Execute("INSERT INTO skew_b "
                            "SELECT g, 'HOT', g % 10, repeat('S', 120) "
                            "FROM generate_series(1, 1100) g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO skew_p "
                            "SELECT g, CASE WHEN g <= 3 THEN 'HOT' ELSE "
                            "'MISS_' || g::text END, "
                            "       g % 10, repeat('P', 120) "
                            "FROM generate_series(1, 10) g")
                  .ok());

  verify_equiv_and_plan(
      "SINGLE_KEY_FANOUT_RIGHT_RESIDUAL",
      "SELECT b.id, p.id, length(b.pad), length(p.pad) "
      "FROM skew_b b RIGHT JOIN skew_p p ON b.k = p.k AND b.v = p.v "
      "ORDER BY p.id ASC, b.id ASC NULLS LAST",
      "");

  // Single-key extreme skew in `HashAgg` (`GROUP BY` 1 hot key + 250 cold keys).
  // Omit top-level `ORDER BY k` so the optimizer keeps `HashAgg` (rather than
  // selecting `StreamAgg(Sort)` to serve `ORDER BY`) and compare sorted rows.
  verify_equiv_and_plan(
      "HASHAGG_SINGLE_KEY_EXTREME_SKEW",
      "SELECT k, COUNT(*), SUM(v), MIN(length(pad)) "
      "FROM ("
      "  SELECT k, v, pad FROM skew_b "
      "  UNION ALL "
      "  SELECT repeat('C', 500) || '_' || g::text, g, repeat('Z', 100) "
      "  FROM generate_series(1, 250) g"
      ") t "
      "GROUP BY k",
      "HashAgg", /*sort_rows_for_compare=*/true);

  // 4. Narrow-row `INT4` `HashAgg` spilling purely via HT-doubling + `groups`
  //    vector tracking (`work_mem = '64kB'`).
  verify_equiv_and_plan(
      "NARROW_INT4_HASHAGG_HT_SPILL",
      "SELECT g, COUNT(*) FROM generate_series(1, 4000) g GROUP BY g",
      "HashAgg", /*sort_rows_for_compare=*/true);

  // 5. Runtime errors mid-spill (`1 / 0` in `HashJoin` residual and `INT8`
  //    overflow `22003` in spilled `HashAgg`) leave 0 `.spill` files & 0 RAM.
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  auto hj_err = sess->Execute(
      "SELECT l.id, r.id, length(l.pad), length(r.pad) "
      "FROM big_l l INNER JOIN small_r r "
      "  ON l.k1 = r.k1 AND (1 / (l.v - r.v)) >= 0");
  EXPECT_FALSE(hj_err.ok());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  auto agg_err = sess->Execute(
      "SELECT repeat('O', 600) || '_' || (g % 250)::text AS k, "
      "       SUM(CASE WHEN g = 250 THEN 9223372036854775807::bigint "
      "                ELSE 9223372036854775807::bigint END) "
      "FROM generate_series(1, 500) g "
      "GROUP BY repeat('O', 600) || '_' || (g % 250)::text");
  EXPECT_FALSE(agg_err.ok());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 6. Suspended `ClosePortal()` on BOTH spilled `HashAgg` and spilled `FULL JOIN`.
  ASSERT_TRUE(sess->Parse("spilled_agg_portal_stmt",
                          "SELECT k1, k2, COUNT(*), MAX(length(pad)) "
                          "FROM big_l GROUP BY k1, k2",
                          {})
                  .ok());
  ASSERT_TRUE(
      sess->BindText("spilled_agg_portal", "spilled_agg_portal_stmt", {}).ok());
  auto agg_part = sess->ExecutePortal("spilled_agg_portal", /*max_rows=*/3);
  ASSERT_TRUE(agg_part.ok()) << agg_part.status().message();
  EXPECT_TRUE(agg_part.value().suspended);
  ASSERT_TRUE(sess->ClosePortal("spilled_agg_portal").ok());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  ASSERT_TRUE(
      sess->Parse("spilled_full_portal_stmt",
                  "SELECT l.id, r.id, length(l.pad), length(r.pad) "
                  "FROM big_l l FULL OUTER JOIN small_r r ON l.k2 = r.k2",
                  {})
          .ok());
  ASSERT_TRUE(
      sess->BindText("spilled_full_portal", "spilled_full_portal_stmt", {})
          .ok());
  auto full_part = sess->ExecutePortal("spilled_full_portal", /*max_rows=*/5);
  ASSERT_TRUE(full_part.ok()) << full_part.status().message();
  EXPECT_TRUE(full_part.value().suspended);
  ASSERT_TRUE(sess->ClosePortal("spilled_full_portal").ok());
  EXPECT_EQ(CountSpillFiles(), 0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  // 7. `NestedLoopJoin` `INNER` (non-equi), `RIGHT`, `SEMI`, `ANTI`, and early
  //    `LIMIT` with `RootMemoryPool::QueryCurrentBytes() == 0` checks.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nlj2_a (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nlj2_b (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO nlj2_a SELECT g, g FROM generate_series(1, 15) g")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO nlj2_b SELECT g, g * 2 FROM "
                            "generate_series(1, 10) g")
                  .ok());

  EXPECT_GT(ExecSingle(sess.get(),
                       "SELECT a.id, b.id FROM nlj2_a a INNER JOIN nlj2_b b "
                       "ON a.v < b.v")
                .rows.size(),
            0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  EXPECT_GT(ExecSingle(sess.get(),
                       "SELECT a.id, b.id FROM nlj2_a a RIGHT JOIN nlj2_b b "
                       "ON a.v > b.v + 8")
                .rows.size(),
            0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  EXPECT_GT(ExecSingle(sess.get(),
                       "SELECT a.id FROM nlj2_a a "
                       "WHERE EXISTS (SELECT 1 FROM nlj2_b b WHERE b.v > a.v)")
                .rows.size(),
            0U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  EXPECT_EQ(ExecSingle(sess.get(),
                       "SELECT a.id FROM nlj2_a a "
                       "WHERE NOT EXISTS (SELECT 1 FROM nlj2_b b "
                       "                  WHERE b.v > a.v + 10)")
                .rows.size(),
            6U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  EXPECT_EQ(ExecSingle(sess.get(),
                       "SELECT a.id, b.id FROM nlj2_a a FULL JOIN nlj2_b b "
                       "ON a.v < b.v LIMIT 4")
                .rows.size(),
            4U);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0U);

  sess.reset();
}

}  // namespace
}  // namespace rocksql
