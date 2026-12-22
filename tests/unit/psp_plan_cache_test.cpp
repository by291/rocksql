// =============================================================================
// tests/unit/psp_plan_cache_test.cpp — PSP Cache Unit Tests
// =============================================================================
//
// Tests:
//   - Task 3: Selectivity-only `sample_params` compilation (`IndexScan` vs
//     `SeqScan` while preserving `$n` placeholders and never constant-folding
//     or setting `known_empty`), `AnalyzePspSensitivity` (MCV skew, paired
//     `BETWEEN` ranges, cast-wrapped params, CTE/subquery/UNION/join walking,
//     `LIKE` rejection, MVCC index gating), and `ClassifyPspBucket`.
//   - Task 4: Session multi-variant PSP Plan Cache integration, LRU eviction,
//     invalidation, MVCC gating, `plan_cache_mode` / `enable_psp_cache`
//     precedence, and `EXPLAIN` parity.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "optimizer/psp_dispatcher.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "server/database.hpp"
#include "server/plan_cache_manager.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::unique_ptr<Database> OpenFreshDb(std::string_view dir_name) {
  auto tmp = std::filesystem::temp_directory_path() / std::string(dir_name);
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

std::unique_ptr<BoundStatement> BindSql(
    Database& db, std::string_view sql,
    std::vector<LogicalType> param_types = {}) {
  auto stmts = Parser::Parse(sql);
  EXPECT_TRUE(stmts.ok()) << stmts.status().message();
  if (!stmts.ok() || stmts.value().empty()) {
    return nullptr;
  }
  std::vector<LogicalType> resolved;
  auto bound = Binder::BindWithParams(*stmts.value()[0], db.catalog()->View(),
                                      param_types, &resolved);
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  return bound.ok() ? std::move(bound).value() : nullptr;
}

bool PlanContainsParamExpr(const PhysicalPlanNode& node) {
  bool found = false;
  ForEachPhysicalNodeExpr(
      node,
      [&](const PhysicalExpr& expr) {
        if (AnyPhysicalExpr(expr, [](const PhysicalExpr& e) {
              return e.kind == PhysicalExprKind::PARAM;
            })) {
          found = true;
        }
      },
      /*include_epq_predicates=*/false);
  if (found) {
    return true;
  }
  for (const auto& ch : node.children) {
    if (ch != nullptr && PlanContainsParamExpr(*ch)) {
      return true;
    }
  }
  return false;
}

bool PlanContainsKind(const PhysicalPlanNode& node, PhysicalPlanKind kind) {
  if (node.kind == kind) {
    return true;
  }
  for (const auto& ch : node.children) {
    if (ch != nullptr && PlanContainsKind(*ch, kind)) {
      return true;
    }
  }
  return false;
}

// =============================================================================
// Task 3: `AnalyzePspSensitivity` & `ClassifyPspBucket`
// =============================================================================

TEST(PspPlanCacheTest, AnalyzePspSensitivityAndBucketClassification) {
  auto db = OpenFreshDb("rocksql_p45b_psp_dispatcher");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY,"
         "  status TEXT NOT NULL,"
         "  ts INT8 NOT NULL,"
         "  unindexed_skew TEXT NOT NULL,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_orders_status ON orders (status)");
  ExecOk(sess, "CREATE INDEX idx_orders_ts ON orders (ts)");
  ExecOk(sess,
         "CREATE TABLE customers (cid INT PRIMARY KEY, tag TEXT NOT NULL)");

  // 1000 rows: 950 'ACTIVE', 50 rare ('RARE_1'..'RARE_50'), ts in 1..1000.
  ExecOk(
      sess,
      "INSERT INTO orders "
      "SELECT g, "
      "  CASE WHEN g <= 950 THEN 'ACTIVE' ELSE 'RARE_' || (g - 950)::TEXT END, "
      "  g::INT8, "
      "  CASE WHEN g <= 950 THEN 'HOT' ELSE 'COLD_' || (g - 950)::TEXT END, "
      "  'p_' || g::TEXT "
      "FROM generate_series(1, 1000) AS g");
  ExecOk(sess,
         "INSERT INTO customers "
         "SELECT g, 'c_' || g::TEXT FROM generate_series(1, 200) AS g");
  ExecOk(sess, "ANALYZE orders");
  ExecOk(sess, "ANALYZE customers");

  const uint64_t latest_ts = std::numeric_limits<uint64_t>::max();

  // 1. Skewed MCV indexed column (`status = $1`): sensitive + exact buckets.
  {
    auto bound =
        BindSql(*db, "SELECT id, payload FROM orders WHERE status = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::SINGLE);
    EXPECT_EQ(prof.specs[0].param_idx, 1u);

    const uint32_t b_hot = ClassifyPspBucket(prof, {Value::MakeText("ACTIVE")},
                                             db->catalog()->View());
    const uint32_t b_rare = ClassifyPspBucket(prof, {Value::MakeText("RARE_1")},
                                              db->catalog()->View());
    const uint32_t b_null = ClassifyPspBucket(
        prof, {Value::Null(LogicalType{TypeId::TEXT})}, db->catalog()->View());
    EXPECT_EQ(b_hot, static_cast<uint32_t>(PspSelectivityBucket::HIGH));
    EXPECT_EQ(b_rare, static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(b_null, static_cast<uint32_t>(PspSelectivityBucket::NULL_VAL));
  }

  // 2. Uniform PK (`id = $1`): NOT sensitive!
  {
    auto bound = BindSql(*db, "SELECT payload FROM orders WHERE id = $1",
                         {LogicalType{TypeId::INT4}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts);
    EXPECT_FALSE(prof.is_sensitive);
    EXPECT_TRUE(prof.specs.empty());
  }

  // 3. Unindexed skewed column in single-table query: NOT sensitive;
  //    in 2-table join: SENSITIVE!
  {
    auto single =
        BindSql(*db, "SELECT id FROM orders WHERE unindexed_skew = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(single, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*single, db->catalog()->View(), latest_ts)
            .is_sensitive);

    auto joined = BindSql(
        *db,
        "SELECT o.id, c.tag FROM orders o JOIN customers c ON o.id = c.cid "
        "WHERE o.unindexed_skew = $1",
        {LogicalType{TypeId::TEXT}});
    ASSERT_NE(joined, nullptr);
    EXPECT_TRUE(AnalyzePspSensitivity(*joined, db->catalog()->View(), latest_ts)
                    .is_sensitive);
  }

  // 4. Paired range (`ts >= $1 AND ts <= $2`): single `RANGE_PAIR` spec with
  //    narrow -> LOW, medium -> MEDIUM, wide -> HIGH, inverted -> LOW, NULL -> 0.
  {
    auto bound =
        BindSql(*db, "SELECT id FROM orders WHERE ts >= $1 AND ts <= $2",
                {LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::RANGE_PAIR);
    EXPECT_EQ(prof.specs[0].param_idx, 1u);
    EXPECT_EQ(prof.specs[0].high_param_idx, 2u);

    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(10), Value::MakeInt8(12)},
                          db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(10), Value::MakeInt8(90)},
                          db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::MEDIUM));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(1), Value::MakeInt8(900)},
                          db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::HIGH));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(500), Value::MakeInt8(100)},
                          db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(
        ClassifyPspBucket(
            prof, {Value::Null(LogicalType{TypeId::INT8}), Value::MakeInt8(50)},
            db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::NULL_VAL));
  }

  // 5. Cast-wrapped parameter (`ts >= $1` with `INT4` param cast to `INT8`):
  //    unwrapped cleanly and cast safely during classification.
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE ts >= $1",
                         {LogicalType{TypeId::INT4}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt4(999)}, db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt4(10)}, db->catalog()->View()),
        static_cast<uint32_t>(PspSelectivityBucket::HIGH));
  }

  // 6. Nested CTE, derived FROM subquery, UNION, and EXISTS subquery all
  //    detected by recursive `AnalyzePspSensitivity`.
  for (std::string_view sql : {
           "WITH c AS (SELECT id, payload FROM orders WHERE status = $1) "
           "SELECT id FROM c",
           "SELECT id FROM (SELECT id FROM orders WHERE status = $1) sub",
           "SELECT id FROM orders WHERE status = $1 "
           "UNION ALL SELECT cid FROM customers",
           "SELECT cid FROM customers c WHERE EXISTS ("
           "  SELECT 1 FROM orders o WHERE o.status = $1 AND o.id = c.cid"
           ")",
       }) {
    auto bound = BindSql(*db, sql, {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr) << sql;
    EXPECT_TRUE(AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts)
                    .is_sensitive)
        << sql;
  }

  // 7. `LIKE $1` is rejected (remains on custom-plan fallback).
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE status LIKE $1",
                         {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    EXPECT_FALSE(AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts)
                     .is_sensitive);
  }

  // 8. MVCC snapshot gating: an older snapshot before `idx_orders_status`
  //    was created sees `is_sensitive == false` on single-table `status = $1`.
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE status = $1",
                         {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile old_prof = AnalyzePspSensitivity(
        *bound, db->catalog()->View(), /*snapshot_read_ts=*/0);
    EXPECT_FALSE(old_prof.is_sensitive);
  }

  // 9. Review hardening (M4): type-changing cast on an indexed column
  //    (`ts::TEXT >= $1`) disables B-tree index usage and must NOT trigger
  //    false-positive single-table PSP sensitivity.
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE ts::TEXT >= $1",
                         {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    EXPECT_FALSE(AnalyzePspSensitivity(*bound, db->catalog()->View(), latest_ts)
                     .is_sensitive);
  }
}

// =============================================================================
// Task 3: Selectivity-Only Sample Params (`OptimizerContext::psp_sample_params`)
// =============================================================================

TEST(PspPlanCacheTest, SampleParamsSteerPlanChoiceWithoutFoldingParams) {
  auto db = OpenFreshDb("rocksql_p45b_sample_params");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE events ("
         "  id INT PRIMARY KEY,"
         "  kind TEXT NOT NULL,"
         "  body TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_events_kind ON events (kind)");
  ExecOk(sess,
         "INSERT INTO events "
         "SELECT g, "
         "  CASE WHEN g <= 1900 THEN 'COMMON' ELSE 'RARE_' || (g - 1900)::TEXT "
         "END, "
         "  'body_' || g::TEXT "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(sess, "ANALYZE events");

  auto compile_with_sample = [&](const std::vector<Value>& sample) {
    auto bound = BindSql(*db, "SELECT id, body FROM events WHERE kind = $1",
                         {LogicalType{TypeId::TEXT}});
    EXPECT_NE(bound, nullptr);
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();
    ctx.psp_sample_params = &sample;
    auto logical_res = Planner::CreateLogicalPlan(*bound);
    EXPECT_TRUE(logical_res.ok()) << logical_res.status().message();
    if (!logical_res.ok()) {
      return std::unique_ptr<PhysicalPlanNode>{};
    }
    auto opt =
        Planner::OptimizeLogicalPlan(std::move(logical_res).value(), ctx);
    auto plan_res = Planner::CreatePhysicalPlan(*opt, ctx);
    EXPECT_TRUE(plan_res.ok()) << plan_res.status().message();
    return plan_res.ok() ? std::move(plan_res).value() : nullptr;
  };

  // 1. Rare sample -> `IndexScan` while preserving `BoundParamExpr($1)`!
  auto rare_plan = compile_with_sample({Value::MakeText("RARE_1")});
  ASSERT_NE(rare_plan, nullptr);
  EXPECT_TRUE(PlanContainsKind(*rare_plan, PhysicalPlanKind::INDEX_SCAN))
      << FormatExplainTree(*rare_plan);
  EXPECT_TRUE(PlanContainsParamExpr(*rare_plan))
      << "PSP plan must keep $1 placeholder intact!\n"
      << FormatExplainTree(*rare_plan);

  // 2. Common (95%) sample -> `SeqScan` while preserving `BoundParamExpr($1)`!
  auto common_plan = compile_with_sample({Value::MakeText("COMMON")});
  ASSERT_NE(common_plan, nullptr);
  EXPECT_TRUE(PlanContainsKind(*common_plan, PhysicalPlanKind::SEQ_SCAN))
      << FormatExplainTree(*common_plan);
  EXPECT_FALSE(PlanContainsKind(*common_plan, PhysicalPlanKind::INDEX_SCAN))
      << FormatExplainTree(*common_plan);
  EXPECT_TRUE(PlanContainsParamExpr(*common_plan))
      << "PSP plan must keep $1 placeholder intact!\n"
      << FormatExplainTree(*common_plan);

  // 3. NULL sample -> NEVER triggers `known_empty` / `PhysicalValuesNode`!
  auto null_plan =
      compile_with_sample({Value::Null(LogicalType{TypeId::TEXT})});
  ASSERT_NE(null_plan, nullptr);
  EXPECT_FALSE(PlanContainsKind(*null_plan, PhysicalPlanKind::VALUES))
      << "NULL sample_param must NEVER fold plan into empty Values!\n"
      << FormatExplainTree(*null_plan);
  EXPECT_TRUE(PlanContainsParamExpr(*null_plan))
      << FormatExplainTree(*null_plan);
}

// =============================================================================
// Task 4: Session Multi-Variant PSP Plan Cache Integration
// =============================================================================

namespace {

QueryResult RunPreparedTextParams(
    Session& sess, const std::string& stmt_name,
    const std::vector<std::optional<std::string>>& params) {
  auto bind_st = sess.BindText("", stmt_name, params);
  EXPECT_TRUE(bind_st.ok()) << bind_st.message();
  auto exec_res = sess.ExecutePortal("", 0);
  EXPECT_TRUE(exec_res.ok()) << exec_res.status().message();
  QueryResult qr;
  if (exec_res.ok()) {
    qr.rows = std::move(exec_res.value().rows);
    qr.command_tag = std::move(exec_res.value().command_tag);
  }
  return qr;
}

std::string ExplainPreparedTextParams(
    Session& sess, const std::string& explain_stmt_name,
    const std::vector<std::optional<std::string>>& params) {
  QueryResult qr = RunPreparedTextParams(sess, explain_stmt_name, params);
  std::string out;
  for (const auto& r : qr.rows) {
    if (!r.empty()) {
      out += r[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

}  // namespace

TEST(PspPlanCacheTest, SessionPspMultiVariantHitsRangePairsAndExplainParity) {
  auto db = OpenFreshDb("rocksql_p45b_session_psp");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE psp_orders ("
         "  id INT PRIMARY KEY,"
         "  status TEXT NOT NULL,"
         "  ts INT8 NOT NULL,"
         "  dim_id INT NOT NULL,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_psp_status ON psp_orders (status)");
  ExecOk(sess, "CREATE INDEX idx_psp_ts ON psp_orders (ts)");
  ExecOk(sess,
         "CREATE TABLE psp_dim (did INT PRIMARY KEY, name TEXT NOT NULL)");

  ExecOk(sess,
         "INSERT INTO psp_orders "
         "SELECT g, "
         "  CASE WHEN g <= 1900 THEN 'ACTIVE' ELSE 'RARE_' || (g - 1900)::TEXT "
         "END, "
         "  g::INT8, "
         "  (g % 50) + 1, "
         "  'order_' || g::TEXT "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(sess,
         "INSERT INTO psp_dim "
         "SELECT g, 'dim_' || g::TEXT FROM generate_series(1, 50) AS g");
  ExecOk(sess, "ANALYZE psp_orders");
  ExecOk(sess, "ANALYZE psp_dim");

  // 1. Skewed MCV equality: distinct rare values share 1 cached IndexScan
  //    variant with ZERO replanning; hot 'ACTIVE' uses SeqScan variant; NULL
  //    gets its own bucket returning 0 rows.
  ASSERT_TRUE(sess.Parse("s_status",
                         "SELECT id, payload FROM psp_orders WHERE status = $1",
                         {})
                  .ok());
  ASSERT_TRUE(
      sess.Parse("ex_status",
                 "EXPLAIN SELECT id, payload FROM psp_orders WHERE status = $1",
                 {})
          .ok());

  {
    auto r1 = RunPreparedTextParams(sess, "s_status", {"RARE_1"});
    ASSERT_EQ(r1.rows.size(), 1u);
    EXPECT_EQ(r1.rows[0][0].GetInt4(), 1901);

    auto st1 = sess.GetPreparedStatementStats("s_status");
    ASSERT_TRUE(st1.has_value());
    EXPECT_TRUE(st1->psp_enabled_for_stmt);
    EXPECT_EQ(st1->psp_variant_count, 1u);
    EXPECT_EQ(st1->psp_cache_misses, 1u);
    EXPECT_EQ(st1->psp_cache_hits, 0u);
    EXPECT_EQ(st1->custom_plan_executions, 0u);

    // Distinct rare values MUST hit the cached LOW variant without replanning
    // and return THEIR OWN matching row (proving $1 was NOT baked!).
    auto r2 = RunPreparedTextParams(sess, "s_status", {"RARE_7"});
    ASSERT_EQ(r2.rows.size(), 1u);
    EXPECT_EQ(r2.rows[0][0].GetInt4(), 1907);

    auto r3 = RunPreparedTextParams(sess, "s_status", {"RARE_42"});
    ASSERT_EQ(r3.rows.size(), 1u);
    EXPECT_EQ(r3.rows[0][0].GetInt4(), 1942);

    auto st3 = sess.GetPreparedStatementStats("s_status");
    ASSERT_TRUE(st3.has_value());
    EXPECT_EQ(st3->psp_variant_count, 1u);
    EXPECT_EQ(st3->psp_cache_misses, 1u);
    EXPECT_EQ(st3->psp_cache_hits, 2u);

    // Hot 'ACTIVE' triggers HIGH bucket miss (2nd variant), then hits on repeat.
    auto r_hot1 = RunPreparedTextParams(sess, "s_status", {"ACTIVE"});
    EXPECT_EQ(r_hot1.rows.size(), 1900u);
    auto r_hot2 = RunPreparedTextParams(sess, "s_status", {"ACTIVE"});
    EXPECT_EQ(r_hot2.rows.size(), 1900u);

    auto st_hot = sess.GetPreparedStatementStats("s_status");
    ASSERT_TRUE(st_hot.has_value());
    EXPECT_EQ(st_hot->psp_variant_count, 2u);
    EXPECT_EQ(st_hot->psp_cache_misses, 2u);
    EXPECT_EQ(st_hot->psp_cache_hits, 3u);

    // NULL parameter routes to NULL_VAL bucket cleanly and returns 0 rows.
    auto r_null = RunPreparedTextParams(sess, "s_status", {std::nullopt});
    EXPECT_EQ(r_null.rows.size(), 0u);
    auto st_null = sess.GetPreparedStatementStats("s_status");
    ASSERT_TRUE(st_null.has_value());
    EXPECT_EQ(st_null->psp_variant_count, 3u);
    EXPECT_EQ(st_null->psp_cache_misses, 3u);

    // EXPLAIN parity: rare -> IndexScan, hot -> SeqScan, both keep `$1`.
    const std::string ex_rare =
        ExplainPreparedTextParams(sess, "ex_status", {"RARE_1"});
    const std::string ex_hot =
        ExplainPreparedTextParams(sess, "ex_status", {"ACTIVE"});
    EXPECT_NE(ex_rare.find("IndexScan"), std::string::npos) << ex_rare;
    EXPECT_NE(ex_rare.find("$1"), std::string::npos) << ex_rare;
    EXPECT_NE(ex_hot.find("SeqScan"), std::string::npos) << ex_hot;
    EXPECT_EQ(ex_hot.find("IndexScan"), std::string::npos) << ex_hot;
    EXPECT_NE(ex_hot.find("$1"), std::string::npos) << ex_hot;
  }

  // 2. Paired `BETWEEN` / range query (`ts >= $1 AND ts <= $2`): narrow vs
  //    wide ranges cache distinct variants and reuse across distinct intervals.
  ASSERT_TRUE(
      sess.Parse("s_range",
                 "SELECT id FROM psp_orders WHERE ts >= $1 AND ts <= $2", {})
          .ok());
  ASSERT_TRUE(
      sess.Parse(
              "ex_range",
              "EXPLAIN SELECT id FROM psp_orders WHERE ts >= $1 AND ts <= $2",
              {})
          .ok());
  {
    auto n1 = RunPreparedTextParams(sess, "s_range", {"10", "12"});
    EXPECT_EQ(n1.rows.size(), 3u);
    auto n2 = RunPreparedTextParams(sess, "s_range", {"500", "504"});
    EXPECT_EQ(n2.rows.size(), 5u);
    auto w1 = RunPreparedTextParams(sess, "s_range", {"1", "1900"});
    EXPECT_EQ(w1.rows.size(), 1900u);
    auto w2 = RunPreparedTextParams(sess, "s_range", {"50", "1950"});
    EXPECT_EQ(w2.rows.size(), 1901u);

    auto st = sess.GetPreparedStatementStats("s_range");
    ASSERT_TRUE(st.has_value());
    EXPECT_TRUE(st->psp_enabled_for_stmt);
    EXPECT_EQ(st->psp_variant_count, 2u);
    EXPECT_EQ(st->psp_cache_misses, 2u);
    EXPECT_EQ(st->psp_cache_hits, 2u);

    const std::string ex_narrow =
        ExplainPreparedTextParams(sess, "ex_range", {"10", "12"});
    const std::string ex_wide =
        ExplainPreparedTextParams(sess, "ex_range", {"1", "1900"});
    EXPECT_NE(ex_narrow.find("IndexScan"), std::string::npos) << ex_narrow;
    EXPECT_NE(ex_wide.find("SeqScan"), std::string::npos) << ex_wide;
  }

  // 3. Multi-table join over skewed filter (`psp_orders JOIN psp_dim`).
  ASSERT_TRUE(sess.Parse("s_join",
                         "SELECT o.id, d.name FROM psp_orders o "
                         "JOIN psp_dim d ON o.dim_id = d.did "
                         "WHERE o.status = $1",
                         {})
                  .ok());
  {
    auto j_rare = RunPreparedTextParams(sess, "s_join", {"RARE_5"});
    EXPECT_EQ(j_rare.rows.size(), 1u);
    auto j_hot = RunPreparedTextParams(sess, "s_join", {"ACTIVE"});
    EXPECT_EQ(j_hot.rows.size(), 1900u);
    auto st = sess.GetPreparedStatementStats("s_join");
    ASSERT_TRUE(st.has_value());
    EXPECT_TRUE(st->psp_enabled_for_stmt);
    EXPECT_EQ(st->psp_variant_count, 2u);
    EXPECT_EQ(st->psp_cache_misses, 2u);
  }
}

TEST(PspPlanCacheTest, PspLruEvictionInvalidationMvccAndModePrecedence) {
  auto db = OpenFreshDb("rocksql_p45b_session_psp_lifecycle");
  ASSERT_NE(db, nullptr);
  Session s1(db.get());
  Session s2(db.get());

  ExecOk(s1, "CREATE TABLE pin_t (x INT PRIMARY KEY)");
  ExecOk(s1,
         "CREATE TABLE grid ("
         "  id INT PRIMARY KEY,"
         "  a INT NOT NULL,"
         "  b INT NOT NULL,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(s1, "CREATE INDEX idx_grid_a ON grid (a)");
  ExecOk(s1, "CREATE INDEX idx_grid_b ON grid (b)");
  ExecOk(s1,
         "INSERT INTO grid "
         "SELECT g, g, g, 'g_' || g::TEXT FROM generate_series(1, 1000) AS g");
  ExecOk(s1, "ANALYZE grid");

  // 1. Bounded LRU eviction (`kMaxPspVariants = 8`):
  //    2 histogram-backed range params (`a >= $1 AND b >= $2`) produce up to
  //    4 x 4 = 16 distinct bucket keys.
  ASSERT_TRUE(s1.Parse("s_lru",
                       "SELECT COUNT(*) FROM grid WHERE a >= $1 AND b >= $2",
                       {})
                  .ok());

  // 4 distinct buckets per param: NULL (0), >=998 -> LOW (1), >=920 -> MED (2),
  // >=100 -> HIGH (3).
  const std::vector<std::optional<std::string>> vals = {std::nullopt, "998",
                                                        "920", "100"};
  // Insert 9 distinct pairs: (0,0), (0,1), (0,2), (0,3), (1,0), (1,1), (1,2),
  // (1,3), (2,0). Pair (0,0) is the LRU victim evicted on the 9th insert!
  std::vector<std::pair<size_t, size_t>> seq = {
      {0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {2, 0},
  };
  for (const auto& [ai, bi] : seq) {
    (void)RunPreparedTextParams(s1, "s_lru", {vals[ai], vals[bi]});
  }

  auto st_lru = s1.GetPreparedStatementStats("s_lru");
  ASSERT_TRUE(st_lru.has_value());
  EXPECT_TRUE(st_lru->psp_enabled_for_stmt);
  EXPECT_EQ(st_lru->psp_variant_count, 8u);
  EXPECT_EQ(st_lru->psp_cache_misses, 9u);
  EXPECT_EQ(st_lru->psp_cache_hits, 0u);

  // Re-running MRU pair (2, 0) MUST HIT!
  (void)RunPreparedTextParams(s1, "s_lru", {vals[2], vals[0]});
  auto st_hit = s1.GetPreparedStatementStats("s_lru");
  ASSERT_TRUE(st_hit.has_value());
  EXPECT_EQ(st_hit->psp_cache_hits, 1u);
  EXPECT_EQ(st_hit->psp_cache_misses, 9u);

  // Re-running evicted LRU pair (0, 0) MUST MISS (evicting (0, 1))!
  (void)RunPreparedTextParams(s1, "s_lru", {vals[0], vals[0]});
  auto st_evict = s1.GetPreparedStatementStats("s_lru");
  ASSERT_TRUE(st_evict.has_value());
  EXPECT_EQ(st_evict->psp_variant_count, 8u);
  EXPECT_EQ(st_evict->psp_cache_misses, 10u);

  // 2. `ANALYZE` invalidation clears PSP variants and bumps invalidations.
  ExecOk(s1, "ANALYZE grid");
  (void)RunPreparedTextParams(s1, "s_lru", {vals[1], vals[1]});
  auto st_inv1 = s1.GetPreparedStatementStats("s_lru");
  ASSERT_TRUE(st_inv1.has_value());
  EXPECT_EQ(st_inv1->cache_invalidations, 1u);
  EXPECT_EQ(st_inv1->psp_variant_count, 1u);

  // 3. Optimizer GUC change (`enable_indexscan = off`) invalidates PSP cache.
  ExecOk(s1, "SET enable_indexscan = off");
  (void)RunPreparedTextParams(s1, "s_lru", {vals[1], vals[1]});
  auto st_inv2 = s1.GetPreparedStatementStats("s_lru");
  ASSERT_TRUE(st_inv2.has_value());
  EXPECT_EQ(st_inv2->cache_invalidations, 2u);
  ExecOk(s1, "RESET enable_indexscan");

  // 4. Mode precedence: `force_custom_plan`, `force_generic_plan`, and
  //    `enable_psp_cache = off`.
  ExecOk(s1, "SET plan_cache_mode = force_custom_plan");
  const uint64_t custom_before =
      s1.GetPreparedStatementStats("s_lru")->custom_plan_executions;
  (void)RunPreparedTextParams(s1, "s_lru", {vals[1], vals[1]});
  EXPECT_EQ(s1.GetPreparedStatementStats("s_lru")->custom_plan_executions,
            custom_before + 1);
  ExecOk(s1, "RESET plan_cache_mode");

  ASSERT_TRUE(
      s1.Parse("s_off", "SELECT COUNT(*) FROM grid WHERE a >= $1", {}).ok());
  ExecOk(s1, "SET enable_psp_cache = off");
  (void)RunPreparedTextParams(s1, "s_off", {"998"});
  auto st_off = s1.GetPreparedStatementStats("s_off");
  ASSERT_TRUE(st_off.has_value());
  EXPECT_FALSE(st_off->psp_enabled_for_stmt);
  EXPECT_EQ(st_off->psp_variant_count, 0u);
  EXPECT_EQ(st_off->custom_plan_executions, 1u);
  ExecOk(s1, "RESET enable_psp_cache");

  // 5. MVCC `REPEATABLE READ` snapshot gating:
  //    Pin `s2`'s snapshot BEFORE `CREATE INDEX idx_late`, populate PSP
  //    variant on `s2`? No: verify `s2`'s older snapshot does NOT cache a
  //    degraded SeqScan or reuse a post-snapshot index-backed variant!
  ExecOk(s1,
         "CREATE TABLE late_tbl (id INT PRIMARY KEY, status TEXT NOT NULL)");
  ExecOk(s1,
         "INSERT INTO late_tbl "
         "SELECT g, CASE WHEN g <= 950 THEN 'HOT' ELSE 'R_' || g::TEXT END "
         "FROM generate_series(1, 1000) AS g");
  ExecOk(s1, "ANALYZE late_tbl");

  ExecOk(s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  ExecOk(s2, "SELECT COUNT(*) FROM pin_t");  // Pins s2 snapshot < idx_late!

  // s1 creates index AFTER s2's snapshot!
  ExecOk(s1, "CREATE INDEX idx_late_status ON late_tbl (status)");

  ASSERT_TRUE(
      s2.Parse("s_mvcc", "SELECT id FROM late_tbl WHERE status = $1", {}).ok());
  auto mvcc_r = RunPreparedTextParams(s2, "s_mvcc", {"R_960"});
  ASSERT_EQ(mvcc_r.rows.size(), 1u);
  EXPECT_EQ(mvcc_r.rows[0][0].GetInt4(), 960);
  // Older snapshot MUST NOT poison `s_mvcc`'s cached PSP profile/variants!
  auto st_mvcc_old = s2.GetPreparedStatementStats("s_mvcc");
  ASSERT_TRUE(st_mvcc_old.has_value());
  EXPECT_FALSE(st_mvcc_old->psp_enabled_for_stmt);
  EXPECT_EQ(st_mvcc_old->psp_variant_count, 0u);
  ExecOk(s2, "COMMIT");

  // After COMMIT, s2 sees `idx_late_status`, discovers PSP sensitivity, and
  // populates the variant cache cleanly!
  auto mvcc_new = RunPreparedTextParams(s2, "s_mvcc", {"R_960"});
  ASSERT_EQ(mvcc_new.rows.size(), 1u);
  EXPECT_EQ(mvcc_new.rows[0][0].GetInt4(), 960);
  auto st_mvcc_new = s2.GetPreparedStatementStats("s_mvcc");
  ASSERT_TRUE(st_mvcc_new.has_value());
  EXPECT_TRUE(st_mvcc_new->psp_enabled_for_stmt);
  EXPECT_EQ(st_mvcc_new->psp_variant_count, 1u);
}

TEST(PspPlanCacheTest, ClassifyPspBucketForwardsLiveOverlayOnPostAnalyzeRange) {
  auto db = OpenFreshDb("rocksql_psp_live_overlay_bucket");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE stream_ev ("
         "  id INT PRIMARY KEY,"
         "  ts INT NOT NULL,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_stream_ev_ts ON stream_ev (ts)");
  ExecOk(sess,
         "INSERT INTO stream_ev "
         "SELECT g, g, 'ev_' || g::TEXT FROM generate_series(1, 1000) AS g");
  ExecOk(sess, "ANALYZE stream_ev");

  // Grow table monotonically past analyzed max (`1000`) up to `2500` WITHOUT
  // re-running `ANALYZE` (`live_row_delta = +1500`, `live_max_pk = 2500`).
  ExecOk(sess,
         "INSERT INTO stream_ev "
         "SELECT g, g, 'ev_' || g::TEXT FROM generate_series(1001, 2500) AS g");

  const CatalogView view = db->catalog()->View();

  // 1. Leading PK range (`id > $1`): `id > 1000` covers 1500/2500 = 60% ->
  //    HIGH bucket, while `id > 2495` covers 5/2500 = 0.2% -> LOW bucket!
  {
    auto bound = BindSql(*db, "SELECT id FROM stream_ev WHERE id > $1",
                         {LogicalType{TypeId::INT4}});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof = AnalyzePspSensitivity(
        *bound, view, std::numeric_limits<uint64_t>::max());
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_TRUE(prof.specs[0].is_leading_pk);

    const uint32_t b_broad =
        ClassifyPspBucket(prof, {Value::MakeInt4(1000)}, view);
    const uint32_t b_narrow =
        ClassifyPspBucket(prof, {Value::MakeInt4(2495)}, view);
    EXPECT_EQ(b_broad, static_cast<uint32_t>(PspSelectivityBucket::HIGH));
    EXPECT_EQ(b_narrow, static_cast<uint32_t>(PspSelectivityBucket::LOW));
  }

  // 2. Leading PK paired `BETWEEN` (`id >= $1 AND id <= $2`): `[1100, 2100]`
  //    covers 1000/2500 = 40% -> HIGH bucket, while `[2490, 2495]` covers
  //    5/2500 = 0.2% -> LOW bucket.
  {
    auto bound =
        BindSql(*db, "SELECT id FROM stream_ev WHERE id >= $1 AND id <= $2",
                {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof = AnalyzePspSensitivity(
        *bound, view, std::numeric_limits<uint64_t>::max());
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::RANGE_PAIR);
    EXPECT_TRUE(prof.specs[0].is_leading_pk);

    const uint32_t b_wide = ClassifyPspBucket(
        prof, {Value::MakeInt4(1100), Value::MakeInt4(2100)}, view);
    const uint32_t b_tiny = ClassifyPspBucket(
        prof, {Value::MakeInt4(2490), Value::MakeInt4(2495)}, view);
    EXPECT_EQ(b_wide, static_cast<uint32_t>(PspSelectivityBucket::HIGH));
    EXPECT_EQ(b_tiny, static_cast<uint32_t>(PspSelectivityBucket::LOW));
  }

  // 3. Non-PK indexed column (`ts > $1`) past analyzed max (`1000`): uses
  //    `delta_frac = 0.6` -> `0.6 * 0.5 = 0.30` -> HIGH bucket (not LOW!).
  {
    auto bound = BindSql(*db, "SELECT id FROM stream_ev WHERE ts > $1",
                         {LogicalType{TypeId::INT4}});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof = AnalyzePspSensitivity(
        *bound, view, std::numeric_limits<uint64_t>::max());
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_FALSE(prof.specs[0].is_leading_pk);

    const uint32_t b_oob =
        ClassifyPspBucket(prof, {Value::MakeInt4(1000)}, view);
    EXPECT_EQ(b_oob, static_cast<uint32_t>(PspSelectivityBucket::HIGH));
  }
}

TEST(PspPlanCacheTest, PspDispatcherInListAnyArrayAndCompositeTrailingColumn) {
  auto db = OpenFreshDb("rocksql_psp_in_any_composite");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE tickets ("
         "  id INT PRIMARY KEY,"
         "  tenant TEXT NOT NULL,"
         "  region TEXT NOT NULL,"
         "  status TEXT NOT NULL,"
         "  body TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_tickets_status ON tickets (status)");
  ExecOk(sess,
         "CREATE INDEX idx_tickets_comp ON tickets (tenant, region, status)");

  // Table with ONLY a composite index `(tenant, region, status)` — no leading
  // index on `status` — so composite-prefix gating is tested in isolation.
  ExecOk(sess,
         "CREATE TABLE comp_only ("
         "  id INT PRIMARY KEY,"
         "  tenant TEXT NOT NULL,"
         "  region TEXT NOT NULL,"
         "  status TEXT NOT NULL,"
         "  body TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "CREATE INDEX idx_comp_only ON comp_only (tenant, region, status)");

  // 1000 rows: 950 'ACTIVE', 50 rare ('RARE_1'..'RARE_50').
  for (const char* tbl : {"tickets", "comp_only"}) {
    ExecOk(sess, std::string("INSERT INTO ") + tbl +
                     " SELECT g, 'T1', 'US', "
                     "   CASE WHEN g <= 950 THEN 'ACTIVE' "
                     "        ELSE 'RARE_' || (g - 950)::TEXT END, "
                     "   'body_' || g::TEXT "
                     " FROM generate_series(1, 1000) AS g");
    ExecOk(sess, std::string("ANALYZE ") + tbl);
  }

  const uint64_t latest_ts = std::numeric_limits<uint64_t>::max();
  const CatalogView view = db->catalog()->View();

  // 1. Parameterized `IN ($1, $2)`: tracks both parameters as `SINGLE` `EQ`
  //    specs and separates `(LOW, LOW)` vs `(LOW, HIGH)` vs `(HIGH, HIGH)`.
  {
    auto bound =
        BindSql(*db, "SELECT id, body FROM tickets WHERE status IN ($1, $2)",
                {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, view, latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 2u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::SINGLE);
    EXPECT_EQ(prof.specs[0].param_idx, 1u);
    EXPECT_EQ(prof.specs[1].kind, PspSpecKind::SINGLE);
    EXPECT_EQ(prof.specs[1].param_idx, 2u);

    const uint32_t b_rare_rare = ClassifyPspBucket(
        prof, {Value::MakeText("RARE_1"), Value::MakeText("RARE_2")}, view);
    const uint32_t b_rare_hot = ClassifyPspBucket(
        prof, {Value::MakeText("RARE_1"), Value::MakeText("ACTIVE")}, view);
    const uint32_t b_hot_hot = ClassifyPspBucket(
        prof, {Value::MakeText("ACTIVE"), Value::MakeText("ACTIVE")}, view);

    const uint32_t low = static_cast<uint32_t>(PspSelectivityBucket::LOW);
    const uint32_t high = static_cast<uint32_t>(PspSelectivityBucket::HIGH);
    EXPECT_EQ(b_rare_rare, low | (low << 2u));
    EXPECT_EQ(b_rare_hot, low | (high << 2u));
    EXPECT_EQ(b_hot_hot, high | (high << 2u));
  }

  // 2. Mixed literal + parameter `IN ($1, 'RARE_2')`: tracks `$1`.
  {
    auto bound =
        BindSql(*db, "SELECT id FROM tickets WHERE status IN ($1, 'RARE_2')",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, view, latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].param_idx, 1u);
    EXPECT_EQ(ClassifyPspBucket(prof, {Value::MakeText("RARE_1")}, view),
              static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(ClassifyPspBucket(prof, {Value::MakeText("ACTIVE")}, view),
              static_cast<uint32_t>(PspSelectivityBucket::HIGH));
  }

  // 3. `= ANY($1)` with a `TEXT[]` array parameter (`PspSpecKind::ANY_ARRAY`).
  {
    const LogicalType text_arr = LogicalType::Array(LogicalType{TypeId::TEXT});
    auto bound = BindSql(*db, "SELECT id FROM tickets WHERE status = ANY($1)",
                         {text_arr});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, view, latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::ANY_ARRAY);

    const Value rare_arr = Value::MakeArray(
        text_arr, {Value::MakeText("RARE_1"), Value::MakeText("RARE_2")});
    const Value single_rare_arr =
        Value::MakeArray(text_arr, {Value::MakeText("RARE_1")});
    std::vector<Value> dup_rare_elems(20, Value::MakeText("RARE_1"));
    const Value dup_rare_arr =
        Value::MakeArray(text_arr, std::move(dup_rare_elems));
    const Value mixed_arr = Value::MakeArray(
        text_arr, {Value::MakeText("RARE_1"), Value::MakeText("ACTIVE")});
    const Value empty_arr = Value::MakeArray(text_arr, {});
    const Value null_elem_arr =
        Value::MakeArray(text_arr, {Value::Null(LogicalType{TypeId::TEXT})});

    EXPECT_EQ(ClassifyPspBucket(prof, {rare_arr}, view),
              static_cast<uint32_t>(PspSelectivityBucket::LOW));
    // 20 duplicate copies of the same rare value must deduplicate and stay in
    // the exact same LOW bucket as a 1-element array.
    EXPECT_EQ(ClassifyPspBucket(prof, {dup_rare_arr}, view),
              ClassifyPspBucket(prof, {single_rare_arr}, view));
    EXPECT_EQ(ClassifyPspBucket(prof, {dup_rare_arr}, view),
              static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(ClassifyPspBucket(prof, {mixed_arr}, view),
              static_cast<uint32_t>(PspSelectivityBucket::HIGH));
    EXPECT_EQ(ClassifyPspBucket(prof, {empty_arr}, view),
              static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(ClassifyPspBucket(prof, {null_elem_arr}, view),
              static_cast<uint32_t>(PspSelectivityBucket::NULL_VAL));
    EXPECT_EQ(ClassifyPspBucket(prof, {Value::Null(text_arr)}, view),
              static_cast<uint32_t>(PspSelectivityBucket::NULL_VAL));
  }

  // 4. `= ANY(ARRAY[$1, $2])`: extracts both parameters.
  {
    auto bound =
        BindSql(*db, "SELECT id FROM tickets WHERE status = ANY(ARRAY[$1, $2])",
                {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);

    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, view, latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 2u);
  }

  // 5. Trailing composite index column `(tenant, region, status)` on
  //    `comp_only`:
  //    - Missing prefix (`status = $1` or `tenant = 'T1' AND status = $1`) or
  //      non-equality prefix (`tenant > 'T0' AND region = 'US' AND status = $1`)
  //      must NOT be marked sensitive.
  //    - Full equality prefix (`tenant = 'T1' AND region = 'US' AND status = $1`
  //      or `... AND status IN ($1, $2)`) MUST be marked sensitive!
  {
    auto b_no_prefix =
        BindSql(*db, "SELECT id FROM comp_only WHERE status = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_no_prefix, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*b_no_prefix, view, latest_ts).is_sensitive);

    auto b_partial_prefix = BindSql(
        *db, "SELECT id FROM comp_only WHERE tenant = 'T1' AND status = $1",
        {LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_partial_prefix, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*b_partial_prefix, view, latest_ts).is_sensitive);

    auto b_range_prefix =
        BindSql(*db,
                "SELECT id FROM comp_only "
                "WHERE tenant > 'T0' AND region = 'US' AND status = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_range_prefix, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*b_range_prefix, view, latest_ts).is_sensitive);

    // Same-table column equality (`tenant = region`) and `= NULL` must NOT
    // count as index-prefix equality bindings.
    auto b_same_table_col_eq =
        BindSql(*db,
                "SELECT id FROM comp_only "
                "WHERE tenant = region AND region = 'US' AND status = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_same_table_col_eq, nullptr);
    EXPECT_FALSE(AnalyzePspSensitivity(*b_same_table_col_eq, view, latest_ts)
                     .is_sensitive);

    auto b_null_eq_prefix =
        BindSql(*db,
                "SELECT id FROM comp_only "
                "WHERE tenant = NULL AND region = 'US' AND status = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_null_eq_prefix, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*b_null_eq_prefix, view, latest_ts).is_sensitive);

    auto b_full_prefix =
        BindSql(*db,
                "SELECT id, body FROM comp_only "
                "WHERE tenant = 'T1' AND region = 'US' AND status = $1",
                {LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_full_prefix, nullptr);
    const PspStatementProfile prof_full =
        AnalyzePspSensitivity(*b_full_prefix, view, latest_ts);
    ASSERT_TRUE(prof_full.is_sensitive);
    ASSERT_EQ(prof_full.specs.size(), 1u);
    EXPECT_EQ(ClassifyPspBucket(prof_full, {Value::MakeText("RARE_1")}, view),
              static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(ClassifyPspBucket(prof_full, {Value::MakeText("ACTIVE")}, view),
              static_cast<uint32_t>(PspSelectivityBucket::HIGH));

    auto b_full_prefix_in =
        BindSql(*db,
                "SELECT id FROM comp_only "
                "WHERE tenant = 'T1' AND region = 'US' AND status IN ($1, $2)",
                {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}});
    ASSERT_NE(b_full_prefix_in, nullptr);
    const PspStatementProfile prof_in =
        AnalyzePspSensitivity(*b_full_prefix_in, view, latest_ts);
    ASSERT_TRUE(prof_in.is_sensitive);
    ASSERT_EQ(prof_in.specs.size(), 2u);
  }
}

TEST(PspPlanCacheTest, ReplicaEpochInvalidatesPlanCacheWithoutSchemaEpochBump) {
  auto db = OpenFreshDb("psp_replica_epoch_invalidation");
  ASSERT_NE(db, nullptr);
  const auto dir =
      std::filesystem::temp_directory_path() / "psp_replica_epoch_invalidation";

  auto sess = db->CreateSession();
  ExecOk(*sess, "CREATE TABLE t_cache (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "INSERT INTO t_cache VALUES (1, 10), (2, 20)");

  Catalog* cat = db->catalog();
  TxnManager* txn_mgr = db->txn_manager();
  const auto tbl = cat->GetTable("public", "t_cache").value();
  const uint32_t tid = tbl->table_id;

  const auto parsed = Parser::Parse("SELECT id, v FROM t_cache WHERE id = $1");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  ASSERT_EQ(parsed.value().size(), 1u);

  const CatalogView view = cat->View();
  PlanDependencySet deps = PlanCacheManager::BuildPlanDependencySet(
      *parsed.value()[0], /*bound=*/nullptr, view);
  ASSERT_EQ(deps.tables.size(), 1u);
  EXPECT_EQ(deps.tables[0].table_id, tid);
  EXPECT_EQ(deps.tables[0].schema_epoch, 1u);
  EXPECT_EQ(deps.tables[0].replica_epoch, 1u);
  EXPECT_TRUE(PlanCacheManager::ValidateDependencies(view, &deps));

  // Commit a `replica_only` catalog mutation on `t_cache`.
  const uint64_t rid = cat->AllocateSidecarArtifactId().value();
  {
    auto ddl_txn = txn_mgr->Begin(IsolationLevel::READ_COMMITTED);
    auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
    auto updated = std::make_shared<TableCatalogEntry>(*cur);
    updated->columnar_mode = ColumnarStorageMode::REPLICA;
    updated->columnar_options = ColumnarStorageOptions{};
    updated->columnar_replica = ColumnarReplicaRuntime{
        .replica_id = rid,
        .state = ColumnarReplicaState::READY,
    };
    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    ASSERT_TRUE(
        cat->StageTableMutationInTxn(ddl_txn.get(), updated, flags).ok());
    ASSERT_TRUE(txn_mgr->Commit(ddl_txn.get(), cat).ok());
  }

  // `schema_epoch` stays 1, `replica_epoch` advances to 2, and
  // `PlanCacheManager::ValidateDependencies` invalidates immediately.
  EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 1u);
  EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 2u);
  EXPECT_FALSE(PlanCacheManager::ValidateDependencies(view, &deps));

  // Rebuilding dependencies captures the new `replica_epoch` and validates.
  PlanDependencySet fresh_deps = PlanCacheManager::BuildPlanDependencySet(
      *parsed.value()[0], /*bound=*/nullptr, view);
  ASSERT_EQ(fresh_deps.tables.size(), 1u);
  EXPECT_EQ(fresh_deps.tables[0].schema_epoch, 1u);
  EXPECT_EQ(fresh_deps.tables[0].replica_epoch, 2u);
  EXPECT_TRUE(PlanCacheManager::ValidateDependencies(view, &fresh_deps));

  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
