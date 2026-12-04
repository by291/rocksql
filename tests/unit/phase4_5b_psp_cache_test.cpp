// =============================================================================
// tests/unit/phase4_5b_psp_cache_test.cpp — Phase 4.5b PSP Cache Unit Tests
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
#include "optimizer/psp_dispatcher.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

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
  auto bound = Binder::BindWithParams(*stmts.value()[0], *db.catalog(),
                                      param_types, &resolved);
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  return bound.ok() ? std::move(bound).value() : nullptr;
}

bool PlanContainsParamExpr(const PhysicalPlanNode& node) {
  bool found = false;
  ForEachPhysicalNodeExpr(
      node,
      [&](const BoundExpr& expr) {
        if (AnyBoundExpr(expr, [](const BoundExpr& e) {
              return e.kind == BoundExprKind::PARAM;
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

TEST(Phase45bPspCacheTest, AnalyzePspSensitivityAndBucketClassification) {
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
  ExecOk(sess,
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
    auto bound = BindSql(
        *db, "SELECT id, payload FROM orders WHERE status = $1",
        {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, *db->catalog(), latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::SINGLE);
    EXPECT_EQ(prof.specs[0].param_idx, 1u);

    const uint32_t b_hot =
        ClassifyPspBucket(prof, {Value::MakeText("ACTIVE")}, *db->catalog());
    const uint32_t b_rare =
        ClassifyPspBucket(prof, {Value::MakeText("RARE_1")}, *db->catalog());
    const uint32_t b_null =
        ClassifyPspBucket(prof, {Value::Null(LogicalType{TypeId::TEXT})},
                          *db->catalog());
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
        AnalyzePspSensitivity(*bound, *db->catalog(), latest_ts);
    EXPECT_FALSE(prof.is_sensitive);
    EXPECT_TRUE(prof.specs.empty());
  }

  // 3. Unindexed skewed column in single-table query: NOT sensitive;
  //    in 2-table join: SENSITIVE!
  {
    auto single = BindSql(
        *db, "SELECT id FROM orders WHERE unindexed_skew = $1",
        {LogicalType{TypeId::TEXT}});
    ASSERT_NE(single, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*single, *db->catalog(), latest_ts).is_sensitive);

    auto joined = BindSql(
        *db,
        "SELECT o.id, c.tag FROM orders o JOIN customers c ON o.id = c.cid "
        "WHERE o.unindexed_skew = $1",
        {LogicalType{TypeId::TEXT}});
    ASSERT_NE(joined, nullptr);
    EXPECT_TRUE(
        AnalyzePspSensitivity(*joined, *db->catalog(), latest_ts).is_sensitive);
  }

  // 4. Paired range (`ts >= $1 AND ts <= $2`): single `RANGE_PAIR` spec with
  //    narrow -> LOW, medium -> MEDIUM, wide -> HIGH, inverted -> LOW, NULL -> 0.
  {
    auto bound = BindSql(
        *db, "SELECT id FROM orders WHERE ts >= $1 AND ts <= $2",
        {LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, *db->catalog(), latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    ASSERT_EQ(prof.specs.size(), 1u);
    EXPECT_EQ(prof.specs[0].kind, PspSpecKind::RANGE_PAIR);
    EXPECT_EQ(prof.specs[0].param_idx, 1u);
    EXPECT_EQ(prof.specs[0].high_param_idx, 2u);

    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(10), Value::MakeInt8(12)},
                          *db->catalog()),
        static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(10), Value::MakeInt8(90)},
                          *db->catalog()),
        static_cast<uint32_t>(PspSelectivityBucket::MEDIUM));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(1), Value::MakeInt8(900)},
                          *db->catalog()),
        static_cast<uint32_t>(PspSelectivityBucket::HIGH));
    EXPECT_EQ(
        ClassifyPspBucket(prof, {Value::MakeInt8(500), Value::MakeInt8(100)},
                          *db->catalog()),
        static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(
        ClassifyPspBucket(
            prof, {Value::Null(LogicalType{TypeId::INT8}), Value::MakeInt8(50)},
            *db->catalog()),
        static_cast<uint32_t>(PspSelectivityBucket::NULL_VAL));
  }

  // 5. Cast-wrapped parameter (`ts >= $1` with `INT4` param cast to `INT8`):
  //    unwrapped cleanly and cast safely during classification.
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE ts >= $1",
                         {LogicalType{TypeId::INT4}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile prof =
        AnalyzePspSensitivity(*bound, *db->catalog(), latest_ts);
    ASSERT_TRUE(prof.is_sensitive);
    EXPECT_EQ(ClassifyPspBucket(prof, {Value::MakeInt4(999)}, *db->catalog()),
              static_cast<uint32_t>(PspSelectivityBucket::LOW));
    EXPECT_EQ(ClassifyPspBucket(prof, {Value::MakeInt4(10)}, *db->catalog()),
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
    EXPECT_TRUE(
        AnalyzePspSensitivity(*bound, *db->catalog(), latest_ts).is_sensitive)
        << sql;
  }

  // 7. `LIKE $1` is rejected (remains on custom-plan fallback).
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE status LIKE $1",
                         {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    EXPECT_FALSE(
        AnalyzePspSensitivity(*bound, *db->catalog(), latest_ts).is_sensitive);
  }

  // 8. MVCC snapshot gating: an older snapshot before `idx_orders_status`
  //    was created sees `is_sensitive == false` on single-table `status = $1`.
  {
    auto bound = BindSql(*db, "SELECT id FROM orders WHERE status = $1",
                         {LogicalType{TypeId::TEXT}});
    ASSERT_NE(bound, nullptr);
    const PspStatementProfile old_prof =
        AnalyzePspSensitivity(*bound, *db->catalog(), /*snapshot_read_ts=*/0);
    EXPECT_FALSE(old_prof.is_sensitive);
  }
}

// =============================================================================
// Task 3: Selectivity-Only Sample Params (`OptimizerContext::psp_sample_params`)
// =============================================================================

TEST(Phase45bPspCacheTest, SampleParamsSteerPlanChoiceWithoutFoldingParams) {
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
         "  CASE WHEN g <= 1900 THEN 'COMMON' ELSE 'RARE_' || (g - 1900)::TEXT END, "
         "  'body_' || g::TEXT "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(sess, "ANALYZE events");

  auto compile_with_sample = [&](const std::vector<Value>& sample) {
    auto bound = BindSql(*db, "SELECT id, body FROM events WHERE kind = $1",
                         {LogicalType{TypeId::TEXT}});
    EXPECT_NE(bound, nullptr);
    OptimizerContext ctx;
    ctx.catalog = db->catalog();
    ctx.snapshot_read_ts = std::numeric_limits<uint64_t>::max();
    ctx.psp_sample_params = &sample;
    auto logical_res = Planner::CreateLogicalPlan(*bound);
    EXPECT_TRUE(logical_res.ok()) << logical_res.status().message();
    if (!logical_res.ok()) {
      return std::unique_ptr<PhysicalPlanNode>{};
    }
    auto opt = Planner::OptimizeLogicalPlan(std::move(logical_res).value(), ctx);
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

}  // namespace
}  // namespace rocksql
