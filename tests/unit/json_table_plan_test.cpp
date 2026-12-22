// =============================================================================
// tests/unit/json_table_plan_test.cpp — JSON_TABLE Binder & Optimizer Tests
// =============================================================================
//
// Verifies PostgreSQL 17/18 `JSON_TABLE` binding, implicit/explicit `LATERAL`
// scoping, `BoundJsonTableRef` cloning/equality, logical/physical lowering,
// fault-preserving column pruning, and `EXPLAIN` output.
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

struct JsonTableTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit JsonTableTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get());
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();

    EXPECT_TRUE(
        test_helpers::TestCreateTable(catalog.get(), txn_mgr.get(),
                                      {"public",
                                       "docs",
                                       {{0, "id", {TypeId::INT4}, false},
                                        {1, "doc", {TypeId::JSONB}, true},
                                        {2, "raw_txt", {TypeId::TEXT}, true}},
                                       {"id"},
                                       false})
            .ok());
  }

  ~JsonTableTestEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  Result<std::unique_ptr<BoundSelect>> BindSelect(std::string_view sql) {
    auto parsed = Parser::Parse(sql);
    if (!parsed.ok()) {
      return parsed.status();
    }
    if (parsed.value().size() != 1u) {
      return Status::Error(SqlState::INTERNAL_ERROR, "expected 1 statement");
    }
    auto bound = Binder::Bind(*parsed.value()[0], catalog->View());
    if (!bound.ok()) {
      return bound.status();
    }
    if (bound.value()->kind != BoundStmtKind::SELECT) {
      return Status::Error(SqlState::INTERNAL_ERROR, "expected SELECT");
    }
    return std::unique_ptr<BoundSelect>(
        static_cast<BoundSelect*>(bound.value().release()));
  }

  Result<std::unique_ptr<PhysicalPlanNode>> PlanSql(std::string_view sql) {
    auto parsed = Parser::Parse(sql);
    if (!parsed.ok()) {
      return parsed.status();
    }
    auto bound = Binder::Bind(*parsed.value()[0], catalog->View());
    if (!bound.ok()) {
      return bound.status();
    }
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    if (!logical.ok()) {
      return logical.status();
    }
    auto optimized = Planner::OptimizeLogicalPlan(std::move(logical).value(),
                                                  OptimizerContext{});
    return Planner::CreatePhysicalPlan(*optimized, OptimizerContext{});
  }
};

const PhysicalJsonTableNode* FindJsonTableNode(const PhysicalPlanNode* node) {
  if (node == nullptr) {
    return nullptr;
  }
  if (node->kind == PhysicalPlanKind::JSON_TABLE) {
    return static_cast<const PhysicalJsonTableNode*>(node);
  }
  for (const auto& ch : node->children) {
    if (const auto* found = FindJsonTableNode(ch.get()); found != nullptr) {
      return found;
    }
  }
  return nullptr;
}

TEST(JsonTableBinderTest, BindsAllColumnKindsNestedPathsAndCloneEquality) {
  JsonTableTestEnv env("rocksql_jt_binder_basic");

  auto sel_res = env.BindSelect(
      "SELECT * FROM JSON_TABLE("
      "  '{\"orders\":[{\"id\":1,\"items\":[{\"sku\":\"a\"}]}]}'::jsonb, "
      "  '$.orders[*]' AS ord_path "
      "  PASSING 10 AS min_v, '{\"k\":1}' FORMAT JSON AS cfg "
      "  COLUMNS ("
      "    rn FOR ORDINALITY, "
      "    id INT DEFAULT -1 ON EMPTY ERROR ON ERROR, "
      "    has_items INT EXISTS PATH '$.items[0]' TRUE ON ERROR, "
      "    has_text TEXT EXISTS PATH '$.items[0]', "
      "    raw_obj JSONB FORMAT JSON PATH '$' WITH CONDITIONAL WRAPPER "
      "      EMPTY ARRAY ON EMPTY EMPTY OBJECT ON ERROR, "
      "    NESTED PATH '$.items[*]' AS item_path COLUMNS ("
      "      item_rn FOR ORDINALITY, "
      "      sku TEXT PATH '$.sku'"
      "    )"
      "  ) ERROR ON ERROR"
      ") AS jt(c1, c2, c3, c4, c5, c6, c7)");
  ASSERT_TRUE(sel_res.ok()) << sel_res.status().message();

  const BoundSelect& sel = *sel_res.value();
  ASSERT_NE(sel.from_ref, nullptr);
  ASSERT_EQ(sel.from_ref->kind, BoundTableRefKind::JSON_TABLE);
  const auto& jt = static_cast<const BoundJsonTableRef&>(*sel.from_ref);

  EXPECT_EQ(jt.alias, "jt");
  EXPECT_FALSE(jt.is_lateral);
  EXPECT_EQ(jt.on_error, JsonBehaviorKind::ERROR_VAL);
  ASSERT_EQ(jt.passing.size(), 2u);
  ASSERT_EQ(jt.columns.size(), 7u);
  EXPECT_EQ(jt.columns[0].name, "c1");
  EXPECT_EQ(jt.columns[0].type.id, TypeId::INT4);
  EXPECT_EQ(jt.columns[1].name, "c2");
  EXPECT_EQ(jt.columns[2].type.id, TypeId::INT4);
  EXPECT_EQ(jt.columns[3].type.id, TypeId::TEXT);
  EXPECT_EQ(jt.columns[4].type.id, TypeId::JSONB);
  EXPECT_EQ(jt.columns[5].type.id, TypeId::INT4);
  EXPECT_EQ(jt.columns[6].name, "c7");

  ASSERT_NE(jt.root_plan, nullptr);
  EXPECT_EQ(jt.root_plan->path_name, "ord_path");
  ASSERT_EQ(jt.root_plan->columns.size(), 5u);
  EXPECT_EQ(jt.root_plan->columns[0].kind, JsonTableColKind::ORDINALITY);
  EXPECT_EQ(jt.root_plan->columns[1].kind, JsonTableColKind::REGULAR);
  EXPECT_EQ(jt.root_plan->columns[1].path_canonical, "$.id");
  EXPECT_EQ(jt.root_plan->columns[2].kind, JsonTableColKind::EXISTS);
  EXPECT_EQ(jt.root_plan->columns[4].kind, JsonTableColKind::FORMATTED);
  ASSERT_EQ(jt.root_plan->nested_children.size(), 1u);
  EXPECT_EQ(jt.root_plan->nested_children[0]->path_name, "item_path");
  ASSERT_EQ(jt.root_plan->nested_children[0]->columns.size(), 2u);
  EXPECT_EQ(jt.root_plan->nested_children[0]->columns[0].output_col_idx, 5u);
  EXPECT_EQ(jt.root_plan->nested_children[0]->columns[1].output_col_idx, 6u);

  // Bare alias `AS jt` without column alias list preserves explicit column names.
  auto bare_alias = env.BindSelect(
      "SELECT jt.x FROM JSON_TABLE('[1]', '$[*]' COLUMNS (x INT PATH '$')) AS "
      "jt");
  ASSERT_TRUE(bare_alias.ok()) << bare_alias.status().message();
  const auto& jt2 =
      static_cast<const BoundJsonTableRef&>(*bare_alias.value()->from_ref);
  ASSERT_EQ(jt2.columns.size(), 1u);
  EXPECT_EQ(jt2.columns[0].name, "x");

  // `CloneBoundSelect` + `BoundSelectEquals` round-trip.
  auto cloned = CloneBoundSelect(sel);
  ASSERT_NE(cloned, nullptr);
  EXPECT_TRUE(BoundSelectEquals(sel, *cloned));
}

TEST(JsonTableBinderTest, ImplicitLateralAndForbiddenRightFullJoin) {
  JsonTableTestEnv env("rocksql_jt_binder_lateral");

  // Implicit LATERAL in comma join (`FROM docs d, JSON_TABLE(d.doc, ...)`).
  auto lat_res = env.BindSelect(
      "SELECT d.id, jt.v FROM docs d, "
      "JSON_TABLE(d.doc, '$[*]' PASSING d.id AS pid "
      "  COLUMNS (v INT PATH '$' DEFAULT d.id ON EMPTY)) AS jt");
  ASSERT_TRUE(lat_res.ok()) << lat_res.status().message();
  ASSERT_EQ(lat_res.value()->from_ref->kind, BoundTableRefKind::JOIN);
  const auto& join =
      static_cast<const BoundJoinRef&>(*lat_res.value()->from_ref);
  ASSERT_EQ(join.right->kind, BoundTableRefKind::JSON_TABLE);
  const auto& jt = static_cast<const BoundJsonTableRef&>(*join.right);
  EXPECT_TRUE(jt.is_lateral);
  EXPECT_EQ(jt.lateral_outer_bindings.size(), 2u);

  // Non-correlated JSON_TABLE after comma join collapses unused lateral frame.
  auto non_lat = env.BindSelect(
      "SELECT d.id, jt.v FROM docs d, "
      "JSON_TABLE('[1]'::jsonb, '$[*]' COLUMNS (v INT PATH '$')) AS jt");
  ASSERT_TRUE(non_lat.ok()) << non_lat.status().message();
  const auto& join2 =
      static_cast<const BoundJoinRef&>(*non_lat.value()->from_ref);
  const auto& jt2 = static_cast<const BoundJsonTableRef&>(*join2.right);
  EXPECT_FALSE(jt2.is_lateral);
  EXPECT_TRUE(jt2.lateral_outer_bindings.empty());

  // `RIGHT JOIN` and `FULL JOIN` referencing LHS relation must fail with 42P01.
  auto right_err = env.BindSelect(
      "SELECT * FROM docs d RIGHT JOIN "
      "JSON_TABLE(d.doc, '$[*]' COLUMNS (v INT PATH '$')) AS jt ON TRUE");
  ASSERT_FALSE(right_err.ok());
  EXPECT_EQ(right_err.status().sql_state(), SqlState::UNDEFINED_TABLE);
  EXPECT_NE(right_err.status().message().find("INNER or LEFT"),
            std::string::npos);

  auto full_err = env.BindSelect(
      "SELECT * FROM docs d FULL JOIN "
      "JSON_TABLE(d.doc, '$[*]' COLUMNS (v INT PATH '$')) AS jt ON TRUE");
  ASSERT_FALSE(full_err.ok());
  EXPECT_EQ(full_err.status().sql_state(), SqlState::UNDEFINED_TABLE);
}

TEST(JsonTableBinderTest, RejectsInvalidColumnsTypesPathsAndDepth) {
  JsonTableTestEnv env("rocksql_jt_binder_errors");

  // Duplicate column across nested levels -> 42701.
  auto dup_col = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
      "  a INT PATH '$.a', NESTED PATH '$.b[*]' COLUMNS (a TEXT PATH '$')"
      "))");
  ASSERT_FALSE(dup_col.ok());
  EXPECT_EQ(dup_col.status().sql_state(), SqlState::DUPLICATE_COLUMN);

  // Duplicate column produced via `col_aliases` -> 42701.
  auto dup_alias = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
      "  a INT PATH '$.a', b INT PATH '$.b'"
      ")) AS jt(b)");
  ASSERT_FALSE(dup_alias.ok());
  EXPECT_EQ(dup_alias.status().sql_state(), SqlState::DUPLICATE_COLUMN);

  // Duplicate path name -> 42601.
  auto dup_path = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' AS p COLUMNS ("
      "  NESTED PATH '$.a[*]' AS p COLUMNS (x INT PATH '$')"
      "))");
  ASSERT_FALSE(dup_path.ok());
  EXPECT_EQ(dup_path.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Duplicate PASSING variable -> 42601.
  auto dup_pass = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' PASSING 1 AS x, 2 AS x "
      "COLUMNS (a INT PATH '$.a'))");
  ASSERT_FALSE(dup_pass.ok());
  EXPECT_EQ(dup_pass.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Non-boolean-castable EXISTS column type (`JSONB`) -> 42804.
  auto bad_exists = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
      "  e JSONB EXISTS PATH '$.a'"
      "))");
  ASSERT_FALSE(bad_exists.ok());
  EXPECT_EQ(bad_exists.status().sql_state(), SqlState::DATATYPE_MISMATCH);

  // Non-scalar REGULAR column type (`INT[]`) -> 42804.
  auto bad_reg = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
      "  a INT[] PATH '$.a'"
      "))");
  ASSERT_FALSE(bad_reg.ok());
  EXPECT_EQ(bad_reg.status().sql_state(), SqlState::DATATYPE_MISMATCH);

  // QUOTES on JSONB formatted column -> 42601.
  auto bad_quotes = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
      "  a JSONB FORMAT JSON PATH '$.a' OMIT QUOTES"
      "))");
  ASSERT_FALSE(bad_quotes.ok());
  EXPECT_EQ(bad_quotes.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Non-jsonb context expression without FORMAT JSON -> 42804.
  auto bad_ctx = env.BindSelect(
      "SELECT * FROM docs d, JSON_TABLE(d.raw_txt, '$' COLUMNS (a INT))");
  ASSERT_FALSE(bad_ctx.ok());
  EXPECT_EQ(bad_ctx.status().sql_state(), SqlState::DATATYPE_MISMATCH);

  // Excess column aliases -> 42601.
  auto too_many_aliases = env.BindSelect(
      "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS (a INT)) AS jt(x, y)");
  ASSERT_FALSE(too_many_aliases.ok());
  EXPECT_EQ(too_many_aliases.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Nesting depth > 64 -> 54000.
  std::string deep_sql = "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS (";
  for (int i = 0; i < 65; ++i) {
    deep_sql += "NESTED PATH '$.a' COLUMNS (";
  }
  deep_sql += "x INT PATH '$'";
  for (int i = 0; i < 65; ++i) {
    deep_sql += ")";
  }
  deep_sql += "))";
  auto deep_err = env.BindSelect(deep_sql);
  ASSERT_FALSE(deep_err.ok());
  EXPECT_EQ(deep_err.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);
}

TEST(JsonTableOptimizerTest,
     LowersPrecompiledPathsSoundPruningLateralAndExplain) {
  JsonTableTestEnv env("rocksql_jt_opt_plan");

  // 1. Precompiled paths + sound fault-preserving column pruning + EXPLAIN.
  auto plan_res = env.PlanSql(
      "SELECT jt.a FROM JSON_TABLE("
      "  '{\"a\":1,\"b\":2}'::jsonb, '$' "
      "  COLUMNS ("
      "    rn FOR ORDINALITY, "
      "    a INT, "
      "    b INT, "
      "    c INT ERROR ON ERROR, "
      "    d INT DEFAULT (1 / 0) ON EMPTY, "
      "    e FLOAT8 DEFAULT random() ON EMPTY, "
      "    NESTED PATH '$.items[*]' COLUMNS (sku TEXT PATH '$.sku')"
      "  )"
      ") AS jt");
  ASSERT_TRUE(plan_res.ok()) << plan_res.status().message();
  const PhysicalJsonTableNode* jt = FindJsonTableNode(plan_res.value().get());
  ASSERT_NE(jt, nullptr);
  ASSERT_NE(jt->root_plan, nullptr);
  ASSERT_NE(jt->root_plan->compiled_path, nullptr);
  ASSERT_EQ(jt->root_plan->columns.size(), 6u);
  EXPECT_EQ(jt->root_plan->columns[0].compiled_path, nullptr);  // ORDINALITY
  EXPECT_NE(jt->root_plan->columns[1].compiled_path, nullptr);
  EXPECT_FALSE(jt->root_plan->columns[3].on_empty_volatile);
  EXPECT_TRUE(jt->root_plan->columns[5].on_empty_volatile);
  ASSERT_EQ(jt->root_plan->nested_children.size(), 1u);
  ASSERT_NE(jt->root_plan->nested_children[0]->compiled_path, nullptr);
  ASSERT_NE(jt->root_plan->nested_children[0]->columns[0].compiled_path,
            nullptr);

  // Sound pruning mask: `rn`(0), `a`(1), `b`(0), `c`(1 - ERROR ON ERROR),
  // `d`(1 - faulting DEFAULT), `e`(1 - volatile DEFAULT), `sku`(0).
  ASSERT_EQ(jt->projected_columns.size(), 7u);
  EXPECT_EQ(jt->projected_columns[0], 0u);
  EXPECT_EQ(jt->projected_columns[1], 1u);
  EXPECT_EQ(jt->projected_columns[2], 0u);
  EXPECT_EQ(jt->projected_columns[3], 1u);
  EXPECT_EQ(jt->projected_columns[4], 1u);
  EXPECT_EQ(jt->projected_columns[5], 1u);
  EXPECT_EQ(jt->projected_columns[6], 0u);

  const std::string explain_text = Planner::FormatExplain(*plan_res.value());
  EXPECT_NE(explain_text.find("JsonTableScan on jt"), std::string::npos)
      << explain_text;

  // 2. Implicit LATERAL lowers to `PhysicalDependentJoinNode` with RHS
  //    `PhysicalJsonTableNode`.
  auto lat_plan = env.PlanSql(
      "SELECT d.id, jt.v FROM docs d, "
      "JSON_TABLE(d.doc, '$[*]' COLUMNS (v INT PATH '$')) AS jt");
  ASSERT_TRUE(lat_plan.ok()) << lat_plan.status().message();
  const std::string lat_explain = Planner::FormatExplain(*lat_plan.value());
  EXPECT_NE(lat_explain.find("DependentJoin"), std::string::npos)
      << lat_explain;
  EXPECT_NE(lat_explain.find("JsonTableScan on jt"), std::string::npos)
      << lat_explain;

  // 3. CTE containing JSON_TABLE self-joined (exercises CTE cloning/remapping).
  auto cte_plan = env.PlanSql(
      "WITH c AS ("
      "  SELECT * FROM JSON_TABLE('[1,2]'::jsonb, '$[*]' "
      "    COLUMNS (v INT PATH '$')) AS jt"
      ") SELECT a.v, b.v FROM c a JOIN c b ON a.v = b.v");
  ASSERT_TRUE(cte_plan.ok()) << cte_plan.status().message();
  EXPECT_NE(FindJsonTableNode(cte_plan.value().get()), nullptr);
}

}  // namespace
}  // namespace rocksql
