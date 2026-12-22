// =============================================================================
// Unit tests for RockSQL Planner:
//   - Index selection RBO (PK point/range, unique/secondary prefix matching,
//     candidate ranking, flipped comparisons, bound tightening)
//   - Residual filter soundness (NULL comparisons, !=, non-leading columns,
//     conflicting equalities, range-stops-prefix rule, widening casts)
//   - Covering index detection (`spec.is_covering` after column pruning)
//   - UPDATE / DELETE logical & physical plans (preserving all columns incl.
//     hidden `_rowid`, folding SET RHS expressions)
//   - `Planner::FormatExplain` multi-line execution tree formatting
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

Value ConstBoundValue(const PhysicalExpr* expr) {
  EXPECT_NE(expr, nullptr);
  EXPECT_EQ(expr->kind, PhysicalExprKind::CONSTANT);
  if (expr == nullptr || expr->kind != PhysicalExprKind::CONSTANT) {
    return Value::Null();
  }
  return static_cast<const PhysicalConstantExpr&>(*expr).value;
}

std::vector<Value> ConstBoundValues(
    const std::vector<std::unique_ptr<PhysicalExpr>>& exprs) {
  std::vector<Value> out;
  out.reserve(exprs.size());
  for (const auto& e : exprs) {
    out.push_back(ConstBoundValue(e.get()));
  }
  return out;
}

struct TempPlanEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit TempPlanEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~TempPlanEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  std::unique_ptr<PhysicalPlanNode> PlanSql(const char* sql) const {
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    auto bound = Binder::Bind(*stmts.value()[0], catalog->View());
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();
    auto optimized = Planner::OptimizeLogicalPlan(std::move(logical).value(),
                                                  OptimizerContext{});
    auto physical = Planner::CreatePhysicalPlan(*optimized, OptimizerContext{});
    EXPECT_TRUE(physical.ok()) << sql << ": " << physical.status().message();
    return std::move(physical).value();
  }
};

const PhysicalPlanNode* FindLeaf(const PhysicalPlanNode* node) {
  while (node != nullptr && !node->children.empty()) {
    node = node->children[0].get();
  }
  return node;
}

}  // namespace

TEST(PlannerExplainTest,
     SelectsPkPointLookupSecondaryCoveringIndexAndFormatsExplain) {
  TempPlanEnv env("rocksql_m2_plan_test");

  CreateTableRequest treq;
  treq.table_name = "users";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "age", {TypeId::INT4}, true},
                  {2, "bio", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), treq)
          .ok());

  CreateIndexRequest ireq;
  ireq.index_name = "idx_age";
  ireq.table_name = "users";
  ireq.key_columns = {{1, false}};
  ASSERT_TRUE(
      test_helpers::TestCreateIndex(env.catalog.get(), env.txn_mgr.get(), ireq)
          .ok());

  // 1. PK point lookup removes redundant Filter
  auto p1 = env.PlanSql("SELECT bio FROM users WHERE id = 42");
  ASSERT_EQ(p1->kind, PhysicalPlanKind::PROJECTION);
  ASSERT_EQ(p1->children.size(), 1u);
  ASSERT_EQ(p1->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
  auto* idx1 = static_cast<const PhysicalIndexScanNode*>(p1->children[0].get());
  EXPECT_FALSE(idx1->spec.index.has_value());
  EXPECT_TRUE(idx1->spec.AllPointLookups());
  EXPECT_FALSE(idx1->spec.is_covering);
  ASSERT_EQ(idx1->spec.ranges.size(), 1u);
  EXPECT_EQ(ConstBoundValues(idx1->spec.ranges[0].eq_prefix_exprs),
            (std::vector<Value>{Value::MakeInt4(42)}));
  EXPECT_EQ(idx1->projected_col_indices, (std::vector<uint32_t>{0, 2}));

  std::string e1 = Planner::FormatExplain(*p1);
  EXPECT_NE(e1.find("IndexScan"), std::string::npos) << e1;
  EXPECT_NE(e1.find("PRIMARY"), std::string::npos) << e1;
  EXPECT_NE(e1.find("point"), std::string::npos) << e1;

  // 2. Secondary covering index scan (projecting only `id` and `age` -> no table lookup!)
  auto p2 =
      env.PlanSql("SELECT id, age FROM users WHERE age >= 20 AND age < 30");
  ASSERT_EQ(p2->kind, PhysicalPlanKind::PROJECTION);
  ASSERT_EQ(p2->children.size(), 1u);
  ASSERT_EQ(p2->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
  auto* idx2 = static_cast<const PhysicalIndexScanNode*>(p2->children[0].get());
  ASSERT_TRUE(idx2->spec.index.has_value());
  EXPECT_EQ(idx2->spec.index->index_name, "idx_age");
  EXPECT_FALSE(idx2->spec.AllPointLookups());
  EXPECT_TRUE(idx2->spec.is_covering);
  ASSERT_EQ(idx2->spec.ranges.size(), 1u);
  ASSERT_TRUE(idx2->spec.ranges[0].range_low.has_value());
  EXPECT_EQ(ConstBoundValue(idx2->spec.ranges[0].range_low->expr.get()),
            Value::MakeInt4(20));
  EXPECT_TRUE(idx2->spec.ranges[0].range_low->inclusive);
  ASSERT_TRUE(idx2->spec.ranges[0].range_high.has_value());
  EXPECT_EQ(ConstBoundValue(idx2->spec.ranges[0].range_high->expr.get()),
            Value::MakeInt4(30));
  EXPECT_FALSE(idx2->spec.ranges[0].range_high->inclusive);

  std::string e2 = Planner::FormatExplain(*p2);
  EXPECT_NE(e2.find("idx_age"), std::string::npos) << e2;
  EXPECT_NE(e2.find("covering=true"), std::string::npos) << e2;

  // 3. Unindexed column falls back to SeqScan
  auto p3 = env.PlanSql("SELECT id FROM users WHERE bio = 'hi'");
  EXPECT_EQ(FindLeaf(p3.get())->kind, PhysicalPlanKind::SEQ_SCAN);
  EXPECT_NE(Planner::FormatExplain(*p3).find("SeqScan"), std::string::npos);
}

TEST(PlannerExplainTest,
     RanksCandidatesHandlesCompositePrefixesFlippedBoundsAndCovering) {
  TempPlanEnv env("rocksql_m2_plan_rank_test");

  CreateTableRequest treq;
  treq.table_name = "orders";
  treq.columns = {{0, "tenant_id", {TypeId::INT4}, false},
                  {1, "order_id", {TypeId::INT4}, false},
                  {2, "email", {TypeId::TEXT}, true},
                  {3, "status", {TypeId::INT4}, true},
                  {4, "score", {TypeId::INT4}, true},
                  {5, "note", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"tenant_id", "order_id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), treq)
          .ok());

  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_email_uniq",
                                     .table_name = "orders",
                                     .is_unique = true,
                                     .if_not_exists = false,
                                     .key_columns = {{2, false}}})
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_status",
                                     .table_name = "orders",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{3, false}}})
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_status_score_desc",
                                     .table_name = "orders",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{3, false}, {4, true}}})
                  .ok());

  // 1. Full PK point lookup beats full unique index point lookup
  {
    auto p = env.PlanSql(
        "SELECT note FROM orders "
        "WHERE order_id = 10 + 1 AND 7 = tenant_id AND email = 'a@b.com'");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* leaf = FindLeaf(p.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    EXPECT_FALSE(scan->spec.index.has_value());
    EXPECT_TRUE(scan->spec.AllPointLookups());
    ASSERT_EQ(scan->spec.ranges.size(), 1u);
    EXPECT_EQ(ConstBoundValues(scan->spec.ranges[0].eq_prefix_exprs),
              (std::vector<Value>{Value::MakeInt4(7), Value::MakeInt4(11)}));
    EXPECT_FALSE(scan->spec.is_covering);
  }

  // 2. Full unique index point lookup beats non-unique multi-column prefix.
  //    Residual filter `status = 1 AND score = 100` needs base columns not in
  //    `idx_email_uniq`, so `is_covering` is false; without residual filter
  //    columns, projecting `(tenant_id, order_id)` is covering!
  {
    auto p = env.PlanSql(
        "SELECT tenant_id, order_id FROM orders "
        "WHERE status = 1 AND score = 100 AND email = 'x@y.com'");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* leaf = FindLeaf(p.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_email_uniq");
    EXPECT_TRUE(scan->spec.AllPointLookups());
    EXPECT_FALSE(scan->spec.is_covering);

    auto p_cov = env.PlanSql(
        "SELECT tenant_id, order_id FROM orders WHERE email = 'x@y.com'");
    ASSERT_EQ(p_cov->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan_cov =
        static_cast<const PhysicalIndexScanNode*>(p_cov->children[0].get());
    ASSERT_TRUE(scan_cov->spec.index.has_value());
    EXPECT_EQ(scan_cov->spec.index->index_name, "idx_email_uniq");
    EXPECT_TRUE(scan_cov->spec.AllPointLookups());
    EXPECT_TRUE(scan_cov->spec.is_covering);
  }

  // 3. Longer matched prefix (`idx_status_score_desc` length 2 > `idx_status` length 1)
  //    AND DESC bounds stay in SQL value space with flipped comparison tightening.
  {
    auto p = env.PlanSql(
        "SELECT note FROM orders "
        "WHERE status = 2 AND 10 <= score AND score > 20 AND 50 >= score AND "
        "score < 40");
    // All conjuncts were consumed into `idx_status_score_desc` -> Filter removed!
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_status_score_desc");
    ASSERT_EQ(scan->spec.ranges.size(), 1u);
    EXPECT_EQ(ConstBoundValues(scan->spec.ranges[0].eq_prefix_exprs),
              (std::vector<Value>{Value::MakeInt4(2)}));
    ASSERT_TRUE(scan->spec.ranges[0].range_low.has_value());
    EXPECT_EQ(ConstBoundValue(scan->spec.ranges[0].range_low->expr.get()),
              Value::MakeInt4(20));
    EXPECT_FALSE(scan->spec.ranges[0].range_low->inclusive);
    ASSERT_TRUE(scan->spec.ranges[0].range_high.has_value());
    EXPECT_EQ(ConstBoundValue(scan->spec.ranges[0].range_high->expr.get()),
              Value::MakeInt4(40));
    EXPECT_FALSE(scan->spec.ranges[0].range_high->inclusive);
    EXPECT_FALSE(scan->spec.is_covering);
  }

  // 4. Equal prefix length tiebreak favors covering secondary index over non-covering
  {
    auto p = env.PlanSql("SELECT score FROM orders WHERE status = 3");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_status_score_desc");
    EXPECT_TRUE(scan->spec.is_covering);
  }

  // 5. Zero-column projection (`SELECT 1`) on secondary index is covering!
  {
    auto p = env.PlanSql("SELECT 1 FROM orders WHERE status = 4");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    EXPECT_TRUE(scan->projected_col_indices.empty());
    EXPECT_TRUE(scan->spec.is_covering);
  }
}

TEST(PlannerExplainTest,
     PreservesResidualFiltersForNullsNeqNonLeadingAndConflicts) {
  TempPlanEnv env("rocksql_m2_plan_sound_test");

  CreateTableRequest treq;
  treq.table_name = "items";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "a", {TypeId::INT4}, true},
                  {2, "b", {TypeId::INT4}, true},
                  {3, "note", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), treq)
          .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_ab",
                                     .table_name = "items",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{1, false}, {2, false}}})
                  .ok());

  // 1. NULL comparison MUST NEVER use an index bound or be dropped
  for (const char* null_sql : {
           "SELECT id FROM items WHERE id = NULL",
           "SELECT id FROM items WHERE a < NULL",
           "SELECT id FROM items WHERE NULL <= a",
           "SELECT id FROM items WHERE id != 5",
           "SELECT id FROM items WHERE b = 10",
           "SELECT id FROM items WHERE id = 9999999999",
       }) {
    auto p = env.PlanSql(null_sql);
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION) << null_sql;
    EXPECT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER) << null_sql;
    EXPECT_EQ(FindLeaf(p.get())->kind, PhysicalPlanKind::SEQ_SCAN) << null_sql;
  }

  // 2. Conflicting constant equalities fold to empty VALUES via Equivalence
  //    Classes, while an extra non-consumed predicate on the same key column
  //    (`id = 1 AND id > 0`) stays in a residual Filter above IndexScan.
  {
    auto p_empty =
        env.PlanSql("SELECT note FROM items WHERE id = 1 AND id = 2");
    const PhysicalPlanNode* empty_node =
        (p_empty->kind == PhysicalPlanKind::PROJECTION &&
         !p_empty->children.empty())
            ? p_empty->children[0].get()
            : p_empty.get();
    ASSERT_EQ(empty_node->kind, PhysicalPlanKind::VALUES);
    const auto* vals = static_cast<const PhysicalValuesNode*>(empty_node);
    EXPECT_TRUE(vals->rows.empty());

    auto p_extra =
        env.PlanSql("SELECT note FROM items WHERE id = 1 AND id > 0");
    ASSERT_EQ(p_extra->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* leaf = FindLeaf(p_extra.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    ASSERT_EQ(scan->spec.ranges.size(), 1u);
    EXPECT_EQ(ConstBoundValues(scan->spec.ranges[0].eq_prefix_exprs),
              (std::vector<Value>{Value::MakeInt4(1)}));
  }

  // 3. Leading range stops advancing prefix; subsequent `b = 5` stays in Filter
  {
    auto p = env.PlanSql("SELECT id FROM items WHERE a > 10 AND b = 5");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* leaf = FindLeaf(p.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_ab");
    ASSERT_EQ(scan->spec.ranges.size(), 1u);
    EXPECT_TRUE(scan->spec.ranges[0].eq_prefix_exprs.empty());
    ASSERT_TRUE(scan->spec.ranges[0].range_low.has_value());
    EXPECT_EQ(ConstBoundValue(scan->spec.ranges[0].range_low->expr.get()),
              Value::MakeInt4(10));
    EXPECT_TRUE(scan->spec.is_covering);
  }

  // 4. Residual Filter column breaks covering index
  {
    auto p = env.PlanSql("SELECT id FROM items WHERE a = 7 AND note = 'ok'");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* leaf = FindLeaf(p.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    EXPECT_FALSE(scan->spec.is_covering);
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 3}));
  }
}

TEST(PlannerExplainTest,
     PlansUpdateDeleteWithFullColumnsHiddenRowIdAndExplain) {
  TempPlanEnv env("rocksql_m2_plan_dml_test");

  // Explicit PK table
  CreateTableRequest ureq;
  ureq.table_name = "users";
  ureq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "age", {TypeId::INT4}, true},
                  {2, "bio", {TypeId::TEXT}, true}};
  ureq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), ureq)
          .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_age",
                                     .table_name = "users",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{1, false}}})
                  .ok());

  // UPDATE with PK point lookup preserves ALL columns and folds SET RHS
  {
    auto p =
        env.PlanSql("UPDATE users SET age = 20 + 1, bio = 'hi' WHERE id = 42");
    ASSERT_EQ(p->kind, PhysicalPlanKind::UPDATE);
    auto* upd = static_cast<const PhysicalUpdateNode*>(p.get());
    ASSERT_EQ(upd->assignments.size(), 2u);
    EXPECT_EQ(upd->assignments[0].col_idx, 1u);
    ASSERT_EQ(upd->assignments[0].value->kind, PhysicalExprKind::CONSTANT);
    EXPECT_EQ(static_cast<const PhysicalConstantExpr*>(
                  upd->assignments[0].value.get())
                  ->value,
              Value::MakeInt4(21));

    ASSERT_EQ(upd->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(upd->children[0].get());
    EXPECT_FALSE(scan->spec.index.has_value());
    EXPECT_TRUE(scan->spec.AllPointLookups());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 2}));

    std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("Update users"), std::string::npos) << exp;
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
    EXPECT_NE(exp.find("PRIMARY"), std::string::npos) << exp;
  }

  // DELETE with secondary range scan preserves ALL columns (non-covering due to bio)
  {
    auto p = env.PlanSql("DELETE FROM users WHERE age >= 20 AND age < 30");
    ASSERT_EQ(p->kind, PhysicalPlanKind::DELETE);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_age");
    EXPECT_FALSE(scan->spec.is_covering);
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 2}));

    std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("Delete from users"), std::string::npos) << exp;
    EXPECT_NE(exp.find("idx_age"), std::string::npos) << exp;
  }

  // Table without explicit PK has hidden `_rowid` at col index 2
  CreateTableRequest lreq;
  lreq.table_name = "logs";
  lreq.columns = {{0, "tag", {TypeId::TEXT}, true},
                  {1, "msg", {TypeId::TEXT}, true}};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), lreq)
          .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_tag",
                                     .table_name = "logs",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{0, false}}})
                  .ok());

  // Secondary index under UPDATE preserves `_rowid` (col 2) as well as all user cols
  {
    auto p = env.PlanSql("UPDATE logs SET msg = 'ok' WHERE tag = 'err'");
    ASSERT_EQ(p->kind, PhysicalPlanKind::UPDATE);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_tag");
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_FALSE(scan->spec.is_covering);
  }

  // DELETE without WHERE falls back to SeqScan with `_rowid` included
  {
    auto p = env.PlanSql("DELETE FROM logs");
    ASSERT_EQ(p->kind, PhysicalPlanKind::DELETE);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::SEQ_SCAN);
    auto* scan = static_cast<const PhysicalSeqScanNode*>(p->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 2}));
  }

  // INSERT and table-less EXPLAIN formatting
  {
    auto p_ins = env.PlanSql("INSERT INTO users VALUES (1, 2, 'a')");
    std::string e_ins = Planner::FormatExplain(*p_ins);
    EXPECT_NE(e_ins.find("Insert into users"), std::string::npos) << e_ins;
    EXPECT_NE(e_ins.find("Values (rows=1)"), std::string::npos) << e_ins;

    auto p_val = env.PlanSql("SELECT 1 + 2 WHERE TRUE");
    std::string e_val = Planner::FormatExplain(*p_val);
    EXPECT_NE(e_val.find("Projection"), std::string::npos) << e_val;
    EXPECT_NE(e_val.find("Filter"), std::string::npos) << e_val;
    EXPECT_NE(e_val.find("Values (rows=1)"), std::string::npos) << e_val;
  }

  // PipelineBuilder builds IndexScan, Update, and Delete pipelines cleanly,
  // and OptimizeLogicalPlan remains idempotent on IndexScan + residual Filter.
  {
    auto txn = env.txn_mgr->Begin();
    auto p_idx = env.PlanSql("SELECT bio FROM users WHERE id = 42");
    auto pipe_idx =
        PipelineBuilder::BuildExecutor(*p_idx, txn.get(), env.catalog.get());
    EXPECT_TRUE(pipe_idx.ok()) << pipe_idx.status().message();

    auto p_upd = env.PlanSql("UPDATE users SET bio = 'x' WHERE id = 42");
    auto pipe_upd =
        PipelineBuilder::BuildExecutor(*p_upd, txn.get(), env.catalog.get());
    EXPECT_TRUE(pipe_upd.ok()) << pipe_upd.status().message();

    auto p_del = env.PlanSql("DELETE FROM users WHERE id = 42");
    auto pipe_del =
        PipelineBuilder::BuildExecutor(*p_del, txn.get(), env.catalog.get());
    EXPECT_TRUE(pipe_del.ok()) << pipe_del.status().message();
    env.txn_mgr->Abort(txn.get());

    // Idempotent OptimizeLogicalPlan on a plan with IndexScan + residual Filter
    auto stmts =
        Parser::Parse("SELECT id FROM users WHERE age = 20 AND bio = 'hi'")
            .value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto phys =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();
    ASSERT_EQ(phys->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(
        phys->children[0]->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_FALSE(scan->spec.is_covering);
  }
}

TEST(PlannerExplainTest,
     PlansLockRowsColumnPruningStreamingEpqExplainAndDmlWherePredicate) {
  TempPlanEnv env("rocksql_m2_plan_lock_rows_test");

  CreateTableRequest treq;
  treq.table_name = "acct";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "age", {TypeId::INT4}, true},
                  {2, "bal", {TypeId::INT4}, true},
                  {3, "bio", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), treq)
          .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  env.catalog.get(), env.txn_mgr.get(),
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_age",
                                     .table_name = "acct",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{1, false}}})
                  .ok());

  CreateTableRequest lreq;
  lreq.table_name = "logs";
  lreq.columns = {{0, "tag", {TypeId::TEXT}, true},
                  {1, "msg", {TypeId::TEXT}, true}};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), lreq)
          .ok());

  // 1. Sort -> LockRows -> Projection -> Limit ordering, PK preservation under
  //    ColumnPruning, single_base_table_epq, epq_filter_predicate, and
  //    single_row_streaming under LIMIT.
  {
    // Order by non-PK `bal` so `Sort` sits below `LockRows` over `idx_age`
    // (ordering by PK `id` would allow `PhysicalOptimizer` to eliminate `Sort`
    // via a PK-ordered `SeqScan`).
    auto p = env.PlanSql(
        "SELECT bal * 2 FROM acct WHERE age > 10 ORDER BY bal LIMIT 1 FOR "
        "UPDATE");
    ASSERT_EQ(p->kind, PhysicalPlanKind::LIMIT);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::PROJECTION);
    auto* proj =
        static_cast<const PhysicalProjectionNode*>(p->children[0].get());
    ASSERT_EQ(proj->children[0]->kind, PhysicalPlanKind::LOCK_ROWS);
    auto* lr =
        static_cast<const PhysicalLockRowsNode*>(proj->children[0].get());
    EXPECT_TRUE(lr->single_row_streaming);
    EXPECT_TRUE(lr->single_base_table_epq);
    ASSERT_TRUE(lr->epq_filter_predicate != nullptr);
    ASSERT_EQ(lr->targets.size(), 1u);
    EXPECT_EQ(lr->targets[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(lr->targets[0].wait_policy, LockWaitPolicy::BLOCK);

    // `ColumnPruning` prunes unused `bio` (col 3), leaving `id` (PK col 0),
    // `age` (col 1), and `bal` (col 2). `epq_base_col_map` drops pruned
    // columns cleanly while `epq_filter_predicate` captures the full-table
    // predicate, and `Sort` sits directly below `LockRows`.
    ASSERT_EQ(lr->children[0]->kind, PhysicalPlanKind::SORT);
    auto* leaf = FindLeaf(lr);
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_EQ(lr->targets[0].pk_col_positions, (std::vector<uint32_t>{0}));
    EXPECT_EQ(lr->epq_base_col_map, (std::vector<std::pair<uint32_t, uint32_t>>{
                                        {0, 0}, {1, 1}, {2, 2}}));

    std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("LockRows (mode=FOR UPDATE)"), std::string::npos) << exp;
  }

  // 2. ColumnPruning keeps PK when SELECT list omits PK (`SELECT bal FROM
  //    acct FOR UPDATE`), and `single_row_streaming` is false without LIMIT/OFFSET.
  {
    auto p = env.PlanSql("SELECT bal FROM acct FOR UPDATE NOWAIT");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::LOCK_ROWS);
    auto* lr = static_cast<const PhysicalLockRowsNode*>(p->children[0].get());
    EXPECT_FALSE(lr->single_row_streaming);
    EXPECT_TRUE(lr->single_base_table_epq);
    EXPECT_EQ(lr->epq_filter_predicate, nullptr);
    ASSERT_EQ(lr->targets.size(), 1u);
    EXPECT_EQ(lr->targets[0].wait_policy, LockWaitPolicy::NOWAIT);
    ASSERT_EQ(lr->children[0]->kind, PhysicalPlanKind::SEQ_SCAN);
    auto* scan = static_cast<const PhysicalSeqScanNode*>(lr->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(lr->targets[0].pk_col_positions, (std::vector<uint32_t>{0}));
    EXPECT_EQ(lr->epq_base_col_map,
              (std::vector<std::pair<uint32_t, uint32_t>>{{0, 0}, {1, 2}}));

    std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("LockRows (mode=FOR UPDATE NOWAIT)"), std::string::npos)
        << exp;

    // Task 4 pipeline builder lowers LOCK_ROWS cleanly into PhysicalLockRows.
    auto txn = env.txn_mgr->Begin();
    auto pipe =
        PipelineBuilder::BuildExecutor(*p, txn.get(), env.catalog.get());
    ASSERT_TRUE(pipe.ok()) << pipe.status().message();
    EXPECT_TRUE(pipe.value()->Execute().ok());
    env.txn_mgr->Abort(txn.get());
  }

  // 3. OFFSET alone sets `single_row_streaming = true`, and covering secondary
  //    index remains covering when only PK (`id`) is preserved for LockRows.
  {
    auto p = env.PlanSql(
        "SELECT 1 FROM acct WHERE age = 20 OFFSET 1 FOR SHARE SKIP LOCKED");
    ASSERT_EQ(p->kind, PhysicalPlanKind::LIMIT);
    auto* lr = static_cast<const PhysicalLockRowsNode*>(
        p->children[0]->children[0].get());
    EXPECT_TRUE(lr->single_row_streaming);
    EXPECT_EQ(lr->targets[0].mode, RowLockMode::SHARE);
    EXPECT_EQ(lr->targets[0].wait_policy, LockWaitPolicy::SKIP_LOCKED);
    ASSERT_EQ(lr->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan =
        static_cast<const PhysicalIndexScanNode*>(lr->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1}));
    EXPECT_TRUE(scan->spec.is_covering);

    std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("LockRows (mode=FOR SHARE SKIP LOCKED)"),
              std::string::npos)
        << exp;
  }

  // 4. JOIN with single-table `OF a1` MUST keep `single_base_table_epq == false`.
  {
    auto p = env.PlanSql(
        "SELECT a1.bal FROM acct a1 JOIN acct a2 ON a1.id = a2.id "
        "FOR UPDATE OF a1 FOR SHARE OF a2 NOWAIT");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::LOCK_ROWS);
    auto* lr = static_cast<const PhysicalLockRowsNode*>(p->children[0].get());
    EXPECT_FALSE(lr->single_base_table_epq);
    EXPECT_TRUE(lr->epq_base_col_map.empty());
    EXPECT_EQ(lr->epq_filter_predicate, nullptr);
    ASSERT_EQ(lr->targets.size(), 2u);
    EXPECT_EQ(lr->targets[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(lr->targets[0].wait_policy, LockWaitPolicy::BLOCK);
    EXPECT_EQ(lr->targets[1].mode, RowLockMode::SHARE);
    EXPECT_EQ(lr->targets[1].wait_policy, LockWaitPolicy::NOWAIT);

    std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("LockRows (targets=["), std::string::npos) << exp;

    auto p_single_of = env.PlanSql(
        "SELECT a1.bal FROM acct a1 JOIN acct a2 ON a1.id = a2.id "
        "FOR UPDATE OF a1");
    ASSERT_EQ(p_single_of->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p_single_of->children[0]->kind, PhysicalPlanKind::LOCK_ROWS);
    auto* lr_single_of = static_cast<const PhysicalLockRowsNode*>(
        p_single_of->children[0].get());
    EXPECT_FALSE(lr_single_of->single_base_table_epq);
    EXPECT_EQ(lr_single_of->targets.size(), 1u);
  }

  // 5. Keyless table (`has_hidden_rowid`) preserves `_rowid` (col 2) for locking.
  {
    auto p = env.PlanSql("SELECT msg FROM logs FOR UPDATE");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    auto* lr = static_cast<const PhysicalLockRowsNode*>(p->children[0].get());
    ASSERT_EQ(lr->targets.size(), 1u);
    ASSERT_EQ(lr->children[0]->kind, PhysicalPlanKind::SEQ_SCAN);
    auto* scan = static_cast<const PhysicalSeqScanNode*>(lr->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(lr->targets[0].pk_col_positions, (std::vector<uint32_t>{1}));
  }

  // 6. UPDATE and DELETE physical nodes forward optional `where_predicate` in
  //    full-table coordinates for Task 4 READ COMMITTED EPQ re-evaluation.
  {
    auto p_upd = env.PlanSql(
        "UPDATE acct SET bal = bal + 10 WHERE id = 1 AND bio = 'ok'");
    ASSERT_EQ(p_upd->kind, PhysicalPlanKind::UPDATE);
    auto* upd = static_cast<const PhysicalUpdateNode*>(p_upd.get());
    ASSERT_TRUE(upd->where_predicate != nullptr);

    auto p_del = env.PlanSql("DELETE FROM acct WHERE age > 5");
    ASSERT_EQ(p_del->kind, PhysicalPlanKind::DELETE);
    auto* del = static_cast<const PhysicalDeleteNode*>(p_del.get());
    ASSERT_TRUE(del->where_predicate != nullptr);

    auto p_del_all = env.PlanSql("DELETE FROM acct");
    ASSERT_EQ(p_del_all->kind, PhysicalPlanKind::DELETE);
    auto* del_all = static_cast<const PhysicalDeleteNode*>(p_del_all.get());
    EXPECT_EQ(del_all->where_predicate, nullptr);
  }

  // 7. Stats-driven JoinOrder flips `big JOIN small` to `small JOIN big` and
  //    remaps `LockRows::targets[*].pk_col_positions` accurately through
  //    both JoinOrder and ColumnPruning.
  {
    CreateTableRequest big_req;
    big_req.table_name = "big_tbl";
    big_req.columns = {{0, "id", {TypeId::INT4}, false},
                       {1, "x", {TypeId::INT4}, true},
                       {2, "v", {TypeId::INT4}, true}};
    big_req.pk_column_names = {"id"};
    ASSERT_TRUE(test_helpers::TestCreateTable(env.catalog.get(),
                                              env.txn_mgr.get(), big_req)
                    .ok());

    CreateTableRequest small_req;
    small_req.table_name = "small_tbl";
    small_req.columns = {{0, "id", {TypeId::INT4}, false},
                         {1, "y", {TypeId::INT4}, true},
                         {2, "w", {TypeId::INT4}, true}};
    small_req.pk_column_names = {"id"};
    ASSERT_TRUE(test_helpers::TestCreateTable(env.catalog.get(),
                                              env.txn_mgr.get(), small_req)
                    .ok());

    auto big_entry = env.catalog->GetTable("public", "big_tbl").value();
    auto small_entry = env.catalog->GetTable("public", "small_tbl").value();
    ASSERT_TRUE(env.catalog
                    ->UpdateTableStats(TableStats{
                        .table_id = big_entry->table_id, .row_count = 10000})
                    .ok());
    ASSERT_TRUE(env.catalog
                    ->UpdateTableStats(TableStats{
                        .table_id = small_entry->table_id, .row_count = 10})
                    .ok());

    auto stmts = Parser::Parse(
                     "SELECT big_tbl.v, small_tbl.w "
                     "FROM big_tbl JOIN small_tbl ON big_tbl.id = small_tbl.id "
                     "FOR UPDATE OF big_tbl FOR SHARE OF small_tbl")
                     .value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = env.catalog->View();
    logical = Planner::OptimizeLogicalPlan(std::move(logical), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*logical, opt_ctx).value();

    ASSERT_EQ(phys->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(phys->children[0]->kind, PhysicalPlanKind::LOCK_ROWS);
    auto* lr =
        static_cast<const PhysicalLockRowsNode*>(phys->children[0].get());
    ASSERT_EQ(lr->children[0]->kind, PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN);
    const auto* join = lr->children[0].get();
    ASSERT_EQ(join->children[0]->kind, PhysicalPlanKind::SEQ_SCAN);
    ASSERT_EQ(join->children[1]->kind, PhysicalPlanKind::INDEX_SCAN);
    const auto* left_scan =
        static_cast<const PhysicalSeqScanNode*>(join->children[0].get());
    const auto* right_scan =
        static_cast<const PhysicalIndexScanNode*>(join->children[1].get());
    EXPECT_EQ(left_scan->table->table_name, "small_tbl");
    EXPECT_EQ(right_scan->table->table_name, "big_tbl");
    EXPECT_EQ(left_scan->projected_col_indices, (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(right_scan->projected_col_indices, (std::vector<uint32_t>{0, 2}));

    ASSERT_EQ(lr->targets.size(), 2u);
    EXPECT_EQ(lr->targets[0].table->table_name, "big_tbl");
    EXPECT_EQ(lr->targets[0].pk_col_positions, (std::vector<uint32_t>{2}));
    EXPECT_EQ(lr->targets[1].table->table_name, "small_tbl");
    EXPECT_EQ(lr->targets[1].pk_col_positions, (std::vector<uint32_t>{0}));
  }
}

TEST(PlannerExplainTest, CostDrivenRightSemiRightAntiAndExplainResidual) {
  TempPlanEnv env("rocksql_right_semi_anti_plan_test");

  CreateTableRequest sreq;
  sreq.table_name = "small_o";
  sreq.columns = {{0, "o_id", {TypeId::INT4}, false},
                  {1, "o_k", {TypeId::INT4}, true},
                  {2, "o_val", {TypeId::INT4}, true},
                  {3, "o_tag", {TypeId::TEXT}, true}};
  sreq.pk_column_names = {"o_id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), sreq)
          .ok());

  CreateTableRequest breq;
  breq.table_name = "big_l";
  breq.columns = {{0, "l_id", {TypeId::INT4}, false},
                  {1, "l_k", {TypeId::INT4}, true},
                  {2, "l_val", {TypeId::INT4}, true},
                  {3, "l_note", {TypeId::TEXT}, true}};
  breq.pk_column_names = {"l_id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), breq)
          .ok());

  auto small_entry = env.catalog->GetTable("public", "small_o").value();
  auto big_entry = env.catalog->GetTable("public", "big_l").value();
  ASSERT_TRUE(env.catalog
                  ->UpdateTableStats(TableStats{
                      .table_id = small_entry->table_id, .row_count = 100})
                  .ok());
  ASSERT_TRUE(env.catalog
                  ->UpdateTableStats(TableStats{.table_id = big_entry->table_id,
                                                .row_count = 100000})
                  .ok());

  auto plan_with_stats = [&](const char* sql) {
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    auto bound = Binder::Bind(*stmts.value()[0], env.catalog->View());
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = env.catalog->View();
    auto optimized =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
    auto physical = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
    EXPECT_TRUE(physical.ok()) << sql << ": " << physical.status().message();
    return std::move(physical).value();
  };

  auto find_hj =
      [](const PhysicalPlanNode* node) -> const PhysicalHashJoinNode* {
    std::vector<const PhysicalPlanNode*> stack = {node};
    while (!stack.empty()) {
      const PhysicalPlanNode* cur = stack.back();
      stack.pop_back();
      if (cur == nullptr) {
        continue;
      }
      if (cur->kind == PhysicalPlanKind::HASH_JOIN) {
        return static_cast<const PhysicalHashJoinNode*>(cur);
      }
      for (const auto& ch : cur->children) {
        stack.push_back(ch.get());
      }
    }
    return nullptr;
  };

  // 1. Small outer (`small_o`, 100 rows) EXISTS big inner (`big_l`, 100k rows)
  //    picks `RIGHT_SEMI` building `small_o`, pushing RF onto `big_l`.
  {
    auto p = plan_with_stats(
        "SELECT o.o_id, o.o_tag FROM small_o o "
        "WHERE EXISTS (SELECT 1 FROM big_l l WHERE l.l_k = o.o_k)");
    const auto* hj = find_hj(p.get());
    ASSERT_NE(hj, nullptr);
    EXPECT_EQ(hj->join_type, JoinType::SEMI);
    EXPECT_TRUE(hj->output_build_first);
    EXPECT_EQ(hj->schema.size(), hj->children[0]->schema.size());
    EXPECT_FALSE(hj->rf_builds.empty());

    const std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("HashJoin [RIGHT_SEMI]"), std::string::npos) << exp;
    EXPECT_NE(exp.find("build_first=true"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf_build=[rf#"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf=[rf#"), std::string::npos) << exp;
  }

  // 2. `RIGHT_SEMI` with residual condition formats both `o_val` and `l_val`
  //    accurately (`[build_cols..., probe_cols...]` schema order in EXPLAIN).
  {
    auto p = plan_with_stats(
        "SELECT o.o_id, o.o_tag FROM small_o o "
        "WHERE EXISTS (SELECT 1 FROM big_l l "
        "              WHERE l.l_k = o.o_k AND o.o_val < l.l_val)");
    const auto* hj = find_hj(p.get());
    ASSERT_NE(hj, nullptr);
    EXPECT_EQ(hj->join_type, JoinType::SEMI);
    EXPECT_TRUE(hj->output_build_first);
    ASSERT_NE(hj->residual_condition, nullptr);

    const std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("HashJoin [RIGHT_SEMI]"), std::string::npos) << exp;
    EXPECT_NE(exp.find("o_val < l_val"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("?col"), std::string::npos) << exp;
  }

  // 3. Small outer NOT EXISTS big inner picks `RIGHT_ANTI` building `small_o`
  //    AND still pushes RF onto `big_l`!
  {
    auto p = plan_with_stats(
        "SELECT o.o_id, o.o_tag FROM small_o o "
        "WHERE NOT EXISTS (SELECT 1 FROM big_l l WHERE l.l_k = o.o_k)");
    const auto* hj = find_hj(p.get());
    ASSERT_NE(hj, nullptr);
    EXPECT_EQ(hj->join_type, JoinType::ANTI);
    EXPECT_TRUE(hj->output_build_first);
    EXPECT_FALSE(hj->rf_builds.empty());

    const std::string exp = Planner::FormatExplain(*p);
    EXPECT_NE(exp.find("HashJoin [RIGHT_ANTI]"), std::string::npos) << exp;
    EXPECT_NE(exp.find("build_first=true"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf_build=[rf#"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf=[rf#"), std::string::npos) << exp;
  }

  // 4. Reverse direction (`big_l` outer 100k vs `small_o` inner 100): stays
  //    right-build `SEMI` / `ANTI` (`output_build_first == false`).
  {
    auto p_semi = plan_with_stats(
        "SELECT l.l_id FROM big_l l "
        "WHERE EXISTS (SELECT 1 FROM small_o o WHERE o.o_k = l.l_k)");
    const auto* hj_semi = find_hj(p_semi.get());
    ASSERT_NE(hj_semi, nullptr);
    EXPECT_EQ(hj_semi->join_type, JoinType::SEMI);
    EXPECT_FALSE(hj_semi->output_build_first);

    auto p_anti = plan_with_stats(
        "SELECT l.l_id FROM big_l l "
        "WHERE NOT EXISTS (SELECT 1 FROM small_o o WHERE o.o_k = l.l_k)");
    const auto* hj_anti = find_hj(p_anti.get());
    ASSERT_NE(hj_anti, nullptr);
    EXPECT_EQ(hj_anti->join_type, JoinType::ANTI);
    EXPECT_FALSE(hj_anti->output_build_first);
    EXPECT_TRUE(hj_anti->rf_builds.empty());
  }
}
