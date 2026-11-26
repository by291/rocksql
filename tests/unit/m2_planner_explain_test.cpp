// =============================================================================
// Unit tests for RockSQL Milestone 2 Planner:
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
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/planner.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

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
    auto bound = Binder::Bind(*stmts.value()[0], *catalog);
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();
    auto optimized =
        Planner::OptimizeLogicalPlan(std::move(logical).value());
    auto physical = Planner::CreatePhysicalPlan(*optimized);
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

TEST(M2PlannerExplainTest, SelectsPkPointLookupSecondaryCoveringIndexAndFormatsExplain) {
  TempPlanEnv env("rocksql_m2_plan_test");

  CreateTableRequest treq;
  treq.table_name = "users";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "age", {TypeId::INT4}, true},
                  {2, "bio", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(env.catalog->CreateTable(treq).ok());

  CreateIndexRequest ireq;
  ireq.index_name = "idx_age";
  ireq.table_name = "users";
  ireq.key_columns = {{1, false}};
  ASSERT_TRUE(env.catalog->CreateIndex(ireq, env.txn_mgr.get()).ok());

  // 1. PK point lookup removes redundant Filter
  auto p1 = env.PlanSql("SELECT bio FROM users WHERE id = 42");
  ASSERT_EQ(p1->kind, PhysicalPlanKind::PROJECTION);
  ASSERT_EQ(p1->children.size(), 1u);
  ASSERT_EQ(p1->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
  auto* idx1 = static_cast<const PhysicalIndexScanNode*>(p1->children[0].get());
  EXPECT_FALSE(idx1->spec.index.has_value());
  EXPECT_TRUE(idx1->spec.is_point_lookup);
  EXPECT_FALSE(idx1->spec.is_covering);
  EXPECT_EQ(idx1->spec.eq_prefix_values, (std::vector<Value>{Value::MakeInt4(42)}));
  EXPECT_EQ(idx1->projected_col_indices, (std::vector<uint32_t>{2}));

  std::string e1 = Planner::FormatExplain(*p1);
  EXPECT_NE(e1.find("IndexScan"), std::string::npos) << e1;
  EXPECT_NE(e1.find("PRIMARY"), std::string::npos) << e1;
  EXPECT_NE(e1.find("point"), std::string::npos) << e1;

  // 2. Secondary covering index scan (projecting only `id` and `age` -> no table lookup!)
  auto p2 = env.PlanSql("SELECT id, age FROM users WHERE age >= 20 AND age < 30");
  ASSERT_EQ(p2->kind, PhysicalPlanKind::PROJECTION);
  ASSERT_EQ(p2->children.size(), 1u);
  ASSERT_EQ(p2->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
  auto* idx2 = static_cast<const PhysicalIndexScanNode*>(p2->children[0].get());
  ASSERT_TRUE(idx2->spec.index.has_value());
  EXPECT_EQ(idx2->spec.index->index_name, "idx_age");
  EXPECT_FALSE(idx2->spec.is_point_lookup);
  EXPECT_TRUE(idx2->spec.is_covering);
  ASSERT_TRUE(idx2->spec.range_low.has_value());
  EXPECT_EQ(idx2->spec.range_low->value, Value::MakeInt4(20));
  EXPECT_TRUE(idx2->spec.range_low->inclusive);
  ASSERT_TRUE(idx2->spec.range_high.has_value());
  EXPECT_EQ(idx2->spec.range_high->value, Value::MakeInt4(30));
  EXPECT_FALSE(idx2->spec.range_high->inclusive);

  std::string e2 = Planner::FormatExplain(*p2);
  EXPECT_NE(e2.find("idx_age"), std::string::npos) << e2;
  EXPECT_NE(e2.find("covering=true"), std::string::npos) << e2;

  // 3. Unindexed column falls back to SeqScan
  auto p3 = env.PlanSql("SELECT id FROM users WHERE bio = 'hi'");
  EXPECT_EQ(FindLeaf(p3.get())->kind, PhysicalPlanKind::SEQ_SCAN);
  EXPECT_NE(Planner::FormatExplain(*p3).find("SeqScan"), std::string::npos);
}

TEST(M2PlannerExplainTest, RanksCandidatesHandlesCompositePrefixesFlippedBoundsAndCovering) {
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
  ASSERT_TRUE(env.catalog->CreateTable(treq).ok());

  ASSERT_TRUE(env.catalog
                  ->CreateIndex({"public", "idx_email_uniq", "orders", true, false,
                                 {{2, false}}},
                                env.txn_mgr.get())
                  .ok());
  ASSERT_TRUE(env.catalog
                  ->CreateIndex({"public", "idx_status", "orders", false, false,
                                 {{3, false}}},
                                env.txn_mgr.get())
                  .ok());
  ASSERT_TRUE(env.catalog
                  ->CreateIndex({"public", "idx_status_score_desc", "orders", false,
                                 false, {{3, false}, {4, true}}},
                                env.txn_mgr.get())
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
    EXPECT_TRUE(scan->spec.is_point_lookup);
    EXPECT_EQ(scan->spec.eq_prefix_values,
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
    EXPECT_TRUE(scan->spec.is_point_lookup);
    EXPECT_FALSE(scan->spec.is_covering);

    auto p_cov = env.PlanSql(
        "SELECT tenant_id, order_id FROM orders WHERE email = 'x@y.com'");
    ASSERT_EQ(p_cov->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan_cov =
        static_cast<const PhysicalIndexScanNode*>(p_cov->children[0].get());
    ASSERT_TRUE(scan_cov->spec.index.has_value());
    EXPECT_EQ(scan_cov->spec.index->index_name, "idx_email_uniq");
    EXPECT_TRUE(scan_cov->spec.is_point_lookup);
    EXPECT_TRUE(scan_cov->spec.is_covering);
  }

  // 3. Longer matched prefix (`idx_status_score_desc` length 2 > `idx_status` length 1)
  //    AND DESC bounds stay in SQL value space with flipped comparison tightening.
  {
    auto p = env.PlanSql(
        "SELECT note FROM orders "
        "WHERE status = 2 AND 10 <= score AND score > 20 AND 50 >= score AND score < 40");
    // All conjuncts were consumed into `idx_status_score_desc` -> Filter removed!
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_status_score_desc");
    EXPECT_EQ(scan->spec.eq_prefix_values, (std::vector<Value>{Value::MakeInt4(2)}));
    ASSERT_TRUE(scan->spec.range_low.has_value());
    EXPECT_EQ(scan->spec.range_low->value, Value::MakeInt4(20));
    EXPECT_FALSE(scan->spec.range_low->inclusive);
    ASSERT_TRUE(scan->spec.range_high.has_value());
    EXPECT_EQ(scan->spec.range_high->value, Value::MakeInt4(40));
    EXPECT_FALSE(scan->spec.range_high->inclusive);
    EXPECT_FALSE(scan->spec.is_covering);
  }

  // 4. Equal prefix length tiebreak favors covering secondary index over non-covering
  {
    auto p = env.PlanSql("SELECT score FROM orders WHERE status = 3");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_status_score_desc");
    EXPECT_TRUE(scan->spec.is_covering);
  }

  // 5. Zero-column projection (`SELECT 1`) on secondary index is covering!
  {
    auto p = env.PlanSql("SELECT 1 FROM orders WHERE status = 4");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
    EXPECT_TRUE(scan->projected_col_indices.empty());
    EXPECT_TRUE(scan->spec.is_covering);
  }
}

TEST(M2PlannerExplainTest, PreservesResidualFiltersForNullsNeqNonLeadingAndConflicts) {
  TempPlanEnv env("rocksql_m2_plan_sound_test");

  CreateTableRequest treq;
  treq.table_name = "items";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "a", {TypeId::INT4}, true},
                  {2, "b", {TypeId::INT4}, true},
                  {3, "note", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(env.catalog->CreateTable(treq).ok());
  ASSERT_TRUE(env.catalog
                  ->CreateIndex({"public", "idx_ab", "items", false, false,
                                 {{1, false}, {2, false}}},
                                env.txn_mgr.get())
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

  // 2. Conflicting equalities keep extra equality in residual Filter
  {
    auto p = env.PlanSql("SELECT note FROM items WHERE id = 1 AND id = 2");
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* leaf = FindLeaf(p.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    EXPECT_EQ(scan->spec.eq_prefix_values, (std::vector<Value>{Value::MakeInt4(1)}));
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
    EXPECT_TRUE(scan->spec.eq_prefix_values.empty());
    ASSERT_TRUE(scan->spec.range_low.has_value());
    EXPECT_EQ(scan->spec.range_low->value, Value::MakeInt4(10));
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
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 3}));
  }
}

TEST(M2PlannerExplainTest, PlansUpdateDeleteWithFullColumnsHiddenRowIdAndExplain) {
  TempPlanEnv env("rocksql_m2_plan_dml_test");

  // Explicit PK table
  CreateTableRequest ureq;
  ureq.table_name = "users";
  ureq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "age", {TypeId::INT4}, true},
                  {2, "bio", {TypeId::TEXT}, true}};
  ureq.pk_column_names = {"id"};
  ASSERT_TRUE(env.catalog->CreateTable(ureq).ok());
  ASSERT_TRUE(env.catalog
                  ->CreateIndex({"public", "idx_age", "users", false, false,
                                 {{1, false}}},
                                env.txn_mgr.get())
                  .ok());

  // UPDATE with PK point lookup preserves ALL columns and folds SET RHS
  {
    auto p = env.PlanSql("UPDATE users SET age = 20 + 1, bio = 'hi' WHERE id = 42");
    ASSERT_EQ(p->kind, PhysicalPlanKind::UPDATE);
    auto* upd = static_cast<const PhysicalUpdateNode*>(p.get());
    ASSERT_EQ(upd->assignments.size(), 2u);
    EXPECT_EQ(upd->assignments[0].col_idx, 1u);
    ASSERT_EQ(upd->assignments[0].value->kind, BoundExprKind::CONSTANT);
    EXPECT_EQ(static_cast<const BoundConstantExpr*>(upd->assignments[0].value.get())->value,
              Value::MakeInt4(21));

    ASSERT_EQ(upd->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(upd->children[0].get());
    EXPECT_FALSE(scan->spec.index.has_value());
    EXPECT_TRUE(scan->spec.is_point_lookup);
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
    auto* scan = static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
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
  ASSERT_TRUE(env.catalog->CreateTable(lreq).ok());
  ASSERT_TRUE(env.catalog
                  ->CreateIndex({"public", "idx_tag", "logs", false, false,
                                 {{0, false}}},
                                env.txn_mgr.get())
                  .ok());

  // Secondary index under UPDATE preserves `_rowid` (col 2) as well as all user cols
  {
    auto p = env.PlanSql("UPDATE logs SET msg = 'ok' WHERE tag = 'err'");
    ASSERT_EQ(p->kind, PhysicalPlanKind::UPDATE);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(p->children[0].get());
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

  // PipelineBuilder placeholder 0A000 pending Task 6 and idempotent optimization
  {
    auto txn = env.txn_mgr->Begin();
    auto p_idx = env.PlanSql("SELECT bio FROM users WHERE id = 42");
    auto pipe_idx =
        PipelineBuilder::Build(*p_idx, txn.get(), env.catalog.get());
    EXPECT_FALSE(pipe_idx.ok());
    EXPECT_EQ(pipe_idx.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    auto p_upd = env.PlanSql("UPDATE users SET bio = 'x' WHERE id = 42");
    auto pipe_upd =
        PipelineBuilder::Build(*p_upd, txn.get(), env.catalog.get());
    EXPECT_FALSE(pipe_upd.ok());
    EXPECT_EQ(pipe_upd.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    auto p_del = env.PlanSql("DELETE FROM users WHERE id = 42");
    auto pipe_del =
        PipelineBuilder::Build(*p_del, txn.get(), env.catalog.get());
    EXPECT_FALSE(pipe_del.ok());
    EXPECT_EQ(pipe_del.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
    env.txn_mgr->Abort(txn.get());

    // Idempotent OptimizeLogicalPlan on a plan with IndexScan + residual Filter
    auto stmts =
        Parser::Parse("SELECT id FROM users WHERE age = 20 AND bio = 'hi'")
            .value();
    auto bound = Binder::Bind(*stmts[0], *env.catalog).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical = Planner::OptimizeLogicalPlan(std::move(logical));
    logical = Planner::OptimizeLogicalPlan(std::move(logical));
    auto phys = Planner::CreatePhysicalPlan(*logical).value();
    ASSERT_EQ(phys->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* scan = static_cast<const PhysicalIndexScanNode*>(
        phys->children[0]->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 2}));
    EXPECT_FALSE(scan->spec.is_covering);
  }
}
