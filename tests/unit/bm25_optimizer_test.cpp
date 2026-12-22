// =============================================================================
// tests/unit/bm25_optimizer_test.cpp — Native BM25F 3-Way CBO & Rewrites Tests
// =============================================================================
//
// Verifies physical plan selection and invariants for native BM25 full-text
// search:
//   - Top-K `ORDER BY bm25_score(...) DESC LIMIT K` selects
//     `PhysicalBm25IndexScanNode` (`ordered_by_score = true`, `emit_score_col =
//     true`) and absorbs matching `@@@` / `bm25_match` into `require_match =
//     true`.
//   - Compound `SELECT` expressions wrapping `bm25_score(...)` (e.g.,
//     `ROUND(bm25_score(body, 'q')::numeric, 4)`) substitute the emitted score
//     column slot (`emit_score_col = true`).
//   - Unfiltered `ORDER BY bm25_score(...) DESC LIMIT K` sets `require_match =
//     false` (guaranteeing exact fallback zero-score padding).
//   - Unordered `WHERE body @@@ 'q'` selects `PhysicalBm25IndexScanNode`
//     (`ordered_by_score = false`) with zero-column `COUNT(*)` shrinking.
//   - Ultra-selective B-Tree predicate (`tenant_id = 42` at 0.1%) wins 3-way
//     CBO over `Bm25IndexScan` AND rewrites `bm25_match` to `__bm25_match_tok`
//     when the BM25 index uses a non-`STANDARD` tokenizer (`english`).
//   - `snapshot_read_ts < created_commit_ts`, `enable_indexscan = off`, or
//     `ASC` order rejects `Bm25IndexScan` cleanly.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

const PhysicalPlanNode* FindNodeOfKind(const PhysicalPlanNode* root,
                                       PhysicalPlanKind target) {
  if (root == nullptr) {
    return nullptr;
  }
  if (root->kind == target) {
    return root;
  }
  for (const auto& child : root->children) {
    if (const PhysicalPlanNode* hit = FindNodeOfKind(child.get(), target);
        hit != nullptr) {
      return hit;
    }
  }
  return nullptr;
}

bool PlanContainsScalarFuncName(const PhysicalPlanNode* root,
                                std::string_view func_name) {
  if (root == nullptr) {
    return false;
  }
  bool found = false;
  ForEachPhysicalNodeExpr(
      *root,
      [&](const PhysicalExpr& root_expr) {
        VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& e) {
          if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
            const auto& fn = static_cast<const PhysicalScalarFuncExpr&>(e);
            if (fn.func != nullptr && fn.func->name == func_name) {
              found = true;
            }
          }
        });
      },
      /*include_epq_predicates=*/false);
  if (found) {
    return true;
  }
  for (const auto& c : root->children) {
    if (PlanContainsScalarFuncName(c.get(), func_name)) {
      return true;
    }
  }
  return false;
}

ColumnDef MakeCol(std::string name, LogicalType type, bool nullable) {
  ColumnDef c;
  c.name = std::move(name);
  c.type = type;
  c.nullable = nullable;
  return c;
}

struct Bm25OptTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit Bm25OptTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~Bm25OptTestEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  struct CreatedTable {
    std::shared_ptr<const TableCatalogEntry> table;
    uint64_t bm25_created_commit_ts = 0;
  };

  CreatedTable CreateArticleTable(
      const std::string& table_name,
      TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD) {
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = table_name;
    req.columns = {
        MakeCol("id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("tenant_id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("title", LogicalType{TypeId::TEXT}, /*nullable=*/true),
        MakeCol("body", LogicalType{TypeId::TEXT}, /*nullable=*/true),
    };
    req.pk_column_names = {"id"};

    auto tbl_res =
        test_helpers::TestCreateTable(catalog.get(), txn_mgr.get(), req);
    EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();

    // B-Tree index on `tenant_id` for 3-way CBO competition.
    CreateIndexRequest btree_req;
    btree_req.schema_name = "public";
    btree_req.table_name = table_name;
    btree_req.index_name = table_name + "_tenant_idx";
    btree_req.key_columns = {IndexColumnDef{1, /*is_desc=*/false}};
    btree_req.access_method = IndexAccessMethod::BTREE;
    auto btree_res =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), btree_req);
    EXPECT_TRUE(btree_res.ok()) << btree_res.status().message();

    // Single-column BM25 index on `body`.
    CreateIndexRequest bm25_body;
    bm25_body.schema_name = "public";
    bm25_body.table_name = table_name;
    bm25_body.index_name = table_name + "_body_bm25";
    bm25_body.key_columns = {IndexColumnDef{3, /*is_desc=*/false}};
    bm25_body.access_method = IndexAccessMethod::BM25;
    bm25_body.sidecar_artifact_id = 10;
    Bm25IndexSpec body_spec;
    body_spec.tokenizer = tokenizer;
    body_spec.field_weights = {1.0f};
    bm25_body.am_spec = std::make_shared<Bm25IndexSpec>(std::move(body_spec));
    auto b1 =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), bm25_body);
    EXPECT_TRUE(b1.ok()) << b1.status().message();

    // Multi-column weighted BM25F index on `(title, body)`.
    CreateIndexRequest bm25_multi;
    bm25_multi.schema_name = "public";
    bm25_multi.table_name = table_name;
    bm25_multi.index_name = table_name + "_tb_bm25f";
    bm25_multi.key_columns = {IndexColumnDef{2, /*is_desc=*/false},
                              IndexColumnDef{3, /*is_desc=*/false}};
    bm25_multi.access_method = IndexAccessMethod::BM25;
    bm25_multi.sidecar_artifact_id = 11;
    Bm25IndexSpec multi_spec;
    multi_spec.tokenizer = tokenizer;
    multi_spec.field_weights = {2.0f, 1.0f};
    bm25_multi.am_spec = std::make_shared<Bm25IndexSpec>(std::move(multi_spec));
    auto b2 =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), bm25_multi);
    EXPECT_TRUE(b2.ok()) << b2.status().message();

    auto loaded = catalog->GetTable("public", table_name);
    EXPECT_TRUE(loaded.ok());
    uint64_t bm25_ts = 0;
    for (const auto& idx : loaded.value()->indexes) {
      if (idx.IsBm25()) {
        bm25_ts = std::max(bm25_ts, idx.created_commit_ts);
      }
    }
    return CreatedTable{loaded.value(), bm25_ts};
  }

  void InstallStats(const TableCatalogEntry& table, uint64_t row_count,
                    uint64_t tenant_ndv) {
    TableStats stats;
    stats.table_id = table.table_id;
    stats.row_count = row_count;

    ColumnStats id_cs;
    id_cs.col_id = table.columns[0].col_id;
    id_cs.ndv = row_count;
    stats.column_stats.push_back(id_cs);

    ColumnStats tenant_cs;
    tenant_cs.col_id = table.columns[1].col_id;
    tenant_cs.ndv = tenant_ndv;
    stats.column_stats.push_back(tenant_cs);

    ASSERT_TRUE(catalog->UpdateTableStats(stats).ok());
  }

  std::unique_ptr<PhysicalPlanNode> PlanSql(const std::string& sql,
                                            OptimizerConfig cfg = {},
                                            uint64_t snapshot_ts = 100000) {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], catalog->View());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << logical.status().message();

    OptimizerContext octx;
    octx.catalog = catalog->View();
    octx.config = cfg;
    octx.snapshot_read_ts = snapshot_ts;

    auto optimized =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), octx);
    auto plan = Planner::CreatePhysicalPlan(*optimized, octx);
    EXPECT_TRUE(plan.ok()) << plan.status().message();
    return std::move(plan).value();
  }
};

TEST(Bm25OptimizerTest, TopKCompoundScoreSubstitutionAndRequireMatch) {
  Bm25OptTestEnv env("rocksql_bm25_opt_topk_test");
  auto created = env.CreateArticleTable("articles");
  env.InstallStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/5);

  // 1. Top-K with matching WHERE `@@@`: selects Bm25IndexScan with
  //    `require_match = true` and `emit_score_col = true`.
  {
    auto plan = env.PlanSql(
        "SELECT id, bm25_score(body, 'vector database') AS s "
        "FROM articles WHERE body @@@ 'vector database' "
        "ORDER BY bm25_score(body, 'vector database') DESC LIMIT 10");
    const auto* scan = static_cast<const PhysicalBm25IndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->ordered_by_score);
    EXPECT_TRUE(scan->require_match);
    EXPECT_TRUE(scan->emit_score_col);
    EXPECT_EQ(scan->limit, 10u);
    EXPECT_EQ(scan->residual_filter, nullptr);
  }

  // 2. Compound expression wrapping `bm25_score(...)` (`ROUND(...::numeric, 4)`)
  //    must substitute the emitted score slot without keeping `bm25_score` in
  //    the upper `PhysicalProjectionNode`.
  {
    auto plan = env.PlanSql(
        "SELECT id, ROUND(bm25_score(title, body, 'hybrid rag')::numeric, 4) "
        "FROM articles WHERE bm25_match(title, body, 'hybrid rag') "
        "ORDER BY bm25_score(title, body, 'hybrid rag') DESC LIMIT 5");
    const auto* scan = static_cast<const PhysicalBm25IndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->ordered_by_score);
    EXPECT_TRUE(scan->require_match);
    EXPECT_TRUE(scan->emit_score_col);
    EXPECT_EQ(scan->indexed_col_indices.size(), 2u);
    EXPECT_FALSE(PlanContainsScalarFuncName(plan.get(), "bm25_score"))
        << FormatExplainTree(*plan);
  }

  // 3. Top-K WITHOUT matching `WHERE`: must set `require_match = false` so
  //    non-matching rows can be zero-padded on exact fallback.
  {
    auto plan = env.PlanSql(
        "SELECT id, bm25_score(body, 'rareterm') "
        "FROM articles ORDER BY bm25_score(body, 'rareterm') DESC LIMIT 10");
    const auto* scan = static_cast<const PhysicalBm25IndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->ordered_by_score);
    EXPECT_FALSE(scan->require_match);
  }
}

TEST(Bm25OptimizerTest, UnorderedFilterZeroColCountAndThreeWayCboAndTokenizer) {
  Bm25OptTestEnv env("rocksql_bm25_opt_cbo_test");
  auto created = env.CreateArticleTable("docs_en", TextTokenizerKind::ENGLISH);
  env.InstallStats(*created.table, /*row_count=*/20000, /*tenant_ndv=*/5000);

  // 1. Unordered `COUNT(*) WHERE body @@@ 'running'` uses `Bm25IndexScan` in
  //    unordered filter mode with zero projected columns!
  {
    auto plan =
        env.PlanSql("SELECT COUNT(*) FROM docs_en WHERE body @@@ 'running'");
    const auto* scan = static_cast<const PhysicalBm25IndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_FALSE(scan->ordered_by_score);
    EXPECT_TRUE(scan->require_match);
    EXPECT_TRUE(scan->projected_col_indices.empty());
  }

  // 2. Ultra-selective B-Tree equality (`tenant_id = 42`, NDV=5000 -> 4 rows)
  //    beats `Bm25IndexScan` in 3-way CBO AND rewrites `bm25_match` to
  //    internal `__bm25_match_tok` for `english` tokenizer plan invariance!
  {
    auto plan = env.PlanSql(
        "SELECT id FROM docs_en WHERE tenant_id = 42 AND body @@@ 'running'");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::INDEX_SCAN), nullptr)
        << FormatExplainTree(*plan);
    EXPECT_TRUE(PlanContainsScalarFuncName(plan.get(), "__bm25_match_tok"))
        << FormatExplainTree(*plan);
  }

  // 3. `enable_indexscan = off` falls back to `SeqScan` while STILL rewriting
  //    `bm25_match` -> `__bm25_match_tok` for tokenizer plan invariance.
  {
    OptimizerConfig cfg;
    cfg.toggles.enable_indexscan = false;
    auto plan =
        env.PlanSql("SELECT id FROM docs_en WHERE body @@@ 'running'", cfg);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN),
              nullptr);
    EXPECT_TRUE(PlanContainsScalarFuncName(plan.get(), "__bm25_match_tok"))
        << FormatExplainTree(*plan);
  }

  // 4. Snapshot predating `created_commit_ts` skips the BM25 index cleanly.
  {
    ASSERT_GT(created.bm25_created_commit_ts, 0u);
    auto plan = env.PlanSql(
        "SELECT id FROM docs_en WHERE bm25_match(title, body, 'running') "
        "ORDER BY bm25_score(title, body, 'running') DESC LIMIT 5",
        OptimizerConfig{}, /*snapshot_ts=*/created.bm25_created_commit_ts - 1u);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // 5. `ORDER BY bm25_score(...) ASC LIMIT 5` must NOT use Bm25IndexScan.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM docs_en ORDER BY bm25_score(body, 'running') ASC "
        "LIMIT 5");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // 6. Residual `WHERE bm25_score(...) > 0.5` declines `Bm25IndexScan` so
  //    filtering and projection never mix standalone and corpus-IDF scores.
  {
    auto plan = env.PlanSql(
        "SELECT id, bm25_score(body, 'running') AS s FROM docs_en "
        "WHERE bm25_score(body, 'running') > 0.5 "
        "ORDER BY bm25_score(body, 'running') DESC LIMIT 5");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::BM25_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }
}

}  // namespace
