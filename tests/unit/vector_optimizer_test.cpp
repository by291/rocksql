// =============================================================================
// Unit tests for Native Vector Search 3-Way CBO Path Selection:
//   - Unfiltered & broad-filter Top-K selects `PhysicalVectorIndexScanNode`
//     (eliminating redundant SIMD recomputation via `emit_distance_col`).
//   - Highly selective indexed scalar filter (`0.1%`) selects `B-Tree + TopN`.
//   - Tiny table, mismatched distance metric, `DESC` order, `enable_indexscan
//     = off`, or `snapshot_read_ts < created_commit_ts` selects `SeqScan + TopN`.
//   - `col_is_not_null` accurately reflects schema `NOT NULL` vs null-rejecting
//     `WHERE` predicates (`emb IS NOT NULL`).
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
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

// Recursively locates the first node of kind `target` in a physical plan tree.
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

ColumnDef MakeCol(std::string name, LogicalType type, bool nullable) {
  ColumnDef c;
  c.name = std::move(name);
  c.type = type;
  c.nullable = nullable;
  return c;
}

struct VectorOptTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit VectorOptTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~VectorOptTestEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  struct CreatedTable {
    std::shared_ptr<const TableCatalogEntry> table;
    uint64_t hnsw_created_commit_ts = 0;
  };

  CreatedTable CreateDocTable(const std::string& table_name,
                              bool emb_nullable) {
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = table_name;
    req.columns = {
        MakeCol("id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("tenant_id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("category", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("emb", LogicalType::Vector(128), emb_nullable),
    };
    req.pk_column_names = {"id"};

    auto tbl_res =
        test_helpers::TestCreateTable(catalog.get(), txn_mgr.get(), req);
    EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();

    // Secondary B-Tree index on `tenant_id`.
    CreateIndexRequest btree_req;
    btree_req.schema_name = "public";
    btree_req.table_name = table_name;
    btree_req.index_name = table_name + "_tenant_idx";
    btree_req.key_columns = {IndexColumnDef{1, /*is_desc=*/false}};
    btree_req.access_method = IndexAccessMethod::BTREE;
    auto btree_res =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), btree_req);
    EXPECT_TRUE(btree_res.ok()) << btree_res.status().message();

    // HNSW cosine index on `emb`.
    CreateIndexRequest hnsw_req;
    hnsw_req.schema_name = "public";
    hnsw_req.table_name = table_name;
    hnsw_req.index_name = table_name + "_emb_hnsw";
    hnsw_req.key_columns = {IndexColumnDef{3, /*is_desc=*/false}};
    hnsw_req.access_method = IndexAccessMethod::HNSW;
    hnsw_req.sidecar_artifact_id = 1;
    hnsw_req.am_spec = std::make_shared<HnswIndexSpec>(
        VectorDistanceMetric::COSINE, /*m=*/16, /*ef_construction=*/64);
    auto hnsw_res =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), hnsw_req);
    EXPECT_TRUE(hnsw_res.ok()) << hnsw_res.status().message();

    auto refreshed = catalog->GetTableById(tbl_res.value()->table_id).value();
    uint64_t created_ts = 0;
    for (const auto& idx : refreshed->indexes) {
      if (idx.IsHnsw()) {
        created_ts = idx.created_commit_ts;
      }
    }
    return CreatedTable{std::move(refreshed), created_ts};
  }

  void SeedStats(const TableCatalogEntry& tbl, uint64_t row_count,
                 uint64_t tenant_ndv, uint64_t category_ndv) {
    TableStats stats;
    stats.table_id = tbl.table_id;
    stats.row_count = row_count;

    ColumnStats tenant_cs;
    tenant_cs.col_id = tbl.columns[1].col_id;
    tenant_cs.ndv = tenant_ndv;
    tenant_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(tenant_cs));

    ColumnStats cat_cs;
    cat_cs.col_id = tbl.columns[2].col_id;
    cat_cs.ndv = category_ndv;
    cat_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(cat_cs));

    ASSERT_TRUE(catalog->UpdateTableStats(stats).ok());
  }

  std::unique_ptr<PhysicalPlanNode> PlanSql(
      const std::string& sql, const OptimizerConfig& opt_cfg = {},
      uint64_t snapshot_read_ts = 1000) const {
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    auto bound = Binder::Bind(*stmts.value()[0], catalog->View());
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();

    OptimizerContext octx;
    octx.catalog = catalog->View();
    octx.config = opt_cfg;
    octx.snapshot_read_ts = snapshot_read_ts;

    auto optimized =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), octx);
    auto physical = Planner::CreatePhysicalPlan(*optimized, octx);
    EXPECT_TRUE(physical.ok()) << sql << ": " << physical.status().message();
    return std::move(physical).value();
  }
};

std::string MakeUnitVectorLiteral(uint16_t dim) {
  std::string s = "'[1";
  for (uint16_t i = 1; i < dim; ++i) {
    s += ",0";
  }
  s += "]'::vector";
  return s;
}

TEST(VectorOptimizerTest, UnfilteredAndBroadFilterSelectHnswWithDistanceReuse) {
  VectorOptTestEnv env("rocksql_vec_opt_broad");
  auto created = env.CreateDocTable("docs", /*emb_nullable=*/false);
  env.SeedStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*category_ndv=*/5);

  const std::string qvec = MakeUnitVectorLiteral(128);

  // 1. Unfiltered Top-K without distance in SELECT.
  {
    auto plan = env.PlanSql("SELECT id FROM docs ORDER BY emb <=> " + qvec +
                            " LIMIT 10");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->kind, PhysicalPlanKind::VECTOR_INDEX_SCAN)
        << FormatExplainTree(*plan);
    const auto& vscan = static_cast<const PhysicalVectorIndexScanNode&>(*plan);
    EXPECT_EQ(vscan.metric, VectorDistanceMetric::COSINE);
    EXPECT_EQ(vscan.dim, 128);
    EXPECT_EQ(vscan.limit, 10U);
    EXPECT_EQ(vscan.offset, 0U);
    EXPECT_FALSE(vscan.emit_distance_col);
    EXPECT_TRUE(vscan.col_is_not_null);
    EXPECT_EQ(vscan.residual_filter, nullptr);
  }

  // 2. Unfiltered Top-K WITH distance in SELECT + OFFSET -> emits distance
  // directly on `PhysicalVectorIndexScanNode` with zero redundant SIMD work.
  {
    auto plan =
        env.PlanSql("SELECT id, emb <=> " + qvec +
                    " AS dist FROM docs ORDER BY dist LIMIT 5 OFFSET 3");
    ASSERT_NE(plan, nullptr);
    const auto* node =
        FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN);
    ASSERT_NE(node, nullptr) << FormatExplainTree(*plan);
    const auto& vscan = static_cast<const PhysicalVectorIndexScanNode&>(*node);
    EXPECT_EQ(vscan.limit, 5U);
    EXPECT_EQ(vscan.offset, 3U);
    EXPECT_TRUE(vscan.emit_distance_col);
  }

  // 3. Broad filter (`category = 1` -> 20% selectivity = 2000 rows) selects
  // HNSW with pushed `residual_filter`.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM docs WHERE category = 1 "
        "ORDER BY emb <=> " +
        qvec + " LIMIT 10");
    ASSERT_NE(plan, nullptr);
    const auto* node =
        FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN);
    ASSERT_NE(node, nullptr) << FormatExplainTree(*plan);
    const auto& vscan = static_cast<const PhysicalVectorIndexScanNode&>(*node);
    EXPECT_NE(vscan.residual_filter, nullptr);
    EXPECT_NEAR(vscan.filter_selectivity, 0.20, 0.05);
  }
}

TEST(VectorOptimizerTest, SelectiveBtreeFilterBeatsHnswInThreeWayCbo) {
  VectorOptTestEnv env("rocksql_vec_opt_btree");
  auto created = env.CreateDocTable("docs", /*emb_nullable=*/false);
  // 10,000 rows, 1,000 tenants -> `tenant_id = 42` matches ~10 rows (0.1%).
  env.SeedStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*category_ndv=*/5);

  const std::string qvec = MakeUnitVectorLiteral(128);
  auto plan = env.PlanSql(
      "SELECT id FROM docs WHERE tenant_id = 42 "
      "ORDER BY emb <=> " +
      qvec + " LIMIT 10");
  ASSERT_NE(plan, nullptr);

  // Highly selective indexed filter MUST choose `IndexScan + TopN`, NOT HNSW!
  EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
            nullptr)
      << FormatExplainTree(*plan);
  EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::INDEX_SCAN), nullptr)
      << FormatExplainTree(*plan);
  EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::TOP_N), nullptr)
      << FormatExplainTree(*plan);
}

TEST(VectorOptimizerTest, TinyTableMismatchedMetricAndMvccGateSkipHnsw) {
  VectorOptTestEnv env("rocksql_vec_opt_guards");
  const std::string qvec = MakeUnitVectorLiteral(128);

  // 1. Tiny table (15 rows) -> SeqScan + TopN beats HNSW startup/random verify.
  auto tiny = env.CreateDocTable("tiny_docs", /*emb_nullable=*/false);
  env.SeedStats(*tiny.table, /*row_count=*/15, /*tenant_ndv=*/5,
                /*category_ndv=*/3);
  {
    auto plan = env.PlanSql("SELECT id FROM tiny_docs ORDER BY emb <=> " +
                            qvec + " LIMIT 5");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::SEQ_SCAN), nullptr)
        << FormatExplainTree(*plan);
  }

  // 2. Large table with COSINE index queried with L2 (`<->`) -> skips HNSW.
  auto big = env.CreateDocTable("big_docs", /*emb_nullable=*/false);
  env.SeedStats(*big.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*category_ndv=*/5);
  ASSERT_GT(big.hnsw_created_commit_ts, 0U);
  {
    auto plan = env.PlanSql("SELECT id FROM big_docs ORDER BY emb <-> " + qvec +
                            " LIMIT 10");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // 3. DESC order -> skips HNSW.
  {
    auto plan = env.PlanSql("SELECT id FROM big_docs ORDER BY emb <=> " + qvec +
                            " DESC LIMIT 10");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // 4. Older MVCC snapshot (`snapshot_read_ts < created_commit_ts`)
  // MUST NOT pick HNSW; `snapshot_read_ts >= created_commit_ts` picks HNSW.
  {
    auto old_plan = env.PlanSql(
        "SELECT id FROM big_docs ORDER BY emb <=> " + qvec + " LIMIT 10", {},
        big.hnsw_created_commit_ts - 1);
    EXPECT_EQ(
        FindNodeOfKind(old_plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
        nullptr)
        << FormatExplainTree(*old_plan);

    auto cur_plan = env.PlanSql(
        "SELECT id FROM big_docs ORDER BY emb <=> " + qvec + " LIMIT 10", {},
        big.hnsw_created_commit_ts);
    EXPECT_NE(
        FindNodeOfKind(cur_plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
        nullptr)
        << FormatExplainTree(*cur_plan);
  }

  // 5. `enable_indexscan = false` forces exact scan.
  {
    OptimizerConfig cfg;
    cfg.toggles.enable_indexscan = false;
    auto plan = env.PlanSql(
        "SELECT id FROM big_docs ORDER BY emb <=> " + qvec + " LIMIT 10", cfg,
        big.hnsw_created_commit_ts + 10);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }
}

TEST(VectorOptimizerTest, NullableColumnAnalysisTracksSchemaAndNullRejection) {
  VectorOptTestEnv env("rocksql_vec_opt_nullable");
  auto created = env.CreateDocTable("nullable_docs", /*emb_nullable=*/true);
  env.SeedStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*category_ndv=*/5);

  const std::string qvec = MakeUnitVectorLiteral(128);

  // Without `IS NOT NULL`, `col_is_not_null` MUST be false so runtime guards
  // against dropping NULL-vector rows when fewer than `limit` non-NULLs match.
  {
    auto plan = env.PlanSql("SELECT id FROM nullable_docs ORDER BY emb <=> " +
                            qvec + " LIMIT 10");
    const auto* node =
        FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN);
    ASSERT_NE(node, nullptr) << FormatExplainTree(*plan);
    EXPECT_FALSE(
        static_cast<const PhysicalVectorIndexScanNode*>(node)->col_is_not_null);
  }

  // With `WHERE emb IS NOT NULL`, `col_is_not_null` MUST be true.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM nullable_docs "
        "WHERE emb IS NOT NULL ORDER BY emb <=> " +
        qvec + " LIMIT 10");
    const auto* node =
        FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN);
    ASSERT_NE(node, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(
        static_cast<const PhysicalVectorIndexScanNode*>(node)->col_is_not_null);
  }

  // `NULLS FIRST` on a nullable column without null-rejection MUST skip HNSW.
  {
    auto plan = env.PlanSql("SELECT id FROM nullable_docs ORDER BY emb <=> " +
                            qvec + " ASC NULLS FIRST LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::VECTOR_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }
}

}  // namespace
