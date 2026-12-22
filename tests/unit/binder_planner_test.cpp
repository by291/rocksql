// Unit tests for RockSQL Binder and Logical/Physical Planner:
//   - Name & alias resolution, * expansion (excluding hidden _rowid)
//   - Implicit numeric promotions, string literal coercion, and INSERT alignment
//   - PG SQLSTATE semantic error checks (42P01, 42703, 42883, 42601, 0A000)
//   - Safe constant folding (preserving runtime overflow/div-zero/cast errors)
//   - Top-down column pruning & BoundColumnRefExpr::col_idx remapping
//   - 1:1 LogicalPlan -> PhysicalPlan lowering (SeqScan, Values, Filter,
//     Projection, Insert)

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"

using namespace rocksql;

namespace {

// Helper to create an isolated temp directory, open RocksEngine + Catalog.
struct TempCatalogEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<Catalog> catalog;

  explicit TempCatalogEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~TempCatalogEnv() {
    catalog.reset();
    engine.reset();
    std::filesystem::remove_all(dir);
  }
};

}  // namespace

TEST(BinderPlannerTest, BindsCoercesAndPrunesColumns) {
  TempCatalogEnv env("rocksql_bp_test");

  CreateTableRequest req;
  req.table_name = "items";
  req.columns = {{0, "id", {TypeId::INT4}, false},
                 {1, "price", {TypeId::FLOAT8}, true},
                 {2, "note", {TypeId::TEXT}, true}};
  req.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), req)
          .ok());

  // Mixed INT4 + FLOAT8 inserts implicit cast; column 'note' and 'price'
  // should be pruned from Scan.
  auto stmts =
      Parser::Parse("SELECT id + 1.5 AS adjusted FROM items WHERE id = 1 + 2")
          .value();
  auto bound = Binder::Bind(*stmts[0], env.catalog->View());
  ASSERT_TRUE(bound.ok()) << bound.status().message();
  ASSERT_EQ(bound.value()->kind, BoundStmtKind::SELECT);

  auto* sel = static_cast<const BoundSelect*>(bound.value().get());
  ASSERT_EQ(sel->select_list.size(), 1u);
  EXPECT_EQ(sel->select_list[0].name, "adjusted");
  EXPECT_EQ(sel->select_list[0].expr->return_type, LogicalType{TypeId::FLOAT8});
  ASSERT_EQ(sel->select_list[0].expr->kind, BoundExprKind::BINARY);
  auto* add_expr =
      static_cast<const BoundBinaryExpr*>(sel->select_list[0].expr.get());
  EXPECT_EQ(add_expr->left->kind, BoundExprKind::CAST);
  EXPECT_EQ(add_expr->left->return_type, LogicalType{TypeId::FLOAT8});

  auto logical = Planner::CreateLogicalPlan(*bound.value()).value();
  logical =
      Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
  auto physical = Planner::CreatePhysicalPlan(*logical, OptimizerContext{});
  ASSERT_TRUE(physical.ok()) << physical.status().message();

  // Verify constant folding (1 + 2 -> 3) AND PK point-lookup IndexScan
  // elimination of the redundant Filter.
  ASSERT_EQ(physical.value()->kind, PhysicalPlanKind::PROJECTION);
  ASSERT_EQ(physical.value()->children.size(), 1u);
  ASSERT_EQ(physical.value()->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
  auto* idx_scan = static_cast<const PhysicalIndexScanNode*>(
      physical.value()->children[0].get());
  EXPECT_FALSE(idx_scan->spec.index.has_value());
  EXPECT_TRUE(idx_scan->spec.AllPointLookups());
  EXPECT_FALSE(idx_scan->spec.is_covering);
  ASSERT_EQ(idx_scan->spec.ranges.size(), 1u);
  ASSERT_EQ(idx_scan->spec.ranges[0].eq_prefix_exprs.size(), 1u);
  ASSERT_EQ(idx_scan->spec.ranges[0].eq_prefix_exprs[0]->kind,
            PhysicalExprKind::CONSTANT);
  EXPECT_EQ(static_cast<const PhysicalConstantExpr&>(
                *idx_scan->spec.ranges[0].eq_prefix_exprs[0])
                .value,
            Value::MakeInt4(3));
  EXPECT_EQ(idx_scan->projected_col_indices, (std::vector<uint32_t>{0}));
  ASSERT_EQ(idx_scan->schema.size(), 1u);
  EXPECT_EQ(idx_scan->schema[0].name, "id");

  // Unindexed column filter preserves Projection -> Filter -> SeqScan with
  // constant folding (1.0 + 2.0 -> 3.0) and column pruning (cols={0, 1}).
  {
    auto seq_stmts =
        Parser::Parse(
            "SELECT id + 1.5 AS adjusted FROM items WHERE price = 1.0 + 2.0")
            .value();
    auto seq_bound = Binder::Bind(*seq_stmts[0], env.catalog->View());
    ASSERT_TRUE(seq_bound.ok()) << seq_bound.status().message();
    auto seq_logical = Planner::CreateLogicalPlan(*seq_bound.value()).value();
    seq_logical = Planner::OptimizeLogicalPlan(std::move(seq_logical),
                                               OptimizerContext{});
    auto seq_phys =
        Planner::CreatePhysicalPlan(*seq_logical, OptimizerContext{});
    ASSERT_TRUE(seq_phys.ok()) << seq_phys.status().message();

    ASSERT_EQ(seq_phys.value()->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(seq_phys.value()->children.size(), 1u);
    ASSERT_EQ(seq_phys.value()->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* filter = static_cast<const PhysicalFilterNode*>(
        seq_phys.value()->children[0].get());
    ASSERT_EQ(filter->predicate->kind, PhysicalExprKind::BINARY);
    auto* eq = static_cast<const PhysicalBinaryExpr*>(filter->predicate.get());
    ASSERT_EQ(eq->right->kind, PhysicalExprKind::CONSTANT);
    EXPECT_EQ(static_cast<const PhysicalConstantExpr*>(eq->right.get())->value,
              Value::MakeFloat8(3.0));

    const PhysicalPlanNode* cur = seq_phys.value().get();
    while (!cur->children.empty()) {
      cur = cur->children[0].get();
    }
    ASSERT_EQ(cur->kind, PhysicalPlanKind::SEQ_SCAN);
    auto* scan = static_cast<const PhysicalSeqScanNode*>(cur);
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0, 1}));
    ASSERT_EQ(scan->schema.size(), 2u);
    EXPECT_EQ(scan->schema[0].name, "id");
    EXPECT_EQ(scan->schema[1].name, "price");
  }

  // Unknown column returns 42703.
  auto bad = Parser::Parse("SELECT nope FROM items").value();
  auto bad_bind = Binder::Bind(*bad[0], env.catalog->View());
  EXPECT_FALSE(bad_bind.ok());
  EXPECT_EQ(bad_bind.status().sql_state(), SqlState::UNDEFINED_COLUMN);
}

TEST(BinderPlannerTest, StarExpansionExcludesHiddenRowIdAndResolvesAliases) {
  TempCatalogEnv env("rocksql_bp_star_test");

  // Table without explicit PK -> Catalog synthesizes hidden _rowid at index 2.
  CreateTableRequest req;
  req.table_name = "logs";
  req.columns = {{0, "a", {TypeId::INT4}, true},
                 {1, "b", {TypeId::TEXT}, true}};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), req)
          .ok());

  auto stmts =
      Parser::Parse(
          "SELECT *, l.*, l.b AS msg FROM public.logs AS l WHERE l.a > 0")
          .value();
  auto bound = Binder::Bind(*stmts[0], env.catalog->View());
  ASSERT_TRUE(bound.ok()) << bound.status().message();
  auto* sel = static_cast<const BoundSelect*>(bound.value().get());

  // * expands to (a, b), l.* expands to (a, b), plus l.b AS msg => 5 columns;
  // hidden _rowid must NOT be included.
  ASSERT_EQ(sel->select_list.size(), 5u);
  EXPECT_EQ(sel->select_list[0].name, "a");
  EXPECT_EQ(sel->select_list[1].name, "b");
  EXPECT_EQ(sel->select_list[2].name, "a");
  EXPECT_EQ(sel->select_list[3].name, "b");
  EXPECT_EQ(sel->select_list[4].name, "msg");

  // Hidden _rowid is not user-addressable.
  auto hidden_ref = Parser::Parse("SELECT _rowid FROM logs").value();
  auto hidden_bind = Binder::Bind(*hidden_ref[0], env.catalog->View());
  EXPECT_FALSE(hidden_bind.ok());
  EXPECT_EQ(hidden_bind.status().sql_state(), SqlState::UNDEFINED_COLUMN);

  // Table alias hides original table name and forbids schema-qualified alias.
  const char* bad_alias_queries[] = {
      "SELECT logs.a FROM logs AS l",
      "SELECT public.l.a FROM logs AS l",
      "SELECT other.* FROM logs AS l",
  };
  for (const char* sql : bad_alias_queries) {
    auto p = Parser::Parse(sql).value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_TABLE) << sql;
  }

  // SELECT * without FROM -> 42601; column ref without FROM -> 42703;
  // missing FROM table -> 42P01.
  auto star_no_from = Parser::Parse("SELECT *").value();
  EXPECT_EQ(
      Binder::Bind(*star_no_from[0], env.catalog->View()).status().sql_state(),
      SqlState::SYNTAX_ERROR);

  auto col_no_from = Parser::Parse("SELECT x").value();
  EXPECT_EQ(
      Binder::Bind(*col_no_from[0], env.catalog->View()).status().sql_state(),
      SqlState::UNDEFINED_COLUMN);

  auto missing_tbl = Parser::Parse("SELECT 1 FROM ghost").value();
  EXPECT_EQ(
      Binder::Bind(*missing_tbl[0], env.catalog->View()).status().sql_state(),
      SqlState::UNDEFINED_TABLE);
}

TEST(BinderPlannerTest, TypeCoercionAndSemanticErrors) {
  TempCatalogEnv env("rocksql_bp_types_test");

  CreateTableRequest req;
  req.table_name = "t";
  req.columns = {{0, "i4", {TypeId::INT4}, true},
                 {1, "i8", {TypeId::INT8}, true},
                 {2, "f8", {TypeId::FLOAT8}, true},
                 {3, "b", {TypeId::BOOLEAN}, true},
                 {4, "s", {TypeId::TEXT}, true}};
  req.pk_column_names = {"i4"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), req)
          .ok());

  // Valid promotions, NULL comparisons, string-literal unknown coercion, casts.
  auto ok_stmts =
      Parser::Parse(
          "SELECT i4 + i8, i8 * f8, i4 = '42', 't' = b, NULL = NULL, "
          "       i4 IS NULL, f8::INT4, s::INT8 "
          "FROM t WHERE NULL AND (i4 = 1 OR NOT b)")
          .value();
  auto ok_bound = Binder::Bind(*ok_stmts[0], env.catalog->View());
  ASSERT_TRUE(ok_bound.ok()) << ok_bound.status().message();
  auto* sel = static_cast<const BoundSelect*>(ok_bound.value().get());
  ASSERT_EQ(sel->select_list.size(), 8u);
  EXPECT_EQ(sel->select_list[0].expr->return_type, LogicalType{TypeId::INT8});
  EXPECT_EQ(sel->select_list[1].expr->return_type, LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(sel->select_list[2].expr->return_type,
            LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(sel->select_list[3].expr->return_type,
            LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(sel->select_list[4].expr->return_type,
            LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(sel->select_list[5].expr->return_type,
            LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(sel->select_list[6].expr->return_type, LogicalType{TypeId::INT4});
  EXPECT_EQ(sel->select_list[7].expr->return_type, LogicalType{TypeId::INT8});

  // Type / operator mismatches -> 42883 (UNDEFINED_FUNCTION).
  const char* type_err_queries[] = {
      "SELECT i4 + s FROM t",      "SELECT 1 + 'abc'",
      "SELECT b + 1 FROM t",       "SELECT -s FROM t",
      "SELECT +b FROM t",          "SELECT f8 % 2 FROM t",
      "SELECT i4 = s FROM t",      "SELECT i4 < b FROM t",
      "SELECT i4 FROM t WHERE i4", "SELECT i4 FROM t WHERE s",
      "SELECT i4 FROM t WHERE 1",  "SELECT i4 FROM t WHERE i4 AND b",
      "SELECT NOT i4 FROM t",
  };
  for (const char* sql : type_err_queries) {
    auto p = Parser::Parse(sql).value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_FUNCTION) << sql;
  }

  // Unsupported explicit cast (FLOAT8 -> BOOLEAN) -> 0A000.
  auto bad_cast = Parser::Parse("SELECT f8::BOOLEAN FROM t").value();
  auto bad_cast_res = Binder::Bind(*bad_cast[0], env.catalog->View());
  EXPECT_FALSE(bad_cast_res.ok());
  EXPECT_EQ(bad_cast_res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
}

TEST(BinderPlannerTest, InsertCoercionColumnAlignmentAndValidation) {
  TempCatalogEnv env("rocksql_bp_insert_test");

  CreateTableRequest req;
  req.table_name = "items";
  req.columns = {{0, "id", {TypeId::INT4}, false},
                 {1, "price", {TypeId::FLOAT8}, true},
                 {2, "note", {TypeId::TEXT}, true}};
  req.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), req)
          .ok());

  // Partial column list in reordered order: (note, id) omits 'price'.
  // Coercion converts '7'::INT8 or INT4->TEXT if needed; omitted 'price' gets
  // typed NULL(FLOAT8).
  auto stmts =
      Parser::Parse(
          "INSERT INTO items (note, id) VALUES ('alpha', 1 + 2), (42, 4)")
          .value();
  auto bound = Binder::Bind(*stmts[0], env.catalog->View());
  ASSERT_TRUE(bound.ok()) << bound.status().message();
  ASSERT_EQ(bound.value()->kind, BoundStmtKind::INSERT);

  auto logical = Planner::CreateLogicalPlan(*bound.value()).value();
  logical =
      Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
  auto physical = Planner::CreatePhysicalPlan(*logical, OptimizerContext{});
  ASSERT_TRUE(physical.ok()) << physical.status().message();

  ASSERT_EQ(physical.value()->kind, PhysicalPlanKind::INSERT);
  ASSERT_EQ(physical.value()->children.size(), 1u);
  ASSERT_EQ(physical.value()->children[0]->kind, PhysicalPlanKind::VALUES);

  auto* vals = static_cast<const PhysicalValuesNode*>(
      physical.value()->children[0].get());
  ASSERT_EQ(vals->schema.size(), 3u);
  ASSERT_EQ(vals->rows.size(), 2u);

  // Row 0: id = folded 3, price = NULL(FLOAT8), note = 'alpha'
  ASSERT_EQ(vals->rows[0][0]->kind, PhysicalExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const PhysicalConstantExpr*>(vals->rows[0][0].get())->value,
      Value::MakeInt4(3));
  ASSERT_EQ(vals->rows[0][1]->kind, PhysicalExprKind::CONSTANT);
  EXPECT_TRUE(static_cast<const PhysicalConstantExpr*>(vals->rows[0][1].get())
                  ->value.IsNull());
  EXPECT_EQ(vals->rows[0][1]->return_type, LogicalType{TypeId::FLOAT8});
  ASSERT_EQ(vals->rows[0][2]->kind, PhysicalExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const PhysicalConstantExpr*>(vals->rows[0][2].get())->value,
      Value::MakeText("alpha"));

  // Row 1: INT4(42) assigned to TEXT column 'note' -> folded to TEXT("42")
  ASSERT_EQ(vals->rows[1][2]->kind, PhysicalExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const PhysicalConstantExpr*>(vals->rows[1][2].get())->value,
      Value::MakeText("42"));

  // Error cases for INSERT.
  auto bad_count = Parser::Parse("INSERT INTO items VALUES (1, 2.0)").value();
  EXPECT_EQ(
      Binder::Bind(*bad_count[0], env.catalog->View()).status().sql_state(),
      SqlState::SYNTAX_ERROR);

  auto bad_count2 =
      Parser::Parse("INSERT INTO items (id) VALUES (1, 2)").value();
  EXPECT_EQ(
      Binder::Bind(*bad_count2[0], env.catalog->View()).status().sql_state(),
      SqlState::SYNTAX_ERROR);

  auto dup_col =
      Parser::Parse("INSERT INTO items (id, id) VALUES (1, 2)").value();
  EXPECT_EQ(Binder::Bind(*dup_col[0], env.catalog->View()).status().sql_state(),
            SqlState::SYNTAX_ERROR);

  auto bad_col = Parser::Parse("INSERT INTO items (nope) VALUES (1)").value();
  EXPECT_EQ(Binder::Bind(*bad_col[0], env.catalog->View()).status().sql_state(),
            SqlState::UNDEFINED_COLUMN);

  auto col_in_vals =
      Parser::Parse("INSERT INTO items VALUES (id, 1.0, 'a')").value();
  EXPECT_EQ(
      Binder::Bind(*col_in_vals[0], env.catalog->View()).status().sql_state(),
      SqlState::UNDEFINED_COLUMN);

  auto bad_tbl = Parser::Parse("INSERT INTO ghost VALUES (1)").value();
  EXPECT_EQ(Binder::Bind(*bad_tbl[0], env.catalog->View()).status().sql_state(),
            SqlState::UNDEFINED_TABLE);
}

TEST(BinderPlannerTest, ConstantFoldingSafetyAndColumnPruningRemapping) {
  TempCatalogEnv env("rocksql_bp_opt_test");

  CreateTableRequest req;
  req.table_name = "items";
  req.columns = {{0, "id", {TypeId::INT4}, false},
                 {1, "price", {TypeId::FLOAT8}, true},
                 {2, "note", {TypeId::TEXT}, true}};
  req.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), req)
          .ok());

  // 1. Non-contiguous column pruning & index remapping:
  //    'id' (col 0) is unused; 'price' (col 1) -> 0, 'note' (col 2) -> 1.
  {
    auto stmts =
        Parser::Parse("SELECT note FROM items WHERE price > 10.0").value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    ASSERT_EQ(physical->kind, PhysicalPlanKind::PROJECTION);
    auto* proj = static_cast<const PhysicalProjectionNode*>(physical.get());
    ASSERT_EQ(proj->expressions.size(), 1u);
    ASSERT_EQ(proj->expressions[0]->kind, PhysicalExprKind::COLUMN_REF);
    EXPECT_EQ(
        static_cast<const PhysicalColumnRefExpr*>(proj->expressions[0].get())
            ->col_idx,
        1u);

    ASSERT_EQ(proj->children.size(), 1u);
    ASSERT_EQ(proj->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* filter =
        static_cast<const PhysicalFilterNode*>(proj->children[0].get());
    ASSERT_EQ(filter->predicate->kind, PhysicalExprKind::BINARY);
    auto* cmp = static_cast<const PhysicalBinaryExpr*>(filter->predicate.get());
    ASSERT_EQ(cmp->left->kind, PhysicalExprKind::COLUMN_REF);
    EXPECT_EQ(
        static_cast<const PhysicalColumnRefExpr*>(cmp->left.get())->col_idx,
        0u);

    ASSERT_EQ(filter->children.size(), 1u);
    ASSERT_EQ(filter->children[0]->kind, PhysicalPlanKind::SEQ_SCAN);
    auto* scan =
        static_cast<const PhysicalSeqScanNode*>(filter->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{1u, 2u}));
    ASSERT_EQ(scan->schema.size(), 2u);
    EXPECT_EQ(scan->schema[0].name, "price");
    EXPECT_EQ(scan->schema[1].name, "note");
  }

  // 2. Zero-column pruning: SELECT 1 FROM items -> projected_col_indices empty.
  {
    auto stmts = Parser::Parse("SELECT 1 + 2 FROM items").value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    const PhysicalPlanNode* cur = physical.get();
    while (!cur->children.empty()) {
      cur = cur->children[0].get();
    }
    ASSERT_EQ(cur->kind, PhysicalPlanKind::SEQ_SCAN);
    auto* scan = static_cast<const PhysicalSeqScanNode*>(cur);
    EXPECT_TRUE(scan->projected_col_indices.empty());
    EXPECT_TRUE(scan->schema.empty());
  }

  // 3. SELECT without FROM -> Values -> [Filter] -> Projection.
  {
    auto stmts =
        Parser::Parse("SELECT 10 + 20 AS thirty WHERE NOT FALSE AND TRUE")
            .value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    ASSERT_EQ(physical->kind, PhysicalPlanKind::PROJECTION);
    auto* proj = static_cast<const PhysicalProjectionNode*>(physical.get());
    ASSERT_EQ(proj->expressions[0]->kind, PhysicalExprKind::CONSTANT);
    EXPECT_EQ(
        static_cast<const PhysicalConstantExpr*>(proj->expressions[0].get())
            ->value,
        Value::MakeInt4(30));

    ASSERT_EQ(proj->children[0]->kind, PhysicalPlanKind::FILTER);
    auto* filter =
        static_cast<const PhysicalFilterNode*>(proj->children[0].get());
    ASSERT_EQ(filter->predicate->kind, PhysicalExprKind::CONSTANT);
    EXPECT_EQ(static_cast<const PhysicalConstantExpr*>(filter->predicate.get())
                  ->value,
              Value::MakeBool(true));

    ASSERT_EQ(filter->children[0]->kind, PhysicalPlanKind::VALUES);
    auto* vals =
        static_cast<const PhysicalValuesNode*>(filter->children[0].get());
    EXPECT_TRUE(vals->schema.empty());
    EXPECT_EQ(vals->rows.size(), 1u);
  }

  // 4. Constant folding must NOT swallow runtime errors (overflow, div-zero,
  //    bad cast); they remain unfolded so ExpressionExecutor reports 22003/22012/22P02.
  //    Also verify safe edge cases: 1 / NULL -> NULL, -(-2147483648) -> INT8(2147483648),
  //    while -((-2147483648)::INT4) and -((-9223372036854775808)::INT8) stay UNFOLDED (22003).
  {
    auto stmts =
        Parser::Parse(
            "SELECT 2147483647 + 1, 1 / 0, 1.0 / 0.0, -((-2147483648)::INT4), "
            "       -((-9223372036854775808)::INT8), 'not_an_int'::INT4, "
            "999999999999::INT4, "
            "       1 / NULL, -(-2147483648)")
            .value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    auto* proj = static_cast<const PhysicalProjectionNode*>(physical.get());
    ASSERT_EQ(proj->expressions.size(), 9u);
    EXPECT_EQ(proj->expressions[0]->kind, PhysicalExprKind::BINARY);
    EXPECT_EQ(proj->expressions[1]->kind, PhysicalExprKind::BINARY);
    EXPECT_EQ(proj->expressions[2]->kind, PhysicalExprKind::BINARY);
    EXPECT_EQ(proj->expressions[3]->kind, PhysicalExprKind::UNARY);
    EXPECT_EQ(proj->expressions[4]->kind, PhysicalExprKind::UNARY);
    EXPECT_EQ(proj->expressions[5]->kind, PhysicalExprKind::CAST);
    EXPECT_EQ(proj->expressions[6]->kind, PhysicalExprKind::CAST);
    ASSERT_EQ(proj->expressions[7]->kind, PhysicalExprKind::CONSTANT);
    EXPECT_TRUE(
        static_cast<const PhysicalConstantExpr*>(proj->expressions[7].get())
            ->value.IsNull());
    ASSERT_EQ(proj->expressions[8]->kind, PhysicalExprKind::CONSTANT);
    EXPECT_EQ(
        static_cast<const PhysicalConstantExpr*>(proj->expressions[8].get())
            ->value,
        Value::MakeInt8(2147483648LL));
  }

  // 5. Duplicate column projection & OptimizeLogicalPlan idempotency.
  {
    auto stmts = Parser::Parse("SELECT note, note FROM items").value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    auto* proj = static_cast<const PhysicalProjectionNode*>(physical.get());
    ASSERT_EQ(proj->expressions.size(), 2u);
    EXPECT_EQ(
        static_cast<const PhysicalColumnRefExpr*>(proj->expressions[0].get())
            ->col_idx,
        0u);
    EXPECT_EQ(
        static_cast<const PhysicalColumnRefExpr*>(proj->expressions[1].get())
            ->col_idx,
        0u);

    auto* scan =
        static_cast<const PhysicalSeqScanNode*>(proj->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{2u}));
  }
}

TEST(BinderPlannerTest, CreateAndDropTableBinding) {
  TempCatalogEnv env("rocksql_bp_ddl_test");

  auto stmts = Parser::Parse(
                   "CREATE TABLE IF NOT EXISTS users (id INT, name TEXT, "
                   "PRIMARY KEY (id));"
                   "DROP TABLE IF EXISTS users;")
                   .value();

  auto b_create = Binder::Bind(*stmts[0], env.catalog->View());
  ASSERT_TRUE(b_create.ok()) << b_create.status().message();
  ASSERT_EQ(b_create.value()->kind, BoundStmtKind::CREATE_TABLE);
  auto* ct = static_cast<const BoundCreateTable*>(b_create.value().get());
  EXPECT_EQ(ct->request.schema_name, "public");
  EXPECT_EQ(ct->request.table_name, "users");
  EXPECT_TRUE(ct->request.if_not_exists);
  EXPECT_EQ(ct->request.pk_column_names, (std::vector<std::string>{"id"}));
  EXPECT_FALSE(ct->request.columns[0].nullable);

  auto b_drop = Binder::Bind(*stmts[1], env.catalog->View());
  ASSERT_TRUE(b_drop.ok()) << b_drop.status().message();
  ASSERT_EQ(b_drop.value()->kind, BoundStmtKind::DROP_TABLE);
  auto* dt = static_cast<const BoundDropTable*>(b_drop.value().get());
  EXPECT_EQ(dt->schema_name, "public");
  EXPECT_EQ(dt->table_name, "users");
  EXPECT_TRUE(dt->if_exists);

  // Unknown PK column in CREATE TABLE -> 42703.
  auto bad_pk =
      Parser::Parse("CREATE TABLE bad (id INT, PRIMARY KEY (missing))").value();
  auto b_bad_pk = Binder::Bind(*bad_pk[0], env.catalog->View());
  EXPECT_FALSE(b_bad_pk.ok());
  EXPECT_EQ(b_bad_pk.status().sql_state(), SqlState::UNDEFINED_COLUMN);
}

TEST(BinderPlannerTest, GeometryTypmodBindingAndCasts) {
  TempCatalogEnv env("rocksql_bp_geometry_test");

  // 1. Bind CREATE TABLE with GEOMETRY typmods & DEFAULT expression.
  {
    auto ddl_stmts = Parser::Parse(
        "CREATE TABLE geo_tbl ("
        "  id INT PRIMARY KEY,"
        "  g_any GEOMETRY,"
        "  g_pt4326 GEOMETRY(Point, 4326),"
        "  g_srid GEOMETRY(Geometry, 4326),"
        "  g_def GEOMETRY(Point, 4326) DEFAULT ('LINESTRING(0 0, 1 "
        "1)'::geometry),"
        "  b BYTEA"
        ");"
        "CREATE TABLE geo_src (id INT PRIMARY KEY, g_any GEOMETRY);");
    ASSERT_TRUE(ddl_stmts.ok()) << ddl_stmts.status().message();
    ASSERT_EQ(ddl_stmts.value().size(), 2u);

    auto b_t1 = Binder::Bind(*ddl_stmts.value()[0], env.catalog->View());
    ASSERT_TRUE(b_t1.ok()) << b_t1.status().message();
    ASSERT_EQ(b_t1.value()->kind, BoundStmtKind::CREATE_TABLE);
    auto* ct1 = static_cast<const BoundCreateTable*>(b_t1.value().get());
    ASSERT_TRUE(test_helpers::TestCreateTable(env.catalog.get(),
                                              env.engine.get(), ct1->request)
                    .ok());

    auto b_t2 = Binder::Bind(*ddl_stmts.value()[1], env.catalog->View());
    ASSERT_TRUE(b_t2.ok()) << b_t2.status().message();
    ASSERT_EQ(b_t2.value()->kind, BoundStmtKind::CREATE_TABLE);
    auto* ct2 = static_cast<const BoundCreateTable*>(b_t2.value().get());
    ASSERT_TRUE(test_helpers::TestCreateTable(env.catalog.get(),
                                              env.engine.get(), ct2->request)
                    .ok());
  }

  const LogicalType geom_any = LogicalType::Geometry();
  const LogicalType geom_pt4326 =
      LogicalType::Geometry(GeometrySubtype::POINT, 4326);
  const LogicalType geom_poly4326 =
      LogicalType::Geometry(GeometrySubtype::POLYGON, 4326);
  const LogicalType geom_srid4326 =
      LogicalType::Geometry(GeometrySubtype::ANY, 4326);

  // 2. Explicit casts: TEXT <-> GEOMETRY, BYTEA <-> GEOMETRY, GEOMETRY(...) <->
  //    GEOMETRY(...).
  {
    auto stmts = Parser::Parse(
        "SELECT "
        "  'POINT(1 2)'::geometry,"
        "  'SRID=4326;POINT(1 2)'::geometry(Point, 4326),"
        "  g_any::bytea,"
        "  b::geometry,"
        "  b::geometry(Point, 4326),"
        "  g_any::geometry(Polygon, 4326),"
        "  g_pt4326::geometry,"
        "  g_any::text "
        "FROM geo_tbl");
    ASSERT_TRUE(stmts.ok()) << stmts.status().message();
    auto bound = Binder::Bind(*stmts.value()[0], env.catalog->View());
    ASSERT_TRUE(bound.ok()) << bound.status().message();

    auto* sel = static_cast<const BoundSelect*>(bound.value().get());
    ASSERT_EQ(sel->select_list.size(), 8u);
    const LogicalType expected[] = {
        geom_any,
        geom_pt4326,
        LogicalType{TypeId::BYTEA},
        geom_any,
        geom_pt4326,
        geom_poly4326,
        geom_any,
        LogicalType{TypeId::TEXT},
    };
    for (size_t i = 0; i < 8; ++i) {
      EXPECT_EQ(sel->select_list[i].expr->kind, BoundExprKind::CAST) << i;
      EXPECT_EQ(sel->select_list[i].expr->return_type, expected[i]) << i;
    }

    // Disallowed casts -> 0A000.
    const char* bad_casts[] = {
        "SELECT 1::geometry",
        "SELECT g_any::int4 FROM geo_tbl",
        "SELECT g_any::jsonb FROM geo_tbl",
    };
    for (const char* sql : bad_casts) {
      auto p = Parser::Parse(sql).value();
      auto b = Binder::Bind(*p[0], env.catalog->View());
      EXPECT_FALSE(b.ok()) << sql;
      EXPECT_EQ(b.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED) << sql;
    }
  }

  // 3. Review Focus #3: INSERT VALUES, DEFAULT, INSERT SELECT, UPDATE, and
  //    ON CONFLICT DO UPDATE must emit assignment `BoundCastExpr` to the target
  //    constrained `GEOMETRY(Subtype, SRID)` whenever source != target.
  {
    // 3a. INSERT VALUES with mismatched typmod (unconstrained -> Point,4326).
    auto ins_stmt = Parser::Parse(
        "INSERT INTO geo_tbl(id, g_pt4326) "
        "VALUES (1, 'LINESTRING(0 0, 1 1)'::geometry)");
    ASSERT_TRUE(ins_stmt.ok()) << ins_stmt.status().message();
    auto b_ins = Binder::Bind(*ins_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_ins.ok()) << b_ins.status().message();
    auto* ins = static_cast<const BoundInsert*>(b_ins.value().get());
    ASSERT_EQ(ins->rows.size(), 1u);
    ASSERT_EQ(ins->rows[0].size(), 6u);
    EXPECT_EQ(ins->rows[0][2]->kind, BoundExprKind::CAST);
    EXPECT_EQ(ins->rows[0][2]->return_type, geom_pt4326);

    // Ensure constant folding preserves the failing cast as PhysicalCastExpr.
    auto logical = Planner::CreateLogicalPlan(*b_ins.value()).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();
    ASSERT_EQ(physical->kind, PhysicalPlanKind::INSERT);
    ASSERT_EQ(physical->children[0]->kind, PhysicalPlanKind::VALUES);
    auto* vals =
        static_cast<const PhysicalValuesNode*>(physical->children[0].get());
    EXPECT_EQ(vals->rows[0][2]->kind, PhysicalExprKind::CAST);
    EXPECT_EQ(vals->rows[0][2]->return_type, geom_pt4326);
  }

  {
    // 3b. INSERT VALUES into GEOMETRY(Geometry, 4326) from GEOMETRY(Point, 0)
    //     plus omitted column DEFAULT coercion on g_def.
    auto ins_stmt = Parser::Parse(
        "INSERT INTO geo_tbl(id, g_srid) "
        "VALUES (1, 'POINT(1 2)'::geometry(Point, 0))");
    ASSERT_TRUE(ins_stmt.ok()) << ins_stmt.status().message();
    auto b_ins = Binder::Bind(*ins_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_ins.ok()) << b_ins.status().message();
    auto* ins = static_cast<const BoundInsert*>(b_ins.value().get());
    ASSERT_EQ(ins->rows.size(), 1u);
    EXPECT_EQ(ins->rows[0][3]->kind, BoundExprKind::CAST);
    EXPECT_EQ(ins->rows[0][3]->return_type, geom_srid4326);
    EXPECT_EQ(ins->rows[0][4]->kind, BoundExprKind::CAST);
    EXPECT_EQ(ins->rows[0][4]->return_type, geom_pt4326);
  }

  {
    // 3c. INSERT ... SELECT from unconstrained GEOMETRY into GEOMETRY(Point,
    //     4326) aligns and emits BoundCastExpr in LogicalProjection.
    auto ins_sel_stmt = Parser::Parse(
        "INSERT INTO geo_tbl(id, g_pt4326) SELECT id, g_any FROM geo_src");
    ASSERT_TRUE(ins_sel_stmt.ok()) << ins_sel_stmt.status().message();
    auto b_ins_sel =
        Binder::Bind(*ins_sel_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_ins_sel.ok()) << b_ins_sel.status().message();
    auto logical = Planner::CreateLogicalPlan(*b_ins_sel.value()).value();
    ASSERT_EQ(logical->kind, LogicalPlanKind::INSERT);
    ASSERT_EQ(logical->children.size(), 1u);
    ASSERT_EQ(logical->children[0]->kind, LogicalPlanKind::PROJECTION);
    auto* proj =
        static_cast<const LogicalProjection*>(logical->children[0].get());
    ASSERT_EQ(proj->expressions.size(), 6u);
    EXPECT_EQ(proj->expressions[2]->kind, BoundExprKind::CAST);
    EXPECT_EQ(proj->expressions[2]->return_type, geom_pt4326);

    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();
    ASSERT_EQ(physical->kind, PhysicalPlanKind::INSERT);
    ASSERT_EQ(physical->children.size(), 1u);
    ASSERT_EQ(physical->children[0]->kind, PhysicalPlanKind::PROJECTION);
    auto* phys_proj =
        static_cast<const PhysicalProjectionNode*>(physical->children[0].get());
    ASSERT_EQ(phys_proj->expressions.size(), 6u);
    EXPECT_EQ(phys_proj->expressions[2]->kind, PhysicalExprKind::CAST);
    EXPECT_EQ(phys_proj->expressions[2]->return_type, geom_pt4326);
  }

  {
    // 3d. UPDATE SET g_pt4326 = ... (column & mismatched literal cast).
    auto upd_stmt = Parser::Parse(
        "UPDATE geo_tbl SET g_pt4326 = g_any, "
        "g_srid = 'LINESTRING(0 0, 1 1)'::geometry");
    ASSERT_TRUE(upd_stmt.ok()) << upd_stmt.status().message();
    auto b_upd = Binder::Bind(*upd_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_upd.ok()) << b_upd.status().message();
    auto* upd = static_cast<const BoundUpdate*>(b_upd.value().get());
    ASSERT_EQ(upd->assignments.size(), 2u);
    EXPECT_EQ(upd->assignments[0].value->kind, BoundExprKind::CAST);
    EXPECT_EQ(upd->assignments[0].value->return_type, geom_pt4326);
    EXPECT_EQ(upd->assignments[1].value->kind, BoundExprKind::CAST);
    EXPECT_EQ(upd->assignments[1].value->return_type, geom_srid4326);

    // Ensure UPDATE constant folding also keeps failing literal casts unfolded.
    auto upd_fail_stmt = Parser::Parse(
        "UPDATE geo_tbl SET g_pt4326 = 'LINESTRING(0 0, 1 1)'::geometry");
    ASSERT_TRUE(upd_fail_stmt.ok()) << upd_fail_stmt.status().message();
    auto b_upd_fail =
        Binder::Bind(*upd_fail_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_upd_fail.ok()) << b_upd_fail.status().message();
    auto logical_upd = Planner::CreateLogicalPlan(*b_upd_fail.value()).value();
    logical_upd = Planner::OptimizeLogicalPlan(std::move(logical_upd),
                                               OptimizerContext{});
    auto physical_upd =
        Planner::CreatePhysicalPlan(*logical_upd, OptimizerContext{}).value();
    ASSERT_EQ(physical_upd->kind, PhysicalPlanKind::UPDATE);
    auto* phys_upd = static_cast<const PhysicalUpdateNode*>(physical_upd.get());
    ASSERT_EQ(phys_upd->assignments.size(), 1u);
    EXPECT_EQ(phys_upd->assignments[0].value->kind, PhysicalExprKind::CAST);
    EXPECT_EQ(phys_upd->assignments[0].value->return_type, geom_pt4326);
  }

  {
    // 3e. ON CONFLICT DO UPDATE SET g_pt4326 = geo_tbl.g_any.
    auto upsert_stmt = Parser::Parse(
        "INSERT INTO geo_tbl(id, g_pt4326) "
        "VALUES (1, 'SRID=4326;POINT(1 2)'::geometry(Point, 4326)) "
        "ON CONFLICT (id) DO UPDATE SET g_pt4326 = geo_tbl.g_any");
    ASSERT_TRUE(upsert_stmt.ok()) << upsert_stmt.status().message();
    auto b_upsert = Binder::Bind(*upsert_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_upsert.ok()) << b_upsert.status().message();
    auto* ins = static_cast<const BoundInsert*>(b_upsert.value().get());
    ASSERT_TRUE(ins->on_conflict.has_value());
    ASSERT_EQ(ins->on_conflict->assignments.size(), 1u);
    EXPECT_EQ(ins->on_conflict->assignments[0].value->kind,
              BoundExprKind::CAST);
    EXPECT_EQ(ins->on_conflict->assignments[0].value->return_type, geom_pt4326);
  }

  // 4. Incompatible non-BTREE Index AMs cleanly reject GEOMETRY while BTREE
  //    succeeds.
  {
    struct BadIdxCase {
      const char* sql;
      SqlState expected_state;
    };
    const BadIdxCase bad_idx_cases[] = {
        {"CREATE INDEX idx_hnsw ON geo_tbl USING hnsw (g_any)",
         SqlState::DATATYPE_MISMATCH},
        {"CREATE INDEX idx_gin ON geo_tbl USING gin (g_any)",
         SqlState::UNDEFINED_OBJECT},
        {"CREATE INDEX idx_bm25 ON geo_tbl USING bm25 (g_any)",
         SqlState::DATATYPE_MISMATCH},
        {"CREATE INDEX idx_tri ON geo_tbl USING trigram (g_any)",
         SqlState::DATATYPE_MISMATCH},
        {"CREATE INDEX idx_graph ON geo_tbl USING graph (g_any, g_pt4326)",
         SqlState::FEATURE_NOT_SUPPORTED},
    };
    for (const BadIdxCase& tc : bad_idx_cases) {
      auto p = Parser::Parse(tc.sql).value();
      auto b = Binder::Bind(*p[0], env.catalog->View());
      EXPECT_FALSE(b.ok()) << tc.sql;
      if (!b.ok()) {
        EXPECT_EQ(b.status().sql_state(), tc.expected_state)
            << tc.sql << " -> " << b.status().message();
      }
    }

    auto good_idx =
        Parser::Parse(
            "CREATE INDEX idx_geo_btree ON geo_tbl USING btree (g_pt4326)")
            .value();
    auto b_good = Binder::Bind(*good_idx[0], env.catalog->View());
    ASSERT_TRUE(b_good.ok()) << b_good.status().message();
    EXPECT_EQ(b_good.value()->kind, BoundStmtKind::CREATE_INDEX);
  }
}

TEST(BinderPlannerTest, SpatialAndArrayOverlapAndDistanceBinding) {
  TempCatalogEnv env("rocksql_bp_spatial_ops_test");

  // Create test table covering ARRAY, unconstrained/constrained GEOMETRY,
  // VECTOR(3), and plain TEXT columns.
  {
    auto ddl = Parser::Parse(
        "CREATE TABLE op_tbl ("
        "  id INT PRIMARY KEY,"
        "  arr INT4[],"
        "  g GEOMETRY,"
        "  g_pt GEOMETRY(Point, 4326),"
        "  v VECTOR(3),"
        "  txt TEXT"
        ");");
    ASSERT_TRUE(ddl.ok()) << ddl.status().message();
    auto b_ddl = Binder::Bind(*ddl.value()[0], env.catalog->View());
    ASSERT_TRUE(b_ddl.ok()) << b_ddl.status().message();
    auto* ct = static_cast<const BoundCreateTable*>(b_ddl.value().get());
    ASSERT_TRUE(test_helpers::TestCreateTable(env.catalog.get(),
                                              env.engine.get(), ct->request)
                    .ok());
  }

  auto bind_select =
      [&](std::string_view sql) -> Result<std::unique_ptr<BoundStatement>> {
    auto p = Parser::Parse(sql);
    if (!p.ok()) {
      return p.status();
    }
    return Binder::Bind(*p.value()[0], env.catalog->View());
  };

  auto bind_select_with_params = [&](std::string_view sql,
                                     const std::vector<LogicalType>& hints,
                                     std::vector<LogicalType>* out_params)
      -> Result<std::unique_ptr<BoundStatement>> {
    auto p = Parser::Parse(sql);
    if (!p.ok()) {
      return p.status();
    }
    return Binder::BindWithParams(*p.value()[0], env.catalog->View(), hints,
                                  out_params);
  };

  auto expect_scalar_func = [](const BoundExpr* expr, std::string_view fn_name,
                               std::string_view explain_name,
                               const LogicalType& ret_type) {
    ASSERT_NE(expr, nullptr);
    ASSERT_EQ(expr->kind, BoundExprKind::SCALAR_FUNC) << fn_name;
    EXPECT_EQ(expr->return_type, ret_type) << fn_name;
    const auto& sf = static_cast<const BoundScalarFuncExpr&>(*expr);
    ASSERT_NE(sf.func, nullptr) << fn_name;
    EXPECT_EQ(sf.func->name, fn_name);
    EXPECT_EQ(sf.func->explain_name, explain_name);
  };

  // 1. ARRAY `&&` preserves exact `array_overlap` resolution (literals, NULL,
  //    empty array hinting, string literal coercion, and `$n` inference).
  {
    auto b_res = bind_select(
        "SELECT "
        "  ARRAY[1, 2] && ARRAY[2, 3],"
        "  arr && ARRAY[2, 3],"
        "  ARRAY[1, 2] && NULL,"
        "  NULL && ARRAY[1, 2],"
        "  ARRAY[1, 2] && '{2,3}',"
        "  '{2,3}' && ARRAY[1, 2],"
        "  ARRAY[1, 2] && ARRAY[] "
        "FROM op_tbl");
    ASSERT_TRUE(b_res.ok()) << b_res.status().message();
    const auto& sel = static_cast<const BoundSelect&>(*b_res.value());
    ASSERT_EQ(sel.select_list.size(), 7u);
    for (size_t i = 0; i < sel.select_list.size(); ++i) {
      expect_scalar_func(sel.select_list[i].expr.get(), "array_overlap",
                         "array_overlap", LogicalType{TypeId::BOOLEAN});
    }

    for (const char* param_sql : {
             "SELECT $1 && ARRAY[1, 2]",
             "SELECT ARRAY[1, 2] && $1",
             "SELECT arr && $1 FROM op_tbl",
             "SELECT $1 && arr FROM op_tbl",
         }) {
      std::vector<LogicalType> inferred;
      auto bp = bind_select_with_params(param_sql, {}, &inferred);
      ASSERT_TRUE(bp.ok()) << param_sql << " -> " << bp.status().message();
      ASSERT_EQ(inferred.size(), 1u) << param_sql;
      EXPECT_EQ(inferred[0], LogicalType::Array(LogicalType{TypeId::INT4}))
          << param_sql;
      const auto& psel = static_cast<const BoundSelect&>(*bp.value());
      expect_scalar_func(psel.select_list[0].expr.get(), "array_overlap",
                         "array_overlap", LogicalType{TypeId::BOOLEAN});
    }
  }

  // 2. GEOMETRY `&&` dispatches to `st_bbox_overlaps` (`explain_name == "&&"`)
  //    with string literal / NULL / `$n` -> `GEOMETRY` coercion.
  {
    auto b_res = bind_select(
        "SELECT "
        "  g && 'POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))',"
        "  'POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))' && g,"
        "  g && g_pt,"
        "  g && NULL,"
        "  NULL && g "
        "FROM op_tbl");
    ASSERT_TRUE(b_res.ok()) << b_res.status().message();
    const auto& sel = static_cast<const BoundSelect&>(*b_res.value());
    ASSERT_EQ(sel.select_list.size(), 5u);
    for (size_t i = 0; i < sel.select_list.size(); ++i) {
      expect_scalar_func(sel.select_list[i].expr.get(), "st_bbox_overlaps",
                         "&&", LogicalType{TypeId::BOOLEAN});
    }

    for (const char* param_sql : {
             "SELECT g && $1 FROM op_tbl",
             "SELECT $1 && g FROM op_tbl",
             "SELECT g_pt && $1 FROM op_tbl",
         }) {
      std::vector<LogicalType> inferred;
      auto bp = bind_select_with_params(param_sql, {}, &inferred);
      ASSERT_TRUE(bp.ok()) << param_sql << " -> " << bp.status().message();
      ASSERT_EQ(inferred.size(), 1u) << param_sql;
      EXPECT_EQ(inferred[0], LogicalType::Geometry()) << param_sql;
      const auto& psel = static_cast<const BoundSelect&>(*bp.value());
      expect_scalar_func(psel.select_list[0].expr.get(), "st_bbox_overlaps",
                         "&&", LogicalType{TypeId::BOOLEAN});
    }
  }

  // 3. GEOMETRY `<->` dispatches to `st_distance` with string literal / NULL /
  //    `$n` -> `GEOMETRY` coercion.
  {
    auto b_res = bind_select(
        "SELECT "
        "  g <-> 'POINT(0 0)',"
        "  'POINT(0 0)' <-> g,"
        "  g <-> g_pt,"
        "  g <-> NULL,"
        "  NULL <-> g "
        "FROM op_tbl");
    ASSERT_TRUE(b_res.ok()) << b_res.status().message();
    const auto& sel = static_cast<const BoundSelect&>(*b_res.value());
    ASSERT_EQ(sel.select_list.size(), 5u);
    for (size_t i = 0; i < sel.select_list.size(); ++i) {
      expect_scalar_func(sel.select_list[i].expr.get(), "st_distance",
                         "st_distance", LogicalType{TypeId::FLOAT8});
    }

    for (const char* param_sql : {
             "SELECT g <-> $1 FROM op_tbl",
             "SELECT $1 <-> g FROM op_tbl",
             "SELECT g_pt <-> $1 FROM op_tbl",
         }) {
      std::vector<LogicalType> inferred;
      auto bp = bind_select_with_params(param_sql, {}, &inferred);
      ASSERT_TRUE(bp.ok()) << param_sql << " -> " << bp.status().message();
      ASSERT_EQ(inferred.size(), 1u) << param_sql;
      EXPECT_EQ(inferred[0], LogicalType::Geometry()) << param_sql;
      const auto& psel = static_cast<const BoundSelect&>(*bp.value());
      expect_scalar_func(psel.select_list[0].expr.get(), "st_distance",
                         "st_distance", LogicalType{TypeId::FLOAT8});
    }
  }

  // 4. VECTOR `<->` still dispatches to `l2_distance` with `VECTOR(3)`.
  {
    auto b_res = bind_select("SELECT v <-> '[1,2,3]' FROM op_tbl");
    ASSERT_TRUE(b_res.ok()) << b_res.status().message();
    const auto& sel = static_cast<const BoundSelect&>(*b_res.value());
    ASSERT_EQ(sel.select_list.size(), 1u);
    expect_scalar_func(sel.select_list[0].expr.get(), "l2_distance",
                       "l2_distance", LogicalType{TypeId::FLOAT8});
    const auto& sf =
        static_cast<const BoundScalarFuncExpr&>(*sel.select_list[0].expr);
    ASSERT_EQ(sf.args.size(), 2u);
    EXPECT_EQ(sf.args[0]->return_type, LogicalType::Vector(3));
    EXPECT_EQ(sf.args[1]->return_type, LogicalType::Vector(3));
  }

  // 5. Incompatible operand types fail with `SQLSTATE 42883`
  //    (`UNDEFINED_FUNCTION`).
  for (const char* bad_sql : {
           "SELECT v <-> g FROM op_tbl",
           "SELECT g <-> v FROM op_tbl",
           "SELECT 1 && 2",
           "SELECT 'abc' && 'def'",
           "SELECT NULL && NULL",
           "SELECT arr && g FROM op_tbl",
           "SELECT g && arr FROM op_tbl",
           "SELECT g && txt FROM op_tbl",
           "SELECT txt && g FROM op_tbl",
           "SELECT g <-> txt FROM op_tbl",
           "SELECT txt <-> g FROM op_tbl",
           "SELECT arr && txt FROM op_tbl",
           "SELECT g <=> g FROM op_tbl",
           "SELECT g <#> g FROM op_tbl",
       }) {
    auto b_bad = bind_select(bad_sql);
    EXPECT_FALSE(b_bad.ok()) << bad_sql;
    if (!b_bad.ok()) {
      EXPECT_EQ(b_bad.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
          << bad_sql << " -> " << b_bad.status().message();
    }
  }

  // Parameter hint conflicts must also fail with 42883.
  {
    std::vector<LogicalType> inferred;
    auto bad_txt_param = bind_select_with_params(
        "SELECT g && $1 FROM op_tbl", {LogicalType{TypeId::TEXT}}, &inferred);
    EXPECT_FALSE(bad_txt_param.ok());
    if (!bad_txt_param.ok()) {
      EXPECT_EQ(bad_txt_param.status().sql_state(),
                SqlState::UNDEFINED_FUNCTION);
    }

    auto bad_mix_param = bind_select_with_params(
        "SELECT arr && $1 FROM op_tbl", {LogicalType::Geometry()}, &inferred);
    EXPECT_FALSE(bad_mix_param.ok());
    if (!bad_mix_param.ok()) {
      EXPECT_EQ(bad_mix_param.status().sql_state(),
                SqlState::UNDEFINED_FUNCTION);
    }
  }

  // 6. `CREATE VIEW`, `CHECK (g && ...)`, and
  //    `GENERATED ALWAYS AS (g <-> 'POINT(0 0)') STORED` format & bind cleanly.
  {
    auto view_stmt = Parser::Parse(
        "CREATE VIEW op_view AS "
        "SELECT id, "
        "       g && 'POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))' AS ov, "
        "       g <-> 'POINT(0 0)' AS dist "
        "FROM op_tbl");
    ASSERT_TRUE(view_stmt.ok()) << view_stmt.status().message();
    auto b_view = Binder::Bind(*view_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_view.ok()) << b_view.status().message();
    ASSERT_EQ(b_view.value()->kind, BoundStmtKind::CREATE_VIEW);
    const auto& cv = static_cast<const BoundCreateView&>(*b_view.value());
    ASSERT_EQ(cv.request.columns.size(), 3u);
    EXPECT_EQ(cv.request.columns[1].type, LogicalType{TypeId::BOOLEAN});
    EXPECT_EQ(cv.request.columns[2].type, LogicalType{TypeId::FLOAT8});
    ASSERT_TRUE(test_helpers::TestCreateView(env.catalog.get(),
                                             env.engine.get(), cv.request)
                    .ok());

    auto sel_view = bind_select("SELECT id, ov, dist FROM op_view");
    ASSERT_TRUE(sel_view.ok()) << sel_view.status().message();

    auto ddl_stmt = Parser::Parse(
        "CREATE TABLE op_ddl ("
        "  id INT PRIMARY KEY,"
        "  g GEOMETRY CHECK (g && 'POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'),"
        "  dist FLOAT8 GENERATED ALWAYS AS (g <-> 'POINT(0 0)') STORED"
        ")");
    ASSERT_TRUE(ddl_stmt.ok()) << ddl_stmt.status().message();
    auto b_ddl = Binder::Bind(*ddl_stmt.value()[0], env.catalog->View());
    ASSERT_TRUE(b_ddl.ok()) << b_ddl.status().message();
    const auto& ct = static_cast<const BoundCreateTable&>(*b_ddl.value());
    auto created_tbl = test_helpers::TestCreateTable(
        env.catalog.get(), env.engine.get(), ct.request);
    ASSERT_TRUE(created_tbl.ok()) << created_tbl.status().message();

    ASSERT_EQ(created_tbl.value()->check_constraints.size(), 1u);
    auto chk_ast =
        Parser::ParseExpr(created_tbl.value()->check_constraints[0].expr_sql);
    ASSERT_TRUE(chk_ast.ok()) << chk_ast.status().message();
    auto b_chk = Binder::BindTableCheckExpr(
        *created_tbl.value(), *chk_ast.value(), env.catalog->View());
    ASSERT_TRUE(b_chk.ok()) << b_chk.status().message();
    expect_scalar_func(b_chk.value().get(), "st_bbox_overlaps", "&&",
                       LogicalType{TypeId::BOOLEAN});

    ASSERT_TRUE(created_tbl.value()->columns[2].generated_expr_sql.has_value());
    auto gen_ast =
        Parser::ParseExpr(*created_tbl.value()->columns[2].generated_expr_sql);
    ASSERT_TRUE(gen_ast.ok()) << gen_ast.status().message();
    auto b_gen = Binder::BindTableGeneratedExpr(
        *created_tbl.value(), 1u, LogicalType{TypeId::FLOAT8}, *gen_ast.value(),
        env.catalog->View());
    ASSERT_TRUE(b_gen.ok()) << b_gen.status().message();
    expect_scalar_func(b_gen.value().get(), "st_distance", "st_distance",
                       LogicalType{TypeId::FLOAT8});

    // EXPLAIN surfaces `"&&("` for `g && ...`.
    auto exp_bound =
        bind_select("SELECT id FROM op_tbl WHERE g && 'POINT(1 1)'");
    ASSERT_TRUE(exp_bound.ok()) << exp_bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*exp_bound.value()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = env.catalog->View();
    logical = Planner::OptimizeLogicalPlan(std::move(logical), opt_ctx);
    auto physical = Planner::CreatePhysicalPlan(*logical, opt_ctx).value();
    const std::string explain_txt = FormatExplainTree(*physical);
    EXPECT_NE(explain_txt.find("&&("), std::string::npos) << explain_txt;
  }
}
