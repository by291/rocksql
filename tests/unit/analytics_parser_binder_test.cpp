// =============================================================================
// Unit tests for RockSQL Parser & Binder Extensions
// =============================================================================
//
// Covers:
//   - Multi-table joins (INNER, LEFT, RIGHT, FULL, CROSS, comma-joins,
//     USING (...), self-joins, and ON-clause scoping)
//   - Multi-table name resolution (*, t.*, ambiguous columns -> 42702,
//     duplicate table/alias -> 42712, alias shadowing)
//   - Aggregate functions (COUNT(*), COUNT, SUM, AVG, MIN, MAX) & PG return
//     types across INT4, INT8, FLOAT8, NUMERIC(p,s), DATE, TIMESTAMP, TEXT
//   - GROUP BY / HAVING validation (42803 on ungrouped columns, aggregates in
//     WHERE / JOIN ON / GROUP BY / LIMIT, nested aggregates, structural matching)
//   - ORDER BY resolution (1-based ordinals, SELECT aliases, FROM expressions,
//     default ASC NULLS LAST / DESC NULLS FIRST and explicit overrides)
//   - LIMIT / OFFSET constant folding & validation (0, NULL/ALL, negative 22003,
//     non-constant 0A000, non-integer 42883, WITH TIES 0A000)
//   - SELECT DISTINCT vs DISTINCT ON (0A000)
//   - ANALYZE [table] and EXPLAIN [ANALYZE] parsing, binding, and rejections
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog_test_helpers.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"

using namespace rocksql;

namespace {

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
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

}  // namespace

TEST(AnalyticsParserBinderTest,
     BindsJoinsGroupByHavingOrderLimitDistinctAnalyzeExplainAnalyze) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_pb_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  ASSERT_TRUE(
      test_helpers::TestCreateTable(cat.get(), eng.get(),
                                    {"public",
                                     "dept",
                                     {{0, "id", {TypeId::INT4}, false},
                                      {1, "name", {TypeId::TEXT}, true}},
                                     {"id"},
                                     false})
          .ok());
  ASSERT_TRUE(
      test_helpers::TestCreateTable(cat.get(), eng.get(),
                                    {"public",
                                     "emp",
                                     {{0, "id", {TypeId::INT4}, false},
                                      {1, "dept_id", {TypeId::INT4}, true},
                                      {2, "sal", {TypeId::INT4}, true}},
                                     {"id"},
                                     false})
          .ok());

  auto stmts = Parser::Parse(
      "SELECT DISTINCT d.name AS dept_name, COUNT(*), SUM(e.sal) AS total "
      "FROM dept d LEFT JOIN emp e ON d.id = e.dept_id "
      "WHERE d.id > 0 "
      "GROUP BY d.name "
      "HAVING COUNT(*) >= 1 "
      "ORDER BY total DESC NULLS LAST, 1 ASC "
      "LIMIT 10 OFFSET 2;"
      "ANALYZE emp;"
      "EXPLAIN ANALYZE SELECT * FROM dept;");
  ASSERT_TRUE(stmts.ok()) << stmts.status().message();
  ASSERT_EQ(stmts.value().size(), 3u);

  auto b_sel = Binder::Bind(*stmts.value()[0], cat->View());
  ASSERT_TRUE(b_sel.ok()) << b_sel.status().message();
  auto* sel = static_cast<BoundSelect*>(b_sel.value().get());
  EXPECT_TRUE(sel->is_distinct);
  EXPECT_EQ(sel->group_by.size(), 1u);
  EXPECT_TRUE(sel->having_expr != nullptr);
  EXPECT_EQ(sel->order_by.size(), 2u);
  ASSERT_NE(sel->limit, nullptr);
  ASSERT_EQ(sel->limit->kind, BoundExprKind::CONSTANT);
  EXPECT_EQ(static_cast<const BoundConstantExpr&>(*sel->limit).value.GetInt8(),
            10);
  ASSERT_NE(sel->offset, nullptr);
  ASSERT_EQ(sel->offset->kind, BoundExprKind::CONSTANT);
  EXPECT_EQ(static_cast<const BoundConstantExpr&>(*sel->offset).value.GetInt8(),
            2);

  // Verify distinct `table_index` scopes across joined tables (dept, emp).
  ASSERT_TRUE(sel->from_ref != nullptr);
  ASSERT_EQ(sel->from_ref->kind, BoundTableRefKind::JOIN);
  auto* jref = static_cast<const BoundJoinRef*>(sel->from_ref.get());
  EXPECT_EQ(jref->join_type, JoinType::LEFT);
  ASSERT_EQ(jref->left->kind, BoundTableRefKind::BASE_TABLE);
  ASSERT_EQ(jref->right->kind, BoundTableRefKind::BASE_TABLE);
  const uint64_t dept_tbl_idx =
      static_cast<const BoundBaseTableRef*>(jref->left.get())->table_index;
  const uint64_t emp_tbl_idx =
      static_cast<const BoundBaseTableRef*>(jref->right.get())->table_index;
  EXPECT_NE(dept_tbl_idx, ColumnBinding::kInvalidTableIndex);
  EXPECT_NE(emp_tbl_idx, ColumnBinding::kInvalidTableIndex);
  EXPECT_NE(dept_tbl_idx, emp_tbl_idx);

  // Deduplicated aggregates: COUNT(*) and SUM(e.sal).
  ASSERT_EQ(sel->aggregates.size(), 2u);
  ASSERT_NE(sel->aggregates[0]->func, nullptr);
  EXPECT_EQ(sel->aggregates[0]->func->name, "count");
  EXPECT_TRUE(sel->aggregates[0]->is_star);
  EXPECT_EQ(sel->aggregates[0]->return_type, LogicalType{TypeId::INT8});
  ASSERT_NE(sel->aggregates[1]->func, nullptr);
  EXPECT_EQ(sel->aggregates[1]->func->name, "sum");
  EXPECT_FALSE(sel->aggregates[1]->is_star);
  EXPECT_EQ(sel->aggregates[1]->return_type, LogicalType{TypeId::INT8});

  // ORDER BY item 0: total DESC NULLS LAST -> SUM(e.sal), is_desc=true, nulls_first=false
  // ORDER BY item 1: 1 ASC -> d.name, is_desc=false, nulls_first=false
  EXPECT_TRUE(sel->order_by[0].is_desc);
  EXPECT_FALSE(sel->order_by[0].nulls_first);
  EXPECT_EQ(sel->order_by[0].expr->kind, BoundExprKind::AGGREGATE);
  EXPECT_FALSE(sel->order_by[1].is_desc);
  EXPECT_FALSE(sel->order_by[1].nulls_first);
  EXPECT_EQ(sel->order_by[1].expr->kind, BoundExprKind::COLUMN_REF);
  EXPECT_EQ(static_cast<const BoundColumnRefExpr*>(sel->order_by[1].expr.get())
                ->binding,
            (ColumnBinding{dept_tbl_idx, 1}));

  // Ambiguous column across joined tables -> 42702
  auto amb =
      Parser::Parse("SELECT id FROM dept JOIN emp ON dept.id = emp.dept_id")
          .value();
  EXPECT_EQ(Binder::Bind(*amb[0], cat->View()).status().sql_state(),
            SqlState::AMBIGUOUS_COLUMN);

  // Ungrouped column in SELECT with aggregate -> 42803
  auto grp_err = Parser::Parse("SELECT dept_id, COUNT(*) FROM emp").value();
  EXPECT_EQ(Binder::Bind(*grp_err[0], cat->View()).status().sql_state(),
            SqlState::GROUPING_ERROR);

  auto b_an = Binder::Bind(*stmts.value()[1], cat->View());
  ASSERT_TRUE(b_an.ok()) << b_an.status().message();
  ASSERT_EQ(b_an.value()->kind, BoundStmtKind::ANALYZE);
  auto* ba = static_cast<const BoundAnalyze*>(b_an.value().get());
  ASSERT_TRUE(ba->table.has_value());
  EXPECT_EQ((*ba->table)->table_name, "emp");

  auto b_ea = Binder::Bind(*stmts.value()[2], cat->View());
  ASSERT_TRUE(b_ea.ok()) << b_ea.status().message();
  ASSERT_EQ(b_ea.value()->kind, BoundStmtKind::EXPLAIN);
  EXPECT_TRUE(static_cast<BoundExplain*>(b_ea.value().get())->analyze);

  cat.reset();
  eng.reset();
  std::filesystem::remove_all(tmp);
}

TEST(AnalyticsParserBinderTest, MultiTableJoinsUsingCommaSelfJoinAndScoping) {
  TempCatalogEnv env("rocksql_m3_joins_test");

  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(),
                                    {"public",
                                     "a",
                                     {{0, "id", {TypeId::INT4}, false},
                                      {1, "k", {TypeId::INT4}, true},
                                      {2, "aval", {TypeId::TEXT}, true}},
                                     {"id"},
                                     false})
          .ok());
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(),
                                    {"public",
                                     "b",
                                     {{0, "id", {TypeId::INT8}, false},
                                      {1, "k", {TypeId::INT4}, true},
                                      {2, "bval", {TypeId::TEXT}, true}},
                                     {"id"},
                                     false})
          .ok());
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(),
                                    {"public",
                                     "c",
                                     {{0, "cid", {TypeId::INT4}, false},
                                      {1, "label", {TypeId::TEXT}, true}},
                                     {"cid"},
                                     false})
          .ok());

  // Comma joins fold left-deep as CROSS; USING binds equality with promotions;
  // * and t.* expand with stable ColumnBindings; self-joins use aliases cleanly.
  {
    auto p = Parser::Parse(
                 "SELECT *, b.*, c.label "
                 "FROM a JOIN b USING (id, k) RIGHT JOIN c ON b.k = c.cid")
                 .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());

    // Outer join is RIGHT, left child is INNER(a, b).
    auto* top_j = static_cast<const BoundJoinRef*>(sel->from_ref.get());
    auto* inner_j = static_cast<const BoundJoinRef*>(top_j->left.get());
    const uint64_t a_idx =
        static_cast<const BoundBaseTableRef*>(inner_j->left.get())->table_index;
    const uint64_t b_idx =
        static_cast<const BoundBaseTableRef*>(inner_j->right.get())
            ->table_index;
    const uint64_t c_idx =
        static_cast<const BoundBaseTableRef*>(top_j->right.get())->table_index;

    // a JOIN b USING (id, k) coalesces (id, k) once in USING order followed by
    // remaining left (a.aval) and right (b.bval) columns: 4 cols, plus c(2) = 6
    // cols from *, plus b.* (3), plus c.label (1) = 10.
    ASSERT_EQ(sel->select_list.size(), 10u);
    EXPECT_EQ(sel->select_list[0].name, "id");
    EXPECT_EQ(sel->select_list[0].expr->kind, BoundExprKind::CAST);
    EXPECT_EQ(sel->select_list[0].expr->return_type, LogicalType{TypeId::INT8});
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(
            static_cast<const BoundCastExpr*>(sel->select_list[0].expr.get())
                ->arg.get())
            ->binding,
        (ColumnBinding{a_idx, 0}));
    EXPECT_EQ(sel->select_list[1].name, "k");
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[1].expr.get())
            ->binding,
        (ColumnBinding{a_idx, 1}));
    EXPECT_EQ(sel->select_list[2].name, "aval");
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[2].expr.get())
            ->binding,
        (ColumnBinding{a_idx, 2}));
    EXPECT_EQ(sel->select_list[3].name, "bval");
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[3].expr.get())
            ->binding,
        (ColumnBinding{b_idx, 2}));
    EXPECT_EQ(sel->select_list[4].name, "cid");
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[4].expr.get())
            ->binding,
        (ColumnBinding{c_idx, 0}));
    EXPECT_EQ(sel->select_list[5].name, "label");
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[5].expr.get())
            ->binding,
        (ColumnBinding{c_idx, 1}));
    // b.* still exposes all 3 uncoalesced columns of b (`{b_idx, 0..2}`)
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[6].expr.get())
            ->binding,
        (ColumnBinding{b_idx, 0}));
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[9].expr.get())
            ->binding,
        (ColumnBinding{c_idx, 1}));

    // Outer join is RIGHT, left child is INNER(a, b) with USING condition (AND of 2 EQs)
    EXPECT_EQ(top_j->join_type, JoinType::RIGHT);
    EXPECT_EQ(inner_j->join_type, JoinType::INNER);
    ASSERT_TRUE(inner_j->condition != nullptr);
    EXPECT_EQ(inner_j->condition->kind, BoundExprKind::BOOL);
    auto* cond_and =
        static_cast<const BoundBoolExpr*>(inner_j->condition.get());
    EXPECT_EQ(cond_and->op, BoolOp::AND);
    ASSERT_EQ(cond_and->args.size(), 2u);
    // a.id (INT4) = b.id (INT8) promotes left operand to INT8 via BoundCastExpr
    auto* eq0 = static_cast<const BoundBinaryExpr*>(cond_and->args[0].get());
    EXPECT_EQ(eq0->left->kind, BoundExprKind::CAST);
    EXPECT_EQ(eq0->left->return_type, LogicalType{TypeId::INT8});
  }

  // Comma join + CROSS JOIN + FULL JOIN + self-join
  {
    auto p = Parser::Parse(
                 "SELECT a1.id, a2.aval, c.label "
                 "FROM a a1, a a2 FULL OUTER JOIN c ON a2.k = c.cid")
                 .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());
    auto* top_j = static_cast<const BoundJoinRef*>(sel->from_ref.get());
    EXPECT_EQ(top_j->join_type, JoinType::CROSS);
    auto* full_j = static_cast<const BoundJoinRef*>(top_j->right.get());
    EXPECT_EQ(full_j->join_type, JoinType::FULL);
  }

  // Duplicate table names / aliases -> 42712 (DUPLICATE_ALIAS)
  const char* dup_tbls[] = {
      "SELECT * FROM a, a",
      "SELECT * FROM a x JOIN b x ON x.id = x.id",
      "SELECT * FROM a b JOIN b ON b.id = b.id",
  };
  for (const char* sql : dup_tbls) {
    auto p = Parser::Parse(sql).value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::DUPLICATE_ALIAS) << sql;
  }

  // Join ON cannot reference tables outside the join subtree -> 42P01
  {
    auto p = Parser::Parse("SELECT * FROM a, b JOIN c ON a.id = c.cid").value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok());
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_TABLE);
  }

  // Join ON must be BOOLEAN -> 42883
  {
    auto p = Parser::Parse("SELECT * FROM a JOIN c ON a.id").value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok());
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_FUNCTION);
  }

  // USING missing column in one side -> 42703
  {
    auto p = Parser::Parse("SELECT * FROM a JOIN c USING (id)").value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok());
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_COLUMN);
  }

  // JOIN ... USING coalescing semantics across RIGHT, FULL, chained USING,
  // ORDER BY, and error cases.
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(),
                                    {"public",
                                     "d",
                                     {{0, "id", {TypeId::INT4}, false},
                                      {1, "dval", {TypeId::TEXT}, true}},
                                     {"id"},
                                     false})
          .ok());

  // FULL OUTER JOIN USING coalesces unqualified `id` to COALESCE(a.id, b.id),
  // while qualified a.id / b.id retain their individual side column refs and
  // ORDER BY id disambiguates cleanly via FROM scope.
  {
    auto p = Parser::Parse(
                 "SELECT id, a.id, b.id FROM a FULL OUTER JOIN b USING (id) "
                 "ORDER BY id")
                 .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());
    const auto* j = static_cast<const BoundJoinRef*>(sel->from_ref.get());
    const uint64_t a_idx =
        static_cast<const BoundBaseTableRef*>(j->left.get())->table_index;
    const uint64_t b_idx =
        static_cast<const BoundBaseTableRef*>(j->right.get())->table_index;
    ASSERT_EQ(sel->select_list.size(), 3u);
    EXPECT_EQ(sel->select_list[0].expr->kind, BoundExprKind::COALESCE);
    EXPECT_EQ(sel->select_list[0].expr->return_type, LogicalType{TypeId::INT8});
    EXPECT_EQ(sel->select_list[1].expr->kind, BoundExprKind::COLUMN_REF);
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[1].expr.get())
            ->binding,
        (ColumnBinding{a_idx, 0}));
    EXPECT_EQ(sel->select_list[2].expr->kind, BoundExprKind::COLUMN_REF);
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[2].expr.get())
            ->binding,
        (ColumnBinding{b_idx, 0}));
    ASSERT_EQ(sel->order_by.size(), 1u);
    EXPECT_EQ(sel->order_by[0].expr->kind, BoundExprKind::COALESCE);
  }

  // RIGHT JOIN USING binds unqualified `id` to right side `b.id` (`{b_idx, 0}`).
  {
    auto p =
        Parser::Parse("SELECT id, aval, bval FROM a RIGHT JOIN b USING (id)")
            .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());
    const auto* j = static_cast<const BoundJoinRef*>(sel->from_ref.get());
    const uint64_t b_idx =
        static_cast<const BoundBaseTableRef*>(j->right.get())->table_index;
    ASSERT_EQ(sel->select_list.size(), 3u);
    EXPECT_EQ(sel->select_list[0].expr->kind, BoundExprKind::COLUMN_REF);
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(sel->select_list[0].expr.get())
            ->binding,
        (ColumnBinding{b_idx, 0}));
  }

  // Chained USING: a LEFT JOIN b USING (id) LEFT JOIN d USING (id)
  {
    auto p = Parser::Parse(
                 "SELECT id, aval, bval, dval "
                 "FROM a LEFT JOIN b USING (id) LEFT JOIN d USING (id)")
                 .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());
    ASSERT_EQ(sel->select_list.size(), 4u);
    EXPECT_EQ(sel->select_list[0].expr->return_type, LogicalType{TypeId::INT8});
  }

  // Duplicate column in USING (id, id) -> 42601; ambiguous uncoalesced column
  // on left side of USING -> 42702.
  {
    auto dup = Parser::Parse("SELECT * FROM a JOIN b USING (id, id)").value();
    EXPECT_EQ(Binder::Bind(*dup[0], env.catalog->View()).status().sql_state(),
              SqlState::SYNTAX_ERROR);

    auto amb_using =
        Parser::Parse("SELECT * FROM a JOIN b ON a.id = b.id JOIN d USING (id)")
            .value();
    EXPECT_EQ(
        Binder::Bind(*amb_using[0], env.catalog->View()).status().sql_state(),
        SqlState::AMBIGUOUS_COLUMN);
  }
}

TEST(AnalyticsParserBinderTest,
     AggregatesGroupingRulesOrderByLimitAnalyzeAndRejections) {
  TempCatalogEnv env("rocksql_m3_agg_order_limit_test");

  ASSERT_TRUE(test_helpers::TestCreateTable(
                  env.catalog.get(), env.engine.get(),
                  {"public",
                   "ledger",
                   {{0, "id", {TypeId::INT4}, false},
                    {1, "dept", {TypeId::TEXT}, true},
                    {2, "cnt", {TypeId::INT8}, true},
                    {3, "amt_f", {TypeId::FLOAT8}, true},
                    {4, "amt_n", LogicalType::Numeric(12, 2), true},
                    {5, "amt_hi", LogicalType::Numeric(16, 8), true},
                    {6, "dt", {TypeId::DATE}, true}},
                   {"id"},
                   false})
                  .ok());

  // Aggregate return types across all supported input types + structural GROUP BY match
  {
    auto p = Parser::Parse(
                 "SELECT dept, id + 1 AS id_plus, "
                 "  COUNT(*), pg_catalog.count(amt_n), "
                 "  SUM(id), SUM(cnt), SUM(amt_f), SUM(amt_n), "
                 "  AVG(id), AVG(cnt), AVG(amt_f), AVG(amt_n), AVG(amt_hi), "
                 "  MIN(dt), MAX(dept) "
                 "FROM ledger "
                 "GROUP BY dept, id + 1 "
                 "HAVING (id + 1) > 0 AND SUM(cnt) > 10 "
                 "ORDER BY id_plus DESC, dept ASC NULLS FIRST, SUM(amt_f) "
                 "LIMIT 2 + 3 OFFSET NULL")
                 .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());

    ASSERT_EQ(sel->select_list.size(), 15u);
    EXPECT_EQ(sel->select_list[2].expr->return_type, LogicalType{TypeId::INT8});
    EXPECT_EQ(sel->select_list[3].expr->return_type, LogicalType{TypeId::INT8});
    EXPECT_EQ(sel->select_list[4].expr->return_type, LogicalType{TypeId::INT8});
    EXPECT_EQ(sel->select_list[5].expr->return_type, LogicalType{TypeId::INT8});
    EXPECT_EQ(sel->select_list[6].expr->return_type,
              LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(sel->select_list[7].expr->return_type,
              LogicalType::Numeric(38, 2));
    EXPECT_EQ(sel->select_list[8].expr->return_type,
              LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(sel->select_list[9].expr->return_type,
              LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(sel->select_list[10].expr->return_type,
              LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(sel->select_list[11].expr->return_type,
              LogicalType::Numeric(38, 6));
    EXPECT_EQ(sel->select_list[12].expr->return_type,
              LogicalType::Numeric(38, 8));
    EXPECT_EQ(sel->select_list[13].expr->return_type,
              LogicalType{TypeId::DATE});
    EXPECT_EQ(sel->select_list[14].expr->return_type,
              LogicalType{TypeId::TEXT});

    // ORDER BY null defaults & explicit overrides
    ASSERT_EQ(sel->order_by.size(), 3u);
    EXPECT_TRUE(sel->order_by[0].is_desc);
    EXPECT_TRUE(sel->order_by[0].nulls_first);  // DESC default -> NULLS FIRST
    EXPECT_FALSE(sel->order_by[1].is_desc);
    EXPECT_TRUE(sel->order_by[1].nulls_first);  // explicit NULLS FIRST
    EXPECT_FALSE(sel->order_by[2].is_desc);
    EXPECT_FALSE(sel->order_by[2].nulls_first);  // ASC default -> NULLS LAST

    // LIMIT 2 + 3 = 5, OFFSET NULL = nullptr
    ASSERT_NE(sel->limit, nullptr);
    ASSERT_EQ(sel->limit->kind, BoundExprKind::CONSTANT);
    EXPECT_EQ(
        static_cast<const BoundConstantExpr&>(*sel->limit).value.GetInt8(), 5);
    EXPECT_EQ(sel->offset, nullptr);
  }

  // GROUP BY position ordinal, GROUP BY alias, table-less aggregate, and
  // LIMIT ALL / LIMIT 0 / OFFSET 0
  {
    auto p = Parser::Parse(
                 "SELECT dept AS d_key, COUNT(*) FROM ledger GROUP BY d_key "
                 "LIMIT ALL OFFSET 0;"
                 "SELECT dept, COUNT(*) FROM ledger GROUP BY 1 LIMIT 0;"
                 "SELECT COUNT(*), SUM(5);")
                 .value();
    ASSERT_EQ(p.size(), 3u);

    auto b0 = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    auto* sel0 = static_cast<const BoundSelect*>(b0.value().get());
    EXPECT_EQ(sel0->group_by.size(), 1u);
    EXPECT_EQ(sel0->limit, nullptr);
    ASSERT_NE(sel0->offset, nullptr);
    ASSERT_EQ(sel0->offset->kind, BoundExprKind::CONSTANT);
    EXPECT_EQ(
        static_cast<const BoundConstantExpr&>(*sel0->offset).value.GetInt8(),
        0);

    auto b1 = Binder::Bind(*p[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    auto* sel1 = static_cast<const BoundSelect*>(b1.value().get());
    EXPECT_EQ(sel1->group_by.size(), 1u);
    ASSERT_NE(sel1->limit, nullptr);
    ASSERT_EQ(sel1->limit->kind, BoundExprKind::CONSTANT);
    EXPECT_EQ(
        static_cast<const BoundConstantExpr&>(*sel1->limit).value.GetInt8(), 0);

    auto b2 = Binder::Bind(*p[2], env.catalog->View());
    ASSERT_TRUE(b2.ok()) << b2.status().message();
    auto* sel2 = static_cast<const BoundSelect*>(b2.value().get());
    EXPECT_EQ(sel2->aggregates.size(), 2u);
  }

  // Bare ANALYZE (all tables) and EXPLAIN (ANALYZE false)
  {
    auto p =
        Parser::Parse("ANALYZE; EXPLAIN (ANALYZE false) SELECT 1;").value();
    ASSERT_EQ(p.size(), 2u);
    auto ba = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(ba.ok()) << ba.status().message();
    ASSERT_EQ(ba.value()->kind, BoundStmtKind::ANALYZE);
    EXPECT_FALSE(
        static_cast<const BoundAnalyze*>(ba.value().get())->table.has_value());

    auto be = Binder::Bind(*p[1], env.catalog->View());
    ASSERT_TRUE(be.ok()) << be.status().message();
    ASSERT_EQ(be.value()->kind, BoundStmtKind::EXPLAIN);
    EXPECT_FALSE(static_cast<const BoundExplain*>(be.value().get())->analyze);
  }

  // Grouping errors -> 42803 (GROUPING_ERROR)
  const char* grouping_errors[] = {
      "SELECT dept, COUNT(*) FROM ledger",
      "SELECT COUNT(*) FROM ledger WHERE COUNT(*) > 0",
      "SELECT * FROM ledger a JOIN ledger b ON COUNT(*) > 0",
      "SELECT SUM(COUNT(*)) FROM ledger",
      "SELECT COUNT(*) FROM ledger GROUP BY SUM(id)",
      "SELECT COUNT(*) FROM ledger HAVING id > 0",
      "SELECT 1 FROM ledger HAVING id > 0",
      "SELECT dept, COUNT(*) FROM ledger GROUP BY dept ORDER BY id",
      "SELECT COUNT(*) FROM ledger LIMIT COUNT(*)",
      "UPDATE ledger SET cnt = COUNT(*)",
  };
  for (const char* sql : grouping_errors) {
    auto p = Parser::Parse(sql).value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::GROUPING_ERROR)
        << sql << " -> " << b.status().message();
  }

  // Aggregate type errors -> 42883 (UNDEFINED_FUNCTION)
  const char* agg_type_errors[] = {
      "SELECT SUM(dept) FROM ledger",
      "SELECT AVG(dt) FROM ledger",
      "SELECT SUM(NULL)",
      "SELECT AVG(NULL)",
      "SELECT SUM(*)",
      "SELECT COUNT()",
      "SELECT SUM(id, cnt) FROM ledger",
  };
  for (const char* sql : agg_type_errors) {
    auto p = Parser::Parse(sql).value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
        << sql << " -> " << b.status().message();
  }

  // ORDER BY / LIMIT / OFFSET validation errors
  {
    auto neg_lim = Parser::Parse("SELECT id FROM ledger LIMIT -1").value();
    EXPECT_EQ(
        Binder::Bind(*neg_lim[0], env.catalog->View()).status().sql_state(),
        SqlState::NUMERIC_OUT_OF_RANGE);

    auto neg_off = Parser::Parse("SELECT id FROM ledger OFFSET -5").value();
    EXPECT_EQ(
        Binder::Bind(*neg_off[0], env.catalog->View()).status().sql_state(),
        SqlState::NUMERIC_OUT_OF_RANGE);

    auto nonconst_lim = Parser::Parse("SELECT id FROM ledger LIMIT id").value();
    EXPECT_EQ(Binder::Bind(*nonconst_lim[0], env.catalog->View())
                  .status()
                  .sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);

    auto badtype_lim =
        Parser::Parse("SELECT id FROM ledger LIMIT 'five'").value();
    EXPECT_EQ(
        Binder::Bind(*badtype_lim[0], env.catalog->View()).status().sql_state(),
        SqlState::UNDEFINED_FUNCTION);

    auto bad_ord = Parser::Parse("SELECT id FROM ledger ORDER BY 2").value();
    EXPECT_EQ(
        Binder::Bind(*bad_ord[0], env.catalog->View()).status().sql_state(),
        SqlState::SYNTAX_ERROR);

    auto amb_alias =
        Parser::Parse("SELECT id AS x, cnt AS x FROM ledger ORDER BY x")
            .value();
    EXPECT_EQ(
        Binder::Bind(*amb_alias[0], env.catalog->View()).status().sql_state(),
        SqlState::AMBIGUOUS_COLUMN);

    auto missing_an = Parser::Parse("ANALYZE missing_tbl").value();
    EXPECT_EQ(
        Binder::Bind(*missing_an[0], env.catalog->View()).status().sql_state(),
        SqlState::UNDEFINED_TABLE);
  }

  // Unsupported M3+ parser constructs -> 0A000
  const char* parser_unsup[] = {
      "SELECT DISTINCT ON (dept) dept, id FROM ledger",
      "SELECT * FROM ledger a NATURAL JOIN ledger b",
      "SELECT * FROM (ledger a JOIN ledger b ON a.id = b.id) AS j",
      "SELECT id FROM ledger ORDER BY id USING <",
      "SELECT id FROM ledger ORDER BY id FETCH FIRST 2 ROWS WITH TIES",
      "SELECT SUM(id ORDER BY id) FROM ledger",
      "ANALYZE ledger1, ledger2",
      "ANALYZE ledger(id)",
      "ANALYZE VERBOSE ledger",
      "EXPLAIN (VERBOSE) SELECT 1",
      "EXPLAIN (FORMAT JSON) SELECT 1",
  };
  for (const char* sql : parser_unsup) {
    auto p = Parser::Parse(sql);
    EXPECT_FALSE(p.ok()) << sql;
    EXPECT_EQ(p.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << p.status().message();
  }

  // Ruling M3-2 placeholder guard: Planner lowers SELECT operators (Task 5)
  // while ANALYZE continues to reject CreateLogicalPlan with 0A000 (executed
  // directly by Session).
  {
    auto p = Parser::Parse(
                 "SELECT id FROM ledger ORDER BY id;"
                 "ANALYZE ledger;")
                 .value();
    auto b0 = Binder::Bind(*p[0], env.catalog->View()).value();
    auto l0 = Planner::CreateLogicalPlan(*b0);
    EXPECT_TRUE(l0.ok()) << l0.status().message();
    EXPECT_EQ(l0.value()->kind, LogicalPlanKind::SORT);

    auto b1 = Binder::Bind(*p[1], env.catalog->View()).value();
    auto l1 = Planner::CreateLogicalPlan(*b1);
    EXPECT_FALSE(l1.ok());
    EXPECT_EQ(l1.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }
}
