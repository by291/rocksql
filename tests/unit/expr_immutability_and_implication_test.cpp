// =============================================================================
// tests/unit/expr_immutability_and_implication_test.cpp — Binder Immutability,
// Canonical Expression Normalization & Partial Predicate Implication Tests
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "binder/expr_immutability.hpp"
#include "binder/predicate_implication.hpp"
#include "catalog/catalog.hpp"
#include "catalog_test_helpers.hpp"
#include "common/base/index_enums.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {
namespace {

struct ValidatorTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<Catalog> catalog;
  std::shared_ptr<const TableCatalogEntry> table;

  explicit ValidatorTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();

    CreateTableRequest req;
    req.table_name = "docs";
    ColumnDef c_id(1, "id", LogicalType{TypeId::INT8}, false);
    ColumnDef c_x(2, "x", LogicalType{TypeId::INT4}, true);
    ColumnDef c_y(3, "y", LogicalType{TypeId::INT4}, true);
    ColumnDef c_name(4, "name", LogicalType{TypeId::TEXT}, true);
    ColumnDef c_doc(5, "doc", LogicalType{TypeId::JSONB}, true);
    ColumnDef c_tstz(6, "ts_tz", LogicalType{TypeId::TIMESTAMPTZ}, true);
    ColumnDef c_gen(7, "gen_email", LogicalType{TypeId::TEXT}, true);
    c_gen.generated_kind = GeneratedKind::STORED;
    c_gen.generated_expr_sql = "(doc ->> 'email')";
    c_gen.generated_ref_col_ids = {5};

    req.columns = {c_id, c_x, c_y, c_name, c_doc, c_tstz, c_gen};
    req.pk_column_names = {"id"};
    EXPECT_TRUE(
        test_helpers::TestCreateTable(catalog.get(), engine.get(), req).ok());
    table = catalog->View().ResolveTable("public", "docs").value();
  }

  ~ValidatorTestEnv() {
    table.reset();
    catalog.reset();
    engine.reset();
    std::filesystem::remove_all(dir);
  }

  std::unique_ptr<BoundExpr> BindSelectExpr(const std::string& expr_sql) const {
    auto stmts = Parser::Parse("SELECT " + expr_sql + " FROM docs").value();
    auto bound = Binder::Bind(*stmts[0], catalog->View());
    EXPECT_TRUE(bound.ok()) << expr_sql << ": " << bound.status().message();
    auto* sel = static_cast<BoundSelect*>(bound.value().get());
    return std::move(sel->select_list[0].expr);
  }

  std::unique_ptr<BoundExpr> BindWhereExpr(const std::string& where_sql) const {
    auto stmts =
        Parser::Parse("SELECT id FROM docs WHERE " + where_sql).value();
    auto bound = Binder::Bind(*stmts[0], catalog->View());
    EXPECT_TRUE(bound.ok()) << where_sql << ": " << bound.status().message();
    auto* sel = static_cast<BoundSelect*>(bound.value().get());
    return std::move(sel->where_expr);
  }
};

TEST(ExprImmutabilityAndImplicationTest, RejectsVolatileStableAndTimezoneCasts) {
  ValidatorTestEnv env("rocksql_expr_immut_test_1");

  // STABLE / VOLATILE functions must fail with 42P17.
  {
    auto expr = env.BindSelectExpr("now()");
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::INDEX_KEY_EXPR);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_OBJECT_DEFINITION);
  }
  {
    auto expr = env.BindSelectExpr("random()");
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::GENERATED_STORED);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_OBJECT_DEFINITION);
  }

  // Timezone-sensitive CASTs (TIMESTAMPTZ <-> TEXT/DATE/TIMESTAMP, JSONB -> TIMESTAMPTZ).
  for (const std::string& sql :
       {"CAST(ts_tz AS TEXT)", "CAST(ts_tz AS DATE)",
        "CAST(ts_tz AS TIMESTAMP)", "CAST(name AS TIMESTAMPTZ)"}) {
    auto expr = env.BindSelectExpr(sql);
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::INDEX_KEY_EXPR);
    ASSERT_FALSE(res.ok()) << "Expected non-immutable failure for: " << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_OBJECT_DEFINITION) << sql;
  }

  // Deterministic JSONB extraction, integer cast, and string lower() succeed.
  const uint32_t x_cid = env.table->columns[1].col_id;
  const uint32_t doc_cid = env.table->columns[4].col_id;
  {
    auto expr = env.BindSelectExpr("lower(doc ->> 'email')");
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::GENERATED_STORED);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value().referenced_col_ids, (std::vector<uint32_t>{doc_cid}));
  }
  {
    auto expr = env.BindSelectExpr("CAST(doc ->> 'age' AS INT) + x");
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::INDEX_KEY_EXPR);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value().referenced_col_ids,
              (std::vector<uint32_t>{x_cid, doc_cid}));
  }
}

TEST(ExprImmutabilityAndImplicationTest,
     RejectsGeneratedColumnChainingAndSubqueries) {
  ValidatorTestEnv env("rocksql_expr_immut_test_2");

  // Referencing a generated column inside another generated column fails 42P17.
  {
    auto expr = env.BindSelectExpr("lower(gen_email)");
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::GENERATED_STORED);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_OBJECT_DEFINITION);

    // Same expression IS valid as an index key expression.
    auto idx_res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::INDEX_KEY_EXPR);
    ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
    EXPECT_EQ(idx_res.value().referenced_col_ids,
              (std::vector<uint32_t>{env.table->columns[6].col_id}));
  }

  // Subquery inside an index predicate is rejected.
  {
    auto expr = env.BindWhereExpr("EXISTS (SELECT 1 FROM docs)");
    auto res = ValidateImmutableTableExpr(
        *expr, *env.table, ExprConstraintContext::INDEX_PREDICATE);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }
}

TEST(ExprImmutabilityAndImplicationTest,
     CanonicalizesJsonbSubscriptAndCommutativeCmp) {
  ValidatorTestEnv env("rocksql_expr_canon_test");

  // Bind pairs inside a single SELECT so both share the same logical table_index.
  auto stmts = Parser::Parse(
                   "SELECT doc['profile']['email'], "
                   "doc -> 'profile' -> 'email', "
                   "CAST(name AS TEXT), name, "
                   "(5 < x), (x > 5) FROM docs")
                   .value();
  auto bound = Binder::Bind(*stmts[0], env.catalog->View());
  ASSERT_TRUE(bound.ok()) << bound.status().message();
  auto* sel = static_cast<BoundSelect*>(bound.value().get());
  ASSERT_EQ(sel->select_list.size(), 6u);

  EXPECT_TRUE(
      BoundExprEquals(*CanonicalizeExprForIndexMatch(*sel->select_list[0].expr),
                      *CanonicalizeExprForIndexMatch(*sel->select_list[1].expr)));

  EXPECT_TRUE(
      BoundExprEquals(*CanonicalizeExprForIndexMatch(*sel->select_list[2].expr),
                      *CanonicalizeExprForIndexMatch(*sel->select_list[3].expr)));

  EXPECT_TRUE(
      BoundExprEquals(*CanonicalizeExprForIndexMatch(*sel->select_list[4].expr),
                      *CanonicalizeExprForIndexMatch(*sel->select_list[5].expr)));

  // Semantic-drift safety: integer subscripts (`doc[0]`), numeric-string
  // subscripts (`doc['0']`, `doc['-1']`), and dynamic key subscripts MUST NOT
  // be rewritten to type-strict `JSON_GET` (`->`) because `EvalJsonbSubscript`
  // coerces integer strings on arrays and integers on objects while `->` does
  // not.
  auto stmts2 = Parser::Parse(
                    "SELECT doc['0'], doc -> '0', "
                    "       doc['-1'], doc -> '-1', "
                    "       doc[0], doc -> 0, "
                    "       doc[name], doc -> name "
                    "FROM docs")
                    .value();
  auto bound2 = Binder::Bind(*stmts2[0], env.catalog->View());
  ASSERT_TRUE(bound2.ok()) << bound2.status().message();
  auto* sel2 = static_cast<BoundSelect*>(bound2.value().get());
  ASSERT_EQ(sel2->select_list.size(), 8u);
  EXPECT_FALSE(BoundExprEquals(
      *CanonicalizeExprForIndexMatch(*sel2->select_list[0].expr),
      *CanonicalizeExprForIndexMatch(*sel2->select_list[1].expr)));
  EXPECT_FALSE(BoundExprEquals(
      *CanonicalizeExprForIndexMatch(*sel2->select_list[2].expr),
      *CanonicalizeExprForIndexMatch(*sel2->select_list[3].expr)));
  EXPECT_FALSE(BoundExprEquals(
      *CanonicalizeExprForIndexMatch(*sel2->select_list[4].expr),
      *CanonicalizeExprForIndexMatch(*sel2->select_list[5].expr)));
  EXPECT_FALSE(BoundExprEquals(
      *CanonicalizeExprForIndexMatch(*sel2->select_list[6].expr),
      *CanonicalizeExprForIndexMatch(*sel2->select_list[7].expr)));
}

TEST(ExprImmutabilityAndImplicationTest, PredicateImpliesSoundnessMatrix) {
  ValidatorTestEnv env("rocksql_pred_impl_test");

  auto check_implies = [&](const std::string& query_where,
                           const std::string& index_pred) -> bool {
    // Bind both boolean expressions in a single SELECT so column bindings share
    // the same logical table_index naturally.
    auto stmts = Parser::Parse("SELECT (" + query_where + "), (" + index_pred +
                               ") FROM docs")
                     .value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View());
    EXPECT_TRUE(bound.ok()) << query_where << " => " << index_pred << ": "
                            << bound.status().message();
    auto* sel = static_cast<BoundSelect*>(bound.value().get());
    const BoundExpr& q = *sel->select_list[0].expr;
    const BoundExpr& p = *sel->select_list[1].expr;

    std::vector<const BoundExpr*> conjuncts;
    std::function<void(const BoundExpr&)> split_and = [&](const BoundExpr& e) {
      if (e.kind == BoundExprKind::BOOL) {
        const auto& b = static_cast<const BoundBoolExpr&>(e);
        if (b.op == BoolOp::AND) {
          for (const auto& arg : b.args) {
            split_and(*arg);
          }
          return;
        }
      }
      conjuncts.push_back(&e);
    };
    split_and(q);
    return PredicateImplies(conjuncts, p);
  };

  // Positive (sound) implications.
  EXPECT_TRUE(check_implies("x = 5", "x > 0"));
  EXPECT_TRUE(check_implies("x = 5", "x >= 5"));
  EXPECT_TRUE(check_implies("x = 5", "x < 10"));
  EXPECT_TRUE(check_implies("x = 5", "x <> 3"));
  EXPECT_TRUE(check_implies("x >= 10", "x > 0"));
  EXPECT_TRUE(check_implies("x > 5", "x > 0"));
  EXPECT_TRUE(check_implies("x = 5", "x IS NOT NULL"));
  EXPECT_TRUE(check_implies("x > 0", "x IS NOT NULL"));
  EXPECT_TRUE(check_implies("x IN (1, 2, 3)", "x > 0"));
  EXPECT_TRUE(check_implies("x IN (1, 2)", "x IS NOT NULL"));
  EXPECT_TRUE(check_implies("doc @> '{\"a\": 1}'::jsonb", "doc IS NOT NULL"));
  EXPECT_TRUE(check_implies("doc @> '{\"a\": 1}'::jsonb", "doc ? 'a'"));
  EXPECT_TRUE(check_implies("x = 1 OR x = 2", "x > 0"));
  EXPECT_TRUE(check_implies("x = 1", "x = 1 OR y = 2"));
  EXPECT_TRUE(check_implies("x = 5 AND y = 10", "x > 0 AND y >= 10"));

  // Negative (must NOT falsely imply).
  EXPECT_FALSE(check_implies("x > 0", "x > 5"));
  EXPECT_FALSE(check_implies("x >= 0", "x > 0"));
  EXPECT_FALSE(check_implies("x <> 5", "x > 0"));
  EXPECT_FALSE(check_implies("x = 1 OR y = 2", "x > 0"));
  EXPECT_FALSE(check_implies("x = 5", "x > 0 AND y > 0"));
  EXPECT_FALSE(check_implies("x IS NOT NULL", "x > 0"));
  EXPECT_FALSE(check_implies("doc @> '{\"a\": 1}'::jsonb", "doc ? 'b'"));
}

}  // namespace
}  // namespace rocksql
