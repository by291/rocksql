// =============================================================================
// tests/unit/logical_properties_test.cpp — LogicalProperties & CTE Propagation
// Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
}

std::unique_ptr<LogicalPlanNode> BuildLogicalSql(Database& db,
                                                 std::string_view sql) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();
  return std::move(logical).value();
}

std::unique_ptr<LogicalPlanNode> OptimizeSql(Database& db, std::string_view sql,
                                             const OptimizerContext& ctx) {
  auto logical = BuildLogicalSql(db, sql);
  return Planner::OptimizeLogicalPlan(std::move(logical), ctx);
}

const LogicalPlanNode* FindFirstNode(const LogicalPlanNode* node,
                                     LogicalPlanKind kind) {
  if (node == nullptr) {
    return nullptr;
  }
  if (node->kind == kind) {
    return node;
  }
  for (const auto& ch : node->children) {
    if (const LogicalPlanNode* found = FindFirstNode(ch.get(), kind)) {
      return found;
    }
  }
  return nullptr;
}

size_t CountNodes(const LogicalPlanNode* node) {
  if (node == nullptr) {
    return 0;
  }
  size_t total = 1;
  for (const auto& ch : node->children) {
    total += CountNodes(ch.get());
  }
  return total;
}

TEST(LogicalPropertiesTest, BaseScanIndexScanMvccVisibilityAndZeroRowStats) {
  auto dir = FreshTestDir("rocksql_lp_base_mvcc");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t (id INT PRIMARY KEY, u INT UNIQUE, "
         "nn INT NOT NULL, v INT)");
  ExecOk(*sess, "CREATE TABLE keyless (a INT, b INT)");
  ExecOk(*sess, "CREATE TABLE empty_t (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "INSERT INTO t VALUES (1, 10, 100, 1), (2, NULL, 200, 2)");
  ExecOk(*sess, "ANALYZE t");
  ExecOk(*sess, "ANALYZE empty_t");

  // 1. Base scan: PK is strict unique + non-NULL; nullable UNIQUE is
  //    `nulls_distinct == true`; `nn` is non-NULL; `v` is nullable.
  {
    auto tbl = db->catalog()->GetTable("public", "t").value();
    LogicalGet get_t(tbl, {0, 1, 2, 3},
                     {{"id", LogicalType{TypeId::INT4}},
                      {"u", LogicalType{TypeId::INT4}},
                      {"nn", LogicalType{TypeId::INT4}},
                      {"v", LogicalType{TypeId::INT4}}});
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(get_t);

    EXPECT_DOUBLE_EQ(p.estimated_rows, 2.0);
    EXPECT_FALSE(p.known_empty);
    EXPECT_FALSE(p.max_one_row);

    const ColumnBinding b_id = get_t.bindings[0];
    const ColumnBinding b_u = get_t.bindings[1];
    const ColumnBinding b_nn = get_t.bindings[2];
    const ColumnBinding b_v = get_t.bindings[3];

    EXPECT_TRUE(p.IsNonNull(b_id));
    EXPECT_FALSE(p.IsNonNull(b_u));
    EXPECT_TRUE(p.IsNonNull(b_nn));
    EXPECT_FALSE(p.IsNonNull(b_v));

    EXPECT_TRUE(p.HasUniqueKeySubsetOf({b_id}, /*require_strict=*/true));
    EXPECT_FALSE(p.HasUniqueKeySubsetOf({b_u}, /*require_strict=*/true));
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({b_u}, /*require_strict=*/false));
    EXPECT_TRUE(p.Determines({b_id}, b_v, get_t.bindings));
    EXPECT_FALSE(p.Determines({b_u}, b_v, get_t.bindings));
  }

  // 2. MVCC `snapshot_read_ts` gates post-snapshot `CREATE UNIQUE INDEX`.
  {
    ExecOk(*sess, "CREATE UNIQUE INDEX idx_t_v_uniq ON t(v)");
    auto tbl = db->catalog()->GetTable("public", "t").value();
    uint64_t idx_ts = 0;
    for (const auto& idx : tbl->indexes) {
      if (idx.index_name == "idx_t_v_uniq") {
        idx_ts = idx.created_commit_ts;
      }
    }
    ASSERT_GT(idx_ts, 0u);

    LogicalGet get_t(
        tbl, {0, 3},
        {{"id", LogicalType{TypeId::INT4}}, {"v", LogicalType{TypeId::INT4}}});
    const ColumnBinding b_v = get_t.bindings[1];

    // Snapshot BEFORE `idx_t_v_uniq` committed must NOT see `{v}` as unique.
    LogicalPropertyDeriver old_deriver(db->catalog()->View(), idx_ts - 1);
    EXPECT_FALSE(old_deriver.Derive(get_t).HasUniqueKeySubsetOf(
        {b_v}, /*require_strict=*/false));

    // Snapshot AT/AFTER commit sees `{v}` as `nulls_distinct` unique.
    LogicalPropertyDeriver new_deriver(db->catalog()->View(), idx_ts);
    EXPECT_TRUE(new_deriver.Derive(get_t).HasUniqueKeySubsetOf(
        {b_v}, /*require_strict=*/false));
  }

  // 3. Keyless table without projected `_rowid` leaks zero unique keys.
  {
    auto tbl = db->catalog()->GetTable("public", "keyless").value();
    LogicalGet get_k(
        tbl, {0, 1},
        {{"a", LogicalType{TypeId::INT4}}, {"b", LogicalType{TypeId::INT4}}});
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(get_k);
    EXPECT_TRUE(p.unique_keys.empty());
  }

  // 4. `TableStats::row_count == 0` yields `estimated_rows == 0.0` ONLY —
  //    MUST NOT falsely set `known_empty` or `max_one_row`.
  {
    auto tbl = db->catalog()->GetTable("public", "empty_t").value();
    LogicalGet get_e(
        tbl, {0, 1},
        {{"id", LogicalType{TypeId::INT4}}, {"v", LogicalType{TypeId::INT4}}});
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(get_e);
    EXPECT_DOUBLE_EQ(p.estimated_rows, 0.0);
    EXPECT_FALSE(p.known_empty);
    EXPECT_FALSE(p.max_one_row);
  }

  // 5. `INDEX_SCAN`: PK point lookup -> `max_one_row`; NULL constant bound ->
  //    `known_empty`.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, "SELECT id, v FROM t WHERE id = 1", ctx);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*opt);
    EXPECT_TRUE(p.max_one_row);
    EXPECT_FALSE(p.known_empty);

    auto opt_null = OptimizeSql(*db, "SELECT id, v FROM t WHERE FALSE", ctx);
    ASSERT_NE(opt_null, nullptr);
    const LogicalProperties& p_null = deriver.Derive(*opt_null);
    EXPECT_TRUE(p_null.known_empty);
    EXPECT_TRUE(p_null.max_one_row);
    EXPECT_DOUBLE_EQ(p_null.estimated_rows, 0.0);
  }
}

TEST(LogicalPropertiesTest, FilterProjectionFdExactTypesAndClosure) {
  auto dir = FreshTestDir("rocksql_lp_filter_proj_fd");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t ("
         "id INT PRIMARY KEY, u INT UNIQUE, a INT, b INT, "
         "f DOUBLE PRECISION, iv INTERVAL, j JSONB)");

  // 1. Exact FD type discriminator (C4): excludes FLOAT8, INTERVAL, JSONB, and
  //    composites containing them.
  EXPECT_TRUE(IsExactFdType(LogicalType{TypeId::INT4}));
  EXPECT_TRUE(IsExactFdType(LogicalType{TypeId::INT8}));
  EXPECT_TRUE(IsExactFdType(LogicalType{TypeId::TEXT}));
  EXPECT_TRUE(IsExactFdType(LogicalType::Numeric(10, 2)));
  EXPECT_TRUE(IsExactFdType(LogicalType::Array(LogicalType{TypeId::INT4})));
  EXPECT_FALSE(IsExactFdType(LogicalType{TypeId::FLOAT8}));
  EXPECT_FALSE(IsExactFdType(LogicalType{TypeId::INTERVAL}));
  EXPECT_FALSE(IsExactFdType(LogicalType{TypeId::JSONB}));
  EXPECT_FALSE(IsExactFdType(LogicalType::Array(LogicalType{TypeId::FLOAT8})));
  EXPECT_FALSE(
      IsExactFdType(LogicalType::Array(LogicalType{TypeId::INTERVAL})));
  EXPECT_FALSE(IsExactFdType(
      LogicalType::Struct({StructField{"x", LogicalType{TypeId::INT4}},
                           StructField{"j", LogicalType{TypeId::JSONB}}})));

  // 2. `WHERE u IS NOT NULL` promotes `UNIQUE(u)` from `nulls_distinct` to
  //    strict; `WHERE u = 5` strips `u` from key and proves `max_one_row`!
  {
    auto plan_nn =
        BuildLogicalSql(*db, "SELECT u, a FROM t WHERE u IS NOT NULL");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p_nn = deriver.Derive(*plan_nn);
    EXPECT_TRUE(p_nn.IsNonNull(plan_nn->bindings[0]));
    EXPECT_TRUE(p_nn.HasUniqueKeySubsetOf({plan_nn->bindings[0]},
                                          /*require_strict=*/true));

    auto plan_eq = BuildLogicalSql(*db, "SELECT u, a FROM t WHERE u = 5");
    const LogicalProperties& p_eq = deriver.Derive(*plan_eq);
    EXPECT_TRUE(p_eq.max_one_row);
    EXPECT_TRUE(p_eq.IsConstant(plan_eq->bindings[0]));

    // `WHERE u IS NULL` must NOT strip `u` from PG `NULLS DISTINCT` UNIQUE!
    auto plan_null = BuildLogicalSql(*db, "SELECT u, a FROM t WHERE u IS NULL");
    const LogicalProperties& p_null = deriver.Derive(*plan_null);
    EXPECT_FALSE(p_null.max_one_row);
  }

  // 3. Projection FD & lossless cast key preservation:
  //    - `SELECT id::BIGINT, a, a + 1, a AS a2, f, f::TEXT, iv, iv::TEXT, j, j::TEXT`
  {
    auto plan = BuildLogicalSql(
        *db,
        "SELECT id::BIGINT AS id8, a, a + 1 AS a_plus, a AS a2, "
        "       f, f::TEXT AS ft, iv, iv::TEXT AS ivt, j, j::TEXT AS jt "
        "FROM t");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    const auto& b = plan->bindings;
    ASSERT_EQ(b.size(), 10u);

    // Lossless `INT4 -> INT8` cast preserves strict uniqueness & non-NULL.
    EXPECT_TRUE(p.IsNonNull(b[0]));
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({b[0]}, /*require_strict=*/true));

    // Exact-type computed expr & duplicate alias FDs hold.
    EXPECT_TRUE(p.Determines({b[1]}, b[2], b));  // a -> a + 1
    EXPECT_TRUE(p.Determines({b[1]}, b[3], b));  // a -> a2
    EXPECT_TRUE(p.Determines({b[3]}, b[1], b));  // a2 -> a

    // Non-exact types (`FLOAT8`, `INTERVAL`, `JSONB`) must NOT derive
    // `{col} -> {col::TEXT}` FDs (C4)!
    EXPECT_FALSE(p.Determines({b[4]}, b[5], b));  // f -/-> f::TEXT
    EXPECT_FALSE(p.Determines({b[6]}, b[7], b));  // iv -/-> iv::TEXT
    EXPECT_FALSE(p.Determines({b[8]}, b[9], b));  // j -/-> j::TEXT
  }
}

TEST(LogicalPropertiesTest,
     AllJoinTypesCompositeNullsDistinctAndInljIsolation) {
  auto dir = FreshTestDir("rocksql_lp_joins");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE l (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE r (id INT PRIMARY KEY, u INT UNIQUE, v INT)");
  ExecOk(*sess, "INSERT INTO l VALUES (1, 10, 1), (2, 20, 2)");
  ExecOk(*sess, "INSERT INTO r VALUES (10, 100, 1), (20, 200, 2)");
  ExecOk(*sess, "ANALYZE l");
  ExecOk(*sess, "ANALYZE r");

  // 1. C1: `L LEFT JOIN R ON R.v > 0` with nullable `R.u UNIQUE`:
  //    composite key `{L.id, R.u}` MUST keep `nulls_distinct == true`!
  {
    auto plan =
        BuildLogicalSql(*db, "SELECT l.id, r.u FROM l LEFT JOIN r ON r.v > 0");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    const ColumnBinding b_lid = plan->bindings[0];
    const ColumnBinding b_ru = plan->bindings[1];

    EXPECT_TRUE(p.IsNonNull(b_lid));
    EXPECT_FALSE(p.IsNonNull(b_ru));
    EXPECT_FALSE(
        p.HasUniqueKeySubsetOf({b_lid, b_ru}, /*require_strict=*/true));
    EXPECT_TRUE(
        p.HasUniqueKeySubsetOf({b_lid, b_ru}, /*require_strict=*/false));
  }

  // 2. `L LEFT JOIN R ON l.k = r.u`: SQL `=` rejects NULLs on `r.u`, so
  //    `MatchesAtMostOneRow(r)` holds even for `nulls_distinct` `UNIQUE(u)`
  //    -> `{l.id}` stays a strict unique key of the LEFT JOIN!
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.v FROM l LEFT JOIN r ON l.k = r.u");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({plan->bindings[0]}, true));
  }

  // 3. `L LEFT JOIN R ON l.k IS NOT DISTINCT FROM r.u`: `IS NOT DISTINCT FROM`
  //    can match multiple NULL rows of `UNIQUE(u)` -> `{l.id}` is NOT unique!
  {
    auto plan = BuildLogicalSql(
        *db,
        "SELECT l.id, r.v FROM l LEFT JOIN r ON l.k IS NOT DISTINCT FROM r.u");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_FALSE(p.HasUniqueKeySubsetOf({plan->bindings[0]}, true));
  }

  // 4. I1: `(VALUES (1)) FULL JOIN (VALUES (2)) ON FALSE` can emit 2 rows, so
  //    `max_one_row` MUST be `false`!
  {
    auto plan = BuildLogicalSql(*db,
                                "SELECT a.x, b.y FROM (VALUES (1)) AS a(x) "
                                "FULL JOIN (VALUES (2)) AS b(y) ON FALSE");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_FALSE(p.max_one_row);
    EXPECT_FALSE(p.known_empty);
  }

  // 5. `FULL JOIN` with strict non-NULL PKs on both sides yields strict
  //    composite `{l.id, r.id}`, and neither side is `non_null_bindings`.
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.id FROM l FULL JOIN r ON l.k = r.id");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_FALSE(p.IsNonNull(plan->bindings[0]));
    EXPECT_FALSE(p.IsNonNull(plan->bindings[1]));
    EXPECT_TRUE(
        p.HasUniqueKeySubsetOf({plan->bindings[0], plan->bindings[1]}, true));
  }

  // 6. I2: `LEFT` `INDEX_NESTED_LOOP_JOIN` with inner residual filter must NOT
  //    mark inner columns as non-NULL!
  {
    LogicalPropertyDeriver deriver(db->catalog()->View());
    auto tbl_l = db->catalog()->GetTable("public", "l").value();
    auto tbl_r = db->catalog()->GetTable("public", "r").value();
    auto outer = std::make_unique<LogicalGet>(
        tbl_l, std::vector<uint32_t>{0, 1},
        std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}},
                                  {"k", LogicalType{TypeId::INT4}}});
    const ColumnBinding outer_k = outer->bindings[1];

    auto inner = std::make_unique<LogicalGet>(
        tbl_r, std::vector<uint32_t>{0, 2},
        std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}},
                                  {"v", LogicalType{TypeId::INT4}}});
    const ColumnBinding inner_id = inner->bindings[0];
    const ColumnBinding inner_v = inner->bindings[1];
    auto eq_cond = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(outer_k, LogicalType{TypeId::INT4},
                                             "k"),
        std::make_unique<BoundColumnRefExpr>(inner_id,
                                             LogicalType{TypeId::INT4}, "id"));
    auto inner_res = std::make_unique<BoundBinaryExpr>(
        BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(inner_v, LogicalType{TypeId::INT4},
                                             "v"),
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(0)));
    auto full_cond = std::make_unique<BoundBoolExpr>(
        BoolOp::AND, std::move(eq_cond), std::move(inner_res));

    LogicalJoin left_join(JoinType::LEFT, std::move(full_cond),
                          std::move(outer), std::move(inner));

    const LogicalProperties& p = deriver.Derive(left_join);
    EXPECT_TRUE(p.IsNonNull(left_join.bindings[0]));   // l.id (outer PK)
    EXPECT_FALSE(p.IsNonNull(left_join.bindings[2]));  // r.id (NULL-padded!)
    EXPECT_FALSE(p.IsNonNull(left_join.bindings[3]));  // r.v (NULL-padded!)
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({left_join.bindings[0]}, true));
  }
}

TEST(LogicalPropertiesTest, AggregateRollupWindowNtileDistinctUnionSetOpLimit) {
  auto dir = FreshTestDir("rocksql_lp_ops");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t (id INT PRIMARY KEY, a INT NOT NULL, b INT)");
  ExecOk(*sess,
         "INSERT INTO t SELECT g, g % 5, g FROM generate_series(1, 100) AS g");
  ExecOk(*sess, "ANALYZE t");

  // 1. C2: `WHERE FALSE GROUP BY ROLLUP(a)` emits 1 grand-total row -> MUST
  //    NOT be `known_empty`! Conversely `WHERE FALSE GROUP BY a` IS empty.
  {
    auto rollup_empty = BuildLogicalSql(
        *db, "SELECT a, COUNT(*) FROM t WHERE FALSE GROUP BY ROLLUP(a)");
    LogicalPropertyDeriver d1(db->catalog()->View());
    const LogicalProperties& p_roll = d1.Derive(*rollup_empty);
    EXPECT_FALSE(p_roll.known_empty);
    EXPECT_TRUE(p_roll.max_one_row);
    EXPECT_DOUBLE_EQ(p_roll.estimated_rows, 1.0);
    // `a` is rolled up to NULL in `()`, so `a` is nullable, while `COUNT(*)`
    // is non-NULL!
    EXPECT_FALSE(p_roll.IsNonNull(rollup_empty->bindings[0]));
    EXPECT_TRUE(p_roll.IsNonNull(rollup_empty->bindings[1]));

    auto gb_empty = BuildLogicalSql(
        *db, "SELECT a, COUNT(*) FROM t WHERE FALSE GROUP BY a");
    LogicalPropertyDeriver d2(db->catalog()->View());
    const LogicalProperties& p_gb = d2.Derive(*gb_empty);
    EXPECT_TRUE(p_gb.known_empty);
    EXPECT_DOUBLE_EQ(p_gb.estimated_rows, 0.0);
  }

  // 2. C3: `WINDOW`: `ROW_NUMBER()` is non-NULL & strict unique key;
  //    `NTILE(b)` (nullable arg) is nullable, while `NTILE(4)` is non-NULL!
  {
    auto win_plan =
        BuildLogicalSql(*db,
                        "SELECT ROW_NUMBER() OVER (ORDER BY id) AS rn, "
                        "       NTILE(b) OVER (ORDER BY id) AS nt_null, "
                        "       NTILE(4) OVER (ORDER BY id) AS nt_const "
                        "FROM t");
    LogicalPropertyDeriver d(db->catalog()->View());
    const LogicalProperties& p = d.Derive(*win_plan);
    EXPECT_TRUE(p.IsNonNull(win_plan->bindings[0]));
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({win_plan->bindings[0]}, true));
    EXPECT_FALSE(p.IsNonNull(win_plan->bindings[1]));  // NTILE(nullable b)
    EXPECT_TRUE(p.IsNonNull(win_plan->bindings[2]));   // NTILE(4)
  }

  // 3. I4: `DISTINCT` over PK keeps 100.0 rows (no 0.7x shrinkage); `DISTINCT`
  //    over non-unique `b` applies 0.7x.
  {
    auto dist_pk = BuildLogicalSql(*db, "SELECT DISTINCT id FROM t");
    LogicalPropertyDeriver d1(db->catalog()->View());
    EXPECT_DOUBLE_EQ(d1.Derive(*dist_pk).estimated_rows, 100.0);

    auto dist_b = BuildLogicalSql(*db, "SELECT DISTINCT b FROM t");
    LogicalPropertyDeriver d2(db->catalog()->View());
    EXPECT_DOUBLE_EQ(d2.Derive(*dist_b).estimated_rows, 70.0);
  }

  // 4. M1 & I4: `UNION` of two 1-row `VALUES` is NOT `max_one_row`; `INTERSECT`
  //    takes the UNION of non-null positions and inherits `max_one_row`;
  //    `LIMIT 0` and `LIMIT 1 OFFSET 1` over `max_one_row` -> `known_empty`.
  {
    auto u2 = BuildLogicalSql(*db, "VALUES (1) UNION ALL VALUES (2)");
    LogicalPropertyDeriver d1(db->catalog()->View());
    const LogicalProperties& pu = d1.Derive(*u2);
    EXPECT_FALSE(pu.max_one_row);
    EXPECT_DOUBLE_EQ(pu.estimated_rows, 2.0);
    EXPECT_TRUE(pu.IsNonNull(u2->bindings[0]));

    auto inter = BuildLogicalSql(
        *db, "SELECT b FROM t INTERSECT SELECT a FROM t WHERE id = 1");
    LogicalPropertyDeriver d2(db->catalog()->View());
    const LogicalProperties& pi = d2.Derive(*inter);
    EXPECT_TRUE(pi.IsNonNull(inter->bindings[0]));  // `a` is NOT NULL!
    EXPECT_TRUE(pi.max_one_row);  // right side is max_one_row!

    auto lim0 = BuildLogicalSql(*db, "SELECT id FROM t LIMIT 0");
    LogicalPropertyDeriver d3(db->catalog()->View());
    EXPECT_TRUE(d3.Derive(*lim0).known_empty);

    auto lim_skip =
        BuildLogicalSql(*db, "SELECT id FROM t WHERE id = 1 LIMIT 5 OFFSET 1");
    LogicalPropertyDeriver d4(db->catalog()->View());
    EXPECT_TRUE(d4.Derive(*lim_skip).known_empty);

    // 0-column table-less `SELECT 1` has `max_one_row` and never emits empty
    // `UniqueKey{{}, false}` (M3).
    auto scalar_one = BuildLogicalSql(*db, "SELECT 1");
    LogicalPropertyDeriver d5(db->catalog()->View());
    const LogicalProperties& ps = d5.Derive(*scalar_one);
    EXPECT_TRUE(ps.max_one_row);
    for (const UniqueKey& k : ps.unique_keys) {
      EXPECT_FALSE(k.columns.empty());
    }
  }
}

TEST(LogicalPropertiesTest, CteRecursiveCtePropagationAndLinearCaching) {
  auto dir = FreshTestDir("rocksql_lp_cte_cache");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE big (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess,
         "INSERT INTO big SELECT g, g % 10, g "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(*sess, "ANALYZE big");

  // 1. Materialized CTE with two scans (`c1`, `c2`) propagates real 2000 rows,
  //    column stats, PK strict uniqueness, and non-NULLs to BOTH consumers with
  //    distinct `table_index`es, and hits O(N) cache with 0 extra misses!
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt =
        OptimizeSql(*db,
                    "WITH c AS MATERIALIZED (SELECT id, k FROM big) "
                    "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id",
                    ctx);

    LogicalPropertyDeriver deriver(db->catalog()->View());
    (void)deriver.Derive(*opt);
    const size_t total_nodes = CountNodes(opt.get());
    EXPECT_EQ(deriver.cache_misses(), total_nodes);

    // Find a `LogicalCteScan` under the `CTE_ANCHOR` consumer and verify its
    // cached properties match the 2000-row producer (NOT hardcoded 100.0!).
    const LogicalPlanNode* cte_scan =
        FindFirstNode(opt.get(), LogicalPlanKind::CTE_SCAN);
    ASSERT_NE(cte_scan, nullptr);
    const uint64_t misses_before = deriver.cache_misses();
    const LogicalProperties& scan_props = deriver.Derive(*cte_scan);
    EXPECT_EQ(deriver.cache_misses(), misses_before);
    EXPECT_GT(deriver.cache_hits(), 0u);
    EXPECT_DOUBLE_EQ(scan_props.estimated_rows, 2000.0);
    EXPECT_TRUE(scan_props.IsNonNull(cte_scan->bindings[0]));
    EXPECT_TRUE(scan_props.HasUniqueKeySubsetOf({cte_scan->bindings[0]}, true));
    EXPECT_TRUE(scan_props.column_stats.contains(cte_scan->bindings[0]));

    // Passing pre-warmed `deriver` into `CostModel::EstimateLogicalPlan` incurs
    // ZERO additional cache misses!
    ctx.logical_props = &deriver;
    (void)CostModel::EstimateLogicalPlan(*opt, ctx);
    EXPECT_EQ(deriver.cache_misses(), misses_before);
  }

  // 2. Materialized recursive CTE: `CTE_ANCHOR(id)` wrapping
  //    `RECURSIVE_UNION(id)` keeps `cte_producers` and `work_table_producers`
  //    cleanly separated (no collision on shared `cte_id`).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt =
        OptimizeSql(*db,
                    "WITH RECURSIVE r(n) AS ("
                    "  SELECT id FROM big WHERE id <= 5 "
                    "  UNION ALL "
                    "  SELECT n + 1 FROM r WHERE n < 10"
                    ") SELECT r1.n, r2.n FROM r r1 JOIN r r2 ON r1.n = r2.n",
                    ctx);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& root_p = deriver.Derive(*opt);
    EXPECT_FALSE(root_p.known_empty);
    const LogicalPlanNode* wt_scan =
        FindFirstNode(opt.get(), LogicalPlanKind::WORK_TABLE_SCAN);
    ASSERT_NE(wt_scan, nullptr);
    const LogicalProperties& wt_p = deriver.Derive(*wt_scan);
    // Anchor has ~5 rows (not hardcoded 100.0!).
    EXPECT_LT(wt_p.estimated_rows, 50.0);
  }

  // 3. C5: `ResolvePhysicalColumnSources` penetrates a `PhysicalCteAnchorNode`
  //    sitting BELOW a parent operator (e.g., CTE inside derived table joined
  //    externally) and preserves producer `pinned_constant` & column stats!
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(
        *db,
        "SELECT sub.id, sub.k FROM ("
        "  WITH c AS MATERIALIZED (SELECT id, k FROM big WHERE k = 3) "
        "  SELECT id, k FROM c"
        ") sub",
        ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();
    const auto srcs =
        CostModel::ResolvePhysicalColumnSources(*phys.value(), ctx);
    ASSERT_EQ(srcs.size(), 2u);
    ASSERT_TRUE(srcs[1].pinned_constant.has_value());
    EXPECT_EQ(srcs[1].pinned_constant->GetInt4(), 3);
  }
}

TEST(ReviewFindingsRegressionSuite, ValuesAndUnionUsePgSemanticEquality) {
  auto dir = FreshTestDir("rocksql_lp_rev_pg_eq");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();

  // 1. VALUES with `'NaN'::float8` duplicates -> `ndv == 1` & pinned constant.
  {
    auto plan = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db, "VALUES ('NaN'::DOUBLE PRECISION), ('NaN'::DOUBLE PRECISION)"));
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    const ColumnBinding b0 = plan->bindings[0];
    ASSERT_TRUE(p.column_stats.contains(b0));
    const ColumnStatSource& src = p.column_stats.at(b0);
    ASSERT_NE(src.col_stats, nullptr);
    EXPECT_EQ(src.col_stats->ndv, 1u);
    ASSERT_TRUE(src.pinned_constant.has_value());
    EXPECT_TRUE(std::isnan(src.pinned_constant->GetFloat8()));
  }

  // 2. VALUES with `'1 day'::interval` and `'24 hours'::interval` -> equal in
  //    PG `ComparePgInterval`, so `ndv == 1` & pinned constant preserved.
  {
    auto plan = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db, "VALUES (INTERVAL '1 day'), (INTERVAL '24 hours')"));
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    const ColumnBinding b0 = plan->bindings[0];
    ASSERT_TRUE(p.column_stats.contains(b0));
    const ColumnStatSource& src = p.column_stats.at(b0);
    ASSERT_NE(src.col_stats, nullptr);
    EXPECT_EQ(src.col_stats->ndv, 1u);
    EXPECT_TRUE(src.pinned_constant.has_value());
  }

  // 3. UNION ALL of two `'NaN'::float8` branches preserves `pinned_constant`.
  {
    auto plan = FoldConstantsAndSimplifyPlan(
        BuildLogicalSql(*db,
                        "SELECT 'NaN'::DOUBLE PRECISION "
                        "UNION ALL "
                        "SELECT 'NaN'::DOUBLE PRECISION"));
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    const ColumnBinding b0 = plan->bindings[0];
    ASSERT_TRUE(p.column_stats.contains(b0));
    ASSERT_TRUE(p.column_stats.at(b0).pinned_constant.has_value());
    EXPECT_TRUE(std::isnan(p.column_stats.at(b0).pinned_constant->GetFloat8()));
  }

  // 4. UNION ALL of `'1 day'` and `'24 hours'` preserves `pinned_constant`.
  {
    auto plan = FoldConstantsAndSimplifyPlan(
        BuildLogicalSql(*db,
                        "SELECT INTERVAL '1 day' "
                        "UNION ALL "
                        "SELECT INTERVAL '24 hours'"));
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& p = deriver.Derive(*plan);
    const ColumnBinding b0 = plan->bindings[0];
    ASSERT_TRUE(p.column_stats.contains(b0));
    EXPECT_TRUE(p.column_stats.at(b0).pinned_constant.has_value());
  }
}

TEST(ReviewFindingsRegressionSuite,
     LimitKnownEmptyAlignmentLogicalAndPhysical) {
  auto dir = FreshTestDir("rocksql_lp_rev_limit_empty");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // Intentionally do NOT run `ANALYZE`: default row estimate is 1000, so
  // `WHERE id = 1` has `estimated_rows > 1` on `LogicalFilter` while
  // `max_one_row == true` proves `LIMIT 5 OFFSET 1` is `known_empty`.
  ExecOk(*sess, "CREATE TABLE u_pk (id INT PRIMARY KEY, v INT)");

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();

  // 1. Plain `LIMIT 5 OFFSET 1` over un-analyzed PK lookup.
  {
    auto logical = BuildLogicalSql(
        *db, "SELECT id, v FROM u_pk WHERE id = 1 LIMIT 5 OFFSET 1");
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& lp = deriver.Derive(*logical);
    EXPECT_TRUE(lp.known_empty);
    EXPECT_DOUBLE_EQ(lp.estimated_rows, 0.0);

    const CostEstimate logical_est =
        CostModel::EstimateLogicalPlan(*logical, ctx);
    EXPECT_DOUBLE_EQ(logical_est.rows, 0.0);

    auto phys = Planner::CreatePhysicalPlan(*logical, ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();
    EXPECT_DOUBLE_EQ(phys.value()->estimated_rows, 0.0);
  }

  // 2. Fused `TopN` (`ORDER BY v LIMIT 5 OFFSET 1`) over un-analyzed PK lookup.
  {
    auto logical = BuildLogicalSql(
        *db, "SELECT id FROM u_pk WHERE id = 1 ORDER BY v LIMIT 5 OFFSET 1");
    auto phys = Planner::CreatePhysicalPlan(*logical, ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();
    EXPECT_DOUBLE_EQ(phys.value()->estimated_rows, 0.0);
  }
}

TEST(ReviewFindingsRegressionSuite,
     PhysicalIndexScanNullConstantBoundYieldsZeroRows) {
  auto dir = FreshTestDir("rocksql_lp_rev_idx_null");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();
  ExecOk(*sess, "CREATE TABLE u_t (id INT PRIMARY KEY, v INT)");

  auto tbl = db->catalog()->GetTable("public", "u_t").value();
  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();

  // 1. Equality prefix with NULL constant (no TableStats).
  {
    PhysicalIndexScanSpec spec;
    PhysicalIndexScanRange rng;
    rng.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::Null(TypeId::INT4)));
    rng.is_point_lookup = true;
    spec.ranges.push_back(std::move(rng));

    PhysicalIndexScanNode phys(
        tbl, std::move(spec), {0, 1},
        {{"id", LogicalType{TypeId::INT4}}, {"v", LogicalType{TypeId::INT4}}});
    const CostEstimate est = CostModel::EstimatePhysicalNode(phys, ctx);
    EXPECT_DOUBLE_EQ(est.rows, 0.0);
  }

  // 2. Range bound (`range_low`) with NULL constant (no TableStats).
  {
    PhysicalIndexScanSpec spec;
    PhysicalIndexScanRange rng;
    rng.range_low = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::Null(TypeId::INT4)),
        /*inclusive=*/true};
    spec.ranges.push_back(std::move(rng));

    PhysicalIndexScanNode phys(
        tbl, std::move(spec), {0, 1},
        {{"id", LogicalType{TypeId::INT4}}, {"v", LogicalType{TypeId::INT4}}});
    const CostEstimate est = CostModel::EstimatePhysicalNode(phys, ctx);
    EXPECT_DOUBLE_EQ(est.rows, 0.0);
  }
}

TEST(ReviewFindingsRegressionSuite,
     SpecEdgeCasesJoinsVolatilityNestingAndPhysicalParity) {
  auto dir = FreshTestDir("rocksql_lp_rev_edges");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE l (id INT PRIMARY KEY, a INT NOT NULL, b INT, "
         "c INT, d INT)");
  ExecOk(*sess, "CREATE TABLE r (id INT PRIMARY KEY, u INT UNIQUE, v INT)");
  ExecOk(*sess, "CREATE INDEX idx_l_ab ON l(a, b)");
  ExecOk(*sess,
         "INSERT INTO l SELECT g, g, g, g, g FROM generate_series(1, 50) AS g");
  ExecOk(*sess,
         "INSERT INTO r SELECT g, g, g FROM generate_series(1, 50) AS g");
  ExecOk(*sess, "ANALYZE l");
  ExecOk(*sess, "ANALYZE r");

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();

  // 1. RIGHT JOIN preserves right-side non-NULL & unique key when left matches
  //    at most one row (`l.id = r.id`), while left becomes nullable.
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.id FROM l RIGHT JOIN r ON l.id = r.id");
    LogicalPropertyDeriver d(db->catalog()->View());
    const LogicalProperties& p = d.Derive(*plan);
    EXPECT_FALSE(p.IsNonNull(plan->bindings[0]));  // l.id nullable
    EXPECT_TRUE(p.IsNonNull(plan->bindings[1]));   // r.id non-NULL
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({plan->bindings[1]}, true));
  }

  // 2. SEMI / ANTI / MARK / SINGLE joins produced by decorrelation.
  {
    auto semi_opt = OptimizeSql(
        *db,
        "SELECT l.id FROM l WHERE EXISTS (SELECT 1 FROM r WHERE r.id = l.id)",
        ctx);
    LogicalPropertyDeriver d1(db->catalog()->View());
    const LogicalProperties& p_semi = d1.Derive(*semi_opt);
    EXPECT_TRUE(p_semi.IsNonNull(semi_opt->bindings[0]));
    EXPECT_TRUE(p_semi.HasUniqueKeySubsetOf({semi_opt->bindings[0]}, true));

    // Empty right side of SEMI -> known_empty; empty right side of ANTI ->
    // preserves left!
    auto tbl_l = db->catalog()->GetTable("public", "l").value();
    {
      auto left = std::make_unique<LogicalGet>(
          tbl_l, std::vector<uint32_t>{0},
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}});
      auto right = std::make_unique<LogicalValues>(
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}},
          std::vector<std::vector<std::unique_ptr<BoundExpr>>>{});
      auto cond = std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(left->bindings[0],
                                               LogicalType{TypeId::INT4}, "id"),
          std::make_unique<BoundColumnRefExpr>(
              right->bindings[0], LogicalType{TypeId::INT4}, "id"));
      LogicalJoin semi_empty(JoinType::SEMI, std::move(cond), std::move(left),
                             std::move(right));
      LogicalPropertyDeriver d2(db->catalog()->View());
      EXPECT_TRUE(d2.Derive(semi_empty).known_empty);
    }
    {
      auto left = std::make_unique<LogicalGet>(
          tbl_l, std::vector<uint32_t>{0},
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}});
      auto right = std::make_unique<LogicalValues>(
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}},
          std::vector<std::vector<std::unique_ptr<BoundExpr>>>{});
      auto cond = std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(left->bindings[0],
                                               LogicalType{TypeId::INT4}, "id"),
          std::make_unique<BoundColumnRefExpr>(
              right->bindings[0], LogicalType{TypeId::INT4}, "id"));
      LogicalJoin anti_empty(JoinType::ANTI, std::move(cond), std::move(left),
                             std::move(right));
      LogicalPropertyDeriver d3(db->catalog()->View());
      const LogicalProperties& p_anti = d3.Derive(anti_empty);
      EXPECT_FALSE(p_anti.known_empty);
      EXPECT_TRUE(p_anti.HasUniqueKeySubsetOf({anti_empty.bindings[0]}, true));
    }

    // Scalar subquery -> SINGLE join preserves left uniqueness & non-NULL.
    auto single_opt = OptimizeSql(
        *db, "SELECT l.id, (SELECT r.v FROM r WHERE r.id = l.id) AS rv FROM l",
        ctx);
    LogicalPropertyDeriver d4(db->catalog()->View());
    const LogicalProperties& p_single = d4.Derive(*single_opt);
    EXPECT_TRUE(p_single.IsNonNull(single_opt->bindings[0]));
    EXPECT_TRUE(p_single.HasUniqueKeySubsetOf({single_opt->bindings[0]}, true));
  }

  // 3. Explicit 2VL & 3VL MARK join + `R.known_empty` non-null mark column.
  {
    auto tbl_l = db->catalog()->GetTable("public", "l").value();
    auto tbl_r = db->catalog()->GetTable("public", "r").value();
    auto make_mark_join = [&](bool is_three_valued, bool right_empty) {
      auto left = std::make_unique<LogicalGet>(
          tbl_l, std::vector<uint32_t>{0},
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}});
      std::unique_ptr<LogicalPlanNode> right;
      if (right_empty) {
        right = std::make_unique<LogicalValues>(
            std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}},
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{});
      } else {
        right = std::make_unique<LogicalGet>(
            tbl_r, std::vector<uint32_t>{0},
            std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}});
      }
      auto cond = std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(left->bindings[0],
                                               LogicalType{TypeId::INT4}, "id"),
          std::make_unique<BoundColumnRefExpr>(
              right->bindings[0], LogicalType{TypeId::INT4}, "id"));
      const ColumnBinding mark_b{9999, 0};
      return std::make_unique<LogicalJoin>(JoinType::MARK, std::move(cond),
                                           std::move(left), std::move(right),
                                           mark_b, "__mark", /*m_test=*/nullptr,
                                           /*m_null_aware=*/is_three_valued);
    };

    LogicalPropertyDeriver d(db->catalog()->View());
    auto j2vl =
        make_mark_join(/*is_three_valued=*/false, /*right_empty=*/false);
    const LogicalProperties& p2 = d.Derive(*j2vl);
    EXPECT_TRUE(p2.IsNonNull(j2vl->bindings.back()));  // 2VL mark is non-NULL

    auto j3vl = make_mark_join(/*is_three_valued=*/true, /*right_empty=*/false);
    const LogicalProperties& p3 = d.Derive(*j3vl);
    EXPECT_FALSE(p3.IsNonNull(j3vl->bindings.back()));  // 3VL mark can be NULL

    auto j3vl_empty =
        make_mark_join(/*is_three_valued=*/true, /*right_empty=*/true);
    const LogicalProperties& p3e = d.Derive(*j3vl_empty);
    // Empty right side means `col IN ()` is always FALSE (never NULL).
    EXPECT_TRUE(p3e.IsNonNull(j3vl_empty->bindings.back()));
  }

  // 4. INLJ `SEMI` and `ANTI` preserve outer schema & strict unique key.
  {
    auto tbl_l = db->catalog()->GetTable("public", "l").value();
    auto tbl_r = db->catalog()->GetTable("public", "r").value();
    for (JoinType jt : {JoinType::SEMI, JoinType::ANTI}) {
      auto outer = std::make_unique<LogicalGet>(
          tbl_l, std::vector<uint32_t>{0, 1},
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}},
                                    {"a", LogicalType{TypeId::INT4}}});
      auto inner = std::make_unique<LogicalGet>(
          tbl_r, std::vector<uint32_t>{0},
          std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}});
      auto cond = std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(outer->bindings[1],
                                               LogicalType{TypeId::INT4}, "a"),
          std::make_unique<BoundColumnRefExpr>(
              inner->bindings[0], LogicalType{TypeId::INT4}, "id"));

      LogicalJoin semi_anti_join(jt, std::move(cond), std::move(outer),
                                 std::move(inner));
      LogicalPropertyDeriver d(db->catalog()->View());
      const LogicalProperties& p = d.Derive(semi_anti_join);
      EXPECT_EQ(semi_anti_join.bindings.size(), 2u);
      EXPECT_TRUE(p.IsNonNull(semi_anti_join.bindings[0]));
      EXPECT_TRUE(p.HasUniqueKeySubsetOf({semi_anti_join.bindings[0]}, true));
    }
  }

  // 5. VOLATILE (`random()`) must NOT produce FDs in `PROJECTION` or `FILTER`.
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT a, a + random() AS rval FROM l WHERE b = random()::INT");
    LogicalPropertyDeriver d(db->catalog()->View());
    const LogicalProperties& p = d.Derive(*plan);
    EXPECT_FALSE(
        p.Determines({plan->bindings[0]}, plan->bindings[1], plan->bindings));
  }

  // 6. Nested CTEs (`b` reading materialized `a`) propagate real 50 rows & PK.
  {
    auto opt = OptimizeSql(*db,
                           "WITH a AS MATERIALIZED (SELECT id, a FROM l), "
                           "     b AS MATERIALIZED (SELECT id, a FROM a) "
                           "SELECT id, a FROM b",
                           ctx);
    LogicalPropertyDeriver d(db->catalog()->View());
    const LogicalProperties& p = d.Derive(*opt);
    EXPECT_DOUBLE_EQ(p.estimated_rows, 50.0);
    EXPECT_TRUE(p.IsNonNull(opt->bindings[0]));
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({opt->bindings[0]}, true));
  }

  // 7. Multi-alias projection remapping (`id AS id1, id AS id2`) and multi-step
  //    Armstrong `Closure` transitivity (`a = b AND b = c AND c = d`).
  {
    auto alias_plan =
        BuildLogicalSql(*db, "SELECT id AS id1, id AS id2 FROM l");
    LogicalPropertyDeriver d1(db->catalog()->View());
    const LogicalProperties& pa = d1.Derive(*alias_plan);
    EXPECT_TRUE(pa.HasUniqueKeySubsetOf({alias_plan->bindings[0]}, true));
    EXPECT_TRUE(pa.HasUniqueKeySubsetOf({alias_plan->bindings[1]}, true));

    auto chain_plan = BuildLogicalSql(
        *db, "SELECT a, b, c, d FROM l WHERE a = b AND b = c AND c = d");
    LogicalPropertyDeriver d2(db->catalog()->View());
    const LogicalProperties& pc = d2.Derive(*chain_plan);
    EXPECT_TRUE(pc.Determines({chain_plan->bindings[0]},
                              chain_plan->bindings[3], chain_plan->bindings));
  }

  // 8. Multi-range `INDEX_SCAN` common-prefix non-NULLs:
  //    nullable `(x, y)` index where range 1 constrains `(x, y)` and range 2
  //    constrains `(x)` -> only `x` is guaranteed non-NULL across ALL ranges!
  {
    ExecOk(*sess, "CREATE TABLE m (id INT PRIMARY KEY, x INT, y INT)");
    ExecOk(*sess, "CREATE INDEX idx_m_xy ON m(x, y)");
    auto tbl_m = db->catalog()->GetTable("public", "m").value();
    const IndexCatalogEntry* idx_xy = nullptr;
    for (const auto& idx : tbl_m->indexes) {
      if (idx.index_name == "idx_m_xy") {
        idx_xy = &idx;
      }
    }
    ASSERT_NE(idx_xy, nullptr);

    auto get_m = std::make_unique<LogicalGet>(
        tbl_m, std::vector<uint32_t>{1, 2},
        std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}},
                                  {"y", LogicalType{TypeId::INT4}}});
    const ColumnBinding bx = get_m->bindings[0];
    const ColumnBinding by = get_m->bindings[1];
    auto b1 = std::make_unique<BoundBoolExpr>(
        BoolOp::AND,
        std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<BoundColumnRefExpr>(bx, LogicalType{TypeId::INT4},
                                                 "x"),
            std::make_unique<BoundConstantExpr>(Value::MakeInt4(1))),
        std::make_unique<BoundBinaryExpr>(
            BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
            std::make_unique<BoundColumnRefExpr>(by, LogicalType{TypeId::INT4},
                                                 "y"),
            std::make_unique<BoundConstantExpr>(Value::MakeInt4(5))));
    auto b2 = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(bx, LogicalType{TypeId::INT4},
                                             "x"),
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(2)));
    LogicalFilter filter_m(std::make_unique<BoundBoolExpr>(
                               BoolOp::OR, std::move(b1), std::move(b2)),
                           std::move(get_m));
    LogicalPropertyDeriver d(db->catalog()->View());
    const LogicalProperties& p = d.Derive(filter_m);
    EXPECT_TRUE(p.IsNonNull(filter_m.bindings[0]));   // common prefix `x`
    EXPECT_FALSE(p.IsNonNull(filter_m.bindings[1]));  // `y` unconstrained in b2
  }

  // 9. `DISTINCT` over `LIMIT 1` (`max_one_row`) and PhysicalPlanner I5 parity
  //    on `SELECT DISTINCT id FROM l` (50.0 rows, not 35.0).
  {
    auto dist_lim1 = BuildLogicalSql(
        *db, "SELECT DISTINCT b FROM (SELECT b FROM l LIMIT 1) s");
    LogicalPropertyDeriver d(db->catalog()->View());
    EXPECT_DOUBLE_EQ(d.Derive(*dist_lim1).estimated_rows, 1.0);

    auto dist_pk = BuildLogicalSql(*db, "SELECT DISTINCT id FROM l");
    auto phys = Planner::CreatePhysicalPlan(*dist_pk, ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();
    EXPECT_DOUBLE_EQ(phys.value()->estimated_rows, 50.0);
  }
}

TEST(LogicalPropertiesTest,
     PhysicalCostingDrivenDirectlyByLogicalPropertiesWithoutPostHocPatching) {
  auto dir = FreshTestDir("rocksql_lp_phys_cost_parity");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE lp_t (id INT PRIMARY KEY, a INT NOT NULL, v INT)");
  ExecOk(*sess,
         "INSERT INTO lp_t SELECT g, g % 25, g FROM generate_series(1, 200) g");
  ExecOk(*sess, "ANALYZE lp_t");

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();

  // 1. `DISTINCT` over strict PK uses exact child `estimated_rows` (200.0)
  //    DURING cost computation rather than computing cost from 0.7x (140.0)
  //    and patching `estimated_rows` afterward.
  {
    auto raw_dist = BuildLogicalSql(*db, "SELECT DISTINCT id FROM lp_t");
    // Disable index scan so `PhysicalDistinctNode` (hash distinct) is chosen
    // cleanly over `SeqScan` and we can verify exact `out_rows = 200.0` cost.
    OptimizerContext hash_ctx = ctx;
    hash_ctx.config.toggles.enable_indexscan = false;
    hash_ctx.config.work_mem_bytes = 4096ULL;  // Tight enough that 200 vs 140
    // produces distinct spill/hash cost.
    auto phys_res = Planner::CreatePhysicalPlan(*raw_dist, hash_ctx);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();
    const PhysicalPlanNode* root = phys_res.value().get();
    EXPECT_DOUBLE_EQ(root->estimated_rows, 200.0);

    // Find the `DISTINCT` / `SORTED_DISTINCT` node and compare against direct
    // `EstimatePhysicalNode(..., &lp)` vs `EstimatePhysicalNode(..., nullptr)`.
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties& lp = deriver.Derive(*raw_dist);
    EXPECT_DOUBLE_EQ(lp.estimated_rows, 200.0);
    const CostEstimate direct_with_lp =
        CostModel::EstimatePhysicalNode(*root, hash_ctx, &lp);
    EXPECT_DOUBLE_EQ(root->estimated_cost, direct_with_lp.cost);
  }

  // 2. `known_empty` `DISTINCT`, `HASH_AGG`, `LIMIT`, fused `TopN`, and
  //    `SET_OP` all receive `estimated_rows == 0.0` directly from
  //    `LogicalProperties` before operator cost calculation.
  {
    auto check_known_empty = [&](const std::string& sql) {
      auto raw_lp = BuildLogicalSql(*db, sql);
      auto phys_res = Planner::CreatePhysicalPlan(*raw_lp, ctx);
      ASSERT_TRUE(phys_res.ok()) << sql << ": " << phys_res.status().message();
      const PhysicalPlanNode& root = *phys_res.value();
      EXPECT_DOUBLE_EQ(root.estimated_rows, 0.0) << sql;

      LogicalPropertyDeriver deriver(db->catalog()->View());
      const LogicalProperties& lp = deriver.Derive(*raw_lp);
      EXPECT_TRUE(lp.known_empty) << sql;
      const CostEstimate recomputed =
          CostModel::EstimatePhysicalNode(root, ctx, &lp);
      EXPECT_DOUBLE_EQ(root.estimated_cost, recomputed.cost) << sql;
    };

    check_known_empty("SELECT DISTINCT a FROM lp_t WHERE FALSE");
    check_known_empty("SELECT a, COUNT(*) FROM lp_t WHERE FALSE GROUP BY a");
    check_known_empty("SELECT a FROM lp_t WHERE FALSE LIMIT 5");
    check_known_empty("SELECT a FROM lp_t WHERE FALSE ORDER BY a LIMIT 5");
    check_known_empty(
        "SELECT a FROM lp_t WHERE FALSE INTERSECT SELECT a FROM lp_t");
  }

  // 3. Un-warmed caller-supplied `LogicalPropertyDeriver` on a CTE query is
  //    pre-warmed unconditionally by `PhysicalOptimizer::Optimize` so
  //    `CTE_SCAN` inherits exact producer cardinality (not 100.0 fallback).
  {
    auto cte_lp = BuildLogicalSql(
        *db, "WITH c AS MATERIALIZED (SELECT id FROM lp_t) SELECT id FROM c");
    LogicalPropertyDeriver unwarmed_deriver(db->catalog()->View());
    OptimizerContext cte_ctx = ctx;
    cte_ctx.logical_props = &unwarmed_deriver;

    auto phys_res = Planner::CreatePhysicalPlan(*cte_lp, cte_ctx);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();
    EXPECT_DOUBLE_EQ(phys_res.value()->estimated_rows, 200.0);
  }
}

}  // namespace
