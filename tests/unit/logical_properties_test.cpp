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
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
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
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  Error: "
                        << res.status().message();
}

std::unique_ptr<LogicalPlanNode> BuildLogicalSql(Database& db,
                                                 std::string_view sql) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], *db.catalog());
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
    LogicalPropertyDeriver deriver(db->catalog());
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

    LogicalGet get_t(tbl, {0, 3},
                     {{"id", LogicalType{TypeId::INT4}},
                      {"v", LogicalType{TypeId::INT4}}});
    const ColumnBinding b_v = get_t.bindings[1];

    // Snapshot BEFORE `idx_t_v_uniq` committed must NOT see `{v}` as unique.
    LogicalPropertyDeriver old_deriver(db->catalog(), idx_ts - 1);
    EXPECT_FALSE(old_deriver.Derive(get_t).HasUniqueKeySubsetOf(
        {b_v}, /*require_strict=*/false));

    // Snapshot AT/AFTER commit sees `{v}` as `nulls_distinct` unique.
    LogicalPropertyDeriver new_deriver(db->catalog(), idx_ts);
    EXPECT_TRUE(new_deriver.Derive(get_t).HasUniqueKeySubsetOf(
        {b_v}, /*require_strict=*/false));
  }

  // 3. Keyless table without projected `_rowid` leaks zero unique keys.
  {
    auto tbl = db->catalog()->GetTable("public", "keyless").value();
    LogicalGet get_k(tbl, {0, 1},
                     {{"a", LogicalType{TypeId::INT4}},
                      {"b", LogicalType{TypeId::INT4}}});
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(get_k);
    EXPECT_TRUE(p.unique_keys.empty());
  }

  // 4. `TableStats::row_count == 0` yields `estimated_rows == 0.0` ONLY —
  //    MUST NOT falsely set `known_empty` or `max_one_row`.
  {
    auto tbl = db->catalog()->GetTable("public", "empty_t").value();
    LogicalGet get_e(tbl, {0, 1},
                     {{"id", LogicalType{TypeId::INT4}},
                      {"v", LogicalType{TypeId::INT4}}});
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(get_e);
    EXPECT_DOUBLE_EQ(p.estimated_rows, 0.0);
    EXPECT_FALSE(p.known_empty);
    EXPECT_FALSE(p.max_one_row);
  }

  // 5. `INDEX_SCAN`: PK point lookup -> `max_one_row`; NULL constant bound ->
  //    `known_empty`.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog();
    auto opt = OptimizeSql(*db, "SELECT id, v FROM t WHERE id = 1", ctx);
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(*opt);
    EXPECT_TRUE(p.max_one_row);
    EXPECT_FALSE(p.known_empty);

    auto tbl = db->catalog()->GetTable("public", "t").value();
    IndexScanSpec null_spec;
    IndexScanRange rng;
    rng.eq_prefix_exprs.push_back(
        std::make_unique<BoundConstantExpr>(Value::Null(TypeId::INT4)));
    rng.is_point_lookup = true;
    null_spec.ranges.push_back(std::move(rng));
    LogicalIndexScan scan_null(tbl, std::move(null_spec), {0, 1},
                               {{"id", LogicalType{TypeId::INT4}},
                                {"u", LogicalType{TypeId::INT4}}});
    const LogicalProperties& p_null = deriver.Derive(scan_null);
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
  EXPECT_FALSE(IsExactFdType(LogicalType::Array(LogicalType{TypeId::INTERVAL})));
  EXPECT_FALSE(IsExactFdType(LogicalType::Struct(
      {StructField{"x", LogicalType{TypeId::INT4}},
       StructField{"j", LogicalType{TypeId::JSONB}}})));

  // 2. `WHERE u IS NOT NULL` promotes `UNIQUE(u)` from `nulls_distinct` to
  //    strict; `WHERE u = 5` strips `u` from key and proves `max_one_row`!
  {
    auto plan_nn = BuildLogicalSql(*db, "SELECT u, a FROM t WHERE u IS NOT NULL");
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p_nn = deriver.Derive(*plan_nn);
    EXPECT_TRUE(p_nn.IsNonNull(plan_nn->bindings[0]));
    EXPECT_TRUE(
        p_nn.HasUniqueKeySubsetOf({plan_nn->bindings[0]}, /*require_strict=*/true));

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
    LogicalPropertyDeriver deriver(db->catalog());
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

TEST(LogicalPropertiesTest, AllJoinTypesCompositeNullsDistinctAndInljIsolation) {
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
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.u FROM l LEFT JOIN r ON r.v > 0");
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(*plan);
    const ColumnBinding b_lid = plan->bindings[0];
    const ColumnBinding b_ru = plan->bindings[1];

    EXPECT_TRUE(p.IsNonNull(b_lid));
    EXPECT_FALSE(p.IsNonNull(b_ru));
    EXPECT_FALSE(p.HasUniqueKeySubsetOf({b_lid, b_ru}, /*require_strict=*/true));
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({b_lid, b_ru}, /*require_strict=*/false));
  }

  // 2. `L LEFT JOIN R ON l.k = r.u`: SQL `=` rejects NULLs on `r.u`, so
  //    `MatchesAtMostOneRow(r)` holds even for `nulls_distinct` `UNIQUE(u)`
  //    -> `{l.id}` stays a strict unique key of the LEFT JOIN!
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.v FROM l LEFT JOIN r ON l.k = r.u");
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({plan->bindings[0]}, true));
  }

  // 3. `L LEFT JOIN R ON l.k IS NOT DISTINCT FROM r.u`: `IS NOT DISTINCT FROM`
  //    can match multiple NULL rows of `UNIQUE(u)` -> `{l.id}` is NOT unique!
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.v FROM l LEFT JOIN r ON l.k IS NOT DISTINCT FROM r.u");
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_FALSE(p.HasUniqueKeySubsetOf({plan->bindings[0]}, true));
  }

  // 4. I1: `(VALUES (1)) FULL JOIN (VALUES (2)) ON FALSE` can emit 2 rows, so
  //    `max_one_row` MUST be `false`!
  {
    auto plan = BuildLogicalSql(
        *db,
        "SELECT a.x, b.y FROM (VALUES (1)) AS a(x) "
        "FULL JOIN (VALUES (2)) AS b(y) ON FALSE");
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_FALSE(p.max_one_row);
    EXPECT_FALSE(p.known_empty);
  }

  // 5. `FULL JOIN` with strict non-NULL PKs on both sides yields strict
  //    composite `{l.id, r.id}`, and neither side is `non_null_bindings`.
  {
    auto plan = BuildLogicalSql(
        *db, "SELECT l.id, r.id FROM l FULL JOIN r ON l.k = r.id");
    LogicalPropertyDeriver deriver(db->catalog());
    const LogicalProperties& p = deriver.Derive(*plan);
    EXPECT_FALSE(p.IsNonNull(plan->bindings[0]));
    EXPECT_FALSE(p.IsNonNull(plan->bindings[1]));
    EXPECT_TRUE(
        p.HasUniqueKeySubsetOf({plan->bindings[0], plan->bindings[1]}, true));
  }

  // 6. I2: `LEFT` `INDEX_NESTED_LOOP_JOIN` with inner residual filter must NOT
  //    mark inner columns as non-NULL!
  {
    LogicalPropertyDeriver deriver(db->catalog());
    auto tbl_l = db->catalog()->GetTable("public", "l").value();
    auto tbl_r = db->catalog()->GetTable("public", "r").value();
    auto outer = std::make_unique<LogicalGet>(
        tbl_l, std::vector<uint32_t>{0, 1},
        std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}},
                                  {"k", LogicalType{TypeId::INT4}}});
    const ColumnBinding outer_k = outer->bindings[1];

    IndexScanSpec spec;
    IndexScanRange rng;
    rng.eq_prefix_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        outer_k, LogicalType{TypeId::INT4}, "k"));
    rng.is_point_lookup = true;
    spec.ranges.push_back(std::move(rng));

    auto inner = std::make_unique<LogicalIndexScan>(
        tbl_r, std::move(spec), std::vector<uint32_t>{0, 2},
        std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}},
                                  {"v", LogicalType{TypeId::INT4}}});
    const ColumnBinding inner_v = inner->bindings[1];
    auto inner_res = std::make_unique<BoundBinaryExpr>(
        BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
        std::make_unique<BoundColumnRefExpr>(inner_v, LogicalType{TypeId::INT4},
                                             "v"),
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(0)));

    LogicalIndexNestedLoopJoin left_inlj(
        JoinType::LEFT, /*outer_first=*/true, std::move(inner_res), nullptr,
        std::move(outer), std::move(inner));

    const LogicalProperties& p = deriver.Derive(left_inlj);
    EXPECT_TRUE(p.IsNonNull(left_inlj.bindings[0]));   // l.id (outer PK)
    EXPECT_FALSE(p.IsNonNull(left_inlj.bindings[2]));  // r.id (NULL-padded!)
    EXPECT_FALSE(p.IsNonNull(left_inlj.bindings[3]));  // r.v (NULL-padded!)
    EXPECT_TRUE(p.HasUniqueKeySubsetOf({left_inlj.bindings[0]}, true));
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

  ExecOk(*sess,
         "CREATE TABLE t (id INT PRIMARY KEY, a INT NOT NULL, b INT)");
  ExecOk(*sess,
         "INSERT INTO t SELECT g, g % 5, g FROM generate_series(1, 100) AS g");
  ExecOk(*sess, "ANALYZE t");

  // 1. C2: `WHERE FALSE GROUP BY ROLLUP(a)` emits 1 grand-total row -> MUST
  //    NOT be `known_empty`! Conversely `WHERE FALSE GROUP BY a` IS empty.
  {
    auto rollup_empty = BuildLogicalSql(
        *db, "SELECT a, COUNT(*) FROM t WHERE FALSE GROUP BY ROLLUP(a)");
    LogicalPropertyDeriver d1(db->catalog());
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
    LogicalPropertyDeriver d2(db->catalog());
    const LogicalProperties& p_gb = d2.Derive(*gb_empty);
    EXPECT_TRUE(p_gb.known_empty);
    EXPECT_DOUBLE_EQ(p_gb.estimated_rows, 0.0);
  }

  // 2. C3: `WINDOW`: `ROW_NUMBER()` is non-NULL & strict unique key;
  //    `NTILE(b)` (nullable arg) is nullable, while `NTILE(4)` is non-NULL!
  {
    auto win_plan = BuildLogicalSql(
        *db,
        "SELECT ROW_NUMBER() OVER (ORDER BY id) AS rn, "
        "       NTILE(b) OVER (ORDER BY id) AS nt_null, "
        "       NTILE(4) OVER (ORDER BY id) AS nt_const "
        "FROM t");
    LogicalPropertyDeriver d(db->catalog());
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
    LogicalPropertyDeriver d1(db->catalog());
    EXPECT_DOUBLE_EQ(d1.Derive(*dist_pk).estimated_rows, 100.0);

    auto dist_b = BuildLogicalSql(*db, "SELECT DISTINCT b FROM t");
    LogicalPropertyDeriver d2(db->catalog());
    EXPECT_DOUBLE_EQ(d2.Derive(*dist_b).estimated_rows, 70.0);
  }

  // 4. M1 & I4: `UNION` of two 1-row `VALUES` is NOT `max_one_row`; `INTERSECT`
  //    takes the UNION of non-null positions and inherits `max_one_row`;
  //    `LIMIT 0` and `LIMIT 1 OFFSET 1` over `max_one_row` -> `known_empty`.
  {
    auto u2 = BuildLogicalSql(*db, "VALUES (1) UNION ALL VALUES (2)");
    LogicalPropertyDeriver d1(db->catalog());
    const LogicalProperties& pu = d1.Derive(*u2);
    EXPECT_FALSE(pu.max_one_row);
    EXPECT_DOUBLE_EQ(pu.estimated_rows, 2.0);
    EXPECT_TRUE(pu.IsNonNull(u2->bindings[0]));

    auto inter = BuildLogicalSql(
        *db, "SELECT b FROM t INTERSECT SELECT a FROM t WHERE id = 1");
    LogicalPropertyDeriver d2(db->catalog());
    const LogicalProperties& pi = d2.Derive(*inter);
    EXPECT_TRUE(pi.IsNonNull(inter->bindings[0]));  // `a` is NOT NULL!
    EXPECT_TRUE(pi.max_one_row);                    // right side is max_one_row!

    auto lim0 = BuildLogicalSql(*db, "SELECT id FROM t LIMIT 0");
    LogicalPropertyDeriver d3(db->catalog());
    EXPECT_TRUE(d3.Derive(*lim0).known_empty);

    auto lim_skip = BuildLogicalSql(
        *db, "SELECT id FROM t WHERE id = 1 LIMIT 5 OFFSET 1");
    LogicalPropertyDeriver d4(db->catalog());
    EXPECT_TRUE(d4.Derive(*lim_skip).known_empty);

    // 0-column table-less `SELECT 1` has `max_one_row` and never emits empty
    // `UniqueKey{{}, false}` (M3).
    auto scalar_one = BuildLogicalSql(*db, "SELECT 1");
    LogicalPropertyDeriver d5(db->catalog());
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
    ctx.catalog = db->catalog();
    auto opt = OptimizeSql(
        *db,
        "WITH c AS MATERIALIZED (SELECT id, k FROM big) "
        "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id",
        ctx);

    LogicalPropertyDeriver deriver(db->catalog());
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
    EXPECT_TRUE(
        scan_props.HasUniqueKeySubsetOf({cte_scan->bindings[0]}, true));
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
    ctx.catalog = db->catalog();
    auto opt = OptimizeSql(
        *db,
        "WITH RECURSIVE r(n) AS ("
        "  SELECT id FROM big WHERE id <= 5 "
        "  UNION ALL "
        "  SELECT n + 1 FROM r WHERE n < 10"
        ") SELECT r1.n, r2.n FROM r r1 JOIN r r2 ON r1.n = r2.n",
        ctx);
    LogicalPropertyDeriver deriver(db->catalog());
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
    ctx.catalog = db->catalog();
    auto opt = OptimizeSql(
        *db,
        "SELECT sub.id, sub.k FROM ("
        "  WITH c AS MATERIALIZED (SELECT id, k FROM big WHERE k = 3) "
        "  SELECT id, k FROM c"
        ") sub",
        ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, ctx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();
    const auto srcs = CostModel::ResolvePhysicalColumnSources(*phys.value(), ctx);
    ASSERT_EQ(srcs.size(), 2u);
    ASSERT_TRUE(srcs[1].pinned_constant.has_value());
    EXPECT_EQ(srcs[1].pinned_constant->GetInt4(), 3);
  }
}

}  // namespace
