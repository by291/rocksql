// =============================================================================
// tests/unit/dphyp_pareto_join_order_test.cpp
// =============================================================================
//
// Unit tests for DPhyp Hypergraph Join Reordering & Property-Aware
// Pareto DP:
//   - Task 1: `JoinHypergraph`, Moerkotte–Neumann CD-C conflict truth tables
//     (MN13 Tables 2–4), degenerate/faulting guards, scoped `InnerEcGroup`,
//     lossless `RIGHT -> LEFT` tagging, and UB-free `uint64_t` bit helpers.
//   - Task 2: True DPhyp enumeration, cross-outer/semi/anti reordering,
//     15–20 table scalability, and GOO + Linearized DP fallback.
//   - Task 3: `(subset, interesting_order)` multi-column Pareto frontier and
//     Stage 3 `SelectIndexesInPlan` / `PhysicalOptimizer` alignment.
//   - Task 4: Expected Runtime Filter pruning benefit in join ordering and
//     Build/Probe orientation.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/cbo/join_hypergraph.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

// Anti-stall wall-clock ceiling for DPhyp / GOO scalability tests. Keeps the
// strict 500 ms bound in regular builds while allowing 5x headroom under
// ASan/UBSan/TSan instrumentation.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr double kMaxDphypOptimizeMs = 2500.0;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr double kMaxDphypOptimizeMs = 2500.0;
#else
constexpr double kMaxDphypOptimizeMs = 500.0;
#endif
#else
constexpr double kMaxDphypOptimizeMs = 500.0;
#endif

using optimizer_detail::ApplicableSplit;
using optimizer_detail::FullNodeMask;
using optimizer_detail::IsJoinAssociative;
using optimizer_detail::IsJoinLeftAsscom;
using optimizer_detail::IsJoinRightAsscom;
using optimizer_detail::JoinHypergraph;
using optimizer_detail::LowerBitsInclusive;
using optimizer_detail::NodeSet;
using optimizer_detail::SingleBit;

std::shared_ptr<TableCatalogEntry> MakeTestTable(uint32_t tid,
                                                 std::string name) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = tid;
  tbl->table_name = std::move(name);
  tbl->columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, /*nullable=*/false},
      ColumnDef{2, "k", LogicalType{TypeId::INT4}, /*nullable=*/true},
      ColumnDef{3, "v", LogicalType{TypeId::INT4}, /*nullable=*/true},
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;
  return tbl;
}

std::unique_ptr<LogicalGet> MakeGet(std::shared_ptr<TableCatalogEntry> tbl,
                                    uint64_t tbl_idx) {
  std::vector<uint32_t> cols = {0, 1, 2};
  std::vector<ColumnSchema> schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"k", LogicalType{TypeId::INT4}},
      ColumnSchema{"v", LogicalType{TypeId::INT4}},
  };
  return std::make_unique<LogicalGet>(std::move(tbl), std::move(cols),
                                      std::move(schema), tbl_idx);
}

std::unique_ptr<BoundExpr> MakeColEq(uint64_t t1, uint32_t c1, uint64_t t2,
                                     uint32_t c2, BinaryOp op = BinaryOp::EQ) {
  return std::make_unique<BoundBinaryExpr>(
      op, LogicalType{TypeId::BOOLEAN},
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{t1, c1},
                                           LogicalType{TypeId::INT4}, "c"),
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{t2, c2},
                                           LogicalType{TypeId::INT4}, "c"));
}

// =============================================================================
// Task 1: Moerkotte–Neumann CD-C Truth Tables & `JoinHypergraph`
// =============================================================================

TEST(DphypParetoJoinOrderTest,
     BitsetHelpersAndMn13ConflictTruthTablesExactness) {
  // 1. UB-free `uint64_t` bit helpers including boundary `i = 63` / `n = 64`.
  EXPECT_EQ(FullNodeMask(0), 0ULL);
  EXPECT_EQ(FullNodeMask(1), 1ULL);
  EXPECT_EQ(FullNodeMask(64), ~0ULL);
  EXPECT_EQ(LowerBitsInclusive(0), 1ULL);
  EXPECT_EQ(LowerBitsInclusive(3), 0xFULL);
  EXPECT_EQ(LowerBitsInclusive(63), ~0ULL);

  // 2. Associativity (MN13 Table 2):
  //    - `(INNER, INNER/LEFT/SEMI/ANTI)` = true; `(INNER, FULL)` = false.
  EXPECT_TRUE(
      IsJoinAssociative(JoinType::INNER, JoinType::INNER, false, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::LEFT, false, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::SEMI, false, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::INNER, JoinType::ANTI, false, false));
  EXPECT_FALSE(IsJoinAssociative(JoinType::INNER, JoinType::FULL, true, true));

  //    - `(LEFT, LEFT)` = `rej_op2_middle`; `(LEFT, FULL)` = ALWAYS false!
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::LEFT, true, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::LEFT, JoinType::LEFT, false, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::FULL, true, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::INNER, true, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::SEMI, true, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::LEFT, JoinType::ANTI, true, true));

  //    - `(FULL, LEFT)` = `rej_op2_middle`; `(FULL, FULL)` = both reject!
  EXPECT_FALSE(IsJoinAssociative(JoinType::FULL, JoinType::LEFT, true, false));
  EXPECT_TRUE(IsJoinAssociative(JoinType::FULL, JoinType::LEFT, false, true));
  EXPECT_FALSE(IsJoinAssociative(JoinType::FULL, JoinType::FULL, true, false));
  EXPECT_FALSE(IsJoinAssociative(JoinType::FULL, JoinType::FULL, false, true));
  EXPECT_TRUE(IsJoinAssociative(JoinType::FULL, JoinType::FULL, true, true));

  // 3. Left-Asscom (MN13 Table 3):
  //    - `(LEFT, INNER)` = true, `(LEFT, LEFT)` = true, `(SEMI/ANTI, INNER/LEFT)` = true.
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::INNER, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::LEFT, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::SEMI, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::SEMI, JoinType::INNER, false, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::ANTI, JoinType::LEFT, false, false));

  //    - CRITICAL MN13 Table 3 distinction:
  //      `(FULL, LEFT)` requires `rej_op2_left` (NOT `rej_op1_left`),
  //      `(LEFT, FULL)` requires `rej_op1_left` (NOT `rej_op2_left`)!
  EXPECT_FALSE(IsJoinLeftAsscom(JoinType::FULL, JoinType::LEFT, true, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::FULL, JoinType::LEFT, false, true));
  EXPECT_FALSE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::FULL, false, true));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::LEFT, JoinType::FULL, true, false));
  EXPECT_FALSE(IsJoinLeftAsscom(JoinType::FULL, JoinType::FULL, true, false));
  EXPECT_TRUE(IsJoinLeftAsscom(JoinType::FULL, JoinType::FULL, true, true));

  // 4. Right-Asscom (MN13 Table 4):
  EXPECT_TRUE(
      IsJoinRightAsscom(JoinType::INNER, JoinType::INNER, false, false));
  EXPECT_FALSE(IsJoinRightAsscom(JoinType::LEFT, JoinType::LEFT, true, true));
  EXPECT_FALSE(IsJoinRightAsscom(JoinType::FULL, JoinType::FULL, true, false));
  EXPECT_TRUE(IsJoinRightAsscom(JoinType::FULL, JoinType::FULL, true, true));
}

TEST(DphypParetoJoinOrderTest,
     HypergraphCdcConflictRulesScopedEcAndSafetyGuards) {
  OptimizerContext ctx;
  auto ta = MakeTestTable(1, "a");
  auto tb = MakeTestTable(2, "b");
  auto tc = MakeTestTable(3, "c");

  // 1. `(A LEFT B ON a.k = b.k) INNER C ON a.k = c.k`:
  //    Legal l-asscom reordering `(A INNER C) LEFT B` MUST be valid, while
  //    `(B INNER C)` and `(A LEFT C)` MUST be blocked!
  {
    auto ab =
        std::make_unique<LogicalJoin>(JoinType::LEFT, MakeColEq(10, 1, 20, 1),
                                      MakeGet(ta, 10), MakeGet(tb, 20));
    auto abc =
        std::make_unique<LogicalJoin>(JoinType::INNER, MakeColEq(10, 1, 30, 1),
                                      std::move(ab), MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    ASSERT_EQ(hg.leaves.size(), 3u);
    ASSERT_EQ(hg.edges.size(), 2u);

    const NodeSet A = SingleBit(0);
    const NodeSet B = SingleBit(1);
    const NodeSet C = SingleBit(2);

    // `(A, C)` is legally joinable as `INNER`!
    const ApplicableSplit ac = hg.FindApplicableEdges(A, C);
    EXPECT_TRUE(ac.valid);
    EXPECT_EQ(ac.join_type, JoinType::INNER);

    // Then `({A, C}, B)` is legally joinable as `LEFT`!
    const ApplicableSplit ac_b = hg.FindApplicableEdges(A | C, B);
    EXPECT_TRUE(ac_b.valid);
    EXPECT_EQ(ac_b.join_type, JoinType::LEFT);

    // Reversed `(B, A | C)` for directed `LEFT` MUST be rejected!
    EXPECT_FALSE(hg.FindApplicableEdges(B, A | C).valid);
    // Unconnected `(B, C)` MUST be rejected!
    EXPECT_FALSE(hg.FindApplicableEdges(B, C).valid);
  }

  // 2. Non-null-rejecting `(A LEFT B ON a.k = b.k) LEFT C ON b.k IS NOT
  //    DISTINCT FROM c.k`: `ass(LEFT, LEFT)` MUST be blocked so `(B LEFT C)`
  //    is forbidden before `A`!
  {
    auto ab =
        std::make_unique<LogicalJoin>(JoinType::LEFT, MakeColEq(10, 1, 20, 1),
                                      MakeGet(ta, 10), MakeGet(tb, 20));
    auto abc = std::make_unique<LogicalJoin>(
        JoinType::LEFT, MakeColEq(20, 1, 30, 1, BinaryOp::IS_NOT_DISTINCT_FROM),
        std::move(ab), MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    const NodeSet A = SingleBit(0);
    const NodeSet B = SingleBit(1);
    const NodeSet C = SingleBit(2);

    // `(B, C)` MUST be blocked (`tes` absorbed `A` via `!IsJoinAssociative`).
    EXPECT_FALSE(hg.FindApplicableEdges(B, C).valid);
    // Original order `(A, B)` then `(A | B, C)` MUST stay valid.
    EXPECT_TRUE(hg.FindApplicableEdges(A, B).valid);
    EXPECT_TRUE(hg.FindApplicableEdges(A | B, C).valid);
  }

  // 3. Pure `INNER` chain `(A INNER B ON a.k = b.k) INNER C ON b.k = c.k`:
  //    Scoped `InnerEcGroup` unlocks transitive `(A, C)` edge `a.k = c.k`!
  //    Meanwhile adding a faulting `1 / b.v = 1` on `(A INNER B)` blocks
  //    `InnerEcGroup` so `(A, C)` CANNOT bypass the faulting predicate!
  {
    auto ab =
        std::make_unique<LogicalJoin>(JoinType::INNER, MakeColEq(10, 1, 20, 1),
                                      MakeGet(ta, 10), MakeGet(tb, 20));
    auto abc =
        std::make_unique<LogicalJoin>(JoinType::INNER, MakeColEq(20, 1, 30, 1),
                                      std::move(ab), MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    EXPECT_EQ(hg.ec_groups.size(), 1u);
    const NodeSet A = SingleBit(0);
    const NodeSet C = SingleBit(2);
    const ApplicableSplit ac = hg.FindApplicableEdges(A, C);
    EXPECT_TRUE(ac.valid);
    EXPECT_EQ(ac.join_type, JoinType::INNER);
    EXPECT_EQ(ac.ec_group_ids.size(), 1u);
  }
  {
    // Unsafe `1 / b.v = 1` on `(A INNER B)` MUST prevent `(A, C)` bypass!
    auto div_expr = std::make_unique<BoundBinaryExpr>(
        BinaryOp::DIV, LogicalType{TypeId::INT4},
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)),
        std::make_unique<BoundColumnRefExpr>(ColumnBinding{20, 2},
                                             LogicalType{TypeId::INT4}, "v"));
    auto fault_pred = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, std::move(div_expr),
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)));
    auto ab_cond = std::make_unique<BoundBoolExpr>(
        BoolOp::AND, MakeColEq(10, 1, 20, 1), std::move(fault_pred));
    auto ab = std::make_unique<LogicalJoin>(JoinType::INNER, std::move(ab_cond),
                                            MakeGet(ta, 10), MakeGet(tb, 20));
    auto abc =
        std::make_unique<LogicalJoin>(JoinType::INNER, MakeColEq(20, 1, 30, 1),
                                      std::move(ab), MakeGet(tc, 30));

    JoinHypergraph hg = JoinHypergraph::Build(std::move(abc), nullptr, ctx);
    const NodeSet A = SingleBit(0);
    const NodeSet B = SingleBit(1);
    const NodeSet C = SingleBit(2);
    EXPECT_FALSE(hg.FindApplicableEdges(A, C).valid);
    EXPECT_FALSE(hg.FindApplicableEdges(B, C).valid);
    EXPECT_TRUE(hg.FindApplicableEdges(A, B).valid);
    EXPECT_TRUE(hg.FindApplicableEdges(A | B, C).valid);
  }

  // 4. Lossless `RIGHT JOIN` tagging: `A RIGHT B` normalizes internally to
  //    `B LEFT A` with `originally_right_join == true`.
  {
    auto ab =
        std::make_unique<LogicalJoin>(JoinType::RIGHT, MakeColEq(10, 1, 20, 1),
                                      MakeGet(ta, 10), MakeGet(tb, 20));
    JoinHypergraph hg = JoinHypergraph::Build(std::move(ab), nullptr, ctx);
    ASSERT_EQ(hg.edges.size(), 1u);
    EXPECT_EQ(hg.edges[0].join_type, JoinType::LEFT);
    EXPECT_TRUE(hg.edges[0].originally_right_join);
    // Leaf 0 is `B` (preserved), Leaf 1 is `A` (nullable).
    const ApplicableSplit ba =
        hg.FindApplicableEdges(SingleBit(0), SingleBit(1));
    EXPECT_TRUE(ba.valid);
    EXPECT_TRUE(ba.originally_right_join);
    EXPECT_FALSE(hg.FindApplicableEdges(SingleBit(1), SingleBit(0)).valid);
  }
}

// =============================================================================
// Helper SQL Environment for End-to-End Optimizer + Execution Unit Tests
// =============================================================================

class Phase44bDb {
 public:
  explicit Phase44bDb(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_p44b_" + std::string(tag) + "_" + std::to_string(ts));
    std::filesystem::remove_all(dir_);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    auto open_res = Database::Open(cfg);
    EXPECT_TRUE(open_res.ok()) << open_res.status().message();
    db_ = std::move(open_res).value();
    sess_ = db_->CreateSession();
  }

  ~Phase44bDb() {
    sess_.reset();
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  QueryResult MustExec(std::string_view sql) {
    auto res = sess_->Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return {};
    }
    return std::move(res.value().back());
  }

  std::string MustExplain(std::string_view sql, bool analyze = false) {
    const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
    QueryResult res = MustExec(prefix + std::string(sql));
    std::string out;
    for (const auto& row : res.rows) {
      if (!row.empty()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  // Runs the full logical optimization pipeline on `sql` with custom
  // `OptimizerConfig` and returns `(optimized_plan, stats, elapsed_ms)`.
  struct OptResult {
    std::unique_ptr<LogicalPlanNode> plan;
    OptimizerStats stats;
    double elapsed_ms = 0.0;
  };

  OptResult OptimizeSql(std::string_view sql, const OptimizerConfig& cfg) {
    auto parsed = Parser::Parse(std::string(sql));
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], db_->catalog()->View());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto planned = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(planned.ok()) << planned.status().message();

    OptimizerStats stats;
    OptimizerContext ctx;
    ctx.catalog = db_->catalog()->View();
    ctx.config = cfg;
    ctx.stats = &stats;

    const auto t0 = std::chrono::steady_clock::now();
    auto opt = Planner::OptimizeLogicalPlan(std::move(planned).value(), ctx);
    const auto t1 = std::chrono::steady_clock::now();

    OptResult out;
    out.plan = std::move(opt);
    out.stats = stats;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
  std::unique_ptr<Session> sess_;
};

// =============================================================================
// Task 2: True DPhyp Enumeration, Cross-Outer/Semi/Anti Reordering & Fallback
// =============================================================================

TEST(DphypParetoJoinOrderTest, CrossOuterSemiAntiReorderingAndSqlEquivalence) {
  Phase44bDb env("task2_outer");

  env.MustExec("CREATE TABLE a (k INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE b (k INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE c (k INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE d (k INT PRIMARY KEY, v INT)");

  // Populate `a` (1..300), `b` (even keys 2..300 so odd keys NULL-pad in
  // `a LEFT JOIN b`), `c` (1..300, with `v = 7` ONLY on keys 1, 2, 3), and
  // `d` (keys 2, 4, 6).
  env.MustExec("INSERT INTO a SELECT g, g FROM generate_series(1, 300) AS g");
  env.MustExec(
      "INSERT INTO b SELECT g * 2, g * 20 FROM generate_series(1, 150) AS g");
  env.MustExec(
      "INSERT INTO c SELECT g, CASE WHEN g <= 3 THEN 7 ELSE 0 END "
      "FROM generate_series(1, 300) AS g");
  env.MustExec("INSERT INTO d VALUES (2, 200), (4, 400), (6, 600)");
  env.MustExec("ANALYZE a");
  env.MustExec("ANALYZE b");
  env.MustExec("ANALYZE c");
  env.MustExec("ANALYZE d");

  // 1. `(a LEFT JOIN b ON a.k = b.k) INNER JOIN c ON a.k = c.k WHERE c.v = 7`
  //    DPhyp reorders to `(a INNER JOIN c) LEFT JOIN b` so the selective
  //    `c.v = 7` filter (3 rows) executes BEFORE joining `b` (150 rows), while
  //    preserving exact NULL-padded rows for odd keys `1` and `3`!
  {
    const std::string sql =
        "SELECT a.k, b.v, c.v "
        "FROM (a LEFT JOIN b ON a.k = b.k) "
        "INNER JOIN c ON a.k = c.k "
        "WHERE c.v = 7 "
        "ORDER BY a.k";
    const std::string plan = env.MustExplain(sql);
    const size_t pos_left = plan.find("[LEFT]");
    const size_t pos_inner = plan.find("[INNER]");
    ASSERT_NE(pos_left, std::string::npos) << plan;
    ASSERT_NE(pos_inner, std::string::npos) << plan;
    // Outer `LEFT` join must sit ABOVE the selective `INNER` join!
    EXPECT_LT(pos_left, pos_inner) << "Expected (a INNER c) LEFT b:\n" << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_TRUE(res.rows[0][1].IsNull());
    EXPECT_EQ(res.rows[0][2].GetInt4(), 7);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[1][1].GetInt4(), 20);
    EXPECT_EQ(res.rows[1][2].GetInt4(), 7);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 3);
    EXPECT_TRUE(res.rows[2][1].IsNull());
    EXPECT_EQ(res.rows[2][2].GetInt4(), 7);
  }

  // 2. `(a INNER JOIN b) SEMI c` (`EXISTS`) — exact SQL equivalence!
  {
    const std::string sql =
        "SELECT a.k, b.v "
        "FROM a INNER JOIN b ON a.k = b.k "
        "WHERE EXISTS (SELECT 1 FROM c WHERE c.k = a.k AND c.v = 7) "
        "ORDER BY a.k";
    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 20);
  }

  // 3. `(a LEFT JOIN b) ANTI d` (`NOT EXISTS`) — NULL-padded rows preserved!
  {
    const std::string sql =
        "SELECT a.k, b.v "
        "FROM a LEFT JOIN b ON a.k = b.k "
        "WHERE a.k <= 5 "
        "  AND NOT EXISTS (SELECT 1 FROM d WHERE d.k = a.k) "
        "ORDER BY a.k";
    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 3u);  // keys 1, 3, 5 (2 and 4 excluded by d)
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_TRUE(res.rows[0][1].IsNull());
    EXPECT_EQ(res.rows[1][0].GetInt4(), 3);
    EXPECT_TRUE(res.rows[1][1].IsNull());
    EXPECT_EQ(res.rows[2][0].GetInt4(), 5);
    EXPECT_TRUE(res.rows[2][1].IsNull());
  }

  // 4. `FULL OUTER JOIN` counterexample guard:
  //    `(a LEFT JOIN b ON a.k = b.k) FULL OUTER JOIN d ON b.k = d.k` where
  //    `a = {1, 2}`, `b = {2}`, `d = {2, 4, 6}`:
  //    - `(1, NULL)` from `a LEFT b` does NOT match `d` -> stays `(1, NULL, NULL)`
  //    - `(2, 20)` matches `d(2)` -> `(2, 20, 200)`
  //    - `d(4)` and `d(6)` unmatched -> `(NULL, NULL, 400)` and `(NULL, NULL, 600)`
  //    Reassociating to `a LEFT (b FULL d)` would illegally DROP `d(4)` and `d(6)`!
  {
    const std::string sql =
        "SELECT sub.ak, sub.bv, d.k "
        "FROM (SELECT a.k AS ak, b.k AS bk, b.v AS bv "
        "      FROM a LEFT JOIN b ON a.k = b.k "
        "      WHERE a.k <= 2) AS sub "
        "FULL OUTER JOIN d ON sub.bk = d.k "
        "ORDER BY COALESCE(sub.ak, 999), COALESCE(d.k, 999)";
    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 4u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_TRUE(res.rows[0][1].IsNull());
    EXPECT_TRUE(res.rows[0][2].IsNull());
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[1][1].GetInt4(), 20);
    EXPECT_EQ(res.rows[1][2].GetInt4(), 2);
    EXPECT_TRUE(res.rows[2][0].IsNull());
    EXPECT_EQ(res.rows[2][2].GetInt4(), 4);
    EXPECT_TRUE(res.rows[3][0].IsNull());
    EXPECT_EQ(res.rows[3][2].GetInt4(), 6);
  }

  // 5. Non-null-rejecting `LEFT` join (`COALESCE(b.k, -1) = d.k`) MUST NOT
  //    falsely reassociate with `a LEFT JOIN b`!
  {
    env.MustExec("INSERT INTO d VALUES (-1, -100)");
    const std::string sql =
        "SELECT a.k, b.v, d.v "
        "FROM (a LEFT JOIN b ON a.k = b.k) "
        "LEFT JOIN d ON COALESCE(b.k, -1) = d.k "
        "WHERE a.k IN (1, 2) "
        "ORDER BY a.k";
    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 2u);
    // For a.k = 1: b.k is NULL -> COALESCE(NULL, -1) = -1 matches d(-1, -100)!
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_TRUE(res.rows[0][1].IsNull());
    EXPECT_EQ(res.rows[0][2].GetInt4(), -100);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[1][1].GetInt4(), 20);
    EXPECT_EQ(res.rows[1][2].GetInt4(), 200);
  }

  // 6. Degenerate `LEFT JOIN ... ON 1 = 2` preserves all left rows with NULLs.
  {
    const std::string sql =
        "SELECT a.k, b.v FROM a LEFT JOIN b ON 1 = 2 "
        "WHERE a.k <= 2 ORDER BY a.k";
    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_TRUE(res.rows[0][1].IsNull());
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_TRUE(res.rows[1][1].IsNull());
  }
}

TEST(DphypParetoJoinOrderTest, DphypScalabilityTwelveAndSixteenTableJoins) {
  Phase44bDb env("task2_scale");

  for (int i = 0; i < 16; ++i) {
    const std::string t = "t" + std::to_string(i);
    env.MustExec("CREATE TABLE " + t + " (k INT PRIMARY KEY, v INT)");
    env.MustExec("INSERT INTO " + t + " VALUES (1, " + std::to_string(i) +
                 "), (2, " + std::to_string(i + 100) + ")");
    env.MustExec("ANALYZE " + t);
  }

  // 1. 10-table true star join (fact hub with 9 distinct FK columns joined to
  //    `t1..t9`; `(n-1) * 2^(n-2) = 2304` csg-cmp pairs) AND 12-table snowflake
  //    join (`t0` hub + 5 level-1 dims + 6 level-2 sub-dims): exact DPhyp!
  {
    env.MustExec(
        "CREATE TABLE fact_star ("
        "k INT PRIMARY KEY, f1 INT, f2 INT, f3 INT, f4 INT, "
        "f5 INT, f6 INT, f7 INT, f8 INT, f9 INT)");
    env.MustExec("INSERT INTO fact_star VALUES (1, 1, 1, 1, 1, 1, 1, 1, 1, 1)");
    env.MustExec("ANALYZE fact_star");

    std::string sql = "SELECT fact_star.k, t9.v FROM fact_star";
    for (int i = 1; i <= 9; ++i) {
      const std::string ti = "t" + std::to_string(i);
      sql += " INNER JOIN " + ti + " ON fact_star.f" + std::to_string(i) +
             " = " + ti + ".k";
    }

    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(sql, cfg);
    EXPECT_FALSE(opt.stats.join_dp_used_fallback);
    EXPECT_GT(opt.stats.join_dp_csg_cmp_pairs, 0u);
    EXPECT_LT(opt.elapsed_ms, kMaxDphypOptimizeMs);

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 9);
  }
  {
    // 12-table snowflake: `fact_star` joined to `t1..t5`, and `t6..t11` chained
    // off `t1..t5` via distinct non-EC expressions (`+ 0` keeps distinct keys).
    std::string sql =
        "SELECT fact_star.k, t11.v FROM fact_star "
        "INNER JOIN t1 ON fact_star.f1 = t1.k "
        "INNER JOIN t2 ON fact_star.f2 = t2.k "
        "INNER JOIN t3 ON fact_star.f3 = t3.k "
        "INNER JOIN t4 ON fact_star.f4 = t4.k "
        "INNER JOIN t5 ON fact_star.f5 = t5.k "
        "INNER JOIN t6 ON t1.v + 5 = t6.v "
        "INNER JOIN t7 ON t2.v + 5 = t7.v "
        "INNER JOIN t8 ON t3.v + 5 = t8.v "
        "INNER JOIN t9 ON t4.v + 5 = t9.v "
        "INNER JOIN t10 ON t5.v + 5 = t10.v "
        "INNER JOIN t11 ON t10.v + 1 = t11.v";

    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(sql, cfg);
    EXPECT_FALSE(opt.stats.join_dp_used_fallback);
    EXPECT_GT(opt.stats.join_dp_csg_cmp_pairs, 0u);
    EXPECT_LT(opt.elapsed_ms, kMaxDphypOptimizeMs);

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 11);
  }

  // 2. 16-table chain join (`t0 - t1 - ... - t15`): exact DPhyp!
  //    (Avoid EC clique explosion by joining on `t_{i-1}.v + 1 = t_i.v` so the
  //    hypergraph is a genuine 16-node sparse chain with O(n^3) csg-cmp pairs!)
  {
    std::string sql = "SELECT t0.k, t15.v FROM t0";
    for (int i = 1; i < 16; ++i) {
      const std::string prev = "t" + std::to_string(i - 1);
      const std::string cur = "t" + std::to_string(i);
      sql += " INNER JOIN " + cur + " ON " + prev + ".v + 1 = " + cur + ".v";
    }
    sql += " WHERE t0.k = 1";

    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(sql, cfg);
    EXPECT_FALSE(opt.stats.join_dp_used_fallback);
    EXPECT_GT(opt.stats.join_dp_csg_cmp_pairs, 0u);
    EXPECT_LT(opt.elapsed_ms, kMaxDphypOptimizeMs);

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 15);
  }
}

TEST(DphypParetoJoinOrderTest,
     GooAndLinearizedDpFallbackOnLargeAndBudgetExhaustedQueries) {
  Phase44bDb env("task2_fallback");

  for (int i = 0; i < 22; ++i) {
    const std::string t = "s" + std::to_string(i);
    env.MustExec("CREATE TABLE " + t + " (k INT PRIMARY KEY, v INT)");
    env.MustExec("INSERT INTO " + t + " VALUES (1, " + std::to_string(i) + ")");
    if (i % 2 == 0) {
      env.MustExec("INSERT INTO " + t + " VALUES (2, " +
                   std::to_string(i + 50) + ")");
    }
    env.MustExec("ANALYZE " + t);
  }

  // 1. 22-table chain (`n = 22 > kMaxDphypNodes = 20`) -> GOO + Linearized DP!
  {
    std::string sql = "SELECT s0.k, s21.v FROM s0";
    for (int i = 1; i < 22; ++i) {
      const std::string prev = "s" + std::to_string(i - 1);
      const std::string cur = "s" + std::to_string(i);
      sql += " INNER JOIN " + cur + " ON " + prev + ".v + 1 = " + cur + ".v";
    }

    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(sql, cfg);
    EXPECT_TRUE(opt.stats.join_dp_used_fallback);

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 21);
  }

  // 2. Budget-exhausted 10-table mixed `INNER` + `LEFT` join
  //    (`max_dphyp_csg_cmp_pairs = 5`) -> GOO + Linearized DP produces a
  //    conflict-legal plan matching exact SQL results!
  {
    std::string sql =
        "SELECT s0.k, s1.v, s2.v, s3.v, s9.v "
        "FROM s0 "
        "LEFT JOIN s1 ON s0.k = s1.k "
        "INNER JOIN s2 ON s0.k = s2.k "
        "LEFT JOIN s3 ON s2.k = s3.k "
        "INNER JOIN s4 ON s2.k = s4.k "
        "LEFT JOIN s5 ON s4.k = s5.k "
        "INNER JOIN s6 ON s4.k = s6.k "
        "LEFT JOIN s7 ON s6.k = s7.k "
        "INNER JOIN s8 ON s6.k = s8.k "
        "LEFT JOIN s9 ON s8.k = s9.k "
        "ORDER BY s0.k";

    OptimizerConfig tight_cfg;
    tight_cfg.max_dphyp_csg_cmp_pairs = 5;
    auto opt_tight = env.OptimizeSql(sql, tight_cfg);
    EXPECT_TRUE(opt_tight.stats.join_dp_used_fallback);
    ASSERT_NE(opt_tight.plan, nullptr);

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 2u);
    // Key 1 matches all tables; Key 2 matches even tables only (odd NULL-pad).
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][4].GetInt4(), 9);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_TRUE(res.rows[1][1].IsNull());
    EXPECT_EQ(res.rows[1][2].GetInt4(), 52);
    EXPECT_TRUE(res.rows[1][3].IsNull());
    EXPECT_TRUE(res.rows[1][4].IsNull());
  }

  // 3. Dense 12-table equivalence-class clique (`s0.k = s1.k = ... = s11.k`,
  //    K_12 = 261,625 pairs > default 10,000 budget) cleanly triggers GOO +
  //    Linearized DP fallback without stalling and returns exact SQL rows.
  {
    std::string sql = "SELECT s0.k, s11.v FROM s0";
    for (int i = 1; i < 12; ++i) {
      const std::string si = "s" + std::to_string(i);
      sql += " INNER JOIN " + si + " ON s0.k = " + si + ".k";
    }
    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(sql, cfg);
    EXPECT_TRUE(opt.stats.join_dp_used_fallback);
    EXPECT_LT(opt.elapsed_ms, kMaxDphypOptimizeMs);

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 11);
  }
}

// =============================================================================
// Task 3: Property-Aware `(subset, interesting_order)` Pareto Frontier &
// Stage 3 Access-Path Alignment
// =============================================================================

TEST(DphypParetoJoinOrderTest,
     PropertyAwareParetoZeroSortMergeJoinAndStreamAggSynergy) {
  Phase44bDb env("task3_pareto");

  // 1. 3-way composite-PK join (`p`, `q`, `s`) with `GROUP BY p.k1, p.k2
  //    ORDER BY p.k1, p.k2`: multi-column interesting order preserves full
  //    `(k1, k2)` order across zero-sort `MergeJoin`s into `StreamAgg` with
  //    ZERO `Sort`!
  env.MustExec("CREATE TABLE p (k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))");
  env.MustExec("CREATE TABLE q (k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))");
  env.MustExec("CREATE TABLE s (k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))");
  env.MustExec(
      "INSERT INTO p SELECT g / 10, g % 10, g FROM generate_series(1, 300) AS "
      "g");
  env.MustExec(
      "INSERT INTO q SELECT g / 10, g % 10, g * 2 FROM generate_series(1, 300) "
      "AS g");
  env.MustExec(
      "INSERT INTO s SELECT g / 10, g % 10, g * 3 FROM generate_series(1, 300) "
      "AS g");
  env.MustExec("ANALYZE p");
  env.MustExec("ANALYZE q");
  env.MustExec("ANALYZE s");

  {
    const std::string sql =
        "SELECT p.k1, p.k2, SUM(q.v + s.v) "
        "FROM p "
        "JOIN q ON p.k1 = q.k1 AND p.k2 = q.k2 "
        "JOIN s ON p.k1 = s.k1 AND p.k2 = s.k2 "
        "GROUP BY p.k1, p.k2 "
        "ORDER BY p.k1, p.k2";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos)
        << "Expected zero-sort MergeJoin + StreamAgg plan:\n"
        << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 300u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 0);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][2].GetInt8(), 5);  // 2 + 3
    EXPECT_EQ(res.rows[299][0].GetInt4(), 30);
    EXPECT_EQ(res.rows[299][1].GetInt4(), 0);
    EXPECT_EQ(res.rows[299][2].GetInt8(), 1500);  // 600 + 900
  }

  // 2. Stage 3 alignment (`LogicalGet::prefer_pk_order`):
  //    `a`, `b`, `c` each have 600 rows; `b` has a secondary index `idx_b_tag`
  //    where `b.tag = 1` matches ~20% (120 rows), making `IndexScan(idx_b_tag)`
  //    locally cheaper than `SeqScan(b)` — YET keeping PK-ordered `SeqScan(b)`
  //    avoids sorting and unlocks a zero-sort 3-way `MergeJoin` satisfying
  //    `ORDER BY a.id`! Stage 3 `SelectIndexesInPlan` MUST NOT override DPhyp's
  //    PK-order decision with an unaligned `IndexScan(idx_b_tag)`.
  env.MustExec("CREATE TABLE a (id INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE b (id INT PRIMARY KEY, tag INT, v INT)");
  env.MustExec("CREATE INDEX idx_b_tag ON b (tag)");
  env.MustExec("CREATE TABLE c (id INT PRIMARY KEY, v INT)");
  env.MustExec("INSERT INTO a SELECT g, g FROM generate_series(1, 600) AS g");
  env.MustExec(
      "INSERT INTO b SELECT g, g % 5, g * 10 FROM generate_series(1, 600) AS "
      "g");
  env.MustExec(
      "INSERT INTO c SELECT g, g * 100 FROM generate_series(1, 600) AS g");
  env.MustExec("ANALYZE a");
  env.MustExec("ANALYZE b");
  env.MustExec("ANALYZE c");

  {
    const std::string sql =
        "SELECT a.id, b.v, c.v "
        "FROM a "
        "JOIN b ON a.id = b.id "
        "JOIN c ON a.id = c.id "
        "WHERE b.tag = 1 "
        "ORDER BY a.id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos)
        << "Expected DPhyp + Stage 3 PK-order preservation with ZERO Sort:\n"
        << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 120u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(res.rows[0][2].GetInt4(), 100);
    EXPECT_EQ(res.rows[119][0].GetInt4(), 596);
  }

  // 3. Multi-column order-preserving `INLJ` chain:
  //    `orders` has secondary index `idx_orders_ts_cust (ts, cust_id)`, and
  //    `customers` / `regions` are indexed by PK. Joining 3 tables with
  //    `WHERE o.ts <= 50 ORDER BY o.ts, o.cust_id` chooses `orders` via
  //    `idx_orders_ts_cust` as the ordered outer driver feeding `INLJ`s ->
  //    preserves FULL 2-column composite `(ts, cust_id)` order with ZERO `Sort`!
  env.MustExec("CREATE TABLE regions (id INT PRIMARY KEY, name TEXT)");
  env.MustExec("CREATE TABLE customers (id INT PRIMARY KEY, region_id INT)");
  env.MustExec(
      "CREATE TABLE orders (id INT PRIMARY KEY, ts INT, cust_id INT, amt INT)");
  env.MustExec("CREATE INDEX idx_orders_ts_cust ON orders (ts, cust_id)");

  env.MustExec(
      "INSERT INTO regions SELECT g, 'R' || CAST(g AS TEXT) "
      "FROM generate_series(1, 500) AS g");
  env.MustExec(
      "INSERT INTO customers SELECT g, ((g - 1) % 500) + 1 "
      "FROM generate_series(1, 500) AS g");
  env.MustExec(
      "INSERT INTO orders SELECT g, g, ((g - 1) % 500) + 1, g * 5 "
      "FROM generate_series(1, 1000) AS g");
  env.MustExec("ANALYZE regions");
  env.MustExec("ANALYZE customers");
  env.MustExec("ANALYZE orders");

  {
    const std::string sql =
        "SELECT o.ts, o.cust_id, r.name "
        "FROM regions r "
        "JOIN customers c ON c.region_id = r.id "
        "JOIN orders o ON o.cust_id = c.id "
        "WHERE o.ts <= 50 "
        "ORDER BY o.ts, o.cust_id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos)
        << "Expected composite (ts, cust_id) order-preserving INLJ chain with "
           "ZERO Sort:\n"
        << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 50u);
    for (size_t i = 0; i < res.rows.size(); ++i) {
      EXPECT_EQ(res.rows[i][0].GetInt4(), static_cast<int32_t>(i + 1));
      EXPECT_EQ(res.rows[i][1].GetInt4(), static_cast<int32_t>(i + 1));
    }
  }

  // 4. Composite `ORDER BY DESC` (`BACKWARD` scan) across a join -> ZERO `Sort`!
  {
    const std::string sql =
        "SELECT p.k1, p.k2, q.v "
        "FROM p JOIN q ON p.k1 = q.k1 AND p.k2 = q.k2 "
        "ORDER BY p.k1 DESC, p.k2 DESC";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos)
        << "Expected backward-scan zero-sort MergeJoin for DESC order:\n"
        << plan;

    QueryResult res = env.MustExec(sql);
    ASSERT_EQ(res.rows.size(), 300u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 30);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 0);
    EXPECT_EQ(res.rows[299][0].GetInt4(), 0);
    EXPECT_EQ(res.rows[299][1].GetInt4(), 1);
  }
}

// =============================================================================
// Task 4: Expected Runtime Filter Pruning Benefit in DPhyp & Stage 3 Alignment
// =============================================================================

TEST(DphypParetoJoinOrderTest,
     RuntimeFilterAwareJoinCostingToggleCrossoverAndSafetyGuards) {
  Phase44bDb env("task4_rf");

  // Create a 2,000-row fact table with a non-covering secondary index on `d1`
  // and a 400-row dimension table `dim` where `dim.tag = 1` matches 64 rows
  // (`rf_sel = 64 / 400 = 0.16`, yielding strong Bloom pruning on `fact`).
  env.MustExec(
      "CREATE TABLE fact (id INT PRIMARY KEY, d1 INT, d2 INT, payload TEXT)");
  env.MustExec("CREATE INDEX idx_fact_d1 ON fact (d1)");
  env.MustExec("CREATE TABLE dim (k INT PRIMARY KEY, tag INT, label TEXT)");
  env.MustExec("CREATE TABLE dim2 (k INT PRIMARY KEY, tag INT)");

  env.MustExec(
      "INSERT INTO dim SELECT g, CASE WHEN g <= 64 THEN 1 ELSE 0 END, "
      "'D' || CAST(g AS TEXT) FROM generate_series(1, 400) AS g");
  env.MustExec(
      "INSERT INTO dim2 SELECT g, CASE WHEN g <= 20 THEN 1 ELSE 0 END "
      "FROM generate_series(1, 400) AS g");
  env.MustExec(
      "INSERT INTO fact SELECT g, ((g - 1) % 400) + 1, ((g - 1) % 400) + 1, "
      "'payload_' || CAST(g AS TEXT) FROM generate_series(1, 2000) AS g");
  env.MustExec("ANALYZE dim");
  env.MustExec("ANALYZE dim2");
  env.MustExec("ANALYZE fact");

  // 1. Toggle crossover (`enable_runtime_filter = off` vs `on`) + Stage 3
  //    `PREFER_HASH_WITH_RF` alignment:
  //    Project `fact.payload` so `idx_fact_d1` is non-covering: with 64 outer
  //    rows (`dim.tag = 1`), standalone non-BKA `INLJ` (~3704) beats raw
  //    `HashJoin` (~4600) when RF is OFF, yet RF-adjusted `HashJoin` (~2920)
  //    beats `INLJ` when RF is ON and survives Stage 3 (`SelectIndexesInPlan`)
  //    into `PhysicalOptimizer::AttachRuntimeFilters`!
  const std::string rf_sql =
      "SELECT COUNT(*), COUNT(fact.payload) "
      "FROM dim JOIN fact ON dim.k = fact.d1 "
      "WHERE dim.tag = 1";

  env.MustExec("SET enable_runtime_filter = off");
  const std::string plan_rf_off = env.MustExplain(rf_sql);
  QueryResult res_off = env.MustExec(rf_sql);

  env.MustExec("SET enable_runtime_filter = on");
  const std::string plan_rf_on = env.MustExplain(rf_sql, /*analyze=*/true);
  QueryResult res_on = env.MustExec(rf_sql);

  // When RF is OFF, `INLJ` beats raw `HashJoin`; when RF is ON, RF-aware
  // DPhyp + Stage 3 `PREFER_HASH_WITH_RF` selects `HashJoin` with live
  // `RuntimeFilter` pruning on `fact`!
  EXPECT_NE(plan_rf_off.find("IndexNestedLoopJoin"), std::string::npos)
      << "Expected INLJ when enable_runtime_filter=off:\n"
      << plan_rf_off;
  EXPECT_NE(plan_rf_on.find("HashJoin"), std::string::npos)
      << "Expected HashJoin when enable_runtime_filter=on:\n"
      << plan_rf_on;
  EXPECT_NE(plan_rf_on.find("rf_build=["), std::string::npos)
      << "Expected live RuntimeFilter in EXPLAIN ANALYZE:\n"
      << plan_rf_on;
  EXPECT_NE(plan_rf_on.find("rf_filtered=1680"), std::string::npos)
      << "Expected 1680 rows pruned by RuntimeFilter:\n"
      << plan_rf_on;

  ASSERT_EQ(res_off.rows.size(), 1u);
  ASSERT_EQ(res_on.rows.size(), 1u);
  EXPECT_EQ(res_off.rows[0][0].GetInt8(), 320);
  EXPECT_EQ(res_on.rows[0][0].GetInt8(), res_off.rows[0][0].GetInt8());
  EXPECT_EQ(res_on.rows[0][1].GetInt8(), res_off.rows[0][1].GetInt8());

  // 2. 3-way star join (`fact` + `dim` + `dim2`) with RF enabled: live
  //    `RuntimeFilter` attaches cleanly on `dim2` (most selective Build) ->
  //    pruning 1,900 of 2,000 rows at `SeqScan on fact`!
  {
    const std::string star_sql =
        "SELECT COUNT(*) "
        "FROM fact "
        "JOIN dim ON fact.d1 = dim.k "
        "JOIN dim2 ON fact.d2 = dim2.k "
        "WHERE dim.tag = 1 AND dim2.tag = 1";
    const std::string star_plan = env.MustExplain(star_sql, /*analyze=*/true);
    EXPECT_NE(star_plan.find("rf_build=["), std::string::npos) << star_plan;
    EXPECT_NE(star_plan.find("rf_filtered=1900"), std::string::npos)
        << star_plan;

    QueryResult res = env.MustExec(star_sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 100);  // 20 matching keys * 5 rows each
  }

  // 3. Non-RF-eligible safety guards: `FULL OUTER JOIN` never falsely
  //    credits/attaches RF and returns exact results.
  {
    const std::string full_sql =
        "SELECT COUNT(*) FROM dim FULL OUTER JOIN fact ON dim.k = fact.d1 "
        "WHERE dim.k <= 10 OR fact.id <= 10";
    const std::string full_plan = env.MustExplain(full_sql);
    EXPECT_EQ(full_plan.find("rf_build="), std::string::npos) << full_plan;
    QueryResult res = env.MustExec(full_sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 50);
  }
}

// =============================================================================
// Independent Pro Review Hardening Regressions (C1, C2, I1, I2, I3, I4)
// =============================================================================

TEST(DphypParetoJoinOrderTest, ProReviewHardeningC1C2AndI1ToI4Regressions) {
  Phase44bDb env("hardening");

  // ---------------------------------------------------------------------------
  // C1: Non-EC fault-free `is_pure_inner_free` hyperedges MUST stay in exact
  //     DPhyp (`join_dp_used_fallback == false`, `csg_cmp_pairs > 0`)!
  // ---------------------------------------------------------------------------
  for (int i = 0; i < 6; ++i) {
    const std::string t = "h" + std::to_string(i);
    env.MustExec("CREATE TABLE " + t + " (k INT PRIMARY KEY, v INT)");
    env.MustExec("INSERT INTO " + t + " VALUES (1, 10), (2, 20), (3, 30)");
    env.MustExec("ANALYZE " + t);
  }
  {
    const std::string coalesce_chain =
        "SELECT h0.k, h5.v FROM h0 "
        "INNER JOIN h1 ON COALESCE(h0.k, 0) = h1.k "
        "INNER JOIN h2 ON COALESCE(h1.k, 0) = h2.k "
        "INNER JOIN h3 ON COALESCE(h2.k, 0) = h3.k "
        "INNER JOIN h4 ON COALESCE(h3.k, 0) = h4.k "
        "INNER JOIN h5 ON h4.k IS NOT DISTINCT FROM h5.k "
        "ORDER BY h0.k";
    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(coalesce_chain, cfg);
    EXPECT_FALSE(opt.stats.join_dp_used_fallback);
    EXPECT_GT(opt.stats.join_dp_csg_cmp_pairs, 0u);

    QueryResult res = env.MustExec(coalesce_chain);
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 3);
  }
  {
    // 3-way non-EC pure inner predicate `COALESCE(h0.k, h1.k) = h2.k`.
    const std::string three_way =
        "SELECT h0.k, h1.k, h2.k FROM h0 "
        "INNER JOIN h1 ON h0.k < h1.k "
        "INNER JOIN h2 ON COALESCE(h0.k, h1.k) = h2.k "
        "ORDER BY h0.k, h1.k";
    OptimizerConfig cfg;
    auto opt = env.OptimizeSql(three_way, cfg);
    EXPECT_FALSE(opt.stats.join_dp_used_fallback);
    EXPECT_GT(opt.stats.join_dp_csg_cmp_pairs, 0u);

    QueryResult res = env.MustExec(three_way);
    ASSERT_EQ(res.rows.size(), 3u);  // (1,2,1), (1,3,1), (2,3,2)
  }

  // ---------------------------------------------------------------------------
  // C2a: Mixed multi-leaf EC + parameterized `$1 = 1` conjunct on `INNER` join
  //      MUST NEVER drop `$1 = 1` when EC reorders `(B, C)` before `A`!
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE TABLE c2a (k INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE c2b (k INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE c2c (k INT PRIMARY KEY, v INT)");
  env.MustExec("INSERT INTO c2a SELECT g, g FROM generate_series(1, 300) AS g");
  env.MustExec("INSERT INTO c2b VALUES (1, 10), (2, 20)");
  env.MustExec("INSERT INTO c2c VALUES (1, 100), (2, 200)");
  env.MustExec("ANALYZE c2a");
  env.MustExec("ANALYZE c2b");
  env.MustExec("ANALYZE c2c");

  {
    const std::string param_sql =
        "SELECT c2a.k, c2b.v, c2c.v "
        "FROM (c2a INNER JOIN c2b ON c2a.k = c2b.k) "
        "INNER JOIN c2c ON (c2b.k = c2c.k AND $1 = 1) "
        "ORDER BY c2a.k";
    ASSERT_TRUE(env.sess_->Parse("c2a_stmt", param_sql, {23}).ok());

    // `$1 = 0` MUST evaluate `0 = 1` -> 0 rows!
    ASSERT_TRUE(env.sess_->BindText("p_false", "c2a_stmt", {"0"}).ok());
    auto res_false = env.sess_->ExecutePortal("p_false", 0);
    ASSERT_TRUE(res_false.ok()) << res_false.status().message();
    EXPECT_TRUE(res_false.value().rows.empty());
    ASSERT_TRUE(env.sess_->ClosePortal("p_false").ok());

    // `$1 = 1` returns both matching rows.
    ASSERT_TRUE(env.sess_->BindText("p_true", "c2a_stmt", {"1"}).ok());
    auto res_true = env.sess_->ExecutePortal("p_true", 0);
    ASSERT_TRUE(res_true.ok()) << res_true.status().message();
    ASSERT_EQ(res_true.value().rows.size(), 2u);
    ASSERT_TRUE(env.sess_->ClosePortal("p_true").ok());
  }

  // ---------------------------------------------------------------------------
  // C2b: Correlated degenerate `INNER` descendant below pure `INNER` join MUST
  //      NEVER drop the correlated predicate!
  // ---------------------------------------------------------------------------
  env.MustExec("CREATE TABLE c2_outer (id INT PRIMARY KEY, x INT)");
  env.MustExec("INSERT INTO c2_outer VALUES (1, 10), (2, 999)");
  env.MustExec("CREATE TABLE c2d (k INT PRIMARY KEY, v INT)");
  env.MustExec("INSERT INTO c2d VALUES (1, 1000), (2, 2000)");
  env.MustExec("ANALYZE c2_outer");
  env.MustExec("ANALYZE c2d");
  {
    const std::string corr_sql =
        "SELECT o.id FROM c2_outer o "
        "WHERE EXISTS ("
        "  SELECT 1 FROM (c2a INNER JOIN c2b ON c2a.k = c2b.k) "
        "  INNER JOIN c2c ON c2b.v + c2c.k = o.x + 1 "
        "  INNER JOIN c2d ON c2b.k = c2d.k AND c2c.k = c2d.k"
        ") ORDER BY o.id";
    // Only o.id = 1 (x = 10 -> x + 1 = 11 == c2b.v(10) + c2c.k(1)) matches!
    QueryResult res = env.MustExec(corr_sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
  }

  // ---------------------------------------------------------------------------
  // I1: `INLJ` on `(outer=b, inner=a)` MUST NOT falsely claim `ORDER BY a.k`
  //     via region EC and prune zero-sort `MergeJoin(a, b)`!
  // ---------------------------------------------------------------------------
  {
    env.MustExec("CREATE TABLE i1a (k INT PRIMARY KEY, v INT)");
    env.MustExec("CREATE TABLE i1b (k INT PRIMARY KEY, tag INT, v INT)");
    env.MustExec(
        "INSERT INTO i1a SELECT g, g FROM generate_series(1, 500) AS g");
    env.MustExec(
        "INSERT INTO i1b SELECT g, CASE WHEN g <= 100 THEN 1 ELSE 0 END, g "
        "FROM generate_series(1, 500) AS g");
    env.MustExec("ANALYZE i1a");
    env.MustExec("ANALYZE i1b");

    const std::string i1_sql =
        "SELECT i1a.k, i1b.v FROM i1a INNER JOIN i1b ON i1a.k = i1b.k "
        "WHERE i1b.tag = 1 ORDER BY i1a.k";
    const std::string i1_plan = env.MustExplain(i1_sql);
    EXPECT_NE(i1_plan.find("MergeJoin"), std::string::npos) << i1_plan;
    EXPECT_EQ(i1_plan.find("Sort"), std::string::npos) << i1_plan;
    QueryResult res = env.MustExec(i1_sql);
    ASSERT_EQ(res.rows.size(), 100u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[99][0].GetInt4(), 100);
  }

  // ---------------------------------------------------------------------------
  // I2: `PREFER_HASH_WITH_RF` Build/Probe orientation preserved in
  //     `PhysicalOptimizer::LowerJoinNode` on Build-outer `LEFT JOIN`!
  // ---------------------------------------------------------------------------
  {
    env.MustExec("CREATE TABLE i2_dim (id INT PRIMARY KEY, k INT)");
    env.MustExec("CREATE TABLE i2_fact (id INT PRIMARY KEY, d1 INT, pad TEXT)");
    // `i2_dim` has 400 rows with ONLY 10 distinct `k` values (`1..10`), while
    // `i2_fact` has 360 rows with 360 distinct `d1` values (`1..360`).
    // Raw row count favors building on `i2_fact` (`360 < 400`, physical
    // `RIGHT`, NO RF), whereas RF-aware DPhyp picks Build-outer `LEFT`
    // (`rf_sel = 10/360 = 0.05`) and `LowerJoinNode` MUST preserve `LEFT` + RF!
    env.MustExec(
        "INSERT INTO i2_dim SELECT g, ((g - 1) % 10) + 1 "
        "FROM generate_series(1, 400) AS g");
    env.MustExec(
        "INSERT INTO i2_fact SELECT g, g, "
        "'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx' "
        "FROM generate_series(1, 360) AS g");
    env.MustExec("ANALYZE i2_dim");
    env.MustExec("ANALYZE i2_fact");

    const std::string i2_sql =
        "SELECT COUNT(*), COUNT(i2_fact.pad) "
        "FROM i2_dim LEFT JOIN i2_fact ON i2_dim.k = i2_fact.d1";
    const std::string i2_plan = env.MustExplain(i2_sql, /*analyze=*/true);
    EXPECT_NE(i2_plan.find("HashJoin [LEFT]"), std::string::npos) << i2_plan;
    EXPECT_NE(i2_plan.find("rf_build=["), std::string::npos) << i2_plan;

    QueryResult res = env.MustExec(i2_sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 400);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 400);
  }

  // ---------------------------------------------------------------------------
  // I4: `DESC` index `BACKWARD` scan for `ORDER BY ASC`, plus 1-col nullable
  //     `UNIQUE` index `NULLS FIRST` / `NULLS LAST` variants!
  // ---------------------------------------------------------------------------
  {
    env.MustExec("CREATE TABLE i4_desc (id INT PRIMARY KEY, k INT, v INT)");
    env.MustExec("CREATE INDEX idx_i4_k_desc ON i4_desc (k DESC)");
    env.MustExec("CREATE TABLE i4_ref (k INT PRIMARY KEY, tag INT)");
    env.MustExec(
        "INSERT INTO i4_desc SELECT g, g, g * 3 FROM generate_series(1, 400) "
        "AS g");
    env.MustExec(
        "INSERT INTO i4_ref SELECT g, 1 FROM generate_series(1, 400) AS g");
    env.MustExec("ANALYZE i4_desc");
    env.MustExec("ANALYZE i4_ref");

    const std::string desc_asc_sql =
        "SELECT i4_desc.k, i4_ref.tag "
        "FROM i4_desc INNER JOIN i4_ref ON i4_desc.k = i4_ref.k "
        "ORDER BY i4_desc.k ASC";
    const std::string desc_asc_plan = env.MustExplain(desc_asc_sql);
    EXPECT_NE(desc_asc_plan.find("backward"), std::string::npos)
        << desc_asc_plan;
    EXPECT_EQ(desc_asc_plan.find("Sort"), std::string::npos) << desc_asc_plan;

    QueryResult res = env.MustExec(desc_asc_sql);
    ASSERT_EQ(res.rows.size(), 400u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[399][0].GetInt4(), 400);

    // 1-col nullable `UNIQUE` index with `ORDER BY u ASC NULLS FIRST`.
    env.MustExec("CREATE TABLE i4_uniq (id INT PRIMARY KEY, u INT UNIQUE)");
    env.MustExec(
        "INSERT INTO i4_uniq SELECT g, CASE WHEN g <= 5 THEN NULL ELSE g END "
        "FROM generate_series(1, 200) AS g");
    env.MustExec("ANALYZE i4_uniq");

    const std::string uniq_nf_sql =
        "SELECT i4_uniq.u, i4_ref.tag "
        "FROM i4_uniq LEFT JOIN i4_ref ON i4_uniq.u = i4_ref.k "
        "ORDER BY i4_uniq.u ASC NULLS FIRST LIMIT 10";
    QueryResult res_nf = env.MustExec(uniq_nf_sql);
    ASSERT_EQ(res_nf.rows.size(), 10u);
    for (int i = 0; i < 5; ++i) {
      EXPECT_TRUE(res_nf.rows[static_cast<size_t>(i)][0].IsNull());
    }
    EXPECT_EQ(res_nf.rows[5][0].GetInt4(), 6);
  }
}

}  // namespace
}  // namespace rocksql
