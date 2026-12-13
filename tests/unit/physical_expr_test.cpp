// =============================================================================
// tests/unit/physical_expr_test.cpp — PhysicalExpr IR, Visitor & Lowering Tests
// =============================================================================
//
// Verifies the binder-free `PhysicalExpr` hierarchy, exhaustive 13-kind
// traversal (`VisitPhysicalExpr`, `TransformPhysicalExpr`), structural equality
// (`PhysicalExprEquals`), `PhysicalSubqueryExpr` O(1) `compiled_plan` sharing
// and `subquery_id` preservation, `LowerSimpleBoundExprToPhysical` rejections,
// and non-mutating correlated subquery lowering across competing `SlotMap`s.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/function_registry.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "plan/plan_types.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

TEST(PhysicalExprTest, All13KindsCloneEqualsAndExhaustiveVisit) {
  const ScalarFunction* abs_fn =
      FunctionRegistry::Instance().LookupScalar("abs");
  ASSERT_NE(abs_fn, nullptr);

  auto dummy_plan = std::make_shared<PhysicalValuesNode>(
      std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}}},
      std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});

  // Build one composite expression tree exercising all 13 `PhysicalExprKind`s.
  std::vector<std::unique_ptr<PhysicalExpr>> coal_args;
  coal_args.push_back(
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(7)));
  coal_args.push_back(
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::INT4}));
  coal_args.push_back(std::make_unique<PhysicalColumnRefExpr>(
      2, LogicalType{TypeId::INT4}, "c2"));
  coal_args.push_back(std::make_unique<PhysicalOuterColRefExpr>(
      1, 4, LogicalType{TypeId::INT4}, "o4"));

  std::vector<std::unique_ptr<PhysicalExpr>> sf_args;
  sf_args.push_back(std::make_unique<PhysicalUnaryExpr>(
      UnaryOp::MINUS, LogicalType{TypeId::INT4},
      std::make_unique<PhysicalCastExpr>(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(9)),
          LogicalType{TypeId::INT4})));
  coal_args.push_back(std::make_unique<PhysicalScalarFuncExpr>(
      abs_fn, LogicalType{TypeId::INT4}, std::move(sf_args)));

  auto cond_bool = std::make_unique<PhysicalBoolExpr>(
      BoolOp::AND,
      std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                                  "a"),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1))),
      std::make_unique<PhysicalNullTestExpr>(
          NullTestOp::IS_NOT_NULL,
          std::make_unique<PhysicalSubqueryExpr>(
              SubqueryKind::IN_SUBQUERY, LogicalType{TypeId::BOOLEAN},
              std::make_unique<PhysicalColumnRefExpr>(
                  1, LogicalType{TypeId::INT4}, "b"),
              /*correlated=*/false, /*id=*/0, dummy_plan, BinaryOp::EQ)));

  std::vector<PhysicalCaseWhen> whens;
  whens.push_back(PhysicalCaseWhen{
      std::move(cond_bool),
      std::make_unique<PhysicalCoalesceExpr>(LogicalType{TypeId::INT4},
                                             std::move(coal_args)),
  });

  auto root = std::make_unique<PhysicalCaseExpr>(
      LogicalType{TypeId::INT4}, std::move(whens),
      std::make_unique<PhysicalConstantExpr>(
          Value::Null(LogicalType{TypeId::INT4})));

  // Verify every single one of the 13 `PhysicalExprKind`s is visited.
  std::set<PhysicalExprKind> visited_kinds;
  VisitPhysicalExpr(*root, [&](const PhysicalExpr& node) {
    visited_kinds.insert(node.kind);
  });
  EXPECT_EQ(visited_kinds.size(), 13u);

  // Verify deep clone preserves structural equality AND shares `compiled_plan`
  // in O(1) while preserving `subquery_id`.
  std::unique_ptr<PhysicalExpr> cloned = root->Clone();
  ASSERT_NE(cloned, nullptr);
  EXPECT_TRUE(PhysicalExprEquals(*root, *cloned));

  const PhysicalSubqueryExpr* orig_sub = nullptr;
  const PhysicalSubqueryExpr* clone_sub = nullptr;
  VisitPhysicalExpr(*root, [&](const PhysicalExpr& node) {
    if (node.kind == PhysicalExprKind::SUBQUERY) {
      orig_sub = static_cast<const PhysicalSubqueryExpr*>(&node);
    }
  });
  VisitPhysicalExpr(*cloned, [&](const PhysicalExpr& node) {
    if (node.kind == PhysicalExprKind::SUBQUERY) {
      clone_sub = static_cast<const PhysicalSubqueryExpr*>(&node);
    }
  });
  ASSERT_NE(orig_sub, nullptr);
  ASSERT_NE(clone_sub, nullptr);
  EXPECT_NE(orig_sub->subquery_id, 0u);
  EXPECT_EQ(orig_sub->subquery_id, clone_sub->subquery_id);
  EXPECT_EQ(orig_sub->compiled_plan.get(), dummy_plan.get());
  EXPECT_EQ(clone_sub->compiled_plan.get(), dummy_plan.get());
  EXPECT_EQ(dummy_plan.use_count(), 3);

  // Verify NaN reflexivity in `PhysicalExprEquals`.
  PhysicalConstantExpr nan_a(
      Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()));
  PhysicalConstantExpr nan_b(
      Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()));
  EXPECT_TRUE(PhysicalExprEquals(nan_a, nan_b));
}

TEST(PhysicalExprTest, SimpleLoweringSucceedsAndRejectsNonExecutableKinds) {
  // Valid simple expression with pre-resolved `col_idx` lowers cleanly.
  auto ok_bound = std::make_unique<BoundBinaryExpr>(
      BinaryOp::ADD, LogicalType{TypeId::INT4},
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, 0},
                                           /*physical_col_idx=*/2,
                                           LogicalType{TypeId::INT4}, "x"),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(5)));

  auto ok_res = LowerSimpleBoundExprToPhysical(*ok_bound);
  ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
  ASSERT_EQ(ok_res.value()->kind, PhysicalExprKind::BINARY);
  const auto& bin = static_cast<const PhysicalBinaryExpr&>(*ok_res.value());
  ASSERT_EQ(bin.left->kind, PhysicalExprKind::COLUMN_REF);
  EXPECT_EQ(static_cast<const PhysicalColumnRefExpr&>(*bin.left).col_idx, 2u);

  // Unresolved `col_idx == kInvalidSlot` must fail cleanly.
  BoundColumnRefExpr unresolved_ref(ColumnBinding{1, 0},
                                    LogicalType{TypeId::INT4}, "bad");
  EXPECT_FALSE(LowerSimpleBoundExprToPhysical(unresolved_ref).ok());

  // `OUTER_COLUMN_REF` must be rejected by simple lowering.
  BoundOuterColRefExpr outer_ref(/*depth=*/1, /*physical_idx=*/0,
                                 LogicalType{TypeId::INT4}, "o");
  EXPECT_FALSE(LowerSimpleBoundExprToPhysical(outer_ref).ok());

  // `SUBQUERY` must be rejected by simple lowering.
  BoundSubqueryExpr sub_expr(SubqueryKind::EXISTS, LogicalType{TypeId::BOOLEAN},
                             nullptr, std::make_unique<BoundSelect>());
  EXPECT_FALSE(LowerSimpleBoundExprToPhysical(sub_expr).ok());

  // `AGGREGATE`, `GROUPING_FUNC`, and `WINDOW` must all be rejected.
  const AggregateFunction* cnt_fn =
      FunctionRegistry::Instance().LookupAggregate("count");
  ASSERT_NE(cnt_fn, nullptr);
  BoundAggExpr agg_expr(cnt_fn, LogicalType{TypeId::INT8}, {}, /*star=*/true);
  EXPECT_FALSE(LowerSimpleBoundExprToPhysical(agg_expr).ok());

  BoundGroupingExpr grp_expr({}, {0});
  EXPECT_FALSE(LowerSimpleBoundExprToPhysical(grp_expr).ok());

  BoundWindowExpr win_expr(WindowFuncKind::ROW_NUMBER, nullptr,
                           LogicalType{TypeId::INT8}, {}, /*star=*/false,
                           nullptr, {}, {}, BoundWindowFrame{});
  EXPECT_FALSE(LowerSimpleBoundExprToPhysical(win_expr).ok());
}

TEST(PhysicalExprTest, CorrelatedSubqueryLoweringClonesWithoutMutatingSource) {
  // Construct a correlated `BoundSubqueryExpr` whose inner `BoundSelect`
  // references outer `ColumnBinding{42, 0}` with unset `outer_col_idx`.
  const ColumnBinding outer_binding{42, 0};
  auto inner_select = std::make_unique<BoundSelect>();
  inner_select->select_list.push_back(BoundSelectItem{
      "o", std::make_unique<BoundOuterColRefExpr>(
               /*depth=*/1, outer_binding, LogicalType{TypeId::INT4}, "o")});

  BoundSubqueryExpr bound_sub(SubqueryKind::SCALAR, LogicalType{TypeId::INT4},
                              nullptr, std::move(inner_select), {outer_binding},
                              /*correlated=*/true);

  // Track the stamped `outer_col_idx` seen by the subquery compiler across two
  // competing outer `SlotMap`s (e.g., left-deep vs right-deep join candidate).
  static std::vector<uint32_t> observed_outer_slots;
  observed_outer_slots.clear();

  planner_detail::LowerContext lctx;
  lctx.compile_subquery = [](const BoundSelect& compiled_sel,
                             const OptimizerContext& /*ctx*/)
      -> Result<std::shared_ptr<const PhysicalPlanNode>> {
    if (compiled_sel.select_list.empty() ||
        compiled_sel.select_list[0].expr == nullptr ||
        compiled_sel.select_list[0].expr->kind !=
            BoundExprKind::OUTER_COLUMN_REF) {
      return Status::Error(SqlState::INTERNAL_ERROR, "unexpected test select");
    }
    const auto& oref = static_cast<const BoundOuterColRefExpr&>(
        *compiled_sel.select_list[0].expr);
    observed_outer_slots.push_back(oref.outer_col_idx);
    return std::shared_ptr<const PhysicalPlanNode>(
        std::make_shared<PhysicalValuesNode>(
            std::vector<ColumnSchema>{{"o", LogicalType{TypeId::INT4}}},
            std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{}));
  };

  planner_detail::SlotMap candidate_a{{outer_binding, 1u}};
  planner_detail::SlotMap candidate_b{{outer_binding, 7u}};

  auto phys_a = LowerBoundExprToPhysical(&bound_sub, candidate_a, lctx);
  ASSERT_TRUE(phys_a.ok()) << phys_a.status().message();
  auto phys_b = LowerBoundExprToPhysical(&bound_sub, candidate_b, lctx);
  ASSERT_TRUE(phys_b.ok()) << phys_b.status().message();

  // Each candidate must see its own outer slot, get a distinct `subquery_id`,
  // and leave the original `const BoundSubqueryExpr`'s `outer_col_idx`
  // untouched (`kInvalidSlot`).
  ASSERT_EQ(observed_outer_slots.size(), 2u);
  EXPECT_EQ(observed_outer_slots[0], 1u);
  EXPECT_EQ(observed_outer_slots[1], 7u);

  const auto& orig_inner_ref = static_cast<const BoundOuterColRefExpr&>(
      *bound_sub.subquery->select_list[0].expr);
  EXPECT_EQ(orig_inner_ref.outer_col_idx, BoundOuterColRefExpr::kInvalidSlot);

  const auto& sub_a = static_cast<const PhysicalSubqueryExpr&>(*phys_a.value());
  const auto& sub_b = static_cast<const PhysicalSubqueryExpr&>(*phys_b.value());
  EXPECT_NE(sub_a.subquery_id, sub_b.subquery_id);
  EXPECT_NE(sub_a.compiled_plan.get(), sub_b.compiled_plan.get());
}

TEST(PhysicalExprTest, WindowSpecLoweringDropsRedundantPartitionAndOrderBy) {
  const ColumnBinding b_part{10, 0};
  const ColumnBinding b_arg{10, 1};

  // Put a subquery inside the redundant per-window `partition_by` to prove
  // `LowerWindowSpec` drops it instead of compiling it a second time.
  int compile_calls = 0;
  static int* s_compile_calls = nullptr;
  s_compile_calls = &compile_calls;

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::make_unique<BoundColumnRefExpr>(
      b_arg, LogicalType{TypeId::INT4}, "v"));

  std::vector<std::unique_ptr<BoundExpr>> part_by;
  part_by.push_back(std::make_unique<BoundSubqueryExpr>(
      SubqueryKind::SCALAR, LogicalType{TypeId::INT4}, nullptr,
      std::make_unique<BoundSelect>()));

  std::vector<BoundOrderByItem> ord_by;
  ord_by.push_back(BoundOrderByItem{std::make_unique<BoundColumnRefExpr>(
                                        b_part, LogicalType{TypeId::INT4}, "p"),
                                    false, false});

  BoundWindowFrame frame;
  frame.mode = WindowFrameMode::ROWS;
  frame.start = BoundWindowFrameBound{
      WindowFrameBoundKind::OFFSET_PRECEDING,
      std::make_unique<BoundConstantExpr>(Value::MakeInt8(2))};
  frame.end = BoundWindowFrameBound{WindowFrameBoundKind::CURRENT_ROW, nullptr};

  const AggregateFunction* sum_fn =
      FunctionRegistry::Instance().LookupAggregate("sum");
  ASSERT_NE(sum_fn, nullptr);

  BoundWindowExpr bound_win(WindowFuncKind::AGGREGATE, sum_fn,
                            LogicalType{TypeId::INT8}, std::move(args),
                            /*star=*/false, nullptr, std::move(part_by),
                            std::move(ord_by), std::move(frame));

  planner_detail::SlotMap slots{{b_part, 0u}, {b_arg, 1u}};
  planner_detail::LowerContext lctx;
  lctx.compile_subquery = [](const BoundSelect& /*sel*/,
                             const OptimizerContext& /*ctx*/)
      -> Result<std::shared_ptr<const PhysicalPlanNode>> {
    ++(*s_compile_calls);
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "must not compile dropped per-window partition_by");
  };

  auto win_res = LowerWindowSpec(bound_win, slots, lctx);
  ASSERT_TRUE(win_res.ok()) << win_res.status().message();
  EXPECT_EQ(compile_calls, 0);
  ASSERT_EQ(win_res.value().args.size(), 1u);
  EXPECT_EQ(static_cast<const PhysicalColumnRefExpr&>(*win_res.value().args[0])
                .col_idx,
            1u);
  ASSERT_NE(win_res.value().frame.start.offset, nullptr);
  EXPECT_EQ(win_res.value().frame.start.offset->kind,
            PhysicalExprKind::CONSTANT);
}

TEST(PhysicalExprTest, EstimateTableRowWidthUsesLiveTableStats) {
  TableCatalogEntry tbl;
  tbl.table_id = 1;
  tbl.table_name = "t";
  tbl.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "payload", LogicalType{TypeId::TEXT}, true},
  };

  // Without stats: header (24) + INT4 (4) + default TEXT width.
  const double default_w = EstimateTableRowWidthBytes(tbl, nullptr);
  EXPECT_GT(default_w, kTupleHeaderOverheadBytes);

  // With live TableStats reporting wide 200-byte TEXT column: width increases.
  auto stats = std::make_shared<TableStats>();
  stats->table_id = 1;
  stats->row_count = 1000;
  ColumnStats payload_cs;
  payload_cs.col_id = 1;
  payload_cs.avg_width = 200;
  payload_cs.null_frac = 0.0;
  stats->column_stats.push_back(payload_cs);
  stats->BuildEncodedCaches();

  const double live_w = EstimateTableRowWidthBytes(tbl, stats);
  EXPECT_NEAR(live_w, kTupleHeaderOverheadBytes + 4.0 + 200.0, 1e-6);
}

TEST(PhysicalExprTest, ForEachPhysicalNodeExprVisitsAggAndWindowSpecs) {
  auto make_sub = [](uint64_t id, TypeId tid = TypeId::INT4) {
    auto plan = std::make_shared<PhysicalValuesNode>(
        std::vector<ColumnSchema>{{"v", LogicalType{tid}}},
        std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});
    return std::make_unique<PhysicalSubqueryExpr>(SubqueryKind::SCALAR,
                                                  LogicalType{tid}, nullptr,
                                                  false, id, std::move(plan));
  };

  auto collect_sub_ids = [](const PhysicalPlanNode& node) {
    std::set<uint64_t> ids;
    ForEachPhysicalNodeExpr(node, [&](const PhysicalExpr& expr) {
      VisitPhysicalExpr(expr, [&](const PhysicalExpr& e) {
        if (e.kind == PhysicalExprKind::SUBQUERY) {
          ids.insert(static_cast<const PhysicalSubqueryExpr&>(e).subquery_id);
        }
      });
    });
    return ids;
  };

  // 1. `PhysicalHashAggNode`: subqueries inside `agg.args` (id=101) and
  //    `agg.filter_expr` (id=102) must both be visited.
  {
    const AggregateFunction* sum_fn =
        FunctionRegistry::Instance().LookupAggregate("sum");
    ASSERT_NE(sum_fn, nullptr);

    std::vector<PhysicalAggSpec> aggs;
    PhysicalAggSpec spec;
    spec.func = sum_fn;
    spec.return_type = LogicalType{TypeId::INT8};
    spec.args.push_back(make_sub(101, TypeId::INT4));
    spec.filter_expr = make_sub(102, TypeId::BOOLEAN);
    aggs.push_back(std::move(spec));

    auto child = std::make_unique<PhysicalValuesNode>(
        std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}}},
        std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});
    PhysicalHashAggNode agg_node(
        /*group_by=*/{}, std::move(aggs),
        std::vector<ColumnSchema>{{"s", LogicalType{TypeId::INT8}}},
        std::move(child));

    EXPECT_EQ(collect_sub_ids(agg_node), (std::set<uint64_t>{101, 102}));
  }

  // 2. `PhysicalWindowNode`: subqueries inside `win.args` (201),
  //    `win.filter_expr` (202), `win.frame.start.offset` (203), and
  //    `win.frame.end.offset` (204) must all be visited.
  {
    const AggregateFunction* sum_fn =
        FunctionRegistry::Instance().LookupAggregate("sum");
    ASSERT_NE(sum_fn, nullptr);

    PhysicalWindowSpec wspec;
    wspec.win_kind = WindowFuncKind::AGGREGATE;
    wspec.agg_func = sum_fn;
    wspec.return_type = LogicalType{TypeId::INT8};
    wspec.args.push_back(make_sub(201, TypeId::INT4));
    wspec.filter_expr = make_sub(202, TypeId::BOOLEAN);
    wspec.frame.mode = WindowFrameMode::ROWS;
    wspec.frame.start.kind = WindowFrameBoundKind::OFFSET_PRECEDING;
    wspec.frame.start.offset = make_sub(203, TypeId::INT8);
    wspec.frame.end.kind = WindowFrameBoundKind::OFFSET_FOLLOWING;
    wspec.frame.end.offset = make_sub(204, TypeId::INT8);

    std::vector<PhysicalWindowSpec> wins;
    wins.push_back(std::move(wspec));

    auto child = std::make_unique<PhysicalValuesNode>(
        std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}}},
        std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});
    PhysicalWindowNode win_node(
        /*partition_by=*/{}, /*order_by=*/{}, std::move(wins),
        std::vector<ColumnSchema>{{"x", LogicalType{TypeId::INT4}},
                                  {"w", LogicalType{TypeId::INT8}}},
        std::move(child));

    EXPECT_EQ(collect_sub_ids(win_node),
              (std::set<uint64_t>{201, 202, 203, 204}));
  }
}

TEST(PhysicalExprTest, AdaptiveInljCostSpecHonorsCustomOptimizerConfig) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_phys_expr_inlj_cost_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto session = db->CreateSession();

  ASSERT_TRUE(
      session->Execute("CREATE TABLE small_t (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      session->Execute("CREATE TABLE big_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(session->Execute("INSERT INTO small_t VALUES (1), (2)").ok());
  ASSERT_TRUE(
      session
          ->Execute(
              "INSERT INTO big_t SELECT g, g FROM generate_series(1, 500) g")
          .ok());
  ASSERT_TRUE(session->Execute("ANALYZE small_t").ok());
  ASSERT_TRUE(session->Execute("ANALYZE big_t").ok());

  auto parsed = Parser::Parse(
      "SELECT small_t.id, big_t.v FROM small_t JOIN big_t ON small_t.id = "
      "big_t.id");
  ASSERT_TRUE(parsed.ok());
  auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
  ASSERT_TRUE(bound.ok());
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  ASSERT_TRUE(logical.ok());

  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  opt_ctx.config.cost.seq_page_cost = 1.75;
  opt_ctx.config.cost.random_page_cost = 6.25;
  opt_ctx.config.cost.index_covering_row_cost = 0.08;
  opt_ctx.config.cost.inlj_probe_setup_cost = 0.35;
  opt_ctx.config.cost.hash_build_row_cost = 0.07;
  opt_ctx.config.cost.hash_probe_row_cost = 0.04;
  opt_ctx.config.cost.spill_io_penalty = 0.22;

  auto optimized =
      Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
  auto physical = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
  ASSERT_TRUE(physical.ok()) << physical.status().message();

  std::function<const PhysicalIndexNestedLoopJoinNode*(const PhysicalPlanNode*)>
      find_inlj = [&](const PhysicalPlanNode* n)
      -> const PhysicalIndexNestedLoopJoinNode* {
    if (n == nullptr)
      return nullptr;
    if (n->kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN) {
      return static_cast<const PhysicalIndexNestedLoopJoinNode*>(n);
    }
    for (const auto& ch : n->children) {
      if (const auto* f = find_inlj(ch.get()))
        return f;
    }
    return nullptr;
  };

  const auto* inlj = find_inlj(physical.value().get());
  ASSERT_NE(inlj, nullptr);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.seq_page_cost, 1.75);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.random_page_cost, 6.25);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.index_covering_row_cost, 0.08);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.inlj_probe_setup_cost, 0.35);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.hash_build_row_cost, 0.07);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.hash_probe_row_cost, 0.04);
  EXPECT_DOUBLE_EQ(inlj->cost_spec.spill_io_penalty, 0.22);
  EXPECT_GT(inlj->cost_spec.default_table_rows, 0.0);

  session.reset();
  db.reset();
  std::filesystem::remove_all(dir, ec);
}

TEST(PhysicalExprTest, FkCascadeExprMapEnforcesSetDefaultAndCheckConstraints) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_phys_expr_fk_cascade_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto session = db->CreateSession();

  // Multi-hop FK cascade with non-trivial DEFAULT expression (`90 + 9 = 99`)
  // and a CHECK constraint on the cascaded child table.
  ASSERT_TRUE(
      session->Execute("CREATE TABLE parent (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(session
                  ->Execute("CREATE TABLE child ("
                            "  id INT PRIMARY KEY,"
                            "  pid INT DEFAULT (90 + 9) REFERENCES parent(id) "
                            "ON DELETE SET DEFAULT,"
                            "  CHECK (pid > 0)"
                            ")")
                  .ok());
  ASSERT_TRUE(session->Execute("INSERT INTO parent VALUES (1), (99)").ok());
  ASSERT_TRUE(session->Execute("INSERT INTO child VALUES (10, 1)").ok());

  // Deleting parent(1) triggers `ON DELETE SET DEFAULT` -> `child.pid = 99`,
  // passing both FK lookup and `CHECK (pid > 0)` via lowered `PhysicalExpr`s.
  ASSERT_TRUE(session->Execute("DELETE FROM parent WHERE id = 1").ok());

  auto q1 = session->Execute("SELECT id, pid FROM child");
  ASSERT_TRUE(q1.ok()) << q1.status().message();
  ASSERT_EQ(q1.value()[0].rows.size(), 1u);
  EXPECT_EQ(q1.value()[0].rows[0][0].GetInt4(), 10);
  EXPECT_EQ(q1.value()[0].rows[0][1].GetInt4(), 99);

  // Now verify CHECK rejection when `ON DELETE SET DEFAULT` produces a value
  // that violates `CHECK (pid > 0)`:
  ASSERT_TRUE(session->Execute("CREATE TABLE p2 (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      session
          ->Execute(
              "CREATE TABLE c2 ("
              "  id INT PRIMARY KEY,"
              "  pid INT DEFAULT (-5) REFERENCES p2(id) ON DELETE SET DEFAULT,"
              "  CHECK (pid > 0)"
              ")")
          .ok());
  ASSERT_TRUE(session->Execute("INSERT INTO p2 VALUES (-5), (1)").ok());
  ASSERT_TRUE(session->Execute("INSERT INTO c2 VALUES (20, 1)").ok());

  auto bad_del = session->Execute("DELETE FROM p2 WHERE id = 1");
  ASSERT_FALSE(bad_del.ok());
  EXPECT_EQ(bad_del.status().sql_state(), SqlState::CHECK_VIOLATION);

  session.reset();
  db.reset();
  std::filesystem::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
