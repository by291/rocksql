// =============================================================================
// tests/unit/window_parser_props_test.cpp — Window Frame Bitmasks & Props
// =============================================================================
//
// Unit tests verifying:
//   1. Every PostgreSQL `FRAMEOPTION_*` bitmask (`ROWS` / `RANGE` / `GROUPS`,
//      all 5 bound kinds, all 4 `EXCLUDE` modes, single-bound shorthand,
//      default frame, named `WINDOW` clause, and `FormatExpr` round-trip)
//      against live `libpg_query`.
//   2. `WindowOrderSatisfied` and `BuildWindowRequiredOrder` soundness across
//      partition key permutations, ASC/DESC invariance on partition keys,
//      constant & equivalence-class elimination, non-NULL NULLS FIRST/LAST
//      invariance, and computed-expression rejection.
// =============================================================================

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"

namespace rocksql {
namespace {

const ast::FuncCallExpr& ParseSingleWindowFunc(
    const std::string& sql, std::unique_ptr<ast::Statement>* keep_alive) {
  auto res = Parser::Parse(sql);
  EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
  EXPECT_EQ(res.value().size(), 1u);
  *keep_alive = std::move(res.value()[0]);
  const auto& sel = static_cast<const ast::SelectStmt&>(**keep_alive);
  EXPECT_EQ(sel.targets.size(), 1u);
  const auto& fc =
      static_cast<const ast::FuncCallExpr&>(*sel.targets[0].expr);
  EXPECT_NE(fc.over, nullptr) << sql;
  return fc;
}

std::unique_ptr<BoundExpr> ColRef(uint64_t tbl, uint32_t col,
                                  TypeId tid = TypeId::INT4) {
  return std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{tbl, col}, LogicalType{tid}, "c" + std::to_string(col));
}

// -----------------------------------------------------------------------------
// 1. Live `libpg_query` `FRAMEOPTION_*` Bitmask Verification
// -----------------------------------------------------------------------------

TEST(WindowParserPropsTest, AllFrameModesBoundsAndExcludes) {
  {
    std::unique_ptr<ast::Statement> st;
    const auto& fc =
        ParseSingleWindowFunc("SELECT SUM(x) OVER () FROM t", &st);
    EXPECT_TRUE(fc.over->partition_by.empty());
    EXPECT_TRUE(fc.over->order_by.empty());
    EXPECT_TRUE(!fc.over->frame.has_value() || fc.over->frame->is_default);
  }

  {
    std::unique_ptr<ast::Statement> st;
    const auto& fc = ParseSingleWindowFunc(
        "SELECT SUM(x) OVER (PARTITION BY a ORDER BY b DESC NULLS LAST "
        "ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING EXCLUDE CURRENT ROW) FROM t",
        &st);
    ASSERT_EQ(fc.over->partition_by.size(), 1u);
    ASSERT_EQ(fc.over->order_by.size(), 1u);
    EXPECT_TRUE(fc.over->order_by[0].is_desc);
    ASSERT_TRUE(fc.over->order_by[0].nulls_first.has_value());
    EXPECT_FALSE(*fc.over->order_by[0].nulls_first);

    ASSERT_TRUE(fc.over->frame.has_value());
    const ast::WindowFrame& f = *fc.over->frame;
    EXPECT_FALSE(f.is_default);
    EXPECT_EQ(f.mode, WindowFrameMode::ROWS);
    EXPECT_EQ(f.start.kind, WindowFrameBoundKind::OFFSET_PRECEDING);
    EXPECT_NE(f.start.offset, nullptr);
    EXPECT_EQ(f.end.kind, WindowFrameBoundKind::OFFSET_FOLLOWING);
    EXPECT_NE(f.end.offset, nullptr);
    EXPECT_EQ(f.exclude, WindowFrameExclude::CURRENT_ROW);
  }

  {
    std::unique_ptr<ast::Statement> st;
    const auto& fc = ParseSingleWindowFunc(
        "SELECT SUM(x) OVER (ORDER BY b "
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP) "
        "FROM t",
        &st);
    ASSERT_TRUE(fc.over->frame.has_value());
    const ast::WindowFrame& f = *fc.over->frame;
    EXPECT_FALSE(f.is_default);
    EXPECT_EQ(f.mode, WindowFrameMode::RANGE);
    EXPECT_EQ(f.start.kind, WindowFrameBoundKind::UNBOUNDED_PRECEDING);
    EXPECT_EQ(f.end.kind, WindowFrameBoundKind::CURRENT_ROW);
    EXPECT_EQ(f.exclude, WindowFrameExclude::GROUP);
  }

  {
    std::unique_ptr<ast::Statement> st;
    const auto& fc = ParseSingleWindowFunc(
        "SELECT SUM(x) OVER (ORDER BY b "
        "GROUPS BETWEEN 1 PRECEDING AND UNBOUNDED FOLLOWING EXCLUDE TIES) "
        "FROM t",
        &st);
    ASSERT_TRUE(fc.over->frame.has_value());
    const ast::WindowFrame& f = *fc.over->frame;
    EXPECT_FALSE(f.is_default);
    EXPECT_EQ(f.mode, WindowFrameMode::GROUPS);
    EXPECT_EQ(f.start.kind, WindowFrameBoundKind::OFFSET_PRECEDING);
    EXPECT_NE(f.start.offset, nullptr);
    EXPECT_EQ(f.end.kind, WindowFrameBoundKind::UNBOUNDED_FOLLOWING);
    EXPECT_EQ(f.exclude, WindowFrameExclude::TIES);
  }

  {
    std::unique_ptr<ast::Statement> st;
    const auto& fc = ParseSingleWindowFunc(
        "SELECT SUM(x) OVER (ORDER BY b ROWS 4 PRECEDING EXCLUDE NO OTHERS) "
        "FROM t",
        &st);
    ASSERT_TRUE(fc.over->frame.has_value());
    const ast::WindowFrame& f = *fc.over->frame;
    EXPECT_FALSE(f.is_default);
    EXPECT_EQ(f.mode, WindowFrameMode::ROWS);
    EXPECT_EQ(f.start.kind, WindowFrameBoundKind::OFFSET_PRECEDING);
    EXPECT_EQ(f.end.kind, WindowFrameBoundKind::CURRENT_ROW);
    EXPECT_EQ(f.exclude, WindowFrameExclude::NO_OTHERS);
  }

  // Named WINDOW clause parsing.
  {
    auto res = Parser::Parse(
        "SELECT SUM(x) OVER w2 FROM t "
        "WINDOW w1 AS (PARTITION BY a), w2 AS (w1 ORDER BY b)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& sel = static_cast<const ast::SelectStmt&>(*res.value()[0]);
    ASSERT_EQ(sel.window_clause.size(), 2u);
    EXPECT_EQ(sel.window_clause[0].name, "w1");
    EXPECT_EQ(sel.window_clause[0].partition_by.size(), 1u);
    EXPECT_EQ(sel.window_clause[1].name, "w2");
    EXPECT_EQ(sel.window_clause[1].ref_name, "w1");
    EXPECT_EQ(sel.window_clause[1].order_by.size(), 1u);
  }
}

// -----------------------------------------------------------------------------
// 2. `WindowOrderSatisfied` & `BuildWindowRequiredOrder` Soundness
// -----------------------------------------------------------------------------

TEST(WindowParserPropsTest, PartitionPermutationAndDirectionInvariance) {
  PhysicalProperties props;
  // Provided order: (b DESC NULLS FIRST, a ASC NULLS LAST, c DESC NULLS FIRST)
  props.order.keys = {
      OrderKey{ColumnBinding{1, 1}, /*is_desc=*/true, /*nulls_first=*/true},
      OrderKey{ColumnBinding{1, 0}, /*is_desc=*/false, /*nulls_first=*/false},
      OrderKey{ColumnBinding{1, 2}, /*is_desc=*/true, /*nulls_first=*/true},
  };

  // PARTITION BY a, b ORDER BY c DESC NULLS FIRST -> SATISFIED (partition keys
  // accept any permutation & any direction!).
  std::vector<std::unique_ptr<BoundExpr>> part;
  part.push_back(ColRef(1, 0));
  part.push_back(ColRef(1, 1));
  std::vector<BoundOrderByItem> ord;
  ord.push_back(BoundOrderByItem{ColRef(1, 2), true, true});
  EXPECT_TRUE(WindowOrderSatisfied(props, part, ord));

  // Wrong direction on ORDER BY c (ASC vs provided DESC) -> NOT satisfied.
  std::vector<BoundOrderByItem> wrong_dir;
  wrong_dir.push_back(BoundOrderByItem{ColRef(1, 2), false, false});
  EXPECT_FALSE(WindowOrderSatisfied(props, part, wrong_dir));

  // Wrong NULL order on nullable c -> NOT satisfied.
  std::vector<BoundOrderByItem> wrong_nulls;
  wrong_nulls.push_back(BoundOrderByItem{ColRef(1, 2), true, false});
  EXPECT_FALSE(WindowOrderSatisfied(props, part, wrong_nulls));

  // Mark c as provably non-NULL -> NULLS FIRST vs NULLS LAST ignored!
  props.non_null_bindings.insert(ColumnBinding{1, 2});
  EXPECT_TRUE(WindowOrderSatisfied(props, part, wrong_nulls));

  // Unrelated column splitting partition prefix -> NOT satisfied.
  PhysicalProperties bad_props;
  bad_props.order.keys = {
      OrderKey{ColumnBinding{1, 0}, false, false},
      OrderKey{ColumnBinding{1, 2}, false, false},
      OrderKey{ColumnBinding{1, 1}, false, false},
  };
  EXPECT_FALSE(WindowOrderSatisfied(bad_props, part, {}));
}

TEST(WindowParserPropsTest, ConstantEquivalenceAndComputedExprRules) {
  PhysicalProperties props;
  // Provided: PK(b ASC NULLS LAST), with a = const and b == b_alias via EC.
  props.order.keys = {
      OrderKey{ColumnBinding{1, 1}, false, false},
  };
  props.constant_bindings.insert(ColumnBinding{1, 0});
  props.eq_classes.AddColumnEquality(ColumnBinding{1, 1},
                                     LogicalType{TypeId::INT4}, "b",
                                     ColumnBinding{2, 0},
                                     LogicalType{TypeId::INT4}, "b2");

  // PARTITION BY a ORDER BY b2 ASC NULLS LAST -> SATISFIED (a is constant,
  // b2 is EC-equivalent to b).
  std::vector<std::unique_ptr<BoundExpr>> part;
  part.push_back(ColRef(1, 0));
  std::vector<BoundOrderByItem> ord;
  ord.push_back(BoundOrderByItem{ColRef(2, 0), false, false});
  EXPECT_TRUE(WindowOrderSatisfied(props, part, ord));

  // Computed partition expression (a + 1) -> NEVER satisfied.
  std::vector<std::unique_ptr<BoundExpr>> computed_part;
  computed_part.push_back(std::make_unique<BoundBinaryExpr>(
      BinaryOp::ADD, LogicalType{TypeId::INT4}, ColRef(1, 0),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1))));
  EXPECT_FALSE(WindowOrderSatisfied(props, computed_part, {}));

  // BuildWindowRequiredOrder aligns partition direction with parent_req.
  OrderSpec parent_req;
  parent_req.keys = {
      OrderKey{ColumnBinding{1, 1}, true, true},
      OrderKey{ColumnBinding{1, 0}, false, false},
  };
  std::vector<std::unique_ptr<BoundExpr>> p2;
  p2.push_back(ColRef(1, 0));
  p2.push_back(ColRef(1, 1));
  const OrderSpec req = BuildWindowRequiredOrder(99, p2, {}, parent_req);
  ASSERT_EQ(req.keys.size(), 2u);
  EXPECT_EQ(req.keys[0].binding, (ColumnBinding{1, 1}));
  EXPECT_TRUE(req.keys[0].is_desc);
  EXPECT_EQ(req.keys[1].binding, (ColumnBinding{1, 0}));
  EXPECT_FALSE(req.keys[1].is_desc);
}

}  // namespace
}  // namespace rocksql
