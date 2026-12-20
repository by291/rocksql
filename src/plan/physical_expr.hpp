#pragma once

// =============================================================================
// plan/physical_expr.hpp — Slot-Indexed Physical Expression & Operator Specs
// =============================================================================
//
// Execution-ready expression IR produced once during physical lowering
// (`optimizer/physical_expr_lowering.{hpp,cpp}`) and consumed by
// `PhysicalPlanNode`, `FormatExplainTree`, `ExpressionExecutor`, physical
// operators, `PipelineBuilder`, `FkEnforcer`, and `AqeSafetyGates`.
//
// Architectural Cut:
//   - Strictly 13 executable `PhysicalExprKind` variants (logical-only
//     `AGGREGATE`, `GROUPING_FUNC`, and `WINDOW` expressions are dropped at the
//     physical boundary; aggregates and windows become standalone operator spec
//     structs `PhysicalAggSpec` and `PhysicalWindowSpec`).
//   - ZERO `binder/` or `parser/` includes: `ColumnBinding`, `BoundSelect`,
//     `outer_col_bindings`, `excluded_table_index`, `created_commit_ts`, and
//     redundant per-window `partition_by`/`order_by` do not exist here.
//   - Every `PhysicalColumnRefExpr` and `PhysicalOuterColRefExpr` addresses
//     resolved 0-based `DataChunk` slot indices directly.
//   - `PhysicalSubqueryExpr` carries ONLY its immutable `compiled_plan` and
//     `subquery_id`; `Clone()` shares `compiled_plan` in O(1) and preserves
//     `subquery_id`.
// =============================================================================

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/aggregate_function.hpp"
#include "function/scalar_function.hpp"
#include "function/window_function.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {

struct PhysicalPlanNode;

// Allocates a process-wide monotonically increasing `PhysicalSubqueryExpr`
// identifier (`>= 1`) used as the cache key in
// `SubqueryExecCache::uncorrelated_results`.
[[nodiscard]] uint64_t AllocatePhysicalSubqueryId() noexcept;

// -----------------------------------------------------------------------------
// Physical Expression Hierarchy (13 Executable Kinds)
// -----------------------------------------------------------------------------

// Discriminator for execution-ready physical expression nodes.
enum class PhysicalExprKind {
  CONSTANT,
  PARAM,
  COLUMN_REF,
  OUTER_COLUMN_REF,
  UNARY,
  BINARY,
  BOOL,
  NULL_TEST,
  CAST,
  CASE,
  COALESCE,
  SCALAR_FUNC,
  SUBQUERY,
  JSON_EXPR,
};

// Base class for all slot-indexed, binder-free physical expression trees.
struct PhysicalExpr {
  PhysicalExprKind kind;
  LogicalType return_type;

  PhysicalExpr(PhysicalExprKind k, LogicalType ret) noexcept
      : kind(k), return_type(std::move(ret)) {}
  virtual ~PhysicalExpr() = default;

  PhysicalExpr(const PhysicalExpr&) = delete;
  PhysicalExpr& operator=(const PhysicalExpr&) = delete;
  PhysicalExpr(PhysicalExpr&&) = delete;
  PhysicalExpr& operator=(PhysicalExpr&&) = delete;

  // Deep-copies this physical expression subtree (sharing immutable
  // `PhysicalSubqueryExpr::compiled_plan` in O(1)).
  [[nodiscard]] virtual std::unique_ptr<PhysicalExpr> Clone() const = 0;
};

// Scalar constant value (either an original literal or a constant-folded
// sub-expression).
struct PhysicalConstantExpr : PhysicalExpr {
  Value value;

  explicit PhysicalConstantExpr(Value val)
      : PhysicalExpr(PhysicalExprKind::CONSTANT, val.Type()),
        value(std::move(val)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalConstantExpr>(value);
  }
};

// Positional query parameter reference (1-based: `$1` -> `param_idx == 1`,
// matching `BoundParamExpr`).
struct PhysicalParamExpr : PhysicalExpr {
  uint32_t param_idx = 0;

  PhysicalParamExpr(uint32_t idx, LogicalType type)
      : PhysicalExpr(PhysicalExprKind::PARAM, std::move(type)),
        param_idx(idx) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalParamExpr>(param_idx, return_type);
  }
};

// Slot-indexed reference to a column in the current operator's input
// `DataChunk` (`col_name` retained strictly for `EXPLAIN` rendering).
struct PhysicalColumnRefExpr : PhysicalExpr {
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  uint32_t col_idx = kInvalidSlot;
  std::string col_name;

  PhysicalColumnRefExpr(uint32_t slot, LogicalType type, std::string name = {})
      : PhysicalExpr(PhysicalExprKind::COLUMN_REF, std::move(type)),
        col_idx(slot),
        col_name(std::move(name)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalColumnRefExpr>(col_idx, return_type,
                                                   col_name);
  }
};

// Slot-indexed reference to an enclosing query's column inside a correlated
// subquery or `PhysicalDependentJoinNode` inner plan.
// Indexes `ExecContext::outer_rows[size - outer_depth][outer_col_idx]`.
struct PhysicalOuterColRefExpr : PhysicalExpr {
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  uint32_t outer_depth = 1;
  uint32_t outer_col_idx = kInvalidSlot;
  std::string col_name;

  PhysicalOuterColRefExpr(uint32_t depth, uint32_t slot, LogicalType type,
                          std::string name = {})
      : PhysicalExpr(PhysicalExprKind::OUTER_COLUMN_REF, std::move(type)),
        outer_depth(depth),
        outer_col_idx(slot),
        col_name(std::move(name)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalOuterColRefExpr>(outer_depth, outer_col_idx,
                                                     return_type, col_name);
  }
};

// Physical unary arithmetic expression (`+x` or `-x`).
struct PhysicalUnaryExpr : PhysicalExpr {
  UnaryOp op;
  std::unique_ptr<PhysicalExpr> arg;

  PhysicalUnaryExpr(UnaryOp unary_op, LogicalType ret_type,
                    std::unique_ptr<PhysicalExpr> operand)
      : PhysicalExpr(PhysicalExprKind::UNARY, std::move(ret_type)),
        op(unary_op),
        arg(std::move(operand)) {}

  PhysicalUnaryExpr(UnaryOp unary_op, std::unique_ptr<PhysicalExpr> operand)
      : PhysicalExpr(
            PhysicalExprKind::UNARY,
            operand ? operand->return_type : LogicalType{TypeId::INVALID}),
        op(unary_op),
        arg(std::move(operand)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalUnaryExpr>(op, return_type,
                                               arg ? arg->Clone() : nullptr);
  }
};

// Physical binary arithmetic, string, pattern, comparison, or JSONB expression.
struct PhysicalBinaryExpr : PhysicalExpr {
  BinaryOp op;
  std::unique_ptr<PhysicalExpr> left;
  std::unique_ptr<PhysicalExpr> right;

  PhysicalBinaryExpr(BinaryOp bin_op, LogicalType ret_type,
                     std::unique_ptr<PhysicalExpr> lhs,
                     std::unique_ptr<PhysicalExpr> rhs)
      : PhysicalExpr(PhysicalExprKind::BINARY, std::move(ret_type)),
        op(bin_op),
        left(std::move(lhs)),
        right(std::move(rhs)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalBinaryExpr>(
        op, return_type, left ? left->Clone() : nullptr,
        right ? right->Clone() : nullptr);
  }
};

// Physical three-valued boolean connective (`AND`, `OR`, `NOT`).
struct PhysicalBoolExpr : PhysicalExpr {
  BoolOp op;
  std::vector<std::unique_ptr<PhysicalExpr>> args;

  PhysicalBoolExpr(BoolOp bool_op,
                   std::vector<std::unique_ptr<PhysicalExpr>> operands)
      : PhysicalExpr(PhysicalExprKind::BOOL, LogicalType{TypeId::BOOLEAN}),
        op(bool_op),
        args(std::move(operands)) {}

  PhysicalBoolExpr(BoolOp bool_op, std::unique_ptr<PhysicalExpr> operand)
      : PhysicalExpr(PhysicalExprKind::BOOL, LogicalType{TypeId::BOOLEAN}),
        op(bool_op) {
    args.push_back(std::move(operand));
  }

  PhysicalBoolExpr(BoolOp bool_op, std::unique_ptr<PhysicalExpr> lhs,
                   std::unique_ptr<PhysicalExpr> rhs)
      : PhysicalExpr(PhysicalExprKind::BOOL, LogicalType{TypeId::BOOLEAN}),
        op(bool_op) {
    args.push_back(std::move(lhs));
    args.push_back(std::move(rhs));
  }

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    std::vector<std::unique_ptr<PhysicalExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<PhysicalBoolExpr>(op, std::move(cloned));
  }
};

// Physical nullability predicate (`IS NULL` or `IS NOT NULL`).
struct PhysicalNullTestExpr : PhysicalExpr {
  NullTestOp op;
  std::unique_ptr<PhysicalExpr> arg;

  PhysicalNullTestExpr(NullTestOp test_op,
                       std::unique_ptr<PhysicalExpr> operand)
      : PhysicalExpr(PhysicalExprKind::NULL_TEST, LogicalType{TypeId::BOOLEAN}),
        op(test_op),
        arg(std::move(operand)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalNullTestExpr>(op,
                                                  arg ? arg->Clone() : nullptr);
  }
};

// Explicit or implicit type conversion to `return_type`.
struct PhysicalCastExpr : PhysicalExpr {
  std::unique_ptr<PhysicalExpr> arg;

  PhysicalCastExpr(std::unique_ptr<PhysicalExpr> operand,
                   LogicalType target_type)
      : PhysicalExpr(PhysicalExprKind::CAST, std::move(target_type)),
        arg(std::move(operand)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    return std::make_unique<PhysicalCastExpr>(arg ? arg->Clone() : nullptr,
                                              return_type);
  }
};

// Single `WHEN cond THEN result` arm inside a searched `PhysicalCaseExpr`.
struct PhysicalCaseWhen {
  std::unique_ptr<PhysicalExpr> cond;
  std::unique_ptr<PhysicalExpr> result;
};

// Searched `CASE WHEN ... THEN ... [ELSE ...] END` expression.
struct PhysicalCaseExpr : PhysicalExpr {
  std::vector<PhysicalCaseWhen> whens;
  std::unique_ptr<PhysicalExpr> else_expr;

  PhysicalCaseExpr(LogicalType ret_type,
                   std::vector<PhysicalCaseWhen> case_whens,
                   std::unique_ptr<PhysicalExpr> case_else)
      : PhysicalExpr(PhysicalExprKind::CASE, std::move(ret_type)),
        whens(std::move(case_whens)),
        else_expr(std::move(case_else)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    std::vector<PhysicalCaseWhen> cloned_whens;
    cloned_whens.reserve(whens.size());
    for (const auto& w : whens) {
      cloned_whens.push_back(PhysicalCaseWhen{
          w.cond ? w.cond->Clone() : nullptr,
          w.result ? w.result->Clone() : nullptr,
      });
    }
    return std::make_unique<PhysicalCaseExpr>(
        return_type, std::move(cloned_whens),
        else_expr ? else_expr->Clone() : nullptr);
  }
};

// `COALESCE(arg0, arg1, ...)` returning the first non-NULL operand.
struct PhysicalCoalesceExpr : PhysicalExpr {
  std::vector<std::unique_ptr<PhysicalExpr>> args;

  PhysicalCoalesceExpr(LogicalType ret_type,
                       std::vector<std::unique_ptr<PhysicalExpr>> operands)
      : PhysicalExpr(PhysicalExprKind::COALESCE, std::move(ret_type)),
        args(std::move(operands)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    std::vector<std::unique_ptr<PhysicalExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<PhysicalCoalesceExpr>(return_type,
                                                  std::move(cloned));
  }
};

// Built-in scalar function invocation referencing an immutable descriptor owned
// by `FunctionRegistry::Instance()`.
struct PhysicalScalarFuncExpr : PhysicalExpr {
  const ScalarFunction* func = nullptr;
  std::vector<std::unique_ptr<PhysicalExpr>> args;

  PhysicalScalarFuncExpr(const ScalarFunction* fn, LogicalType ret_type,
                         std::vector<std::unique_ptr<PhysicalExpr>> operands)
      : PhysicalExpr(PhysicalExprKind::SCALAR_FUNC, std::move(ret_type)),
        func(fn),
        args(std::move(operands)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    std::vector<std::unique_ptr<PhysicalExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<PhysicalScalarFuncExpr>(func, return_type,
                                                    std::move(cloned));
  }
};

// Precompiled expression subquery (`EXISTS`, `IN`, `op ANY`, `op ALL`, scalar
// `(SELECT ...)`, or `ARRAY(SELECT ...)`).
//
// Ownership & Sharing Invariant:
//   - Contains ZERO binder state (`BoundSelect` and `outer_col_bindings` are
//     dropped during physical lowering).
//   - `compiled_plan` holds the immutable physical plan tree shared in O(1)
//     across `Clone()`, and `subquery_id` is preserved across `Clone()`.
//   - Destructor and `Clone()` live out-of-line in `physical_expr.cpp` where
//     `PhysicalPlanNode` is complete.
struct PhysicalSubqueryExpr : PhysicalExpr {
  SubqueryKind sub_kind = SubqueryKind::EXISTS;
  std::unique_ptr<PhysicalExpr> test_expr;
  bool is_correlated = false;
  uint64_t subquery_id = 0;
  std::shared_ptr<const PhysicalPlanNode> compiled_plan;
  BinaryOp compare_op = BinaryOp::EQ;

  // Options used only when `sub_kind == SubqueryKind::JSON_ARRAY`.
  bool json_absent_on_null = true;
  JsonFormatKind json_elem_format = JsonFormatKind::DEFAULT;

  PhysicalSubqueryExpr(SubqueryKind kind_in, LogicalType ret_type,
                       std::unique_ptr<PhysicalExpr> test,
                       bool correlated = false, uint64_t id = 0,
                       std::shared_ptr<const PhysicalPlanNode> plan = nullptr,
                       BinaryOp cmp_op = BinaryOp::EQ);
  ~PhysicalSubqueryExpr() override;

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override;
};

// Single physical `PASSING <expr> [FORMAT JSON] AS <name>` argument inside
// `PhysicalJsonExpr`.
struct PhysicalJsonPassingArg {
  std::string name;
  std::unique_ptr<PhysicalExpr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
};

// First-class physical SQL/JSON query expression (`JSON_EXISTS`, `JSON_VALUE`,
// `JSON_QUERY`) executed lazily by `src/execution/expr/expr_eval_json.cpp`.
struct PhysicalJsonExpr : PhysicalExpr {
  JsonQueryOp op = JsonQueryOp::VALUE;
  std::unique_ptr<PhysicalExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::unique_ptr<PhysicalExpr> path_expr;
  std::vector<PhysicalJsonPassingArg> passing;
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::NULL_VAL;
  std::unique_ptr<PhysicalExpr> on_empty_expr;
  JsonBehaviorKind on_error = JsonBehaviorKind::NULL_VAL;
  std::unique_ptr<PhysicalExpr> on_error_expr;

  PhysicalJsonExpr(JsonQueryOp query_op, LogicalType ret_type,
                   std::unique_ptr<PhysicalExpr> ctx_expr,
                   JsonFormatKind ctx_fmt, std::unique_ptr<PhysicalExpr> path,
                   std::vector<PhysicalJsonPassingArg> pass_args,
                   JsonWrapperKind wrap, JsonQuotesKind q,
                   JsonBehaviorKind empty_beh,
                   std::unique_ptr<PhysicalExpr> empty_def,
                   JsonBehaviorKind err_beh,
                   std::unique_ptr<PhysicalExpr> err_def)
      : PhysicalExpr(PhysicalExprKind::JSON_EXPR, std::move(ret_type)),
        op(query_op),
        context_expr(std::move(ctx_expr)),
        context_format(ctx_fmt),
        path_expr(std::move(path)),
        passing(std::move(pass_args)),
        wrapper(wrap),
        quotes(q),
        on_empty(empty_beh),
        on_empty_expr(std::move(empty_def)),
        on_error(err_beh),
        on_error_expr(std::move(err_def)) {}

  [[nodiscard]] std::unique_ptr<PhysicalExpr> Clone() const override {
    std::vector<PhysicalJsonPassingArg> cloned_passing;
    cloned_passing.reserve(passing.size());
    for (const auto& p : passing) {
      cloned_passing.push_back(PhysicalJsonPassingArg{
          .name = p.name,
          .expr = p.expr ? p.expr->Clone() : nullptr,
          .format = p.format,
      });
    }
    return std::make_unique<PhysicalJsonExpr>(
        op, return_type, context_expr ? context_expr->Clone() : nullptr,
        context_format, path_expr ? path_expr->Clone() : nullptr,
        std::move(cloned_passing), wrapper, quotes, on_empty,
        on_empty_expr ? on_empty_expr->Clone() : nullptr, on_error,
        on_error_expr ? on_error_expr->Clone() : nullptr);
  }
};

// -----------------------------------------------------------------------------
// Physical Operator Specification Structs (Non-PhysicalExpr)
// -----------------------------------------------------------------------------

// Single physical `ORDER BY` sort key with resolved `nulls_first`.
struct PhysicalOrderByItem {
  std::unique_ptr<PhysicalExpr> expr;
  bool is_desc = false;
  bool nulls_first = false;

  [[nodiscard]] PhysicalOrderByItem Clone() const {
    return PhysicalOrderByItem{
        expr ? expr->Clone() : nullptr,
        is_desc,
        nulls_first,
    };
  }
};

// Physical aggregate specification owned by `PhysicalHashAggNode` and
// `PhysicalStreamAggNode`. Intentionally does NOT inherit from `PhysicalExpr`;
// `ForEachPhysicalNodeExpr` explicitly traverses `args` and `filter_expr`.
struct PhysicalAggSpec {
  const AggregateFunction* func = nullptr;
  LogicalType return_type{TypeId::INVALID};
  std::vector<std::unique_ptr<PhysicalExpr>> args;
  bool is_star = false;
  bool is_distinct = false;
  std::vector<PhysicalOrderByItem> order_by;
  std::unique_ptr<PhysicalExpr> filter_expr;
  uint32_t agg_flags = 0;

  PhysicalAggSpec() = default;
  PhysicalAggSpec(const AggregateFunction* fn, LogicalType ret_type,
                  std::vector<std::unique_ptr<PhysicalExpr>> operands,
                  bool star = false, bool distinct = false,
                  std::unique_ptr<PhysicalExpr> filter = nullptr,
                  std::vector<PhysicalOrderByItem> ord_by = {},
                  uint32_t flags = 0)
      : func(fn),
        return_type(std::move(ret_type)),
        args(std::move(operands)),
        is_star(star),
        is_distinct(distinct),
        order_by(std::move(ord_by)),
        filter_expr(std::move(filter)),
        agg_flags(flags) {}

  PhysicalAggSpec(const PhysicalAggSpec&) = delete;
  PhysicalAggSpec& operator=(const PhysicalAggSpec&) = delete;
  PhysicalAggSpec(PhysicalAggSpec&&) noexcept = default;
  PhysicalAggSpec& operator=(PhysicalAggSpec&&) noexcept = default;

  [[nodiscard]] PhysicalAggSpec Clone() const {
    std::vector<std::unique_ptr<PhysicalExpr>> cloned_args;
    cloned_args.reserve(args.size());
    for (const auto& a : args) {
      cloned_args.push_back(a ? a->Clone() : nullptr);
    }
    std::vector<PhysicalOrderByItem> cloned_order;
    cloned_order.reserve(order_by.size());
    for (const auto& ob : order_by) {
      cloned_order.push_back(ob.Clone());
    }
    return PhysicalAggSpec(func, return_type, std::move(cloned_args), is_star,
                           is_distinct,
                           filter_expr ? filter_expr->Clone() : nullptr,
                           std::move(cloned_order), agg_flags);
  }
};

// Start or end boundary of a physical window frame.
struct PhysicalWindowFrameBound {
  WindowFrameBoundKind kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
  std::unique_ptr<PhysicalExpr> offset;

  [[nodiscard]] PhysicalWindowFrameBound Clone() const {
    return PhysicalWindowFrameBound{kind, offset ? offset->Clone() : nullptr};
  }
};

// Physical window frame specification (`ROWS`, `RANGE`, `GROUPS`).
struct PhysicalWindowFrame {
  WindowFrameMode mode = WindowFrameMode::RANGE;
  PhysicalWindowFrameBound start;
  PhysicalWindowFrameBound end;
  WindowFrameExclude exclude = WindowFrameExclude::NO_OTHERS;

  [[nodiscard]] PhysicalWindowFrame Clone() const {
    return PhysicalWindowFrame{mode, start.Clone(), end.Clone(), exclude};
  }
};

// Physical window function specification owned by `PhysicalWindowNode`.
//
// Design Invariant:
//   - Intentionally drops per-window `partition_by` and `order_by` (they live
//     solely on `PhysicalWindowNode`), preventing duplicate subquery lowering
//     and duplicate `InitPlan`/`SubPlan` labels in `EXPLAIN`.
//   - Intentionally does NOT inherit from `PhysicalExpr`;
//     `ForEachPhysicalNodeExpr` explicitly traverses `args`, `filter_expr`,
//     `frame.start.offset`, and `frame.end.offset`.
struct PhysicalWindowSpec {
  WindowFuncKind win_kind = WindowFuncKind::ROW_NUMBER;
  const AggregateFunction* agg_func = nullptr;
  LogicalType return_type{TypeId::INVALID};
  bool is_star = false;
  std::vector<std::unique_ptr<PhysicalExpr>> args;
  std::unique_ptr<PhysicalExpr> filter_expr;
  PhysicalWindowFrame frame;

  PhysicalWindowSpec() = default;
  PhysicalWindowSpec(WindowFuncKind wk, const AggregateFunction* afn,
                     LogicalType ret_type,
                     std::vector<std::unique_ptr<PhysicalExpr>> operands,
                     bool star, std::unique_ptr<PhysicalExpr> filter,
                     PhysicalWindowFrame frm)
      : win_kind(wk),
        agg_func(afn),
        return_type(std::move(ret_type)),
        is_star(star),
        args(std::move(operands)),
        filter_expr(std::move(filter)),
        frame(std::move(frm)) {}

  PhysicalWindowSpec(const PhysicalWindowSpec&) = delete;
  PhysicalWindowSpec& operator=(const PhysicalWindowSpec&) = delete;
  PhysicalWindowSpec(PhysicalWindowSpec&&) noexcept = default;
  PhysicalWindowSpec& operator=(PhysicalWindowSpec&&) noexcept = default;

  [[nodiscard]] PhysicalWindowSpec Clone() const {
    std::vector<std::unique_ptr<PhysicalExpr>> cloned_args;
    cloned_args.reserve(args.size());
    for (const auto& a : args) {
      cloned_args.push_back(a ? a->Clone() : nullptr);
    }
    return PhysicalWindowSpec(
        win_kind, agg_func, return_type, std::move(cloned_args), is_star,
        filter_expr ? filter_expr->Clone() : nullptr, frame.Clone());
  }
};

// Physical table `CHECK` constraint evaluated against a proposed/updated row's
// physical user column slots `[0 .. user_cols - 1]`.
struct PhysicalCheckConstraint {
  std::string name;
  std::unique_ptr<PhysicalExpr> expr;
  // `0` for table-wide / parent-inherited checks; concrete child `table_id`
  // for child-local (`!is_inherited`) checks dispatched by partitioned DML.
  uint32_t target_table_id = 0;

  [[nodiscard]] PhysicalCheckConstraint Clone() const {
    return PhysicalCheckConstraint{name, expr ? expr->Clone() : nullptr,
                                   target_table_id};
  }
};

// Single validated physical `col_idx = value` assignment shared by
// `PhysicalUpdateNode` and `PhysicalOnConflict` (`DO UPDATE SET`).
struct PhysicalUpdateAssignment {
  uint32_t col_idx = 0;
  std::unique_ptr<PhysicalExpr> value;

  [[nodiscard]] PhysicalUpdateAssignment Clone() const {
    return PhysicalUpdateAssignment{col_idx, value ? value->Clone() : nullptr};
  }
};

// Physical `ON CONFLICT` clause carried by `PhysicalInsertNode` (drops
// binder-only `excluded_table_index` since `assignments` and `where_expr` are
// already lowered onto combined slots `[0 .. user_cols - 1]` (existing) and
// `[user_cols .. 2 * user_cols - 1]` (`EXCLUDED`)).
struct PhysicalOnConflict {
  OnConflictAction action = OnConflictAction::NONE;
  OnConflictArbiterKind arbiter_kind = OnConflictArbiterKind::ANY_UNIQUE;
  uint32_t arbiter_index_id = 0;
  std::vector<PhysicalUpdateAssignment> assignments;
  std::unique_ptr<PhysicalExpr> where_expr;

  [[nodiscard]] PhysicalOnConflict Clone() const {
    PhysicalOnConflict out;
    out.action = action;
    out.arbiter_kind = arbiter_kind;
    out.arbiter_index_id = arbiter_index_id;
    out.assignments.reserve(assignments.size());
    for (const PhysicalUpdateAssignment& a : assignments) {
      out.assignments.push_back(a.Clone());
    }
    if (where_expr != nullptr) {
      out.where_expr = where_expr->Clone();
    }
    return out;
  }
};

// Compiled physical evaluator for one `GENERATED ALWAYS AS (<expr>) STORED`
// column (`row[0 .. user_cols - 1]` -> coerced generated value).
struct CompiledGeneratedCol {
  uint32_t col_idx = 0;
  uint32_t col_id = 0;
  std::vector<uint32_t> referenced_col_indices;
  std::unique_ptr<PhysicalExpr> expr;

  [[nodiscard]] CompiledGeneratedCol Clone() const {
    CompiledGeneratedCol copy;
    copy.col_idx = col_idx;
    copy.col_id = col_id;
    copy.referenced_col_indices = referenced_col_indices;
    if (expr != nullptr) {
      copy.expr = expr->Clone();
    }
    return copy;
  }
};

// Compiled physical key element for one position inside a synchronous inline
// index (`BTREE`, and `GIN` in Part 2B). Plain columns read directly from
// `row[col_idx]` with zero expression overhead; expression keys evaluate `expr`
// over the full table user row.
struct CompiledIndexKey {
  bool is_expression = false;
  uint32_t col_idx = 0;
  bool is_desc = false;
  LogicalType key_type{TypeId::SQL_NULL};
  std::unique_ptr<PhysicalExpr> expr;

  [[nodiscard]] CompiledIndexKey Clone() const {
    CompiledIndexKey copy;
    copy.is_expression = is_expression;
    copy.col_idx = col_idx;
    copy.is_desc = is_desc;
    copy.key_type = key_type;
    if (expr != nullptr) {
      copy.expr = expr->Clone();
    }
    return copy;
  }
};

// Compiled physical specification for one synchronous inline index (`BTREE`,
// and `GIN` in Part 2B) attached to a table.
struct CompiledInlineIndex {
  size_t index_pos = 0;
  uint32_t index_id = 0;
  IndexAccessMethod access_method = IndexAccessMethod::BTREE;
  GinOpClassKind gin_opclass = GinOpClassKind::JSONB_OPS;
  bool is_unique = false;
  std::unique_ptr<PhysicalExpr> predicate;
  std::vector<CompiledIndexKey> keys;

  // Sorted, deduplicated 0-based table column indices referenced by any plain
  // key, expression key, or partial predicate (used for dirty tracking and
  // `DELETE`/`UPDATE` column-slot verification).
  std::vector<uint32_t> referenced_col_indices;

  [[nodiscard]] bool HasExpressions() const noexcept {
    for (const CompiledIndexKey& k : keys) {
      if (k.is_expression) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool HasPredicate() const noexcept {
    return predicate != nullptr;
  }

  [[nodiscard]] bool IsPlainBtree() const noexcept {
    return access_method == IndexAccessMethod::BTREE && !HasExpressions() &&
           !HasPredicate();
  }

  [[nodiscard]] CompiledInlineIndex Clone() const {
    CompiledInlineIndex copy;
    copy.index_pos = index_pos;
    copy.index_id = index_id;
    copy.access_method = access_method;
    copy.gin_opclass = gin_opclass;
    copy.is_unique = is_unique;
    if (predicate != nullptr) {
      copy.predicate = predicate->Clone();
    }
    copy.keys.reserve(keys.size());
    for (const CompiledIndexKey& k : keys) {
      copy.keys.push_back(k.Clone());
    }
    copy.referenced_col_indices = referenced_col_indices;
    return copy;
  }
};

// Pre-lowered physical expressions for one referencing child table mutated by
// an FK referential action (`CASCADE`, `SET NULL`, `SET DEFAULT`).
struct PhysicalFkCascadeTableExprs {
  std::vector<PhysicalCheckConstraint> check_constraints;
  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<PhysicalExpr>>
      col_defaults;
  std::vector<CompiledGeneratedCol> generated_cols;
  std::vector<CompiledInlineIndex> inline_indexes;

  [[nodiscard]] PhysicalFkCascadeTableExprs Clone() const {
    PhysicalFkCascadeTableExprs out;
    out.check_constraints.reserve(check_constraints.size());
    for (const PhysicalCheckConstraint& chk : check_constraints) {
      out.check_constraints.push_back(chk.Clone());
    }
    out.col_defaults.reserve(col_defaults.size());
    for (const auto& [col_id, expr] : col_defaults) {
      out.col_defaults.emplace(col_id, expr ? expr->Clone() : nullptr);
    }
    out.generated_cols.reserve(generated_cols.size());
    for (const CompiledGeneratedCol& gc : generated_cols) {
      out.generated_cols.push_back(gc.Clone());
    }
    out.inline_indexes.reserve(inline_indexes.size());
    for (const CompiledInlineIndex& idx : inline_indexes) {
      out.inline_indexes.push_back(idx.Clone());
    }
    return out;
  }
};

// Map from referencing child `table_id` -> pre-lowered physical CHECK/DEFAULT
// expressions consumed directly by `FkEnforcer` without `binder/` includes.
using PhysicalFkCascadeExprMap =
    ankerl::unordered_dense::map<uint32_t, PhysicalFkCascadeTableExprs>;

// Physical index-scan specifications parameterized over `PhysicalExpr`.
using PhysicalIndexKeyBound = IndexKeyBoundT<PhysicalExpr>;
using PhysicalIndexScanRange = IndexScanRangeT<PhysicalExpr>;
using PhysicalIndexScanSpec = IndexScanSpecT<PhysicalExpr>;

// -----------------------------------------------------------------------------
// Physical Expression Cloning & Structural Equality Helpers
// -----------------------------------------------------------------------------

// Deep-copies a list of `PhysicalExpr` nodes.
[[nodiscard]] std::vector<std::unique_ptr<PhysicalExpr>> ClonePhysicalExprList(
    const std::vector<std::unique_ptr<PhysicalExpr>>& src);

// Combines non-empty physical conjuncts into `conjuncts[0]` or
// `PhysicalBoolExpr(BoolOp::AND, ...)`. Returns `nullptr` when empty.
[[nodiscard]] std::unique_ptr<PhysicalExpr> CombinePhysicalAndConjuncts(
    std::vector<std::unique_ptr<PhysicalExpr>> conjuncts);

// Deep-copies a list of `PhysicalOrderByItem` specs.
[[nodiscard]] std::vector<PhysicalOrderByItem> ClonePhysicalOrderByItems(
    const std::vector<PhysicalOrderByItem>& src);

// Deep-copies a list of `PhysicalAggSpec` specs.
[[nodiscard]] std::vector<PhysicalAggSpec> ClonePhysicalAggSpecs(
    const std::vector<PhysicalAggSpec>& src);

// Deep-copies a list of `PhysicalWindowSpec` specs.
[[nodiscard]] std::vector<PhysicalWindowSpec> ClonePhysicalWindowSpecs(
    const std::vector<PhysicalWindowSpec>& src);

// Deep-copies a list of `PhysicalCheckConstraint` entries.
[[nodiscard]] std::vector<PhysicalCheckConstraint>
ClonePhysicalCheckConstraints(const std::vector<PhysicalCheckConstraint>& src);

// Deep-copies a list of `PhysicalUpdateAssignment` entries.
[[nodiscard]] std::vector<PhysicalUpdateAssignment>
ClonePhysicalUpdateAssignments(
    const std::vector<PhysicalUpdateAssignment>& src);

// Deep-copies a `PhysicalFkCascadeExprMap`.
[[nodiscard]] PhysicalFkCascadeExprMap ClonePhysicalFkCascadeExprMap(
    const PhysicalFkCascadeExprMap& src);

// Structural equality over two `PhysicalExpr` trees (matching resolved slot
// indices, types, operators, constants, function pointers, and `subquery_id` /
// `compiled_plan` pointer identity). Used by `PipelineBuilder` (e.g. window
// offset equivalence) without touching `BoundExprEquals`.
[[nodiscard]] bool PhysicalExprEquals(const PhysicalExpr& a,
                                      const PhysicalExpr& b) noexcept;

}  // namespace rocksql
