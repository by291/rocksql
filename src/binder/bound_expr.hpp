#pragma once

// =============================================================================
// binder/bound_expr.hpp — Strongly-Typed Bound SQL Expression IR
// =============================================================================
//
// Produced by `Binder` after resolving all identifiers against `Catalog`,
// validating operator/function signatures, and inserting explicit
// `BoundCastExpr` nodes for PostgreSQL implicit and assignment coercions.
//
// Downstream Consumers:
//   - `Planner` (`OptimizeLogicalPlan` constant folding & column pruning)
//   - `ExpressionExecutor` (vectorized evaluation over `DataChunk` / `Vector`)
// =============================================================================

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"
#include "function/aggregate_function.hpp"
#include "function/scalar_function.hpp"
#include "function/window_function.hpp"
#include "parser/ast_enums.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Stable Logical Column Identifier (`ColumnBinding`)
// -----------------------------------------------------------------------------

// Position-independent logical column identifier used across `Binder`,
// `LogicalPlanNode`, and all `Optimizer` passes:
//   - `table_index` uniquely identifies the logical relation or operator scope
//     that introduced the column (`>= 1` when allocated via
//     `AllocateTableIndex()`).
//   - `column_index` identifies the 0-based column slot within that logical
//     producer (for base-table / virtual / index scans, this is the stable
//     0-based column index inside `table->columns`, including hidden `_rowid`).
//
// `Planner::CreatePhysicalPlan` lowers every `ColumnBinding` once to a 0-based
// physical `DataChunk` slot index (`col_idx` / `outer_col_idx`).
struct ColumnBinding {
  static constexpr uint64_t kInvalidTableIndex =
      std::numeric_limits<uint64_t>::max();
  static constexpr uint32_t kInvalidColumnIndex =
      std::numeric_limits<uint32_t>::max();

  uint64_t table_index = kInvalidTableIndex;
  uint32_t column_index = kInvalidColumnIndex;

  [[nodiscard]] constexpr bool IsValid() const noexcept {
    return table_index != kInvalidTableIndex &&
           column_index != kInvalidColumnIndex;
  }

  constexpr bool operator==(const ColumnBinding&) const noexcept = default;
  constexpr auto operator<=>(const ColumnBinding&) const noexcept = default;
};

// Allocates a globally unique, monotonically increasing logical `table_index`
// (`>= 1`) so outer plans, correlated subqueries, CTE expansions, UNION
// branches, and optimizer-created operators never collide.
[[nodiscard]] uint64_t AllocateTableIndex() noexcept;

// Allocates a globally unique, monotonically increasing CTE identifier (`>= 1`)
// shared between a `BoundCteDef` producer and all of its `BoundCteScanRef` /
// `BoundWorkTableRef` consumers (and runtime `CteExecRegistry` /
// `WorkTableRegistry` slots).
[[nodiscard]] uint64_t AllocateCteId() noexcept;

// Discriminator for bound expression nodes.
enum class BoundExprKind {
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
  AGGREGATE,
  GROUPING_FUNC,
  WINDOW,
  SUBQUERY
};

// Supported expression subquery forms (`EXISTS`, `IN`, `op ANY`, `op ALL`,
// scalar `(SELECT ...)`, and `ARRAY(SELECT ...)`).
enum class SubqueryKind {
  EXISTS,
  IN_SUBQUERY,
  SCALAR,
  ARRAY,
  ANY_SUBQUERY,
  ALL_SUBQUERY
};

struct BoundSelect;

// Bound unary arithmetic operators.
enum class UnaryOp {
  PLUS,
  MINUS
};

// Bound binary arithmetic, string, pattern, and comparison operators.
// Note: SQL `<=` and `>=` are normalized to `LTE` and `GTE` for downstream
// execution operators.
enum class BinaryOp {
  ADD,
  SUB,
  MUL,
  DIV,
  MOD,
  EQ,
  NEQ,
  LT,
  LTE,
  GT,
  GTE,
  CONCAT,
  LIKE,
  ILIKE,
  REGEX_MATCH,
  REGEX_NOT_MATCH,
  REGEX_IMATCH,
  REGEX_NOT_IMATCH,
  IS_DISTINCT_FROM,
  IS_NOT_DISTINCT_FROM,
  JSON_GET,
  JSON_GET_TEXT,
  JSON_PATH,
  JSON_PATH_TEXT,
  JSON_CONTAINS,
  JSON_CONTAINED_BY,
  JSON_EXISTS,
  JSON_EXISTS_ANY,
  JSON_EXISTS_ALL,
  JSON_DELETE_PATH
};

// Bound SQL three-valued boolean connectives.
enum class BoolOp {
  AND,
  OR,
  NOT
};

// Bound SQL null-testing predicates (always return non-NULL BOOLEAN).
enum class NullTestOp {
  IS_NULL,
  IS_NOT_NULL
};

// Base class for all typed, resolved expression trees.
// Every node records its resolved `return_type` so Planner and
// ExpressionExecutor never re-run type inference.
struct BoundExpr {
  BoundExprKind kind;
  LogicalType return_type;

  BoundExpr(BoundExprKind k, LogicalType ret) noexcept
      : kind(k), return_type(ret) {}
  virtual ~BoundExpr() = default;

  BoundExpr(const BoundExpr&) = delete;
  BoundExpr& operator=(const BoundExpr&) = delete;
  BoundExpr(BoundExpr&&) = delete;
  BoundExpr& operator=(BoundExpr&&) = delete;

  // Deep-copies this expression subtree (used when lowering LogicalPlan to
  // PhysicalPlan from a const LogicalPlanNode reference).
  [[nodiscard]] virtual std::unique_ptr<BoundExpr> Clone() const = 0;
};

// Scalar constant value (either an original literal or a constant-folded
// sub-expression).
struct BoundConstantExpr : BoundExpr {
  Value value;

  explicit BoundConstantExpr(Value val)
      : BoundExpr(BoundExprKind::CONSTANT, val.Type()),
        value(std::move(val)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundConstantExpr>(value);
  }
};

// Bound positional query parameter (`$1`, `$2`, ...; 1-based `param_idx`).
// Its `return_type` is resolved by `Binder::BindWithParams` from caller hints
// and contextual SQL type inference, then evaluated via `ExecContext::params`.
struct BoundParamExpr : BoundExpr {
  uint32_t param_idx = 0;

  BoundParamExpr(uint32_t idx, LogicalType type) noexcept
      : BoundExpr(BoundExprKind::PARAM, type), param_idx(idx) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundParamExpr>(param_idx, return_type);
  }
};

// Resolved reference to a column in the enclosing operator's input schema.
//
// Two-Phase Lifecycle:
//   1. Logical phase (`Binder`, `LogicalPlanner`, `Optimizer`):
//      `binding` holds the stable `ColumnBinding { table_index, column_index }`
//      and `col_idx` stays `kInvalidSlot` (`UINT32_MAX`) so un-lowered logical
//      expressions fail fast if accidentally handed to `ExpressionExecutor`.
//   2. Physical phase (`Planner::CreatePhysicalPlan`, `ExpressionExecutor`):
//      `CreatePhysicalPlan` resolves `binding` against the input operator's
//      `bindings` list and writes the 0-based physical `DataChunk` slot into
//      `col_idx` while retaining `binding` for provenance.
struct BoundColumnRefExpr : BoundExpr {
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  ColumnBinding binding;
  uint32_t col_idx = kInvalidSlot;
  std::string col_name;

  // Logical constructor (used by `Binder`, `LogicalPlanner`, and `Optimizer`).
  BoundColumnRefExpr(ColumnBinding col_binding, LogicalType type,
                     std::string name = {})
      : BoundExpr(BoundExprKind::COLUMN_REF, type),
        binding(col_binding),
        col_idx(kInvalidSlot),
        col_name(std::move(name)) {}

  // Physical constructor (used by physical plan lowering and execution-level
  // unit tests that address `DataChunk` slots directly).
  BoundColumnRefExpr(uint32_t physical_col_idx, LogicalType type,
                     std::string name = {})
      : BoundExpr(BoundExprKind::COLUMN_REF, type),
        binding{},
        col_idx(physical_col_idx),
        col_name(std::move(name)) {}

  // Lowered constructor preserving both logical `ColumnBinding` provenance and
  // the resolved physical `DataChunk` slot index.
  BoundColumnRefExpr(ColumnBinding col_binding, uint32_t physical_col_idx,
                     LogicalType type, std::string name = {})
      : BoundExpr(BoundExprKind::COLUMN_REF, type),
        binding(col_binding),
        col_idx(physical_col_idx),
        col_name(std::move(name)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundColumnRefExpr>(binding, col_idx, return_type,
                                                col_name);
  }
};

// Resolved reference to an enclosing query's column inside a correlated
// subquery (`outer_depth` is 1-based: 1 = immediate parent query,
// 2 = grandparent query, etc.).
//
// Just like `BoundColumnRefExpr`, `binding` identifies the ancestor column
// throughout `Binder`, `LogicalPlanner`, and `Optimizer`, while `outer_col_idx`
// is populated once during the corresponding ancestor's `CreatePhysicalPlan`
// pass to index `ExecContext::outer_rows[size - outer_depth]`.
struct BoundOuterColRefExpr : BoundExpr {
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  uint32_t outer_depth = 1;
  ColumnBinding binding;
  uint32_t outer_col_idx = kInvalidSlot;
  std::string col_name;

  // Logical constructor (used by `Binder` and `LogicalPlanner`).
  BoundOuterColRefExpr(uint32_t depth, ColumnBinding outer_binding,
                       LogicalType type, std::string name = {})
      : BoundExpr(BoundExprKind::OUTER_COLUMN_REF, type),
        outer_depth(depth),
        binding(outer_binding),
        outer_col_idx(kInvalidSlot),
        col_name(std::move(name)) {}

  // Physical/compatibility constructor.
  BoundOuterColRefExpr(uint32_t depth, uint32_t physical_idx, LogicalType type,
                       std::string name = {})
      : BoundExpr(BoundExprKind::OUTER_COLUMN_REF, type),
        outer_depth(depth),
        binding{},
        outer_col_idx(physical_idx),
        col_name(std::move(name)) {}

  // Lowered constructor preserving both logical `ColumnBinding` and resolved
  // physical outer-row slot index.
  BoundOuterColRefExpr(uint32_t depth, ColumnBinding outer_binding,
                       uint32_t physical_idx, LogicalType type,
                       std::string name = {})
      : BoundExpr(BoundExprKind::OUTER_COLUMN_REF, type),
        outer_depth(depth),
        binding(outer_binding),
        outer_col_idx(physical_idx),
        col_name(std::move(name)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundOuterColRefExpr>(
        outer_depth, binding, outer_col_idx, return_type, col_name);
  }
};

// Bound unary arithmetic expression (`+x` or `-x`).
struct BoundUnaryExpr : BoundExpr {
  UnaryOp op;
  std::unique_ptr<BoundExpr> arg;

  BoundUnaryExpr(UnaryOp unary_op, LogicalType ret_type,
                 std::unique_ptr<BoundExpr> operand)
      : BoundExpr(BoundExprKind::UNARY, ret_type),
        op(unary_op),
        arg(std::move(operand)) {}

  BoundUnaryExpr(UnaryOp unary_op, std::unique_ptr<BoundExpr> operand)
      : BoundExpr(BoundExprKind::UNARY,
                  operand ? operand->return_type : LogicalType{TypeId::INVALID}),
        op(unary_op),
        arg(std::move(operand)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundUnaryExpr>(op, return_type,
                                            arg ? arg->Clone() : nullptr);
  }
};

// Bound binary arithmetic or comparison expression (`left <op> right`).
// Operands are guaranteed type-compatible; implicit promotions are already
// materialized as child `BoundCastExpr` nodes.
struct BoundBinaryExpr : BoundExpr {
  BinaryOp op;
  std::unique_ptr<BoundExpr> left;
  std::unique_ptr<BoundExpr> right;

  BoundBinaryExpr(BinaryOp bin_op, LogicalType ret_type,
                  std::unique_ptr<BoundExpr> lhs,
                  std::unique_ptr<BoundExpr> rhs)
      : BoundExpr(BoundExprKind::BINARY, ret_type),
        op(bin_op),
        left(std::move(lhs)),
        right(std::move(rhs)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundBinaryExpr>(op, return_type,
                                             left ? left->Clone() : nullptr,
                                             right ? right->Clone() : nullptr);
  }
};

// Bound SQL three-valued boolean connective (`AND` / `OR` with 2+ operands, or
// `NOT` with 1 operand). Always returns `BOOLEAN`.
struct BoundBoolExpr : BoundExpr {
  BoolOp op;
  std::vector<std::unique_ptr<BoundExpr>> args;

  BoundBoolExpr(BoolOp bool_op, std::vector<std::unique_ptr<BoundExpr>> operands)
      : BoundExpr(BoundExprKind::BOOL, LogicalType{TypeId::BOOLEAN}),
        op(bool_op),
        args(std::move(operands)) {}

  BoundBoolExpr(BoolOp bool_op, std::unique_ptr<BoundExpr> operand)
      : BoundExpr(BoundExprKind::BOOL, LogicalType{TypeId::BOOLEAN}),
        op(bool_op) {
    args.push_back(std::move(operand));
  }

  BoundBoolExpr(BoolOp bool_op, std::unique_ptr<BoundExpr> lhs,
                std::unique_ptr<BoundExpr> rhs)
      : BoundExpr(BoundExprKind::BOOL, LogicalType{TypeId::BOOLEAN}),
        op(bool_op) {
    args.push_back(std::move(lhs));
    args.push_back(std::move(rhs));
  }

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    std::vector<std::unique_ptr<BoundExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<BoundBoolExpr>(op, std::move(cloned));
  }
};

// Bound nullability predicate (`IS NULL` or `IS NOT NULL`).
// Always returns non-NULL `BOOLEAN`.
struct BoundNullTestExpr : BoundExpr {
  NullTestOp op;
  std::unique_ptr<BoundExpr> arg;

  BoundNullTestExpr(NullTestOp test_op, std::unique_ptr<BoundExpr> operand)
      : BoundExpr(BoundExprKind::NULL_TEST, LogicalType{TypeId::BOOLEAN}),
        op(test_op),
        arg(std::move(operand)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundNullTestExpr>(op,
                                               arg ? arg->Clone() : nullptr);
  }
};

// Explicit or Binder-inserted implicit type conversion to `return_type`.
struct BoundCastExpr : BoundExpr {
  std::unique_ptr<BoundExpr> arg;

  BoundCastExpr(std::unique_ptr<BoundExpr> operand, LogicalType target_type)
      : BoundExpr(BoundExprKind::CAST, target_type),
        arg(std::move(operand)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundCastExpr>(arg ? arg->Clone() : nullptr,
                                           return_type);
  }
};

// Single `WHEN cond THEN result` arm inside a searched `BoundCaseExpr`.
struct BoundCaseWhen {
  std::unique_ptr<BoundExpr> cond;
  std::unique_ptr<BoundExpr> result;
};

// Bound searched `CASE WHEN ... THEN ... [ELSE ...] END` expression.
// Simple `CASE x WHEN v ...` and `NULLIF(a, b)` are desugared by Binder into
// searched `BoundCaseExpr` nodes; `else_expr == nullptr` evaluates to `NULL`.
struct BoundCaseExpr : BoundExpr {
  std::vector<BoundCaseWhen> whens;
  std::unique_ptr<BoundExpr> else_expr;

  BoundCaseExpr(LogicalType ret_type, std::vector<BoundCaseWhen> case_whens,
                std::unique_ptr<BoundExpr> case_else)
      : BoundExpr(BoundExprKind::CASE, ret_type),
        whens(std::move(case_whens)),
        else_expr(std::move(case_else)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    std::vector<BoundCaseWhen> cloned_whens;
    cloned_whens.reserve(whens.size());
    for (const auto& w : whens) {
      cloned_whens.push_back(BoundCaseWhen{
          w.cond ? w.cond->Clone() : nullptr,
          w.result ? w.result->Clone() : nullptr,
      });
    }
    return std::make_unique<BoundCaseExpr>(
        return_type, std::move(cloned_whens),
        else_expr ? else_expr->Clone() : nullptr);
  }
};

// Bound `COALESCE(arg0, arg1, ...)` returning the first non-NULL operand.
struct BoundCoalesceExpr : BoundExpr {
  std::vector<std::unique_ptr<BoundExpr>> args;

  BoundCoalesceExpr(LogicalType ret_type,
                    std::vector<std::unique_ptr<BoundExpr>> operands)
      : BoundExpr(BoundExprKind::COALESCE, ret_type),
        args(std::move(operands)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    std::vector<std::unique_ptr<BoundExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<BoundCoalesceExpr>(return_type, std::move(cloned));
  }
};

// Bound scalar built-in function invocation referencing an immutable descriptor
// owned by `FunctionRegistry::Instance()`.
struct BoundScalarFuncExpr : BoundExpr {
  const ScalarFunction* func;
  std::vector<std::unique_ptr<BoundExpr>> args;

  BoundScalarFuncExpr(const ScalarFunction* fn, LogicalType ret_type,
                      std::vector<std::unique_ptr<BoundExpr>> operands)
      : BoundExpr(BoundExprKind::SCALAR_FUNC, ret_type),
        func(fn),
        args(std::move(operands)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    std::vector<std::unique_ptr<BoundExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<BoundScalarFuncExpr>(func, return_type,
                                                 std::move(cloned));
  }
};

// Bound aggregate invocation referencing an immutable descriptor owned by
// `FunctionRegistry::Instance()` (e.g., `COUNT(*)`, `COUNT(x)`, `SUM(x)`,
// `AVG(x)`, `MIN(x)`, `MAX(x)`, `STRING_AGG(x, delim)`, `BOOL_AND(x)`,
// `BOOL_OR(x)`).
//   - `is_star == true` represents `COUNT(*)` (`args` is empty).
//   - `is_distinct == true` deduplicates `(arg_0, ..., arg_{m-1})` per group
//     using PG `IS NOT DISTINCT FROM` equality prior to `AggregateFunction::update`.
//   - `filter_expr` holds the optional `BOOL` predicate from `FILTER (WHERE ...)`;
//     only rows where `filter_expr` evaluates to `TRUE` enter the aggregate.
struct BoundAggExpr : BoundExpr {
  const AggregateFunction* func = nullptr;
  std::vector<std::unique_ptr<BoundExpr>> args;
  bool is_star = false;
  bool is_distinct = false;
  std::unique_ptr<BoundExpr> filter_expr;

  BoundAggExpr(const AggregateFunction* fn, LogicalType ret_type,
               std::vector<std::unique_ptr<BoundExpr>> operands,
               bool star = false, bool distinct = false,
               std::unique_ptr<BoundExpr> filter = nullptr)
      : BoundExpr(BoundExprKind::AGGREGATE, ret_type),
        func(fn),
        args(std::move(operands)),
        is_star(star),
        is_distinct(distinct),
        filter_expr(std::move(filter)) {}

  [[nodiscard]] std::unique_ptr<BoundAggExpr> CloneAgg() const {
    std::vector<std::unique_ptr<BoundExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<BoundAggExpr>(
        func, return_type, std::move(cloned), is_star, is_distinct,
        filter_expr ? filter_expr->Clone() : nullptr);
  }

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return CloneAgg();
  }
};

// Bound SQL `GROUPING(arg_0, ..., arg_{k-1})` bitmask expression returning
// `INT4` (`1 <= k <= 31`).
//   - `args` stores the bound argument expressions validated against the
//     enclosing query's `BoundSelect::group_by`.
//   - `group_by_indices[i]` stores the matched index inside
//     `BoundSelect::group_by` (populated during `ResolveAndValidateGroupingFuncs`).
//   - Bit `(k - 1 - i)` is `1` when `group_by_indices[i]` is rolled up (absent
//     from the active grouping set) and `0` when active.
struct BoundGroupingExpr : BoundExpr {
  std::vector<std::unique_ptr<BoundExpr>> args;
  std::vector<size_t> group_by_indices;

  explicit BoundGroupingExpr(std::vector<std::unique_ptr<BoundExpr>> operands,
                             std::vector<size_t> gb_indices = {})
      : BoundExpr(BoundExprKind::GROUPING_FUNC, LogicalType{TypeId::INT4}),
        args(std::move(operands)),
        group_by_indices(std::move(gb_indices)) {}

  [[nodiscard]] std::unique_ptr<BoundGroupingExpr> CloneGrouping() const {
    std::vector<std::unique_ptr<BoundExpr>> cloned;
    cloned.reserve(args.size());
    for (const auto& a : args) {
      cloned.push_back(a ? a->Clone() : nullptr);
    }
    return std::make_unique<BoundGroupingExpr>(std::move(cloned),
                                               group_by_indices);
  }

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return CloneGrouping();
  }
};

// Single bound `ORDER BY` sort key with resolved PostgreSQL `nulls_first`
// default (`is_desc ? true : false`). Used by `BoundSelect::order_by`,
// `LogicalSort`, `PhysicalSortNode`, and `BoundWindowExpr::order_by`.
struct BoundOrderByItem {
  std::unique_ptr<BoundExpr> expr;
  bool is_desc = false;
  bool nulls_first = false;
};

// Bound start or end boundary of a window frame.
struct BoundWindowFrameBound {
  WindowFrameBoundKind kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
  std::unique_ptr<BoundExpr> offset;

  [[nodiscard]] BoundWindowFrameBound Clone() const {
    return BoundWindowFrameBound{kind, offset ? offset->Clone() : nullptr};
  }
};

// Bound window frame specification with defaults resolved (`RANGE UNBOUNDED
// PRECEDING TO CURRENT ROW` when `order_by` is non-empty; `RANGE UNBOUNDED
// PRECEDING TO UNBOUNDED FOLLOWING` when `order_by` is empty).
struct BoundWindowFrame {
  WindowFrameMode mode = WindowFrameMode::RANGE;
  BoundWindowFrameBound start;
  BoundWindowFrameBound end;
  WindowFrameExclude exclude = WindowFrameExclude::NO_OTHERS;

  [[nodiscard]] BoundWindowFrame Clone() const {
    return BoundWindowFrame{mode, start.Clone(), end.Clone(), exclude};
  }
};

// Bound window function invocation (`func(...) [FILTER (WHERE ...)] OVER (...)`).
//   - `win_kind == AGGREGATE` delegates to `agg_func` (with optional `is_star`
//     for `COUNT(*)` and optional `filter_expr`).
//   - Dedicated ranking/navigation kinds leave `agg_func == nullptr` and
//     `filter_expr == nullptr`.
//   - `partition_by`, `order_by`, and `frame` reflect the fully resolved window
//     definition (after expanding any named `WINDOW` inheritance chain).
struct BoundWindowExpr : BoundExpr {
  WindowFuncKind win_kind = WindowFuncKind::ROW_NUMBER;
  const AggregateFunction* agg_func = nullptr;
  bool is_star = false;
  std::vector<std::unique_ptr<BoundExpr>> args;
  std::unique_ptr<BoundExpr> filter_expr;
  std::vector<std::unique_ptr<BoundExpr>> partition_by;
  std::vector<BoundOrderByItem> order_by;
  BoundWindowFrame frame;

  BoundWindowExpr(WindowFuncKind wk, const AggregateFunction* afn,
                  LogicalType ret_type,
                  std::vector<std::unique_ptr<BoundExpr>> operands,
                  bool star, std::unique_ptr<BoundExpr> filter,
                  std::vector<std::unique_ptr<BoundExpr>> part_by,
                  std::vector<BoundOrderByItem> ord_by, BoundWindowFrame frm)
      : BoundExpr(BoundExprKind::WINDOW, ret_type),
        win_kind(wk),
        agg_func(afn),
        is_star(star),
        args(std::move(operands)),
        filter_expr(std::move(filter)),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        frame(std::move(frm)) {}

  [[nodiscard]] std::unique_ptr<BoundWindowExpr> CloneWindow() const {
    std::vector<std::unique_ptr<BoundExpr>> cloned_args;
    cloned_args.reserve(args.size());
    for (const auto& a : args) {
      cloned_args.push_back(a ? a->Clone() : nullptr);
    }

    std::vector<std::unique_ptr<BoundExpr>> cloned_part;
    cloned_part.reserve(partition_by.size());
    for (const auto& p : partition_by) {
      cloned_part.push_back(p ? p->Clone() : nullptr);
    }

    std::vector<BoundOrderByItem> cloned_ord;
    cloned_ord.reserve(order_by.size());
    for (const auto& ob : order_by) {
      cloned_ord.push_back(BoundOrderByItem{
          ob.expr ? ob.expr->Clone() : nullptr,
          ob.is_desc,
          ob.nulls_first,
      });
    }

    return std::make_unique<BoundWindowExpr>(
        win_kind, agg_func, return_type, std::move(cloned_args), is_star,
        filter_expr ? filter_expr->Clone() : nullptr, std::move(cloned_part),
        std::move(cloned_ord), frame.Clone());
  }

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return CloneWindow();
  }
};

// Forward-declared so `BoundSubqueryExpr` carries its precompiled immutable
// physical execution plan without introducing any `binder -> planner` header
// dependency (`std::shared_ptr`'s type-erased deleter is constructed in
// `src/planner/physical_planner.cpp` where `PhysicalPlanNode` is complete).
struct PhysicalPlanNode;

// Bound expression subquery (`EXISTS (SELECT ...)`, `test_expr IN (SELECT ...)`,
// scalar `(SELECT ...)`, or `ARRAY(SELECT ...)`).
//   - `outer_col_bindings` records the sorted, deduplicated logical
//     `ColumnBinding`s in the immediate enclosing scope that `subquery` reads
//     (at depth 1 directly, or via nested depth-k subqueries) so optimizer
//     passes (`PredicatePushdown`, `JoinOrder`, `IndexSelection`,
//     `ColumnPruning`) always track them without descending into `subquery`.
//   - `is_correlated` is true whenever `subquery` contains any
//     `BoundOuterColRefExpr` referencing ANY ancestor (`outer_depth >= 1`
//     relative to `subquery`), preventing unsafe global caching when a nested
//     subquery skips its immediate parent and references a grandparent!
//   - `subquery_id` identifies this subquery instance for per-execution
//     uncorrelated result caching in `SubqueryExecCache::uncorrelated_results`.
//   - `compiled_plan` holds the immutable `PhysicalPlanNode` tree eagerly
//     lowered by `Planner::CreatePhysicalPlan` (`nullptr` prior to physical
//     lowering) and shared O(1) across `Clone()` so `SubqueryExecutor` never
//     invokes `Planner` at runtime and `EXPLAIN [ANALYZE]` sees exact node
//     addresses.
struct BoundSubqueryExpr : BoundExpr {
  SubqueryKind sub_kind;
  std::unique_ptr<BoundExpr> test_expr;
  std::unique_ptr<BoundSelect> subquery;
  std::vector<ColumnBinding> outer_col_bindings;
  bool is_correlated = false;
  uint64_t subquery_id = 0;
  std::shared_ptr<const PhysicalPlanNode> compiled_plan;
  BinaryOp compare_op = BinaryOp::EQ;

  BoundSubqueryExpr(SubqueryKind kind_in, LogicalType ret_type,
                    std::unique_ptr<BoundExpr> test,
                    std::unique_ptr<BoundSelect> sub,
                    std::vector<ColumnBinding> outer_bindings = {},
                    bool correlated = false, uint64_t id = 0,
                    std::shared_ptr<const PhysicalPlanNode> plan = nullptr,
                    BinaryOp cmp_op = BinaryOp::EQ);
  ~BoundSubqueryExpr() override;

  // Assigns a fresh unique `subquery_id` after an optimizer rewrite mutates a
  // cloned correlated subquery's outer column bindings differently from siblings.
  void ReassignSubqueryId() noexcept;

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override;
};

}  // namespace rocksql

namespace std {

template <>
struct hash<rocksql::ColumnBinding> {
  [[nodiscard]] size_t operator()(
      const rocksql::ColumnBinding& b) const noexcept {
    // Golden-ratio mix of `table_index` and `column_index` to avoid bucket
    // clustering when many columns share the same `table_index`.
    size_t h = std::hash<uint64_t>{}(b.table_index);
    h ^= std::hash<uint32_t>{}(b.column_index) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    return h;
  }
};

}  // namespace std
