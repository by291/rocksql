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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

// Discriminator for bound expression nodes.
enum class BoundExprKind {
  CONSTANT,
  COLUMN_REF,
  UNARY,
  BINARY,
  BOOL,
  NULL_TEST,
  CAST
};

// Bound unary arithmetic operators.
enum class UnaryOp {
  PLUS,
  MINUS
};

// Bound binary arithmetic and comparison operators.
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
  GTE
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

// Resolved reference to a 0-based column slot in the child operator's schema.
// Binder sets `col_idx` relative to the full table schema; Planner's column
// pruning pass remaps `col_idx` to the compact slot inside the pruned scan.
struct BoundColumnRefExpr : BoundExpr {
  uint32_t col_idx = 0;
  std::string col_name;

  BoundColumnRefExpr(uint32_t idx, LogicalType type, std::string name = {})
      : BoundExpr(BoundExprKind::COLUMN_REF, type),
        col_idx(idx),
        col_name(std::move(name)) {}

  [[nodiscard]] std::unique_ptr<BoundExpr> Clone() const override {
    return std::make_unique<BoundColumnRefExpr>(col_idx, return_type, col_name);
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

}  // namespace rocksql
