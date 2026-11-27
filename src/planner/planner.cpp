// =============================================================================
// planner/planner.cpp — Logical Plan Creation, RBO Passes & Physical Lowering
// =============================================================================

#include "planner/planner.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "execution/data_chunk.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"

namespace rocksql {
namespace {

uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                         uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && !table.columns.empty() &&
         col_idx == static_cast<uint32_t>(table.columns.size() - 1);
}

// Clones an expression vector cleanly without mutating the source plan.
std::vector<std::unique_ptr<BoundExpr>> CloneExprList(
    const std::vector<std::unique_ptr<BoundExpr>>& src) {
  std::vector<std::unique_ptr<BoundExpr>> out;
  out.reserve(src.size());
  for (const auto& e : src) {
    out.push_back(e ? e->Clone() : nullptr);
  }
  return out;
}

// Clones UPDATE SET assignments cleanly for logical/physical lowering.
std::vector<BoundUpdateAssignment> CloneUpdateAssignments(
    const std::vector<BoundUpdateAssignment>& src) {
  std::vector<BoundUpdateAssignment> out;
  out.reserve(src.size());
  for (const BoundUpdateAssignment& a : src) {
    out.push_back(
        BoundUpdateAssignment{a.col_idx, a.value ? a.value->Clone() : nullptr});
  }
  return out;
}

// Builds an unpruned `LogicalGet` emitting ALL `table->columns.size()` columns
// (including hidden `_rowid` when `table->has_hidden_rowid` is true).
// UPDATE and DELETE require every column in the row so execution can evaluate
// SET expressions and reconstruct old PK & secondary index keys to delete.
std::unique_ptr<LogicalGet> MakeFullTableGet(
    const std::shared_ptr<const TableCatalogEntry>& table) {
  const uint32_t total_cols = static_cast<uint32_t>(table->columns.size());
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  col_indices.reserve(total_cols);
  scan_schema.reserve(total_cols);

  for (uint32_t i = 0; i < total_cols; ++i) {
    const ColumnDef& col = table->columns[i];
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{col.name, col.type});
  }

  return std::make_unique<LogicalGet>(table, std::move(col_indices),
                                      std::move(scan_schema));
}

// -----------------------------------------------------------------------------
// Pass 1: Safe Constant Folding
// -----------------------------------------------------------------------------
// Evaluates pure constant subtrees at plan time. Any operation that would raise
// a runtime SQL error (`22003` integer/float overflow, `22012` division by zero,
// or `22P02`/`22003` checked cast failure) is intentionally left unfolded so
// `ExpressionExecutor` reports the exact PostgreSQL SQLSTATE during execution.

// Implements PostgreSQL's total ordering over IEEE-754 doubles:
//   -Inf < finite < +Inf < NaN, with -0.0 == +0.0 and NaN == NaN.
int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan && b_nan) {
    return 0;
  }
  if (a_nan) {
    return 1;
  }
  if (b_nan) {
    return -1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

template <typename T>
bool ApplyComparison(BinaryOp op, const T& lhs, const T& rhs) {
  switch (op) {
    case BinaryOp::EQ:
      return lhs == rhs;
    case BinaryOp::NEQ:
      return lhs != rhs;
    case BinaryOp::LT:
      return lhs < rhs;
    case BinaryOp::LTE:
      return lhs <= rhs;
    case BinaryOp::GT:
      return lhs > rhs;
    case BinaryOp::GTE:
      return lhs >= rhs;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return false;
  }
  return false;
}

bool ApplyFloat8Comparison(BinaryOp op, double lhs, double rhs) noexcept {
  const int cmp = CompareFloat8Pg(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return false;
  }
  return false;
}

// Evaluates a pure constant BoundExpr using `ExpressionExecutor::Evaluate`
// over a 1-row zero-column chunk so Planner constant folding matches runtime
// execution identically (and leaves errors like 22003 / 22012 unfolded).
std::unique_ptr<BoundExpr> TryFoldViaExecutor(const BoundExpr& expr) {
  DataChunk one_row;
  one_row.Initialize(std::vector<LogicalType>{}, 1);
  one_row.SetCardinality(1);

  Vector out(expr.return_type, 1);
  if (!ExpressionExecutor::Evaluate(expr, one_row, &out).ok()) {
    return nullptr;
  }
  return std::make_unique<BoundConstantExpr>(out.GetValue(0));
}

// Attempts to fold a constant `BoundUnaryExpr`. Returns `nullptr` if folding
// would overflow (e.g., `-INT32_MIN` or `-INT64_MIN`).
std::unique_ptr<BoundExpr> TryFoldUnary(const BoundUnaryExpr& unary) {
  if (unary.arg == nullptr || unary.arg->kind != BoundExprKind::CONSTANT) {
    return nullptr;
  }

  const Value& val = static_cast<const BoundConstantExpr&>(*unary.arg).value;
  if (val.IsNull()) {
    return std::make_unique<BoundConstantExpr>(Value::Null(unary.return_type));
  }

  if (unary.op == UnaryOp::PLUS) {
    return std::make_unique<BoundConstantExpr>(val);
  }

  switch (unary.return_type.id) {
    case TypeId::INT4: {
      const int32_t v = val.GetInt4();
      if (v == std::numeric_limits<int32_t>::min()) {
        return nullptr;  // Leave INT32_MIN negation unfolded -> runtime 22003.
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeInt4(-v));
    }

    case TypeId::INT8: {
      const int64_t v = val.GetInt8();
      if (v == std::numeric_limits<int64_t>::min()) {
        return nullptr;  // Leave INT64_MIN negation unfolded -> runtime 22003.
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeInt8(-v));
    }

    case TypeId::FLOAT8:
      return std::make_unique<BoundConstantExpr>(
          Value::MakeFloat8(-val.GetFloat8()));

    case TypeId::NUMERIC: {
      // Valid NUMERIC(p, s) satisfies |scaled| < 10^38 < 2^127 - 1, so -v
      // cannot overflow Int128; guard kMinInt128 defensively anyway.
      constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
      const Int128 v = val.GetNumeric();
      if (v == kMinInt128) {
        return nullptr;
      }
      const LogicalType t = val.Type();
      return std::make_unique<BoundConstantExpr>(
          Value::MakeNumeric(-v, t.precision, t.scale));
    }

    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return nullptr;
  }
  return nullptr;
}

template <typename IntT>
std::unique_ptr<BoundExpr> TryFoldIntBinary(BinaryOp op, IntT l, IntT r) {
  auto make_int = [](IntT v) {
    if constexpr (std::is_same_v<IntT, int32_t>) {
      return Value::MakeInt4(v);
    } else {
      return Value::MakeInt8(v);
    }
  };

  switch (op) {
    case BinaryOp::ADD: {
      IntT out = 0;
      if (__builtin_add_overflow(l, r, &out)) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }
    case BinaryOp::SUB: {
      IntT out = 0;
      if (__builtin_sub_overflow(l, r, &out)) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }
    case BinaryOp::MUL: {
      IntT out = 0;
      if (__builtin_mul_overflow(l, r, &out)) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }
    case BinaryOp::DIV:
      if (r == 0 || (l == std::numeric_limits<IntT>::min() && r == -1)) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(make_int(l / r));
    case BinaryOp::MOD:
      if (r == 0) {
        return nullptr;
      }
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        return std::make_unique<BoundConstantExpr>(make_int(0));
      }
      return std::make_unique<BoundConstantExpr>(make_int(l % r));
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return std::make_unique<BoundConstantExpr>(
          Value::MakeBool(ApplyComparison(op, l, r)));
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return nullptr;
  }
  return nullptr;
}

// Attempts to fold a constant `BoundBinaryExpr`. Returns `nullptr` when
// division by zero or numeric overflow must be deferred to runtime.
std::unique_ptr<BoundExpr> TryFoldBinary(const BoundBinaryExpr& bin) {
  if (bin.left == nullptr || bin.right == nullptr ||
      bin.left->kind != BoundExprKind::CONSTANT ||
      bin.right->kind != BoundExprKind::CONSTANT) {
    return nullptr;
  }

  // `IS [NOT] DISTINCT FROM` never propagates NULL; delegate before the NULL
  // short-circuit below so `NULL IS NOT DISTINCT FROM NULL` folds to TRUE.
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return TryFoldViaExecutor(bin);
  }

  const Value& lval = static_cast<const BoundConstantExpr&>(*bin.left).value;
  const Value& rval = static_cast<const BoundConstantExpr&>(*bin.right).value;

  // SQL NULL propagation applies across all arithmetic, pattern, concat, and
  // regular comparison ops (including `1 / NULL -> NULL`).
  if (lval.IsNull() || rval.IsNull()) {
    return std::make_unique<BoundConstantExpr>(Value::Null(bin.return_type));
  }

  if (bin.op == BinaryOp::CONCAT || bin.op == BinaryOp::LIKE ||
      bin.op == BinaryOp::ILIKE || lval.Type().id == TypeId::NUMERIC ||
      lval.Type().id == TypeId::DATE || rval.Type().id == TypeId::DATE) {
    return TryFoldViaExecutor(bin);
  }

  switch (lval.Type().id) {
    case TypeId::INT4:
      return TryFoldIntBinary<int32_t>(bin.op, lval.GetInt4(), rval.GetInt4());

    case TypeId::INT8:
      return TryFoldIntBinary<int64_t>(bin.op, lval.GetInt8(), rval.GetInt8());

    case TypeId::FLOAT8: {
      const double l = lval.GetFloat8();
      const double r = rval.GetFloat8();
      switch (bin.op) {
        case BinaryOp::ADD: {
          const double res = l + r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::SUB: {
          const double res = l - r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::MUL: {
          const double res = l * r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::DIV: {
          if (r == 0.0) {
            return nullptr;  // Leave float div-by-zero unfolded -> runtime 22012.
          }
          const double res = l / r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::MOD:
        case BinaryOp::CONCAT:
        case BinaryOp::LIKE:
        case BinaryOp::ILIKE:
        case BinaryOp::IS_DISTINCT_FROM:
        case BinaryOp::IS_NOT_DISTINCT_FROM:
          return nullptr;
        case BinaryOp::EQ:
        case BinaryOp::NEQ:
        case BinaryOp::LT:
        case BinaryOp::LTE:
        case BinaryOp::GT:
        case BinaryOp::GTE:
          return std::make_unique<BoundConstantExpr>(
              Value::MakeBool(ApplyFloat8Comparison(bin.op, l, r)));
      }
      return nullptr;
    }

    case TypeId::BOOLEAN:
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(
          ApplyComparison(bin.op, lval.GetBool(), rval.GetBool())));

    case TypeId::TEXT:
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(
          ApplyComparison(bin.op, lval.GetText(), rval.GetText())));

    case TypeId::NUMERIC:
    case TypeId::DATE:
      return TryFoldViaExecutor(bin);

    case TypeId::TIMESTAMP:
      if (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
          bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
          bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE) {
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(
            ApplyComparison(bin.op, lval.GetTimestamp(), rval.GetTimestamp())));
      }
      return nullptr;

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return nullptr;
  }

  return nullptr;
}

// Attempts to fold a `BoundBoolExpr` when all operands are constant, using
// SQL three-valued logic (`FALSE AND NULL = FALSE`, `TRUE OR NULL = TRUE`).
std::unique_ptr<BoundExpr> TryFoldBool(const BoundBoolExpr& bool_expr) {
  for (const auto& arg : bool_expr.args) {
    if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
      return nullptr;
    }
  }

  if (bool_expr.op == BoolOp::NOT) {
    const Value& v =
        static_cast<const BoundConstantExpr&>(*bool_expr.args[0]).value;
    if (v.IsNull()) {
      return std::make_unique<BoundConstantExpr>(
          Value::Null(TypeId::BOOLEAN));
    }
    return std::make_unique<BoundConstantExpr>(Value::MakeBool(!v.GetBool()));
  }

  if (bool_expr.op == BoolOp::AND) {
    bool saw_null = false;
    for (const auto& arg : bool_expr.args) {
      const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
      if (v.IsNull()) {
        saw_null = true;
      } else if (!v.GetBool()) {
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
      }
    }
    return std::make_unique<BoundConstantExpr>(
        saw_null ? Value::Null(TypeId::BOOLEAN) : Value::MakeBool(true));
  }

  // BoolOp::OR
  bool saw_null = false;
  for (const auto& arg : bool_expr.args) {
    const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
    if (v.IsNull()) {
      saw_null = true;
    } else if (v.GetBool()) {
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
    }
  }
  return std::make_unique<BoundConstantExpr>(
      saw_null ? Value::Null(TypeId::BOOLEAN) : Value::MakeBool(false));
}

// Bottom-up constant folding rewrite over a `BoundExpr` subtree.
std::unique_ptr<BoundExpr> FoldConstantExpr(std::unique_ptr<BoundExpr> expr) {
  if (expr == nullptr) {
    return nullptr;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::COLUMN_REF:
      return expr;

    case BoundExprKind::UNARY: {
      auto& u = static_cast<BoundUnaryExpr&>(*expr);
      u.arg = FoldConstantExpr(std::move(u.arg));
      if (auto folded = TryFoldUnary(u)) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      b.left = FoldConstantExpr(std::move(b.left));
      b.right = FoldConstantExpr(std::move(b.right));
      if (auto folded = TryFoldBinary(b)) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BOOL: {
      auto& b = static_cast<BoundBoolExpr&>(*expr);
      for (auto& arg : b.args) {
        arg = FoldConstantExpr(std::move(arg));
      }
      if (auto folded = TryFoldBool(b)) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::NULL_TEST: {
      auto& nt = static_cast<BoundNullTestExpr&>(*expr);
      nt.arg = FoldConstantExpr(std::move(nt.arg));
      if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::CONSTANT) {
        const bool is_null =
            static_cast<const BoundConstantExpr&>(*nt.arg).value.IsNull();
        const bool res =
            (nt.op == NullTestOp::IS_NULL) ? is_null : !is_null;
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(res));
      }
      return expr;
    }

    case BoundExprKind::CAST: {
      auto& c = static_cast<BoundCastExpr&>(*expr);
      c.arg = FoldConstantExpr(std::move(c.arg));
      if (c.arg != nullptr && c.arg->kind == BoundExprKind::CONSTANT) {
        const Value& src =
            static_cast<const BoundConstantExpr&>(*c.arg).value;
        auto cast_res = src.CastTo(c.return_type);
        // Only fold casts that succeed cleanly; invalid text or narrowing
        // overflow stays unfolded so execution reports 22P02 / 22003.
        if (cast_res.ok()) {
          return std::make_unique<BoundConstantExpr>(
              std::move(cast_res.value()));
        }
      }
      return expr;
    }

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        w.cond = FoldConstantExpr(std::move(w.cond));
        w.result = FoldConstantExpr(std::move(w.result));
      }
      if (cs.else_expr != nullptr) {
        cs.else_expr = FoldConstantExpr(std::move(cs.else_expr));
      }

      // Short-circuit constant WHEN arms left-to-right so untaken error
      // branches (e.g. `CASE WHEN 1 = 1 THEN 42 ELSE 1 / 0 END`) collapse
      // safely without triggering runtime faults.
      bool all_false_or_null = true;
      for (auto& w : cs.whens) {
        if (w.cond == nullptr || w.cond->kind != BoundExprKind::CONSTANT) {
          all_false_or_null = false;
          break;
        }
        const Value& cond_val =
            static_cast<const BoundConstantExpr&>(*w.cond).value;
        if (!cond_val.IsNull() && cond_val.GetBool()) {
          if (w.result != nullptr && w.result->kind == BoundExprKind::CONSTANT) {
            return std::move(w.result);
          }
          all_false_or_null = false;
          break;
        }
      }

      if (all_false_or_null) {
        if (cs.else_expr == nullptr) {
          return std::make_unique<BoundConstantExpr>(
              Value::Null(cs.return_type));
        }
        if (cs.else_expr->kind == BoundExprKind::CONSTANT) {
          return std::move(cs.else_expr);
        }
      }
      return expr;
    }

    case BoundExprKind::COALESCE: {
      auto& co = static_cast<BoundCoalesceExpr&>(*expr);
      for (auto& arg : co.args) {
        arg = FoldConstantExpr(std::move(arg));
      }

      bool all_null = true;
      for (auto& arg : co.args) {
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          all_null = false;
          break;
        }
        const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
        if (!v.IsNull()) {
          return std::move(arg);
        }
      }

      if (all_null) {
        return std::make_unique<BoundConstantExpr>(Value::Null(co.return_type));
      }
      return expr;
    }

    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      bool all_const = true;
      for (auto& arg : sf.args) {
        arg = FoldConstantExpr(std::move(arg));
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          all_const = false;
        }
      }
      if (all_const) {
        if (auto folded = TryFoldViaExecutor(sf)) {
          return folded;
        }
      }
      return expr;
    }

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      if (agg.arg != nullptr) {
        agg.arg = FoldConstantExpr(std::move(agg.arg));
      }
      return expr;
    }
  }

  return expr;
}

void FoldConstantsInPlan(LogicalPlanNode* node) {
  if (node == nullptr) {
    return;
  }

  for (auto& child : node->children) {
    FoldConstantsInPlan(child.get());
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::DELETE:
      return;

    case LogicalPlanKind::VALUES: {
      auto& vals = static_cast<LogicalValues&>(*node);
      for (auto& row : vals.rows) {
        for (auto& cell : row) {
          cell = FoldConstantExpr(std::move(cell));
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      filter.predicate = FoldConstantExpr(std::move(filter.predicate));
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      for (auto& expr : proj.expressions) {
        expr = FoldConstantExpr(std::move(expr));
      }
      return;
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(*node);
      for (BoundUpdateAssignment& assign : upd.assignments) {
        assign.value = FoldConstantExpr(std::move(assign.value));
      }
      return;
    }
  }
}

// -----------------------------------------------------------------------------
// Shared Column Reference Collection & Index Remapping Helpers
// -----------------------------------------------------------------------------

void CollectReferencedColumns(const BoundExpr* expr,
                              std::set<uint32_t>* out_cols) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
      return;

    case BoundExprKind::COLUMN_REF:
      out_cols->insert(static_cast<const BoundColumnRefExpr&>(*expr).col_idx);
      return;

    case BoundExprKind::UNARY:
      CollectReferencedColumns(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), out_cols);
      return;

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      CollectReferencedColumns(b.left.get(), out_cols);
      CollectReferencedColumns(b.right.get(), out_cols);
      return;
    }

    case BoundExprKind::BOOL:
      for (const auto& arg :
           static_cast<const BoundBoolExpr&>(*expr).args) {
        CollectReferencedColumns(arg.get(), out_cols);
      }
      return;

    case BoundExprKind::NULL_TEST:
      CollectReferencedColumns(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), out_cols);
      return;

    case BoundExprKind::CAST:
      CollectReferencedColumns(
          static_cast<const BoundCastExpr&>(*expr).arg.get(), out_cols);
      return;

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        CollectReferencedColumns(w.cond.get(), out_cols);
        CollectReferencedColumns(w.result.get(), out_cols);
      }
      CollectReferencedColumns(cs.else_expr.get(), out_cols);
      return;
    }

    case BoundExprKind::COALESCE:
      for (const auto& arg :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        CollectReferencedColumns(arg.get(), out_cols);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        CollectReferencedColumns(arg.get(), out_cols);
      }
      return;

    case BoundExprKind::AGGREGATE:
      CollectReferencedColumns(
          static_cast<const BoundAggExpr&>(*expr).arg.get(), out_cols);
      return;
  }
}

void RemapColumnIndices(BoundExpr* expr,
                        const std::vector<uint32_t>& old_to_new) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
      return;

    case BoundExprKind::COLUMN_REF: {
      auto& ref = static_cast<BoundColumnRefExpr&>(*expr);
      if (ref.col_idx < old_to_new.size()) {
        ref.col_idx = old_to_new[ref.col_idx];
      }
      return;
    }

    case BoundExprKind::UNARY:
      RemapColumnIndices(static_cast<BoundUnaryExpr&>(*expr).arg.get(),
                         old_to_new);
      return;

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      RemapColumnIndices(b.left.get(), old_to_new);
      RemapColumnIndices(b.right.get(), old_to_new);
      return;
    }

    case BoundExprKind::BOOL:
      for (auto& arg : static_cast<BoundBoolExpr&>(*expr).args) {
        RemapColumnIndices(arg.get(), old_to_new);
      }
      return;

    case BoundExprKind::NULL_TEST:
      RemapColumnIndices(static_cast<BoundNullTestExpr&>(*expr).arg.get(),
                         old_to_new);
      return;

    case BoundExprKind::CAST:
      RemapColumnIndices(static_cast<BoundCastExpr&>(*expr).arg.get(),
                         old_to_new);
      return;

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        RemapColumnIndices(w.cond.get(), old_to_new);
        RemapColumnIndices(w.result.get(), old_to_new);
      }
      RemapColumnIndices(cs.else_expr.get(), old_to_new);
      return;
    }

    case BoundExprKind::COALESCE:
      for (auto& arg : static_cast<BoundCoalesceExpr&>(*expr).args) {
        RemapColumnIndices(arg.get(), old_to_new);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (auto& arg : static_cast<BoundScalarFuncExpr&>(*expr).args) {
        RemapColumnIndices(arg.get(), old_to_new);
      }
      return;

    case BoundExprKind::AGGREGATE:
      RemapColumnIndices(static_cast<BoundAggExpr&>(*expr).arg.get(),
                         old_to_new);
      return;
  }
}

// Returns true iff every `col_idx` in `table_col_indices` is stored inside the
// secondary index entry (either as one of `index.key_columns` or in the index
// entry's embedded `table.pk_col_indices` payload).
bool AreColumnsCoveredBySecondaryIndex(
    const TableCatalogEntry& table, const IndexCatalogEntry& index,
    const std::vector<uint32_t>& table_col_indices) {
  std::unordered_set<uint32_t> covered_cols;
  covered_cols.reserve(index.key_columns.size() + table.pk_col_indices.size());

  for (const IndexColumnDef& kc : index.key_columns) {
    covered_cols.insert(kc.col_idx);
  }
  for (uint32_t pk_col : table.pk_col_indices) {
    covered_cols.insert(pk_col);
  }

  for (uint32_t col_idx : table_col_indices) {
    if (!covered_cols.contains(col_idx)) {
      return false;
    }
  }
  return true;
}

// Computes final `spec.is_covering` after column pruning:
//   - PK scan (`!spec.index.has_value()`): always `false` because PK scans
//     read the clustered table row directly without any secondary lookup.
//   - Secondary index scan: `true` iff every projected/retained column in
//     `projected_col_indices` belongs to `(index->key_columns ∪ pk_col_indices)`.
bool ComputeIsCovering(const TableCatalogEntry& table, const IndexScanSpec& spec,
                       const std::vector<uint32_t>& projected_col_indices) {
  if (!spec.index.has_value()) {
    return false;
  }
  return AreColumnsCoveredBySecondaryIndex(table, *spec.index,
                                           projected_col_indices);
}

// -----------------------------------------------------------------------------
// Pass 2: Rule-Based Index Selection (`LogicalFilter(LogicalGet)`)
// -----------------------------------------------------------------------------
// Runs AFTER constant folding (so `id = 1 + 2` has already folded to `id = 3`)
// and BEFORE column pruning (so `LogicalGet` still maps column positions to
// full `TableCatalogEntry` column indices cleanly).
//
// Soundness Invariants:
//   1. Only bare `BoundColumnRefExpr` compared against a non-NULL
//      `BoundConstantExpr` of the exact same `LogicalType` (`=`, `<`, `<=`,
//      `>`, `>=`, including flipped `const op col`) is eligible for index
//      bounds. Comparisons with NULL (`col = NULL`), `!=`, widening casts, or
//      complex expressions remain in `LogicalFilter`.
//   2. Leading key columns `k = 0, 1, ...` are greedily equality-matched; once
//      column `k` receives a range bound (`range_low` / `range_high`) or has
//      no bound, prefix matching stops (standard LSM/B-tree range rule).
//   3. Multiple lower/upper bounds on column `k` are tightened in SQL value
//      space (e.g., `age >= 20 AND age > 25` -> `age > 25`). Conflicting
//      equalities (`id = 1 AND id = 2`) keep extra predicates in `LogicalFilter`.
//   4. Hidden `_rowid` PKs are never selected as index candidates.
//   5. A conjunct is removed from `LogicalFilter` ONLY if it was 100% enforced
//      by `IndexScanSpec`; if zero conjuncts remain, `LogicalFilter` is
//      eliminated completely.

// Total SQL comparison for non-NULL values of identical `LogicalType`.
int CompareNonNullSqlValues(const Value& a, const Value& b) noexcept {
  switch (a.Type().id) {
    case TypeId::BOOLEAN: {
      const int ba = a.GetBool() ? 1 : 0;
      const int bb = b.GetBool() ? 1 : 0;
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }
    case TypeId::INT4: {
      const int32_t ia = a.GetInt4();
      const int32_t ib = b.GetInt4();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }
    case TypeId::INT8: {
      const int64_t ia = a.GetInt8();
      const int64_t ib = b.GetInt8();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }
    case TypeId::FLOAT8:
      return CompareFloat8Pg(a.GetFloat8(), b.GetFloat8());
    case TypeId::TEXT: {
      const std::string& sa = a.GetText();
      const std::string& sb = b.GetText();
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }
    case TypeId::NUMERIC: {
      const Int128 na = a.GetNumeric();
      const Int128 nb = b.GetNumeric();
      return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
    }
    case TypeId::DATE: {
      const int32_t da = a.GetDate();
      const int32_t db = b.GetDate();
      return (da < db) ? -1 : ((da > db) ? 1 : 0);
    }
    case TypeId::TIMESTAMP: {
      const int64_t ta = a.GetTimestamp();
      const int64_t tb = b.GetTimestamp();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }
  return 0;
}

BinaryOp FlipComparison(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

bool IsRangeOrEqOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::LT || op == BinaryOp::LTE ||
         op == BinaryOp::GT || op == BinaryOp::GTE;
}

struct ExtractedComparison {
  uint32_t table_col_idx = 0;
  BinaryOp op = BinaryOp::EQ;
  Value value;
};

// Extracts a sargable `col op non_null_const` (normalizing flipped
// `const op col`) against a user column of `get.table`.
std::optional<ExtractedComparison> TryExtractColComparison(
    const BoundExpr& expr, const LogicalGet& get) {
  if (expr.kind != BoundExprKind::BINARY || get.table == nullptr) {
    return std::nullopt;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (!IsRangeOrEqOp(bin.op) || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundConstantExpr* const_expr = nullptr;
  BinaryOp norm_op = bin.op;

  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
    const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             bin.right->kind == BoundExprKind::COLUMN_REF) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
    norm_op = FlipComparison(bin.op);
  } else {
    return std::nullopt;
  }

  // Never consume NULL constants into index bounds: SQL `col <op> NULL`
  // evaluates to UNKNOWN and must stay in `LogicalFilter`.
  if (const_expr->value.IsNull() ||
      const_expr->value.Type().id == TypeId::SQL_NULL ||
      const_expr->value.Type().id == TypeId::INVALID) {
    return std::nullopt;
  }

  // Require exact type match with no implicit cast wrapping the column.
  if (col_ref->return_type != const_expr->value.Type()) {
    return std::nullopt;
  }

  if (col_ref->col_idx >= get.projected_col_indices.size()) {
    return std::nullopt;
  }

  const uint32_t table_col_idx = get.projected_col_indices[col_ref->col_idx];
  if (table_col_idx >= get.table->columns.size() ||
      IsHiddenRowIdColumn(*get.table, table_col_idx)) {
    return std::nullopt;
  }

  if (get.table->columns[table_col_idx].type != col_ref->return_type) {
    return std::nullopt;
  }

  return ExtractedComparison{table_col_idx, norm_op, const_expr->value};
}

void FlattenAndConjuncts(std::unique_ptr<BoundExpr> expr,
                         std::vector<std::unique_ptr<BoundExpr>>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    auto& b = static_cast<BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (auto& arg : b.args) {
        FlattenAndConjuncts(std::move(arg), out);
      }
      return;
    }
  }
  out->push_back(std::move(expr));
}

// Updates `range_low` with a new lower bound `(val, inclusive)` keeping the
// tightest bound in SQL value space (`>` beats `>=` at equal values).
void TightenLowerBound(std::optional<IndexKeyBound>* low, const Value& val,
                       bool inclusive) {
  if (!low->has_value()) {
    *low = IndexKeyBound{val, inclusive};
    return;
  }

  const int cmp = CompareNonNullSqlValues(val, (*low)->value);
  if (cmp > 0 || (cmp == 0 && !inclusive && (*low)->inclusive)) {
    *low = IndexKeyBound{val, inclusive};
  }
}

// Updates `range_high` with a new upper bound `(val, inclusive)` keeping the
// tightest bound in SQL value space (`<` beats `<=` at equal values).
void TightenUpperBound(std::optional<IndexKeyBound>* high, const Value& val,
                       bool inclusive) {
  if (!high->has_value()) {
    *high = IndexKeyBound{val, inclusive};
    return;
  }

  const int cmp = CompareNonNullSqlValues(val, (*high)->value);
  if (cmp < 0 || (cmp == 0 && !inclusive && (*high)->inclusive)) {
    *high = IndexKeyBound{val, inclusive};
  }
}

struct IndexCandidateEval {
  IndexScanSpec spec;
  std::vector<bool> consumed;
  size_t matched_prefix = 0;
  bool is_pk = false;
  bool is_pk_point = false;
  bool is_unique_point = false;
  bool no_extra_lookup = false;
  uint32_t tie_index_id = 0;
};

std::optional<IndexCandidateEval> EvaluateIndexCandidate(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<std::optional<ExtractedComparison>>& extracted,
    const LogicalGet& get,
    const std::set<uint32_t>& parent_needed_table_cols) {
  std::vector<uint32_t> key_cols;
  if (!index.has_value()) {
    if (table.has_hidden_rowid || table.pk_col_indices.empty()) {
      return std::nullopt;
    }
    key_cols = table.pk_col_indices;
  } else {
    if (index->key_columns.empty()) {
      return std::nullopt;
    }
    key_cols.reserve(index->key_columns.size());
    for (const IndexColumnDef& kc : index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  }

  IndexCandidateEval eval;
  eval.spec.index = index;
  eval.consumed.assign(conjuncts.size(), false);
  eval.is_pk = !index.has_value();
  eval.tie_index_id = eval.is_pk ? 0u : index->index_id;

  // Greedily match leading key columns [0 .. k-1].
  for (uint32_t key_col : key_cols) {
    std::optional<Value> eq_val;
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->table_col_idx != key_col ||
          extracted[i]->op != BinaryOp::EQ) {
        continue;
      }

      if (!eq_val.has_value()) {
        eq_val = extracted[i]->value;
        eval.spec.eq_prefix_values.push_back(*eq_val);
        eval.consumed[i] = true;
      } else if (CompareNonNullSqlValues(extracted[i]->value, *eq_val) == 0) {
        // Redundant identical equality (`k = 5 AND k = 5`) is also enforced.
        eval.consumed[i] = true;
      }
      // Conflicting equality (`k = 1 AND k = 2`) stays unconsumed in Filter.
    }

    if (eq_val.has_value()) {
      continue;
    }

    // No equality on `key_col`: collect tightest lower and/or upper bounds,
    // then stop advancing further key columns.
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->table_col_idx != key_col) {
        continue;
      }

      const BinaryOp op = extracted[i]->op;
      if (op == BinaryOp::GT || op == BinaryOp::GTE) {
        TightenLowerBound(&eval.spec.range_low, extracted[i]->value,
                          op == BinaryOp::GTE);
        eval.consumed[i] = true;
      } else if (op == BinaryOp::LT || op == BinaryOp::LTE) {
        TightenUpperBound(&eval.spec.range_high, extracted[i]->value,
                          op == BinaryOp::LTE);
        eval.consumed[i] = true;
      }
    }

    break;
  }

  const bool has_range =
      eval.spec.range_low.has_value() || eval.spec.range_high.has_value();
  eval.matched_prefix =
      eval.spec.eq_prefix_values.size() + (has_range ? 1u : 0u);
  if (eval.matched_prefix == 0) {
    return std::nullopt;
  }

  const bool unique_candidate = eval.is_pk || index->is_unique;
  eval.spec.is_point_lookup =
      !has_range &&
      eval.spec.eq_prefix_values.size() == key_cols.size() &&
      unique_candidate;

  eval.is_pk_point = eval.is_pk && eval.spec.is_point_lookup;
  eval.is_unique_point =
      !eval.is_pk && index->is_unique && eval.spec.is_point_lookup;

  // Evaluate tentative covering against columns needed by parent operators plus
  // any unconsumed residual filter conjuncts. PK scans already read the base
  // table row directly and never need a separate table lookup (`no_extra_lookup
  // == true`, while `spec.is_covering` remains `false`).
  if (eval.is_pk) {
    eval.no_extra_lookup = true;
  } else {
    std::set<uint32_t> needed_cols = parent_needed_table_cols;
    std::set<uint32_t> residual_positions;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (!eval.consumed[i]) {
        CollectReferencedColumns(conjuncts[i].get(), &residual_positions);
      }
    }
    for (uint32_t pos : residual_positions) {
      if (pos < get.projected_col_indices.size()) {
        needed_cols.insert(get.projected_col_indices[pos]);
      }
    }
    std::vector<uint32_t> needed_vec(needed_cols.begin(), needed_cols.end());
    eval.no_extra_lookup =
        AreColumnsCoveredBySecondaryIndex(table, *index, needed_vec);
  }

  return eval;
}

// Strict total preference order:
//   1. Full PK point lookup
//   2. Full unique secondary index point lookup
//   3. Longer matched prefix (`eq_count + (has_range ? 1 : 0)`)
//   4. No extra base-table lookup (PK scan or covering secondary index)
//   5. Larger equality prefix (`eq_prefix_values.size()`)
//   6. PK over secondary tiebreak, then lower `index_id` deterministically
bool IsBetterCandidate(const IndexCandidateEval& a,
                       const IndexCandidateEval& b) noexcept {
  if (a.is_pk_point != b.is_pk_point) {
    return a.is_pk_point;
  }
  if (a.is_unique_point != b.is_unique_point) {
    return a.is_unique_point;
  }
  if (a.matched_prefix != b.matched_prefix) {
    return a.matched_prefix > b.matched_prefix;
  }
  if (a.no_extra_lookup != b.no_extra_lookup) {
    return a.no_extra_lookup;
  }
  const size_t a_eq = a.spec.eq_prefix_values.size();
  const size_t b_eq = b.spec.eq_prefix_values.size();
  if (a_eq != b_eq) {
    return a_eq > b_eq;
  }
  if (a.is_pk != b.is_pk) {
    return a.is_pk;
  }
  return a.tie_index_id < b.tie_index_id;
}

std::set<uint32_t> MapPositionsToTableCols(
    const std::set<uint32_t>& positions, const LogicalGet& get) {
  std::set<uint32_t> out;
  for (uint32_t pos : positions) {
    if (pos < get.projected_col_indices.size()) {
      out.insert(get.projected_col_indices[pos]);
    }
  }
  return out;
}

std::unique_ptr<LogicalPlanNode> SelectIndexesInSubtree(
    std::unique_ptr<LogicalPlanNode> node,
    const std::set<uint32_t>* parent_needed_positions,
    bool preserve_all_columns) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      std::set<uint32_t> needed_positions;
      for (const auto& expr : proj.expressions) {
        CollectReferencedColumns(expr.get(), &needed_positions);
      }
      if (!proj.children.empty()) {
        proj.children[0] = SelectIndexesInSubtree(
            std::move(proj.children[0]), &needed_positions, false);
      }
      return node;
    }

    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty()) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), nullptr, /*preserve_all=*/true);
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto filter_owner = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      if (filter_owner->children.empty() ||
          filter_owner->children[0] == nullptr) {
        return filter_owner;
      }

      if (filter_owner->children[0]->kind != LogicalPlanKind::GET) {
        filter_owner->children[0] = SelectIndexesInSubtree(
            std::move(filter_owner->children[0]), parent_needed_positions,
            preserve_all_columns);
        return filter_owner;
      }

      auto& get = static_cast<LogicalGet&>(*filter_owner->children[0]);
      if (get.table == nullptr || filter_owner->predicate == nullptr) {
        return filter_owner;
      }

      std::set<uint32_t> parent_needed_table_cols;
      if (preserve_all_columns) {
        for (uint32_t col_idx : get.projected_col_indices) {
          parent_needed_table_cols.insert(col_idx);
        }
      } else if (parent_needed_positions != nullptr) {
        parent_needed_table_cols =
            MapPositionsToTableCols(*parent_needed_positions, get);
      } else {
        for (uint32_t col_idx : get.projected_col_indices) {
          parent_needed_table_cols.insert(col_idx);
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> conjuncts;
      FlattenAndConjuncts(filter_owner->predicate->Clone(), &conjuncts);

      std::vector<std::optional<ExtractedComparison>> extracted;
      extracted.reserve(conjuncts.size());
      for (const auto& c : conjuncts) {
        extracted.push_back(TryExtractColComparison(*c, get));
      }

      std::optional<IndexCandidateEval> best;
      auto consider = [&](const std::optional<IndexCatalogEntry>& idx_opt) {
        auto cand = EvaluateIndexCandidate(*get.table, idx_opt, conjuncts,
                                           extracted, get,
                                           parent_needed_table_cols);
        if (cand.has_value() &&
            (!best.has_value() || IsBetterCandidate(*cand, *best))) {
          best = std::move(cand);
        }
      };

      // Candidate 0: Primary Key (when user-defined PK exists).
      consider(std::nullopt);
      // Candidates 1..N: All secondary and unique indexes on the table.
      for (const IndexCatalogEntry& idx : get.table->indexes) {
        consider(idx);
      }

      if (!best.has_value()) {
        return filter_owner;
      }

      auto index_scan = std::make_unique<LogicalIndexScan>(
          get.table, std::move(best->spec), get.projected_col_indices,
          get.schema);

      std::vector<std::unique_ptr<BoundExpr>> residual;
      for (size_t i = 0; i < conjuncts.size(); ++i) {
        if (!best->consumed[i]) {
          residual.push_back(std::move(conjuncts[i]));
        }
      }

      // If every conjunct was 100% enforced by `IndexScanSpec`, eliminate the
      // redundant `LogicalFilter` node completely.
      if (residual.empty()) {
        return index_scan;
      }

      if (residual.size() == 1) {
        filter_owner->predicate = std::move(residual[0]);
      } else {
        filter_owner->predicate = std::make_unique<BoundBoolExpr>(
            BoolOp::AND, std::move(residual));
      }
      filter_owner->children[0] = std::move(index_scan);
      return filter_owner;
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::INSERT:
      return node;
  }

  return node;
}

std::unique_ptr<LogicalPlanNode> SelectIndexesInPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  return SelectIndexesInSubtree(std::move(plan), nullptr, false);
}

// -----------------------------------------------------------------------------
// Pass 3: Top-Down Column Pruning, Remapping & Exact Covering Flag Computation
// -----------------------------------------------------------------------------
// Collects every `BoundColumnRefExpr::col_idx` referenced in `LogicalProjection`
// and any residual `LogicalFilter` sitting above `LogicalGet` or
// `LogicalIndexScan`, shrinks the scan node to decode only those sorted unique
// columns, and remaps `col_idx` values to `[0 .. k-1]`.
//
// `LogicalUpdate` and `LogicalDelete` intentionally bypass column pruning so
// all `table->columns.size()` columns (including `_rowid`) remain available to
// delete old PK & secondary index keys. Finally, `FinalizeCoveringFlags` sets
// exact `spec.is_covering` on every `LogicalIndexScan` using the final
// `projected_col_indices`.

void PruneColumnsInPlan(LogicalPlanNode* root) {
  if (root == nullptr || root->kind != LogicalPlanKind::PROJECTION ||
      root->children.empty()) {
    return;
  }

  auto& proj = static_cast<LogicalProjection&>(*root);
  std::set<uint32_t> needed_positions;
  for (const auto& expr : proj.expressions) {
    CollectReferencedColumns(expr.get(), &needed_positions);
  }

  LogicalFilter* filter = nullptr;
  LogicalPlanNode* scan_candidate = proj.children[0].get();
  if (scan_candidate->kind == LogicalPlanKind::FILTER) {
    filter = static_cast<LogicalFilter*>(scan_candidate);
    CollectReferencedColumns(filter->predicate.get(), &needed_positions);
    if (filter->children.empty()) {
      return;
    }
    scan_candidate = filter->children[0].get();
  }

  std::vector<uint32_t>* projected_cols = nullptr;
  std::vector<ColumnSchema>* scan_schema = nullptr;
  if (scan_candidate->kind == LogicalPlanKind::GET) {
    auto& get = static_cast<LogicalGet&>(*scan_candidate);
    projected_cols = &get.projected_col_indices;
    scan_schema = &get.schema;
  } else if (scan_candidate->kind == LogicalPlanKind::INDEX_SCAN) {
    auto& idx_scan = static_cast<LogicalIndexScan&>(*scan_candidate);
    projected_cols = &idx_scan.projected_col_indices;
    scan_schema = &idx_scan.schema;
  } else {
    return;
  }

  const size_t prev_width = projected_cols->size();

  // Map each retained 0-based position in the scan's prior output schema to
  // its new compact slot `[0 .. k-1]`. Because `std::set` iterates in
  // ascending order, `projected_col_indices` stays sorted and unique.
  std::vector<uint32_t> old_to_new(prev_width, 0);
  std::vector<uint32_t> new_projected_cols;
  std::vector<ColumnSchema> new_scan_schema;
  new_projected_cols.reserve(needed_positions.size());
  new_scan_schema.reserve(needed_positions.size());

  uint32_t next_slot = 0;
  for (uint32_t old_pos : needed_positions) {
    if (old_pos >= prev_width) {
      continue;
    }
    old_to_new[old_pos] = next_slot++;
    new_projected_cols.push_back((*projected_cols)[old_pos]);
    new_scan_schema.push_back((*scan_schema)[old_pos]);
  }

  *projected_cols = std::move(new_projected_cols);
  *scan_schema = std::move(new_scan_schema);

  if (filter != nullptr) {
    filter->schema = *scan_schema;
    RemapColumnIndices(filter->predicate.get(), old_to_new);
  }

  for (auto& expr : proj.expressions) {
    RemapColumnIndices(expr.get(), old_to_new);
  }
}

void FinalizeCoveringFlags(LogicalPlanNode* node) {
  if (node == nullptr) {
    return;
  }

  for (auto& child : node->children) {
    FinalizeCoveringFlags(child.get());
  }

  if (node->kind == LogicalPlanKind::INDEX_SCAN) {
    auto& scan = static_cast<LogicalIndexScan&>(*node);
    if (scan.table != nullptr) {
      scan.spec.is_covering = ComputeIsCovering(*scan.table, scan.spec,
                                                scan.projected_col_indices);
    }
  }
}

}  // namespace

Result<std::unique_ptr<LogicalPlanNode>> Planner::CreateLogicalPlan(
    const BoundStatement& stmt) {
  switch (stmt.kind) {
    case BoundStmtKind::CREATE_TABLE:
    case BoundStmtKind::DROP_TABLE:
    case BoundStmtKind::CREATE_INDEX:
    case BoundStmtKind::DROP_INDEX:
    case BoundStmtKind::BEGIN:
    case BoundStmtKind::COMMIT:
    case BoundStmtKind::ROLLBACK:
    case BoundStmtKind::EXPLAIN:
    case BoundStmtKind::VACUUM:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreateLogicalPlan: DDL/control statements have no query plan");

    case BoundStmtKind::ANALYZE:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: ANALYZE execution not yet implemented");

    case BoundStmtKind::INSERT: {
      const auto& ins = static_cast<const BoundInsert&>(stmt);
      const uint32_t user_col_count = UserColumnCount(*ins.table);

      std::vector<ColumnSchema> values_schema;
      values_schema.reserve(user_col_count);
      for (uint32_t i = 0; i < user_col_count; ++i) {
        const ColumnDef& col = ins.table->columns[i];
        values_schema.push_back(ColumnSchema{col.name, col.type});
      }

      std::vector<std::vector<std::unique_ptr<BoundExpr>>> values_rows;
      values_rows.reserve(ins.rows.size());
      for (const auto& row : ins.rows) {
        values_rows.push_back(CloneExprList(row));
      }

      auto values_node = std::make_unique<LogicalValues>(
          std::move(values_schema), std::move(values_rows));
      return std::make_unique<LogicalInsert>(
          ins.table, ins.column_indices, std::move(values_node));
    }

    case BoundStmtKind::UPDATE: {
      const auto& upd = static_cast<const BoundUpdate&>(stmt);
      std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(upd.table);

      if (upd.where_expr != nullptr) {
        cur = std::make_unique<LogicalFilter>(upd.where_expr->Clone(),
                                              std::move(cur));
      }

      return std::make_unique<LogicalUpdate>(
          upd.table, CloneUpdateAssignments(upd.assignments), std::move(cur));
    }

    case BoundStmtKind::DELETE: {
      const auto& del = static_cast<const BoundDelete&>(stmt);
      std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(del.table);

      if (del.where_expr != nullptr) {
        cur = std::make_unique<LogicalFilter>(del.where_expr->Clone(),
                                              std::move(cur));
      }

      return std::make_unique<LogicalDelete>(del.table, std::move(cur));
    }

    case BoundStmtKind::SELECT: {
      const auto& sel = static_cast<const BoundSelect&>(stmt);

      // Ruling M3-2 placeholder guard until Task 5 implements M3 joins,
      // aggregation, sorting, distinct, and limit operators in Planner.
      if ((sel.from_ref != nullptr &&
           sel.from_ref->kind != BoundTableRefKind::BASE_TABLE) ||
          sel.is_distinct || !sel.group_by.empty() || !sel.aggregates.empty() ||
          sel.having_expr != nullptr || !sel.order_by.empty() ||
          sel.limit.has_value() || sel.offset.has_value()) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: M3 SELECT relational operators not yet "
            "implemented in Planner");
      }

      std::shared_ptr<const TableCatalogEntry> single_table = sel.table;
      if (single_table == nullptr && sel.from_ref != nullptr &&
          sel.from_ref->kind == BoundTableRefKind::BASE_TABLE) {
        single_table =
            static_cast<const BoundBaseTableRef&>(*sel.from_ref).table;
      }

      // Build leaf source: LogicalGet for table scans, or a 1-row empty
      // LogicalValues for table-less queries (`SELECT 1 + 1`).
      std::unique_ptr<LogicalPlanNode> cur;
      if (single_table != nullptr) {
        const uint32_t user_col_count = UserColumnCount(*single_table);
        std::vector<uint32_t> col_indices;
        std::vector<ColumnSchema> scan_schema;
        col_indices.reserve(user_col_count);
        scan_schema.reserve(user_col_count);
        for (uint32_t i = 0; i < user_col_count; ++i) {
          const ColumnDef& col = single_table->columns[i];
          col_indices.push_back(i);
          scan_schema.push_back(ColumnSchema{col.name, col.type});
        }
        cur = std::make_unique<LogicalGet>(
            single_table, std::move(col_indices), std::move(scan_schema));
      } else {
        std::vector<std::vector<std::unique_ptr<BoundExpr>>> one_empty_row(1);
        cur = std::make_unique<LogicalValues>(
            std::vector<ColumnSchema>{}, std::move(one_empty_row));
      }

      if (sel.where_expr != nullptr) {
        cur = std::make_unique<LogicalFilter>(
            sel.where_expr->Clone(), std::move(cur));
      }

      std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
      std::vector<ColumnSchema> proj_schema;
      proj_exprs.reserve(sel.select_list.size());
      proj_schema.reserve(sel.select_list.size());
      for (const BoundSelectItem& item : sel.select_list) {
        proj_schema.push_back(
            ColumnSchema{item.name, item.expr->return_type});
        proj_exprs.push_back(item.expr->Clone());
      }

      return std::make_unique<LogicalProjection>(
          std::move(proj_exprs), std::move(proj_schema), std::move(cur));
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Planner::CreateLogicalPlan: unknown BoundStmtKind");
}

std::unique_ptr<LogicalPlanNode> Planner::OptimizeLogicalPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }

  // 1. Fold constant expressions first so folded literals (`id = 1 + 2` ->
  //    `id = 3`) participate in index matching and drop false column refs.
  FoldConstantsInPlan(plan.get());

  // 2. Select index access paths while `LogicalGet` still exposes full table
  //    column indices (`col_idx` -> `TableCatalogEntry::columns` is direct).
  plan = SelectIndexesInPlan(std::move(plan));

  // 3. Prune unused scan columns under `LogicalProjection` (while keeping full
  //    rows under `LogicalUpdate`/`LogicalDelete`) and compute `is_covering`.
  PruneColumnsInPlan(plan.get());
  FinalizeCoveringFlags(plan.get());

  return plan;
}

Result<std::unique_ptr<PhysicalPlanNode>> Planner::CreatePhysicalPlan(
    const LogicalPlanNode& logical) {
  switch (logical.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(logical);
      return std::make_unique<PhysicalSeqScanNode>(
          get.table, get.projected_col_indices, get.schema);
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(logical);
      return std::make_unique<PhysicalIndexScanNode>(
          scan.table, scan.spec, scan.projected_col_indices, scan.schema);
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(logical);
      std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
      cloned_rows.reserve(vals.rows.size());
      for (const auto& row : vals.rows) {
        cloned_rows.push_back(CloneExprList(row));
      }
      return std::make_unique<PhysicalValuesNode>(
          vals.schema, std::move(cloned_rows));
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(logical);
      if (filter.children.size() != 1 || filter.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalFilter expected 1 child");
      }
      auto child = CreatePhysicalPlan(*filter.children[0]);
      if (!child.ok()) {
        return child.status();
      }
      return std::make_unique<PhysicalFilterNode>(
          filter.predicate ? filter.predicate->Clone() : nullptr,
          filter.schema, std::move(child.value()));
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      if (proj.children.size() != 1 || proj.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalProjection expected 1 child");
      }
      auto child = CreatePhysicalPlan(*proj.children[0]);
      if (!child.ok()) {
        return child.status();
      }
      return std::make_unique<PhysicalProjectionNode>(
          CloneExprList(proj.expressions), proj.schema,
          std::move(child.value()));
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(logical);
      if (ins.children.size() != 1 || ins.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalInsert expected 1 child");
      }
      auto child = CreatePhysicalPlan(*ins.children[0]);
      if (!child.ok()) {
        return child.status();
      }
      return std::make_unique<PhysicalInsertNode>(
          ins.table, ins.column_indices, std::move(child.value()));
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      if (upd.children.size() != 1 || upd.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalUpdate expected 1 child");
      }
      auto child = CreatePhysicalPlan(*upd.children[0]);
      if (!child.ok()) {
        return child.status();
      }
      return std::make_unique<PhysicalUpdateNode>(
          upd.table, CloneUpdateAssignments(upd.assignments),
          std::move(child.value()));
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      if (del.children.size() != 1 || del.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalDelete expected 1 child");
      }
      auto child = CreatePhysicalPlan(*del.children[0]);
      if (!child.ok()) {
        return child.status();
      }
      return std::make_unique<PhysicalDeleteNode>(
          del.table, std::move(child.value()));
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
}

}  // namespace rocksql
