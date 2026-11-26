// =============================================================================
// planner/planner.cpp — Logical Plan Creation, RBO Passes & Physical Lowering
// =============================================================================

#include "planner/planner.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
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
      return false;
  }
  return false;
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

    default:
      return nullptr;
  }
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

  const Value& lval = static_cast<const BoundConstantExpr&>(*bin.left).value;
  const Value& rval = static_cast<const BoundConstantExpr&>(*bin.right).value;

  // SQL NULL propagation applies across all arithmetic and comparison ops
  // (including `1 / NULL -> NULL`).
  if (lval.IsNull() || rval.IsNull()) {
    return std::make_unique<BoundConstantExpr>(Value::Null(bin.return_type));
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
    case LogicalPlanKind::INSERT:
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
  }
}

// -----------------------------------------------------------------------------
// Pass 2: Top-Down Column Pruning & Index Remapping
// -----------------------------------------------------------------------------
// Collects every `BoundColumnRefExpr::col_idx` referenced in `LogicalProjection`
// and any `LogicalFilter` sitting above `LogicalGet`, shrinks `LogicalGet` to
// decode only those sorted unique columns, and remaps all `col_idx` values in
// `LogicalFilter` and `LogicalProjection` to the compact `[0 .. k-1]` layout
// of the pruned scan output.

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
  }
}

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

  if (scan_candidate->kind != LogicalPlanKind::GET) {
    return;
  }

  auto& get = static_cast<LogicalGet&>(*scan_candidate);
  const size_t prev_width = get.projected_col_indices.size();

  // Map each retained 0-based position in `get`'s prior output schema to its
  // new compact slot `[0 .. k-1]`. Because `std::set` iterates in ascending
  // order, `projected_col_indices` stays sorted and unique.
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
    new_projected_cols.push_back(get.projected_col_indices[old_pos]);
    new_scan_schema.push_back(get.schema[old_pos]);
  }

  get.projected_col_indices = std::move(new_projected_cols);
  get.schema = std::move(new_scan_schema);

  if (filter != nullptr) {
    filter->schema = get.schema;
    RemapColumnIndices(filter->predicate.get(), old_to_new);
  }

  for (auto& expr : proj.expressions) {
    RemapColumnIndices(expr.get(), old_to_new);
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

    case BoundStmtKind::UPDATE:
    case BoundStmtKind::DELETE:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "Planner::CreateLogicalPlan: UPDATE/DELETE planning not yet implemented");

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

    case BoundStmtKind::SELECT: {
      const auto& sel = static_cast<const BoundSelect&>(stmt);

      // Build leaf source: LogicalGet for table scans, or a 1-row empty
      // LogicalValues for table-less queries (`SELECT 1 + 1`).
      std::unique_ptr<LogicalPlanNode> cur;
      if (sel.table != nullptr) {
        const uint32_t user_col_count = UserColumnCount(*sel.table);
        std::vector<uint32_t> col_indices;
        std::vector<ColumnSchema> scan_schema;
        col_indices.reserve(user_col_count);
        scan_schema.reserve(user_col_count);
        for (uint32_t i = 0; i < user_col_count; ++i) {
          const ColumnDef& col = sel.table->columns[i];
          col_indices.push_back(i);
          scan_schema.push_back(ColumnSchema{col.name, col.type});
        }
        cur = std::make_unique<LogicalGet>(
            sel.table, std::move(col_indices), std::move(scan_schema));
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

  // Run constant folding first so folded constant subtrees don't falsely
  // retain otherwise unused columns (and so expressions simplify uniformly).
  FoldConstantsInPlan(plan.get());
  PruneColumnsInPlan(plan.get());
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
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
}

}  // namespace rocksql
