// =============================================================================
// binder/bind_select.cpp — SELECT Phases, UNION/VALUES, Grouping & LIMIT
// =============================================================================
//
// Implements:
//   - Expression inspection helpers (`ContainsAggregate`, `ContainsWindow`,
//     `ContainsVolatileSelect`).
//   - Grouping completeness validation, `GROUPING SETS`/`ROLLUP`/`CUBE`
//     expansion, `HAVING`, `ORDER BY`, and constant `LIMIT`/`OFFSET` binding.
//   - `UNION` / `VALUES` / `SelectStmt` clause pipeline (`BindSelectNode`,
//     `BindSelect`, `InferOutputColumnName`).
// =============================================================================

#include "binder/binder_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/types/timezone.hpp"

namespace rocksql::binder_detail {
namespace {

bool ContainsAggregate(const BoundExpr* expr) noexcept {
  return expr != nullptr && AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::AGGREGATE;
         });
}

bool ContainsWindow(const BoundExpr* expr) noexcept {
  return expr != nullptr && AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::WINDOW;
         });
}

// Returns true when a `LIMIT` / `OFFSET` expression illegally references local
// `FROM` columns, enclosing outer columns, or a correlated subquery.
// Uncorrelated scalar subqueries (e.g. `LIMIT (SELECT MAX(n) FROM cfg)`) are
// permitted because they evaluate once independently of input rows.
bool ContainsDisallowedLimitVar(const BoundExpr* expr) noexcept {
  return expr != nullptr && AnyBoundExpr(*expr, [](const BoundExpr& node) {
           if (node.kind == BoundExprKind::COLUMN_REF ||
               node.kind == BoundExprKind::OUTER_COLUMN_REF) {
             return true;
           }
           if (node.kind == BoundExprKind::SUBQUERY) {
             return static_cast<const BoundSubqueryExpr&>(node).is_correlated;
           }
           return false;
         });
}

bool ContainsParam(const BoundExpr* expr) noexcept {
  return expr != nullptr && AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::PARAM;
         });
}

// Returns true if `root` (or any nested subquery inside `root`) invokes a
// `FunctionVolatility::VOLATILE` scalar function such as `nextval()`,
// `random()`, `clock_timestamp()`, or `gen_random_uuid()`.
bool ContainsVolatileExpr(const BoundExpr& root) {
  return AnyBoundExpr(root, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      return sub.subquery != nullptr && ContainsVolatileSelect(*sub.subquery);
    }
    return false;
  });
}

// -----------------------------------------------------------------------------
// Grouping Completeness, Constant LIMIT/OFFSET & Alias Lookup Helpers
// -----------------------------------------------------------------------------

Status ValidateGroupedExpr(
    const BoundExpr* expr,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by);

Status ValidateGroupedSubquerySelect(
    const BoundSelect& sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  Status st = Status::Ok();
  VisitBoundSelectAtDepth(
      sel, target_depth,
      [&](const BoundExpr& expr, uint32_t cur_depth) -> bool {
        VisitBoundExpr(expr, [&](const BoundExpr& node) -> bool {
          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
            if (oref.outer_depth == cur_depth) {
              const BoundColumnRefExpr as_local(oref.binding, oref.return_type,
                                                oref.col_name);
              st = ValidateGroupedExpr(&as_local, group_by);
            }
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
            if (sub.subquery != nullptr) {
              st = ValidateGroupedSubquerySelect(*sub.subquery, cur_depth + 1,
                                                 group_by);
            }
          }
          return st.ok();
        });
        return st.ok();
      });
  return st;
}

// Validates that every non-aggregated sub-expression in `expr` appears
// structurally in `group_by` (checked via `BoundExprEquals`) rather than
// referencing an ungrouped `BoundColumnRefExpr`. For nested `BoundSubqueryExpr`,
// validates `test_expr` normally and checks any `BoundOuterColRefExpr` whose
// `outer_depth == target_depth` against `group_by`.
Status ValidateGroupedExpr(
    const BoundExpr* expr,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  if (expr == nullptr || expr->kind == BoundExprKind::AGGREGATE ||
      expr->kind == BoundExprKind::GROUPING_FUNC) {
    return Status::Ok();
  }

  for (const auto& gb : group_by) {
    if (gb != nullptr && BoundExprEquals(*expr, *gb)) {
      return Status::Ok();
    }
  }

  if (expr->kind == BoundExprKind::COLUMN_REF) {
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
    return Status::Error(
        SqlState::GROUPING_ERROR,
        "column \"" + ref.col_name +
            "\" must appear in the GROUP BY clause or be used in an "
            "aggregate function");
  }

  Status st = Status::Ok();
  ForEachChildExpr(*expr, [&](const BoundExpr& child) -> bool {
    st = ValidateGroupedExpr(&child, group_by);
    return st.ok();
  });
  if (!st.ok()) {
    return st;
  }

  if (expr->kind == BoundExprKind::SUBQUERY) {
    const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
    if (sub.subquery != nullptr) {
      return ValidateGroupedSubquerySelect(*sub.subquery, /*target_depth=*/1,
                                           group_by);
    }
  }

  return Status::Ok();
}

// Evaluates a constant integer `BoundExpr` for `LIMIT` / `OFFSET`, returning
// `std::nullopt` for SQL `NULL` (`LIMIT ALL` / `LIMIT NULL` / `OFFSET NULL`).
Result<std::optional<Value>> EvalConstantLimitExpr(const BoundExpr& expr) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
      return static_cast<const BoundConstantExpr&>(expr).value;

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      auto v_res = EvalConstantLimitExpr(*u.arg);
      if (!v_res.ok()) {
        return v_res.status();
      }
      if (!v_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      const Value& v = *v_res.value();
      if (v.IsNull()) {
        return Value::Null(u.return_type);
      }
      if (u.op == UnaryOp::PLUS) {
        return v;
      }
      if (v.Type().id == TypeId::INT4) {
        const int32_t x = v.GetInt4();
        if (x == std::numeric_limits<int32_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(-x);
      }
      if (v.Type().id == TypeId::INT8) {
        const int64_t x = v.GetInt8();
        if (x == std::numeric_limits<int64_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Value::MakeInt8(-x);
      }
      return std::optional<Value>{std::nullopt};
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      auto l_res = EvalConstantLimitExpr(*b.left);
      if (!l_res.ok()) {
        return l_res.status();
      }
      auto r_res = EvalConstantLimitExpr(*b.right);
      if (!r_res.ok()) {
        return r_res.status();
      }
      if (!l_res.value().has_value() || !r_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      const Value& lv = *l_res.value();
      const Value& rv = *r_res.value();
      if (lv.IsNull() || rv.IsNull()) {
        return Value::Null(b.return_type);
      }
      if (b.return_type.id != TypeId::INT4 &&
          b.return_type.id != TypeId::INT8) {
        return std::optional<Value>{std::nullopt};
      }
      const int64_t l =
          (lv.Type().id == TypeId::INT4) ? lv.GetInt4() : lv.GetInt8();
      const int64_t r =
          (rv.Type().id == TypeId::INT4) ? rv.GetInt4() : rv.GetInt8();
      int64_t res = 0;
      switch (b.op) {
        case BinaryOp::ADD:
          if (__builtin_add_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::SUB:
          if (__builtin_sub_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::MUL:
          if (__builtin_mul_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::DIV:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero");
          }
          if (l == std::numeric_limits<int64_t>::min() && r == -1) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          res = l / r;
          break;
        case BinaryOp::MOD:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero");
          }
          res = (l == std::numeric_limits<int64_t>::min() && r == -1) ? 0
                                                                      : (l % r);
          break;
        default:
          return std::optional<Value>{std::nullopt};
      }
      if (b.return_type.id == TypeId::INT4) {
        if (res < std::numeric_limits<int32_t>::min() ||
            res > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(res));
      }
      return Value::MakeInt8(res);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      auto v_res = EvalConstantLimitExpr(*c.arg);
      if (!v_res.ok()) {
        return v_res.status();
      }
      if (!v_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      auto cast_res = v_res.value()->CastTo(c.return_type);
      if (!cast_res.ok()) {
        return cast_res.status();
      }
      return cast_res.value();
    }

    default:
      return std::optional<Value>{std::nullopt};
  }
}

// Binds an optional `LIMIT` or `OFFSET` clause into an `INT8`-typed `BoundExpr`
// (or `nullptr` when omitted / folded from `LIMIT ALL` / `NULL`).
//
// Rules:
//   - Parameters (`$1`) receive `LogicalType{TypeId::INT8}` as their expected
//     type hint so prepared statements infer `INT8` automatically.
//   - Local columns, outer column references, aggregates, and correlated
//     subqueries are rejected at bind time.
//   - Compile-time constant expressions are eagerly folded and validated here
//     so `LIMIT -1` / `OFFSET -5` still fail fast during `Binder::Bind`, while
//     `LIMIT NULL` / `OFFSET NULL` normalize to `nullptr`.
//   - Dynamic integer expressions (parameters, `COALESCE($1, 2)`, uncorrelated
//     scalar subqueries, etc.) are coerced to `INT8` and evaluated once at
//     pipeline startup.
Result<std::unique_ptr<BoundExpr>> BindLimitOrOffset(
    const ast::Expr* expr, const BindContext& base_ctx,
    std::string_view clause_name) {
  if (expr == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }

  BindContext lim_ctx = base_ctx;
  lim_ctx.allow_aggregates = false;
  lim_ctx.inside_aggregate = false;
  lim_ctx.collected_aggs = nullptr;

  auto bound_res = BindExpr(*expr, lim_ctx, LogicalType{TypeId::INT8});
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  std::unique_ptr<BoundExpr> bound_expr = std::move(bound_res.value());

  if (ContainsDisallowedLimitVar(bound_expr.get())) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: non-constant " + std::string(clause_name));
  }

  const TypeId tid = bound_expr->return_type.id;
  if (tid != TypeId::INT4 && tid != TypeId::INT8 && tid != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of " + std::string(clause_name) +
                             " must be type bigint, not type " +
                             bound_expr->return_type.Name());
  }

  // Eagerly evaluate pure compile-time constant arithmetic/casts so invalid
  // literals (`LIMIT -1`, `LIMIT 1 / 0`) fail at bind time and `LIMIT 2 + 3`
  // normalizes to a single `INT8` constant node.
  if (!ContainsParam(bound_expr.get())) {
    auto val_res = EvalConstantLimitExpr(*bound_expr);
    if (!val_res.ok()) {
      return val_res.status();
    }
    if (val_res.value().has_value()) {
      const Value& v = *val_res.value();
      if (v.IsNull()) {
        return std::unique_ptr<BoundExpr>{nullptr};
      }

      const int64_t n = (v.Type().id == TypeId::INT4)
                            ? static_cast<int64_t>(v.GetInt4())
                            : v.GetInt8();
      if (n < 0) {
        return Status::Error(
            SqlState::NUMERIC_OUT_OF_RANGE,
            std::string(clause_name) + " must not be negative");
      }

      return std::make_unique<BoundConstantExpr>(Value::MakeInt8(n));
    }
  }

  return EnsureCast(std::move(bound_expr), LogicalType{TypeId::INT8});
}

// Looks up a unique `select_list` expression matching `alias_name` (excluding
// synthetic `"?column?"` names). Returns `nullptr` if absent, or `42702`
// (`AMBIGUOUS_COLUMN`) if multiple distinct expressions share the same name.
Result<const BoundExpr*> FindUniqueSelectAliasExpr(
    const std::vector<BoundSelectItem>& select_list,
    std::string_view alias_name, std::string_view clause_name) {
  std::optional<size_t> alias_match;
  for (size_t i = 0; i < select_list.size(); ++i) {
    if (select_list[i].name != "?column?" &&
        select_list[i].name == alias_name) {
      if (alias_match.has_value() &&
          !BoundExprEquals(*select_list[*alias_match].expr,
                           *select_list[i].expr)) {
        return Status::Error(SqlState::AMBIGUOUS_COLUMN,
                             std::string(clause_name) + " \"" +
                                 std::string(alias_name) + "\" is ambiguous");
      }
      alias_match = i;
    }
  }
  return alias_match.has_value() ? select_list[*alias_match].expr.get()
                                 : nullptr;
}

Result<std::unique_ptr<BoundSelect>> BindUnionSelect(
    const ast::SelectStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, const CteScope* local_cte_scope,
    const BindContext* parent_ctx, const BindContext& ctx,
    std::unique_ptr<BoundSelect> bound,
    std::span<const LogicalType> fallback_col_types,
    ViewExpandState* view_state) {
  if (stmt.set_left == nullptr || stmt.set_right == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: UNION SelectStmt missing left or right");
  }

  auto left_res =
      BindSelectNode(*stmt.set_left, catalog, params, local_cte_scope,
                     parent_ctx, fallback_col_types, view_state);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res =
      BindSelectNode(*stmt.set_right, catalog, params, local_cte_scope,
                     parent_ctx, fallback_col_types, view_state);
  if (!right_res.ok()) {
    return right_res.status();
  }

  bound->set_op = stmt.set_op;
  bound->set_left = std::move(left_res.value());
  bound->set_right = std::move(right_res.value());
  bound->output_table_index = AllocateTableIndex();

  const size_t ncols = bound->set_left->select_list.size();
  if (bound->set_right->select_list.size() != ncols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "each UNION query must have the same number of columns");
  }

  bound->select_list.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    const LogicalType lt = bound->set_left->select_list[i].expr->return_type;
    const LogicalType rt = bound->set_right->select_list[i].expr->return_type;
    LogicalType common{TypeId::SQL_NULL};
    if (lt.id == TypeId::SQL_NULL && rt.id == TypeId::SQL_NULL) {
      common = (i < fallback_col_types.size() &&
                fallback_col_types[i].id != TypeId::SQL_NULL)
                   ? fallback_col_types[i]
                   : LogicalType{TypeId::TEXT};
    } else if (lt.id == TypeId::SQL_NULL) {
      common = rt;
    } else if (rt.id == TypeId::SQL_NULL) {
      common = lt;
    } else if (lt == rt) {
      common = lt;
    } else {
      common = CommonSuperType(lt, rt);
      if (common.id == TypeId::INVALID) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "UNION types " + lt.Name() + " and " + rt.Name() +
                                 " cannot be matched");
      }
    }

    // Propagate the resolved UNION column type down into uncast/unhinted
    // `$1..$n` parameter expressions on either side so fixed-point binding
    // converges without leaving `SQL_NULL` parameters (`42P18`).
    if (common.id != TypeId::SQL_NULL) {
      PropagateParamType(bound->set_left->select_list[i].expr.get(), common,
                         params, /*allow_widen=*/true);
      PropagateParamType(bound->set_right->select_list[i].expr.get(), common,
                         params, /*allow_widen=*/true);
    }

    // Non-ALL set operations (`UNION`, `INTERSECT`, `EXCEPT`) require equality/
    // hashing semantics on every output column (matching PostgreSQL `42883`).
    if (stmt.set_op != ast::SetOpKind::UNION_ALL &&
        common.id != TypeId::SQL_NULL && !common.IsHashable()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "could not identify an equality operator for type " + common.Name());
    }

    const uint32_t col_slot = static_cast<uint32_t>(i);
    const std::string& col_name = bound->set_left->select_list[i].name;
    bound->select_list.push_back(BoundSelectItem{
        col_name,
        std::make_unique<BoundColumnRefExpr>(
            ColumnBinding{bound->output_table_index, col_slot}, common,
            col_name),
    });
  }

  if (Status st = BindSetOrderAndLimit(stmt, ctx, bound.get()); !st.ok()) {
    return st;
  }
  if (!stmt.locking_clauses.empty()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "FOR UPDATE/SHARE is not allowed with UNION");
  }
  return bound;
}

Result<std::unique_ptr<BoundSelect>> BindValuesSelect(
    const ast::SelectStmt& stmt, ParamBindState* params, const BindContext& ctx,
    std::unique_ptr<BoundSelect> bound,
    std::span<const LogicalType> fallback_col_types) {
  const size_t ncols = stmt.values_rows[0].size();
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> bound_rows;
  std::vector<std::vector<const ast::Expr*>> ast_cols(ncols);
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> col_exprs(ncols);

  for (const auto& row : stmt.values_rows) {
    if (row.size() != ncols) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "VALUES lists must all be the same length");
    }
    for (size_t c = 0; c < ncols; ++c) {
      const LogicalType expected = (c < fallback_col_types.size())
                                       ? fallback_col_types[c]
                                       : LogicalType{TypeId::SQL_NULL};
      auto cell_res = BindExpr(*row[c], ctx, expected);
      if (!cell_res.ok()) {
        return cell_res.status();
      }
      col_exprs[c].push_back(std::move(cell_res.value()));
      ast_cols[c].push_back(row[c].get());
    }
  }

  std::vector<LogicalType> col_types(ncols, LogicalType{TypeId::TEXT});
  for (size_t c = 0; c < ncols; ++c) {
    const LogicalType fallback = (c < fallback_col_types.size())
                                     ? fallback_col_types[c]
                                     : LogicalType{TypeId::SQL_NULL};
    auto common_res = ResolveCommonBranchType(&col_exprs[c], ast_cols[c],
                                              "VALUES", params, fallback);
    if (!common_res.ok()) {
      return common_res.status();
    }
    col_types[c] = (common_res.value().id == TypeId::SQL_NULL)
                       ? LogicalType{TypeId::TEXT}
                       : common_res.value();
    for (auto& ce : col_exprs[c]) {
      PropagateParamType(ce.get(), col_types[c], params, /*allow_widen=*/false);
      ce = EnsureCast(std::move(ce), col_types[c]);
    }
  }

  bound_rows.resize(stmt.values_rows.size());
  for (size_t r = 0; r < stmt.values_rows.size(); ++r) {
    bound_rows[r].reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) {
      bound_rows[r].push_back(std::move(col_exprs[c][r]));
    }
  }
  bound->values_rows = std::move(bound_rows);
  bound->output_table_index = AllocateTableIndex();

  bound->select_list.reserve(ncols);
  for (size_t c = 0; c < ncols; ++c) {
    const uint32_t col_slot = static_cast<uint32_t>(c);
    const std::string col_name = "column" + std::to_string(c + 1);
    bound->select_list.push_back(BoundSelectItem{
        col_name,
        std::make_unique<BoundColumnRefExpr>(
            ColumnBinding{bound->output_table_index, col_slot}, col_types[c],
            col_name),
    });
  }

  if (Status st = BindSetOrderAndLimit(stmt, ctx, bound.get()); !st.ok()) {
    return st;
  }
  if (!stmt.locking_clauses.empty()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "FOR UPDATE/SHARE is not allowed with VALUES");
  }
  return bound;
}

Status BindSelectFromClause(const ast::SelectStmt& stmt,
                            const CatalogView& catalog, ParamBindState* params,
                            const CteScope& local_cte_scope,
                            const BindContext* parent_ctx, BindContext* ctx,
                            BoundSelect* bound, ViewExpandState* view_state) {
  if (stmt.from_expr != nullptr) {
    auto from_res = BindTableExpr(
        *stmt.from_expr, catalog, params, &local_cte_scope, parent_ctx, ctx,
        /*lateral_ctx=*/nullptr,
        /*forbidden_lateral_ctx=*/nullptr, view_state);
    if (!from_res.ok()) {
      return from_res.status();
    }
    bound->from_ref = std::move(from_res.value());
    if (bound->from_ref->kind == BoundTableRefKind::BASE_TABLE) {
      bound->table =
          static_cast<const BoundBaseTableRef&>(*bound->from_ref).table;
    }
    return Status::Ok();
  }

  if (stmt.from_table.has_value()) {
    // Fallback for any AST constructed programmatically with `from_table` only.
    if (stmt.from_table->schema_name.empty()) {
      const auto it = local_cte_scope.entries.find(stmt.from_table->table_name);
      if (it != local_cte_scope.entries.end()) {
        auto cte_ref_res = BindCteReference(
            it->second, stmt.from_table->table_name, stmt.from_table->alias,
            catalog, params, parent_ctx, ctx, view_state);
        if (!cte_ref_res.ok()) {
          return cte_ref_res.status();
        }
        bound->from_ref = std::move(cte_ref_res.value());
      }
    }

    if (bound->from_ref == nullptr) {
      std::shared_ptr<const TableCatalogEntry> tbl;
      auto tbl_ref_res = BindCatalogOrVirtualTable(*stmt.from_table, catalog,
                                                   ctx, &tbl, view_state);
      if (!tbl_ref_res.ok()) {
        return tbl_ref_res.status();
      }
      bound->table = std::move(tbl);
      bound->from_ref = std::move(tbl_ref_res.value());
    }
  }
  return Status::Ok();
}

Status BindSelectTargets(const std::vector<ast::TargetEntry>& targets,
                         const BindContext& ctx, BoundSelect* bound,
                         std::vector<bool>* select_has_explicit_alias,
                         std::span<const LogicalType> fallback_col_types = {}) {
  bool seen_star = false;
  for (size_t idx = 0; idx < targets.size(); ++idx) {
    const ast::TargetEntry& target = targets[idx];
    auto expanded =
        TryExpandStarTarget(target, ctx, /*allow_no_tables=*/false,
                            &bound->select_list, select_has_explicit_alias);
    if (!expanded.ok()) {
      return expanded.status();
    }
    if (expanded.value()) {
      seen_star = true;
      continue;
    }

    const LogicalType expected_type =
        (!seen_star && targets.size() == fallback_col_types.size())
            ? fallback_col_types[idx]
            : LogicalType{TypeId::SQL_NULL};
    auto bound_expr = BindExpr(*target.expr, ctx, expected_type);
    if (!bound_expr.ok()) {
      return bound_expr.status();
    }

    bound->select_list.push_back(BoundSelectItem{
        InferOutputColumnName(target),
        std::move(bound_expr.value()),
    });
    select_has_explicit_alias->push_back(!target.alias.empty());
  }
  return Status::Ok();
}

constexpr size_t kMaxExpandedGroupingSets = 4096;

// Binds one `GROUP BY` expression, resolving PostgreSQL integer ordinals
// (`1..select_list.size()`) and fallback SELECT output aliases cleanly.
Result<std::unique_ptr<BoundExpr>> BindSingleGroupByExpr(
    const ast::Expr& gb_ast, const BindContext& ctx, const BoundSelect& bound) {
  if (gb_ast.kind == ast::ExprKind::LITERAL) {
    const Value& lit_val = static_cast<const ast::LiteralExpr&>(gb_ast).value;
    if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                              lit_val.Type().id == TypeId::INT8)) {
      const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                              ? static_cast<int64_t>(lit_val.GetInt4())
                              : lit_val.GetInt8();
      if (pos < 1 || static_cast<size_t>(pos) > bound.select_list.size()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "GROUP BY position " + std::to_string(pos) +
                                 " is not in select list");
      }
      const BoundExpr* target_expr =
          bound.select_list[static_cast<size_t>(pos - 1)].expr.get();
      if (ContainsAggregate(target_expr)) {
        return Status::Error(SqlState::GROUPING_ERROR,
                             "aggregate functions are not allowed in GROUP BY");
      }
      if (ContainsWindow(target_expr)) {
        return Status::Error(SqlState::WINDOWING_ERROR,
                             "window functions are not allowed in GROUP BY");
      }
      return target_expr->Clone();
    }
  }

  auto gb_res = BindExpr(gb_ast, ctx);
  if (!gb_res.ok() &&
      gb_res.status().sql_state() == SqlState::UNDEFINED_COLUMN &&
      gb_ast.kind == ast::ExprKind::COLUMN_REF) {
    const auto& cr = static_cast<const ast::ColumnRefExpr&>(gb_ast);
    if (cr.schema_name.empty() && cr.table_name.empty()) {
      auto alias_res = FindUniqueSelectAliasExpr(bound.select_list,
                                                 cr.column_name, "GROUP BY");
      if (!alias_res.ok()) {
        return alias_res.status();
      }
      if (alias_res.value() != nullptr) {
        if (ContainsAggregate(alias_res.value())) {
          return Status::Error(
              SqlState::GROUPING_ERROR,
              "aggregate functions are not allowed in GROUP BY");
        }
        if (ContainsWindow(alias_res.value())) {
          return Status::Error(SqlState::WINDOWING_ERROR,
                               "window functions are not allowed in GROUP BY");
        }
        return alias_res.value()->Clone();
      }
    }
  }
  return gb_res;
}

// Interns a bound grouping expression into `bound->group_by` (deduplicating via
// `BoundExprEquals`) and returns its 0-based slot index.
size_t InternGroupByExpr(std::unique_ptr<BoundExpr> expr, BoundSelect* bound) {
  for (size_t i = 0; i < bound->group_by.size(); ++i) {
    if (bound->group_by[i] != nullptr &&
        BoundExprEquals(*bound->group_by[i], *expr)) {
      return i;
    }
  }
  const size_t idx = bound->group_by.size();
  bound->group_by.push_back(std::move(expr));
  return idx;
}

// Computes the sorted, deduplicated union of two grouping-set index vectors.
std::vector<size_t> UnionGroupingIndexSets(const std::vector<size_t>& a,
                                           const std::vector<size_t>& b) {
  std::vector<size_t> out;
  out.reserve(a.size() + b.size());
  out.insert(out.end(), a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// Cartesian product of two lists of expanded grouping sets with strict
// `kMaxExpandedGroupingSets` (4096) overflow protection (`54000`).
Result<std::vector<std::vector<size_t>>> CartesianProductGroupingSets(
    const std::vector<std::vector<size_t>>& lhs,
    const std::vector<std::vector<size_t>>& rhs) {
  if (!lhs.empty() && rhs.size() > kMaxExpandedGroupingSets / lhs.size()) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "number of grouping sets exceeds maximum (4096)");
  }

  std::vector<std::vector<size_t>> out;
  out.reserve(lhs.size() * rhs.size());
  for (const auto& a : lhs) {
    for (const auto& b : rhs) {
      out.push_back(UnionGroupingIndexSets(a, b));
    }
  }
  return out;
}

// Recursively expands one `ast::GroupingSetItem` into a list of canonical
// grouping-set index vectors referencing `bound->group_by`.
Result<std::vector<std::vector<size_t>>> ExpandGroupingSetItem(
    const ast::GroupingSetItem& item, const BindContext& ctx,
    BoundSelect* bound) {
  switch (item.kind) {
    case ast::GroupingSetKind::EMPTY:
      return std::vector<std::vector<size_t>>{{}};

    case ast::GroupingSetKind::SIMPLE: {
      std::vector<size_t> set;
      set.reserve(item.exprs.size());
      for (const auto& expr_ast : item.exprs) {
        auto gb_res = BindSingleGroupByExpr(*expr_ast, ctx, *bound);
        if (!gb_res.ok()) {
          return gb_res.status();
        }
        set.push_back(InternGroupByExpr(std::move(gb_res.value()), bound));
      }
      std::sort(set.begin(), set.end());
      set.erase(std::unique(set.begin(), set.end()), set.end());
      return std::vector<std::vector<size_t>>{std::move(set)};
    }

    case ast::GroupingSetKind::ROLLUP: {
      // `ROLLUP(c_0, ..., c_{k-1})` produces `k + 1` prefix unions from
      // `c_0 ∪ ... ∪ c_{k-1}` down to `{}`.
      std::vector<std::vector<std::vector<size_t>>> child_expansions;
      child_expansions.reserve(item.children.size());
      for (const ast::GroupingSetItem& child : item.children) {
        auto c_res = ExpandGroupingSetItem(child, ctx, bound);
        if (!c_res.ok()) {
          return c_res.status();
        }
        child_expansions.push_back(std::move(c_res.value()));
      }

      // Build cumulative prefix products: `prefixes[p]` = product of `0..p-1`.
      std::vector<std::vector<std::vector<size_t>>> prefixes;
      prefixes.reserve(child_expansions.size() + 1);
      prefixes.push_back(std::vector<std::vector<size_t>>{{}});
      for (const auto& c_exp : child_expansions) {
        auto prod_res = CartesianProductGroupingSets(prefixes.back(), c_exp);
        if (!prod_res.ok()) {
          return prod_res.status();
        }
        prefixes.push_back(std::move(prod_res.value()));
      }

      std::vector<std::vector<size_t>> out;
      for (size_t p = prefixes.size(); p > 0; --p) {
        if (out.size() + prefixes[p - 1].size() > kMaxExpandedGroupingSets) {
          return Status::Error(
              SqlState::PROGRAM_LIMIT_EXCEEDED,
              "number of grouping sets exceeds maximum (4096)");
        }
        for (auto& s : prefixes[p - 1]) {
          out.push_back(std::move(s));
        }
      }
      return out;
    }

    case ast::GroupingSetKind::CUBE: {
      // `CUBE(c_0, ..., c_{k-1})` produces the Cartesian product of
      // `(c_i, {})` for each element `c_i` (`2^k` subsets).
      if (item.children.size() > 12) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "number of grouping sets exceeds maximum (4096)");
      }
      std::vector<std::vector<size_t>> out{{}};
      for (const ast::GroupingSetItem& child : item.children) {
        auto c_res = ExpandGroupingSetItem(child, ctx, bound);
        if (!c_res.ok()) {
          return c_res.status();
        }
        std::vector<std::vector<size_t>> with_empty = std::move(c_res.value());
        with_empty.emplace_back();
        auto prod_res = CartesianProductGroupingSets(out, with_empty);
        if (!prod_res.ok()) {
          return prod_res.status();
        }
        out = std::move(prod_res.value());
      }
      return out;
    }

    case ast::GroupingSetKind::SETS: {
      std::vector<std::vector<size_t>> out;
      for (const ast::GroupingSetItem& child : item.children) {
        auto c_res = ExpandGroupingSetItem(child, ctx, bound);
        if (!c_res.ok()) {
          return c_res.status();
        }
        if (out.size() + c_res.value().size() > kMaxExpandedGroupingSets) {
          return Status::Error(
              SqlState::PROGRAM_LIMIT_EXCEEDED,
              "number of grouping sets exceeds maximum (4096)");
        }
        for (auto& s : c_res.value()) {
          out.push_back(std::move(s));
        }
      }
      return out;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown GroupingSetKind");
}

Status BindGroupByClause(const ast::SelectStmt& stmt, const BindContext& ctx,
                         BoundSelect* bound) {
  if (!stmt.grouping_sets.empty()) {
    std::vector<std::vector<size_t>> expanded{{}};
    for (const ast::GroupingSetItem& item : stmt.grouping_sets) {
      auto item_res = ExpandGroupingSetItem(item, ctx, bound);
      if (!item_res.ok()) {
        return item_res.status();
      }
      auto prod_res = CartesianProductGroupingSets(expanded, item_res.value());
      if (!prod_res.ok()) {
        return prod_res.status();
      }
      expanded = std::move(prod_res.value());
    }

    if (stmt.group_by_distinct) {
      std::vector<std::vector<size_t>> deduped;
      deduped.reserve(expanded.size());
      for (auto& s : expanded) {
        bool seen = false;
        for (const auto& existing : deduped) {
          if (existing == s) {
            seen = true;
            break;
          }
        }
        if (!seen) {
          deduped.push_back(std::move(s));
        }
      }
      expanded = std::move(deduped);
    }

    bound->grouping_sets = std::move(expanded);
    for (const auto& gb : bound->group_by) {
      if (gb->return_type.id != TypeId::SQL_NULL &&
          !gb->return_type.IsHashable()) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "could not identify an equality operator for type " +
                gb->return_type.Name());
      }
    }
    return Status::Ok();
  }

  bound->group_by.reserve(stmt.group_by.size());
  for (const auto& gb_ast : stmt.group_by) {
    auto gb_res = BindSingleGroupByExpr(*gb_ast, ctx, *bound);
    if (!gb_res.ok()) {
      return gb_res.status();
    }
    if (gb_res.value()->return_type.id != TypeId::SQL_NULL &&
        !gb_res.value()->return_type.IsHashable()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "could not identify an equality operator for type " +
              gb_res.value()->return_type.Name());
    }
    bound->group_by.push_back(std::move(gb_res.value()));
  }
  return Status::Ok();
}

// Validates and binds `group_by_indices` on every `BoundGroupingExpr` in
// `select_list`, `having_expr`, and `order_by` (stopping at nested subqueries)
// and collects the deduplicated set into `bound->grouping_funcs`.
Status ResolveAndValidateGroupingFuncs(BoundSelect* bound) {
  Status err = Status::Ok();

  auto process_expr = [&](std::unique_ptr<BoundExpr>& root) {
    if (!err.ok() || root == nullptr) {
      return;
    }
    TransformBoundExpr(root, [&](std::unique_ptr<BoundExpr>& node) {
      if (!err.ok()) {
        return VisitControl::STOP;
      }
      if (node->kind != BoundExprKind::GROUPING_FUNC) {
        return VisitControl::CONTINUE;
      }

      auto& gf = static_cast<BoundGroupingExpr&>(*node);
      gf.group_by_indices.clear();
      gf.group_by_indices.reserve(gf.args.size());

      for (const auto& arg : gf.args) {
        size_t match_idx = bound->group_by.size();
        for (size_t i = 0; i < bound->group_by.size(); ++i) {
          if (bound->group_by[i] != nullptr && arg != nullptr &&
              BoundExprEquals(*arg, *bound->group_by[i])) {
            match_idx = i;
            break;
          }
        }
        if (match_idx == bound->group_by.size()) {
          err = Status::Error(
              SqlState::GROUPING_ERROR,
              "arguments to GROUPING must be grouping expressions of the "
              "associated query level");
          return VisitControl::STOP;
        }
        gf.group_by_indices.push_back(match_idx);
      }

      bool already_recorded = false;
      for (const auto& existing : bound->grouping_funcs) {
        if (existing != nullptr && BoundExprEquals(*existing, gf)) {
          already_recorded = true;
          break;
        }
      }
      if (!already_recorded) {
        bound->grouping_funcs.push_back(gf.CloneGrouping());
      }
      return VisitControl::SKIP_CHILDREN;
    });
  };

  for (BoundSelectItem& item : bound->select_list) {
    process_expr(item.expr);
  }
  process_expr(bound->having_expr);
  for (BoundOrderByItem& ob : bound->order_by) {
    process_expr(ob.expr);
  }
  for (std::unique_ptr<BoundWindowExpr>& w : bound->windows) {
    if (w == nullptr || !err.ok()) {
      continue;
    }
    for (auto& a : w->args)
      process_expr(a);
    process_expr(w->filter_expr);
    for (auto& p : w->partition_by)
      process_expr(p);
    for (auto& ob : w->order_by)
      process_expr(ob.expr);
    process_expr(w->frame.start.offset);
    process_expr(w->frame.end.offset);
  }
  return err;
}

// Returns true iff `expr` contains any column or outer-column reference,
// aggregate, window, or subquery (disallowed in gapfill grid bounds).
bool GapfillParamExprHasColumnRef(const BoundExpr* expr) {
  if (expr == nullptr) {
    return false;
  }
  bool bad = false;
  VisitBoundExpr(*expr, [&](const BoundExpr& node) {
    if (node.kind == BoundExprKind::COLUMN_REF ||
        node.kind == BoundExprKind::OUTER_COLUMN_REF ||
        node.kind == BoundExprKind::AGGREGATE ||
        node.kind == BoundExprKind::GROUPING_FUNC ||
        node.kind == BoundExprKind::GAPFILL_FUNC ||
        node.kind == BoundExprKind::WINDOW ||
        node.kind == BoundExprKind::SUBQUERY) {
      bad = true;
      return false;
    }
    return true;
  });
  return bad;
}

// Walks top-level `AND` conjuncts of `WHERE` to infer missing `start_expr`
// (`ts >= L` / `ts > L`) and `finish_expr` (`ts < U` / `ts <= U`) bounds for
// `time_bucket_gapfill(width, ts)` when explicit start/finish arguments were
// omitted. Boundary modifiers (`start_exclusive`, `finish_inclusive`) are
// deferred to runtime so `$1`/`$2` prepared-statement parameters work cleanly.
// Unwraps an implicit lossless widening cast (`DATE -> TIMESTAMP` or
// `INT4 -> INT8`) inserted by `BindTimeBucketGapfill` on `spec->ts_expr` so
// `WHERE d >= DATE '...' AND d < DATE '...'` or `WHERE i >= 0 AND i < 100`
// matches cleanly during bound inference.
const BoundExpr* UnwrapGapfillTsWideningCast(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CAST) {
    return nullptr;
  }
  const auto& cast = static_cast<const BoundCastExpr&>(*expr);
  if (cast.arg == nullptr) {
    return nullptr;
  }
  const TypeId dst = cast.return_type.id;
  const TypeId src = cast.arg->return_type.id;
  if ((dst == TypeId::TIMESTAMP && src == TypeId::DATE) ||
      (dst == TypeId::INT8 && src == TypeId::INT4)) {
    return cast.arg.get();
  }
  return nullptr;
}

// Evaluates a compile-time constant expression through session-independent
// deterministic casts (e.g. `TEXT -> DATE -> TIMESTAMP`, `INT4 -> INT8`) and
// returns its raw signed 64-bit value (`TIMESTAMP`, `TIMESTAMPTZ`, or `INT8`).
// Returns `nullopt` for non-constant or session-TZ-dependent expressions.
std::optional<Value> TryFoldDeterministicGapfillConst(const BoundExpr* expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (expr->kind == BoundExprKind::CONSTANT) {
    const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
    return v.IsNull() ? std::nullopt : std::optional<Value>(v);
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    auto inner = TryFoldDeterministicGapfillConst(cast.arg.get());
    if (!inner.has_value()) {
      return std::nullopt;
    }
    const TypeId src = inner->Type().id;
    const TypeId dst = cast.return_type.id;
    // Never fold session-timezone-dependent casts (`TEXT`/`DATE`/`TIMESTAMP`
    // <-> `TIMESTAMPTZ`) at bind time unless both offsets agree.
    if (dst == TypeId::TIMESTAMPTZ && src != TypeId::TIMESTAMPTZ) {
      if (src != TypeId::TEXT) {
        return std::nullopt;
      }
      static const std::shared_ptr<const TimeZoneSpec> kPlusOne =
          TimeZoneSpec::MakeFixed("+01:00", 3600, "+01");
      auto v_utc = inner->CastTo(cast.return_type, UtcTimeZone().get());
      auto v_p1 = inner->CastTo(cast.return_type, kPlusOne.get());
      if (!v_utc.ok() || !v_p1.ok() || v_utc.value().IsNull() ||
          v_p1.value().IsNull() ||
          v_utc.value().GetTimestampTz() != v_p1.value().GetTimestampTz()) {
        return std::nullopt;
      }
      return v_utc.value();
    }
    if (src == TypeId::TIMESTAMPTZ && dst != TypeId::TIMESTAMPTZ) {
      return std::nullopt;
    }
    auto casted = inner->CastTo(cast.return_type);
    if (!casted.ok() || casted.value().IsNull()) {
      return std::nullopt;
    }
    return casted.value();
  }
  return std::nullopt;
}

std::optional<int64_t> TryExtractGapfillConstBound(const BoundExpr* expr,
                                                   TypeId target_tid) {
  auto folded = TryFoldDeterministicGapfillConst(expr);
  if (!folded.has_value() || folded->Type().id != target_tid) {
    return std::nullopt;
  }
  if (target_tid == TypeId::TIMESTAMP) {
    return folded->GetTimestamp();
  }
  if (target_tid == TypeId::TIMESTAMPTZ) {
    return folded->GetTimestampTz();
  }
  if (target_tid == TypeId::INT8) {
    return folded->GetInt8();
  }
  return std::nullopt;
}

Status InferGapfillBoundsFromWhere(const BoundExpr* where_expr,
                                   BoundGapfillSpec* spec) {
  if (where_expr == nullptr || spec == nullptr || spec->ts_expr == nullptr) {
    return Status::Ok();
  }

  std::vector<const BoundExpr*> conjuncts;
  auto split_and = [&](auto& self, const BoundExpr* e) -> void {
    if (e == nullptr) {
      return;
    }
    if (e->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*e);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          self(self, arg.get());
        }
        return;
      }
    }
    conjuncts.push_back(e);
  };
  split_and(split_and, where_expr);

  const LogicalType& ts_type = spec->ts_expr->return_type;
  const BoundExpr* unwrapped_ts =
      UnwrapGapfillTsWideningCast(spec->ts_expr.get());
  const bool explicit_start = (spec->start_expr != nullptr);
  const bool explicit_finish = (spec->finish_expr != nullptr);

  auto matches_ts = [&](const BoundExpr* side) -> bool {
    if (side == nullptr) {
      return false;
    }
    if (BoundExprEquals(*side, *spec->ts_expr)) {
      return true;
    }
    if (unwrapped_ts != nullptr && BoundExprEquals(*side, *unwrapped_ts)) {
      return true;
    }
    const BoundExpr* unwrapped_side = UnwrapGapfillTsWideningCast(side);
    if (unwrapped_side != nullptr) {
      if (BoundExprEquals(*unwrapped_side, *spec->ts_expr)) {
        return true;
      }
      if (unwrapped_ts != nullptr &&
          BoundExprEquals(*unwrapped_side, *unwrapped_ts)) {
        return true;
      }
    }
    return false;
  };

  auto flip_op = [](BinaryOp op) noexcept -> BinaryOp {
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
  };

  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr || conj->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
    if (bin.left == nullptr || bin.right == nullptr) {
      continue;
    }

    const BoundExpr* bound_rhs = nullptr;
    BinaryOp op = bin.op;
    if (matches_ts(bin.left.get())) {
      bound_rhs = bin.right.get();
    } else if (matches_ts(bin.right.get())) {
      bound_rhs = bin.left.get();
      op = flip_op(bin.op);
    } else {
      continue;
    }

    if (GapfillParamExprHasColumnRef(bound_rhs)) {
      continue;
    }

    if ((op == BinaryOp::GTE || op == BinaryOp::GT) && !explicit_start) {
      auto cand_expr = EnsureCast(bound_rhs->Clone(), ts_type);
      const bool cand_excl = (op == BinaryOp::GT);
      if (spec->start_expr == nullptr) {
        spec->start_expr = std::move(cand_expr);
        spec->start_exclusive = cand_excl;
      } else {
        auto cur_c = TryExtractGapfillConstBound(spec->start_expr.get(),
                                                 ts_type.id);
        auto new_c = TryExtractGapfillConstBound(cand_expr.get(), ts_type.id);
        if (!cur_c.has_value() || !new_c.has_value()) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "time_bucket_gapfill() found multiple ambiguous lower WHERE "
              "bounds; specify explicit start and finish arguments");
        }
        // Keep the tighter lower bound (`new > cur`, or equal with `>` over
        // `>=`).
        if (*new_c > *cur_c ||
            (*new_c == *cur_c && cand_excl && !spec->start_exclusive)) {
          spec->start_expr = std::move(cand_expr);
          spec->start_exclusive = cand_excl;
        }
      }
    } else if ((op == BinaryOp::LT || op == BinaryOp::LTE) &&
               !explicit_finish) {
      auto cand_expr = EnsureCast(bound_rhs->Clone(), ts_type);
      const bool cand_incl = (op == BinaryOp::LTE);
      if (spec->finish_expr == nullptr) {
        spec->finish_expr = std::move(cand_expr);
        spec->finish_inclusive = cand_incl;
      } else {
        auto cur_c = TryExtractGapfillConstBound(spec->finish_expr.get(),
                                                 ts_type.id);
        auto new_c = TryExtractGapfillConstBound(cand_expr.get(), ts_type.id);
        if (!cur_c.has_value() || !new_c.has_value()) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "time_bucket_gapfill() found multiple ambiguous upper WHERE "
              "bounds; specify explicit start and finish arguments");
        }
        // Keep the tighter upper bound (`new < cur`, or equal with `<` over
        // `<=`).
        if (*new_c < *cur_c ||
            (*new_c == *cur_c && !cand_incl && spec->finish_inclusive)) {
          spec->finish_expr = std::move(cand_expr);
          spec->finish_inclusive = cand_incl;
        }
      }
    }
  }
  return Status::Ok();
}

// Deferred post-clause validation for `time_bucket_gapfill`, `locf`, and
// `interpolate` (runs AFTER all `SELECT`/`GROUP BY`/`HAVING`/`ORDER BY`
// clauses are bound so `SELECT locf(AVG(x)), time_bucket_gapfill(...)` works
// regardless of target column order).
Status ResolveAndValidateGapfill(BoundSelect* bound) {
  Status err = Status::Ok();

  auto collect_gapfill_exprs = [&](const BoundExpr* root) {
    if (!err.ok() || root == nullptr) {
      return;
    }
    VisitBoundExpr(*root, [&](const BoundExpr& node) {
      if (!err.ok()) {
        return false;
      }
      if (node.kind == BoundExprKind::WINDOW) {
        // Reject `locf`/`interpolate` nested inside any window expression.
        bool found_inner = false;
        ForEachChildExpr(node, [&](const BoundExpr& child) {
          VisitBoundExpr(child, [&](const BoundExpr& sub) {
            if (sub.kind == BoundExprKind::GAPFILL_FUNC) {
              found_inner = true;
              return false;
            }
            return true;
          });
          return !found_inner;
        });
        if (found_inner) {
          err = Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "locf() and interpolate() cannot be used inside window "
              "functions");
          return false;
        }
        return true;
      }
      if (node.kind != BoundExprKind::GAPFILL_FUNC) {
        return true;
      }

      const auto& gf = static_cast<const BoundGapfillExpr&>(node);
      bool already_recorded = false;
      for (const auto& existing : bound->gapfill_exprs) {
        if (existing != nullptr && BoundExprEquals(*existing, gf)) {
          already_recorded = true;
          break;
        }
      }
      if (!already_recorded) {
        bound->gapfill_exprs.push_back(gf.CloneGapfill());
      }
      return true;
    });
  };

  for (const BoundSelectItem& item : bound->select_list) {
    collect_gapfill_exprs(item.expr.get());
  }
  collect_gapfill_exprs(bound->having_expr.get());
  for (const BoundOrderByItem& ob : bound->order_by) {
    collect_gapfill_exprs(ob.expr.get());
  }
  if (!err.ok()) {
    return err;
  }

  if (!bound->gapfill_spec.has_value()) {
    if (!bound->gapfill_exprs.empty()) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "locf() and interpolate() require time_bucket_gapfill() in the same "
          "SELECT query");
    }
    return Status::Ok();
  }

  if (!bound->grouping_sets.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "time_bucket_gapfill cannot be used with GROUPING SETS, ROLLUP, or "
        "CUBE");
  }

  BoundGapfillSpec& spec = *bound->gapfill_spec;
  size_t match_idx = bound->group_by.size();
  for (size_t i = 0; i < bound->group_by.size(); ++i) {
    if (bound->group_by[i] != nullptr && spec.bucket_expr != nullptr &&
        BoundExprEquals(*bound->group_by[i], *spec.bucket_expr)) {
      match_idx = i;
      break;
    }
  }
  if (match_idx == bound->group_by.size()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "time_bucket_gapfill must appear in the GROUP BY clause");
  }
  spec.bucket_group_by_idx = match_idx;

  if (spec.start_expr == nullptr || spec.finish_expr == nullptr) {
    if (Status infer_st =
            InferGapfillBoundsFromWhere(bound->where_expr.get(), &spec);
        !infer_st.ok()) {
      return infer_st;
    }
  }
  if (spec.start_expr == nullptr || spec.finish_expr == nullptr) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "time_bucket_gapfill requires explicit start/finish arguments or "
        "WHERE bounds on the time column");
  }

  if (GapfillParamExprHasColumnRef(spec.width_expr.get()) ||
      GapfillParamExprHasColumnRef(spec.start_expr.get()) ||
      GapfillParamExprHasColumnRef(spec.finish_expr.get()) ||
      GapfillParamExprHasColumnRef(spec.origin_expr.get()) ||
      GapfillParamExprHasColumnRef(spec.offset_expr.get()) ||
      GapfillParamExprHasColumnRef(spec.timezone_expr.get())) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "time_bucket_gapfill grid parameters (width, start, finish, origin, "
        "offset, timezone) must not reference table columns");
  }

  return Status::Ok();
}

// Binds `ORDER BY`:
//   - Integer constant literal `1..select_list.size()` -> ordinal clone.
//   - Bare unqualified identifier matching `select_list` output name ->
//     alias clone (`42702` if multiple distinct expressions share the alias).
//   - Otherwise bind in `FROM` scope (allowing aggregates).
//   - Resolve PostgreSQL default `nulls_first`: `is_desc ? true : false`.
Status BindOrderByClause(const std::vector<ast::OrderByItem>& order_by,
                         const BindContext& ctx,
                         const std::vector<bool>& select_has_explicit_alias,
                         BoundSelect* bound) {
  bound->order_by.reserve(order_by.size());
  for (const ast::OrderByItem& ob : order_by) {
    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;

    if (ob.expr->kind == ast::ExprKind::LITERAL) {
      const Value& lit_val =
          static_cast<const ast::LiteralExpr&>(*ob.expr).value;
      if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                lit_val.Type().id == TypeId::INT8)) {
        const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                ? static_cast<int64_t>(lit_val.GetInt4())
                                : lit_val.GetInt8();
        if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "ORDER BY position " + std::to_string(pos) +
                                   " is not in select list");
        }
        bound->order_by.push_back(BoundOrderByItem{
            bound->select_list[static_cast<size_t>(pos - 1)].expr->Clone(),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    if (ob.expr->kind == ast::ExprKind::COLUMN_REF) {
      const auto& cr = static_cast<const ast::ColumnRefExpr&>(*ob.expr);
      if (cr.schema_name.empty() && cr.table_name.empty()) {
        auto alias_res = FindUniqueSelectAliasExpr(bound->select_list,
                                                   cr.column_name, "ORDER BY");
        if (alias_res.ok()) {
          if (alias_res.value() != nullptr) {
            bound->order_by.push_back(BoundOrderByItem{
                alias_res.value()->Clone(),
                ob.is_desc,
                nulls_first,
            });
            continue;
          }
        } else {
          // If inferred target names collide without explicit `AS` aliases
          // (e.g. `SELECT id, a.id, b.id FROM a FULL JOIN b USING (id) ORDER BY id`),
          // allow unambiguous `FROM`-scope column resolution to disambiguate.
          bool any_explicit_alias = false;
          for (size_t i = 0; i < bound->select_list.size(); ++i) {
            if (bound->select_list[i].name == cr.column_name &&
                select_has_explicit_alias[i]) {
              any_explicit_alias = true;
              break;
            }
          }
          if (any_explicit_alias) {
            return alias_res.status();
          }
          auto from_col = BindExpr(*ob.expr, ctx);
          if (!from_col.ok()) {
            return alias_res.status();
          }
          bound->order_by.push_back(BoundOrderByItem{
              std::move(from_col.value()),
              ob.is_desc,
              nulls_first,
          });
          continue;
        }
      }
    }

    auto ob_res = BindExpr(*ob.expr, ctx);
    if (!ob_res.ok()) {
      return ob_res.status();
    }
    bound->order_by.push_back(BoundOrderByItem{
        std::move(ob_res.value()),
        ob.is_desc,
        nulls_first,
    });
  }

  for (const BoundOrderByItem& ob : bound->order_by) {
    if (ob.expr->return_type.id != TypeId::SQL_NULL &&
        !ob.expr->return_type.IsOrderable()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "could not identify an ordering operator for type " +
              ob.expr->return_type.Name());
    }
  }
  return Status::Ok();
}

Status ValidateGroupedSelect(const BoundSelect& bound) {
  const bool is_agg_query =
      !bound.group_by.empty() || !bound.grouping_sets.empty() ||
      !bound.aggregates.empty() || !bound.grouping_funcs.empty() ||
      bound.having_expr != nullptr;
  if (!is_agg_query) {
    return Status::Ok();
  }

  for (const BoundSelectItem& item : bound.select_list) {
    Status st = ValidateGroupedExpr(item.expr.get(), bound.group_by);
    if (!st.ok()) {
      return st;
    }
  }
  Status hst = ValidateGroupedExpr(bound.having_expr.get(), bound.group_by);
  if (!hst.ok()) {
    return hst;
  }
  for (const BoundOrderByItem& ob : bound.order_by) {
    Status ost = ValidateGroupedExpr(ob.expr.get(), bound.group_by);
    if (!ost.ok()) {
      return ost;
    }
  }
  return Status::Ok();
}

}  // namespace

bool ContainsVolatileSelect(const BoundSelect& sel) {
  bool found = false;
  VisitBoundSelectExprs(sel, [&](const BoundExpr& expr) {
    if (ContainsVolatileExpr(expr)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

// Binds output-column `ORDER BY` items and `LIMIT` / `OFFSET` for `UNION` and
// standalone `VALUES` queries (where arbitrary FROM expressions are disallowed).
Status BindSetOrderAndLimit(const ast::SelectStmt& stmt, const BindContext& ctx,
                            BoundSelect* bound) {
  bound->order_by.reserve(stmt.order_by.size());
  for (const ast::OrderByItem& ob : stmt.order_by) {
    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;

    if (ob.expr->kind == ast::ExprKind::LITERAL) {
      const Value& lit_val =
          static_cast<const ast::LiteralExpr&>(*ob.expr).value;
      if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                lit_val.Type().id == TypeId::INT8)) {
        const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                ? static_cast<int64_t>(lit_val.GetInt4())
                                : lit_val.GetInt8();
        if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "ORDER BY position " + std::to_string(pos) +
                                   " is not in select list");
        }
        const uint32_t slot = static_cast<uint32_t>(pos - 1);
        const auto& col = bound->select_list[slot];
        bound->order_by.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(
                ColumnBinding{bound->output_table_index, slot},
                col.expr->return_type, col.name),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    if (ob.expr->kind == ast::ExprKind::COLUMN_REF) {
      const auto& cr = static_cast<const ast::ColumnRefExpr&>(*ob.expr);
      if (cr.schema_name.empty() && cr.table_name.empty()) {
        std::optional<uint32_t> matched;
        for (uint32_t i = 0; i < bound->select_list.size(); ++i) {
          if (bound->select_list[i].name == cr.column_name) {
            if (matched.has_value()) {
              return Status::Error(
                  SqlState::AMBIGUOUS_COLUMN,
                  "ORDER BY \"" + cr.column_name + "\" is ambiguous");
            }
            matched = i;
          }
        }
        if (!matched.has_value()) {
          return Status::Error(
              SqlState::UNDEFINED_COLUMN,
              "column \"" + cr.column_name + "\" does not exist");
        }
        const auto& col = bound->select_list[*matched];
        bound->order_by.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(
                ColumnBinding{bound->output_table_index, *matched},
                col.expr->return_type, col.name),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "ORDER BY in UNION / VALUES must reference output columns");
  }

  for (const BoundOrderByItem& ob : bound->order_by) {
    if (ob.expr->return_type.id != TypeId::SQL_NULL &&
        !ob.expr->return_type.IsOrderable()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "could not identify an ordering operator for type " +
              ob.expr->return_type.Name());
    }
  }

  auto lim_res = BindLimitOrOffset(stmt.limit.get(), ctx, "LIMIT");
  if (!lim_res.ok()) {
    return lim_res.status();
  }
  bound->limit = std::move(lim_res.value());

  auto off_res = BindLimitOrOffset(stmt.offset.get(), ctx, "OFFSET");
  if (!off_res.ok()) {
    return off_res.status();
  }
  bound->offset = std::move(off_res.value());
  return Status::Ok();
}

Result<std::unique_ptr<BoundSelect>> BindSelectNode(
    const ast::SelectStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, const CteScope* outer_cte_scope,
    const BindContext* parent_ctx,
    std::span<const LogicalType> fallback_col_types,
    ViewExpandState* view_state) {
  auto bound = std::make_unique<BoundSelect>();
  bound->is_distinct = stmt.distinct;

  CteScope local_cte_scope;
  if (Status st = BuildLocalCteScope(
          stmt.ctes, stmt.with_recursive, catalog, params, outer_cte_scope,
          parent_ctx, &local_cte_scope, &bound->ctes, view_state);
      !st.ok()) {
    return st;
  }

  BindContext ctx;
  ctx.params = params;
  ctx.parent = parent_ctx;
  ctx.cte_scope = &local_cte_scope;
  ctx.catalog = catalog;
  ctx.view_expand_state = view_state;

  if (stmt.set_op != ast::SetOpKind::NONE) {
    return BindUnionSelect(stmt, catalog, params, &local_cte_scope, parent_ctx,
                           ctx, std::move(bound), fallback_col_types,
                           view_state);
  }

  if (!stmt.values_rows.empty()) {
    return BindValuesSelect(stmt, params, ctx, std::move(bound),
                            fallback_col_types);
  }

  if (Status st =
          BindSelectFromClause(stmt, catalog, params, local_cte_scope,
                               parent_ctx, &ctx, bound.get(), view_state);
      !st.ok()) {
    return st;
  }

  // 1. Bind `WHERE` before target expressions, disallowing aggregates (42803)
  //    and window functions (42P20).
  ctx.allow_aggregates = false;
  ctx.allow_windows = false;
  ctx.collected_aggs = nullptr;
  ctx.collected_windows = nullptr;
  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  // 1b. Resolve named `WINDOW` definitions for `SELECT` and `ORDER BY`.
  std::unordered_map<std::string, ResolvedWindowSpec> resolved_windows;
  if (!stmt.window_clause.empty()) {
    auto nw_res = ResolveNamedWindows(stmt.window_clause);
    if (!nw_res.ok()) {
      return nw_res.status();
    }
    resolved_windows = std::move(nw_res.value());
    ctx.named_windows = &resolved_windows;
  }

  // 2. Bind `SELECT` target list and expand `*` / `t.*` / `s.t.*` in FROM
  //    order (excluding hidden `_rowid`, and coalescing `USING` columns in
  //    unqualified `*`), collecting aggregates and window functions.
  ctx.allow_aggregates = true;
  ctx.allow_windows = true;
  ctx.allow_gapfill = true;
  ctx.allow_gapfill_funcs = true;
  ctx.collected_aggs = &bound->aggregates;
  ctx.collected_windows = &bound->windows;
  ctx.collected_gapfill = &bound->gapfill_spec;
  std::vector<bool> select_has_explicit_alias;
  if (Status st =
          BindSelectTargets(stmt.targets, ctx, bound.get(),
                            &select_has_explicit_alias, fallback_col_types);
      !st.ok()) {
    return st;
  }

  if (bound->is_distinct) {
    for (const BoundSelectItem& item : bound->select_list) {
      if (item.expr->return_type.id != TypeId::SQL_NULL &&
          !item.expr->return_type.IsHashable()) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "could not identify an equality operator for type " +
                item.expr->return_type.Name());
      }
    }
  }

  // 3. Bind `GROUP BY` / `GROUPING SETS` / `ROLLUP` / `CUBE` (disallowing
  //    aggregates and window functions; resolving integer ordinals and aliases).
  ctx.allow_aggregates = false;
  ctx.allow_windows = false;
  ctx.allow_gapfill = true;
  ctx.allow_gapfill_funcs = false;
  ctx.collected_aggs = nullptr;
  ctx.collected_windows = nullptr;
  ctx.collected_gapfill = &bound->gapfill_spec;
  if (Status st = BindGroupByClause(stmt, ctx, bound.get()); !st.ok()) {
    return st;
  }

  // 4. Bind `HAVING` (aggregates & `GROUPING(...)` allowed; windows rejected).
  ctx.allow_aggregates = true;
  ctx.allow_windows = false;
  ctx.allow_gapfill = true;
  ctx.allow_gapfill_funcs = true;
  ctx.collected_aggs = &bound->aggregates;
  ctx.collected_windows = nullptr;
  ctx.collected_gapfill = &bound->gapfill_spec;
  auto having_res = BindBooleanPredicate(stmt.having.get(), ctx, "HAVING");
  if (!having_res.ok()) {
    return having_res.status();
  }
  bound->having_expr = std::move(having_res.value());

  // 5. Bind `ORDER BY` (aggregates, `GROUPING(...)`, and windows allowed).
  ctx.allow_windows = true;
  ctx.allow_gapfill = true;
  ctx.allow_gapfill_funcs = true;
  ctx.collected_windows = &bound->windows;
  ctx.collected_gapfill = &bound->gapfill_spec;
  if (Status st = BindOrderByClause(stmt.order_by, ctx,
                                    select_has_explicit_alias, bound.get());
      !st.ok()) {
    return st;
  }

  // 5b. Validate & collect `GROUPING(...)` expressions against `bound->group_by`.
  if (Status st = ResolveAndValidateGroupingFuncs(bound.get()); !st.ok()) {
    return st;
  }

  // 5c. Validate & collect `time_bucket_gapfill` / `locf` / `interpolate`
  //     (deferred post-clause pass so column ordering in `SELECT` is flexible).
  if (Status st = ResolveAndValidateGapfill(bound.get()); !st.ok()) {
    return st;
  }

  // 6. Validate grouping completeness whenever the query uses `GROUP BY`,
  //    aggregates, or `HAVING`.
  if (Status st = ValidateGroupedSelect(*bound); !st.ok()) {
    return st;
  }

  // 7. Bind & validate `LIMIT` and `OFFSET` expressions (coerced to `INT8`;
  //    no aggregates or windows permitted).
  ctx.allow_aggregates = false;
  ctx.allow_windows = false;
  ctx.allow_gapfill = false;
  ctx.allow_gapfill_funcs = false;
  ctx.collected_aggs = nullptr;
  ctx.collected_windows = nullptr;
  ctx.collected_gapfill = nullptr;
  auto lim_res = BindLimitOrOffset(stmt.limit.get(), ctx, "LIMIT");
  if (!lim_res.ok()) {
    return lim_res.status();
  }
  bound->limit = std::move(lim_res.value());

  auto off_res = BindLimitOrOffset(stmt.offset.get(), ctx, "OFFSET");
  if (!off_res.ok()) {
    return off_res.status();
  }
  bound->offset = std::move(off_res.value());

  // 8. Validate and bind optional `FOR UPDATE / FOR SHARE` locking clauses.
  if (!stmt.locking_clauses.empty()) {
    if (Status lc_st =
            BindLockingClauses(stmt.locking_clauses, *bound,
                               !stmt.window_clause.empty(), &bound->row_locks);
        !lc_st.ok()) {
      return lc_st;
    }
  }

  return bound;
}

Result<std::unique_ptr<BoundStatement>> BindSelect(
    const ast::SelectStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, ViewExpandState* view_state) {
  auto res = BindSelectNode(stmt, catalog, params, /*outer_cte_scope=*/nullptr,
                            /*parent_ctx=*/nullptr, /*fallback_col_types=*/{},
                            view_state);
  if (!res.ok()) {
    return res.status();
  }
  return std::move(res.value());
}

std::string InferOutputColumnName(const ast::TargetEntry& target) {
  if (!target.alias.empty()) {
    return target.alias;
  }

  const ast::Expr* cur = target.expr.get();
  while (cur != nullptr && cur->kind == ast::ExprKind::TYPE_CAST) {
    cur = static_cast<const ast::TypeCastExpr*>(cur)->arg.get();
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COLUMN_REF) {
    return static_cast<const ast::ColumnRefExpr*>(cur)->column_name;
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::CASE) {
    return "case";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COALESCE) {
    return "coalesce";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::FUNC_CALL) {
    return static_cast<const ast::FuncCallExpr*>(cur)->func_name;
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::GROUPING_FUNC) {
    return "grouping";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::SUBQUERY) {
    const auto sub_kind =
        static_cast<const ast::SubqueryExpr*>(cur)->sub_kind;
    if (sub_kind == ast::SubqueryKind::EXISTS) {
      return "exists";
    }
    if (sub_kind == ast::SubqueryKind::JSON_ARRAY) {
      return "json_array";
    }
    return "?column?";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_QUERY) {
    switch (static_cast<const ast::JsonQueryExpr*>(cur)->op) {
      case JsonQueryOp::EXISTS:
        return "json_exists";
      case JsonQueryOp::VALUE:
        return "json_value";
      case JsonQueryOp::QUERY:
        return "json_query";
    }
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_OBJECT) {
    return "json_object";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_ARRAY) {
    return "json_array";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_PARSE) {
    return "json";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_SCALAR) {
    return "json_scalar";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_SERIALIZE) {
    return "json_serialize";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_OBJECTAGG) {
    return "json_objectagg";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::JSON_ARRAYAGG) {
    return "json_arrayagg";
  }
  return "?column?";
}

}  // namespace rocksql::binder_detail
