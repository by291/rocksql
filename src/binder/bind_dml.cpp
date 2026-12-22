// =============================================================================
// binder/bind_dml.cpp — INSERT, ON CONFLICT, RETURNING, UPDATE & DELETE Binder
// =============================================================================
//
// Binds DML statements (`INSERT ... VALUES/SELECT`, `ON CONFLICT`, `RETURNING`,
// `UPDATE ... FROM`, `DELETE ... USING`) including default synthesis, CHECK
// constraint binding, and positional parameter type propagation.
// =============================================================================

#include "binder/binder_internal.hpp"
#include "parser/parser.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "binder/parsed_expr_cache.hpp"
#include "binder/predicate_implication.hpp"
#include "catalog/partition_directory.hpp"
#include "common/base/text_utils.hpp"
#include "function/function_registry.hpp"

namespace rocksql {
namespace binder_detail {

// Propagates target column type `target_type` down into unresolved `$n`
// parameters sitting at output position `col_idx` of an `INSERT ... SELECT`
// source query (including across `UNION` branches and standalone `VALUES`),
// enabling contextual parameter inference such as `INSERT INTO t (id) SELECT $1`.
void PropagateInsertSelectParamType(BoundSelect* sel, size_t col_idx,
                                    const LogicalType& target_type,
                                    ParamBindState* params) {
  if (sel == nullptr || params == nullptr) {
    return;
  }

  if (sel->set_op != ast::SetOpKind::NONE) {
    PropagateInsertSelectParamType(sel->set_left.get(), col_idx, target_type,
                                   params);
    PropagateInsertSelectParamType(sel->set_right.get(), col_idx, target_type,
                                   params);
  }

  if (!sel->values_rows.empty()) {
    for (auto& row : sel->values_rows) {
      if (col_idx < row.size() && row[col_idx] != nullptr) {
        PropagateParamType(row[col_idx].get(), target_type, params,
                           /*allow_widen=*/false);
      }
    }
  }

  if (col_idx < sel->select_list.size() &&
      sel->select_list[col_idx].expr != nullptr) {
    PropagateParamType(sel->select_list[col_idx].expr.get(), target_type,
                       params, /*allow_widen=*/false);
    // When `UNION` or `VALUES` wrapped an untyped parameter in a synthetic
    // output `BoundColumnRef` with `SQL_NULL`, synchronize its output type to
    // the propagated target type so downstream validation and planning match.
    if ((!sel->values_rows.empty() || sel->set_op != ast::SetOpKind::NONE) &&
        sel->select_list[col_idx].expr->return_type.id == TypeId::SQL_NULL) {
      sel->select_list[col_idx].expr->return_type = target_type;
    }
  }
}

// Returns true when output column `col_idx` of `q` is composed solely of bare
// SQL string literals (or `NULL` literals) across plain `SELECT`, standalone
// `VALUES ... ORDER BY / LIMIT`, and recursive `UNION` branches — matching
// PostgreSQL's `unknown` literal assignment coercion (e.g. `'2025-01-01'` ->
// `DATE`) without allowing arbitrary typed `TEXT` columns to coerce implicitly.
bool IsBareStringLiteralOrNull(const ast::Expr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  if (binder_detail::IsStringLiteral(*expr)) {
    return true;
  }
  return expr->kind == ast::ExprKind::LITERAL &&
         static_cast<const ast::LiteralExpr&>(*expr).value.IsNull();
}

bool IsBareStringLiteralQueryColumn(const ast::SelectStmt& q,
                                    size_t col_idx) noexcept {
  if (q.set_op != ast::SetOpKind::NONE) {
    return q.set_left != nullptr && q.set_right != nullptr &&
           IsBareStringLiteralQueryColumn(*q.set_left, col_idx) &&
           IsBareStringLiteralQueryColumn(*q.set_right, col_idx);
  }

  if (!q.values_rows.empty()) {
    for (const auto& row : q.values_rows) {
      if (col_idx >= row.size() ||
          !IsBareStringLiteralOrNull(row[col_idx].get())) {
        return false;
      }
    }
    return true;
  }

  if (col_idx >= q.targets.size()) {
    return false;
  }
  for (size_t i = 0; i <= col_idx; ++i) {
    if (q.targets[i].expr == nullptr ||
        q.targets[i].expr->kind == ast::ExprKind::STAR) {
      return false;
    }
  }
  return IsBareStringLiteralOrNull(q.targets[col_idx].expr.get());
}

// Validates that an `INSERT ... SELECT` source column type `src_type` can be
// assigned to `target_col` following the same rules as `CoerceForAssignment`.
Status ValidateInsertSelectAssignmentType(const ColumnDef& target_col,
                                          const LogicalType& src_type,
                                          bool is_bare_string_literal) {
  const LogicalType target_type = target_col.type;
  if (binder_detail::IsAssignmentCoercible(src_type, target_type) ||
      (src_type.id == TypeId::TEXT && is_bare_string_literal)) {
    return Status::Ok();
  }

  const SqlState err_state =
      (src_type.IsComposite() || target_type.IsComposite())
          ? SqlState::DATATYPE_MISMATCH
          : SqlState::UNDEFINED_FUNCTION;
  return Status::Error(err_state, "column \"" + target_col.name +
                                      "\" is of type " + target_type.Name() +
                                      " but expression is of type " +
                                      src_type.Name());
}

// Binds a DML `RETURNING` target list (`*`, `alias.*`, arbitrary expressions,
// and scalar/correlated subqueries) against the target table's binding context.
//
// Aggregates are unconditionally forbidden in `RETURNING` (`42803` /
// `GROUPING_ERROR`), matching PostgreSQL semantics. Keyless tables' hidden
// `_rowid` column is already excluded by `MakeBaseTableColumns(*table)`.
Status BindReturningClause(const std::vector<ast::TargetEntry>& returning_ast,
                           const BindContext& base_ctx,
                           std::vector<BoundSelectItem>* out) {
  if (returning_ast.empty()) {
    return Status::Ok();
  }

  BindContext ret_ctx = base_ctx;
  ret_ctx.allow_aggregates = false;
  ret_ctx.inside_aggregate = false;
  ret_ctx.collected_aggs = nullptr;

  out->reserve(returning_ast.size());

  for (const ast::TargetEntry& target : returning_ast) {
    if (target.expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: RETURNING target missing expression");
    }

    auto expanded = binder_detail::TryExpandStarTarget(
        target, ret_ctx, /*allow_no_tables=*/true, out);
    if (!expanded.ok()) {
      return expanded.status();
    }
    if (expanded.value()) {
      continue;
    }

    auto bound_expr = BindExpr(*target.expr, ret_ctx);
    if (!bound_expr.ok()) {
      return bound_expr.status();
    }

    out->push_back(BoundSelectItem{
        binder_detail::InferOutputColumnName(target),
        std::move(bound_expr.value()),
    });
  }

  return Status::Ok();
}

// Binds an `INSERT ... ON CONFLICT` clause against `table`:
//   - Resolves the arbiter specification:
//       * Omitted arbiter (permitted for `DO NOTHING` only; `42601` for
//         `DO UPDATE`) -> `ANY_UNIQUE`.
//       * `ON CONSTRAINT <name>` -> matches `<table>_pkey` (for keyed tables)
//         or any unique secondary index by name (`42704` if missing).
//       * `ON CONFLICT (c1, c2, ...)` -> order-insensitive set match against
//         PK or any unique secondary index (`42P10` if no unique constraint
//         matches; `42703` for unknown/`_rowid` col; `42601` for duplicates).
//   - For `DO UPDATE`, constructs `conflict_ctx` containing BOTH the target
//     table (respecting `target_alias`) and the `EXCLUDED` pseudo-relation so
//     unqualified columns present in both fail with `42702` (matching PG),
//     target aliased `"excluded"` fails with `42712`, and `SET` / `WHERE`
//     expressions (including subqueries) bind cleanly.
// Shared `SET` assignment binder for both `UPDATE` and `ON CONFLICT DO UPDATE`.
// Groups multiple subscript assignments targeting the same `JSONB` column in
// exact left-to-right appearance order and lowers them into a single batched
// `__jsonb_subscript_assign_batch(...)` scalar expression so `PhysicalUpdate`
// and `PointExecutor` stay completely untouched.
Status BindUpdateAssignments(
    const TableCatalogEntry& table, uint64_t target_table_index,
    const std::vector<ast::UpdateAssignment>& ast_assignments,
    const BindContext& ctx, const CatalogView& catalog,
    std::vector<BoundUpdateAssignment>* out_assignments) {
  const uint32_t user_col_count = UserColumnCount(table);

  struct ColumnAssignGroup {
    uint32_t col_idx = 0;
    bool has_plain = false;
    std::vector<const ast::UpdateAssignment*> items;
  };

  std::unordered_map<uint32_t, size_t> col_to_group;
  std::vector<ColumnAssignGroup> groups;
  groups.reserve(ast_assignments.size());

  for (const ast::UpdateAssignment& assign : ast_assignments) {
    const std::optional<uint32_t> col_idx =
        table.FindColumnIndex(assign.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column \"" + assign.col_name + "\" of relation \"" +
                               table.table_name + "\" does not exist");
    }

    const bool is_plain = assign.subscripts.empty();
    auto it = col_to_group.find(*col_idx);
    if (it == col_to_group.end()) {
      col_to_group.emplace(*col_idx, groups.size());
      ColumnAssignGroup grp;
      grp.col_idx = *col_idx;
      grp.has_plain = is_plain;
      grp.items.push_back(&assign);
      groups.push_back(std::move(grp));
    } else {
      ColumnAssignGroup& grp = groups[it->second];
      // PostgreSQL allows multiple subscript assignments to the same column
      // (`SET doc['a'] = '1', doc['b'] = '2'`), but rejects duplicate plain
      // assignments OR mixing plain + subscript on the same column (`42601`).
      if (is_plain || grp.has_plain) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "multiple assignments to same column \"" + assign.col_name + "\"");
      }
      grp.items.push_back(&assign);
    }
  }

  out_assignments->clear();
  out_assignments->reserve(groups.size());

  for (const ColumnAssignGroup& grp : groups) {
    const ColumnDef& target_col = table.columns[grp.col_idx];

    if (grp.has_plain) {
      const ast::UpdateAssignment& assign = *grp.items[0];
      std::unique_ptr<BoundExpr> coerced_rhs;
      if (assign.value->kind == ast::ExprKind::DEFAULT_VALUE) {
        if (target_col.IsGenerated()) {
          // PostgreSQL allows `UPDATE t SET gen_col = DEFAULT` (recomputes
          // the generated expression in `PhysicalUpdate`). Emit a typed NULL
          // placeholder here; `PhysicalUpdate` overwrites it during generated
          // column evaluation.
          coerced_rhs =
              std::make_unique<BoundConstantExpr>(Value::Null(target_col.type));
        } else {
          auto def_res = BindColumnDefaultExprInternal(target_col, catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          coerced_rhs = std::move(def_res.value());
        }
      } else if (target_col.identity == IdentityKind::ALWAYS ||
                 target_col.IsGenerated()) {
        return Status::Errorf(SqlState::GENERATED_ALWAYS,
                              "column \"{}\" can only be updated to DEFAULT",
                              target_col.name);
      } else {
        auto rhs_res = BindExpr(*assign.value, ctx, target_col.type);
        if (!rhs_res.ok()) {
          return rhs_res.status();
        }

        auto coerced_res = CoerceForAssignment(std::move(rhs_res.value()),
                                               *assign.value, target_col.type);
        if (!coerced_res.ok()) {
          return coerced_res.status();
        }
        coerced_rhs = std::move(coerced_res.value());
      }

      out_assignments->push_back(
          BoundUpdateAssignment{grp.col_idx, std::move(coerced_rhs)});
      continue;
    }

    // Subscript path assignment group (`SET doc[k1][k2] = v1, ...`).
    if (target_col.identity == IdentityKind::ALWAYS ||
        target_col.IsGenerated()) {
      return Status::Errorf(SqlState::GENERATED_ALWAYS,
                            "column \"{}\" can only be updated to DEFAULT",
                            target_col.name);
    }
    if (target_col.type.id != TypeId::JSONB) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "subscripted target in UPDATE is only supported for JSONB columns "
          "(column \"{}\" has type {})",
          target_col.name, target_col.type.Name());
    }

    const ScalarFunction* batch_fn = FunctionRegistry::Instance().LookupScalar(
        "__jsonb_subscript_assign_batch");
    if (batch_fn == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "__jsonb_subscript_assign_batch missing from FunctionRegistry");
    }

    std::vector<std::unique_ptr<BoundExpr>> batch_args;
    batch_args.push_back(std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{target_table_index, grp.col_idx}, target_col.type,
        target_col.name));

    for (const ast::UpdateAssignment* assign : grp.items) {
      if (assign->value->kind == ast::ExprKind::DEFAULT_VALUE) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "DEFAULT is not allowed in subscripted JSONB assignment");
      }

      batch_args.push_back(std::make_unique<BoundConstantExpr>(
          Value::MakeInt4(static_cast<int32_t>(assign->subscripts.size()))));

      for (const auto& sub_ast : assign->subscripts) {
        auto key_res = BindExpr(*sub_ast, ctx, LogicalType{TypeId::INVALID});
        if (!key_res.ok()) {
          return key_res.status();
        }
        std::unique_ptr<BoundExpr> bound_key = std::move(key_res.value());
        const TypeId ktid = bound_key->return_type.id;
        if (ktid == TypeId::SQL_NULL) {
          PropagateParamType(bound_key.get(), LogicalType{TypeId::TEXT},
                             ctx.params, /*allow_widen=*/false);
          bound_key =
              EnsureCast(std::move(bound_key), LogicalType{TypeId::TEXT});
        } else if (ktid != TypeId::TEXT && ktid != TypeId::INT4 &&
                   ktid != TypeId::INT8) {
          return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                                "jsonb subscript type {} is not supported",
                                bound_key->return_type.Name());
        }
        batch_args.push_back(std::move(bound_key));
      }

      auto rhs_res = BindExpr(*assign->value, ctx, LogicalType{TypeId::JSONB});
      if (!rhs_res.ok()) {
        return rhs_res.status();
      }
      auto coerced_rhs =
          CoerceForAssignment(std::move(rhs_res.value()), *assign->value,
                              LogicalType{TypeId::JSONB});
      if (!coerced_rhs.ok()) {
        return coerced_rhs.status();
      }
      batch_args.push_back(std::move(coerced_rhs.value()));
    }

    auto batch_expr = std::make_unique<BoundScalarFuncExpr>(
        batch_fn, LogicalType{TypeId::JSONB}, std::move(batch_args));
    out_assignments->push_back(
        BoundUpdateAssignment{grp.col_idx, std::move(batch_expr)});
  }

  return Status::Ok();
}

Result<BoundOnConflict> BindOnConflictClause(
    const ast::OnConflictClause& oc, const TableCatalogEntry& table,
    std::string_view target_alias, uint64_t target_table_index,
    const CatalogView& catalog, ParamBindState* params,
    const binder_detail::CteScope* cte_scope,
    binder_detail::ViewExpandState* view_state) {
  const uint32_t user_col_count = UserColumnCount(table);

  BoundOnConflict out;
  out.action = oc.action;

  const bool has_conname = !oc.constraint_name.empty();
  const bool has_cols = !oc.arbiter_elems.empty();

  if (oc.action == ast::OnConflictAction::DO_UPDATE && !has_conname &&
      !has_cols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "ON CONFLICT DO UPDATE requires inference specification or constraint "
        "name");
  }

  if (has_conname && has_cols) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "ON CONFLICT cannot specify both constraint name and column list");
  }

  if (!has_conname && !has_cols) {
    out.arbiter_kind = OnConflictArbiterKind::ANY_UNIQUE;
  } else if (has_conname) {
    const std::string pkey_name = table.EffectivePkName();
    if (!pkey_name.empty() && oc.constraint_name == pkey_name) {
      out.arbiter_kind = OnConflictArbiterKind::PRIMARY_KEY;
    } else {
      bool matched = false;
      for (const IndexCatalogEntry& idx : table.indexes) {
        if (idx.is_unique && idx.IsPlainBtree() &&
            idx.index_name == oc.constraint_name) {
          out.arbiter_kind = OnConflictArbiterKind::UNIQUE_INDEX;
          out.arbiter_index_id = idx.index_id;
          matched = true;
          break;
        }
      }
      if (!matched) {
        return Status::Error(SqlState::UNDEFINED_OBJECT,
                             "constraint \"" + oc.constraint_name +
                                 "\" for table \"" + table.table_name +
                                 "\" does not exist");
      }
    }
  } else {
    // Bind arbiter elements (plain column names and/or expression keys) plus
    // optional partial-index inference predicate `WHERE ...`.
    struct BoundArbiterElem {
      bool is_expression = false;
      uint32_t col_idx = 0;
      std::unique_ptr<BoundExpr> expr;
    };

    std::vector<BoundArbiterElem> arbiter_elems;
    arbiter_elems.reserve(oc.arbiter_elems.size());
    std::unordered_set<uint32_t> plain_arbiter_set;
    bool has_expr_arbiter = false;

    for (const ast::OnConflictArbiterElem& elem : oc.arbiter_elems) {
      if (elem.expr != nullptr) {
        has_expr_arbiter = true;
        auto bound_res = Binder::BindTableIndexExpr(table, target_table_index,
                                                    *elem.expr, catalog,
                                                    /*require_boolean=*/false);
        if (!bound_res.ok()) {
          return bound_res.status();
        }
        std::unique_ptr<BoundExpr> canonical =
            CanonicalizeExprForIndexMatch(*bound_res.value());
        arbiter_elems.push_back(
            BoundArbiterElem{true, 0, std::move(canonical)});
      } else {
        const std::optional<uint32_t> col_idx =
            table.FindColumnIndex(elem.col_name);
        if (!col_idx.has_value() || *col_idx >= user_col_count) {
          return Status::Error(SqlState::UNDEFINED_COLUMN,
                               "column \"" + elem.col_name +
                                   "\" of relation \"" + table.table_name +
                                   "\" does not exist");
        }
        if (!plain_arbiter_set.insert(*col_idx).second) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "ON CONFLICT arbiter specifies column \"" +
                                   elem.col_name + "\" more than once");
        }
        arbiter_elems.push_back(BoundArbiterElem{false, *col_idx, nullptr});
      }
    }

    std::unique_ptr<BoundExpr> bound_arbiter_where;
    if (oc.arbiter_where != nullptr) {
      auto aw_res = Binder::BindTableIndexExpr(table, target_table_index,
                                               *oc.arbiter_where, catalog,
                                               /*require_boolean=*/true);
      if (!aw_res.ok()) {
        return aw_res.status();
      }
      bound_arbiter_where = CanonicalizeExprForIndexMatch(*aw_res.value());
    }

    bool matched = false;

    // 1. Check explicit PRIMARY KEY (ignoring hidden `_rowid` on keyless
    //    tables). Plain PK has unconditional predicate `TRUE`, which any
    //    `arbiter_where` implies.
    if (!has_expr_arbiter && !table.has_hidden_rowid &&
        table.pk_col_indices.size() == plain_arbiter_set.size()) {
      bool pk_match = true;
      for (uint32_t pk_col : table.pk_col_indices) {
        if (!plain_arbiter_set.contains(pk_col)) {
          pk_match = false;
          break;
        }
      }
      if (pk_match) {
        out.arbiter_kind = OnConflictArbiterKind::PRIMARY_KEY;
        matched = true;
      }
    }

    // 2. Otherwise search unique inline indexes (plain, expression, and
    //    partial) via unordered key-element matching + `PredicateImplies`.
    if (!matched) {
      for (const IndexCatalogEntry& idx : table.indexes) {
        if (!idx.is_unique || !idx.IsInlineIndex() ||
            idx.key_columns.size() != arbiter_elems.size()) {
          continue;
        }

        // Partial-index predicate implication check: `arbiter_where` MUST
        // imply `idx.predicate` (an absent `arbiter_where` means `TRUE`, which
        // never implies a non-trivial partial index predicate).
        if (idx.HasPredicate()) {
          if (bound_arbiter_where == nullptr) {
            continue;
          }
          auto idx_pred_res = Binder::BindTableIndexExprSql(
              table, target_table_index, *idx.predicate_sql, catalog,
              /*require_boolean=*/true);
          if (!idx_pred_res.ok()) {
            return idx_pred_res.status();
          }
          std::unique_ptr<BoundExpr> idx_pred =
              CanonicalizeExprForIndexMatch(*idx_pred_res.value());
          const BoundExpr* arbiter_conj[1] = {bound_arbiter_where.get()};
          if (!PredicateImplies(arbiter_conj, *idx_pred)) {
            continue;
          }
        }

        // Unordered 1-to-1 key-element matching (plain cols and canonicalized
        // expressions).
        std::vector<bool> used_arbiter(arbiter_elems.size(), false);
        bool idx_match = true;
        for (const IndexColumnDef& kc : idx.key_columns) {
          bool kc_matched = false;
          if (!kc.is_expression) {
            for (size_t a = 0; a < arbiter_elems.size(); ++a) {
              if (!used_arbiter[a] && !arbiter_elems[a].is_expression &&
                  arbiter_elems[a].col_idx == kc.col_idx) {
                used_arbiter[a] = true;
                kc_matched = true;
                break;
              }
            }
          } else {
            auto idx_key_res = Binder::BindTableIndexExprSql(
                table, target_table_index, kc.expr_sql, catalog,
                /*require_boolean=*/false);
            if (!idx_key_res.ok()) {
              return idx_key_res.status();
            }
            std::unique_ptr<BoundExpr> idx_key =
                CanonicalizeExprForIndexMatch(*idx_key_res.value());
            for (size_t a = 0; a < arbiter_elems.size(); ++a) {
              if (!used_arbiter[a] && arbiter_elems[a].is_expression &&
                  arbiter_elems[a].expr != nullptr &&
                  BoundExprEquals(*arbiter_elems[a].expr, *idx_key)) {
                used_arbiter[a] = true;
                kc_matched = true;
                break;
              }
            }
          }
          if (!kc_matched) {
            idx_match = false;
            break;
          }
        }

        if (idx_match) {
          out.arbiter_kind = OnConflictArbiterKind::UNIQUE_INDEX;
          out.arbiter_index_id = idx.index_id;
          matched = true;
          break;
        }
      }
    }

    if (!matched) {
      return Status::Error(
          SqlState::INVALID_COLUMN_REFERENCE,
          "there is no unique or exclusion constraint matching the ON CONFLICT "
          "specification");
    }
  }

  if (oc.action == ast::OnConflictAction::DO_NOTHING) {
    return out;
  }

  // Build `DO UPDATE` binding scope exposing BOTH the target table (with
  // optional alias) and the `EXCLUDED` pseudo-table.
  out.excluded_table_index = AllocateTableIndex();

  BindContext conflict_ctx;
  conflict_ctx.allow_aggregates = false;
  conflict_ctx.params = params;
  conflict_ctx.cte_scope = cte_scope;
  conflict_ctx.catalog = catalog;
  conflict_ctx.view_expand_state = view_state;

  if (Status st = AddRelationBinding(
          &conflict_ctx,
          TableBinding{table.schema_name, table.table_name,
                       std::string(target_alias), MakeBaseTableColumns(table),
                       target_table_index});
      !st.ok()) {
    return st;
  }

  if (Status st = AddRelationBinding(
          &conflict_ctx,
          TableBinding{"", "excluded", "excluded", MakeBaseTableColumns(table),
                       out.excluded_table_index});
      !st.ok()) {
    return st;
  }

  if (Status st =
          BindUpdateAssignments(table, target_table_index, oc.assignments,
                                conflict_ctx, catalog, &out.assignments);
      !st.ok()) {
    return st;
  }

  auto where_res =
      BindBooleanPredicate(oc.where_clause.get(), conflict_ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  out.where_expr = std::move(where_res.value());

  return out;
}

Result<std::unique_ptr<BoundStatement>> BindInsert(
    const ast::InsertStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, binder_detail::ViewExpandState* view_state) {
  const bool allow_internal =
      (view_state != nullptr && view_state->allow_internal_backing_access);
  auto table_res =
      ResolveDmlTargetTable(catalog, stmt.schema_name, stmt.table_name,
                            "insert into", allow_internal);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());

  const uint32_t user_col_count = UserColumnCount(*table);
  std::vector<uint32_t> target_col_indices;

  if (stmt.columns.empty()) {
    target_col_indices.reserve(user_col_count);
    for (uint32_t i = 0; i < user_col_count; ++i) {
      target_col_indices.push_back(i);
    }
  } else {
    target_col_indices.reserve(stmt.columns.size());
    std::unordered_set<uint32_t> seen_cols;
    for (const std::string& col_name : stmt.columns) {
      const std::optional<uint32_t> col_idx = table->FindColumnIndex(col_name);
      if (!col_idx.has_value() || *col_idx >= user_col_count) {
        return Status::Error(SqlState::UNDEFINED_COLUMN,
                             "column \"" + col_name + "\" of relation \"" +
                                 table->table_name + "\" does not exist");
      }
      if (!seen_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name + "\" specified more than once");
      }
      target_col_indices.push_back(*col_idx);
    }
  }

  auto bound = std::make_unique<BoundInsert>();
  bound->table = table;
  bound->table_index = AllocateTableIndex();
  bound->column_indices = target_col_indices;

  // Build top-level `WITH [RECURSIVE]` CTE scope when `WITH ... INSERT INTO`
  // is used, storing the bound CTE definitions directly on `bound->ctes`.
  binder_detail::CteScope insert_cte_scope;
  const binder_detail::CteScope* cte_scope_ptr = nullptr;
  if (!stmt.ctes.empty()) {
    if (Status cte_st = BuildLocalCteScope(
            stmt.ctes, stmt.with_recursive, catalog, params, nullptr, nullptr,
            &insert_cte_scope, &bound->ctes, view_state);
        !cte_st.ok()) {
      return cte_st;
    }
    cte_scope_ptr = &insert_cte_scope;
  }

  // Branch 0: `INSERT INTO t DEFAULT VALUES [ON CONFLICT ...] [RETURNING ...]`.
  if (stmt.default_values) {
    if (!stmt.columns.empty()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "INSERT ... DEFAULT VALUES cannot specify a column list");
    }

    std::vector<std::unique_ptr<BoundExpr>> default_row;
    default_row.reserve(user_col_count);
    for (uint32_t c = 0; c < user_col_count; ++c) {
      auto def_res = BindColumnDefaultExprInternal(table->columns[c], catalog);
      if (!def_res.ok()) {
        return def_res.status();
      }
      default_row.push_back(std::move(def_res.value()));
    }
    bound->rows.push_back(std::move(default_row));
  } else if (stmt.query != nullptr) {
    // Branch A: `INSERT INTO t [(cols...)] <SelectStmt>` (including `WITH`,
    // `UNION`, and `VALUES ... ORDER BY / LIMIT`).
    std::vector<LogicalType> target_col_types;
    target_col_types.reserve(target_col_indices.size());
    for (uint32_t col_idx : target_col_indices) {
      target_col_types.push_back(table->columns[col_idx].type);
    }

    auto src_res =
        BindSelectNode(*stmt.query, catalog, params, cte_scope_ptr,
                       /*parent_ctx=*/nullptr, target_col_types, view_state);
    if (!src_res.ok()) {
      return src_res.status();
    }
    std::unique_ptr<BoundSelect> src_bound = std::move(src_res.value());

    if (src_bound->select_list.size() != target_col_indices.size()) {
      const std::string msg =
          src_bound->select_list.size() > target_col_indices.size()
              ? "INSERT has more expressions than target columns"
              : "INSERT has more target columns than expressions";
      return Status::Error(SqlState::SYNTAX_ERROR, msg);
    }

    bound->select_col_exprs.resize(user_col_count);
    std::vector<bool> targeted(user_col_count, false);

    for (size_t i = 0; i < target_col_indices.size(); ++i) {
      const uint32_t col_idx = target_col_indices[i];
      const ColumnDef& target_col = table->columns[col_idx];
      targeted[col_idx] = true;

      if (target_col.IsGenerated()) {
        return Status::Errorf(
            SqlState::GENERATED_ALWAYS,
            "cannot insert a non-DEFAULT value into column \"{}\"",
            target_col.name);
      }
      if (target_col.identity == IdentityKind::ALWAYS) {
        if (stmt.overriding == ast::OverridingKind::NONE) {
          return Status::Errorf(
              SqlState::GENERATED_ALWAYS,
              "cannot insert a non-DEFAULT value into column \"{}\"",
              target_col.name);
        }
        if (stmt.overriding == ast::OverridingKind::USER_VALUE) {
          auto def_res = BindColumnDefaultExprInternal(target_col, catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          bound->select_col_exprs[col_idx] = std::move(def_res.value());
        }
      } else if (target_col.identity == IdentityKind::BY_DEFAULT &&
                 stmt.overriding == ast::OverridingKind::USER_VALUE) {
        auto def_res = BindColumnDefaultExprInternal(target_col, catalog);
        if (!def_res.ok()) {
          return def_res.status();
        }
        bound->select_col_exprs[col_idx] = std::move(def_res.value());
      }

      PropagateInsertSelectParamType(src_bound.get(), i, target_col.type,
                                     params);

      const LogicalType src_type =
          src_bound->select_list[i].expr != nullptr
              ? src_bound->select_list[i].expr->return_type
              : LogicalType{TypeId::SQL_NULL};
      const bool is_str_lit = IsBareStringLiteralQueryColumn(*stmt.query, i);

      if (Status type_st = ValidateInsertSelectAssignmentType(
              target_col, src_type, is_str_lit);
          !type_st.ok()) {
        return type_st;
      }
    }

    // Populate default/identity expressions for every omitted user column so
    // `LogicalPlanner::BuildInsertPlan` evaluates them per input row.
    for (uint32_t c = 0; c < user_col_count; ++c) {
      if (!targeted[c]) {
        auto def_res =
            BindColumnDefaultExprInternal(table->columns[c], catalog);
        if (!def_res.ok()) {
          return def_res.status();
        }
        bound->select_col_exprs[c] = std::move(def_res.value());
      }
    }

    bound->source_query = std::move(src_bound);
  } else {
    // Branch B: plain `INSERT INTO t [(cols...)] VALUES (...), ...`.
    if (stmt.values_rows.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "INSERT VALUES must contain at least one row");
    }

    bound->rows.reserve(stmt.values_rows.size());

    // VALUES rows have no FROM table in scope; any ColumnRef fails with 42703.
    BindContext empty_ctx{};
    empty_ctx.params = params;
    empty_ctx.cte_scope = cte_scope_ptr;
    empty_ctx.catalog = catalog;
    empty_ctx.view_expand_state = view_state;

    for (const auto& ast_row : stmt.values_rows) {
      if (ast_row.size() != target_col_indices.size()) {
        const std::string msg =
            ast_row.size() > target_col_indices.size()
                ? "INSERT has more expressions than target columns"
                : "INSERT has more target columns than expressions";
        return Status::Error(SqlState::SYNTAX_ERROR, msg);
      }

      std::vector<std::unique_ptr<BoundExpr>> aligned_row(user_col_count);
      for (size_t i = 0; i < target_col_indices.size(); ++i) {
        const uint32_t col_idx = target_col_indices[i];
        const ColumnDef& target_col = table->columns[col_idx];

        if (ast_row[i]->kind == ast::ExprKind::DEFAULT_VALUE) {
          if (target_col.IsGenerated()) {
            aligned_row[col_idx] = std::make_unique<BoundConstantExpr>(
                Value::Null(target_col.type));
          } else {
            auto def_res = BindColumnDefaultExprInternal(target_col, catalog);
            if (!def_res.ok()) {
              return def_res.status();
            }
            aligned_row[col_idx] = std::move(def_res.value());
          }
          continue;
        }

        if (target_col.IsGenerated()) {
          return Status::Errorf(
              SqlState::GENERATED_ALWAYS,
              "cannot insert a non-DEFAULT value into column \"{}\"",
              target_col.name);
        }

        if (target_col.identity == IdentityKind::ALWAYS) {
          if (stmt.overriding == ast::OverridingKind::NONE) {
            return Status::Errorf(
                SqlState::GENERATED_ALWAYS,
                "cannot insert a non-DEFAULT value into column \"{}\"",
                target_col.name);
          }
          if (stmt.overriding == ast::OverridingKind::USER_VALUE) {
            auto def_res = BindColumnDefaultExprInternal(target_col, catalog);
            if (!def_res.ok()) {
              return def_res.status();
            }
            aligned_row[col_idx] = std::move(def_res.value());
            continue;
          }
        } else if (target_col.identity == IdentityKind::BY_DEFAULT &&
                   stmt.overriding == ast::OverridingKind::USER_VALUE) {
          auto def_res = BindColumnDefaultExprInternal(target_col, catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          aligned_row[col_idx] = std::move(def_res.value());
          continue;
        }

        auto expr_res = BindExpr(*ast_row[i], empty_ctx, target_col.type);
        if (!expr_res.ok()) {
          return expr_res.status();
        }

        auto coerced_res = CoerceForAssignment(std::move(expr_res.value()),
                                               *ast_row[i], target_col.type);
        if (!coerced_res.ok()) {
          return coerced_res.status();
        }
        aligned_row[col_idx] = std::move(coerced_res.value());
      }

      // Fill any omitted columns with their `IDENTITY` / `DEFAULT` expression
      // (or typed NULL if none), evaluated per row in `VALUES`.
      for (uint32_t c = 0; c < user_col_count; ++c) {
        if (aligned_row[c] == nullptr) {
          auto def_res =
              BindColumnDefaultExprInternal(table->columns[c], catalog);
          if (!def_res.ok()) {
            return def_res.status();
          }
          aligned_row[c] = std::move(def_res.value());
        }
      }

      bound->rows.push_back(std::move(aligned_row));
    }
  }

  // Bind table `CHECK` constraints and `GENERATED STORED` column expressions
  // for proposed-row & `DO UPDATE` enforcement.
  auto checks_res = BindTableCheckConstraints(
      *table, bound->table_index, catalog, /*include_child_local=*/true);
  if (!checks_res.ok()) {
    return checks_res.status();
  }
  bound->check_constraints = std::move(checks_res.value());

  auto gen_res =
      Binder::BindTableGeneratedCols(*table, bound->table_index, catalog);
  if (!gen_res.ok()) {
    return gen_res.status();
  }
  bound->generated_cols = std::move(gen_res.value());

  auto idx_res =
      Binder::BindTableInlineIndexes(*table, bound->table_index, catalog);
  if (!idx_res.ok()) {
    return idx_res.status();
  }
  bound->inline_indexes = std::move(idx_res.value());

  // Bind optional `ON CONFLICT` clause before `RETURNING` (`EXCLUDED` is only
  // visible inside `DO UPDATE`, never inside `RETURNING`).
  if (stmt.on_conflict.has_value()) {
    if (table->columnar_mode == ColumnarStorageMode::APPEND_ONLY) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "INSERT ... ON CONFLICT is not supported on append_only (USING pax) "
          "tables");
    }
    auto oc_res = BindOnConflictClause(*stmt.on_conflict, *table, stmt.alias,
                                       bound->table_index, catalog, params,
                                       cte_scope_ptr, view_state);
    if (!oc_res.ok()) {
      return oc_res.status();
    }
    bound->on_conflict = std::move(oc_res.value());

    // `INSERT ... ON CONFLICT DO UPDATE` can modify parent key columns and
    // trigger `ON UPDATE` referential cascades on referencing child tables,
    // and on a partitioned parent can also migrate rows across partitions
    // (deleting from the source child partition).
    if (bound->on_conflict->action == ast::OnConflictAction::DO_UPDATE) {
      auto fk_res = Binder::BindFkCascadeExprs(
          *table, catalog,
          /*root_triggers_delete=*/table->IsPartitionedParent(),
          /*root_triggers_update=*/true);
      if (!fk_res.ok()) {
        return fk_res.status();
      }
      bound->fk_cascade_exprs = std::move(fk_res).value();
    }
  }

  // Bind optional `RETURNING` clause against the target relation (including
  // optional `AS alias` and any top-level `WITH` CTEs).
  if (!stmt.returning.empty()) {
    BindContext ret_ctx;
    ret_ctx.params = params;
    ret_ctx.cte_scope = cte_scope_ptr;
    ret_ctx.catalog = catalog;
    ret_ctx.view_expand_state = view_state;
    Status ret_ctx_st = AddRelationBinding(
        &ret_ctx,
        TableBinding{table->schema_name, table->table_name, stmt.alias,
                     MakeBaseTableColumns(*table), bound->table_index});
    if (!ret_ctx_st.ok()) {
      return ret_ctx_st;
    }

    if (Status ret_st = BindReturningClause(stmt.returning, ret_ctx,
                                            &bound->returning_list);
        !ret_st.ok()) {
      return ret_st;
    }
  }

  return bound;
}

// Binds `UPDATE [schema.]table [AS alias] SET ... [WHERE ...]`:
//   - Resolves target table (`42P01`) and establishes `BindContext` with alias
//     so both `SET` RHS expressions and `WHERE` follow PostgreSQL scoping.
//   - Rejects unknown target columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate assignments to the same column (`42601`).
//   - Coerces each RHS expression to the target column's `LogicalType` using
//     `CoerceForAssignment`.
Result<std::unique_ptr<BoundStatement>> BindUpdate(
    const ast::UpdateStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, binder_detail::ViewExpandState* view_state) {
  if (stmt.assignments.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "UPDATE must specify at least one assignment");
  }

  const bool allow_internal =
      (view_state != nullptr && view_state->allow_internal_backing_access);
  auto table_res =
      ResolveDmlTargetTable(catalog, stmt.target.schema_name,
                            stmt.target.table_name, "update", allow_internal);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());
  if (table->columnar_mode == ColumnarStorageMode::APPEND_ONLY) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "UPDATE is not supported on append_only (USING pax) tables");
  }

  const uint64_t target_table_index = AllocateTableIndex();

  auto bound = std::make_unique<BoundUpdate>();
  bound->table = table;
  bound->table_index = target_table_index;

  // Build optional top-level `WITH [RECURSIVE]` CTE scope visible across
  // `FROM`, `SET`, `WHERE`, and `RETURNING` subqueries.
  binder_detail::CteScope update_cte_scope;
  const binder_detail::CteScope* cte_scope_ptr = nullptr;
  if (!stmt.ctes.empty()) {
    if (Status cte_st = BuildLocalCteScope(
            stmt.ctes, stmt.with_recursive, catalog, params, nullptr, nullptr,
            &update_cte_scope, &bound->ctes, view_state);
        !cte_st.ok()) {
      return cte_st;
    }
    cte_scope_ptr = &update_cte_scope;
  }

  BindContext ctx;
  ctx.params = params;
  ctx.cte_scope = cte_scope_ptr;
  ctx.catalog = catalog;
  ctx.view_expand_state = view_state;
  Status ctx_st = AddRelationBinding(
      &ctx,
      TableBinding{table->schema_name, table->table_name, stmt.target.alias,
                   MakeBaseTableColumns(*table), target_table_index});
  if (!ctx_st.ok()) {
    return ctx_st;
  }

  // Bind optional `FROM` table expression and merge its relation bindings and
  // output columns (preserving `JOIN ... USING` coalesced expressions) into
  // `ctx`, rejecting duplicate effective table/alias names with `42712`.
  if (stmt.from_expr != nullptr) {
    BindContext from_ctx;
    auto from_res =
        BindTableExpr(*stmt.from_expr, catalog, params, cte_scope_ptr,
                      /*parent_ctx=*/nullptr, &from_ctx,
                      /*lateral_ctx=*/nullptr,
                      /*forbidden_lateral_ctx=*/nullptr, view_state);
    if (!from_res.ok()) {
      return from_res.status();
    }
    bound->from_ref = std::move(from_res.value());

    for (const TableBinding& b : from_ctx.tables) {
      if (Status dup_st = AddTableBinding(&ctx, b); !dup_st.ok()) {
        return dup_st;
      }
    }
    for (const binder_detail::OutputColumnBinding& col : from_ctx.columns) {
      ctx.columns.push_back(
          binder_detail::OutputColumnBinding{col.name, col.expr->Clone()});
    }
  }

  if (Status st =
          BindUpdateAssignments(*table, bound->table_index, stmt.assignments,
                                ctx, catalog, &bound->assignments);
      !st.ok()) {
    return st;
  }

  auto checks_res = BindTableCheckConstraints(
      *table, bound->table_index, catalog, /*include_child_local=*/true);
  if (!checks_res.ok()) {
    return checks_res.status();
  }
  bound->check_constraints = std::move(checks_res.value());

  auto gen_res =
      Binder::BindTableGeneratedCols(*table, bound->table_index, catalog);
  if (!gen_res.ok()) {
    return gen_res.status();
  }
  bound->generated_cols = std::move(gen_res.value());

  auto idx_res =
      Binder::BindTableInlineIndexes(*table, bound->table_index, catalog);
  if (!idx_res.ok()) {
    return idx_res.status();
  }
  bound->inline_indexes = std::move(idx_res.value());

  auto fk_res = Binder::BindFkCascadeExprs(
      *table, catalog,
      /*root_triggers_delete=*/table->IsPartitionedParent(),
      /*root_triggers_update=*/true);
  if (!fk_res.ok()) {
    return fk_res.status();
  }
  bound->fk_cascade_exprs = std::move(fk_res).value();

  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  if (Status ret_st =
          BindReturningClause(stmt.returning, ctx, &bound->returning_list);
      !ret_st.ok()) {
    return ret_st;
  }

  return bound;
}

// Binds `DELETE FROM [schema.]table [AS alias] [WHERE ...] [RETURNING ...]`.
Result<std::unique_ptr<BoundStatement>> BindDelete(
    const ast::DeleteStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, binder_detail::ViewExpandState* view_state) {
  const bool allow_internal =
      (view_state != nullptr && view_state->allow_internal_backing_access);
  auto table_res = ResolveDmlTargetTable(catalog, stmt.target.schema_name,
                                         stmt.target.table_name, "delete from",
                                         allow_internal);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());
  if (table->columnar_mode == ColumnarStorageMode::APPEND_ONLY) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "DELETE is not supported on append_only (USING pax) tables");
  }

  const uint64_t target_table_index = AllocateTableIndex();

  auto bound = std::make_unique<BoundDelete>();
  bound->table = table;
  bound->table_index = target_table_index;

  // Build optional top-level `WITH [RECURSIVE]` CTE scope visible across
  // `USING`, `WHERE`, and `RETURNING` subqueries.
  binder_detail::CteScope delete_cte_scope;
  const binder_detail::CteScope* cte_scope_ptr = nullptr;
  if (!stmt.ctes.empty()) {
    if (Status cte_st = BuildLocalCteScope(
            stmt.ctes, stmt.with_recursive, catalog, params, nullptr, nullptr,
            &delete_cte_scope, &bound->ctes, view_state);
        !cte_st.ok()) {
      return cte_st;
    }
    cte_scope_ptr = &delete_cte_scope;
  }

  BindContext ctx;
  ctx.params = params;
  ctx.cte_scope = cte_scope_ptr;
  ctx.catalog = catalog;
  ctx.view_expand_state = view_state;
  Status ctx_st = AddRelationBinding(
      &ctx,
      TableBinding{table->schema_name, table->table_name, stmt.target.alias,
                   MakeBaseTableColumns(*table), target_table_index});
  if (!ctx_st.ok()) {
    return ctx_st;
  }

  // Bind optional `USING` table expression and merge its relation bindings and
  // output columns into `ctx` (rejecting duplicate effective names with `42712`).
  if (stmt.using_expr != nullptr) {
    BindContext using_ctx;
    auto using_res =
        BindTableExpr(*stmt.using_expr, catalog, params, cte_scope_ptr,
                      /*parent_ctx=*/nullptr, &using_ctx,
                      /*lateral_ctx=*/nullptr,
                      /*forbidden_lateral_ctx=*/nullptr, view_state);
    if (!using_res.ok()) {
      return using_res.status();
    }
    bound->using_ref = std::move(using_res.value());

    for (const TableBinding& b : using_ctx.tables) {
      if (Status dup_st = AddTableBinding(&ctx, b); !dup_st.ok()) {
        return dup_st;
      }
    }
    for (const binder_detail::OutputColumnBinding& col : using_ctx.columns) {
      ctx.columns.push_back(
          binder_detail::OutputColumnBinding{col.name, col.expr->Clone()});
    }
  }

  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  if (!table->check_constraints.empty()) {
    auto checks_res =
        BindTableCheckConstraints(*table, target_table_index, catalog);
    if (!checks_res.ok()) {
      return checks_res.status();
    }
    bound->check_constraints = std::move(checks_res).value();
  }

  auto fk_res =
      Binder::BindFkCascadeExprs(*table, catalog, /*root_triggers_delete=*/true,
                                 /*root_triggers_update=*/false);
  if (!fk_res.ok()) {
    return fk_res.status();
  }
  bound->fk_cascade_exprs = std::move(fk_res).value();

  auto idx_res =
      Binder::BindTableInlineIndexes(*table, target_table_index, catalog);
  if (!idx_res.ok()) {
    return idx_res.status();
  }
  bound->inline_indexes = std::move(idx_res).value();

  if (Status ret_st =
          BindReturningClause(stmt.returning, ctx, &bound->returning_list);
      !ret_st.ok()) {
    return ret_st;
  }

  return bound;
}

}  // namespace binder_detail

Result<std::shared_ptr<const FkCascadeExprMap>> Binder::BindFkCascadeExprs(
    const TableCatalogEntry& target_table, const CatalogView& catalog,
    bool root_triggers_delete, bool root_triggers_update) {
  auto expr_map = std::make_shared<FkCascadeExprMap>();
  ankerl::unordered_dense::set<uint32_t> bound_checks_for_table;
  ankerl::unordered_dense::set<uint32_t> bound_indexes_for_table;
  ankerl::unordered_dense::set<uint32_t> visited_delete;
  ankerl::unordered_dense::set<uint32_t> visited_update;

  std::vector<std::pair<uint32_t, bool>> queue;
  auto seed_target = [&](uint32_t tid) {
    if (root_triggers_delete && visited_delete.insert(tid).second) {
      queue.emplace_back(tid, true);
    }
    if (root_triggers_update && visited_update.insert(tid).second) {
      queue.emplace_back(tid, false);
    }
  };

  seed_target(target_table.table_id);
  if (target_table.IsPartitionedParent()) {
    if (auto dir = catalog.GetPartitionDirectory(target_table.table_id);
        dir != nullptr) {
      for (uint32_t child_tid : dir->all_child_ids()) {
        seed_target(child_tid);
      }
    }
  }

  for (size_t q_idx = 0; q_idx < queue.size(); ++q_idx) {
    const auto [parent_tid, is_delete_event] = queue[q_idx];
    const auto incoming_fks = catalog.ListReferencingForeignKeys(parent_tid);

    for (const auto& [child_table, fk] : incoming_fks) {
      if (child_table == nullptr) {
        continue;
      }

      const ForeignKeyAction action =
          is_delete_event ? fk.on_delete : fk.on_update;
      const uint32_t child_tid = child_table->table_id;

      if (action == ForeignKeyAction::NO_ACTION ||
          action == ForeignKeyAction::RESTRICT) {
        continue;
      }

      // Bind every synchronous inline index on `child_table` (needed for BOTH
      // `ON DELETE CASCADE` and `ON UPDATE CASCADE`/`SET NULL`/`SET DEFAULT`
      // so expression and partial indexes on cascaded child rows stay exact).
      if (bound_indexes_for_table.insert(child_tid).second) {
        auto idx_res = Binder::BindTableInlineIndexes(
            *child_table, ColumnBinding::kInvalidTableIndex, catalog);
        if (!idx_res.ok()) {
          return idx_res.status();
        }
        if (!idx_res.value().empty()) {
          (*expr_map)[child_tid].inline_indexes = std::move(idx_res).value();
        }
      }

      // `ON DELETE CASCADE` deletes child rows without mutating child columns
      // or evaluating child `CHECK`/`DEFAULT`s, but may trigger further
      // grandchild `ON DELETE` cascades.
      if (action == ForeignKeyAction::CASCADE && is_delete_event) {
        if (visited_delete.insert(child_tid).second) {
          queue.emplace_back(child_tid, true);
        }
        continue;
      }

      // `ON UPDATE CASCADE`, `SET NULL`, and `SET DEFAULT` all update child
      // rows, requiring child `CHECK` validation, child `GENERATED STORED`
      // recomputation (once per child table), and, for `SET DEFAULT`,
      // pre-bound column `DEFAULT` expressions.
      if (bound_checks_for_table.insert(child_tid).second) {
        if (!child_table->check_constraints.empty()) {
          FkCascadeTableExprs& entry = (*expr_map)[child_tid];
          entry.check_constraints.reserve(
              child_table->check_constraints.size());
          for (const CheckConstraintDef& chk : child_table->check_constraints) {
            auto ast_res =
                ParsedExprCache::Instance().GetOrParseExpr(chk.expr_sql);
            if (!ast_res.ok()) {
              return ast_res.status();
            }
            auto bound_chk = Binder::BindTableCheckExpr(
                *child_table, *ast_res.value(), catalog);
            if (!bound_chk.ok()) {
              return bound_chk.status();
            }
            entry.check_constraints.push_back(
                BoundCheckConstraint{chk.name, std::move(bound_chk).value()});
          }
        }

        auto gen_res = Binder::BindTableGeneratedCols(
            *child_table, ColumnBinding::kInvalidTableIndex, catalog);
        if (!gen_res.ok()) {
          return gen_res.status();
        }
        if (!gen_res.value().empty()) {
          (*expr_map)[child_tid].generated_cols = std::move(gen_res).value();
        }
      }

      if (action == ForeignKeyAction::SET_DEFAULT) {
        for (uint32_t col_id : fk.col_ids) {
          const auto cidx = child_table->FindColumnIndexById(col_id);
          if (!cidx.has_value()) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Binder::BindFkCascadeExprs: child FK col_id "
                                 "missing");
          }
          const ColumnDef& col = child_table->columns[*cidx];
          if (!col.default_expr_sql.has_value()) {
            continue;
          }

          FkCascadeTableExprs& entry = (*expr_map)[child_tid];
          if (entry.col_defaults.contains(col_id)) {
            continue;
          }

          auto ast_res =
              ParsedExprCache::Instance().GetOrParseExpr(*col.default_expr_sql);
          if (!ast_res.ok()) {
            return ast_res.status();
          }
          auto bound_def = Binder::BindColumnDefaultExpr(*ast_res.value(),
                                                         col.type, catalog);
          if (!bound_def.ok()) {
            return bound_def.status();
          }
          entry.col_defaults.emplace(col_id, std::move(bound_def).value());
        }
      }

      // Because this child table's rows are updated, follow any downstream
      // `ON UPDATE` FK edges originating from `child_tid`.
      if (visited_update.insert(child_tid).second) {
        queue.emplace_back(child_tid, false);
      }
    }
  }

  if (expr_map->empty()) {
    return std::shared_ptr<const FkCascadeExprMap>{};
  }
  return std::shared_ptr<const FkCascadeExprMap>(std::move(expr_map));
}

}  // namespace rocksql
