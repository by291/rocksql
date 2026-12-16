// =============================================================================
// parser/parse_dml.cpp — Protobuf-C DML (`INSERT`, `UPDATE`, `DELETE`) Parser
// =============================================================================
//
// Translates `libpg-query` `protobuf-c` DML statement nodes (`InsertStmt`,
// `UpdateStmt`, `DeleteStmt`) along with `RETURNING` and `ON CONFLICT` clauses
// into RockSQL's internal `ast::Statement` nodes.
// =============================================================================

#include "parser/parser_internal.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql::parser_detail {
namespace {

// Converts a PostgreSQL 18 `ReturningClause` (`RETURNING expr [AS alias], ...`)
// into `ast::TargetEntry` items. Rejects PG18 `RETURNING WITH (OLD/NEW ...)`
// transition options with `0A000`.
Result<std::vector<ast::TargetEntry>> ParseReturningClause(
    const PgQuery__ReturningClause& clause) {
  if (!PbNodes(clause.options, clause.n_options).empty()) {
    return Unsupported("RETURNING WITH (...) options");
  }

  const auto expr_nodes = PbNodes(clause.exprs, clause.n_exprs);
  if (expr_nodes.empty()) {
    return Unsupported("empty RETURNING clause");
  }

  std::vector<ast::TargetEntry> out;
  out.reserve(expr_nodes.size());

  for (const PgQuery__Node* t_node : expr_nodes) {
    if (t_node == nullptr ||
        t_node->node_case != PG_QUERY__NODE__NODE_RES_TARGET ||
        t_node->res_target == nullptr) {
      return Unsupported("unexpected RETURNING target node");
    }

    const PgQuery__ResTarget& rt = *t_node->res_target;
    if (!PbNodes(rt.indirection, rt.n_indirection).empty()) {
      return Unsupported("indirection in RETURNING target");
    }
    if (rt.val == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: RETURNING ResTarget missing val");
    }

    auto expr = ParseExpr(rt.val);
    if (!expr.ok()) {
      return expr.status();
    }

    out.push_back(
        ast::TargetEntry{std::move(expr.value()), std::string(PbStr(rt.name))});
  }

  return out;
}

// Converts a PostgreSQL `OnConflictClause` into `ast::OnConflictClause`.
// Supports `DO NOTHING` (with optional column-list or `ON CONSTRAINT` arbiter)
// and `DO UPDATE SET ... [WHERE ...]`. Rejects partial index arbiter
// predicates (`infer->where_clause`) and expression/collation/opclass index
// elements with `0A000`.
// Parses optional non-slice `A_Indices` subscript chain on a DML `ResTarget`
// (`SET col['a'][0] = val`). Rejects slices (`[lo:hi]`) and composite field
// indirection (`(col).f = val`) with `SQLSTATE 0A000`.
Result<std::vector<std::unique_ptr<ast::Expr>>> ParseDmlTargetSubscripts(
    const PgQuery__ResTarget& rt, std::string_view context_label) {
  std::vector<std::unique_ptr<ast::Expr>> subscripts;
  const auto ind_nodes = PbNodes(rt.indirection, rt.n_indirection);
  if (ind_nodes.empty()) {
    return subscripts;
  }

  subscripts.reserve(ind_nodes.size());
  for (const PgQuery__Node* step : ind_nodes) {
    if (step == nullptr ||
        step->node_case != PG_QUERY__NODE__NODE_A_INDICES ||
        step->a_indices == nullptr) {
      return Unsupported(
          fmt::format("composite field target in {}", context_label));
    }
    const PgQuery__AIndices& idx = *step->a_indices;
    if (idx.is_slice != 0) {
      return Unsupported(
          fmt::format("slice subscript target in {}", context_label));
    }
    if (idx.uidx == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "missing subscript expression in DML target");
    }
    auto sub_expr = ParseExpr(idx.uidx);
    if (!sub_expr.ok()) {
      return sub_expr.status();
    }
    subscripts.push_back(std::move(sub_expr.value()));
  }

  return subscripts;
}

Result<ast::OnConflictClause> ParseOnConflictClause(
    const PgQuery__OnConflictClause& clause) {
  ast::OnConflictClause out;

  switch (clause.action) {
    case PG_QUERY__ON_CONFLICT_ACTION__ONCONFLICT_NOTHING:
      out.action = ast::OnConflictAction::DO_NOTHING;
      break;
    case PG_QUERY__ON_CONFLICT_ACTION__ONCONFLICT_UPDATE:
      out.action = ast::OnConflictAction::DO_UPDATE;
      break;
    default:
      return Unsupported("unknown ON CONFLICT action");
  }

  if (clause.infer != nullptr) {
    const PgQuery__InferClause& infer = *clause.infer;

    if (infer.where_clause != nullptr) {
      auto aw = ParseExpr(infer.where_clause);
      if (!aw.ok()) {
        return aw.status();
      }
      out.arbiter_where = std::move(aw).value();
    }

    out.constraint_name = std::string(PbStr(infer.conname));

    const auto elems = PbNodes(infer.index_elems, infer.n_index_elems);
    out.arbiter_elems.reserve(elems.size());
    for (const PgQuery__Node* elem_node : elems) {
      if (elem_node == nullptr ||
          elem_node->node_case != PG_QUERY__NODE__NODE_INDEX_ELEM ||
          elem_node->index_elem == nullptr) {
        return Unsupported("unexpected ON CONFLICT arbiter element");
      }

      const PgQuery__IndexElem& elem = *elem_node->index_elem;
      if (!PbNodes(elem.collation, elem.n_collation).empty() ||
          !PbNodes(elem.opclass, elem.n_opclass).empty() ||
          !PbNodes(elem.opclassopts, elem.n_opclassopts).empty()) {
        return Unsupported("collation or opclass in ON CONFLICT arbiter");
      }
      if ((elem.ordering != PG_QUERY__SORT_BY_DIR__SORT_BY_DIR_UNDEFINED &&
           elem.ordering != PG_QUERY__SORT_BY_DIR__SORTBY_DEFAULT) ||
          (elem.nulls_ordering !=
               PG_QUERY__SORT_BY_NULLS__SORT_BY_NULLS_UNDEFINED &&
           elem.nulls_ordering !=
               PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_DEFAULT)) {
        return Unsupported("explicit ordering in ON CONFLICT arbiter");
      }

      ast::OnConflictArbiterElem target;
      if (elem.expr != nullptr) {
        auto ae = ParseExpr(elem.expr);
        if (!ae.ok()) {
          return ae.status();
        }
        target.expr = std::move(ae).value();
        if (target.expr != nullptr &&
            target.expr->kind == ast::ExprKind::COLUMN_REF) {
          const auto& cref =
              static_cast<const ast::ColumnRefExpr&>(*target.expr);
          if (cref.schema_name.empty() && cref.table_name.empty() &&
              !cref.column_name.empty()) {
            target.col_name = cref.column_name;
            target.expr.reset();
          }
        }
      } else {
        const std::string_view col_name = PbStr(elem.name);
        if (col_name.empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Parser: ON CONFLICT IndexElem missing column name");
        }
        target.col_name = std::string(col_name);
      }

      out.arbiter_elems.push_back(std::move(target));
    }
  }

  const auto targets = PbNodes(clause.target_list, clause.n_target_list);
  if (out.action == ast::OnConflictAction::DO_NOTHING) {
    if (!targets.empty() || clause.where_clause != nullptr) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "ON CONFLICT DO NOTHING cannot specify SET or WHERE");
    }
    return out;
  }

  // `DO UPDATE` requires a non-empty `SET` target list and optional `WHERE`.
  if (targets.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "ON CONFLICT DO UPDATE must specify SET assignments");
  }

  out.assignments.reserve(targets.size());
  for (const PgQuery__Node* t_node : targets) {
    if (t_node == nullptr ||
        t_node->node_case != PG_QUERY__NODE__NODE_RES_TARGET ||
        t_node->res_target == nullptr) {
      return Unsupported("unexpected ON CONFLICT DO UPDATE target node");
    }

    const PgQuery__ResTarget& rt = *t_node->res_target;
    auto subs_res = ParseDmlTargetSubscripts(rt, "ON CONFLICT DO UPDATE");
    if (!subs_res.ok()) {
      return subs_res.status();
    }

    const std::string_view col_name = PbStr(rt.name);
    if (col_name.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: ON CONFLICT DO UPDATE ResTarget missing column name");
    }
    if (rt.val == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: ON CONFLICT DO UPDATE ResTarget missing val");
    }

    auto val_expr = ParseExpr(rt.val);
    if (!val_expr.ok()) {
      return val_expr.status();
    }

    out.assignments.push_back(ast::UpdateAssignment{
        std::string(col_name), std::move(subs_res.value()),
        std::move(val_expr.value())});
  }

  if (clause.where_clause != nullptr) {
    auto where_expr = ParseExpr(clause.where_clause);
    if (!where_expr.ok()) {
      return where_expr.status();
    }
    out.where_clause = std::move(where_expr.value());
  }

  return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// DML (`INSERT`, `UPDATE`, `DELETE`) Cross-TU Entry Points
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Statement>> ParseInsertStmt(
    const PgQuery__InsertStmt& stmt) {
  ast::OverridingKind overriding = ast::OverridingKind::NONE;
  switch (stmt.override) {
    case PG_QUERY__OVERRIDING_KIND__OVERRIDING_KIND_UNDEFINED:
    case PG_QUERY__OVERRIDING_KIND__OVERRIDING_NOT_SET:
      overriding = ast::OverridingKind::NONE;
      break;
    case PG_QUERY__OVERRIDING_KIND__OVERRIDING_SYSTEM_VALUE:
      overriding = ast::OverridingKind::SYSTEM_VALUE;
      break;
    case PG_QUERY__OVERRIDING_KIND__OVERRIDING_USER_VALUE:
      overriding = ast::OverridingKind::USER_VALUE;
      break;
    default:
      return Unsupported("unknown OVERRIDING clause in INSERT");
  }

  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: InsertStmt missing relation");
  }
  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/true);
  if (!rel.ok())
    return rel.status();

  auto out = std::make_unique<ast::InsertStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->alias = std::move(rel.value().alias);
  out->overriding = overriding;

  if (stmt.with_clause != nullptr) {
    if (Status w_st = ParseWithClause(*stmt.with_clause, &out->ctes,
                                      &out->with_recursive);
        !w_st.ok()) {
      return w_st;
    }
  }

  const auto cols = PbNodes(stmt.cols, stmt.n_cols);
  if (!cols.empty()) {
    out->columns.reserve(cols.size());
    for (const PgQuery__Node* col_node : cols) {
      if (col_node == nullptr ||
          col_node->node_case != PG_QUERY__NODE__NODE_RES_TARGET ||
          col_node->res_target == nullptr) {
        return Unsupported("unexpected INSERT target node");
      }
      const PgQuery__ResTarget& rt = *col_node->res_target;
      if (!PbNodes(rt.indirection, rt.n_indirection).empty()) {
        return Unsupported("subscripted or composite field target in INSERT");
      }
      const std::string_view name = PbStr(rt.name);
      if (name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: INSERT column target missing name");
      }
      out->columns.emplace_back(name);
    }
  }

  if (stmt.select_stmt == nullptr) {
    // PostgreSQL represents `INSERT INTO tbl DEFAULT VALUES` with a null
    // `select_stmt` pointer.
    out->default_values = true;
  } else {
    if (stmt.select_stmt->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
        stmt.select_stmt->select_stmt == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: InsertStmt.selectStmt is not SelectStmt");
    }
    const PgQuery__SelectStmt& inner_sel = *stmt.select_stmt->select_stmt;

    // Keep the direct `values_rows` fast path for plain `INSERT INTO t VALUES
    // (...), ...` without clauses; route `INSERT ... SELECT`, `UNION`, `WITH`,
    // and `VALUES ... ORDER BY / LIMIT` through the full `SelectStmt` parser.
    const auto values_lists =
        PbNodes(inner_sel.values_lists, inner_sel.n_values_lists);
    const bool is_plain_values =
        !values_lists.empty() &&
        (inner_sel.op == PG_QUERY__SET_OPERATION__SETOP_NONE ||
         inner_sel.op == PG_QUERY__SET_OPERATION__SET_OPERATION_UNDEFINED) &&
        PbNodes(inner_sel.sort_clause, inner_sel.n_sort_clause).empty() &&
        inner_sel.limit_count == nullptr && inner_sel.limit_offset == nullptr &&
        inner_sel.with_clause == nullptr &&
        PbNodes(inner_sel.locking_clause, inner_sel.n_locking_clause).empty();

    if (is_plain_values) {
      auto rows_res = ParseValuesLists(values_lists);
      if (!rows_res.ok())
        return rows_res.status();
      out->values_rows = std::move(rows_res.value());
    } else {
      auto query_res =
          ParseSelectStmtNode(inner_sel, /*allow_locking_clause=*/false);
      if (!query_res.ok())
        return query_res.status();
      out->query = std::move(query_res.value());
    }
  }

  if (stmt.on_conflict_clause != nullptr) {
    auto oc_res = ParseOnConflictClause(*stmt.on_conflict_clause);
    if (!oc_res.ok())
      return oc_res.status();
    out->on_conflict = std::move(oc_res.value());
  }

  if (stmt.returning_clause != nullptr) {
    auto ret_res = ParseReturningClause(*stmt.returning_clause);
    if (!ret_res.ok())
      return ret_res.status();
    out->returning = std::move(ret_res.value());
  }

  return out;
}

// Parses `UpdateStmt`: `[WITH ctes...] UPDATE [schema.]table [AS alias] SET
// ... [FROM ...] [WHERE ...] [RETURNING ...]`. Rejects array/field
// `indirection` targets.
Result<std::unique_ptr<ast::Statement>> ParseUpdateStmt(
    const PgQuery__UpdateStmt& stmt) {
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: UpdateStmt missing relation");
  }
  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/true);
  if (!rel.ok())
    return rel.status();

  const auto targets = PbNodes(stmt.target_list, stmt.n_target_list);
  if (targets.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: UpdateStmt missing targetList");
  }

  auto out = std::make_unique<ast::UpdateStmt>();
  out->target = std::move(rel.value());

  if (stmt.with_clause != nullptr) {
    if (Status w_st = ParseWithClause(*stmt.with_clause, &out->ctes,
                                      &out->with_recursive);
        !w_st.ok()) {
      return w_st;
    }
  }

  const auto from_nodes = PbNodes(stmt.from_clause, stmt.n_from_clause);
  if (!from_nodes.empty()) {
    auto root_from = ParseTableExpr(from_nodes[0]);
    if (!root_from.ok())
      return root_from.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_from.value());
    for (size_t i = 1; i < from_nodes.size(); ++i) {
      auto next = ParseTableExpr(from_nodes[i]);
      if (!next.ok())
        return next.status();
      cur = std::make_unique<ast::JoinTableExpr>(
          ast::JoinType::CROSS, std::move(cur), std::move(next.value()));
    }
    out->from_expr = std::move(cur);
  }

  out->assignments.reserve(targets.size());

  for (const PgQuery__Node* t_node : targets) {
    if (t_node == nullptr ||
        t_node->node_case != PG_QUERY__NODE__NODE_RES_TARGET ||
        t_node->res_target == nullptr) {
      return Unsupported("unexpected UPDATE assignment target node");
    }
    const PgQuery__ResTarget& rt = *t_node->res_target;

    auto subs_res = ParseDmlTargetSubscripts(rt, "UPDATE");
    if (!subs_res.ok()) {
      return subs_res.status();
    }
    const std::string_view col_name = PbStr(rt.name);
    if (col_name.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UPDATE ResTarget missing column name");
    }
    if (rt.val == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UPDATE ResTarget missing val");
    }

    auto val_expr = ParseExpr(rt.val);
    if (!val_expr.ok())
      return val_expr.status();

    out->assignments.push_back(ast::UpdateAssignment{
        std::string(col_name), std::move(subs_res.value()),
        std::move(val_expr.value())});
  }

  if (stmt.where_clause != nullptr) {
    auto where_expr = ParseExpr(stmt.where_clause);
    if (!where_expr.ok())
      return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  if (stmt.returning_clause != nullptr) {
    auto ret_res = ParseReturningClause(*stmt.returning_clause);
    if (!ret_res.ok())
      return ret_res.status();
    out->returning = std::move(ret_res.value());
  }

  return out;
}

// Parses `DeleteStmt`: `[WITH ctes...] DELETE FROM [schema.]table [AS alias]
// [USING ...] [WHERE ...] [RETURNING ...]`.
Result<std::unique_ptr<ast::Statement>> ParseDeleteStmt(
    const PgQuery__DeleteStmt& stmt) {
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DeleteStmt missing relation");
  }
  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/true);
  if (!rel.ok())
    return rel.status();

  auto out = std::make_unique<ast::DeleteStmt>();
  out->target = std::move(rel.value());

  if (stmt.with_clause != nullptr) {
    if (Status w_st = ParseWithClause(*stmt.with_clause, &out->ctes,
                                      &out->with_recursive);
        !w_st.ok()) {
      return w_st;
    }
  }

  const auto using_nodes = PbNodes(stmt.using_clause, stmt.n_using_clause);
  if (!using_nodes.empty()) {
    auto root_using = ParseTableExpr(using_nodes[0]);
    if (!root_using.ok())
      return root_using.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_using.value());
    for (size_t i = 1; i < using_nodes.size(); ++i) {
      auto next = ParseTableExpr(using_nodes[i]);
      if (!next.ok())
        return next.status();
      cur = std::make_unique<ast::JoinTableExpr>(
          ast::JoinType::CROSS, std::move(cur), std::move(next.value()));
    }
    out->using_expr = std::move(cur);
  }

  if (stmt.where_clause != nullptr) {
    auto where_expr = ParseExpr(stmt.where_clause);
    if (!where_expr.ok())
      return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  if (stmt.returning_clause != nullptr) {
    auto ret_res = ParseReturningClause(*stmt.returning_clause);
    if (!ret_res.ok())
      return ret_res.status();
    out->returning = std::move(ret_res.value());
  }

  return out;
}

}  // namespace rocksql::parser_detail
