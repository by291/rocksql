// =============================================================================
// parser/parse_stmt.cpp — Protobuf-C Statement Dispatch, SELECT & Parser Entry
// =============================================================================
//
// Translates `libpg-query` `protobuf-c` `FROM`-clause (`TableExpr`), `WITH`
// CTE, `VALUES`, and `SELECT` nodes into RockSQL's internal AST, dispatches
// top-level `PgQuery__Node` statements across the sibling parser TUs
// (`parse_dml.cpp`, `parse_ddl.cpp`, `parse_utility.cpp`), and implements the
// public `Parser::Parse` / `Parser::ParseExpr` entry points.
// =============================================================================

#include "parser/parser.hpp"
#include "parser/parser_internal.hpp"

#include <fmt/format.h>
#include <pg_query.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql {
namespace parser_detail {
namespace {

// -----------------------------------------------------------------------------
// FROM-Clause `TableExpr` Helpers
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::TableExpr>> ParseRangeVarTableExpr(
    const PgQuery__RangeVar& rv) {
  auto ref = ParseRangeVar(rv, /*allow_alias=*/true);
  if (!ref.ok())
    return ref.status();
  return std::make_unique<ast::TableRefExpr>(std::move(ref.value()));
}

Result<std::unique_ptr<ast::TableExpr>> ParseRangeSubselect(
    const PgQuery__RangeSubselect& sub) {
  const bool is_lateral = (sub.lateral != 0);

  if (sub.alias == nullptr || PbStr(sub.alias->aliasname).empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "subquery in FROM must have an alias");
  }
  std::string alias_name(PbStr(sub.alias->aliasname));

  std::vector<std::string> col_aliases;
  const auto alias_cols = PbNodes(sub.alias->colnames, sub.alias->n_colnames);
  if (!alias_cols.empty()) {
    col_aliases.reserve(alias_cols.size());
    for (const PgQuery__Node* col_node : alias_cols) {
      auto col_name = ExtractPgStringNode(col_node);
      if (!col_name.ok())
        return col_name.status();
      col_aliases.push_back(std::move(col_name.value()));
    }
  }

  if (sub.subquery == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RangeSubselect missing subquery");
  }
  if (sub.subquery->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      sub.subquery->select_stmt == nullptr) {
    return Unsupported("non-SELECT subquery in FROM");
  }

  auto inner_sel = ParseSelectStmtNode(*sub.subquery->select_stmt,
                                       /*allow_locking_clause=*/false);
  if (!inner_sel.ok())
    return inner_sel.status();

  return std::make_unique<ast::SubqueryTableExpr>(
      std::move(inner_sel.value()), std::move(alias_name),
      std::move(col_aliases), is_lateral);
}

Result<std::unique_ptr<ast::TableExpr>> ParseRangeFunction(
    const PgQuery__RangeFunction& rf) {
  const bool is_lateral = (rf.lateral != 0);
  const bool with_ordinality = (rf.ordinality != 0);
  if (rf.is_rowsfrom)
    return Unsupported("ROWS FROM table function");

  const auto funcs = PbNodes(rf.functions, rf.n_functions);
  if (funcs.size() != 1) {
    return Unsupported("multi-function RangeFunction");
  }
  if (funcs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null RangeFunction item");
  }

  // Extract the `(func_expr, func_coldeflist)` pair emitted by `libpg-query`.
  // PostgreSQL attaches column definition lists either on the inner item pair
  // (`FROM fn(...) AS (a int, b text)`) or on the outer `RangeFunction`
  // (`FROM fn(...) AS alias(a int, b text)`).
  std::vector<const PgQuery__Node*> raw_coldefs;
  const auto outer_coldefs = PbNodes(rf.coldeflist, rf.n_coldeflist);
  raw_coldefs.insert(raw_coldefs.end(), outer_coldefs.begin(),
                     outer_coldefs.end());

  const PgQuery__Node* fc_node = funcs[0];
  if (fc_node->node_case == PG_QUERY__NODE__NODE_LIST &&
      fc_node->list != nullptr) {
    const auto pair_items =
        PbNodes(fc_node->list->items, fc_node->list->n_items);
    if (pair_items.empty() || pair_items[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: empty RangeFunction item list");
    }
    fc_node = pair_items[0];
    if (pair_items.size() >= 2 && pair_items[1] != nullptr &&
        pair_items[1]->node_case == PG_QUERY__NODE__NODE_LIST &&
        pair_items[1]->list != nullptr) {
      const auto inner_coldefs =
          PbNodes(pair_items[1]->list->items, pair_items[1]->list->n_items);
      if (!inner_coldefs.empty()) {
        if (!raw_coldefs.empty()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "column definition list cannot be specified multiple times");
        }
        raw_coldefs.insert(raw_coldefs.end(), inner_coldefs.begin(),
                           inner_coldefs.end());
      }
    }
  }

  if (fc_node->node_case != PG_QUERY__NODE__NODE_FUNC_CALL ||
      fc_node->func_call == nullptr) {
    return Unsupported("non-FuncCall in RangeFunction");
  }

  const PgQuery__FuncCall& fc = *fc_node->func_call;
  const auto funcname_nodes = PbNodes(fc.funcname, fc.n_funcname);
  if (funcname_nodes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RangeFunction FuncCall missing funcname");
  }

  auto qname =
      ExtractPgQualifiedName(funcname_nodes, "multi-part table function name");
  if (!qname.ok())
    return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported(fmt::format("schema-qualified table function '{}.{}'",
                                   qname.value().schema, qname.value().name));
  }

  // Defer table-function resolution and column-alias arity validation to
  // `Binder` via `FunctionRegistry::Instance().LookupTable(...)` so new
  // built-in multi-column table functions require zero Parser edits.
  const std::string func_name = ToLowerAscii(qname.value().name);

  const auto raw_args = PbNodes(fc.args, fc.n_args);
  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(raw_args.size());
  for (const PgQuery__Node* a_node : raw_args) {
    auto a_res = ParseExpr(a_node);
    if (!a_res.ok())
      return a_res.status();
    args.push_back(std::move(a_res.value()));
  }

  // Parse optional typed column definition list (`ColumnDef` nodes).
  std::vector<ast::TableFuncColDef> col_defs;
  col_defs.reserve(raw_coldefs.size());
  for (const PgQuery__Node* cd_node : raw_coldefs) {
    if (cd_node == nullptr ||
        cd_node->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
        cd_node->column_def == nullptr) {
      return Unsupported("unexpected node in table function column definition");
    }
    const PgQuery__ColumnDef& cd = *cd_node->column_def;
    const std::string_view col_name = PbStr(cd.colname);
    if (col_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column definition missing column name");
    }
    if (cd.type_name == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column definition missing data type");
    }
    auto type_ref = ParseTypeRef(*cd.type_name);
    if (!type_ref.ok()) {
      return type_ref.status();
    }
    col_defs.push_back(ast::TableFuncColDef{std::string(col_name),
                                            std::move(type_ref.value())});
  }

  // Leave `alias_name` empty when no explicit `AS alias` clause was written so
  // `Binder::BindTableFuncExpr` can distinguish unaliased 1-column table
  // functions (which keep their bind-defined column name) from aliased ones
  // (`FROM fn(...) AS g`, which renames the single output column to `g`).
  std::string alias_name;
  std::vector<std::string> col_aliases;
  if (rf.alias != nullptr) {
    const std::string_view an = PbStr(rf.alias->aliasname);
    if (!an.empty()) {
      alias_name = std::string(an);
    }
    const auto colnames = PbNodes(rf.alias->colnames, rf.alias->n_colnames);
    col_aliases.reserve(colnames.size());
    for (const PgQuery__Node* col_node : colnames) {
      auto cn = ExtractPgStringNode(col_node);
      if (!cn.ok())
        return cn.status();
      col_aliases.push_back(std::move(cn.value()));
    }
  }

  // Note: PostgreSQL permits combining an inner `coldeflist` with an outer
  // column alias list (e.g., `FROM jsonb_to_recordset(j) AS (a INT) WITH
  // ORDINALITY AS t(x, ord)`), while `col_defs` and `col_aliases` on the outer
  // `RangeFunction` are mutually exclusive in the grammar.
  if (!outer_coldefs.empty() && !col_aliases.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "cannot specify both a column alias list and a column definition list");
  }

  return std::make_unique<ast::TableFuncExpr>(
      func_name, std::move(args), std::move(alias_name), std::move(col_aliases),
      is_lateral, with_ordinality, std::move(col_defs));
}

Result<std::unique_ptr<ast::TableExpr>> ParseJoinExpr(
    const PgQuery__JoinExpr& join) {
  if (join.is_natural)
    return Unsupported("NATURAL JOIN");
  if (join.alias != nullptr)
    return Unsupported("alias on JOIN expression");
  if (join.join_using_alias != nullptr)
    return Unsupported("JOIN USING alias");

  if (join.larg == nullptr || join.rarg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JoinExpr missing larg or rarg");
  }

  auto left = ParseTableExpr(join.larg);
  if (!left.ok())
    return left.status();
  auto right = ParseTableExpr(join.rarg);
  if (!right.ok())
    return right.status();

  const bool has_quals = (join.quals != nullptr);
  const auto using_nodes = PbNodes(join.using_clause, join.n_using_clause);
  const bool has_using = !using_nodes.empty();
  if (has_quals && has_using) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot specify both ON and USING in JOIN");
  }

  ast::JoinType jtype;
  switch (join.jointype) {
    case PG_QUERY__JOIN_TYPE__JOIN_INNER:
      // PostgreSQL emits `JOIN_INNER` with neither `quals` nor `using_clause`
      // for `a CROSS JOIN b`.
      jtype = (!has_quals && !has_using) ? ast::JoinType::CROSS
                                         : ast::JoinType::INNER;
      break;
    case PG_QUERY__JOIN_TYPE__JOIN_LEFT:
      jtype = ast::JoinType::LEFT;
      break;
    case PG_QUERY__JOIN_TYPE__JOIN_RIGHT:
      jtype = ast::JoinType::RIGHT;
      break;
    case PG_QUERY__JOIN_TYPE__JOIN_FULL:
      jtype = ast::JoinType::FULL;
      break;
    default:
      return Unsupported(fmt::format(
          "join type '{}'",
          PbEnumName(pg_query__join_type__descriptor, join.jointype)));
  }

  std::unique_ptr<ast::Expr> cond;
  if (has_quals) {
    auto cond_res = ParseExpr(join.quals);
    if (!cond_res.ok())
      return cond_res.status();
    cond = std::move(cond_res.value());
  }

  std::vector<std::string> using_cols;
  if (has_using) {
    using_cols.reserve(using_nodes.size());
    for (const PgQuery__Node* u_node : using_nodes) {
      auto col_name = ExtractPgStringNode(u_node);
      if (!col_name.ok())
        return col_name.status();
      using_cols.push_back(std::move(col_name.value()));
    }
  }

  return std::make_unique<ast::JoinTableExpr>(
      jtype, std::move(left.value()), std::move(right.value()), std::move(cond),
      std::move(using_cols));
}

// Parses optional `ORDER BY`, `LIMIT`, and `OFFSET` clauses attached to a
// `SelectStmt` (shared across plain queries, `VALUES`, and `UNION` roots).
Status ParseOrderAndLimit(const PgQuery__SelectStmt& stmt,
                          ast::SelectStmt* out) {
  const auto sort_nodes = PbNodes(stmt.sort_clause, stmt.n_sort_clause);
  if (!sort_nodes.empty()) {
    out->order_by.reserve(sort_nodes.size());
    for (const PgQuery__Node* s_node : sort_nodes) {
      if (s_node == nullptr ||
          s_node->node_case != PG_QUERY__NODE__NODE_SORT_BY ||
          s_node->sort_by == nullptr) {
        return Unsupported("unexpected node in ORDER BY");
      }
      const PgQuery__SortBy& sb = *s_node->sort_by;

      bool is_desc = false;
      switch (sb.sortby_dir) {
        case PG_QUERY__SORT_BY_DIR__SORTBY_DESC:
          is_desc = true;
          break;
        case PG_QUERY__SORT_BY_DIR__SORT_BY_DIR_UNDEFINED:
        case PG_QUERY__SORT_BY_DIR__SORTBY_DEFAULT:
        case PG_QUERY__SORT_BY_DIR__SORTBY_ASC:
          is_desc = false;
          break;
        default:
          return Unsupported("ORDER BY ... USING operator");
      }

      std::optional<bool> nulls_first;
      switch (sb.sortby_nulls) {
        case PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_FIRST:
          nulls_first = true;
          break;
        case PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_LAST:
          nulls_first = false;
          break;
        case PG_QUERY__SORT_BY_NULLS__SORT_BY_NULLS_UNDEFINED:
        case PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_DEFAULT:
          break;
        default:
          return Unsupported("unknown ORDER BY NULLS directive");
      }

      if (sb.node == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: SortBy missing node");
      }
      auto expr_res = ParseExpr(sb.node);
      if (!expr_res.ok())
        return expr_res.status();

      out->order_by.push_back(
          ast::OrderByItem{std::move(expr_res.value()), is_desc, nulls_first});
    }
  }

  if (stmt.limit_count != nullptr) {
    auto lim_res = ParseExpr(stmt.limit_count);
    if (!lim_res.ok())
      return lim_res.status();
    out->limit = std::move(lim_res.value());
  }
  if (stmt.limit_offset != nullptr) {
    auto off_res = ParseExpr(stmt.limit_offset);
    if (!off_res.ok())
      return off_res.status();
    out->offset = std::move(off_res.value());
  }
  return Status::Ok();
}

Result<std::unique_ptr<ast::Statement>> ParseSelectStmt(
    const PgQuery__SelectStmt& stmt) {
  auto res = ParseSelectStmtNode(stmt, /*allow_locking_clause=*/true);
  if (!res.ok())
    return res.status();
  return std::move(res.value());
}

// RAII guard guaranteeing `pg_query_free_protobuf_parse_result` runs on every
// exit path.
struct PgProtobufParseResultGuard {
  PgQueryProtobufParseResult result{};

  explicit PgProtobufParseResultGuard(const char* sql) noexcept
      : result(pg_query_parse_protobuf(sql)) {}

  ~PgProtobufParseResultGuard() { pg_query_free_protobuf_parse_result(result); }

  PgProtobufParseResultGuard(const PgProtobufParseResultGuard&) = delete;
  PgProtobufParseResultGuard& operator=(const PgProtobufParseResultGuard&) =
      delete;
};

// RAII guard guaranteeing `pg_query__parse_result__free_unpacked` releases the
// unpacked `protobuf-c` AST tree on every exit path.
struct PgUnpackedParseResultGuard {
  PgQuery__ParseResult* msg = nullptr;

  PgUnpackedParseResultGuard(const uint8_t* data, size_t len) noexcept
      : msg(pg_query__parse_result__unpack(nullptr, len, data)) {}

  ~PgUnpackedParseResultGuard() {
    if (msg != nullptr) {
      pg_query__parse_result__free_unpacked(msg, nullptr);
    }
  }

  PgUnpackedParseResultGuard(const PgUnpackedParseResultGuard&) = delete;
  PgUnpackedParseResultGuard& operator=(const PgUnpackedParseResultGuard&) =
      delete;
};

// Parses `SelectStmt.locking_clause` (`FOR UPDATE`, `FOR NO KEY UPDATE`,
// `FOR SHARE`, `FOR KEY SHARE`, optional `OF tbl [, ...]`, and optional
// `NOWAIT` / `SKIP LOCKED`).
Status ParseLockingClauses(std::span<PgQuery__Node* const> locking_nodes,
                           std::vector<ast::LockingClause>* out_clauses) {
  out_clauses->reserve(locking_nodes.size());

  for (const PgQuery__Node* lc_node : locking_nodes) {
    if (lc_node == nullptr ||
        lc_node->node_case != PG_QUERY__NODE__NODE_LOCKING_CLAUSE ||
        lc_node->locking_clause == nullptr) {
      return Unsupported("unexpected node in locking_clause");
    }

    const PgQuery__LockingClause& lc = *lc_node->locking_clause;
    ast::LockingClause clause;

    switch (lc.strength) {
      case PG_QUERY__LOCK_CLAUSE_STRENGTH__LCS_FORUPDATE:
      case PG_QUERY__LOCK_CLAUSE_STRENGTH__LCS_FORNOKEYUPDATE:
        clause.mode = RowLockMode::EXCLUSIVE;
        break;
      case PG_QUERY__LOCK_CLAUSE_STRENGTH__LCS_FORSHARE:
      case PG_QUERY__LOCK_CLAUSE_STRENGTH__LCS_FORKEYSHARE:
        clause.mode = RowLockMode::SHARE;
        break;
      default:
        return Unsupported(
            fmt::format("row locking strength '{}'",
                        PbEnumName(pg_query__lock_clause_strength__descriptor,
                                   lc.strength)));
    }

    switch (lc.wait_policy) {
      case PG_QUERY__LOCK_WAIT_POLICY__LOCK_WAIT_POLICY_UNDEFINED:
      case PG_QUERY__LOCK_WAIT_POLICY__LockWaitBlock:
        clause.wait_policy = LockWaitPolicy::BLOCK;
        break;
      case PG_QUERY__LOCK_WAIT_POLICY__LockWaitError:
        clause.wait_policy = LockWaitPolicy::NOWAIT;
        break;
      case PG_QUERY__LOCK_WAIT_POLICY__LockWaitSkip:
        clause.wait_policy = LockWaitPolicy::SKIP_LOCKED;
        break;
      default:
        return Unsupported(
            fmt::format("row locking wait policy '{}'",
                        PbEnumName(pg_query__lock_wait_policy__descriptor,
                                   lc.wait_policy)));
    }

    const auto rel_nodes = PbNodes(lc.locked_rels, lc.n_locked_rels);
    clause.locked_rels.reserve(rel_nodes.size());
    for (const PgQuery__Node* rel_node : rel_nodes) {
      if (rel_node == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: null relation node in FOR UPDATE/SHARE OF");
      }

      if (rel_node->node_case == PG_QUERY__NODE__NODE_RANGE_VAR &&
          rel_node->range_var != nullptr) {
        const PgQuery__RangeVar& rv = *rel_node->range_var;
        if (!PbStr(rv.catalogname).empty() || !PbStr(rv.schemaname).empty()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "FOR UPDATE/SHARE OF must not specify a schema or database name");
        }
        if (!rv.inh) {
          return Unsupported("ONLY modifier in FOR UPDATE/SHARE OF");
        }
        const std::string_view relname = PbStr(rv.relname);
        if (relname.empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Parser: RangeVar in FOR UPDATE/SHARE OF missing relname");
        }
        clause.locked_rels.emplace_back(relname);
      } else if (rel_node->node_case == PG_QUERY__NODE__NODE_STRING &&
                 rel_node->string != nullptr) {
        clause.locked_rels.emplace_back(PbStr(rel_node->string->sval));
      } else {
        return Unsupported(
            fmt::format("relation target '{}' in FOR UPDATE/SHARE OF",
                        PbNodeTypeName(rel_node)));
      }
    }

    out_clauses->push_back(std::move(clause));
  }

  return Status::Ok();
}

// Recursively lowers a PostgreSQL `GROUP BY` element (`GroupingSet`,
// composite `RowExpr`, or ordinary scalar expression) into `ast::GroupingSetItem`.
Result<ast::GroupingSetItem> ParseGroupingSetNode(const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null GROUP BY element");
  }

  if (node->node_case == PG_QUERY__NODE__NODE_GROUPING_SET) {
    if (node->grouping_set == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: null GroupingSet payload");
    }
    const PgQuery__GroupingSet& gs = *node->grouping_set;
    const auto content = PbNodes(gs.content, gs.n_content);

    ast::GroupingSetItem item;
    switch (gs.kind) {
      case PG_QUERY__GROUPING_SET_KIND__GROUPING_SET_EMPTY:
        item.kind = ast::GroupingSetKind::EMPTY;
        return item;

      case PG_QUERY__GROUPING_SET_KIND__GROUPING_SET_SIMPLE: {
        item.kind = ast::GroupingSetKind::SIMPLE;
        item.exprs.reserve(content.size());
        for (const PgQuery__Node* c : content) {
          if (c != nullptr && c->node_case == PG_QUERY__NODE__NODE_ROW_EXPR &&
              c->row_expr != nullptr) {
            const auto row_args =
                PbNodes(c->row_expr->args, c->row_expr->n_args);
            for (const PgQuery__Node* ra : row_args) {
              auto expr_res = ParseExpr(ra);
              if (!expr_res.ok())
                return expr_res.status();
              item.exprs.push_back(std::move(expr_res.value()));
            }
          } else {
            auto expr_res = ParseExpr(c);
            if (!expr_res.ok())
              return expr_res.status();
            item.exprs.push_back(std::move(expr_res.value()));
          }
        }
        return item;
      }

      case PG_QUERY__GROUPING_SET_KIND__GROUPING_SET_ROLLUP:
        item.kind = ast::GroupingSetKind::ROLLUP;
        break;

      case PG_QUERY__GROUPING_SET_KIND__GROUPING_SET_CUBE:
        item.kind = ast::GroupingSetKind::CUBE;
        break;

      case PG_QUERY__GROUPING_SET_KIND__GROUPING_SET_SETS:
        item.kind = ast::GroupingSetKind::SETS;
        break;

      default:
        return Unsupported("unknown GROUPING SET kind");
    }

    item.children.reserve(content.size());
    for (const PgQuery__Node* c : content) {
      auto child_res = ParseGroupingSetNode(c);
      if (!child_res.ok())
        return child_res.status();
      item.children.push_back(std::move(child_res.value()));
    }
    return item;
  }

  // Composite `(a, b)` inside `ROLLUP((a, b), c)` or `CUBE((a, b), c)` arrives
  // as a `RowExpr` in PostgreSQL's grammar.
  if (node->node_case == PG_QUERY__NODE__NODE_ROW_EXPR &&
      node->row_expr != nullptr) {
    ast::GroupingSetItem item;
    item.kind = ast::GroupingSetKind::SIMPLE;
    const auto row_args = PbNodes(node->row_expr->args, node->row_expr->n_args);
    item.exprs.reserve(row_args.size());
    for (const PgQuery__Node* ra : row_args) {
      auto expr_res = ParseExpr(ra);
      if (!expr_res.ok())
        return expr_res.status();
      item.exprs.push_back(std::move(expr_res.value()));
    }
    return item;
  }

  auto expr_res = ParseExpr(node);
  if (!expr_res.ok())
    return expr_res.status();
  ast::GroupingSetItem item;
  item.kind = ast::GroupingSetKind::SIMPLE;
  item.exprs.push_back(std::move(expr_res.value()));
  return item;
}

}  // namespace

// -----------------------------------------------------------------------------
// Cross-TU `FROM`, `VALUES`, `WITH` & Statement Dispatch Entry Points
// -----------------------------------------------------------------------------

// Recursively converts a `FROM`-clause item (`RangeVar`, `RangeSubselect`,
// `RangeFunction`, or `JoinExpr`) into `ast::TableExpr`.
Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(
    const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null PostgreSQL FROM item node");
  }

  switch (node->node_case) {
    case PG_QUERY__NODE__NODE_RANGE_VAR:
      if (node->range_var == nullptr)
        break;
      return ParseRangeVarTableExpr(*node->range_var);

    case PG_QUERY__NODE__NODE_RANGE_SUBSELECT:
      if (node->range_subselect == nullptr)
        break;
      return ParseRangeSubselect(*node->range_subselect);

    case PG_QUERY__NODE__NODE_RANGE_FUNCTION:
      if (node->range_function == nullptr)
        break;
      return ParseRangeFunction(*node->range_function);

    case PG_QUERY__NODE__NODE_JOIN_EXPR:
      if (node->join_expr == nullptr)
        break;
      return ParseJoinExpr(*node->join_expr);

    case PG_QUERY__NODE__NODE_JSON_TABLE:
      if (node->json_table == nullptr)
        break;
      return ParseJsonTable(*node->json_table);

    default:
      return Unsupported(fmt::format("FROM item '{}'", PbNodeTypeName(node)));
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "Parser: null payload for FROM item '{}'",
                        PbNodeTypeName(node));
}

// Parses `SelectStmt.values_lists` into expression rows shared between
// `INSERT INTO ... VALUES` and standalone `VALUES (...)` queries.
Result<std::vector<std::vector<std::unique_ptr<ast::Expr>>>> ParseValuesLists(
    std::span<PgQuery__Node* const> values_lists) {
  std::vector<std::vector<std::unique_ptr<ast::Expr>>> rows;
  rows.reserve(values_lists.size());

  for (const PgQuery__Node* row_node : values_lists) {
    if (row_node == nullptr ||
        row_node->node_case != PG_QUERY__NODE__NODE_LIST ||
        row_node->list == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: expected List for VALUES row");
    }

    const auto items = PbNodes(row_node->list->items, row_node->list->n_items);
    if (items.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "VALUES row cannot be empty");
    }

    std::vector<std::unique_ptr<ast::Expr>> row_exprs;
    row_exprs.reserve(items.size());
    for (const PgQuery__Node* val_node : items) {
      auto expr = ParseExpr(val_node);
      if (!expr.ok())
        return expr.status();
      row_exprs.push_back(std::move(expr.value()));
    }
    rows.push_back(std::move(row_exprs));
  }

  return rows;
}

// Parses `WithClause` (`WITH [RECURSIVE] ...`) into `ast::CteDef` entries,
// decoding `[NOT] MATERIALIZED` hints cleanly. Rejects `SEARCH`/`CYCLE`
// clauses and non-`SELECT` (DML) CTE bodies with SQLSTATE `0A000`.
Status ParseWithClause(const PgQuery__WithClause& with_clause,
                       std::vector<ast::CteDef>* out_ctes,
                       bool* out_with_recursive) {
  if (out_with_recursive != nullptr) {
    *out_with_recursive = with_clause.recursive;
  }

  const auto ctes = PbNodes(with_clause.ctes, with_clause.n_ctes);
  if (ctes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: WithClause missing ctes array");
  }

  out_ctes->reserve(ctes.size());
  for (const PgQuery__Node* cte_node : ctes) {
    if (cte_node == nullptr ||
        cte_node->node_case != PG_QUERY__NODE__NODE_COMMON_TABLE_EXPR ||
        cte_node->common_table_expr == nullptr) {
      return Unsupported("unexpected node inside WithClause.ctes");
    }
    const PgQuery__CommonTableExpr& cte = *cte_node->common_table_expr;

    if (cte.search_clause != nullptr)
      return Unsupported("CTE SEARCH clause");
    if (cte.cycle_clause != nullptr)
      return Unsupported("CTE CYCLE clause");

    ast::CteMaterialize mat = ast::CteMaterialize::DEFAULT;
    switch (cte.ctematerialized) {
      case PG_QUERY__CTEMATERIALIZE__CTEMATERIALIZE_UNDEFINED:
      case PG_QUERY__CTEMATERIALIZE__CTEMaterializeDefault:
        mat = ast::CteMaterialize::DEFAULT;
        break;
      case PG_QUERY__CTEMATERIALIZE__CTEMaterializeAlways:
        mat = ast::CteMaterialize::MATERIALIZED;
        break;
      case PG_QUERY__CTEMATERIALIZE__CTEMaterializeNever:
        mat = ast::CteMaterialize::NOT_MATERIALIZED;
        break;
      default:
        return Unsupported("unknown CTE materialization modifier");
    }

    const std::string_view ctename = PbStr(cte.ctename);
    if (ctename.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CommonTableExpr missing ctename");
    }

    std::vector<std::string> col_aliases;
    const auto alias_cols = PbNodes(cte.aliascolnames, cte.n_aliascolnames);
    if (!alias_cols.empty()) {
      col_aliases.reserve(alias_cols.size());
      for (const PgQuery__Node* col_node : alias_cols) {
        auto col_name = ExtractPgStringNode(col_node);
        if (!col_name.ok())
          return col_name.status();
        col_aliases.push_back(std::move(col_name.value()));
      }
    }

    if (cte.ctequery == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CommonTableExpr missing ctequery");
    }
    if (cte.ctequery->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
        cte.ctequery->select_stmt == nullptr) {
      return Unsupported("non-SELECT CTE body");
    }

    auto cte_query = ParseSelectStmtNode(*cte.ctequery->select_stmt,
                                         /*allow_locking_clause=*/false);
    if (!cte_query.ok())
      return cte_query.status();

    out_ctes->emplace_back(std::string(ctename), std::move(col_aliases),
                           std::move(cte_query.value()), mat,
                           cte.cterecursive != 0);
  }

  return Status::Ok();
}

Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(
    const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null PostgreSQL statement node");
  }

  switch (node->node_case) {
    case PG_QUERY__NODE__NODE_SELECT_STMT:
      if (node->select_stmt == nullptr)
        break;
      return ParseSelectStmt(*node->select_stmt);

    case PG_QUERY__NODE__NODE_INSERT_STMT:
      if (node->insert_stmt == nullptr)
        break;
      return ParseInsertStmt(*node->insert_stmt);

    case PG_QUERY__NODE__NODE_UPDATE_STMT:
      if (node->update_stmt == nullptr)
        break;
      return ParseUpdateStmt(*node->update_stmt);

    case PG_QUERY__NODE__NODE_DELETE_STMT:
      if (node->delete_stmt == nullptr)
        break;
      return ParseDeleteStmt(*node->delete_stmt);

    case PG_QUERY__NODE__NODE_CREATE_STMT:
      if (node->create_stmt == nullptr)
        break;
      return ParseCreateStmt(*node->create_stmt);

    case PG_QUERY__NODE__NODE_INDEX_STMT:
      if (node->index_stmt == nullptr)
        break;
      return ParseIndexStmt(*node->index_stmt);

    case PG_QUERY__NODE__NODE_DROP_STMT:
      if (node->drop_stmt == nullptr)
        break;
      return ParseDropStmt(*node->drop_stmt);

    case PG_QUERY__NODE__NODE_CREATE_STATS_STMT:
      if (node->create_stats_stmt == nullptr)
        break;
      return ParseCreateStatsStmt(*node->create_stats_stmt);

    case PG_QUERY__NODE__NODE_TRANSACTION_STMT:
      if (node->transaction_stmt == nullptr)
        break;
      return ParseTransactionStmt(*node->transaction_stmt);

    case PG_QUERY__NODE__NODE_VARIABLE_SET_STMT:
      if (node->variable_set_stmt == nullptr)
        break;
      return ParseVariableSetStmt(*node->variable_set_stmt);

    case PG_QUERY__NODE__NODE_VARIABLE_SHOW_STMT:
      if (node->variable_show_stmt == nullptr)
        break;
      return ParseVariableShowStmt(*node->variable_show_stmt);

    case PG_QUERY__NODE__NODE_EXPLAIN_STMT:
      if (node->explain_stmt == nullptr)
        break;
      return ParseExplainStmt(*node->explain_stmt);

    case PG_QUERY__NODE__NODE_VACUUM_STMT:
      if (node->vacuum_stmt == nullptr)
        break;
      return ParseVacuumStmt(*node->vacuum_stmt);

    case PG_QUERY__NODE__NODE_CREATE_SEQ_STMT:
      if (node->create_seq_stmt == nullptr)
        break;
      return ParseCreateSeqStmt(*node->create_seq_stmt);

    case PG_QUERY__NODE__NODE_ALTER_SEQ_STMT:
      if (node->alter_seq_stmt == nullptr)
        break;
      return ParseAlterSeqStmt(*node->alter_seq_stmt);

    case PG_QUERY__NODE__NODE_ALTER_TABLE_STMT:
      if (node->alter_table_stmt == nullptr)
        break;
      return ParseAlterTableStmt(*node->alter_table_stmt);

    case PG_QUERY__NODE__NODE_RENAME_STMT:
      if (node->rename_stmt == nullptr)
        break;
      return ParseRenameStmt(*node->rename_stmt);

    case PG_QUERY__NODE__NODE_TRUNCATE_STMT:
      if (node->truncate_stmt == nullptr)
        break;
      return ParseTruncateStmt(*node->truncate_stmt);

    case PG_QUERY__NODE__NODE_CREATE_TABLE_AS_STMT:
      if (node->create_table_as_stmt == nullptr)
        break;
      return ParseCreateTableAsStmt(*node->create_table_as_stmt);

    case PG_QUERY__NODE__NODE_REFRESH_MAT_VIEW_STMT:
      if (node->refresh_mat_view_stmt == nullptr)
        break;
      return ParseRefreshMatViewStmt(*node->refresh_mat_view_stmt);

    case PG_QUERY__NODE__NODE_CREATE_SCHEMA_STMT:
      if (node->create_schema_stmt == nullptr)
        break;
      return ParseCreateSchemaStmt(*node->create_schema_stmt);

    case PG_QUERY__NODE__NODE_VIEW_STMT:
      if (node->view_stmt == nullptr)
        break;
      return ParseViewStmt(*node->view_stmt);

    case PG_QUERY__NODE__NODE_COMPOSITE_TYPE_STMT:
      if (node->composite_type_stmt == nullptr)
        break;
      return ParseCompositeTypeStmt(*node->composite_type_stmt);

    case PG_QUERY__NODE__NODE_LISTEN_STMT:
      if (node->listen_stmt == nullptr)
        break;
      return ParseListenStmt(*node->listen_stmt);

    case PG_QUERY__NODE__NODE_UNLISTEN_STMT:
      if (node->unlisten_stmt == nullptr)
        break;
      return ParseUnlistenStmt(*node->unlisten_stmt);

    case PG_QUERY__NODE__NODE_NOTIFY_STMT:
      if (node->notify_stmt == nullptr)
        break;
      return ParseNotifyStmt(*node->notify_stmt);

    case PG_QUERY__NODE__NODE_COPY_STMT:
      if (node->copy_stmt == nullptr)
        break;
      return ParseCopyStmt(*node->copy_stmt);

    default:
      return Unsupported(fmt::format("statement '{}'", PbNodeTypeName(node)));
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "Parser: null payload for statement '{}'",
                        PbNodeTypeName(node));
}

// -----------------------------------------------------------------------------
// Cross-TU `SelectStmt` Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(
    const PgQuery__SelectStmt& stmt, bool allow_locking_clause) {
  // Reject unsupported SELECT clauses explicitly with `0A000` so unsupported
  // features are never silently dropped.
  if (stmt.into_clause != nullptr)
    return Unsupported("SELECT ... INTO");
  const auto locking_nodes =
      PbNodes(stmt.locking_clause, stmt.n_locking_clause);
  if (!locking_nodes.empty() && !allow_locking_clause) {
    return Unsupported(
        "FOR UPDATE / FOR SHARE in subquery, CTE, or UNION branch");
  }
  if (stmt.limit_option == PG_QUERY__LIMIT_OPTION__LIMIT_OPTION_WITH_TIES) {
    return Unsupported("LIMIT / FETCH WITH TIES");
  }

  auto out = std::make_unique<ast::SelectStmt>();

  if (stmt.with_clause != nullptr) {
    Status w_st =
        ParseWithClause(*stmt.with_clause, &out->ctes, &out->with_recursive);
    if (!w_st.ok())
      return w_st;
  }

  if (stmt.op != PG_QUERY__SET_OPERATION__SET_OPERATION_UNDEFINED &&
      stmt.op != PG_QUERY__SET_OPERATION__SETOP_NONE) {
    if (!locking_nodes.empty()) {
      return Unsupported("FOR UPDATE / FOR SHARE with set operations");
    }
    if (stmt.larg == nullptr || stmt.rarg == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: set-operation SelectStmt missing larg or rarg");
    }
    switch (stmt.op) {
      case PG_QUERY__SET_OPERATION__SETOP_UNION:
        out->set_op =
            stmt.all ? ast::SetOpKind::UNION_ALL : ast::SetOpKind::UNION;
        break;
      case PG_QUERY__SET_OPERATION__SETOP_INTERSECT:
        out->set_op = stmt.all ? ast::SetOpKind::INTERSECT_ALL
                               : ast::SetOpKind::INTERSECT;
        break;
      case PG_QUERY__SET_OPERATION__SETOP_EXCEPT:
        out->set_op =
            stmt.all ? ast::SetOpKind::EXCEPT_ALL : ast::SetOpKind::EXCEPT;
        break;
      default:
        return Unsupported("unknown set operation");
    }

    auto left_res =
        ParseSelectStmtNode(*stmt.larg, /*allow_locking_clause=*/false);
    if (!left_res.ok())
      return left_res.status();
    auto right_res =
        ParseSelectStmtNode(*stmt.rarg, /*allow_locking_clause=*/false);
    if (!right_res.ok())
      return right_res.status();
    out->set_left = std::move(left_res.value());
    out->set_right = std::move(right_res.value());

    if (Status ol_st = ParseOrderAndLimit(stmt, out.get()); !ol_st.ok()) {
      return ol_st;
    }
    return out;
  }

  const auto values_lists = PbNodes(stmt.values_lists, stmt.n_values_lists);
  if (!values_lists.empty()) {
    if (!locking_nodes.empty()) {
      return Unsupported("FOR UPDATE / FOR SHARE with VALUES");
    }
    auto rows_res = ParseValuesLists(values_lists);
    if (!rows_res.ok())
      return rows_res.status();
    out->values_rows = std::move(rows_res.value());

    if (Status ol_st = ParseOrderAndLimit(stmt, out.get()); !ol_st.ok()) {
      return ol_st;
    }
    return out;
  }

  // `distinct_clause`: `SELECT DISTINCT` encodes as 1 empty `PgQuery__Node`
  // (`node_case == NOT_SET`), whereas `SELECT DISTINCT ON (expr, ...)` puts
  // non-empty expression nodes in the array.
  const auto distinct_nodes =
      PbNodes(stmt.distinct_clause, stmt.n_distinct_clause);
  if (!distinct_nodes.empty()) {
    if (distinct_nodes.size() == 1 &&
        (distinct_nodes[0] == nullptr ||
         distinct_nodes[0]->node_case == PG_QUERY__NODE__NODE__NOT_SET)) {
      out->distinct = true;
    } else {
      return Unsupported("SELECT DISTINCT ON");
    }
  }

  // Target list (`SELECT expr [AS alias], ...`).
  const auto target_list = PbNodes(stmt.target_list, stmt.n_target_list);
  if (target_list.empty()) {
    return Unsupported("SELECT with empty target list");
  }

  out->targets.reserve(target_list.size());
  for (const PgQuery__Node* t_node : target_list) {
    if (t_node == nullptr ||
        t_node->node_case != PG_QUERY__NODE__NODE_RES_TARGET ||
        t_node->res_target == nullptr) {
      return Unsupported("unexpected SELECT target node");
    }

    const PgQuery__ResTarget& rt = *t_node->res_target;
    if (!PbNodes(rt.indirection, rt.n_indirection).empty()) {
      return Unsupported("indirection in SELECT target");
    }
    if (rt.val == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: SELECT ResTarget missing val");
    }

    auto expr = ParseExpr(rt.val);
    if (!expr.ok())
      return expr.status();

    out->targets.push_back(
        ast::TargetEntry{std::move(expr.value()), std::string(PbStr(rt.name))});
  }

  // Optional `FROM` clause: 1+ `TableExpr` items, folding comma-separated items
  // (`FROM a, b, c`) left-deep as `JoinType::CROSS`.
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

    if (from_nodes.size() == 1 && cur->kind == ast::TableExprKind::TABLE_REF) {
      out->from_table = static_cast<const ast::TableRefExpr&>(*cur).ref;
    }
    out->from_expr = std::move(cur);
  }

  // Optional `WHERE` predicate.
  if (stmt.where_clause != nullptr) {
    auto where_expr = ParseExpr(stmt.where_clause);
    if (!where_expr.ok())
      return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  // Optional `GROUP BY` list: plain expressions populate `out->group_by` for
  // fast-path compatibility, while `GROUPING SETS / ROLLUP / CUBE / () /
  // GROUP BY DISTINCT` populate `out->grouping_sets`.
  const auto group_nodes = PbNodes(stmt.group_clause, stmt.n_group_clause);
  if (!group_nodes.empty()) {
    bool has_grouping_set = (stmt.group_distinct != 0);
    for (const PgQuery__Node* g_node : group_nodes) {
      if (g_node != nullptr &&
          g_node->node_case == PG_QUERY__NODE__NODE_GROUPING_SET) {
        has_grouping_set = true;
        break;
      }
    }

    out->group_by_distinct = (stmt.group_distinct != 0);
    if (has_grouping_set) {
      out->grouping_sets.reserve(group_nodes.size());
      for (const PgQuery__Node* g_node : group_nodes) {
        auto gs_res = ParseGroupingSetNode(g_node);
        if (!gs_res.ok())
          return gs_res.status();
        out->grouping_sets.push_back(std::move(gs_res.value()));
      }
    } else {
      out->group_by.reserve(group_nodes.size());
      for (const PgQuery__Node* g_node : group_nodes) {
        auto g_expr = ParseExpr(g_node);
        if (!g_expr.ok())
          return g_expr.status();
        out->group_by.push_back(std::move(g_expr.value()));
      }
    }
  }

  // Optional `HAVING` predicate.
  if (stmt.having_clause != nullptr) {
    auto having_expr = ParseExpr(stmt.having_clause);
    if (!having_expr.ok())
      return having_expr.status();
    out->having = std::move(having_expr.value());
  }

  // Optional named `WINDOW w AS (...)` definitions.
  const auto win_nodes = PbNodes(stmt.window_clause, stmt.n_window_clause);
  if (!win_nodes.empty()) {
    out->window_clause.reserve(win_nodes.size());
    for (const PgQuery__Node* w_node : win_nodes) {
      if (w_node == nullptr ||
          w_node->node_case != PG_QUERY__NODE__NODE_WINDOW_DEF ||
          w_node->window_def == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: window_clause expected WindowDef");
      }
      auto wd_res = ParseWindowDef(*w_node->window_def);
      if (!wd_res.ok())
        return wd_res.status();
      out->window_clause.push_back(std::move(wd_res.value()));
    }
  }

  // Optional `ORDER BY`, `LIMIT`, and `OFFSET`.
  if (Status ol_st = ParseOrderAndLimit(stmt, out.get()); !ol_st.ok()) {
    return ol_st;
  }

  // Optional `FOR UPDATE / FOR SHARE` locking clauses (already gated above
  // against subqueries, CTEs, UNION, and VALUES).
  if (!locking_nodes.empty()) {
    if (Status lc_st =
            ParseLockingClauses(locking_nodes, &out->locking_clauses);
        !lc_st.ok()) {
      return lc_st;
    }
  }

  return out;
}

}  // namespace parser_detail

// -----------------------------------------------------------------------------
// Public `Parser::Parse` Entry Point
// -----------------------------------------------------------------------------

Result<std::vector<std::unique_ptr<ast::Statement>>> Parser::Parse(
    std::string_view sql) {
  if (sql.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "invalid NUL byte in SQL query");
  }

  // `libpg-query` expects a null-terminated C string; copy once from
  // `std::string_view` and guarantee cleanup with RAII guards.
  std::string owned_sql(sql);
  parser_detail::PgProtobufParseResultGuard pb_guard(owned_sql.c_str());

  if (pb_guard.result.error != nullptr) {
    const std::string_view err_msg =
        (pb_guard.result.error->message != nullptr)
            ? std::string_view(pb_guard.result.error->message)
            : std::string_view("syntax error");
    if (pb_guard.result.error->cursorpos > 0) {
      return Status::Errorf(SqlState::SYNTAX_ERROR, "{} (at position {})",
                            err_msg, pb_guard.result.error->cursorpos);
    }
    return Status::Error(SqlState::SYNTAX_ERROR, std::string(err_msg));
  }

  const PgQueryProtobuf& pbuf = pb_guard.result.parse_tree;
  if (pbuf.len == 0) {
    return std::vector<std::unique_ptr<ast::Statement>>{};
  }
  if (pbuf.data == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: libpg-query returned null protobuf parse tree buffer");
  }

  try {
    parser_detail::PgUnpackedParseResultGuard unpacked(
        reinterpret_cast<const uint8_t*>(pbuf.data), pbuf.len);
    if (unpacked.msg == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: failed to unpack libpg-query protobuf parse tree");
    }

    std::vector<std::unique_ptr<ast::Statement>> statements;
    if (unpacked.msg->stmts == nullptr || unpacked.msg->n_stmts == 0) {
      return statements;
    }

    statements.reserve(unpacked.msg->n_stmts);
    for (size_t i = 0; i < unpacked.msg->n_stmts; ++i) {
      const PgQuery__RawStmt* raw_stmt = unpacked.msg->stmts[i];
      if (raw_stmt == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: malformed null RawStmt entry");
      }

      // Empty semicolon statements may emit a RawStmt with null/unset `stmt`.
      if (raw_stmt->stmt == nullptr ||
          raw_stmt->stmt->node_case == PG_QUERY__NODE__NODE__NOT_SET) {
        continue;
      }

      auto parsed = parser_detail::ParseSingleStatement(raw_stmt->stmt);
      if (!parsed.ok())
        return parsed.status();
      statements.push_back(std::move(parsed.value()));
    }

    return statements;
  } catch (const std::exception& e) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: unexpected error: {}", e.what());
  }
}

Result<std::unique_ptr<ast::Expr>> Parser::ParseExpr(
    std::string_view expr_sql) {
  std::string wrapped = "SELECT ";
  wrapped.append(expr_sql);
  auto stmts = Parse(wrapped);
  if (!stmts.ok()) {
    return stmts.status();
  }
  if (stmts.value().size() != 1 ||
      stmts.value()[0]->kind != ast::StmtKind::SELECT) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "Parser::ParseExpr expected a single scalar expression");
  }
  auto& sel = static_cast<ast::SelectStmt&>(*stmts.value()[0]);
  if (sel.targets.size() != 1 || sel.targets[0].expr == nullptr) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "Parser::ParseExpr expected a single target expression");
  }
  return std::move(sel.targets[0].expr);
}

}  // namespace rocksql
