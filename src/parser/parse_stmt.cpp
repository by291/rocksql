// =============================================================================
// parser/parse_stmt.cpp — Protobuf-C Statement, FROM-Clause & Parser Entry
// =============================================================================
//
// Translates `libpg-query` `protobuf-c` statement and `FROM`-clause nodes
// (`PgQuery__Node`) into RockSQL's internal `ast::Statement` and
// `ast::TableExpr` trees, and implements the public `Parser::Parse` entry
// point.
//
// Modular Structure:
//   1. `FROM`-clause `TableExpr` converters (`RangeVar`, `RangeSubselect`,
//      `RangeFunction`, `JoinExpr`) dispatched via `ParseTableExpr`.
//   2. `WITH` CTE clause, `VALUES` list, and `SelectStmt` parsing
//      (`ParseSelectStmtNode`), shared across top-level `SELECT`, CTEs,
//      derived tables, and expression subqueries.
//   3. DDL/DML/Transaction/`EXPLAIN`/`VACUUM`/`ANALYZE` converters dispatched
//      via `ParseSingleStatement`.
//   4. Public `Parser::Parse` wrapping `pg_query_parse_protobuf` +
//      `pg_query__parse_result__unpack` with deterministic RAII cleanup.
// =============================================================================

#include "parser/parser.hpp"
#include "parser/parser_internal.hpp"

#include <fmt/format.h>
#include <pg_query.h>

#include <charconv>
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

// Forward declarations for mutually recursive statement / FROM-clause parsers.
Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(
    const PgQuery__Node* node);
Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(
    const PgQuery__Node* node);

// -----------------------------------------------------------------------------
// FROM-Clause `TableExpr` Converters & Dispatch
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::TableExpr>> ParseRangeVarTableExpr(
    const PgQuery__RangeVar& rv) {
  auto ref = ParseRangeVar(rv, /*allow_alias=*/true);
  if (!ref.ok()) return ref.status();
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
      if (!col_name.ok()) return col_name.status();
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
  if (!inner_sel.ok()) return inner_sel.status();

  return std::make_unique<ast::SubqueryTableExpr>(
      std::move(inner_sel.value()), std::move(alias_name),
      std::move(col_aliases), is_lateral);
}

Result<std::unique_ptr<ast::TableExpr>> ParseRangeFunction(
    const PgQuery__RangeFunction& rf) {
  const bool is_lateral = (rf.lateral != 0);
  if (rf.ordinality) return Unsupported("WITH ORDINALITY table function");
  if (rf.is_rowsfrom) return Unsupported("ROWS FROM table function");
  if (!PbNodes(rf.coldeflist, rf.n_coldeflist).empty()) {
    return Unsupported("column definition list on table function");
  }

  const auto funcs = PbNodes(rf.functions, rf.n_functions);
  if (funcs.size() != 1) {
    return Unsupported("multi-function RangeFunction");
  }
  if (funcs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null RangeFunction item");
  }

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
  if (!qname.ok()) return qname.status();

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
    if (!a_res.ok()) return a_res.status();
    args.push_back(std::move(a_res.value()));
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
      if (!cn.ok()) return cn.status();
      col_aliases.push_back(std::move(cn.value()));
    }
  }

  return std::make_unique<ast::TableFuncExpr>(
      func_name, std::move(args), std::move(alias_name),
      std::move(col_aliases), is_lateral);
}

Result<std::unique_ptr<ast::TableExpr>> ParseJoinExpr(
    const PgQuery__JoinExpr& join) {
  if (join.is_natural) return Unsupported("NATURAL JOIN");
  if (join.alias != nullptr) return Unsupported("alias on JOIN expression");
  if (join.join_using_alias != nullptr) return Unsupported("JOIN USING alias");

  if (join.larg == nullptr || join.rarg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JoinExpr missing larg or rarg");
  }

  auto left = ParseTableExpr(join.larg);
  if (!left.ok()) return left.status();
  auto right = ParseTableExpr(join.rarg);
  if (!right.ok()) return right.status();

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
    if (!cond_res.ok()) return cond_res.status();
    cond = std::move(cond_res.value());
  }

  std::vector<std::string> using_cols;
  if (has_using) {
    using_cols.reserve(using_nodes.size());
    for (const PgQuery__Node* u_node : using_nodes) {
      auto col_name = ExtractPgStringNode(u_node);
      if (!col_name.ok()) return col_name.status();
      using_cols.push_back(std::move(col_name.value()));
    }
  }

  return std::make_unique<ast::JoinTableExpr>(
      jtype, std::move(left.value()), std::move(right.value()), std::move(cond),
      std::move(using_cols));
}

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
      if (node->range_var == nullptr) break;
      return ParseRangeVarTableExpr(*node->range_var);

    case PG_QUERY__NODE__NODE_RANGE_SUBSELECT:
      if (node->range_subselect == nullptr) break;
      return ParseRangeSubselect(*node->range_subselect);

    case PG_QUERY__NODE__NODE_RANGE_FUNCTION:
      if (node->range_function == nullptr) break;
      return ParseRangeFunction(*node->range_function);

    case PG_QUERY__NODE__NODE_JOIN_EXPR:
      if (node->join_expr == nullptr) break;
      return ParseJoinExpr(*node->join_expr);

    default:
      return Unsupported(fmt::format("FROM item '{}'", PbNodeTypeName(node)));
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "Parser: null payload for FROM item '{}'",
                        PbNodeTypeName(node));
}

// -----------------------------------------------------------------------------
// CTE, VALUES & SELECT Query Parsing
// -----------------------------------------------------------------------------

// Parses `SelectStmt.values_lists` into expression rows shared between
// `INSERT INTO ... VALUES` and standalone `VALUES (...)` queries.
Result<std::vector<std::vector<std::unique_ptr<ast::Expr>>>> ParseValuesLists(
    std::span<PgQuery__Node* const> values_lists) {
  std::vector<std::vector<std::unique_ptr<ast::Expr>>> rows;
  rows.reserve(values_lists.size());

  for (const PgQuery__Node* row_node : values_lists) {
    if (row_node == nullptr || row_node->node_case != PG_QUERY__NODE__NODE_LIST ||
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
      if (!expr.ok()) return expr.status();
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

    if (cte.search_clause != nullptr) return Unsupported("CTE SEARCH clause");
    if (cte.cycle_clause != nullptr) return Unsupported("CTE CYCLE clause");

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
        if (!col_name.ok()) return col_name.status();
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
    if (!cte_query.ok()) return cte_query.status();

    out_ctes->push_back(ast::CteDef{std::string(ctename),
                                    std::move(col_aliases),
                                    std::move(cte_query.value()), mat,
                                    cte.cterecursive != 0});
  }

  return Status::Ok();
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
      if (!expr_res.ok()) return expr_res.status();

      out->order_by.push_back(ast::OrderByItem{
          std::move(expr_res.value()), is_desc, nulls_first});
    }
  }

  if (stmt.limit_count != nullptr) {
    auto lim_res = ParseExpr(stmt.limit_count);
    if (!lim_res.ok()) return lim_res.status();
    out->limit = std::move(lim_res.value());
  }
  if (stmt.limit_offset != nullptr) {
    auto off_res = ParseExpr(stmt.limit_offset);
    if (!off_res.ok()) return off_res.status();
    out->offset = std::move(off_res.value());
  }
  return Status::Ok();
}

Result<std::unique_ptr<ast::Statement>> ParseSelectStmt(
    const PgQuery__SelectStmt& stmt) {
  auto res = ParseSelectStmtNode(stmt, /*allow_locking_clause=*/true);
  if (!res.ok()) return res.status();
  return std::move(res.value());
}

// -----------------------------------------------------------------------------
// DDL (`CREATE/ALTER/DROP SEQUENCE`, `CREATE/DROP TABLE`, `CREATE/DROP INDEX`)
// -----------------------------------------------------------------------------

// Parses a signed 64-bit integer value from a PostgreSQL `DefElem.arg` node
// (`Integer` for 32-bit values, `Float` with pure integer string for 64-bit or
// negative values).
Result<int64_t> ParseSequenceInt64(const PgQuery__Node* arg,
                                   std::string_view opt_name) {
  if (arg == nullptr) {
    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "sequence option '{}' requires an integer value",
                          opt_name);
  }
  if (arg->node_case == PG_QUERY__NODE__NODE_INTEGER && arg->integer != nullptr) {
    return static_cast<int64_t>(arg->integer->ival);
  }
  if (arg->node_case == PG_QUERY__NODE__NODE_FLOAT && arg->float_ != nullptr) {
    const std::string_view raw = PbStr(arg->float_->fval);
    int64_t parsed = 0;
    const auto [ptr, ec] =
        std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
    if (ec == std::errc{} && ptr == raw.data() + raw.size()) {
      return parsed;
    }
    if (ec == std::errc::result_out_of_range) {
      return Status::Errorf(SqlState::NUMERIC_OUT_OF_RANGE,
                            "value \"{}\" is out of range for bigint", raw);
    }
  }
  return Status::Errorf(SqlState::SYNTAX_ERROR,
                        "sequence option '{}' must be an integer", opt_name);
}

// Parses a list of `DefElem` sequence options shared by `CREATE SEQUENCE`,
// `ALTER SEQUENCE`, and `GENERATED ... AS IDENTITY (<options>)`.
Status ParseSequenceOptions(std::span<PgQuery__Node* const> opt_nodes,
                            bool allow_restart, bool allow_owned_by,
                            ast::SequenceOptions* out) {
  bool seen_as = false;
  bool seen_inc = false;
  bool seen_min = false;
  bool seen_max = false;
  bool seen_start = false;
  bool seen_restart = false;
  bool seen_cache = false;
  bool seen_cycle = false;
  bool seen_owned = false;

  for (const PgQuery__Node* node : opt_nodes) {
    if (node == nullptr || node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        node->def_elem == nullptr) {
      return Unsupported("unexpected sequence option node");
    }

    const PgQuery__DefElem& de = *node->def_elem;
    const std::string opt_name = ToLowerAscii(PbStr(de.defname));

    if (opt_name == "as") {
      if (seen_as) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence AS options");
      }
      seen_as = true;
      if (de.arg == nullptr ||
          de.arg->node_case != PG_QUERY__NODE__NODE_TYPE_NAME ||
          de.arg->type_name == nullptr) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "AS option requires a type name");
      }
      auto dt = ParseTypeName(*de.arg->type_name);
      if (!dt.ok()) return dt.status();
      if (dt.value().id != TypeId::INT4 && dt.value().id != TypeId::INT8) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "sequence type must be integer or bigint");
      }
      out->data_type = dt.value();
    } else if (opt_name == "increment") {
      if (seen_inc) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence INCREMENT options");
      }
      seen_inc = true;
      auto val = ParseSequenceInt64(de.arg, "INCREMENT");
      if (!val.ok()) return val.status();
      out->increment = val.value();
    } else if (opt_name == "minvalue") {
      if (seen_min) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence MINVALUE options");
      }
      seen_min = true;
      if (de.arg == nullptr) {
        out->no_min_value = true;
      } else {
        auto val = ParseSequenceInt64(de.arg, "MINVALUE");
        if (!val.ok()) return val.status();
        out->min_value = val.value();
      }
    } else if (opt_name == "maxvalue") {
      if (seen_max) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence MAXVALUE options");
      }
      seen_max = true;
      if (de.arg == nullptr) {
        out->no_max_value = true;
      } else {
        auto val = ParseSequenceInt64(de.arg, "MAXVALUE");
        if (!val.ok()) return val.status();
        out->max_value = val.value();
      }
    } else if (opt_name == "start") {
      if (seen_start) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence START options");
      }
      seen_start = true;
      auto val = ParseSequenceInt64(de.arg, "START");
      if (!val.ok()) return val.status();
      out->start_value = val.value();
    } else if (opt_name == "restart") {
      if (!allow_restart) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "RESTART option is not allowed in CREATE SEQUENCE");
      }
      if (seen_restart) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence RESTART options");
      }
      seen_restart = true;
      out->has_restart = true;
      if (de.arg != nullptr) {
        auto val = ParseSequenceInt64(de.arg, "RESTART");
        if (!val.ok()) return val.status();
        out->restart_value = val.value();
      }
    } else if (opt_name == "cache") {
      if (seen_cache) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence CACHE options");
      }
      seen_cache = true;
      auto val = ParseSequenceInt64(de.arg, "CACHE");
      if (!val.ok()) return val.status();
      out->cache_size = val.value();
    } else if (opt_name == "cycle") {
      if (seen_cycle) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant sequence CYCLE options");
      }
      seen_cycle = true;
      if (de.arg == nullptr ||
          de.arg->node_case != PG_QUERY__NODE__NODE_BOOLEAN ||
          de.arg->boolean == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: CYCLE option missing boolean arg");
      }
      out->cycle = (de.arg->boolean->boolval != 0);
    } else if (opt_name == "owned_by") {
      if (!allow_owned_by) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "OWNED BY is not allowed inside GENERATED AS IDENTITY options");
      }
      if (seen_owned) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "conflicting or redundant sequence OWNED BY options");
      }
      seen_owned = true;
      out->has_owned_by = true;
      if (de.arg == nullptr || de.arg->node_case != PG_QUERY__NODE__NODE_LIST ||
          de.arg->list == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: OWNED BY option missing list arg");
      }
      const auto parts = PbNodes(de.arg->list->items, de.arg->list->n_items);
      if (parts.size() == 1) {
        auto s0 = ExtractPgStringNode(parts[0]);
        if (!s0.ok()) return s0.status();
        if (ToLowerAscii(s0.value()) != "none") {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "invalid OWNED BY specification (expected table.column or NONE)");
        }
        out->owned_by_none = true;
      } else if (parts.size() == 2) {
        auto tbl = ExtractPgStringNode(parts[0]);
        if (!tbl.ok()) return tbl.status();
        auto col = ExtractPgStringNode(parts[1]);
        if (!col.ok()) return col.status();
        out->owned_by_table = std::move(tbl.value());
        out->owned_by_col = std::move(col.value());
      } else if (parts.size() == 3) {
        auto sch = ExtractPgStringNode(parts[0]);
        if (!sch.ok()) return sch.status();
        auto tbl = ExtractPgStringNode(parts[1]);
        if (!tbl.ok()) return tbl.status();
        auto col = ExtractPgStringNode(parts[2]);
        if (!col.ok()) return col.status();
        out->owned_by_schema = std::move(sch.value());
        out->owned_by_table = std::move(tbl.value());
        out->owned_by_col = std::move(col.value());
      } else {
        return Unsupported("cross-database OWNED BY target in sequence");
      }
    } else {
      return Unsupported(fmt::format("sequence option '{}'", opt_name));
    }
  }
  return Status::Ok();
}

Result<std::unique_ptr<ast::Statement>> ParseCreateSeqStmt(
    const PgQuery__CreateSeqStmt& stmt) {
  if (stmt.sequence == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateSeqStmt missing sequence");
  }
  auto rel = ParseRangeVar(*stmt.sequence, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::CreateSequenceStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->seq_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);

  if (Status st = ParseSequenceOptions(
          PbNodes(stmt.options, stmt.n_options), /*allow_restart=*/false,
          /*allow_owned_by=*/true, &out->options);
      !st.ok()) {
    return st;
  }
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseAlterSeqStmt(
    const PgQuery__AlterSeqStmt& stmt) {
  if (stmt.sequence == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AlterSeqStmt missing sequence");
  }
  auto rel = ParseRangeVar(*stmt.sequence, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::AlterSequenceStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->seq_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  if (Status st = ParseSequenceOptions(
          PbNodes(stmt.options, stmt.n_options), /*allow_restart=*/true,
          /*allow_owned_by=*/true, &out->options);
      !st.ok()) {
    return st;
  }
  return out;
}

// Translates PostgreSQL's 1-character `fk_del_action` / `fk_upd_action` code
// (`""` or `"a"`, `"r"`, `"c"`, `"n"`, `"d"`) into `ForeignKeyAction`.
Result<ForeignKeyAction> ParseFkActionCode(std::string_view code) {
  if (code.empty() || code == "a") return ForeignKeyAction::NO_ACTION;
  if (code == "r") return ForeignKeyAction::RESTRICT;
  if (code == "c") return ForeignKeyAction::CASCADE;
  if (code == "n") return ForeignKeyAction::SET_NULL;
  if (code == "d") return ForeignKeyAction::SET_DEFAULT;
  return Unsupported(fmt::format("FOREIGN KEY action '{}'", code));
}

// Parses a `CONSTR_FOREIGN` node into `ast::ForeignKeySpec`. When
// `inline_col_name` is non-empty, populates `spec.columns = {inline_col_name}`
// (column-level `REFERENCES`); otherwise reads `constraint.fk_attrs`.
Result<ast::ForeignKeySpec> ParseForeignKeyConstraint(
    const PgQuery__Constraint& constraint, std::string_view inline_col_name) {
  if (constraint.deferrable || constraint.initdeferred) {
    return Unsupported("DEFERRABLE foreign key constraint");
  }
  if (constraint.skip_validation) {
    return Unsupported("NOT VALID foreign key constraint");
  }
  if (!PbNodes(constraint.fk_del_set_cols, constraint.n_fk_del_set_cols)
           .empty()) {
    return Unsupported("ON DELETE SET NULL/DEFAULT (column_list)");
  }
  if (constraint.fk_with_period || constraint.pk_with_period) {
    return Unsupported("PERIOD foreign key constraint");
  }

  const std::string_view match_type = PbStr(constraint.fk_matchtype);
  if (!match_type.empty() && match_type != "s") {
    return Unsupported("FOREIGN KEY MATCH FULL / MATCH PARTIAL");
  }

  if (constraint.pktable == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CONSTR_FOREIGN missing pktable");
  }
  auto ref_rel = ParseRangeVar(*constraint.pktable, /*allow_alias=*/false);
  if (!ref_rel.ok()) return ref_rel.status();

  auto on_del = ParseFkActionCode(PbStr(constraint.fk_del_action));
  if (!on_del.ok()) return on_del.status();
  auto on_upd = ParseFkActionCode(PbStr(constraint.fk_upd_action));
  if (!on_upd.ok()) return on_upd.status();

  ast::ForeignKeySpec spec;
  spec.name = std::string(PbStr(constraint.conname));
  spec.ref_schema = std::move(ref_rel.value().schema_name);
  spec.ref_table = std::move(ref_rel.value().table_name);
  spec.on_delete = on_del.value();
  spec.on_update = on_upd.value();

  if (!inline_col_name.empty()) {
    spec.columns.emplace_back(inline_col_name);
  } else {
    const auto fk_nodes = PbNodes(constraint.fk_attrs, constraint.n_fk_attrs);
    if (fk_nodes.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: table FOREIGN KEY missing fk_attrs");
    }
    spec.columns.reserve(fk_nodes.size());
    for (const PgQuery__Node* n : fk_nodes) {
      auto col_name = ExtractPgStringNode(n);
      if (!col_name.ok()) return col_name.status();
      spec.columns.push_back(std::move(col_name.value()));
    }
  }

  const auto pk_nodes = PbNodes(constraint.pk_attrs, constraint.n_pk_attrs);
  spec.ref_columns.reserve(pk_nodes.size());
  for (const PgQuery__Node* n : pk_nodes) {
    auto col_name = ExtractPgStringNode(n);
    if (!col_name.ok()) return col_name.status();
    spec.ref_columns.push_back(std::move(col_name.value()));
  }

  return spec;
}

// Applies a single column-level `Constraint` (`PRIMARY KEY`, `NOT NULL`,
// `NULL`, `DEFAULT`, `IDENTITY`, `CHECK`, `UNIQUE`, `REFERENCES`) onto `col`.
Status ApplyColumnConstraint(const PgQuery__Constraint& constraint,
                             ast::ColumnSpec* col, bool* saw_null,
                             bool* saw_not_null) {
  if (constraint.deferrable || constraint.initdeferred) {
    return Unsupported("DEFERRABLE column constraint");
  }

  switch (constraint.contype) {
    case PG_QUERY__CONSTR_TYPE__CONSTR_PRIMARY:
      if (!PbNodes(constraint.keys, constraint.n_keys).empty() ||
          !PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr) {
        return Unsupported("primary key options on column constraint");
      }
      col->is_primary_key = true;
      col->nullable = false;
      if (!PbStr(constraint.conname).empty()) {
        col->pk_constraint_name = std::string(PbStr(constraint.conname));
      }
      return Status::Ok();

    case PG_QUERY__CONSTR_TYPE__CONSTR_NOTNULL:
      if (constraint.is_no_inherit) {
        return Unsupported("NO INHERIT NOT NULL constraint");
      }
      if (*saw_null) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "conflicting NULL/NOT NULL declarations for column \"{}\"",
            col->name);
      }
      *saw_not_null = true;
      col->nullable = false;
      return Status::Ok();

    case PG_QUERY__CONSTR_TYPE__CONSTR_NULL:
      if (*saw_not_null || col->is_primary_key ||
          col->identity != IdentityKind::NONE || col->is_serial) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "conflicting NULL/NOT NULL declarations for column \"{}\"",
            col->name);
      }
      *saw_null = true;
      col->nullable = true;
      return Status::Ok();

    case PG_QUERY__CONSTR_TYPE__CONSTR_DEFAULT: {
      if (col->default_expr != nullptr || col->is_serial) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "multiple default values specified for column \"{}\"", col->name);
      }
      if (col->identity != IdentityKind::NONE) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "both default and identity specified for column \"{}\"", col->name);
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: DEFAULT constraint missing raw_expr");
      }
      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok()) return expr.status();
      col->default_expr_sql = ast::FormatExpr(*expr.value());
      col->default_expr = std::move(expr.value());
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_IDENTITY: {
      if (col->identity != IdentityKind::NONE) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "multiple identity specifications for column \"{}\"", col->name);
      }
      if (col->default_expr != nullptr || col->is_serial) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "both default and identity specified for column \"{}\"", col->name);
      }
      if (*saw_null) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "conflicting NULL/NOT NULL declarations for column \"{}\"",
            col->name);
      }
      const std::string_view when = PbStr(constraint.generated_when);
      if (when == "a") {
        col->identity = IdentityKind::ALWAYS;
      } else if (when == "d") {
        col->identity = IdentityKind::BY_DEFAULT;
      } else {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: CONSTR_IDENTITY has invalid generated_when");
      }
      col->nullable = false;
      *saw_not_null = true;

      const auto opts = PbNodes(constraint.options, constraint.n_options);
      if (!opts.empty()) {
        ast::SequenceOptions seq_opts;
        if (Status st = ParseSequenceOptions(opts, /*allow_restart=*/false,
                                             /*allow_owned_by=*/false,
                                             &seq_opts);
            !st.ok()) {
          return st;
        }
        col->identity_options = std::move(seq_opts);
      }
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_CHECK: {
      if (constraint.is_no_inherit) {
        return Unsupported("NO INHERIT CHECK constraint");
      }
      if (constraint.skip_validation) {
        return Unsupported("NOT VALID CHECK constraint");
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: CHECK constraint missing raw_expr");
      }
      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok()) return expr.status();
      std::string expr_sql = ast::FormatExpr(*expr.value());
      col->checks.push_back(ast::CheckConstraintSpec{
          std::string(PbStr(constraint.conname)),
          std::move(expr.value()),
          std::move(expr_sql),
      });
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_UNIQUE: {
      if (constraint.nulls_not_distinct) {
        return Unsupported("UNIQUE NULLS NOT DISTINCT constraint");
      }
      if (!PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr ||
          !PbStr(constraint.indexspace).empty()) {
        return Unsupported("UNIQUE constraint INCLUDE/WHERE/TABLESPACE options");
      }
      col->is_unique = true;
      if (!PbStr(constraint.conname).empty()) {
        col->unique_constraint_name = std::string(PbStr(constraint.conname));
      }
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN: {
      auto fk_res = ParseForeignKeyConstraint(constraint, col->name);
      if (!fk_res.ok()) return fk_res.status();
      col->foreign_keys.push_back(std::move(fk_res.value()));
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_GENERATED:
      return Unsupported("GENERATED ALWAYS AS (expr) STORED columns");

    default:
      return Unsupported(fmt::format(
          "column constraint '{}'",
          PbEnumName(pg_query__constr_type__descriptor, constraint.contype)));
  }
}

// Applies a table-level `PRIMARY KEY`, `UNIQUE`, `CHECK`, or `FOREIGN KEY`
// constraint onto `out`.
Status ApplyTableConstraint(const PgQuery__Constraint& constraint,
                            ast::CreateTableStmt* out) {
  if (constraint.deferrable || constraint.initdeferred) {
    return Unsupported("DEFERRABLE table constraint");
  }

  switch (constraint.contype) {
    case PG_QUERY__CONSTR_TYPE__CONSTR_PRIMARY: {
      if (!out->table_pk_cols.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "multiple primary keys for table are not allowed");
      }
      if (!PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr) {
        return Unsupported("primary key INCLUDE or WHERE clause");
      }

      const auto key_nodes = PbNodes(constraint.keys, constraint.n_keys);
      if (key_nodes.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: PRIMARY KEY constraint missing keys");
      }

      if (!PbStr(constraint.conname).empty()) {
        out->pk_constraint_name = std::string(PbStr(constraint.conname));
      }
      for (const PgQuery__Node* key_node : key_nodes) {
        auto col_name = ExtractPgStringNode(key_node);
        if (!col_name.ok()) return col_name.status();
        out->table_pk_cols.push_back(std::move(col_name.value()));
      }
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_UNIQUE: {
      if (constraint.nulls_not_distinct) {
        return Unsupported("UNIQUE NULLS NOT DISTINCT constraint");
      }
      if (!PbNodes(constraint.including, constraint.n_including).empty() ||
          constraint.where_clause != nullptr ||
          !PbStr(constraint.indexspace).empty()) {
        return Unsupported("UNIQUE constraint INCLUDE/WHERE/TABLESPACE options");
      }

      const auto key_nodes = PbNodes(constraint.keys, constraint.n_keys);
      if (key_nodes.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: UNIQUE constraint missing keys");
      }

      ast::UniqueConstraintSpec uq;
      uq.name = std::string(PbStr(constraint.conname));
      uq.columns.reserve(key_nodes.size());
      for (const PgQuery__Node* key_node : key_nodes) {
        auto col_name = ExtractPgStringNode(key_node);
        if (!col_name.ok()) return col_name.status();
        uq.columns.push_back(std::move(col_name.value()));
      }
      out->unique_constraints.push_back(std::move(uq));
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_CHECK: {
      if (constraint.is_no_inherit) {
        return Unsupported("NO INHERIT CHECK constraint");
      }
      if (constraint.skip_validation) {
        return Unsupported("NOT VALID CHECK constraint");
      }
      if (constraint.raw_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: CHECK constraint missing raw_expr");
      }
      auto expr = ParseExpr(constraint.raw_expr);
      if (!expr.ok()) return expr.status();
      std::string expr_sql = ast::FormatExpr(*expr.value());
      out->check_constraints.push_back(ast::CheckConstraintSpec{
          std::string(PbStr(constraint.conname)),
          std::move(expr.value()),
          std::move(expr_sql),
      });
      return Status::Ok();
    }

    case PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN: {
      auto fk_res = ParseForeignKeyConstraint(constraint, /*inline_col=*/"");
      if (!fk_res.ok()) return fk_res.status();
      out->foreign_keys.push_back(std::move(fk_res.value()));
      return Status::Ok();
    }

    default:
      return Unsupported(fmt::format(
          "table constraint '{}'",
          PbEnumName(pg_query__constr_type__descriptor, constraint.contype)));
  }
}

// Inspects `type_name` for PostgreSQL `SERIAL` pseudo-types (`serial`,
// `serial4`, `smallserial`, `serial2` -> `INT4`; `bigserial`, `serial8` ->
// `INT8`), returning `std::nullopt` for regular SQL types.
Result<std::optional<LogicalType>> TryParseSerialPseudoType(
    const PgQuery__TypeName& type_name) {
  const auto names = PbNodes(type_name.names, type_name.n_names);
  if (names.empty()) {
    return std::optional<LogicalType>{std::nullopt};
  }
  auto qname = ExtractPgQualifiedName(names, "qualified serial type name");
  if (!qname.ok()) return qname.status();
  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return std::optional<LogicalType>{std::nullopt};
  }

  const std::string lower = ToLowerAscii(qname.value().name);
  LogicalType serial_type;
  if (lower == "serial" || lower == "serial4" || lower == "smallserial" ||
      lower == "serial2") {
    serial_type = LogicalType{TypeId::INT4};
  } else if (lower == "bigserial" || lower == "serial8") {
    serial_type = LogicalType{TypeId::INT8};
  } else {
    return std::optional<LogicalType>{std::nullopt};
  }

  if (!PbNodes(type_name.typmods, type_name.n_typmods).empty() ||
      !PbNodes(type_name.array_bounds, type_name.n_array_bounds).empty()) {
    return Unsupported("type modifiers or array bounds on SERIAL column");
  }
  return std::optional<LogicalType>{serial_type};
}

Result<ast::ColumnSpec> ParseColumnDef(const PgQuery__ColumnDef& col_def) {
  if (col_def.raw_default != nullptr || col_def.cooked_default != nullptr) {
    return Unsupported("column raw/cooked default outside constraint list");
  }
  if (col_def.coll_clause != nullptr) {
    return Unsupported("column COLLATE clause");
  }
  if (!PbStr(col_def.identity).empty()) {
    return Unsupported("direct ColumnDef.identity attribute");
  }
  if (!PbStr(col_def.generated).empty()) {
    return Unsupported("GENERATED ALWAYS AS columns");
  }
  if (!PbNodes(col_def.fdwoptions, col_def.n_fdwoptions).empty()) {
    return Unsupported("FDW column options");
  }

  const std::string_view colname = PbStr(col_def.colname);
  if (colname.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnDef missing colname");
  }
  if (col_def.type_name == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnDef missing typeName");
  }

  ast::ColumnSpec spec;
  spec.name = std::string(colname);

  auto serial_res = TryParseSerialPseudoType(*col_def.type_name);
  if (!serial_res.ok()) return serial_res.status();
  if (serial_res.value().has_value()) {
    spec.type = *serial_res.value();
    spec.type_ref = ast::TypeRef::FromResolved(*serial_res.value());
    spec.is_serial = true;
    spec.nullable = false;
  } else {
    auto col_tref = ParseTypeRef(*col_def.type_name);
    if (!col_tref.ok()) return col_tref.status();
    spec.type_ref = std::move(col_tref.value());
    spec.type = spec.type_ref.resolved.value_or(LogicalType{TypeId::INVALID});
    spec.nullable = !col_def.is_not_null;
  }

  bool saw_null = false;
  bool saw_not_null = (col_def.is_not_null != 0) || spec.is_serial;

  for (const PgQuery__Node* c_node :
       PbNodes(col_def.constraints, col_def.n_constraints)) {
    if (c_node == nullptr ||
        c_node->node_case != PG_QUERY__NODE__NODE_CONSTRAINT ||
        c_node->constraint == nullptr) {
      return Unsupported("unexpected column constraint node");
    }
    Status st = ApplyColumnConstraint(*c_node->constraint, &spec, &saw_null,
                                      &saw_not_null);
    if (!st.ok()) return st;
  }

  return spec;
}

Result<std::unique_ptr<ast::Statement>> ParseCreateStmt(
    const PgQuery__CreateStmt& stmt) {
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateStmt missing relation");
  }

  if (!PbNodes(stmt.inh_relations, stmt.n_inh_relations).empty()) {
    return Unsupported("table inheritance (INHERITS)");
  }
  if (stmt.partbound != nullptr || stmt.partspec != nullptr) {
    return Unsupported("partitioned tables");
  }
  if (stmt.of_typename != nullptr) {
    return Unsupported("CREATE TABLE ... OF type");
  }
  if (!PbNodes(stmt.nnconstraints, stmt.n_nnconstraints).empty()) {
    return Unsupported("table-level NOT NULL constraints");
  }
  if (!PbNodes(stmt.options, stmt.n_options).empty()) {
    return Unsupported("table storage options (WITH)");
  }
  if (stmt.oncommit != PG_QUERY__ON_COMMIT_ACTION__ON_COMMIT_ACTION_UNDEFINED &&
      stmt.oncommit != PG_QUERY__ON_COMMIT_ACTION__ONCOMMIT_NOOP) {
    return Unsupported("ON COMMIT actions");
  }
  if (!PbStr(stmt.tablespacename).empty()) {
    return Unsupported("TABLESPACE clause");
  }
  if (!PbStr(stmt.access_method).empty()) {
    return Unsupported("USING access method clause");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::CreateTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);

  size_t inline_pk_count = 0;

  for (const PgQuery__Node* elt :
       PbNodes(stmt.table_elts, stmt.n_table_elts)) {
    if (elt == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: null table element in CreateStmt");
    }

    if (elt->node_case == PG_QUERY__NODE__NODE_COLUMN_DEF &&
        elt->column_def != nullptr) {
      auto spec_res = ParseColumnDef(*elt->column_def);
      if (!spec_res.ok()) return spec_res.status();
      if (spec_res.value().is_primary_key) {
        ++inline_pk_count;
      }
      out->columns.push_back(std::move(spec_res.value()));
    } else if (elt->node_case == PG_QUERY__NODE__NODE_CONSTRAINT &&
               elt->constraint != nullptr) {
      // PostgreSQL places table-level `PRIMARY KEY`, `UNIQUE`, and `CHECK`
      // constraints inside `table_elts` as `Constraint` nodes.
      Status st = ApplyTableConstraint(*elt->constraint, out.get());
      if (!st.ok()) return st;
    } else {
      return Unsupported(
          fmt::format("table element '{}'", PbNodeTypeName(elt)));
    }
  }

  for (const PgQuery__Node* c_node :
       PbNodes(stmt.constraints, stmt.n_constraints)) {
    if (c_node == nullptr ||
        c_node->node_case != PG_QUERY__NODE__NODE_CONSTRAINT ||
        c_node->constraint == nullptr) {
      return Unsupported("unexpected table constraint node");
    }
    Status st = ApplyTableConstraint(*c_node->constraint, out.get());
    if (!st.ok()) return st;
  }

  if (inline_pk_count > 1 ||
      (inline_pk_count > 0 && !out->table_pk_cols.empty())) {
    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "multiple primary keys for table \"{}\" are not "
                          "allowed",
                          out->table_name);
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseCompositeTypeStmt(
    const PgQuery__CompositeTypeStmt& stmt) {
  if (stmt.typevar == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CompositeTypeStmt missing typevar");
  }
  const PgQuery__RangeVar& rv = *stmt.typevar;
  if (!PbStr(rv.catalogname).empty()) {
    return Unsupported("cross-database type reference");
  }
  const std::string_view rel_name = PbStr(rv.relname);
  if (rel_name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CompositeTypeStmt missing type name");
  }

  auto out = std::make_unique<ast::CreateTypeStmt>();
  out->schema_name = std::string(PbStr(rv.schemaname));
  out->type_name = std::string(rel_name);

  const auto cols = PbNodes(stmt.coldeflist, stmt.n_coldeflist);
  out->fields.reserve(cols.size());
  for (const PgQuery__Node* c_node : cols) {
    if (c_node == nullptr ||
        c_node->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
        c_node->column_def == nullptr) {
      return Unsupported("unexpected attribute node in CREATE TYPE");
    }
    const PgQuery__ColumnDef& cdef = *c_node->column_def;
    if (cdef.coll_clause != nullptr) {
      return Unsupported("COLLATE on composite type attribute");
    }
    if (!PbNodes(cdef.constraints, cdef.n_constraints).empty()) {
      return Unsupported("constraints on composite type attribute");
    }
    const std::string_view fname = PbStr(cdef.colname);
    if (fname.empty() || cdef.type_name == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CREATE TYPE attribute missing name/type");
    }
    auto tref = ParseTypeRef(*cdef.type_name);
    if (!tref.ok()) return tref.status();
    out->fields.push_back(
        ast::TypeFieldSpec{std::string(fname), std::move(tref.value())});
  }
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseDropStmt(
    const PgQuery__DropStmt& stmt) {
  if (stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_INDEX &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_SEQUENCE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_VIEW &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TYPE) {
    return Unsupported(fmt::format(
        "DROP {}",
        PbEnumName(pg_query__object_type__descriptor, stmt.remove_type)));
  }

  const bool is_cascade =
      (stmt.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);
  if (stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_BEHAVIOR_UNDEFINED &&
      stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_RESTRICT &&
      stmt.behavior != PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE) {
    return Unsupported("DROP behavior");
  }
  if (is_cascade &&
      stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_SEQUENCE) {
    return Unsupported("DROP SEQUENCE ... CASCADE");
  }
  if (stmt.concurrent) {
    return Unsupported("DROP CONCURRENTLY");
  }

  const auto objects = PbNodes(stmt.objects, stmt.n_objects);
  if (objects.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DropStmt missing objects");
  }
  if (objects.size() != 1 &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_VIEW &&
      stmt.remove_type != PG_QUERY__OBJECT_TYPE__OBJECT_TYPE) {
    return Unsupported("dropping multiple objects in one DROP statement");
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_TYPE) {
    auto out = std::make_unique<ast::DropTypeStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr ||
          target->node_case != PG_QUERY__NODE__NODE_TYPE_NAME ||
          target->type_name == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: expected TypeName in DROP TYPE");
      }
      const PgQuery__TypeName& tn = *target->type_name;
      if (!PbNodes(tn.array_bounds, tn.n_array_bounds).empty() ||
          !PbNodes(tn.typmods, tn.n_typmods).empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "cannot drop array or modified type directly");
      }
      const auto items = PbNodes(tn.names, tn.n_names);
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP TYPE");
      if (!qname.ok()) return qname.status();
      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA) {
    auto out = std::make_unique<ast::DropSchemaStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->schema_names.reserve(objects.size());

    // For `OBJECT_SCHEMA`, `libpg-query` stores each schema name directly as a
    // `NODE_STRING` inside `DropStmt.objects` (not wrapped in a `NODE_LIST`).
    for (const PgQuery__Node* target : objects) {
      auto sname = ExtractPgStringNode(target);
      if (!sname.ok()) return sname.status();
      if (sname.value().empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "schema name cannot be empty");
      }
      out->schema_names.push_back(std::move(sname.value()));
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_VIEW) {
    auto out = std::make_unique<ast::DropViewStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
          target->list == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: expected List in DropStmt.objects");
      }
      const auto items = PbNodes(target->list->items, target->list->n_items);
      if (items.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: empty object name list in DropStmt");
      }
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP");
      if (!qname.ok()) return qname.status();

      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }
    return out;
  }

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    auto out = std::make_unique<ast::DropTableStmt>();
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    out->targets.reserve(objects.size());

    for (const PgQuery__Node* target : objects) {
      if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
          target->list == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: expected List in DropStmt.objects");
      }
      const auto items = PbNodes(target->list->items, target->list->n_items);
      if (items.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: empty object name list in DropStmt");
      }
      auto qname = ExtractPgQualifiedName(
          items, "cross-database catalog qualification in DROP");
      if (!qname.ok()) return qname.status();

      out->targets.push_back(ast::TableRef{
          std::move(qname.value().schema),
          std::move(qname.value().name),
          {},
      });
    }

    // Mirror the first target into legacy single-table fields for callers.
    out->schema_name = out->targets[0].schema_name;
    out->table_name = out->targets[0].table_name;
    return out;
  }

  // Single-object `DROP INDEX` / `DROP SEQUENCE`.
  const PgQuery__Node* target = objects[0];
  if (target == nullptr || target->node_case != PG_QUERY__NODE__NODE_LIST ||
      target->list == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected List in DropStmt.objects");
  }

  const auto items = PbNodes(target->list->items, target->list->n_items);
  if (items.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: empty object name list in DropStmt");
  }

  auto qname = ExtractPgQualifiedName(
      items, "cross-database catalog qualification in DROP");
  if (!qname.ok()) return qname.status();

  std::string schema_name = std::move(qname.value().schema);
  std::string obj_name = std::move(qname.value().name);

  if (stmt.remove_type == PG_QUERY__OBJECT_TYPE__OBJECT_INDEX) {
    auto out = std::make_unique<ast::DropIndexStmt>();
    out->schema_name = std::move(schema_name);
    out->index_name = std::move(obj_name);
    out->if_exists = (stmt.missing_ok != 0);
    out->cascade = is_cascade;
    return out;
  }

  auto out = std::make_unique<ast::DropSequenceStmt>();
  out->schema_name = std::move(schema_name);
  out->seq_name = std::move(obj_name);
  out->if_exists = (stmt.missing_ok != 0);
  return out;
}

// Parses `ALTER TABLE [IF EXISTS] [schema.]table <cmd> [, <cmd> ...]`.
Result<std::unique_ptr<ast::Statement>> ParseAlterTableStmt(
    const PgQuery__AlterTableStmt& stmt) {
  if (stmt.objtype != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    return Unsupported(fmt::format(
        "ALTER {}",
        PbEnumName(pg_query__object_type__descriptor, stmt.objtype)));
  }
  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AlterTableStmt missing relation");
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::AlterTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  const auto cmds = PbNodes(stmt.cmds, stmt.n_cmds);
  if (cmds.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "ALTER TABLE requires at least one action");
  }
  out->actions.reserve(cmds.size());

  for (const PgQuery__Node* cmd_node : cmds) {
    if (cmd_node == nullptr ||
        cmd_node->node_case != PG_QUERY__NODE__NODE_ALTER_TABLE_CMD ||
        cmd_node->alter_table_cmd == nullptr) {
      return Unsupported("unexpected node in AlterTableStmt.cmds");
    }
    const PgQuery__AlterTableCmd& cmd = *cmd_node->alter_table_cmd;
    ast::AlterTableAction action;
    action.if_exists = (cmd.missing_ok != 0);
    action.if_not_exists = (cmd.missing_ok != 0);
    action.cascade = (cmd.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);

    switch (cmd.subtype) {
      case PG_QUERY__ALTER_TABLE_TYPE__AT_AddColumn: {
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
            cmd.def->column_def == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_AddColumn missing ColumnDef");
        }
        auto col_res = ParseColumnDef(*cmd.def->column_def);
        if (!col_res.ok()) return col_res.status();
        action.kind = ast::AlterTableActionKind::ADD_COLUMN;
        action.column_spec = std::move(col_res.value());
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropColumn: {
        action.kind = ast::AlterTableActionKind::DROP_COLUMN;
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_DropColumn missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_ColumnDefault: {
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_ColumnDefault missing column name");
        }
        if (cmd.def == nullptr) {
          action.kind = ast::AlterTableActionKind::DROP_DEFAULT;
        } else {
          auto expr = ParseExpr(cmd.def);
          if (!expr.ok()) return expr.status();
          action.kind = ast::AlterTableActionKind::SET_DEFAULT;
          action.default_expr_sql = ast::FormatExpr(*expr.value());
          action.default_expr = std::move(expr.value());
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_SetNotNull: {
        action.kind = ast::AlterTableActionKind::SET_NOT_NULL;
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_SetNotNull missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropNotNull: {
        action.kind = ast::AlterTableActionKind::DROP_NOT_NULL;
        action.col_name = std::string(PbStr(cmd.name));
        if (action.col_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_DropNotNull missing column name");
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_AlterColumnType: {
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_COLUMN_DEF ||
            cmd.def->column_def == nullptr ||
            cmd.def->column_def->type_name == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_AlterColumnType missing type_name");
        }
        const PgQuery__ColumnDef& cdef = *cmd.def->column_def;
        if (cdef.coll_clause != nullptr) {
          return Unsupported("COLLATE in ALTER COLUMN TYPE");
        }
        auto new_tref = ParseTypeRef(*cdef.type_name);
        if (!new_tref.ok()) return new_tref.status();

        action.kind = ast::AlterTableActionKind::ALTER_COLUMN_TYPE;
        action.col_name = std::string(PbStr(cmd.name));
        action.new_type_ref = std::move(new_tref.value());
        action.new_type =
            action.new_type_ref.resolved.value_or(LogicalType{TypeId::INVALID});
        if (cdef.raw_default != nullptr) {
          auto using_res = ParseExpr(cdef.raw_default);
          if (!using_res.ok()) return using_res.status();
          action.using_expr = std::move(using_res.value());
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_AddConstraint: {
        if (cmd.def == nullptr ||
            cmd.def->node_case != PG_QUERY__NODE__NODE_CONSTRAINT ||
            cmd.def->constraint == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_AddConstraint missing Constraint");
        }
        const PgQuery__Constraint& con = *cmd.def->constraint;
        if (con.deferrable || con.initdeferred) {
          return Unsupported("DEFERRABLE constraint in ALTER TABLE");
        }
        if (con.skip_validation) {
          return Unsupported("NOT VALID constraint in ALTER TABLE");
        }

        switch (con.contype) {
          case PG_QUERY__CONSTR_TYPE__CONSTR_PRIMARY: {
            if (!PbNodes(con.including, con.n_including).empty() ||
                con.where_clause != nullptr) {
              return Unsupported("PRIMARY KEY INCLUDE/WHERE in ALTER TABLE");
            }
            const auto keys = PbNodes(con.keys, con.n_keys);
            if (keys.empty()) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "Parser: ADD PRIMARY KEY missing keys");
            }
            action.kind = ast::AlterTableActionKind::ADD_PRIMARY_KEY;
            action.constraint_name = std::string(PbStr(con.conname));
            action.pk_columns.reserve(keys.size());
            for (const PgQuery__Node* k : keys) {
              auto cn = ExtractPgStringNode(k);
              if (!cn.ok()) return cn.status();
              action.pk_columns.push_back(std::move(cn.value()));
            }
            break;
          }

          case PG_QUERY__CONSTR_TYPE__CONSTR_UNIQUE: {
            if (con.nulls_not_distinct) {
              return Unsupported("UNIQUE NULLS NOT DISTINCT in ALTER TABLE");
            }
            if (!PbNodes(con.including, con.n_including).empty() ||
                con.where_clause != nullptr ||
                !PbStr(con.indexspace).empty()) {
              return Unsupported(
                  "UNIQUE INCLUDE/WHERE/TABLESPACE in ALTER TABLE");
            }
            const auto keys = PbNodes(con.keys, con.n_keys);
            if (keys.empty()) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "Parser: ADD UNIQUE missing keys");
            }
            action.kind = ast::AlterTableActionKind::ADD_UNIQUE;
            action.unique_spec.name = std::string(PbStr(con.conname));
            action.unique_spec.columns.reserve(keys.size());
            for (const PgQuery__Node* k : keys) {
              auto cn = ExtractPgStringNode(k);
              if (!cn.ok()) return cn.status();
              action.unique_spec.columns.push_back(std::move(cn.value()));
            }
            break;
          }

          case PG_QUERY__CONSTR_TYPE__CONSTR_CHECK: {
            if (con.is_no_inherit) {
              return Unsupported("NO INHERIT CHECK constraint in ALTER TABLE");
            }
            if (con.raw_expr == nullptr) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "Parser: ADD CHECK missing raw_expr");
            }
            auto expr = ParseExpr(con.raw_expr);
            if (!expr.ok()) return expr.status();
            action.kind = ast::AlterTableActionKind::ADD_CHECK;
            action.check_spec.name = std::string(PbStr(con.conname));
            action.check_spec.expr_sql = ast::FormatExpr(*expr.value());
            action.check_spec.expr = std::move(expr.value());
            break;
          }

          case PG_QUERY__CONSTR_TYPE__CONSTR_FOREIGN: {
            auto fk_res = ParseForeignKeyConstraint(con, /*inline_col=*/"");
            if (!fk_res.ok()) return fk_res.status();
            action.kind = ast::AlterTableActionKind::ADD_FOREIGN_KEY;
            action.fk_spec = std::move(fk_res.value());
            break;
          }

          default:
            return Unsupported(fmt::format(
                "ALTER TABLE ADD constraint '{}'",
                PbEnumName(pg_query__constr_type__descriptor, con.contype)));
        }
        break;
      }

      case PG_QUERY__ALTER_TABLE_TYPE__AT_DropConstraint: {
        action.kind = ast::AlterTableActionKind::DROP_CONSTRAINT;
        action.constraint_name = std::string(PbStr(cmd.name));
        if (action.constraint_name.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: AT_DropConstraint missing name");
        }
        break;
      }

      default:
        return Unsupported(fmt::format(
            "ALTER TABLE action '{}'",
            PbEnumName(pg_query__alter_table_type__descriptor, cmd.subtype)));
    }

    out->actions.push_back(std::move(action));
  }

  return out;
}

// Canonically deparses a `PgQuery__Node` (e.g. `ViewStmt.query`) back into
// valid PostgreSQL SQL via `libpg_query`'s built-in protobuf deparser so
// persisted view definitions never depend on fragile raw SQL string slicing.
Result<std::string> DeparseQueryNode(PgQuery__Node* query_node) {
  if (query_node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null query node for deparse");
  }

  PgQuery__RawStmt raw = PG_QUERY__RAW_STMT__INIT;
  raw.stmt = query_node;

  PgQuery__RawStmt* stmts[1] = {&raw};
  PgQuery__ParseResult pr = PG_QUERY__PARSE_RESULT__INIT;
  pr.version = PG_VERSION_NUM;
  pr.n_stmts = 1;
  pr.stmts = stmts;

  const size_t packed_size = pg_query__parse_result__get_packed_size(&pr);
  std::vector<uint8_t> buf(packed_size);
  pg_query__parse_result__pack(&pr, buf.data());

  PgQueryProtobuf pb{};
  pb.len = buf.size();
  pb.data = reinterpret_cast<char*>(buf.data());

  struct DeparseGuard {
    PgQueryDeparseResult res;
    ~DeparseGuard() { pg_query_free_deparse_result(res); }
  } guard{pg_query_deparse_protobuf(pb)};

  if (guard.res.error != nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Parser: failed to deparse view query: ") +
            (guard.res.error->message != nullptr ? guard.res.error->message
                                                 : "unknown error"));
  }
  if (guard.res.query == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: deparsed view query is null");
  }
  return std::string(guard.res.query);
}

// Parses `CREATE SCHEMA [IF NOT EXISTS] schema_name`. Rejects `AUTHORIZATION`
// roles and inline schema element lists with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseCreateSchemaStmt(
    const PgQuery__CreateSchemaStmt& stmt) {
  if (stmt.authrole != nullptr) {
    return Unsupported("CREATE SCHEMA ... AUTHORIZATION");
  }
  if (!PbNodes(stmt.schema_elts, stmt.n_schema_elts).empty()) {
    return Unsupported("CREATE SCHEMA with inline schema elements");
  }

  const std::string_view schema_name = PbStr(stmt.schemaname);
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE SCHEMA requires a schema name");
  }

  auto out = std::make_unique<ast::CreateSchemaStmt>();
  out->schema_name = std::string(schema_name);
  out->if_not_exists = (stmt.if_not_exists != 0);
  return out;
}

// Parses `CREATE [OR REPLACE] VIEW [schema.]v [(col1, ...)] AS <SelectStmt>`.
// Rejects `TEMP`/`UNLOGGED` views, `WITH (...)` options, and `WITH CHECK OPTION`
// with `0A000`, and canonically deparses `stmt.query` into `query_sql`.
Result<std::unique_ptr<ast::Statement>> ParseViewStmt(
    const PgQuery__ViewStmt& stmt) {
  if (stmt.view == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ViewStmt missing view RangeVar");
  }
  const std::string_view persistence = PbStr(stmt.view->relpersistence);
  if (persistence == "t") {
    return Unsupported("TEMPORARY VIEW");
  }
  if (persistence == "u") {
    return Unsupported("UNLOGGED VIEW");
  }
  if (!PbNodes(stmt.options, stmt.n_options).empty()) {
    return Unsupported("VIEW WITH (...) storage options");
  }
  if (stmt.with_check_option !=
          PG_QUERY__VIEW_CHECK_OPTION__VIEW_CHECK_OPTION_UNDEFINED &&
      stmt.with_check_option != PG_QUERY__VIEW_CHECK_OPTION__NO_CHECK_OPTION) {
    return Unsupported("WITH CHECK OPTION on VIEW");
  }

  auto rel = ParseRangeVar(*stmt.view, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  if (stmt.query == nullptr ||
      stmt.query->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      stmt.query->select_stmt == nullptr) {
    return Unsupported("non-SELECT query in CREATE VIEW");
  }

  auto parsed_query = ParseSelectStmtNode(*stmt.query->select_stmt,
                                          /*allow_locking_clause=*/false);
  if (!parsed_query.ok()) return parsed_query.status();

  auto deparsed_sql = DeparseQueryNode(stmt.query);
  if (!deparsed_sql.ok()) return deparsed_sql.status();

  auto out = std::make_unique<ast::CreateViewStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->view_name = std::move(rel.value().table_name);
  out->or_replace = (stmt.replace != 0);
  out->query = std::move(parsed_query.value());
  out->query_sql = std::move(deparsed_sql.value());

  const auto alias_nodes = PbNodes(stmt.aliases, stmt.n_aliases);
  out->col_names.reserve(alias_nodes.size());
  for (const PgQuery__Node* a_node : alias_nodes) {
    auto col_name = ExtractPgStringNode(a_node);
    if (!col_name.ok()) return col_name.status();
    out->col_names.push_back(std::move(col_name.value()));
  }

  return out;
}

// Parses `ALTER SCHEMA old RENAME TO new`, `ALTER VIEW [IF EXISTS] v RENAME TO
// new`, `ALTER TABLE [IF EXISTS] t RENAME TO t2`, and
// `ALTER TABLE [IF EXISTS] t RENAME [COLUMN] c1 TO c2`.
Result<std::unique_ptr<ast::Statement>> ParseRenameStmt(
    const PgQuery__RenameStmt& stmt) {
  const std::string_view new_name = PbStr(stmt.newname);
  if (new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "RENAME missing new name");
  }

  // Note: for `OBJECT_SCHEMA`, `libpg-query` leaves `stmt.relation == nullptr`
  // and stores the old schema name in `stmt.subname` — handle BEFORE the
  // `relation == nullptr` guard below.
  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_SCHEMA) {
    const std::string_view old_schema = PbStr(stmt.subname);
    if (old_schema.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "ALTER SCHEMA RENAME missing source schema name");
    }
    auto out = std::make_unique<ast::AlterSchemaStmt>();
    out->old_name = std::string(old_schema);
    out->new_name = std::string(new_name);
    return out;
  }

  if (stmt.relation == nullptr) {
    return Unsupported("RENAME statement without table relation");
  }

  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_VIEW) {
    auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
    if (!rel.ok()) return rel.status();
    auto out = std::make_unique<ast::AlterViewStmt>();
    out->schema_name = std::move(rel.value().schema_name);
    out->view_name = std::move(rel.value().table_name);
    out->if_exists = (stmt.missing_ok != 0);
    out->new_name = std::string(new_name);
    return out;
  }

  if (stmt.rename_type != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE &&
      !(stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_COLUMN &&
        stmt.relation_type == PG_QUERY__OBJECT_TYPE__OBJECT_TABLE)) {
    return Unsupported(fmt::format(
        "RENAME {}",
        PbEnumName(pg_query__object_type__descriptor, stmt.rename_type)));
  }

  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::AlterTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_exists = (stmt.missing_ok != 0);

  ast::AlterTableAction action;
  if (stmt.rename_type == PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    action.kind = ast::AlterTableActionKind::RENAME_TABLE;
    action.new_name = std::string(new_name);
  } else {
    const std::string_view old_col = PbStr(stmt.subname);
    if (old_col.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "RENAME COLUMN missing source column name");
    }
    action.kind = ast::AlterTableActionKind::RENAME_COLUMN;
    action.col_name = std::string(old_col);
    action.new_name = std::string(new_name);
  }
  out->actions.push_back(std::move(action));
  return out;
}

// Parses `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY]
// [RESTRICT|CASCADE]`.
Result<std::unique_ptr<ast::Statement>> ParseTruncateStmt(
    const PgQuery__TruncateStmt& stmt) {
  const auto rels = PbNodes(stmt.relations, stmt.n_relations);
  if (rels.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "TRUNCATE requires at least one table");
  }

  auto out = std::make_unique<ast::TruncateStmt>();
  out->restart_identity = (stmt.restart_seqs != 0);
  out->cascade = (stmt.behavior == PG_QUERY__DROP_BEHAVIOR__DROP_CASCADE);
  out->targets.reserve(rels.size());

  for (const PgQuery__Node* r_node : rels) {
    if (r_node == nullptr ||
        r_node->node_case != PG_QUERY__NODE__NODE_RANGE_VAR ||
        r_node->range_var == nullptr) {
      return Unsupported("unexpected node in TruncateStmt.relations");
    }
    auto ref = ParseRangeVar(*r_node->range_var, /*allow_alias=*/false);
    if (!ref.ok()) return ref.status();
    out->targets.push_back(std::move(ref.value()));
  }
  return out;
}

// Parses `CREATE TABLE [IF NOT EXISTS] t [(c1, ...)] AS <SelectStmt>
// [WITH [NO] DATA]`. Rejects `CREATE MATERIALIZED VIEW` and `SELECT ... INTO`.
Result<std::unique_ptr<ast::Statement>> ParseCreateTableAsStmt(
    const PgQuery__CreateTableAsStmt& stmt) {
  if (stmt.is_select_into) {
    return Unsupported("SELECT ... INTO");
  }
  if (stmt.objtype != PG_QUERY__OBJECT_TYPE__OBJECT_TABLE) {
    return Unsupported(fmt::format(
        "CREATE {} AS",
        PbEnumName(pg_query__object_type__descriptor, stmt.objtype)));
  }
  if (stmt.into == nullptr || stmt.into->rel == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateTableAsStmt missing into clause");
  }
  const PgQuery__IntoClause& into = *stmt.into;
  if (!PbStr(into.access_method).empty()) {
    return Unsupported("USING access method in CREATE TABLE AS");
  }
  if (!PbNodes(into.options, into.n_options).empty()) {
    return Unsupported("WITH storage options in CREATE TABLE AS");
  }
  if (into.on_commit !=
          PG_QUERY__ON_COMMIT_ACTION__ON_COMMIT_ACTION_UNDEFINED &&
      into.on_commit != PG_QUERY__ON_COMMIT_ACTION__ONCOMMIT_NOOP) {
    return Unsupported("ON COMMIT actions in CREATE TABLE AS");
  }
  if (!PbStr(into.table_space_name).empty()) {
    return Unsupported("TABLESPACE in CREATE TABLE AS");
  }

  auto rel = ParseRangeVar(*into.rel, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  if (stmt.query == nullptr ||
      stmt.query->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      stmt.query->select_stmt == nullptr) {
    return Unsupported("non-SELECT query in CREATE TABLE AS");
  }
  auto bound_query =
      ParseSelectStmtNode(*stmt.query->select_stmt,
                          /*allow_locking_clause=*/false);
  if (!bound_query.ok()) return bound_query.status();

  auto out = std::make_unique<ast::CreateTableAsStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_not_exists = (stmt.if_not_exists != 0);
  out->skip_data = (into.skip_data != 0);
  out->query = std::move(bound_query.value());

  const auto cnames = PbNodes(into.col_names, into.n_col_names);
  out->col_names.reserve(cnames.size());
  for (const PgQuery__Node* cn : cnames) {
    auto s = ExtractPgStringNode(cn);
    if (!s.ok()) return s.status();
    out->col_names.push_back(std::move(s.value()));
  }

  return out;
}

// Parses `IndexStmt` (`CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table
// (...)`):
//   - Requires explicit non-empty `idxname` (`0A000` for unnamed indexes).
//   - Allows omitted or `"btree"` `access_method`; rejects `"hash"`/`"gin"`/etc.
//   - Rejects partial `where_clause`, `CONCURRENTLY`, `INCLUDE` columns, `WITH`
//     options, `TABLESPACE`, `NULLS NOT DISTINCT`, and exclusion options.
//   - Rejects expression `IndexElem.expr`, explicit `nulls_ordering`,
//     collation, and custom opclasses (`0A000`).
Result<std::unique_ptr<ast::Statement>> ParseIndexStmt(
    const PgQuery__IndexStmt& stmt) {
  const std::string_view idxname = PbStr(stmt.idxname);
  if (idxname.empty()) {
    return Unsupported("unnamed index (explicit index name required)");
  }

  const std::string_view access_method = PbStr(stmt.access_method);
  if (!access_method.empty() && access_method != "btree") {
    return Unsupported(fmt::format("index access method '{}'", access_method));
  }

  if (!PbStr(stmt.table_space).empty()) {
    return Unsupported("TABLESPACE in CREATE INDEX");
  }
  if (!PbNodes(stmt.index_including_params, stmt.n_index_including_params)
           .empty()) {
    return Unsupported("INCLUDE columns in CREATE INDEX");
  }
  if (!PbNodes(stmt.options, stmt.n_options).empty()) {
    return Unsupported("WITH storage options in CREATE INDEX");
  }
  if (stmt.where_clause != nullptr) {
    return Unsupported("partial index (WHERE) in CREATE INDEX");
  }
  if (!PbNodes(stmt.exclude_op_names, stmt.n_exclude_op_names).empty()) {
    return Unsupported("exclusion index operators");
  }
  if (stmt.nulls_not_distinct) {
    return Unsupported("NULLS NOT DISTINCT in CREATE INDEX");
  }
  if (stmt.concurrent) {
    return Unsupported("CREATE INDEX CONCURRENTLY");
  }
  if (stmt.deferrable || stmt.initdeferred) {
    return Unsupported("DEFERRABLE index");
  }
  if (stmt.iswithoutoverlaps) {
    return Unsupported("WITHOUT OVERLAPS in CREATE INDEX");
  }

  if (stmt.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: IndexStmt missing relation");
  }
  auto rel = ParseRangeVar(*stmt.relation, /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  const auto params = PbNodes(stmt.index_params, stmt.n_index_params);
  if (params.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE INDEX must specify at least one column");
  }

  auto out = std::make_unique<ast::CreateIndexStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->index_name = std::string(idxname);
  out->is_unique = (stmt.unique != 0);
  out->if_not_exists = (stmt.if_not_exists != 0);
  out->columns.reserve(params.size());

  for (const PgQuery__Node* param_node : params) {
    if (param_node == nullptr ||
        param_node->node_case != PG_QUERY__NODE__NODE_INDEX_ELEM ||
        param_node->index_elem == nullptr) {
      return Unsupported("unexpected node in IndexStmt.indexParams");
    }
    const PgQuery__IndexElem& elem = *param_node->index_elem;

    if (elem.expr != nullptr) {
      return Unsupported("expression index in CREATE INDEX");
    }
    if (!PbNodes(elem.collation, elem.n_collation).empty()) {
      return Unsupported("COLLATE in CREATE INDEX");
    }
    if (!PbNodes(elem.opclass, elem.n_opclass).empty() ||
        !PbNodes(elem.opclassopts, elem.n_opclassopts).empty()) {
      return Unsupported("custom operator class in CREATE INDEX");
    }

    const std::string_view col_name = PbStr(elem.name);
    if (col_name.empty()) {
      return Unsupported("unnamed column in CREATE INDEX");
    }

    bool is_desc = false;
    switch (elem.ordering) {
      case PG_QUERY__SORT_BY_DIR__SORTBY_DESC:
        is_desc = true;
        break;
      case PG_QUERY__SORT_BY_DIR__SORT_BY_DIR_UNDEFINED:
      case PG_QUERY__SORT_BY_DIR__SORTBY_ASC:
      case PG_QUERY__SORT_BY_DIR__SORTBY_DEFAULT:
        is_desc = false;
        break;
      default:
        return Unsupported("custom USING sort operator in CREATE INDEX");
    }

    if (elem.nulls_ordering !=
            PG_QUERY__SORT_BY_NULLS__SORT_BY_NULLS_UNDEFINED &&
        elem.nulls_ordering != PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_DEFAULT) {
      return Unsupported("explicit NULLS FIRST/LAST ordering in CREATE INDEX");
    }

    out->columns.push_back(
        ast::IndexColumnSpec{std::string(col_name), is_desc});
  }

  return out;
}

// -----------------------------------------------------------------------------
// DML (`INSERT`, `UPDATE`, `DELETE`) Statement Converters
// -----------------------------------------------------------------------------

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
      return Unsupported("partial index predicate in ON CONFLICT");
    }

    out.constraint_name = std::string(PbStr(infer.conname));

    const auto elems = PbNodes(infer.index_elems, infer.n_index_elems);
    out.arbiter_columns.reserve(elems.size());
    for (const PgQuery__Node* elem_node : elems) {
      if (elem_node == nullptr ||
          elem_node->node_case != PG_QUERY__NODE__NODE_INDEX_ELEM ||
          elem_node->index_elem == nullptr) {
        return Unsupported("unexpected ON CONFLICT arbiter element");
      }

      const PgQuery__IndexElem& elem = *elem_node->index_elem;
      if (elem.expr != nullptr) {
        return Unsupported("expression arbiter in ON CONFLICT");
      }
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

      const std::string_view col_name = PbStr(elem.name);
      if (col_name.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: ON CONFLICT IndexElem missing column name");
      }
      out.arbiter_columns.emplace_back(col_name);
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
    if (!PbNodes(rt.indirection, rt.n_indirection).empty()) {
      return Unsupported(
          "subscripted or composite field target in ON CONFLICT DO UPDATE");
    }

    const std::string_view col_name = PbStr(rt.name);
    if (col_name.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: ON CONFLICT DO UPDATE ResTarget missing column name");
    }
    if (rt.val == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: ON CONFLICT DO UPDATE ResTarget missing val");
    }

    auto val_expr = ParseExpr(rt.val);
    if (!val_expr.ok()) {
      return val_expr.status();
    }

    out.assignments.push_back(ast::UpdateAssignment{
        std::string(col_name), std::move(val_expr.value())});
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
  if (!rel.ok()) return rel.status();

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
      if (!rows_res.ok()) return rows_res.status();
      out->values_rows = std::move(rows_res.value());
    } else {
      auto query_res =
          ParseSelectStmtNode(inner_sel, /*allow_locking_clause=*/false);
      if (!query_res.ok()) return query_res.status();
      out->query = std::move(query_res.value());
    }
  }

  if (stmt.on_conflict_clause != nullptr) {
    auto oc_res = ParseOnConflictClause(*stmt.on_conflict_clause);
    if (!oc_res.ok()) return oc_res.status();
    out->on_conflict = std::move(oc_res.value());
  }

  if (stmt.returning_clause != nullptr) {
    auto ret_res = ParseReturningClause(*stmt.returning_clause);
    if (!ret_res.ok()) return ret_res.status();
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
  if (!rel.ok()) return rel.status();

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
    if (!root_from.ok()) return root_from.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_from.value());
    for (size_t i = 1; i < from_nodes.size(); ++i) {
      auto next = ParseTableExpr(from_nodes[i]);
      if (!next.ok()) return next.status();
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

    if (!PbNodes(rt.indirection, rt.n_indirection).empty()) {
      return Unsupported("subscripted or composite field target in UPDATE");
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
    if (!val_expr.ok()) return val_expr.status();

    out->assignments.push_back(ast::UpdateAssignment{
        std::string(col_name), std::move(val_expr.value())});
  }

  if (stmt.where_clause != nullptr) {
    auto where_expr = ParseExpr(stmt.where_clause);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  if (stmt.returning_clause != nullptr) {
    auto ret_res = ParseReturningClause(*stmt.returning_clause);
    if (!ret_res.ok()) return ret_res.status();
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
  if (!rel.ok()) return rel.status();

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
    if (!root_using.ok()) return root_using.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_using.value());
    for (size_t i = 1; i < using_nodes.size(); ++i) {
      auto next = ParseTableExpr(using_nodes[i]);
      if (!next.ok()) return next.status();
      cur = std::make_unique<ast::JoinTableExpr>(
          ast::JoinType::CROSS, std::move(cur), std::move(next.value()));
    }
    out->using_expr = std::move(cur);
  }

  if (stmt.where_clause != nullptr) {
    auto where_expr = ParseExpr(stmt.where_clause);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  if (stmt.returning_clause != nullptr) {
    auto ret_res = ParseReturningClause(*stmt.returning_clause);
    if (!ret_res.ok()) return ret_res.status();
    out->returning = std::move(ret_res.value());
  }

  return out;
}

// -----------------------------------------------------------------------------
// Transaction & Utility (`EXPLAIN`, `VACUUM`, `ANALYZE`) Statement Converters
// -----------------------------------------------------------------------------

// Extracts a Boolean-valued integer/bool constant from a transaction-mode
// `DefElem` (`transaction_read_only` or `transaction_deferrable`). PostgreSQL's
// grammar constructs `A_Const` wrapping an integer `0`/`1`, and this helper
// also handles `boolval`/`Integer`/`Boolean` nodes defensively.
Result<bool> ExtractTxnBoolOption(const PgQuery__DefElem& de,
                                  std::string_view defname) {
  if (de.arg == nullptr) {
    return Unsupported(fmt::format("transaction option '{}'", defname));
  }

  const PgQuery__Node* arg = de.arg;
  if (arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
      arg->a_const != nullptr) {
    const PgQuery__AConst& c = *arg->a_const;
    if (!c.isnull && c.val_case == PG_QUERY__A__CONST__VAL_IVAL &&
        c.ival != nullptr) {
      return c.ival->ival != 0;
    }
    if (!c.isnull && c.val_case == PG_QUERY__A__CONST__VAL_BOOLVAL &&
        c.boolval != nullptr) {
      return c.boolval->boolval != 0;
    }
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: {} missing integer/bool constant", defname);
  }

  if (arg->node_case == PG_QUERY__NODE__NODE_INTEGER &&
      arg->integer != nullptr) {
    return arg->integer->ival != 0;
  }
  if (arg->node_case == PG_QUERY__NODE__NODE_BOOLEAN &&
      arg->boolean != nullptr) {
    return arg->boolean->boolval != 0;
  }

  return Unsupported(
      fmt::format("non-constant transaction option '{}'", defname));
}

// Parses PostgreSQL transaction-mode `DefElem` lists shared across `BEGIN`,
// `START TRANSACTION`, `SET TRANSACTION`, and `SET SESSION CHARACTERISTICS`:
//   - `transaction_isolation`: `"repeatable read"` -> `REPEATABLE_READ`,
//     `"read committed"` -> `READ_COMMITTED`,
//     `"serializable"` -> `SERIALIZABLE`; `"read uncommitted"` and any unknown
//     level fail with `0A000`.
//   - `transaction_read_only`: non-zero (`READ ONLY`) -> `AccessMode::READ_ONLY`,
//     zero (`READ WRITE`) -> `AccessMode::READ_WRITE`.
//   - `transaction_deferrable`: non-zero (`DEFERRABLE`) -> `true`,
//     zero (`NOT DEFERRABLE`) -> `false`.
//
// Options are applied sequentially without rejecting repeated categories so
// that, matching PostgreSQL's `transaction_mode_list`, the last option wins
// (e.g. `BEGIN READ ONLY, READ WRITE` resolves to `READ_WRITE`, and
// `BEGIN DEFERRABLE, NOT DEFERRABLE` resolves to `false`).
Status ParseTxnModeOptions(std::span<PgQuery__Node* const> nodes,
                           std::optional<IsolationLevel>* iso,
                           std::optional<AccessMode>* mode,
                           std::optional<bool>* deferrable) {
  for (const PgQuery__Node* opt_node : nodes) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected transaction option node");
    }

    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string_view defname = PbStr(de.defname);

    if (de.arg == nullptr) {
      return Unsupported(fmt::format("transaction option '{}'", defname));
    }

    if (defname == "transaction_isolation") {
      std::string_view iso_str;
      if (de.arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
          de.arg->a_const != nullptr) {
        const PgQuery__AConst& a_const = *de.arg->a_const;
        if (a_const.isnull ||
            a_const.val_case != PG_QUERY__A__CONST__VAL_SVAL ||
            a_const.sval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: transaction_isolation missing sval");
        }
        iso_str = PbStr(a_const.sval->sval);
      } else if (de.arg->node_case == PG_QUERY__NODE__NODE_STRING &&
                 de.arg->string != nullptr) {
        iso_str = PbStr(de.arg->string->sval);
      } else {
        return Unsupported(
            fmt::format("non-constant transaction option '{}'", defname));
      }

      if (iso_str == "repeatable read") {
        *iso = IsolationLevel::REPEATABLE_READ;
      } else if (iso_str == "read committed") {
        *iso = IsolationLevel::READ_COMMITTED;
      } else if (iso_str == "serializable") {
        *iso = IsolationLevel::SERIALIZABLE;
      } else {
        return Unsupported(fmt::format("isolation level '{}'", iso_str));
      }
    } else if (defname == "transaction_read_only") {
      auto read_only = ExtractTxnBoolOption(de, defname);
      if (!read_only.ok()) return read_only.status();
      *mode = read_only.value() ? AccessMode::READ_ONLY
                                : AccessMode::READ_WRITE;
    } else if (defname == "transaction_deferrable") {
      auto is_deferrable = ExtractTxnBoolOption(de, defname);
      if (!is_deferrable.ok()) return is_deferrable.status();
      *deferrable = is_deferrable.value();
    } else {
      return Unsupported(fmt::format("transaction option '{}'", defname));
    }
  }

  return Status::Ok();
}

// Extracts the savepoint name from `SAVEPOINT`, `ROLLBACK TO [SAVEPOINT]`, or
// `RELEASE [SAVEPOINT]`. Modern `libpg-query` sets `stmt.savepoint_name`,
// while older grammar variants encoded `DefElem("savepoint_name", String|AConst)`
// inside `stmt.options`; checking both avoids fragility while still rejecting
// `AND CHAIN` or unexpected extra options with `0A000`.
Result<std::string> ExtractSavepointName(
    const PgQuery__TransactionStmt& stmt) {
  if (stmt.chain) {
    return Unsupported("AND CHAIN on savepoint statement");
  }

  std::string name(PbStr(stmt.savepoint_name));
  const auto options = PbNodes(stmt.options, stmt.n_options);

  if (!name.empty()) {
    if (!options.empty()) {
      return Unsupported("savepoint options");
    }
    return name;
  }

  for (const PgQuery__Node* opt_node : options) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected savepoint option node");
    }

    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string_view defname = PbStr(de.defname);
    if (defname != "savepoint_name") {
      return Unsupported(fmt::format("savepoint option '{}'", defname));
    }
    if (de.arg == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: savepoint_name DefElem missing arg");
    }

    if (de.arg->node_case == PG_QUERY__NODE__NODE_STRING &&
        de.arg->string != nullptr) {
      name = std::string(PbStr(de.arg->string->sval));
    } else if (de.arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
               de.arg->a_const != nullptr && !de.arg->a_const->isnull &&
               de.arg->a_const->val_case == PG_QUERY__A__CONST__VAL_SVAL &&
               de.arg->a_const->sval != nullptr) {
      name = std::string(PbStr(de.arg->a_const->sval->sval));
    } else {
      return Unsupported("non-string savepoint_name option");
    }
  }

  if (name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TransactionStmt missing savepoint_name");
  }
  return name;
}

// Parses `TransactionStmt`:
//   - `TRANS_STMT_BEGIN` / `TRANS_STMT_START`:
//       `options` holds `DefElem` nodes (`transaction_isolation`,
//       `transaction_read_only`, `transaction_deferrable`). Omitted fields stay
//       `std::nullopt` so `Session` inherits session defaults at `BEGIN` time.
//   - `TRANS_STMT_COMMIT` / `TRANS_STMT_ROLLBACK`: propagates `stmt.chain`
//     (`AND [NO] CHAIN`) and rejects non-empty `options` with `0A000`.
//   - `TRANS_STMT_SAVEPOINT` / `TRANS_STMT_ROLLBACK_TO` / `TRANS_STMT_RELEASE`:
//     extracts savepoint identifier and rejects `chain` / extra options.
//   - 2PC (`TRANS_STMT_PREPARE`, `COMMIT_PREPARED`, `ROLLBACK_PREPARED`):
//     rejected with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseTransactionStmt(
    const PgQuery__TransactionStmt& stmt) {
  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_BEGIN ||
      stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_START) {
    if (stmt.chain) {
      return Unsupported("AND CHAIN on BEGIN");
    }

    std::optional<IsolationLevel> iso;
    std::optional<AccessMode> mode;
    std::optional<bool> deferrable;
    Status st = ParseTxnModeOptions(PbNodes(stmt.options, stmt.n_options), &iso,
                                    &mode, &deferrable);
    if (!st.ok()) {
      return st;
    }

    return std::make_unique<ast::BeginStmt>(iso, mode, deferrable);
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_COMMIT) {
    if (!PbNodes(stmt.options, stmt.n_options).empty()) {
      return Unsupported("COMMIT options");
    }
    return std::make_unique<ast::CommitStmt>(stmt.chain != 0);
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_ROLLBACK) {
    if (!PbNodes(stmt.options, stmt.n_options).empty()) {
      return Unsupported("ROLLBACK options");
    }
    return std::make_unique<ast::RollbackStmt>(stmt.chain != 0);
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_SAVEPOINT) {
    auto sp_name = ExtractSavepointName(stmt);
    if (!sp_name.ok()) return sp_name.status();
    return std::make_unique<ast::SavepointStmt>(std::move(sp_name).value());
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_ROLLBACK_TO) {
    auto sp_name = ExtractSavepointName(stmt);
    if (!sp_name.ok()) return sp_name.status();
    return std::make_unique<ast::RollbackToSavepointStmt>(
        std::move(sp_name).value());
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_RELEASE) {
    auto sp_name = ExtractSavepointName(stmt);
    if (!sp_name.ok()) return sp_name.status();
    return std::make_unique<ast::ReleaseSavepointStmt>(
        std::move(sp_name).value());
  }

  return Unsupported(fmt::format(
      "transaction statement kind '{}'",
      PbEnumName(pg_query__transaction_stmt_kind__descriptor, stmt.kind)));
}

// Extracts a single constant GUC argument (`A_Const` integer, float/numeric
// string, text, or boolean) as canonical string `value_text`.
// Formatting signed integers explicitly (`std::to_string`) preserves negative
// values such as `SET statement_timeout = -1` so `Session`'s `ParsePgTimeoutMs`
// rejects them cleanly with SQLSTATE `22023` (`invalid_parameter_value`).
Result<std::string> ExtractGucValueText(const PgQuery__Node* arg) {
  if (arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null argument node in SET statement");
  }

  // `SET TIME ZONE INTERVAL '+08:00'` wraps the literal string inside a
  // `TypeCast` targeting `interval`; unwrap only `interval` casts.
  if (arg->node_case == PG_QUERY__NODE__NODE_TYPE_CAST &&
      arg->type_cast != nullptr && arg->type_cast->arg != nullptr &&
      arg->type_cast->type_name != nullptr) {
    auto base_t = ExtractBaseTypeName(*arg->type_cast->type_name);
    if (base_t.ok() && base_t.value() == "interval") {
      return ExtractGucValueText(arg->type_cast->arg);
    }
  }

  // `SET TIME ZONE -5` or `SET TIME ZONE +8` may emit a unary `A_Expr`
  // wrapping an integer/float `A_Const`.
  if (arg->node_case == PG_QUERY__NODE__NODE_A_EXPR &&
      arg->a_expr != nullptr &&
      arg->a_expr->kind == PG_QUERY__A__EXPR__KIND__AEXPR_OP &&
      arg->a_expr->lexpr == nullptr && arg->a_expr->rexpr != nullptr) {
    const auto op_nodes = PbNodes(arg->a_expr->name, arg->a_expr->n_name);
    if (op_nodes.size() == 1) {
      auto op_res = ExtractPgStringNode(op_nodes[0]);
      if (op_res.ok() && (op_res.value() == "-" || op_res.value() == "+")) {
        auto rhs_res = ExtractGucValueText(arg->a_expr->rexpr);
        if (!rhs_res.ok()) return rhs_res.status();
        return op_res.value() + rhs_res.value();
      }
    }
  }

  if (arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
      arg->a_const != nullptr) {
    const PgQuery__AConst& c = *arg->a_const;
    if (c.isnull) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "SET parameter value cannot be NULL");
    }

    switch (c.val_case) {
      case PG_QUERY__A__CONST__VAL_IVAL:
        if (c.ival == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing ival payload");
        }
        return std::to_string(static_cast<int64_t>(c.ival->ival));

      case PG_QUERY__A__CONST__VAL_FVAL:
        if (c.fval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing fval payload");
        }
        return std::string(PbStr(c.fval->fval));

      case PG_QUERY__A__CONST__VAL_SVAL:
        if (c.sval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing sval payload");
        }
        return std::string(PbStr(c.sval->sval));

      case PG_QUERY__A__CONST__VAL_BOOLVAL:
        if (c.boolval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing boolval payload");
        }
        return c.boolval->boolval != 0 ? std::string("true")
                                       : std::string("false");

      case PG_QUERY__A__CONST__VAL_BSVAL:
        return Unsupported("bit string literal in SET statement");

      case PG_QUERY__A__CONST__VAL__NOT_SET:
      default:
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: SET A_Const missing literal payload");
    }
  }

  // Defensive fallbacks in case a grammar path emits raw scalar value nodes
  // directly rather than wrapping them inside `A_Const`.
  switch (arg->node_case) {
    case PG_QUERY__NODE__NODE_INTEGER:
      if (arg->integer != nullptr) {
        return std::to_string(static_cast<int64_t>(arg->integer->ival));
      }
      break;

    case PG_QUERY__NODE__NODE_FLOAT:
      if (arg->float_ != nullptr) {
        return std::string(PbStr(arg->float_->fval));
      }
      break;

    case PG_QUERY__NODE__NODE_STRING:
      if (arg->string != nullptr) {
        return std::string(PbStr(arg->string->sval));
      }
      break;

    case PG_QUERY__NODE__NODE_BOOLEAN:
      if (arg->boolean != nullptr) {
        return arg->boolean->boolval != 0 ? std::string("true")
                                          : std::string("false");
      }
      break;

    default:
      break;
  }

  return Unsupported(fmt::format("non-constant expression '{}' in SET",
                                 PbNodeTypeName(arg)));
}

// Parses `VariableSetStmt`:
//   - `VAR_SET_MULTI`:
//       `SET TRANSACTION ...` (`name == "transaction"`, `!is_local`) and
//       `SET SESSION CHARACTERISTICS AS TRANSACTION ...` (`name == "session
//       characteristics"`, `!is_local`); rejects `SET LOCAL TRANSACTION` and
//       unknown multi-option forms with `0A000`.
//   - `VAR_SET_VALUE`:
//       `SET [SESSION | LOCAL] <name> = <const>` -> `ast::SetGucStmt` with
//       single `A_Const` formatted into `value_text`. Rejects multi-argument
//       lists (e.g. `SET search_path = a, b`) and non-constant expressions.
//   - `VAR_SET_DEFAULT`:
//       `SET [SESSION | LOCAL] <name> TO DEFAULT` -> `ast::SetGucStmt` with
//       `is_default = true`.
//   - `VAR_RESET` / `VAR_RESET_ALL`:
//       `RESET <name>` / `RESET ALL` -> `ast::SetGucStmt` with `is_reset = true`
//       (and `is_reset_all = true`, empty `name` for `RESET ALL`).
Result<std::unique_ptr<ast::Statement>> ParseVariableSetStmt(
    const PgQuery__VariableSetStmt& stmt) {
  const std::string lower_name = ToLowerAscii(PbStr(stmt.name));

  switch (stmt.kind) {
    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_MULTI: {
      if (stmt.is_local) {
        return Unsupported("SET LOCAL TRANSACTION");
      }
      if (lower_name != "transaction" &&
          lower_name != "session characteristics") {
        return Unsupported(
            fmt::format("SET multi-option '{}'", PbStr(stmt.name)));
      }

      std::optional<IsolationLevel> iso;
      std::optional<AccessMode> mode;
      std::optional<bool> deferrable;
      Status st = ParseTxnModeOptions(PbNodes(stmt.args, stmt.n_args), &iso,
                                      &mode, &deferrable);
      if (!st.ok()) {
        return st;
      }

      if (lower_name == "transaction") {
        return std::make_unique<ast::SetTransactionStmt>(iso, mode, deferrable);
      }
      return std::make_unique<ast::SetSessionCharacteristicsStmt>(iso, mode,
                                                                  deferrable);
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_VALUE: {
      if (lower_name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: VariableSetStmt VAR_SET_VALUE missing name");
      }

      const auto args = PbNodes(stmt.args, stmt.n_args);
      if (args.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "SET statement requires a parameter value");
      }
      if (args.size() != 1 && lower_name != "search_path") {
        return Unsupported("multi-argument SET statement");
      }

      auto out = std::make_unique<ast::SetGucStmt>();
      out->name = lower_name;
      out->is_local = (stmt.is_local != 0);
      out->value_list.reserve(args.size());
      for (const PgQuery__Node* arg : args) {
        auto val_res = ExtractGucValueText(arg);
        if (!val_res.ok()) {
          return val_res.status();
        }
        out->value_list.push_back(std::move(val_res).value());
      }
      if (out->value_list.size() == 1) {
        out->value_text = out->value_list[0];
      }
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_DEFAULT: {
      if (lower_name.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: VariableSetStmt VAR_SET_DEFAULT missing name");
      }
      if (!PbNodes(stmt.args, stmt.n_args).empty()) {
        return Unsupported("arguments in SET ... TO DEFAULT");
      }

      auto out = std::make_unique<ast::SetGucStmt>();
      out->name = lower_name;
      out->is_local = (stmt.is_local != 0);
      out->is_default = true;
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_RESET: {
      if (lower_name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: VariableSetStmt VAR_RESET missing name");
      }
      if (stmt.is_local) {
        return Unsupported("LOCAL RESET");
      }

      auto out = std::make_unique<ast::SetGucStmt>();
      out->name = lower_name;
      out->is_reset = true;
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_RESET_ALL: {
      auto out = std::make_unique<ast::SetGucStmt>();
      out->is_reset = true;
      out->is_reset_all = true;
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_CURRENT:
      return Unsupported("SET ... FROM CURRENT");

    case PG_QUERY__VARIABLE_SET_KIND__VARIABLE_SET_KIND_UNDEFINED:
    default:
      return Unsupported(fmt::format(
          "SET/RESET statement '{}'",
          lower_name.empty() ? "<all>" : lower_name));
  }
}

// Parses `VariableShowStmt` (`SHOW <name>`), normalizing `name` to lowercase
// and rejecting `SHOW ALL` with `0A000` (multi-row parameter enumeration is
// deferred).
Result<std::unique_ptr<ast::Statement>> ParseVariableShowStmt(
    const PgQuery__VariableShowStmt& stmt) {
  std::string lower_name = ToLowerAscii(PbStr(stmt.name));
  if (lower_name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: VariableShowStmt missing name");
  }
  if (lower_name == "all") {
    return Unsupported("SHOW ALL");
  }
  return std::make_unique<ast::ShowGucStmt>(std::move(lower_name));
}

Result<bool> ParseBooleanKeyword(std::string_view text) {
  const std::string low = ToLowerAscii(text);
  if (low == "true" || low == "t" || low == "on" || low == "yes" ||
      low == "1") {
    return true;
  }
  if (low == "false" || low == "f" || low == "off" || low == "no" ||
      low == "0") {
    return false;
  }
  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

Result<bool> ParseDefElemBoolean(const PgQuery__DefElem& de) {
  if (de.arg == nullptr) {
    return true;
  }

  const PgQuery__Node* arg = de.arg;
  switch (arg->node_case) {
    case PG_QUERY__NODE__NODE_INTEGER:
      if (arg->integer != nullptr) {
        return arg->integer->ival != 0;
      }
      break;

    case PG_QUERY__NODE__NODE_BOOLEAN:
      if (arg->boolean != nullptr) {
        return arg->boolean->boolval != 0;
      }
      break;

    case PG_QUERY__NODE__NODE_STRING:
      if (arg->string != nullptr) {
        return ParseBooleanKeyword(PbStr(arg->string->sval));
      }
      break;

    case PG_QUERY__NODE__NODE_A_CONST:
      if (arg->a_const != nullptr && !arg->a_const->isnull) {
        const PgQuery__AConst& c = *arg->a_const;
        if (c.val_case == PG_QUERY__A__CONST__VAL_BOOLVAL &&
            c.boolval != nullptr) {
          return c.boolval->boolval != 0;
        }
        if (c.val_case == PG_QUERY__A__CONST__VAL_IVAL && c.ival != nullptr) {
          return c.ival->ival != 0;
        }
        if (c.val_case == PG_QUERY__A__CONST__VAL_SVAL && c.sval != nullptr) {
          return ParseBooleanKeyword(PbStr(c.sval->sval));
        }
      }
      break;

    default:
      break;
  }

  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

// Parses `ExplainStmt` (`EXPLAIN [ANALYZE] <SELECT | INSERT | UPDATE | DELETE>`).
// Allows only the `"analyze"` option (with optional Boolean argument) and
// rejects all other options (`VERBOSE`, `FORMAT`, `BUFFERS`, etc.) and any
// non-DML/non-query inner statement with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseExplainStmt(
    const PgQuery__ExplainStmt& stmt) {
  bool analyze = false;
  bool saw_analyze = false;

  for (const PgQuery__Node* opt_node : PbNodes(stmt.options, stmt.n_options)) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected EXPLAIN option node");
    }
    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string_view defname = PbStr(de.defname);

    if (ToLowerAscii(defname) == "analyze") {
      if (saw_analyze) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant options");
      }
      auto flag = ParseDefElemBoolean(de);
      if (!flag.ok()) return flag.status();
      analyze = flag.value();
      saw_analyze = true;
    } else {
      return Unsupported(fmt::format("EXPLAIN option '{}'", defname));
    }
  }

  if (stmt.query == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ExplainStmt missing query");
  }

  auto inner = ParseSingleStatement(stmt.query);
  if (!inner.ok()) return inner.status();

  const ast::StmtKind k = inner.value()->kind;
  if (k != ast::StmtKind::SELECT && k != ast::StmtKind::INSERT &&
      k != ast::StmtKind::UPDATE && k != ast::StmtKind::DELETE) {
    return Unsupported("EXPLAIN for non-query/non-DML statement");
  }

  auto out = std::make_unique<ast::ExplainStmt>();
  out->analyze = analyze;
  out->inner = std::move(inner.value());
  return out;
}

// Parses `VacuumStmt`.
// In `libpg-query`, `VACUUM` sets `is_vacuumcmd: true` whereas standalone
// `ANALYZE` leaves `is_vacuumcmd` false:
//   - `VACUUM;`: bare command only (rejects options and table list with 0A000).
//   - `ANALYZE [table];`: empty `rels` analyzes all tables; 1 `VacuumRelation`
//     analyzes that table; >1 tables, `va_cols`, or options -> 0A000.
Result<std::unique_ptr<ast::Statement>> ParseVacuumStmt(
    const PgQuery__VacuumStmt& stmt) {
  const auto options = PbNodes(stmt.options, stmt.n_options);
  const auto rels = PbNodes(stmt.rels, stmt.n_rels);

  if (!stmt.is_vacuumcmd) {
    if (!options.empty()) {
      return Unsupported("ANALYZE options");
    }

    auto out = std::make_unique<ast::AnalyzeStmt>();
    if (rels.empty()) {
      return out;
    }
    if (rels.size() > 1) {
      return Unsupported("ANALYZE multiple tables");
    }

    const PgQuery__Node* r_node = rels[0];
    if (r_node == nullptr ||
        r_node->node_case != PG_QUERY__NODE__NODE_VACUUM_RELATION ||
        r_node->vacuum_relation == nullptr) {
      return Unsupported("unexpected node in ANALYZE relation list");
    }
    const PgQuery__VacuumRelation& vrel = *r_node->vacuum_relation;

    if (!PbNodes(vrel.va_cols, vrel.n_va_cols).empty()) {
      return Unsupported("ANALYZE column list");
    }
    if (vrel.relation == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: VacuumRelation missing relation");
    }

    auto rel = ParseRangeVar(*vrel.relation, /*allow_alias=*/false);
    if (!rel.ok()) return rel.status();
    out->table = std::move(rel.value());
    return out;
  }

  if (!options.empty()) {
    return Unsupported("VACUUM options (FULL, FREEZE, ANALYZE, etc.)");
  }
  if (!rels.empty()) {
    return Unsupported("table-specific VACUUM");
  }

  return std::make_unique<ast::VacuumStmt>();
}

// -----------------------------------------------------------------------------
// Statement Node Dispatch (`PgQuery__Node` -> `ast::Statement`)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(
    const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null PostgreSQL statement node");
  }

  switch (node->node_case) {
    case PG_QUERY__NODE__NODE_SELECT_STMT:
      if (node->select_stmt == nullptr) break;
      return ParseSelectStmt(*node->select_stmt);

    case PG_QUERY__NODE__NODE_INSERT_STMT:
      if (node->insert_stmt == nullptr) break;
      return ParseInsertStmt(*node->insert_stmt);

    case PG_QUERY__NODE__NODE_UPDATE_STMT:
      if (node->update_stmt == nullptr) break;
      return ParseUpdateStmt(*node->update_stmt);

    case PG_QUERY__NODE__NODE_DELETE_STMT:
      if (node->delete_stmt == nullptr) break;
      return ParseDeleteStmt(*node->delete_stmt);

    case PG_QUERY__NODE__NODE_CREATE_STMT:
      if (node->create_stmt == nullptr) break;
      return ParseCreateStmt(*node->create_stmt);

    case PG_QUERY__NODE__NODE_INDEX_STMT:
      if (node->index_stmt == nullptr) break;
      return ParseIndexStmt(*node->index_stmt);

    case PG_QUERY__NODE__NODE_DROP_STMT:
      if (node->drop_stmt == nullptr) break;
      return ParseDropStmt(*node->drop_stmt);

    case PG_QUERY__NODE__NODE_TRANSACTION_STMT:
      if (node->transaction_stmt == nullptr) break;
      return ParseTransactionStmt(*node->transaction_stmt);

    case PG_QUERY__NODE__NODE_VARIABLE_SET_STMT:
      if (node->variable_set_stmt == nullptr) break;
      return ParseVariableSetStmt(*node->variable_set_stmt);

    case PG_QUERY__NODE__NODE_VARIABLE_SHOW_STMT:
      if (node->variable_show_stmt == nullptr) break;
      return ParseVariableShowStmt(*node->variable_show_stmt);

    case PG_QUERY__NODE__NODE_EXPLAIN_STMT:
      if (node->explain_stmt == nullptr) break;
      return ParseExplainStmt(*node->explain_stmt);

    case PG_QUERY__NODE__NODE_VACUUM_STMT:
      if (node->vacuum_stmt == nullptr) break;
      return ParseVacuumStmt(*node->vacuum_stmt);

    case PG_QUERY__NODE__NODE_CREATE_SEQ_STMT:
      if (node->create_seq_stmt == nullptr) break;
      return ParseCreateSeqStmt(*node->create_seq_stmt);

    case PG_QUERY__NODE__NODE_ALTER_SEQ_STMT:
      if (node->alter_seq_stmt == nullptr) break;
      return ParseAlterSeqStmt(*node->alter_seq_stmt);

    case PG_QUERY__NODE__NODE_ALTER_TABLE_STMT:
      if (node->alter_table_stmt == nullptr) break;
      return ParseAlterTableStmt(*node->alter_table_stmt);

    case PG_QUERY__NODE__NODE_RENAME_STMT:
      if (node->rename_stmt == nullptr) break;
      return ParseRenameStmt(*node->rename_stmt);

    case PG_QUERY__NODE__NODE_TRUNCATE_STMT:
      if (node->truncate_stmt == nullptr) break;
      return ParseTruncateStmt(*node->truncate_stmt);

    case PG_QUERY__NODE__NODE_CREATE_TABLE_AS_STMT:
      if (node->create_table_as_stmt == nullptr) break;
      return ParseCreateTableAsStmt(*node->create_table_as_stmt);

    case PG_QUERY__NODE__NODE_CREATE_SCHEMA_STMT:
      if (node->create_schema_stmt == nullptr) break;
      return ParseCreateSchemaStmt(*node->create_schema_stmt);

    case PG_QUERY__NODE__NODE_VIEW_STMT:
      if (node->view_stmt == nullptr) break;
      return ParseViewStmt(*node->view_stmt);

    case PG_QUERY__NODE__NODE_COMPOSITE_TYPE_STMT:
      if (node->composite_type_stmt == nullptr) break;
      return ParseCompositeTypeStmt(*node->composite_type_stmt);

    default:
      return Unsupported(fmt::format("statement '{}'", PbNodeTypeName(node)));
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "Parser: null payload for statement '{}'",
                        PbNodeTypeName(node));
}

// RAII guard guaranteeing `pg_query_free_protobuf_parse_result` runs on every
// exit path.
struct PgProtobufParseResultGuard {
  PgQueryProtobufParseResult result{};

  explicit PgProtobufParseResultGuard(const char* sql) noexcept
      : result(pg_query_parse_protobuf(sql)) {}

  ~PgProtobufParseResultGuard() {
    pg_query_free_protobuf_parse_result(result);
  }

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
        return Unsupported(fmt::format(
            "row locking strength '{}'",
            PbEnumName(pg_query__lock_clause_strength__descriptor, lc.strength)));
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
        return Unsupported(fmt::format(
            "row locking wait policy '{}'",
            PbEnumName(pg_query__lock_wait_policy__descriptor, lc.wait_policy)));
    }

    const auto rel_nodes = PbNodes(lc.locked_rels, lc.n_locked_rels);
    clause.locked_rels.reserve(rel_nodes.size());
    for (const PgQuery__Node* rel_node : rel_nodes) {
      if (rel_node == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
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
        return Unsupported(fmt::format("relation target '{}' in FOR UPDATE/SHARE OF",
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
              if (!expr_res.ok()) return expr_res.status();
              item.exprs.push_back(std::move(expr_res.value()));
            }
          } else {
            auto expr_res = ParseExpr(c);
            if (!expr_res.ok()) return expr_res.status();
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
      if (!child_res.ok()) return child_res.status();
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
      if (!expr_res.ok()) return expr_res.status();
      item.exprs.push_back(std::move(expr_res.value()));
    }
    return item;
  }

  auto expr_res = ParseExpr(node);
  if (!expr_res.ok()) return expr_res.status();
  ast::GroupingSetItem item;
  item.kind = ast::GroupingSetKind::SIMPLE;
  item.exprs.push_back(std::move(expr_res.value()));
  return item;
}

}  // namespace

// -----------------------------------------------------------------------------
// Cross-TU `SelectStmt` Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(
    const PgQuery__SelectStmt& stmt, bool allow_locking_clause) {
  // Reject unsupported SELECT clauses explicitly with `0A000` so unsupported
  // features are never silently dropped.
  if (stmt.into_clause != nullptr) return Unsupported("SELECT ... INTO");
  const auto locking_nodes = PbNodes(stmt.locking_clause, stmt.n_locking_clause);
  if (!locking_nodes.empty() && !allow_locking_clause) {
    return Unsupported("FOR UPDATE / FOR SHARE in subquery, CTE, or UNION branch");
  }
  if (stmt.limit_option == PG_QUERY__LIMIT_OPTION__LIMIT_OPTION_WITH_TIES) {
    return Unsupported("LIMIT / FETCH WITH TIES");
  }

  auto out = std::make_unique<ast::SelectStmt>();

  if (stmt.with_clause != nullptr) {
    Status w_st =
        ParseWithClause(*stmt.with_clause, &out->ctes, &out->with_recursive);
    if (!w_st.ok()) return w_st;
  }

  if (stmt.op != PG_QUERY__SET_OPERATION__SET_OPERATION_UNDEFINED &&
      stmt.op != PG_QUERY__SET_OPERATION__SETOP_NONE) {
    if (!locking_nodes.empty()) {
      return Unsupported("FOR UPDATE / FOR SHARE with set operations");
    }
    if (stmt.larg == nullptr || stmt.rarg == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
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
    if (!left_res.ok()) return left_res.status();
    auto right_res =
        ParseSelectStmtNode(*stmt.rarg, /*allow_locking_clause=*/false);
    if (!right_res.ok()) return right_res.status();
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
    if (!rows_res.ok()) return rows_res.status();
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
    if (!expr.ok()) return expr.status();

    out->targets.push_back(
        ast::TargetEntry{std::move(expr.value()), std::string(PbStr(rt.name))});
  }

  // Optional `FROM` clause: 1+ `TableExpr` items, folding comma-separated items
  // (`FROM a, b, c`) left-deep as `JoinType::CROSS`.
  const auto from_nodes = PbNodes(stmt.from_clause, stmt.n_from_clause);
  if (!from_nodes.empty()) {
    auto root_from = ParseTableExpr(from_nodes[0]);
    if (!root_from.ok()) return root_from.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_from.value());

    for (size_t i = 1; i < from_nodes.size(); ++i) {
      auto next = ParseTableExpr(from_nodes[i]);
      if (!next.ok()) return next.status();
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
    if (!where_expr.ok()) return where_expr.status();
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
        if (!gs_res.ok()) return gs_res.status();
        out->grouping_sets.push_back(std::move(gs_res.value()));
      }
    } else {
      out->group_by.reserve(group_nodes.size());
      for (const PgQuery__Node* g_node : group_nodes) {
        auto g_expr = ParseExpr(g_node);
        if (!g_expr.ok()) return g_expr.status();
        out->group_by.push_back(std::move(g_expr.value()));
      }
    }
  }

  // Optional `HAVING` predicate.
  if (stmt.having_clause != nullptr) {
    auto having_expr = ParseExpr(stmt.having_clause);
    if (!having_expr.ok()) return having_expr.status();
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
      if (!wd_res.ok()) return wd_res.status();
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
    if (Status lc_st = ParseLockingClauses(locking_nodes, &out->locking_clauses);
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
      if (!parsed.ok()) return parsed.status();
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
