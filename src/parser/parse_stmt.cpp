// =============================================================================
// parser/parse_stmt.cpp — Statement, FROM-Clause & Top-Level Parser Entry
// =============================================================================
//
// Translates `libpg-query` statement and `FROM`-clause JSON nodes into
// RockSQL's internal `ast::Statement` and `ast::TableExpr` trees, and implements
// the public `Parser::Parse(std::string_view sql)` entry point.
//
// Modular Structure:
//   1. `FROM`-clause `TableExpr` converters (`RangeVar`, `RangeSubselect`,
//      `RangeFunction`, `JoinExpr`) dispatched via `GetTableExprParserTable()`.
//   2. `WITH` CTE clause, `VALUES` list, and `SelectStmt` parsing
//      (`ParseSelectStmtNode`), shared across top-level `SELECT`, CTEs,
//      derived tables, and expression subqueries.
//   3. DDL/DML/Transaction/`EXPLAIN`/`VACUUM`/`ANALYZE` converters dispatched
//      via `GetStmtParserTable()`.
//   4. Public `Parser::Parse` wrapping `pg_query_parse` with RAII cleanup
//      (`PgParseResultGuard`), NUL-byte validation, and exception-free JSON
//      parsing.
// =============================================================================

#include "parser/parser.hpp"
#include "parser/parser_internal.hpp"

#include <pg_query.h>

#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocksql {
namespace parser_detail {
namespace {

using TableExprParseHandler =
    Result<std::unique_ptr<ast::TableExpr>> (*)(const json& payload);
using StmtParseHandler =
    Result<std::unique_ptr<ast::Statement>> (*)(const json& payload);

// Forward declarations for mutually recursive statement / FROM-clause parsers.
Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(const json& node);
Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(const json& node);

// -----------------------------------------------------------------------------
// FROM-Clause `TableExpr` Converters & Dispatch Table
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::TableExpr>> ParseRangeVarTableExpr(
    const json& payload) {
  auto ref = ParseRangeVar(payload, /*allow_alias=*/true);
  if (!ref.ok()) return ref.status();
  return std::make_unique<ast::TableRefExpr>(std::move(ref.value()));
}

Result<std::unique_ptr<ast::TableExpr>> ParseRangeSubselect(const json& sub) {
  auto lateral = ReadBoolField(sub, "lateral", false);
  if (!lateral.ok()) return lateral.status();
  if (lateral.value()) {
    return Unsupported("LATERAL subquery");
  }

  if (!HasField(sub, "alias")) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "subquery in FROM must have an alias");
  }
  const json& alias_obj = sub["alias"];
  auto alias_name = ReadStringField(alias_obj, "aliasname", "");
  if (!alias_name.ok()) return alias_name.status();
  if (alias_name.value().empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "subquery in FROM must have an alias");
  }

  std::vector<std::string> col_aliases;
  if (HasNonEmptyArray(alias_obj, "colnames")) {
    col_aliases.reserve(alias_obj["colnames"].size());
    for (const auto& col_node : alias_obj["colnames"]) {
      auto col_name = ExtractPgStringNode(col_node);
      if (!col_name.ok()) return col_name.status();
      col_aliases.push_back(std::move(col_name.value()));
    }
  }

  if (!HasField(sub, "subquery")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RangeSubselect missing subquery");
  }
  auto sub_unwrapped = UnwrapNode(sub["subquery"]);
  if (!sub_unwrapped.ok()) return sub_unwrapped.status();
  if (sub_unwrapped.value().first != "SelectStmt") {
    return Unsupported("non-SELECT subquery in FROM");
  }

  auto inner_sel = ParseSelectStmtNode(*sub_unwrapped.value().second);
  if (!inner_sel.ok()) return inner_sel.status();

  return std::make_unique<ast::SubqueryTableExpr>(
      std::move(inner_sel.value()), std::move(alias_name.value()),
      std::move(col_aliases));
}

Result<std::unique_ptr<ast::TableExpr>> ParseRangeFunction(const json& rf) {
  auto lateral = ReadBoolField(rf, "lateral", false);
  if (!lateral.ok()) return lateral.status();
  if (lateral.value()) {
    return Unsupported("LATERAL table function");
  }
  auto ordinality = ReadBoolField(rf, "ordinality", false);
  if (!ordinality.ok()) return ordinality.status();
  if (ordinality.value()) {
    return Unsupported("WITH ORDINALITY table function");
  }
  auto is_rowsfrom = ReadBoolField(rf, "is_rowsfrom", false);
  if (!is_rowsfrom.ok()) return is_rowsfrom.status();
  if (is_rowsfrom.value()) {
    return Unsupported("ROWS FROM table function");
  }
  if (HasNonEmptyArray(rf, "coldeflist")) {
    return Unsupported("column definition list on table function");
  }
  if (!HasNonEmptyArray(rf, "functions") || rf["functions"].size() != 1) {
    return Unsupported("multi-function RangeFunction");
  }

  auto fn_pair = UnwrapNode(rf["functions"][0]);
  if (!fn_pair.ok()) return fn_pair.status();
  const json* fc_node = &rf["functions"][0];
  if (fn_pair.value().first == "List") {
    const json& pair_list = *fn_pair.value().second;
    if (!HasNonEmptyArray(pair_list, "items")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: empty RangeFunction item list");
    }
    fc_node = &pair_list["items"][0];
  }

  auto fc_unwrapped = UnwrapNode(*fc_node);
  if (!fc_unwrapped.ok()) return fc_unwrapped.status();
  if (fc_unwrapped.value().first != "FuncCall") {
    return Unsupported("non-FuncCall in RangeFunction");
  }
  const json& fc = *fc_unwrapped.value().second;
  if (!HasNonEmptyArray(fc, "funcname")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RangeFunction FuncCall missing funcname");
  }

  auto qname =
      ExtractPgQualifiedName(fc["funcname"], "multi-part table function name");
  if (!qname.ok()) return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported("schema-qualified table function '" +
                       qname.value().schema + "." + qname.value().name + "'");
  }

  const std::string func_name = ToLowerAscii(qname.value().name);
  if (func_name != "generate_series") {
    return Unsupported("table function '" + func_name + "'");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  if (HasNonEmptyArray(fc, "args")) {
    args.reserve(fc["args"].size());
    for (const auto& a_node : fc["args"]) {
      auto a_res = ParseExpr(a_node);
      if (!a_res.ok()) return a_res.status();
      args.push_back(std::move(a_res.value()));
    }
  }

  std::string alias_name = func_name;
  std::string col_alias;
  if (HasField(rf, "alias")) {
    const json& alias_obj = rf["alias"];
    auto an = ReadStringField(alias_obj, "aliasname", "");
    if (!an.ok()) return an.status();
    if (!an.value().empty()) {
      alias_name = std::move(an.value());
    }
    if (HasNonEmptyArray(alias_obj, "colnames")) {
      if (alias_obj["colnames"].size() != 1) {
        return Unsupported("multi-column table function alias");
      }
      auto cn = ExtractPgStringNode(alias_obj["colnames"][0]);
      if (!cn.ok()) return cn.status();
      col_alias = std::move(cn.value());
    }
  }

  return std::make_unique<ast::TableFuncExpr>(
      func_name, std::move(args), std::move(alias_name), std::move(col_alias));
}

Result<std::unique_ptr<ast::TableExpr>> ParseJoinExpr(const json& join) {
  auto is_natural = ReadBoolField(join, "isNatural", false);
  if (!is_natural.ok()) return is_natural.status();
  if (is_natural.value()) {
    return Unsupported("NATURAL JOIN");
  }

  if (HasField(join, "alias")) {
    return Unsupported("alias on JOIN expression");
  }
  if (HasField(join, "join_using_alias")) {
    return Unsupported("JOIN USING alias");
  }

  if (!HasField(join, "larg") || !HasField(join, "rarg")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JoinExpr missing larg or rarg");
  }

  auto left = ParseTableExpr(join["larg"]);
  if (!left.ok()) return left.status();
  auto right = ParseTableExpr(join["rarg"]);
  if (!right.ok()) return right.status();

  const bool has_quals = HasField(join, "quals");
  const bool has_using = HasNonEmptyArray(join, "usingClause");
  if (has_quals && has_using) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot specify both ON and USING in JOIN");
  }

  auto jtype_str = ReadStringField(join, "jointype", "");
  if (!jtype_str.ok()) return jtype_str.status();

  ast::JoinType jtype;
  if (jtype_str.value() == "JOIN_INNER") {
    // PostgreSQL emits `jointype: "JOIN_INNER"` with neither `quals` nor
    // `usingClause` for `a CROSS JOIN b`.
    jtype = (!has_quals && !has_using) ? ast::JoinType::CROSS
                                       : ast::JoinType::INNER;
  } else if (jtype_str.value() == "JOIN_LEFT") {
    jtype = ast::JoinType::LEFT;
  } else if (jtype_str.value() == "JOIN_RIGHT") {
    jtype = ast::JoinType::RIGHT;
  } else if (jtype_str.value() == "JOIN_FULL") {
    jtype = ast::JoinType::FULL;
  } else {
    return Unsupported("join type '" + jtype_str.value() + "'");
  }

  std::unique_ptr<ast::Expr> cond;
  if (has_quals) {
    auto cond_res = ParseExpr(join["quals"]);
    if (!cond_res.ok()) return cond_res.status();
    cond = std::move(cond_res.value());
  }

  std::vector<std::string> using_cols;
  if (has_using) {
    using_cols.reserve(join["usingClause"].size());
    for (const auto& u_node : join["usingClause"]) {
      auto col_name = ExtractPgStringNode(u_node);
      if (!col_name.ok()) return col_name.status();
      using_cols.push_back(std::move(col_name.value()));
    }
  }

  return std::make_unique<ast::JoinTableExpr>(
      jtype, std::move(left.value()), std::move(right.value()), std::move(cond),
      std::move(using_cols));
}

const std::unordered_map<std::string_view, TableExprParseHandler>&
GetTableExprParserTable() {
  static const std::unordered_map<std::string_view, TableExprParseHandler>
      kTable = {
          {"RangeVar", &ParseRangeVarTableExpr},
          {"RangeSubselect", &ParseRangeSubselect},
          {"RangeFunction", &ParseRangeFunction},
          {"JoinExpr", &ParseJoinExpr},
      };
  return kTable;
}

// Recursively converts a `FROM`-clause item (`RangeVar`, `RangeSubselect`,
// `RangeFunction`, or `JoinExpr`) into `ast::TableExpr`.
Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  const auto& table = GetTableExprParserTable();
  const auto it = table.find(tag);
  if (it == table.end()) {
    return Unsupported("FROM item '" + std::string(tag) + "'");
  }
  return it->second(*payload);
}

// -----------------------------------------------------------------------------
// CTE, VALUES & SELECT Query Parsing
// -----------------------------------------------------------------------------

// Parses `SelectStmt.valuesLists` into expression rows shared between
// `INSERT INTO ... VALUES` and standalone `VALUES (...)` queries.
Result<std::vector<std::vector<std::unique_ptr<ast::Expr>>>> ParseValuesLists(
    const json& values_lists) {
  std::vector<std::vector<std::unique_ptr<ast::Expr>>> rows;
  rows.reserve(values_lists.size());

  for (const auto& row_node : values_lists) {
    auto row_unwrapped = UnwrapNode(row_node);
    if (!row_unwrapped.ok()) return row_unwrapped.status();
    if (row_unwrapped.value().first != "List") {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: expected List for VALUES row");
    }
    const json& row_list = *row_unwrapped.value().second;
    if (!HasNonEmptyArray(row_list, "items")) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "VALUES row cannot be empty");
    }

    std::vector<std::unique_ptr<ast::Expr>> row_exprs;
    row_exprs.reserve(row_list["items"].size());
    for (const auto& val_node : row_list["items"]) {
      auto expr = ParseExpr(val_node);
      if (!expr.ok()) return expr.status();
      row_exprs.push_back(std::move(expr.value()));
    }
    rows.push_back(std::move(row_exprs));
  }

  return rows;
}

// Parses `SelectStmt.withClause` into non-recursive `ast::CteDef` entries.
// Rejects `WITH RECURSIVE`, `SEARCH`/`CYCLE` clauses, `MATERIALIZED` hints,
// and non-`SELECT` (DML) CTE bodies with SQLSTATE `0A000`.
Status ParseWithClause(const json& with_clause,
                       std::vector<ast::CteDef>* out_ctes) {
  if (!with_clause.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: malformed WithClause object");
  }

  auto recursive = ReadBoolField(with_clause, "recursive", false);
  if (!recursive.ok()) return recursive.status();
  if (recursive.value()) {
    return Unsupported("WITH RECURSIVE");
  }

  if (!HasNonEmptyArray(with_clause, "ctes")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: WithClause missing ctes array");
  }

  const auto& ctes = with_clause["ctes"];
  out_ctes->reserve(ctes.size());

  for (const auto& cte_node : ctes) {
    auto unwrapped = UnwrapNode(cte_node);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "CommonTableExpr") {
      return Unsupported("unexpected node inside WithClause.ctes");
    }
    const json& cte = *unwrapped.value().second;

    auto cte_recursive = ReadBoolField(cte, "cterecursive", false);
    if (!cte_recursive.ok()) return cte_recursive.status();
    if (cte_recursive.value()) {
      return Unsupported("WITH RECURSIVE");
    }

    if (HasField(cte, "search_clause")) {
      return Unsupported("CTE SEARCH clause");
    }
    if (HasField(cte, "cycle_clause")) {
      return Unsupported("CTE CYCLE clause");
    }

    auto materialized = ReadStringField(cte, "ctematerialized", "");
    if (!materialized.ok()) return materialized.status();
    if (!materialized.value().empty() &&
        materialized.value() != "CTEMaterializeDefault") {
      return Unsupported("MATERIALIZED / NOT MATERIALIZED CTE modifier");
    }

    auto ctename = ReadStringField(cte, "ctename", "");
    if (!ctename.ok()) return ctename.status();
    if (ctename.value().empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CommonTableExpr missing ctename");
    }

    std::vector<std::string> col_aliases;
    if (HasNonEmptyArray(cte, "aliascolnames")) {
      col_aliases.reserve(cte["aliascolnames"].size());
      for (const auto& col_node : cte["aliascolnames"]) {
        auto col_name = ExtractPgStringNode(col_node);
        if (!col_name.ok()) return col_name.status();
        col_aliases.push_back(std::move(col_name.value()));
      }
    }

    if (!HasField(cte, "ctequery")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CommonTableExpr missing ctequery");
    }
    auto query_unwrapped = UnwrapNode(cte["ctequery"]);
    if (!query_unwrapped.ok()) return query_unwrapped.status();
    if (query_unwrapped.value().first != "SelectStmt") {
      return Unsupported("non-SELECT CTE body");
    }

    auto cte_query = ParseSelectStmtNode(*query_unwrapped.value().second);
    if (!cte_query.ok()) return cte_query.status();

    out_ctes->push_back(ast::CteDef{std::move(ctename.value()),
                                    std::move(col_aliases),
                                    std::move(cte_query.value())});
  }

  return Status::Ok();
}

// Parses optional `ORDER BY`, `LIMIT`, and `OFFSET` clauses attached to a
// `SelectStmt` (shared across plain queries, `VALUES`, and `UNION` roots).
Status ParseOrderAndLimit(const json& stmt, ast::SelectStmt* out) {
  if (HasNonEmptyArray(stmt, "sortClause")) {
    const auto& sort_arr = stmt["sortClause"];
    out->order_by.reserve(sort_arr.size());
    for (const auto& s_node : sort_arr) {
      auto s_unwrapped = UnwrapNode(s_node);
      if (!s_unwrapped.ok()) return s_unwrapped.status();
      if (s_unwrapped.value().first != "SortBy") {
        return Unsupported("unexpected node in ORDER BY");
      }
      const json& sb = *s_unwrapped.value().second;

      auto dir_res = ReadStringField(sb, "sortby_dir", "");
      if (!dir_res.ok()) return dir_res.status();
      bool is_desc = false;
      if (dir_res.value() == "SORTBY_DESC") {
        is_desc = true;
      } else if (dir_res.value().empty() ||
                 dir_res.value() == "SORTBY_DEFAULT" ||
                 dir_res.value() == "SORTBY_ASC") {
        is_desc = false;
      } else {
        return Unsupported("ORDER BY ... USING operator");
      }

      auto nulls_res = ReadStringField(sb, "sortby_nulls", "");
      if (!nulls_res.ok()) return nulls_res.status();
      std::optional<bool> nulls_first;
      if (nulls_res.value() == "SORTBY_NULLS_FIRST") {
        nulls_first = true;
      } else if (nulls_res.value() == "SORTBY_NULLS_LAST") {
        nulls_first = false;
      } else if (!nulls_res.value().empty() &&
                 nulls_res.value() != "SORTBY_NULLS_DEFAULT") {
        return Unsupported("unknown ORDER BY NULLS directive");
      }

      if (!HasField(sb, "node")) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: SortBy missing node");
      }
      auto expr_res = ParseExpr(sb["node"]);
      if (!expr_res.ok()) return expr_res.status();

      out->order_by.push_back(ast::OrderByItem{
          std::move(expr_res.value()), is_desc, nulls_first});
    }
  }

  if (HasField(stmt, "limitCount")) {
    auto lim_res = ParseExpr(stmt["limitCount"]);
    if (!lim_res.ok()) return lim_res.status();
    out->limit = std::move(lim_res.value());
  }
  if (HasField(stmt, "limitOffset")) {
    auto off_res = ParseExpr(stmt["limitOffset"]);
    if (!off_res.ok()) return off_res.status();
    out->offset = std::move(off_res.value());
  }
  return Status::Ok();
}

Result<std::unique_ptr<ast::Statement>> ParseSelectStmt(const json& stmt) {
  auto res = ParseSelectStmtNode(stmt);
  if (!res.ok()) return res.status();
  return std::move(res.value());
}

// -----------------------------------------------------------------------------
// DDL (`CREATE TABLE`, `DROP`, `CREATE INDEX`) Statement Converters
// -----------------------------------------------------------------------------

// Applies a single column-level `Constraint` (`PRIMARY KEY`, `NOT NULL`,
// `NULL`) onto `col`, rejecting conflicting nullability (`42601`) and
// unsupported constraints (`DEFAULT`, `CHECK`, `UNIQUE`, `FOREIGN`, etc., `0A000`).
Status ApplyColumnConstraint(const json& constraint, ast::ColumnSpec* col,
                             bool* saw_null, bool* saw_not_null) {
  auto contype = ReadStringField(constraint, "contype", "");
  if (!contype.ok()) return contype.status();

  if (contype.value() == "CONSTR_PRIMARY") {
    if (HasNonEmptyArray(constraint, "keys") ||
        HasNonEmptyArray(constraint, "including") ||
        HasField(constraint, "where_clause")) {
      return Unsupported("primary key options on column constraint");
    }
    col->is_primary_key = true;
    col->nullable = false;
    return Status::Ok();
  }

  if (contype.value() == "CONSTR_NOTNULL") {
    if (HasField(constraint, "is_no_inherit")) {
      auto no_inh = ReadBoolField(constraint, "is_no_inherit", false);
      if (!no_inh.ok()) return no_inh.status();
      if (no_inh.value()) return Unsupported("NO INHERIT NOT NULL constraint");
    }
    if (*saw_null) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "conflicting NULL/NOT NULL declarations for column \"" + col->name +
              "\"");
    }
    *saw_not_null = true;
    col->nullable = false;
    return Status::Ok();
  }

  if (contype.value() == "CONSTR_NULL") {
    if (*saw_not_null || col->is_primary_key) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "conflicting NULL/NOT NULL declarations for column \"" + col->name +
              "\"");
    }
    *saw_null = true;
    col->nullable = true;
    return Status::Ok();
  }

  return Unsupported("column constraint '" + contype.value() + "'");
}

// Applies a table-level `PRIMARY KEY (cols...)` constraint, rejecting multiple
// primary keys (`42601`) and non-PK table constraints (`0A000`).
Status ApplyTableConstraint(const json& constraint,
                            std::vector<std::string>* out_pk_cols) {
  auto contype = ReadStringField(constraint, "contype", "");
  if (!contype.ok()) return contype.status();

  if (contype.value() != "CONSTR_PRIMARY") {
    return Unsupported("table constraint '" + contype.value() + "'");
  }

  if (!out_pk_cols->empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "multiple primary keys for table are not allowed");
  }
  if (HasNonEmptyArray(constraint, "including") ||
      HasField(constraint, "where_clause")) {
    return Unsupported("primary key INCLUDE or WHERE clause");
  }
  if (!HasNonEmptyArray(constraint, "keys")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: PRIMARY KEY constraint missing keys");
  }

  for (const auto& key_node : constraint["keys"]) {
    auto col_name = ExtractPgStringNode(key_node);
    if (!col_name.ok()) return col_name.status();
    out_pk_cols->push_back(std::move(col_name.value()));
  }
  return Status::Ok();
}

Result<ast::ColumnSpec> ParseColumnDef(const json& col_def) {
  if (HasField(col_def, "raw_default") ||
      HasField(col_def, "cooked_default")) {
    return Unsupported("column DEFAULT values");
  }
  if (HasField(col_def, "collClause")) {
    return Unsupported("column COLLATE clause");
  }
  auto identity = ReadStringField(col_def, "identity", "");
  if (!identity.ok()) return identity.status();
  if (!identity.value().empty()) {
    return Unsupported("GENERATED AS IDENTITY columns");
  }
  auto generated = ReadStringField(col_def, "generated", "");
  if (!generated.ok()) return generated.status();
  if (!generated.value().empty()) {
    return Unsupported("GENERATED ALWAYS AS columns");
  }
  if (HasNonEmptyArray(col_def, "fdwoptions")) {
    return Unsupported("FDW column options");
  }

  auto colname = ReadStringField(col_def, "colname", "");
  if (!colname.ok()) return colname.status();
  if (colname.value().empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnDef missing colname");
  }
  if (!HasField(col_def, "typeName")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnDef missing typeName");
  }

  auto col_type = ParseTypeName(col_def["typeName"]);
  if (!col_type.ok()) return col_type.status();

  ast::ColumnSpec spec;
  spec.name = std::move(colname.value());
  spec.type = col_type.value();

  auto is_not_null = ReadBoolField(col_def, "is_not_null", false);
  if (!is_not_null.ok()) return is_not_null.status();
  spec.nullable = !is_not_null.value();

  bool saw_null = false;
  bool saw_not_null = is_not_null.value();

  if (HasNonEmptyArray(col_def, "constraints")) {
    for (const auto& c_node : col_def["constraints"]) {
      auto c_unwrapped = UnwrapNode(c_node);
      if (!c_unwrapped.ok()) return c_unwrapped.status();
      if (c_unwrapped.value().first != "Constraint") {
        return Unsupported("unexpected column constraint node");
      }
      Status st = ApplyColumnConstraint(*c_unwrapped.value().second, &spec,
                                        &saw_null, &saw_not_null);
      if (!st.ok()) return st;
    }
  }

  return spec;
}

Result<std::unique_ptr<ast::Statement>> ParseCreateStmt(const json& stmt) {
  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateStmt missing relation");
  }

  if (HasNonEmptyArray(stmt, "inhRelations")) {
    return Unsupported("table inheritance (INHERITS)");
  }
  if (HasField(stmt, "partbound") || HasField(stmt, "partspec")) {
    return Unsupported("partitioned tables");
  }
  if (HasField(stmt, "ofTypename")) {
    return Unsupported("CREATE TABLE ... OF type");
  }
  if (HasNonEmptyArray(stmt, "nnconstraints")) {
    return Unsupported("table-level NOT NULL constraints");
  }
  if (HasNonEmptyArray(stmt, "options")) {
    return Unsupported("table storage options (WITH)");
  }
  auto oncommit = ReadStringField(stmt, "oncommit", "");
  if (!oncommit.ok()) return oncommit.status();
  if (!oncommit.value().empty() && oncommit.value() != "ONCOMMIT_NOOP") {
    return Unsupported("ON COMMIT actions");
  }
  auto tablespace = ReadStringField(stmt, "tablespacename", "");
  if (!tablespace.ok()) return tablespace.status();
  if (!tablespace.value().empty()) {
    return Unsupported("TABLESPACE clause");
  }
  auto access_method = ReadStringField(stmt, "accessMethod", "");
  if (!access_method.ok()) return access_method.status();
  if (!access_method.value().empty()) {
    return Unsupported("USING access method clause");
  }

  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto if_not_exists = ReadBoolField(stmt, "if_not_exists", false);
  if (!if_not_exists.ok()) return if_not_exists.status();

  auto out = std::make_unique<ast::CreateTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_not_exists = if_not_exists.value();

  size_t inline_pk_count = 0;

  if (HasNonEmptyArray(stmt, "tableElts")) {
    for (const auto& elt : stmt["tableElts"]) {
      auto unwrapped = UnwrapNode(elt);
      if (!unwrapped.ok()) return unwrapped.status();
      const auto [tag, payload] = unwrapped.value();

      if (tag == "ColumnDef") {
        auto spec_res = ParseColumnDef(*payload);
        if (!spec_res.ok()) return spec_res.status();
        if (spec_res.value().is_primary_key) {
          ++inline_pk_count;
        }
        out->columns.push_back(std::move(spec_res.value()));
      } else if (tag == "Constraint") {
        // PostgreSQL places table-level `PRIMARY KEY (a, b)` inside `tableElts`
        // as a `Constraint` node rather than in `CreateStmt.constraints`.
        Status st = ApplyTableConstraint(*payload, &out->table_pk_cols);
        if (!st.ok()) return st;
      } else {
        return Unsupported("table element '" + std::string(tag) + "'");
      }
    }
  }

  if (HasNonEmptyArray(stmt, "constraints")) {
    for (const auto& c_node : stmt["constraints"]) {
      auto c_unwrapped = UnwrapNode(c_node);
      if (!c_unwrapped.ok()) return c_unwrapped.status();
      if (c_unwrapped.value().first != "Constraint") {
        return Unsupported("unexpected table constraint node");
      }
      Status st =
          ApplyTableConstraint(*c_unwrapped.value().second, &out->table_pk_cols);
      if (!st.ok()) return st;
    }
  }

  if (inline_pk_count > 1 ||
      (inline_pk_count > 0 && !out->table_pk_cols.empty())) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "multiple primary keys for table \"" + out->table_name +
            "\" are not allowed");
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseDropStmt(const json& stmt) {
  auto remove_type = ReadStringField(stmt, "removeType", "");
  if (!remove_type.ok()) return remove_type.status();
  if (remove_type.value() != "OBJECT_TABLE" &&
      remove_type.value() != "OBJECT_INDEX") {
    return Unsupported("DROP " + remove_type.value());
  }

  auto behavior = ReadStringField(stmt, "behavior", "");
  if (!behavior.ok()) return behavior.status();
  if (!behavior.value().empty() && behavior.value() != "DROP_RESTRICT") {
    return Unsupported("DROP ... CASCADE");
  }

  auto concurrent = ReadBoolField(stmt, "concurrent", false);
  if (!concurrent.ok()) return concurrent.status();
  if (concurrent.value()) {
    return Unsupported("DROP CONCURRENTLY");
  }

  if (!HasNonEmptyArray(stmt, "objects")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DropStmt missing objects");
  }
  const auto& objects = stmt["objects"];
  if (objects.size() != 1) {
    return Unsupported("dropping multiple objects in one DROP statement");
  }

  // Each target in `DropStmt.objects` for OBJECT_TABLE and OBJECT_INDEX is a
  // `List` of `String` nodes representing `[name]` or `[schema, name]`.
  auto list_unwrapped = UnwrapNode(objects[0]);
  if (!list_unwrapped.ok()) return list_unwrapped.status();
  if (list_unwrapped.value().first != "List") {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected List in DropStmt.objects");
  }
  const json& list_obj = *list_unwrapped.value().second;
  if (!HasNonEmptyArray(list_obj, "items")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: empty object name list in DropStmt");
  }

  auto qname = ExtractPgQualifiedName(
      list_obj["items"], "cross-database catalog qualification in DROP");
  if (!qname.ok()) return qname.status();

  std::string schema_name = std::move(qname.value().schema);
  std::string obj_name = std::move(qname.value().name);

  auto missing_ok = ReadBoolField(stmt, "missing_ok", false);
  if (!missing_ok.ok()) return missing_ok.status();

  if (remove_type.value() == "OBJECT_INDEX") {
    auto out = std::make_unique<ast::DropIndexStmt>();
    out->schema_name = std::move(schema_name);
    out->index_name = std::move(obj_name);
    out->if_exists = missing_ok.value();
    return out;
  }

  auto out = std::make_unique<ast::DropTableStmt>();
  out->schema_name = std::move(schema_name);
  out->table_name = std::move(obj_name);
  out->if_exists = missing_ok.value();
  return out;
}

// Parses `IndexStmt` (`CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (...)`):
//   - Requires explicit non-empty `idxname` (`0A000` for unnamed indexes).
//   - Allows omitted or `"btree"` `accessMethod`; rejects `"hash"`/`"gin"`/etc.
//   - Rejects partial `whereClause`, `CONCURRENTLY`, `INCLUDE` columns, `WITH`
//     options, `TABLESPACE`, `NULLS NOT DISTINCT`, and exclusion options (`0A000`).
//   - Rejects expression `IndexElem.expr`, explicit `nulls_ordering`, collation,
//     and custom opclasses (`0A000`).
Result<std::unique_ptr<ast::Statement>> ParseIndexStmt(const json& stmt) {
  auto idxname = ReadStringField(stmt, "idxname", "");
  if (!idxname.ok()) return idxname.status();
  if (idxname.value().empty()) {
    return Unsupported("unnamed index (explicit index name required)");
  }

  auto access_method = ReadStringField(stmt, "accessMethod", "");
  if (!access_method.ok()) return access_method.status();
  if (!access_method.value().empty() && access_method.value() != "btree") {
    return Unsupported("index access method '" + access_method.value() + "'");
  }

  auto tablespace = ReadStringField(stmt, "tableSpace", "");
  if (!tablespace.ok()) return tablespace.status();
  if (!tablespace.value().empty()) {
    return Unsupported("TABLESPACE in CREATE INDEX");
  }

  if (HasNonEmptyArray(stmt, "indexIncludingParams")) {
    return Unsupported("INCLUDE columns in CREATE INDEX");
  }
  if (HasNonEmptyArray(stmt, "options")) {
    return Unsupported("WITH storage options in CREATE INDEX");
  }
  if (HasField(stmt, "whereClause")) {
    return Unsupported("partial index (WHERE) in CREATE INDEX");
  }
  if (HasNonEmptyArray(stmt, "excludeOpNames")) {
    return Unsupported("exclusion index operators");
  }

  auto nulls_not_distinct = ReadBoolField(stmt, "nulls_not_distinct", false);
  if (!nulls_not_distinct.ok()) return nulls_not_distinct.status();
  if (nulls_not_distinct.value()) {
    return Unsupported("NULLS NOT DISTINCT in CREATE INDEX");
  }

  auto concurrent = ReadBoolField(stmt, "concurrent", false);
  if (!concurrent.ok()) return concurrent.status();
  if (concurrent.value()) {
    return Unsupported("CREATE INDEX CONCURRENTLY");
  }

  auto deferrable = ReadBoolField(stmt, "deferrable", false);
  if (!deferrable.ok()) return deferrable.status();
  auto initdeferred = ReadBoolField(stmt, "initdeferred", false);
  if (!initdeferred.ok()) return initdeferred.status();
  if (deferrable.value() || initdeferred.value()) {
    return Unsupported("DEFERRABLE index");
  }

  auto without_overlaps = ReadBoolField(stmt, "iswithoutoverlaps", false);
  if (!without_overlaps.ok()) return without_overlaps.status();
  if (without_overlaps.value()) {
    return Unsupported("WITHOUT OVERLAPS in CREATE INDEX");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: IndexStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  if (!HasNonEmptyArray(stmt, "indexParams")) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE INDEX must specify at least one column");
  }

  auto unique = ReadBoolField(stmt, "unique", false);
  if (!unique.ok()) return unique.status();
  auto if_not_exists = ReadBoolField(stmt, "if_not_exists", false);
  if (!if_not_exists.ok()) return if_not_exists.status();

  auto out = std::make_unique<ast::CreateIndexStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->index_name = std::move(idxname.value());
  out->is_unique = unique.value();
  out->if_not_exists = if_not_exists.value();

  const auto& params = stmt["indexParams"];
  out->columns.reserve(params.size());
  for (const auto& param_node : params) {
    auto unwrapped = UnwrapNode(param_node);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "IndexElem") {
      return Unsupported("unexpected node in IndexStmt.indexParams");
    }
    const json& elem = *unwrapped.value().second;

    if (HasField(elem, "expr")) {
      return Unsupported("expression index in CREATE INDEX");
    }
    if (HasNonEmptyArray(elem, "collation")) {
      return Unsupported("COLLATE in CREATE INDEX");
    }
    if (HasNonEmptyArray(elem, "opclass") ||
        HasNonEmptyArray(elem, "opclassopts")) {
      return Unsupported("custom operator class in CREATE INDEX");
    }

    auto col_name = ReadStringField(elem, "name", "");
    if (!col_name.ok()) return col_name.status();
    if (col_name.value().empty()) {
      return Unsupported("unnamed column in CREATE INDEX");
    }

    auto ordering = ReadStringField(elem, "ordering", "");
    if (!ordering.ok()) return ordering.status();
    bool is_desc = false;
    if (ordering.value() == "SORTBY_DESC") {
      is_desc = true;
    } else if (ordering.value().empty() || ordering.value() == "SORTBY_ASC" ||
               ordering.value() == "SORTBY_DEFAULT") {
      is_desc = false;
    } else {
      return Unsupported("custom USING sort operator in CREATE INDEX");
    }

    auto nulls_ord = ReadStringField(elem, "nulls_ordering", "");
    if (!nulls_ord.ok()) return nulls_ord.status();
    if (!nulls_ord.value().empty() &&
        nulls_ord.value() != "SORTBY_NULLS_DEFAULT") {
      return Unsupported("explicit NULLS FIRST/LAST ordering in CREATE INDEX");
    }

    out->columns.push_back(
        ast::IndexColumnSpec{std::move(col_name.value()), is_desc});
  }

  return out;
}

// -----------------------------------------------------------------------------
// DML (`INSERT`, `UPDATE`, `DELETE`) Statement Converters
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Statement>> ParseInsertStmt(const json& stmt) {
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE) in INSERT");
  }
  if (HasField(stmt, "onConflictClause")) {
    return Unsupported("ON CONFLICT in INSERT");
  }
  if (HasField(stmt, "returningClause")) {
    return Unsupported("RETURNING in INSERT");
  }
  auto override_kind = ReadStringField(stmt, "override", "");
  if (!override_kind.ok()) return override_kind.status();
  if (!override_kind.value().empty() &&
      override_kind.value() != "OVERRIDING_NOT_SET") {
    return Unsupported("OVERRIDING clause in INSERT");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: InsertStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  if (!HasField(stmt, "selectStmt")) {
    return Unsupported("INSERT ... DEFAULT VALUES");
  }
  auto sel_unwrapped = UnwrapNode(stmt["selectStmt"]);
  if (!sel_unwrapped.ok()) return sel_unwrapped.status();
  if (sel_unwrapped.value().first != "SelectStmt") {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: InsertStmt.selectStmt is not SelectStmt");
  }
  const json& inner_sel = *sel_unwrapped.value().second;

  // M1 supports `INSERT INTO t [(cols)] VALUES (...), ...` only.
  // `INSERT INTO t SELECT ...` leaves `valuesLists` empty and populates
  // `targetList` / `fromClause` instead.
  if (!HasNonEmptyArray(inner_sel, "valuesLists")) {
    return Unsupported("INSERT ... SELECT");
  }
  if (HasNonEmptyArray(inner_sel, "sortClause") ||
      HasField(inner_sel, "limitCount") || HasField(inner_sel, "limitOffset") ||
      HasField(inner_sel, "withClause") ||
      HasNonEmptyArray(inner_sel, "lockingClause")) {
    return Unsupported("ORDER BY / LIMIT / WITH / FOR UPDATE in INSERT VALUES");
  }

  auto out = std::make_unique<ast::InsertStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);

  if (HasNonEmptyArray(stmt, "cols")) {
    out->columns.reserve(stmt["cols"].size());
    for (const auto& col_node : stmt["cols"]) {
      auto c_unwrapped = UnwrapNode(col_node);
      if (!c_unwrapped.ok()) return c_unwrapped.status();
      if (c_unwrapped.value().first != "ResTarget") {
        return Unsupported("unexpected INSERT target node");
      }
      const json& rt = *c_unwrapped.value().second;
      if (HasNonEmptyArray(rt, "indirection")) {
        return Unsupported("subscripted or composite field target in INSERT");
      }
      auto name = ReadStringField(rt, "name", "");
      if (!name.ok()) return name.status();
      if (name.value().empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: INSERT column target missing name");
      }
      out->columns.push_back(std::move(name.value()));
    }
  }

  auto rows_res = ParseValuesLists(inner_sel["valuesLists"]);
  if (!rows_res.ok()) return rows_res.status();
  out->values_rows = std::move(rows_res.value());

  return out;
}

// Parses `UpdateStmt`: `UPDATE [schema.]table [AS alias] SET ... [WHERE ...]`.
// Rejects `FROM`, `RETURNING`, `WITH`, and array/field `indirection` targets.
Result<std::unique_ptr<ast::Statement>> ParseUpdateStmt(const json& stmt) {
  if (HasNonEmptyArray(stmt, "fromClause")) {
    return Unsupported("UPDATE ... FROM");
  }
  if (HasField(stmt, "returningClause")) {
    return Unsupported("UPDATE ... RETURNING");
  }
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE) in UPDATE");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: UpdateStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/true);
  if (!rel.ok()) return rel.status();

  if (!HasNonEmptyArray(stmt, "targetList")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: UpdateStmt missing targetList");
  }

  auto out = std::make_unique<ast::UpdateStmt>();
  out->target = std::move(rel.value());

  const auto& targets = stmt["targetList"];
  out->assignments.reserve(targets.size());
  for (const auto& t_node : targets) {
    auto unwrapped = UnwrapNode(t_node);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "ResTarget") {
      return Unsupported("unexpected UPDATE assignment target node");
    }
    const json& rt = *unwrapped.value().second;

    if (HasNonEmptyArray(rt, "indirection")) {
      return Unsupported("subscripted or composite field target in UPDATE");
    }

    auto col_name = ReadStringField(rt, "name", "");
    if (!col_name.ok()) return col_name.status();
    if (col_name.value().empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UPDATE ResTarget missing column name");
    }
    if (!HasField(rt, "val")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UPDATE ResTarget missing val");
    }

    auto val_expr = ParseExpr(rt["val"]);
    if (!val_expr.ok()) return val_expr.status();

    out->assignments.push_back(ast::UpdateAssignment{
        std::move(col_name.value()), std::move(val_expr.value())});
  }

  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  return out;
}

// Parses `DeleteStmt`: `DELETE FROM [schema.]table [AS alias] [WHERE ...]`.
// Rejects `USING`, `RETURNING`, and `WITH`.
Result<std::unique_ptr<ast::Statement>> ParseDeleteStmt(const json& stmt) {
  if (HasNonEmptyArray(stmt, "usingClause")) {
    return Unsupported("DELETE ... USING");
  }
  if (HasField(stmt, "returningClause")) {
    return Unsupported("DELETE ... RETURNING");
  }
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE) in DELETE");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DeleteStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/true);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::DeleteStmt>();
  out->target = std::move(rel.value());

  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  return out;
}

// -----------------------------------------------------------------------------
// Transaction & Utility (`EXPLAIN`, `VACUUM`, `ANALYZE`) Statement Converters
// -----------------------------------------------------------------------------

// Parses `TransactionStmt`:
//   - `TRANS_STMT_BEGIN` / `TRANS_STMT_START`:
//       `options` holds `DefElem` nodes:
//         - `transaction_isolation`: `A_Const.sval` (`"repeatable read"` or
//           `"read committed"` accepted; `"serializable"` / `"read uncommitted"`
//           rejected with `0A000`). Defaults to `REPEATABLE_READ`.
//         - `transaction_read_only`: `A_Const.ival` (`0` / omitted = `READ WRITE`
//           ignored cleanly; `1` = `READ ONLY` rejected with `0A000`).
//         - `transaction_deferrable`: `A_Const.ival` (`0` / omitted = `NOT
//           DEFERRABLE` ignored cleanly; `1` = `DEFERRABLE` rejected with `0A000`).
//   - `TRANS_STMT_COMMIT` / `TRANS_STMT_ROLLBACK`: reject `chain` (`AND CHAIN`)
//     and non-empty `options` with `0A000`.
//   - Savepoints / 2PC (`TRANS_STMT_SAVEPOINT`, etc.): reject with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseTransactionStmt(const json& stmt) {
  auto kind = ReadStringField(stmt, "kind", "");
  if (!kind.ok()) return kind.status();

  auto chain = ReadBoolField(stmt, "chain", false);
  if (!chain.ok()) return chain.status();

  if (kind.value() == "TRANS_STMT_BEGIN" ||
      kind.value() == "TRANS_STMT_START") {
    if (chain.value()) {
      return Unsupported("AND CHAIN on BEGIN");
    }

    IsolationLevel iso = IsolationLevel::REPEATABLE_READ;

    if (HasNonEmptyArray(stmt, "options")) {
      for (const auto& opt_node : stmt["options"]) {
        auto unwrapped = UnwrapNode(opt_node);
        if (!unwrapped.ok()) return unwrapped.status();
        if (unwrapped.value().first != "DefElem") {
          return Unsupported("unexpected transaction option node");
        }
        const json& de = *unwrapped.value().second;
        auto defname = ReadStringField(de, "defname", "");
        if (!defname.ok()) return defname.status();

        if (!HasField(de, "arg")) {
          return Unsupported("transaction option '" + defname.value() + "'");
        }
        auto arg_unwrapped = UnwrapNode(de["arg"]);
        if (!arg_unwrapped.ok()) return arg_unwrapped.status();
        if (arg_unwrapped.value().first != "A_Const") {
          return Unsupported("non-constant transaction option '" +
                             defname.value() + "'");
        }
        const json& a_const = *arg_unwrapped.value().second;

        if (defname.value() == "transaction_isolation") {
          if (!HasField(a_const, "sval")) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: transaction_isolation missing sval");
          }
          auto iso_str = ReadStringField(a_const["sval"], "sval", "");
          if (!iso_str.ok()) return iso_str.status();

          if (iso_str.value() == "repeatable read") {
            iso = IsolationLevel::REPEATABLE_READ;
          } else if (iso_str.value() == "read committed") {
            iso = IsolationLevel::READ_COMMITTED;
          } else {
            return Unsupported("isolation level '" + iso_str.value() + "'");
          }
        } else if (defname.value() == "transaction_read_only") {
          if (!HasField(a_const, "ival")) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: transaction_read_only missing ival");
          }
          auto ro = ReadInt32Field(a_const["ival"], "ival", 0);
          if (!ro.ok()) return ro.status();
          if (ro.value() != 0) {
            return Unsupported("READ ONLY transactions");
          }
        } else if (defname.value() == "transaction_deferrable") {
          if (!HasField(a_const, "ival")) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: transaction_deferrable missing ival");
          }
          auto def = ReadInt32Field(a_const["ival"], "ival", 0);
          if (!def.ok()) return def.status();
          if (def.value() != 0) {
            return Unsupported("DEFERRABLE transactions");
          }
        } else {
          return Unsupported("transaction option '" + defname.value() + "'");
        }
      }
    }

    return std::make_unique<ast::BeginStmt>(iso);
  }

  if (kind.value() == "TRANS_STMT_COMMIT") {
    if (chain.value()) {
      return Unsupported("COMMIT AND CHAIN");
    }
    if (HasNonEmptyArray(stmt, "options")) {
      return Unsupported("COMMIT options");
    }
    return std::make_unique<ast::CommitStmt>();
  }

  if (kind.value() == "TRANS_STMT_ROLLBACK") {
    if (chain.value()) {
      return Unsupported("ROLLBACK AND CHAIN");
    }
    if (HasNonEmptyArray(stmt, "options")) {
      return Unsupported("ROLLBACK options");
    }
    return std::make_unique<ast::RollbackStmt>();
  }

  return Unsupported("transaction statement kind '" + kind.value() + "'");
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

Result<bool> ParseDefElemBoolean(const json& de) {
  if (!HasField(de, "arg")) {
    return true;
  }
  auto arg_unwrapped = UnwrapNode(de["arg"]);
  if (!arg_unwrapped.ok()) return arg_unwrapped.status();
  const auto [tag, payload] = arg_unwrapped.value();

  if (tag == "Integer") {
    auto ival = ReadInt32Field(*payload, "ival", 0);
    if (!ival.ok()) return ival.status();
    return ival.value() != 0;
  }
  if (tag == "Boolean") {
    return ReadBoolField(*payload, "boolval", false);
  }
  if (tag == "String") {
    auto s = ReadStringField(*payload, "sval", "");
    if (!s.ok()) return s.status();
    return ParseBooleanKeyword(s.value());
  }
  if (tag == "A_Const") {
    if (HasField(*payload, "boolval")) {
      return ReadBoolField((*payload)["boolval"], "boolval", false);
    }
    if (HasField(*payload, "ival")) {
      auto ival = ReadInt32Field((*payload)["ival"], "ival", 0);
      if (!ival.ok()) return ival.status();
      return ival.value() != 0;
    }
    if (HasField(*payload, "sval")) {
      auto s = ReadStringField((*payload)["sval"], "sval", "");
      if (!s.ok()) return s.status();
      return ParseBooleanKeyword(s.value());
    }
  }

  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

// Parses `ExplainStmt` (`EXPLAIN [ANALYZE] <SELECT | INSERT | UPDATE | DELETE>`).
// Allows only the `"analyze"` option (with optional Boolean argument) and
// rejects all other options (`VERBOSE`, `FORMAT`, `BUFFERS`, etc.) and any
// non-DML/non-query inner statement with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseExplainStmt(const json& stmt) {
  bool analyze = false;
  bool saw_analyze = false;

  if (HasNonEmptyArray(stmt, "options")) {
    for (const auto& opt_node : stmt["options"]) {
      auto unwrapped = UnwrapNode(opt_node);
      if (!unwrapped.ok()) return unwrapped.status();
      if (unwrapped.value().first != "DefElem") {
        return Unsupported("unexpected EXPLAIN option node");
      }
      const json& de = *unwrapped.value().second;
      auto defname = ReadStringField(de, "defname", "");
      if (!defname.ok()) return defname.status();

      if (ToLowerAscii(defname.value()) == "analyze") {
        if (saw_analyze) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "conflicting or redundant options");
        }
        auto flag = ParseDefElemBoolean(de);
        if (!flag.ok()) return flag.status();
        analyze = flag.value();
        saw_analyze = true;
      } else {
        return Unsupported("EXPLAIN option '" + defname.value() + "'");
      }
    }
  }

  if (!HasField(stmt, "query")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ExplainStmt missing query");
  }

  auto inner = ParseSingleStatement(stmt["query"]);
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
// `ANALYZE` leaves `is_vacuumcmd` false/omitted:
//   - `VACUUM;`: bare command only (rejects options and table list with 0A000).
//   - `ANALYZE [table];`: empty `rels` analyzes all tables; 1 `VacuumRelation`
//     analyzes that table; >1 tables, `va_cols` column list, or options -> 0A000.
Result<std::unique_ptr<ast::Statement>> ParseVacuumStmt(const json& stmt) {
  auto is_vacuum = ReadBoolField(stmt, "is_vacuumcmd", false);
  if (!is_vacuum.ok()) return is_vacuum.status();

  if (!is_vacuum.value()) {
    if (HasNonEmptyArray(stmt, "options")) {
      return Unsupported("ANALYZE options");
    }
    auto out = std::make_unique<ast::AnalyzeStmt>();
    if (!HasNonEmptyArray(stmt, "rels")) {
      return out;
    }

    const auto& rels = stmt["rels"];
    if (rels.size() > 1) {
      return Unsupported("ANALYZE multiple tables");
    }

    auto vrel_unwrapped = UnwrapNode(rels[0]);
    if (!vrel_unwrapped.ok()) return vrel_unwrapped.status();
    if (vrel_unwrapped.value().first != "VacuumRelation") {
      return Unsupported("unexpected node in ANALYZE relation list");
    }
    const json& vrel = *vrel_unwrapped.value().second;
    if (HasNonEmptyArray(vrel, "va_cols")) {
      return Unsupported("ANALYZE column list");
    }
    if (!HasField(vrel, "relation")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: VacuumRelation missing relation");
    }
    auto rel = ParseRangeVar(vrel["relation"], /*allow_alias=*/false);
    if (!rel.ok()) return rel.status();
    out->table = std::move(rel.value());
    return out;
  }

  if (HasNonEmptyArray(stmt, "options")) {
    return Unsupported("VACUUM options (FULL, FREEZE, ANALYZE, etc.)");
  }
  if (HasNonEmptyArray(stmt, "rels")) {
    return Unsupported("table-specific VACUUM");
  }

  return std::make_unique<ast::VacuumStmt>();
}

// -----------------------------------------------------------------------------
// Declarative Statement Node Dispatch Table
// -----------------------------------------------------------------------------

const std::unordered_map<std::string_view, StmtParseHandler>&
GetStmtParserTable() {
  static const std::unordered_map<std::string_view, StmtParseHandler> kTable = {
      {"SelectStmt", &ParseSelectStmt},
      {"InsertStmt", &ParseInsertStmt},
      {"UpdateStmt", &ParseUpdateStmt},
      {"DeleteStmt", &ParseDeleteStmt},
      {"CreateStmt", &ParseCreateStmt},
      {"IndexStmt", &ParseIndexStmt},
      {"DropStmt", &ParseDropStmt},
      {"TransactionStmt", &ParseTransactionStmt},
      {"ExplainStmt", &ParseExplainStmt},
      {"VacuumStmt", &ParseVacuumStmt},
  };
  return kTable;
}

Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  const auto& table = GetStmtParserTable();
  const auto it = table.find(tag);
  if (it == table.end()) {
    return Unsupported("statement '" + std::string(tag) + "'");
  }
  return it->second(*payload);
}

// RAII guard guaranteeing `pg_query_free_parse_result` runs on every exit path.
struct PgParseResultGuard {
  PgQueryParseResult result{};

  explicit PgParseResultGuard(const char* sql) noexcept
      : result(pg_query_parse(sql)) {}

  ~PgParseResultGuard() { pg_query_free_parse_result(result); }

  PgParseResultGuard(const PgParseResultGuard&) = delete;
  PgParseResultGuard& operator=(const PgParseResultGuard&) = delete;
};

}  // namespace

// -----------------------------------------------------------------------------
// Cross-TU `SelectStmt` Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(const json& stmt) {
  // Reject M4+ SELECT clauses explicitly with 0A000 so unsupported features
  // are never silently dropped.
  if (HasField(stmt, "intoClause")) {
    return Unsupported("SELECT ... INTO");
  }
  if (HasNonEmptyArray(stmt, "windowClause")) {
    return Unsupported("WINDOW clause");
  }
  if (HasNonEmptyArray(stmt, "lockingClause")) {
    return Unsupported("FOR UPDATE / FOR SHARE");
  }

  auto group_distinct = ReadBoolField(stmt, "groupDistinct", false);
  if (!group_distinct.ok()) return group_distinct.status();
  if (group_distinct.value()) {
    return Unsupported("GROUP BY DISTINCT");
  }

  auto limit_option = ReadStringField(stmt, "limitOption", "");
  if (!limit_option.ok()) return limit_option.status();
  if (limit_option.value() == "LIMIT_OPTION_WITH_TIES") {
    return Unsupported("LIMIT / FETCH WITH TIES");
  }

  auto out = std::make_unique<ast::SelectStmt>();

  if (HasField(stmt, "withClause")) {
    Status w_st = ParseWithClause(stmt["withClause"], &out->ctes);
    if (!w_st.ok()) return w_st;
  }

  auto setop = ReadStringField(stmt, "op", "");
  if (!setop.ok()) return setop.status();
  if (!setop.value().empty() && setop.value() != "SETOP_NONE") {
    if (setop.value() != "SETOP_UNION") {
      return Unsupported("INTERSECT / EXCEPT");
    }
    if (!HasField(stmt, "larg") || !HasField(stmt, "rarg")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UNION SelectStmt missing larg or rarg");
    }
    auto is_all = ReadBoolField(stmt, "all", false);
    if (!is_all.ok()) return is_all.status();
    out->set_op =
        is_all.value() ? ast::SetOpKind::UNION_ALL : ast::SetOpKind::UNION;

    if (!stmt["larg"].is_object() || !stmt["rarg"].is_object()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UNION larg/rarg is not SelectStmt object");
    }

    auto left_res = ParseSelectStmtNode(stmt["larg"]);
    if (!left_res.ok()) return left_res.status();
    auto right_res = ParseSelectStmtNode(stmt["rarg"]);
    if (!right_res.ok()) return right_res.status();
    out->set_left = std::move(left_res.value());
    out->set_right = std::move(right_res.value());

    if (Status ol_st = ParseOrderAndLimit(stmt, out.get()); !ol_st.ok()) {
      return ol_st;
    }
    return out;
  }

  if (HasNonEmptyArray(stmt, "valuesLists")) {
    auto rows_res = ParseValuesLists(stmt["valuesLists"]);
    if (!rows_res.ok()) return rows_res.status();
    out->values_rows = std::move(rows_res.value());

    if (Status ol_st = ParseOrderAndLimit(stmt, out.get()); !ol_st.ok()) {
      return ol_st;
    }
    return out;
  }

  // `distinctClause`: `SELECT DISTINCT` encodes as `[{}]` (1 empty Node),
  // whereas `SELECT DISTINCT ON (expr, ...)` puts non-empty exprs in the array.
  if (HasNonEmptyArray(stmt, "distinctClause")) {
    const auto& dc = stmt["distinctClause"];
    if (dc.size() == 1 && dc[0].is_object() && dc[0].empty()) {
      out->distinct = true;
    } else {
      return Unsupported("SELECT DISTINCT ON");
    }
  }

  // Target list (`SELECT expr [AS alias], ...`).
  if (!HasNonEmptyArray(stmt, "targetList")) {
    return Unsupported("SELECT with empty target list");
  }

  const auto& target_list = stmt["targetList"];
  out->targets.reserve(target_list.size());
  for (const auto& t_node : target_list) {
    auto t_unwrapped = UnwrapNode(t_node);
    if (!t_unwrapped.ok()) return t_unwrapped.status();
    if (t_unwrapped.value().first != "ResTarget") {
      return Unsupported("unexpected SELECT target node");
    }

    const json& rt = *t_unwrapped.value().second;
    if (HasNonEmptyArray(rt, "indirection")) {
      return Unsupported("indirection in SELECT target");
    }
    if (!HasField(rt, "val")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: SELECT ResTarget missing val");
    }

    auto expr = ParseExpr(rt["val"]);
    if (!expr.ok()) return expr.status();

    auto alias = ReadStringField(rt, "name", "");
    if (!alias.ok()) return alias.status();

    out->targets.push_back(
        ast::TargetEntry{std::move(expr.value()), std::move(alias.value())});
  }

  // Optional `FROM` clause: 1+ `TableExpr` items, folding comma-separated items
  // (`FROM a, b, c`) left-deep as `JoinType::CROSS`.
  if (HasNonEmptyArray(stmt, "fromClause")) {
    const auto& from_arr = stmt["fromClause"];
    auto root_from = ParseTableExpr(from_arr[0]);
    if (!root_from.ok()) return root_from.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_from.value());

    for (size_t i = 1; i < from_arr.size(); ++i) {
      auto next = ParseTableExpr(from_arr[i]);
      if (!next.ok()) return next.status();
      cur = std::make_unique<ast::JoinTableExpr>(
          ast::JoinType::CROSS, std::move(cur), std::move(next.value()));
    }

    if (from_arr.size() == 1 && cur->kind == ast::TableExprKind::TABLE_REF) {
      out->from_table = static_cast<const ast::TableRefExpr&>(*cur).ref;
    }
    out->from_expr = std::move(cur);
  }

  // Optional `WHERE` predicate.
  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  // Optional `GROUP BY` list (rejecting GROUPING SETS / ROLLUP / CUBE).
  if (HasNonEmptyArray(stmt, "groupClause")) {
    const auto& grp_arr = stmt["groupClause"];
    out->group_by.reserve(grp_arr.size());
    for (const auto& g_node : grp_arr) {
      auto g_unwrapped = UnwrapNode(g_node);
      if (!g_unwrapped.ok()) return g_unwrapped.status();
      if (g_unwrapped.value().first == "GroupingSet") {
        return Unsupported("GROUPING SETS / ROLLUP / CUBE");
      }
      auto g_expr = ParseExpr(g_node);
      if (!g_expr.ok()) return g_expr.status();
      out->group_by.push_back(std::move(g_expr.value()));
    }
  }

  // Optional `HAVING` predicate.
  if (HasField(stmt, "havingClause")) {
    auto having_expr = ParseExpr(stmt["havingClause"]);
    if (!having_expr.ok()) return having_expr.status();
    out->having = std::move(having_expr.value());
  }

  // Optional `ORDER BY`, `LIMIT`, and `OFFSET`.
  if (Status ol_st = ParseOrderAndLimit(stmt, out.get()); !ol_st.ok()) {
    return ol_st;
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
  // `std::string_view` and guarantee cleanup with `PgParseResultGuard`.
  std::string owned_sql(sql);
  parser_detail::PgParseResultGuard guard(owned_sql.c_str());

  if (guard.result.error != nullptr) {
    std::string msg = guard.result.error->message != nullptr
                          ? guard.result.error->message
                          : "syntax error";
    if (guard.result.error->cursorpos > 0) {
      msg += " (at position " + std::to_string(guard.result.error->cursorpos) +
             ")";
    }
    return Status::Error(SqlState::SYNTAX_ERROR, std::move(msg));
  }

  if (guard.result.parse_tree == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: libpg-query returned null parse tree");
  }

  try {
    const parser_detail::json root = parser_detail::json::parse(
        guard.result.parse_tree, nullptr, /*allow_exceptions=*/false);
    if (root.is_discarded() || !root.is_object()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: failed to parse libpg-query JSON output");
    }

    std::vector<std::unique_ptr<ast::Statement>> statements;
    if (!parser_detail::HasNonEmptyArray(root, "stmts")) {
      return statements;
    }

    const auto& raw_stmts = root["stmts"];
    statements.reserve(raw_stmts.size());

    for (const auto& raw_stmt : raw_stmts) {
      if (!raw_stmt.is_object()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: malformed RawStmt entry");
      }
      // Empty semicolon statements may emit a RawStmt with omitted `stmt`.
      if (!parser_detail::HasField(raw_stmt, "stmt")) {
        continue;
      }

      auto parsed = parser_detail::ParseSingleStatement(raw_stmt["stmt"]);
      if (!parsed.ok()) return parsed.status();
      statements.push_back(std::move(parsed.value()));
    }

    return statements;
  } catch (const parser_detail::json::exception& e) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         std::string("Parser: JSON error: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         std::string("Parser: unexpected error: ") + e.what());
  }
}

}  // namespace rocksql
