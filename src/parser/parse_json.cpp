// =============================================================================
// parser/parse_json.cpp — PostgreSQL 17/18 Standard SQL/JSON Expression Parser
// =============================================================================
//
// Converts libpg_query (PostgreSQL 18.4) SQL/JSON protobuf AST nodes into
// RockSQL's first-class unbound `ast::Expr` nodes:
//   - Query functions: `JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`
//   - Constructors:    `JSON_OBJECT`, `JSON_ARRAY` (value list & subquery),
//                      `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`
//   - Predicates:      `IS [NOT] JSON [VALUE|ARRAY|OBJECT|SCALAR] [WITH UNIQUE]`
//   - Aggregates:      `JSON_OBJECTAGG`, `JSON_ARRAYAGG`
//
// Also implements `CloneJsonExpr` for deep-copying SQL/JSON AST subtrees during
// parser desugaring passes.
// =============================================================================

#include "parser/parser_internal.hpp"

#include <fmt/format.h>

#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql::parser_detail {
namespace {

// Validates a PostgreSQL `JsonFormat` clause, rejecting non-UTF8 encodings
// (`UTF16`, `UTF32`) with SQLSTATE `0A000` and normalizing the format kind.
Result<JsonFormatKind> ParseJsonFormat(const PgQuery__JsonFormat* fmt_node,
                                       std::string_view context) {
  if (fmt_node == nullptr) {
    return JsonFormatKind::DEFAULT;
  }

  if (fmt_node->encoding != PG_QUERY__JSON_ENCODING__JSON_ENCODING_UNDEFINED &&
      fmt_node->encoding != PG_QUERY__JSON_ENCODING__JS_ENC_DEFAULT &&
      fmt_node->encoding != PG_QUERY__JSON_ENCODING__JS_ENC_UTF8) {
    return Unsupported(fmt::format("non-UTF8 JSON encoding in {}", context));
  }

  switch (fmt_node->format_type) {
    case PG_QUERY__JSON_FORMAT_TYPE__JSON_FORMAT_TYPE_UNDEFINED:
    case PG_QUERY__JSON_FORMAT_TYPE__JS_FORMAT_DEFAULT:
      return JsonFormatKind::DEFAULT;
    case PG_QUERY__JSON_FORMAT_TYPE__JS_FORMAT_JSON:
    case PG_QUERY__JSON_FORMAT_TYPE__JS_FORMAT_JSONB:
      return JsonFormatKind::JSON;
    default:
      return Unsupported(fmt::format("unknown JSON format in {}", context));
  }
}

// Parses an optional `RETURNING <type> [FORMAT JSON [ENCODING UTF8]]` clause.
// Explicit `RETURNING json` is automatically rejected by `ParseTypeRef` with
// SQLSTATE `0A000` (consistent with `::json`).
Status ParseJsonOutput(const PgQuery__JsonOutput* output,
                       std::string_view context,
                       std::optional<ast::TypeRef>* out_type,
                       JsonFormatKind* out_format) {
  if (output == nullptr) {
    return Status::Ok();
  }

  if (output->returning != nullptr && output->returning->format != nullptr) {
    auto fmt_res = ParseJsonFormat(output->returning->format, context);
    if (!fmt_res.ok()) {
      return fmt_res.status();
    }
    *out_format = fmt_res.value();
  }

  if (output->type_name != nullptr) {
    auto type_res = ParseTypeRef(*output->type_name);
    if (!type_res.ok()) {
      return type_res.status();
    }
    *out_type = std::move(type_res.value());
  }

  return Status::Ok();
}

// Parses a `JsonValueExpr` (`expr [FORMAT JSON [ENCODING UTF8]]`).
struct ParsedJsonValueExpr {
  std::unique_ptr<ast::Expr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
};

Result<ParsedJsonValueExpr> ParseJsonValueExpr(
    const PgQuery__JsonValueExpr* val, std::string_view context) {
  if (val == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: missing JsonValueExpr in {}", context);
  }

  auto fmt_res = ParseJsonFormat(val->format, context);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  const PgQuery__Node* raw =
      (val->raw_expr != nullptr) ? val->raw_expr : val->formatted_expr;
  if (raw == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: null expression inside JsonValueExpr in {}",
                          context);
  }

  auto expr_res = ParseExpr(raw);
  if (!expr_res.ok()) {
    return expr_res.status();
  }

  return ParsedJsonValueExpr{
      .expr = std::move(expr_res.value()),
      .format = fmt_res.value(),
  };
}

// Parses an optional `ON EMPTY` / `ON ERROR` `JsonBehavior` clause and
// validates that its behavior kind is legal for the enclosing `JsonQueryOp`.
Result<ast::JsonBehaviorClause> ParseJsonBehavior(
    const PgQuery__JsonBehavior* beh, JsonQueryOp op,
    std::string_view clause_name) {
  ast::JsonBehaviorClause out;
  if (beh == nullptr) {
    return out;
  }

  switch (beh->btype) {
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_TYPE_UNDEFINED:
      out.kind = JsonBehaviorKind::UNSPEC;
      return out;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_NULL:
      out.kind = JsonBehaviorKind::NULL_VAL;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_ERROR:
      out.kind = JsonBehaviorKind::ERROR_VAL;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_EMPTY:
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_EMPTY_ARRAY:
      out.kind = JsonBehaviorKind::EMPTY_ARRAY;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_EMPTY_OBJECT:
      out.kind = JsonBehaviorKind::EMPTY_OBJECT;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_TRUE:
      out.kind = JsonBehaviorKind::TRUE_VAL;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_FALSE:
      out.kind = JsonBehaviorKind::FALSE_VAL;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_UNKNOWN:
      out.kind = JsonBehaviorKind::UNKNOWN_VAL;
      break;
    case PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_DEFAULT: {
      out.kind = JsonBehaviorKind::DEFAULT_EXPR;
      if (beh->expr == nullptr) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "Parser: DEFAULT {} missing default expression",
                              clause_name);
      }
      auto def_res = ParseExpr(beh->expr);
      if (!def_res.ok()) {
        return def_res.status();
      }
      out.default_expr = std::move(def_res.value());
      break;
    }
    default:
      return Unsupported(
          fmt::format("unknown SQL/JSON behavior in {}", clause_name));
  }

  // Enforce PostgreSQL per-function behavior allowlists (`42601`).
  bool valid = false;
  switch (op) {
    case JsonQueryOp::EXISTS:
      valid = (out.kind == JsonBehaviorKind::FALSE_VAL ||
               out.kind == JsonBehaviorKind::TRUE_VAL ||
               out.kind == JsonBehaviorKind::UNKNOWN_VAL ||
               out.kind == JsonBehaviorKind::ERROR_VAL);
      break;
    case JsonQueryOp::VALUE:
      valid = (out.kind == JsonBehaviorKind::NULL_VAL ||
               out.kind == JsonBehaviorKind::ERROR_VAL ||
               out.kind == JsonBehaviorKind::DEFAULT_EXPR);
      break;
    case JsonQueryOp::QUERY:
      valid = (out.kind == JsonBehaviorKind::NULL_VAL ||
               out.kind == JsonBehaviorKind::ERROR_VAL ||
               out.kind == JsonBehaviorKind::EMPTY_ARRAY ||
               out.kind == JsonBehaviorKind::EMPTY_OBJECT ||
               out.kind == JsonBehaviorKind::DEFAULT_EXPR);
      break;
  }

  if (!valid) {
    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "invalid SQL/JSON {} behavior for function",
                          clause_name);
  }

  return out;
}

ast::JsonBehaviorClause CloneJsonBehavior(const ast::JsonBehaviorClause& src) {
  ast::JsonBehaviorClause out;
  out.kind = src.kind;
  out.default_expr = src.default_expr ? CloneExpr(*src.default_expr) : nullptr;
  return out;
}

// Parses `PASSING <expr> [FORMAT JSON] AS <name>, ...`, rejecting duplicate
// variable names with SQLSTATE `42601` to match PostgreSQL.
Result<std::vector<ast::JsonPassingArg>> ParseJsonPassingList(
    PgQuery__Node* const* nodes, size_t count, std::string_view context) {
  const auto passing_nodes = PbNodes(nodes, count);
  std::vector<ast::JsonPassingArg> out;
  out.reserve(passing_nodes.size());
  std::unordered_set<std::string> seen_names;
  seen_names.reserve(passing_nodes.size());

  for (const PgQuery__Node* p_node : passing_nodes) {
    if (p_node == nullptr ||
        p_node->node_case != PG_QUERY__NODE__NODE_JSON_ARGUMENT ||
        p_node->json_argument == nullptr) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "Parser: {} PASSING clause expected JsonArgument",
                            context);
    }
    const PgQuery__JsonArgument& arg = *p_node->json_argument;
    std::string var_name(PbStr(arg.name));
    if (var_name.empty()) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "{} PASSING variable name cannot be empty",
                            context);
    }
    if (!seen_names.insert(var_name).second) {
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "PASSING argument name \"{}\" used more than once in {}", var_name,
          context);
    }

    auto val_res = ParseJsonValueExpr(arg.val, context);
    if (!val_res.ok()) {
      return val_res.status();
    }
    out.push_back(ast::JsonPassingArg{
        .name = std::move(var_name),
        .expr = std::move(val_res.value().expr),
        .format = val_res.value().format,
    });
  }
  return out;
}

Result<JsonWrapperKind> ParseJsonWrapperKind(PgQuery__JsonWrapper wrapper,
                                             std::string_view context) {
  switch (wrapper) {
    case PG_QUERY__JSON_WRAPPER__JSON_WRAPPER_UNDEFINED:
    case PG_QUERY__JSON_WRAPPER__JSW_UNSPEC:
      return JsonWrapperKind::UNSPEC;
    case PG_QUERY__JSON_WRAPPER__JSW_NONE:
      return JsonWrapperKind::NONE;
    case PG_QUERY__JSON_WRAPPER__JSW_CONDITIONAL:
      return JsonWrapperKind::CONDITIONAL;
    case PG_QUERY__JSON_WRAPPER__JSW_UNCONDITIONAL:
      return JsonWrapperKind::UNCONDITIONAL;
    default:
      return Unsupported(fmt::format("unknown WRAPPER kind in {}", context));
  }
}

Result<JsonQuotesKind> ParseJsonQuotesKind(PgQuery__JsonQuotes quotes,
                                           std::string_view context) {
  switch (quotes) {
    case PG_QUERY__JSON_QUOTES__JSON_QUOTES_UNDEFINED:
    case PG_QUERY__JSON_QUOTES__JS_QUOTES_UNSPEC:
      return JsonQuotesKind::UNSPEC;
    case PG_QUERY__JSON_QUOTES__JS_QUOTES_KEEP:
      return JsonQuotesKind::KEEP;
    case PG_QUERY__JSON_QUOTES__JS_QUOTES_OMIT:
      return JsonQuotesKind::OMIT;
    default:
      return Unsupported(fmt::format("unknown QUOTES kind in {}", context));
  }
}

struct ParsedJsonTablePathSpec {
  std::string path_str;
  std::string path_name;
};

Result<ParsedJsonTablePathSpec> ParseJsonTablePathSpec(
    const PgQuery__JsonTablePathSpec* ps, std::string_view context) {
  if (ps == nullptr || ps->string == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: {} missing JsonTablePathSpec", context);
  }

  std::string path_str;
  const PgQuery__Node* snode = ps->string;
  if (snode->node_case == PG_QUERY__NODE__NODE_A_CONST &&
      snode->a_const != nullptr &&
      snode->a_const->val_case == PG_QUERY__A__CONST__VAL_SVAL &&
      snode->a_const->sval != nullptr) {
    path_str = std::string(PbStr(snode->a_const->sval->sval));
  } else if (snode->node_case == PG_QUERY__NODE__NODE_STRING &&
             snode->string != nullptr) {
    path_str = std::string(PbStr(snode->string->sval));
  } else {
    return Status::Errorf(SqlState::SYNTAX_ERROR,
                          "{} path expression must be a string literal",
                          context);
  }

  return ParsedJsonTablePathSpec{
      .path_str = std::move(path_str),
      .path_name = std::string(PbStr(ps->name)),
  };
}

Result<ast::JsonTableColumnDef> ParseJsonTableColumn(
    const PgQuery__JsonTableColumn& col) {
  ast::JsonTableColumnDef out;
  out.name = std::string(PbStr(col.name));

  switch (col.coltype) {
    case PG_QUERY__JSON_TABLE_COLUMN_TYPE__JTC_FOR_ORDINALITY:
      out.kind = JsonTableColKind::ORDINALITY;
      if (out.name.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "JSON_TABLE FOR ORDINALITY column requires a name");
      }
      return out;

    case PG_QUERY__JSON_TABLE_COLUMN_TYPE__JTC_REGULAR: {
      out.kind = JsonTableColKind::REGULAR;
      if (col.type_name == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: JSON_TABLE regular column missing type");
      }
      auto tr = ParseTypeRef(*col.type_name);
      if (!tr.ok()) {
        return tr.status();
      }
      out.type_ref = std::move(tr).value();

      if (col.pathspec != nullptr) {
        auto ps = ParseJsonTablePathSpec(col.pathspec, "JSON_TABLE column");
        if (!ps.ok()) {
          return ps.status();
        }
        out.path_str = std::move(ps.value().path_str);
      }

      auto emp =
          ParseJsonBehavior(col.on_empty, JsonQueryOp::VALUE, "ON EMPTY");
      if (!emp.ok()) {
        return emp.status();
      }
      out.on_empty = std::move(emp).value();

      auto err =
          ParseJsonBehavior(col.on_error, JsonQueryOp::VALUE, "ON ERROR");
      if (!err.ok()) {
        return err.status();
      }
      out.on_error = std::move(err).value();
      return out;
    }

    case PG_QUERY__JSON_TABLE_COLUMN_TYPE__JTC_FORMATTED: {
      out.kind = JsonTableColKind::FORMATTED;
      if (col.type_name == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: JSON_TABLE formatted column missing type");
      }
      auto tr = ParseTypeRef(*col.type_name);
      if (!tr.ok()) {
        return tr.status();
      }
      out.type_ref = std::move(tr).value();

      auto fmt = ParseJsonFormat(col.format, "JSON_TABLE");
      if (!fmt.ok()) {
        return fmt.status();
      }
      out.format = JsonFormatKind::JSON;

      if (col.pathspec != nullptr) {
        auto ps = ParseJsonTablePathSpec(col.pathspec, "JSON_TABLE column");
        if (!ps.ok()) {
          return ps.status();
        }
        out.path_str = std::move(ps.value().path_str);
      }

      auto wr = ParseJsonWrapperKind(col.wrapper, "JSON_TABLE");
      if (!wr.ok()) {
        return wr.status();
      }
      out.wrapper = wr.value();

      auto qr = ParseJsonQuotesKind(col.quotes, "JSON_TABLE");
      if (!qr.ok()) {
        return qr.status();
      }
      out.quotes = qr.value();

      if ((out.quotes == JsonQuotesKind::KEEP ||
           out.quotes == JsonQuotesKind::OMIT) &&
          (out.wrapper == JsonWrapperKind::CONDITIONAL ||
           out.wrapper == JsonWrapperKind::UNCONDITIONAL)) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "cannot specify QUOTES behavior with WITH WRAPPER in JSON_TABLE");
      }

      auto emp =
          ParseJsonBehavior(col.on_empty, JsonQueryOp::QUERY, "ON EMPTY");
      if (!emp.ok()) {
        return emp.status();
      }
      out.on_empty = std::move(emp).value();

      auto err =
          ParseJsonBehavior(col.on_error, JsonQueryOp::QUERY, "ON ERROR");
      if (!err.ok()) {
        return err.status();
      }
      out.on_error = std::move(err).value();
      return out;
    }

    case PG_QUERY__JSON_TABLE_COLUMN_TYPE__JTC_EXISTS: {
      out.kind = JsonTableColKind::EXISTS;
      if (col.type_name == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: JSON_TABLE EXISTS column missing type");
      }
      auto tr = ParseTypeRef(*col.type_name);
      if (!tr.ok()) {
        return tr.status();
      }
      out.type_ref = std::move(tr).value();

      if (col.pathspec != nullptr) {
        auto ps = ParseJsonTablePathSpec(col.pathspec, "JSON_TABLE column");
        if (!ps.ok()) {
          return ps.status();
        }
        out.path_str = std::move(ps.value().path_str);
      }

      if (col.on_empty != nullptr &&
          col.on_empty->btype !=
              PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_TYPE_UNDEFINED) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "cannot specify ON EMPTY behavior for JSON_TABLE EXISTS column");
      }

      auto err =
          ParseJsonBehavior(col.on_error, JsonQueryOp::EXISTS, "ON ERROR");
      if (!err.ok()) {
        return err.status();
      }
      out.on_error = std::move(err).value();
      return out;
    }

    case PG_QUERY__JSON_TABLE_COLUMN_TYPE__JTC_NESTED: {
      out.kind = JsonTableColKind::NESTED;
      auto ps = ParseJsonTablePathSpec(col.pathspec, "JSON_TABLE NESTED PATH");
      if (!ps.ok()) {
        return ps.status();
      }
      out.path_str = std::move(ps.value().path_str);
      out.path_name = std::move(ps.value().path_name);

      const auto child_nodes = PbNodes(col.columns, col.n_columns);
      if (child_nodes.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "JSON_TABLE NESTED PATH must define at least one column");
      }
      out.nested_columns.reserve(child_nodes.size());
      for (const PgQuery__Node* cn : child_nodes) {
        if (cn == nullptr ||
            cn->node_case != PG_QUERY__NODE__NODE_JSON_TABLE_COLUMN ||
            cn->json_table_column == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Parser: JSON_TABLE NESTED expected JsonTableColumn");
        }
        auto child_res = ParseJsonTableColumn(*cn->json_table_column);
        if (!child_res.ok()) {
          return child_res.status();
        }
        out.nested_columns.push_back(std::move(child_res).value());
      }
      return out;
    }

    default:
      return Unsupported("unknown JSON_TABLE column kind");
  }
}

ast::JsonTableColumnDef CloneJsonTableColumn(
    const ast::JsonTableColumnDef& src) {
  ast::JsonTableColumnDef out;
  out.kind = src.kind;
  out.name = src.name;
  out.type_ref = src.type_ref;
  out.path_str = src.path_str;
  out.path_name = src.path_name;
  out.format = src.format;
  out.wrapper = src.wrapper;
  out.quotes = src.quotes;
  out.on_empty = CloneJsonBehavior(src.on_empty);
  out.on_error = CloneJsonBehavior(src.on_error);
  out.nested_columns.reserve(src.nested_columns.size());
  for (const auto& child : src.nested_columns) {
    out.nested_columns.push_back(CloneJsonTableColumn(child));
  }
  return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// Query Functions: `JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseJsonFuncExpr(
    const PgQuery__JsonFuncExpr& node) {
  auto out = std::make_unique<ast::JsonQueryExpr>();
  std::string_view fn_label = "JSON_VALUE";

  switch (node.op) {
    case PG_QUERY__JSON_EXPR_OP__JSON_EXISTS_OP:
      out->op = JsonQueryOp::EXISTS;
      fn_label = "JSON_EXISTS";
      break;
    case PG_QUERY__JSON_EXPR_OP__JSON_VALUE_OP:
      out->op = JsonQueryOp::VALUE;
      fn_label = "JSON_VALUE";
      break;
    case PG_QUERY__JSON_EXPR_OP__JSON_QUERY_OP:
      out->op = JsonQueryOp::QUERY;
      fn_label = "JSON_QUERY";
      break;
    default:
      return Unsupported(
          fmt::format("SQL/JSON operator '{}'",
                      PbEnumName(pg_query__json_expr_op__descriptor, node.op)));
  }

  auto ctx_res = ParseJsonValueExpr(node.context_item, fn_label);
  if (!ctx_res.ok()) {
    return ctx_res.status();
  }
  out->context_expr = std::move(ctx_res.value().expr);
  out->context_format = ctx_res.value().format;

  if (node.pathspec == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: {} missing path expression", fn_label);
  }
  auto path_res = ParseExpr(node.pathspec);
  if (!path_res.ok()) {
    return path_res.status();
  }
  out->path_expr = std::move(path_res.value());

  // Parse `PASSING <expr> [FORMAT JSON] AS <name>, ...`, rejecting duplicates
  // with SQLSTATE `42601` to match PostgreSQL.
  auto passing_res =
      ParseJsonPassingList(node.passing, node.n_passing, fn_label);
  if (!passing_res.ok()) {
    return passing_res.status();
  }
  out->passing = std::move(passing_res).value();

  Status out_st = ParseJsonOutput(node.output, fn_label, &out->returning_type,
                                  &out->returning_format);
  if (!out_st.ok()) {
    return out_st;
  }

  auto wr = ParseJsonWrapperKind(node.wrapper, fn_label);
  if (!wr.ok()) {
    return wr.status();
  }
  out->wrapper = wr.value();

  auto qr = ParseJsonQuotesKind(node.quotes, fn_label);
  if (!qr.ok()) {
    return qr.status();
  }
  out->quotes = qr.value();

  // PostgreSQL forbids specifying `KEEP`/`OMIT QUOTES` alongside `WITH
  // [CONDITIONAL|UNCONDITIONAL] WRAPPER`.
  if ((out->quotes == JsonQuotesKind::KEEP ||
       out->quotes == JsonQuotesKind::OMIT) &&
      (out->wrapper == JsonWrapperKind::CONDITIONAL ||
       out->wrapper == JsonWrapperKind::UNCONDITIONAL)) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "SQL/JSON QUOTES behavior must not be specified when "
                         "WITH WRAPPER is used");
  }

  if (node.on_empty != nullptr) {
    if (out->op == JsonQueryOp::EXISTS) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "ON EMPTY is not valid for JSON_EXISTS");
    }
    auto empty_res = ParseJsonBehavior(node.on_empty, out->op, "ON EMPTY");
    if (!empty_res.ok()) {
      return empty_res.status();
    }
    out->on_empty = std::move(empty_res.value());
  }

  if (node.on_error != nullptr) {
    auto err_res = ParseJsonBehavior(node.on_error, out->op, "ON ERROR");
    if (!err_res.ok()) {
      return err_res.status();
    }
    out->on_error = std::move(err_res.value());
  }

  return out;
}

// -----------------------------------------------------------------------------
// Constructors: `JSON_OBJECT`, `JSON_ARRAY`, `JSON(...)`, `JSON_SCALAR`,
//               `JSON_SERIALIZE`
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseJsonObjectConstructor(
    const PgQuery__JsonObjectConstructor& node) {
  auto out = std::make_unique<ast::JsonObjectExpr>();
  out->absent_on_null = (node.absent_on_null != 0);
  out->unique_keys = (node.unique != 0);

  Status out_st = ParseJsonOutput(node.output, "JSON_OBJECT",
                                  &out->returning_type, &out->returning_format);
  if (!out_st.ok()) {
    return out_st;
  }

  const auto kv_nodes = PbNodes(node.exprs, node.n_exprs);
  out->pairs.reserve(kv_nodes.size());
  for (const PgQuery__Node* kv_node : kv_nodes) {
    if (kv_node == nullptr ||
        kv_node->node_case != PG_QUERY__NODE__NODE_JSON_KEY_VALUE ||
        kv_node->json_key_value == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: JSON_OBJECT expected JsonKeyValue entry");
    }
    const PgQuery__JsonKeyValue& kv = *kv_node->json_key_value;
    auto key_res = ParseExpr(kv.key);
    if (!key_res.ok()) {
      return key_res.status();
    }
    auto val_res = ParseJsonValueExpr(kv.value, "JSON_OBJECT");
    if (!val_res.ok()) {
      return val_res.status();
    }
    out->pairs.push_back(ast::JsonKeyValueItem{
        .key_expr = std::move(key_res.value()),
        .val_expr = std::move(val_res.value().expr),
        .val_format = val_res.value().format,
    });
  }

  return out;
}

Result<std::unique_ptr<ast::Expr>> ParseJsonArrayConstructor(
    const PgQuery__JsonArrayConstructor& node) {
  auto out = std::make_unique<ast::JsonArrayExpr>();
  out->absent_on_null = (node.absent_on_null != 0);

  Status out_st = ParseJsonOutput(node.output, "JSON_ARRAY",
                                  &out->returning_type, &out->returning_format);
  if (!out_st.ok()) {
    return out_st;
  }

  const auto elem_nodes = PbNodes(node.exprs, node.n_exprs);
  out->elems.reserve(elem_nodes.size());
  for (const PgQuery__Node* e_node : elem_nodes) {
    if (e_node == nullptr ||
        e_node->node_case != PG_QUERY__NODE__NODE_JSON_VALUE_EXPR ||
        e_node->json_value_expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: JSON_ARRAY expected JsonValueExpr element");
    }
    auto val_res = ParseJsonValueExpr(e_node->json_value_expr, "JSON_ARRAY");
    if (!val_res.ok()) {
      return val_res.status();
    }
    out->elems.push_back(ast::JsonArrayElem{
        .expr = std::move(val_res.value().expr),
        .format = val_res.value().format,
    });
  }

  return out;
}

Result<std::unique_ptr<ast::Expr>> ParseJsonArrayQueryConstructor(
    const PgQuery__JsonArrayQueryConstructor& node) {
  if (node.query == nullptr ||
      node.query->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      node.query->select_stmt == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JSON_ARRAY subquery missing SelectStmt");
  }

  auto elem_fmt_res = ParseJsonFormat(node.format, "JSON_ARRAY(SELECT ...)");
  if (!elem_fmt_res.ok()) {
    return elem_fmt_res.status();
  }

  std::optional<ast::TypeRef> ret_type;
  JsonFormatKind ret_fmt = JsonFormatKind::DEFAULT;
  Status out_st = ParseJsonOutput(node.output, "JSON_ARRAY(SELECT ...)",
                                  &ret_type, &ret_fmt);
  if (!out_st.ok()) {
    return out_st;
  }

  auto sub_res = ParseSelectStmtNode(*node.query->select_stmt,
                                     /*allow_locking_clause=*/false);
  if (!sub_res.ok()) {
    return sub_res.status();
  }

  auto out = std::make_unique<ast::SubqueryExpr>(
      ast::SubqueryKind::JSON_ARRAY, nullptr, std::move(sub_res.value()));
  out->json_absent_on_null = (node.absent_on_null != 0);
  out->json_elem_format = elem_fmt_res.value();
  out->json_returning_type = std::move(ret_type);
  out->json_returning_format = ret_fmt;
  return out;
}

Result<std::unique_ptr<ast::Expr>> ParseJsonParseExpr(
    const PgQuery__JsonParseExpr& node) {
  auto out = std::make_unique<ast::JsonParseExpr>();
  out->unique_keys = (node.unique_keys != 0);

  auto val_res = ParseJsonValueExpr(node.expr, "JSON()");
  if (!val_res.ok()) {
    return val_res.status();
  }
  out->expr = std::move(val_res.value().expr);
  out->format = val_res.value().format;

  Status out_st = ParseJsonOutput(node.output, "JSON()", &out->returning_type,
                                  &out->returning_format);
  if (!out_st.ok()) {
    return out_st;
  }

  return out;
}

Result<std::unique_ptr<ast::Expr>> ParseJsonScalarExpr(
    const PgQuery__JsonScalarExpr& node) {
  if (node.expr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JSON_SCALAR missing argument");
  }

  // Validate optional output metadata (rejects explicit `RETURNING json` or
  // non-UTF8 encoding if ever attached).
  std::optional<ast::TypeRef> unused_type;
  JsonFormatKind unused_fmt = JsonFormatKind::DEFAULT;
  Status out_st =
      ParseJsonOutput(node.output, "JSON_SCALAR", &unused_type, &unused_fmt);
  if (!out_st.ok()) {
    return out_st;
  }

  auto arg_res = ParseExpr(node.expr);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  return std::make_unique<ast::JsonScalarExpr>(std::move(arg_res.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseJsonSerializeExpr(
    const PgQuery__JsonSerializeExpr& node) {
  auto out = std::make_unique<ast::JsonSerializeExpr>();

  auto val_res = ParseJsonValueExpr(node.expr, "JSON_SERIALIZE");
  if (!val_res.ok()) {
    return val_res.status();
  }
  out->expr = std::move(val_res.value().expr);
  out->format = val_res.value().format;

  JsonFormatKind unused_fmt = JsonFormatKind::DEFAULT;
  Status out_st = ParseJsonOutput(node.output, "JSON_SERIALIZE",
                                  &out->returning_type, &unused_fmt);
  if (!out_st.ok()) {
    return out_st;
  }

  return out;
}

// -----------------------------------------------------------------------------
// Predicate: `expr IS [NOT] JSON [VALUE|ARRAY|OBJECT|SCALAR] [WITH UNIQUE]`
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseJsonIsPredicate(
    const PgQuery__JsonIsPredicate& pred) {
  if (pred.expr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JsonIsPredicate missing expr");
  }

  auto fmt_res = ParseJsonFormat(pred.format, "IS JSON");
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  auto inner_res = ParseExpr(pred.expr);
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  auto out = std::make_unique<ast::JsonIsPredicateExpr>();
  out->expr = std::move(inner_res.value());
  out->format = fmt_res.value();
  out->unique_keys = (pred.unique_keys != 0);

  switch (pred.item_type) {
    case PG_QUERY__JSON_VALUE_TYPE__JSON_VALUE_TYPE_UNDEFINED:
    case PG_QUERY__JSON_VALUE_TYPE__JS_TYPE_ANY:
      out->item_type = 0;  // JsonItemType::kValue
      break;
    case PG_QUERY__JSON_VALUE_TYPE__JS_TYPE_ARRAY:
      out->item_type = 1;  // JsonItemType::kArray
      break;
    case PG_QUERY__JSON_VALUE_TYPE__JS_TYPE_OBJECT:
      out->item_type = 2;  // JsonItemType::kObject
      break;
    case PG_QUERY__JSON_VALUE_TYPE__JS_TYPE_SCALAR:
      out->item_type = 3;  // JsonItemType::kScalar
      break;
    default:
      return Unsupported("unknown IS JSON item type");
  }

  return out;
}

// -----------------------------------------------------------------------------
// Aggregates: `JSON_OBJECTAGG`, `JSON_ARRAYAGG`
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseJsonObjectAgg(
    const PgQuery__JsonObjectAgg& node) {
  if (node.constructor == nullptr || node.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JSON_OBJECTAGG missing constructor or arg");
  }

  const PgQuery__JsonAggConstructor& ctor = *node.constructor;
  if (ctor.over != nullptr) {
    return Unsupported("OVER clause in JSON_OBJECTAGG");
  }

  auto out = std::make_unique<ast::JsonObjectAggExpr>();
  out->absent_on_null = (node.absent_on_null != 0);
  out->unique_keys = (node.unique != 0);

  auto key_res = ParseExpr(node.arg->key);
  if (!key_res.ok()) {
    return key_res.status();
  }
  out->key_expr = std::move(key_res.value());

  auto val_res = ParseJsonValueExpr(node.arg->value, "JSON_OBJECTAGG");
  if (!val_res.ok()) {
    return val_res.status();
  }
  out->val_expr = std::move(val_res.value().expr);
  out->val_format = val_res.value().format;

  Status out_st = ParseJsonOutput(ctor.output, "JSON_OBJECTAGG",
                                  &out->returning_type, &out->returning_format);
  if (!out_st.ok()) {
    return out_st;
  }

  const auto order_nodes = PbNodes(ctor.agg_order, ctor.n_agg_order);
  if (!order_nodes.empty()) {
    auto ord_res = ParseSortByList(order_nodes, "JSON_OBJECTAGG");
    if (!ord_res.ok()) {
      return ord_res.status();
    }
    out->agg_order = std::move(ord_res.value());
  }

  if (ctor.agg_filter != nullptr) {
    auto flt_res = ParseExpr(ctor.agg_filter);
    if (!flt_res.ok()) {
      return flt_res.status();
    }
    out->agg_filter = std::move(flt_res.value());
  }

  return out;
}

Result<std::unique_ptr<ast::Expr>> ParseJsonArrayAgg(
    const PgQuery__JsonArrayAgg& node) {
  if (node.constructor == nullptr || node.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: JSON_ARRAYAGG missing constructor or arg");
  }

  const PgQuery__JsonAggConstructor& ctor = *node.constructor;
  if (ctor.over != nullptr) {
    return Unsupported("OVER clause in JSON_ARRAYAGG");
  }

  auto out = std::make_unique<ast::JsonArrayAggExpr>();
  out->absent_on_null = (node.absent_on_null != 0);

  auto val_res = ParseJsonValueExpr(node.arg, "JSON_ARRAYAGG");
  if (!val_res.ok()) {
    return val_res.status();
  }
  out->arg_expr = std::move(val_res.value().expr);
  out->arg_format = val_res.value().format;

  Status out_st = ParseJsonOutput(ctor.output, "JSON_ARRAYAGG",
                                  &out->returning_type, &out->returning_format);
  if (!out_st.ok()) {
    return out_st;
  }

  const auto order_nodes = PbNodes(ctor.agg_order, ctor.n_agg_order);
  if (!order_nodes.empty()) {
    auto ord_res = ParseSortByList(order_nodes, "JSON_ARRAYAGG");
    if (!ord_res.ok()) {
      return ord_res.status();
    }
    out->agg_order = std::move(ord_res.value());
  }

  if (ctor.agg_filter != nullptr) {
    auto flt_res = ParseExpr(ctor.agg_filter);
    if (!flt_res.ok()) {
      return flt_res.status();
    }
    out->agg_filter = std::move(flt_res.value());
  }

  return out;
}

// -----------------------------------------------------------------------------
// Deep Cloner for SQL/JSON AST Nodes
// -----------------------------------------------------------------------------

std::unique_ptr<ast::Expr> CloneJsonExpr(const ast::Expr& expr) {
  switch (expr.kind) {
    case ast::ExprKind::JSON_QUERY: {
      const auto& e = static_cast<const ast::JsonQueryExpr&>(expr);
      auto out = std::make_unique<ast::JsonQueryExpr>();
      out->op = e.op;
      out->context_expr = e.context_expr ? CloneExpr(*e.context_expr) : nullptr;
      out->context_format = e.context_format;
      out->path_expr = e.path_expr ? CloneExpr(*e.path_expr) : nullptr;
      out->passing.reserve(e.passing.size());
      for (const auto& p : e.passing) {
        out->passing.push_back(ast::JsonPassingArg{
            .name = p.name,
            .expr = p.expr ? CloneExpr(*p.expr) : nullptr,
            .format = p.format,
        });
      }
      out->returning_type = e.returning_type;
      out->returning_format = e.returning_format;
      out->wrapper = e.wrapper;
      out->quotes = e.quotes;
      out->on_empty = CloneJsonBehavior(e.on_empty);
      out->on_error = CloneJsonBehavior(e.on_error);
      return out;
    }

    case ast::ExprKind::JSON_OBJECT: {
      const auto& e = static_cast<const ast::JsonObjectExpr&>(expr);
      auto out = std::make_unique<ast::JsonObjectExpr>();
      out->pairs.reserve(e.pairs.size());
      for (const auto& kv : e.pairs) {
        out->pairs.push_back(ast::JsonKeyValueItem{
            .key_expr = kv.key_expr ? CloneExpr(*kv.key_expr) : nullptr,
            .val_expr = kv.val_expr ? CloneExpr(*kv.val_expr) : nullptr,
            .val_format = kv.val_format,
        });
      }
      out->absent_on_null = e.absent_on_null;
      out->unique_keys = e.unique_keys;
      out->returning_type = e.returning_type;
      out->returning_format = e.returning_format;
      return out;
    }

    case ast::ExprKind::JSON_ARRAY: {
      const auto& e = static_cast<const ast::JsonArrayExpr&>(expr);
      auto out = std::make_unique<ast::JsonArrayExpr>();
      out->elems.reserve(e.elems.size());
      for (const auto& elem : e.elems) {
        out->elems.push_back(ast::JsonArrayElem{
            .expr = elem.expr ? CloneExpr(*elem.expr) : nullptr,
            .format = elem.format,
        });
      }
      out->absent_on_null = e.absent_on_null;
      out->returning_type = e.returning_type;
      out->returning_format = e.returning_format;
      return out;
    }

    case ast::ExprKind::JSON_PARSE: {
      const auto& e = static_cast<const ast::JsonParseExpr&>(expr);
      auto out = std::make_unique<ast::JsonParseExpr>();
      out->expr = e.expr ? CloneExpr(*e.expr) : nullptr;
      out->format = e.format;
      out->unique_keys = e.unique_keys;
      out->returning_type = e.returning_type;
      out->returning_format = e.returning_format;
      return out;
    }

    case ast::ExprKind::JSON_SCALAR: {
      const auto& e = static_cast<const ast::JsonScalarExpr&>(expr);
      return std::make_unique<ast::JsonScalarExpr>(e.expr ? CloneExpr(*e.expr)
                                                          : nullptr);
    }

    case ast::ExprKind::JSON_SERIALIZE: {
      const auto& e = static_cast<const ast::JsonSerializeExpr&>(expr);
      auto out = std::make_unique<ast::JsonSerializeExpr>();
      out->expr = e.expr ? CloneExpr(*e.expr) : nullptr;
      out->format = e.format;
      out->returning_type = e.returning_type;
      return out;
    }

    case ast::ExprKind::JSON_IS_PREDICATE: {
      const auto& e = static_cast<const ast::JsonIsPredicateExpr&>(expr);
      auto out = std::make_unique<ast::JsonIsPredicateExpr>();
      out->expr = e.expr ? CloneExpr(*e.expr) : nullptr;
      out->format = e.format;
      out->item_type = e.item_type;
      out->unique_keys = e.unique_keys;
      return out;
    }

    case ast::ExprKind::JSON_OBJECTAGG: {
      const auto& e = static_cast<const ast::JsonObjectAggExpr&>(expr);
      auto out = std::make_unique<ast::JsonObjectAggExpr>();
      out->key_expr = e.key_expr ? CloneExpr(*e.key_expr) : nullptr;
      out->val_expr = e.val_expr ? CloneExpr(*e.val_expr) : nullptr;
      out->val_format = e.val_format;
      out->absent_on_null = e.absent_on_null;
      out->unique_keys = e.unique_keys;
      out->agg_order = CloneOrderByList(e.agg_order);
      out->agg_filter = e.agg_filter ? CloneExpr(*e.agg_filter) : nullptr;
      out->returning_type = e.returning_type;
      out->returning_format = e.returning_format;
      return out;
    }

    case ast::ExprKind::JSON_ARRAYAGG: {
      const auto& e = static_cast<const ast::JsonArrayAggExpr&>(expr);
      auto out = std::make_unique<ast::JsonArrayAggExpr>();
      out->arg_expr = e.arg_expr ? CloneExpr(*e.arg_expr) : nullptr;
      out->arg_format = e.arg_format;
      out->absent_on_null = e.absent_on_null;
      out->agg_order = CloneOrderByList(e.agg_order);
      out->agg_filter = e.agg_filter ? CloneExpr(*e.agg_filter) : nullptr;
      out->returning_type = e.returning_type;
      out->returning_format = e.returning_format;
      return out;
    }

    default:
      return nullptr;
  }
}

// -----------------------------------------------------------------------------
// Table Expression: `FROM [LATERAL] JSON_TABLE(...)`
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::TableExpr>> ParseJsonTable(
    const PgQuery__JsonTable& node) {
  auto out = std::make_unique<ast::JsonTableExpr>();
  out->is_lateral = (node.lateral != 0);

  auto ctx_res = ParseJsonValueExpr(node.context_item, "JSON_TABLE");
  if (!ctx_res.ok()) {
    return ctx_res.status();
  }
  out->context_expr = std::move(ctx_res.value().expr);
  out->context_format = ctx_res.value().format;

  auto ps_res = ParseJsonTablePathSpec(node.pathspec, "JSON_TABLE");
  if (!ps_res.ok()) {
    return ps_res.status();
  }
  out->root_path_str = std::move(ps_res.value().path_str);
  out->root_path_name = std::move(ps_res.value().path_name);

  auto passing_res =
      ParseJsonPassingList(node.passing, node.n_passing, "JSON_TABLE");
  if (!passing_res.ok()) {
    return passing_res.status();
  }
  out->passing = std::move(passing_res).value();

  const auto col_nodes = PbNodes(node.columns, node.n_columns);
  if (col_nodes.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "JSON_TABLE must define at least one column");
  }
  out->columns.reserve(col_nodes.size());
  for (const PgQuery__Node* cn : col_nodes) {
    if (cn == nullptr ||
        cn->node_case != PG_QUERY__NODE__NODE_JSON_TABLE_COLUMN ||
        cn->json_table_column == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: JSON_TABLE expected JsonTableColumn");
    }
    auto col_res = ParseJsonTableColumn(*cn->json_table_column);
    if (!col_res.ok()) {
      return col_res.status();
    }
    out->columns.push_back(std::move(col_res).value());
  }

  if (node.on_error == nullptr ||
      node.on_error->btype ==
          PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_TYPE_UNDEFINED ||
      node.on_error->btype ==
          PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_EMPTY ||
      node.on_error->btype ==
          PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_EMPTY_ARRAY) {
    out->on_error = JsonBehaviorKind::EMPTY_ARRAY;
  } else if (node.on_error->btype ==
             PG_QUERY__JSON_BEHAVIOR_TYPE__JSON_BEHAVIOR_ERROR) {
    out->on_error = JsonBehaviorKind::ERROR_VAL;
  } else {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "invalid top-level ON ERROR behavior for JSON_TABLE (expected ERROR "
        "or EMPTY [ARRAY])");
  }

  if (node.alias != nullptr) {
    out->alias = std::string(PbStr(node.alias->aliasname));
    const auto col_aliases =
        PbNodes(node.alias->colnames, node.alias->n_colnames);
    out->col_aliases.reserve(col_aliases.size());
    for (const PgQuery__Node* ca : col_aliases) {
      auto name_res = ExtractPgStringNode(ca);
      if (!name_res.ok()) {
        return name_res.status();
      }
      out->col_aliases.push_back(std::move(name_res).value());
    }
  }

  return out;
}

std::unique_ptr<ast::TableExpr> CloneJsonTable(const ast::JsonTableExpr& jt) {
  auto out = std::make_unique<ast::JsonTableExpr>();
  out->context_expr = jt.context_expr ? CloneExpr(*jt.context_expr) : nullptr;
  out->context_format = jt.context_format;
  out->root_path_str = jt.root_path_str;
  out->root_path_name = jt.root_path_name;
  out->passing.reserve(jt.passing.size());
  for (const auto& p : jt.passing) {
    out->passing.push_back(ast::JsonPassingArg{
        .name = p.name,
        .expr = p.expr ? CloneExpr(*p.expr) : nullptr,
        .format = p.format,
    });
  }
  out->columns.reserve(jt.columns.size());
  for (const auto& c : jt.columns) {
    out->columns.push_back(CloneJsonTableColumn(c));
  }
  out->on_error = jt.on_error;
  out->alias = jt.alias;
  out->col_aliases = jt.col_aliases;
  out->is_lateral = jt.is_lateral;
  return out;
}

}  // namespace rocksql::parser_detail
