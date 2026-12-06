// =============================================================================
// function/pg_catalog_functions.cpp — PostgreSQL Metadata & Session Functions
// =============================================================================
//
// Co-locates binding, metadata, volatility classification, and vectorized
// execution for PostgreSQL system/session inspection functions required by
// `psql` (`\dt`, `\d`, `\di`, `\dn`, `\du`) and ORM drivers:
//
//   - Session constants: `current_schema()`, `current_database()`, `version()`
//   - Pure catalog formatters & stubs: `pg_get_userbyid`,
//     `pg_table_is_visible`, `format_type`, `pg_get_expr`,
//     `pg_get_constraintdef`, `pg_partition_ancestors`,
//     `pg_get_statisticsobjdef_columns`
//   - Live catalog-dependent helpers (`FunctionVolatility::CATALOG_DEPENDENT`,
//     excluded from stateless RBO constant folding): `pg_get_indexdef`,
//     `pg_relation_is_publishable`
//   - Volatile session & backend control functions (`FunctionVolatility::VOLATILE`,
//     never constant-folded): `pg_backend_pid()`, `pg_cancel_backend(pid)`,
//     `pg_terminate_backend(pid)`, `pg_sleep(seconds)`
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/session_activity.hpp"
#include "common/text_utils.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Session Metadata Constants & Live `search_path` Inspection
// -----------------------------------------------------------------------------

constexpr std::string_view kDbRockSql = "rocksql";
constexpr std::string_view kPgVersion = "PostgreSQL 16.0 (RockSQL)";

// `current_schema()` -> TEXT (CATALOG_DEPENDENT): returns the first existing
// schema on the active `search_path` (excluding implicit `pg_catalog`), or SQL
// `NULL` when no schema on `search_path` exists.
Status EvalCurrentSchemaRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const ExecContext* ctx) {
  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "current_schema requires ExecContext::catalog");
  }

  const std::vector<std::string> path =
      ctx->CatalogView().ResolveEffectiveSearchPath(
          /*prepend_implicit_pg_catalog=*/false);
  if (path.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, path.front());
  }
  return Status::Ok();
}

// `current_schemas(include_implicit boolean)` -> TEXT (PostgreSQL array text,
// CATALOG_DEPENDENT): returns the active effective search path formatted as a
// `{...}` PostgreSQL text array.
Result<std::unique_ptr<BoundExpr>> BindCurrentSchemas(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function current_schemas expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }
  auto arg_res = BindBoolArg(fc.func_name, *fc.args[0], ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalCurrentSchemasRow(const BoundScalarFuncExpr& /*sf*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "current_schemas requires ExecContext::catalog");
  }

  const bool include_implicit = arg_vecs[0].GetBool(in_idx);
  const std::vector<std::string> path =
      ctx->CatalogView().ResolveEffectiveSearchPath(include_implicit);

  std::string out = "{";
  for (size_t i = 0; i < path.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    text_utils::FormatPgArrayElement(path[i], &out);
  }
  out.push_back('}');
  dst->SetText(out_idx, std::move(out));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_get_userbyid(oid) -> TEXT
// -----------------------------------------------------------------------------

Status EvalPgGetUserByIdRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, "rocksql");
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_table_is_visible(oid) -> BOOLEAN (CATALOG_DEPENDENT)
// -----------------------------------------------------------------------------

Status EvalPgTableIsVisibleRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_table_is_visible requires ExecContext::catalog");
  }

  dst->SetBool(out_idx,
               IsPgRelationVisible(ctx->CatalogView(),
                                   arg_vecs[0].GetInt8(in_idx)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// format_type(type_oid, typmod) -> TEXT
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindFormatType(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function format_type expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }
  auto mod_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!mod_res.ok()) {
    return mod_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  args.push_back(std::move(mod_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalFormatTypeRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t type_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t typmod =
      arg_vecs[1].IsNull(in_idx) ? -1 : arg_vecs[1].GetInt4(in_idx);
  const CatalogView catalog =
      (ctx != nullptr) ? ctx->CatalogView() : CatalogView{};
  dst->SetText(out_idx, FormatPgTypeName(type_oid, typmod, catalog));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_get_expr(expr_text, rel_oid [, pretty]) -> TEXT
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindPgGetExpr(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_expr expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto expr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!expr_res.ok()) {
    return expr_res.status();
  }
  auto rel_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT8});
  if (!rel_res.ok()) {
    return rel_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(expr_res.value()));
  args.push_back(std::move(rel_res.value()));
  if (fc.args.size() == 3) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalPgGetExprRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      (arg_vecs.size() >= 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // `pg_attrdef.adbin` persists canonical SQL expression text produced by
  // `ast::FormatExpr`, so `pg_get_expr(adbin, adrelid [, pretty])` returns the
  // non-NULL expression text verbatim.
  dst->SetText(out_idx, arg_vecs[0].GetText(in_idx));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_get_indexdef(index_oid [, colno [, pretty]]) -> TEXT (CATALOG_DEPENDENT)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindPgGetIndexDef(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_indexdef expects 1 to 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  if (fc.args.size() >= 2) {
    auto col_res =
        BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
    if (!col_res.ok()) {
      return col_res.status();
    }
    args.push_back(std::move(col_res.value()));
  }
  if (fc.args.size() == 3) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalPgGetIndexDefRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_indexdef requires ExecContext::catalog");
  }

  const int64_t idx_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t colno =
      (arg_vecs.size() >= 2) ? arg_vecs[1].GetInt4(in_idx) : 0;
  const std::optional<std::string> def =
      FormatPgIndexDef(ctx->CatalogView(), idx_oid, colno);
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_get_constraintdef(con_oid [, pretty]) -> TEXT (CATALOG_DEPENDENT)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindPgGetConstraintDef(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_constraintdef expects 1 or 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  if (fc.args.size() == 2) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[1], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalPgGetConstraintDefRow(const BoundScalarFuncExpr& /*sf*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const ExecContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_constraintdef requires ExecContext::catalog");
  }

  const int64_t con_oid = arg_vecs[0].GetInt8(in_idx);
  const std::optional<std::string> def =
      FormatPgConstraintDef(ctx->CatalogView(), con_oid);
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_get_viewdef(view_oid | view_name [, pretty]) -> TEXT (CATALOG_DEPENDENT)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindPgGetViewDef(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_viewdef expects 1 or 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto target_res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!target_res.ok()) {
    return target_res.status();
  }
  std::unique_ptr<BoundExpr> target = std::move(target_res.value());
  const TypeId tid = target->return_type.id;
  if (tid == TypeId::INT4 || tid == TypeId::INT8 || tid == TypeId::SQL_NULL) {
    target = binder_detail::EnsureCast(std::move(target),
                                       LogicalType{TypeId::INT8});
  } else if (tid != TypeId::TEXT) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_viewdef argument 1 must be oid/regclass or text, not "
        "type " +
            target->return_type.Name());
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(target));
  if (fc.args.size() == 2) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[1], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalPgGetViewDefRow(const BoundScalarFuncExpr& /*sf*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }
  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_viewdef requires ExecContext::catalog");
  }

  std::optional<std::string> def;
  if (arg_vecs[0].type().id == TypeId::TEXT) {
    // Parse PostgreSQL `[schema.]view_name` with full quote awareness (leading/
    // trailing whitespace trim, `""` unescaping inside `"..."`, quote-aware `.`
    // splitting, and ASCII case folding for unquoted identifiers).
    auto trim_ws = [](std::string_view sv) {
      while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                             sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
      }
      while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                             sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
      }
      return sv;
    };

    auto parse_ident = [](std::string_view s) -> std::string {
      if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s.remove_prefix(1);
        s.remove_suffix(1);
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
          if (s[i] == '"' && i + 1 < s.size() && s[i + 1] == '"') {
            out.push_back('"');
            ++i;
          } else {
            out.push_back(s[i]);
          }
        }
        return out;
      }
      std::string out;
      out.reserve(s.size());
      for (char ch : s) {
        out.push_back(text_utils::ToLowerAscii(ch));
      }
      return out;
    };

    const std::string_view raw = arg_vecs[0].GetText(in_idx);
    const std::string_view trimmed = trim_ws(raw);
    if (trimmed.empty()) {
      return Status::Error(SqlState::UNDEFINED_TABLE,
                           "relation \"\" does not exist");
    }

    bool in_quotes = false;
    size_t dot_pos = std::string_view::npos;
    for (size_t i = 0; i < trimmed.size(); ++i) {
      if (trimmed[i] == '"') {
        if (in_quotes && i + 1 < trimmed.size() && trimmed[i + 1] == '"') {
          ++i;
        } else {
          in_quotes = !in_quotes;
        }
      } else if (trimmed[i] == '.' && !in_quotes) {
        if (dot_pos != std::string_view::npos) {
          return Status::Errorf(SqlState::UNDEFINED_TABLE,
                                "relation \"{}\" does not exist", raw);
        }
        dot_pos = i;
      }
    }

    std::string schema;
    std::string name;
    if (dot_pos != std::string_view::npos) {
      schema = parse_ident(trim_ws(trimmed.substr(0, dot_pos)));
      name = parse_ident(trim_ws(trimmed.substr(dot_pos + 1)));
    } else {
      name = parse_ident(trimmed);
    }

    const CatalogView cat_view = ctx->CatalogView();
    auto rel_res = cat_view.ResolveRelation(schema, name);
    if (!rel_res.ok()) {
      return rel_res.status();
    }
    if (rel_res.value().kind != ResolvedRelationKind::VIEW ||
        rel_res.value().view == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_TABLE,
                            "relation \"{}\" is not a view or does not exist",
                            raw);
    }
    def = FormatPgViewDef(cat_view, PgViewOid(rel_res.value().view->view_id));
  } else {
    def = FormatPgViewDef(ctx->CatalogView(), arg_vecs[0].GetInt8(in_idx));
  }

  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_partition_ancestors(rel_oid) -> INT8
// -----------------------------------------------------------------------------

Status EvalPgPartitionAncestorsRow(const BoundScalarFuncExpr& /*sf*/,
                                   const std::vector<Vector>& arg_vecs,
                                   size_t in_idx, Vector* dst, size_t out_idx,
                                   const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Tables in RockSQL are non-partitioned; `pg_partition_ancestors` returns
  // the table OID itself, matching non-partitioned PostgreSQL tables.
  dst->SetInt8(out_idx, arg_vecs[0].GetInt8(in_idx));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_relation_is_publishable(rel_oid) -> BOOLEAN (CATALOG_DEPENDENT)
// -----------------------------------------------------------------------------

Status EvalPgRelationIsPublishableRow(const BoundScalarFuncExpr& /*sf*/,
                                      const std::vector<Vector>& arg_vecs,
                                      size_t in_idx, Vector* dst,
                                      size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_relation_is_publishable requires ExecContext::catalog");
  }

  dst->SetBool(out_idx,
               detail::IsPgRelationPublishable(ctx->CatalogView(),
                                               arg_vecs[0].GetInt8(in_idx)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Volatile Session & Backend Control Functions (VOLATILE)
// -----------------------------------------------------------------------------

// Evaluates `RowFn` unconditionally for every row in the chunk (never
// collapsing `all_const` chunks into a single row evaluation) so `VOLATILE`
// side-effectful functions like `pg_sleep` and `pg_cancel_backend` fire once
// per input row.
template <auto RowFn>
Status RunVolatileRowLoop(const BoundScalarFuncExpr& sf,
                          const std::vector<Vector>& arg_vecs,
                          bool /*all_const*/, size_t count, Vector* out,
                          const ExecContext* ctx) {
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(sf, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> BindZeroArgInt4Func(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "() expects 0 arguments, got " +
            std::to_string(fc.args.size()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, {});
}

Result<std::unique_ptr<BoundExpr>> BindUnaryInt4ToBoolFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto pid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT4});
  if (!pid_res.ok()) {
    return pid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(pid_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindUnaryFloat8ToTextFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  const LogicalType target{TypeId::FLOAT8};
  auto arg_res = binder_detail::BindExpr(*fc.args[0], ctx, target);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const bool is_str_lit = (arg->return_type.id == TypeId::TEXT &&
                           binder_detail::IsStringLiteral(*fc.args[0]));
  if (!is_str_lit && !arg->return_type.IsNumeric() &&
      arg->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " argument has incompatible type " +
            arg->return_type.Name());
  }

  arg = binder_detail::EnsureCast(std::move(arg), target);
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Status EvalPgBackendPidRow(const BoundScalarFuncExpr& /*sf*/,
                           const std::vector<Vector>& /*arg_vecs*/,
                           size_t /*in_idx*/, Vector* dst, size_t out_idx,
                           const ExecContext* ctx) {
  const int32_t pid =
      (ctx != nullptr && ctx->services.activity != nullptr)
          ? static_cast<int32_t>(ctx->services.activity->pid())
          : 0;
  dst->SetInt4(out_idx, pid);
  return Status::Ok();
}

Status EvalPgCancelBackendRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t target_pid = arg_vecs[0].GetInt4(in_idx);
  const bool cancelled =
      (target_pid > 0 && ctx != nullptr && ctx->services.session_registry != nullptr)
          ? ctx->services.session_registry->CancelByPid(static_cast<uint32_t>(target_pid))
          : false;
  dst->SetBool(out_idx, cancelled);
  return Status::Ok();
}

Status EvalPgTerminateBackendRow(const BoundScalarFuncExpr& /*sf*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t target_pid = arg_vecs[0].GetInt4(in_idx);
  const bool terminated =
      (target_pid > 0 && ctx != nullptr && ctx->services.session_registry != nullptr)
          ? ctx->services.session_registry->TerminateByPid(
                static_cast<uint32_t>(target_pid))
          : false;
  dst->SetBool(out_idx, terminated);
  return Status::Ok();
}

Status EvalPgSleepRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx != nullptr) {
    if (Status st = ctx->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const double seconds = arg_vecs[0].GetFloat8(in_idx);
  if (std::isnan(seconds) || seconds <= 0.0) {
    dst->SetText(out_idx, "");
    return Status::Ok();
  }
  if (std::isinf(seconds)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot sleep for an infinite amount of time");
  }

  // Cap sleep intervals at 100 years (~3.15e18 ns) and clamp against
  // `time_point::max() - now` so extreme finite inputs like `1e300` can never
  // overflow `duration_cast` or `steady_clock::time_point` arithmetic.
  constexpr double kMaxSleepSeconds = 100.0 * 365.0 * 86400.0;
  const double clamped_secs = std::min(seconds, kMaxSleepSeconds);
  const auto sleep_dur =
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(clamped_secs));

  const auto now = std::chrono::steady_clock::now();
  const auto max_delta = std::chrono::steady_clock::time_point::max() - now;
  const auto wake_at = (sleep_dur >= max_delta)
                           ? std::chrono::steady_clock::time_point::max()
                           : (now + sleep_dur);

  // Zero-polling OS condition-variable wait when wired to `SessionActivity`:
  // wakes instantaneously on `CancelRequest`, `pg_cancel_backend`,
  // `pg_terminate_backend`, server shutdown, or `statement_timeout`.
  if (ctx != nullptr && ctx->services.activity != nullptr) {
    Status st = ctx->services.activity->SleepUntilInterruptible(wake_at);
    if (!st.ok()) {
      return st;
    }
  } else {
    std::this_thread::sleep_until(wake_at);
  }

  dst->SetText(out_idx, "");
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterPgCatalogFunctions(FunctionRegistry& registry) {
  // --- Live Session `search_path` Metadata (CATALOG_DEPENDENT) ---
  registry.RegisterScalar(ScalarFunction{
      .name = "current_schema",
      .explain_name = "current_schema",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindZeroArgTextFunc,
      .eval = &RunScalarRowLoop<&EvalCurrentSchemaRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "current_schemas",
      .explain_name = "current_schemas",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindCurrentSchemas,
      .eval = &RunScalarRowLoop<&EvalCurrentSchemasRow>,
  });

  // --- Session Metadata Constants ---
  registry.RegisterScalar(ScalarFunction{
      .name = "current_database",
      .explain_name = "current_database",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindZeroArgTextFunc,
      .eval = &RunScalarRowLoop<&EvalConstMetadataRow<kDbRockSql>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "version",
      .explain_name = "version",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindZeroArgTextFunc,
      .eval = &RunScalarRowLoop<&EvalConstMetadataRow<kPgVersion>>,
  });

  // --- Pure Catalog Formatters & Compatibility Stubs ---
  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_userbyid",
      .explain_name = "pg_get_userbyid",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryOidFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalPgGetUserByIdRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_table_is_visible",
      .explain_name = "pg_table_is_visible",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindUnaryOidFunc<TypeId::BOOLEAN>,
      .eval = &RunScalarRowLoop<&EvalPgTableIsVisibleRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "format_type",
      .explain_name = "format_type",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindFormatType,
      .eval = &RunScalarRowLoop<&EvalFormatTypeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_expr",
      .explain_name = "pg_get_expr",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindPgGetExpr,
      .eval = &RunScalarRowLoop<&EvalPgGetExprRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_constraintdef",
      .explain_name = "pg_get_constraintdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindPgGetConstraintDef,
      .eval = &RunScalarRowLoop<&EvalPgGetConstraintDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_viewdef",
      .explain_name = "pg_get_viewdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindPgGetViewDef,
      .eval = &RunScalarRowLoop<&EvalPgGetViewDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_partition_ancestors",
      .explain_name = "pg_partition_ancestors",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryOidFunc<TypeId::INT8>,
      .eval = &RunScalarRowLoop<&EvalPgPartitionAncestorsRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_statisticsobjdef_columns",
      .explain_name = "pg_get_statisticsobjdef_columns",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryOidFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalAlwaysNullRow>,
  });

  // --- Live Catalog-Dependent Helpers (Excluded from RBO Constant Folding) ---
  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_indexdef",
      .explain_name = "pg_get_indexdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 3,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindPgGetIndexDef,
      .eval = &RunScalarRowLoop<&EvalPgGetIndexDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_relation_is_publishable",
      .explain_name = "pg_relation_is_publishable",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = &BindUnaryOidFunc<TypeId::BOOLEAN>,
      .eval = &RunScalarRowLoop<&EvalPgRelationIsPublishableRow>,
  });

  // --- Volatile Session & Backend Control Functions ---
  registry.RegisterScalar(ScalarFunction{
      .name = "pg_backend_pid",
      .explain_name = "pg_backend_pid",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindZeroArgInt4Func,
      .eval = &RunScalarRowLoop<&EvalPgBackendPidRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_cancel_backend",
      .explain_name = "pg_cancel_backend",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindUnaryInt4ToBoolFunc,
      .eval = &RunVolatileRowLoop<&EvalPgCancelBackendRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_terminate_backend",
      .explain_name = "pg_terminate_backend",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindUnaryInt4ToBoolFunc,
      .eval = &RunVolatileRowLoop<&EvalPgTerminateBackendRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_sleep",
      .explain_name = "pg_sleep",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindUnaryFloat8ToTextFunc,
      .eval = &RunVolatileRowLoop<&EvalPgSleepRow>,
  });
}

}  // namespace rocksql::function_detail
