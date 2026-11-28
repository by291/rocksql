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
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Session Metadata Constants (`current_schema`, `current_database`, `version`)
// -----------------------------------------------------------------------------

constexpr std::string_view kSchemaPublic = "public";
constexpr std::string_view kDbRockSql = "rocksql";
constexpr std::string_view kPgVersion = "PostgreSQL 16.0 (RockSQL)";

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
// pg_table_is_visible(oid) -> BOOLEAN
// -----------------------------------------------------------------------------

Status EvalPgTableIsVisibleRow(const BoundScalarFuncExpr& /*sf*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetBool(out_idx, true);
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
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t type_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t typmod =
      arg_vecs[1].IsNull(in_idx) ? -1 : arg_vecs[1].GetInt4(in_idx);
  dst->SetText(out_idx, FormatPgTypeName(type_oid, typmod));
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
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, "");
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

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_indexdef requires ExecContext::catalog");
  }

  const int64_t idx_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t colno =
      (arg_vecs.size() >= 2) ? arg_vecs[1].GetInt4(in_idx) : 0;
  const std::optional<std::string> def =
      FormatPgIndexDef(*ctx->catalog, idx_oid, colno);
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// pg_get_constraintdef(con_oid [, pretty]) -> TEXT (NULL stub)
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

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_relation_is_publishable requires ExecContext::catalog");
  }

  dst->SetBool(out_idx,
               detail::IsPgRelationPublishable(*ctx->catalog,
                                               arg_vecs[0].GetInt8(in_idx)));
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterPgCatalogFunctions(FunctionRegistry& registry) {
  // --- Session Metadata Constants ---
  registry.RegisterScalar(ScalarFunction{
      .name = "current_schema",
      .explain_name = "current_schema",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindZeroArgTextFunc,
      .eval = &RunScalarRowLoop<&EvalConstMetadataRow<kSchemaPublic>>,
  });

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
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryOidFunc<TypeId::BOOLEAN>,
      .eval = &RunScalarRowLoop<&EvalPgTableIsVisibleRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "format_type",
      .explain_name = "format_type",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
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
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindPgGetConstraintDef,
      .eval = &RunScalarRowLoop<&EvalAlwaysNullRow>,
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
}

}  // namespace rocksql::function_detail
