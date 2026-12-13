// =============================================================================
// execution/functions/pg_catalog_kernels.cpp — PostgreSQL Metadata Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/session_activity.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/value.hpp"
#include "execution/functions/function_eval_helpers.hpp"
#include "function/function_registry.hpp"

namespace rocksql::exec_function_detail {
namespace {

using function_detail::EvalAlwaysNullRow;
using function_detail::EvalConstMetadataRow;
using function_detail::RunScalarRowLoop;

constexpr std::string_view kDbRockSql = "rocksql";
constexpr std::string_view kPgVersion = "PostgreSQL 16.0 (RockSQL)";

// Evaluates `RowFn` unconditionally for every row in the chunk (never
// collapsing `all_const` chunks into a single row evaluation) so `VOLATILE`
// side-effectful functions like `pg_sleep` and `pg_cancel_backend` fire once
// per input row.
template <auto RowFn>
Status RunVolatileRowLoop(LogicalType return_type,
                          const std::vector<Vector>& arg_vecs,
                          bool /*all_const*/, size_t count, Vector* out,
                          const ExecContext* ctx) {
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(return_type, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalCurrentSchemaRow(LogicalType /*return_type*/,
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

// Emits a native `ARRAY<TEXT>` (`_text`, PG OID `1009`) containing the active
// effective `search_path` schemas.
Status EvalCurrentSchemasRow(LogicalType /*return_type*/,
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

  std::vector<Value> elems;
  elems.reserve(path.size());
  for (const std::string& schema : path) {
    elems.push_back(Value::MakeText(schema));
  }

  dst->SetValue(out_idx,
                Value::MakeArray(LogicalType::Array(LogicalType{TypeId::TEXT}),
                                 std::move(elems)));
  return Status::Ok();
}

Status EvalPgGetUserByIdRow(LogicalType /*return_type*/,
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

Status EvalPgTableIsVisibleRow(LogicalType /*return_type*/,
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

Status EvalFormatTypeRow(LogicalType /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx, const ExecContext* ctx) {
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

Status EvalPgGetExprRow(LogicalType /*return_type*/,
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

Status EvalPgGetIndexDefRow(LogicalType /*return_type*/,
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

Status EvalPgGetConstraintDefRow(LogicalType /*return_type*/,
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

Status EvalPgGetViewDefRow(LogicalType /*return_type*/,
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

Status EvalPgPartitionAncestorsRow(LogicalType /*return_type*/,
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

Status EvalPgRelationIsPublishableRow(LogicalType /*return_type*/,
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

Status EvalPgBackendPidRow(LogicalType /*return_type*/,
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

Status EvalPgCancelBackendRow(LogicalType /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t target_pid = arg_vecs[0].GetInt4(in_idx);
  const bool cancelled =
      (target_pid > 0 && ctx != nullptr &&
       ctx->services.session_registry != nullptr)
          ? ctx->services.session_registry->CancelByPid(
                static_cast<uint32_t>(target_pid))
          : false;
  dst->SetBool(out_idx, cancelled);
  return Status::Ok();
}

Status EvalPgTerminateBackendRow(LogicalType /*return_type*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t target_pid = arg_vecs[0].GetInt4(in_idx);
  const bool terminated =
      (target_pid > 0 && ctx != nullptr &&
       ctx->services.session_registry != nullptr)
          ? ctx->services.session_registry->TerminateByPid(
                static_cast<uint32_t>(target_pid))
          : false;
  dst->SetBool(out_idx, terminated);
  return Status::Ok();
}

Status EvalPgSleepRow(LogicalType /*return_type*/,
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

Status EvalRocksqlDumpDiagnosticsRow(LogicalType /*return_type*/,
                                     const std::vector<Vector>& arg_vecs,
                                     size_t in_idx, Vector* dst, size_t out_idx,
                                     const ExecContext* /*ctx*/) {
  size_t max_events = 100;
  if (!arg_vecs.empty()) {
    if (arg_vecs[0].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    const int32_t raw_limit = arg_vecs[0].GetInt4(in_idx);
    if (raw_limit <= 0) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "rocksql_dump_diagnostics max_events must be positive (got {})",
          raw_limit);
    }
    max_events = static_cast<size_t>(raw_limit);
  }

  dst->SetText(out_idx, FormatDiagnosticsDump(max_events));
  return Status::Ok();
}

}  // namespace

void AttachPgCatalogKernels(FunctionRegistry& registry) {
  registry.AttachScalarKernel("current_schema",
                              &RunScalarRowLoop<&EvalCurrentSchemaRow>);
  registry.AttachScalarKernel("current_schemas",
                              &RunScalarRowLoop<&EvalCurrentSchemasRow>);
  registry.AttachScalarKernel(
      "current_database",
      &RunScalarRowLoop<&EvalConstMetadataRow<kDbRockSql>>);
  registry.AttachScalarKernel(
      "version", &RunScalarRowLoop<&EvalConstMetadataRow<kPgVersion>>);
  registry.AttachScalarKernel("pg_get_userbyid",
                              &RunScalarRowLoop<&EvalPgGetUserByIdRow>);
  registry.AttachScalarKernel("pg_table_is_visible",
                              &RunScalarRowLoop<&EvalPgTableIsVisibleRow>);
  registry.AttachScalarKernel("format_type",
                              &RunScalarRowLoop<&EvalFormatTypeRow>);
  registry.AttachScalarKernel("pg_get_expr",
                              &RunScalarRowLoop<&EvalPgGetExprRow>);
  registry.AttachScalarKernel("pg_get_constraintdef",
                              &RunScalarRowLoop<&EvalPgGetConstraintDefRow>);
  registry.AttachScalarKernel("pg_get_viewdef",
                              &RunScalarRowLoop<&EvalPgGetViewDefRow>);
  registry.AttachScalarKernel("pg_partition_ancestors",
                              &RunScalarRowLoop<&EvalPgPartitionAncestorsRow>);
  registry.AttachScalarKernel("pg_get_statisticsobjdef_columns",
                              &RunScalarRowLoop<&EvalAlwaysNullRow>);
  registry.AttachScalarKernel("pg_get_indexdef",
                              &RunScalarRowLoop<&EvalPgGetIndexDefRow>);
  registry.AttachScalarKernel(
      "pg_relation_is_publishable",
      &RunScalarRowLoop<&EvalPgRelationIsPublishableRow>);
  registry.AttachScalarKernel("pg_backend_pid",
                              &RunScalarRowLoop<&EvalPgBackendPidRow>);
  registry.AttachScalarKernel("pg_cancel_backend",
                              &RunVolatileRowLoop<&EvalPgCancelBackendRow>);
  registry.AttachScalarKernel("pg_terminate_backend",
                              &RunVolatileRowLoop<&EvalPgTerminateBackendRow>);
  registry.AttachScalarKernel("pg_sleep",
                              &RunVolatileRowLoop<&EvalPgSleepRow>);
  registry.AttachScalarKernel(
      "rocksql_dump_diagnostics",
      &RunVolatileRowLoop<&EvalRocksqlDumpDiagnosticsRow>);
}

}  // namespace rocksql::exec_function_detail
