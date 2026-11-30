// =============================================================================
// function/sequence_functions.cpp — Built-In Sequence Scalar Functions
// =============================================================================
//
// Implements PostgreSQL sequence manipulation & introspection functions:
//   - `nextval(regclass | text) -> bigint` (`VOLATILE`)
//   - `currval(regclass | text) -> bigint` (`VOLATILE`)
//   - `setval(regclass | text, bigint [, boolean]) -> bigint` (`VOLATILE`)
//   - `lastval() -> bigint` (`VOLATILE`)
//   - `pg_get_serial_sequence(text, text) -> text` (`CATALOG_DEPENDENT`)
//
// Critical Vectorized & Transactional Invariants:
//   - All four sequence manipulation functions are `FunctionVolatility::VOLATILE`
//     and evaluate per-row via `RunVolatileSequenceLoop` (never collapsing into
//     `VectorType::CONSTANT`), so multi-row queries like
//     `SELECT nextval('s') FROM generate_series(1, 10)` and `INSERT ... SELECT`
//     invoke `Catalog::NextVal` once per row.
//   - `nextval` and `setval` reject execution inside `READ ONLY` transactions
//     with SQLSTATE `25006` (`READ_ONLY_SQL_TRANSACTION`).
//   - `currval` and `lastval` read per-session `ExecContext::seq_state` and
//     return SQLSTATE `55000` (`OBJECT_NOT_IN_PREREQUISITE_STATE`) when not yet
//     defined in the current session.
//   - All five functions are STRICT (any SQL `NULL` input yields SQL `NULL`
//     without mutating sequence state).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/exec_context.hpp"
#include "execution/vector.hpp"
#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "txn/txn.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Qualified Relation / Sequence Name Parsing & Resolution Helpers
// -----------------------------------------------------------------------------

// Splits an optional `[schema.]name` string argument, trimming ASCII whitespace,
// unquoting PostgreSQL `"..."` identifiers (unescaping `""` -> `"`), and
// folding unquoted ASCII identifiers to lowercase.
bool ParseQualifiedIdentifier(std::string_view raw, std::string* schema_out,
                              std::string* name_out) {
  auto trim = [](std::string_view sv) {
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

  auto parse_segment = [](std::string_view seg) -> std::string {
    if (seg.size() >= 2 && seg.front() == '"' && seg.back() == '"') {
      seg.remove_prefix(1);
      seg.remove_suffix(1);
      std::string out;
      out.reserve(seg.size());
      for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '"' && i + 1 < seg.size() && seg[i + 1] == '"') {
          out.push_back('"');
          ++i;
        } else {
          out.push_back(seg[i]);
        }
      }
      return out;
    }

    std::string out;
    out.reserve(seg.size());
    for (char ch : seg) {
      out.push_back((ch >= 'A' && ch <= 'Z')
                        ? static_cast<char>(ch - 'A' + 'a')
                        : ch);
    }
    return out;
  };

  raw = trim(raw);
  if (raw.empty()) {
    return false;
  }

  bool in_quotes = false;
  size_t dot_pos = std::string_view::npos;
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '"') {
      if (in_quotes && i + 1 < raw.size() && raw[i + 1] == '"') {
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (raw[i] == '.' && !in_quotes) {
      if (dot_pos != std::string_view::npos) {
        return false;
      }
      dot_pos = i;
    }
  }

  if (dot_pos == std::string_view::npos) {
    // Leave `schema_out` empty so callers resolve unqualified identifiers
    // through `Catalog::ResolveSequence` / `Catalog::ResolveTable` using the
    // active `ScopedSearchPath`.
    schema_out->clear();
    *name_out = parse_segment(raw);
  } else {
    *schema_out = parse_segment(trim(raw.substr(0, dot_pos)));
    *name_out = parse_segment(trim(raw.substr(dot_pos + 1)));
  }

  return !name_out->empty();
}

// Formats a PostgreSQL identifier for `pg_get_serial_sequence` output
// (double-quoting only when required by non-lowercase / special characters).
std::string QuoteIdentIfNeeded(std::string_view ident) {
  bool simple = !ident.empty();
  if (simple) {
    const unsigned char c0 = static_cast<unsigned char>(ident[0]);
    if (!((c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
      simple = false;
    }
  }
  for (size_t i = 1; simple && i < ident.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(ident[i]);
    if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' ||
          ch == '$')) {
      simple = false;
    }
  }
  if (simple) {
    return std::string(ident);
  }

  std::string out;
  out.reserve(ident.size() + 2);
  out.push_back('"');
  for (char ch : ident) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  out.push_back('"');
  return out;
}

// Resolves the first argument of `nextval`/`currval`/`setval` (either `TEXT`
// sequence name or `INT8` `::regclass` OID) against `Catalog`.
Result<SequenceCatalogEntry> ResolveSequenceArg(const Vector& arg_vec,
                                                size_t in_idx,
                                                const Catalog& catalog) {
  if (arg_vec.type().id == TypeId::INT8) {
    const int64_t oid = arg_vec.GetInt8(in_idx);
    auto seq_id_opt = DecodePgSequenceOid(oid);
    if (!seq_id_opt.has_value()) {
      return Status::Errorf(SqlState::UNDEFINED_TABLE,
                            "relation \"{}\" does not exist", oid);
    }
    return catalog.GetSequenceById(*seq_id_opt);
  }

  const std::string_view raw_name = arg_vec.GetText(in_idx);
  std::string schema;
  std::string seq_name;
  if (!ParseQualifiedIdentifier(raw_name, &schema, &seq_name)) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "relation \"{}\" does not exist", raw_name);
  }
  return catalog.ResolveSequence(schema, seq_name);
}

// Evaluates `RowFn` unconditionally once per row into a `FLAT` output vector
// (never collapsing `all_const` chunks) so `VOLATILE` sequence calls execute
// strictly once per input row.
template <auto RowFn>
Status RunVolatileSequenceLoop(const BoundScalarFuncExpr& sf,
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

// -----------------------------------------------------------------------------
// Bind Helpers
// -----------------------------------------------------------------------------

// Binds the sequence identifier argument of `nextval`/`currval`/`setval`,
// accepting `TEXT`, `INT8` (including `'seq'::regclass`), `INT4` (widened to
// `INT8`), or untyped `SQL_NULL` (cast to `TEXT`).
Result<std::unique_ptr<BoundExpr>> BindSeqRefArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto arg_res =
      binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::TEXT});
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const TypeId tid = arg->return_type.id;
  if (tid == TypeId::TEXT || tid == TypeId::INT8) {
    return arg;
  }
  if (tid == TypeId::INT4) {
    return binder_detail::EnsureCast(std::move(arg), LogicalType{TypeId::INT8});
  }
  if (tid == TypeId::SQL_NULL) {
    return binder_detail::EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg->return_type.Name());
}

Result<std::unique_ptr<BoundExpr>> BindUnarySeqFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          fc.func_name, fc.args.size());
  }

  auto seq_res = BindSeqRefArg(fc.func_name, *fc.args[0], ctx);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(seq_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT8}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindSetValFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function setval expects 2 or 3 arguments, got {}",
                          fc.args.size());
  }

  auto seq_res = BindSeqRefArg(fc.func_name, *fc.args[0], ctx);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  auto val_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT8});
  if (!val_res.ok()) {
    return val_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  args.push_back(std::move(seq_res.value()));
  args.push_back(std::move(val_res.value()));

  if (fc.args.size() == 3) {
    auto called_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!called_res.ok()) {
      return called_res.status();
    }
    args.push_back(std::move(called_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT8}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindLastValFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function lastval() expects 0 arguments, got {}",
                          fc.args.size());
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT8}, {});
}

Result<std::unique_ptr<BoundExpr>> BindPgGetSerialSequenceFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_serial_sequence expects 2 arguments, got {}",
        fc.args.size());
  }

  auto tbl_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!tbl_res.ok()) {
    return tbl_res.status();
  }
  auto col_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!col_res.ok()) {
    return col_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(tbl_res.value()));
  args.push_back(std::move(col_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

// -----------------------------------------------------------------------------
// Row Evaluators
// -----------------------------------------------------------------------------

Status EvalNextValRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "nextval() requires ExecContext::catalog");
  }
  if (ctx->txn != nullptr && ctx->txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute nextval() in a read-only transaction");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, *ctx->catalog);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const uint32_t seq_id = seq_res.value().seq_id;
  auto val_res = ctx->catalog->NextVal(seq_id);
  if (!val_res.ok()) {
    return val_res.status();
  }

  const int64_t val = val_res.value();
  if (ctx->seq_state != nullptr) {
    ctx->seq_state->last_values[seq_id] = val;
    ctx->seq_state->last_val = val;
  }

  dst->SetInt8(out_idx, val);
  return Status::Ok();
}

Status EvalCurrValRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "currval() requires ExecContext::catalog");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, *ctx->catalog);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const SequenceCatalogEntry& seq = seq_res.value();
  if (ctx->seq_state != nullptr) {
    const auto it = ctx->seq_state->last_values.find(seq.seq_id);
    if (it != ctx->seq_state->last_values.end()) {
      dst->SetInt8(out_idx, it->second);
      return Status::Ok();
    }
  }

  return Status::Errorf(
      SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
      "currval of sequence \"{}\" is not yet defined in this session",
      seq.seq_name);
}

Status EvalSetValRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      (arg_vecs.size() == 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "setval() requires ExecContext::catalog");
  }
  if (ctx->txn != nullptr && ctx->txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute setval() in a read-only transaction");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, *ctx->catalog);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const uint32_t seq_id = seq_res.value().seq_id;
  const int64_t val = arg_vecs[1].GetInt8(in_idx);
  const bool is_called =
      (arg_vecs.size() == 3) ? arg_vecs[2].GetBool(in_idx) : true;

  Status st = ctx->catalog->SetVal(seq_id, val, is_called);
  if (!st.ok()) {
    return st;
  }

  if (ctx->seq_state != nullptr) {
    ctx->seq_state->last_values[seq_id] = val;
    ctx->seq_state->last_val = val;
  }

  dst->SetInt8(out_idx, val);
  return Status::Ok();
}

Status EvalLastValRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& /*arg_vecs*/,
                      size_t /*in_idx*/, Vector* dst, size_t out_idx,
                      const ExecContext* ctx) {
  if (ctx == nullptr || ctx->seq_state == nullptr ||
      !ctx->seq_state->last_val.has_value()) {
    return Status::Error(SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
                         "lastval is not yet defined in this session");
  }

  dst->SetInt8(out_idx, *ctx->seq_state->last_val);
  return Status::Ok();
}

Status EvalPgGetSerialSequenceRow(const BoundScalarFuncExpr& /*sf*/,
                                  const std::vector<Vector>& arg_vecs,
                                  size_t in_idx, Vector* dst, size_t out_idx,
                                  const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_get_serial_sequence() requires ExecContext::catalog");
  }

  std::string schema;
  std::string table_name;
  if (!ParseQualifiedIdentifier(arg_vecs[0].GetText(in_idx), &schema,
                                &table_name)) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "relation \"{}\" does not exist",
                          arg_vecs[0].GetText(in_idx));
  }

  auto tbl_res = ctx->catalog->ResolveTable(schema, table_name);
  if (!tbl_res.ok()) {
    return tbl_res.status();
  }
  const TableCatalogEntry& table = *tbl_res.value();

  // PostgreSQL `pg_get_serial_sequence` takes the exact column name in arg 2
  // (without identifier quoting) and returns `NULL` if no owned sequence is
  // attached to that column.
  const std::string_view col_name = arg_vecs[1].GetText(in_idx);
  const auto col_idx_opt = table.FindColumnIndex(col_name);
  if (!col_idx_opt.has_value() ||
      (table.has_hidden_rowid &&
       table.columns[*col_idx_opt].name == Catalog::kHiddenRowIdColumnName)) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          col_name, table.table_name);
  }
  const uint32_t target_col_id = table.columns[*col_idx_opt].col_id;

  for (const SequenceCatalogEntry& seq :
       ctx->catalog->ListOwnedSequences(table.table_id)) {
    if (seq.owned_by_col_id == target_col_id) {
      std::string qualified = QuoteIdentIfNeeded(seq.schema_name) + "." +
                              QuoteIdentIfNeeded(seq.seq_name);
      dst->SetText(out_idx, qualified);
      return Status::Ok();
    }
  }

  dst->SetNull(out_idx);
  return Status::Ok();
}

}  // namespace

void RegisterSequenceFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "nextval",
      .explain_name = "nextval",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = BindUnarySeqFunc,
      .eval = RunVolatileSequenceLoop<EvalNextValRow>,
      .is_internal = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "currval",
      .explain_name = "currval",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = BindUnarySeqFunc,
      .eval = RunVolatileSequenceLoop<EvalCurrValRow>,
      .is_internal = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "setval",
      .explain_name = "setval",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = BindSetValFunc,
      .eval = RunVolatileSequenceLoop<EvalSetValRow>,
      .is_internal = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "lastval",
      .explain_name = "lastval",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = BindLastValFunc,
      .eval = RunVolatileSequenceLoop<EvalLastValRow>,
      .is_internal = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_serial_sequence",
      .explain_name = "pg_get_serial_sequence",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .bind = BindPgGetSerialSequenceFunc,
      .eval = RunScalarRowLoop<EvalPgGetSerialSequenceRow>,
      .is_internal = false,
  });
}

}  // namespace rocksql::function_detail
