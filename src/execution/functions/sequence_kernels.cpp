// =============================================================================
// execution/functions/sequence_kernels.cpp — Built-In Sequence Kernels
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/sql_ident.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/exec_context.hpp"
#include "execution/functions/function_eval_helpers.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "runtime/vector.hpp"
#include "txn/txn.hpp"

namespace rocksql::exec_function_detail {
namespace {

using function_detail::RunScalarRowLoop;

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
                                                const CatalogView& catalog) {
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

Status EvalNextValRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "nextval() requires ExecContext::catalog");
  }
  if (ctx->config.txn != nullptr && ctx->config.txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute nextval() in a read-only transaction");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, ctx->CatalogView());
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const uint32_t seq_id = seq_res.value().seq_id;
  auto val_res = ctx->services.catalog->NextVal(seq_id, ctx->config.txn);
  if (!val_res.ok()) {
    return val_res.status();
  }

  const int64_t val = val_res.value();
  if (ctx->services.seq_state != nullptr) {
    ctx->services.seq_state->last_values[seq_id] = val;
    ctx->services.seq_state->last_val = val;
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

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "currval() requires ExecContext::catalog");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, ctx->CatalogView());
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const SequenceCatalogEntry& seq = seq_res.value();
  if (ctx->services.seq_state != nullptr) {
    const auto it = ctx->services.seq_state->last_values.find(seq.seq_id);
    if (it != ctx->services.seq_state->last_values.end()) {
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

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "setval() requires ExecContext::catalog");
  }
  if (ctx->config.txn != nullptr && ctx->config.txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute setval() in a read-only transaction");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, ctx->CatalogView());
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const uint32_t seq_id = seq_res.value().seq_id;
  const int64_t val = arg_vecs[1].GetInt8(in_idx);
  const bool is_called =
      (arg_vecs.size() == 3) ? arg_vecs[2].GetBool(in_idx) : true;

  Status st =
      ctx->services.catalog->SetVal(seq_id, val, is_called, ctx->config.txn);
  if (!st.ok()) {
    return st;
  }

  if (ctx->services.seq_state != nullptr) {
    ctx->services.seq_state->last_values[seq_id] = val;
    ctx->services.seq_state->last_val = val;
  }

  dst->SetInt8(out_idx, val);
  return Status::Ok();
}

Status EvalLastValRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& /*arg_vecs*/,
                      size_t /*in_idx*/, Vector* dst, size_t out_idx,
                      const ExecContext* ctx) {
  if (ctx == nullptr || ctx->services.seq_state == nullptr ||
      !ctx->services.seq_state->last_val.has_value()) {
    return Status::Error(SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
                         "lastval is not yet defined in this session");
  }

  dst->SetInt8(out_idx, *ctx->services.seq_state->last_val);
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

  if (ctx == nullptr || ctx->services.catalog == nullptr) {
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

  const CatalogView cat_view = ctx->CatalogView();
  auto tbl_res = cat_view.ResolveTable(schema, table_name);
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
       cat_view.ListOwnedSequences(table.table_id)) {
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

void AttachSequenceKernels(FunctionRegistry& registry) {
  registry.AttachScalarKernel("nextval",
                              &RunVolatileSequenceLoop<&EvalNextValRow>);
  registry.AttachScalarKernel("currval",
                              &RunVolatileSequenceLoop<&EvalCurrValRow>);
  registry.AttachScalarKernel("setval",
                              &RunVolatileSequenceLoop<&EvalSetValRow>);
  registry.AttachScalarKernel("lastval",
                              &RunVolatileSequenceLoop<&EvalLastValRow>);
  registry.AttachScalarKernel(
      "pg_get_serial_sequence",
      &RunScalarRowLoop<&EvalPgGetSerialSequenceRow>);
}

}  // namespace rocksql::exec_function_detail
