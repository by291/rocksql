// =============================================================================
// function/builtins/sequence.cpp — Built-In PostgreSQL Sequence Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL sequence functions:
//   - `nextval(regclass | text) -> bigint`
//   - `currval(regclass | text) -> bigint`
//   - `setval(regclass | text, bigint [, boolean]) -> bigint`
//   - `lastval() -> bigint`
//   - `pg_get_serial_sequence(text, text) -> text`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/sql_ident.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "txn/txn.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared Sequence Argument Resolution & Runtime Lookup Helpers
// -----------------------------------------------------------------------------

// Hints `TEXT` for arg 0 (sequence name), `INT8` for arg 1 (setval value), and
// `BOOLEAN` for arg 2 (setval `is_called`).
LogicalType HintSetValArgs(size_t arg_idx, size_t /*total_args*/,
                           const std::vector<BoundArgInfo>& /*bound_so_far*/,
                           const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0) {
    return LogicalType{TypeId::TEXT};
  }
  if (arg_idx == 1) {
    return LogicalType{TypeId::INT8};
  }
  if (arg_idx == 2) {
    return LogicalType{TypeId::BOOLEAN};
  }
  return LogicalType{TypeId::INVALID};
}

// Validates the sequence identifier argument of `nextval`/`currval`/`setval`,
// accepting `TEXT`, `INT8` (including `'seq'::regclass`), `INT4` (widened to
// `INT8`), or untyped `SQL_NULL` (cast to `TEXT`).
Result<BoundArgAction> CheckSeqRefArg(std::string_view func_name,
                                      const BoundArgInfo& arg) {
  const TypeId tid = arg.type.id;
  if (tid == TypeId::TEXT || tid == TypeId::INT8) {
    return BoundArgAction::Keep();
  }
  if (tid == TypeId::INT4) {
    return BoundArgAction::Cast(LogicalType{TypeId::INT8});
  }
  if (tid == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(LogicalType{TypeId::TEXT});
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

Result<FunctionBindResult> ResolveUnarySeqFunc(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto seq_res = CheckSeqRefArg(input.func_name, input.args[0]);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT8},
      .arg_actions = {std::move(seq_res.value())},
  };
}

Result<FunctionBindResult> ResolveSetValFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function setval expects 2 or 3 arguments, got {}",
                          input.args.size());
  }

  auto seq_res = CheckSeqRefArg(input.func_name, input.args[0]);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  auto val_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT8});
  if (!val_res.ok()) {
    return val_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(seq_res.value()));
  actions.push_back(std::move(val_res.value()));

  if (input.args.size() == 3) {
    auto called_res = CheckBoolArg(input.func_name, input.args[2]);
    if (!called_res.ok()) {
      return called_res.status();
    }
    actions.push_back(std::move(called_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT8},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveLastValFunc(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (!input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function lastval() expects 0 arguments, got {}",
                          input.args.size());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT8},
  };
}

Result<FunctionBindResult> ResolvePgGetSerialSequence(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_serial_sequence expects 2 arguments, got {}",
        input.args.size());
  }

  auto tbl_res = CheckTextArg(input.func_name, input.args[0]);
  if (!tbl_res.ok()) {
    return tbl_res.status();
  }

  auto col_res = CheckTextArg(input.func_name, input.args[1]);
  if (!col_res.ok()) {
    return col_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {std::move(tbl_res.value()), std::move(col_res.value())},
  };
}

// Formats a PostgreSQL identifier for `pg_get_serial_sequence` output
// (double-quoting only when required by non-lowercase / special characters).
std::string QuoteIdentIfNeeded(std::string_view ident) {
  bool simple = !ident.empty();
  if (simple) {
    const unsigned char c0 = static_cast<unsigned char>(ident[0]);
    if ((c0 < 'a' || c0 > 'z') && c0 != '_') {
      simple = false;
    }
  }
  for (size_t i = 1; simple && i < ident.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(ident[i]);
    if ((ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') && ch != '_' &&
        ch != '$') {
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
Status RunVolatileSequenceLoop(const LogicalType& return_type,
                               const std::vector<Vector>& arg_vecs,
                               bool /*all_const*/, size_t count, Vector* out,
                               const FunctionContext* ctx) {
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(return_type, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Vectorized Row Evaluators
// -----------------------------------------------------------------------------

Status EvalNextValRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "nextval() requires FunctionContext::catalog");
  }
  if (ctx->txn != nullptr && ctx->txn->is_read_only()) {
    return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                         "cannot execute nextval() in a read-only transaction");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, ctx->CatalogView());
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  const uint32_t seq_id = seq_res.value().seq_id;
  auto val_res = ctx->catalog->NextVal(seq_id, ctx->txn);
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

Status EvalCurrValRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "currval() requires FunctionContext::catalog");
  }

  auto seq_res = ResolveSequenceArg(arg_vecs[0], in_idx, ctx->CatalogView());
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

Status EvalSetValRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      (arg_vecs.size() == 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "setval() requires FunctionContext::catalog");
  }
  if (ctx->txn != nullptr && ctx->txn->is_read_only()) {
    return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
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

  Status st = ctx->catalog->SetVal(seq_id, val, is_called, ctx->txn);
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

Status EvalLastValRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& /*arg_vecs*/,
                      size_t /*in_idx*/, Vector* dst, size_t out_idx,
                      const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->seq_state == nullptr ||
      !ctx->seq_state->last_val.has_value()) {
    return Status::Error(SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
                         "lastval is not yet defined in this session");
  }

  dst->SetInt8(out_idx, *ctx->seq_state->last_val);
  return Status::Ok();
}

Status EvalPgGetSerialSequenceRow(const LogicalType& /*return_type*/,
                                  const std::vector<Vector>& arg_vecs,
                                  size_t in_idx, Vector* dst, size_t out_idx,
                                  const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_get_serial_sequence() requires FunctionContext::catalog");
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

void RegisterSequenceBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "nextval",
      .explain_name = "nextval",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnarySeqFunc,
      .eval = &RunVolatileSequenceLoop<&EvalNextValRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "currval",
      .explain_name = "currval",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveUnarySeqFunc,
      .eval = &RunVolatileSequenceLoop<&EvalCurrValRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "setval",
      .explain_name = "setval",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintSetValArgs,
      .resolve = &ResolveSetValFunc,
      .eval = &RunVolatileSequenceLoop<&EvalSetValRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "lastval",
      .explain_name = "lastval",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .resolve = &ResolveLastValFunc,
      .eval = &RunVolatileSequenceLoop<&EvalLastValRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_serial_sequence",
      .explain_name = "pg_get_serial_sequence",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllText,
      .resolve = &ResolvePgGetSerialSequence,
      .eval = &RunScalarRowLoop<&EvalPgGetSerialSequenceRow>,
  });
}

}  // namespace rocksql::function_detail
