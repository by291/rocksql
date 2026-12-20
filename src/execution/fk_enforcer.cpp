// =============================================================================
// execution/fk_enforcer.cpp — Runtime Foreign Key Enforcement & Cascade Engine
// =============================================================================

#include "execution/fk_enforcer.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/cagg_dirty_hook.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Internal Schema, Token & Value Comparison Helpers
// =============================================================================

size_t UserColCount(const TableCatalogEntry& tbl) noexcept {
  return (tbl.has_hidden_rowid && !tbl.columns.empty())
             ? (tbl.columns.size() - 1)
             : tbl.columns.size();
}

// Encodes a unique token `(table_id, pk_key)` for global delete deduplication
// and cycle termination.
std::string MakeRowToken(uint32_t table_id, std::string_view pk_key) {
  std::string tok;
  tok.reserve(sizeof(uint32_t) + pk_key.size());
  tok.push_back(static_cast<char>((table_id >> 24) & 0xFF));
  tok.push_back(static_cast<char>((table_id >> 16) & 0xFF));
  tok.push_back(static_cast<char>((table_id >> 8) & 0xFF));
  tok.push_back(static_cast<char>(table_id & 0xFF));
  tok.append(pk_key.data(), pk_key.size());
  return tok;
}

uint64_t EstimateValueVecBytes(const std::vector<Value>& vals) noexcept {
  uint64_t bytes = static_cast<uint64_t>(vals.capacity()) * sizeof(Value);
  for (const Value& v : vals) {
    const uint64_t vb = EstimateValueMemoryBytes(v);
    if (vb > sizeof(Value)) {
      bytes += vb - sizeof(Value);
    }
  }
  return bytes;
}

uint64_t EstimateStringBytes(const std::string& s) noexcept {
  return static_cast<uint64_t>(sizeof(std::string) + s.capacity());
}

uint64_t EstimateHashTokenBytes(std::string_view tok) noexcept {
  // Accounts `std::string` heap payload + `std::unordered_set` node links.
  return static_cast<uint64_t>(sizeof(std::string) + tok.size() + 32u);
}

uint64_t EstimateU32VecBytes(const std::vector<uint32_t>& v) noexcept {
  return static_cast<uint64_t>(v.capacity()) * sizeof(uint32_t);
}

// Evaluates a physical expression on a single-row `DataChunk`.
Result<Value> EvalOneRow(const PhysicalExpr& expr,
                         std::span<const LogicalType> schema_types,
                         std::span<const Value> row_vals,
                         const ExecContext* exec_ctx) {
  DataChunk chunk;
  chunk.Initialize(schema_types, /*capacity=*/1);
  for (size_t c = 0; c < schema_types.size(); ++c) {
    chunk.data(c).SetValue(0, row_vals[c]);
  }
  chunk.SetCardinality(1);

  Vector out(expr.return_type, /*capacity=*/1);
  if (Status st = ExpressionExecutor::Evaluate(expr, chunk, &out, exec_ctx);
      !st.ok()) {
    return st;
  }
  Value val = out.GetValue(0);
  if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
    val = Value::Null(expr.return_type);
  }
  return val;
}

// Compares two same-type SQL values for equality using canonical MemComparable
// encoding (treats NULL == NULL as false unless both checked separately).
bool SameTypeNonNullEqual(const Value& a, const Value& b) {
  if (a.IsNull() || b.IsNull()) {
    return false;
  }
  std::string enc_a;
  std::string enc_b;
  KeyCodec::EncodeValueAsc(a, &enc_a);
  KeyCodec::EncodeValueAsc(b, &enc_b);
  return enc_a == enc_b;
}

// Returns true iff two same-type values (possibly NULL) are distinct (used to
// decide whether a parent UPDATE actually modified a referenced key column).
bool SameTypeDistinct(const Value& a, const Value& b) {
  if (a.IsNull() && b.IsNull()) {
    return false;
  }
  if (a.IsNull() != b.IsNull()) {
    return true;
  }
  return !SameTypeNonNullEqual(a, b);
}

// Encodes an `IndexCatalogEntry`'s key value with `is_desc` respected.
void AppendIndexValue(const Value& val, bool is_desc, std::string* out) {
  if (is_desc) {
    KeyCodec::EncodeValueDesc(val, out);
  } else {
    KeyCodec::EncodeValueAsc(val, out);
  }
}

// Extracts the vector of parent key column values for `fk.ref_col_ids`.
Result<std::vector<Value>> ExtractColsById(const TableCatalogEntry& tbl,
                                           std::span<const uint32_t> col_ids,
                                           std::span<const Value> row) {
  std::vector<Value> vals;
  vals.reserve(col_ids.size());
  for (uint32_t cid : col_ids) {
    const auto idx = tbl.FindColumnIndexById(cid);
    if (!idx.has_value() || *idx >= row.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FkEnforcer: column ID missing in table metadata");
    }
    vals.push_back(row[*idx]);
  }
  return vals;
}

// Returns true iff any value in `vals` is SQL NULL.
bool AnyNull(std::span<const Value> vals) noexcept {
  for (const Value& v : vals) {
    if (v.IsNull()) {
      return true;
    }
  }
  return false;
}

// Checks whether a child row's `fk.col_ids` values match the pre-converted
// `expected_child_vals` (all non-NULL, already converted to child column types).
bool ChildRowMatchesConvertedKey(const TableCatalogEntry& child_table,
                                 const ForeignKeyConstraintDef& fk,
                                 std::span<const Value> child_row,
                                 std::span<const Value> expected_child_vals) {
  for (size_t i = 0; i < fk.col_ids.size(); ++i) {
    const auto cidx = child_table.FindColumnIndexById(fk.col_ids[i]);
    if (!cidx.has_value()) {
      return false;
    }
    if (!SameTypeNonNullEqual(child_row[*cidx], expected_child_vals[i])) {
      return false;
    }
  }
  return true;
}

// Validates all pre-lowered `CHECK` constraints on `table` for a single full row.
Status ValidateChildChecks(
    const TableCatalogEntry& table, std::span<const Value> full_row,
    const std::shared_ptr<const PhysicalFkCascadeExprMap>& fk_cascade_exprs,
    const ExecContext* exec_ctx) {
  if (table.check_constraints.empty()) {
    return Status::Ok();
  }

  if (fk_cascade_exprs == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "FkEnforcer: missing pre-bound CHECK expressions for child relation "
        "\"{}\"",
        table.table_name);
  }
  const auto it = fk_cascade_exprs->find(table.table_id);
  if (it == fk_cascade_exprs->end() ||
      it->second.check_constraints.size() != table.check_constraints.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "FkEnforcer: incomplete pre-bound CHECK expressions for child relation "
        "\"{}\"",
        table.table_name);
  }

  const size_t user_cnt = UserColCount(table);
  std::vector<LogicalType> user_types;
  user_types.reserve(user_cnt);
  for (size_t c = 0; c < user_cnt; ++c) {
    user_types.push_back(table.columns[c].type);
  }

  const std::span<const Value> user_row(full_row.data(), user_cnt);
  for (const PhysicalCheckConstraint& chk : it->second.check_constraints) {
    auto eval_res = EvalOneRow(*chk.expr, user_types, user_row, exec_ctx);
    if (!eval_res.ok()) {
      return eval_res.status();
    }
    if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
      return Status::Errorf(
          SqlState::CHECK_VIOLATION,
          "new row for relation \"{}\" violates check constraint \"{}\"",
          table.table_name, chk.name);
    }
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// FkEnforcer::TryConvertForFkLookup
// =============================================================================

Result<std::optional<Value>> FkEnforcer::TryConvertForFkLookup(
    const Value& src_val, const LogicalType& target_type,
    const ExecContext* exec_ctx) {
  if (src_val.IsNull()) {
    return std::optional<Value>(Value::Null(target_type));
  }
  if (src_val.Type() == target_type) {
    return std::optional<Value>(src_val);
  }

  const LogicalType sup = CommonSuperType(src_val.Type(), target_type);
  if (sup.id == TypeId::INVALID) {
    return std::optional<Value>(std::nullopt);
  }

  // Step 1: Cast `src_val -> target_type`. Overflow or parse failure means no
  // value of `target_type` can equal `src_val`.
  PhysicalCastExpr to_target(std::make_unique<PhysicalConstantExpr>(src_val),
                             target_type);
  auto cast_res = EvalOneRow(to_target, {}, {}, exec_ctx);
  if (!cast_res.ok()) {
    return std::optional<Value>(std::nullopt);
  }
  const Value converted = std::move(cast_res).value();

  // Step 2: Verify exact equality `src_val = converted` in `sup` so lossy
  // conversions (e.g. `1.5 -> 1`, `2026-11-30 12:34:56 -> 2026-11-30`) never
  // falsely match.
  std::unique_ptr<PhysicalExpr> lhs =
      std::make_unique<PhysicalConstantExpr>(src_val);
  if (src_val.Type() != sup) {
    lhs = std::make_unique<PhysicalCastExpr>(std::move(lhs), sup);
  }
  std::unique_ptr<PhysicalExpr> rhs =
      std::make_unique<PhysicalConstantExpr>(converted);
  if (converted.Type() != sup) {
    rhs = std::make_unique<PhysicalCastExpr>(std::move(rhs), sup);
  }

  PhysicalBinaryExpr eq_expr(BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
                             std::move(lhs), std::move(rhs));
  auto eq_res = EvalOneRow(eq_expr, {}, {}, exec_ctx);
  if (!eq_res.ok() || eq_res.value().IsNull() || !eq_res.value().GetBool()) {
    return std::optional<Value>(std::nullopt);
  }

  return std::optional<Value>(converted);
}

// =============================================================================
// Construction & Event Recording
// =============================================================================

FkEnforcer::FkEnforcer(
    Transaction* txn, Catalog* catalog, const ExecContext* exec_ctx,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs)
    : txn_(txn),
      catalog_(catalog),
      exec_ctx_(exec_ctx),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                /*is_spillable=*/false)),
      child_checks_res_(&tracker_),
      parent_events_res_(&tracker_),
      deferred_no_action_res_(&tracker_),
      deleted_tokens_res_(&tracker_) {}

FkEnforcer::~FkEnforcer() noexcept {
  ResetTrackedState();
}

void FkEnforcer::ResetTrackedState() noexcept {
  std::vector<ChildCheckItem>().swap(child_checks_);
  std::vector<ParentEvent>().swap(parent_events_);
  std::vector<NoActionCheckItem>().swap(deferred_no_action_);
  deleted_row_tokens_.clear();
  child_checks_res_.Reset();
  parent_events_res_.Reset();
  deferred_no_action_res_.Reset();
  deleted_tokens_res_.Reset();
}

Status FkEnforcer::RecordChildRow(
    std::shared_ptr<const TableCatalogEntry> child_table,
    std::vector<Value> row_values) {
  if (child_table == nullptr || child_table->foreign_keys.empty()) {
    return Status::Ok();
  }
  std::vector<Value> pk_vals;
  std::string pk_key =
      detail::EncodePkFromRowValues(*child_table, row_values, &pk_vals);
  const uint64_t item_bytes = sizeof(ChildCheckItem) + pk_key.capacity() +
                              EstimateValueVecBytes(row_values);
  if (Status st = child_checks_res_.TryAdd(item_bytes); !st.ok()) {
    return st;
  }
  child_checks_.push_back(ChildCheckItem{
      std::move(child_table), std::move(pk_key), std::move(row_values)});
  return Status::Ok();
}

Status FkEnforcer::RecordParentDelete(
    std::shared_ptr<const TableCatalogEntry> parent_table,
    std::vector<Value> old_row_values) {
  if (parent_table == nullptr) {
    return Status::Ok();
  }
  std::vector<Value> pk_vals;
  const std::string pk_key =
      detail::EncodePkFromRowValues(*parent_table, old_row_values, &pk_vals);
  std::string token = MakeRowToken(parent_table->table_id, pk_key);
  const uint64_t tok_bytes =
      deleted_row_tokens_.contains(token) ? 0u : EstimateHashTokenBytes(token);
  const uint64_t ev_bytes =
      sizeof(ParentEvent) + EstimateValueVecBytes(old_row_values);
  if (tok_bytes > 0u) {
    if (Status st = deleted_tokens_res_.TryAdd(tok_bytes); !st.ok()) {
      return st;
    }
  }
  if (Status st = parent_events_res_.TryAdd(ev_bytes); !st.ok()) {
    deleted_tokens_res_.Release(tok_bytes);
    return st;
  }

  deleted_row_tokens_.insert(std::move(token));
  parent_events_.push_back(ParentEvent{/*is_delete=*/true,
                                       std::move(parent_table),
                                       std::move(old_row_values),
                                       {}});
  return Status::Ok();
}

Status FkEnforcer::RecordParentUpdate(
    std::shared_ptr<const TableCatalogEntry> parent_table,
    std::vector<Value> old_row_values, std::vector<Value> new_row_values) {
  if (parent_table == nullptr) {
    return Status::Ok();
  }
  const uint64_t ev_bytes = sizeof(ParentEvent) +
                            EstimateValueVecBytes(old_row_values) +
                            EstimateValueVecBytes(new_row_values);
  if (Status st = parent_events_res_.TryAdd(ev_bytes); !st.ok()) {
    return st;
  }
  parent_events_.push_back(
      ParentEvent{/*is_delete=*/false, std::move(parent_table),
                  std::move(old_row_values), std::move(new_row_values)});
  return Status::Ok();
}

// =============================================================================
// Parent & Child Lookup Helpers
// =============================================================================

Result<std::optional<std::string>>
FkEnforcer::FindParentRowPkIncludingStatement(
    const TableCatalogEntry& parent_table,
    const std::vector<uint32_t>& ref_col_ids,
    const std::vector<Value>& probe_vals) {
  const size_t n = ref_col_ids.size();
  std::unordered_map<uint32_t, Value> val_by_col_id;
  val_by_col_id.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    val_by_col_id.emplace(ref_col_ids[i], probe_vals[i]);
  }

  // Helper reading a key with statement writes first, and under `READ COMMITTED`
  // consulting `GetLatestCommittedRow` when no local write exists so retries
  // after concurrent parent UNIQUE-key updates observe freshly committed rows.
  auto read_for_parent_lookup =
      [&](const std::string& key) -> Result<std::optional<std::string>> {
    auto has_stmt = txn_->HasPendingStatementWrite(key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_stmt.value() || has_local.value() ||
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      return txn_->GetIncludingStatement(key);
    }
    auto latest = txn_->GetLatestCommittedRow(key);
    if (!latest.ok()) {
      return latest.status();
    }
    if (!latest.value().exists || latest.value().is_tombstone) {
      return std::optional<std::string>(std::nullopt);
    }
    return std::optional<std::string>(std::move(latest.value().value));
  };

  // Fast path 1: parent explicit PRIMARY KEY matches `ref_col_ids` set.
  if (!parent_table.has_hidden_rowid &&
      parent_table.pk_col_indices.size() == n) {
    bool matches_pk = true;
    std::vector<Value> pk_probe;
    pk_probe.reserve(n);
    for (uint32_t pk_idx : parent_table.pk_col_indices) {
      auto it = val_by_col_id.find(parent_table.columns[pk_idx].col_id);
      if (it == val_by_col_id.end()) {
        matches_pk = false;
        break;
      }
      pk_probe.push_back(it->second);
    }
    if (matches_pk) {
      const uint32_t psid = parent_table.effective_storage_id();
      txn_->RecordStorageTableMapping(psid, parent_table.table_id);
      std::string pk_key = KeyCodec::EncodeTableLogicalKey(psid, pk_probe);
      auto get_res = read_for_parent_lookup(pk_key);
      if (!get_res.ok()) {
        return get_res.status();
      }
      if (get_res.value().has_value()) {
        return std::optional<std::string>(std::move(pk_key));
      }
      return std::optional<std::string>(std::nullopt);
    }
  }

  // Fast path 2: parent UNIQUE index matches `ref_col_ids` set (all probe
  // values are guaranteed non-NULL under `MATCH SIMPLE`).
  for (const IndexCatalogEntry& idx : parent_table.indexes) {
    if (!idx.IsPlainBtree() || !idx.is_unique || idx.key_columns.size() != n) {
      continue;
    }
    if (idx.created_commit_ts > 0 && idx.created_commit_ts > txn_->read_ts()) {
      continue;
    }

    bool matches_idx = true;
    std::vector<Value> idx_vals;
    std::vector<bool> is_desc;
    std::vector<LogicalType> idx_types;
    idx_vals.reserve(n);
    is_desc.reserve(n);
    idx_types.reserve(n);
    for (const IndexColumnDef& kc : idx.key_columns) {
      auto it = val_by_col_id.find(parent_table.columns[kc.col_idx].col_id);
      if (it == val_by_col_id.end()) {
        matches_idx = false;
        break;
      }
      idx_vals.push_back(it->second);
      is_desc.push_back(kc.is_desc);
      idx_types.push_back(parent_table.columns[kc.col_idx].type);
    }
    if (!matches_idx) {
      continue;
    }

    const uint32_t psid = parent_table.effective_storage_id();
    txn_->RecordStorageTableMapping(psid, parent_table.table_id);
    bool has_null = false;
    const std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
        psid, idx.index_id, idx_vals, is_desc, {}, &has_null);
    auto get_res = read_for_parent_lookup(idx_key);
    if (!get_res.ok()) {
      return get_res.status();
    }
    if (!get_res.value().has_value()) {
      return std::optional<std::string>(std::nullopt);
    }

    std::vector<LogicalType> pk_types;
    pk_types.reserve(parent_table.pk_col_indices.size());
    for (uint32_t pk_idx : parent_table.pk_col_indices) {
      pk_types.push_back(parent_table.columns[pk_idx].type);
    }
    auto dec_idx = KeyCodec::DecodeIndexEntry(idx_key, *get_res.value(),
                                              /*is_unique=*/true, idx_types,
                                              is_desc, pk_types);
    if (!dec_idx.ok()) {
      return dec_idx.status();
    }
    return std::optional<std::string>(
        KeyCodec::EncodeTableLogicalKey(psid, dec_idx.value().pk_vals));
  }

  // Fallback scan over parent table prefix (only reached when the covering
  // UNIQUE index was created after `read_ts_`). Streams in O(1) RAM and stops
  // immediately upon the first matching parent row.
  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(parent_table, &full_types, &all_indices);

  const uint32_t psid = parent_table.effective_storage_id();
  txn_->RecordStorageTableMapping(psid, parent_table.table_id);
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  std::optional<std::string> matched_parent_key;
  uint64_t scanned_rows = 0;
  Status scan_st = txn_->ForEachPrefixIncludingLatest(
      KeyCodec::EncodeTablePrefix(psid),
      [&](const Transaction::LatestMergedEntryView& entry) -> Result<bool> {
        if (exec_ctx_ != nullptr && (++scanned_rows & 255u) == 0u) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        if (entry.from_post_snapshot_commit &&
            txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
          return true;
        }
        Result<std::vector<Value>> dec = Status::Ok();
        if (entry.from_post_snapshot_commit) {
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(entry.commit_ts, txn_->read_ts()), kOlapScanReadOptions);
          dec = DecodeTableRow(parent_table, entry.value, full_types,
                               all_indices, &snap_resolver);
        } else {
          TxnToastResolver txn_resolver(txn_, /*include_statement=*/true,
                                        kOlapScanReadOptions);
          dec = DecodeTableRow(parent_table, entry.value, full_types,
                               all_indices, &txn_resolver);
        }
        if (!dec.ok()) {
          return dec.status();
        }
        bool eq = true;
        for (size_t i = 0; i < n; ++i) {
          const auto pidx = parent_table.FindColumnIndexById(ref_col_ids[i]);
          if (!SameTypeNonNullEqual(dec.value()[*pidx], probe_vals[i])) {
            eq = false;
            break;
          }
        }
        if (eq) {
          matched_parent_key.emplace(entry.logical_key);
          return false;  // Stop immediately on first match.
        }
        return true;
      },
      kOlapScanReadOptions, activity);
  if (!scan_st.ok()) {
    return scan_st;
  }
  return matched_parent_key;
}

Result<std::vector<FkEnforcer::MatchedChildRow>>
FkEnforcer::FindMatchingChildRows(const TableCatalogEntry& child_table,
                                  const ForeignKeyConstraintDef& fk,
                                  const std::vector<Value>& parent_key_vals,
                                  TrackedReservation* match_res) {
  if (child_table.IsTieredCold()) {
    return FindMatchingColdChildRows(child_table, fk, parent_key_vals,
                                     match_res);
  }
  std::vector<MatchedChildRow> matches;
  if (AnyNull(parent_key_vals)) {
    // `MATCH SIMPLE`: a parent key containing NULL can never be matched by any
    // child row.
    return matches;
  }

  // Losslessly convert `parent_key_vals` into `child_table`'s FK column types.
  // If any conversion fails (e.g., INT8 > INT4_MAX or fractional FLOAT8 -> INT4),
  // zero child rows can possibly match.
  std::vector<Value> expected_child_vals;
  expected_child_vals.reserve(fk.col_ids.size());
  std::unordered_map<uint32_t, Value> child_val_by_col_id;
  for (size_t i = 0; i < fk.col_ids.size(); ++i) {
    const auto cidx = child_table.FindColumnIndexById(fk.col_ids[i]);
    if (!cidx.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FkEnforcer: child FK col_id missing");
    }
    auto conv_res = TryConvertForFkLookup(
        parent_key_vals[i], child_table.columns[*cidx].type, exec_ctx_);
    if (!conv_res.ok()) {
      return conv_res.status();
    }
    if (!conv_res.value().has_value()) {
      return matches;
    }
    child_val_by_col_id.emplace(fk.col_ids[i], *conv_res.value());
    expected_child_vals.push_back(*conv_res.value());
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(child_table, &full_types, &all_indices);

  std::vector<LogicalType> pk_types;
  pk_types.reserve(child_table.pk_col_indices.size());
  for (uint32_t pk_idx : child_table.pk_col_indices) {
    pk_types.push_back(child_table.columns[pk_idx].type);
  }

  // Try index-assisted lookup if `child_table` has a visible index whose
  // leading columns belong to `fk.col_ids`.
  const IndexCatalogEntry* best_idx = nullptr;
  size_t best_prefix_len = 0;
  for (const IndexCatalogEntry& idx : child_table.indexes) {
    if (!idx.IsPlainBtree() || (idx.created_commit_ts > 0 &&
                                idx.created_commit_ts > txn_->read_ts())) {
      continue;
    }
    size_t matched_len = 0;
    for (const IndexColumnDef& kc : idx.key_columns) {
      if (child_val_by_col_id.contains(
              child_table.columns[kc.col_idx].col_id)) {
        ++matched_len;
      } else {
        break;
      }
    }
    if (matched_len > best_prefix_len) {
      best_prefix_len = matched_len;
      best_idx = &idx;
    }
  }

  if (best_idx != nullptr && best_prefix_len > 0) {
    std::vector<LogicalType> idx_types;
    std::vector<bool> idx_is_desc;
    idx_types.reserve(best_idx->key_columns.size());
    idx_is_desc.reserve(best_idx->key_columns.size());
    for (const IndexColumnDef& kc : best_idx->key_columns) {
      idx_types.push_back(child_table.columns[kc.col_idx].type);
      idx_is_desc.push_back(kc.is_desc);
    }

    std::string encoded_leading;
    for (size_t k = 0; k < best_prefix_len; ++k) {
      const IndexColumnDef& kc = best_idx->key_columns[k];
      const uint32_t cid = child_table.columns[kc.col_idx].col_id;
      AppendIndexValue(child_val_by_col_id.at(cid), kc.is_desc,
                       &encoded_leading);
    }

    const uint32_t csid = child_table.effective_storage_id();
    txn_->RecordStorageTableMapping(csid, child_table.table_id);
    const std::string idx_base =
        KeyCodec::EncodeIndexPrefix(csid, best_idx->index_id);
    std::vector<std::string> scan_prefixes;
    if (best_idx->is_unique) {
      // Non-NULL partition (`0x01`) + partial-NULL partition (`0x00`, when the
      // unique index has trailing columns outside `fk.col_ids`).
      std::string p1 = idx_base;
      p1.push_back(static_cast<char>(KeyCodec::kUniqueNonNullMarker));
      p1.append(encoded_leading);
      scan_prefixes.push_back(std::move(p1));
      if (best_prefix_len < best_idx->key_columns.size()) {
        std::string p0 = idx_base;
        p0.push_back(static_cast<char>(KeyCodec::kUniqueNullMarker));
        p0.append(encoded_leading);
        scan_prefixes.push_back(std::move(p0));
      }
    } else {
      std::string p = idx_base;
      p.append(encoded_leading);
      scan_prefixes.push_back(std::move(p));
    }

    const SessionActivity* activity =
        (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
    std::unordered_set<std::string> seen_pks;
    uint64_t scanned_idx_rows = 0;
    for (const std::string& pfx : scan_prefixes) {
      Status idx_scan_st = txn_->ForEachPrefixIncludingLatest(
          pfx,
          [&](const Transaction::LatestMergedEntryView& ie) -> Result<bool> {
            if (exec_ctx_ != nullptr && (++scanned_idx_rows & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            auto dec_idx = KeyCodec::DecodeIndexEntry(
                ie.logical_key, ie.value, best_idx->is_unique, idx_types,
                idx_is_desc, pk_types);
            if (!dec_idx.ok()) {
              return dec_idx.status();
            }
            std::string child_pk_key =
                KeyCodec::EncodeTableLogicalKey(csid, dec_idx.value().pk_vals);
            if (seen_pks.contains(child_pk_key)) {
              return true;
            }
            if (match_res != nullptr) {
              if (Status st =
                      match_res->TryAdd(EstimateHashTokenBytes(child_pk_key));
                  !st.ok()) {
                return st;
              }
            }
            seen_pks.insert(child_pk_key);
            if (deleted_row_tokens_.contains(
                    MakeRowToken(child_table.table_id, child_pk_key))) {
              return true;
            }

            // Fetch full child row (handling both local statement writes and
            // post-snapshot committed writes cleanly).
            std::optional<std::string> row_bytes;
            bool post_snap = ie.from_post_snapshot_commit;
            uint64_t row_cts = ie.commit_ts;

            auto local_or_snap = txn_->GetIncludingStatement(child_pk_key);
            if (!local_or_snap.ok()) {
              return local_or_snap.status();
            }
            if (local_or_snap.value().has_value()) {
              row_bytes = std::move(local_or_snap).value();
            } else {
              auto latest = txn_->GetLatestCommittedRow(child_pk_key);
              if (!latest.ok()) {
                return latest.status();
              }
              if (!latest.value().exists || latest.value().is_tombstone) {
                return true;
              }
              row_bytes = std::move(latest.value().value);
              post_snap = (latest.value().commit_ts > txn_->read_ts());
              row_cts = latest.value().commit_ts;
            }

            Result<std::vector<Value>> dec_row = Status::Ok();
            if (post_snap) {
              SnapshotToastResolver snap_resolver(
                  txn_->storage_access(),
                  std::max(row_cts, txn_->read_ts()), kOltpScanReadOptions);
              dec_row = DecodeTableRow(child_table, *row_bytes, full_types,
                                       all_indices, &snap_resolver);
            } else {
              TxnToastResolver txn_resolver(txn_, /*include_statement=*/true,
                                            kOltpScanReadOptions);
              dec_row = DecodeTableRow(child_table, *row_bytes, full_types,
                                       all_indices, &txn_resolver);
            }
            if (!dec_row.ok()) {
              return dec_row.status();
            }
            if (ChildRowMatchesConvertedKey(child_table, fk, dec_row.value(),
                                            expected_child_vals)) {
              MatchedChildRow match{std::move(child_pk_key),
                                    std::move(dec_row).value(),
                                    expected_child_vals, post_snap, row_cts};
              if (match_res != nullptr) {
                const uint64_t bytes =
                    sizeof(MatchedChildRow) + match.pk_key.capacity() +
                    EstimateValueVecBytes(match.row_values) +
                    EstimateValueVecBytes(match.expected_child_vals);
                if (Status st = match_res->TryAdd(bytes); !st.ok()) {
                  return st;
                }
              }
              matches.push_back(std::move(match));
            }
            return true;
          },
          kOltpScanReadOptions, activity);
      if (!idx_scan_st.ok()) {
        return idx_scan_st;
      }
    }
    return matches;
  }

  // Table prefix scan fallback (used when no child index covers `fk.col_ids`).
  const uint32_t csid = child_table.effective_storage_id();
  txn_->RecordStorageTableMapping(csid, child_table.table_id);
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  uint64_t scanned_tbl_rows = 0;
  Status table_scan_st = txn_->ForEachPrefixIncludingLatest(
      KeyCodec::EncodeTablePrefix(csid),
      [&](const Transaction::LatestMergedEntryView& entry) -> Result<bool> {
        if (exec_ctx_ != nullptr && (++scanned_tbl_rows & 255u) == 0u) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        if (deleted_row_tokens_.contains(
                MakeRowToken(child_table.table_id, entry.logical_key))) {
          return true;
        }
        Result<std::vector<Value>> dec_row = Status::Ok();
        if (entry.from_post_snapshot_commit) {
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(entry.commit_ts, txn_->read_ts()), kOlapScanReadOptions);
          dec_row = DecodeTableRow(child_table, entry.value, full_types,
                                   all_indices, &snap_resolver);
        } else {
          TxnToastResolver txn_resolver(txn_, /*include_statement=*/true,
                                        kOlapScanReadOptions);
          dec_row = DecodeTableRow(child_table, entry.value, full_types,
                                   all_indices, &txn_resolver);
        }
        if (!dec_row.ok()) {
          return dec_row.status();
        }
        if (ChildRowMatchesConvertedKey(child_table, fk, dec_row.value(),
                                        expected_child_vals)) {
          MatchedChildRow match{std::string(entry.logical_key),
                                std::move(dec_row).value(), expected_child_vals,
                                entry.from_post_snapshot_commit,
                                entry.commit_ts};
          if (match_res != nullptr) {
            const uint64_t bytes =
                sizeof(MatchedChildRow) + match.pk_key.capacity() +
                EstimateValueVecBytes(match.row_values) +
                EstimateValueVecBytes(match.expected_child_vals);
            if (Status st = match_res->TryAdd(bytes); !st.ok()) {
              return st;
            }
          }
          matches.push_back(std::move(match));
        }
        return true;
      },
      kOlapScanReadOptions, activity);
  if (!table_scan_st.ok()) {
    return table_scan_st;
  }
  return matches;
}

// =============================================================================
// Cascading Child DELETE & Two-Phase Wave UPDATE
// =============================================================================

Status FkEnforcer::ApplyChildWaveDelete(
    const std::shared_ptr<const TableCatalogEntry>& child_table,
    const ForeignKeyConstraintDef& fk,
    const std::vector<MatchedChildRow>& matches,
    std::vector<ParentEvent>* next_wave, TrackedReservation* next_wave_res) {
  if (matches.empty()) {
    return Status::Ok();
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(*child_table, &full_types, &all_indices);

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  std::span<const CompiledInlineIndex> child_inline_idxs;
  std::vector<LogicalType> child_user_types;
  if (fk_cascade_exprs_ != nullptr) {
    if (const auto cit = fk_cascade_exprs_->find(child_table->table_id);
        cit != fk_cascade_exprs_->end() &&
        !cit->second.inline_indexes.empty()) {
      child_inline_idxs = cit->second.inline_indexes;
      const size_t c_user_cols =
          (child_table->has_hidden_rowid && !child_table->columns.empty())
              ? (child_table->columns.size() - 1)
              : child_table->columns.size();
      child_user_types.reserve(c_user_cols);
      for (size_t c = 0; c < c_user_cols; ++c) {
        child_user_types.push_back(child_table->columns[c].type);
      }
    }
  }

  std::vector<Value> pk_vals;
  for (const MatchedChildRow& m : matches) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const std::string token = MakeRowToken(child_table->table_id, m.pk_key);
    if (deleted_row_tokens_.contains(token)) {
      continue;
    }
    if (m.from_post_snapshot_commit &&
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent child modification "
          "during foreign key cascade");
    }

    const size_t lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        m.pk_key, child_table->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    // Post-lock freshness verification for non-local rows.
    std::vector<Value> eff_row = m.row_values;
    std::string old_raw_row;
    auto has_stmt = txn_->HasPendingStatementWrite(m.pk_key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(m.pk_key);
    if (!has_local.ok()) {
      return has_local.status();
    }

    if (!has_stmt.value() && !has_local.value()) {
      if (child_table->IsTieredCold()) {
        auto cold_post = VerifyColdChildPostLock(
            *child_table, fk, m, full_types, all_indices, /*for_delete=*/true);
        if (!cold_post.ok()) {
          return cold_post.status();
        }
        if (cold_post.value().outcome == ColdChildPostLockOutcome::SKIP_ROW) {
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        eff_row = std::move(cold_post.value().eff_row);
        old_raw_row = std::move(cold_post.value().old_raw_row);
        if (cold_post.value().outcome == ColdChildPostLockOutcome::REFRESHED) {
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, cold_post.value().commit_ts);
              !st.ok()) {
            return st;
          }
        }
      } else {
        auto latest = txn_->GetLatestCommittedRow(m.pk_key);
        if (!latest.ok()) {
          return latest.status();
        }
        if (!latest.value().exists || latest.value().is_tombstone) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
              latest.value().exists &&
              latest.value().commit_ts > txn_->read_ts()) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent delete on child "
                "table");
          }
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        old_raw_row = latest.value().value;
        if (latest.value().commit_ts > txn_->read_ts()) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update on child "
                "table");
          }
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(latest.value().commit_ts, txn_->read_ts()));
          auto fresh = DecodeTableRow(*child_table, latest.value().value,
                                      full_types, all_indices, &snap_resolver);
          if (!fresh.ok()) {
            return fresh.status();
          }
          if (!ChildRowMatchesConvertedKey(*child_table, fk, fresh.value(),
                                           m.expected_child_vals)) {
            txn_->RollbackLocksToMark(lock_mark);
            continue;
          }
          eff_row = std::move(fresh).value();
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, latest.value().commit_ts);
              !st.ok()) {
            return st;
          }
          (void)detail::EncodePkFromRowValues(*child_table, eff_row, &pk_vals);
          if (Status st = detail::RecordRowIndexConflictTs(
                  *child_table, eff_row, pk_vals, latest.value().commit_ts,
                  txn_, child_inline_idxs, child_user_types, exec_ctx_);
              !st.ok()) {
            return st;
          }
        }
      }
    } else if (child_table->HasToastEligibleColumn()) {
      auto cur_raw = txn_->GetIncludingStatement(m.pk_key);
      if (!cur_raw.ok()) {
        return cur_raw.status();
      }
      if (cur_raw.value().has_value()) {
        old_raw_row = std::move(*cur_raw.value());
      }
    }

    const uint64_t tok_bytes = deleted_row_tokens_.contains(token)
                                   ? 0u
                                   : EstimateHashTokenBytes(token);
    const uint64_t ev_bytes =
        sizeof(ParentEvent) + EstimateValueVecBytes(eff_row);
    if (tok_bytes > 0u) {
      if (Status st = deleted_tokens_res_.TryAdd(tok_bytes); !st.ok()) {
        return st;
      }
    }
    if (next_wave_res != nullptr) {
      if (Status st = next_wave_res->TryAdd(ev_bytes); !st.ok()) {
        deleted_tokens_res_.Release(tok_bytes);
        return st;
      }
    }

    (void)detail::EncodePkFromRowValues(*child_table, eff_row, &pk_vals);
    if (Status st =
            detail::BufferDeleteRowExternalBlobs(*child_table, old_raw_row, txn_);
        !st.ok()) {
      deleted_tokens_res_.Release(tok_bytes);
      if (next_wave_res != nullptr) {
        next_wave_res->Release(ev_bytes);
      }
      return st;
    }
    if (Status st = detail::BufferTableRowDelete(*child_table, m.pk_key, txn_);
        !st.ok()) {
      deleted_tokens_res_.Release(tok_bytes);
      if (next_wave_res != nullptr) {
        next_wave_res->Release(ev_bytes);
      }
      return st;
    }
    detail::RecordCaggDirtyTableRow(txn_, catalog_, *child_table, eff_row);
    const uint32_t csid = child_table->effective_storage_id();
    txn_->RecordStorageTableMapping(csid, child_table->table_id);
    DataChunk reusable_idx_chunk;
    for (const IndexCatalogEntry& idx : child_table->indexes) {
      if (!idx.IsInlineIndex()) {
        continue;
      }
      if (idx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, idx.index_id);
        if (compiled == nullptr) {
          deleted_tokens_res_.Release(tok_bytes);
          if (next_wave_res != nullptr) {
            next_wave_res->Release(ev_bytes);
          }
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer delete: missing CompiledInlineIndex for GIN index");
        }
        auto keys_res = EvalGinIndexKeys(*compiled, child_user_types, eff_row,
                                         exec_ctx_, &reusable_idx_chunk);
        if (!keys_res.ok()) {
          deleted_tokens_res_.Release(tok_bytes);
          if (next_wave_res != nullptr) {
            next_wave_res->Release(ev_bytes);
          }
          return keys_res.status();
        }
        for (const std::string& gk : keys_res.value()) {
          if (Status st = txn_->BufferDelete(KeyCodec::EncodeGinIndexKey(
                  csid, idx.index_id, gk, pk_vals));
              !st.ok()) {
            deleted_tokens_res_.Release(tok_bytes);
            if (next_wave_res != nullptr) {
              next_wave_res->Release(ev_bytes);
            }
            return st;
          }
        }
        continue;
      }
      std::optional<detail::EncodedIndexRecord> rec_opt;
      if (const CompiledInlineIndex* compiled =
              FindCompiledInlineIndex(child_inline_idxs, idx.index_id);
          compiled != nullptr && !compiled->IsPlainBtree()) {
        auto eval_res = EvalBtreeIndexRecord(*compiled, csid, child_user_types,
                                             eff_row, pk_vals, exec_ctx_,
                                             &reusable_idx_chunk);
        if (!eval_res.ok()) {
          deleted_tokens_res_.Release(tok_bytes);
          if (next_wave_res != nullptr) {
            next_wave_res->Release(ev_bytes);
          }
          return eval_res.status();
        }
        rec_opt = std::move(eval_res).value();
      } else {
        rec_opt =
            detail::EncodeIndexRecordFromRow(csid, idx, eff_row, pk_vals);
      }
      if (!rec_opt.has_value()) {
        continue;
      }
      if (Status st = txn_->BufferDelete(rec_opt->key); !st.ok()) {
        deleted_tokens_res_.Release(tok_bytes);
        if (next_wave_res != nullptr) {
          next_wave_res->Release(ev_bytes);
        }
        return st;
      }
    }

    deleted_row_tokens_.insert(token);
    next_wave->push_back(
        ParentEvent{/*is_delete=*/true, child_table, std::move(eff_row), {}});
  }

  return Status::Ok();
}

Status FkEnforcer::ApplyChildWaveUpdate(
    const std::shared_ptr<const TableCatalogEntry>& child_table,
    const ForeignKeyConstraintDef& fk, ForeignKeyAction action,
    const std::vector<ChildWaveUpdateSpec>& specs,
    std::vector<ParentEvent>* next_wave, TrackedReservation* next_wave_res) {
  if (specs.empty()) {
    return Status::Ok();
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(*child_table, &full_types, &all_indices);

  // Resolve pre-lowered column `DEFAULT` expressions once when
  // `action == SET_DEFAULT` (zero runtime `Parser`/`Binder` calls).
  std::vector<const PhysicalExpr*> bound_defaults;
  std::vector<uint32_t> child_fk_col_indices;
  child_fk_col_indices.reserve(fk.col_ids.size());
  for (uint32_t cid : fk.col_ids) {
    const auto cidx = child_table->FindColumnIndexById(cid);
    if (!cidx.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FkEnforcer: child FK col_id missing");
    }
    child_fk_col_indices.push_back(*cidx);
  }

  if (action == ForeignKeyAction::SET_DEFAULT) {
    bound_defaults.resize(child_fk_col_indices.size(), nullptr);
    const PhysicalFkCascadeTableExprs* child_exprs = nullptr;
    if (fk_cascade_exprs_ != nullptr) {
      if (auto it = fk_cascade_exprs_->find(child_table->table_id);
          it != fk_cascade_exprs_->end()) {
        child_exprs = &it->second;
      }
    }

    for (size_t i = 0; i < child_fk_col_indices.size(); ++i) {
      const ColumnDef& col = child_table->columns[child_fk_col_indices[i]];
      if (col.default_expr_sql.has_value()) {
        if (child_exprs == nullptr) {
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer: missing pre-bound DEFAULT expression for "
              "\"{}\".\"{}\"",
              child_table->table_name, col.name);
        }
        const auto def_it = child_exprs->col_defaults.find(col.col_id);
        if (def_it == child_exprs->col_defaults.end() ||
            def_it->second == nullptr) {
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer: missing pre-bound DEFAULT expression for "
              "\"{}\".\"{}\"",
              child_table->table_name, col.name);
        }
        bound_defaults[i] = def_it->second.get();
      }
    }
  }

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  struct PlannedChildMutation {
    std::string old_pk_key;
    std::string new_pk_key;
    std::string old_raw_row;
    std::vector<Value> old_row;
    std::vector<Value> new_row;
    std::vector<Value> old_pk_vals;
    std::vector<Value> new_pk_vals;
  };

  std::vector<PlannedChildMutation> plan;
  TrackedReservation plan_res(&tracker_);
  plan.reserve(specs.size());

  std::span<const CompiledInlineIndex> child_inline_idxs;
  std::vector<LogicalType> child_idx_user_types;
  if (fk_cascade_exprs_ != nullptr) {
    if (const auto cit = fk_cascade_exprs_->find(child_table->table_id);
        cit != fk_cascade_exprs_->end() &&
        !cit->second.inline_indexes.empty()) {
      child_inline_idxs = cit->second.inline_indexes;
      const size_t c_user_cols =
          (child_table->has_hidden_rowid && !child_table->columns.empty())
              ? (child_table->columns.size() - 1)
              : child_table->columns.size();
      child_idx_user_types.reserve(c_user_cols);
      for (size_t c = 0; c < c_user_cols; ++c) {
        child_idx_user_types.push_back(child_table->columns[c].type);
      }
    }
  }

  // Phase A: Lock every matched child row, verify post-lock freshness, compute
  // new FK column values, and enforce `NOT NULL` (`23502`) & `CHECK` (`23514`).
  for (const ChildWaveUpdateSpec& spec : specs) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const MatchedChildRow& m = spec.match;
    if (deleted_row_tokens_.contains(
            MakeRowToken(child_table->table_id, m.pk_key))) {
      continue;
    }
    if (m.from_post_snapshot_commit &&
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent child modification "
          "during foreign key cascade");
    }

    const size_t lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        m.pk_key, child_table->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    std::vector<Value> old_row = m.row_values;
    std::string old_raw_row;
    auto has_stmt = txn_->HasPendingStatementWrite(m.pk_key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(m.pk_key);
    if (!has_local.ok()) {
      return has_local.status();
    }

    if (!has_stmt.value() && !has_local.value()) {
      if (child_table->IsTieredCold()) {
        auto cold_post = VerifyColdChildPostLock(
            *child_table, fk, m, full_types, all_indices, /*for_delete=*/false);
        if (!cold_post.ok()) {
          return cold_post.status();
        }
        if (cold_post.value().outcome == ColdChildPostLockOutcome::SKIP_ROW) {
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        old_row = std::move(cold_post.value().eff_row);
        old_raw_row = std::move(cold_post.value().old_raw_row);
        if (cold_post.value().outcome == ColdChildPostLockOutcome::REFRESHED) {
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, cold_post.value().commit_ts);
              !st.ok()) {
            return st;
          }
        }
      } else {
        auto latest = txn_->GetLatestCommittedRow(m.pk_key);
        if (!latest.ok()) {
          return latest.status();
        }
        if (!latest.value().exists || latest.value().is_tombstone) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
              latest.value().exists &&
              latest.value().commit_ts > txn_->read_ts()) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent delete on child "
                "table");
          }
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        if (child_table->HasToastEligibleColumn()) {
          old_raw_row = latest.value().value;
        }
        if (latest.value().commit_ts > txn_->read_ts()) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update on child "
                "table");
          }
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(latest.value().commit_ts, txn_->read_ts()));
          auto fresh = DecodeTableRow(*child_table, latest.value().value,
                                      full_types, all_indices, &snap_resolver);
          if (!fresh.ok()) {
            return fresh.status();
          }
          if (!ChildRowMatchesConvertedKey(*child_table, fk, fresh.value(),
                                           m.expected_child_vals)) {
            txn_->RollbackLocksToMark(lock_mark);
            continue;
          }
          old_row = std::move(fresh).value();
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, latest.value().commit_ts);
              !st.ok()) {
            return st;
          }
          std::vector<Value> fresh_pks;
          (void)detail::EncodePkFromRowValues(*child_table, old_row,
                                              &fresh_pks);
          if (Status st = detail::RecordRowIndexConflictTs(
                  *child_table, old_row, fresh_pks, latest.value().commit_ts,
                  txn_, child_inline_idxs, child_idx_user_types, exec_ctx_);
              !st.ok()) {
            return st;
          }
        }
      }
    } else if (child_table->HasToastEligibleColumn()) {
      auto cur_raw = txn_->GetIncludingStatement(m.pk_key);
      if (!cur_raw.ok()) {
        return cur_raw.status();
      }
      if (cur_raw.value().has_value()) {
        old_raw_row = std::move(*cur_raw.value());
      }
    }

    std::vector<Value> new_row = old_row;
    for (size_t i = 0; i < child_fk_col_indices.size(); ++i) {
      const uint32_t cidx = child_fk_col_indices[i];
      const ColumnDef& col = child_table->columns[cidx];

      if (action == ForeignKeyAction::SET_NULL) {
        new_row[cidx] = Value::Null(col.type);
      } else if (action == ForeignKeyAction::SET_DEFAULT) {
        if (col.identity != IdentityKind::NONE && col.identity_seq_id != 0) {
          auto nv = catalog_->NextVal(col.identity_seq_id, txn_);
          if (!nv.ok()) {
            return nv.status();
          }
          if (col.type.id == TypeId::INT4) {
            if (nv.value() < std::numeric_limits<int32_t>::min() ||
                nv.value() > std::numeric_limits<int32_t>::max()) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "integer out of range");
            }
            new_row[cidx] = Value::MakeInt4(static_cast<int32_t>(nv.value()));
          } else {
            new_row[cidx] = Value::MakeInt8(nv.value());
          }
        } else if (bound_defaults[i] != nullptr) {
          auto eval_res = EvalOneRow(*bound_defaults[i], {}, {}, exec_ctx_);
          if (!eval_res.ok()) {
            return eval_res.status();
          }
          new_row[cidx] = std::move(eval_res).value();
        } else {
          new_row[cidx] = Value::Null(col.type);
        }
      } else {
        // `ON UPDATE CASCADE`: cast the parent's new value directly into the
        // child column type, propagating overflow (`22003`) or cast errors.
        const Value& pnew = spec.new_parent_key_vals[i];
        if (pnew.IsNull()) {
          new_row[cidx] = Value::Null(col.type);
        } else if (pnew.Type() == col.type) {
          new_row[cidx] = pnew;
        } else {
          PhysicalCastExpr cast_expr(
              std::make_unique<PhysicalConstantExpr>(pnew), col.type);
          auto cast_res = EvalOneRow(cast_expr, {}, {}, exec_ctx_);
          if (!cast_res.ok()) {
            return cast_res.status();
          }
          new_row[cidx] = std::move(cast_res).value();
        }
      }
    }

    // Recompute any child `GENERATED ALWAYS AS (...) STORED` columns whose
    // referenced base columns were mutated by this FK cascade action.
    if (fk_cascade_exprs_ != nullptr) {
      const auto it = fk_cascade_exprs_->find(child_table->table_id);
      if (it != fk_cascade_exprs_->end() && !it->second.generated_cols.empty()) {
        const size_t total_c = child_table->columns.size();
        const size_t user_c =
            (child_table->has_hidden_rowid && total_c > 0) ? (total_c - 1)
                                                           : total_c;
        std::vector<LogicalType> child_user_types;
        child_user_types.reserve(user_c);
        for (size_t c = 0; c < user_c; ++c) {
          child_user_types.push_back(child_table->columns[c].type);
        }
        if (Status st = detail::EvaluateGeneratedColumns(
                *child_table, it->second.generated_cols, child_user_types,
                &new_row, exec_ctx_);
            !st.ok()) {
          return st;
        }
      }
    }

    // Enforce `NOT NULL` (`23502`) across all columns of `child_table`.
    for (size_t c = 0; c < child_table->columns.size(); ++c) {
      if (!child_table->columns[c].nullable && new_row[c].IsNull()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "null value in column \"{}\" of relation \"{}\" violates not-null "
            "constraint",
            child_table->columns[c].name, child_table->table_name);
      }
    }

    // Enforce all pre-bound `CHECK` constraints (`23514`).
    if (Status st = ValidateChildChecks(*child_table, new_row,
                                        fk_cascade_exprs_, exec_ctx_);
        !st.ok()) {
      return st;
    }

    PlannedChildMutation pm;
    pm.old_pk_key =
        detail::EncodePkFromRowValues(*child_table, old_row, &pm.old_pk_vals);
    pm.new_pk_key =
        detail::EncodePkFromRowValues(*child_table, new_row, &pm.new_pk_vals);
    pm.old_raw_row = std::move(old_raw_row);
    pm.old_row = std::move(old_row);
    pm.new_row = std::move(new_row);
    const uint64_t pm_bytes =
        sizeof(PlannedChildMutation) + pm.old_pk_key.capacity() +
        pm.new_pk_key.capacity() + EstimateValueVecBytes(pm.old_row) +
        EstimateValueVecBytes(pm.new_row) +
        EstimateValueVecBytes(pm.old_pk_vals) +
        EstimateValueVecBytes(pm.new_pk_vals);
    if (Status st = plan_res.TryAdd(pm_bytes); !st.ok()) {
      return st;
    }
    plan.push_back(std::move(pm));
  }

  // Phase B: Tombstone ALL vacated old PK keys and old index keys first so
  // batch shifts like `1->2, 2->3` on a `UNIQUE` or PK FK column never falsely
  // collide with each other.
  const uint32_t csid = child_table->effective_storage_id();
  txn_->RecordStorageTableMapping(csid, child_table->table_id);
  DataChunk reusable_idx_chunk;
  auto eval_child_idx =
      [&](const IndexCatalogEntry& idx, std::span<const Value> row,
          std::span<const Value> pk_vals)
      -> Result<std::optional<detail::EncodedIndexRecord>> {
    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      return EvalBtreeIndexRecord(*compiled, csid, child_idx_user_types, row,
                                  pk_vals, exec_ctx_, &reusable_idx_chunk);
    }
    return std::optional<detail::EncodedIndexRecord>{
        detail::EncodeIndexRecordFromRow(csid, idx, row, pk_vals)};
  };

  for (size_t idx = 0; idx < plan.size(); ++idx) {
    if (exec_ctx_ != nullptr && (idx & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const PlannedChildMutation& pm = plan[idx];
    if (pm.old_pk_key != pm.new_pk_key) {
      if (Status st =
              detail::BufferTableRowDelete(*child_table, pm.old_pk_key, txn_);
          !st.ok()) {
        return st;
      }
    }
    for (const IndexCatalogEntry& cidx : child_table->indexes) {
      if (!cidx.IsInlineIndex()) {
        continue;
      }
      if (cidx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, cidx.index_id);
        if (compiled == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer update Phase B: missing CompiledInlineIndex for GIN "
              "index");
        }
        auto old_keys_res =
            EvalGinIndexKeys(*compiled, child_idx_user_types, pm.old_row,
                             exec_ctx_, &reusable_idx_chunk);
        if (!old_keys_res.ok()) {
          return old_keys_res.status();
        }
        for (const std::string& gk : old_keys_res.value()) {
          if (Status st = txn_->BufferDelete(KeyCodec::EncodeGinIndexKey(
                  csid, cidx.index_id, gk, pm.old_pk_vals));
              !st.ok()) {
            return st;
          }
        }
        continue;
      }
      auto old_res = eval_child_idx(cidx, pm.old_row, pm.old_pk_vals);
      if (!old_res.ok()) {
        return old_res.status();
      }
      if (!old_res.value().has_value()) {
        continue;
      }
      if (Status st = txn_->BufferDelete(old_res.value()->key); !st.ok()) {
        return st;
      }
    }
  }

  // Phase C: Enforce canonical `unique idx (asc index_id) -> pk` EXCLUSIVE
  // destination row locking, check uniqueness against both local mutations and
  // `GetLatestCommittedRow` (recording `RecordReadCommittedConflictTs` when
  // overwriting a post-snapshot tombstone under `READ COMMITTED`), and buffer
  // updated rows & index entries.
  auto check_and_prepare_dst_unique =
      [&](const std::string& key,
          const std::string& constraint_name) -> Status {
    auto has_stmt = txn_->HasPendingStatementWrite(key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_stmt.value() || has_local.value()) {
      auto cur = txn_->GetIncludingStatement(key);
      if (!cur.ok()) {
        return cur.status();
      }
      if (cur.value().has_value()) {
        return Status::Errorf(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"{}\"",
            constraint_name);
      }
      return Status::Ok();
    }

    if (child_table->IsTieredCold() && key.size() >= 6 &&
        static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
      return CheckColdChildDestPkUnique(*child_table, key, constraint_name);
    }
    auto latest = txn_->GetLatestCommittedRow(key);
    if (!latest.ok()) {
      return latest.status();
    }
    if (latest.value().exists && !latest.value().is_tombstone) {
      if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
          latest.value().commit_ts > txn_->read_ts()) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent insert on child "
            "unique key during foreign key cascade");
      }
      return Status::Errorf(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"{}\"",
          constraint_name);
    }
    if (latest.value().exists && latest.value().is_tombstone &&
        latest.value().commit_ts > txn_->read_ts()) {
      if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
        auto snap = txn_->GetIncludingStatement(key);
        if (!snap.ok()) {
          return snap.status();
        }
        if (snap.value().has_value()) {
          return Status::Errorf(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"{}\"",
              constraint_name);
        }
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent delete on child "
            "unique key during foreign key cascade");
      }
      if (Status st = txn_->RecordReadCommittedConflictTs(
              key, latest.value().commit_ts);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  };

  for (size_t idx = 0; idx < plan.size(); ++idx) {
    if (exec_ctx_ != nullptr && (idx & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const PlannedChildMutation& pm = plan[idx];
    // 1. Pre-compute new index entries and lock non-NULL UNIQUE index keys in
    //    ascending `index_id` order STRICTLY BEFORE locking `pm.new_pk_key`.
    std::vector<detail::EncodedIndexRecord> new_idx_recs;
    new_idx_recs.reserve(child_table->indexes.size());
    struct UniqueDstCheck {
      uint32_t index_id = 0;
      std::string key;
      std::string name;
    };
    std::vector<UniqueDstCheck> unique_dsts;
    for (const IndexCatalogEntry& cidx : child_table->indexes) {
      if (!cidx.IsInlineIndex()) {
        continue;
      }
      if (cidx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, cidx.index_id);
        if (compiled == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer update Phase C: missing CompiledInlineIndex for GIN "
              "index");
        }
        auto new_keys_res =
            EvalGinIndexKeys(*compiled, child_idx_user_types, pm.new_row,
                             exec_ctx_, &reusable_idx_chunk);
        if (!new_keys_res.ok()) {
          return new_keys_res.status();
        }
        for (const std::string& gk : new_keys_res.value()) {
          new_idx_recs.push_back(detail::EncodedIndexRecord{
              KeyCodec::EncodeGinIndexKey(csid, cidx.index_id, gk,
                                          pm.new_pk_vals),
              std::string{},
              /*is_unique_non_null=*/false,
          });
        }
        continue;
      }
      auto new_res = eval_child_idx(cidx, pm.new_row, pm.new_pk_vals);
      if (!new_res.ok()) {
        return new_res.status();
      }
      if (!new_res.value().has_value()) {
        continue;
      }
      detail::EncodedIndexRecord new_rec = std::move(*new_res.value());
      if (new_rec.is_unique_non_null) {
        unique_dsts.push_back(
            UniqueDstCheck{cidx.index_id, new_rec.key, cidx.index_name});
      }
      new_idx_recs.push_back(std::move(new_rec));
    }

    std::sort(unique_dsts.begin(), unique_dsts.end(),
              [](const UniqueDstCheck& a, const UniqueDstCheck& b) {
                if (a.index_id != b.index_id) {
                  return a.index_id < b.index_id;
                }
                return a.key < b.key;
              });

    for (const UniqueDstCheck& u : unique_dsts) {
      auto u_lock = txn_->AcquireRowLock(
          u.key, child_table->table_id, RowLockMode::EXCLUSIVE,
          LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
      if (!u_lock.ok()) {
        return u_lock.status();
      }
      if (Status st = check_and_prepare_dst_unique(u.key, u.name); !st.ok()) {
        return st;
      }
    }

    // 2. Lock and validate destination PK key (if PK changed).
    if (pm.new_pk_key != pm.old_pk_key) {
      auto dst_lock = txn_->AcquireRowLock(
          pm.new_pk_key, child_table->table_id, RowLockMode::EXCLUSIVE,
          LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
      if (!dst_lock.ok()) {
        return dst_lock.status();
      }
      const std::string pk_name = child_table->EffectivePkName();
      if (Status st = check_and_prepare_dst_unique(
              pm.new_pk_key,
              pk_name.empty() ? (child_table->table_name + "_pkey") : pk_name);
          !st.ok()) {
        return st;
      }
    }

    const WriteIntent intent = (pm.new_pk_key == pm.old_pk_key)
                                   ? WriteIntent::UPDATE_OR_DELETE
                                   : WriteIntent::INSERT;
    std::vector<PreservedToastCell> preserved_toast;
    std::vector<std::string> old_blobs_to_delete;
    if (child_table->HasToastEligibleColumn() && !pm.old_raw_row.empty()) {
      std::vector<uint8_t> modified_mask(child_table->columns.size(), 0u);
      for (uint32_t cidx : child_fk_col_indices) {
        if (cidx < modified_mask.size()) {
          modified_mask[cidx] = 1u;
        }
      }
      if (fk_cascade_exprs_ != nullptr) {
        if (const auto it = fk_cascade_exprs_->find(child_table->table_id);
            it != fk_cascade_exprs_->end()) {
          for (const CompiledGeneratedCol& gc : it->second.generated_cols) {
            if (gc.col_idx < modified_mask.size()) {
              modified_mask[gc.col_idx] = 1u;
            }
          }
        }
      }
      if (Status st = detail::AnalyzeOldRowToastCells(
              *child_table, full_types, pm.old_raw_row, modified_mask,
              &preserved_toast, &old_blobs_to_delete);
          !st.ok()) {
        return st;
      }
    }

    auto enc_row_res = detail::EncodeTableRowWithToastAndStageBlobs(
        *child_table, pm.new_row, txn_, preserved_toast);
    if (!enc_row_res.ok()) {
      return enc_row_res.status();
    }
    std::string enc_row = std::move(enc_row_res).value();
    if (Status st = txn_->BufferPut(pm.new_pk_key, std::move(enc_row), intent);
        !st.ok()) {
      return st;
    }
    detail::RecordCaggDirtyTableRowPair(txn_, catalog_, *child_table,
                                        pm.old_row, pm.new_row);
    for (std::string& old_blob_key : old_blobs_to_delete) {
      if (Status st = txn_->BufferDelete(std::move(old_blob_key)); !st.ok()) {
        return st;
      }
    }

    for (detail::EncodedIndexRecord& rec : new_idx_recs) {
      if (Status st =
              txn_->BufferPut(rec.key, std::move(rec.val), WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    }

    // Phase D: Record updated child row for outgoing FK checks (critical for
    // `SET DEFAULT` and secondary FKs on `child_table`), and enqueue a parent
    // update event for any grandchildren referencing `child_table`.
    if (!child_table->foreign_keys.empty()) {
      const uint64_t chk_bytes = sizeof(ChildCheckItem) +
                                 pm.new_pk_key.capacity() +
                                 EstimateValueVecBytes(pm.new_row);
      if (Status st = child_checks_res_.TryAdd(chk_bytes); !st.ok()) {
        return st;
      }
      child_checks_.push_back(
          ChildCheckItem{child_table, pm.new_pk_key, pm.new_row});
    }
    const uint64_t next_bytes = sizeof(ParentEvent) +
                                EstimateValueVecBytes(pm.old_row) +
                                EstimateValueVecBytes(pm.new_row);
    if (next_wave_res != nullptr) {
      if (Status st = next_wave_res->TryAdd(next_bytes); !st.ok()) {
        return st;
      }
    }
    next_wave->push_back(
        ParentEvent{/*is_delete=*/false, child_table, pm.old_row, pm.new_row});
  }

  return Status::Ok();
}

// =============================================================================
// Child -> Parent Existence Check & Parent `SHARE` Row Lock
// =============================================================================

Status FkEnforcer::VerifyChildRowOutgoingFks(
    const TableCatalogEntry& child_table, const std::string& child_pk_key) {
  if (deleted_row_tokens_.contains(
          MakeRowToken(child_table.table_id, child_pk_key))) {
    return Status::Ok();
  }

  // Re-read the CURRENT live row at `child_pk_key` via `GetIncludingStatement`
  // so any cascade update/delete during Step A is reflected accurately.
  auto cur_row_res = txn_->GetIncludingStatement(child_pk_key);
  if (!cur_row_res.ok()) {
    return cur_row_res.status();
  }
  if (!cur_row_res.value().has_value() ||
      (child_table.IsTieredCold() &&
       RowCodec::IsColdPatchTombstone(*cur_row_res.value()))) {
    return Status::Ok();
  }

  std::vector<LogicalType> child_full_types;
  std::vector<uint32_t> child_all_indices;
  detail::BuildFullTableSchemaTypes(child_table, &child_full_types,
                                    &child_all_indices);

  // Project strictly the deduplicated column indices referenced by outgoing
  // `child_table.foreign_keys` so unrelated large TOASTed payload columns are
  // NEVER detoasted during FK validation.
  std::vector<uint32_t> fk_proj_indices;
  std::unordered_map<uint32_t, size_t> col_id_to_proj_slot;
  for (const ForeignKeyConstraintDef& fk : child_table.foreign_keys) {
    for (uint32_t cid : fk.col_ids) {
      if (col_id_to_proj_slot.contains(cid)) {
        continue;
      }
      auto cidx = child_table.FindColumnIndexById(cid);
      if (!cidx.has_value()) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "FK constraint '{}' references missing column id {} on table '{}'",
            fk.name, cid, child_table.table_name);
      }
      col_id_to_proj_slot.emplace(cid, fk_proj_indices.size());
      fk_proj_indices.push_back(*cidx);
    }
  }

  // Resolve any TOASTed FK column (including statement-local and RC-EPQ blobs)
  // via batched `MultiGetBlobs`.
  struct FkStmtToastResolver final : public ToastResolver {
    explicit FkStmtToastResolver(const Transaction* t) noexcept : txn(t) {}
    const Transaction* txn = nullptr;
    [[nodiscard]] Result<std::optional<std::string>> GetBlob(
        std::string_view blob_key) const override {
      auto res = txn->GetBlob(blob_key, /*include_statement=*/true);
      if (!res.ok() || res.value().has_value()) {
        return res;
      }
      if (txn->isolation_level() == IsolationLevel::READ_COMMITTED &&
          txn->storage_access() != nullptr) {
        const uint64_t vis_ts = txn->VisibleTs();
        if (vis_ts > txn->read_ts()) {
          return txn->storage_access()->GetBlobAtTimestamp(blob_key, vis_ts);
        }
      }
      return res;
    }
    [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGetBlobs(
        std::span<const std::string_view> blob_keys) const override {
      auto res = txn->MultiGetBlobs(blob_keys, /*include_statement=*/true);
      if (!res.ok()) {
        return res;
      }
      if (txn->isolation_level() == IsolationLevel::READ_COMMITTED &&
          txn->storage_access() != nullptr) {
        const uint64_t vis_ts = txn->VisibleTs();
        if (vis_ts > txn->read_ts()) {
          std::vector<size_t> missing_idx;
          std::vector<std::string_view> missing_keys;
          for (size_t i = 0; i < blob_keys.size(); ++i) {
            if (!res.value()[i].has_value()) {
              missing_idx.push_back(i);
              missing_keys.push_back(blob_keys[i]);
            }
          }
          if (!missing_keys.empty()) {
            auto fb = txn->storage_access()->MultiGetBlobsAtTimestamp(
                missing_keys, vis_ts);
            if (!fb.ok()) {
              return fb.status();
            }
            for (size_t j = 0; j < missing_idx.size(); ++j) {
              res.value()[missing_idx[j]] = std::move(fb.value()[j]);
            }
          }
        }
      }
      return res;
    }
  } fk_toast_resolver{txn_};
  auto dec_child =
      DecodeTableRow(child_table, *cur_row_res.value(), child_full_types,
                     fk_proj_indices, &fk_toast_resolver);
  if (!dec_child.ok()) {
    return dec_child.status();
  }
  const std::vector<Value>& projected_child_vals = dec_child.value();

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  for (const ForeignKeyConstraintDef& fk : child_table.foreign_keys) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    std::vector<Value> child_vals;
    child_vals.reserve(fk.col_ids.size());
    for (uint32_t cid : fk.col_ids) {
      child_vals.push_back(projected_child_vals[col_id_to_proj_slot.at(cid)]);
    }
    Result<std::vector<Value>> child_vals_res = std::move(child_vals);
    if (!child_vals_res.ok()) {
      return child_vals_res.status();
    }
    if (AnyNull(child_vals_res.value())) {
      // PostgreSQL `MATCH SIMPLE`: any NULL referencing column satisfies FK.
      continue;
    }

    auto parent_res =
        catalog_->GetTableById(fk.ref_table_id, CatalogReadContext{txn_});
    if (!parent_res.ok()) {
      return parent_res.status();
    }
    const TableCatalogEntry& parent_table = *parent_res.value();

    if (Status st = Catalog::CheckTableSnapshotCompatible(parent_table, *txn_);
        !st.ok()) {
      return st;
    }
    if (Status st =
            catalog_->CheckTableWriteCompatible(parent_table.table_id, *txn_);
        !st.ok()) {
      return st;
    }

    // Under `REPEATABLE READ` / `SERIALIZABLE`, if a concurrent `TRUNCATE`
    // swapped `parent_table`'s `storage_id` after `txn_->read_ts()`, raise
    // `40001 SERIALIZATION_FAILURE` rather than probing an empty post-truncate
    // generation and misreporting `23503 FOREIGN_KEY_VIOLATION`.
    if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
        parent_table.effective_storage_id_for_read_ts(txn_->read_ts()) !=
            parent_table.effective_storage_id()) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent update");
    }

    // Losslessly convert child FK values to parent referenced column types.
    std::vector<Value> probe_vals;
    probe_vals.reserve(fk.ref_col_ids.size());
    bool conversion_matched = true;
    for (size_t i = 0; i < fk.ref_col_ids.size(); ++i) {
      const auto pidx = parent_table.FindColumnIndexById(fk.ref_col_ids[i]);
      if (!pidx.has_value()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "FkEnforcer: parent ref_col_id missing");
      }
      auto conv_res =
          TryConvertForFkLookup(child_vals_res.value()[i],
                                parent_table.columns[*pidx].type, exec_ctx_);
      if (!conv_res.ok()) {
        return conv_res.status();
      }
      if (!conv_res.value().has_value()) {
        conversion_matched = false;
        break;
      }
      probe_vals.push_back(*conv_res.value());
    }
    if (!conversion_matched) {
      return Status::Errorf(
          SqlState::FOREIGN_KEY_VIOLATION,
          "insert or update on table \"{}\" violates foreign key constraint "
          "\"{}\"",
          child_table.table_name, fk.name);
    }

    std::vector<LogicalType> p_full_types;
    std::vector<uint32_t> p_all_indices;
    detail::BuildFullTableSchemaTypes(parent_table, &p_full_types,
                                      &p_all_indices);

    // Bounded retry loop (up to 4 attempts under `READ COMMITTED` if a parent
    // UNIQUE key moves to another row concurrently).
    bool verified = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
      auto pk_opt_res = FindParentRowPkIncludingStatement(
          parent_table, fk.ref_col_ids, probe_vals);
      if (!pk_opt_res.ok()) {
        return pk_opt_res.status();
      }
      if (!pk_opt_res.value().has_value()) {
        return Status::Errorf(
            SqlState::FOREIGN_KEY_VIOLATION,
            "insert or update on table \"{}\" violates foreign key constraint "
            "\"{}\"",
            child_table.table_name, fk.name);
      }

      const std::string& parent_pk_key = *pk_opt_res.value();
      const size_t lock_mark = txn_->CaptureLockUndoMark();

      // Acquire `RowLockMode::SHARE` on the matched parent PK so concurrent
      // `DELETE` / `UPDATE` on the parent blocks until we commit (and we block
      // if a concurrent parent writer already holds `EXCLUSIVE`).
      auto lock_res = txn_->AcquireRowLock(
          parent_pk_key, parent_table.table_id, RowLockMode::SHARE,
          LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
      if (!lock_res.ok()) {
        return lock_res.status();
      }

      // If this transaction itself wrote `parent_pk_key`, we already hold an
      // `EXCLUSIVE` lock on it and `GetIncludingStatement` proved it live.
      auto has_stmt = txn_->HasPendingStatementWrite(parent_pk_key);
      if (!has_stmt.ok()) {
        return has_stmt.status();
      }
      auto has_local = txn_->HasLocalWrite(parent_pk_key);
      if (!has_local.ok()) {
        return has_local.status();
      }
      if (has_stmt.value() || has_local.value()) {
        verified = true;
        break;
      }

      // Post-lock freshness check against RocksDB's newest published version:
      // catches concurrent parent DELETE or key-changing UPDATE that committed
      // before we acquired `SHARE`.
      auto latest = txn_->GetLatestCommittedRow(parent_pk_key);
      if (!latest.ok()) {
        return latest.status();
      }
      if (!latest.value().exists || latest.value().is_tombstone) {
        txn_->RollbackLocksToMark(lock_mark);
        if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
            latest.value().exists &&
            latest.value().commit_ts > txn_->read_ts()) {
          return Status::Error(
              SqlState::SERIALIZATION_FAILURE,
              "could not serialize access due to concurrent delete on "
              "referenced parent row");
        }
        return Status::Errorf(
            SqlState::FOREIGN_KEY_VIOLATION,
            "insert or update on table \"{}\" violates foreign key constraint "
            "\"{}\"",
            child_table.table_name, fk.name);
      }

      if (latest.value().commit_ts > txn_->read_ts()) {
        SnapshotToastResolver snap_resolver(
            txn_->storage_access(),
            std::max(latest.value().commit_ts, txn_->read_ts()));
        auto fresh_parent = DecodeTableRow(parent_table, latest.value().value,
                                           p_full_types, p_all_indices,
                                           &snap_resolver);
        if (!fresh_parent.ok()) {
          return fresh_parent.status();
        }
        bool still_matches = true;
        for (size_t i = 0; i < fk.ref_col_ids.size(); ++i) {
          const auto pidx = parent_table.FindColumnIndexById(fk.ref_col_ids[i]);
          if (!SameTypeNonNullEqual(fresh_parent.value()[*pidx],
                                    probe_vals[i])) {
            still_matches = false;
            break;
          }
        }
        if (!still_matches) {
          txn_->RollbackLocksToMark(lock_mark);
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update on "
                "referenced parent row");
          }
          // Under `READ COMMITTED`, another parent row may now hold the key
          // (or none); reject if re-check fails.
          continue;
        }
      }

      verified = true;
      break;
    }

    if (!verified) {
      return Status::Errorf(
          SqlState::FOREIGN_KEY_VIOLATION,
          "insert or update on table \"{}\" violates foreign key constraint "
          "\"{}\"",
          child_table.table_name, fk.name);
    }
  }

  return Status::Ok();
}

// =============================================================================
// FkEnforcer::FinalizeAndVerify
// =============================================================================

Status FkEnforcer::FinalizeAndVerify() {
  struct ScopeCleanup {
    FkEnforcer* self = nullptr;
    ~ScopeCleanup() noexcept {
      if (self != nullptr) {
        self->ResetTrackedState();
      }
    }
  } cleanup_guard{this};

  // ---------------------------------------------------------------------------
  // Step A: BFS Parent -> Child Cascade & RESTRICT Wave Loop
  // ---------------------------------------------------------------------------
  size_t depth = 0;
  while (!parent_events_.empty()) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (depth >= kMaxFkCascadeDepth) {
      return Status::Errorf(SqlState::STATEMENT_TOO_COMPLEX,
                            "foreign key cascade depth limit ({}) exceeded",
                            kMaxFkCascadeDepth);
    }

    TrackedReservation wave_res = std::move(parent_events_res_);
    std::vector<ParentEvent> wave = std::move(parent_events_);
    parent_events_.clear();
    std::vector<ParentEvent> next_wave;
    TrackedReservation next_wave_res(&tracker_);

    // Group wave events by parent `table_id` while preserving deterministic
    // order.
    std::map<uint32_t, std::vector<const ParentEvent*>> events_by_parent;
    for (const ParentEvent& ev : wave) {
      events_by_parent[ev.parent_table->table_id].push_back(&ev);
    }

    // Precompute per-FK wave work items across all parent tables in this wave,
    // then run strictly in two passes:
    //   Pass 1: Evaluate ALL `RESTRICT` checks BEFORE any wave mutations run
    //           (so an earlier `CASCADE` in the same wave can never mask a
    //           sibling `RESTRICT` constraint).
    //   Pass 2: Execute `CASCADE` / `SET NULL` / `SET DEFAULT` mutations and
    //           enqueue deferred `NO ACTION` checks.
    struct UpdKeyPair {
      std::vector<Value> old_key;
      std::vector<Value> new_key;
    };
    struct FkWaveItem {
      std::shared_ptr<const TableCatalogEntry> parent_tbl;
      std::shared_ptr<const TableCatalogEntry> child_tbl;
      ForeignKeyConstraintDef fk;
      std::vector<std::vector<Value>> del_old_keys;
      std::vector<UpdKeyPair> upd_keys;
    };
    std::vector<FkWaveItem> wave_items;

    for (const auto& [parent_tid, evs] : events_by_parent) {
      const auto referencing = catalog_->ListReferencingForeignKeys(
          parent_tid, CatalogReadContext{txn_});

      // Inherited outgoing FKs on declarative child partitions bump the
      // referenced table's `topology_epoch` (not `schema_epoch`) so
      // `VerifyOutgoingFks` on child `INSERT` stays free of false `40001`.
      // Here, on parent `DELETE`/`UPDATE` under `REPEATABLE READ` /
      // `SERIALIZABLE`, verify no post-snapshot referencing partition appeared
      // since `txn_->read_ts()`, preventing silent orphaned FK rows.
      if (txn_ != nullptr &&
          txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
          catalog_->GetTableTopologyEpoch(parent_tid, txn_) !=
              catalog_->GetTableTopologyEpoch(parent_tid, nullptr)) {
        const auto latest_ref = catalog_->ListReferencingForeignKeys(
            parent_tid, CatalogReadContext{});
        ankerl::unordered_dense::set<uint32_t> visible_child_ids;
        visible_child_ids.reserve(referencing.size());
        for (const auto& [child_tbl, _] : referencing) {
          visible_child_ids.insert(child_tbl->table_id);
        }
        for (const auto& [lat_child, _] : latest_ref) {
          if (!visible_child_ids.contains(lat_child->table_id)) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent referencing "
                "partition change");
          }
        }
      }

      if (referencing.empty()) {
        continue;
      }

      const auto& parent_tbl = evs[0]->parent_table;
      for (const auto& [child_tbl, fk] : referencing) {
        if (Status st =
                Catalog::CheckTableSnapshotCompatible(*child_tbl, *txn_);
            !st.ok()) {
          return st;
        }
        if (Status st =
                catalog_->CheckTableWriteCompatible(child_tbl->table_id, *txn_);
            !st.ok()) {
          return st;
        }
        if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
            child_tbl->effective_storage_id_for_read_ts(txn_->read_ts()) !=
                child_tbl->effective_storage_id()) {
          return Status::Error(
              SqlState::SERIALIZATION_FAILURE,
              "could not serialize access due to concurrent update");
        }

        FkWaveItem item{parent_tbl, child_tbl, fk, {}, {}};
        for (const ParentEvent* ev : evs) {
          auto old_vals_res =
              ExtractColsById(*parent_tbl, fk.ref_col_ids, ev->old_row);
          if (!old_vals_res.ok()) {
            return old_vals_res.status();
          }
          if (AnyNull(old_vals_res.value())) {
            continue;
          }

          if (ev->is_delete) {
            item.del_old_keys.push_back(std::move(old_vals_res).value());
          } else {
            auto new_vals_res =
                ExtractColsById(*parent_tbl, fk.ref_col_ids, ev->new_row);
            if (!new_vals_res.ok()) {
              return new_vals_res.status();
            }
            bool key_changed = false;
            for (size_t i = 0; i < old_vals_res.value().size(); ++i) {
              if (SameTypeDistinct(old_vals_res.value()[i],
                                   new_vals_res.value()[i])) {
                key_changed = true;
                break;
              }
            }
            if (key_changed) {
              item.upd_keys.push_back(
                  UpdKeyPair{std::move(old_vals_res).value(),
                             std::move(new_vals_res).value()});
            }
          }
        }

        if (!item.del_old_keys.empty() || !item.upd_keys.empty()) {
          wave_items.push_back(std::move(item));
        }
      }
    }

    // Pass 1: Evaluate all `RESTRICT` checks on un-mutated wave state.
    uint64_t restrict_checked = 0;
    for (const FkWaveItem& item : wave_items) {
      if (!item.del_old_keys.empty() &&
          item.fk.on_delete == ForeignKeyAction::RESTRICT) {
        for (const auto& old_key : item.del_old_keys) {
          if (exec_ctx_ != nullptr && (++restrict_checked & 255u) == 0u) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          TrackedReservation restrict_res(&tracker_);
          auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk, old_key,
                                             &restrict_res);
          if (!m_res.ok()) {
            return m_res.status();
          }
          if (!m_res.value().empty()) {
            if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
              for (const auto& m : m_res.value()) {
                if (m.from_post_snapshot_commit) {
                  return Status::Error(
                      SqlState::SERIALIZATION_FAILURE,
                      "could not serialize access due to concurrent child "
                      "insert referencing deleted parent");
                }
              }
            }
            return Status::Errorf(
                SqlState::FOREIGN_KEY_VIOLATION,
                "update or delete on table \"{}\" violates foreign key "
                "constraint \"{}\" on table \"{}\"",
                item.parent_tbl->table_name, item.fk.name,
                item.child_tbl->table_name);
          }
        }
      }

      if (!item.upd_keys.empty() &&
          item.fk.on_update == ForeignKeyAction::RESTRICT) {
        for (const UpdKeyPair& kp : item.upd_keys) {
          if (exec_ctx_ != nullptr && (++restrict_checked & 255u) == 0u) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          TrackedReservation restrict_res(&tracker_);
          auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk,
                                             kp.old_key, &restrict_res);
          if (!m_res.ok()) {
            return m_res.status();
          }
          if (!m_res.value().empty()) {
            if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
              for (const auto& m : m_res.value()) {
                if (m.from_post_snapshot_commit) {
                  return Status::Error(
                      SqlState::SERIALIZATION_FAILURE,
                      "could not serialize access due to concurrent child "
                      "insert referencing updated parent");
                }
              }
            }
            return Status::Errorf(
                SqlState::FOREIGN_KEY_VIOLATION,
                "update or delete on table \"{}\" violates foreign key "
                "constraint \"{}\" on table \"{}\"",
                item.parent_tbl->table_name, item.fk.name,
                item.child_tbl->table_name);
          }
        }
      }
    }

    // Pass 2: Execute `CASCADE` / `SET NULL` / `SET DEFAULT` mutations and
    // enqueue deferred `NO ACTION` checks.
    uint64_t cascade_keys_visited = 0;
    for (FkWaveItem& item : wave_items) {
      if (!item.del_old_keys.empty() &&
          item.fk.on_delete != ForeignKeyAction::RESTRICT) {
        if (item.fk.on_delete == ForeignKeyAction::NO_ACTION) {
          for (auto& old_key : item.del_old_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint64_t na_bytes = sizeof(NoActionCheckItem) +
                                      EstimateStringBytes(item.fk.name) +
                                      EstimateU32VecBytes(item.fk.col_ids) +
                                      EstimateU32VecBytes(item.fk.ref_col_ids) +
                                      EstimateValueVecBytes(old_key);
            if (Status st = deferred_no_action_res_.TryAdd(na_bytes);
                !st.ok()) {
              return st;
            }
            deferred_no_action_.push_back(NoActionCheckItem{
                item.parent_tbl, item.child_tbl, item.fk, std::move(old_key)});
          }
        } else {
          // Snapshot all matched child rows across the wave BEFORE mutating.
          TrackedReservation wave_match_res(&tracker_);
          std::unordered_set<std::string> seen_child_pks;
          std::vector<MatchedChildRow> wave_matches;
          for (const auto& old_key : item.del_old_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk,
                                               old_key, &wave_match_res);
            if (!m_res.ok()) {
              return m_res.status();
            }
            for (MatchedChildRow& m : m_res.value()) {
              if (!seen_child_pks.contains(m.pk_key)) {
                if (Status st =
                        wave_match_res.TryAdd(EstimateHashTokenBytes(m.pk_key));
                    !st.ok()) {
                  return st;
                }
                seen_child_pks.insert(m.pk_key);
                wave_matches.push_back(std::move(m));
              }
            }
          }

          if (item.fk.on_delete == ForeignKeyAction::CASCADE) {
            if (Status st =
                    ApplyChildWaveDelete(item.child_tbl, item.fk, wave_matches,
                                         &next_wave, &next_wave_res);
                !st.ok()) {
              return st;
            }
          } else {
            std::vector<ChildWaveUpdateSpec> specs;
            specs.reserve(wave_matches.size());
            for (MatchedChildRow& m : wave_matches) {
              specs.push_back(ChildWaveUpdateSpec{std::move(m), {}});
            }
            if (Status st = ApplyChildWaveUpdate(item.child_tbl, item.fk,
                                                 item.fk.on_delete, specs,
                                                 &next_wave, &next_wave_res);
                !st.ok()) {
              return st;
            }
          }
        }
      }

      if (!item.upd_keys.empty() &&
          item.fk.on_update != ForeignKeyAction::RESTRICT) {
        if (item.fk.on_update == ForeignKeyAction::NO_ACTION) {
          for (UpdKeyPair& kp : item.upd_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint64_t na_bytes = sizeof(NoActionCheckItem) +
                                      EstimateStringBytes(item.fk.name) +
                                      EstimateU32VecBytes(item.fk.col_ids) +
                                      EstimateU32VecBytes(item.fk.ref_col_ids) +
                                      EstimateValueVecBytes(kp.old_key);
            if (Status st = deferred_no_action_res_.TryAdd(na_bytes);
                !st.ok()) {
              return st;
            }
            deferred_no_action_.push_back(
                NoActionCheckItem{item.parent_tbl, item.child_tbl, item.fk,
                                  std::move(kp.old_key)});
          }
        } else {
          // Snapshot all matched child rows for ALL parent update events in
          // this wave BEFORE applying any child mutation so multi-row PK shifts
          // (`1->2, 2->3`) shift every child row strictly ONCE.
          TrackedReservation wave_match_res(&tracker_);
          std::unordered_set<std::string> seen_child_pks;
          std::vector<ChildWaveUpdateSpec> specs;
          for (const UpdKeyPair& kp : item.upd_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk,
                                               kp.old_key, &wave_match_res);
            if (!m_res.ok()) {
              return m_res.status();
            }
            for (MatchedChildRow& m : m_res.value()) {
              if (!seen_child_pks.contains(m.pk_key)) {
                if (Status st = wave_match_res.TryAdd(
                        EstimateHashTokenBytes(m.pk_key) +
                        EstimateValueVecBytes(kp.new_key));
                    !st.ok()) {
                  return st;
                }
                seen_child_pks.insert(m.pk_key);
                specs.push_back(ChildWaveUpdateSpec{std::move(m), kp.new_key});
              }
            }
          }
          if (Status st = ApplyChildWaveUpdate(item.child_tbl, item.fk,
                                               item.fk.on_update, specs,
                                               &next_wave, &next_wave_res);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    parent_events_ = std::move(next_wave);
    parent_events_res_ = std::move(next_wave_res);
    ++depth;
  }

  // ---------------------------------------------------------------------------
  // Step B: Deferred `NO ACTION` Checks (after all cascades & PK shifts)
  // ---------------------------------------------------------------------------
  uint64_t deferred_checked = 0;
  for (const NoActionCheckItem& chk : deferred_no_action_) {
    if (exec_ctx_ != nullptr && (++deferred_checked & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    // If another parent row still holds `old_parent_key_vals` (e.g. `UPDATE
    // parent SET id = id + 1`), `NO ACTION` succeeds without error!
    auto parent_still = FindParentRowPkIncludingStatement(
        *chk.parent_table, chk.fk.ref_col_ids, chk.old_parent_key_vals);
    if (!parent_still.ok()) {
      return parent_still.status();
    }
    if (parent_still.value().has_value()) {
      continue;
    }

    TrackedReservation na_match_res(&tracker_);
    auto m_res = FindMatchingChildRows(*chk.child_table, chk.fk,
                                       chk.old_parent_key_vals, &na_match_res);
    if (!m_res.ok()) {
      return m_res.status();
    }
    if (!m_res.value().empty()) {
      if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
        for (const MatchedChildRow& m : m_res.value()) {
          if (m.from_post_snapshot_commit) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent child "
                "modification referencing parent table \"" +
                    chk.parent_table->table_name + "\"");
          }
        }
      }
      return Status::Errorf(
          SqlState::FOREIGN_KEY_VIOLATION,
          "update or delete on table \"{}\" violates foreign key constraint "
          "\"{}\" on table \"{}\"",
          chk.parent_table->table_name, chk.fk.name,
          chk.child_table->table_name);
    }
  }

  // ---------------------------------------------------------------------------
  // Step C: Child -> Parent Existence Checks & Parent `SHARE` Row Locks
  // ---------------------------------------------------------------------------
  TrackedReservation verified_res(&tracker_);
  std::unordered_set<std::string> verified_child_tokens;
  uint64_t child_checked = 0;
  for (const ChildCheckItem& item : child_checks_) {
    if (exec_ctx_ != nullptr && (++child_checked & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const std::string tok =
        MakeRowToken(item.child_table->table_id, item.child_pk_key);
    if (verified_child_tokens.contains(tok)) {
      continue;
    }
    if (Status st = verified_res.TryAdd(EstimateHashTokenBytes(tok));
        !st.ok()) {
      return st;
    }
    verified_child_tokens.insert(tok);
    if (Status st =
            VerifyChildRowOutgoingFks(*item.child_table, item.child_pk_key);
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

}  // namespace rocksql
