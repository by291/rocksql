// =============================================================================
// execution/fk_enforcer_check.cpp — FK Parent/Child Lookup & Outgoing Checks
// =============================================================================
//
// Isolates read-side foreign-key verification helpers from `fk_enforcer.cpp`:
//   - `FindParentRowPkIncludingStatement()`: PK / UNIQUE index fast-path and
//     fallback prefix scan locating a live parent row (including statement
//     writes and `READ COMMITTED` latest committed rows).
//   - `FindMatchingChildRows()`: index-assisted or fallback prefix scan
//     finding live child rows referencing a parent key (delegating `COLD`
//     tiered partitions to `fk_enforcer_cold.cpp`).
//   - `VerifyChildRowOutgoingFks()`: projects strictly FK columns, resolves
//     TOASTed FK values via statement/RC-EPQ resolver, verifies parent
//     existence, and acquires `RowLockMode::SHARE` with post-lock freshness
//     checks.
// =============================================================================

#include "execution/fk_enforcer.hpp"

#include <algorithm>
#include <cstdint>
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
#include "execution/exec_context.hpp"
#include "execution/fk_enforcer_internal.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Encodes an `IndexCatalogEntry`'s key value with `is_desc` respected.
void AppendIndexValue(const Value& val, bool is_desc, std::string* out) {
  if (is_desc) {
    KeyCodec::EncodeValueDesc(val, out);
  } else {
    KeyCodec::EncodeValueAsc(val, out);
  }
}

// Resolves TOASTed FK columns across statement-local writes, the transaction
// snapshot, and (under `READ COMMITTED`) freshly visible committed versions
// using batched `MultiGetBlobs`.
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
};

}  // namespace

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
          if (!fk_detail::SameTypeNonNullEqual(dec.value()[*pidx],
                                               probe_vals[i])) {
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
  if (fk_detail::AnyNull(parent_key_vals)) {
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
              if (Status st = match_res->TryAdd(
                      fk_detail::EstimateHashTokenBytes(child_pk_key));
                  !st.ok()) {
                return st;
              }
            }
            seen_pks.insert(child_pk_key);
            if (deleted_row_tokens_.contains(
                    fk_detail::MakeRowToken(child_table.table_id,
                                            child_pk_key))) {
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
            if (fk_detail::ChildRowMatchesConvertedKey(
                    child_table, fk, dec_row.value(), expected_child_vals)) {
              MatchedChildRow match{std::move(child_pk_key),
                                    std::move(dec_row).value(),
                                    expected_child_vals, post_snap, row_cts};
              if (match_res != nullptr) {
                const uint64_t bytes =
                    sizeof(MatchedChildRow) + match.pk_key.capacity() +
                    fk_detail::EstimateValueVecBytes(match.row_values) +
                    fk_detail::EstimateValueVecBytes(match.expected_child_vals);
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
        if (deleted_row_tokens_.contains(fk_detail::MakeRowToken(
                child_table.table_id, entry.logical_key))) {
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
        if (fk_detail::ChildRowMatchesConvertedKey(
                child_table, fk, dec_row.value(), expected_child_vals)) {
          MatchedChildRow match{std::string(entry.logical_key),
                                std::move(dec_row).value(), expected_child_vals,
                                entry.from_post_snapshot_commit,
                                entry.commit_ts};
          if (match_res != nullptr) {
            const uint64_t bytes =
                sizeof(MatchedChildRow) + match.pk_key.capacity() +
                fk_detail::EstimateValueVecBytes(match.row_values) +
                fk_detail::EstimateValueVecBytes(match.expected_child_vals);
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
// Child -> Parent Existence Check & Parent `SHARE` Row Lock
// =============================================================================

Status FkEnforcer::VerifyChildRowOutgoingFks(
    const TableCatalogEntry& child_table, const std::string& child_pk_key) {
  if (deleted_row_tokens_.contains(
          fk_detail::MakeRowToken(child_table.table_id, child_pk_key))) {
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

  FkStmtToastResolver fk_toast_resolver{txn_};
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
    if (fk_detail::AnyNull(child_vals_res.value())) {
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
          if (!fk_detail::SameTypeNonNullEqual(fresh_parent.value()[*pidx],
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

}  // namespace rocksql
