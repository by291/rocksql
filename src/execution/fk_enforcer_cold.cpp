// =============================================================================
// execution/fk_enforcer_cold.cpp — Cold Tiered Partition Outgoing FK Engine
// =============================================================================
//
// Keeps `src/execution/fk_enforcer.cpp` strictly bounded by isolating Stage 2B
// cold-partition (`child.IsTieredCold()`) reverse-lookup, post-lock MVCC/EPQ
// verification, and destination PK uniqueness checks into a dedicated TU:
//   - `FindMatchingColdChildRows()`: opens `ColumnarScanSession`
//     (`OpenTieredCold()`) with pushed FK equality predicates to exploit cold
//     PAX ZoneMaps, then overlays in-flight `stmt_` writes and post-snapshot
//     committed `S_patch` mutations via `ForEachPrefixIncludingLatest()`.
//   - `VerifyColdChildPostLock()`: after `EXCLUSIVE` row-lock acquisition on
//     `0x01[S_patch][pk]`, distinguishes an unpatched cold `.pax` row (absent
//     from `S_patch`) from a concurrent `kColdPatchTombstone` deletion or
//     `S_patch` update (preserving `RC` EPQ and `RR`/`SER` `40001` parity).
//   - `CheckColdChildDestPkUnique()`: validates changed child PKs against
//     `S_patch` + visible cold `.pax` segments via `LookupColdRowByPk()`.
// =============================================================================

#include "execution/fk_enforcer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/scan_predicate.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Matches `FkEnforcer::MakeRowToken` encoding `(table_id_be32 || pk_key)` for
// global intra-statement delete deduplication & cycle termination.
std::string MakeColdRowToken(uint32_t table_id, std::string_view pk_key) {
  std::string tok;
  tok.reserve(sizeof(uint32_t) + pk_key.size());
  tok.push_back(static_cast<char>((table_id >> 24) & 0xFF));
  tok.push_back(static_cast<char>((table_id >> 16) & 0xFF));
  tok.push_back(static_cast<char>((table_id >> 8) & 0xFF));
  tok.push_back(static_cast<char>(table_id & 0xFF));
  tok.append(pk_key.data(), pk_key.size());
  return tok;
}

// Estimates memory footprint of a `Value` vector for `TrackedReservation`.
[[nodiscard]] uint64_t EstimateColdRowBytes(
    const std::string& pk_key, std::span<const Value> row_vals,
    std::span<const Value> expected_vals) noexcept {
  uint64_t bytes = pk_key.capacity() + 128u;
  auto add_vals = [&](std::span<const Value> vals) {
    bytes += vals.size() * sizeof(Value);
    for (const Value& v : vals) {
      if (v.IsNull()) {
        continue;
      }
      switch (v.Type().id) {
        case TypeId::TEXT:
          bytes += v.GetText().size();
          break;
        case TypeId::BYTEA:
          bytes += v.GetBytea().size();
          break;
        case TypeId::JSONB:
          bytes += v.GetJsonb().size();
          break;
        default:
          break;
      }
    }
  };
  add_vals(row_vals);
  add_vals(expected_vals);
  return bytes;
}

[[nodiscard]] bool ColdRowMatchesConvertedKey(
    const TableCatalogEntry& child_table, const ForeignKeyConstraintDef& fk,
    std::span<const Value> child_row,
    std::span<const Value> converted_child_vals) noexcept {
  if (fk.col_ids.size() != converted_child_vals.size()) {
    return false;
  }
  for (size_t i = 0; i < fk.col_ids.size(); ++i) {
    auto cidx_opt = child_table.FindColumnIndexById(fk.col_ids[i]);
    if (!cidx_opt.has_value() || *cidx_opt >= child_row.size()) {
      return false;
    }
    const Value& actual = child_row[*cidx_opt];
    if (actual.IsNull()) {
      return false;
    }
    if (actual != converted_child_vals[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace

Result<std::vector<FkEnforcer::MatchedChildRow>>
FkEnforcer::FindMatchingColdChildRows(const TableCatalogEntry& child_table,
                                      const ForeignKeyConstraintDef& fk,
                                      const std::vector<Value>& parent_key_vals,
                                      TrackedReservation* match_res) {
  std::vector<MatchedChildRow> matches;

  if (fk.col_ids.size() != parent_key_vals.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "FkEnforcer::FindMatchingColdChildRows: FK column count mismatch");
  }
  if (exec_ctx_ == nullptr || exec_ctx_->services.columnar_manager == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "FkEnforcer::FindMatchingColdChildRows: ColumnarManager unavailable");
  }

  // 1. Losslessly convert `parent_key_vals` into child FK column types.
  std::vector<uint32_t> child_fk_indices;
  std::vector<Value> expected_child_vals;
  child_fk_indices.reserve(fk.col_ids.size());
  expected_child_vals.reserve(fk.col_ids.size());

  for (size_t i = 0; i < fk.col_ids.size(); ++i) {
    if (parent_key_vals[i].IsNull()) {
      return matches;
    }
    auto cidx_opt = child_table.FindColumnIndexById(fk.col_ids[i]);
    if (!cidx_opt.has_value()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "FkEnforcer: FK '{}' references missing column id {} on '{}'",
          fk.name, fk.col_ids[i], child_table.table_name);
    }
    const ColumnDef& col = child_table.columns[*cidx_opt];
    auto conv_res = TryConvertForFkLookup(parent_key_vals[i], col.type,
                                          exec_ctx_);
    if (!conv_res.ok()) {
      return conv_res.status();
    }
    if (!conv_res.value().has_value()) {
      return matches;
    }
    child_fk_indices.push_back(*cidx_opt);
    expected_child_vals.push_back(std::move(*conv_res.value()));
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(child_table, &full_types, &all_indices);

  const uint32_t write_sid = child_table.effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, child_table.table_id);

  // Track matches by `pk_key` so Step B (`stmt_` + post-snapshot `S_patch`
  // writes) can cleanly override or suppress Step A (`OpenTieredCold()`) hits.
  ankerl::unordered_dense::map<std::string, size_t> pk_to_match_idx;
  ankerl::unordered_dense::set<std::string> suppressed_pks;

  // 2. Step A: Open `ColumnarScanSession` (`OpenTieredCold()`) with pushed EQ
  //    predicates on all child FK columns to exploit cold PAX ZoneMaps.
  {
    auto child_ptr = std::make_shared<TableCatalogEntry>(child_table);
    TableScanRequest req;
    req.table = child_ptr;
    req.projected_col_indices = all_indices;
    req.txn = txn_;
    req.memory_pool =
        (exec_ctx_ != nullptr) ? exec_ctx_->services.memory_pool : nullptr;
    req.activity = (exec_ctx_ != nullptr) ? exec_ctx_->services.activity
                                          : nullptr;

    req.pushed_predicates.reserve(child_fk_indices.size());
    for (size_t i = 0; i < child_fk_indices.size(); ++i) {
      const uint32_t cidx = child_fk_indices[i];
      const ColumnDef& col = child_table.columns[cidx];
      PushedColumnPredicate pred;
      pred.col_idx = cidx;
      pred.col_id = col.col_id;
      pred.op = ScanPredOp::EQ;
      pred.literal = expected_child_vals[i];
      if (Status st = PopulatePushedPredicateEncodings(col.type, &pred);
          !st.ok()) {
        return st;
      }
      req.pushed_predicates.push_back(std::move(pred));
    }

    ColumnarScanSession scan(exec_ctx_->services.columnar_manager);
    if (Status st = scan.Open(req); !st.ok()) {
      return st;
    }
    if (Status st = scan.OpenWorker(0, 1); !st.ok()) {
      scan.Close();
      return st;
    }

    DataChunk chunk;
    std::vector<Value> pk_vals;
    for (;;) {
      if (Status st = scan.NextChunk(0, &chunk); !st.ok()) {
        scan.CloseWorker(0);
        scan.Close();
        return st;
      }
      if (chunk.size() == 0) {
        break;
      }

      const size_t nrows = chunk.size();
      const size_t ncols = child_table.columns.size();
      for (size_t r = 0; r < nrows; ++r) {
        std::vector<Value> row_vals;
        row_vals.reserve(ncols);
        for (size_t c = 0; c < ncols; ++c) {
          row_vals.push_back(chunk.data(c).GetValue(r));
        }

        if (!ColdRowMatchesConvertedKey(child_table, fk, row_vals,
                                        expected_child_vals)) {
          continue;
        }

        const std::string pk_key =
            detail::EncodePkFromRowValues(child_table, row_vals, &pk_vals);
        if (deleted_row_tokens_.contains(
                MakeColdRowToken(child_table.table_id, pk_key))) {
          continue;
        }
        auto [it, inserted] =
            pk_to_match_idx.emplace(pk_key, matches.size());
        if (!inserted) {
          continue;
        }

        MatchedChildRow match{
            pk_key, std::move(row_vals), expected_child_vals,
            /*from_post_snapshot_commit=*/false, /*commit_ts=*/0,
        };
        if (match_res != nullptr) {
          const uint64_t est = EstimateColdRowBytes(
              match.pk_key, match.row_values, match.expected_child_vals);
          if (Status mst = match_res->TryAdd(est); !mst.ok()) {
            scan.CloseWorker(0);
            scan.Close();
            return mst;
          }
        }
        matches.push_back(std::move(match));
      }
    }

    scan.CloseWorker(0);
    scan.Close();
  }

  // 3. Step B: Overlay `stmt_` in-flight mutations and post-snapshot committed
  //    `S_patch` mutations via `ForEachPrefixIncludingLatest` on
  //    `0x01[write_sid]`.
  const std::string prefix = KeyCodec::EncodeTablePrefix(write_sid);
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  Status patch_st = txn_->ForEachPrefixIncludingLatest(
      prefix,
      [&](const Transaction::LatestMergedEntryView& entry) -> Result<bool> {
        const std::string key_str(entry.logical_key);
        auto pending_res = txn_->GetPendingStatementWriteState(entry.logical_key);
        if (!pending_res.ok()) {
          return pending_res.status();
        }
        const bool is_stmt_write =
            (pending_res.value() != PendingWriteKind::NONE);

        // Only entries modified in the current statement OR committed after
        // `read_ts_` can diverge from Step A's snapshot-merged view.
        if (!is_stmt_write && !entry.from_post_snapshot_commit) {
          return true;
        }

        // Under `REPEATABLE READ` / `SERIALIZABLE`, NEVER suppress a Step A
        // snapshot-visible match due to a post-snapshot concurrent commit:
        // leave it in `matches` so `ApplyChildWaveDelete` / `Update` acquires
        // the row lock and `VerifyColdChildPostLock` raises `40001`.
        const bool allow_suppress =
            is_stmt_write ||
            txn_->isolation_level() == IsolationLevel::READ_COMMITTED;

        if (RowCodec::IsColdPatchTombstone(entry.value)) {
          if (allow_suppress) {
            suppressed_pks.insert(key_str);
          }
          return true;
        }

        if (deleted_row_tokens_.contains(
                MakeColdRowToken(child_table.table_id, key_str))) {
          return true;
        }

        Result<std::vector<Value>> dec_res = Status::Ok();
        if (entry.from_post_snapshot_commit) {
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(entry.commit_ts, txn_->read_ts()));
          dec_res = DecodeTableRow(child_table, entry.value, full_types,
                                   all_indices, &snap_resolver);
        } else {
          TxnToastResolver stmt_resolver(txn_, /*include_statement=*/true);
          dec_res = DecodeTableRow(child_table, entry.value, full_types,
                                   all_indices, &stmt_resolver);
        }
        if (!dec_res.ok()) {
          return dec_res.status();
        }

        const bool still_matches = ColdRowMatchesConvertedKey(
            child_table, fk, dec_res.value(), expected_child_vals);
        if (!still_matches) {
          // Row was repointed away from `parent_key_vals` by an in-flight
          // statement mutation or (under `READ COMMITTED`) post-snapshot commit.
          if (allow_suppress) {
            suppressed_pks.insert(key_str);
          }
          return true;
        }

        suppressed_pks.erase(key_str);
        auto it = pk_to_match_idx.find(key_str);
        if (it != pk_to_match_idx.end()) {
          matches[it->second].row_values = std::move(dec_res).value();
          matches[it->second].from_post_snapshot_commit =
              entry.from_post_snapshot_commit;
          matches[it->second].commit_ts = entry.commit_ts;
        } else {
          MatchedChildRow match{
              key_str, std::move(dec_res).value(), expected_child_vals,
              entry.from_post_snapshot_commit, entry.commit_ts,
          };
          if (match_res != nullptr) {
            const uint64_t est = EstimateColdRowBytes(
                match.pk_key, match.row_values, match.expected_child_vals);
            if (Status mst = match_res->TryAdd(est); !mst.ok()) {
              return mst;
            }
          }
          pk_to_match_idx.emplace(key_str, matches.size());
          matches.push_back(std::move(match));
        }
        return true;
      },
      kOltpScanReadOptions, activity);
  if (!patch_st.ok()) {
    return patch_st;
  }

  // Also check any `stmt_` `COLD_DELETE` tombstones that suppressed Step A rows
  // (remember `ForEachPrefixIncludingLatest` skips physical `is_delete`, while
  // `COLD_DELETE` is stored as a 2-byte `{0x00, 0x00}` value so Step B above
  // already caught every `COLD_DELETE` — still double-check `PendingWriteKind::
  // DELETE` on Step A rows just in case of any physical delete).
  if (!suppressed_pks.empty()) {
    std::vector<MatchedChildRow> filtered;
    filtered.reserve(matches.size());
    for (MatchedChildRow& m : matches) {
      if (!suppressed_pks.contains(m.pk_key)) {
        filtered.push_back(std::move(m));
      }
    }
    matches = std::move(filtered);
  }

  return matches;
}

Result<FkEnforcer::ColdChildPostLockResult>
FkEnforcer::VerifyColdChildPostLock(const TableCatalogEntry& child_table,
                                    const ForeignKeyConstraintDef& fk,
                                    const MatchedChildRow& match,
                                    std::span<const LogicalType> full_types,
                                    std::span<const uint32_t> all_indices,
                                    bool for_delete) {
  ColdChildPostLockResult out;
  out.eff_row = match.row_values;

  auto latest_res = txn_->GetLatestCommittedRow(match.pk_key);
  if (!latest_res.ok()) {
    return latest_res.status();
  }
  const Transaction::LatestCommittedRow& latest = latest_res.value();

  // Case 1: `S_patch` holds a tombstone (physical or 2-byte cold tombstone).
  if (latest.exists &&
      (latest.is_tombstone || RowCodec::IsColdPatchTombstone(latest.value))) {
    if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
        latest.commit_ts > txn_->read_ts()) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent delete on child table");
    }
    out.outcome = ColdChildPostLockOutcome::SKIP_ROW;
    return out;
  }

  // Case 2: No `S_patch` version exists in RocksDB — verify the row still
  // exists in visible cold `.pax` segments (an unpatched cold row is live!).
  if (!latest.exists) {
    if (exec_ctx_ == nullptr ||
        exec_ctx_->services.columnar_manager == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "FkEnforcer::VerifyColdChildPostLock: ColumnarManager unavailable");
    }
    if (match.pk_key.size() < 6) {
      out.outcome = ColdChildPostLockOutcome::SKIP_ROW;
      return out;
    }
    auto cold_res = exec_ctx_->services.columnar_manager->LookupColdRowByPk(
        child_table, txn_, txn_->read_ts(),
        std::string_view(match.pk_key).substr(6), all_indices,
        /*include_statement=*/false, kOltpScanReadOptions);
    if (!cold_res.ok()) {
      return cold_res.status();
    }
    if (cold_res.value().status == ColdPkLookupStatus::NOT_FOUND ||
        cold_res.value().status == ColdPkLookupStatus::TOMBSTONED_IN_PATCH) {
      out.outcome = ColdChildPostLockOutcome::SKIP_ROW;
      return out;
    }
    out.outcome = ColdChildPostLockOutcome::KEEP_ORIGINAL;
    out.eff_row = std::move(cold_res.value().decoded_needed);
    out.old_raw_row.clear();  // Cold `.pax` rows carry zero `cf_blob` pointers.
    return out;
  }

  // Case 3: Live `S_patch` row exists at `latest.commit_ts`.
  if (for_delete || child_table.HasToastEligibleColumn()) {
    out.old_raw_row = latest.value;
  }
  if (latest.commit_ts <= txn_->read_ts()) {
    out.outcome = ColdChildPostLockOutcome::KEEP_ORIGINAL;
    return out;
  }

  // Concurrent post-snapshot update in `S_patch`.
  if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent update on child table");
  }

  SnapshotToastResolver snap_resolver(
      txn_->storage_access(), std::max(latest.commit_ts, txn_->read_ts()));
  auto fresh = DecodeTableRow(child_table, latest.value, full_types,
                              all_indices, &snap_resolver);
  if (!fresh.ok()) {
    return fresh.status();
  }
  if (!ColdRowMatchesConvertedKey(child_table, fk, fresh.value(),
                                  match.expected_child_vals)) {
    out.outcome = ColdChildPostLockOutcome::SKIP_ROW;
    return out;
  }

  out.outcome = ColdChildPostLockOutcome::REFRESHED;
  out.eff_row = std::move(fresh).value();
  out.commit_ts = latest.commit_ts;
  return out;
}

Status FkEnforcer::CheckColdChildDestPkUnique(
    const TableCatalogEntry& child_table, const std::string& key,
    const std::string& constraint_name) {
  auto latest = txn_->GetLatestCommittedRow(key);
  if (!latest.ok()) {
    return latest.status();
  }
  const Transaction::LatestCommittedRow& cur = latest.value();
  const bool cur_is_tombstone =
      cur.exists &&
      (cur.is_tombstone || RowCodec::IsColdPatchTombstone(cur.value));

  if (cur.exists && !cur_is_tombstone) {
    if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
        cur.commit_ts > txn_->read_ts()) {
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

  if (cur_is_tombstone && cur.commit_ts > txn_->read_ts()) {
    if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      auto snap_exists = detail::ColdPkExistsAtSnapshot(child_table, txn_,
                                                        exec_ctx_, key);
      if (!snap_exists.ok()) {
        return snap_exists.status();
      }
      if (snap_exists.value()) {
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
    if (Status st = txn_->RecordReadCommittedConflictTs(key, cur.commit_ts);
        !st.ok()) {
      return st;
    }
    return Status::Ok();
  }

  if (cur_is_tombstone) {
    return Status::Ok();
  }

  // Absent from `S_patch`: probe cold `.pax` segments at `read_ts_`.
  auto cold_exists =
      detail::ColdPkExistsAtSnapshot(child_table, txn_, exec_ctx_, key);
  if (!cold_exists.ok()) {
    return cold_exists.status();
  }
  if (cold_exists.value()) {
    return Status::Errorf(
        SqlState::UNIQUE_VIOLATION,
        "duplicate key value violates unique constraint \"{}\"",
        constraint_name);
  }
  return Status::Ok();
}

}  // namespace rocksql
