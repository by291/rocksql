// =============================================================================
// execution/operators/index_scan.cpp — MVCC Multi-Range & Point Index Scan
// =============================================================================
//
// Implements `PhysicalIndexScan`:
//   - Independent per-range bound evaluation (`EnsureBoundsEvaluated`) so a
//     NULL bound in one `IN` / `OR` branch drops only that branch.
//   - Fast-path point lookups (`GetDataPointLookup`) when every surviving
//     range is a unique full-key lookup: keys are sorted and deduplicated once,
//     avoiding `TxnIterator` overhead and redundant base-table `Get()` calls.
//   - Byte-interval coalesced range scanning (`InitRangeScans` +
//     `GetDataRangeScan`) across arbitrarily overlapping `IN` / `OR` /
//     `NOT BETWEEN` / prefix-`LIKE` ranges, preserving `ASC`/`DESC` ordering
//     and composite unique index `0x00`/`0x01` partitions with zero duplicates.
//   - `ResetForResolvedRanges` for zero-setup probe reuse inside
//     `IndexNestedLoopProbeOp`.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

using ResolvedRangeBound = PhysicalIndexScan::ResolvedRangeBound;
using ResolvedRange = PhysicalIndexScan::ResolvedRange;

void AppendOrderedKeyValue(const Value& val, bool is_desc, std::string* out) {
  if (is_desc) {
    KeyCodec::EncodeValueDesc(val, out);
  } else {
    KeyCodec::EncodeValueAsc(val, out);
  }
}

// Writes one unboxed `KeyCodec::UnboxedKeyCell` directly into `dst[dst_row]`
// with zero intermediate `Value` allocation for all 13 scalar types.
void WriteUnboxedKeyCellToVector(const KeyCodec::UnboxedKeyCell& cell,
                                 Vector* dst, size_t dst_row) {
  if (cell.is_null) {
    dst->SetNull(dst_row);
    return;
  }

  switch (cell.type.id) {
    case TypeId::BOOLEAN:
      dst->SetBool(dst_row, cell.bool_val);
      return;
    case TypeId::INT4:
      dst->SetInt4(dst_row, cell.i32_val);
      return;
    case TypeId::INT8:
      dst->SetInt8(dst_row, cell.i64_val);
      return;
    case TypeId::FLOAT8:
      dst->SetFloat8(dst_row, cell.f64_val);
      return;
    case TypeId::NUMERIC:
      dst->SetNumeric(dst_row, cell.i128_val);
      return;
    case TypeId::DATE:
      dst->SetDate(dst_row, cell.i32_val);
      return;
    case TypeId::TIMESTAMP:
      dst->SetTimestamp(dst_row, cell.i64_val);
      return;
    case TypeId::TIMESTAMPTZ:
      dst->SetTimestampTz(dst_row, cell.i64_val);
      return;
    case TypeId::INTERVAL:
      dst->SetInterval(dst_row, cell.interval_val);
      return;
    case TypeId::UUID:
      dst->SetUuid(dst_row, cell.uuid_val);
      return;
    case TypeId::TEXT:
      dst->SetText(dst_row, cell.bytes_val);
      return;
    case TypeId::BYTEA:
      dst->SetBytea(dst_row, cell.bytes_val);
      return;
    case TypeId::JSONB:
      dst->SetJsonb(dst_row, cell.bytes_val);
      return;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      dst->SetValue(dst_row, *cell.composite_val);
      return;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      dst->SetNull(dst_row);
      return;
  }
}

// Decodes a covering index `(logical_key, encoded_val)` directly into `chunk`
// at `dst_row` using `KeyCodec::ForEachKeyCell` without boxing `idx_vals` or
// `pk_vals` into temporary `std::vector<Value>` buffers.
[[nodiscard]] Status DecodeCoveringIndexEntryToChunk(
    std::string_view logical_key, std::string_view encoded_val, bool is_unique,
    std::span<const LogicalType> idx_types,
    const std::vector<bool>& idx_is_desc, std::span<const LogicalType> pk_types,
    std::span<const PhysicalIndexScan::CoveringSlot> covering_slots,
    DataChunk* chunk, size_t dst_row) {
  constexpr size_t kIndexPrefixBytes = 9;
  if (logical_key.size() < kIndexPrefixBytes ||
      static_cast<uint8_t>(logical_key[0]) != KeyCodec::kIndexPrefix) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: invalid index logical key prefix");
  }

  std::string_view key_cursor = logical_key.substr(kIndexPrefixBytes);
  std::string_view val_cursor = encoded_val;
  bool pk_in_value = false;
  bool expect_null_in_idx = false;

  if (is_unique) {
    if (key_cursor.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: missing unique index discriminator");
    }
    const uint8_t disc = static_cast<uint8_t>(key_cursor[0]);
    key_cursor.remove_prefix(1);
    if (disc == KeyCodec::kUniqueNonNullMarker) {
      pk_in_value = true;
    } else if (disc == KeyCodec::kUniqueNullMarker) {
      expect_null_in_idx = true;
    } else {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: invalid unique index discriminator");
    }
  }

  bool any_null = false;
  if (Status st = KeyCodec::ForEachKeyCell(
          &key_cursor, idx_types, idx_is_desc,
          [&](size_t idx_pos, const KeyCodec::UnboxedKeyCell& cell) {
            if (cell.is_null) {
              any_null = true;
            }
            for (size_t c = 0; c < covering_slots.size(); ++c) {
              if (covering_slots[c].from_idx &&
                  covering_slots[c].pos == idx_pos) {
                WriteUnboxedKeyCellToVector(cell, &chunk->data(c), dst_row);
              }
            }
          });
      !st.ok()) {
    return st;
  }

  if (is_unique && any_null != expect_null_in_idx) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: unique index nullability mismatch");
  }

  std::string_view* pk_cursor = pk_in_value ? &val_cursor : &key_cursor;
  if (Status st = KeyCodec::ForEachKeyCell(
          pk_cursor, pk_types, std::span<const bool>{},
          [&](size_t pk_pos, const KeyCodec::UnboxedKeyCell& cell) {
            for (size_t c = 0; c < covering_slots.size(); ++c) {
              if (!covering_slots[c].from_idx &&
                  covering_slots[c].pos == pk_pos) {
                WriteUnboxedKeyCellToVector(cell, &chunk->data(c), dst_row);
              }
            }
          });
      !st.ok()) {
    return st;
  }

  if (!key_cursor.empty() || !val_cursor.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: trailing bytes in index entry");
  }

  return Status::Ok();
}

// Translates SQL-space `[range_low, range_high]` bounds on the range column
// immediately following `base_prefix` into an exact half-open byte interval
// `[start_key, end_key)` for `Transaction::ScanRange`:
//
//   - No range bounds (prefix equality only):
//       `[base_prefix, PrefixUpperBound(base_prefix))` includes every trailing
//       column value (including NULLs) and PK tie-breaker under `base_prefix`.
//
//   - `ASC` range column (`0x00 || payload` for non-NULL, `0x01` for NULL):
//       * `start_key`: from `range_low` (inclusive -> `k_low`; exclusive ->
//         `PrefixUpperBound(k_low)` to skip composite suffixes sharing `k_low`).
//         If `range_low` is absent, `base_prefix`.
//       * `end_key`: from `range_high` (inclusive -> `PrefixUpperBound(k_high)`
//         so composite suffixes sharing `k_high` stay `< end_key`; exclusive ->
//         `k_high`). If `range_high` is absent, `base_prefix + '\x01'` excludes
//         trailing `ASC` NULLs (`0x01`) while covering all non-NULL (`0x00`) keys.
//
//   - `DESC` range column (`0xFE` for NULL FIRST, `0xFF || ~payload` for non-NULL):
//       Byte order is inverted relative to SQL value order, so SQL `range_high`
//       maps to the byte lower bound `start_key` and SQL `range_low` maps to the
//       byte upper bound `end_key`:
//       * `start_key`: from `range_high` (inclusive -> `k_start`; exclusive ->
//         `PrefixUpperBound(k_start)`). If `range_high` is absent,
//         `base_prefix + '\xFF'` seeks directly past `0xFE` NULL entries!
//       * `end_key`: from `range_low` (inclusive -> `PrefixUpperBound(k_end)`;
//         exclusive -> `k_end`). If `range_low` is absent,
//         `PrefixUpperBound(base_prefix)`.
//
// Empty or inverted SQL ranges (e.g. `x >= 30 AND x <= 20` or `x > 20 AND x < 20`)
// naturally produce `start_key >= end_key` (with non-empty `end_key`) and are
// pruned prior to sorting/coalescing.
std::pair<std::string, std::string> BuildRangeForBasePrefix(
    const std::string& base_prefix,
    const std::optional<ResolvedRangeBound>& range_low,
    const std::optional<ResolvedRangeBound>& range_high, bool rcol_is_desc,
    bool exclude_range_col_nulls = false) {
  if (!range_low.has_value() && !range_high.has_value()) {
    if (exclude_range_col_nulls) {
      if (!rcol_is_desc) {
        // `ASC` column: non-NULLs start with `0x00`, NULLs start with `0x01`.
        // `[base_prefix, base_prefix + '\x01')` excludes NULLs at storage seek.
        std::string end_key = base_prefix;
        end_key.push_back(static_cast<char>(KeyCodec::kNullMarker));
        return {base_prefix, std::move(end_key)};
      }
      // `DESC` column: NULLs start with `0xFE`, non-NULLs start with `0xFF`.
      // `[base_prefix + '\xFF', PrefixUpperBound(base_prefix))` skips NULLs.
      std::string start_key = base_prefix;
      start_key.push_back(static_cast<char>(~KeyCodec::kNonNullMarker));
      return {std::move(start_key), KeyCodec::PrefixUpperBound(base_prefix)};
    }
    return {base_prefix, KeyCodec::PrefixUpperBound(base_prefix)};
  }

  if (!rcol_is_desc) {
    std::string start_key;
    if (range_low.has_value()) {
      std::string k_low = base_prefix;
      KeyCodec::EncodeValueAsc(range_low->value, &k_low);
      start_key = range_low->inclusive ? std::move(k_low)
                                       : KeyCodec::PrefixUpperBound(k_low);
    } else {
      start_key = base_prefix;
    }

    std::string end_key;
    if (range_high.has_value()) {
      std::string k_high = base_prefix;
      KeyCodec::EncodeValueAsc(range_high->value, &k_high);
      end_key = range_high->inclusive ? KeyCodec::PrefixUpperBound(k_high)
                                      : std::move(k_high);
    } else {
      // One-sided lower bound (`col >= x` or `col > x`): stop right at the
      // `0x01` ASC NULL marker so NULLs never enter the scan.
      end_key = base_prefix;
      end_key.push_back(static_cast<char>(KeyCodec::kNullMarker));
    }

    return {std::move(start_key), std::move(end_key)};
  }

  // DESC column: SQL upper bound -> byte lower bound (`start_key`);
  //              SQL lower bound -> byte upper bound (`end_key`).
  std::string start_key;
  if (range_high.has_value()) {
    std::string k_start = base_prefix;
    KeyCodec::EncodeValueDesc(range_high->value, &k_start);
    start_key = range_high->inclusive ? std::move(k_start)
                                      : KeyCodec::PrefixUpperBound(k_start);
  } else {
    // One-sided lower bound (`col >= x` or `col > x`): seek directly to the
    // `0xFF` DESC non-NULL prefix so `0xFE` NULL entries are skipped at seek.
    start_key = base_prefix;
    start_key.push_back(static_cast<char>(~KeyCodec::kNonNullMarker));
  }

  std::string end_key;
  if (range_low.has_value()) {
    std::string k_end = base_prefix;
    KeyCodec::EncodeValueDesc(range_low->value, &k_end);
    end_key = range_low->inclusive ? KeyCodec::PrefixUpperBound(k_end)
                                   : std::move(k_end);
  } else {
    end_key = KeyCodec::PrefixUpperBound(base_prefix);
  }

  return {std::move(start_key), std::move(end_key)};
}

// Compares two half-open upper bounds where an empty string denotes `+infinity`
// (end of keyspace).
bool UpperBoundLess(const std::string& a, const std::string& b) noexcept {
  if (a.empty()) {
    return false;
  }
  if (b.empty()) {
    return true;
  }
  return a < b;
}

// Shared profile & RF telemetry flush used by both `PhysicalIndexScan::Close()`
// and `IndexScanWorkerSource::Close()`.
void FlushIndexScanProfile(detail::PipelineTelemetryTable* telemetry,
                           const PhysicalPlanNode* plan_node,
                           RocksPerfAccum* perf_accum,
                           uint64_t* local_rf_filtered_rows = nullptr) noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    if (local_rf_filtered_rows != nullptr) {
      *local_rf_filtered_rows = 0;
    }
    if (perf_accum != nullptr) {
      perf_accum->Reset();
    }
    return;
  }

  if (local_rf_filtered_rows != nullptr && *local_rf_filtered_rows > 0) {
    telemetry->AddRfFilteredRows(plan_node, *local_rf_filtered_rows);
    *local_rf_filtered_rows = 0;
  }

  if (perf_accum != nullptr && perf_accum->HasAny()) {
    telemetry->AddProfileStats(
        plan_node, perf_accum->io_wait_ms, /*lock_wait_ms=*/0.0,
        perf_accum->multiget_calls, perf_accum->multiget_keys,
        perf_accum->block_cache_hits, perf_accum->block_cache_misses,
        perf_accum->storage_bytes_read);
    perf_accum->Reset();
  }
}

// Non-owning immutable decode descriptor shared across `ExecuteMultiKeyPointBatch`
// and `ExecuteRangeScanBatch` for both serial `PhysicalIndexScan` and parallel
// `IndexScanWorkerSource`.
struct IndexDecodeContext {
  const TableCatalogEntry* table = nullptr;
  const IndexCatalogEntry* index = nullptr;  // nullptr for clustered PK scans
  bool is_covering = false;
  std::span<const uint32_t> projected_col_indices;
  std::span<const LogicalType> full_schema_types;
  std::span<const LogicalType> pk_types;
  std::span<const LogicalType> idx_types;
  const std::vector<bool>* idx_is_desc = nullptr;
  std::span<const PhysicalIndexScan::CoveringSlot> covering_slots;
  const Transaction* txn = nullptr;
  ScanReadOptions read_opts = kOltpScanReadOptions;
};

// Only track `point_keys_` + `batch_pk_keys_` when combined capacity exceeds
// 64 KiB so small OLTP index scans pay zero `OperatorMemoryPool` overhead.
constexpr uint64_t kIndexScanKeyTrackThresholdBytes = 64ULL << 10;

[[nodiscard]] uint64_t EstimateKeyVecBytes(
    const std::vector<std::string>& keys) noexcept {
  uint64_t bytes =
      static_cast<uint64_t>(keys.capacity()) * sizeof(std::string);
  for (const std::string& k : keys) {
    bytes += static_cast<uint64_t>(k.capacity());
  }
  return bytes;
}

[[nodiscard]] Status SyncKeyVecReservation(
    const std::vector<std::string>& point_keys,
    const std::vector<std::string>& batch_keys,
    TrackedReservation* keys_res) {
  if (keys_res == nullptr) {
    return Status::Ok();
  }
  const uint64_t total =
      EstimateKeyVecBytes(point_keys) + EstimateKeyVecBytes(batch_keys);
  const uint64_t target =
      (total > kIndexScanKeyTrackThresholdBytes) ? total : 0u;
  const uint64_t cur = keys_res->reserved_bytes();
  if (target > cur) {
    return keys_res->TryAdd(target - cur);
  }
  if (cur > target) {
    keys_res->Release(cur - target);
  }
  return Status::Ok();
}

// Encodes `resolved` point lookups into sorted, deduplicated RocksDB logical
// keys (`out_keys`), reversing order when `reverse_for_backward` is true.
[[nodiscard]] Status BuildSortedPointKeys(
    const TableCatalogEntry& table, uint32_t storage_id,
    const PhysicalIndexScanSpec& spec, const std::vector<bool>& idx_is_desc,
    std::span<const PhysicalIndexScan::ResolvedRange> resolved,
    bool reverse_for_backward, std::vector<std::string>* out_keys,
    TrackedReservation* keys_res = nullptr,
    const std::vector<std::string>* batch_keys = nullptr) {
  static const std::vector<std::string> kEmptyKeys;
  const std::vector<std::string>& other =
      (batch_keys != nullptr) ? *batch_keys : kEmptyKeys;
  auto clear_out_keys = [&]() noexcept {
    out_keys->clear();
    std::vector<std::string>().swap(*out_keys);
    (void)SyncKeyVecReservation(*out_keys, other, keys_res);
  };
  clear_out_keys();

  const uint64_t pre_total =
      static_cast<uint64_t>(resolved.size()) * sizeof(std::string) +
      EstimateKeyVecBytes(other);
  if (keys_res != nullptr && pre_total > kIndexScanKeyTrackThresholdBytes) {
    const uint64_t cur = keys_res->reserved_bytes();
    if (pre_total > cur) {
      if (Status st = keys_res->TryAdd(pre_total - cur); !st.ok()) {
        return st;
      }
    }
  }
  out_keys->reserve(resolved.size());

  for (const PhysicalIndexScan::ResolvedRange& rng : resolved) {
    bool has_null = false;
    for (const Value& eq_val : rng.eq_prefix) {
      if (eq_val.IsNull()) {
        has_null = true;
        break;
      }
    }
    if (has_null) {
      continue;
    }

    std::string encoded_key;
    if (!spec.index.has_value()) {
      if (rng.eq_prefix.size() != table.pk_col_indices.size()) {
        clear_out_keys();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: PK point lookup arity mismatch");
      }
      encoded_key = KeyCodec::EncodeTableLogicalKey(storage_id, rng.eq_prefix);
    } else {
      const IndexCatalogEntry& idx = *spec.index;
      if (!idx.is_unique || rng.eq_prefix.size() != idx.key_columns.size()) {
        clear_out_keys();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: secondary point lookup requires full unique "
            "key");
      }
      encoded_key = KeyCodec::EncodeIndexSearchPrefix(
          storage_id, idx.index_id, /*is_unique=*/true, rng.eq_prefix,
          idx_is_desc);
    }
    const bool large_key = (encoded_key.capacity() >= 4096u);
    out_keys->push_back(std::move(encoded_key));
    if (keys_res != nullptr &&
        (large_key || (out_keys->size() & 255u) == 0u)) {
      if (Status st = SyncKeyVecReservation(*out_keys, other, keys_res);
          !st.ok()) {
        clear_out_keys();
        return st;
      }
    }
  }

  if (out_keys->size() > 1) {
    std::sort(out_keys->begin(), out_keys->end());
    out_keys->erase(std::unique(out_keys->begin(), out_keys->end()),
                    out_keys->end());
    if (reverse_for_backward) {
      std::reverse(out_keys->begin(), out_keys->end());
    }
  }
  if (keys_res != nullptr) {
    if (Status st = SyncKeyVecReservation(*out_keys, other, keys_res);
        !st.ok()) {
      clear_out_keys();
      return st;
    }
  }
  return Status::Ok();
}

// Unified multi-key point-lookup `MultiGet` + decode kernel shared across:
//   1. `PhysicalIndexScan::BatchPointLookup` (BKA INLJ — sets
//      `out_key_to_output_row` to map each unique key to its decoded row slot),
//   2. `PhysicalIndexScan::GetDataPointLookup` (serial `slice_len > 1`),
//   3. `IndexScanWorkerSource::GetDataPointSlice` (parallel `POINT_MULTI_GET`).
//
// Appends surviving rows into `chunk` starting at `*io_row_count` and advances
// `*io_row_count` accordingly (supporting multi-slice accumulation in one chunk).
[[nodiscard]] Status ExecuteMultiKeyPointBatch(
    const IndexDecodeContext& ctx, std::span<const std::string_view> key_views,
    DataChunk* chunk, size_t* io_row_count,
    std::vector<std::string>* batch_pk_keys, RocksPerfAccum* perf_accum,
    std::vector<uint32_t>* out_key_to_output_row = nullptr,
    TrackedReservation* keys_res = nullptr,
    const std::vector<std::string>* point_keys = nullptr) {
  if (out_key_to_output_row != nullptr) {
    out_key_to_output_row->assign(key_views.size(),
                                  PhysicalIndexScan::kNoMatch);
  }
  if (key_views.empty()) {
    return Status::Ok();
  }

  if (perf_accum != nullptr) {
    perf_accum->RecordMultiGet(key_views.size());
  }
  auto lookup_res = ctx.txn->MultiGet(key_views, ctx.read_opts);
  if (!lookup_res.ok()) {
    return lookup_res.status();
  }
  const auto& lookup_vals = lookup_res.value();

  // 1. Primary Key lookup: decode each live base-table row directly.
  if (ctx.index == nullptr) {
    for (size_t i = 0; i < key_views.size(); ++i) {
      if (!lookup_vals[i].has_value()) {
        continue;
      }
      if (Status st = DecodeLiveRowToChunk(
              *lookup_vals[i], *ctx.table, ctx.full_schema_types,
              ctx.projected_col_indices, chunk, *io_row_count);
          !st.ok()) {
        return st;
      }
      if (out_key_to_output_row != nullptr) {
        (*out_key_to_output_row)[i] = static_cast<uint32_t>(*io_row_count);
      }
      ++(*io_row_count);
    }
    return Status::Ok();
  }

  // 2. Covering unique secondary index: decode straight from `(key, value)`
  //    without touching base-table rows.
  if (ctx.is_covering) {
    for (size_t i = 0; i < key_views.size(); ++i) {
      if (!lookup_vals[i].has_value()) {
        continue;
      }

      if (!ctx.projected_col_indices.empty()) {
        if (Status st = DecodeCoveringIndexEntryToChunk(
                key_views[i], *lookup_vals[i], /*is_unique=*/true,
                ctx.idx_types, *ctx.idx_is_desc, ctx.pk_types,
                ctx.covering_slots, chunk, *io_row_count);
            !st.ok()) {
          return st;
        }
      }

      if (out_key_to_output_row != nullptr) {
        (*out_key_to_output_row)[i] = static_cast<uint32_t>(*io_row_count);
      }
      ++(*io_row_count);
    }
    return Status::Ok();
  }

  // 3. Non-covering unique secondary index: decode all surviving PKs in exact
  //    input key order and issue ONE batched `Transaction::MultiGet` for base
  //    table rows.
  batch_pk_keys->clear();
  batch_pk_keys->reserve(key_views.size());
  std::vector<uint32_t> hit_key_indices;
  if (out_key_to_output_row != nullptr) {
    hit_key_indices.reserve(key_views.size());
  }

  const uint32_t read_sid =
      ctx.table->effective_storage_id_for_read_ts(ctx.txn->read_ts());
  for (size_t i = 0; i < key_views.size(); ++i) {
    if (!lookup_vals[i].has_value()) {
      continue;
    }

    std::string table_pk_key;
    if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
            read_sid, key_views[i], *lookup_vals[i], /*is_unique=*/true,
            ctx.idx_types, *ctx.idx_is_desc, ctx.pk_types, &table_pk_key);
        !st.ok()) {
      return st;
    }

    batch_pk_keys->push_back(std::move(table_pk_key));
    if (out_key_to_output_row != nullptr) {
      hit_key_indices.push_back(static_cast<uint32_t>(i));
    }
  }

  if (batch_pk_keys->empty()) {
    return Status::Ok();
  }
  if (keys_res != nullptr) {
    static const std::vector<std::string> kEmptyKeys;
    const std::vector<std::string>& pks =
        (point_keys != nullptr) ? *point_keys : kEmptyKeys;
    if (Status st = SyncKeyVecReservation(pks, *batch_pk_keys, keys_res);
        !st.ok()) {
      batch_pk_keys->clear();
      return st;
    }
  }

  std::vector<std::string_view> pk_views;
  pk_views.reserve(batch_pk_keys->size());
  for (const std::string& pk : *batch_pk_keys) {
    pk_views.emplace_back(pk);
  }

  if (perf_accum != nullptr) {
    perf_accum->RecordMultiGet(pk_views.size());
  }
  auto base_res = ctx.txn->MultiGet(pk_views, ctx.read_opts);
  if (!base_res.ok()) {
    return base_res.status();
  }
  const auto& base_rows = base_res.value();

  for (size_t i = 0; i < base_rows.size(); ++i) {
    if (!base_rows[i].has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: secondary index entry references missing table "
          "row");
    }

    if (Status st = DecodeLiveRowToChunk(
            *base_rows[i], *ctx.table, ctx.full_schema_types,
            ctx.projected_col_indices, chunk, *io_row_count);
        !st.ok()) {
      return st;
    }
    if (out_key_to_output_row != nullptr) {
      (*out_key_to_output_row)[hit_key_indices[i]] =
          static_cast<uint32_t>(*io_row_count);
    }
    ++(*io_row_count);
  }
  return Status::Ok();
}

// Unified range-scan decode + Runtime Filter retry kernel shared across serial
// `PhysicalIndexScan::GetDataRangeScan` and parallel
// `IndexScanWorkerSource::GetDataRangeMorsel`.
//
// Invariants:
//   - Runs the `while (true)` RF retry loop internally so 100%-filtered chunks
//     never leak out as empty `HAVE_MORE_OUTPUT`.
//   - Checks cooperative cancellation before each batch and periodically during
//     long scans, invoking `on_cancelled()` to deterministically tear down
//     active iterators / `DynamicRangeQueue` slots before returning
//     `QUERY_CANCELED`.
//   - Invokes `on_batch_keys_collected()` strictly BEFORE the non-covering base
//     table `MultiGet` so parallel `MaybeSplitActive` overlaps work stealing
//     with base-row I/O.
template <typename EnsureValidIterFn, typename OnRowAdvancedFn,
          typename OnBatchKeysCollectedFn, typename OnCancelledFn>
[[nodiscard]] Result<SourceResult> ExecuteRangeScanBatch(
    const IndexDecodeContext& ctx, size_t batch_cap,
    std::span<const ActiveRuntimeFilter> active_rfs,
    const ExecContext* exec_ctx, DataChunk* chunk,
    std::vector<std::string>* batch_pk_keys, std::string* rf_jsonb_scratch,
    RocksPerfAccum* perf_accum, uint64_t* out_rf_filtered_rows,
    EnsureValidIterFn&& ensure_valid_iter, OnRowAdvancedFn&& on_row_advanced,
    OnBatchKeysCollectedFn&& on_batch_keys_collected,
    OnCancelledFn&& on_cancelled,
    TrackedReservation* keys_res = nullptr,
    const std::vector<std::string>* point_keys = nullptr,
    int64_t* budget_last_clock_ns = nullptr,
    uint32_t* budget_chunk_counter = nullptr) {
  constexpr size_t kRangeCancelStride = 256;
  static const std::vector<std::string> kEmptyKeys;
  const std::vector<std::string>& pkeys =
      (point_keys != nullptr) ? *point_keys : kEmptyKeys;
  auto clear_batch_pk_keys = [&]() noexcept {
    batch_pk_keys->clear();
    std::vector<std::string>().swap(*batch_pk_keys);
    (void)SyncKeyVecReservation(pkeys, *batch_pk_keys, keys_res);
  };

  while (true) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        clear_batch_pk_keys();
        on_cancelled();
        return st;
      }
    }

    chunk->Reset();

    auto first_it_res = ensure_valid_iter();
    if (!first_it_res.ok()) {
      clear_batch_pk_keys();
      on_cancelled();
      return first_it_res.status();
    }
    TxnIterator* it = first_it_res.value();
    if (it == nullptr) {
      return SourceResult::FINISHED;
    }

    if (ctx.index != nullptr && !ctx.is_covering) {
      // Non-covering secondary index range scan: collect up to `batch_cap` PKs
      // across ranges in exact index order, invoke `on_batch_keys_collected()`
      // (parallel split hook) BEFORE base-table I/O, then fetch base rows via
      // ONE batched `Transaction::MultiGet`.
      batch_pk_keys->clear();
      if (keys_res != nullptr) {
        const uint64_t pre_total =
            EstimateKeyVecBytes(pkeys) +
            static_cast<uint64_t>(batch_cap) * sizeof(std::string);
        if (pre_total > kIndexScanKeyTrackThresholdBytes) {
          const uint64_t cur = keys_res->reserved_bytes();
          if (pre_total > cur) {
            if (Status st = keys_res->TryAdd(pre_total - cur); !st.ok()) {
              clear_batch_pk_keys();
              on_cancelled();
              return st;
            }
          }
        }
      }
      batch_pk_keys->reserve(batch_cap);

      uint64_t unsynced_pk_bytes = 0u;
      while (batch_pk_keys->size() < batch_cap) {
        if ((batch_pk_keys->size() % kRangeCancelStride) == 0 &&
            batch_pk_keys->size() > 0 && exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            clear_batch_pk_keys();
            on_cancelled();
            return st;
          }
        }

        auto it_res = ensure_valid_iter();
        if (!it_res.ok()) {
          clear_batch_pk_keys();
          on_cancelled();
          return it_res.status();
        }
        it = it_res.value();
        if (it == nullptr) {
          break;
        }

        const uint32_t read_sid =
            ctx.table->effective_storage_id_for_read_ts(ctx.txn->read_ts());
        std::string table_pk_key;
        if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
                read_sid, it->LogicalKey(), it->Value(), ctx.index->is_unique,
                ctx.idx_types, *ctx.idx_is_desc, ctx.pk_types, &table_pk_key);
            !st.ok()) {
          clear_batch_pk_keys();
          on_cancelled();
          return st;
        }

        const uint64_t pk_cap =
            static_cast<uint64_t>(table_pk_key.capacity());
        batch_pk_keys->push_back(std::move(table_pk_key));
        unsynced_pk_bytes += pk_cap;
        if (keys_res != nullptr &&
            (pk_cap >= 4096u || unsynced_pk_bytes >= 4096u ||
             (batch_pk_keys->size() & 63u) == 0u)) {
          if (Status st =
                  SyncKeyVecReservation(pkeys, *batch_pk_keys, keys_res);
              !st.ok()) {
            clear_batch_pk_keys();
            on_cancelled();
            return st;
          }
          unsynced_pk_bytes = 0u;
        }
        on_row_advanced();

        it->Next();
        if (!it->status().ok()) {
          Status err = it->status();
          clear_batch_pk_keys();
          on_cancelled();
          return err;
        }
      }

      on_batch_keys_collected();

      if (batch_pk_keys->empty()) {
        clear_batch_pk_keys();
        return SourceResult::FINISHED;
      }
      if (keys_res != nullptr) {
        if (Status st =
                SyncKeyVecReservation(pkeys, *batch_pk_keys, keys_res);
            !st.ok()) {
          clear_batch_pk_keys();
          on_cancelled();
          return st;
        }
      }

      std::vector<std::string_view> pk_views;
      pk_views.reserve(batch_pk_keys->size());
      for (const std::string& pk : *batch_pk_keys) {
        pk_views.emplace_back(pk);
      }

      if (perf_accum != nullptr) {
        perf_accum->RecordMultiGet(pk_views.size());
      }
      const ScanReadOptions base_opts =
          (exec_ctx != nullptr && exec_ctx->IsWorkloadDemoted())
              ? kOlapScanReadOptions
              : ctx.read_opts;
      auto base_res = ctx.txn->MultiGet(pk_views, base_opts);
      if (!base_res.ok()) {
        clear_batch_pk_keys();
        on_cancelled();
        return base_res.status();
      }
      const auto& base_rows = base_res.value();

      for (size_t r = 0; r < base_rows.size(); ++r) {
        if (!base_rows[r].has_value()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalIndexScan: secondary index entry references missing "
              "table row");
        }
        if (Status st = DecodeLiveRowToChunk(
                *base_rows[r], *ctx.table, ctx.full_schema_types,
                ctx.projected_col_indices, chunk, r);
            !st.ok()) {
          return st;
        }
      }
      chunk->SetCardinality(base_rows.size());
    } else {
      // Primary Key and covering secondary index range scans decode directly
      // from `TxnIterator` with zero extra base-table lookups.
      size_t row_count = 0;
      while (row_count < batch_cap) {
        if ((row_count % kRangeCancelStride) == 0 && row_count > 0 &&
            exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            on_cancelled();
            return st;
          }
        }

        auto it_res = ensure_valid_iter();
        if (!it_res.ok()) {
          return it_res.status();
        }
        it = it_res.value();
        if (it == nullptr) {
          break;
        }

        if (ctx.index == nullptr) {
          if (Status st = DecodeLiveRowToChunk(
                  it->Value(), *ctx.table, ctx.full_schema_types,
                  ctx.projected_col_indices, chunk, row_count);
              !st.ok()) {
            return st;
          }
          ++row_count;
        } else if (ctx.projected_col_indices.empty()) {
          ++row_count;
        } else {
          if (Status st = DecodeCoveringIndexEntryToChunk(
                  it->LogicalKey(), it->Value(), ctx.index->is_unique,
                  ctx.idx_types, *ctx.idx_is_desc, ctx.pk_types,
                  ctx.covering_slots, chunk, row_count);
              !st.ok()) {
            return st;
          }
          ++row_count;
        }
        on_row_advanced();

        it->Next();
        if (!it->status().ok()) {
          on_cancelled();
          return it->status();
        }
      }

      on_batch_keys_collected();

      if (row_count == 0) {
        return SourceResult::FINISHED;
      }
      chunk->SetCardinality(row_count);
    }

    if (exec_ctx != nullptr && exec_ctx->state.workload_budget != nullptr &&
        chunk->size() > 0) {
      exec_ctx->state.workload_budget->OnBatchCheckpoint(
          chunk->size(), /*spilled_now=*/false, budget_last_clock_ns,
          budget_chunk_counter);
    }

    if (scan_detail::ApplyRuntimeFiltersToChunk(
            active_rfs, chunk, rf_jsonb_scratch, out_rf_filtered_rows)) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }
}

}  // namespace

PhysicalIndexScan::PhysicalIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, PhysicalIndexScanSpec spec,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    const ExecContext* exec_ctx, std::vector<RuntimeFilterProbeSpec> rf_probes,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, size_t max_batch_rows,
    bool preserve_order, std::optional<ScanReadOptions> read_opts_override)
    : table_(std::move(table)),
      spec_(std::move(spec)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                /*is_spillable=*/false)),
      keys_res_(&tracker_),
      rf_probes_(std::move(rf_probes)),
      telemetry_(telemetry),
      plan_node_(plan_node),
      max_batch_rows_(max_batch_rows),
      preserve_order_(preserve_order),
      read_opts_(
          read_opts_override.has_value()
              ? *read_opts_override
              : scan_detail::SelectScanReadOptions(
                    plan_node, /*is_parallel=*/false,
                    /*null_plan_is_cold=*/
                    !(spec_.AllPointLookups() &&
                      spec_.ranges.size() <
                          static_cast<size_t>(
                              scan_detail::kColdScanCacheBypassRows)))),
      has_read_opts_override_(read_opts_override.has_value()) {
  if (table_ == nullptr) {
    return;
  }

  full_schema_types_.reserve(table_->columns.size());
  for (const ColumnDef& col : table_->columns) {
    full_schema_types_.push_back(col.type);
  }

  output_types_.reserve(projected_col_indices_.size());
  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx < table_->columns.size()) {
      output_types_.push_back(table_->columns[col_idx].type);
    } else {
      output_types_.push_back(LogicalType{TypeId::INVALID});
    }
  }

  pk_types_.reserve(table_->pk_col_indices.size());
  for (uint32_t pk_col : table_->pk_col_indices) {
    if (pk_col < table_->columns.size()) {
      pk_types_.push_back(table_->columns[pk_col].type);
    }
  }

  if (spec_.index.has_value()) {
    const IndexCatalogEntry& idx = *spec_.index;
    idx_types_.reserve(idx.key_columns.size());
    idx_is_desc_.reserve(idx.key_columns.size());

    for (const IndexColumnDef& kc : idx.key_columns) {
      if (kc.col_idx < table_->columns.size()) {
        idx_types_.push_back(table_->columns[kc.col_idx].type);
      } else {
        idx_types_.push_back(LogicalType{TypeId::INVALID});
      }
      idx_is_desc_.push_back(kc.is_desc);
    }

    // Precompute direct `(idx_vals | pk_vals)` slot mapping for covering scans
    // so `GetData` extracts projected columns without base-table lookups.
    if (spec_.is_covering) {
      covering_slots_.reserve(projected_col_indices_.size());
      for (uint32_t col_idx : projected_col_indices_) {
        bool found = false;
        for (size_t k = 0; k < idx.key_columns.size(); ++k) {
          if (idx.key_columns[k].col_idx == col_idx) {
            covering_slots_.push_back(CoveringSlot{true, k});
            found = true;
            break;
          }
        }
        if (!found) {
          for (size_t p = 0; p < table_->pk_col_indices.size(); ++p) {
            if (table_->pk_col_indices[p] == col_idx) {
              covering_slots_.push_back(CoveringSlot{false, p});
              found = true;
              break;
            }
          }
        }
        if (!found) {
          covering_slots_valid_ = false;
          break;
        }
      }
    }
  }
}

PhysicalIndexScan::~PhysicalIndexScan() { Close(); }

void PhysicalIndexScan::Close() noexcept {
  iter_.reset();
  batch_pk_keys_.clear();
  std::vector<std::string>().swap(batch_pk_keys_);
  point_keys_.clear();
  std::vector<std::string>().swap(point_keys_);
  keys_res_.Reset();
  active_rfs_.clear();
  rf_resolved_ = false;
  rf_always_false_ = false;
  FlushIndexScanProfile(telemetry_, plan_node_, &perf_accum_);
}

bool PhysicalIndexScan::IsSinglePointLookupSpec() const noexcept {
  // BKA probing batches a whole outer chunk against one unique full-key lookup
  // (preserving BKA even when Runtime Filters are attached by evaluating them
  // via non-slicing mask remapping inside `BatchPointLookup()`).
  if (table_ == nullptr) {
    return false;
  }

  if (spec_.ranges.size() != 1u) {
    return false;
  }

  const PhysicalIndexScanRange& rng = spec_.ranges[0];
  if (!rng.is_point_lookup || rng.range_low.has_value() ||
      rng.range_high.has_value() || rng.eq_prefix_exprs.empty()) {
    return false;
  }

  if (!spec_.index.has_value()) {
    // Hidden `_rowid` tables cannot be addressed by full PK equality in SQL.
    return !table_->has_hidden_rowid &&
           rng.eq_prefix_exprs.size() == table_->pk_col_indices.size();
  }

  return spec_.index->is_unique &&
         rng.eq_prefix_exprs.size() == spec_.index->key_columns.size();
}

Status PhysicalIndexScan::BatchPointLookup(
    std::span<const Vector> eq_key_vecs, size_t outer_count,
    DataChunk* out_inner_chunk, std::vector<uint32_t>* out_outer_to_inner_row,
    uint64_t* out_total_hits) {
  // 1. Validate all `GetData()` preconditions upfront so BKA inherits the
  //    exact same schema, snapshot, covering-slot, and capacity safety checks.
  if (table_ == nullptr || txn_ == nullptr || out_inner_chunk == nullptr ||
      out_outer_to_inner_row == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup called with null argument");
  }

  if (!IsSinglePointLookupSpec()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup requires a single-range full-key "
        "unique point lookup spec");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan::BatchPointLookup: projected column index out of "
          "bounds");
    }
  }

  if (out_inner_chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: chunk column count mismatch");
  }

  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: invalid covering index slot "
        "mapping");
  }

  const size_t key_arity = spec_.ranges[0].eq_prefix_exprs.size();
  if (eq_key_vecs.size() != key_arity) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: key vector arity mismatch");
  }

  if (outer_count > out_inner_chunk->capacity()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: outer_count exceeds "
        "out_inner_chunk capacity");
  }

  out_inner_chunk->Reset();
  out_outer_to_inner_row->assign(outer_count, kNoMatch);
  if (out_total_hits != nullptr) {
    *out_total_hits = 0;
  }

  if (outer_count == 0) {
    return Status::Ok();
  }

  // 1b. Resolve attached Runtime Filters lazily once per scan lifecycle. If
  //     any filter is proven `AlwaysFalse` (empty / all-NULL build side),
  //     short-circuit before issuing any RocksDB `MultiGet` lookups.
  if (!rf_probes_.empty() && !rf_resolved_) {
    rf_always_false_ = scan_detail::ResolveActiveRuntimeFilters(
        rf_probes_, output_types_.size(), exec_ctx_, &active_rfs_);
    rf_resolved_ = true;
  }
  if (rf_always_false_) {
    return Status::Ok();
  }

  // 2. Encode non-NULL outer probe keys and deduplicate identical logical keys
  //    so duplicate outer join keys share one RocksDB lookup and one decoded
  //    inner row inside `out_inner_chunk`.
  std::vector<std::string> unique_keys;
  unique_keys.reserve(outer_count);

  std::unordered_map<std::string, uint32_t> key_to_unique;
  key_to_unique.reserve(outer_count);

  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  std::vector<uint32_t> outer_to_unique(outer_count, kNoMatch);
  std::vector<Value> key_vals(key_arity);

  for (size_t r = 0; r < outer_count; ++r) {
    bool has_null = false;
    for (size_t k = 0; k < key_arity; ++k) {
      Value v = eq_key_vecs[k].GetValue(r);
      if (v.IsNull()) {
        has_null = true;
        break;
      }
      key_vals[k] = std::move(v);
    }
    if (has_null) {
      continue;
    }

    std::string encoded_key =
        !spec_.index.has_value()
            ? KeyCodec::EncodeTableLogicalKey(read_sid, key_vals)
            : KeyCodec::EncodeIndexSearchPrefix(read_sid, spec_.index->index_id,
                                                /*is_unique=*/true, key_vals,
                                                idx_is_desc_);

    auto [it, inserted] = key_to_unique.emplace(
        encoded_key, static_cast<uint32_t>(unique_keys.size()));
    if (inserted) {
      unique_keys.push_back(std::move(encoded_key));
    }
    outer_to_unique[r] = it->second;
  }

  if (unique_keys.empty()) {
    return Status::Ok();
  }

  ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);

  // 3. Issue a single sorted/deduplicated `Transaction::MultiGet` batch for all
  //    distinct probe keys via the unified multi-key decode kernel (preserving
  //    SSI SIRead locks, RYOW visibility, and exact `unique_to_inner` mapping).
  std::vector<std::string_view> unique_views;
  unique_views.reserve(unique_keys.size());
  for (const std::string& k : unique_keys) {
    unique_views.emplace_back(k);
  }

  const ScanReadOptions eff_read_opts =
      (!has_read_opts_override_ &&
       ((exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted()) ||
        unique_keys.size() >=
            static_cast<size_t>(scan_detail::kColdScanCacheBypassRows)))
          ? kOlapScanReadOptions
          : read_opts_;

  const IndexDecodeContext decode_ctx{
      table_.get(),
      spec_.index.has_value() ? &(*spec_.index) : nullptr,
      spec_.is_covering,
      projected_col_indices_,
      full_schema_types_,
      pk_types_,
      idx_types_,
      &idx_is_desc_,
      covering_slots_,
      txn_,
      eff_read_opts,
  };

  std::vector<uint32_t> unique_to_inner;
  size_t inner_row_count = 0;
  if (Status st = ExecuteMultiKeyPointBatch(
          decode_ctx, unique_views, out_inner_chunk, &inner_row_count,
          &batch_pk_keys_, telemetry_ != nullptr ? &perf_accum_ : nullptr,
          &unique_to_inner, &keys_res_, &point_keys_);
      !st.ok()) {
    return st;
  }

  out_inner_chunk->SetCardinality(inner_row_count);

  // 3b. Evaluate active Runtime Filters over `out_inner_chunk` WITHOUT slicing
  //     in-place so `unique_to_inner` / `out_outer_to_inner_row` indices stay
  //     1:1 aligned with `out_inner_chunk` and `inner_filter_passed_`.
  std::vector<uint8_t> inner_rf_passed;
  if (!active_rfs_.empty() && inner_row_count > 0) {
    SelectionVector rf_sel;
    uint32_t surviving_count = 0;
    scan_detail::RunRuntimeFilterCascadeMask(
        *out_inner_chunk, active_rfs_, &rf_sel, &surviving_count,
        &rf_jsonb_scratch_);
    inner_rf_passed.assign(inner_row_count, 0u);
    for (uint32_t i = 0; i < surviving_count; ++i) {
      const uint32_t idx = rf_sel.indices[i];
      if (idx < inner_row_count) {
        inner_rf_passed[idx] = 1u;
      }
    }
  }

  // 4. Map every outer row to its deduplicated inner row slot and compute the
  //    exact pre-dedup hit count for `EXPLAIN ANALYZE` `actual_rows` parity,
  //    remapping any RF-rejected inner row to `kNoMatch`.
  uint64_t total_hits = 0;
  uint64_t rf_filtered_hits = 0;
  for (size_t r = 0; r < outer_count; ++r) {
    const uint32_t u = outer_to_unique[r];
    if (u == kNoMatch) {
      continue;
    }
    const uint32_t inner_row = unique_to_inner[u];
    if (inner_row != kNoMatch) {
      if (!inner_rf_passed.empty() && inner_rf_passed[inner_row] == 0u) {
        (*out_outer_to_inner_row)[r] = kNoMatch;
        ++rf_filtered_hits;
        continue;
      }
      (*out_outer_to_inner_row)[r] = inner_row;
      ++total_hits;
    }
  }

  if (rf_filtered_hits > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, rf_filtered_hits);
  }

  if (out_total_hits != nullptr) {
    *out_total_hits = total_hits;
  }

  if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr &&
      outer_count > 0) {
    exec_ctx_->state.workload_budget->OnBatchCheckpoint(
        outer_count, /*spilled_now=*/false, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }
  return Status::Ok();
}

void PhysicalIndexScan::ResetForResolvedRanges(
    std::vector<ResolvedRange> ranges) noexcept {
  iter_.reset();
  point_keys_.clear();
  point_cursor_ = 0;
  batch_pk_keys_.clear();
  (void)SyncKeyVecReservation(point_keys_, batch_pk_keys_, &keys_res_);
  scan_ranges_.clear();
  range_cursor_ = 0;
  active_rfs_.clear();
  rf_resolved_ = false;
  rf_always_false_ = false;
  initialized_ = false;
  resolved_ranges_ = std::move(ranges);
  bounds_evaluated_ = true;
}

bool PhysicalIndexScan::AllResolvedPointLookups() const noexcept {
  if (resolved_ranges_.empty()) {
    return false;
  }
  for (const ResolvedRange& rng : resolved_ranges_) {
    if (!rng.is_point_lookup) {
      return false;
    }
  }
  return true;
}

Status PhysicalIndexScan::EvaluateSpecRanges(const PhysicalIndexScanSpec& spec,
                                             const ExecContext* exec_ctx,
                                             std::vector<ResolvedRange>* out) {
  out->clear();
  out->reserve(spec.ranges.size());

  DataChunk single_row;
  single_row.Initialize(std::vector<LogicalType>{}, 1);
  single_row.SetCardinality(1);

  auto eval_bound_expr = [&](const PhysicalExpr* expr) -> Result<Value> {
    if (expr == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: null PhysicalExpr inside PhysicalIndexScanSpec");
    }

    Vector out_vec(expr->return_type, 1);
    if (Status st =
            ExpressionExecutor::Evaluate(*expr, single_row, &out_vec, exec_ctx);
        !st.ok()) {
      return st;
    }
    return out_vec.GetValue(0);
  };

  // Evaluate each `PhysicalIndexScanRange` independently so a NULL bound in one `IN`
  // or `OR` branch drops only that branch without suppressing sibling matches.
  for (const PhysicalIndexScanRange& rng : spec.ranges) {
    ResolvedRange resolved;
    resolved.is_point_lookup = rng.is_point_lookup;
    resolved.exclude_range_col_nulls = rng.exclude_range_col_nulls;
    resolved.eq_prefix.reserve(rng.eq_prefix_exprs.size());

    bool branch_has_null = false;
    for (const auto& eq_expr : rng.eq_prefix_exprs) {
      auto val_res = eval_bound_expr(eq_expr.get());
      if (!val_res.ok()) {
        return val_res.status();
      }
      if (val_res.value().IsNull()) {
        branch_has_null = true;
        break;
      }
      resolved.eq_prefix.push_back(std::move(val_res.value()));
    }

    if (branch_has_null) {
      continue;
    }

    if (rng.range_low.has_value()) {
      auto low_res = eval_bound_expr(rng.range_low->expr.get());
      if (!low_res.ok()) {
        return low_res.status();
      }
      if (low_res.value().IsNull()) {
        continue;
      }
      resolved.range_low = ResolvedRangeBound{
          std::move(low_res.value()),
          rng.range_low->inclusive,
      };
    }

    if (rng.range_high.has_value()) {
      auto high_res = eval_bound_expr(rng.range_high->expr.get());
      if (!high_res.ok()) {
        return high_res.status();
      }
      if (high_res.value().IsNull()) {
        continue;
      }
      resolved.range_high = ResolvedRangeBound{
          std::move(high_res.value()),
          rng.range_high->inclusive,
      };
    }

    out->push_back(std::move(resolved));
  }

  return Status::Ok();
}

Status PhysicalIndexScan::EnsureBoundsEvaluated() {
  if (!bounds_evaluated_) {
    if (Status st = EvaluateSpecRanges(spec_, exec_ctx_, &resolved_ranges_);
        !st.ok()) {
      return st;
    }
    bounds_evaluated_ = true;
  }

  // Decouple Runtime Filter resolution from `bounds_evaluated_` so non-BKA
  // INLJ probes that install pre-evaluated bounds via `ResetForResolvedRanges()`
  // (`bounds_evaluated_ = true`, `rf_resolved_ = false`) still resolve
  // `active_rfs_`, tighten ranges, and short-circuit on `IsAlwaysFalse()`.
  if (!rf_probes_.empty() && !rf_resolved_) {
    ApplyRuntimeFiltersToResolvedRanges();
    rf_resolved_ = true;
  }

  return Status::Ok();
}

namespace {

// Shared Runtime Filter resolution, exact IN-list point-lookup tightening
// (strictly on full PK or full UNIQUE indexes with `spec.ranges.size() == 1`
// and `eq_prefix.size() + 1 == key_cols.size()`), and Min/Max range tightening
// invoked identically by sequential `ApplyRuntimeFiltersToResolvedRanges()`
// and parallel `ApplyRuntimeFiltersToRangesCopy()`.
void ApplyRuntimeFiltersToRangesShared(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    size_t output_col_count, const ExecContext* exec_ctx,
    const std::vector<RuntimeFilterProbeSpec>& rf_probes,
    std::vector<PhysicalIndexScan::ResolvedRange>* resolved_ranges,
    std::vector<PhysicalIndexScan::ActiveRuntimeFilter>* active_rfs,
    std::string* jsonb_scratch) {
  if (scan_detail::ResolveActiveRuntimeFilters(
          rf_probes, output_col_count, exec_ctx, active_rfs)) {
    // Empty or all-NULL build side: short-circuit with 0 RocksDB seeks!
    resolved_ranges->clear();
    return;
  }

  if (active_rfs->empty() || resolved_ranges->empty()) {
    return;
  }

  // Extract ordered index key column table indices (PK or secondary index).
  std::vector<uint32_t> key_cols;
  if (!spec.index.has_value()) {
    key_cols = table.pk_col_indices;
  } else {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  }

  const bool is_full_unique_index =
      (!spec.index.has_value() && !table.has_hidden_rowid) ||
      (spec.index.has_value() && spec.index->is_unique);
  const bool single_input_range =
      (spec.ranges.size() == 1 && resolved_ranges->size() == 1);

  std::vector<PhysicalIndexScan::ResolvedRange> surviving;
  surviving.reserve(resolved_ranges->size());

  for (PhysicalIndexScan::ResolvedRange& rng : *resolved_ranges) {
    bool pruned = false;

    // 1. Prune every equality-prefix column against matching single-column RFs
    //    (dense bitset / exact IN-list / Min-Max / Blocked Bloom).
    for (size_t i = 0; i < rng.eq_prefix.size() && i < key_cols.size(); ++i) {
      const uint32_t kcol = key_cols[i];
      for (const auto& rf : *active_rfs) {
        if (!rf.IsComposite() && rf.table_col_idx == kcol &&
            !rf.state->MayContainValue(rng.eq_prefix[i], jsonb_scratch)) {
          pruned = true;
          break;
        }
      }
      if (pruned) {
        break;
      }
    }
    if (pruned) {
      continue;
    }

    // 2. Exact IN-list point-lookup tightening:
    //    Convert a single non-point range into sorted `is_point_lookup = true`
    //    lookups (executed via ONE batched `Transaction::MultiGet`) STRICTLY
    //    when:
    //      - `spec.ranges.size() == 1 && resolved_ranges->size() == 1`
    //      - `!rng.is_point_lookup`
    //      - full PK (no hidden `_rowid`) or full `UNIQUE` index
    //      - exact RF targets the final key column (`eq_prefix.size() + 1 ==
    //        key_cols.size()`), so `InitPointLookups()`'s full-unique-key
    //        invariant holds unconditionally!
    if (single_input_range && !rng.is_point_lookup && is_full_unique_index &&
        rng.eq_prefix.size() + 1u == key_cols.size()) {
      const uint32_t rcol = key_cols[rng.eq_prefix.size()];
      const PhysicalIndexScan::ActiveRuntimeFilter* exact_rf = nullptr;
      for (const auto& rf : *active_rfs) {
        if (!rf.IsComposite() && rf.table_col_idx == rcol &&
            rf.state->exact_in_list_enabled &&
            !rf.state->exact_values.empty()) {
          if (exact_rf == nullptr ||
              rf.state->exact_values.size() <
                  exact_rf->state->exact_values.size()) {
            exact_rf = &rf;
          }
        }
      }

      if (exact_rf != nullptr) {
        std::vector<Value> matched_vals;
        matched_vals.reserve(exact_rf->state->exact_values.size());
        for (const Value& v : exact_rf->state->exact_values) {
          if (v.IsNull()) {
            continue;
          }
          if (rng.range_low.has_value()) {
            const int cmp = CompareNonNullPgValues(v, rng.range_low->value);
            if (cmp < 0 || (cmp == 0 && !rng.range_low->inclusive)) {
              continue;
            }
          }
          if (rng.range_high.has_value()) {
            const int cmp = CompareNonNullPgValues(v, rng.range_high->value);
            if (cmp > 0 || (cmp == 0 && !rng.range_high->inclusive)) {
              continue;
            }
          }
          bool passes_all = true;
          for (const auto& other_rf : *active_rfs) {
            if (!other_rf.IsComposite() && other_rf.table_col_idx == rcol &&
                !other_rf.state->MayContainValue(v, jsonb_scratch)) {
              passes_all = false;
              break;
            }
          }
          if (passes_all) {
            matched_vals.push_back(v);
          }
        }

        // Order point lookups to match `spec.scan_direction` (and secondary
        // key column direction when present) for order-preserving scans.
        const bool col_desc =
            (spec.index.has_value() &&
             rng.eq_prefix.size() < spec.index->key_columns.size() &&
             spec.index->key_columns[rng.eq_prefix.size()].is_desc);
        const bool effective_desc =
            (spec.scan_direction == ScanDirection::BACKWARD) ? !col_desc
                                                             : col_desc;
        if (effective_desc) {
          std::reverse(matched_vals.begin(), matched_vals.end());
        }

        surviving.reserve(matched_vals.size());
        for (Value& v : matched_vals) {
          PhysicalIndexScan::ResolvedRange pt;
          pt.eq_prefix = rng.eq_prefix;
          pt.eq_prefix.push_back(std::move(v));
          pt.is_point_lookup = true;
          surviving.push_back(std::move(pt));
        }
        continue;
      }
    }

    // 3. Tighten the leading range column's `[range_low, range_high]` bounds
    //    using exact Min/Max (strictly preserving `inclusive = false` on ties).
    if (!rng.is_point_lookup && rng.eq_prefix.size() < key_cols.size()) {
      const uint32_t rcol = key_cols[rng.eq_prefix.size()];
      for (const auto& rf : *active_rfs) {
        if (rf.IsComposite() || rf.table_col_idx != rcol ||
            !rf.state->min_max_valid) {
          continue;
        }
        if (!rng.range_low.has_value() ||
            CompareNonNullPgValues(rf.state->min_val, rng.range_low->value) >
                0) {
          rng.range_low = PhysicalIndexScan::ResolvedRangeBound{
              rf.state->min_val, /*inclusive=*/true};
        }
        if (!rng.range_high.has_value() ||
            CompareNonNullPgValues(rf.state->max_val, rng.range_high->value) <
                0) {
          rng.range_high = PhysicalIndexScan::ResolvedRangeBound{
              rf.state->max_val, /*inclusive=*/true};
        }
      }

      if (rng.range_low.has_value() && rng.range_high.has_value()) {
        const int cmp = CompareNonNullPgValues(rng.range_low->value,
                                               rng.range_high->value);
        if (cmp > 0 || (cmp == 0 && (!rng.range_low->inclusive ||
                                     !rng.range_high->inclusive))) {
          continue;
        }
      }
    }

    surviving.push_back(std::move(rng));
  }

  *resolved_ranges = std::move(surviving);
}

}  // namespace

void PhysicalIndexScan::ApplyRuntimeFiltersToResolvedRanges() {
  rf_resolved_ = true;
  if (table_ == nullptr) {
    active_rfs_.clear();
    return;
  }
  ApplyRuntimeFiltersToRangesShared(*table_, spec_, output_types_.size(),
                                    exec_ctx_, rf_probes_, &resolved_ranges_,
                                    &active_rfs_, &rf_jsonb_scratch_);
}

bool PhysicalIndexScan::FilterOutputChunkByRuntimeFilters(DataChunk* chunk) {
  uint64_t filtered_out = 0;
  const bool keep = scan_detail::ApplyRuntimeFiltersToChunk(
      active_rfs_, chunk, &rf_jsonb_scratch_, &filtered_out);
  if (filtered_out > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, filtered_out);
  }
  return keep;
}

Result<SourceResult> PhysicalIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::GetData: chunk column count mismatch");
  }

  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: invalid covering index slot mapping");
  }

  chunk->Reset();

  // Evaluate bound expressions (which may execute nested scalar `InitPlan`
  // subqueries) strictly BEFORE opening `ScopedRocksPerfGuard` so inner
  // subquery RocksDB stats are never double-counted into this `IndexScan`.
  if (Status st = EnsureBoundsEvaluated(); !st.ok()) {
    return st;
  }

  if (resolved_ranges_.empty()) {
    return SourceResult::FINISHED;
  }

  ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);

  if (AllResolvedPointLookups()) {
    while (true) {
      chunk->Reset();
      auto res = GetDataPointLookup(chunk);
      if (!res.ok() || res.value() == SourceResult::FINISHED) {
        return res;
      }
      if (FilterOutputChunkByRuntimeFilters(chunk)) {
        return SourceResult::HAVE_MORE_OUTPUT;
      }
    }
  }
  return GetDataRangeScan(chunk);
}

Status PhysicalIndexScan::InitPointLookups() {
  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  if (Status st = BuildSortedPointKeys(
          *table_, read_sid, spec_, idx_is_desc_, resolved_ranges_,
          spec_.scan_direction == ScanDirection::BACKWARD, &point_keys_,
          &keys_res_, &batch_pk_keys_);
      !st.ok()) {
    return st;
  }
  point_cursor_ = 0;
  return Status::Ok();
}

Result<SourceResult> PhysicalIndexScan::GetDataPointLookup(DataChunk* chunk) {
  if (!initialized_) {
    if (Status st = InitPointLookups(); !st.ok()) {
      return st;
    }
    initialized_ = true;
  }

  size_t batch_cap =
      (max_batch_rows_ > 0) ? std::min(max_batch_rows_, kStandardVectorSize)
                            : kStandardVectorSize;
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }
  size_t row_count = 0;

  const ScanReadOptions eff_read_opts =
      (!has_read_opts_override_ &&
       ((exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted()) ||
        point_keys_.size() >=
            static_cast<size_t>(scan_detail::kColdScanCacheBypassRows)))
          ? kOlapScanReadOptions
          : read_opts_;

  // Fetch up to `batch_cap - row_count` point keys per round. Single-key OLTP
  // point lookups (`slice_len == 1`) invoke `Transaction::Get()` directly to
  // bypass `MultiGet` vector/sort allocations; multi-key `IN (...)` / `OR`
  // lookups batch via `Transaction::MultiGet` while strictly preserving
  // `point_keys_` order (`ASC` or `DESC`).
  while (row_count < batch_cap && point_cursor_ < point_keys_.size()) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const size_t slice_len =
        std::min(batch_cap - row_count, point_keys_.size() - point_cursor_);
    const size_t slice_start = point_cursor_;
    point_cursor_ += slice_len;

    // 1-key fast path: direct `Transaction::Get()` with zero intermediate
    // `key_views` / `MultiGet` result vectors or key sorting.
    if (slice_len == 1) {
      const std::string_view lk = point_keys_[slice_start];

      if (!spec_.index.has_value()) {
        auto row_res = txn_->Get(lk, eff_read_opts);
        if (!row_res.ok()) {
          return row_res.status();
        }
        if (row_res.value().has_value()) {
          if (Status st = DecodeLiveRowToChunk(
                  *row_res.value(), *table_, full_schema_types_,
                  projected_col_indices_, chunk, row_count);
              !st.ok()) {
            return st;
          }
          ++row_count;
        }
        continue;
      }

      auto idx_res = txn_->Get(lk, eff_read_opts);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      if (!idx_res.value().has_value()) {
        continue;
      }

      if (spec_.is_covering) {
        if (projected_col_indices_.empty()) {
          ++row_count;
          continue;
        }

        if (Status st = DecodeCoveringIndexEntryToChunk(
                lk, *idx_res.value(), /*is_unique=*/true, idx_types_,
                idx_is_desc_, pk_types_, covering_slots_, chunk, row_count);
            !st.ok()) {
          return st;
        }
        ++row_count;
        continue;
      }

      const uint32_t read_sid =
          table_->effective_storage_id_for_read_ts(txn_->read_ts());
      std::string pk_key;
      if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
              read_sid, lk, *idx_res.value(), /*is_unique=*/true, idx_types_,
              idx_is_desc_, pk_types_, &pk_key);
          !st.ok()) {
        return st;
      }
      auto base_res = txn_->Get(pk_key, eff_read_opts);
      if (!base_res.ok()) {
        return base_res.status();
      }
      if (!base_res.value().has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: secondary index entry references missing table "
            "row");
      }

      if (Status st = DecodeLiveRowToChunk(
              *base_res.value(), *table_, full_schema_types_,
              projected_col_indices_, chunk, row_count);
          !st.ok()) {
        return st;
      }
      ++row_count;
      continue;
    }

    std::vector<std::string_view> key_views;
    key_views.reserve(slice_len);
    for (size_t i = 0; i < slice_len; ++i) {
      key_views.emplace_back(point_keys_[slice_start + i]);
    }

    const IndexDecodeContext decode_ctx{
        table_.get(),
        spec_.index.has_value() ? &(*spec_.index) : nullptr,
        spec_.is_covering,
        projected_col_indices_,
        full_schema_types_,
        pk_types_,
        idx_types_,
        &idx_is_desc_,
        covering_slots_,
        txn_,
        eff_read_opts,
    };
    if (Status st = ExecuteMultiKeyPointBatch(
            decode_ctx, key_views, chunk, &row_count, &batch_pk_keys_,
            telemetry_ != nullptr ? &perf_accum_ : nullptr,
            /*out_key_to_output_row=*/nullptr, &keys_res_, &point_keys_);
        !st.ok()) {
      return st;
    }
  }

  if (row_count == 0) {
    return SourceResult::FINISHED;
  }

  if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr) {
    exec_ctx_->state.workload_budget->OnBatchCheckpoint(
        row_count, /*spilled_now=*/false, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }

  chunk->SetCardinality(row_count);
  return SourceResult::HAVE_MORE_OUTPUT;
}

Status PhysicalIndexScan::BuildCoalescedScanRanges(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    const std::vector<ResolvedRange>& resolved_ranges,
    std::vector<ScanRange>* out_ranges, uint32_t storage_id) {
  out_ranges->clear();
  const uint32_t eff_sid =
      (storage_id != 0) ? storage_id : table.effective_storage_id();

  std::vector<bool> idx_is_desc;
  if (spec.index.has_value()) {
    idx_is_desc.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      idx_is_desc.push_back(kc.is_desc);
    }
  }

  // Keep `0x00` (NULL partition) and `0x01` (non-NULL partition) ranges in
  // separate vectors for single-column unique indexes so `PrefixUpperBound(
  // prefix + 0x00) == prefix + 0x01` NEVER coalesces them into a single
  // interval and we can order NULLs FIRST vs NULLS LAST independently.
  const bool split_single_col_unique =
      spec.index.has_value() && spec.index->is_unique &&
      spec.index->key_columns.size() == 1;

  std::vector<ScanRange> null_partition_ranges;
  std::vector<ScanRange> main_ranges;
  main_ranges.reserve(resolved_ranges.size() * 2);

  auto push_if_non_empty = [](std::vector<ScanRange>* dst,
                              std::string start_key, std::string end_key) {
    // Drop inverted/empty intervals (`start_key >= end_key` when bounded).
    if (!end_key.empty() && start_key >= end_key) {
      return;
    }
    dst->push_back(ScanRange{std::move(start_key), std::move(end_key)});
  };

  auto all_index_cols_not_null = [&]() -> bool {
    if (!spec.index.has_value()) {
      return true;
    }
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      if (kc.col_idx >= table.columns.size() ||
          table.columns[kc.col_idx].nullable) {
        return false;
      }
    }
    return true;
  };

  for (const ResolvedRange& rng : resolved_ranges) {
    bool has_null = false;
    for (const Value& eq_val : rng.eq_prefix) {
      if (eq_val.IsNull()) {
        has_null = true;
        break;
      }
    }
    if (has_null ||
        (rng.range_low.has_value() && rng.range_low->value.IsNull()) ||
        (rng.range_high.has_value() && rng.range_high->value.IsNull())) {
      continue;
    }

    const bool has_range =
        rng.range_low.has_value() || rng.range_high.has_value();

    if (!spec.index.has_value()) {
      if (rng.eq_prefix.size() > table.pk_col_indices.size() ||
          (has_range && rng.eq_prefix.size() >= table.pk_col_indices.size())) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: PK scan prefix exceeds primary key width");
      }

      const std::string base_prefix =
          rng.eq_prefix.empty()
              ? KeyCodec::EncodeTablePrefix(eff_sid)
              : KeyCodec::EncodeTableLogicalKey(eff_sid, rng.eq_prefix);
      auto [start_key, end_key] = BuildRangeForBasePrefix(
          base_prefix, rng.range_low, rng.range_high, /*rcol_is_desc=*/false);
      push_if_non_empty(&main_ranges, std::move(start_key), std::move(end_key));
      continue;
    }

    const IndexCatalogEntry& idx = *spec.index;
    const size_t key_col_count = idx.key_columns.size();
    if (rng.eq_prefix.size() > key_col_count ||
        (has_range && rng.eq_prefix.size() >= key_col_count)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: index scan prefix exceeds key column count");
    }

    const size_t matched_prefix = rng.eq_prefix.size() + (has_range ? 1u : 0u);
    const bool exclude_nulls =
        rng.exclude_range_col_nulls && (rng.eq_prefix.size() < key_col_count);
    const bool rcol_is_desc =
        (has_range || exclude_nulls) ? idx_is_desc[rng.eq_prefix.size()]
                                     : false;

    if (idx.is_unique && matched_prefix < key_col_count &&
        !all_index_cols_not_null() && !exclude_nulls) {
      std::string null_part_prefix =
          KeyCodec::EncodeIndexPrefix(eff_sid, idx.index_id);
      null_part_prefix.push_back(
          static_cast<char>(KeyCodec::kUniqueNullMarker));
      for (size_t i = 0; i < rng.eq_prefix.size(); ++i) {
        AppendOrderedKeyValue(rng.eq_prefix[i], idx_is_desc[i],
                              &null_part_prefix);
      }
      auto [null_start, null_end] = BuildRangeForBasePrefix(
          null_part_prefix, rng.range_low, rng.range_high, rcol_is_desc);
      push_if_non_empty(
          split_single_col_unique ? &null_partition_ranges : &main_ranges,
          std::move(null_start), std::move(null_end));
    }

    const std::string main_prefix = KeyCodec::EncodeIndexSearchPrefix(
        eff_sid, idx.index_id, idx.is_unique, rng.eq_prefix, idx_is_desc);
    const bool narrow_main_non_null =
        exclude_nulls && !(split_single_col_unique && rng.eq_prefix.empty());
    auto [main_start, main_end] = BuildRangeForBasePrefix(
        main_prefix, rng.range_low, rng.range_high, rcol_is_desc,
        narrow_main_non_null);
    push_if_non_empty(&main_ranges, std::move(main_start), std::move(main_end));
  }

  auto sort_and_coalesce = [&](std::vector<ScanRange>* vec) {
    if (vec->size() > 1) {
      std::sort(vec->begin(), vec->end(),
                [](const ScanRange& a, const ScanRange& b) {
                  if (a.start_key != b.start_key) {
                    return a.start_key < b.start_key;
                  }
                  return UpperBoundLess(a.end_key, b.end_key);
                });

      std::vector<ScanRange> merged;
      merged.reserve(vec->size());
      for (ScanRange& rng : *vec) {
        if (merged.empty()) {
          merged.push_back(std::move(rng));
          continue;
        }

        ScanRange& cur = merged.back();
        if (cur.end_key.empty() || rng.start_key <= cur.end_key) {
          if (UpperBoundLess(cur.end_key, rng.end_key)) {
            cur.end_key = std::move(rng.end_key);
          }
        } else {
          merged.push_back(std::move(rng));
        }
      }
      *vec = std::move(merged);
    }

    if (spec.scan_direction == ScanDirection::BACKWARD && vec->size() > 1) {
      std::reverse(vec->begin(), vec->end());
    }
  };

  sort_and_coalesce(&main_ranges);

  if (split_single_col_unique && !null_partition_ranges.empty()) {
    sort_and_coalesce(&null_partition_ranges);
    const bool default_nulls_first =
        idx_is_desc[0] ^ (spec.scan_direction == ScanDirection::BACKWARD);
    const bool emit_nulls_first =
        spec.unique_nulls_first.value_or(default_nulls_first);

    out_ranges->reserve(null_partition_ranges.size() + main_ranges.size());
    if (emit_nulls_first) {
      for (auto& r : null_partition_ranges) {
        out_ranges->push_back(std::move(r));
      }
      for (auto& r : main_ranges) {
        out_ranges->push_back(std::move(r));
      }
    } else {
      for (auto& r : main_ranges) {
        out_ranges->push_back(std::move(r));
      }
      for (auto& r : null_partition_ranges) {
        out_ranges->push_back(std::move(r));
      }
    }
  } else {
    *out_ranges = std::move(main_ranges);
  }

  return Status::Ok();
}

Status PhysicalIndexScan::InitRangeScans() {
  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  if (Status st = BuildCoalescedScanRanges(*table_, spec_, resolved_ranges_,
                                           &scan_ranges_, read_sid);
      !st.ok()) {
    return st;
  }
  range_cursor_ = 0;
  return Status::Ok();
}

Status PhysicalIndexScan::AdvanceToNextValidRange() {
  iter_.reset();

  if (!has_read_opts_override_ && exec_ctx_ != nullptr &&
      exec_ctx_->IsWorkloadDemoted()) {
    read_opts_ = kOlapScanReadOptions;
  }

  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  while (range_cursor_ < scan_ranges_.size()) {
    const ScanRange& rng = scan_ranges_[range_cursor_++];
    iter_ = txn_->ScanRange(rng.start_key, rng.end_key, spec_.scan_direction,
                            read_opts_, activity);
    if (!iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan failed to open MVCC range iterator");
    }
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (iter_->Valid()) {
      return Status::Ok();
    }
  }

  iter_.reset();
  return Status::Ok();
}

Result<SourceResult> PhysicalIndexScan::GetDataRangeScan(DataChunk* chunk) {
  if (!initialized_) {
    if (Status st = InitRangeScans(); !st.ok()) {
      return st;
    }
    initialized_ = true;
  }

  if (iter_ != nullptr && !iter_->status().ok()) {
    return iter_->status();
  }

  size_t batch_cap =
      (max_batch_rows_ > 0) ? std::min(max_batch_rows_, kStandardVectorSize)
                            : kStandardVectorSize;
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }

  const IndexDecodeContext decode_ctx{
      table_.get(),
      spec_.index.has_value() ? &(*spec_.index) : nullptr,
      spec_.is_covering,
      projected_col_indices_,
      full_schema_types_,
      pk_types_,
      idx_types_,
      &idx_is_desc_,
      covering_slots_,
      txn_,
      read_opts_,
  };

  uint64_t batch_rf_filtered = 0;
  auto ensure_valid_iter = [&]() -> Result<TxnIterator*> {
    // Dynamic cache-bypass switch: if runtime demotion tripped mid-range while
    // scanning forward with `fill_cache == true`, reopen from the next unread
    // key with `kOlapScanReadOptions` (`fill_cache = false`).
    if (!has_read_opts_override_ && read_opts_.fill_cache &&
        exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted() &&
        spec_.scan_direction == ScanDirection::FORWARD && iter_ != nullptr &&
        iter_->Valid() && range_cursor_ > 0 &&
        range_cursor_ <= scan_ranges_.size()) {
      std::string resume_key(iter_->LogicalKey());
      read_opts_ = kOlapScanReadOptions;
      iter_ = txn_->ScanRangeNoSsi(resume_key,
                                   scan_ranges_[range_cursor_ - 1].end_key,
                                   ScanDirection::FORWARD, read_opts_,
                                   exec_ctx_->services.activity);
      if (!iter_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan failed to reopen demoted MVCC range iterator");
      }
      if (!iter_->status().ok()) {
        return iter_->status();
      }
    }

    if (iter_ == nullptr || !iter_->Valid()) {
      if (Status st = AdvanceToNextValidRange(); !st.ok()) {
        return st;
      }
    }
    return (iter_ != nullptr && iter_->Valid()) ? iter_.get() : nullptr;
  };
  auto noop_hook = []() noexcept {};
  auto on_cancelled = [&]() noexcept { iter_.reset(); };

  auto res = ExecuteRangeScanBatch(
      decode_ctx, batch_cap, active_rfs_, exec_ctx_, chunk, &batch_pk_keys_,
      &rf_jsonb_scratch_, telemetry_ != nullptr ? &perf_accum_ : nullptr,
      &batch_rf_filtered, ensure_valid_iter, noop_hook, noop_hook,
      on_cancelled, &keys_res_, &point_keys_, &budget_last_clock_ns_,
      &budget_chunk_counter_);

  if (batch_rf_filtered > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, batch_rf_filtered);
  }
  return res;
}

// =============================================================================
// Native Parallel PhysicalIndexScan (`IndexScanGlobalState` + Worker)
// =============================================================================

namespace {

// Shared coordinator-side Runtime Filter resolution & range-tightening helper
// matching `PhysicalIndexScan::ApplyRuntimeFiltersToResolvedRanges()` exactly
// without mutating `PhysicalIndexScan` member state (so `EffectiveWorkers <= 1`
// falls back cleanly to sequential `GetData()`).
void ApplyRuntimeFiltersToRangesCopy(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    size_t output_col_count, const ExecContext* exec_ctx,
    const std::vector<RuntimeFilterProbeSpec>& rf_probes,
    std::vector<PhysicalIndexScan::ResolvedRange>* resolved_ranges,
    std::vector<PhysicalIndexScan::ActiveRuntimeFilter>* active_rfs) {
  std::string jsonb_scratch;
  ApplyRuntimeFiltersToRangesShared(table, spec, output_col_count, exec_ctx,
                                    rf_probes, resolved_ranges, active_rfs,
                                    &jsonb_scratch);
}

// Shared immutable/morsel-coordinating state for parallel `PhysicalIndexScan`.
// Supports:
//   - `POINT_MULTI_GET`: large `IN` / `OR` point lookup lists (`>= 256` keys)
//     dispatched in lock-free slices to parallel `Transaction::MultiGet` calls
//     (thread-safe under `SsiManager::OnReadPoint` mutex and read-only
//     `TxnWriteBuffer::FindCommitted`).
//   - `RANGE_MORSELS`: coalesced multi-range scans OR wide single-range PK /
//     secondary-index scans split across SSTs via
//     `RocksEngine::CollectRangeSplitKeys`, with SSI read ranges registered
//     ONCE on the coordinator before workers open lock-free `ScanRangeNoSsi`.
struct IndexScanGlobalState final : public GlobalSourceState {
  enum class Mode : uint8_t {
    POINT_MULTI_GET = 0,
    RANGE_MORSELS = 1,
  };

  explicit IndexScanGlobalState(const ExecContext* ctx) noexcept
      : tracker(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                 /*is_spillable=*/false)),
        keys_res(&tracker) {
    exec_ctx = ctx;
  }

  ~IndexScanGlobalState() noexcept override { Close(); }

  void Close() noexcept override {
    range_queue.Close();
    point_keys.clear();
    std::vector<std::string>().swap(point_keys);
    keys_res.Reset();
  }

  // Declared BEFORE `point_keys` so `keys_res` releases tracked bytes
  // before `tracker` destructs.
  OperatorMemoryPool tracker;
  TrackedReservation keys_res;

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return short_circuited;
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    return std::min<uint32_t>(requested, effective_workers_cap);
  }

  std::shared_ptr<const TableCatalogEntry> table;
  std::optional<IndexCatalogEntry> index;
  bool is_covering = false;
  ScanDirection scan_direction = ScanDirection::FORWARD;
  std::vector<uint32_t> projected_col_indices;
  std::vector<LogicalType> full_schema_types;
  std::vector<LogicalType> output_types;
  std::vector<LogicalType> pk_types;
  std::vector<LogicalType> idx_types;
  std::vector<bool> idx_is_desc;
  std::vector<PhysicalIndexScan::CoveringSlot> covering_slots;
  const Transaction* txn = nullptr;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  std::vector<PhysicalIndexScan::ActiveRuntimeFilter> active_rfs;

  Mode mode = Mode::RANGE_MORSELS;
  bool short_circuited = false;
  uint32_t effective_workers_cap = 1;

  // Parallel IndexScan workers always bypass shared BlockCache
  // (`is_parallel == true` -> `kOlapScanReadOptions`).
  ScanReadOptions read_opts = kOlapScanReadOptions;

  // Point-lookup parallel slice state.
  std::vector<std::string> point_keys;
  size_t point_stride = 256;
  std::atomic<size_t> next_point_idx{0};

  // Skew-resilient dynamic work-stealing range-morsel queue.
  DynamicRangeQueue range_queue;
};

class IndexScanWorkerSource final : public PhysicalSource {
 public:
  explicit IndexScanWorkerSource(std::shared_ptr<IndexScanGlobalState> global,
                                 uint32_t worker_id = 0)
      : global_(std::move(global)),
        worker_id_(worker_id),
        tracker_(MakeOperatorPool(
            global_ != nullptr ? global_->exec_ctx : nullptr,
            /*work_mem_bytes=*/0, /*is_spillable=*/false)),
        keys_res_(&tracker_) {}

  ~IndexScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    ReleaseRangeSlot();
    batch_pk_keys_.clear();
    std::vector<std::string>().swap(batch_pk_keys_);
    keys_res_.Reset();
    if (global_ != nullptr) {
      FlushIndexScanProfile(global_->telemetry, global_->plan_node,
                            &perf_accum_, &local_rf_filtered_rows_);
    }
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "IndexScanWorkerSource::GetData called with null argument");
    }

    ScopedRocksPerfGuard perf_guard(global_->telemetry != nullptr,
                                    &perf_accum_);

    if (global_->mode == IndexScanGlobalState::Mode::POINT_MULTI_GET) {
      while (true) {
        chunk->Reset();
        auto res = GetDataPointSlice(chunk);
        if (!res.ok() || res.value() == SourceResult::FINISHED) {
          return res;
        }
        if (scan_detail::ApplyRuntimeFiltersToChunk(
                global_->active_rfs, chunk, &rf_jsonb_scratch_,
                &local_rf_filtered_rows_)) {
          return SourceResult::HAVE_MORE_OUTPUT;
        }
      }
    }

    return GetDataRangeMorsel(chunk);
  }

 private:
  [[nodiscard]] IndexDecodeContext MakeDecodeContext() const noexcept {
    return IndexDecodeContext{
        global_->table.get(),
        global_->index.has_value() ? &(*global_->index) : nullptr,
        global_->is_covering,
        global_->projected_col_indices,
        global_->full_schema_types,
        global_->pk_types,
        global_->idx_types,
        &global_->idx_is_desc,
        global_->covering_slots,
        global_->txn,
        global_->read_opts,
    };
  }

  void ReleaseRangeSlot() noexcept {
    iter_.reset();
    if (range_active_ && global_ != nullptr &&
        global_->mode == IndexScanGlobalState::Mode::RANGE_MORSELS) {
      range_active_ = false;
      global_->range_queue.MarkWorkerInactive(worker_id_);
    }
  }

  [[nodiscard]] Result<SourceResult> GetDataPointSlice(DataChunk* chunk) {
    const IndexDecodeContext decode_ctx = MakeDecodeContext();
    const size_t batch_cap =
        (chunk->capacity() > 0)
            ? std::min(kStandardVectorSize, chunk->capacity())
            : kStandardVectorSize;
    size_t row_count = 0;

    while (row_count < batch_cap) {
      if (global_->exec_ctx != nullptr) {
        if (Status st = global_->exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      if (cur_point_pos_ >= cur_point_end_) {
        const size_t start = global_->next_point_idx.fetch_add(
            global_->point_stride, std::memory_order_relaxed);
        if (start >= global_->point_keys.size()) {
          break;
        }
        cur_point_pos_ = start;
        cur_point_end_ =
            std::min(start + global_->point_stride, global_->point_keys.size());
      }

      const size_t slice_len =
          std::min(batch_cap - row_count, cur_point_end_ - cur_point_pos_);
      const size_t slice_start = cur_point_pos_;
      cur_point_pos_ += slice_len;

      std::vector<std::string_view> key_views;
      key_views.reserve(slice_len);
      for (size_t i = 0; i < slice_len; ++i) {
        key_views.emplace_back(global_->point_keys[slice_start + i]);
      }

      if (Status st = ExecuteMultiKeyPointBatch(
              decode_ctx, key_views, chunk, &row_count, &batch_pk_keys_,
              global_->telemetry != nullptr ? &perf_accum_ : nullptr,
              /*out_key_to_output_row=*/nullptr, &keys_res_);
          !st.ok()) {
        return st;
      }
    }

    if (row_count == 0) {
      return SourceResult::FINISHED;
    }
    if (global_->exec_ctx != nullptr &&
        global_->exec_ctx->state.workload_budget != nullptr) {
      global_->exec_ctx->state.workload_budget->OnBatchCheckpoint(
          row_count, /*spilled_now=*/false, &budget_last_clock_ns_,
          &budget_chunk_counter_);
    }
    chunk->SetCardinality(row_count);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  [[nodiscard]] bool ActiveIterInBounds() const noexcept {
    if (iter_ == nullptr || !iter_->Valid()) {
      return false;
    }
    if (global_->scan_direction == ScanDirection::FORWARD &&
        !local_end_.empty() && iter_->LogicalKey() >= local_end_) {
      return false;
    }
    return true;
  }

  [[nodiscard]] Status ClaimNextValidRange() {
    ReleaseRangeSlot();

    while (true) {
      KeyRange rng;
      if (!global_->range_queue.ClaimRange(worker_id_, &rng)) {
        return Status::Ok();
      }

      range_active_ = true;
      local_end_ = rng.end_key;
      rows_in_range_ = 0;

      const SessionActivity* activity =
          (global_->exec_ctx != nullptr) ? global_->exec_ctx->services.activity
                                         : nullptr;
      iter_ = global_->txn->ScanRangeNoSsi(rng.start_key, rng.end_key,
                                           global_->scan_direction,
                                           global_->read_opts, activity);
      if (!iter_) {
        ReleaseRangeSlot();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "IndexScanWorkerSource failed to open MVCC range iterator");
      }
      if (!iter_->status().ok()) {
        Status err = iter_->status();
        ReleaseRangeSlot();
        return err;
      }
      if (ActiveIterInBounds()) {
        return Status::Ok();
      }
      ReleaseRangeSlot();
    }
  }

  [[nodiscard]] Result<SourceResult> GetDataRangeMorsel(DataChunk* chunk) {
    const IndexDecodeContext decode_ctx = MakeDecodeContext();

    auto ensure_valid_iter = [&]() -> Result<TxnIterator*> {
      if (!ActiveIterInBounds()) {
        if (Status st = ClaimNextValidRange(); !st.ok()) {
          return st;
        }
      }
      return ActiveIterInBounds() ? iter_.get() : nullptr;
    };

    auto on_row_advanced = [&]() noexcept { ++rows_in_range_; };

    // Invoked after collecting keys and BEFORE non-covering base-table
    // `MultiGet`, preserving work-stealing overlap with I/O.
    auto on_batch_keys_collected = [&]() {
      if (range_active_ &&
          global_->scan_direction == ScanDirection::FORWARD &&
          ActiveIterInBounds()) {
        global_->range_queue.MaybeSplitActive(
            worker_id_, iter_->LogicalKey(), &local_end_, rows_in_range_);
      }
    };

    auto on_cancelled = [&]() noexcept { ReleaseRangeSlot(); };

    const size_t batch_cap =
        (chunk->capacity() > 0)
            ? std::min(kStandardVectorSize, chunk->capacity())
            : kStandardVectorSize;
    return ExecuteRangeScanBatch(
        decode_ctx, batch_cap, global_->active_rfs, global_->exec_ctx, chunk,
        &batch_pk_keys_, &rf_jsonb_scratch_,
        global_->telemetry != nullptr ? &perf_accum_ : nullptr,
        &local_rf_filtered_rows_, ensure_valid_iter, on_row_advanced,
        on_batch_keys_collected, on_cancelled, &keys_res_,
        /*point_keys=*/nullptr, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }

  std::shared_ptr<IndexScanGlobalState> global_;
  uint32_t worker_id_ = 0;
  std::unique_ptr<TxnIterator> iter_;
  std::string local_end_;
  uint64_t rows_in_range_ = 0;
  bool range_active_ = false;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
  OperatorMemoryPool tracker_;
  TrackedReservation keys_res_;
  std::vector<std::string> batch_pk_keys_;
  size_t cur_point_pos_ = 0;
  size_t cur_point_end_ = 0;
  std::string rf_jsonb_scratch_;
  uint64_t local_rf_filtered_rows_ = 0;
  RocksPerfAccum perf_accum_;
};

}  // namespace

Result<std::shared_ptr<GlobalSourceState>>
PhysicalIndexScan::CreateGlobalSourceState(const ParallelSourceRequest& req) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::CreateGlobalSourceState called with null table or "
        "txn");
  }
  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }
  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: projected column index out of bounds");
    }
  }
  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: invalid covering index slot mapping");
  }

  auto global = std::make_shared<IndexScanGlobalState>(exec_ctx_);
  global->table = table_;
  global->index = spec_.index;
  global->is_covering = spec_.is_covering;
  global->scan_direction = spec_.scan_direction;
  global->projected_col_indices = projected_col_indices_;
  global->full_schema_types = full_schema_types_;
  global->output_types = output_types_;
  global->pk_types = pk_types_;
  global->idx_types = idx_types_;
  global->idx_is_desc = idx_is_desc_;
  global->covering_slots = covering_slots_;
  global->txn = txn_;
  global->exec_ctx = exec_ctx_;
  global->telemetry = telemetry_;
  global->plan_node = plan_node_;

  // Evaluate bounds into a local copy so an `EffectiveWorkers <= 1` fallback
  // leaves `this` completely untouched for sequential `GetData()`.
  std::vector<ResolvedRange> resolved;
  if (Status st = EvaluateSpecRanges(spec_, exec_ctx_, &resolved); !st.ok()) {
    return st;
  }

  ApplyRuntimeFiltersToRangesCopy(*table_, spec_, output_types_.size(),
                                  exec_ctx_, rf_probes_, &resolved,
                                  &global->active_rfs);

  if (resolved.empty()) {
    global->short_circuited = true;
    return global;
  }

  bool all_points = true;
  for (const ResolvedRange& rng : resolved) {
    if (!rng.is_point_lookup) {
      all_points = false;
      break;
    }
  }

  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  // Branch A: Point lookups (`WHERE pk IN (...)` / `WHERE u IN (...)`).
  // Guardrail G1 keeps single-key and small `IN` (< 256 keys) strictly
  // sequential (`effective_workers_cap = 1`, zero SSI work performed here).
  if (all_points) {
    if (Status st = BuildSortedPointKeys(*table_, read_sid, spec_, idx_is_desc_,
                                         resolved,
                                         /*reverse_for_backward=*/false,
                                         &global->point_keys,
                                         &global->keys_res);
        !st.ok()) {
      return st;
    }

    if (global->point_keys.empty()) {
      global->short_circuited = true;
      return global;
    }

    if (global->point_keys.size() < kMinParallelIndexPointKeys) {
      // Cache evaluated bounds & active RFs onto `this` before sequential
      // fallback so `GetData()` skips a redundant second `EvaluateSpecRanges`.
      resolved_ranges_ = std::move(resolved);
      active_rfs_ = std::move(global->active_rfs);
      bounds_evaluated_ = true;
      global->effective_workers_cap = 1;
      return global;
    }

    global->mode = IndexScanGlobalState::Mode::POINT_MULTI_GET;
    const size_t desired_slices =
        static_cast<size_t>(std::max<uint32_t>(1, req.max_workers)) * 4;
    global->point_stride = std::clamp<size_t>(
        (global->point_keys.size() + desired_slices - 1) / desired_slices, 64,
        kStandardVectorSize);
    const size_t total_slices =
        (global->point_keys.size() + global->point_stride - 1) /
        global->point_stride;
    global->effective_workers_cap = static_cast<uint32_t>(
        std::min<size_t>(req.max_workers, std::max<size_t>(2, total_slices)));
    return global;
  }

  // Branch B: Range scans — coalesce overlapping ranges, then split wide
  // ranges across SST interior keys via `RocksEngine::CollectRangeSplitKeys`.
  std::vector<ScanRange> coalesced;
  if (Status st = BuildCoalescedScanRanges(*table_, spec_, resolved, &coalesced,
                                           read_sid);
      !st.ok()) {
    return st;
  }

  if (coalesced.empty()) {
    global->short_circuited = true;
    return global;
  }

  const size_t target_morsels =
      static_cast<size_t>(std::max<uint32_t>(1, req.max_workers)) * 4;
  std::vector<KeyRange> initial_ranges;
  bool sst_splits_found = false;

  if (txn_->storage_access() != nullptr && req.max_workers > 1 &&
      coalesced.size() < target_morsels) {
    const size_t splits_per_range =
        std::max<size_t>(2, (target_morsels + coalesced.size() - 1) /
                                coalesced.size());
    initial_ranges.reserve(coalesced.size() * splits_per_range);
    for (const ScanRange& rng : coalesced) {
      std::vector<std::string> splits =
          txn_->storage_access()->CollectRangeSplitKeys(
              rng.start_key, rng.end_key, splits_per_range);
      if (splits.empty()) {
        initial_ranges.push_back(KeyRange{rng.start_key, rng.end_key});
      } else {
        sst_splits_found = true;
        std::string cur_start = rng.start_key;
        for (std::string& sk : splits) {
          initial_ranges.push_back(KeyRange{std::move(cur_start), sk});
          cur_start = std::move(sk);
        }
        initial_ranges.push_back(KeyRange{std::move(cur_start), rng.end_key});
      }
    }
  } else {
    initial_ranges.reserve(coalesced.size());
    for (const ScanRange& rng : coalesced) {
      initial_ranges.push_back(KeyRange{rng.start_key, rng.end_key});
    }
  }

  // Guardrail G1: narrow single-SST / single-range scans fall back zero-cost
  // to sequential BEFORE recording SSI locks or opening iterators. Persist
  // already-evaluated `resolved` bounds & active RFs onto `this` so sequential
  // `GetData()` never re-evaluates scalar range expressions a second time.
  if (initial_ranges.size() <= 1) {
    resolved_ranges_ = std::move(resolved);
    active_rfs_ = std::move(global->active_rfs);
    bounds_evaluated_ = true;
    global->effective_workers_cap = 1;
    return global;
  }

  // Register SSI SIRead range ONCE on coordinator for every original coalesced
  // range so worker threads safely use lock-free `ScanRangeNoSsi()`.
  for (const ScanRange& rng : coalesced) {
    if (Status st = txn_->RecordSsiReadRange(rng.start_key, rng.end_key);
        !st.ok()) {
      return st;
    }
  }

  // Size `DynamicRangeQueue` slots for the full `req.max_workers` budget BEFORE
  // `OverPartitionInitial()` expands `PendingSize()` so every spawned worker
  // (`0 .. effective_workers_cap - 1`) has a valid `ActiveSlot` for proactive
  // splitting and peer work-stealing.
  const uint32_t max_slot_workers = std::max<uint32_t>(1u, req.max_workers);
  global->mode = IndexScanGlobalState::Mode::RANGE_MORSELS;
  global->range_queue.Init(std::move(initial_ranges), max_slot_workers,
                           /*allow_wait=*/!req.for_streaming_gather, exec_ctx_);
  if (sst_splits_found && global->scan_direction == ScanDirection::FORWARD) {
    global->range_queue.OverPartitionInitial(target_morsels);
  }
  global->effective_workers_cap = static_cast<uint32_t>(
      std::min<size_t>(req.max_workers, global->range_queue.PendingSize()));
  return global;
}

std::unique_ptr<PhysicalSource> PhysicalIndexScan::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t worker_id) const {
  auto typed = std::static_pointer_cast<IndexScanGlobalState>(
      std::move(global_state));
  return std::make_unique<IndexScanWorkerSource>(std::move(typed), worker_id);
}

}  // namespace rocksql
