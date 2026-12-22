// =============================================================================
// execution/operators/index_scan_bounds.cpp — IndexScan Bounds, Coalescing & Decode
// =============================================================================
//
// Implements bound evaluation (`EvaluateSpecRanges`, `EnsureBoundsEvaluated`),
// Runtime Filter range tightening (`ApplyRuntimeFiltersToRangesShared`,
// `ApplyRuntimeFiltersToResolvedRanges`, `FilterOutputChunkByRuntimeFilters`),
// byte-interval coalescing (`BuildCoalescedScanRanges`), covering-index decode
// (`DecodeCoveringIndexEntryToChunk`), and the shared multi-key point-lookup
// kernel (`BuildSortedPointKeys`, `ExecuteMultiKeyPointBatch`).
// =============================================================================

#include "execution/operators/index_scan_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"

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
    case TypeId::JSONPATH:
      dst->SetJsonpath(dst_row, cell.bytes_val);
      return;
    case TypeId::VECTOR:
      dst->SetVectorBytes(dst_row, cell.bytes_val);
      return;
    case TypeId::GEOMETRY:
      dst->SetGeometryBytes(dst_row, cell.bytes_val);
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

}  // namespace

namespace index_scan_detail {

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
    return Status::Error(SqlState::INTERNAL_ERROR,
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
              if (!covering_slots[c].is_partition_table_id &&
                  !covering_slots[c].from_idx &&
                  covering_slots[c].pos == pk_pos) {
                WriteUnboxedKeyCellToVector(cell, &chunk->data(c), dst_row);
              }
            }
          });
      !st.ok()) {
    return st;
  }

  for (size_t c = 0; c < covering_slots.size(); ++c) {
    if (covering_slots[c].is_partition_table_id) {
      chunk->data(c).SetValue(dst_row,
                              Value::MakeInt4(static_cast<int32_t>(
                                  covering_slots[c].partition_table_id)));
    }
  }

  if (!key_cursor.empty() || !val_cursor.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalIndexScan: trailing bytes in index entry");
  }

  return Status::Ok();
}

// Shared profile & RF telemetry flush used by both `PhysicalIndexScan::Close()`
// and `IndexScanWorkerSource::Close()`.
void FlushIndexScanProfile(detail::PipelineTelemetryTable* telemetry,
                           const PhysicalPlanNode* plan_node,
                           RocksPerfAccum* perf_accum,
                           uint64_t* local_rf_filtered_rows,
                           uint64_t* toast_fetches,
                           uint64_t* toast_bytes_read) noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    if (local_rf_filtered_rows != nullptr) {
      *local_rf_filtered_rows = 0;
    }
    if (perf_accum != nullptr) {
      perf_accum->Reset();
    }
    if (toast_fetches != nullptr) {
      *toast_fetches = 0;
    }
    if (toast_bytes_read != nullptr) {
      *toast_bytes_read = 0;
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

  const uint64_t fetches = (toast_fetches != nullptr) ? *toast_fetches : 0u;
  const uint64_t bytes = (toast_bytes_read != nullptr) ? *toast_bytes_read : 0u;
  if (fetches > 0 || bytes > 0) {
    telemetry->AddToastStats(plan_node, fetches, bytes);
    if (toast_fetches != nullptr) {
      *toast_fetches = 0;
    }
    if (toast_bytes_read != nullptr) {
      *toast_bytes_read = 0;
    }
  }
}

[[nodiscard]] uint64_t EstimateKeyVecBytes(
    const std::vector<std::string>& keys) noexcept {
  uint64_t bytes = static_cast<uint64_t>(keys.capacity()) * sizeof(std::string);
  for (const std::string& k : keys) {
    bytes += static_cast<uint64_t>(k.capacity());
  }
  return bytes;
}

[[nodiscard]] Status SyncKeyVecReservation(
    const std::vector<std::string>& point_keys,
    const std::vector<std::string>& batch_keys, TrackedReservation* keys_res) {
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
    TrackedReservation* keys_res, const std::vector<std::string>* batch_keys) {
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
    if (keys_res != nullptr && (large_key || (out_keys->size() & 255u) == 0u)) {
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
    std::vector<uint32_t>* out_key_to_output_row, TrackedReservation* keys_res,
    const std::vector<std::string>* point_keys) {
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

  // 1. Primary Key lookup: batch-decode all live base-table rows so external
  //    TOAST pointers resolve in one batched `MultiGetBlobs` call.
  if (ctx.index == nullptr) {
    const size_t start_row = *io_row_count;
    std::vector<std::string_view> raw_views;
    raw_views.reserve(key_views.size());
    for (size_t i = 0; i < key_views.size(); ++i) {
      if (!lookup_vals[i].has_value()) {
        continue;
      }
      if (out_key_to_output_row != nullptr) {
        (*out_key_to_output_row)[i] =
            static_cast<uint32_t>(start_row + raw_views.size());
      }
      raw_views.emplace_back(*lookup_vals[i]);
    }
    if (!raw_views.empty()) {
      if (Status st = DecodeLiveRowBatchToChunk(
              raw_views, *ctx.table, ctx.full_schema_types,
              ctx.projected_col_indices, chunk, ctx.toast_resolver,
              ctx.skip_detoast_columns, start_row);
          !st.ok()) {
        return st;
      }
      *io_row_count += raw_views.size();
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

  const size_t start_row = *io_row_count;
  std::vector<std::string_view> raw_views;
  raw_views.reserve(base_rows.size());
  for (size_t i = 0; i < base_rows.size(); ++i) {
    if (!base_rows[i].has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: secondary index entry references missing table "
          "row");
    }
    raw_views.emplace_back(*base_rows[i]);
    if (out_key_to_output_row != nullptr) {
      (*out_key_to_output_row)[hit_key_indices[i]] =
          static_cast<uint32_t>(start_row + i);
    }
  }

  if (Status st = DecodeLiveRowBatchToChunk(
          raw_views, *ctx.table, ctx.full_schema_types,
          ctx.projected_col_indices, chunk, ctx.toast_resolver,
          ctx.skip_detoast_columns, start_row);
      !st.ok()) {
    return st;
  }
  *io_row_count += raw_views.size();
  return Status::Ok();
}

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
  if (scan_detail::ResolveActiveRuntimeFilters(rf_probes, output_col_count,
                                               exec_ctx, active_rfs)) {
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
      // Expression keys do not map directly to a base table column; use a
      // sentinel so single-column Runtime Filters never mis-prune them.
      key_cols.push_back(kc.is_expression ? UINT32_MAX : kc.col_idx);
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
          if (exact_rf == nullptr || rf.state->exact_values.size() <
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
        const int cmp =
            CompareNonNullPgValues(rng.range_low->value, rng.range_high->value);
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

}  // namespace index_scan_detail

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

void PhysicalIndexScan::ApplyRuntimeFiltersToResolvedRanges() {
  rf_resolved_ = true;
  if (table_ == nullptr) {
    active_rfs_.clear();
    return;
  }
  index_scan_detail::ApplyRuntimeFiltersToRangesShared(
      *table_, spec_, output_types_.size(), exec_ctx_, rf_probes_,
      &resolved_ranges_, &active_rfs_, &rf_jsonb_scratch_);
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
  const bool split_single_col_unique = spec.index.has_value() &&
                                       spec.index->is_unique &&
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
      if (kc.is_expression || kc.col_idx >= table.columns.size() ||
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
    const bool rcol_is_desc = (has_range || exclude_nulls)
                                  ? idx_is_desc[rng.eq_prefix.size()]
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
    auto [main_start, main_end] =
        BuildRangeForBasePrefix(main_prefix, rng.range_low, rng.range_high,
                                rcol_is_desc, narrow_main_non_null);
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

}  // namespace rocksql
