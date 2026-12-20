#pragma once

// =============================================================================
// columnar/pax_codec.hpp — PAX Adaptive Mini-Block Codec, Footer Serialization
//                          & Exact RowGroup ZoneMap Pruning
// =============================================================================
//
// Exposes the pure C++ encoding, decoding, compression, checksum, ZoneMap
// pruning, and Protobuf footer serialization primitives for `.pax` segments
// without leaking Protobuf, LZ4, or Zstd headers into callers.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_format.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/vector/vector.hpp"
#include "storage/scan_predicate.hpp"

namespace rocksql {

// Read-only view of one column slice `[start_row, start_row + row_count)`
// inside a `PaxSegmentWriter` RowGroup buffer passed to `EncodePaxMiniBlock`.
//
// Physical pointer bindings by `type.id`:
//   - `BOOLEAN`:                    `bools`
//   - `INT4`, `DATE`:               `i32s`
//   - `INT8`, `TIMESTAMP`,
//     `TIMESTAMPTZ`:                `i64s` (or `u64s` when `is_unsigned_u64`)
//   - `FLOAT8`:                     `u64s` (`std::bit_cast<uint64_t>(double)`)
//   - `NUMERIC`:                    `i128s`
//   - `INTERVAL`:                   `intervals`
//   - `UUID`:                       `uuids`
//   - `TEXT`, `BYTEA`, `JSONB`,
//     `ARRAY`, `STRUCT`:            `varlen_bytes` + `varlen_offsets`
//                                   (`varlen_offsets` has `total_rows + 1`
//                                   entries; row `r` spans
//                                   `[varlen_offsets[r], varlen_offsets[r+1])`)
struct PaxRawColumnSlice {
  LogicalType type{TypeId::INVALID};
  bool is_unsigned_u64 = false;
  uint32_t start_row = 0;
  uint32_t row_count = 0;

  // Optional per-row validity flags (`1` = valid, `0` = NULL) indexed by
  // RowGroup row index. `nullptr` means all rows in the slice are non-NULL.
  const uint8_t* valid = nullptr;

  const uint8_t* bools = nullptr;
  const int32_t* i32s = nullptr;
  const int64_t* i64s = nullptr;
  const uint64_t* u64s = nullptr;
  const Int128* i128s = nullptr;
  const PgInterval* intervals = nullptr;
  const PgUuid* uuids = nullptr;

  const char* varlen_bytes = nullptr;
  const uint64_t* varlen_offsets = nullptr;
};

// Output of `EncodePaxMiniBlock`: encoded/compressed bytes ready to write to
// disk together with populated metadata (excluding `offset`, which the caller
// assigns from the current file position).
struct EncodedMiniBlock {
  std::string payload;
  MiniBlockMeta meta;
};

// Encodes and optionally compresses one Mini-Block slice (`1..row_count` rows),
// selecting adaptively via unified byte-cost competition among `RLE`,
// `DICTIONARY`, `DELTA_BITPACK`, `DELTA_OF_DELTA`, `FOR_BITPACK`, `ALP`,
// `CHIMP128`, and `PLAIN`, applying outer compression (`ZSTD`/`LZ4`) strictly
// when compressed size `< 95%` of encoded size, and stamping `XXH3-64` checksum.
[[nodiscard]] Result<EncodedMiniBlock> EncodePaxMiniBlock(
    const PaxRawColumnSlice& slice, ColumnarCompression compression,
    int zstd_level = 3,
    std::optional<PaxEncoding> forced_encoding = std::nullopt,
    bool enable_ts_codecs = true);

// Custom deleter for an opaque `ZSTD_DCtx` handle stored in
// `PaxDecodeScratch`, keeping `<zstd.h>` strictly private to `pax_codec.cpp`.
struct ZstdDCtxDeleter {
  void operator()(void* ptr) const noexcept;
};

// Caller-owned reusable scratch buffers for PAX Mini-Block decoding.
// Allows `PaxSegmentReader` and `ColumnarScanSession` workers to decode
// across Mini-Blocks with zero steady-state heap allocations and zero
// `thread_local` state.
struct PaxDecodeScratch {
  std::string raw_io_buf;
  std::string decompressed_buf;
  std::vector<uint32_t> slot_to_dense;
  std::vector<uint32_t> row_to_dense;
  std::vector<uint32_t> dense_to_run;
  std::vector<uint64_t> u64_buf;
  std::vector<double> f64_buf;
  std::vector<std::string_view> dict_views_buf;
  std::unique_ptr<void, ZstdDCtxDeleter> zstd_dctx;
};

// Verifies `XXH3-64` checksum, decompresses (if compressed), and decodes one
// Mini-Block directly into `out_vec`.
//
// Selection Behavior:
//   - If `optional_sel == nullptr`: decodes all `meta.row_count` rows into
//     `out_vec[0 .. meta.row_count - 1]`.
//   - If `optional_sel != nullptr`: decodes ONLY the `sel_count` selected
//     Mini-Block rows (`optional_sel->get_index(k)` for `k in [0, sel_count)`)
//     compactly into `out_vec[0 .. sel_count - 1]`, skipping string/composite
//     materialization for all unselected rows.
[[nodiscard]] Status DecodePaxMiniBlockToVector(
    const MiniBlockMeta& meta, const LogicalType& col_type,
    std::string_view stored_bytes, Vector* out_vec,
    const SelectionVector* optional_sel = nullptr, uint32_t sel_count = 0,
    PaxDecodeScratch* scratch = nullptr);

// Verifies `XXH3-64` checksum, decompresses, and decodes a `_commit_ts`
// (`kSystemCommitTsColId`) Mini-Block directly into `*out_ts` (`meta.row_count`
// elements).
[[nodiscard]] Status DecodePaxMiniBlockCommitTs(
    const MiniBlockMeta& meta, std::string_view stored_bytes,
    std::vector<uint64_t>* out_ts, PaxDecodeScratch* scratch = nullptr);

// Serializes `PaxSegmentFooter` into compact Protobuf bytes.
[[nodiscard]] Result<std::string> EncodePaxFooter(
    const PaxSegmentFooter& footer);

// Deserializes and structurally validates Protobuf bytes into
// `PaxSegmentFooter`.
[[nodiscard]] Result<PaxSegmentFooter> DecodePaxFooter(
    std::string_view footer_bytes);

// Evaluates all pushed single-column predicates and pushed Runtime Filters
// against a RowGroup's per-column ZoneMaps, returning whether the entire
// RowGroup can be skipped in O(1).
//
// Exact Semantics:
//   - `IS_NULL`: prunes ONLY when `null_count == 0`.
//   - `NE`: prunes ONLY when `has_zone_map && has_non_null &&
//     min_encoded_key == max_encoded_key && min_encoded_key == encoded_lo`,
//     or when `!has_non_null` / literal is SQL NULL.
//   - `IS_NOT_NULL`, `EQ`, `LT`, `LE`, `GT`, `GE`, `BETWEEN`, `IN_LIST`:
//     prune immediately when `!has_non_null` (all-NULL) or when
//     `has_zone_map == true` and the predicate range is disjoint from
//     `[min_encoded_key, max_encoded_key]`.
//   - Absent `col_id` (older `.pax` segment written prior to O(1) `ADD COLUMN`):
//     never falsely prunes; when `table != nullptr`, safely evaluates against
//     the column's frozen `missing_default_value` (or SQL NULL if unset).
[[nodiscard]] ZoneMapPruneResult EvaluateZoneMapPruning(
    const RowGroupMeta& rg,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs = {},
    const TableCatalogEntry* table = nullptr,
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates = {});

// Evaluates a conjunction of pushed spatial predicates against one Mini-Block's
// inline `SpatialZoneMap` using strict two-phase pruning:
//   Phase 1: ALL predicates must pass `SpatialZoneMapPassesParityGates`
//            (metadata presence, `NULL AND <fault>`, SRID, geographic bounds).
//   Phase 2: Returns `true` iff ANY predicate satisfies
//            `SpatialZoneMapIsDisjoint`.
[[nodiscard]] bool EvaluateMiniBlockSpatialPruning(
    const RowGroupMeta& rg, uint32_t mb_idx,
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates,
    const TableCatalogEntry* table = nullptr);

// Evaluates segment-wide ZoneMap and RuntimeFilter pruning on an opened
// sorted `.pax` segment's leading clustering column (`order_by_col_ids[0]`).
// Synthesizes exact segment-wide `[min, max]` and `total_null_count` across
// all RowGroups so `IS NULL` / `IS NOT NULL` and range predicates prune in O(R)
// without scanning any Mini-Blocks.
[[nodiscard]] ZoneMapPruneResult EvaluateSegmentZoneMapPruning(
    const PaxSegmentFooter& footer,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs = {},
    const TableCatalogEntry* table = nullptr);

// Evaluates pre-open segment-level pruning directly from `PaxLedgerEntry`
// metadata (`is_sorted`, `order_by_col_id`, MemComparable ascending
// `[min_order_key, max_order_key]`) BEFORE opening the `.pax` file on disk.
//
// NULL-Safety Invariant:
//   Because `PaxLedgerEntry` does not store per-segment `null_count`, this
//   helper strictly skips `IS_NULL` / `IS_NOT_NULL` and only prunes predicates
//   and inner/semi Runtime Filters that evaluate to falsy/UNKNOWN on SQL NULL.
[[nodiscard]] ZoneMapPruneResult EvaluateLedgerBoundsPruning(
    bool is_sorted, uint32_t order_by_col_id, std::string_view min_order_key,
    std::string_view max_order_key,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs = {});

}  // namespace rocksql
