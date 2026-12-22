#pragma once

// =============================================================================
// storage/scan_predicate.hpp — Format-Agnostic Pushed Scan Predicates & RFs
// =============================================================================
//
// Defines the lightweight pushed-predicate and runtime-filter contracts shared
// by both storage formats (RocksDB RowStore and PAX Columnar ZoneMaps /
// Mini-Blocks) and the execution-layer scan sessions (`execution/scan/`):
//   - `ScanPredOp` & `PushedColumnPredicate`: single-column comparison and
//     nullability predicates with pre-encoded MemComparable ascending bounds
//     (`KeyCodec::EncodeValueAsc`) for O(1) RowGroup ZoneMap pruning.
//   - `PopulatePushedPredicateEncodings`: strict type/scale validation and
//     non-NULL MemComparable bound encoding.
//   - `EvalPushedPredicateOnVector` / `EvalPushedPredicateOnRow`: native
//     PostgreSQL 3VL vectorized and row-level predicate evaluators.
//   - `PushedRuntimeFilter`: format-agnostic HashJoin Runtime Filter hook
//     carrying optional MemComparable Min/Max bounds and a chunk-filter callback.
//   - `PushedSpatialPredicate` & `SpatialZoneMap*` helpers: lossless block-only
//     spatial ZoneMap pruning contract for PAX columnar RowGroups/Mini-Blocks.
//
// Dependency Invariant:
//   Depends strictly on `common/` (zero `txn/`, `catalog/`, `columnar/`,
//   `execution/`, `planner/`, or `<rocksdb/...>` includes).
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"

namespace rocksql {

// Supported single-column comparison and nullability predicates pushed down
// into storage scans for O(1) RowGroup ZoneMap pruning and Mini-Block /
// Stage-1 late materialization.
enum class ScanPredOp : uint8_t {
  EQ = 0,
  NE = 1,
  LT = 2,
  LE = 3,
  GT = 4,
  GE = 5,
  IS_NULL = 6,
  IS_NOT_NULL = 7,
  IN_LIST = 8,
  BETWEEN = 9,
};

// Single-column pushed predicate with optional pre-encoded MemComparable
// ascending bounds (`KeyCodec::EncodeValueAsc`) for O(1) ZoneMap checks.
//
// Type & NULL Invariants:
//   - Every non-NULL literal (`literal`, `literal_hi`, `in_values[i]`) MUST
//     strictly match `table.columns[col_idx].type` (including exact `NUMERIC`
//     precision and scale).
//   - SQL `NULL` values are NEVER encoded into `encoded_lo`, `encoded_hi`, or
//     `encoded_in`.
struct PushedColumnPredicate {
  uint32_t col_idx = 0;  // Logical index in `TableCatalogEntry::columns`
  uint32_t col_id = 0;   // Immutable `ColumnDef::col_id`
  ScanPredOp op = ScanPredOp::EQ;

  Value literal;                 // Used by EQ/NE/LT/LE/GT/GE and BETWEEN lo
  Value literal_hi;              // Used by BETWEEN hi
  std::vector<Value> in_values;  // Used by IN_LIST

  // Pre-encoded MemComparable ascending keys (`KeyCodec::EncodeValueAsc`).
  std::string encoded_lo;
  std::string encoded_hi;
  std::vector<std::string> encoded_in;
};

// Validates literal types against `col_type` (requiring exact match, including
// `NUMERIC(precision, scale)`) and populates `encoded_lo`, `encoded_hi`, and
// `encoded_in` for all non-NULL comparison literals via
// `KeyCodec::EncodeValueAsc`. Never encodes SQL `NULL` into the encoded bound
// strings.
[[nodiscard]] Status PopulatePushedPredicateEncodings(
    const LogicalType& col_type, PushedColumnPredicate* pred);

// Evaluates a single-column `PushedColumnPredicate` directly against a decoded
// columnar `Vector` over `row_count` rows, narrowing `*in_out_sel` /
// `*in_out_count` in place under PostgreSQL three-valued SQL filter semantics.
//
// Selection Contract:
//   - If `in_out_sel->empty()`, evaluates logical rows `[0, *in_out_count)`.
//     If all rows survive, `in_out_sel` remains empty; otherwise `in_out_sel`
//     is populated with the surviving row indices and `*in_out_count` is
//     updated to match `in_out_sel->size()`.
//   - If `!in_out_sel->empty()`, evaluates only `in_out_sel->indices[0 ..
//     *in_out_count - 1]`, compacting survivors in place and updating both
//     `in_out_sel->indices.size()` and `*in_out_count`.
//   - Important (Compact Late-Materialized Vectors): when `vec` was decoded
//     compactly via `PaxSegmentReader::DecodeMiniBlockColumn(..., optional_sel,
//     sel_count)` into slots `[0, sel_count)`, callers MUST pass a fresh local
//     selection `[0, sel_count)` (with `row_count = sel_count`) rather than the
//     sparse Mini-Block `SelectionVector`, and then remap surviving local
//     positions back onto the Mini-Block `SelectionVector`
//     (`mb_sel[out++] = mb_sel[local_sel.get_index(k)]`).
void EvalPushedPredicateOnVector(const PushedColumnPredicate& pred,
                                 const Vector& vec, uint32_t row_count,
                                 SelectionVector* in_out_sel,
                                 uint32_t* in_out_count);

// Evaluates a single-column `PushedColumnPredicate` directly against row
// `row_idx` of a flat `Vector` under PostgreSQL three-valued SQL filter
// semantics (zero heap allocations). Used by `RowStoreScanSession` Stage-1
// inline filtering to reject rows BEFORE copying wide payloads into
// `RawRowArena`.
[[nodiscard]] bool EvalPushedPredicateOnRow(const PushedColumnPredicate& pred,
                                            const Vector& vec,
                                            uint32_t row_idx);

// Format-agnostic pushed HashJoin Runtime Filter hook decoupling
// `rocksql_columnar` from `execution/runtime_filter.hpp`.
struct PushedRuntimeFilter {
  static constexpr uint32_t kCompositeColSentinel =
      std::numeric_limits<uint32_t>::max();

  uint32_t col_idx = kCompositeColSentinel;  // Single-column target or sentinel
  uint32_t col_id = kCompositeColSentinel;

  // Optional pre-encoded MemComparable ascending bounds for O(1) ZoneMap
  // RowGroup pruning.
  std::optional<std::string> encoded_min_key;
  std::optional<std::string> encoded_max_key;

  // True when the build side was empty so every RowGroup can be skipped in O(1).
  bool always_false = false;

  // Evaluates the Runtime Filter against a materialized `DataChunk` (matching
  // the scan's projected output schema) and narrows `*in_out_sel` /
  // `*in_out_count` in place.
  std::function<void(const DataChunk&, SelectionVector*, uint32_t*)> eval_fn;
};

// Lossless ZoneMap-only spatial pruning hint pushed to PAX columnar scans.
// Never replaces exact topological Refine in `PhysicalSeqScan::residual_filter_`.
struct PushedSpatialPredicate {
  uint32_t col_idx = 0;  // Logical index in `TableCatalogEntry::columns`
  uint32_t col_id = 0;   // Immutable `ColumnDef::col_id`

  // 1 box for planar / normal spherical queries, 2 boxes for antimeridian
  // `ST_DWithinSphere` splits, or 0 boxes when the predicate is unsatisfiable
  // (e.g., `NULL` / `EMPTY` non-`EQUALS` query or negative radius) after passing
  // parity checks.
  std::array<BBox2D, 2> query_boxes{};
  uint8_t box_count = 0;

  // Exact query SRID (`0` = unspecified, compatible with any SRID).
  int32_t query_srid = 0;

  // True for `ST_DWithinSphere` (requires block `uniform_srid in {0, 4326}`
  // and `bbox` inside `[-180, 180] x [-90, 90]` before pruning).
  bool require_geographic_bounds = false;

  // True when `ST_Equals` is evaluated with an `EMPTY` query geometry (must
  // NOT prune any block with `has_empty == true`).
  bool allow_empty_match = false;

  // True when a later `AND` conjunct in `WHERE` may raise a runtime error
  // (`NULL AND <fault>` must evaluate `<fault>`, so only prune blocks with
  // `null_count == 0`).
  bool require_no_nulls = false;

  // Optional leaf containment check for `CONTAINS`/`COVERS` (`item ⊇ query`,
  // so block MBR must contain `query_boxes[0]`).
  bool require_block_contains_query = false;
};

// Returns true iff a block's spatial summary passes all fault-safety parity
// gates for `sp` (metadata presence, `NULL AND <fault>` guard, SRID
// compatibility, and geographic coordinate bounds). Callers evaluating a
// conjunction of `PushedSpatialPredicate`s MUST verify this returns true for
// every predicate before allowing any single predicate to prune the block via
// `SpatialZoneMapIsDisjoint`.
[[nodiscard]] inline bool SpatialZoneMapPassesParityGates(
    const SpatialZoneMap& zm, bool has_zm, uint32_t null_count,
    const PushedSpatialPredicate& sp) noexcept {
  if (!has_zm) {
    return false;
  }
  if (sp.require_no_nulls && null_count > 0u) {
    return false;
  }
  if (sp.query_srid != 0) {
    if (zm.uniform_srid == -1 ||
        (zm.uniform_srid != 0 && zm.uniform_srid != sp.query_srid)) {
      return false;
    }
  }
  if (sp.require_geographic_bounds) {
    if (zm.uniform_srid != 0 && zm.uniform_srid != 4326) {
      return false;
    }
    if (zm.has_bbox && !(zm.bbox.min_x >= -180.0 && zm.bbox.max_x <= 180.0 &&
                         zm.bbox.min_y >= -90.0 && zm.bbox.max_y <= 90.0)) {
      return false;
    }
  }
  return true;
}

// Returns true iff no row in a parity-verified block can satisfy `sp`.
// Kept separate from `SpatialZoneMapPassesParityGates` so `allow_empty_match`
// (e.g., `ST_Equals(g1, 'POINT EMPTY')`) prevents `g1` itself from pruning
// without blocking another disjoint conjunct in the same `AND`.
[[nodiscard]] inline bool SpatialZoneMapIsDisjoint(
    const SpatialZoneMap& zm, const PushedSpatialPredicate& sp) noexcept {
  if (sp.allow_empty_match && zm.has_empty) {
    return false;
  }
  if (sp.box_count == 0u || !zm.has_bbox) {
    return true;
  }
  if (sp.box_count > sp.query_boxes.size()) {
    return false;
  }
  if (sp.require_block_contains_query && sp.box_count == 1u) {
    return !BBoxContains(zm.bbox, sp.query_boxes[0]);
  }
  for (uint8_t i = 0; i < sp.box_count; ++i) {
    if (BBoxOverlaps(zm.bbox, sp.query_boxes[i])) {
      return false;
    }
  }
  return true;
}

// Convenience single-predicate check combining fault-parity verification and
// spatial disjointness pruning.
[[nodiscard]] inline bool SpatialZoneMapCanPrune(
    const SpatialZoneMap& zm, bool has_zm, uint32_t null_count,
    const PushedSpatialPredicate& sp) noexcept {
  return SpatialZoneMapPassesParityGates(zm, has_zm, null_count, sp) &&
         SpatialZoneMapIsDisjoint(zm, sp);
}

}  // namespace rocksql
