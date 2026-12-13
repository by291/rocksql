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
//
// Dependency Invariant:
//   Depends strictly on `common/` (zero `txn/`, `catalog/`, `columnar/`,
//   `execution/`, `planner/`, or `<rocksdb/...>` includes).
// =============================================================================

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "common/base/status.hpp"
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
  uint32_t col_idx = 0;           // Logical index in `TableCatalogEntry::columns`
  uint32_t col_id = 0;            // Immutable `ColumnDef::col_id`
  ScanPredOp op = ScanPredOp::EQ;

  Value literal;                  // Used by EQ/NE/LT/LE/GT/GE and BETWEEN lo
  Value literal_hi;               // Used by BETWEEN hi
  std::vector<Value> in_values;   // Used by IN_LIST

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

}  // namespace rocksql
