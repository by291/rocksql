#pragma once

// =============================================================================
// execution/tuple_utils.hpp — Tuple Key Encoding, Ordering & Chunk Utilities
// =============================================================================
//
// Shared value-ordering, canonical key-encoding, and row/DataChunk transfer
// helpers consumed across `HashAgg`, `Distinct`, `Sort`, `HashJoin`,
// `NestedLoopJoin`, `Union`, `QueryResultSink`, and correlated subquery
// execution:
//
//   1. PostgreSQL Total Ordering (`CompareNonNullPgValues`, `CompareSortValues`):
//      Matches PG ordering across all RockSQL scalar types (`-Inf < finite <
//      +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`, explicit `NULLS FIRST` /
//      `NULLS LAST` independent of `ASC` / `DESC`).
//   2. Canonical Grouping/Join Keys (`AppendCanonicalKey`,
//      `AppendCanonicalVectorKey`, `EncodeTupleKey`, `EncodeVectorTupleKey`):
//      Delegates to `KeyCodec::EncodeValueAsc` for prefix-free byte keys
//      matching PG distinctness (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`,
//      embedded `\0`-safe `TEXT`, exact `NUMERIC`).
//   3. Row & `DataChunk` Materialization / Transfer (`ExtractChunkRow`,
//      `EmitMaterializedRows`, `WriteRowValuesToChunk`, `CopyChunkRowToChunk`,
//      `NullPadChunkCols`, `CollectProbeOperatorChunks`,
//      `DrainBufferedDataChunk`).
// =============================================================================

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"

namespace rocksql {

class PhysicalOperator;
struct TableCatalogEntry;
enum class SourceResult;

// -----------------------------------------------------------------------------
// PostgreSQL Total Value Ordering
// -----------------------------------------------------------------------------

// Compares two non-NULL `Value`s of identical `TypeId` using PostgreSQL total
// order (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`).
[[nodiscard]] int CompareNonNullPgValues(const Value& a,
                                         const Value& b) noexcept;

// Compares two possibly-NULL `Value`s obeying `is_desc` and explicit
// `nulls_first` placement (NULL ordering is never flipped by `is_desc`).
[[nodiscard]] int CompareSortValues(const Value& a, const Value& b,
                                    bool is_desc, bool nulls_first) noexcept;

// -----------------------------------------------------------------------------
// Canonical Tuple Key Encoding
// -----------------------------------------------------------------------------

// Appends a canonical MemComparable key encoding of `val` into `*out`.
void AppendCanonicalKey(const Value& val, std::string* out);

// Appends a canonical MemComparable key encoding of `vec[row_idx]` into `*out`.
void AppendCanonicalVectorKey(const Vector& vec, size_t row_idx,
                              std::string* out);

// Clears `*out` and appends canonical encodings for every column of
// `chunk` at `row_idx`.
void EncodeTupleKey(const DataChunk& chunk, size_t row_idx, std::string* out);

// Clears `*out` and appends canonical encodings for every `Vector` in `cols` at
// `row_idx`.
void EncodeVectorTupleKey(std::span<const Vector> cols, size_t row_idx,
                          std::string* out);

// -----------------------------------------------------------------------------
// Row & `DataChunk` Materialization / Transfer Helpers
// -----------------------------------------------------------------------------

// Extracts one row from `chunk` at `row_idx`, normalizing untyped `SQL_NULL`
// slots to `schema_types[col]`.
[[nodiscard]] std::vector<Value> ExtractChunkRow(
    const DataChunk& chunk, size_t row_idx,
    std::span<const LogicalType> schema_types);

// Streams up to `kStandardVectorSize` rows starting at `*cursor` from `rows`
// into `chunk`, advancing `*cursor` and returning `HAVE_MORE_OUTPUT` or
// `FINISHED`.
[[nodiscard]] Result<SourceResult> EmitMaterializedRows(
    const std::vector<std::vector<Value>>& rows, size_t col_count,
    size_t* cursor, DataChunk* chunk);

// Writes `row[0 .. row.size() - 1]` into `dst` at logical row `dst_row`,
// starting at column `dst_col_offset`.
void WriteRowValuesToChunk(std::span<const Value> row, DataChunk* dst,
                           size_t dst_row, size_t dst_col_offset);

// Copies all columns of `src` at logical row `src_row` into `dst` at logical
// row `dst_row`, starting at column `dst_col_offset`.
void CopyChunkRowToChunk(const DataChunk& src, size_t src_row, DataChunk* dst,
                         size_t dst_row, size_t dst_col_offset);

// Marks `[dst_col_offset .. dst_col_offset + col_count - 1]` NULL at `dst_row`.
void NullPadChunkCols(DataChunk* dst, size_t dst_row, size_t dst_col_offset,
                      size_t col_count);

// Pumps `probe_op->Execute(input, ...)` across all `HAVE_MORE_OUTPUT` rounds,
// appending non-empty chunks into `*out_chunks`.
[[nodiscard]] Status CollectProbeOperatorChunks(
    PhysicalOperator* probe_op, const DataChunk& input,
    std::span<const LogicalType> output_types,
    std::vector<DataChunk>* out_chunks);

// Maps a table column index (`table_col_idx` in `full_schema`) to its target
// output slot (`out_col_idx` in a `DataChunk`) for two-stage late
// materialization.
struct ProjectedColumnTarget {
  uint32_t table_col_idx = 0;
  uint32_t out_col_idx = 0;
};

// Zero-allocation `RowCodec` direct-to-`DataChunk` decoder used by `SeqScan`,
// `IndexScan`, and `MultiIndexScan` hot paths. Validates the live row header,
// transparently handles `table.schema_version` / `schema_history` evolution
// (materializing frozen `missing_default_value`s for absent columns and
// skipping dropped columns in O(1)), and writes each projected column directly
// into `dst->data(out_c)` at row `dst_row`.
[[nodiscard]] Status DecodeLiveRowToChunk(
    std::string_view raw_val,
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
    std::span<const uint32_t> projected_col_indices,
    DataChunk* dst,
    size_t dst_row);

// Decodes only the column subset specified by `targets` from `raw_val` into
// `dst->data(t.out_col_idx)` at row `dst_row`, enabling two-stage late
// materialization (Stage 1: filter/RF columns only; Stage 2: deferred payload
// columns for surviving rows only) with full `RowCodec v2` schema-evolution
// support. Validates the `RowCodec` live row header even when `targets.empty()`
// (supporting zero-column pure filters such as `WHERE 1 = 0` or `WHERE $1 > 0`).
[[nodiscard]] Status DecodeLiveRowColumnsToChunk(
    std::string_view raw_val,
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
    std::span<const ProjectedColumnTarget> targets,
    DataChunk* dst,
    size_t dst_row);

// Pops the next chunk at `*cursor` from `chunks` into `dst` via zero-copy
// vector references, releasing the drained chunk and returning `true` if a
// chunk was produced.
[[nodiscard]] bool DrainBufferedDataChunk(std::vector<DataChunk>* chunks,
                                          size_t* cursor, DataChunk* dst);

// Computes a deterministic owned-memory byte estimate for `chunk` across all
// columns: fixed slot buffers, validity masks, variable-length `TEXT`/`BYTEA`/
// `JSONB` string payload bytes, and recursive `ARRAY`/`STRUCT` child vectors.
// Used for exact `MemoryTracker` accounting on `QueryResultSink`, materialized
// `Portal`s, and `WindowPageCache`.
[[nodiscard]] uint64_t EstimateChunkMemoryBytes(
    const DataChunk& chunk) noexcept;

// Estimates incremental owned payload bytes (variable-length `TEXT`/`BYTEA`/
// `JSONB` strings and `ARRAY`/`STRUCT` child storage) that `AppendChunkRows`
// will add when coalescing logical rows `[start_row, start_row + count)` from
// `src` into an already-allocated destination `DataChunk`. Used to run
// `TryReserveNonSpillable()` BEFORE mutating the destination chunk so a
// `53200 out_of_memory` failure leaves the chunk completely untouched.
[[nodiscard]] uint64_t EstimateChunkSlicePayloadBytes(
    const DataChunk& src, size_t start_row, size_t count) noexcept;

// Computes a deterministic owned-memory byte estimate for a boxed `Value`
// (recursively accounting `TEXT`/`BYTEA`/`JSONB`/`NUMERIC`/`ARRAY`/`STRUCT`
// heap storage). Used by `SubqueryExecCache` and materialized `Portal`s.
[[nodiscard]] uint64_t EstimateValueMemoryBytes(const Value& val) noexcept;

// Computes a deterministic owned-memory byte estimate for materialized
// `std::vector<std::vector<Value>>` row payloads.
[[nodiscard]] uint64_t EstimateRowsMemoryBytes(
    const std::vector<std::vector<Value>>& rows) noexcept;

// Appends `count` rows `[start_row, start_row + count)` from `src` (handling
// `FLAT`, `CONSTANT`, and `DICTIONARY` layouts cleanly via `CopySlotFrom`)
// into `dst` starting at `dst->size()`, advancing `dst->SetCardinality(...)`.
// Guarantees `dst` owns 100% unshared `VectorBuffer`s with zero upstream
// buffer pinning.
void AppendChunkRows(DataChunk* dst, const DataChunk& src, size_t start_row,
                     size_t count);

}  // namespace rocksql
