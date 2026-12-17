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

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/chunk_utils.hpp"
#include "common/vector/data_chunk.hpp"

namespace rocksql {

class PhysicalOperator;
class ToastResolver;
struct TableCatalogEntry;
enum class SourceResult;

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

// Zero-allocation pointer-span overload of `EncodeVectorTupleKey` for
// non-contiguous `DataChunk` column subsets (e.g., composite Runtime Filters).
void EncodeVectorTupleKey(std::span<const Vector* const> cols, size_t row_idx,
                          std::string* out);

// -----------------------------------------------------------------------------
// Row & `DataChunk` Materialization / Transfer Helpers
// -----------------------------------------------------------------------------

// Streams up to `kStandardVectorSize` rows starting at `*cursor` from `rows`
// into `chunk`, advancing `*cursor` and returning `HAVE_MORE_OUTPUT` or
// `FINISHED`.
[[nodiscard]] Result<SourceResult> EmitMaterializedRows(
    const std::vector<std::vector<Value>>& rows, size_t col_count,
    size_t* cursor, DataChunk* chunk);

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
// skipping dropped columns in O(1)), resolves TOAST-encoded cells via
// `toast_resolver` (skipping detoasting with NULL placeholders for columns
// marked non-zero in `skip_detoast_columns`), and writes each projected column
// directly into `dst->data(out_c)` at row `dst_row`.
[[nodiscard]] Status DecodeLiveRowToChunk(
    std::string_view raw_val, const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
    std::span<const uint32_t> projected_col_indices, DataChunk* dst,
    size_t dst_row, const ToastResolver* toast_resolver = nullptr,
    std::span<const uint8_t> skip_detoast_columns = {});

// Decodes only the column subset specified by `targets` from `raw_val` into
// `dst->data(t.out_col_idx)` at row `dst_row`, enabling two-stage late
// materialization (Stage 1: filter/RF columns only; Stage 2: deferred payload
// columns for surviving rows only) with full `RowCodec v2` schema-evolution
// and TOAST detoasting support. Validates the `RowCodec` live row header even
// when `targets.empty()` (supporting zero-column pure filters such as
// `WHERE 1 = 0` or `WHERE $1 > 0`).
[[nodiscard]] Status DecodeLiveRowColumnsToChunk(
    std::string_view raw_val, const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
    std::span<const ProjectedColumnTarget> targets, DataChunk* dst,
    size_t dst_row, const ToastResolver* toast_resolver = nullptr,
    std::span<const uint8_t> skip_detoast_columns = {});

// Batch-decodes `raw_rows` into `dst` starting at `dst_row_offset` for the
// projected column subset `targets`. Pass 1 decodes all inline and
// `INLINE_COMPRESSED` cells immediately while collecting `EXTERNAL_POINTER`
// references; Pass 2 resolves every external pointer in a single batched
// `toast_resolver->MultiGetBlobs(...)` call and records toast telemetry.
[[nodiscard]] Status DecodeLiveRowBatchColumnsToChunk(
    std::span<const std::string_view> raw_rows, const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
    std::span<const ProjectedColumnTarget> targets, DataChunk* dst,
    const ToastResolver* toast_resolver,
    std::span<const uint8_t> skip_detoast_columns = {},
    size_t dst_row_offset = 0);

// Convenience batch decoder writing `projected_col_indices[c]` into
// `dst->data(c)` for every row in `raw_rows`, issuing at most one batched
// `MultiGetBlobs` call across all external TOAST pointers in the batch.
[[nodiscard]] Status DecodeLiveRowBatchToChunk(
    std::span<const std::string_view> raw_rows, const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
    std::span<const uint32_t> projected_col_indices, DataChunk* dst,
    const ToastResolver* toast_resolver,
    std::span<const uint8_t> skip_detoast_columns = {},
    size_t dst_row_offset = 0);

// Computes a deterministic owned-memory byte estimate for `chunk` across all
// columns: fixed slot buffers, validity masks, variable-length `TEXT`/`BYTEA`/
// `JSONB` string payload bytes, and recursive `ARRAY`/`STRUCT` child vectors.
// Used for exact `OperatorMemoryPool` accounting on `QueryResultSink`,
// materialized `Portal`s, and `WindowPageCache`.
[[nodiscard]] uint64_t EstimateChunkMemoryBytes(
    const DataChunk& chunk) noexcept;

// Estimates incremental owned payload bytes (variable-length `TEXT`/`BYTEA`/
// `JSONB` strings and `ARRAY`/`STRUCT` child storage) that `AppendChunkRows`
// will add when coalescing logical rows `[start_row, start_row + count)` from
// `src` into an already-allocated destination `DataChunk`. Used to run
// `TryReserveNonSpillable()` BEFORE mutating the destination chunk so a
// `53200 out_of_memory` failure leaves the chunk completely untouched.
[[nodiscard]] uint64_t EstimateChunkSlicePayloadBytes(const DataChunk& src,
                                                      size_t start_row,
                                                      size_t count) noexcept;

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
