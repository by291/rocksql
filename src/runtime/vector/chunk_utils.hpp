#pragma once

// =============================================================================
// runtime/vector/chunk_utils.hpp — Pure `DataChunk` & `Vector` Row Transfer Helpers
// =============================================================================
//
// Houses storage-independent, operator-independent `DataChunk` / `Vector` row
// transfer and materialization utilities shared across runtime operators,
// joins, DML sinks, and session result streaming:
//
//   - `ExtractChunkRow`: Boxes one logical row into `std::vector<Value>`.
//   - `WriteRowValuesToChunk`: Writes boxed `Value`s into a `DataChunk` row.
//   - `CopyChunkRowToChunk`: Unboxed zero-allocation copy of all columns of
//     `src[src_row]` into `dst[dst_row]` starting at `dst_col_offset`.
//   - `CopyVectorSpanRowToChunk`: Unboxed copy from a span of `Vector`s into
//     `dst[dst_row]` starting at `dst_col_offset`.
//   - `NullPadChunkCols`: Marks a contiguous column slice NULL at `dst_row`.
//   - `DrainBufferedDataChunk`: Moves the next buffered chunk into `*dst` via
//     zero-copy `Vector::Reference`.
// =============================================================================

#include <cstddef>
#include <span>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/vector/data_chunk.hpp"

namespace rocksql {

// Extracts one row from `chunk` at `row_idx`, normalizing untyped `SQL_NULL`
// slots to `schema_types[col]`.
[[nodiscard]] std::vector<Value> ExtractChunkRow(
    const DataChunk& chunk, size_t row_idx,
    std::span<const LogicalType> schema_types);

// Writes `row[0 .. row.size() - 1]` into `dst` at logical row `dst_row`,
// starting at column `dst_col_offset`.
void WriteRowValuesToChunk(std::span<const Value> row, DataChunk* dst,
                           size_t dst_row, size_t dst_col_offset);

// Copies all columns of `src` at logical row `src_row` into `dst` at logical
// row `dst_row`, starting at column `dst_col_offset` without boxing through
// `Value`.
void CopyChunkRowToChunk(const DataChunk& src, size_t src_row, DataChunk* dst,
                         size_t dst_row, size_t dst_col_offset);

// Copies a single logical row from a span of source `Vector`s (`FLAT`,
// `CONSTANT`, or `DICTIONARY`) directly into `dst` at `dst_row` starting at
// `dst_col_offset` without boxing through `Value`.
void CopyVectorSpanRowToChunk(std::span<const Vector> src_vecs, size_t src_row,
                              DataChunk* dst, size_t dst_row,
                              size_t dst_col_offset);

// Marks `[dst_col_offset .. dst_col_offset + col_count - 1]` NULL at `dst_row`.
void NullPadChunkCols(DataChunk* dst, size_t dst_row, size_t dst_col_offset,
                      size_t col_count);

// Transfers the next buffered `DataChunk` at `(*chunks)[*cursor]` into `*dst`
// via zero-copy `Vector::Reference`, releases the source slot, and advances
// `*cursor`. Returns `false` once `*cursor >= chunks->size()`.
[[nodiscard]] bool DrainBufferedDataChunk(std::vector<DataChunk>* chunks,
                                          size_t* cursor, DataChunk* dst);

}  // namespace rocksql
