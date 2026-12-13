// =============================================================================
// runtime/vector/chunk_utils.cpp — Pure `DataChunk` & `Vector` Row Transfer Helpers
// =============================================================================

#include "runtime/vector/chunk_utils.hpp"

#include <cassert>
#include <utility>

namespace rocksql {

std::vector<Value> ExtractChunkRow(const DataChunk& chunk, size_t row_idx,
                                   std::span<const LogicalType> schema_types) {
  const size_t col_count = chunk.column_count();
  std::vector<Value> row;
  row.reserve(col_count);

  for (size_t c = 0; c < col_count; ++c) {
    Value v = chunk.data(c).GetValue(row_idx);
    if (v.IsNull() && v.Type().id == TypeId::SQL_NULL &&
        c < schema_types.size()) {
      v = Value::Null(schema_types[c]);
    }
    row.push_back(std::move(v));
  }
  return row;
}

void WriteRowValuesToChunk(std::span<const Value> row, DataChunk* dst,
                           size_t dst_row, size_t dst_col_offset) {
  assert(dst != nullptr);

  const size_t col_count = row.size();
  for (size_t c = 0; c < col_count; ++c) {
    if (row[c].IsNull()) {
      dst->data(dst_col_offset + c).SetNull(dst_row);
    } else {
      dst->data(dst_col_offset + c).SetValue(dst_row, row[c]);
    }
  }
}

void CopyChunkRowToChunk(const DataChunk& src, size_t src_row, DataChunk* dst,
                         size_t dst_row, size_t dst_col_offset) {
  assert(dst != nullptr);
  CopyVectorSpanRowToChunk(src.columns(), src_row, dst, dst_row,
                           dst_col_offset);
}

void CopyVectorSpanRowToChunk(std::span<const Vector> src_vecs, size_t src_row,
                              DataChunk* dst, size_t dst_row,
                              size_t dst_col_offset) {
  assert(dst != nullptr);

  const size_t col_count = src_vecs.size();
  for (size_t c = 0; c < col_count; ++c) {
    dst->data(dst_col_offset + c).CopySlotFrom(dst_row, src_vecs[c], src_row);
  }
}

void NullPadChunkCols(DataChunk* dst, size_t dst_row, size_t dst_col_offset,
                      size_t col_count) {
  assert(dst != nullptr);

  for (size_t c = 0; c < col_count; ++c) {
    dst->data(dst_col_offset + c).SetNull(dst_row);
  }
}

bool DrainBufferedDataChunk(std::vector<DataChunk>* chunks, size_t* cursor,
                            DataChunk* dst) {
  assert(chunks != nullptr && cursor != nullptr && dst != nullptr);
  if (*cursor >= chunks->size()) {
    return false;
  }

  DataChunk& src = (*chunks)[(*cursor)++];
  for (size_t c = 0; c < dst->column_count(); ++c) {
    dst->data(c).Reference(src.data(c));
  }
  dst->SetCardinality(src.size());
  src = DataChunk{};
  return true;
}

}  // namespace rocksql
