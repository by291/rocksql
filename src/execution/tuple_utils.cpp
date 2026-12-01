// =============================================================================
// execution/tuple_utils.cpp — Tuple Key Encoding, Ordering & Chunk Utilities
// =============================================================================
//
// Implements PostgreSQL value ordering (`CompareNonNullPgValues`,
// `CompareSortValues`), canonical MemComparable tuple-key encoding
// (`AppendCanonicalKey`..`EncodeVectorTupleKey`), and row/batch materialization
// helpers shared across blocking breakers, joins, and `QueryResultSink`.
// =============================================================================

#include "execution/tuple_utils.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/jsonb_utils.hpp"
#include "execution/operator_base.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// PostgreSQL Total Value Ordering
// -----------------------------------------------------------------------------

int CompareNonNullPgValues(const Value& a, const Value& b) noexcept {
  assert(!a.IsNull() && !b.IsNull() && a.Type().id == b.Type().id);

  switch (a.Type().id) {
    case TypeId::BOOLEAN: {
      const int ba = a.GetBool() ? 1 : 0;
      const int bb = b.GetBool() ? 1 : 0;
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::INT4: {
      const int32_t ia = a.GetInt4();
      const int32_t ib = b.GetInt4();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::INT8: {
      const int64_t ia = a.GetInt8();
      const int64_t ib = b.GetInt8();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::FLOAT8: {
      // PostgreSQL total order: -Inf < finite < +Inf < NaN, with
      // -0.0 == +0.0 and NaN == NaN.
      const double da = a.GetFloat8();
      const double db = b.GetFloat8();
      const bool a_nan = std::isnan(da);
      const bool b_nan = std::isnan(db);
      if (a_nan && b_nan) {
        return 0;
      }
      if (a_nan) {
        return 1;
      }
      if (b_nan) {
        return -1;
      }
      if (da < db) {
        return -1;
      }
      if (da > db) {
        return 1;
      }
      return 0;
    }

    case TypeId::TEXT: {
      const std::string& sa = a.GetText();
      const std::string& sb = b.GetText();
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }

    case TypeId::NUMERIC: {
      assert(a.Type().scale == b.Type().scale);
      const Int128 na = a.GetNumeric();
      const Int128 nb = b.GetNumeric();
      return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
    }

    case TypeId::DATE: {
      const int32_t da = a.GetDate();
      const int32_t db = b.GetDate();
      return (da < db) ? -1 : ((da > db) ? 1 : 0);
    }

    case TypeId::TIMESTAMP: {
      const int64_t ta = a.GetTimestamp();
      const int64_t tb = b.GetTimestamp();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::TIMESTAMPTZ: {
      const int64_t ta = a.GetTimestampTz();
      const int64_t tb = b.GetTimestampTz();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::INTERVAL:
      return ComparePgInterval(a.GetInterval(), b.GetInterval());

    case TypeId::UUID:
      return ComparePgUuid(a.GetUuid(), b.GetUuid());

    case TypeId::BYTEA: {
      const std::string& ba = a.GetBytea();
      const std::string& bb = b.GetBytea();
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::JSONB:
      return jsonb::CompareJsonbText(a.GetJsonb(), b.GetJsonb());

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }

  return 0;
}

int CompareSortValues(const Value& a, const Value& b, bool is_desc,
                      bool nulls_first) noexcept {
  const bool a_null = a.IsNull();
  const bool b_null = b.IsNull();

  if (a_null && b_null) {
    return 0;
  }
  if (a_null != b_null) {
    // NULL placement obeys `nulls_first` strictly and is NOT flipped by
    // `is_desc` (`ASC NULLS LAST` -> NULL after; `DESC NULLS FIRST` -> before).
    if (nulls_first) {
      return a_null ? -1 : 1;
    }
    return a_null ? 1 : -1;
  }

  const int cmp = CompareNonNullPgValues(a, b);
  return is_desc ? -cmp : cmp;
}

// -----------------------------------------------------------------------------
// Canonical Tuple Key Encoding
// -----------------------------------------------------------------------------

void AppendCanonicalKey(const Value& val, std::string* out) {
  KeyCodec::EncodeValueAsc(val, out);
}

void AppendCanonicalVectorKey(const Vector& vec, size_t row_idx,
                              std::string* out) {
  if (vec.IsNull(row_idx)) {
    out->push_back(static_cast<char>(KeyCodec::kNullMarker));
    return;
  }
  KeyCodec::EncodeValueAsc(vec.GetValue(row_idx), out);
}

void EncodeTupleKey(const DataChunk& chunk, size_t row_idx, std::string* out) {
  out->clear();
  const size_t col_count = chunk.column_count();
  for (size_t c = 0; c < col_count; ++c) {
    AppendCanonicalVectorKey(chunk.data(c), row_idx, out);
  }
}

void EncodeVectorTupleKey(std::span<const Vector> cols, size_t row_idx,
                          std::string* out) {
  out->clear();
  for (const Vector& col : cols) {
    AppendCanonicalVectorKey(col, row_idx, out);
  }
}

// -----------------------------------------------------------------------------
// Row & `DataChunk` Materialization / Transfer Helpers
// -----------------------------------------------------------------------------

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

Result<SourceResult> EmitMaterializedRows(
    const std::vector<std::vector<Value>>& rows, size_t col_count,
    size_t* cursor, DataChunk* chunk) {
  if (chunk == nullptr || cursor == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EmitMaterializedRows called with null pointer");
  }

  if (chunk->column_count() != col_count) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EmitMaterializedRows: chunk column count mismatch");
  }

  chunk->Reset();

  const size_t total = rows.size();
  if (*cursor >= total) {
    return SourceResult::FINISHED;
  }

  const size_t batch = std::min(kStandardVectorSize, total - *cursor);
  for (size_t i = 0; i < batch; ++i) {
    const std::vector<Value>& row = rows[*cursor + i];
    for (size_t c = 0; c < col_count; ++c) {
      chunk->data(c).SetValue(i, row[c]);
    }
  }

  *cursor += batch;
  chunk->SetCardinality(batch);
  return SourceResult::HAVE_MORE_OUTPUT;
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
  const size_t col_count = src.column_count();
  for (size_t c = 0; c < col_count; ++c) {
    const Vector& src_col = src.data(c);
    if (src_col.IsNull(src_row)) {
      dst->data(dst_col_offset + c).SetNull(dst_row);
    } else {
      dst->data(dst_col_offset + c).SetValue(dst_row, src_col.GetValue(src_row));
    }
  }
}

void NullPadChunkCols(DataChunk* dst, size_t dst_row, size_t dst_col_offset,
                      size_t col_count) {
  assert(dst != nullptr);
  for (size_t c = 0; c < col_count; ++c) {
    dst->data(dst_col_offset + c).SetNull(dst_row);
  }
}

Status CollectProbeOperatorChunks(PhysicalOperator* probe_op,
                                  const DataChunk& input,
                                  std::span<const LogicalType> output_types,
                                  std::vector<DataChunk>* out_chunks) {
  if (probe_op == nullptr || out_chunks == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CollectProbeOperatorChunks called with null pointer");
  }

  DataChunk out_chunk;
  out_chunk.Initialize(output_types, kStandardVectorSize);

  while (true) {
    auto res = probe_op->Execute(input, &out_chunk);
    if (!res.ok()) {
      return res.status();
    }

    if (out_chunk.size() > 0) {
      out_chunks->push_back(std::move(out_chunk));
      if (res.value() == OperatorResult::HAVE_MORE_OUTPUT) {
        out_chunk.Initialize(output_types, kStandardVectorSize);
      }
    }

    if (res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
      break;
    }
  }

  return Status::Ok();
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
