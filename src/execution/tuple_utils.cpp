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
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/jsonb_utils.hpp"
#include "execution/operator_base.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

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

    case TypeId::ARRAY: {
      const auto& la = a.GetArray();
      const auto& lb = b.GetArray();
      const size_t n = std::min(la.size(), lb.size());
      for (size_t i = 0; i < n; ++i) {
        if (la[i].IsNull() && lb[i].IsNull()) {
          continue;
        }
        // PG array_cmp orders NULL elements greater than non-NULL elements.
        if (la[i].IsNull()) {
          return 1;
        }
        if (lb[i].IsNull()) {
          return -1;
        }
        const int cmp = CompareNonNullPgValues(la[i], lb[i]);
        if (cmp != 0) {
          return cmp;
        }
      }
      return (la.size() < lb.size()) ? -1 : ((la.size() > lb.size()) ? 1 : 0);
    }

    case TypeId::STRUCT: {
      const auto& fa = a.GetStruct();
      const auto& fb = b.GetStruct();
      const size_t n = std::min(fa.size(), fb.size());
      for (size_t i = 0; i < n; ++i) {
        if (fa[i].IsNull() && fb[i].IsNull()) {
          continue;
        }
        // PG record_cmp orders NULL fields greater than non-NULL fields.
        if (fa[i].IsNull()) {
          return 1;
        }
        if (fb[i].IsNull()) {
          return -1;
        }
        const int cmp = CompareNonNullPgValues(fa[i], fb[i]);
        if (cmp != 0) {
          return cmp;
        }
      }
      return (fa.size() < fb.size()) ? -1 : ((fa.size() > fb.size()) ? 1 : 0);
    }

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

namespace {

// Shared zero-allocation cell decoder writing one `RowCodec` cell directly
// into `vec` at row `dst_row`. Reused by both `DecodeLiveRowToChunk` (single
// stage) and `DecodeLiveRowColumnsToChunk` (two-stage late materialization).
[[nodiscard]] Status DecodeRowCellToVector(Vector* vec, size_t dst_row,
                                           LogicalType col_type, bool is_null,
                                           std::string_view cell) {
  if (is_null) {
    vec->SetNull(dst_row);
    return Status::Ok();
  }

  auto read_u32_le = [](const char* p) noexcept -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
  };

  auto read_u64_le = [](const char* p) noexcept -> uint64_t {
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i) {
      value |= static_cast<uint64_t>(static_cast<uint8_t>(p[i])) << (i * 8);
    }
    return value;
  };

  auto read_u128_le = [](const char* p) noexcept -> UInt128 {
    UInt128 value = 0;
    for (size_t i = 0; i < 16; ++i) {
      value |= static_cast<UInt128>(static_cast<uint8_t>(p[i])) << (i * 8);
    }
    return value;
  };

  switch (col_type.id) {
    case TypeId::BOOLEAN: {
      if (cell.size() != 1) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid BOOLEAN payload length");
      }
      const uint8_t b = static_cast<uint8_t>(cell[0]);
      if (b != 0x00 && b != 0x01) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid BOOLEAN byte");
      }
      vec->SetBool(dst_row, b == 0x01);
      return Status::Ok();
    }

    case TypeId::INT4:
      if (cell.size() != 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INT4 payload length");
      }
      vec->SetInt4(dst_row, static_cast<int32_t>(read_u32_le(cell.data())));
      return Status::Ok();

    case TypeId::INT8:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INT8 payload length");
      }
      vec->SetInt8(dst_row, static_cast<int64_t>(read_u64_le(cell.data())));
      return Status::Ok();

    case TypeId::FLOAT8:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid FLOAT8 payload length");
      }
      vec->SetFloat8(dst_row, std::bit_cast<double>(read_u64_le(cell.data())));
      return Status::Ok();

    case TypeId::TEXT:
      vec->SetText(dst_row, cell);
      return Status::Ok();

    case TypeId::NUMERIC:
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid NUMERIC payload length");
      }
      vec->SetNumeric(dst_row, static_cast<Int128>(read_u128_le(cell.data())));
      return Status::Ok();

    case TypeId::DATE:
      if (cell.size() != 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid DATE payload length");
      }
      vec->SetDate(dst_row, static_cast<int32_t>(read_u32_le(cell.data())));
      return Status::Ok();

    case TypeId::TIMESTAMP:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid TIMESTAMP payload length");
      }
      vec->SetTimestamp(dst_row,
                        static_cast<int64_t>(read_u64_le(cell.data())));
      return Status::Ok();

    case TypeId::TIMESTAMPTZ:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid TIMESTAMPTZ payload length");
      }
      vec->SetTimestampTz(dst_row,
                          static_cast<int64_t>(read_u64_le(cell.data())));
      return Status::Ok();

    case TypeId::INTERVAL: {
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INTERVAL payload length");
      }
      PgInterval iv;
      iv.months = static_cast<int32_t>(read_u32_le(cell.data()));
      iv.days = static_cast<int32_t>(read_u32_le(cell.data() + 4));
      iv.usecs = static_cast<int64_t>(read_u64_le(cell.data() + 8));
      vec->SetInterval(dst_row, iv);
      return Status::Ok();
    }

    case TypeId::UUID: {
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid UUID payload length");
      }
      PgUuid uuid;
      std::memcpy(uuid.bytes.data(), cell.data(), 16);
      vec->SetUuid(dst_row, uuid);
      return Status::Ok();
    }

    case TypeId::BYTEA:
      vec->SetBytea(dst_row, cell);
      return Status::Ok();

    case TypeId::JSONB:
      vec->SetJsonb(dst_row, cell);
      return Status::Ok();

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      auto decoded = RowCodec::DecodeCompositeCell(col_type, cell);
      if (!decoded.ok()) {
        return decoded.status();
      }
      vec->SetValue(dst_row, decoded.value());
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec: non-null column has SQL_NULL/INVALID schema type");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "RowCodec: unknown column TypeId");
}

}  // namespace

Status DecodeLiveRowToChunk(std::string_view raw_val,
                            std::span<const LogicalType> full_schema,
                            std::span<const uint32_t> projected_col_indices,
                            DataChunk* dst, size_t dst_row) {
  if (dst == nullptr || dst->column_count() != projected_col_indices.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DecodeLiveRowToChunk: null chunk or column count mismatch");
  }

  return RowCodec::ForEachProjectedCell(
      raw_val, full_schema, projected_col_indices,
      [&](size_t out_c, LogicalType col_type, bool is_null,
          std::string_view cell) -> Status {
        return DecodeRowCellToVector(&dst->data(out_c), dst_row, col_type,
                                     is_null, cell);
      });
}

Status DecodeLiveRowColumnsToChunk(
    std::string_view raw_val, std::span<const LogicalType> full_schema,
    std::span<const ProjectedColumnTarget> targets, DataChunk* dst,
    size_t dst_row) {
  if (dst == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DecodeLiveRowColumnsToChunk: null chunk");
  }

  // Validate target output slots before touching any vector buffers.
  const size_t dst_cols = dst->column_count();
  for (const ProjectedColumnTarget& t : targets) {
    if (t.out_col_idx >= dst_cols) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DecodeLiveRowColumnsToChunk: target out_col_idx out of bounds");
    }
  }

  // Avoid heap allocation on the common path (`<= 64` columns per stage) while
  // still delegating to `RowCodec::ForEachProjectedCell` so row headers are
  // always validated even when `targets.empty()`.
  constexpr size_t kStackCap = 64;
  uint32_t stack_cols[kStackCap];
  std::vector<uint32_t> heap_cols;
  std::span<const uint32_t> table_cols;

  if (targets.size() <= kStackCap) {
    for (size_t i = 0; i < targets.size(); ++i) {
      stack_cols[i] = targets[i].table_col_idx;
    }
    table_cols = std::span<const uint32_t>(stack_cols, targets.size());
  } else {
    heap_cols.resize(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
      heap_cols[i] = targets[i].table_col_idx;
    }
    table_cols = heap_cols;
  }

  return RowCodec::ForEachProjectedCell(
      raw_val, full_schema, table_cols,
      [&](size_t pos, LogicalType col_type, bool is_null,
          std::string_view cell) -> Status {
        return DecodeRowCellToVector(&dst->data(targets[pos].out_col_idx),
                                     dst_row, col_type, is_null, cell);
      });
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
