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

#include "catalog/table_row_codec.hpp"
#include "common/types/composite_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "execution/operator_base.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Canonical Tuple Key Encoding
// -----------------------------------------------------------------------------

void AppendCanonicalKey(const Value& val, std::string* out) {
  KeyCodec::EncodeValueAsc(val, out);
}

void AppendCanonicalVectorKey(const Vector& vec, size_t row_idx,
                              std::string* out) {
  KeyCodec::KeyBuilder builder(out);
  if (vec.IsNull(row_idx)) {
    builder.AppendNull();
    return;
  }

  switch (vec.type().id) {
    case TypeId::BOOLEAN:
      builder.AppendBool(vec.GetBool(row_idx));
      return;
    case TypeId::INT4:
      builder.AppendInt4(vec.GetInt4(row_idx));
      return;
    case TypeId::INT8:
      builder.AppendInt8(vec.GetInt8(row_idx));
      return;
    case TypeId::FLOAT8:
      builder.AppendFloat8(vec.GetFloat8(row_idx));
      return;
    case TypeId::TEXT:
      builder.AppendText(vec.GetText(row_idx));
      return;
    case TypeId::NUMERIC:
      builder.AppendNumeric(vec.GetNumeric(row_idx));
      return;
    case TypeId::DATE:
      builder.AppendDate(vec.GetDate(row_idx));
      return;
    case TypeId::TIMESTAMP:
      builder.AppendTimestamp(vec.GetTimestamp(row_idx));
      return;
    case TypeId::TIMESTAMPTZ:
      builder.AppendTimestampTz(vec.GetTimestampTz(row_idx));
      return;
    case TypeId::INTERVAL:
      builder.AppendInterval(vec.GetInterval(row_idx));
      return;
    case TypeId::UUID:
      builder.AppendUuid(vec.GetUuid(row_idx));
      return;
    case TypeId::BYTEA:
      builder.AppendBytea(vec.GetBytea(row_idx));
      return;
    case TypeId::JSONB:
      builder.AppendJsonb(vec.GetJsonb(row_idx));
      return;
    case TypeId::JSONPATH:
      assert(false && "AppendCanonicalVectorKey called on non-orderable JSONPATH");
      return;
    case TypeId::VECTOR:
      builder.AppendValue(vec.GetValue(row_idx));
      return;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      builder.AppendValue(vec.GetValue(row_idx));
      return;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      builder.AppendNull();
      return;
  }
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

void EncodeVectorTupleKey(std::span<const Vector* const> cols, size_t row_idx,
                          std::string* out) {
  out->clear();
  for (const Vector* col : cols) {
    if (col == nullptr) {
      KeyCodec::KeyBuilder(out).AppendNull();
    } else {
      AppendCanonicalVectorKey(*col, row_idx, out);
    }
  }
}

// -----------------------------------------------------------------------------
// Row & `DataChunk` Materialization / Transfer Helpers
// -----------------------------------------------------------------------------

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

Status CollectProbeOperatorChunks(PhysicalOperator* probe_op,
                                  const DataChunk& input,
                                  std::span<const LogicalType> output_types,
                                  std::vector<DataChunk>* out_chunks) {
  if (probe_op == nullptr || out_chunks == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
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
        out_chunk = DataChunk();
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
                                           const LogicalType& col_type,
                                           bool is_null,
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

    case TypeId::JSONPATH:
      vec->SetJsonpath(dst_row, cell);
      return Status::Ok();

    case TypeId::VECTOR:
      vec->SetVectorBytes(dst_row, cell);
      return Status::Ok();

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      auto decoded = DecodeCompositeCell(col_type, cell);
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
                            const TableCatalogEntry& table,
                            std::span<const LogicalType> full_schema,
                            std::span<const uint32_t> projected_col_indices,
                            DataChunk* dst, size_t dst_row) {
  if (dst == nullptr || dst->column_count() != projected_col_indices.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DecodeLiveRowToChunk: null chunk or column count mismatch");
  }

  return ForEachTableRowCell(
      table, raw_val, full_schema, projected_col_indices,
      [&](size_t out_c, const LogicalType& col_type, bool is_null,
          std::string_view cell) -> Status {
        return DecodeRowCellToVector(&dst->data(out_c), dst_row, col_type,
                                     is_null, cell);
      },
      [&](size_t out_c, const Value& default_val) -> Status {
        dst->data(out_c).SetValue(dst_row, default_val);
        return Status::Ok();
      });
}

Status DecodeLiveRowColumnsToChunk(
    std::string_view raw_val, const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema,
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
  // still delegating to `ForEachTableRowCell` so row headers and schema
  // versions are always validated even when `targets.empty()`.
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

  return ForEachTableRowCell(
      table, raw_val, full_schema, table_cols,
      [&](size_t pos, const LogicalType& col_type, bool is_null,
          std::string_view cell) -> Status {
        return DecodeRowCellToVector(&dst->data(targets[pos].out_col_idx),
                                     dst_row, col_type, is_null, cell);
      },
      [&](size_t pos, const Value& default_val) -> Status {
        dst->data(targets[pos].out_col_idx).SetValue(dst_row, default_val);
        return Status::Ok();
      });
}

namespace {

// Recursively estimates owned backing bytes for a single columnar `Vector`
// across `active_rows` logical rows (accounting for fixed slot storage,
// validity bitset words, active variable-length string bytes, and nested
// `ARRAY`/`STRUCT` children).
[[nodiscard]] uint64_t EstimateVectorMemoryBytes(const Vector& vec,
                                                 size_t active_rows) noexcept {
  const size_t cap = vec.capacity();
  if (cap == 0 && active_rows == 0) {
    return 0;
  }

  // Validity bitset storage (`ValidityMask` stores 1 bit per slot in uint64_t).
  uint64_t bytes = static_cast<uint64_t>((cap + 63u) / 64u) * sizeof(uint64_t);

  switch (vec.type().id) {
    case TypeId::BOOLEAN:
      bytes += static_cast<uint64_t>(cap) * sizeof(uint8_t);
      break;

    case TypeId::INT4:
    case TypeId::DATE:
      bytes += static_cast<uint64_t>(cap) * sizeof(int32_t);
      break;

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      bytes += static_cast<uint64_t>(cap) * sizeof(int64_t);
      break;

    case TypeId::FLOAT8:
      bytes += static_cast<uint64_t>(cap) * sizeof(double);
      break;

    case TypeId::NUMERIC:
      bytes += static_cast<uint64_t>(cap) * sizeof(Int128);
      break;

    case TypeId::INTERVAL:
      bytes += static_cast<uint64_t>(cap) * sizeof(PgInterval);
      break;

    case TypeId::UUID:
      bytes += static_cast<uint64_t>(cap) * sizeof(PgUuid);
      break;

    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR: {
      bytes += static_cast<uint64_t>(cap) * sizeof(std::string_view);

      // Sum variable-length string arena payloads across valid rows. For a
      // broadcast `CONSTANT` vector, count physical slot 0 only once so we do
      // not over-report repeated references by `active_rows`x.
      const size_t scan_rows = (vec.vector_type() == VectorType::CONSTANT)
                                   ? ((active_rows > 0) ? 1u : 0u)
                                   : active_rows;
      for (size_t r = 0; r < scan_rows; ++r) {
        if (vec.IsNull(r)) {
          continue;
        }
        if (vec.type().id == TypeId::TEXT) {
          bytes += static_cast<uint64_t>(vec.GetText(r).size());
        } else if (vec.type().id == TypeId::BYTEA) {
          bytes += static_cast<uint64_t>(vec.GetBytea(r).size());
        } else if (vec.type().id == TypeId::JSONB) {
          bytes += static_cast<uint64_t>(vec.GetJsonb(r).size());
        } else if (vec.type().id == TypeId::JSONPATH) {
          bytes += static_cast<uint64_t>(vec.GetJsonpath(r).size());
        } else {
          bytes += static_cast<uint64_t>(vec.GetVectorBytes(r).size());
        }
      }
      break;
    }

    case TypeId::ARRAY:
      bytes += static_cast<uint64_t>(cap) * sizeof(ListEntry);
      if (cap > 0) {
        bytes +=
            EstimateVectorMemoryBytes(vec.ListChild(), vec.ListChildSize());
      }
      break;

    case TypeId::STRUCT:
      if (cap > 0) {
        const size_t field_count = vec.StructChildren().size();
        for (size_t f = 0; f < field_count; ++f) {
          const Vector& child = vec.StructChild(f);
          const size_t child_rows =
              (vec.vector_type() == VectorType::CONSTANT)
                  ? ((active_rows > 0 && !vec.IsNull(0)) ? 1u : 0u)
                  : ((vec.vector_type() == VectorType::DICTIONARY)
                         ? child.capacity()
                         : active_rows);
          bytes += EstimateVectorMemoryBytes(child, child_rows);
        }
      }
      break;

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
  }

  return bytes;
}

[[nodiscard]] uint64_t FixedVectorSlotBytes(TypeId type_id) noexcept {
  switch (type_id) {
    case TypeId::BOOLEAN:
      return sizeof(uint8_t);
    case TypeId::INT4:
    case TypeId::DATE:
      return sizeof(int32_t);
    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return sizeof(int64_t);
    case TypeId::FLOAT8:
      return sizeof(double);
    case TypeId::NUMERIC:
      return sizeof(Int128);
    case TypeId::INTERVAL:
      return sizeof(PgInterval);
    case TypeId::UUID:
      return sizeof(PgUuid);
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
      return sizeof(std::string_view);
    case TypeId::ARRAY:
      return sizeof(ListEntry);
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }
  return 0;
}

[[nodiscard]] uint64_t FixedVectorTypeSlotBytes(const Vector& vec) noexcept {
  if (vec.type().id == TypeId::STRUCT) {
    uint64_t sum = 0;
    for (const auto& child : vec.StructChildren()) {
      if (child != nullptr) {
        sum += FixedVectorTypeSlotBytes(*child);
      }
    }
    return sum;
  }
  return FixedVectorSlotBytes(vec.type().id);
}

// Recursively estimates incremental owned payload bytes added when copying
// logical rows `[start_row, start_row + count)` of `vec` into a pre-allocated
// `FLAT` destination vector via `CopySlotFrom`.
[[nodiscard]] uint64_t EstimateVectorSlicePayloadBytes(const Vector& vec,
                                                       size_t start_row,
                                                       size_t count) noexcept {
  if (count == 0) {
    return 0;
  }

  uint64_t bytes = 0;
  switch (vec.type().id) {
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
      // `CopySlotFrom` deep-copies every logical row into the destination
      // `StringHeap`, even when `vec` is `CONSTANT` or `DICTIONARY`.
      for (size_t i = 0; i < count; ++i) {
        const size_t r = start_row + i;
        if (vec.IsNull(r)) {
          continue;
        }
        if (vec.type().id == TypeId::TEXT) {
          bytes += static_cast<uint64_t>(vec.GetText(r).size());
        } else if (vec.type().id == TypeId::BYTEA) {
          bytes += static_cast<uint64_t>(vec.GetBytea(r).size());
        } else if (vec.type().id == TypeId::JSONB) {
          bytes += static_cast<uint64_t>(vec.GetJsonb(r).size());
        } else if (vec.type().id == TypeId::JSONPATH) {
          bytes += static_cast<uint64_t>(vec.GetJsonpath(r).size());
        } else {
          bytes += static_cast<uint64_t>(vec.GetVectorBytes(r).size());
        }
      }
      break;

    case TypeId::ARRAY: {
      if (vec.capacity() == 0) {
        break;
      }
      const Vector& child = vec.ListChild();
      const uint64_t elem_fixed_bytes = FixedVectorTypeSlotBytes(child);
      for (size_t i = 0; i < count; ++i) {
        const size_t r = start_row + i;
        if (vec.IsNull(r)) {
          continue;
        }
        const ListEntry entry = vec.GetListEntry(r);
        if (entry.length == 0) {
          continue;
        }
        bytes += static_cast<uint64_t>(entry.length) * elem_fixed_bytes;
        bytes +=
            EstimateVectorSlicePayloadBytes(child, entry.offset, entry.length);
      }
      break;
    }

    case TypeId::STRUCT: {
      if (vec.capacity() == 0) {
        break;
      }
      const size_t field_count = vec.StructChildren().size();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = start_row + i;
        if (vec.IsNull(r)) {
          continue;
        }
        const size_t phys_row = vec.PhysicalIndex(r);
        for (size_t f = 0; f < field_count; ++f) {
          bytes += EstimateVectorSlicePayloadBytes(vec.StructChild(f), phys_row,
                                                   /*count=*/1);
        }
      }
      break;
    }

    default:
      break;
  }

  return bytes;
}

}  // namespace

uint64_t EstimateChunkMemoryBytes(const DataChunk& chunk) noexcept {
  if (chunk.column_count() == 0 && chunk.size() == 0 && chunk.capacity() == 0) {
    return 0;
  }

  uint64_t total = static_cast<uint64_t>(sizeof(DataChunk));
  const size_t col_count = chunk.column_count();
  const size_t active_rows = chunk.size();
  for (size_t c = 0; c < col_count; ++c) {
    total += EstimateVectorMemoryBytes(chunk.data(c), active_rows);
  }
  return total;
}

uint64_t EstimateChunkSlicePayloadBytes(const DataChunk& src, size_t start_row,
                                        size_t count) noexcept {
  if (count == 0 || start_row >= src.size()) {
    return 0;
  }

  const size_t clamped_count = std::min(count, src.size() - start_row);
  uint64_t total = 0;
  const size_t col_count = src.column_count();
  for (size_t c = 0; c < col_count; ++c) {
    total +=
        EstimateVectorSlicePayloadBytes(src.data(c), start_row, clamped_count);
  }
  return total;
}

uint64_t EstimateValueMemoryBytes(const Value& val) noexcept {
  uint64_t bytes = static_cast<uint64_t>(sizeof(Value));
  if (val.IsNull()) {
    return bytes;
  }

  switch (val.Type().id) {
    case TypeId::TEXT:
      bytes += static_cast<uint64_t>(val.GetText().size());
      break;
    case TypeId::BYTEA:
      bytes += static_cast<uint64_t>(val.GetBytea().size());
      break;
    case TypeId::JSONB:
      bytes += static_cast<uint64_t>(val.GetJsonb().size());
      break;
    case TypeId::JSONPATH:
      bytes += static_cast<uint64_t>(val.GetJsonpath().size());
      break;
    case TypeId::VECTOR:
      bytes += static_cast<uint64_t>(val.GetVectorBytes().size());
      break;
    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      bytes += static_cast<uint64_t>(elems.capacity()) * sizeof(Value);
      for (const Value& elem : elems) {
        bytes += EstimateValueMemoryBytes(elem);
      }
      break;
    }
    case TypeId::STRUCT: {
      const auto& fields = val.GetStruct();
      bytes += static_cast<uint64_t>(fields.capacity()) * sizeof(Value);
      for (const Value& field : fields) {
        bytes += EstimateValueMemoryBytes(field);
      }
      break;
    }
    default:
      break;
  }

  return bytes;
}

uint64_t EstimateRowsMemoryBytes(
    const std::vector<std::vector<Value>>& rows) noexcept {
  if (rows.empty()) {
    return 0;
  }

  uint64_t total =
      static_cast<uint64_t>(rows.capacity()) * sizeof(std::vector<Value>);
  for (const auto& row : rows) {
    total += static_cast<uint64_t>(row.capacity()) * sizeof(Value);
    for (const Value& v : row) {
      total += EstimateValueMemoryBytes(v);
    }
  }
  return total;
}

void AppendChunkRows(DataChunk* dst, const DataChunk& src, size_t start_row,
                     size_t count) {
  assert(dst != nullptr);
  assert(dst->column_count() == src.column_count());
  assert(start_row + count <= src.size());
  assert(dst->size() + count <= dst->capacity());

  if (count == 0) {
    return;
  }

  const size_t dst_start = dst->size();
  const size_t col_count = src.column_count();

  // Copy column-by-column so each vector's flat buffer stays hot in L1 cache
  // and `CopySlotFrom` deep-copies varlen/composite payloads into `dst`'s
  // privately owned `VectorBuffer`s without `Value` boxing.
  for (size_t c = 0; c < col_count; ++c) {
    Vector& dst_col = dst->data(c);
    const Vector& src_col = src.data(c);
    for (size_t i = 0; i < count; ++i) {
      dst_col.CopySlotFrom(dst_start + i, src_col, start_row + i);
    }
  }

  dst->SetCardinality(dst_start + count);
}

}  // namespace rocksql
