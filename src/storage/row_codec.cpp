// =============================================================================
// storage/row_codec.cpp — Compact Row & MVCC Tombstone Value Codec
// =============================================================================

#include "storage/row_codec.hpp"

#include <bit>
#include <cassert>
#include <limits>

namespace rocksql {
namespace {

constexpr size_t kRowHeaderFixedBytes = 5;  // tag(1) + schema_ver(2) + col_count(2)

void WriteUint16LE(char* dst, uint16_t value) {
  dst[0] = static_cast<char>(value & 0xFFu);
  dst[1] = static_cast<char>((value >> 8) & 0xFFu);
}

void WriteUint32LE(char* dst, uint32_t value) {
  for (size_t i = 0; i < 4; ++i) {
    dst[i] = static_cast<char>((value >> (i * 8)) & 0xFFu);
  }
}

void AppendUint32LE(uint32_t value, std::string* out) {
  for (size_t i = 0; i < 4; ++i) {
    out->push_back(static_cast<char>((value >> (i * 8)) & 0xFFu));
  }
}

void AppendUint64LE(uint64_t value, std::string* out) {
  for (size_t i = 0; i < 8; ++i) {
    out->push_back(static_cast<char>((value >> (i * 8)) & 0xFFu));
  }
}

void AppendUint128LE(UInt128 value, std::string* out) {
  for (size_t i = 0; i < 16; ++i) {
    out->push_back(static_cast<char>((value >> (i * 8)) & UInt128{0xFFu}));
  }
}

uint16_t ReadUint16LE(const char* src) {
  return static_cast<uint16_t>(static_cast<uint8_t>(src[0])) |
         static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(src[1])) << 8);
}

uint32_t ReadUint32LE(const char* src) {
  uint32_t value = 0;
  for (size_t i = 0; i < 4; ++i) {
    value |= static_cast<uint32_t>(static_cast<uint8_t>(src[i])) << (i * 8);
  }
  return value;
}

uint64_t ReadUint64LE(const char* src) {
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value |= static_cast<uint64_t>(static_cast<uint8_t>(src[i])) << (i * 8);
  }
  return value;
}

UInt128 ReadUint128LE(const char* src) {
  UInt128 value = 0;
  for (size_t i = 0; i < 16; ++i) {
    value |= static_cast<UInt128>(static_cast<uint8_t>(src[i])) << (i * 8);
  }
  return value;
}

void AppendColumnPayload(const Value& val, std::string* out) {
  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      out->push_back(val.GetBool() ? '\x01' : '\x00');
      return;

    case TypeId::INT4:
      AppendUint32LE(static_cast<uint32_t>(val.GetInt4()), out);
      return;

    case TypeId::INT8:
      AppendUint64LE(static_cast<uint64_t>(val.GetInt8()), out);
      return;

    case TypeId::FLOAT8:
      AppendUint64LE(std::bit_cast<uint64_t>(val.GetFloat8()), out);
      return;

    case TypeId::TEXT:
      // Stored raw without chunk escaping because `col_offsets` records exact bounds.
      out->append(val.GetText());
      return;

    case TypeId::NUMERIC:
      AppendUint128LE(static_cast<UInt128>(val.GetNumeric()), out);
      return;

    case TypeId::DATE:
      AppendUint32LE(static_cast<uint32_t>(val.GetDate()), out);
      return;

    case TypeId::TIMESTAMP:
      AppendUint64LE(static_cast<uint64_t>(val.GetTimestamp()), out);
      return;

    case TypeId::TIMESTAMPTZ:
      AppendUint64LE(static_cast<uint64_t>(val.GetTimestampTz()), out);
      return;

    case TypeId::INTERVAL: {
      const PgInterval iv = val.GetInterval();
      AppendUint32LE(static_cast<uint32_t>(iv.months), out);
      AppendUint32LE(static_cast<uint32_t>(iv.days), out);
      AppendUint64LE(static_cast<uint64_t>(iv.usecs), out);
      return;
    }

    case TypeId::UUID: {
      const PgUuid uuid = val.GetUuid();
      out->append(reinterpret_cast<const char*>(uuid.bytes.data()), 16);
      return;
    }

    case TypeId::BYTEA:
      out->append(val.GetBytea());
      return;

    case TypeId::JSONB:
      out->append(val.GetJsonb());
      return;

    case TypeId::ARRAY:
    case TypeId::STRUCT:
      RowCodec::EncodeCompositeCell(val, out);
      return;

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      assert(false && "Non-null column cannot have SQL_NULL or INVALID TypeId");
      return;
  }
}

Result<Value> DecodeColumnPayload(LogicalType type, std::string_view cell) {
  switch (type.id) {
    case TypeId::BOOLEAN: {
      if (cell.size() != 1) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid BOOLEAN payload length");
      }
      const uint8_t b = static_cast<uint8_t>(cell[0]);
      if (b == 0x00) {
        return Value::MakeBool(false);
      }
      if (b == 0x01) {
        return Value::MakeBool(true);
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec: invalid BOOLEAN byte");
    }

    case TypeId::INT4:
      if (cell.size() != 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INT4 payload length");
      }
      return Value::MakeInt4(static_cast<int32_t>(ReadUint32LE(cell.data())));

    case TypeId::INT8:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INT8 payload length");
      }
      return Value::MakeInt8(static_cast<int64_t>(ReadUint64LE(cell.data())));

    case TypeId::FLOAT8:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid FLOAT8 payload length");
      }
      return Value::MakeFloat8(std::bit_cast<double>(ReadUint64LE(cell.data())));

    case TypeId::TEXT:
      return Value::MakeText(std::string(cell));

    case TypeId::NUMERIC:
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid NUMERIC payload length");
      }
      return Value::MakeNumeric(
          static_cast<Int128>(ReadUint128LE(cell.data())), type.precision,
          type.scale);

    case TypeId::DATE:
      if (cell.size() != 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid DATE payload length");
      }
      return Value::MakeDate(static_cast<int32_t>(ReadUint32LE(cell.data())));

    case TypeId::TIMESTAMP:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid TIMESTAMP payload length");
      }
      return Value::MakeTimestamp(
          static_cast<int64_t>(ReadUint64LE(cell.data())));

    case TypeId::TIMESTAMPTZ:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid TIMESTAMPTZ payload length");
      }
      return Value::MakeTimestampTz(
          static_cast<int64_t>(ReadUint64LE(cell.data())));

    case TypeId::INTERVAL: {
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INTERVAL payload length");
      }
      PgInterval iv;
      iv.months = static_cast<int32_t>(ReadUint32LE(cell.data()));
      iv.days = static_cast<int32_t>(ReadUint32LE(cell.data() + 4));
      iv.usecs = static_cast<int64_t>(ReadUint64LE(cell.data() + 8));
      return Value::MakeInterval(iv);
    }

    case TypeId::UUID: {
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid UUID payload length");
      }
      PgUuid uuid;
      std::memcpy(uuid.bytes.data(), cell.data(), 16);
      return Value::MakeUuid(uuid);
    }

    case TypeId::BYTEA:
      return Value::MakeBytea(std::string(cell));

    case TypeId::JSONB:
      return Value::MakeJsonb(std::string(cell));

    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return RowCodec::DecodeCompositeCell(std::move(type), cell);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec: non-null column has SQL_NULL/INVALID schema type");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "RowCodec: unknown column TypeId");
}

Result<Value> DecodeCompositeCellRec(const LogicalType& type,
                                     std::string_view cell, uint8_t depth) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "RowCodec: composite payload exceeds max depth");
  }
  if (cell.size() < 4u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowCodec: truncated composite cell header");
  }

  const uint32_t count = ReadUint32LE(cell.data());
  if (type.id == TypeId::STRUCT && count != type.StructFields().size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowCodec: composite STRUCT field count does not match schema");
  }

  const size_t bitmap_bytes = (static_cast<size_t>(count) + 7u) / 8u;
  const size_t offsets_pos = 4u + bitmap_bytes;
  const size_t header_size = offsets_pos + static_cast<size_t>(count) * 4u;
  if (cell.size() < header_size) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowCodec: truncated composite cell directory");
  }

  const size_t payload_size = cell.size() - header_size;
  std::vector<Value> items;
  items.reserve(count);

  const LogicalType* arr_elem =
      (type.id == TypeId::ARRAY) ? &type.ArrayElemType() : nullptr;
  const auto* struct_fields =
      (type.id == TypeId::STRUCT) ? &type.StructFields() : nullptr;

  for (uint32_t i = 0; i < count; ++i) {
    const LogicalType& item_type =
        (arr_elem != nullptr) ? *arr_elem : (*struct_fields)[i].type;

    const uint8_t b = static_cast<uint8_t>(cell[4u + (i / 8u)]);
    if ((b & (1u << (i % 8u))) != 0) {
      items.push_back(Value::Null(item_type));
      continue;
    }

    const uint32_t start_off =
        (i == 0) ? 0u
                 : ReadUint32LE(cell.data() + offsets_pos +
                                static_cast<size_t>(i - 1u) * 4u);
    const uint32_t end_off =
        ReadUint32LE(cell.data() + offsets_pos + static_cast<size_t>(i) * 4u);
    if (start_off > end_off || end_off > payload_size) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec: corrupt composite item offsets");
    }

    const std::string_view item_bytes =
        cell.substr(header_size + start_off, end_off - start_off);
    Result<Value> decoded =
        item_type.IsComposite()
            ? DecodeCompositeCellRec(item_type, item_bytes,
                                     static_cast<uint8_t>(depth + 1))
            : DecodeColumnPayload(item_type, item_bytes);
    if (!decoded.ok()) {
      return decoded.status();
    }
    items.push_back(std::move(decoded).value());
  }

  if (type.id == TypeId::ARRAY) {
    return Value::MakeArray(type, std::move(items));
  }
  return Value::MakeStruct(type, std::move(items));
}

}  // namespace

void RowCodec::EncodeCompositeCell(const Value& val, std::string* out) {
  assert(out != nullptr);
  assert(!val.IsNull() && val.Type().IsComposite());

  const std::vector<Value>& items =
      (val.Type().id == TypeId::ARRAY) ? val.GetArray() : val.GetStruct();
  const uint32_t count = static_cast<uint32_t>(items.size());
  const size_t bitmap_bytes = (items.size() + 7u) / 8u;

  const size_t base_pos = out->size();
  AppendUint32LE(count, out);

  const size_t bitmap_pos = out->size();
  out->append(bitmap_bytes, '\0');

  const size_t offsets_pos = out->size();
  out->append(items.size() * 4u, '\0');

  const size_t payload_start = out->size();
  for (size_t i = 0; i < items.size(); ++i) {
    if (items[i].IsNull()) {
      (*out)[bitmap_pos + (i / 8u)] = static_cast<char>(
          static_cast<uint8_t>((*out)[bitmap_pos + (i / 8u)]) |
          static_cast<uint8_t>(1u << (i % 8u)));
    } else {
      AppendColumnPayload(items[i], out);
    }

    const uint32_t end_off =
        static_cast<uint32_t>(out->size() - payload_start);
    const size_t off_idx = offsets_pos + i * 4u;
    (*out)[off_idx] = static_cast<char>(end_off & 0xFFu);
    (*out)[off_idx + 1] = static_cast<char>((end_off >> 8) & 0xFFu);
    (*out)[off_idx + 2] = static_cast<char>((end_off >> 16) & 0xFFu);
    (*out)[off_idx + 3] = static_cast<char>((end_off >> 24) & 0xFFu);
  }
  (void)base_pos;
}

Result<Value> RowCodec::DecodeCompositeCell(LogicalType type,
                                            std::string_view cell) {
  if (!type.IsComposite()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowCodec::DecodeCompositeCell called with non-composite type");
  }
  return DecodeCompositeCellRec(type, cell, /*depth=*/0);
}

std::string RowCodec::EncodeTombstone() {
  return std::string(1, static_cast<char>(kTombstoneTag));
}

std::string RowCodec::EncodeLiveRow(uint16_t schema_version,
                                    std::span<const Value> cols) {
  assert(cols.size() <= std::numeric_limits<uint16_t>::max());

  const uint16_t col_count = static_cast<uint16_t>(cols.size());
  const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
  const size_t offsets_pos = kRowHeaderFixedBytes + bitmap_bytes;
  const size_t header_size = offsets_pos + static_cast<size_t>(col_count) * 4u;

  std::string out(header_size, '\0');
  out.reserve(header_size + static_cast<size_t>(col_count) * 8u);

  out[0] = static_cast<char>(kLiveTag);
  WriteUint16LE(&out[1], schema_version);
  WriteUint16LE(&out[3], col_count);

  for (uint16_t i = 0; i < col_count; ++i) {
    if (cols[i].IsNull()) {
      out[kRowHeaderFixedBytes + (i / 8u)] |=
          static_cast<char>(1u << (i % 8u));
    } else {
      AppendColumnPayload(cols[i], &out);
    }

    const size_t payload_end = out.size() - header_size;
    assert(payload_end <= std::numeric_limits<uint32_t>::max());
    // Index `out[...]` after payload append so vector/string growth never
    // invalidates a cached pointer into the offset table.
    WriteUint32LE(&out[offsets_pos + static_cast<size_t>(i) * 4u],
                  static_cast<uint32_t>(payload_end));
  }

  return out;
}

void RowCodec::LiveRowBuilder::Begin(uint16_t schema_version,
                                     uint16_t col_count, std::string* out) {
  assert(out != nullptr);
  out_ = out;
  col_count_ = col_count;
  cur_col_ = 0;

  const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
  offsets_pos_ = kRowHeaderFixedBytes + bitmap_bytes;
  header_size_ = offsets_pos_ + static_cast<size_t>(col_count) * 4u;

  out_->clear();
  if (out_->capacity() < header_size_ + static_cast<size_t>(col_count) * 8u) {
    out_->reserve(header_size_ + static_cast<size_t>(col_count) * 8u);
  }
  out_->assign(header_size_, '\0');

  (*out_)[0] = static_cast<char>(kLiveTag);
  WriteUint16LE(&(*out_)[1], schema_version);
  WriteUint16LE(&(*out_)[3], col_count);
}

void RowCodec::LiveRowBuilder::RecordColumnEndOffset() noexcept {
  assert(out_ != nullptr && cur_col_ < col_count_);
  const size_t payload_end = out_->size() - header_size_;
  assert(payload_end <= std::numeric_limits<uint32_t>::max());
  // Re-index `(*out_)[...]` after payload append so buffer growth never
  // invalidates a pointer into the offset directory.
  WriteUint32LE(&(*out_)[offsets_pos_ + static_cast<size_t>(cur_col_) * 4u],
                static_cast<uint32_t>(payload_end));
  ++cur_col_;
}

void RowCodec::LiveRowBuilder::AppendNull() {
  assert(out_ != nullptr && cur_col_ < col_count_);
  (*out_)[kRowHeaderFixedBytes + (cur_col_ / 8u)] |=
      static_cast<char>(1u << (cur_col_ % 8u));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendBool(bool v) {
  out_->push_back(v ? '\x01' : '\x00');
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendInt4(int32_t v) {
  AppendUint32LE(static_cast<uint32_t>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendInt8(int64_t v) {
  AppendUint64LE(static_cast<uint64_t>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendFloat8(double v) {
  AppendUint64LE(std::bit_cast<uint64_t>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendNumeric(Int128 v) {
  AppendUint128LE(static_cast<UInt128>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendDate(int32_t v) {
  AppendUint32LE(static_cast<uint32_t>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendTimestamp(int64_t v) {
  AppendUint64LE(static_cast<uint64_t>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendTimestampTz(int64_t v) {
  AppendUint64LE(static_cast<uint64_t>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendInterval(const PgInterval& iv) {
  AppendUint32LE(static_cast<uint32_t>(iv.months), out_);
  AppendUint32LE(static_cast<uint32_t>(iv.days), out_);
  AppendUint64LE(static_cast<uint64_t>(iv.usecs), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendUuid(const PgUuid& uuid) {
  out_->append(reinterpret_cast<const char*>(uuid.bytes.data()), 16);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendRawBytes(std::string_view bytes) {
  out_->append(bytes);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendCompositeValue(const Value& val) {
  EncodeCompositeCell(val, out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::Finish() noexcept {
  assert(cur_col_ == col_count_);
}

bool RowCodec::IsTombstone(std::string_view raw_val) noexcept {
  return !raw_val.empty() && static_cast<uint8_t>(raw_val[0]) == kTombstoneTag;
}

Result<std::vector<Value>> RowCodec::DecodeRow(
    std::string_view raw_val,
    std::span<const LogicalType> schema,
    std::span<const uint32_t> projected_col_indices) {
  if (raw_val.size() < kRowHeaderFixedBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowCodec::DecodeRow: truncated row header");
  }

  const uint8_t tag = static_cast<uint8_t>(raw_val[0]);
  if (tag != kLiveTag) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowCodec::DecodeRow: expected live row tag");
  }

  const uint16_t col_count = ReadUint16LE(raw_val.data() + 3);
  if (col_count != schema.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowCodec::DecodeRow: row column count does not match schema");
  }

  const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
  const size_t offsets_pos = kRowHeaderFixedBytes + bitmap_bytes;
  const size_t header_size = offsets_pos + static_cast<size_t>(col_count) * 4u;
  if (raw_val.size() < header_size) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowCodec::DecodeRow: truncated row directory");
  }

  const size_t payload_size = raw_val.size() - header_size;
  std::vector<Value> result;
  result.reserve(projected_col_indices.size());

  for (uint32_t col_idx : projected_col_indices) {
    if (col_idx >= col_count) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRow: projected column index out of range");
    }

    const uint8_t bitmap_byte =
        static_cast<uint8_t>(raw_val[kRowHeaderFixedBytes + (col_idx / 8u)]);
    if ((bitmap_byte & (1u << (col_idx % 8u))) != 0) {
      result.push_back(Value::Null(schema[col_idx]));
      continue;
    }

    const uint32_t start_off =
        (col_idx == 0)
            ? 0u
            : ReadUint32LE(raw_val.data() + offsets_pos +
                           static_cast<size_t>(col_idx - 1u) * 4u);
    const uint32_t end_off =
        ReadUint32LE(raw_val.data() + offsets_pos +
                     static_cast<size_t>(col_idx) * 4u);
    if (start_off > end_off || end_off > payload_size) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: corrupt column offsets");
    }

    const std::string_view cell =
        raw_val.substr(header_size + start_off, end_off - start_off);
    auto decoded = DecodeColumnPayload(schema[col_idx], cell);
    if (!decoded.ok()) {
      return decoded.status();
    }
    result.push_back(std::move(decoded).value());
  }

  return result;
}

}  // namespace rocksql
