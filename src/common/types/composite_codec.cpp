// =============================================================================
// common/types/composite_codec.cpp — Binary Scalar & Composite Cell Codec
// =============================================================================

#include "common/types/composite_codec.hpp"

#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"

namespace rocksql {
namespace {

void AppendUint128Le(UInt128 value, std::string* out) {
  for (unsigned i = 0; i < 16; ++i) {
    out->push_back(static_cast<char>((value >> (i * 8u)) & UInt128{0xFFu}));
  }
}

[[nodiscard]] UInt128 DecodeUint128Le(const char* src) noexcept {
  UInt128 value = 0;
  for (unsigned i = 0; i < 16; ++i) {
    value |= static_cast<UInt128>(static_cast<uint8_t>(src[i])) << (i * 8u);
  }
  return value;
}

[[nodiscard]] Result<Value> DecodeCompositeCellRec(const LogicalType& type,
                                                   std::string_view cell,
                                                   uint8_t depth) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "CompositeCodec: composite payload exceeds max depth");
  }

  if (cell.size() < 4u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CompositeCodec: truncated composite cell header");
  }

  const uint32_t count = binary_codec::DecodeU32Le(cell.data());
  if (type.id == TypeId::STRUCT && count != type.StructFields().size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CompositeCodec: composite STRUCT field count does not match schema");
  }

  const size_t bitmap_bytes = (static_cast<size_t>(count) + 7u) / 8u;
  const size_t offsets_pos = 4u + bitmap_bytes;
  const size_t header_size = offsets_pos + static_cast<size_t>(count) * 4u;
  if (cell.size() < header_size) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CompositeCodec: truncated composite cell directory");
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

    const uint8_t bitmap_byte = static_cast<uint8_t>(cell[4u + (i / 8u)]);
    if ((bitmap_byte & (1u << (i % 8u))) != 0) {
      items.push_back(Value::Null(item_type));
      continue;
    }

    const uint32_t start_off =
        (i == 0) ? 0u
                 : binary_codec::DecodeU32Le(cell.data() + offsets_pos +
                                             static_cast<size_t>(i - 1u) * 4u);
    const uint32_t end_off = binary_codec::DecodeU32Le(
        cell.data() + offsets_pos + static_cast<size_t>(i) * 4u);
    if (start_off > end_off || end_off > payload_size) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CompositeCodec: corrupt composite item offsets");
    }

    const std::string_view item_bytes =
        cell.substr(header_size + start_off, end_off - start_off);
    Result<Value> decoded =
        item_type.IsComposite()
            ? DecodeCompositeCellRec(item_type, item_bytes,
                                     static_cast<uint8_t>(depth + 1u))
            : DecodeCellPayload(item_type, item_bytes);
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

void AppendCellPayload(const Value& val, std::string* out) {
  assert(out != nullptr);
  assert(!val.IsNull());

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      out->push_back(val.GetBool() ? '\x01' : '\x00');
      return;

    case TypeId::INT4:
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(val.GetInt4()));
      return;

    case TypeId::INT8:
      binary_codec::AppendU64Le(out, static_cast<uint64_t>(val.GetInt8()));
      return;

    case TypeId::FLOAT8:
      binary_codec::AppendU64Le(out, std::bit_cast<uint64_t>(val.GetFloat8()));
      return;

    case TypeId::TEXT:
      // Stored raw without chunk escaping because enclosing offsets record
      // exact byte spans.
      out->append(val.GetText());
      return;

    case TypeId::NUMERIC:
      AppendUint128Le(static_cast<UInt128>(val.GetNumeric()), out);
      return;

    case TypeId::DATE:
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(val.GetDate()));
      return;

    case TypeId::TIMESTAMP:
      binary_codec::AppendU64Le(out, static_cast<uint64_t>(val.GetTimestamp()));
      return;

    case TypeId::TIMESTAMPTZ:
      binary_codec::AppendU64Le(out,
                                static_cast<uint64_t>(val.GetTimestampTz()));
      return;

    case TypeId::INTERVAL: {
      const PgInterval iv = val.GetInterval();
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(iv.months));
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(iv.days));
      binary_codec::AppendU64Le(out, static_cast<uint64_t>(iv.usecs));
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

    case TypeId::JSONPATH:
      out->append(val.GetJsonpath());
      return;

    case TypeId::VECTOR:
      out->append(val.GetVectorBytes());
      return;

    case TypeId::GEOMETRY:
      out->append(val.GetGeometryBytes());
      return;

    case TypeId::ARRAY:
    case TypeId::STRUCT:
      EncodeCompositeCell(val, out);
      return;

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      assert(false && "Non-null cell cannot have SQL_NULL or INVALID TypeId");
      return;
  }
}

Result<Value> DecodeCellPayload(const LogicalType& type,
                                std::string_view cell) {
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
      return Value::MakeInt4(
          static_cast<int32_t>(binary_codec::DecodeU32Le(cell.data())));

    case TypeId::INT8:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INT8 payload length");
      }
      return Value::MakeInt8(
          static_cast<int64_t>(binary_codec::DecodeU64Le(cell.data())));

    case TypeId::FLOAT8:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid FLOAT8 payload length");
      }
      return Value::MakeFloat8(
          std::bit_cast<double>(binary_codec::DecodeU64Le(cell.data())));

    case TypeId::TEXT:
      return Value::MakeText(std::string(cell));

    case TypeId::NUMERIC:
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid NUMERIC payload length");
      }
      return Value::MakeNumeric(
          static_cast<Int128>(DecodeUint128Le(cell.data())), type.precision,
          type.scale);

    case TypeId::DATE:
      if (cell.size() != 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid DATE payload length");
      }
      return Value::MakeDate(
          static_cast<int32_t>(binary_codec::DecodeU32Le(cell.data())));

    case TypeId::TIMESTAMP:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid TIMESTAMP payload length");
      }
      return Value::MakeTimestamp(
          static_cast<int64_t>(binary_codec::DecodeU64Le(cell.data())));

    case TypeId::TIMESTAMPTZ:
      if (cell.size() != 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid TIMESTAMPTZ payload length");
      }
      return Value::MakeTimestampTz(
          static_cast<int64_t>(binary_codec::DecodeU64Le(cell.data())));

    case TypeId::INTERVAL: {
      if (cell.size() != 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec: invalid INTERVAL payload length");
      }

      PgInterval iv;
      iv.months = static_cast<int32_t>(binary_codec::DecodeU32Le(cell.data()));
      iv.days =
          static_cast<int32_t>(binary_codec::DecodeU32Le(cell.data() + 4));
      iv.usecs =
          static_cast<int64_t>(binary_codec::DecodeU64Le(cell.data() + 8));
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

    case TypeId::JSONPATH:
      return Value::MakeJsonpath(std::string(cell));

    case TypeId::VECTOR:
      return Value::MakeVector(std::string(cell), type.vector_dim);

    case TypeId::GEOMETRY:
      return Value::MakeGeometry(std::string(cell), type.GeomSubtype(),
                                 type.GeomSrid());

    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return DecodeCompositeCell(type, cell);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec: non-null column has SQL_NULL/INVALID schema type");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "RowCodec: unknown column TypeId");
}

void EncodeCompositeCell(const Value& val, std::string* out) {
  assert(out != nullptr);
  assert(!val.IsNull() && val.Type().IsComposite());

  const std::vector<Value>& items =
      (val.Type().id == TypeId::ARRAY) ? val.GetArray() : val.GetStruct();
  const uint32_t count = static_cast<uint32_t>(items.size());
  const size_t bitmap_bytes = (items.size() + 7u) / 8u;

  binary_codec::AppendU32Le(out, count);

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
      AppendCellPayload(items[i], out);
    }

    // Re-index into `(*out)` after appending each item payload so string
    // reallocation never invalidates the offset-directory write address.
    const uint32_t end_off = static_cast<uint32_t>(out->size() - payload_start);
    binary_codec::EncodeU32Le(end_off, &(*out)[offsets_pos + i * 4u]);
  }
}

Result<Value> DecodeCompositeCell(const LogicalType& type,
                                  std::string_view cell) {
  if (!type.IsComposite()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DecodeCompositeCell called with non-composite type");
  }

  return DecodeCompositeCellRec(type, cell, /*depth=*/0);
}

}  // namespace rocksql
