// =============================================================================
// storage/key_codec.cpp — MemComparable (Order-Preserving) KV Key Codec
// =============================================================================

#include "storage/key_codec.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

#include "common/base/binary_codec.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/timezone.hpp"
#include "common/types/vector_codec.hpp"

namespace rocksql {
namespace {

constexpr size_t kTextChunkSize = 8;
constexpr uint8_t kTextChunkFullMarker = 0xFF;
constexpr uint8_t kTextChunkEmptyPadMarker = 0xF7;  // 0xFF - 8 padding bytes
constexpr uint64_t kCanonicalNaNBits = 0x7FF8000000000000ULL;
constexpr size_t kTablePrefixBytes = 6;  // [0x01][table_id: 4B][0x00]
constexpr size_t kIndexPrefixBytes = 9;  // [0x02][table_id: 4B][index_id: 4B]

void AppendUint32BE(uint32_t value, std::string* out) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

uint32_t FloatToSortableU32(float f) noexcept {
  if (f == 0.0f) {
    f = 0.0f;
  }
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  return ((bits & 0x80000000u) != 0) ? ~bits : (bits ^ 0x80000000u);
}

float SortableU32ToFloat(uint32_t enc) noexcept {
  const uint32_t bits = ((enc & 0x80000000u) != 0) ? (enc ^ 0x80000000u) : ~enc;
  return std::bit_cast<float>(bits);
}

std::string EncodeVectorSortableBytes(std::string_view raw) {
  const size_t dim = vector_codec::VectorDim(raw);
  std::string sortable;
  sortable.reserve(dim * sizeof(float));
  for (size_t i = 0; i < dim; ++i) {
    AppendUint32BE(FloatToSortableU32(vector_codec::ReadFloatAt(raw, i)),
                   &sortable);
  }
  return sortable;
}

Result<std::string> DecodeVectorSortableBytes(std::string_view sortable) {
  if ((sortable.size() % sizeof(float)) != 0 || sortable.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec: corrupt encoded VECTOR payload length");
  }
  const size_t dim = sortable.size() / sizeof(float);
  std::string raw;
  raw.reserve(sortable.size());
  for (size_t i = 0; i < dim; ++i) {
    const uint32_t enc =
        (static_cast<uint32_t>(static_cast<uint8_t>(sortable[i * 4])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sortable[i * 4 + 1]))
         << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(sortable[i * 4 + 2]))
         << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(sortable[i * 4 + 3]));
    const float f = SortableU32ToFloat(enc);
    binary_codec::AppendU32Le(&raw, std::bit_cast<uint32_t>(f));
  }
  return raw;
}

void AppendUint64BE(uint64_t value, std::string* out) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

void AppendUint128BE(UInt128 value, std::string* out) {
  for (int shift = 120; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & UInt128{0xFFu}));
  }
}

uint32_t ReadUint32BE(const char* src) {
  uint32_t value = 0;
  for (size_t i = 0; i < 4; ++i) {
    value = (value << 8) | static_cast<uint8_t>(src[i]);
  }
  return value;
}

// Encodes canonical `RSG1` geometry into `[srid_be_u32 (4B) || wkb_bytes]`
// so TiDB-style chunked byte-string encoding preserves `(srid, wkb)` order
// identically to `geometry_codec::CompareGeometryBytes`.
std::string EncodeGeometrySortableBytes(std::string_view rsg1) {
  if (rsg1.size() < kGeomHeaderBytes) {
    return std::string(rsg1);
  }
  const uint32_t srid = binary_codec::DecodeU32Le(rsg1.data() + 4);
  const std::string_view wkb = geometry_codec::WkbSlice(rsg1);
  std::string sortable;
  sortable.reserve(4u + wkb.size());
  AppendUint32BE(srid, &sortable);
  sortable.append(wkb);
  return sortable;
}

Result<std::string> DecodeGeometrySortableBytes(std::string_view sortable) {
  if (sortable.size() < 4u + 5u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec: corrupt encoded GEOMETRY payload length");
  }
  const uint32_t raw_srid = ReadUint32BE(sortable.data());
  if (raw_srid > static_cast<uint32_t>(kMaxGeometrySrid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec: encoded GEOMETRY SRID out of range");
  }
  const int32_t srid = static_cast<int32_t>(raw_srid);
  return geometry_codec::EncodeFromWkb(sortable.substr(4u), srid);
}

uint64_t ReadUint64BE(const char* src) {
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value = (value << 8) | static_cast<uint8_t>(src[i]);
  }
  return value;
}

UInt128 ReadUint128BE(const char* src) {
  UInt128 value = 0;
  for (size_t i = 0; i < 16; ++i) {
    value = (value << 8) | static_cast<UInt128>(static_cast<uint8_t>(src[i]));
  }
  return value;
}

// TiDB-style 8-byte chunk encoding for variable-length TEXT:
//   - Every full 8-byte block is emitted verbatim followed by marker `0xFF`.
//   - The final block (< 8 bytes, including an empty 0-byte remainder when the
//     string length is an exact multiple of 8) is padded with `pad_count` (1..8)
//     0x00 bytes and terminated with marker `0xFF - pad_count` (0xF7..0xFE).
//
// Invariant: Two strings differing inside a chunk diverge within the 8 data
// bytes; if one string ends at the chunk boundary while the other continues
// (even with '\0'), the shorter string's marker (`< 0xFF`) compares strictly
// less than either a larger `0xFF - pad_count` in the same final chunk or the
// continuing string's `0xFF` full-chunk marker.
void EncodeTextChunks(std::string_view text, std::string* out) {
  size_t pos = 0;
  while (true) {
    const size_t remaining = text.size() - pos;
    if (remaining >= kTextChunkSize) {
      out->append(text.data() + pos, kTextChunkSize);
      out->push_back(static_cast<char>(kTextChunkFullMarker));
      pos += kTextChunkSize;
      continue;
    }

    const size_t pad_count = kTextChunkSize - remaining;
    out->append(text.data() + pos, remaining);
    out->append(pad_count, '\0');
    out->push_back(static_cast<char>(kTextChunkFullMarker - pad_count));
    break;
  }
}

Result<std::string> DecodeTextChunks(std::string_view* cursor) {
  std::string decoded;
  while (true) {
    if (cursor->size() < kTextChunkSize + 1) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::DecodeValueAsc: truncated TEXT chunk");
    }

    const std::string_view chunk = cursor->substr(0, kTextChunkSize);
    const uint8_t marker = static_cast<uint8_t>((*cursor)[kTextChunkSize]);
    cursor->remove_prefix(kTextChunkSize + 1);

    if (marker == kTextChunkFullMarker) {
      decoded.append(chunk);
      continue;
    }

    if (marker < kTextChunkEmptyPadMarker) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeValueAsc: invalid TEXT chunk marker");
    }

    const size_t pad_count = kTextChunkFullMarker - marker;
    const size_t data_len = kTextChunkSize - pad_count;
    for (size_t i = data_len; i < kTextChunkSize; ++i) {
      if (chunk[i] != '\0') {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeValueAsc: non-zero TEXT padding byte");
      }
    }

    decoded.append(chunk.substr(0, data_len));
    break;
  }

  return decoded;
}

void AppendOrderedValue(const Value& val, bool is_desc, std::string* out) {
  if (is_desc) {
    KeyCodec::EncodeValueDesc(val, out);
  } else {
    KeyCodec::EncodeValueAsc(val, out);
  }
}

Result<Value> DecodeOrderedValue(const LogicalType& type, bool is_desc,
                                 std::string_view* cursor) {
  if (is_desc) {
    return KeyCodec::DecodeValueDesc(type, cursor);
  }
  return KeyCodec::DecodeValueAsc(type, cursor);
}

// Decodes a sequence of encoded column values using per-column `is_desc` flags
// (or all-ascending order when `is_desc` is empty).
Result<std::vector<Value>> DecodeOrderedValues(
    std::span<const LogicalType> types, std::span<const bool> is_desc,
    std::string_view* cursor) {
  std::vector<Value> values;
  values.reserve(types.size());

  for (size_t i = 0; i < types.size(); ++i) {
    const bool desc = !is_desc.empty() && is_desc[i];
    auto decoded = DecodeOrderedValue(types[i], desc, cursor);
    if (!decoded.ok()) {
      return decoded.status();
    }
    values.push_back(std::move(decoded).value());
  }

  return values;
}

std::vector<LogicalType> ToLogicalTypes(std::span<const TypeId> types) {
  std::vector<LogicalType> out;
  out.reserve(types.size());
  for (TypeId t : types) {
    out.push_back(LogicalType{t});
  }
  return out;
}

}  // namespace

void KeyCodec::EncodeValueAsc(const Value& val, std::string* out) {
  assert(out != nullptr);

  if (val.IsNull()) {
    // PostgreSQL ASC defaults to NULLS LAST: 0x01 > 0x00 puts every NULL after
    // every non-NULL value of the same column.
    out->push_back(static_cast<char>(kNullMarker));
    return;
  }

  out->push_back(static_cast<char>(kNonNullMarker));

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      out->push_back(val.GetBool() ? '\x01' : '\x00');
      return;

    case TypeId::INT4: {
      // Flipping the MSB maps two's-complement [INT32_MIN .. INT32_MAX]
      // monotonically onto unsigned [0x00000000 .. 0xFFFFFFFF].
      const uint32_t u =
          static_cast<uint32_t>(val.GetInt4()) ^ (uint32_t{1} << 31);
      AppendUint32BE(u, out);
      return;
    }

    case TypeId::INT8: {
      // Same MSB sign-bit flip across 64 bits.
      const uint64_t u =
          static_cast<uint64_t>(val.GetInt8()) ^ (uint64_t{1} << 63);
      AppendUint64BE(u, out);
      return;
    }

    case TypeId::FLOAT8: {
      const double d = val.GetFloat8();
      uint64_t raw_bits = 0;

      if (std::isnan(d)) {
        // Canonicalize every NaN (regardless of sign bit or payload) to a
        // single positive quiet NaN so NaNs compare equal and sort > +Inf.
        raw_bits = kCanonicalNaNBits;
      } else if (d == 0.0) {
        // Canonicalize -0.0 to +0.0 so -0.0 == +0.0 in key comparisons.
        raw_bits = 0;
      } else {
        raw_bits = std::bit_cast<uint64_t>(d);
      }

      // IEEE-754 negative numbers have sign bit 1 with reversed magnitude order,
      // so bitwise inversion (~raw) reverses both sign and magnitude cleanly;
      // non-negative numbers (and canonical NaN) only flip the sign bit so they
      // sort strictly above every negative number in ascending magnitude order.
      const uint64_t encoded = (raw_bits & (uint64_t{1} << 63)) != 0
                                   ? ~raw_bits
                                   : (raw_bits ^ (uint64_t{1} << 63));
      AppendUint64BE(encoded, out);
      return;
    }

    case TypeId::TEXT:
      EncodeTextChunks(val.GetText(), out);
      return;

    case TypeId::NUMERIC: {
      // Flipping bit 127 maps signed two's-complement Int128 [-2^127 .. 2^127-1]
      // monotonically onto unsigned [0 .. 2^128-1]. Because every value within
      // a NUMERIC(p, s) column shares the exact same scale `s`, unsigned BE
      // `memcmp` order matches exact decimal order across negatives, 0, and positives.
      const UInt128 u =
          static_cast<UInt128>(val.GetNumeric()) ^ (UInt128{1} << 127);
      AppendUint128BE(u, out);
      return;
    }

    case TypeId::DATE: {
      // DATE stores days since 2000-01-01 as signed int32_t -> 4-byte sign flip.
      const uint32_t u =
          static_cast<uint32_t>(val.GetDate()) ^ (uint32_t{1} << 31);
      AppendUint32BE(u, out);
      return;
    }

    case TypeId::TIMESTAMP: {
      // TIMESTAMP stores microseconds since 2000-01-01 as signed int64_t -> 8-byte sign flip.
      const uint64_t u =
          static_cast<uint64_t>(val.GetTimestamp()) ^ (uint64_t{1} << 63);
      AppendUint64BE(u, out);
      return;
    }

    case TypeId::TIMESTAMPTZ: {
      // TIMESTAMPTZ stores UTC microseconds since 2000-01-01Z -> 8-byte sign flip.
      const uint64_t u =
          static_cast<uint64_t>(val.GetTimestampTz()) ^ (uint64_t{1} << 63);
      AppendUint64BE(u, out);
      return;
    }

    case TypeId::INTERVAL: {
      // Encode PostgreSQL's canonical 128-bit total-microsecond comparison key
      // so semantically equal intervals (`1 day` == `24 hours`, `1 mon` ==
      // `30 days`) produce identical MemComparable bytes across PK, UNIQUE,
      // IndexScan, GROUP BY, DISTINCT, and HashJoin.
      const Int128 total = IntervalTotalUsecs(val.GetInterval());
      const UInt128 u = static_cast<UInt128>(total) ^ (UInt128{1} << 127);
      AppendUint128BE(u, out);
      return;
    }

    case TypeId::UUID: {
      const PgUuid uuid = val.GetUuid();
      out->append(reinterpret_cast<const char*>(uuid.bytes.data()), 16);
      return;
    }

    case TypeId::BYTEA:
      // Binary-safe TiDB-style 8-byte chunking preserves exact unsigned byte
      // order across arbitrary `0x00..0xFF` bytes without delimiter ambiguity.
      EncodeTextChunks(val.GetBytea(), out);
      return;

    case TypeId::JSONB:
      jsonb::EncodeJsonbAsc(val.GetJsonb(), out);
      return;

    case TypeId::VECTOR:
      EncodeTextChunks(EncodeVectorSortableBytes(val.GetVectorBytes()), out);
      return;

    case TypeId::GEOMETRY:
      EncodeTextChunks(EncodeGeometrySortableBytes(val.GetGeometryBytes()),
                       out);
      return;

    case TypeId::JSONPATH:
      assert(false &&
             "KeyCodec::EncodeValueAsc called on non-orderable JSONPATH");
      return;

    case TypeId::ARRAY: {
      // MemComparable prefix-free array encoding:
      //   for each elem: `[0x01][EncodeValueAsc(elem)]`, terminated by `[0x00]`.
      // Because `0x00 < 0x01`, shorter prefix arrays sort before longer arrays,
      // and inside each element `EncodeValueAsc` places non-null (`0x00`)
      // before NULL (`0x01`), matching PostgreSQL `array_cmp` 100%.
      for (const Value& elem : val.GetArray()) {
        out->push_back('\x01');
        EncodeValueAsc(elem, out);
      }
      out->push_back('\x00');
      return;
    }

    case TypeId::STRUCT: {
      // Fixed-arity tuple encoding matching PostgreSQL `record_cmp`
      // lexicographical field-by-field order with NULL fields sorting last.
      for (const Value& f : val.GetStruct()) {
        EncodeValueAsc(f, out);
      }
      return;
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      assert(false && "Non-null Value cannot have SQL_NULL or INVALID TypeId");
      return;
  }
}

Result<Value> KeyCodec::DecodeValueAsc(const LogicalType& type,
                                       std::string_view* cursor) {
  if (cursor == nullptr || cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::DecodeValueAsc: empty key cursor");
  }

  const uint8_t null_marker = static_cast<uint8_t>((*cursor)[0]);
  cursor->remove_prefix(1);

  if (null_marker == kNullMarker) {
    return Value::Null(type);
  }
  if (null_marker != kNonNullMarker) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeValueAsc: invalid nullability prefix byte");
  }

  switch (type.id) {
    case TypeId::BOOLEAN: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated BOOLEAN");
      }
      const uint8_t b = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);
      if (b == 0x00) {
        return Value::MakeBool(false);
      }
      if (b == 0x01) {
        return Value::MakeBool(true);
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::DecodeValueAsc: invalid BOOLEAN byte");
    }

    case TypeId::INT4: {
      if (cursor->size() < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated INT4");
      }
      const uint32_t u = ReadUint32BE(cursor->data()) ^ (uint32_t{1} << 31);
      cursor->remove_prefix(4);
      return Value::MakeInt4(static_cast<int32_t>(u));
    }

    case TypeId::INT8: {
      if (cursor->size() < 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated INT8");
      }
      const uint64_t u = ReadUint64BE(cursor->data()) ^ (uint64_t{1} << 63);
      cursor->remove_prefix(8);
      return Value::MakeInt8(static_cast<int64_t>(u));
    }

    case TypeId::FLOAT8: {
      if (cursor->size() < 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated FLOAT8");
      }
      const uint64_t encoded = ReadUint64BE(cursor->data());
      cursor->remove_prefix(8);

      // Encoded MSB == 1 identifies values that originally had sign bit 0
      // (+0.0, positive finite, +Inf, canonical NaN); MSB == 0 identifies
      // values that originally had sign bit 1 (negative finite, -Inf).
      const uint64_t raw_bits = (encoded & (uint64_t{1} << 63)) != 0
                                    ? (encoded ^ (uint64_t{1} << 63))
                                    : ~encoded;
      return Value::MakeFloat8(std::bit_cast<double>(raw_bits));
    }

    case TypeId::TEXT: {
      auto text = DecodeTextChunks(cursor);
      if (!text.ok()) {
        return text.status();
      }
      return Value::MakeText(std::move(text).value());
    }

    case TypeId::NUMERIC: {
      if (cursor->size() < 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated NUMERIC");
      }
      const UInt128 u = ReadUint128BE(cursor->data()) ^ (UInt128{1} << 127);
      cursor->remove_prefix(16);
      return Value::MakeNumeric(static_cast<Int128>(u), type.precision,
                                type.scale);
    }

    case TypeId::DATE: {
      if (cursor->size() < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated DATE");
      }
      const uint32_t u = ReadUint32BE(cursor->data()) ^ (uint32_t{1} << 31);
      cursor->remove_prefix(4);
      return Value::MakeDate(static_cast<int32_t>(u));
    }

    case TypeId::TIMESTAMP: {
      if (cursor->size() < 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated TIMESTAMP");
      }
      const uint64_t u = ReadUint64BE(cursor->data()) ^ (uint64_t{1} << 63);
      cursor->remove_prefix(8);
      return Value::MakeTimestamp(static_cast<int64_t>(u));
    }

    case TypeId::TIMESTAMPTZ: {
      if (cursor->size() < 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated TIMESTAMPTZ");
      }
      const uint64_t u = ReadUint64BE(cursor->data()) ^ (uint64_t{1} << 63);
      cursor->remove_prefix(8);
      return Value::MakeTimestampTz(static_cast<int64_t>(u));
    }

    case TypeId::INTERVAL: {
      if (cursor->size() < 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated INTERVAL");
      }
      const UInt128 u = ReadUint128BE(cursor->data()) ^ (UInt128{1} << 127);
      cursor->remove_prefix(16);

      // Decompose `total_usecs` into `(months, days, rem_usecs)` safely
      // without overflowing `int32_t` even for extreme multi-million-month
      // intervals (`IntervalTotalUsecs(decoded) == total`).
      const Int128 total = static_cast<Int128>(u);
      constexpr Int128 kDayUs = static_cast<Int128>(kUsecsPerDay);
      const Int128 total_days = total / kDayUs;
      const int64_t rem_usecs = static_cast<int64_t>(total % kDayUs);

      Int128 months128 = total_days / static_cast<Int128>(30);
      Int128 days128 = total_days % static_cast<Int128>(30);
      constexpr Int128 kMaxI32 =
          static_cast<Int128>(std::numeric_limits<int32_t>::max());
      constexpr Int128 kMinI32 =
          static_cast<Int128>(std::numeric_limits<int32_t>::min());
      if (months128 > kMaxI32) {
        days128 += (months128 - kMaxI32) * static_cast<Int128>(30);
        months128 = kMaxI32;
      } else if (months128 < kMinI32) {
        days128 += (months128 - kMinI32) * static_cast<Int128>(30);
        months128 = kMinI32;
      }
      days128 = std::clamp(days128, kMinI32, kMaxI32);
      return Value::MakeInterval(PgInterval{static_cast<int32_t>(months128),
                                            static_cast<int32_t>(days128),
                                            rem_usecs});
    }

    case TypeId::UUID: {
      if (cursor->size() < 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeValueAsc: truncated UUID");
      }
      PgUuid uuid;
      std::memcpy(uuid.bytes.data(), cursor->data(), 16);
      cursor->remove_prefix(16);
      return Value::MakeUuid(uuid);
    }

    case TypeId::BYTEA: {
      auto bytes = DecodeTextChunks(cursor);
      if (!bytes.ok()) {
        return bytes.status();
      }
      return Value::MakeBytea(std::move(bytes).value());
    }

    case TypeId::JSONB: {
      auto canon = jsonb::DecodeJsonbAsc(cursor);
      if (!canon.ok()) {
        return canon.status();
      }
      return Value::MakeJsonb(std::move(canon).value());
    }

    case TypeId::VECTOR: {
      auto sortable = DecodeTextChunks(cursor);
      if (!sortable.ok()) {
        return sortable.status();
      }
      auto raw = DecodeVectorSortableBytes(sortable.value());
      if (!raw.ok()) {
        return raw.status();
      }
      return Value::MakeVector(std::move(raw).value(), type.vector_dim);
    }

    case TypeId::GEOMETRY: {
      auto sortable = DecodeTextChunks(cursor);
      if (!sortable.ok()) {
        return sortable.status();
      }
      auto rsg1 = DecodeGeometrySortableBytes(sortable.value());
      if (!rsg1.ok()) {
        return rsg1.status();
      }
      return Value::MakeGeometry(std::move(rsg1).value(), type.GeomSubtype(),
                                 type.GeomSrid());
    }

    case TypeId::JSONPATH:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "KeyCodec::DecodeValueAsc: JSONPATH is non-orderable");

    case TypeId::ARRAY: {
      if (type.NestingDepth() > LogicalType::kMaxNestingDepth) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "KeyCodec::DecodeValueAsc: composite nesting "
                             "depth exceeds maximum");
      }
      const LogicalType& elem_type = type.ArrayElemType();
      std::vector<Value> elems;
      while (true) {
        if (cursor->empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "KeyCodec::DecodeValueAsc: truncated ARRAY");
        }
        const uint8_t tag = static_cast<uint8_t>((*cursor)[0]);
        cursor->remove_prefix(1);
        if (tag == 0x00) {
          break;
        }
        if (tag != 0x01) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "KeyCodec::DecodeValueAsc: invalid ARRAY element marker");
        }
        auto elem = DecodeValueAsc(elem_type, cursor);
        if (!elem.ok()) {
          return elem.status();
        }
        elems.push_back(std::move(elem).value());
      }
      return Value::MakeArray(type, std::move(elems));
    }

    case TypeId::STRUCT: {
      if (type.NestingDepth() > LogicalType::kMaxNestingDepth) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "KeyCodec::DecodeValueAsc: composite nesting "
                             "depth exceeds maximum");
      }
      const auto& defs = type.StructFields();
      std::vector<Value> fields;
      fields.reserve(defs.size());
      for (const StructField& f : defs) {
        auto fv = DecodeValueAsc(f.type, cursor);
        if (!fv.ok()) {
          return fv.status();
        }
        fields.push_back(std::move(fv).value());
      }
      return Value::MakeStruct(type, std::move(fields));
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeValueAsc: cannot decode non-null SQL_NULL/INVALID");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "KeyCodec::DecodeValueAsc: unknown TypeId");
}

void KeyCodec::EncodeValueDesc(const Value& val, std::string* out) {
  assert(out != nullptr);

  // Encode in ASC order first, then bitwise-invert every newly appended byte
  // (`b -> ~b`, i.e. `0xFF - b`). Because `EncodeValueAsc` is strictly
  // prefix-free across all values of a given type:
  //   - NULL (`0x01`) becomes `0xFE` and non-NULL (`0x00...`) becomes `0xFF...`,
  //     yielding `NULLS FIRST` (`0xFE < 0xFF`) per PostgreSQL DESC default.
  //   - At the first differing byte `a < b`, `~a > ~b`, reversing non-NULL order.
  const size_t start_pos = out->size();
  EncodeValueAsc(val, out);
  for (size_t i = start_pos; i < out->size(); ++i) {
    (*out)[i] = static_cast<char>(~static_cast<uint8_t>((*out)[i]));
  }
}

Result<Value> KeyCodec::DecodeValueDesc(const LogicalType& type,
                                        std::string_view* cursor) {
  if (cursor == nullptr || cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::DecodeValueDesc: empty key cursor");
  }

  const uint8_t inv_null_marker = static_cast<uint8_t>((*cursor)[0]);
  if (inv_null_marker == static_cast<uint8_t>(~kNullMarker)) {
    char asc_null = static_cast<char>(kNullMarker);
    std::string_view asc_view(&asc_null, 1);
    auto res = DecodeValueAsc(type, &asc_view);
    if (!res.ok()) {
      return res.status();
    }
    cursor->remove_prefix(1);
    return res;
  }

  if (inv_null_marker != static_cast<uint8_t>(~kNonNullMarker)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeValueDesc: invalid nullability prefix byte");
  }

  // Handle recursive composite DESC values inline without pre-scanning:
  // under bitwise inversion, ARRAY continuation `0x01` becomes `0xFE` and
  // terminator `0x00` becomes `0xFF`, and each nested element/field is itself
  // a valid bitwise-inverted `DecodeValueDesc` payload.
  if (type.id == TypeId::ARRAY || type.id == TypeId::STRUCT) {
    if (type.NestingDepth() > LogicalType::kMaxNestingDepth) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "KeyCodec::DecodeValueDesc: composite exceeds max "
                           "nesting depth");
    }
    cursor->remove_prefix(1);  // consume inverted non-null marker `0xFF`
    if (type.id == TypeId::ARRAY) {
      const LogicalType& elem_type = type.ArrayElemType();
      std::vector<Value> elems;
      while (true) {
        if (cursor->empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "KeyCodec::DecodeValueDesc: truncated ARRAY");
        }
        const uint8_t inv_tag = static_cast<uint8_t>((*cursor)[0]);
        cursor->remove_prefix(1);
        if (inv_tag == static_cast<uint8_t>(~static_cast<uint8_t>(0x00))) {
          break;
        }
        if (inv_tag != static_cast<uint8_t>(~static_cast<uint8_t>(0x01))) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "KeyCodec::DecodeValueDesc: invalid inverted ARRAY marker");
        }
        auto elem = DecodeValueDesc(elem_type, cursor);
        if (!elem.ok()) {
          return elem.status();
        }
        elems.push_back(std::move(elem).value());
      }
      return Value::MakeArray(type, std::move(elems));
    }

    const auto& defs = type.StructFields();
    std::vector<Value> fields;
    fields.reserve(defs.size());
    for (const StructField& f : defs) {
      auto fv = DecodeValueDesc(f.type, cursor);
      if (!fv.ok()) {
        return fv.status();
      }
      fields.push_back(std::move(fv).value());
    }
    return Value::MakeStruct(type, std::move(fields));
  }

  // Determine the exact encoded byte length of this single column so composite
  // key boundaries are respected and only this column's bytes are un-inverted.
  size_t encoded_len = 0;
  switch (type.id) {
    case TypeId::BOOLEAN:
      encoded_len = 1 + 1;
      break;

    case TypeId::INT4:
    case TypeId::DATE:
      encoded_len = 1 + 4;
      break;

    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      encoded_len = 1 + 8;
      break;

    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::UUID:
      encoded_len = 1 + 16;
      break;

    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY: {
      // Under ASC chunk encoding, full 8-byte blocks end with `0xFF` and the
      // final block ends with `0xF7..0xFE`. Under DESC bitwise inversion, full
      // blocks end with `~0xFF == 0x00` and the final block ends with a
      // non-zero marker (`0x01..0x08`). Scan chunks until marker != `0x00`.
      size_t offset = 1;
      while (true) {
        if (cursor->size() < offset + kTextChunkSize + 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "KeyCodec::DecodeValueDesc: truncated TEXT/BYTEA chunk");
        }

        const uint8_t inv_marker =
            static_cast<uint8_t>((*cursor)[offset + kTextChunkSize]);
        offset += kTextChunkSize + 1;
        if (inv_marker != static_cast<uint8_t>(~kTextChunkFullMarker)) {
          break;
        }
      }
      encoded_len = offset;
      break;
    }

    case TypeId::JSONB: {
      auto span_res = jsonb::ScanInvertedJsonbPayloadSpan(cursor->substr(1));
      if (!span_res.ok()) {
        return span_res.status();
      }
      encoded_len = 1 + span_res.value();
      break;
    }

    case TypeId::ARRAY:
    case TypeId::STRUCT:
      // Handled recursively above before the fixed-length un-inversion switch.
      break;

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
    case TypeId::JSONPATH:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeValueDesc: cannot decode non-orderable type");
  }

  if (encoded_len == 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::DecodeValueDesc: unknown TypeId");
  }

  if (cursor->size() < encoded_len) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::DecodeValueDesc: truncated value payload");
  }

  std::string asc_buf(encoded_len, '\0');
  for (size_t i = 0; i < encoded_len; ++i) {
    asc_buf[i] = static_cast<char>(~static_cast<uint8_t>((*cursor)[i]));
  }

  std::string_view asc_cursor(asc_buf);
  auto res = DecodeValueAsc(type, &asc_cursor);
  if (!res.ok()) {
    return res.status();
  }
  assert(asc_cursor.empty());

  cursor->remove_prefix(encoded_len);
  return res;
}

std::string KeyCodec::EncodeTablePrefix(uint32_t table_id) {
  std::string out;
  out.reserve(kTablePrefixBytes);
  out.push_back(static_cast<char>(kTablePrefix));
  AppendUint32BE(table_id, &out);
  out.push_back('\x00');
  return out;
}

std::string KeyCodec::EncodeTableLogicalKey(uint32_t table_id,
                                            std::span<const Value> pk_values) {
  std::string out = EncodeTablePrefix(table_id);
  for (const Value& val : pk_values) {
    EncodeValueAsc(val, &out);
  }
  return out;
}

Result<std::vector<Value>> KeyCodec::DecodeTablePkValues(
    std::string_view logical_key, std::span<const LogicalType> pk_types) {
  if (logical_key.size() < kTablePrefixBytes ||
      static_cast<uint8_t>(logical_key[0]) != kTablePrefix ||
      logical_key[kTablePrefixBytes - 1] != '\x00') {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeTablePkValues: invalid table logical key prefix");
  }

  std::string_view cursor = logical_key.substr(kTablePrefixBytes);
  auto pk_vals = DecodeOrderedValues(pk_types, {}, &cursor);
  if (!pk_vals.ok()) {
    return pk_vals.status();
  }

  if (!cursor.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeTablePkValues: trailing bytes after PK columns");
  }

  return pk_vals;
}

Result<std::vector<Value>> KeyCodec::DecodeTablePkValues(
    std::string_view logical_key, std::span<const TypeId> pk_types) {
  const std::vector<LogicalType> logical_pk = ToLogicalTypes(pk_types);
  return DecodeTablePkValues(logical_key, logical_pk);
}

std::string KeyCodec::EncodeIndexPrefix(uint32_t table_id, uint32_t index_id) {
  std::string out;
  out.reserve(kIndexPrefixBytes);
  out.push_back(static_cast<char>(kIndexPrefix));
  AppendUint32BE(table_id, &out);
  AppendUint32BE(index_id, &out);
  return out;
}

std::string KeyCodec::EncodeNonUniqueIndexKey(uint32_t table_id,
                                              uint32_t index_id,
                                              std::span<const Value> idx_vals,
                                              std::span<const bool> is_desc,
                                              std::span<const Value> pk_vals) {
  assert(idx_vals.size() == is_desc.size());

  std::string out = EncodeIndexPrefix(table_id, index_id);
  for (size_t i = 0; i < idx_vals.size(); ++i) {
    AppendOrderedValue(idx_vals[i], is_desc[i], &out);
  }

  // Append ascending PK values as tie-breakers so duplicate index keys for
  // distinct rows occupy distinct RocksDB logical keys.
  for (const Value& pk_val : pk_vals) {
    EncodeValueAsc(pk_val, &out);
  }

  return out;
}

std::string KeyCodec::EncodeUniqueIndexKey(uint32_t table_id, uint32_t index_id,
                                           std::span<const Value> idx_vals,
                                           std::span<const bool> is_desc,
                                           std::span<const Value> pk_vals,
                                           bool* has_null_out) {
  assert(idx_vals.size() == is_desc.size());

  bool has_null = false;
  for (const Value& val : idx_vals) {
    if (val.IsNull()) {
      has_null = true;
      break;
    }
  }
  if (has_null_out != nullptr) {
    *has_null_out = has_null;
  }

  std::string out = EncodeIndexPrefix(table_id, index_id);

  // Partition unique index keys by nullability:
  //   - `0x01` (no NULLs): PK is stored in the index value instead of the key
  //     so duplicate non-NULL entries collide on the exact same logical key.
  //   - `0x00` (any NULL): PK is appended to the key so multiple NULL rows
  //     remain distinct in accordance with PostgreSQL UNIQUE semantics.
  out.push_back(
      static_cast<char>(has_null ? kUniqueNullMarker : kUniqueNonNullMarker));

  for (size_t i = 0; i < idx_vals.size(); ++i) {
    AppendOrderedValue(idx_vals[i], is_desc[i], &out);
  }

  if (has_null) {
    for (const Value& pk_val : pk_vals) {
      EncodeValueAsc(pk_val, &out);
    }
  }

  return out;
}

std::string KeyCodec::EncodeIndexSearchPrefix(
    uint32_t table_id, uint32_t index_id, bool is_unique,
    std::span<const Value> prefix_vals, std::span<const bool> is_desc) {
  assert(prefix_vals.size() <= is_desc.size());

  std::string out = EncodeIndexPrefix(table_id, index_id);
  if (is_unique) {
    // Non-NULL unique index entries reside under the `0x01` discriminator.
    out.push_back(static_cast<char>(kUniqueNonNullMarker));
  }

  for (size_t i = 0; i < prefix_vals.size(); ++i) {
    assert((!is_unique || !prefix_vals[i].IsNull()) &&
           "EncodeIndexSearchPrefix unique search prefix cannot contain NULL");
    AppendOrderedValue(prefix_vals[i], is_desc[i], &out);
  }

  return out;
}

std::string KeyCodec::EncodeIndexValue(bool is_unique_non_null,
                                       std::span<const Value> pk_vals) {
  std::string out;

  // Under RocksDB UDT, deletions use native `WriteBatch::Delete(cf, key, ts)`
  // so non-unique and unique-NULL index entries carry a zero-byte value while
  // non-NULL unique index entries store raw `[pk_cols...]` starting at offset 0.
  if (is_unique_non_null) {
    for (const Value& pk_val : pk_vals) {
      EncodeValueAsc(pk_val, &out);
    }
  }

  return out;
}

Result<KeyCodec::DecodedIndexEntry> KeyCodec::DecodeIndexEntry(
    std::string_view logical_key, std::string_view encoded_val, bool is_unique,
    std::span<const LogicalType> idx_types, std::span<const bool> is_desc,
    std::span<const LogicalType> pk_types) {
  if (idx_types.size() != is_desc.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeIndexEntry: idx_types and is_desc size mismatch");
  }

  if (logical_key.size() < kIndexPrefixBytes ||
      static_cast<uint8_t>(logical_key[0]) != kIndexPrefix) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeIndexEntry: invalid index logical key prefix");
  }

  std::string_view key_cursor = logical_key.substr(kIndexPrefixBytes);
  std::string_view val_cursor = encoded_val;

  bool pk_in_value = false;
  bool expect_null_in_idx = false;
  if (is_unique) {
    if (key_cursor.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeIndexEntry: missing unique index discriminator");
    }

    const uint8_t disc = static_cast<uint8_t>(key_cursor[0]);
    key_cursor.remove_prefix(1);

    if (disc == kUniqueNonNullMarker) {
      pk_in_value = true;
    } else if (disc == kUniqueNullMarker) {
      expect_null_in_idx = true;
    } else {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeIndexEntry: invalid unique index discriminator");
    }
  }

  auto idx_vals = DecodeOrderedValues(idx_types, is_desc, &key_cursor);
  if (!idx_vals.ok()) {
    return idx_vals.status();
  }

  if (is_unique) {
    bool has_null = false;
    for (const Value& v : idx_vals.value()) {
      if (v.IsNull()) {
        has_null = true;
        break;
      }
    }
    if (has_null != expect_null_in_idx) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeIndexEntry: unique index nullability mismatch");
    }
  }

  std::string_view* pk_cursor = pk_in_value ? &val_cursor : &key_cursor;
  auto pk_vals = DecodeOrderedValues(pk_types, {}, pk_cursor);
  if (!pk_vals.ok()) {
    return pk_vals.status();
  }

  if (!key_cursor.empty() || !val_cursor.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeIndexEntry: trailing bytes in index entry");
  }

  return DecodedIndexEntry{
      std::move(idx_vals).value(),
      std::move(pk_vals).value(),
  };
}

Result<KeyCodec::DecodedIndexEntry> KeyCodec::DecodeIndexEntry(
    std::string_view logical_key, std::string_view encoded_val, bool is_unique,
    std::span<const TypeId> idx_types, std::span<const bool> is_desc,
    std::span<const TypeId> pk_types) {
  const std::vector<LogicalType> logical_idx = ToLogicalTypes(idx_types);
  const std::vector<LogicalType> logical_pk = ToLogicalTypes(pk_types);
  return DecodeIndexEntry(logical_key, encoded_val, is_unique, logical_idx,
                          is_desc, logical_pk);
}

std::string KeyCodec::EncodeMetaKey(char kind, uint32_t object_id) {
  std::string key;
  key.reserve(kMetaKeyBytes);
  key.push_back(static_cast<char>(kMetaPrefix));
  key.push_back(kind);
  AppendUint32BE(object_id, &key);
  return key;
}

bool KeyCodec::DecodeMetaKey(std::string_view key, char* kind_out,
                             uint32_t* object_id_out) noexcept {
  if (key.size() != kMetaKeyBytes ||
      static_cast<uint8_t>(key[0]) != kMetaPrefix) {
    return false;
  }

  if (kind_out != nullptr) {
    *kind_out = key[1];
  }
  if (object_id_out != nullptr) {
    *object_id_out = ReadUint32BE(key.data() + 2);
  }
  return true;
}

std::string KeyCodec::EncodeCaggDirtyKey(uint32_t cagg_id, uint64_t commit_ts) {
  std::string key;
  key.reserve(kCaggDirtyKeyBytes);
  key.append(kCaggDirtyPrefix);
  AppendUint32BE(cagg_id, &key);
  AppendUint64BE(commit_ts, &key);
  return key;
}

std::string KeyCodec::EncodeCaggDirtyPrefix(uint32_t cagg_id) {
  std::string key;
  key.reserve(kCaggDirtyPrefix.size() + 4u);
  key.append(kCaggDirtyPrefix);
  AppendUint32BE(cagg_id, &key);
  return key;
}

bool KeyCodec::DecodeCaggDirtyKey(std::string_view key, uint32_t* cagg_id_out,
                                  uint64_t* commit_ts_out) noexcept {
  if (key.size() != kCaggDirtyKeyBytes || !key.starts_with(kCaggDirtyPrefix)) {
    return false;
  }

  if (cagg_id_out != nullptr) {
    *cagg_id_out = ReadUint32BE(key.data() + kCaggDirtyPrefix.size());
  }
  if (commit_ts_out != nullptr) {
    *commit_ts_out = ReadUint64BE(key.data() + kCaggDirtyPrefix.size() + 4u);
  }
  return true;
}

std::string KeyCodec::EncodeCaggDirtyValue(int64_t min_ts, int64_t max_ts,
                                           bool full_resync) {
  std::string out;
  out.resize(kCaggDirtyValBytes);
  out[0] = static_cast<char>(full_resync ? kCaggDirtyFlagFullResync : 0u);

  const uint64_t min_u = static_cast<uint64_t>(min_ts);
  const uint64_t max_u = static_cast<uint64_t>(max_ts);
  for (size_t i = 0; i < 8u; ++i) {
    out[1u + i] = static_cast<char>((min_u >> (i * 8u)) & 0xFFu);
    out[9u + i] = static_cast<char>((max_u >> (i * 8u)) & 0xFFu);
  }
  return out;
}

bool KeyCodec::DecodeCaggDirtyValue(std::string_view val, int64_t* min_ts_out,
                                    int64_t* max_ts_out,
                                    bool* full_resync_out) noexcept {
  if (val.size() != kCaggDirtyValBytes) {
    return false;
  }

  const uint8_t flags = static_cast<uint8_t>(val[0]);
  uint64_t min_u = 0;
  uint64_t max_u = 0;
  for (size_t i = 0; i < 8u; ++i) {
    min_u |= static_cast<uint64_t>(static_cast<uint8_t>(val[1u + i]))
             << (i * 8u);
    max_u |= static_cast<uint64_t>(static_cast<uint8_t>(val[9u + i]))
             << (i * 8u);
  }

  if (min_ts_out != nullptr) {
    *min_ts_out = static_cast<int64_t>(min_u);
  }
  if (max_ts_out != nullptr) {
    *max_ts_out = static_cast<int64_t>(max_u);
  }
  if (full_resync_out != nullptr) {
    *full_resync_out = (flags & kCaggDirtyFlagFullResync) != 0u;
  }
  return true;
}

std::string KeyCodec::EncodeTtlDroppedUpperKey(uint32_t parent_table_id) {
  std::string key;
  key.reserve(kTtlDroppedUpperKeyBytes);
  key.append(kTtlDroppedUpperPrefix);
  AppendUint32BE(parent_table_id, &key);
  return key;
}

std::string KeyCodec::EncodeTtlDroppedUpperValue(uint8_t type_tag,
                                                 int64_t upper) {
  std::string out;
  out.resize(kTtlDroppedUpperValBytes);
  out[0] = static_cast<char>(type_tag);
  const uint64_t u = static_cast<uint64_t>(upper);
  for (size_t i = 0; i < 8u; ++i) {
    out[1u + i] = static_cast<char>((u >> (i * 8u)) & 0xFFu);
  }
  return out;
}

bool KeyCodec::DecodeTtlDroppedUpperValue(std::string_view val,
                                          uint8_t* type_tag_out,
                                          int64_t* upper_out) noexcept {
  if (val.size() != kTtlDroppedUpperValBytes) {
    return false;
  }

  uint64_t u = 0;
  for (size_t i = 0; i < 8u; ++i) {
    u |= static_cast<uint64_t>(static_cast<uint8_t>(val[1u + i])) << (i * 8u);
  }
  if (type_tag_out != nullptr) {
    *type_tag_out = static_cast<uint8_t>(val[0]);
  }
  if (upper_out != nullptr) {
    *upper_out = static_cast<int64_t>(u);
  }
  return true;
}

std::string KeyCodec::PrefixUpperBound(std::string_view prefix) {
  // Scan backwards for the rightmost byte strictly less than 0xFF.
  // Truncating after that index and incrementing that byte yields the exact
  // supremum: e.g. "\x01\xFF" -> "\x02" (so keys like "\x02" are excluded
  // from [prefix, upper), while every "\x01\xFF..." key is strictly < "\x02").
  for (size_t i = prefix.size(); i > 0; --i) {
    const uint8_t byte = static_cast<uint8_t>(prefix[i - 1]);
    if (byte < 0xFFu) {
      std::string upper(prefix.substr(0, i));
      upper.back() = static_cast<char>(byte + 1u);
      return upper;
    }
  }

  // Empty prefix or all-0xFF prefix matches the end of the keyspace.
  return {};
}

std::optional<std::string> KeyCodec::ComputeMidpointKey(std::string_view lo,
                                                        std::string_view hi) {
  if (lo >= hi || hi.empty()) {
    return std::nullopt;
  }

  const size_t min_len = std::min(lo.size(), hi.size());
  size_t diff_idx = 0;
  while (diff_idx < min_len && lo[diff_idx] == hi[diff_idx]) {
    ++diff_idx;
  }

  std::string mid;

  if (diff_idx < min_len) {
    // Case A: `lo` and `hi` diverge at `diff_idx` with `a < b`.
    const uint32_t a = static_cast<uint8_t>(lo[diff_idx]);
    const uint32_t b = static_cast<uint8_t>(hi[diff_idx]);
    assert(a < b);

    if (b - a >= 2u) {
      // Interior single-byte midpoint: length `diff_idx + 1`; every proper
      // prefix has length `<= diff_idx` and matches `lo[0 .. diff_idx)`.
      mid.reserve(diff_idx + 1);
      mid.append(lo.data(), diff_idx);
      mid.push_back(static_cast<char>((a + b) / 2u));
    } else {
      // `b - a == 1`: NEVER append synthetic bytes beyond `lo.size()` /
      // `hi.size()` (which could make a valid key a proper prefix of `mid`
      // and violate `TxnIterator`'s `iterate_upper_bound` invariant).
      bool found = false;

      // Subcase A0: Both `lo` and `hi` carry trailing bytes past `diff_idx`.
      // Average `width = min(4, min_len - diff_idx)` big-endian bytes as
      // unsigned integers whenever `hi_val - lo_val >= 2`, yielding balanced
      // splits on big-endian `INT4`/`INT8` keys instead of skewing to tails.
      if (min_len > diff_idx + 1) {
        const size_t width = std::min<size_t>(4u, min_len - diff_idx);
        uint64_t lo_val = 0;
        uint64_t hi_val = 0;
        for (size_t k = 0; k < width; ++k) {
          lo_val = (lo_val << 8) | static_cast<uint8_t>(lo[diff_idx + k]);
          hi_val = (hi_val << 8) | static_cast<uint8_t>(hi[diff_idx + k]);
        }

        if (hi_val > lo_val && (hi_val - lo_val) >= 2u) {
          const uint64_t mid_val = lo_val + (hi_val - lo_val) / 2u;
          uint8_t mid_bytes[4]{};
          for (size_t k = width; k > 0; --k) {
            mid_bytes[k - 1] =
                static_cast<uint8_t>((mid_val >> ((width - k) * 8u)) & 0xFFu);
          }

          // Because `lo_val < mid_val < hi_val` and `b == a + 1`,
          // `mid_bytes[0]` equals either `a` (`lo[diff_idx]`) or `b`
          // (`hi[diff_idx]`). Emit big-endian bytes from that matching bound
          // up through the first index `j >= 1` where `mid_bytes[j]` diverges
          // from the bound: every proper prefix of `mid` remains a proper
          // prefix of `lo` or `hi` (`mid.size() <= min_len`).
          const std::string_view anchor =
              (mid_bytes[0] == static_cast<uint8_t>(a)) ? lo : hi;
          for (size_t j = 1; j < width; ++j) {
            if (mid_bytes[j] != static_cast<uint8_t>(anchor[diff_idx + j])) {
              mid.reserve(diff_idx + j + 1);
              mid.append(anchor.data(), diff_idx + j);
              mid.push_back(static_cast<char>(mid_bytes[j]));
              found = true;
              break;
            }
          }
        }
      }

      // Subcase A1: Fallback when `min_len == diff_idx + 1` (e.g. `hi` is a
      // shorter `PrefixUpperBound`) or the leading `width` bytes differed by
      // only 1 with remaining trailing bytes in `lo` strictly `< 0xFF`.
      if (!found) {
        for (size_t j = diff_idx + 1; j < lo.size(); ++j) {
          const uint32_t v = static_cast<uint8_t>(lo[j]);
          if (v < 0xFFu) {
            mid.reserve(j + 1);
            mid.append(lo.data(), j);
            mid.push_back(static_cast<char>((v + 0x100u) / 2u));
            found = true;
            break;
          }
        }
      }

      // Subcase A2: All trailing bytes of `lo` are `0xFF` (or `lo` ended at
      // `diff_idx + 1`). Search trailing bytes of `hi` for the first `> 0x00`.
      if (!found) {
        for (size_t j = diff_idx + 1; j < hi.size(); ++j) {
          const uint32_t v = static_cast<uint8_t>(hi[j]);
          if (v > 0x00u) {
            mid.reserve(j + 1);
            mid.append(hi.data(), j);
            mid.push_back(static_cast<char>(v / 2u));
            found = true;
            break;
          }
        }
      }

      // Subcase A3: Adjacent fixed-width keys (e.g. `Key(id=1)` vs `Key(id=2)`)
      // or `...[a][0xFF...]` vs `...[a+1][0x00...]`. No prefix-free separator.
      if (!found) {
        return std::nullopt;
      }
    }
  } else {
    // Case B: `lo` is a strict prefix of `hi` (`diff_idx == lo.size() <
    // hi.size()`, e.g. `table_prefix` vs a full primary key). Find the first
    // non-zero trailing byte in `hi[lo.size() ..)` and halve it.
    bool found = false;
    for (size_t j = lo.size(); j < hi.size(); ++j) {
      const uint32_t v = static_cast<uint8_t>(hi[j]);
      if (v > 0x00u) {
        mid.reserve(j + 1);
        mid.append(hi.data(), j);
        mid.push_back(static_cast<char>(v / 2u));
        found = true;
        break;
      }
    }

    if (!found) {
      return std::nullopt;
    }
  }

  // Final defensive postcondition check: guarantee strict ordering.
  if (!(lo < mid && mid < hi)) {
    return std::nullopt;
  }

  return mid;
}

// =============================================================================
// KeyCodec::KeyBuilder — Unboxed MemComparable Key Construction
// =============================================================================

void KeyCodec::KeyBuilder::MaybeInvertFrom(size_t start_pos,
                                           bool is_desc) noexcept {
  if (!is_desc) {
    return;
  }
  for (size_t i = start_pos; i < out_->size(); ++i) {
    (*out_)[i] = static_cast<char>(~static_cast<uint8_t>((*out_)[i]));
  }
}

void KeyCodec::KeyBuilder::WriteTablePrefix(uint32_t table_id) {
  assert(out_ != nullptr);
  out_->push_back(static_cast<char>(kTablePrefix));
  AppendUint32BE(table_id, out_);
  out_->push_back('\x00');
}

void KeyCodec::KeyBuilder::WriteIndexPrefix(uint32_t table_id,
                                            uint32_t index_id) {
  assert(out_ != nullptr);
  out_->push_back(static_cast<char>(kIndexPrefix));
  AppendUint32BE(table_id, out_);
  AppendUint32BE(index_id, out_);
}

void KeyCodec::KeyBuilder::WriteRawBytes(std::string_view bytes) {
  assert(out_ != nullptr);
  if (!bytes.empty()) {
    out_->append(bytes.data(), bytes.size());
  }
}

void KeyCodec::KeyBuilder::AppendNull(bool is_desc) {
  assert(out_ != nullptr);
  const uint8_t marker =
      is_desc ? static_cast<uint8_t>(~kNullMarker) : kNullMarker;
  out_->push_back(static_cast<char>(marker));
}

void KeyCodec::KeyBuilder::AppendBool(bool v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  out_->push_back(v ? '\x01' : '\x00');
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendInt4(int32_t v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  const uint32_t u = static_cast<uint32_t>(v) ^ (uint32_t{1} << 31);
  AppendUint32BE(u, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendInt8(int64_t v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  const uint64_t u = static_cast<uint64_t>(v) ^ (uint64_t{1} << 63);
  AppendUint64BE(u, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendFloat8(double d, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));

  uint64_t raw_bits = 0;
  if (std::isnan(d)) {
    raw_bits = kCanonicalNaNBits;
  } else if (d == 0.0) {
    raw_bits = 0;
  } else {
    raw_bits = std::bit_cast<uint64_t>(d);
  }

  const uint64_t encoded = (raw_bits & (uint64_t{1} << 63)) != 0
                               ? ~raw_bits
                               : (raw_bits ^ (uint64_t{1} << 63));
  AppendUint64BE(encoded, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendNumeric(Int128 v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  const UInt128 u = static_cast<UInt128>(v) ^ (UInt128{1} << 127);
  AppendUint128BE(u, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendDate(int32_t v, bool is_desc) {
  AppendInt4(v, is_desc);
}

void KeyCodec::KeyBuilder::AppendTimestamp(int64_t v, bool is_desc) {
  AppendInt8(v, is_desc);
}

void KeyCodec::KeyBuilder::AppendTimestampTz(int64_t v, bool is_desc) {
  AppendInt8(v, is_desc);
}

void KeyCodec::KeyBuilder::AppendInterval(const PgInterval& v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  const Int128 total = IntervalTotalUsecs(v);
  const UInt128 u = static_cast<UInt128>(total) ^ (UInt128{1} << 127);
  AppendUint128BE(u, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendUuid(const PgUuid& v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  out_->append(reinterpret_cast<const char*>(v.bytes.data()), 16);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendText(std::string_view v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  EncodeTextChunks(v, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendBytea(std::string_view v, bool is_desc) {
  AppendText(v, is_desc);
}

void KeyCodec::KeyBuilder::AppendJsonb(std::string_view v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  jsonb::EncodeJsonbAsc(v, out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendGeometry(std::string_view v, bool is_desc) {
  assert(out_ != nullptr);
  const size_t start = out_->size();
  out_->push_back(static_cast<char>(kNonNullMarker));
  EncodeTextChunks(EncodeGeometrySortableBytes(v), out_);
  MaybeInvertFrom(start, is_desc);
}

void KeyCodec::KeyBuilder::AppendValue(const Value& v, bool is_desc) {
  assert(out_ != nullptr);
  AppendOrderedValue(v, is_desc, out_);
}

// =============================================================================
// Unboxed Key Cell Skipping, PK Extraction & Unboxed Cell Decoding
// =============================================================================

namespace {

// Decodes a 128-bit total-microsecond interval into `(months, days, usecs)`
// identically to `KeyCodec::DecodeValueAsc(INTERVAL)`.
[[nodiscard]] PgInterval DecodeIntervalFromTotalUsecs(Int128 total) noexcept {
  constexpr Int128 kDayUs = static_cast<Int128>(kUsecsPerDay);
  const Int128 total_days = total / kDayUs;
  const int64_t rem_usecs = static_cast<int64_t>(total % kDayUs);

  Int128 months128 = total_days / static_cast<Int128>(30);
  Int128 days128 = total_days % static_cast<Int128>(30);
  constexpr Int128 kMaxI32 =
      static_cast<Int128>(std::numeric_limits<int32_t>::max());
  constexpr Int128 kMinI32 =
      static_cast<Int128>(std::numeric_limits<int32_t>::min());

  if (months128 > kMaxI32) {
    days128 += (months128 - kMaxI32) * static_cast<Int128>(30);
    months128 = kMaxI32;
  } else if (months128 < kMinI32) {
    days128 += (months128 - kMinI32) * static_cast<Int128>(30);
    months128 = kMinI32;
  }
  days128 = std::clamp(days128, kMinI32, kMaxI32);
  return PgInterval{static_cast<int32_t>(months128),
                    static_cast<int32_t>(days128), rem_usecs};
}

// Decodes TiDB-style 8-byte chunks (either ASC or bitwise-inverted DESC) into
// `*out` with zero intermediate copy buffers.
[[nodiscard]] Status DecodeTextChunksInto(std::string_view* cursor,
                                          bool is_desc, std::string* out) {
  out->clear();
  const uint8_t xor_mask = is_desc ? 0xFFu : 0x00u;

  while (true) {
    if (cursor->size() < kTextChunkSize + 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeKeyCellUnboxed: truncated TEXT/BYTEA chunk");
    }

    const uint8_t marker = static_cast<uint8_t>(
        static_cast<uint8_t>((*cursor)[kTextChunkSize]) ^ xor_mask);
    const char* chunk_ptr = cursor->data();
    cursor->remove_prefix(kTextChunkSize + 1);

    if (marker == kTextChunkFullMarker) {
      if (!is_desc) {
        out->append(chunk_ptr, kTextChunkSize);
      } else {
        for (size_t i = 0; i < kTextChunkSize; ++i) {
          out->push_back(
              static_cast<char>(static_cast<uint8_t>(chunk_ptr[i]) ^ 0xFFu));
        }
      }
      continue;
    }

    if (marker < kTextChunkEmptyPadMarker) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeKeyCellUnboxed: invalid TEXT/BYTEA chunk marker");
    }

    const size_t pad_count = kTextChunkFullMarker - marker;
    const size_t data_len = kTextChunkSize - pad_count;
    for (size_t i = data_len; i < kTextChunkSize; ++i) {
      if ((static_cast<uint8_t>(chunk_ptr[i]) ^ xor_mask) != 0x00u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: non-zero TEXT/BYTEA padding byte");
      }
    }

    if (!is_desc) {
      out->append(chunk_ptr, data_len);
    } else {
      for (size_t i = 0; i < data_len; ++i) {
        out->push_back(
            static_cast<char>(static_cast<uint8_t>(chunk_ptr[i]) ^ 0xFFu));
      }
    }
    break;
  }

  return Status::Ok();
}

// Skips TiDB-style 8-byte chunks (ASC or inverted DESC) while validating
// markers and zero padding bytes without allocating.
[[nodiscard]] Status SkipTextChunks(std::string_view* cursor, bool is_desc) {
  const uint8_t xor_mask = is_desc ? 0xFFu : 0x00u;

  while (true) {
    if (cursor->size() < kTextChunkSize + 1) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::SkipKeyCell: truncated TEXT/BYTEA chunk");
    }

    const uint8_t marker = static_cast<uint8_t>(
        static_cast<uint8_t>((*cursor)[kTextChunkSize]) ^ xor_mask);
    const char* chunk_ptr = cursor->data();
    cursor->remove_prefix(kTextChunkSize + 1);

    if (marker == kTextChunkFullMarker) {
      continue;
    }

    if (marker < kTextChunkEmptyPadMarker) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::SkipKeyCell: invalid TEXT/BYTEA chunk marker");
    }

    const size_t pad_count = kTextChunkFullMarker - marker;
    const size_t data_len = kTextChunkSize - pad_count;
    for (size_t i = data_len; i < kTextChunkSize; ++i) {
      if ((static_cast<uint8_t>(chunk_ptr[i]) ^ xor_mask) != 0x00u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::SkipKeyCell: non-zero TEXT/BYTEA padding byte");
      }
    }
    break;
  }

  return Status::Ok();
}

}  // namespace

Status KeyCodec::SkipKeyCell(const LogicalType& type, bool is_desc,
                             std::string_view* cursor, bool* was_null_out) {
  if (was_null_out != nullptr) {
    *was_null_out = false;
  }

  if (cursor == nullptr || cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::SkipKeyCell: empty key cursor");
  }

  const uint8_t xor_mask = is_desc ? 0xFFu : 0x00u;
  const uint8_t marker =
      static_cast<uint8_t>(static_cast<uint8_t>((*cursor)[0]) ^ xor_mask);
  cursor->remove_prefix(1);

  if (marker == kNullMarker) {
    if (was_null_out != nullptr) {
      *was_null_out = true;
    }
    return Status::Ok();
  }

  if (marker != kNonNullMarker) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::SkipKeyCell: invalid nullability prefix byte");
  }

  switch (type.id) {
    case TypeId::BOOLEAN: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::SkipKeyCell: truncated BOOLEAN");
      }
      const uint8_t b =
          static_cast<uint8_t>(static_cast<uint8_t>((*cursor)[0]) ^ xor_mask);
      if (b != 0x00u && b != 0x01u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::SkipKeyCell: invalid BOOLEAN byte");
      }
      cursor->remove_prefix(1);
      return Status::Ok();
    }

    case TypeId::INT4:
    case TypeId::DATE:
      if (cursor->size() < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::SkipKeyCell: truncated 4-byte key");
      }
      cursor->remove_prefix(4);
      return Status::Ok();

    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      if (cursor->size() < 8) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::SkipKeyCell: truncated 8-byte key");
      }
      cursor->remove_prefix(8);
      return Status::Ok();

    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::UUID:
      if (cursor->size() < 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::SkipKeyCell: truncated 16-byte key");
      }
      cursor->remove_prefix(16);
      return Status::Ok();

    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
      return SkipTextChunks(cursor, is_desc);

    case TypeId::JSONB: {
      if (!is_desc) {
        auto decoded = jsonb::DecodeJsonbAsc(cursor);
        if (!decoded.ok()) {
          return decoded.status();
        }
        return Status::Ok();
      }
      auto span_res = jsonb::ScanInvertedJsonbPayloadSpan(*cursor);
      if (!span_res.ok()) {
        return span_res.status();
      }
      const size_t payload_len = span_res.value();
      if (cursor->size() < payload_len) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::SkipKeyCell: truncated DESC JSONB");
      }
      cursor->remove_prefix(payload_len);
      return Status::Ok();
    }

    case TypeId::JSONPATH:
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "KeyCodec::SkipKeyCell: JSONPATH is non-orderable");

    case TypeId::ARRAY: {
      if (type.NestingDepth() > LogicalType::kMaxNestingDepth) {
        return Status::Error(
            SqlState::PROGRAM_LIMIT_EXCEEDED,
            "KeyCodec::SkipKeyCell: composite exceeds max nesting depth");
      }
      const LogicalType& elem_type = type.ArrayElemType();
      while (true) {
        if (cursor->empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "KeyCodec::SkipKeyCell: truncated ARRAY");
        }
        const uint8_t tag =
            static_cast<uint8_t>(static_cast<uint8_t>((*cursor)[0]) ^ xor_mask);
        cursor->remove_prefix(1);
        if (tag == 0x00u) {
          break;
        }
        if (tag != 0x01u) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "KeyCodec::SkipKeyCell: invalid ARRAY element marker");
        }
        if (Status st = SkipKeyCell(elem_type, is_desc, cursor); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case TypeId::STRUCT: {
      if (type.NestingDepth() > LogicalType::kMaxNestingDepth) {
        return Status::Error(
            SqlState::PROGRAM_LIMIT_EXCEEDED,
            "KeyCodec::SkipKeyCell: composite exceeds max nesting depth");
      }
      for (const StructField& f : type.StructFields()) {
        if (Status st = SkipKeyCell(f.type, is_desc, cursor); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::SkipKeyCell: cannot skip non-null SQL_NULL/INVALID");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "KeyCodec::SkipKeyCell: unknown TypeId");
}

Result<std::string_view> KeyCodec::ExtractEncodedPkFromIndexEntry(
    std::string_view logical_key, std::string_view encoded_val, bool is_unique,
    std::span<const LogicalType> idx_types, std::span<const bool> is_desc,
    std::span<const LogicalType> pk_types) {
  if (idx_types.size() != is_desc.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::ExtractEncodedPkFromIndexEntry: idx_types/is_desc mismatch");
  }

  if (logical_key.size() < kIndexPrefixBytes ||
      static_cast<uint8_t>(logical_key[0]) != kIndexPrefix) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::ExtractEncodedPkFromIndexEntry: invalid index key prefix");
  }

  std::string_view key_cursor = logical_key.substr(kIndexPrefixBytes);
  bool pk_in_value = false;
  bool expect_null_in_idx = false;

  if (is_unique) {
    if (key_cursor.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::ExtractEncodedPkFromIndexEntry: missing "
                           "unique index discriminator");
    }

    const uint8_t disc = static_cast<uint8_t>(key_cursor[0]);
    key_cursor.remove_prefix(1);

    if (disc == kUniqueNonNullMarker) {
      pk_in_value = true;
    } else if (disc == kUniqueNullMarker) {
      expect_null_in_idx = true;
    } else {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::ExtractEncodedPkFromIndexEntry: invalid "
                           "unique index discriminator");
    }
  }

  // Advance past all indexed columns in `logical_key`, tracking nullability to
  // preserve exact parity with `DecodeIndexEntry`'s unique-index invariant.
  bool any_null = false;
  for (size_t i = 0; i < idx_types.size(); ++i) {
    bool col_null = false;
    if (Status st =
            SkipKeyCell(idx_types[i], is_desc[i], &key_cursor, &col_null);
        !st.ok()) {
      return st;
    }
    any_null = any_null || col_null;
  }

  if (is_unique && any_null != expect_null_in_idx) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::ExtractEncodedPkFromIndexEntry: unique "
                         "index nullability mismatch");
  }

  // Locate raw `[pk_cols...]` slice and validate exact column boundaries with
  // zero heap allocations.
  std::string_view pk_slice;
  if (pk_in_value) {
    if (!key_cursor.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::ExtractEncodedPkFromIndexEntry: trailing "
                           "bytes in unique non-null key");
    }
    pk_slice = encoded_val;
  } else {
    if (!encoded_val.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::ExtractEncodedPkFromIndexEntry: "
                           "unexpected value bytes in index entry");
    }
    pk_slice = key_cursor;
  }

  std::string_view pk_validate = pk_slice;
  for (const LogicalType& pk_type : pk_types) {
    if (Status st = SkipKeyCell(pk_type, /*is_desc=*/false, &pk_validate);
        !st.ok()) {
      return st;
    }
  }
  if (!pk_validate.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::ExtractEncodedPkFromIndexEntry: trailing "
                         "bytes after PK columns");
  }

  return pk_slice;
}

Status KeyCodec::BuildTableLogicalKeyFromIndexEntry(
    uint32_t table_id, std::string_view logical_key,
    std::string_view encoded_val, bool is_unique,
    std::span<const LogicalType> idx_types, std::span<const bool> is_desc,
    std::span<const LogicalType> pk_types, std::string* out_table_key) {
  if (out_table_key == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::BuildTableLogicalKeyFromIndexEntry: null output buffer");
  }

  auto pk_res = ExtractEncodedPkFromIndexEntry(
      logical_key, encoded_val, is_unique, idx_types, is_desc, pk_types);
  if (!pk_res.ok()) {
    return pk_res.status();
  }

  const std::string_view pk_slice = pk_res.value();
  out_table_key->clear();
  out_table_key->reserve(kTablePrefixBytes + pk_slice.size());

  KeyBuilder builder(out_table_key);
  builder.WriteTablePrefix(table_id);
  builder.WriteRawBytes(pk_slice);
  return Status::Ok();
}

std::string KeyCodec::EncodeGinTermPrefix(uint32_t storage_id,
                                          uint32_t index_id,
                                          std::string_view gin_key) {
  std::string out;
  out.reserve(kIndexPrefixBytes + gin_key.size());
  KeyBuilder builder(&out);
  builder.WriteIndexPrefix(storage_id, index_id);
  builder.WriteRawBytes(gin_key);
  return out;
}

std::string KeyCodec::EncodeGinIndexKey(uint32_t storage_id, uint32_t index_id,
                                        std::string_view gin_key,
                                        std::span<const Value> pk_vals) {
  std::string out;
  out.reserve(kIndexPrefixBytes + gin_key.size() + pk_vals.size() * 12u);
  KeyBuilder builder(&out);
  builder.WriteIndexPrefix(storage_id, index_id);
  builder.WriteRawBytes(gin_key);
  for (const Value& pk_val : pk_vals) {
    EncodeValueAsc(pk_val, &out);
  }
  return out;
}

void KeyCodec::BuildTableLogicalKeyFromGinEntry(
    uint32_t table_storage_id, std::string_view encoded_pk_suffix,
    std::string* out_table_key) {
  assert(out_table_key != nullptr);
  out_table_key->clear();
  out_table_key->reserve(kTablePrefixBytes + encoded_pk_suffix.size());
  KeyBuilder builder(out_table_key);
  builder.WriteTablePrefix(table_storage_id);
  builder.WriteRawBytes(encoded_pk_suffix);
}

Status KeyCodec::DecodeKeyCellUnboxed(const LogicalType& type, bool is_desc,
                                      std::string_view* cursor,
                                      UnboxedKeyCell* out_cell,
                                      std::string* bytes_scratch,
                                      Value* composite_scratch) {
  assert(out_cell != nullptr && bytes_scratch != nullptr &&
         composite_scratch != nullptr);

  out_cell->type = type;
  out_cell->is_null = true;
  out_cell->bytes_val = {};
  out_cell->composite_val = nullptr;

  if (cursor == nullptr || cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KeyCodec::DecodeKeyCellUnboxed: empty key cursor");
  }

  const uint8_t xor_mask = is_desc ? 0xFFu : 0x00u;
  const uint8_t marker =
      static_cast<uint8_t>(static_cast<uint8_t>((*cursor)[0]) ^ xor_mask);

  if (marker == kNullMarker) {
    cursor->remove_prefix(1);
    out_cell->is_null = true;
    return Status::Ok();
  }

  if (marker != kNonNullMarker) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "KeyCodec::DecodeKeyCellUnboxed: invalid nullability prefix byte");
  }

  // Composite `ARRAY`/`STRUCT` cells delegate cleanly to the existing
  // recursive decoder into caller-owned `*composite_scratch`.
  if (type.id == TypeId::ARRAY || type.id == TypeId::STRUCT) {
    auto res =
        is_desc ? DecodeValueDesc(type, cursor) : DecodeValueAsc(type, cursor);
    if (!res.ok()) {
      return res.status();
    }
    *composite_scratch = std::move(res).value();
    out_cell->is_null = false;
    out_cell->composite_val = composite_scratch;
    return Status::Ok();
  }

  // Consume non-null prefix byte now that composite delegation is complete.
  cursor->remove_prefix(1);
  out_cell->is_null = false;

  auto read_u32_be_unmasked = [&](const char* src) noexcept -> uint32_t {
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) {
      v = (v << 8) |
          static_cast<uint8_t>(static_cast<uint8_t>(src[i]) ^ xor_mask);
    }
    return v;
  };

  auto read_u64_be_unmasked = [&](const char* src) noexcept -> uint64_t {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) {
      v = (v << 8) |
          static_cast<uint8_t>(static_cast<uint8_t>(src[i]) ^ xor_mask);
    }
    return v;
  };

  auto read_u128_be_unmasked = [&](const char* src) noexcept -> UInt128 {
    UInt128 v = 0;
    for (size_t i = 0; i < 16; ++i) {
      v = (v << 8) | static_cast<UInt128>(static_cast<uint8_t>(
                         static_cast<uint8_t>(src[i]) ^ xor_mask));
    }
    return v;
  };

  switch (type.id) {
    case TypeId::BOOLEAN: {
      if (cursor->empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated BOOLEAN");
      }
      const uint8_t b =
          static_cast<uint8_t>(static_cast<uint8_t>((*cursor)[0]) ^ xor_mask);
      cursor->remove_prefix(1);
      if (b != 0x00u && b != 0x01u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeKeyCellUnboxed: invalid BOOLEAN");
      }
      out_cell->bool_val = (b == 0x01u);
      return Status::Ok();
    }

    case TypeId::INT4:
    case TypeId::DATE: {
      if (cursor->size() < 4) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated INT4/DATE");
      }
      const uint32_t u =
          read_u32_be_unmasked(cursor->data()) ^ (uint32_t{1} << 31);
      cursor->remove_prefix(4);
      out_cell->i32_val = static_cast<int32_t>(u);
      return Status::Ok();
    }

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ: {
      if (cursor->size() < 8) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated INT8/TIMESTAMP");
      }
      const uint64_t u =
          read_u64_be_unmasked(cursor->data()) ^ (uint64_t{1} << 63);
      cursor->remove_prefix(8);
      out_cell->i64_val = static_cast<int64_t>(u);
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      if (cursor->size() < 8) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated FLOAT8");
      }
      const uint64_t encoded = read_u64_be_unmasked(cursor->data());
      cursor->remove_prefix(8);
      const uint64_t raw_bits = (encoded & (uint64_t{1} << 63)) != 0
                                    ? (encoded ^ (uint64_t{1} << 63))
                                    : ~encoded;
      out_cell->f64_val = std::bit_cast<double>(raw_bits);
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      if (cursor->size() < 16) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated NUMERIC");
      }
      const UInt128 u =
          read_u128_be_unmasked(cursor->data()) ^ (UInt128{1} << 127);
      cursor->remove_prefix(16);
      out_cell->i128_val = static_cast<Int128>(u);
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      if (cursor->size() < 16) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated INTERVAL");
      }
      const UInt128 u =
          read_u128_be_unmasked(cursor->data()) ^ (UInt128{1} << 127);
      cursor->remove_prefix(16);
      out_cell->interval_val =
          DecodeIntervalFromTotalUsecs(static_cast<Int128>(u));
      return Status::Ok();
    }

    case TypeId::UUID: {
      if (cursor->size() < 16) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "KeyCodec::DecodeKeyCellUnboxed: truncated UUID");
      }
      for (size_t i = 0; i < 16; ++i) {
        out_cell->uuid_val.bytes[i] =
            static_cast<uint8_t>(static_cast<uint8_t>((*cursor)[i]) ^ xor_mask);
      }
      cursor->remove_prefix(16);
      return Status::Ok();
    }

    case TypeId::TEXT:
    case TypeId::BYTEA: {
      if (Status st = DecodeTextChunksInto(cursor, is_desc, bytes_scratch);
          !st.ok()) {
        return st;
      }
      out_cell->bytes_val = *bytes_scratch;
      return Status::Ok();
    }

    case TypeId::VECTOR: {
      std::string sortable;
      if (Status st = DecodeTextChunksInto(cursor, is_desc, &sortable);
          !st.ok()) {
        return st;
      }
      auto raw = DecodeVectorSortableBytes(sortable);
      if (!raw.ok()) {
        return raw.status();
      }
      *bytes_scratch = std::move(raw).value();
      out_cell->bytes_val = *bytes_scratch;
      return Status::Ok();
    }

    case TypeId::GEOMETRY: {
      std::string sortable;
      if (Status st = DecodeTextChunksInto(cursor, is_desc, &sortable);
          !st.ok()) {
        return st;
      }
      auto rsg1 = DecodeGeometrySortableBytes(sortable);
      if (!rsg1.ok()) {
        return rsg1.status();
      }
      *bytes_scratch = std::move(rsg1).value();
      out_cell->bytes_val = *bytes_scratch;
      return Status::Ok();
    }

    case TypeId::JSONPATH:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "KeyCodec::DecodeKeyCell: JSONPATH is non-orderable");

    case TypeId::JSONB: {
      if (!is_desc) {
        auto canon = jsonb::DecodeJsonbAsc(cursor);
        if (!canon.ok()) {
          return canon.status();
        }
        *bytes_scratch = std::move(canon).value();
        out_cell->bytes_val = *bytes_scratch;
        return Status::Ok();
      }

      auto span_res = jsonb::ScanInvertedJsonbPayloadSpan(*cursor);
      if (!span_res.ok()) {
        return span_res.status();
      }
      const size_t payload_len = span_res.value();
      if (cursor->size() < payload_len) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "KeyCodec::DecodeKeyCellUnboxed: truncated DESC JSONB");
      }
      std::string asc_buf(payload_len, '\0');
      for (size_t i = 0; i < payload_len; ++i) {
        asc_buf[i] = static_cast<char>(~static_cast<uint8_t>((*cursor)[i]));
      }
      std::string_view asc_cursor(asc_buf);
      auto canon = jsonb::DecodeJsonbAsc(&asc_cursor);
      if (!canon.ok()) {
        return canon.status();
      }
      cursor->remove_prefix(payload_len);
      *bytes_scratch = std::move(canon).value();
      out_cell->bytes_val = *bytes_scratch;
      return Status::Ok();
    }

    case TypeId::ARRAY:
    case TypeId::STRUCT:
      // Handled above before prefix consumption.
      return Status::Ok();

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "KeyCodec::DecodeKeyCellUnboxed: cannot decode "
                           "non-null SQL_NULL/INVALID");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "KeyCodec::DecodeKeyCellUnboxed: unknown TypeId");
}

std::string KeyCodec::EncodeBlobKey(uint32_t storage_id, uint32_t col_id,
                                    uint64_t blob_id) {
  std::string out;
  out.reserve(kBlobKeyBytes);
  out.push_back(static_cast<char>(kBlobPrefix));
  AppendUint32BE(storage_id, &out);
  AppendUint32BE(col_id, &out);
  AppendUint64BE(blob_id, &out);
  return out;
}

std::string KeyCodec::EncodeBlobTablePrefix(uint32_t storage_id) {
  std::string out;
  out.reserve(kBlobTablePrefixBytes);
  out.push_back(static_cast<char>(kBlobPrefix));
  AppendUint32BE(storage_id, &out);
  return out;
}

std::string KeyCodec::EncodeBlobColumnPrefix(uint32_t storage_id,
                                             uint32_t col_id) {
  std::string out;
  out.reserve(kBlobColumnPrefixBytes);
  out.push_back(static_cast<char>(kBlobPrefix));
  AppendUint32BE(storage_id, &out);
  AppendUint32BE(col_id, &out);
  return out;
}

}  // namespace rocksql
