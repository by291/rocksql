// =============================================================================
// storage/key_codec.cpp — MemComparable (Order-Preserving) KV Key Codec
// =============================================================================

#include "storage/key_codec.hpp"

#include <bit>
#include <cassert>
#include <cmath>

namespace rocksql {
namespace {

constexpr size_t kTextChunkSize = 8;
constexpr uint8_t kTextChunkFullMarker = 0xFF;
constexpr uint8_t kTextChunkEmptyPadMarker = 0xF7;  // 0xFF - 8 padding bytes
constexpr uint64_t kCanonicalNaNBits = 0x7FF8000000000000ULL;

void AppendUint32BE(uint32_t value, std::string* out) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

void AppendUint64BE(uint64_t value, std::string* out) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

uint32_t ReadUint32BE(const char* src) {
  uint32_t value = 0;
  for (size_t i = 0; i < 4; ++i) {
    value = (value << 8) | static_cast<uint8_t>(src[i]);
  }
  return value;
}

uint64_t ReadUint64BE(const char* src) {
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value = (value << 8) | static_cast<uint8_t>(src[i]);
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
      return Status::Error(
          SqlState::INTERNAL_ERROR,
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

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      assert(false && "Non-null Value cannot have SQL_NULL or INVALID TypeId");
      return;
  }
}

Result<Value> KeyCodec::DecodeValueAsc(TypeId type, std::string_view* cursor) {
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

  switch (type) {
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

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::DecodeValueAsc: cannot decode non-null SQL_NULL/INVALID");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "KeyCodec::DecodeValueAsc: unknown TypeId");
}

std::string KeyCodec::EncodeTablePrefix(uint32_t table_id) {
  std::string out;
  out.reserve(6);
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

std::string KeyCodec::EncodeMvccKey(std::string_view logical_key,
                                    uint64_t commit_ts) {
  std::string out;
  out.reserve(logical_key.size() + 8);
  out.append(logical_key);
  AppendUint64BE(~commit_ts, &out);
  return out;
}

bool KeyCodec::DecodeMvccKey(std::string_view raw_key,
                             std::string_view* logical_key,
                             uint64_t* commit_ts) {
  if (raw_key.size() < 8) {
    return false;
  }

  const size_t lk_len = raw_key.size() - 8;
  if (logical_key != nullptr) {
    *logical_key = raw_key.substr(0, lk_len);
  }
  if (commit_ts != nullptr) {
    *commit_ts = ~ReadUint64BE(raw_key.data() + lk_len);
  }
  return true;
}

}  // namespace rocksql
