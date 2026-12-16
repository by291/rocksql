// =============================================================================
// common/types/jsonb_key_codec.cpp — MemComparable JSONB KeyCodec (ASC / DESC)
// =============================================================================
//
// Implements direct Binary JSONB -> MemComparable `KeyCodec` encoding,
// decoding, and inverted-DESC span scanning (`EncodeJsonbAsc`,
// `DecodeJsonbAsc`, `ScanInvertedJsonbPayloadSpan`) with zero `simdjson` or
// `thread_local` dependencies.
// =============================================================================

#include "common/types/jsonb_utils.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/types/jsonb_internal.hpp"

namespace rocksql::jsonb {
namespace {

// -----------------------------------------------------------------------------
// Endian & TiDB-Style 8-Byte Chunk Helpers (Matches `storage/key_codec.cpp`)
// -----------------------------------------------------------------------------

constexpr uint8_t kChunkGroupSize = 8;
constexpr uint8_t kChunkMarkerFull = 0xFF;

bool ReadBe32(std::string_view* cursor, uint32_t* out) noexcept {
  if (cursor->size() < 4) {
    return false;
  }

  *out = binary_codec::DecodeU32Be(cursor->data());
  cursor->remove_prefix(4);
  return true;
}

void AppendSignFlippedI32Be(int32_t v, std::string* out) {
  const uint32_t u = static_cast<uint32_t>(v) ^ 0x80000000u;
  binary_codec::AppendU32Be(out, u);
}

bool ReadSignFlippedI32Be(std::string_view* cursor, int32_t* out) noexcept {
  uint32_t u = 0;
  if (!ReadBe32(cursor, &u)) {
    return false;
  }

  *out = static_cast<int32_t>(u ^ 0x80000000u);
  return true;
}

void EncodeBytesChunked(std::string_view s, std::string* out) {
  size_t i = 0;
  while (i + kChunkGroupSize <= s.size()) {
    out->append(s.data() + i, kChunkGroupSize);
    out->push_back(static_cast<char>(kChunkMarkerFull));
    i += kChunkGroupSize;
  }

  const size_t rem = s.size() - i;
  const uint8_t pad = static_cast<uint8_t>(kChunkGroupSize - rem);
  if (rem > 0) {
    out->append(s.data() + i, rem);
  }
  out->append(pad, '\0');
  out->push_back(static_cast<char>(kChunkMarkerFull - pad));
}

Result<std::string> DecodeBytesChunked(std::string_view* cursor) {
  std::string out;

  while (true) {
    if (cursor->size() < kChunkGroupSize + 1) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt JSONB chunked key bytes: truncated chunk");
    }

    const uint8_t marker = static_cast<uint8_t>((*cursor)[kChunkGroupSize]);
    if (marker == kChunkMarkerFull) {
      out.append(cursor->data(), kChunkGroupSize);
      cursor->remove_prefix(kChunkGroupSize + 1);
      continue;
    }

    const uint8_t pad = static_cast<uint8_t>(kChunkMarkerFull - marker);
    if (pad == 0 || pad > kChunkGroupSize) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt JSONB chunked key bytes: invalid marker");
    }

    const size_t valid = kChunkGroupSize - pad;
    out.append(cursor->data(), valid);
    cursor->remove_prefix(kChunkGroupSize + 1);
    return out;
  }
}

// Scans one 8-byte chunked sequence in `buf` starting at `*off`. When
// `chunks_inverted` is true, each marker byte is bitwise-inverted (`~marker`)
// before testing against `kChunkMarkerFull`.
Status ScanChunkedSpan(std::string_view buf, size_t* off,
                       bool chunks_inverted) {
  while (true) {
    if (*off + kChunkGroupSize + 1 > buf.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: truncated chunk");
    }

    const uint8_t raw_marker =
        static_cast<uint8_t>(buf[*off + kChunkGroupSize]);
    const uint8_t asc_marker =
        chunks_inverted ? static_cast<uint8_t>(~raw_marker) : raw_marker;
    *off += kChunkGroupSize + 1;

    if (asc_marker == kChunkMarkerFull) {
      continue;
    }

    const uint8_t pad = static_cast<uint8_t>(kChunkMarkerFull - asc_marker);
    if (pad == 0 || pad > kChunkGroupSize) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: invalid chunk marker");
    }
    return Status::Ok();
  }
}

// Encodes a Binary JSONB slice directly into MemComparable ascending bytes
// with zero DOM allocation.
void EncodeBinaryAscRec(std::string_view bin, std::string* out) {
  if (bin.empty()) {
    out->push_back(static_cast<char>(JsonbKind::NULL_VAL));
    return;
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      out->push_back(static_cast<char>(JsonbKind::NULL_VAL));
      return;

    case BinaryTag::kString: {
      out->push_back(static_cast<char>(JsonbKind::STRING));
      std::string_view s;
      if (detail::ReadBinaryStringView(bin, &s)) {
        EncodeBytesChunked(s, out);
      } else {
        EncodeBytesChunked({}, out);
      }
      return;
    }

    case BinaryTag::kNumber: {
      out->push_back(static_cast<char>(JsonbKind::NUMBER));
      detail::BinaryNumberView nv;
      if (!detail::ReadBinaryNumberView(bin, &nv)) {
        out->push_back(static_cast<char>(0x02));  // Zero
        return;
      }
      detail::EncodeJsonbNumberCanonical(nv, out);
      return;
    }

    case BinaryTag::kBoolFalse:
      out->push_back(static_cast<char>(JsonbKind::BOOL));
      out->push_back(static_cast<char>(0x00));
      return;

    case BinaryTag::kBoolTrue:
      out->push_back(static_cast<char>(JsonbKind::BOOL));
      out->push_back(static_cast<char>(0x01));
      return;

    case BinaryTag::kArray: {
      out->push_back(static_cast<char>(JsonbKind::ARRAY));
      detail::BinaryArrayView av;
      if (!detail::ReadBinaryArrayView(bin, &av)) {
        binary_codec::AppendU32Be(out, 0u);
        return;
      }
      binary_codec::AppendU32Be(out, av.count);
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        EncodeBinaryAscRec(av.TryElem(i, &elem) ? elem : std::string_view{},
                           out);
      }
      return;
    }

    case BinaryTag::kObject: {
      out->push_back(static_cast<char>(JsonbKind::OBJECT));
      detail::BinaryObjectView ov;
      if (!detail::ReadBinaryObjectView(bin, &ov)) {
        binary_codec::AppendU32Be(out, 0u);
        return;
      }
      binary_codec::AppendU32Be(out, ov.count);
      for (uint32_t i = 0; i < ov.count; ++i) {
        // Length-prefixed key matches PostgreSQL `(key.size(), memcmp(key))`
        // object key ordering directly in MemComparable bytes.
        std::string_view k;
        std::string_view v;
        const bool ok = ov.TryKey(i, &k) && ov.TryVal(i, &v);
        binary_codec::AppendU32Be(out,
                                  static_cast<uint32_t>(ok ? k.size() : 0u));
        if (ok) {
          out->append(k);
        }
        EncodeBinaryAscRec(ok ? v : std::string_view{}, out);
      }
      return;
    }
  }
}

Result<JsonbNode> DecodeNodeAsc(std::string_view* cursor, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt JSONB key: excessive nesting depth");
  }
  if (cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt JSONB key: truncated kind tag");
  }

  const uint8_t tag = static_cast<uint8_t>((*cursor)[0]);
  cursor->remove_prefix(1);

  switch (static_cast<JsonbKind>(tag)) {
    case JsonbKind::NULL_VAL:
      return JsonbNode::MakeNull();

    case JsonbKind::STRING: {
      auto s = DecodeBytesChunked(cursor);
      if (!s.ok()) {
        return s.status();
      }
      return JsonbNode::MakeString(std::move(s).value());
    }

    case JsonbKind::NUMBER: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated number sign");
      }
      const uint8_t sign = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);

      if (sign == 0x02) {
        return JsonbNode::MakeNumber(JsonbNumber{"0", false, 0, ""});
      }
      if (sign != 0x01 && sign != 0x03) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: invalid number sign tag");
      }

      if (sign == 0x03) {
        int32_t exp10 = 0;
        if (!ReadSignFlippedI32Be(cursor, &exp10)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt JSONB key: truncated number exponent");
        }
        auto sig = DecodeBytesChunked(cursor);
        if (!sig.ok()) {
          return sig.status();
        }
        JsonbNumber num;
        num.neg = false;
        num.exp10 = exp10;
        num.sig_digits = std::move(sig).value();
        num.raw = detail::FormatDecimalFromNormalized(false, num.exp10,
                                                      num.sig_digits);
        return JsonbNode::MakeNumber(std::move(num));
      }

      if (cursor->size() < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated negative exponent");
      }

      std::string uninv;
      uninv.reserve(32);
      for (size_t i = 0; i < 4; ++i) {
        uninv.push_back(static_cast<char>(~static_cast<uint8_t>((*cursor)[i])));
      }
      cursor->remove_prefix(4);

      size_t off = 0;
      if (Status st = ScanChunkedSpan(*cursor, &off, /*chunks_inverted=*/true);
          !st.ok()) {
        return st;
      }
      for (size_t i = 0; i < off; ++i) {
        uninv.push_back(static_cast<char>(~static_cast<uint8_t>((*cursor)[i])));
      }
      cursor->remove_prefix(off);

      std::string_view tmp_view(uninv);
      int32_t exp10 = 0;
      if (!ReadSignFlippedI32Be(&tmp_view, &exp10)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: bad negative exponent");
      }
      auto sig = DecodeBytesChunked(&tmp_view);
      if (!sig.ok()) {
        return sig.status();
      }
      JsonbNumber num;
      num.neg = true;
      num.exp10 = exp10;
      num.sig_digits = std::move(sig).value();
      num.raw =
          detail::FormatDecimalFromNormalized(true, num.exp10, num.sig_digits);
      return JsonbNode::MakeNumber(std::move(num));
    }

    case JsonbKind::BOOL: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated boolean");
      }
      const uint8_t b = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);
      return JsonbNode::MakeBool(b != 0);
    }

    case JsonbKind::ARRAY: {
      uint32_t count = 0;
      if (!ReadBe32(cursor, &count)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated array count");
      }
      std::vector<JsonbNode> elems;
      // Each encoded array element consumes at least 1 byte; cap preallocation
      // to avoid `std::bad_alloc` on corrupt key counts.
      elems.reserve(std::min<size_t>(count, cursor->size()));
      for (uint32_t i = 0; i < count; ++i) {
        auto elem = DecodeNodeAsc(cursor, depth + 1);
        if (!elem.ok()) {
          return elem.status();
        }
        elems.push_back(std::move(elem).value());
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    case JsonbKind::OBJECT: {
      uint32_t count = 0;
      if (!ReadBe32(cursor, &count)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated object count");
      }
      std::vector<JsonbNode::ObjectEntry> entries;
      // Each object entry consumes at least 5 bytes (4B key length + 1B value
      // tag); cap preallocation to avoid `std::bad_alloc` on corrupt keys.
      entries.reserve(std::min<size_t>(count, cursor->size() / 5u));
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t klen = 0;
        if (!ReadBe32(cursor, &klen) || cursor->size() < klen) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt JSONB key: truncated object key");
        }
        std::string key(cursor->data(), klen);
        cursor->remove_prefix(klen);
        auto val = DecodeNodeAsc(cursor, depth + 1);
        if (!val.ok()) {
          return val.status();
        }
        entries.emplace_back(std::move(key), std::move(val).value());
      }
      return JsonbNode::MakeObject(std::move(entries));
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt JSONB key: unknown kind tag");
}

// Recursively scans the byte span of a bitwise-inverted (`DESC`) JSONB node
// starting at `buf[*off]`.
Status ScanInvertedNodeSpan(std::string_view buf, size_t* off, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt DESC JSONB key: excessive nesting depth");
  }
  if (*off >= buf.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt DESC JSONB key: truncated kind tag");
  }

  const uint8_t asc_tag =
      static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
  ++(*off);

  auto read_inverted_be32 = [&](uint32_t* out) -> Status {
    if (*off + 4 > buf.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: truncated length header");
    }
    const uint8_t b0 = static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
    const uint8_t b1 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 1]));
    const uint8_t b2 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 2]));
    const uint8_t b3 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 3]));
    *off += 4;
    *out = (static_cast<uint32_t>(b0) << 24u) |
           (static_cast<uint32_t>(b1) << 16u) |
           (static_cast<uint32_t>(b2) << 8u) | static_cast<uint32_t>(b3);
    return Status::Ok();
  };

  switch (static_cast<JsonbKind>(asc_tag)) {
    case JsonbKind::NULL_VAL:
      return Status::Ok();

    case JsonbKind::STRING:
      return ScanChunkedSpan(buf, off, /*chunks_inverted=*/true);

    case JsonbKind::NUMBER: {
      if (*off >= buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated number sign");
      }
      const uint8_t asc_sign =
          static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
      ++(*off);
      if (asc_sign == 0x02) {
        return Status::Ok();
      }
      if (asc_sign != 0x01 && asc_sign != 0x03) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: invalid number sign");
      }
      if (*off + 4 > buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated exponent");
      }
      *off += 4;
      // Positive numbers (`asc_sign == 0x03`) were inverted ONCE by `DESC`
      // (`chunks_inverted = true`); negative numbers (`asc_sign == 0x01`) were
      // inverted ONCE in `ASC` and a SECOND time in `DESC`, yielding raw
      // un-inverted chunk markers (`chunks_inverted = false`).
      return ScanChunkedSpan(buf, off, /*chunks_inverted=*/(asc_sign == 0x03));
    }

    case JsonbKind::BOOL:
      if (*off >= buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated boolean");
      }
      ++(*off);
      return Status::Ok();

    case JsonbKind::ARRAY: {
      uint32_t count = 0;
      if (Status st = read_inverted_be32(&count); !st.ok()) {
        return st;
      }
      for (uint32_t i = 0; i < count; ++i) {
        if (Status st = ScanInvertedNodeSpan(buf, off, depth + 1); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case JsonbKind::OBJECT: {
      uint32_t count = 0;
      if (Status st = read_inverted_be32(&count); !st.ok()) {
        return st;
      }
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t klen = 0;
        if (Status st = read_inverted_be32(&klen); !st.ok()) {
          return st;
        }
        if (*off + klen > buf.size()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt DESC JSONB key: truncated object key");
        }
        *off += klen;
        if (Status st = ScanInvertedNodeSpan(buf, off, depth + 1); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt DESC JSONB key: unknown kind tag");
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Private Chunk & Canonical Number Encoders (`jsonb_internal.hpp`)
// -----------------------------------------------------------------------------

namespace detail {

void EncodeBytesChunked(std::string_view s, std::string* out) {
  ::rocksql::jsonb::EncodeBytesChunked(s, out);
}

void EncodeJsonbNumberCanonical(const BinaryNumberView& nv, std::string* out) {
  if (nv.sig_digits.empty()) {
    out->push_back(static_cast<char>(0x02));  // Canonical zero (`0` == `-0.0`)
    return;
  }

  if (!nv.neg) {
    out->push_back(static_cast<char>(0x03));  // Positive
    AppendSignFlippedI32Be(nv.exp10, out);
    ::rocksql::jsonb::EncodeBytesChunked(nv.sig_digits, out);
    return;
  }

  out->push_back(static_cast<char>(0x01));  // Negative
  // Invert both sign-flipped exponent AND chunked mantissa digits so larger
  // magnitudes sort strictly earlier while preserving mathematical prefix-
  // freedom (`~marker` is `0x00` for full groups and `> 0x00` for the terminal
  // padded group).
  std::string tmp;
  AppendSignFlippedI32Be(nv.exp10, &tmp);
  ::rocksql::jsonb::EncodeBytesChunked(nv.sig_digits, &tmp);
  for (char& ch : tmp) {
    ch = static_cast<char>(~static_cast<uint8_t>(ch));
  }
  out->append(tmp);
}

}  // namespace detail

// -----------------------------------------------------------------------------
// MemComparable `KeyCodec` Encoding, Decoding & Inverted-DESC Span Scanner
// -----------------------------------------------------------------------------

void EncodeJsonbAsc(std::string_view binary_jsonb, std::string* out) {
  EncodeBinaryAscRec(binary_jsonb, out);
}

Result<std::string> DecodeJsonbAsc(std::string_view* cursor) {
  auto node = DecodeNodeAsc(cursor, /*depth=*/0);
  if (!node.ok()) {
    return node.status();
  }
  return EncodeNodeToBinary(node.value());
}

Result<size_t> ScanInvertedJsonbPayloadSpan(std::string_view inverted_payload) {
  size_t off = 0;
  if (Status st = ScanInvertedNodeSpan(inverted_payload, &off, /*depth=*/0);
      !st.ok()) {
    return st;
  }
  return off;
}
}  // namespace rocksql::jsonb
