#pragma once

// =============================================================================
// common/base/binary_codec.hpp — Portable Little- & Big-Endian Binary Codec Helpers
// =============================================================================
//
// Centralizes unaligned-safe little-endian (LE), big-endian (BE), and
// length-prefixed byte-stream encoding/decoding primitives shared across spill
// files, write-buffer codecs, execution row layouts, wire binary decoding, and
// storage codecs.
//
// Design Notes:
//   - Uses explicit byte shifts rather than pointer casts to avoid strict
//     aliasing or unaligned-access UB across x86_64 and ARM64.
//   - Cursor-based readers advance `*pos` ONLY on success and return `false`
//     on truncated input without throwing.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace rocksql::binary_codec {

// -----------------------------------------------------------------------------
// Little-Endian Fixed-Width Writers
// -----------------------------------------------------------------------------

inline void AppendU16Le(std::string* out, uint16_t v) {
  out->push_back(static_cast<char>(v & 0xFFu));
  out->push_back(static_cast<char>((v >> 8u) & 0xFFu));
}

inline void AppendU32Le(std::string* out, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    out->push_back(static_cast<char>((v >> (i * 8u)) & 0xFFu));
  }
}

inline void AppendU64Le(std::string* out, uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    out->push_back(static_cast<char>((v >> (i * 8u)) & 0xFFu));
  }
}

inline void AppendI64Le(std::string* out, int64_t v) {
  AppendU64Le(out, static_cast<uint64_t>(v));
}

// -----------------------------------------------------------------------------
// Big-Endian Fixed-Width Writers
// -----------------------------------------------------------------------------

inline void AppendU32Be(std::string* out, uint32_t v) {
  out->push_back(static_cast<char>((v >> 24u) & 0xFFu));
  out->push_back(static_cast<char>((v >> 16u) & 0xFFu));
  out->push_back(static_cast<char>((v >> 8u) & 0xFFu));
  out->push_back(static_cast<char>(v & 0xFFu));
}

inline void AppendU64Be(std::string* out, uint64_t v) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out->push_back(
        static_cast<char>((v >> static_cast<unsigned>(shift)) & 0xFFu));
  }
}

// -----------------------------------------------------------------------------
// Raw Pointer Encoders (Caller Guarantees Buffer Length)
// -----------------------------------------------------------------------------

inline void EncodeU16Le(uint16_t v, uint8_t* dst) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void EncodeU16Le(uint16_t v, char* dst) noexcept {
  EncodeU16Le(v, reinterpret_cast<uint8_t*>(dst));
}

inline void EncodeU32Le(uint32_t v, uint8_t* dst) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void EncodeU32Le(uint32_t v, char* dst) noexcept {
  EncodeU32Le(v, reinterpret_cast<uint8_t*>(dst));
}

inline void EncodeU64Le(uint64_t v, uint8_t* dst) noexcept {
  for (unsigned i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
  }
}

inline void EncodeU64Le(uint64_t v, char* dst) noexcept {
  EncodeU64Le(v, reinterpret_cast<uint8_t*>(dst));
}

// -----------------------------------------------------------------------------
// Raw Pointer Decoders (Caller Guarantees Buffer Length)
// -----------------------------------------------------------------------------

[[nodiscard]] inline uint16_t DecodeU16Le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               (static_cast<uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline uint32_t DecodeU32Le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline uint64_t DecodeU64Le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (unsigned i = 0; i < 8; ++i) {
    v |= (static_cast<uint64_t>(p[i]) << (i * 8u));
  }

  return v;
}

[[nodiscard]] inline uint32_t DecodeU32Be(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24u) |
         (static_cast<uint32_t>(p[1]) << 16u) |
         (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
}

[[nodiscard]] inline uint64_t DecodeU64Be(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (unsigned i = 0; i < 8; ++i) {
    v = (v << 8u) | static_cast<uint64_t>(p[i]);
  }

  return v;
}

[[nodiscard]] inline uint16_t DecodeU16Le(const char* p) noexcept {
  return DecodeU16Le(reinterpret_cast<const uint8_t*>(p));
}

[[nodiscard]] inline uint32_t DecodeU32Le(const char* p) noexcept {
  return DecodeU32Le(reinterpret_cast<const uint8_t*>(p));
}

[[nodiscard]] inline uint64_t DecodeU64Le(const char* p) noexcept {
  return DecodeU64Le(reinterpret_cast<const uint8_t*>(p));
}

[[nodiscard]] inline uint32_t DecodeU32Be(const char* p) noexcept {
  return DecodeU32Be(reinterpret_cast<const uint8_t*>(p));
}

[[nodiscard]] inline uint64_t DecodeU64Be(const char* p) noexcept {
  return DecodeU64Be(reinterpret_cast<const uint8_t*>(p));
}

// -----------------------------------------------------------------------------
// Bounds-Checked Cursor Readers
// -----------------------------------------------------------------------------

[[nodiscard]] inline bool ReadU16Le(std::string_view buf, size_t* pos,
                                    uint16_t* out) noexcept {
  if (*pos + 2 > buf.size()) {
    return false;
  }

  *out = DecodeU16Le(reinterpret_cast<const uint8_t*>(buf.data() + *pos));
  *pos += 2;
  return true;
}

[[nodiscard]] inline bool ReadU32Le(std::string_view buf, size_t* pos,
                                    uint32_t* out) noexcept {
  if (*pos + 4 > buf.size()) {
    return false;
  }

  *out = DecodeU32Le(reinterpret_cast<const uint8_t*>(buf.data() + *pos));
  *pos += 4;
  return true;
}

[[nodiscard]] inline bool ReadU64Le(std::string_view buf, size_t* pos,
                                    uint64_t* out) noexcept {
  if (*pos + 8 > buf.size()) {
    return false;
  }

  *out = DecodeU64Le(reinterpret_cast<const uint8_t*>(buf.data() + *pos));
  *pos += 8;
  return true;
}

[[nodiscard]] inline bool ReadI64Le(std::string_view buf, size_t* pos,
                                    int64_t* out) noexcept {
  uint64_t raw = 0;
  if (!ReadU64Le(buf, pos, &raw)) {
    return false;
  }

  *out = static_cast<int64_t>(raw);
  return true;
}

[[nodiscard]] inline bool ReadU32Be(std::string_view buf, size_t* pos,
                                    uint32_t* out) noexcept {
  if (*pos + 4 > buf.size()) {
    return false;
  }

  *out = DecodeU32Be(reinterpret_cast<const uint8_t*>(buf.data() + *pos));
  *pos += 4;
  return true;
}

[[nodiscard]] inline bool ReadU64Be(std::string_view buf, size_t* pos,
                                    uint64_t* out) noexcept {
  if (*pos + 8 > buf.size()) {
    return false;
  }

  *out = DecodeU64Be(reinterpret_cast<const uint8_t*>(buf.data() + *pos));
  *pos += 8;
  return true;
}

// -----------------------------------------------------------------------------
// Length-Prefixed (`uint32_t LE` length + raw payload) Framing
// -----------------------------------------------------------------------------

inline void AppendLenPrefixed(std::string* out, std::string_view bytes) {
  AppendU32Le(out, static_cast<uint32_t>(bytes.size()));
  out->append(bytes.data(), bytes.size());
}

[[nodiscard]] inline bool ReadLenPrefixed(std::string_view buf, size_t* pos,
                                          std::string_view* out) noexcept {
  size_t cursor = *pos;
  uint32_t len = 0;
  if (!ReadU32Le(buf, &cursor, &len)) {
    return false;
  }

  if (len > buf.size() - cursor) {
    return false;
  }

  *out = buf.substr(cursor, len);
  *pos = cursor + len;
  return true;
}

}  // namespace rocksql::binary_codec
