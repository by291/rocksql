#pragma once

// =============================================================================
// storage/kv_codec.hpp — Pure Binary Key/Value Codec for Non-MVCC `cf_kv`
// =============================================================================
//
// Defines the on-disk key and value layout for RockSQL's dedicated low-latency
// KV Column Family (`cf_kv`). Header-only with zero `<rocksdb/...>` and zero
// upward module dependencies so both `RocksEngine` (inside `rocks_engine.cpp`
// for `KvNamespacePrefixTransform` and `KvTtlCompactionFilter`) and `KvStore`
// share one canonical binary format.
//
// Key Layout:
//   [4B ns_len_be][ns_bytes (1..255 bytes)][0x00 separator][user_key_bytes]
//
//   Invariants:
//     - Within any fixed namespace `ns`, all encoded keys share an identical
//       `(4 + ns.size() + 1)`-byte prefix, so RocksDB bytewise ordering equals
//       exact lexicographical ordering of `user_key`.
//     - The namespace exclusive upper bound is `[4B ns_len_be][ns_bytes][0x01]`,
//       which ALWAYS exists without 0xFF carry overflow!
//     - For any `(ns, user_prefix)`, incrementing `lower = EncodeKvKey(ns, user_prefix)`
//       carries cleanly into the `0x00 -> 0x01` separator byte even when
//       `user_prefix` consists entirely of `0xFF` bytes, landing strictly on
//       the exact namespace end.
//
// Value Layout:
//   [1B version (0x01)][1B flags (0x00)][8B expire_at_us_le][payload_bytes]
//
//   Invariants:
//     - `expire_at_us == 0` denotes a persistent key (no expiration).
//     - `expire_at_us > 0` denotes an absolute UTC Unix epoch deadline in
//       microseconds; the entry is expired iff `now_unix_us >= expire_at_us`.
//     - Numeric counters (`IncrBy`) store standard ASCII base-10 decimal bytes
//       so `Get`, `Put`, `IncrBy`, and `CompareAndSwap` interoperate seamlessly.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

namespace rocksql {

namespace kv_codec {

inline void AppendBe32(uint32_t v, std::string& out) {
  out.push_back(static_cast<char>((v >> 24u) & 0xFFu));
  out.push_back(static_cast<char>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<char>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<char>(v & 0xFFu));
}

[[nodiscard]] inline uint32_t ReadBe32(const char* p) noexcept {
  return (static_cast<uint32_t>(static_cast<uint8_t>(p[0])) << 24u) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 16u) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 8u) |
         static_cast<uint32_t>(static_cast<uint8_t>(p[3]));
}

inline constexpr uint8_t kKvValueVersionV1 = 0x01u;
inline constexpr uint8_t kKvValueFlagsNone = 0x00u;
inline constexpr size_t kKvValueHeaderBytes = 10u;

inline constexpr uint8_t kKvNamespaceKeySep = 0x00u;
inline constexpr uint8_t kKvNamespaceEndSep = 0x01u;

inline constexpr size_t kMaxKvNamespaceBytes = 255u;

// Validates that a namespace name is non-empty and within `kMaxKvNamespaceBytes`.
[[nodiscard]] inline bool IsValidNamespace(std::string_view ns) noexcept {
  return !ns.empty() && ns.size() <= kMaxKvNamespaceBytes;
}

// Encodes the canonical namespace prefix `[4B ns_len_be][ns_bytes][0x00]`.
[[nodiscard]] inline std::string EncodeKvNamespacePrefix(std::string_view ns) {
  std::string out;
  out.reserve(sizeof(uint32_t) + ns.size() + 1u);
  AppendBe32(static_cast<uint32_t>(ns.size()), out);
  out.append(ns.data(), ns.size());
  out.push_back(static_cast<char>(kKvNamespaceKeySep));
  return out;
}

// Encodes the exclusive upper bound `[4B ns_len_be][ns_bytes][0x01]` for all
// keys in `ns`. Guaranteed never to overflow or collide with another namespace.
[[nodiscard]] inline std::string EncodeKvNamespaceEnd(std::string_view ns) {
  std::string out;
  out.reserve(sizeof(uint32_t) + ns.size() + 1u);
  AppendBe32(static_cast<uint32_t>(ns.size()), out);
  out.append(ns.data(), ns.size());
  out.push_back(static_cast<char>(kKvNamespaceEndSep));
  return out;
}

// Encodes a full `cf_kv` storage key for `(ns, user_key)`.
[[nodiscard]] inline std::string EncodeKvKey(std::string_view ns,
                                             std::string_view user_key) {
  std::string out;
  out.reserve(sizeof(uint32_t) + ns.size() + 1u + user_key.size());
  AppendBe32(static_cast<uint32_t>(ns.size()), out);
  out.append(ns.data(), ns.size());
  out.push_back(static_cast<char>(kKvNamespaceKeySep));
  out.append(user_key.data(), user_key.size());
  return out;
}

// Returns the exact half-open `[lower, upper)` encoded key range covering all
// keys in `ns` whose `user_key` starts with `user_prefix`.
[[nodiscard]] inline std::pair<std::string, std::string> EncodeKvPrefixRange(
    std::string_view ns, std::string_view user_prefix) {
  std::string lower = EncodeKvKey(ns, user_prefix);
  if (user_prefix.empty()) {
    return {std::move(lower), EncodeKvNamespaceEnd(ns)};
  }

  // Because byte index `4 + ns.size()` is `0x00`, incrementing from the tail
  // of `lower` is guaranteed to stop at or before the separator byte (carrying
  // `0x00 -> 0x01` if `user_prefix` is all `0xFF`), landing strictly on or
  // before `EncodeKvNamespaceEnd(ns)` without ever overflowing into `ns`.
  std::string upper = lower;
  const size_t sep_pos = sizeof(uint32_t) + ns.size();
  for (size_t i = upper.size(); i > sep_pos; --i) {
    const uint8_t b = static_cast<uint8_t>(upper[i - 1u]);
    if (b < 0xFFu) {
      upper[i - 1u] = static_cast<char>(b + 1u);
      upper.resize(i);
      return {std::move(lower), std::move(upper)};
    }
  }

  // All bytes of `user_prefix` were `0xFF`: carry into the `0x00` separator.
  upper.resize(sep_pos + 1u);
  upper[sep_pos] = static_cast<char>(kKvNamespaceEndSep);
  return {std::move(lower), std::move(upper)};
}

// Computes the byte length of the namespace prefix `[4B ns_len_be][ns][0x00]`
// inside `encoded_key`, returning `0` if `encoded_key` is malformed.
// Used by RocksDB's `KvNamespacePrefixTransform`.
[[nodiscard]] inline size_t ExtractKvNamespacePrefixLen(
    std::string_view encoded_key) noexcept {
  if (encoded_key.size() < sizeof(uint32_t) + 2u) {
    return 0u;
  }

  const uint32_t ns_len = ReadBe32(encoded_key.data());
  if (ns_len == 0u || ns_len > kMaxKvNamespaceBytes) {
    return 0u;
  }

  const size_t prefix_len = sizeof(uint32_t) + static_cast<size_t>(ns_len) + 1u;
  if (encoded_key.size() < prefix_len) {
    return 0u;
  }

  const uint8_t sep = static_cast<uint8_t>(encoded_key[prefix_len - 1u]);
  if (sep != kKvNamespaceKeySep) {
    return 0u;
  }
  return prefix_len;
}

// Decodes an encoded `cf_kv` key into zero-copy views of `(ns, user_key)`.
[[nodiscard]] inline bool DecodeKvKey(std::string_view encoded_key,
                                      std::string_view* ns_out,
                                      std::string_view* user_key_out) noexcept {
  const size_t prefix_len = ExtractKvNamespacePrefixLen(encoded_key);
  if (prefix_len == 0u) {
    return false;
  }

  const size_t ns_len = prefix_len - sizeof(uint32_t) - 1u;
  if (ns_out != nullptr) {
    *ns_out = encoded_key.substr(sizeof(uint32_t), ns_len);
  }
  if (user_key_out != nullptr) {
    *user_key_out = encoded_key.substr(prefix_len);
  }
  return true;
}

// Encodes a `cf_kv` value record: `[1B version][1B flags][8B expire_at_us_le][payload]`.
[[nodiscard]] inline std::string EncodeKvValue(std::string_view payload,
                                               int64_t expire_at_us) {
  std::string out;
  out.resize(kKvValueHeaderBytes + payload.size());
  out[0] = static_cast<char>(kKvValueVersionV1);
  out[1] = static_cast<char>(kKvValueFlagsNone);

  const uint64_t exp_bits = static_cast<uint64_t>(expire_at_us);
  for (size_t i = 0; i < sizeof(uint64_t); ++i) {
    out[2u + i] = static_cast<char>((exp_bits >> (8u * i)) & 0xFFu);
  }

  if (!payload.empty()) {
    std::memcpy(out.data() + kKvValueHeaderBytes, payload.data(),
                payload.size());
  }
  return out;
}

// Decodes a raw `cf_kv` value record into `expire_at_us` and a zero-copy
// `payload` view. Returns `false` if truncated or unsupported version.
[[nodiscard]] inline bool DecodeKvValue(std::string_view raw,
                                        int64_t* expire_at_us_out,
                                        std::string_view* payload_out) noexcept {
  if (raw.size() < kKvValueHeaderBytes) {
    return false;
  }
  if (static_cast<uint8_t>(raw[0]) != kKvValueVersionV1) {
    return false;
  }

  uint64_t exp_bits = 0;
  for (size_t i = 0; i < sizeof(uint64_t); ++i) {
    exp_bits |= static_cast<uint64_t>(static_cast<uint8_t>(raw[2u + i]))
                << (8u * i);
  }

  if (expire_at_us_out != nullptr) {
    *expire_at_us_out = static_cast<int64_t>(exp_bits);
  }
  if (payload_out != nullptr) {
    *payload_out = raw.substr(kKvValueHeaderBytes);
  }
  return true;
}

// Fast TTL predicate shared by read filtering and `KvTtlCompactionFilter`.
[[nodiscard]] inline bool IsKvValueExpired(std::string_view raw,
                                           int64_t now_unix_us) noexcept {
  int64_t expire_at_us = 0;
  if (!DecodeKvValue(raw, &expire_at_us, nullptr)) {
    return false;
  }
  return expire_at_us > 0 && now_unix_us >= expire_at_us;
}

}  // namespace kv_codec
}  // namespace rocksql
