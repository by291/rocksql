#pragma once

// =============================================================================
// storage/key_codec.hpp — MemComparable (Order-Preserving) KV Key Codec
// =============================================================================
//
// Encodes SQL keys and MVCC timestamps into byte strings whose standard unsigned
// lexicographical byte order (`memcmp`) matches SQL ascending sort semantics:
//
//   1. Nullability Prefix (1 byte):
//        - `0x00`: non-NULL (followed by encoded value bytes)
//        - `0x01`: NULL     (no payload; sorts LAST in ASC order per PostgreSQL)
//
//   2. Per-Type Ascending Payloads (following `0x00` non-NULL marker):
//        - BOOLEAN: `[0x00]` (false) or `[0x01]` (true)
//        - INT4 / INT8: sign-bit XOR'd big-endian (`val ^ (1 << (bits - 1))`)
//        - FLOAT8: `-0.0` canonicalized to `+0.0`, all `NaN`s canonicalized to
//          positive quiet NaN (`> +Inf`); sign-bit 1 -> `~bits`, sign-bit 0 ->
//          `bits ^ (1ULL << 63)`, written big-endian
//        - TEXT: TiDB-style 8-byte chunk encoding (`[8 bytes][0xFF]` for full
//          chunks; zero-padded final chunk + `0xFF - pad_count` in `0xF7..0xFE`),
//          preserving UTF-8 binary order across embedded `\0` bytes with zero
//          delimiter ambiguity in composite keys
//
//   3. Table Logical Key & MVCC Key Layout (`cf_data`):
//        [kTablePrefix: 0x01][table_id: uint32 BE][0x00]
//        [encoded_pk_col_1 ... encoded_pk_col_k]
//        [~commit_ts: uint64 BE]
//
//      Because every column encoding is prefix-free and `~commit_ts` inverts all
//      timestamp bits, versions of the same logical key sort newest-first.
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

class KeyCodec {
 public:
  static constexpr uint8_t kTablePrefix = 0x01;
  static constexpr uint8_t kIndexPrefix = 0x02;

  static constexpr uint8_t kNonNullMarker = 0x00;
  static constexpr uint8_t kNullMarker = 0x01;

  // Appends the MemComparable ascending encoding of `val` (including its 1-byte
  // nullability prefix) to `out`.
  static void EncodeValueAsc(const Value& val, std::string* out);

  // Decodes one MemComparable ascending value of `type` starting at `*cursor`
  // and advances `*cursor` past the consumed bytes.
  [[nodiscard]] static Result<Value> DecodeValueAsc(TypeId type,
                                                    std::string_view* cursor);

  // Builds the 6-byte table keyspace prefix `[0x01][table_id BE][0x00]`.
  [[nodiscard]] static std::string EncodeTablePrefix(uint32_t table_id);

  // Builds the full logical key `[0x01][table_id BE][0x00][pk_cols...]` without
  // the trailing MVCC commit timestamp suffix.
  [[nodiscard]] static std::string EncodeTableLogicalKey(
      uint32_t table_id, std::span<const Value> pk_values);

  // Computes the tightest byte string strictly greater than every key starting
  // with `prefix` (finds the rightmost byte < 0xFF, truncates there, and
  // increments it by 1). Returns an empty string when `prefix` is empty or
  // consists solely of 0xFF bytes (indicating no finite upper bound).
  [[nodiscard]] static std::string PrefixUpperBound(std::string_view prefix);

  // Appends the bitwise-inverted 64-bit big-endian `commit_ts` suffix so newer
  // MVCC versions sort lexicographically before older versions.
  [[nodiscard]] static std::string EncodeMvccKey(std::string_view logical_key,
                                                   uint64_t commit_ts);

  // Splits a raw MVCC key into its `logical_key` prefix and `commit_ts`.
  // Returns false if `raw_key` is shorter than the 8-byte timestamp suffix.
  [[nodiscard]] static bool DecodeMvccKey(std::string_view raw_key,
                                          std::string_view* logical_key,
                                          uint64_t* commit_ts);
};

}  // namespace rocksql
