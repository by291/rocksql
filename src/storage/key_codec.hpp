#pragma once

// =============================================================================
// storage/key_codec.hpp — MemComparable (Order-Preserving) KV Key Codec
// =============================================================================
//
// Encodes SQL keys and MVCC timestamps into byte strings whose standard unsigned
// lexicographical byte order (`memcmp`) matches SQL ascending sort semantics:
//
//   1. Nullability Prefix (1 byte):
//        - ASC (`EncodeValueAsc`):
//            * `0x00`: non-NULL (followed by encoded value bytes)
//            * `0x01`: NULL     (no payload; sorts LAST in ASC per PostgreSQL)
//        - DESC (`EncodeValueDesc` bitwise-inverts all ASC bytes):
//            * `0xFE` (`~0x01`): NULL     (sorts FIRST in DESC per PostgreSQL)
//            * `0xFF` (`~0x00`): non-NULL (followed by bitwise-inverted payload)
//
//   2. Per-Type Ascending Payloads (following `0x00` non-NULL marker):
//        - BOOLEAN: `[0x00]` (false) or `[0x01]` (true)
//        - INT4 / DATE / INT8 / TIMESTAMP: sign-bit XOR'd big-endian
//          (`val ^ (1 << (bits - 1))`) across 4 bytes (INT4/DATE) or 8 bytes
//          (INT8/TIMESTAMP)
//        - NUMERIC: 16-byte sign-bit XOR'd big-endian `Int128`
//          (`static_cast<UInt128>(val) ^ (UInt128{1} << 127)`)
//        - FLOAT8: `-0.0` canonicalized to `+0.0`, all `NaN`s canonicalized to
//          positive quiet NaN (`> +Inf`); sign-bit 1 -> `~bits`, sign-bit 0 ->
//          `bits ^ (1ULL << 63)`, written big-endian
//        - TEXT: TiDB-style 8-byte chunk encoding (`[8 bytes][0xFF]` for full
//          chunks; zero-padded final chunk + `0xFF - pad_count` in `0xF7..0xFE`),
//          preserving UTF-8 binary order across embedded `\0` bytes with zero
//          delimiter ambiguity in composite keys. Under DESC bitwise inversion,
//          full chunks carry marker `0x00` (`~0xFF`) and the final chunk carries
//          marker `0x01..0x08` (`~0xFE..~0xF7`), allowing length-free decoding.
//
//   3. Table Logical Key & MVCC Key Layout (`cf_data`):
//        [kTablePrefix: 0x01][table_id: uint32 BE][0x00]
//        [encoded_pk_col_1 ... encoded_pk_col_k]
//        [~commit_ts: uint64 BE]
//
//   4. Secondary & Unique Index Key/Value Layouts (`cf_data`):
//        - Non-unique index:
//            Key:   [0x02][table_id BE][index_id BE][idx_cols (ASC/DESC)...]
//                   [pk_cols (ASC)...][~commit_ts BE]
//            Value: [0x01] (1-byte live marker; distinct from 0x00 tombstone)
//        - Unique index (PostgreSQL semantics: multiple NULLs are distinct):
//            * All idx_cols non-NULL:
//                Key:   [0x02][table_id BE][index_id BE][0x01]
//                       [idx_cols (ASC/DESC)...][~commit_ts BE]
//                Value: [0x01][pk_cols (ASC)...]
//              (Omitting PK from key guarantees duplicate non-NULL entries
//              collide on the exact same logical key for 23505 enforcement.)
//            * Any idx_col is NULL:
//                Key:   [0x02][table_id BE][index_id BE][0x00]
//                       [idx_cols (ASC/DESC)...][pk_cols (ASC)...]
//                       [~commit_ts BE]
//                Value: [0x01]
//
//      Because every column encoding is prefix-free and `~commit_ts` inverts all
//      timestamp bits, versions of the same logical key sort newest-first.
// =============================================================================

#include <concepts>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

  // Discriminator bytes partitioning unique index keys into NULL-containing
  // entries (0x00, with PK appended to keep multiple NULLs distinct) and
  // non-NULL entries (0x01, without PK in the key so duplicates collide).
  static constexpr uint8_t kUniqueNullMarker = 0x00;
  static constexpr uint8_t kUniqueNonNullMarker = 0x01;

  // Live index value tag matching `RowCodec::kLiveTag` so `RowCodec::IsTombstone`
  // never mistakes a live index entry for a `0x00` MVCC deletion tombstone.
  static constexpr uint8_t kIndexValueTag = 0x01;

  struct DecodedIndexEntry {
    std::vector<Value> idx_vals;
    std::vector<Value> pk_vals;
  };

  // Appends the MemComparable ascending encoding of `val` (including its 1-byte
  // nullability prefix) to `out`.
  static void EncodeValueAsc(const Value& val, std::string* out);

  // Decodes one MemComparable ascending value of `type` starting at `*cursor`
  // and advances `*cursor` past the consumed bytes. The `LogicalType` overload
  // preserves parameterized metadata such as `NUMERIC(precision, scale)`.
  [[nodiscard]] static Result<Value> DecodeValueAsc(LogicalType type,
                                                    std::string_view* cursor);

  [[nodiscard]] static Result<Value> DecodeValueAsc(TypeId type,
                                                    std::string_view* cursor) {
    return DecodeValueAsc(LogicalType{type}, cursor);
  }

  // Appends the MemComparable descending encoding of `val` (all bytes produced
  // by `EncodeValueAsc` bitwise-inverted, yielding PG `DESC NULLS FIRST`) to
  // `out`.
  static void EncodeValueDesc(const Value& val, std::string* out);

  // Decodes one MemComparable descending value of `type` starting at `*cursor`
  // by un-inverting its exact byte span and delegating to `DecodeValueAsc`.
  [[nodiscard]] static Result<Value> DecodeValueDesc(LogicalType type,
                                                     std::string_view* cursor);

  [[nodiscard]] static Result<Value> DecodeValueDesc(TypeId type,
                                                     std::string_view* cursor) {
    return DecodeValueDesc(LogicalType{type}, cursor);
  }

  // Builds the 6-byte table keyspace prefix `[0x01][table_id BE][0x00]`.
  [[nodiscard]] static std::string EncodeTablePrefix(uint32_t table_id);

  // Builds the full logical key `[0x01][table_id BE][0x00][pk_cols...]` without
  // the trailing MVCC commit timestamp suffix.
  [[nodiscard]] static std::string EncodeTableLogicalKey(
      uint32_t table_id, std::span<const Value> pk_values);

  // Decodes the table primary-key columns from a table `logical_key` following
  // its 6-byte prefix `[0x01][table_id BE][0x00]`.
  [[nodiscard]] static Result<std::vector<Value>> DecodeTablePkValues(
      std::string_view logical_key, std::span<const LogicalType> pk_types);

  [[nodiscard]] static Result<std::vector<Value>> DecodeTablePkValues(
      std::string_view logical_key, std::span<const TypeId> pk_types);

  // Builds the 9-byte secondary index prefix `[0x02][table_id BE][index_id BE]`.
  [[nodiscard]] static std::string EncodeIndexPrefix(uint32_t table_id,
                                                       uint32_t index_id);

  // Builds a non-unique secondary index logical key:
  // `[0x02][table_id BE][index_id BE][idx_vals (ASC/DESC)...][pk_vals (ASC)...]`.
  [[nodiscard]] static std::string EncodeNonUniqueIndexKey(
      uint32_t table_id, uint32_t index_id, std::span<const Value> idx_vals,
      std::span<const bool> is_desc, std::span<const Value> pk_vals);

  // Forwarding overload accepting bit-packed `std::vector<bool>` (which does
  // not convert to `std::span<const bool>` in C++20). Constrained via template
  // deduction so empty braced-init-lists `{}` still resolve unambiguously to the
  // `std::span<const bool>` overload.
  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static std::string EncodeNonUniqueIndexKey(
      uint32_t table_id, uint32_t index_id, std::span<const Value> idx_vals,
      const VecBool& is_desc, std::span<const Value> pk_vals) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return EncodeNonUniqueIndexKey(table_id, index_id, idx_vals, desc_span,
                                     pk_vals);
    });
  }

  // Builds a unique secondary index logical key honoring PostgreSQL NULL
  // semantics (multiple NULLs distinct). Sets `*has_null_out` if non-null:
  //   - No NULLs: `[0x02][tid BE][iid BE][0x01][idx_vals...]`
  //   - Any NULL: `[0x02][tid BE][iid BE][0x00][idx_vals...][pk_vals...]`
  [[nodiscard]] static std::string EncodeUniqueIndexKey(
      uint32_t table_id, uint32_t index_id, std::span<const Value> idx_vals,
      std::span<const bool> is_desc, std::span<const Value> pk_vals,
      bool* has_null_out);

  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static std::string EncodeUniqueIndexKey(
      uint32_t table_id, uint32_t index_id, std::span<const Value> idx_vals,
      const VecBool& is_desc, std::span<const Value> pk_vals,
      bool* has_null_out) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return EncodeUniqueIndexKey(table_id, index_id, idx_vals, desc_span,
                                  pk_vals, has_null_out);
    });
  }

  // Builds an exact point/range search prefix for an index scan:
  //   - Non-unique: `[0x02][table_id BE][index_id BE][encoded prefix_vals...]`
  //   - Unique (non-NULL search prefix, no element in `prefix_vals` is NULL):
  //       `[0x02][table_id BE][index_id BE][0x01][encoded prefix_vals...]`
  [[nodiscard]] static std::string EncodeIndexSearchPrefix(
      uint32_t table_id, uint32_t index_id, bool is_unique,
      std::span<const Value> prefix_vals, std::span<const bool> is_desc);

  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static std::string EncodeIndexSearchPrefix(
      uint32_t table_id, uint32_t index_id, bool is_unique,
      std::span<const Value> prefix_vals, const VecBool& is_desc) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return EncodeIndexSearchPrefix(table_id, index_id, is_unique, prefix_vals,
                                     desc_span);
    });
  }

  // Builds the MVCC value payload for a live index entry:
  //   - `is_unique_non_null == false`: `[0x01]`
  //   - `is_unique_non_null == true`:  `[0x01][encoded pk_vals (ASC)...]`
  [[nodiscard]] static std::string EncodeIndexValue(
      bool is_unique_non_null, std::span<const Value> pk_vals);

  // Decodes both the indexed column values and the primary key column values
  // from a secondary/unique index `(logical_key, encoded_val)` pair.
  // The `LogicalType` overloads preserve `NUMERIC(precision, scale)`.
  [[nodiscard]] static Result<DecodedIndexEntry> DecodeIndexEntry(
      std::string_view logical_key, std::string_view encoded_val,
      bool is_unique, std::span<const LogicalType> idx_types,
      std::span<const bool> is_desc, std::span<const LogicalType> pk_types);

  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static Result<DecodedIndexEntry> DecodeIndexEntry(
      std::string_view logical_key, std::string_view encoded_val,
      bool is_unique, std::span<const LogicalType> idx_types,
      const VecBool& is_desc, std::span<const LogicalType> pk_types) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return DecodeIndexEntry(logical_key, encoded_val, is_unique, idx_types,
                              desc_span, pk_types);
    });
  }

  [[nodiscard]] static Result<DecodedIndexEntry> DecodeIndexEntry(
      std::string_view logical_key, std::string_view encoded_val,
      bool is_unique, std::span<const TypeId> idx_types,
      std::span<const bool> is_desc, std::span<const TypeId> pk_types);

  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static Result<DecodedIndexEntry> DecodeIndexEntry(
      std::string_view logical_key, std::string_view encoded_val,
      bool is_unique, std::span<const TypeId> idx_types,
      const VecBool& is_desc, std::span<const TypeId> pk_types) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return DecodeIndexEntry(logical_key, encoded_val, is_unique, idx_types,
                              desc_span, pk_types);
    });
  }

  // Computes the tightest byte string strictly greater than every key starting
  // with `prefix` (finds the rightmost byte < 0xFF, truncates there, and
  // increments it by 1). Returns an empty string when `prefix` is empty or
  // consists solely of 0xFF bytes (indicating no finite upper bound).
  [[nodiscard]] static std::string PrefixUpperBound(std::string_view prefix);

  // Byte width of the bitwise-inverted 64-bit big-endian `~commit_ts` MVCC
  // suffix appended to every `cf_data` physical key.
  static constexpr size_t kMvccTimestampBytes = 8;

  // Appends the bitwise-inverted 64-bit big-endian `commit_ts` suffix so newer
  // MVCC versions sort lexicographically before older versions.
  [[nodiscard]] static std::string EncodeMvccKey(std::string_view logical_key,
                                                   uint64_t commit_ts);

  // Splits a raw MVCC key into its `logical_key` prefix and `commit_ts`.
  // Returns false if `raw_key` is shorter than the 8-byte timestamp suffix.
  [[nodiscard]] static bool DecodeMvccKey(std::string_view raw_key,
                                          std::string_view* logical_key,
                                          uint64_t* commit_ts);

 private:
  template <typename Fn>
  static decltype(auto) WithBoolSpan(const std::vector<bool>& vec, Fn&& fn) {
    constexpr size_t kInlineCap = 16;
    if (vec.size() <= kInlineCap) {
      bool stack_buf[kInlineCap]{};
      for (size_t i = 0; i < vec.size(); ++i) {
        stack_buf[i] = static_cast<bool>(vec[i]);
      }
      return std::forward<Fn>(fn)(std::span<const bool>(stack_buf, vec.size()));
    }

    auto heap_buf = std::make_unique<bool[]>(vec.size());
    for (size_t i = 0; i < vec.size(); ++i) {
      heap_buf[i] = static_cast<bool>(vec[i]);
    }
    return std::forward<Fn>(fn)(
        std::span<const bool>(heap_buf.get(), vec.size()));
  }
};

}  // namespace rocksql
