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
//   3. Table Logical Key Layout (`cf_data`, RocksDB UDT `BytewiseComparatorWithU64Ts`):
//        [kTablePrefix: 0x01][table_id: uint32 BE][0x00]
//        [encoded_pk_col_1 ... encoded_pk_col_k]
//        (MVCC commit timestamp stored natively by RocksDB UDT.)
//
//   4. Secondary & Unique Index Key/Value Layouts (`cf_index`, RocksDB UDT):
//        - Non-unique index:
//            Key:   [0x02][table_id BE][index_id BE][idx_cols (ASC/DESC)...]
//                   [pk_cols (ASC)...]
//            Value: "" (0-byte empty payload; deletions use native UDT Delete)
//        - Unique index (PostgreSQL semantics: multiple NULLs are distinct):
//            * All idx_cols non-NULL:
//                Key:   [0x02][table_id BE][index_id BE][0x01]
//                       [idx_cols (ASC/DESC)...]
//                Value: [pk_cols (ASC)...]
//              (Omitting PK from key guarantees duplicate non-NULL entries
//              collide on the exact same logical key for 23505 enforcement.)
//            * Any idx_col is NULL:
//                Key:   [0x02][table_id BE][index_id BE][0x00]
//                       [idx_cols (ASC/DESC)...][pk_cols (ASC)...]
//                Value: "" (0-byte empty payload)
//
//      Because every column encoding is prefix-free, logical keys within each
//      table/index keyspace compare identically under unsigned `memcmp` and
//      SQL order, while RocksDB UDT orders versions newest-first natively.
// =============================================================================

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

class KeyCodec {
 public:
  static constexpr uint8_t kTablePrefix = 0x01;
  static constexpr uint8_t kIndexPrefix = 0x02;
  static constexpr uint8_t kMetaPrefix = 0x03;
  static constexpr uint8_t kBlobPrefix = 0x04;

  // Fixed byte widths for `cf_blob` (`0x04`) out-of-line TOAST value keys:
  //   `[0x04][storage_id: 4B BE][col_id: 4B BE][blob_id: 8B BE]`
  static constexpr size_t kBlobKeyBytes = 17;
  static constexpr size_t kBlobTablePrefixBytes = 5;
  static constexpr size_t kBlobColumnPrefixBytes = 9;

  // Single-byte kind tags partitioning `cf_meta` (`0x03`) transactional catalog
  // keys `[0x03][kind][object_id: 4B BE]`.
  static constexpr char kMetaTableKind = 'T';
  static constexpr char kMetaSchemaKind = 'S';
  static constexpr char kMetaViewKind = 'V';
  static constexpr char kMetaTypeKind = 'Y';
  static constexpr char kMetaSequenceKind = 'Q';
  static constexpr char kMetaMatviewKind = 'M';
  static constexpr size_t kMetaKeyBytes = 6;

  // `cf_sys` prefixes & fixed byte widths for Stage 3C Continuous Aggregate
  // dirty-bucket tracking and Stage 1C raw-TTL upper-bound clamping.
  static constexpr std::string_view kCaggDirtyPrefix = "cagg_dirty:";
  static constexpr size_t kCaggDirtyKeyBytes = 23;   // 11 + 4B BE + 8B BE
  static constexpr size_t kCaggDirtyValBytes = 17;   // 1B flags + 8B LE + 8B LE
  static constexpr uint8_t kCaggDirtyFlagFullResync = 0x01;

  static constexpr std::string_view kTtlDroppedUpperPrefix =
      "ttl_dropped_upper:";
  static constexpr size_t kTtlDroppedUpperKeyBytes = 22;  // 18 + 4B BE
  static constexpr size_t kTtlDroppedUpperValBytes = 9;   // 1B tag + 8B LE

  static constexpr uint8_t kNonNullMarker = 0x00;
  static constexpr uint8_t kNullMarker = 0x01;

  // Discriminator bytes partitioning unique index keys into NULL-containing
  // entries (0x00, with PK appended to keep multiple NULLs distinct) and
  // non-NULL entries (0x01, without PK in the key so duplicates collide).
  static constexpr uint8_t kUniqueNullMarker = 0x00;
  static constexpr uint8_t kUniqueNonNullMarker = 0x01;

  struct DecodedIndexEntry {
    std::vector<Value> idx_vals;
    std::vector<Value> pk_vals;
  };

  // Unboxed single-cell representation populated by `ForEachKeyCell` /
  // `DecodeKeyCellUnboxed`. Fixed-width scalars incur zero heap allocations;
  // `TEXT`/`BYTEA`/`JSONB` borrow a reusable caller scratch buffer; composite
  // `ARRAY`/`STRUCT` cells point to a reusable `Value` scratch slot.
  struct UnboxedKeyCell {
    LogicalType type{TypeId::INVALID};
    bool is_null = true;
    bool bool_val = false;
    int32_t i32_val = 0;
    int64_t i64_val = 0;
    double f64_val = 0.0;
    Int128 i128_val = 0;
    PgInterval interval_val{};
    PgUuid uuid_val{};
    std::string_view bytes_val;
    const Value* composite_val = nullptr;
  };

  // Unboxed streaming key encoder targeting a caller-owned `std::string*` so
  // hot paths (`AppendCanonicalVectorKey`, `IN` subquery probes, index keys)
  // emit exact MemComparable bytes without boxing scalars into `Value`.
  class KeyBuilder {
   public:
    explicit KeyBuilder(std::string* out) noexcept : out_(out) {}

    void Reset() noexcept { out_->clear(); }
    void Reserve(size_t bytes) { out_->reserve(bytes); }

    void WriteTablePrefix(uint32_t table_id);
    void WriteIndexPrefix(uint32_t table_id, uint32_t index_id);
    void WriteRawBytes(std::string_view bytes);

    void AppendNull(bool is_desc = false);
    void AppendBool(bool v, bool is_desc = false);
    void AppendInt4(int32_t v, bool is_desc = false);
    void AppendInt8(int64_t v, bool is_desc = false);
    void AppendFloat8(double d, bool is_desc = false);
    void AppendNumeric(Int128 v, bool is_desc = false);
    void AppendDate(int32_t v, bool is_desc = false);
    void AppendTimestamp(int64_t v, bool is_desc = false);
    void AppendTimestampTz(int64_t v, bool is_desc = false);
    void AppendInterval(const PgInterval& v, bool is_desc = false);
    void AppendUuid(const PgUuid& v, bool is_desc = false);
    void AppendText(std::string_view v, bool is_desc = false);
    void AppendBytea(std::string_view v, bool is_desc = false);
    void AppendJsonb(std::string_view v, bool is_desc = false);
    void AppendGeometry(std::string_view v, bool is_desc = false);
    void AppendValue(const Value& v, bool is_desc = false);

   private:
    void MaybeInvertFrom(size_t start_pos, bool is_desc) noexcept;

    std::string* out_ = nullptr;
  };

  // Appends the MemComparable ascending encoding of `val` (including its 1-byte
  // nullability prefix) to `out`.
  static void EncodeValueAsc(const Value& val, std::string* out);

  // Decodes one MemComparable ascending value of `type` starting at `*cursor`
  // and advances `*cursor` past the consumed bytes. The `LogicalType` overload
  // preserves parameterized metadata such as `NUMERIC(precision, scale)`.
  [[nodiscard]] static Result<Value> DecodeValueAsc(const LogicalType& type,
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
  [[nodiscard]] static Result<Value> DecodeValueDesc(const LogicalType& type,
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

  // Builds the value payload for a live index entry (UDT deletions use native
  // RocksDB `WriteBatch::Delete`, so no leading live-tag byte is required):
  //   - `is_unique_non_null == false`: `""` (empty 0-byte payload)
  //   - `is_unique_non_null == true`:  `[encoded pk_vals (ASC)...]`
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
      bool is_unique, std::span<const TypeId> idx_types, const VecBool& is_desc,
      std::span<const TypeId> pk_types) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return DecodeIndexEntry(logical_key, encoded_val, is_unique, idx_types,
                              desc_span, pk_types);
    });
  }

  // --- Unboxed Hot-Path Key Skipping, PK Extraction & Cell Iteration -------

  // Validates and advances `*cursor` past one MemComparable key cell of `type`
  // (`ASC` or `DESC`) without boxing into `Value`. If `was_null_out != nullptr`,
  // records whether the skipped cell was SQL NULL.
  [[nodiscard]] static Status SkipKeyCell(const LogicalType& type, bool is_desc,
                                          std::string_view* cursor,
                                          bool* was_null_out = nullptr);

  // Zero-copy extracts the raw ascending `[pk_cols...]` byte slice from a
  // secondary or unique index `(logical_key, encoded_val)` pair while
  // validating header tags, unique nullability invariants, and exact column
  // boundaries (`O(cols)`, zero heap allocations).
  [[nodiscard]] static Result<std::string_view> ExtractEncodedPkFromIndexEntry(
      std::string_view logical_key, std::string_view encoded_val,
      bool is_unique, std::span<const LogicalType> idx_types,
      std::span<const bool> is_desc, std::span<const LogicalType> pk_types);

  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static Result<std::string_view> ExtractEncodedPkFromIndexEntry(
      std::string_view logical_key, std::string_view encoded_val,
      bool is_unique, std::span<const LogicalType> idx_types,
      const VecBool& is_desc, std::span<const LogicalType> pk_types) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return ExtractEncodedPkFromIndexEntry(logical_key, encoded_val, is_unique,
                                            idx_types, desc_span, pk_types);
    });
  }

  // Builds the base-table logical key `[0x01][table_id BE][0x00][pk_cols...]`
  // directly from a secondary/unique index `(logical_key, encoded_val)` pair
  // with zero `Value` decoding or re-encoding.
  [[nodiscard]] static Status BuildTableLogicalKeyFromIndexEntry(
      uint32_t table_id, std::string_view logical_key,
      std::string_view encoded_val, bool is_unique,
      std::span<const LogicalType> idx_types, std::span<const bool> is_desc,
      std::span<const LogicalType> pk_types, std::string* out_table_key);

  // Encodes the prefix `[0x02][storage_id:4B BE][index_id:4B BE][gin_key]`
  // identifying all posting entries for a single prefix-free GIN term.
  [[nodiscard]] static std::string EncodeGinTermPrefix(
      uint32_t storage_id, uint32_t index_id, std::string_view gin_key);

  // Encodes one full GIN posting key
  // `[0x02][storage_id:4B BE][index_id:4B BE][gin_key][pk_cols (ASC)]`.
  [[nodiscard]] static std::string EncodeGinIndexKey(
      uint32_t storage_id, uint32_t index_id, std::string_view gin_key,
      std::span<const Value> pk_vals);

  // Builds the base-table logical key `[0x01][table_storage_id:4B BE][pk_cols]`
  // from the zero-copy `encoded_pk_suffix` sliced off a GIN posting key.
  static void BuildTableLogicalKeyFromGinEntry(
      uint32_t table_storage_id, std::string_view encoded_pk_suffix,
      std::string* out_table_key);

  template <std::same_as<std::vector<bool>> VecBool>
  [[nodiscard]] static Status BuildTableLogicalKeyFromIndexEntry(
      uint32_t table_id, std::string_view logical_key,
      std::string_view encoded_val, bool is_unique,
      std::span<const LogicalType> idx_types, const VecBool& is_desc,
      std::span<const LogicalType> pk_types, std::string* out_table_key) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return BuildTableLogicalKeyFromIndexEntry(
          table_id, logical_key, encoded_val, is_unique, idx_types, desc_span,
          pk_types, out_table_key);
    });
  }

  // Decodes one MemComparable cell into `*out_cell`, reusing `*bytes_scratch`
  // for `TEXT`/`BYTEA`/`JSONB` and `*composite_scratch` for `ARRAY`/`STRUCT`.
  [[nodiscard]] static Status DecodeKeyCellUnboxed(const LogicalType& type,
                                                   bool is_desc,
                                                   std::string_view* cursor,
                                                   UnboxedKeyCell* out_cell,
                                                   std::string* bytes_scratch,
                                                   Value* composite_scratch);

  // Iterates a sequence of MemComparable cells starting at `*cursor`, invoking
  // `fn(size_t col_idx, const UnboxedKeyCell& cell)` with zero `Value` boxing
  // for all 13 scalar types. `is_desc` may be empty (all-ASC).
  template <typename Fn>
  [[nodiscard]] static Status ForEachKeyCell(std::string_view* cursor,
                                             std::span<const LogicalType> types,
                                             std::span<const bool> is_desc,
                                             Fn&& fn) {
    if (!is_desc.empty() && is_desc.size() != types.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "KeyCodec::ForEachKeyCell: types and is_desc size mismatch");
    }

    std::string bytes_scratch;
    Value composite_scratch;
    UnboxedKeyCell cell;

    for (size_t i = 0; i < types.size(); ++i) {
      const bool desc = !is_desc.empty() && is_desc[i];
      if (Status st = DecodeKeyCellUnboxed(types[i], desc, cursor, &cell,
                                           &bytes_scratch, &composite_scratch);
          !st.ok()) {
        return st;
      }

      if constexpr (std::is_same_v<std::invoke_result_t<Fn&, size_t,
                                                        const UnboxedKeyCell&>,
                                   Status>) {
        if (Status st = fn(i, cell); !st.ok()) {
          return st;
        }
      } else {
        fn(i, cell);
      }
    }
    return Status::Ok();
  }

  template <std::same_as<std::vector<bool>> VecBool, typename Fn>
  [[nodiscard]] static Status ForEachKeyCell(std::string_view* cursor,
                                             std::span<const LogicalType> types,
                                             const VecBool& is_desc, Fn&& fn) {
    return WithBoolSpan(is_desc, [&](std::span<const bool> desc_span) {
      return ForEachKeyCell(cursor, types, desc_span, std::forward<Fn>(fn));
    });
  }

  // --- Transactional Catalog Metadata Keys (`cf_meta`, `0x03` prefix) ------

  // Encodes a 6-byte transactional catalog key `[0x03][kind][object_id BE]`.
  [[nodiscard]] static std::string EncodeMetaKey(char kind, uint32_t object_id);

  // Decodes a 6-byte `[0x03][kind][object_id BE]` catalog key. Returns `false`
  // if `key` is malformed or does not start with `kMetaPrefix`.
  [[nodiscard]] static bool DecodeMetaKey(std::string_view key, char* kind_out,
                                          uint32_t* object_id_out) noexcept;

  [[nodiscard]] static std::string EncodeMetaTableKey(uint32_t table_id) {
    return EncodeMetaKey(kMetaTableKind, table_id);
  }
  [[nodiscard]] static std::string EncodeMetaSchemaKey(uint32_t schema_id) {
    return EncodeMetaKey(kMetaSchemaKind, schema_id);
  }
  [[nodiscard]] static std::string EncodeMetaViewKey(uint32_t view_id) {
    return EncodeMetaKey(kMetaViewKind, view_id);
  }
  [[nodiscard]] static std::string EncodeMetaTypeKey(uint32_t type_id) {
    return EncodeMetaKey(kMetaTypeKind, type_id);
  }
  [[nodiscard]] static std::string EncodeMetaSequenceKey(uint32_t seq_id) {
    return EncodeMetaKey(kMetaSequenceKind, seq_id);
  }
  [[nodiscard]] static std::string EncodeMetaMatviewKey(uint32_t matview_id) {
    return EncodeMetaKey(kMetaMatviewKind, matview_id);
  }

  // --- Continuous Aggregate & Raw-TTL `cf_sys` Keys (Stage 3C) -------------

  // Encodes `"cagg_dirty:" + [cagg_id: 4B BE] + [commit_ts: 8B BE]`.
  [[nodiscard]] static std::string EncodeCaggDirtyKey(uint32_t cagg_id,
                                                      uint64_t commit_ts);

  // Encodes the 15-byte prefix `"cagg_dirty:" + [cagg_id: 4B BE]` for scanning
  // all pending dirty ranges of one Continuous Aggregate in ascending
  // `commit_ts` order.
  [[nodiscard]] static std::string EncodeCaggDirtyPrefix(uint32_t cagg_id);

  // Decodes a 23-byte `cagg_dirty:` key into `(cagg_id, commit_ts)`.
  [[nodiscard]] static bool DecodeCaggDirtyKey(std::string_view key,
                                               uint32_t* cagg_id_out,
                                               uint64_t* commit_ts_out) noexcept;

  // Encodes/decodes the 17-byte `cagg_dirty:` payload:
  // `[flags: 1B][min_ts: 8B LE][max_ts: 8B LE]`.
  [[nodiscard]] static std::string EncodeCaggDirtyValue(int64_t min_ts,
                                                        int64_t max_ts,
                                                        bool full_resync);
  [[nodiscard]] static bool DecodeCaggDirtyValue(std::string_view val,
                                                 int64_t* min_ts_out,
                                                 int64_t* max_ts_out,
                                                 bool* full_resync_out) noexcept;

  // Encodes `"ttl_dropped_upper:" + [parent_table_id: 4B BE]` and its 9-byte
  // payload `[type_tag: 1B (0=TIMESTAMP, 1=TIMESTAMPTZ, 2=INT8)][upper: 8B LE]`.
  [[nodiscard]] static std::string EncodeTtlDroppedUpperKey(
      uint32_t parent_table_id);
  [[nodiscard]] static std::string EncodeTtlDroppedUpperValue(uint8_t type_tag,
                                                              int64_t upper);
  [[nodiscard]] static bool DecodeTtlDroppedUpperValue(
      std::string_view val, uint8_t* type_tag_out,
      int64_t* upper_out) noexcept;

  // Returns the 1-byte `cf_meta` prefix `"\x03"` and its exclusive upper bound
  // `"\x04"` for full transactional-catalog prefix scans.
  [[nodiscard]] static std::string EncodeMetaPrefix() {
    return std::string(1, static_cast<char>(kMetaPrefix));
  }
  [[nodiscard]] static std::string EncodeMetaPrefixUpperBound() {
    return std::string(1, static_cast<char>(kMetaPrefix + 1u));
  }

  // --- Out-of-Line TOAST Blob Keys (`cf_blob`, `0x04` prefix) --------------

  // Encodes a 17-byte `cf_blob` key:
  // `[0x04][storage_id: 4B BE][col_id: 4B BE][blob_id: 8B BE]`.
  [[nodiscard]] static std::string EncodeBlobKey(uint32_t storage_id,
                                                 uint32_t col_id,
                                                 uint64_t blob_id);

  // Encodes the 5-byte table-scoped `cf_blob` prefix `[0x04][storage_id BE]`
  // used for O(1) `DROP TABLE` and `TRUNCATE` range reclamation.
  [[nodiscard]] static std::string EncodeBlobTablePrefix(uint32_t storage_id);

  // Encodes the 9-byte column-scoped `cf_blob` prefix
  // `[0x04][storage_id BE][col_id BE]` used for O(1) `ALTER TABLE DROP COLUMN`
  // range reclamation and 9-byte prefix-bloom seeks.
  [[nodiscard]] static std::string EncodeBlobColumnPrefix(uint32_t storage_id,
                                                          uint32_t col_id);

  // Returns true iff `key` belongs to the `cf_blob` (`0x04`) keyspace.
  [[nodiscard]] static bool IsBlobKey(std::string_view key) noexcept {
    return !key.empty() && static_cast<uint8_t>(key[0]) == kBlobPrefix;
  }

  // Computes the tightest byte string strictly greater than every key starting
  // with `prefix` (finds the rightmost byte < 0xFF, truncates there, and
  // increments it by 1). Returns an empty string when `prefix` is empty or
  // consists solely of 0xFF bytes (indicating no finite upper bound).
  [[nodiscard]] static std::string PrefixUpperBound(std::string_view prefix);

  // Computes a prefix-free separator key `mid` strictly satisfying
  // `lo < mid < hi` in unsigned lexicographical byte order such that every
  // proper prefix of `mid` is already a proper prefix of either `lo` or `hi`
  // (preserving `TxnIterator`'s `iterate_upper_bound` invariant), or
  // `std::nullopt` when no such separator exists (e.g., `lo >= hi`, empty
  // `hi`, or adjacent keys with integer gap <= 1).
  //
  // When `lo` and `hi` diverge by 1 at `diff_idx` and both share trailing
  // bytes past `diff_idx`, uses multi-byte big-endian unsigned integer
  // averaging over `width = min(4, min(lo.size(), hi.size()) - diff_idx)`
  // bytes (truncated at the first byte where the averaged value differs from
  // its matching bound) so big-endian `INT4`/`INT8` ranges split evenly
  // without skewing to empty tails.
  [[nodiscard]] static std::optional<std::string> ComputeMidpointKey(
      std::string_view lo, std::string_view hi);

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
