#pragma once

// =============================================================================
// common/types/jsonb_utils.hpp — PostgreSQL-Compatible Binary JSONB Codec & Operators
// =============================================================================
//
// Implements RockSQL's canonical self-contained Binary JSONB representation,
// `simdjson` On-Demand RFC 8259 ingestion, zero-DOM read/query/compare
// operators, exact B-tree/MemComparable ordering, and mutating builders:
//
//   Binary JSONB Layout (every root value & nested slice is self-contained):
//     Tag values are ordered strictly in PostgreSQL `compareJsonbContainers`
//     type-rank order (`null < string < number < false < true < array < object`):
//       - `0x01` (`kNull`):      `[0x01]`
//       - `0x02` (`kString`):    `[0x02][len: u32 LE][utf8_bytes: len]`
//       - `0x03` (`kNumber`):    `[0x03][flags: u8][exp10: i32 LE]
//                                 [sig_len: u32 LE][sig_digits]
//                                 ([raw_len: u32 LE][raw_text] unless bit1 set)`
//       - `0x04` (`kBoolFalse`): `[0x04]`
//       - `0x05` (`kBoolTrue`):  `[0x05]`
//       - `0x06` (`kArray`):     `[0x06][count: u32 LE]
//                                 [end_offsets: count * u32 LE][elem_0 ...]`
//       - `0x07` (`kObject`):    `[0x07][count: u32 LE]
//                                 [key_end_offsets: count * u32 LE]
//                                 [val_end_offsets: count * u32 LE]
//                                 [key_0 ...][val_0 ...]`
//                                 (keys deduplicated last-wins & sorted by
//                                  PostgreSQL `(key.size(), memcmp(key))`)
//
//   PostgreSQL Parity Guarantees:
//     - Rejects `\u0000` in keys and strings with SQLSTATE `22P05`.
//     - Enforces `kMaxNestingDepth = 256` with SQLSTATE `54000`.
//     - Rejects malformed JSON / invalid UTF-8 / trailing tokens with `22P02`.
//     - Preserves arbitrary-precision decimal numbers (e.g. `1e500`) and
//       canonical numeric equality (`1 == 1.0 == 1.00 == 1e0`, `-0.0 == 0`).
//     - Read-only operators (`->`, `->>`, `#>`, `#>>`, `?`, `?|`, `?&`, `@>`,
//       `<@`, `jsonb_typeof`, `jsonb_array_length`, `CompareBinary`,
//       `EncodeJsonbAsc`) inspect binary slices directly with zero DOM
//       allocation (`O(log N)` object binary search, `O(1)` array indexing).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql {

class TimeZoneSpec;
class Value;

namespace jsonb {

// Maximum allowed JSONB container nesting depth (protects against stack
// overflow from adversarial deeply nested inputs; reports SQLSTATE `54000`).
inline constexpr size_t kMaxNestingDepth = 256;

// Leading tag byte of every self-contained Binary JSONB slice, ordered to
// match PostgreSQL `compareJsonbContainers` rank (`null < string < number <
// false < true < array < object`).
enum class BinaryTag : uint8_t {
  kNull = 0x01,
  kString = 0x02,
  kNumber = 0x03,
  kBoolFalse = 0x04,
  kBoolTrue = 0x05,
  kArray = 0x06,
  kObject = 0x07,
};

// Exact canonical decimal number representation used inside `JsonbNode`:
//   - `raw`: display-preserved canonical numeric text (e.g. `"1.0"`, `"-42"`,
//     `"0"` with `-0` normalized to `"0"`).
//   - `neg`: true iff strictly negative (`raw` non-zero and starts with `'-'`).
//   - `exp10`: base-10 exponent of the most significant digit (`123.45` ->
//     `sig_digits = "12345"`, `exp10 = 2`; `0.005` -> `sig_digits = "5"`,
//     `exp10 = -3`; `0` -> `sig_digits = ""`, `exp10 = 0`).
//   - `sig_digits`: non-empty significant decimal digits with leading AND
//     trailing zeros stripped (`""` iff value is numerically zero).
struct JsonbNumber {
  std::string raw = "0";
  bool neg = false;
  int32_t exp10 = 0;
  std::string sig_digits;
};

// Discriminator for `JsonbNode` matching PostgreSQL's `compareJsonbContainers`
// type-rank ordering (`NULL_VAL < STRING < NUMBER < BOOL < ARRAY < OBJECT`).
enum class JsonbKind : uint8_t {
  NULL_VAL = 1,
  STRING = 2,
  NUMBER = 3,
  BOOL = 4,
  ARRAY = 5,
  OBJECT = 6,
};

// In-memory PostgreSQL JSONB tree node used for structural mutations
// (`jsonb_set`, `jsonb_strip_nulls`, `||`, `-`, `#-`) and `to_jsonb` builders.
// Object entries are always maintained deduplicated and sorted in PostgreSQL
// key order `(key.size(), key)`.
struct JsonbNode {
  using ObjectEntry = std::pair<std::string, JsonbNode>;

  JsonbKind kind = JsonbKind::NULL_VAL;
  bool bool_val = false;
  std::string str_val;
  JsonbNumber num_val;
  std::vector<JsonbNode> array_elems;
  std::vector<ObjectEntry> object_entries;

  [[nodiscard]] static JsonbNode MakeNull();
  [[nodiscard]] static JsonbNode MakeBool(bool v);
  [[nodiscard]] static JsonbNode MakeString(std::string s);
  [[nodiscard]] static JsonbNode MakeNumber(JsonbNumber n);
  [[nodiscard]] static JsonbNode MakeArray(std::vector<JsonbNode> elems);
  [[nodiscard]] static JsonbNode MakeObject(std::vector<ObjectEntry> entries);
};

// PostgreSQL JSONB object key comparator: shorter keys first, then unsigned
// byte lexicographical order.
[[nodiscard]] bool PgJsonbKeyLess(std::string_view a,
                                  std::string_view b) noexcept;

// Parses a strict RFC 8259 decimal literal string into a validated
// `JsonbNumber`.
[[nodiscard]] Result<JsonbNumber> ParseJsonbNumber(std::string_view raw);

// -----------------------------------------------------------------------------
// Ingestion (`simdjson` On-Demand), Binary Encoding & PG Text Formatting
// -----------------------------------------------------------------------------

// Parses raw UTF-8 JSON text via `simdjson` On-Demand with strict PostgreSQL
// JSONB validation (`\u0000` -> `22P05`, depth > `kMaxNestingDepth` -> `54000`,
// malformed JSON/UTF-8/trailing tokens -> `22P02`) directly into RockSQL's
// canonical Binary JSONB buffer.
[[nodiscard]] Result<std::string> ParseTextToBinary(std::string_view text);

// Formats a Binary JSONB slice directly into PostgreSQL's canonical `jsonb_out`
// text representation (spaces after `:` and `,`, keys in PG `(len, lex)` order)
// without allocating an intermediate `JsonbNode` DOM.
[[nodiscard]] std::string FormatBinaryToText(std::string_view bin);

// Formats a Binary JSONB slice directly into 4-space indented pretty-printed
// JSON text matching PostgreSQL's `jsonb_pretty()` without DOM allocation.
[[nodiscard]] std::string FormatBinaryPretty(std::string_view bin);

// Encodes a `JsonbNode` tree into RockSQL's self-contained Binary JSONB format.
[[nodiscard]] std::string EncodeNodeToBinary(const JsonbNode& node);

// Decodes a Binary JSONB slice into a mutable `JsonbNode` tree (used by
// mutating operators such as `jsonb_set`, `||`, `-`, `#-`, `jsonb_strip_nulls`).
[[nodiscard]] Result<JsonbNode> DecodeBinaryToNode(std::string_view bin);

// -----------------------------------------------------------------------------
// Zero-DOM Read-Only Binary JSONB Operators
// -----------------------------------------------------------------------------

// O(1) `jsonb_typeof` directly from the leading `BinaryTag` byte.
[[nodiscard]] std::string_view BinaryTypeOf(std::string_view bin) noexcept;

// O(1) `jsonb_array_length` directly from the binary array header.
// Returns `INVALID_PARAMETER_VALUE` (`22023`) for non-array values.
[[nodiscard]] Result<int32_t> BinaryArrayLength(std::string_view bin);

// O(log N) `jsonb -> text` field lookup on a binary `kObject` slice, returning
// the exact self-contained binary sub-slice (`std::nullopt` if missing or not
// an object).
[[nodiscard]] std::optional<std::string_view> BinaryGetField(
    std::string_view bin, std::string_view key) noexcept;

// O(1) `jsonb -> int4` array element lookup supporting negative indices from
// the end (`std::nullopt` if out of bounds or not an array).
[[nodiscard]] std::optional<std::string_view> BinaryGetIndex(
    std::string_view bin, int64_t idx) noexcept;

// Zero-allocation `jsonb #> path` / `jsonb_extract_path` directly across
// binary `kObject` and `kArray` slices.
[[nodiscard]] std::optional<std::string_view> BinaryExtractPath(
    std::string_view bin, std::span<const std::string> path) noexcept;

// Converts a Binary JSONB slice into text for `->>` / `#>>` /
// `jsonb_extract_path_text`: `std::nullopt` for `kNull` (SQL `NULL`), unquoted
// UTF-8 string bytes for `kString`, and `FormatBinaryToText(bin)` otherwise.
[[nodiscard]] std::optional<std::string> BinaryToText(std::string_view bin);

// Zero-DOM `jsonb ? key`: O(log N) lookup on object, string-element scan on
// top-level array, or exact string match on a top-level string.
[[nodiscard]] bool BinaryExists(std::string_view bin,
                                std::string_view key) noexcept;

// Zero-DOM `lhs @> rhs`: exact PostgreSQL JSONB containment directly on binary
// slices.
[[nodiscard]] bool BinaryContains(std::string_view lhs,
                                  std::string_view rhs) noexcept;

// Zero-DOM exact PostgreSQL `compareJsonbContainers` total ordering (`-1`, `0`,
// `+1`) directly on Binary JSONB slices.
[[nodiscard]] int CompareBinary(std::string_view a,
                                std::string_view b) noexcept;

// Zero-DOM scalar extractors for `Value::CastTo` (`jsonb::boolean`,
// `jsonb::int4/int8/float8/numeric`).
[[nodiscard]] std::optional<bool> BinaryReadScalarBool(
    std::string_view bin) noexcept;
[[nodiscard]] std::optional<std::string_view> BinaryReadScalarNumberRaw(
    std::string_view bin) noexcept;

// -----------------------------------------------------------------------------
// MemComparable `KeyCodec` Encoding, Decoding & Inverted-DESC Span Scanner
// -----------------------------------------------------------------------------

// Appends the prefix-free MemComparable ascending payload directly from
// `binary_jsonb` (caller writes the leading `KeyCodec::kNonNullMarker` byte).
void EncodeJsonbAsc(std::string_view binary_jsonb, std::string* out);

// Decodes one MemComparable ascending JSONB payload from `*cursor`, advancing
// `*cursor` past the consumed bytes and returning a Binary JSONB buffer.
[[nodiscard]] Result<std::string> DecodeJsonbAsc(std::string_view* cursor);

// Computes the exact byte length of a bitwise-inverted (`DESC`) JSONB payload
// starting at `inverted_payload` (after the inverted nullability marker byte),
// accurately handling double-inverted negative JSONB number chunks.
[[nodiscard]] Result<size_t> ScanInvertedJsonbPayloadSpan(
    std::string_view inverted_payload);

// -----------------------------------------------------------------------------
// PostgreSQL JSONB Mutating Operators & Builders
// -----------------------------------------------------------------------------

// `lhs || rhs`: PostgreSQL `jsonb_concat` (object shallow merge, array concat,
// or scalar+array / scalar+scalar array formation).
[[nodiscard]] JsonbNode JsonbConcat(const JsonbNode& lhs, const JsonbNode& rhs);

// `node - key`: removes object key or all matching string elements from array.
[[nodiscard]] JsonbNode JsonbDeleteKey(const JsonbNode& node,
                                       std::string_view key);

// `node - idx`: removes element at signed index `idx` from array (errors
// `22023` if `node` is not an array, or returns unchanged if out of bounds).
[[nodiscard]] Result<JsonbNode> JsonbDeleteIndex(const JsonbNode& node,
                                                 int64_t idx);

// `node #- path`: removes key/element at nested path if present.
[[nodiscard]] JsonbNode JsonbDeletePath(const JsonbNode& node,
                                        const std::vector<std::string>& path);

// `jsonb_set(target, path, new_val, create_if_missing)`: replaces or inserts
// `new_val` at `path` matching PostgreSQL semantics.
[[nodiscard]] JsonbNode JsonbSet(const JsonbNode& target,
                                 const std::vector<std::string>& path,
                                 const JsonbNode& new_val,
                                 bool create_if_missing);

// `jsonb_strip_nulls(node)`: recursively removes all object fields whose value
// is JSON `null` (preserving `null` elements inside arrays per PG).
[[nodiscard]] JsonbNode JsonbStripNulls(const JsonbNode& node);

// Converts any RockSQL `Value` (must be non-NULL for `to_jsonb`, or NULL ->
// JSON `null` inside `jsonb_build_object` / `jsonb_build_array`) into a
// `JsonbNode`. Rejects NUL bytes in text with `22P05`. When `tz` is non-null,
// `TIMESTAMPTZ` values format in that timezone; otherwise UTC is used.
[[nodiscard]] Result<JsonbNode> ValueToJsonbNode(
    const Value& val, const TimeZoneSpec* tz = nullptr);

// Appends an RFC 8259 double-quoted, JSON-escaped string (`"..."`) to `*out`.
void AppendJsonEscapedString(std::string_view s, std::string* out);

// Appends a compact RFC 8259 JSON representation of `val` to `*out` (preserving
// exact field order for `STRUCT`, emitting JSON numbers for `INT4`/`INT8`/
// `FLOAT8`/`NUMERIC`, float arrays for `VECTOR`, and escaped JSON strings for
// temporal/UUID/BYTEA/TEXT). Used by `COPY ... TO ... (FORMAT jsonl)`.
[[nodiscard]] Status AppendCompactJsonValue(const Value& val,
                                            const TimeZoneSpec* tz,
                                            std::string* out);

}  // namespace jsonb
}  // namespace rocksql
