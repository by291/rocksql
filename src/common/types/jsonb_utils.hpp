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

struct LogicalType;
class TimeZoneSpec;
class Value;

namespace jsonb {

// Maximum allowed JSONB container nesting depth (protects against stack
// overflow from adversarial deeply nested inputs; reports SQLSTATE `54000`).
inline constexpr size_t kMaxNestingDepth = 256;

// Upper bound on array auto-extension during PostgreSQL 14+ JSONB subscript
// assignment (`SET doc[idx] = val` with `idx >= len`). Rejects adversarial
// giant indices with SQLSTATE `54000` before allocating padding bytes.
inline constexpr size_t kMaxSubscriptArrayExpand = 1'000'000;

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

// Target value category checked by SQL `expr IS [NOT] JSON [VALUE | ARRAY |
// OBJECT | SCALAR]`.
enum class JsonItemType : uint8_t {
  kValue = 0,
  kArray = 1,
  kObject = 2,
  kScalar = 3,
};

// Validates raw UTF-8 text as RFC 8259 JSON matching `item_type` (with
// optional recursive per-object `WITH UNIQUE KEYS` check) without throwing or
// allocating a `JsonbNode` DOM. Returns `false` on malformed JSON, trailing
// tokens, depth > `kMaxNestingDepth`, type mismatch, or duplicate object keys.
[[nodiscard]] bool ValidateJsonText(std::string_view text,
                                    JsonItemType item_type, bool unique_keys);

// Parses raw UTF-8 JSON text via `simdjson` On-Demand with strict PostgreSQL
// JSONB validation (`\u0000` -> `22P05`, depth > `kMaxNestingDepth` -> `54000`,
// malformed JSON/UTF-8/trailing tokens -> `22P02`) directly into RockSQL's
// canonical Binary JSONB buffer. When `check_unique_keys` is true (used by
// SQL/JSON `JSON(... WITH UNIQUE KEYS)`), duplicate keys at any object depth
// are rejected with `DUPLICATE_JSON_OBJECT_KEY_VALUE` (`22030`) instead of
// last-wins deduplication.
[[nodiscard]] Result<std::string> ParseTextToBinary(
    std::string_view text, bool check_unique_keys = false);

// Validates that `bytes` is well-formed UTF-8 with zero embedded NUL (`\0`)
// bytes (for `BYTEA` inputs to `FORMAT JSON`, `JSON(...)`, `IS JSON`, and
// `JSON_SERIALIZE`). Returns `22P05` on embedded NUL and `22021` on malformed
// UTF-8 byte sequences.
[[nodiscard]] Status ValidateUtf8Bytes(std::string_view bytes) noexcept;

// Zero-DOM Binary JSONB object builder from `(key, binary_value_slice)` pairs.
// Sorts keys in canonical PG `(len, lex)` order and verifies nesting depth
// (`<= kMaxNestingDepth`). When `check_unique_keys` is true, duplicate keys
// fail with `DUPLICATE_JSON_OBJECT_KEY_VALUE` (`22030`); otherwise last-wins
// deduplication is applied deterministically.
[[nodiscard]] Result<std::string> BuildBinaryJsonbObject(
    std::span<const std::pair<std::string_view, std::string_view>> entries,
    bool check_unique_keys = false);

// Zero-DOM Binary JSONB array builder from pre-encoded Binary JSONB element
// slices, verifying nesting depth (`<= kMaxNestingDepth`).
[[nodiscard]] Result<std::string> BuildBinaryJsonbArray(
    std::span<const std::string_view> elems);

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
// Zero-Copy Binary Container Inspection Helpers (For Streaming TVFs / Codecs)
// -----------------------------------------------------------------------------

// Returns the element count of a binary `kArray` slice (`22023` on non-array).
[[nodiscard]] Result<uint32_t> BinaryArrayCount(std::string_view bin);

// Extracts element `idx` from a binary `kArray` slice without DOM allocation.
[[nodiscard]] bool BinaryArrayElementAt(std::string_view bin, uint32_t idx,
                                        std::string_view* elem_out) noexcept;

// Returns the entry count of a binary `kObject` slice (`22023` on non-object).
[[nodiscard]] Result<uint32_t> BinaryObjectCount(std::string_view bin);

// Extracts `(key, value)` entry `idx` from a binary `kObject` slice in
// canonical PostgreSQL `(len, lex)` key order without DOM allocation.
[[nodiscard]] bool BinaryObjectEntryAt(std::string_view bin, uint32_t idx,
                                       std::string_view* key_out,
                                       std::string_view* val_out) noexcept;

// -----------------------------------------------------------------------------
// Zero-DOM Binary JSONB Mutation Kernel (`jsonb_patch.cpp`)
// -----------------------------------------------------------------------------

// `null_value_treatment` modes accepted by PostgreSQL `jsonb_set_lax`.
enum class JsonbNullTreatment : uint8_t {
  kUseJsonNull = 0,     // 'use_json_null' (default)
  kRaiseException = 1,  // 'raise_exception' -> SQLSTATE 22004
  kReturnTarget = 2,    // 'return_target'
  kDeleteKey = 3,       // 'delete_key'
};

// One resolved subscript step in a JSONB DML path assignment
// (`UPDATE t SET doc[k1][k2] = val`).
struct JsonbPathStep {
  // Canonical UTF-8 key text (for integer-typed steps, decimal text of
  // `int_val` so it can index into existing objects as a string key).
  std::string key;

  // True iff the SQL subscript expression had static integer type (`INT4` /
  // `INT8`). Used to distinguish `[]` vs `{}` auto-creation when initializing
  // SQL `NULL` targets or missing intermediate containers.
  bool is_int_typed = false;

  // Signed 64-bit integer value when `is_int_typed == true`.
  int64_t int_val = 0;
};

// One subscript assignment item in a batched column update
// (`SET doc[p1] = v1, doc[p2] = v2`).
struct JsonbSubscriptPatch {
  // Non-empty subscript path steps from root to leaf.
  std::vector<JsonbPathStep> path;

  // True iff any subscript expression in `path` evaluated to SQL `NULL`
  // (PostgreSQL 14+ treats such an assignment as a no-op).
  bool has_null_step = false;

  // Replacement binary JSONB slice (ignored when `val_is_sql_null == true`).
  std::string_view new_val_bin;

  // True iff the RHS expression evaluated to SQL `NULL`. Under PostgreSQL 14+
  // `jsonb_subscript_assign`, SQL `NULL` RHS stores JSON `null` (`[0x01]`).
  bool val_is_sql_null = false;
};

// Zero-DOM `jsonb_set(target, path, new_val, create_if_missing)`: rebuilds
// only containers along `path` (`O(depth)`) and bulk-copies untouched sibling
// subtrees. Enforces `kMaxNestingDepth` (`54000`).
[[nodiscard]] Result<std::string> BinaryJsonbSet(
    std::string_view target_bin, std::span<const std::string> path,
    std::string_view new_val_bin, bool create_if_missing);

// Zero-DOM `jsonb_set_lax(target, path, new_val, create_if_missing,
// null_treatment)`. When `new_val_bin` is `std::nullopt` (SQL `NULL`), applies
// `null_treatment` per PostgreSQL 13+ semantics.
[[nodiscard]] Result<std::string> BinaryJsonbSetLax(
    std::string_view target_bin, std::span<const std::string> path,
    std::optional<std::string_view> new_val_bin, bool create_if_missing,
    JsonbNullTreatment null_treatment);

// Zero-DOM `jsonb_insert(target, path, new_val, insert_after)`: inserts a new
// object key (without overwriting existing keys) or splices an array element
// before/after the resolved index. Enforces `kMaxNestingDepth` (`54000`).
[[nodiscard]] Result<std::string> BinaryJsonbInsert(
    std::string_view target_bin, std::span<const std::string> path,
    std::string_view new_val_bin, bool insert_after);

// Zero-DOM `lhs || rhs` (`jsonb_concat`): two-pointer sorted merge for object
// || object, bulk slice concatenation for arrays/scalars.
[[nodiscard]] Result<std::string> BinaryJsonbConcat(std::string_view lhs_bin,
                                                    std::string_view rhs_bin);

// Zero-DOM `target - key`: removes object key or all matching string elements
// from a top-level array.
[[nodiscard]] Result<std::string> BinaryJsonbDeleteKey(
    std::string_view target_bin, std::string_view key);

// Zero-DOM `target - text[]`: removes all listed keys from a top-level object
// or all matching string elements from a top-level array in a single pass.
[[nodiscard]] Result<std::string> BinaryJsonbDeleteKeys(
    std::string_view target_bin, std::span<const std::string_view> keys);

// Zero-DOM `target - idx`: removes element at signed index `idx` from a
// top-level array (`22023` on non-array, unchanged if out of bounds).
[[nodiscard]] Result<std::string> BinaryJsonbDeleteIndex(
    std::string_view target_bin, int64_t idx);

// Zero-DOM `target #- path`: removes key/element at nested `path` if present.
[[nodiscard]] Result<std::string> BinaryJsonbDeletePath(
    std::string_view target_bin, std::span<const std::string> path);

// Zero-DOM batched PostgreSQL 14+ subscript assignment: applies `patches` in
// exact left-to-right semantic order while coalescing sibling edits so each
// affected container is rebuilt at most once.
// Returns `std::nullopt` iff `target_bin` is SQL `NULL` and every patch is a
// no-op (`has_null_step == true`), preserving the column's SQL `NULL`.
[[nodiscard]] Result<std::optional<std::string>> BinaryJsonbSubscriptAssignBatch(
    std::optional<std::string_view> target_bin,
    std::span<const JsonbSubscriptPatch> patches);

// Converts any RockSQL `Value` directly into a canonical Binary JSONB buffer
// (rejects embedded NUL bytes with `22P05`; SQL `NULL` encodes as `[0x01]`).
[[nodiscard]] Result<std::string> ValueToJsonbBinary(
    const Value& val, const TimeZoneSpec* tz = nullptr);

// Converts a Binary JSONB slice directly into a strongly typed RockSQL `Value`
// of `target` type (supporting scalars, `JSONB`, `ARRAY`, `STRUCT`, `VECTOR`).
// Used by `jsonb_to_record(set)`, `jsonb_populate_record(set)`, and Stage 4
// SQL/JSON `RETURNING` conversions.
[[nodiscard]] Result<Value> ConvertJsonbSliceToValue(
    std::string_view bin, const LogicalType& target,
    const TimeZoneSpec* tz = nullptr);

// Verifies that `bin` has nesting depth `<= max_depth`, returning `54000`
// (`PROGRAM_LIMIT_EXCEEDED`) otherwise. Used by `jsonb_agg` / `jsonb_object_agg`
// before wrapping a binary JSONB value inside a new outer container.
[[nodiscard]] Status CheckBinaryJsonbMaxDepth(std::string_view bin,
                                              size_t max_depth);

// Populates a `STRUCT` value from `base_struct` (which may be SQL `NULL`,
// starting all fields as SQL `NULL`) overridden by matching keys in `obj_bin`.
// When `allow_json_null == false` (top-level `jsonb_populate_record`), JSON
// `'null'::jsonb` is rejected with `22023`; when `true` (array elements inside
// `jsonb_populate_recordset`), JSON `null` preserves `base_struct` defaults.
[[nodiscard]] Result<Value> PopulateStructFromJsonb(
    const Value& base_struct, const LogicalType& struct_type,
    std::string_view obj_bin, const TimeZoneSpec* tz = nullptr,
    bool allow_json_null = false);

// -----------------------------------------------------------------------------
// PostgreSQL JSONB Mutating Operators & Builders (Legacy DOM Helpers)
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
