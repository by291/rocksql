#pragma once

// =============================================================================
// common/jsonb_utils.hpp — PostgreSQL-Compatible JSONB AST, Codec & Operators
// =============================================================================
//
// Implements strict RFC 8259 parsing, PostgreSQL JSONB canonicalization,
// exact B-tree/MemComparable ordering, and all JSONB operators/functions with
// zero floating-point overflow limits:
//   - Strict RFC 8259 recursive-descent parser (UTF-8 + UTF-16 surrogate pairs,
//     rejects `\u0000` with SQLSTATE `22P05`, enforces max nesting depth 256
//     with SQLSTATE `54000`, handles arbitrarily large/small decimal exponents
//     like `1e500` without `strtod` overflow).
//   - PostgreSQL object canonicalization: duplicate keys keep the last value,
//     and keys are sorted by `(key.size(), memcmp(key))`.
//   - Exact decimal numbers: `1`, `1.0`, `1.00`, and `1e0` compare equal and
//     produce identical MemComparable `KeyCodec` bytes while preserving clean
//     canonical formatting (`jsonb_out`).
//   - Exact PostgreSQL `compareJsonbContainers` hierarchy:
//       `null < string < number < boolean (false < true) < array < object`
//     (with length-first array comparison and pair-count-first object
//     comparison), mirrored identically in `EncodeJsonbAsc` / `DecodeJsonbAsc`
//     / `ScanInvertedJsonbSpan`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/status.hpp"

namespace rocksql {

class Value;

namespace jsonb {

// Maximum allowed JSONB container nesting depth (protects against stack
// overflow from adversarial deeply nested inputs; reports SQLSTATE `54000`).
inline constexpr size_t kMaxNestingDepth = 256;

// Exact canonical decimal number representation used inside `JsonbNode`:
//   - `raw`: display-preserved canonical numeric text (e.g. `"1.0"`, `"-42"`,
//     `"0"` with `-0.0` normalized to `"0"`).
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

// In-memory PostgreSQL JSONB tree node. Object entries are always maintained
// deduplicated and sorted in PostgreSQL key order `(key.size(), key)`.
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

// Parses a decimal literal string into a validated `JsonbNumber`.
[[nodiscard]] Result<JsonbNumber> ParseJsonbNumber(std::string_view raw);

// Compares two `JsonbNumber` values numerically (`-1`, `0`, `+1`).
// Guarantees `1 == 1.0 == 1e0` and `-0.0 == 0`.
[[nodiscard]] int CompareJsonbNumber(const JsonbNumber& a,
                                     const JsonbNumber& b) noexcept;

// Parses raw UTF-8 JSON text per RFC 8259 with PostgreSQL JSONB validation
// (rejects `\u0000` with `22P05`, depth > `kMaxNestingDepth` with `54000`,
// syntax errors with `22P02`) and returns a canonicalized `JsonbNode`.
[[nodiscard]] Result<JsonbNode> ParseJsonb(std::string_view text);

// Serializes a `JsonbNode` into PostgreSQL's canonical `jsonb_out` format
// (spaces after `:` and `,`, keys in PG `(len, lex)` order).
[[nodiscard]] std::string SerializeJsonb(const JsonbNode& node);

// Serializes a `JsonbNode` into 2-space indented pretty-printed JSON text
// matching PostgreSQL's `jsonb_pretty()`.
[[nodiscard]] std::string FormatJsonbPretty(const JsonbNode& node);

// Parses and immediately re-serializes raw JSON text into canonical PG JSONB
// text (used by `Value::ParseFromText(TypeId::JSONB, ...)`).
[[nodiscard]] Result<std::string> CanonicalizeJsonb(std::string_view text);

// Exact PostgreSQL `compareJsonbContainers` total ordering (`-1`, `0`, `+1`).
[[nodiscard]] int CompareJsonbNodes(const JsonbNode& a,
                                    const JsonbNode& b) noexcept;
[[nodiscard]] int CompareJsonbText(std::string_view canonical_a,
                                   std::string_view canonical_b);

// -----------------------------------------------------------------------------
// MemComparable `KeyCodec` Encoding, Decoding & Inverted-DESC Span Scanner
// -----------------------------------------------------------------------------

// Appends the prefix-free MemComparable ascending payload for `canonical_jsonb`
// (caller writes the leading `KeyCodec::kNonNullMarker` byte before calling).
void EncodeJsonbAsc(std::string_view canonical_jsonb, std::string* out);

// Decodes one MemComparable ascending JSONB payload from `*cursor`, advancing
// `*cursor` past the consumed bytes and returning canonical JSONB text.
[[nodiscard]] Result<std::string> DecodeJsonbAsc(std::string_view* cursor);

// Computes the exact byte length of a bitwise-inverted (`DESC`) JSONB payload
// starting at `inverted_payload` (after the inverted nullability marker byte),
// accurately handling double-inverted negative JSONB number chunks.
[[nodiscard]] Result<size_t> ScanInvertedJsonbPayloadSpan(
    std::string_view inverted_payload);

// -----------------------------------------------------------------------------
// PostgreSQL JSONB Operators & Built-In Function Helpers
// -----------------------------------------------------------------------------

// Returns PostgreSQL's `jsonb_typeof` label (`"object"`, `"array"`,
// `"string"`, `"number"`, `"boolean"`, `"null"`).
[[nodiscard]] std::string_view JsonbTypeOf(const JsonbNode& node) noexcept;

// Converts a `JsonbNode` into text for `->>` / `#>>` / `jsonb_extract_path_text`.
// Returns `std::nullopt` for JSON `null` (which maps to SQL `NULL` per PG),
// unquoted string bytes for JSON strings, and canonical JSON text otherwise.
[[nodiscard]] std::optional<std::string> JsonbNodeToText(const JsonbNode& node);

// `jsonb -> text` object field lookup (`nullptr` if not object or missing).
[[nodiscard]] const JsonbNode* JsonbGetField(const JsonbNode& node,
                                             std::string_view key) noexcept;

// `jsonb -> int4` array element lookup supporting negative indices from the
// end (`nullptr` if not array or index out of bounds).
[[nodiscard]] const JsonbNode* JsonbGetIndex(const JsonbNode& node,
                                             int64_t idx) noexcept;

// `jsonb #> path` / `jsonb_extract_path`: traverses `path` elements through
// nested objects (by key) and arrays (by signed integer index).
[[nodiscard]] const JsonbNode* JsonbExtractPath(
    const JsonbNode& node, const std::vector<std::string>& path) noexcept;

// `lhs @> rhs`: exact PostgreSQL JSONB containment (top-level array contains
// primitive scalar, array contains sub-array elementwise, object contains
// subset of key/value pairs recursively; nested array does NOT match scalar).
[[nodiscard]] bool JsonbContains(const JsonbNode& lhs,
                                 const JsonbNode& rhs) noexcept;

// `node ? key`: top-level key existence in object, string element existence in
// array, or exact string match on a top-level JSON string.
[[nodiscard]] bool JsonbExists(const JsonbNode& node,
                               std::string_view key) noexcept;

// `lhs || rhs`: PostgreSQL `jsonb_concat` (object shallow merge, array concat,
// or scalar+array / scalar+scalar array formation).
[[nodiscard]] JsonbNode JsonbConcat(const JsonbNode& lhs, const JsonbNode& rhs);

// `node - key`: removes object key or all matching string elements from array.
[[nodiscard]] JsonbNode JsonbDeleteKey(const JsonbNode& node,
                                       std::string_view key);

// `node - idx`: removes element at signed index `idx` from array (errors
// `22023` if `node` is not an array, or returns unchanged if index out of
// bounds, matching PostgreSQL `jsonb_delete(jsonb, int)`).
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
// `JsonbNode`. Rejects NUL bytes in text with `22P05`.
[[nodiscard]] Result<JsonbNode> ValueToJsonbNode(const Value& val);

}  // namespace jsonb
}  // namespace rocksql
