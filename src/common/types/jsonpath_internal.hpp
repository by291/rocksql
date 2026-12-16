#pragma once

// =============================================================================
// common/types/jsonpath_internal.hpp — Private SQL/JSON Path Arena IR
// =============================================================================
//
// Private to `src/common/types/jsonpath_{parser,eval,gin}.cpp` (enforced by
// `scripts/check_layer_deps.py` Rule 2ac). Defines the flat arena-backed
// `JsonPathNode` representation, precompiled regex/datetime pools, and
// helper utilities shared between the parser, evaluator, and GIN extractor.
// =============================================================================

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "common/base/text_utils.hpp"
#include "common/types/datetime_format.hpp"
#include "common/types/jsonpath.hpp"

namespace rocksql::jsonpath {

constexpr uint32_t kInvalidNodeIdx = std::numeric_limits<uint32_t>::max();

// Maximum total IR nodes permitted in a single compiled SQL/JSON Path (`54000`),
// bounding memory and execution work for pathological chained inputs.
constexpr uint32_t kMaxJsonPathNodes = 16384;

// Every AST/IR operation in PostgreSQL 16/17 SQL/JSON Path.
enum class JsonPathOp : uint8_t {
  // Primaries & Literals
  ROOT = 0,       // `$`
  CURRENT,        // `@`
  VARIABLE,       // `$ident` / `$"quoted"` (string_val = var name)
  LAST,           // `last` (valid only inside array subscript)
  LIT_NULL,       // `null`
  LIT_BOOL,       // `true` / `false` (bool_val)
  LIT_NUMBER,     // canonical decimal string (string_val)
  LIT_STRING,     // unescaped UTF-8 string (string_val)

  // Accessor steps (left = target expr)
  KEY,            // `.key` / `."quoted"` (string_val = key)
  ANY_KEY,        // `.*`
  ANY_ARRAY,      // `[*]`
  INDEX_ARRAY,    // `[sub1, sub2, ...]` (subscripts_begin .. +subscripts_count)
  ANY,            // `.**` or `.**{m to n}` (any_min_level, any_max_level)
  FILTER,         // `? (predicate)` (right = predicate expr)

  // Item methods (left = target expr)
  METHOD_TYPE,      // `.type()`
  METHOD_SIZE,      // `.size()`
  METHOD_DOUBLE,    // `.double()`
  METHOD_CEILING,   // `.ceiling()`
  METHOD_FLOOR,     // `.floor()`
  METHOD_ABS,       // `.abs()`
  METHOD_KEYVALUE,  // `.keyvalue()`
  METHOD_DATETIME,  // `.datetime()` or `.datetime("tmpl")` (aux_idx = tmpl idx or kInvalidNodeIdx)
  METHOD_STRING,    // `.string()`
  METHOD_BIGINT,    // `.bigint()`
  METHOD_INTEGER,   // `.integer()`
  METHOD_NUMBER,    // `.number()`
  METHOD_BOOLEAN,   // `.boolean()`
  METHOD_DECIMAL,   // `.decimal()` or `.decimal(p [, s])` (has_dec_prec/scale, dec_prec, dec_scale)

  // Unary & Binary arithmetic
  PLUS,           // unary `+` (left)
  MINUS,          // unary `-` (left)
  ADD,            // `left + right`
  SUB,            // `left - right`
  MUL,            // `left * right`
  DIV,            // `left / right`
  MOD,            // `left % right`

  // Predicates & 3VL Boolean combinators
  AND,            // `left && right`
  OR,             // `left || right`
  NOT,            // `!left`
  IS_UNKNOWN,     // `(left) is unknown`
  EXISTS,         // `exists(left)`
  EQ,             // `left == right`
  NEQ,            // `left != right` / `<>`
  LT,             // `left < right`
  LTE,            // `left <= right`
  GT,             // `left > right`
  GTE,            // `left >= right`
  STARTS_WITH,    // `left starts with right`
  LIKE_REGEX,     // `left like_regex "pat" [flag "..."]` (aux_idx = regex pool idx)
};

// One subscript entry inside `JsonPathOp::INDEX_ARRAY` (`[from]` or `[from to to]`).
struct JsonPathSubscript {
  uint32_t from_idx = kInvalidNodeIdx;
  uint32_t to_idx = kInvalidNodeIdx;  // `kInvalidNodeIdx` for single index `[from]`
};

// Precompiled `like_regex` entry owned by `CompiledJsonPath::Impl`.
struct CompiledRegexEntry {
  std::string pattern;
  std::string flags_text;
  uint32_t flags_mask = 0;
  text_utils::CompiledPosixRegex regex;
};

// Precompiled `.datetime("template")` entry owned by `CompiledJsonPath::Impl`.
struct CompiledDatetimeEntry {
  std::string template_text;
  datetime_fmt::CompiledDatetimeTemplate compiled;
};

// Flat arena node representing one SQL/JSON Path operation.
struct JsonPathNode {
  JsonPathOp op = JsonPathOp::ROOT;
  uint32_t left = kInvalidNodeIdx;
  uint32_t right = kInvalidNodeIdx;

  // Auxiliary payload (used selectively per `op`).
  std::string string_val;
  bool bool_val = false;
  uint32_t aux_idx = kInvalidNodeIdx;

  // For `INDEX_ARRAY`: slice `[sub_begin, sub_begin + sub_count)` in `Impl::subscripts`.
  uint32_t sub_begin = 0;
  uint32_t sub_count = 0;

  // For `ANY` (`.**{m to n}`): explicit `last` flags avoid colliding with the
  // literal integer `4294967295` (`UINT32_MAX`).
  uint32_t any_min_level = 0;
  uint32_t any_max_level = std::numeric_limits<uint32_t>::max();
  bool any_min_is_last = false;
  bool any_max_is_last = true;

  // For `METHOD_DECIMAL`: optional precision & scale arguments.
  bool has_dec_prec = false;
  bool has_dec_scale = false;
  int32_t dec_prec = 0;
  int32_t dec_scale = 0;
};

struct CompiledJsonPath::Impl {
  bool is_strict = false;
  bool is_predicate_root = false;
  bool uses_datetime = false;
  uint32_t root_idx = kInvalidNodeIdx;

  std::vector<JsonPathNode> nodes;
  std::vector<JsonPathSubscript> subscripts;
  std::vector<CompiledRegexEntry> regexes;
  std::vector<CompiledDatetimeEntry> datetime_templates;
};

[[nodiscard]] inline bool IsPredicateOp(JsonPathOp op) noexcept {
  switch (op) {
    case JsonPathOp::AND:
    case JsonPathOp::OR:
    case JsonPathOp::NOT:
    case JsonPathOp::IS_UNKNOWN:
    case JsonPathOp::EXISTS:
    case JsonPathOp::EQ:
    case JsonPathOp::NEQ:
    case JsonPathOp::LT:
    case JsonPathOp::LTE:
    case JsonPathOp::GT:
    case JsonPathOp::GTE:
    case JsonPathOp::STARTS_WITH:
    case JsonPathOp::LIKE_REGEX:
      return true;
    default:
      return false;
  }
}

}  // namespace rocksql::jsonpath
