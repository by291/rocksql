#pragma once

// =============================================================================
// common/types/sql_json_convert.hpp — SQL/JSON Input & Output Conversion Kernel
// =============================================================================
//
// Tier-2 pure-types helpers implementing ISO SQL:2023 / PostgreSQL 17-18
// conversion rules shared across `JSON_VALUE`, `JSON_QUERY`, `JSON_OBJECT`,
// `JSON_ARRAY`, `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`, `JSON_OBJECTAGG`,
// `JSON_ARRAYAGG`, and (Stage 4 Part 4B) `JSON_TABLE`:
//   - `CoerceJsonInputToBinary`: normalizes `FORMAT JSON` vs typed SQL inputs
//     into canonical Binary JSONB slices.
//   - `ConvertBinaryJsonbToReturning`: converts Binary JSONB into `JSONB`,
//     `TEXT`, or UTF-8 `BYTEA` outputs.
//   - `ConvertJsonValueResult`: enforces singleton-scalar rules, JSON `null` ->
//     SQL `NULL` mapping, and typed scalar casts with `EMPTY` / `ERROR` routing.
//   - `ConvertJsonQueryResult`: applies `WRAPPER` (`NONE` / `CONDITIONAL` /
//     `UNCONDITIONAL`), preserves JSON `null` as `'null'::jsonb`, handles
//     `KEEP` / `OMIT QUOTES`, and supports `RETURNING` scalar/array/composite.
// =============================================================================

#include <string>
#include <string_view>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

class TimeZoneSpec;

namespace sql_json {

// Result discriminator for a single-row SQL/JSON conversion step (`JSON_VALUE`
// or `JSON_QUERY`), allowing callers to dispatch `ON EMPTY` / `ON ERROR`
// lazily.
enum class SqlJsonStepOutcome : uint8_t {
  VALUE = 0,
  EMPTY = 1,
  ERROR = 2,
};

struct SqlJsonEvalStep {
  SqlJsonStepOutcome outcome = SqlJsonStepOutcome::EMPTY;
  Value value;
  Status error = Status::Ok();

  [[nodiscard]] static SqlJsonEvalStep MakeValue(Value v) noexcept {
    SqlJsonEvalStep s;
    s.outcome = SqlJsonStepOutcome::VALUE;
    s.value = std::move(v);
    return s;
  }

  [[nodiscard]] static SqlJsonEvalStep MakeEmpty() noexcept {
    SqlJsonEvalStep s;
    s.outcome = SqlJsonStepOutcome::EMPTY;
    return s;
  }

  [[nodiscard]] static SqlJsonEvalStep MakeError(Status err) noexcept {
    SqlJsonEvalStep s;
    s.outcome = SqlJsonStepOutcome::ERROR;
    s.error = std::move(err);
    return s;
  }
};

// Normalizes a non-null SQL `Value` into a canonical Binary JSONB buffer:
//   - When `is_context_item` is true (used by `JSON_EXISTS`/`VALUE`/`QUERY`,
//     `JSON(...)`, `JSON_SERIALIZE`): `JSONB` passes through, while `TEXT` /
//     `BYTEA` are UTF-8 validated and parsed as JSON text (enforcing
//     `check_unique_keys` and mapping malformed JSON to `22032`).
//   - When `is_context_item` is false (used by constructors, `PASSING`, and
//     aggregates): `FORMAT JSON` parses `TEXT`/`BYTEA` as raw JSON and passes
//     `JSONB` through; `FORMAT DEFAULT` converts any SQL value via
//     `jsonb::ValueToJsonbBinary(val, tz)`.
[[nodiscard]] Result<std::string> CoerceJsonInputToBinary(
    const Value& val, JsonFormatKind format, bool check_unique_keys,
    bool is_context_item, const TimeZoneSpec* tz);

// Converts a Binary JSONB slice into `JSONB`, `TEXT`, or UTF-8 `BYTEA` for
// `RETURNING` clauses on SQL/JSON constructors, aggregates, and `JSON_SERIALIZE`.
[[nodiscard]] Result<Value> ConvertBinaryJsonbToReturning(
    std::string_view bin, const LogicalType& target);

// Converts a `jsonpath::EvalJsonPathQueryCore` result according to ISO SQL/JSON
// `JSON_VALUE` semantics:
//   - 0 items -> `EMPTY`
//   - >1 items -> `ERROR` (`22034` `MORE_THAN_ONE_SQL_JSON_ITEM`)
//   - object / array -> `ERROR` (`2203F` `SQL_JSON_SCALAR_REQUIRED`)
//   - JSON `null` -> `VALUE(SQL NULL)` (does NOT trigger `ON EMPTY`/`ON ERROR`)
//   - scalar -> typed SQL `Value` (cast failure -> `ERROR`)
[[nodiscard]] SqlJsonEvalStep ConvertJsonValueResult(
    const jsonpath::JsonPathQueryResult& qres, const LogicalType& target_type,
    const TimeZoneSpec* tz);

// Converts a `jsonpath::EvalJsonPathQueryCore` result according to ISO SQL/JSON
// `JSON_QUERY` semantics:
//   - Applies `WRAPPER` (`UNCONDITIONAL`, `CONDITIONAL`, or `NONE`) before
//     evaluating emptiness/multiplicity.
//   - For `RETURNING JSONB`, preserves JSON `null` as `'null'::jsonb`.
//   - For `RETURNING TEXT` / `BYTEA`, honors `KEEP` vs `OMIT QUOTES` on scalar
//     string items.
//   - For `RETURNING` other SQL types (`ARRAY`, `STRUCT`, scalars), delegates
//     to typed JSONB conversion and routes conversion errors to `ERROR`.
[[nodiscard]] SqlJsonEvalStep ConvertJsonQueryResult(
    const jsonpath::JsonPathQueryResult& qres, const LogicalType& target_type,
    JsonWrapperKind wrapper, JsonQuotesKind quotes, const TimeZoneSpec* tz);

// Formats the PostgreSQL 17/18 default `JSON_TABLE` column path
// (`lax $."<escaped_col_name>"`) when a column omits an explicit `PATH` clause.
[[nodiscard]] std::string FormatDefaultJsonTableColumnPath(
    std::string_view col_name);

// Materializes an `EMPTY ARRAY` (`[]`) or `EMPTY OBJECT` (`{}`) fallback value
// coerced to `target_type` (shared by `JSON_QUERY` and `JSON_TABLE` `FORMATTED`
// columns).
[[nodiscard]] Result<Value> MakeEmptyContainerValue(
    JsonBehaviorKind behavior, const LogicalType& target_type,
    const TimeZoneSpec* tz);

}  // namespace sql_json
}  // namespace rocksql
