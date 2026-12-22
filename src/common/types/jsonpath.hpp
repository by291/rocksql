#pragma once

// =============================================================================
// common/types/jsonpath.hpp — SQL/JSON Path Public Engine API
// =============================================================================
//
// Provides the self-contained PostgreSQL 16/17-compatible SQL/JSON Path engine
// in Tier 2 (`src/common/types/`):
//   - `CompiledJsonPath`: immutable arena-backed compiled IR with precompiled
//     RE2 `like_regex` matchers and `.datetime(template)` parsers.
//   - `JsonPathCompileCache`: zero-lock single-slot cache embedded on
//     `ExpressionState` (and `TableFuncState`) so 1M-row scans compile a path
//     once across all chunks.
//   - Stage-4-ready result envelope (`JsonPathOutcome::FOUND / EMPTY / ERROR`)
//     and zero-DOM evaluators (`EvalJsonPathExists`, `EvalJsonPathMatch`,
//     `EvalJsonPathQuery`, `EvalJsonPathQueryArray`, `EvalJsonPathQueryFirst`).
//   - Sound GIN `GinQueryNode` extractor (`ExtractJsonPathGinQueryPlan`) and
//     CBO structural probe extractor (`ExtractJsonPathCboProbes`).
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_gin.hpp"

namespace rocksql {

class TimeZoneSpec;
class Value;

namespace jsonpath {

// Maximum SQL/JSON Path AST nesting depth and runtime recursion depth
// (matching RockSQL's `kMaxNestingDepth = 256` JSONB ceiling).
constexpr uint32_t kMaxJsonPathNestingDepth = 256;

// Default safety cap on total emitted result items per single evaluation
// (guards against pathological `.**` / Cartesian filter expansion).
constexpr uint32_t kDefaultMaxJsonPathResultItems = 1u << 20;

// Immutable compiled SQL/JSON Path program. Internals are encapsulated in
// `jsonpath_internal.hpp` so callers pay zero IR/RE2/template header cost.
class CompiledJsonPath {
 public:
  struct Impl;

  explicit CompiledJsonPath(std::unique_ptr<Impl> impl) noexcept;
  ~CompiledJsonPath();
  CompiledJsonPath(CompiledJsonPath&&) noexcept;
  CompiledJsonPath& operator=(CompiledJsonPath&&) noexcept;
  CompiledJsonPath(const CompiledJsonPath&) = delete;
  CompiledJsonPath& operator=(const CompiledJsonPath&) = delete;

  [[nodiscard]] bool is_strict() const noexcept;
  [[nodiscard]] bool is_predicate_root() const noexcept;
  [[nodiscard]] bool uses_datetime() const noexcept;
  [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

 private:
  std::unique_ptr<Impl> impl_;
};

// Zero-lock 1-slot compiled JSONPath cache embedded inside `ExpressionState`
// (and `TableFunc` execution state) for cross-chunk compiled IR reuse without
// global locks or `thread_local` storage.
struct JsonPathCompileCache {
  std::string cached_src;
  std::shared_ptr<const CompiledJsonPath> compiled;

  [[nodiscard]] Result<std::shared_ptr<const CompiledJsonPath>> GetOrCompile(
      std::string_view path_text);
};

// Parses `raw` SQL/JSON Path text into an immutable `CompiledJsonPath`,
// validating syntax (`42601`), `\u0000` (`22P05`), regex patterns (`2201B`),
// regex flags (`22023`), datetime templates (`22031`), and depth (`54000`).
[[nodiscard]] Result<std::shared_ptr<const CompiledJsonPath>> ParseJsonPath(
    std::string_view raw);

// Formats a compiled SQL/JSON Path into canonical PostgreSQL `jsonpath_out`
// text representation.
[[nodiscard]] std::string FormatCanonicalJsonPath(const CompiledJsonPath& path);

// Parses, validates, and returns the canonical PostgreSQL text representation
// stored on disk and wire for `TypeId::JSONPATH`.
[[nodiscard]] Result<std::string> ParseAndCanonicalizeJsonPath(
    std::string_view raw);

// -----------------------------------------------------------------------------
// Stage-4-Ready Evaluation Protocol & Zero-DOM Evaluators (`jsonpath_eval.cpp`)
// -----------------------------------------------------------------------------

// Distinguishes `FOUND` (>= 1 item) vs `EMPTY` (0 items, no error) vs `ERROR`
// (structural or conversion error) so Stage 4's `ON EMPTY` / `ON ERROR`
// clauses plug directly onto Stage 3's evaluator with zero rework.
enum class JsonPathOutcome : uint8_t {
  FOUND = 0,
  EMPTY = 1,
  ERROR = 2,
};

// Three-valued SQL/JSON boolean result (`TRUE` / `FALSE` / `UNKNOWN`).
enum class JsonPathBool : uint8_t {
  FALSE_VAL = 0,
  TRUE_VAL = 1,
  UNKNOWN = 2,
};

// Options controlling one SQL/JSON Path evaluation.
struct JsonPathEvalOptions {
  // Optional Binary JSONB object supplying `$var` bindings (empty => `{}`).
  std::string_view vars_jsonb;
  // Suppress structural runtime errors per PostgreSQL `silent` flag.
  bool silent = false;
  // Enables session timezone conversions (`*_tz` functions); when false,
  // TZ-dependent datetime comparisons raise `22023`.
  bool use_tz = false;
  const TimeZoneSpec* tz = nullptr;
  // Optional cooperative cancellation callback (keeps Tier 2 decoupled from
  // `common/obs/session_activity.hpp`).
  bool (*is_cancelled)(const void*) noexcept = nullptr;
  const void* cancel_ctx = nullptr;
  uint32_t max_result_items = kDefaultMaxJsonPathResultItems;
  bool stop_after_first = false;
};

// Result envelope produced by `EvalJsonPathQueryCore` for Stage 3 builtins
// and Stage 4 `JSON_VALUE` / `JSON_QUERY` / `JSON_EXISTS` / `JSON_TABLE`.
struct JsonPathQueryResult {
  JsonPathOutcome outcome = JsonPathOutcome::EMPTY;
  // Serialized Binary JSONB slices for each emitted item (zero-DOM copied only
  // when exiting evaluation to SQL callers).
  std::vector<std::string> items_jsonb;
  Status error_status;
};

// Evaluates `jsonb_path_exists[_tz]` / `@?`. Returns SQL NULL (`std::nullopt`)
// only when an error is suppressed in `silent` mode? Note: in PG,
// `jsonb_path_exists` returns `false` on suppressed structural errors and
// returns `std::nullopt` (SQL NULL) when the root predicate is UNKNOWN? No:
// `jsonb_path_exists` returns `true` iff >= 1 item is produced (including a
// boolean `false` item!) and `false` if 0 items (or suppressed error).
[[nodiscard]] Result<bool> EvalJsonPathExists(std::string_view target_jsonb,
                                              const CompiledJsonPath& path,
                                              const JsonPathEvalOptions& opts);

// Evaluates `jsonb_path_match[_tz]` / `@@`. Returns `true`, `false`, or
// `std::nullopt` (SQL NULL when predicate evaluates to `UNKNOWN`, or when
// `silent == true` suppresses a non-singleton/non-boolean `22038` error).
[[nodiscard]] Result<std::optional<bool>> EvalJsonPathMatch(
    std::string_view target_jsonb, const CompiledJsonPath& path,
    const JsonPathEvalOptions& opts);

// Evaluates `jsonb_path_query[_tz]` returning the structured Stage-4-ready
// outcome envelope (`FOUND` / `EMPTY` / `ERROR`).
[[nodiscard]] JsonPathQueryResult EvalJsonPathQueryCore(
    std::string_view target_jsonb, const CompiledJsonPath& path,
    const JsonPathEvalOptions& opts);

// Evaluates `jsonb_path_query_array[_tz]`, packing all emitted items into a
// Binary JSONB array (`[]` when empty).
[[nodiscard]] Result<std::string> EvalJsonPathQueryArray(
    std::string_view target_jsonb, const CompiledJsonPath& path,
    const JsonPathEvalOptions& opts);

// Evaluates `jsonb_path_query_first[_tz]`, returning the first emitted Binary
// JSONB item or `std::nullopt` (SQL NULL) when empty.
[[nodiscard]] Result<std::optional<std::string>> EvalJsonPathQueryFirst(
    std::string_view target_jsonb, const CompiledJsonPath& path,
    const JsonPathEvalOptions& opts);

// -----------------------------------------------------------------------------
// Sound GIN Query & CBO Probe Extraction (`jsonpath_gin.cpp`)
// -----------------------------------------------------------------------------

// Extracts a sound (zero-false-negative) `GinQueryNode` from a SQL/JSON Path
// predicate (`@?`, `@@`, `jsonb_path_exists`, `jsonb_path_match`).
//
// Error-parity contract:
//   - When `silent == false`, any error-capable path (`strict` mode,
//     non-predicate root for `is_match`, or top-level throwing steps) returns
//     `FULL_SCAN_REQUIRED` so `residual_filter` surfaces the exact SQLSTATE on
//     rows that GIN would otherwise prune.
//   - When `silent == true` (`@?`, `@@`, or `silent => true`), both `lax` and
//     `strict` paths push down cleanly.
//   - `vars_jsonb`: optional non-null Binary JSONB object (pass `std::nullopt`
//     when `vars` is dynamic/unknown at static planning time, or empty `{}`).
[[nodiscard]] jsonb::GinQueryNode ExtractJsonPathGinQueryPlan(
    GinOpClassKind opclass, bool is_match, const CompiledJsonPath& path,
    std::optional<std::string_view> vars_jsonb, bool silent);

// Convenience overload parsing `path_text` on the fly (returns
// `FULL_SCAN_REQUIRED` on syntax errors so `residual_filter` raises `42601`).
[[nodiscard]] jsonb::GinQueryNode ExtractJsonPathGinQueryPlan(
    GinOpClassKind opclass, bool is_match, std::string_view path_text,
    std::optional<std::string_view> vars_jsonb, bool silent);

// Compact CBO probe tree mirroring `CompiledJsonPath`'s `AND`/`OR` structure
// for `JsonbColumnStats` selectivity estimation in `selectivity_jsonb.cpp`.
enum class JsonPathCboProbeKind : uint8_t {
  UNKNOWN = 0,         // Fall back to default selectivity
  PATH_LEAF_HASH = 1,  // Probe `JsonbColumnStats::top_path_vals`
  TOP_KEY = 2,         // Probe `JsonbColumnStats::top_keys`
  RANGE_ON_KEY = 3,    // Path presence * range factor (`0.25`)
  REGEX_ON_KEY = 4,    // Path presence * regex/prefix factor (`0.10`)
  AND = 5,
  OR = 6,
};

struct JsonPathCboProbeNode {
  JsonPathCboProbeKind kind = JsonPathCboProbeKind::UNKNOWN;
  uint64_t path_leaf_hash = 0;
  std::string top_key;
  std::vector<JsonPathCboProbeNode> children;
};

[[nodiscard]] JsonPathCboProbeNode ExtractJsonPathCboProbes(
    bool is_match, const CompiledJsonPath& path,
    std::optional<std::string_view> vars_jsonb);

}  // namespace jsonpath
}  // namespace rocksql
