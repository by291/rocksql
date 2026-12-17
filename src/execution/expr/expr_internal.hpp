#pragma once

// =============================================================================
// execution/expr/expr_internal.hpp — Private Expression Executor Helpers
// =============================================================================
//
// Declares internal scalar helpers and cross-translation-unit entry points
// shared strictly among the expression evaluation files in `src/execution/`:
//   - `expression_executor.cpp`      (state init, DAG CSE, fused `Select`,
//                                     and public `ExpressionExecutor` API)
//   - `expr/expr_scalar_helpers.cpp` (row-level scalar arithmetic, distinct,
//                                     and unary helpers)
//   - `expr/expr_eval_nodes.cpp`     (per-node stateful expression evaluators)
//   - `expr/vector_kernels.hpp`      (SIMD-friendly templated unary/binary/
//                                     distinct & fused selection kernels)
//   - `expr/vector_cast.cpp`         (unboxed vectorized `CAST` engine)
//   - `expr/numeric_ops.cpp`         (128-bit/256-bit fixed-point `NUMERIC` ops)
//   - `expr/subquery_executor.cpp`   (`PhysicalOuterColRefExpr` and
//                                     `PhysicalSubqueryExpr` execution/caching)
//
// Visibility Invariant:
//   Strictly private to `src/execution/expression_executor.cpp` and
//   `src/execution/expr/*` (enforced by `scripts/check_layer_deps.py` Rule 2ac).
//   External consumers depend solely on `execution/expression_executor.hpp`.
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {

// Mutable per-worker evaluation state mirroring one `PhysicalExpr` node.
// Pre-allocates reusable intermediate `Vector`s, control-flow `SelectionVector`
// and `DataChunk` scratch, `UnifiedVectorFormat` unpack slots, and lazy 1-slot
// `CompiledLikePattern` / Google `RE2` (`CompiledPosixRegex`) pattern caches.
struct ExpressionState {
  const PhysicalExpr* expr = nullptr;
  // Non-negative index into `CsePlan::slots` when this node references a shared
  // common subexpression slot (`-1` for normal inline evaluation).
  int32_t cse_slot_id = -1;
  std::vector<std::unique_ptr<ExpressionState>> children;
  std::vector<Vector> child_vecs;
  std::optional<Vector> const_scratch;

  // Reusable layout-unification views (`<= 1024` rows allocate zero memory).
  UnifiedVectorFormat left_fmt;
  UnifiedVectorFormat right_fmt;

  // Reusable control-flow scratch for `BOOL`, `CASE`, and `COALESCE`.
  // Always cleared via RAII `DataChunk::Clear()` before returning so shallow
  // column references never pin upstream `VectorBuffer`s across chunks.
  SelectionVector active_sel;
  SelectionVector match_sel;
  std::vector<uint32_t> next_active;
  std::vector<uint32_t> matched_orig;
  DataChunk working_chunk;
  DataChunk match_chunk;

  // Reusable boolean predicate buffer owned by root states for `Select()`.
  std::optional<Vector> select_pred_vec;

  // Lazy NULL-safe 1-slot pattern caches for `LIKE`/`ILIKE` and POSIX regex.
  bool has_like_cache = false;
  bool like_cache_icase = false;
  std::string like_cache_pat;
  text_utils::CompiledLikePattern compiled_like;

  bool has_regex_cache = false;
  bool regex_cache_icase = false;
  std::string regex_cache_pat;
  text_utils::CompiledPosixRegex compiled_regex;

  // Zero-lock per-expression compiled SQL/JSON Path cache (reused across rows
  // for `@?`, `@@`, and all `jsonb_path_*` scalar functions).
  jsonpath::JsonPathCompileCache jsonpath_cache;

  // Zero-lock 2-slot per-expression prepared GEOS geometry cache (reused
  // across rows and chunks for spatial predicates and distance functions).
  geometry_geos::PreparedGeometryCache prepared_geom_cache;
};

// Materialized common subexpression slot owned by `CsePlan` (opaque pimpl).
struct CseSlot {
  const PhysicalExpr* expr = nullptr;
  std::unique_ptr<ExpressionState> state;
  Vector value{LogicalType{TypeId::INVALID}, 0u};
  uint64_t eval_epoch = 0;
  bool borrowed_from_input = false;
};

// Opaque per-`ExpressionExecutor` DAG CSE plan shared across all registered
// expressions in one epoch-scoped batch.
struct CsePlan {
  std::vector<CseSlot> slots;
  uint64_t current_epoch = 0;
  const DataChunk* batch_chunk = nullptr;
};

namespace expr_detail {

// -----------------------------------------------------------------------------
// Inline Comparison & Constant Vector Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr bool IsComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return true;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
      return false;
  }
  return false;
}

[[nodiscard]] constexpr bool IsDistinctOp(BinaryOp op) noexcept {
  return op == BinaryOp::IS_DISTINCT_FROM ||
         op == BinaryOp::IS_NOT_DISTINCT_FROM;
}

template <typename T>
[[nodiscard]] bool ApplyComparison(BinaryOp op, const T& lhs,
                                   const T& rhs) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return lhs == rhs;
    case BinaryOp::NEQ:
      return lhs != rhs;
    case BinaryOp::LT:
      return lhs < rhs;
    case BinaryOp::LTE:
      return lhs <= rhs;
    case BinaryOp::GT:
      return lhs > rhs;
    case BinaryOp::GTE:
      return lhs >= rhs;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
      return false;
  }
  return false;
}

[[nodiscard]] inline bool ApplyFloat8Comparison(BinaryOp op, double lhs,
                                                double rhs) noexcept {
  const int cmp = CompareFloat8Pg(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
      return false;
  }
  return false;
}

// Broadcasts a scalar `Value` into `out`, preserving `out->type()` when `val`
// is an untyped SQL NULL (`SQL_NULL`) inside a typed expression context.
inline void SetConstantPreservingType(Vector* out, const Value& val) {
  if (val.IsNull()) {
    if (out->type().id != TypeId::SQL_NULL) {
      out->SetConstant(Value::Null(out->type()));
    } else {
      out->SetConstant(Value::Null());
    }
    return;
  }
  out->SetConstant(val);
}

// -----------------------------------------------------------------------------
// Fixed-Point NUMERIC Arithmetic (`src/execution/expr/numeric_ops.cpp`)
// -----------------------------------------------------------------------------

// Evaluates exact fixed-point `NUMERIC(p, s)` arithmetic (`+`, `-`, `*`, `/`,
// `%`) or comparison on non-NULL operands `l` and `r`, enforcing PostgreSQL
// overflow (`22003`) and division-by-zero (`22012`) semantics.
[[nodiscard]] Status EvalNumericBinaryOp(BinaryOp op, LogicalType lhs_type,
                                         LogicalType rhs_type,
                                         LogicalType out_type, Int128 l,
                                         Int128 r, bool* out_bool,
                                         Int128* out_num);

// Evaluates a batch of `NUMERIC(p, s)` binary arithmetic or comparison
// operations across `count` rows, hoisting `NormalizeNumericSpec` and layout
// dispatch outside the loop while preserving full `(precision, scale)`
// enforcement and NULL-before-error semantics.
[[nodiscard]] Status EvalNumericBinaryBatch(
    BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count,
    UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, Vector* out);

// Evaluates a `NUMERIC(p, s)` comparison predicate directly into `sel`,
// appending every logical row index `i in [0, count)` where both operands are
// non-NULL and `lhs <op> rhs` is true.
[[nodiscard]] Status SelectNumericComparisonBatch(
    BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count,
    UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt,
    SelectionVector* sel);

// -----------------------------------------------------------------------------
// Correlated Outer References & Subqueries (`src/execution/expr/subquery_executor.cpp`)
// -----------------------------------------------------------------------------

// Resolves a `PhysicalOuterColRefExpr` against `ctx->state.outer_rows`, rescaling
// `NUMERIC` modifiers if needed and broadcasting the outer scalar value.
[[nodiscard]] Status EvalOuterColumnRef(const PhysicalOuterColRefExpr& outer,
                                        const DataChunk& chunk, Vector* out,
                                        const ExecContext* ctx);

// Evaluates `EXISTS`, `IN_SUBQUERY`, `SCALAR`, and `ARRAY` subqueries using
// statement-cached compiled plans and uncorrelated result caching when safe.
// When `pre_eval_test_vec` is non-null, reuses the caller's stateful evaluation
// of `sub.test_expr` instead of allocating and evaluating a transient `Vector`.
[[nodiscard]] Status EvalSubquery(const PhysicalSubqueryExpr& sub,
                                  const DataChunk& chunk, Vector* out,
                                  const ExecContext* ctx,
                                  const Vector* pre_eval_test_vec = nullptr);

// -----------------------------------------------------------------------------
// Vectorized Unboxed `CAST` Engine (`src/execution/expr/vector_cast.cpp`)
// -----------------------------------------------------------------------------

// Evaluates `CAST(src AS target)` across `count` rows without per-row `Value`
// boxing for all hot scalar type pairs (numeric widenings/narrowings, `NUMERIC`
// rescaling/rounding, timezone-hoisted temporal casts, scalar `-> TEXT`, and
// `TEXT ->` scalar parsing), normalizing unparameterized `NUMERIC(0, 0)` to
// `NUMERIC(18, 6)` and delegating cold/composite casts to `Value::CastTo`.
[[nodiscard]] Status EvalCastVectorized(const Vector& src, LogicalType target,
                                        size_t count, UnifiedVectorFormat* fmt,
                                        Vector* out,
                                        const TimeZoneSpec* tz = nullptr);

// -----------------------------------------------------------------------------
// Shared Stateful Guard & Predicate Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] inline bool IsRegexBinaryOp(BinaryOp op) noexcept {
  return op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
         op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH;
}

// Ensures `state->const_scratch` is ready as a 1-row flat buffer of `type`.
inline Vector& GetConstScratch(ExpressionState* state,
                               const LogicalType& type) {
  if (!state->const_scratch.has_value() ||
      state->const_scratch->type() != type) {
    state->const_scratch.emplace(type, 1);
  } else {
    state->const_scratch->Reset(1);
  }
  return *state->const_scratch;
}

// RAII guard releasing shared-reference `VectorBuffer` aliases on
// `state->child_vecs` on exit so `COLUMN_REF` / identity `CAST` children never
// pin upstream `DataChunk` buffers across batches.
struct ChildVecReleaseGuard {
  std::vector<Vector>* vecs = nullptr;
  ~ChildVecReleaseGuard() noexcept {
    if (vecs == nullptr) {
      return;
    }
    for (Vector& v : *vecs) {
      v.ReleaseSharedRef();
    }
  }
};

// RAII guard clearing `working_chunk` and `match_chunk` on every return path
// (including errors) so shallow column slices never pin upstream chunk buffers.
struct WorkingChunkClearGuard {
  ExpressionState* state = nullptr;
  ~WorkingChunkClearGuard() noexcept {
    if (state != nullptr) {
      state->working_chunk.Clear();
      state->match_chunk.Clear();
    }
  }
};

// -----------------------------------------------------------------------------
// Row-Level Scalar Helpers (`src/execution/expr/expr_scalar_helpers.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] bool NeedsRecursiveNumericRescale(
    const LogicalType& src, const LogicalType& dst) noexcept;

[[nodiscard]] Status EvalBinaryNonNullRow(BinaryOp op, const Vector& left_vec,
                                          const Vector& right_vec,
                                          size_t row_idx, Vector* out,
                                          size_t out_idx,
                                          const TimeZoneSpec* tz);

[[nodiscard]] Status EvalDistinctRow(bool want_distinct, const Vector& left_vec,
                                     const Vector& right_vec, size_t row_idx,
                                     bool* out_bool);

[[nodiscard]] Status EvalUnaryRow(UnaryOp op, const LogicalType& return_type,
                                  const Vector& arg_vec, size_t in_idx,
                                  Vector* dst, size_t out_idx);

// -----------------------------------------------------------------------------
// Per-Node Core Evaluators (`src/execution/expr/expr_eval_nodes.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] Status EvaluateNode(const PhysicalExpr& expr,
                                  ExpressionState* state,
                                  const DataChunk& chunk, Vector* out,
                                  const ExecContext* ctx,
                                  CsePlan* cse = nullptr);

[[nodiscard]] Status EvalBinary(const PhysicalBinaryExpr& bin,
                                ExpressionState* state, const DataChunk& chunk,
                                Vector* out, const ExecContext* ctx,
                                CsePlan* cse);

[[nodiscard]] Status EvalBool(const PhysicalBoolExpr& bool_expr,
                              ExpressionState* state, const DataChunk& chunk,
                              Vector* out, const ExecContext* ctx);

[[nodiscard]] Status EvalJsonExpr(const PhysicalJsonExpr& json_expr,
                                  ExpressionState* state,
                                  const DataChunk& chunk, Vector* out,
                                  const ExecContext* ctx);

}  // namespace expr_detail
}  // namespace rocksql
