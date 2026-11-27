#pragma once

// =============================================================================
// execution/expression_executor.hpp — Vectorized BoundExpr Evaluation Engine
// =============================================================================
//
// Evaluates bound SQL expression trees (`BoundExpr`) over columnar `DataChunk`
// batches into an output `Vector` (`Evaluate`) or a filtered `SelectionVector`
// (`Select`), matching PostgreSQL and Planner constant-folding semantics:
//   - Three-valued SQL logic (`AND`, `OR`, `NOT`, n-ary `BoundBoolExpr::args`)
//   - Lazy active-row slicing for `AND` (`FALSE` short-circuits) & `OR` (`TRUE`)
//   - Checked integer & float arithmetic (`22003` overflow, `22012` div-by-zero)
//   - PostgreSQL `FLOAT8` comparison ordering (`-Inf < finite < +Inf < NaN`,
//     `-0.0 == +0.0`, `NaN == NaN`) and UTF-8 binary comparison for `TEXT`
//   - Nullability predicates (`IS NULL`, `IS NOT NULL`) and `Value::CastTo`
// =============================================================================

#include <cstddef>

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/vector.hpp"

namespace rocksql {

class ExpressionExecutor {
 public:
  // Evaluates `expr` across all `chunk.size()` rows into `out`.
  // Handles `FLAT`, `CONSTANT`, and `DICTIONARY` input vectors uniformly, and
  // resolves `BoundParamExpr` nodes from `ctx->params` when supplied.
  [[nodiscard]] static Status Evaluate(const BoundExpr& expr,
                                       const DataChunk& chunk,
                                       Vector* out,
                                       const ExecContext* ctx = nullptr);

  // Evaluates boolean (or `SQL_NULL`) `predicate` across `chunk` and populates
  // `sel->indices` with the logical indices `[0 .. chunk.size() - 1]` of rows
  // that are valid (non-NULL) AND `true`. Returns the number of matched rows.
  [[nodiscard]] static Result<size_t> Select(const BoundExpr& predicate,
                                             const DataChunk& chunk,
                                             SelectionVector* sel,
                                             const ExecContext* ctx = nullptr);
};

}  // namespace rocksql
