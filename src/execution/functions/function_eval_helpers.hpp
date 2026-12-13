#pragma once

// =============================================================================
// execution/functions/function_eval_helpers.hpp — Shared Vectorized Eval Helpers
// =============================================================================
//
// Execution-side compile-time vectorized loop driver (`RunScalarRowLoop`) that
// preserves `VectorType::CONSTANT` folding with zero per-row virtual dispatch,
// plus shared row evaluators for constant metadata and NULL stubs.
//
// Layer Isolation:
//   - Strictly FREE of `binder/` and `parser/` headers.
// =============================================================================

#include <cstddef>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/vector/vector.hpp"
#include "function/function_context.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {

// Compiles a flat, direct chunk loop for `RowFn` so `ScalarFunction::eval` is
// dispatched once per expression node while `RowFn` inlines cleanly inside the
// hot loop. When `all_const` is true, evaluates row 0 once and broadcasts a
// `VectorType::CONSTANT` output vector.
template <auto RowFn>
Status RunScalarRowLoop(LogicalType return_type,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const FunctionContext* ctx) {
  if (all_const) {
    Vector tmp(out->type(), 1);
    Status st = RowFn(return_type, arg_vecs, 0, &tmp, 0, ctx);
    if (!st.ok()) {
      return st;
    }

    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(return_type, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Row evaluator that unconditionally writes SQL `NULL` (used by compatibility
// `pg_catalog` stub functions whose features are absent in RockSQL).
[[nodiscard]] Status EvalAlwaysNullRow(LogicalType return_type,
                                       const std::vector<Vector>& arg_vecs,
                                       size_t in_idx, Vector* dst,
                                       size_t out_idx, const FunctionContext* ctx);

// Row evaluator that writes a compile-time constant `TEXT` literal (used by
// zero-argument session metadata functions).
template <const std::string_view& Literal>
Status EvalConstMetadataRow(LogicalType /*return_type*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const FunctionContext* /*ctx*/) {
  dst->SetText(out_idx, Literal);
  return Status::Ok();
}

}  // namespace rocksql::function_detail
