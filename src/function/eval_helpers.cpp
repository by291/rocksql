// =============================================================================
// function/eval_helpers.cpp — Shared Vectorized Scalar Evaluator Bodies
// =============================================================================

#include "function/eval_helpers.hpp"

namespace rocksql::function_detail {

Status EvalAlwaysNullRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& /*arg_vecs*/,
                         size_t /*in_idx*/, Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  dst->SetNull(out_idx);
  return Status::Ok();
}

}  // namespace rocksql::function_detail
