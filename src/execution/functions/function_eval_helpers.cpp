// =============================================================================
// execution/functions/function_eval_helpers.cpp — Shared Row Evaluator Bodies
// =============================================================================

#include "execution/functions/function_eval_helpers.hpp"

#include <cstddef>
#include <vector>

namespace rocksql::function_detail {

Status EvalAlwaysNullRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& /*arg_vecs*/,
                         size_t /*in_idx*/, Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  dst->SetNull(out_idx);
  return Status::Ok();
}

}  // namespace rocksql::function_detail
