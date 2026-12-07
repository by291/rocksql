// =============================================================================
// optimizer/const_eval.cpp — Atomic Default Constant Evaluator Storage
// =============================================================================

#include "optimizer/const_eval.hpp"

#include <atomic>

namespace rocksql {

namespace {

std::atomic<ConstEvalFn> g_default_const_eval_fn{nullptr};

}  // namespace

void SetDefaultConstEvalFn(ConstEvalFn fn) noexcept {
  g_default_const_eval_fn.store(fn, std::memory_order_release);
}

ConstEvalFn DefaultConstEvalFn() noexcept {
  return g_default_const_eval_fn.load(std::memory_order_acquire);
}

}  // namespace rocksql
