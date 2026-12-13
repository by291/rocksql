#pragma once

// =============================================================================
// execution/expression_executor.hpp — Stateful Vectorized Expression Engine
// =============================================================================
//
// Evaluates physical SQL expression trees (`PhysicalExpr`) over columnar
// `DataChunk` batches into output `Vector`s (`Evaluate` / `EvaluateExpression`)
// or filtered `SelectionVector`s (`Select`), matching PostgreSQL semantics:
//   - Instantiable stateful `ExpressionExecutor` owning a persistent
//     `ExpressionState` tree (opaque pimpl) that pre-allocates & reuses
//     intermediate `Vector`, `SelectionVector`, `UnifiedVectorFormat`, and
//     compiled `LIKE`/`ILIKE`/Google `RE2` pattern caches across chunks with
//     zero steady-state heap allocations and zero upstream `VectorBuffer`
//     pinning.
//   - Backward-compatible static `Evaluate(...)` and `Select(...)` convenience
//     shims for cold one-shot callers (DDL, constant folding, selectivity,
//     unit tests).
//
// Lifetime & Thread-Safety Invariants:
//   - `ExpressionExecutor` holds non-owning `const PhysicalExpr*` pointers.
//     Every owning operator MUST declare `std::unique_ptr<PhysicalExpr>` (or
//     vectors thereof) BEFORE its `ExpressionExecutor` member(s) so the
//     executor destructs before its expressions.
//   - `ExpressionState` is mutable per-worker state: never share one
//     `ExpressionExecutor` across threads; parallel workers construct private
//     instances bound to immutable `PhysicalExpr` trees.
// =============================================================================

#include <cstddef>
#include <memory>
#include <vector>

#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "planner/physical_expr.hpp"

namespace rocksql {

struct ExpressionState;
struct CsePlan;

class ExpressionExecutor {
 public:
  // RAII scope sharing one CSE evaluation epoch across multiple
  // `EvaluateExpression()` calls over the SAME input `DataChunk`.
  // Lifetime invariant: callers MUST NOT move, destroy, `ClearExpressions()`,
  // `AddExpression()`, or nest another `BeginBatch()` on the owning
  // `ExpressionExecutor` while a `BatchScope` is active.
  class BatchScope {
   public:
    BatchScope() noexcept = default;
    ~BatchScope() noexcept;

    BatchScope(const BatchScope&) = delete;
    BatchScope& operator=(const BatchScope&) = delete;
    BatchScope(BatchScope&& other) noexcept;
    BatchScope& operator=(BatchScope&& other) noexcept;

   private:
    friend class ExpressionExecutor;
    explicit BatchScope(ExpressionExecutor* owner) noexcept;

    ExpressionExecutor* owner_ = nullptr;
  };

  explicit ExpressionExecutor(const ExecContext* ctx = nullptr);
  explicit ExpressionExecutor(const PhysicalExpr& expr,
                              const ExecContext* ctx = nullptr);
  ~ExpressionExecutor();

  ExpressionExecutor(const ExpressionExecutor&) = delete;
  ExpressionExecutor& operator=(const ExpressionExecutor&) = delete;
  ExpressionExecutor(ExpressionExecutor&& other) noexcept;
  ExpressionExecutor& operator=(ExpressionExecutor&& other) noexcept;

  // Registers a non-owning reference to `expr` and builds its persistent
  // `ExpressionState` tree. `expr` MUST outlive this `ExpressionExecutor` (or
  // until `ClearExpressions()` is called). Marks the lazy CSE DAG dirty.
  void AddExpression(const PhysicalExpr& expr);

  // Clears all registered expressions and releases cached state and CSE slots.
  void ClearExpressions() noexcept;

  // Updates the non-owning `ExecContext*` used on subsequent evaluations.
  void SetContext(const ExecContext* ctx) noexcept { ctx_ = ctx; }

  // Opens an epoch-scoped CSE batch over a single input `DataChunk` so
  // multiple `EvaluateExpression()` calls share deduplicated pure
  // subexpressions and release any input-borrowed buffers on scope exit.
  [[nodiscard]] BatchScope BeginBatch() noexcept;

  [[nodiscard]] size_t expression_count() const noexcept {
    return expressions_.size();
  }

  // Returns the number of materialized `CseSlot`s in the currently built CSE
  // DAG (0 before evaluation or when no pure non-leaf subexpressions repeat).
  [[nodiscard]] size_t cse_slot_count() const noexcept;

  // Evaluates all registered expressions `[0 .. expression_count() - 1]` over
  // `chunk` into `result->data(0 .. N - 1)` and sets `result->SetCardinality`.
  [[nodiscard]] Status Evaluate(const DataChunk& chunk, DataChunk* result);

  // Evaluates registered expression `expr_idx` over `chunk` into `out`.
  [[nodiscard]] Status EvaluateExpression(size_t expr_idx,
                                          const DataChunk& chunk, Vector* out);

  // Convenience overload for single-expression executors (`expr_idx == 0`).
  [[nodiscard]] Status EvaluateExpression(const DataChunk& chunk, Vector* out);

  // Evaluates the single registered boolean (or `SQL_NULL`) predicate across
  // `chunk` and populates `sel->indices` with matching row indices, reusing
  // internal predicate `Vector` state across chunks.
  [[nodiscard]] Result<size_t> Select(const DataChunk& chunk,
                                      SelectionVector* sel);

  // --- Backward-Compatible Stateless Convenience Entry Points ----------------

  // Evaluates `expr` across all `chunk.size()` rows into `out`.
  // Handles `FLAT`, `CONSTANT`, and `DICTIONARY` input vectors uniformly, and
  // resolves `PhysicalParamExpr` nodes from `ctx->config.params` when supplied.
  [[nodiscard]] static Status Evaluate(const PhysicalExpr& expr,
                                       const DataChunk& chunk, Vector* out,
                                       const ExecContext* ctx = nullptr);

  // Evaluates boolean (or `SQL_NULL`) `predicate` across `chunk` and populates
  // `sel->indices` with the logical indices `[0 .. chunk.size() - 1]` of rows
  // that are valid (non-NULL) AND `true`. Returns the number of matched rows.
  [[nodiscard]] static Result<size_t> Select(const PhysicalExpr& predicate,
                                             const DataChunk& chunk,
                                             SelectionVector* sel,
                                             const ExecContext* ctx = nullptr);

 private:
  void RebuildCse();
  void EndBatch() noexcept;

  const ExecContext* ctx_ = nullptr;
  std::vector<const PhysicalExpr*> expressions_;
  std::vector<std::unique_ptr<ExpressionState>> states_;
  std::unique_ptr<CsePlan> cse_plan_;
  bool in_batch_scope_ = false;
  bool cse_dirty_ = false;
  bool has_pruned_state_ = false;
};

namespace execution {

// Idempotent, thread-safe entry point installing the `ExpressionExecutor`-
// backed constant-folding callback (`SetDefaultConstEvalFn`) once per process.
void EnsureConstEvalRegistered();

}  // namespace execution

}  // namespace rocksql
