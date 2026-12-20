#pragma once

// =============================================================================
// server/kv_direct_planner.hpp — AST-to-KvDirectPlan Compiler & Direct Executor
// =============================================================================
//
// Compiles eligible single-target `SELECT rocksql_kv_<op>(...)` ASTs produced
// by `libpg_query` into permanent, catalog-independent `KvDirectPlan` objects
// and executes them directly against `KvStore` with zero `TxnManager`,
// `Catalog`, `MetadataLockPlanner`, `Optimizer`, or `PipelineBuilder` overhead.
//
// Any ineligible statement (complex expressions, `FROM`, `WHERE`, `JOIN`,
// type-mismatched arguments, or admin `rocksql_kv_compact()`) returns
// `nullptr` from `TryCompileKvDirectPlan` and falls back seamlessly to the
// standard SQL `Binder` -> `Optimizer` -> `Pipeline` path.
// =============================================================================

#include <memory>
#include <optional>
#include <span>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "plan/kv_plan.hpp"

namespace rocksql {

class KvStore;

namespace ast {
struct Statement;
}  // namespace ast

// Attempts to compile `stmt` (parsed by `libpg_query`) into an immutable
// `KvDirectPlan`. Returns `nullptr` if `stmt` is not eligible for direct KV
// execution (caller falls back to normal SQL binding/planning).
[[nodiscard]] std::shared_ptr<const KvDirectPlan> TryCompileKvDirectPlan(
    const ast::Statement& stmt,
    std::span<const LogicalType> param_hints = {});

// Executes `plan` directly against `store`, enforcing read-only guards and
// exact SQL NULL / `is_strict` / error-code parity with `src/function/builtins/kv.cpp`.
[[nodiscard]] Result<Value> ExecuteKvDirectPlan(
    const KvDirectPlan& plan, std::span<const Value> bound_params,
    KvStore* store, bool is_read_only_txn,
    std::optional<bool> sync_wal_override);

}  // namespace rocksql
