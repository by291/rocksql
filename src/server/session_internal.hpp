#pragma once

// =============================================================================
// server/session_internal.hpp — Private Session Execution & Formatting Helpers
// =============================================================================
//
// Declares internal helpers shared strictly across the `Session` implementation
// translation units in `src/server/`:
//   - `session.cpp`          (core state machine, txn lifecycle, query/plan exec)
//   - `session_guc.cpp`      (GUC parsing/formatting, SET/SHOW/RESET, characteristics)
//   - `session_ddl.cpp`      (table-level MDL protocol, DDL, ANALYZE, EXPLAIN)
//   - `session_extended.cpp` (PostgreSQL v3 Extended Query protocol handlers)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/server/session.hpp` or any file
//   outside `src/server/`. External modules depend solely on the public API in
//   `server/session.hpp`.
// =============================================================================

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {

struct BoundStatement;
class Catalog;
struct PhysicalPlanNode;
class PipelineExecutor;
class SessionActivity;
class SessionRegistry;
class Transaction;
struct ViewCatalogEntry;

namespace session_detail {

// -----------------------------------------------------------------------------
// Transaction Characteristic Display Names (defined in session_guc.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] std::string_view IsolationLevelName(IsolationLevel iso) noexcept;
[[nodiscard]] std::string_view AccessModeName(AccessMode mode) noexcept;

// -----------------------------------------------------------------------------
// Shared Physical Planning & Execution Helpers (defined in session.cpp)
// -----------------------------------------------------------------------------

// Lowers a bound DML/SELECT statement through M1-M3 logical optimization (using
// persisted CBO statistics and skipping secondary indexes with
// `created_commit_ts > snapshot_read_ts`) into a `PhysicalPlanNode` tree ready
// for `EXPLAIN` formatting or `PipelineBuilder::BuildExecutor`.
[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>> BuildPhysicalPlan(
    const BoundStatement& bound, const Catalog* catalog,
    uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

// Lowers `physical_plan` into a multi-pipeline `PipelineExecutor`, executes all
// stages in topological order inside `txn`, rolls back only `stmt_write_set_`
// on runtime failure, and promotes statement writes into `txn_write_set_` on
// success.
[[nodiscard]] Result<std::unique_ptr<PipelineExecutor>> ExecutePhysicalPlanInTxn(
    const PhysicalPlanNode& physical_plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx,
    double* out_elapsed_ms);

// Builds an effective `ExecContext` for statement execution / `EXPLAIN ANALYZE`
// by layering session activity, registry, sequence state, and the active
// `lock_timeout` GUC onto `base_ctx`.
[[nodiscard]] inline ExecContext BuildEffectiveExecContext(
    const ExecContext* base_ctx, SessionActivity* activity,
    SessionRegistry* session_registry, uint64_t lock_timeout_ms,
    SessionSequenceState* seq_state = nullptr) {
  ExecContext effective_ctx;
  if (base_ctx != nullptr) {
    effective_ctx = *base_ctx;
  }
  if (effective_ctx.activity == nullptr) {
    effective_ctx.activity = activity;
  }
  if (effective_ctx.session_registry == nullptr) {
    effective_ctx.session_registry = session_registry;
  }
  if (effective_ctx.seq_state == nullptr) {
    effective_ctx.seq_state = seq_state;
  }
  // Thread the session's active `lock_timeout` GUC into row-locking operators
  // (`PhysicalLockRows`, `PhysicalUpdate`, `PhysicalDelete`).
  effective_ctx.lock_timeout_ms = lock_timeout_ms;
  return effective_ctx;
}

// Computes the transitive closure of views depending on `seed_views` (including
// `seed_views` themselves) ordered in reverse topological order (dependent
// outer views strictly before the inner views they reference) so cascading
// drops never violate `Catalog::DropViewInTxn`'s defense-in-depth `RESTRICT`
// check. Defined in `session_ddl.cpp`.
[[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
CollectTransitiveDependentViewsReverseTopo(
    const Catalog& catalog,
    std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views);

}  // namespace session_detail
}  // namespace rocksql
