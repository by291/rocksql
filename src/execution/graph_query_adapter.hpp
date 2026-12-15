#pragma once

// =============================================================================
// execution/graph_query_adapter.hpp — Statement-Scoped Graph Query Adapter
// =============================================================================
//
// Declares the factory bridging `src/function/graph_query_provider.hpp` to
// `src/graph_index/` and `src/execution/operators/sidecar_scan_helper.hpp`.
//
// Compile-Firewall Invariants:
//   - This header stays strictly free of `graph_index/`, `txn/txn.hpp`, and
//     `execution/operators/sidecar_scan_helper.hpp` so `pipeline_builder.cpp`
//     incurs zero extra transitive fan-in.
//   - All `SidecarScanHelper`, `GraphReadView`, `GraphRyowOverlay`, and
//     `GraphAlgorithms` includes live strictly inside
//     `src/execution/graph_query_adapter.cpp`.
// =============================================================================

#include <memory>
#include <string_view>

#include "function/graph_query_provider.hpp"

namespace rocksql {

struct ExecContext;

// Constructs a thread-safe, statement-scoped `GraphQueryProvider` backed by
// `exec_ctx`'s `GraphIndexManager`, `Catalog`, `Transaction`, `QueryMemoryPool`,
// `QueryExecutionBudget`, `SessionActivity`, and `graph.*` GUC snapshots.
//
// Lifetime:
//   - Owned via `std::shared_ptr<GraphQueryProvider>` on
//     `ExecContext::QueryState::graph_provider` and automatically shared across
//     all `LATERAL` `DependentJoinOp` outer rows, parallel scalar workers, and
//     nested subplans in the same statement.
[[nodiscard]] std::shared_ptr<GraphQueryProvider> MakeExecGraphQueryAdapter(
    const ExecContext& exec_ctx);

}  // namespace rocksql
