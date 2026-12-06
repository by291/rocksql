#pragma once

// =============================================================================
// execution/olap_plan_classifier.hpp — Deterministic Heavy-OLAP Plan Classifier
// =============================================================================
//
// Decouples plan-tree inspection (`IsHeavyOlapPlan`) from the runtime
// concurrency gate (`execution/olap_admission_gate.hpp`) so `OlapAdmissionGate`
// and server-layer components (`ResourceScheduler`, `Database`) never pull in
// `binder/bound_expr.hpp` or `planner/physical_plan.hpp`.
//
// Classification Policy:
//   - Returns `false` for pure OLTP point lookups, small-table scans,
//     single-row DML, and unfiltered small `LIMIT N` probes (zero overhead).
//   - Returns `true` when the plan contains a large scan (`effective_rows >=
//     min_parallel_rows`, default 4096) OR a heavy analytical operator (join,
//     aggregate, distinct, set-op, sort, top-N, window, recursive CTE) with
//     `root.estimated_cost >= 10000.0` AND `max_scan_effective_rows >= 1024.0`.
// =============================================================================

namespace rocksql {

struct PhysicalPlanNode;

// Classifies whether executing `root` should acquire an `OlapAdmissionGate`
// slot and tag its `ExecContext` as `inside_olap_query = true`.
[[nodiscard]] bool IsHeavyOlapPlan(const PhysicalPlanNode& root,
                                   double min_parallel_rows = 4096.0) noexcept;

}  // namespace rocksql
