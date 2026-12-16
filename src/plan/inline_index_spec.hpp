#pragma once

// =============================================================================
// plan/inline_index_spec.hpp — Binder-Free Compiled Specs for Generated Columns,
// Inline Indexes (B-Tree / GIN), and Expression/Partial ANALYZE
// =============================================================================
//
// Re-exports `CompiledGeneratedCol`, `CompiledIndexKey`, and
// `CompiledInlineIndex` from `plan/physical_expr.hpp` and defines
// `CompiledAnalyzeIndexSpec` passed by `src/server/` into `AnalyzeRunOptions`.
//
// Layer Boundary Invariant (Rule 2v):
//   Lives strictly in `src/plan/` (`rocksql_core`); depends ONLY on
//   `plan/physical_expr.hpp` (zero `parser/`, `binder/`, or `optimizer/`
//   includes).
// =============================================================================

#include <cstdint>
#include <memory>
#include <vector>

#include "plan/physical_expr.hpp"

namespace rocksql {

// Pre-compiled expression-key and partial-predicate specification passed by
// `src/server/` into `AnalyzeRunOptions` so `src/execution/stats/` collects
// `IndexStats` without including `parser/` or `binder/`.
struct CompiledAnalyzeIndexSpec {
  struct ExprKey {
    uint32_t key_pos = 0;
    LogicalType type{TypeId::SQL_NULL};
    std::unique_ptr<PhysicalExpr> expr;
  };

  uint32_t index_id = 0;
  std::unique_ptr<PhysicalExpr> predicate;
  std::vector<ExprKey> expr_keys;
};

}  // namespace rocksql
