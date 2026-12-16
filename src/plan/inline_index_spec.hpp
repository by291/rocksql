#pragma once

// =============================================================================
// plan/inline_index_spec.hpp — Binder-Free Compiled Specs for Generated Columns,
// Inline Indexes (B-Tree / GIN), and Expression/Partial ANALYZE
// =============================================================================
//
// Defines pure binder-free physical evaluation specs shared across:
//   - `optimizer/physical/` (DML lowering)
//   - `execution/` (`inline_index_eval`, `PhysicalInsert`, `PhysicalUpdate`,
//     `PhysicalDelete`, `PhysicalLockRows`, `FkEnforcer`)
//   - `execution/stats/` (`AnalyzeRunOptions` for expression/partial `ANALYZE`)
//   - `ddl/` (`index_backfill`, `alter_table_rewrite`)
//   - `server/` (`CopyInSession`, `Session::ExecuteAnalyze`, auto-analyze)
//
// Layer Boundary Invariant (Rule 2v):
//   Lives strictly in `src/plan/` (`rocksql_core`); depends ONLY on
//   `catalog/catalog_types.hpp` and `plan/physical_expr.hpp` (zero `parser/`,
//   `binder/`, or `optimizer/` includes).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {

// Compiled physical evaluator for one `GENERATED ALWAYS AS (<expr>) STORED`
// column. `expr` reads base columns directly from a full-table row slot layout
// (`0 .. table->columns.size() - 1`) and yields a value already coerced to
// `table->columns[col_idx].type`.
struct CompiledGeneratedCol {
  uint32_t col_idx = 0;
  uint32_t col_id = 0;
  std::vector<uint32_t> referenced_col_indices;
  std::unique_ptr<PhysicalExpr> expr;

  [[nodiscard]] CompiledGeneratedCol Clone() const {
    CompiledGeneratedCol copy;
    copy.col_idx = col_idx;
    copy.col_id = col_id;
    copy.referenced_col_indices = referenced_col_indices;
    if (expr != nullptr) {
      copy.expr = expr->Clone();
    }
    return copy;
  }
};

// Compiled physical key element for one position inside `IndexCatalogEntry`.
// Plain columns read directly from `row[col_idx]` with zero expression
// overhead; expression keys evaluate `expr` over the full table row.
struct CompiledIndexKey {
  bool is_expression = false;
  uint32_t col_idx = 0;
  bool is_desc = false;
  LogicalType key_type{TypeId::SQL_NULL};
  std::unique_ptr<PhysicalExpr> expr;

  [[nodiscard]] CompiledIndexKey Clone() const {
    CompiledIndexKey copy;
    copy.is_expression = is_expression;
    copy.col_idx = col_idx;
    copy.is_desc = is_desc;
    copy.key_type = key_type;
    if (expr != nullptr) {
      copy.expr = expr->Clone();
    }
    return copy;
  }
};

// Compiled physical specification for one synchronous inline index (`BTREE`,
// and `GIN` in Part 2B) attached to a table.
struct CompiledInlineIndex {
  size_t index_pos = 0;
  IndexCatalogEntry entry;
  std::unique_ptr<PhysicalExpr> predicate;
  std::vector<CompiledIndexKey> keys;

  // Sorted, deduplicated 0-based table column indices referenced by any plain
  // key, expression key, or partial predicate (used for dirty tracking and
  // `DELETE`/`UPDATE` column-slot verification).
  std::vector<uint32_t> referenced_col_indices;

  [[nodiscard]] CompiledInlineIndex Clone() const {
    CompiledInlineIndex copy;
    copy.index_pos = index_pos;
    copy.entry = entry;
    if (predicate != nullptr) {
      copy.predicate = predicate->Clone();
    }
    copy.keys.reserve(keys.size());
    for (const CompiledIndexKey& k : keys) {
      copy.keys.push_back(k.Clone());
    }
    copy.referenced_col_indices = referenced_col_indices;
    return copy;
  }
};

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
