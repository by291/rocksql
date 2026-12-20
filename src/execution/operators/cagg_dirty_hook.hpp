#pragma once

// =============================================================================
// execution/operators/cagg_dirty_hook.hpp — Universal CAGG Dirty-Bucket Hook
// =============================================================================
//
// Ultra-thin header-only helper shared across all DML write paths (`insert.cpp`,
// `append_only_write_buffer.cpp`, `update.cpp`, `delete.cpp`,
// `partition_update.cpp`, `fk_enforcer.cpp`) and partition DDL
// (`ddl_partition_executor.cpp`) to record exact mutated timestamp points and
// ranges into `Transaction::cagg_dirty_tracker()`.
//
// Invariants:
//   - Always resolves child-partition `ts_col` strictly by `ts_col_name`
//     (never by parent `col_id` or ordinal) so `ATTACH PARTITION` column-order
//     drift can never read the wrong column.
//   - Zero heap allocations and O(1) early exit when no Continuous Aggregates
//     depend on the target table (or its partitioned parent).
//   - Zero `rocks_engine.hpp`, `server/`, or `optimizer/` includes.
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/types/value.hpp"
#include "txn/txn.hpp"

namespace rocksql::detail {

struct CaggDirtyBinding {
  uint32_t cagg_id = 0;
  uint32_t ts_col_idx = 0;
  TypeId ts_type_id = TypeId::INVALID;
};

[[nodiscard]] inline std::optional<int64_t> ExtractCaggTimestampValue(
    const Value& v, TypeId expected_type) noexcept {
  if (v.IsNull()) {
    return std::nullopt;
  }
  switch (expected_type) {
    case TypeId::TIMESTAMP:
      return (v.Type().id == TypeId::TIMESTAMP)
                 ? std::optional<int64_t>(v.GetTimestamp())
                 : std::nullopt;
    case TypeId::TIMESTAMPTZ:
      return (v.Type().id == TypeId::TIMESTAMPTZ)
                 ? std::optional<int64_t>(v.GetTimestampTz())
                 : std::nullopt;
    case TypeId::INT8:
      return (v.Type().id == TypeId::INT8) ? std::optional<int64_t>(v.GetInt8())
                                           : std::nullopt;
    default:
      return std::nullopt;
  }
}

[[nodiscard]] inline std::vector<CaggDirtyBinding> ResolveCaggDirtyBindings(
    const Catalog* catalog, Transaction* txn, const TableCatalogEntry& table) {
  if (catalog == nullptr || txn == nullptr || table.is_internal_backing) {
    return {};
  }

  const auto caggs = catalog->GetDependentCaggsForTable(
      table.table_id, table.parent_table_id, CatalogReadContext{txn});
  if (caggs.empty()) {
    return {};
  }

  std::vector<CaggDirtyBinding> bindings;
  bindings.reserve(caggs.size());
  for (const auto& mv : caggs) {
    if (mv == nullptr) {
      continue;
    }
    if (const auto ts_idx = table.FindColumnIndex(mv->bucket_spec.ts_col_name);
        ts_idx.has_value()) {
      bindings.push_back(CaggDirtyBinding{
          .cagg_id = mv->matview_id,
          .ts_col_idx = *ts_idx,
          .ts_type_id = mv->bucket_spec.ts_type_id,
      });
    }
  }
  return bindings;
}

inline void RecordCaggDirtyRow(Transaction* txn,
                               std::span<const CaggDirtyBinding> bindings,
                               std::span<const Value> row) {
  if (txn == nullptr || bindings.empty()) {
    return;
  }
  TxnCaggDirtyTracker& tracker = txn->cagg_dirty_tracker();
  for (const CaggDirtyBinding& b : bindings) {
    if (b.ts_col_idx >= row.size()) {
      continue;
    }
    if (const auto ts =
            ExtractCaggTimestampValue(row[b.ts_col_idx], b.ts_type_id);
        ts.has_value()) {
      tracker.RecordTimestamp(b.cagg_id, *ts);
    }
  }
}

inline void RecordCaggDirtyTableRow(Transaction* txn, const Catalog* catalog,
                                    const TableCatalogEntry& table,
                                    std::span<const Value> row) {
  const auto bindings = ResolveCaggDirtyBindings(catalog, txn, table);
  RecordCaggDirtyRow(txn, bindings, row);
}

inline void RecordCaggDirtyTableRowPair(Transaction* txn,
                                        const Catalog* catalog,
                                        const TableCatalogEntry& table,
                                        std::span<const Value> old_row,
                                        std::span<const Value> new_row) {
  const auto bindings = ResolveCaggDirtyBindings(catalog, txn, table);
  RecordCaggDirtyRow(txn, bindings, old_row);
  RecordCaggDirtyRow(txn, bindings, new_row);
}

// Records a dirty range (or full resync fallback) on every Continuous Aggregate
// depending on `parent` when a child partition is attached, detached, or
// truncated. Uses exact `[lo, hi - 1]` bounds when `parent` is RANGE-
// partitioned on the CAGG's time column and `bound` has finite bounds;
// otherwise falls back cleanly to `RecordFullResync(cagg_id)`.
inline void RecordCaggDirtyPartitionBound(
    Transaction* txn, const Catalog* catalog, const TableCatalogEntry& parent,
    const std::optional<PartitionBoundSpec>& bound) {
  if (txn == nullptr || catalog == nullptr || parent.is_internal_backing) {
    return;
  }
  const auto caggs = catalog->GetDependentCaggsForTable(
      parent.table_id, /*parent_table_id=*/0, CatalogReadContext{txn});
  if (caggs.empty()) {
    return;
  }

  TxnCaggDirtyTracker& tracker = txn->cagg_dirty_tracker();
  for (const auto& mv : caggs) {
    if (mv == nullptr) {
      continue;
    }
    bool recorded_bounded = false;
    if (parent.partition_spec.has_value() &&
        parent.partition_spec->strategy == PartitionStrategy::RANGE &&
        parent.partition_spec->key_col_ids.size() == 1u &&
        parent.partition_spec->key_col_ids[0] == mv->bucket_spec.ts_col_id &&
        bound.has_value() && !bound->is_default &&
        bound->range_lower.size() == 1u && bound->range_upper.size() == 1u &&
        bound->range_lower[0].kind == PartitionBoundKind::VALUE &&
        bound->range_upper[0].kind == PartitionBoundKind::VALUE &&
        bound->range_lower[0].typed_value.has_value() &&
        bound->range_upper[0].typed_value.has_value()) {
      const auto lo = ExtractCaggTimestampValue(
          *bound->range_lower[0].typed_value, mv->bucket_spec.ts_type_id);
      const auto hi = ExtractCaggTimestampValue(
          *bound->range_upper[0].typed_value, mv->bucket_spec.ts_type_id);
      if (lo.has_value() && hi.has_value() && *lo < *hi) {
        tracker.RecordCommittedRange(mv->matview_id, *lo, *hi - 1);
        recorded_bounded = true;
      }
    }
    if (!recorded_bounded) {
      tracker.RecordCommittedFullResync(mv->matview_id);
    }
  }
}

}  // namespace rocksql::detail
