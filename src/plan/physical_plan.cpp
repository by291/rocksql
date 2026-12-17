// =============================================================================
// plan/physical_plan.cpp — Shared Plan Schema & Row-Width Helpers
// =============================================================================
//
// Implements binder-free plan helpers (`JoinOutputSchema`,
// `EstimateTableRowWidthBytes`) inside `rocksql_plan` so `Planner`,
// `Optimizer`, and `Execution` share one authoritative definition without any
// upward dependency on `src/optimizer/`.
// =============================================================================

#include "plan/physical_plan.hpp"
#include "plan/plan_types.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocksql {

std::vector<ColumnSchema> JoinOutputSchema(JoinType jt,
                                           std::span<const ColumnSchema> lhs,
                                           std::span<const ColumnSchema> rhs,
                                           std::string_view mark_name) {
  if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
    return std::vector<ColumnSchema>(lhs.begin(), lhs.end());
  }

  if (jt == JoinType::MARK) {
    std::vector<ColumnSchema> out;
    out.reserve(lhs.size() + 1);
    out.insert(out.end(), lhs.begin(), lhs.end());
    out.push_back(
        ColumnSchema{std::string(mark_name), LogicalType{TypeId::BOOLEAN}});
    return out;
  }

  std::vector<ColumnSchema> out;
  out.reserve(lhs.size() + rhs.size());
  out.insert(out.end(), lhs.begin(), lhs.end());
  out.insert(out.end(), rhs.begin(), rhs.end());
  return out;
}

double EstimateTableRowWidthBytes(
    const TableCatalogEntry& table,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept {
  double width = kTupleHeaderOverheadBytes;

  for (const ColumnDef& col : table.columns) {
    if (table.has_hidden_rowid && col.name == "_rowid") {
      width += 8.0;
      continue;
    }

    double col_w = static_cast<double>(DefaultTypeWidthBytes(col.type));
    double null_frac = 0.0;
    if (tbl_stats != nullptr) {
      if (const ColumnStats* cs = tbl_stats->FindColumnStats(col.col_id);
          cs != nullptr) {
        if (cs->avg_width > 0) {
          col_w = static_cast<double>(cs->avg_width);
        }
        null_frac = std::clamp(cs->null_frac, 0.0, 1.0);
      }
    }

    width += std::max(1.0, (1.0 - null_frac) * col_w);
  }

  return width;
}

double EstimateProjectedColumnsWidthBytes(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept {
  // Columnar/PAX scans read strictly the requested column streams without the
  // row-store 24B per-tuple header. Floor at 4.0B so 0-column `COUNT(*)`
  // scans still account for lightweight row-group visibility/bitmap metadata.
  constexpr double kMinColumnarScanWidthBytes = 4.0;
  double width = 0.0;

  for (uint32_t col_idx : projected_col_indices) {
    if (col_idx >= table.columns.size()) {
      continue;
    }

    const ColumnDef& col = table.columns[col_idx];
    if (table.has_hidden_rowid && col.name == "_rowid") {
      width += 8.0;
      continue;
    }

    double col_w = static_cast<double>(DefaultTypeWidthBytes(col.type));
    double null_frac = 0.0;
    if (tbl_stats != nullptr) {
      if (const ColumnStats* cs = tbl_stats->FindColumnStats(col.col_id);
          cs != nullptr) {
        if (cs->avg_width > 0) {
          col_w = static_cast<double>(cs->avg_width);
        }
        null_frac = std::clamp(cs->null_frac, 0.0, 1.0);
      }
    }

    width += std::max(1.0, (1.0 - null_frac) * col_w);
  }

  return std::max(kMinColumnarScanWidthBytes, width);
}

SpatialPredicateAtom SpatialPredicateAtom::Clone() const {
  SpatialPredicateAtom out;
  out.kind = kind;
  if (query_geom_expr != nullptr) {
    out.query_geom_expr = query_geom_expr->Clone();
  }
  if (radius_expr != nullptr) {
    out.radius_expr = radius_expr->Clone();
  }
  return out;
}

}  // namespace rocksql
