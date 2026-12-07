// =============================================================================
// planner/physical_plan.cpp — Shared Plan Schema & Row-Width Helpers
// =============================================================================
//
// Implements binder-free plan helpers (`JoinOutputSchema`,
// `EstimateTableRowWidthBytes`) inside `rocksql_physical_plan` so `Planner`,
// `Optimizer`, and `Execution` share one authoritative definition without any
// upward dependency on `src/optimizer/`.
// =============================================================================

#include "planner/plan_types.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocksql {
namespace {

[[nodiscard]] const ColumnStats* FindTableColumnStats(
    const TableStats& stats, uint32_t col_id) noexcept {
  for (const ColumnStats& cs : stats.column_stats) {
    if (cs.col_id == col_id) {
      return &cs;
    }
  }
  return nullptr;
}

}  // namespace

std::vector<ColumnSchema> JoinOutputSchema(
    JoinType jt, std::span<const ColumnSchema> lhs,
    std::span<const ColumnSchema> rhs, std::string_view mark_name) {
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
    const std::optional<TableStats>& tbl_stats) noexcept {
  double width = kTupleHeaderOverheadBytes;

  for (const ColumnDef& col : table.columns) {
    if (table.has_hidden_rowid && col.name == "_rowid") {
      width += 8.0;
      continue;
    }

    double col_w = static_cast<double>(DefaultTypeWidthBytes(col.type));
    double null_frac = 0.0;
    if (tbl_stats.has_value()) {
      if (const ColumnStats* cs = FindTableColumnStats(*tbl_stats, col.col_id);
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

}  // namespace rocksql
