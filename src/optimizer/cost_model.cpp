// =============================================================================
// optimizer/cost_model.cpp — Selectivity, Cardinality & Operator Cost Model
// =============================================================================

#include "optimizer/cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/text_utils.hpp"
#include "optimizer/optimizer.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

const ColumnStats* FindColumnStats(const TableStats& tbl_stats,
                                   uint32_t col_id) noexcept {
  for (const ColumnStats& cs : tbl_stats.column_stats) {
    if (cs.col_id == col_id) {
      return &cs;
    }
  }
  return nullptr;
}

std::optional<double> NumericLikeToDouble(const Value& v) noexcept {
  if (v.IsNull()) {
    return std::nullopt;
  }
  switch (v.Type().id) {
    case TypeId::INT4:
      return static_cast<double>(v.GetInt4());
    case TypeId::INT8:
      return static_cast<double>(v.GetInt8());
    case TypeId::FLOAT8: {
      const double d = v.GetFloat8();
      return std::isfinite(d) ? std::optional<double>{d} : std::nullopt;
    }
    case TypeId::NUMERIC: {
      const double scaled = static_cast<double>(v.GetNumeric());
      const double denom = std::pow(10.0, static_cast<int>(v.Type().scale));
      if (denom <= 0.0 || !std::isfinite(scaled)) {
        return std::nullopt;
      }
      return scaled / denom;
    }
    case TypeId::DATE:
      return static_cast<double>(v.GetDate());
    case TypeId::TIMESTAMP:
      return static_cast<double>(v.GetTimestamp());
    case TypeId::TIMESTAMPTZ:
      return static_cast<double>(v.GetTimestampTz());
    case TypeId::INTERVAL:
      return static_cast<double>(IntervalTotalUsecs(v.GetInterval()));
    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return std::nullopt;
  }
  return std::nullopt;
}

struct ColComparison {
  uint32_t col_idx = 0;
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

BinaryOp FlipCmpOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

std::optional<ColComparison> ExtractColConstComparison(
    const BoundBinaryExpr& bin) noexcept {
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundConstantExpr* const_expr = nullptr;
  BinaryOp op = bin.op;

  if ((col_ref = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             (col_ref = UnwrapCastColumnRef(bin.right.get())) != nullptr) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    op = FlipCmpOp(bin.op);
  } else {
    return std::nullopt;
  }

  return ColComparison{col_ref->col_idx, op, const_expr->value};
}

// Estimates range selectivity `[low, high]` using linear interpolation over
// `[min_val, max_val]` for numeric and temporal types.
double EstimateRangeFraction(const ColumnStats& cs,
                             std::optional<double> low_val, bool low_inc,
                             std::optional<double> high_val, bool high_inc) {
  const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
  if (!cs.min_val.has_value() || !cs.max_val.has_value()) {
    if (low_val.has_value() && high_val.has_value()) {
      return non_null * CostModel::kDefaultRangeSelectivity *
             CostModel::kDefaultRangeSelectivity;
    }
    return non_null * CostModel::kDefaultRangeSelectivity;
  }

  const auto min_d = NumericLikeToDouble(*cs.min_val);
  const auto max_d = NumericLikeToDouble(*cs.max_val);
  if (!min_d.has_value() || !max_d.has_value()) {
    if (low_val.has_value() && high_val.has_value()) {
      return non_null * CostModel::kDefaultRangeSelectivity *
             CostModel::kDefaultRangeSelectivity;
    }
    return non_null * CostModel::kDefaultRangeSelectivity;
  }

  const double lo_domain = *min_d;
  const double hi_domain = *max_d;
  const double ndv = static_cast<double>(std::max<uint64_t>(1, cs.ndv));
  const double point_sel = 1.0 / ndv;

  // Degenerate single-point domain [v, v].
  if (hi_domain <= lo_domain) {
    const double lo_eff = low_val.value_or(lo_domain);
    const double hi_eff = high_val.value_or(hi_domain);
    if (lo_eff > hi_domain || hi_eff < lo_domain) {
      return 0.0;
    }
    if ((low_val.has_value() && *low_val == lo_domain && !low_inc) ||
        (high_val.has_value() && *high_val == hi_domain && !high_inc)) {
      return 0.0;
    }
    return non_null;
  }

  const double span = hi_domain - lo_domain;
  const double lo_frac =
      low_val.has_value() ? std::clamp((*low_val - lo_domain) / span, 0.0, 1.0)
                          : 0.0;
  const double hi_frac =
      high_val.has_value()
          ? std::clamp((*high_val - lo_domain) / span, 0.0, 1.0)
          : 1.0;

  if (low_val.has_value() && high_val.has_value() &&
      (*low_val > *high_val ||
       (*low_val == *high_val && (!low_inc || !high_inc)))) {
    return 0.0;
  }
  if (low_val.has_value() &&
      (*low_val > hi_domain || (*low_val == hi_domain && !low_inc))) {
    return 0.0;
  }
  if (high_val.has_value() &&
      (*high_val < lo_domain || (*high_val == lo_domain && !high_inc))) {
    return 0.0;
  }

  double frac = std::max(0.0, hi_frac - lo_frac);
  // Add a single-bucket width for closed endpoints on discrete/bounded domains
  // so `col <= min` or `col >= 1 AND col <= 1` never degenerates to 0.0.
  if ((low_val.has_value() && low_inc) ||
      (high_val.has_value() && high_inc)) {
    frac = std::min(1.0, frac + point_sel);
  }
  return std::clamp(non_null * frac, 0.0, 1.0);
}

struct ColumnIntervalAccum {
  bool has_low = false;
  double low_val = 0.0;
  bool low_inc = true;

  bool has_high = false;
  double high_val = 0.0;
  bool high_inc = true;
};

double EstimateEqualitySelectivity(
    uint32_t col_idx, const Value& constant,
    const std::vector<ColumnStatSource>& col_sources) {
  if (constant.IsNull()) {
    return 0.0;
  }
  if (col_idx < col_sources.size() && col_sources[col_idx].col_stats.has_value()) {
    const ColumnStats& cs = *col_sources[col_idx].col_stats;
    const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
    const double ndv = static_cast<double>(std::max<uint64_t>(1, cs.ndv));
    return std::clamp(non_null / ndv, 0.0, 1.0);
  }
  return CostModel::kDefaultEqSelectivity;
}

// Returns true when `expr` references any local `BoundColumnRefExpr` in the
// current query scope (distinguishing `col = col2` join/column comparisons from
// `col = $1` / `col = outer#x` / `col = $1 + 1` dynamic scalar bounds).
bool HasLocalColumnRef(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::COLUMN_REF;
         });
}

// Estimates selectivity for a dynamic `col <op> <non-col expr>` comparison
// (e.g. `id = $1`, `k >= $1`, `u.id = outer#ref_id`) using `cs` when available.
double EstimateDynamicComparisonSelectivity(BinaryOp op,
                                            const ColumnStats* cs) noexcept {
  if (cs != nullptr) {
    const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
    const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
    if (op == BinaryOp::EQ) {
      return std::clamp(non_null / ndv, 0.0, 1.0);
    }
    if (op == BinaryOp::NEQ) {
      return std::clamp(1.0 - (non_null / ndv), 0.0, 1.0);
    }
    if (op == BinaryOp::LT || op == BinaryOp::LTE || op == BinaryOp::GT ||
        op == BinaryOp::GTE) {
      return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0,
                        1.0);
    }
  }

  if (op == BinaryOp::EQ) {
    return CostModel::kDefaultEqSelectivity;
  }
  if (op == BinaryOp::NEQ) {
    return 1.0 - CostModel::kDefaultEqSelectivity;
  }
  return CostModel::kDefaultRangeSelectivity;
}

// Estimates selectivity for a case-sensitive `col LIKE <const>` pattern using
// `AnalyzeLikePrefix` so longer literal prefixes receive proportionally lower
// selectivity than generic wildcard scans.
double EstimatePrefixLikeSelectivity(std::string_view pattern,
                                     const ColumnStats* cs) noexcept {
  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const double ndv =
      (cs != nullptr) ? static_cast<double>(std::max<uint64_t>(1, cs->ndv))
                      : (1.0 / CostModel::kDefaultEqSelectivity);

  const text_utils::LikePrefixAnalysis analysis =
      text_utils::AnalyzeLikePrefix(pattern);
  if (analysis.is_exact_equality) {
    return std::clamp(non_null / ndv, 0.0, 1.0);
  }
  if (!analysis.is_indexable || analysis.literal_prefix.empty()) {
    return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0, 1.0);
  }

  const size_t prefix_len = std::min<size_t>(analysis.literal_prefix.size(), 6);
  const double heuristic = 0.25 * std::pow(0.5, static_cast<double>(prefix_len));
  const double floor_sel = 1.0 / ndv;
  return std::clamp(non_null * std::max(floor_sel, heuristic), 0.0, 1.0);
}

double EstimateSingleComparisonSelectivity(
    const BoundBinaryExpr& bin,
    const std::vector<ColumnStatSource>& col_sources) {
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  auto cmp_opt = ExtractColConstComparison(bin);
  if (!cmp_opt.has_value()) {
    // Dynamic scalar bound (`col <op> $1`, `col <op> outer#x`, etc.) uses the
    // column's NDV / `null_frac` rather than falling back to blind defaults.
    const BoundColumnRefExpr* dyn_col = nullptr;
    BinaryOp dyn_op = bin.op;
    if ((dyn_col = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
        !HasLocalColumnRef(bin.right.get())) {
      // `col <op> dynamic_expr`
    } else if ((dyn_col = UnwrapCastColumnRef(bin.right.get())) != nullptr &&
               !HasLocalColumnRef(bin.left.get())) {
      dyn_op = FlipCmpOp(bin.op);
    } else {
      dyn_col = nullptr;
    }

    const ColumnStats* dyn_cs =
        (dyn_col != nullptr && dyn_col->col_idx < col_sources.size() &&
         col_sources[dyn_col->col_idx].col_stats.has_value())
            ? &(*col_sources[dyn_col->col_idx].col_stats)
            : nullptr;
    return EstimateDynamicComparisonSelectivity(dyn_op, dyn_cs);
  }

  const ColComparison& cmp = *cmp_opt;
  if (cmp.constant.IsNull()) {
    return 0.0;
  }

  const ColumnStats* cs =
      (cmp.col_idx < col_sources.size() &&
       col_sources[cmp.col_idx].col_stats.has_value())
          ? &(*col_sources[cmp.col_idx].col_stats)
          : nullptr;

  switch (cmp.op) {
    case BinaryOp::EQ:
      return EstimateEqualitySelectivity(cmp.col_idx, cmp.constant, col_sources);

    case BinaryOp::NEQ:
      return std::clamp(
          1.0 - EstimateEqualitySelectivity(cmp.col_idx, cmp.constant,
                                            col_sources),
          0.0, 1.0);

    case BinaryOp::LT:
    case BinaryOp::LTE: {
      if (cs == nullptr) {
        return CostModel::kDefaultRangeSelectivity;
      }
      const auto d = NumericLikeToDouble(cmp.constant);
      if (!d.has_value()) {
        return std::clamp(1.0 - cs->null_frac, 0.0, 1.0) *
               CostModel::kDefaultRangeSelectivity;
      }
      return EstimateRangeFraction(*cs, std::nullopt, true, d,
                                   cmp.op == BinaryOp::LTE);
    }

    case BinaryOp::GT:
    case BinaryOp::GTE: {
      if (cs == nullptr) {
        return CostModel::kDefaultRangeSelectivity;
      }
      const auto d = NumericLikeToDouble(cmp.constant);
      if (!d.has_value()) {
        return std::clamp(1.0 - cs->null_frac, 0.0, 1.0) *
               CostModel::kDefaultRangeSelectivity;
      }
      return EstimateRangeFraction(*cs, d, cmp.op == BinaryOp::GTE,
                                   std::nullopt, true);
    }

    case BinaryOp::LIKE:
      if (bin.right != nullptr && bin.right->kind == BoundExprKind::CONSTANT &&
          cmp.constant.Type().id == TypeId::TEXT) {
        return EstimatePrefixLikeSelectivity(cmp.constant.GetText(), cs);
      }
      return CostModel::kDefaultRangeSelectivity;

    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
      return CostModel::kDefaultRangeSelectivity;

    default:
      return CostModel::kDefaultOtherSelectivity;
  }
}

// Estimates selectivity for a TEXT `[low_prefix, upper)` prefix range bound
// (`col >= P AND col < PrefixUpperBound(P)`) inside `IndexScanRange`.
std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<IndexKeyBound>& range_low,
    const std::optional<IndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept {
  if (!range_low.has_value() || !range_low->inclusive ||
      range_low->expr == nullptr ||
      range_low->expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }

  const Value& lo_val =
      static_cast<const BoundConstantExpr&>(*range_low->expr).value;
  if (lo_val.IsNull() || lo_val.Type().id != TypeId::TEXT ||
      lo_val.GetText().empty()) {
    return std::nullopt;
  }

  const std::string& prefix = lo_val.GetText();
  const std::string expected_upper = KeyCodec::PrefixUpperBound(prefix);

  bool matches_prefix_upper = false;
  if (expected_upper.empty()) {
    matches_prefix_upper = !range_high.has_value();
  } else if (range_high.has_value() && !range_high->inclusive &&
             range_high->expr != nullptr &&
             range_high->expr->kind == BoundExprKind::CONSTANT) {
    const Value& hi_val =
        static_cast<const BoundConstantExpr&>(*range_high->expr).value;
    matches_prefix_upper = !hi_val.IsNull() &&
                           hi_val.Type().id == TypeId::TEXT &&
                           hi_val.GetText() == expected_upper;
  }

  if (!matches_prefix_upper) {
    return std::nullopt;
  }

  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const double ndv =
      (cs != nullptr) ? static_cast<double>(std::max<uint64_t>(1, cs->ndv))
                      : (1.0 / CostModel::kDefaultEqSelectivity);
  const size_t prefix_len = std::min<size_t>(prefix.size(), 6);
  const double heuristic = 0.25 * std::pow(0.5, static_cast<double>(prefix_len));
  const double floor_sel = 1.0 / ndv;
  return std::clamp(non_null * std::max(floor_sel, heuristic), 0.0, 1.0);
}

double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const IndexScanRange& rng, const std::optional<TableStats>& tbl_stats,
    double base_rows) {
  if (!tbl_stats.has_value() || tbl_stats->row_count == 0) {
    if (rng.is_point_lookup) {
      return 0.01;
    }
    if (rng.range_low.has_value() || rng.range_high.has_value()) {
      if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
              rng.range_low, rng.range_high, nullptr);
          text_sel.has_value()) {
        return *text_sel;
      }
    }
    return CostModel::kDefaultRangeSelectivity;
  }

  double sel = 1.0;
  for (size_t i = 0; i < rng.eq_prefix_exprs.size() && i < key_cols.size();
       ++i) {
    const uint32_t col_idx = key_cols[i];
    const ColumnStats* cs =
        (col_idx < table.columns.size())
            ? FindColumnStats(*tbl_stats, table.columns[col_idx].col_id)
            : nullptr;
    if (cs != nullptr) {
      const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
      const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
      sel *= std::clamp(non_null / ndv, 0.0, 1.0);
    } else {
      sel *= CostModel::kDefaultEqSelectivity;
    }
  }

  const size_t range_pos = rng.eq_prefix_exprs.size();
  if ((rng.range_low.has_value() || rng.range_high.has_value()) &&
      range_pos < key_cols.size()) {
    const uint32_t col_idx = key_cols[range_pos];
    const ColumnStats* cs =
        (col_idx < table.columns.size())
            ? FindColumnStats(*tbl_stats, table.columns[col_idx].col_id)
            : nullptr;
    if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
            rng.range_low, rng.range_high, cs);
        text_sel.has_value()) {
      sel *= *text_sel;
    } else if (cs != nullptr) {
      auto extract_const_double =
          [](const std::optional<IndexKeyBound>& bound)
              -> std::optional<double> {
        if (!bound.has_value() || bound->expr == nullptr ||
            bound->expr->kind != BoundExprKind::CONSTANT) {
          return std::nullopt;
        }
        return NumericLikeToDouble(
            static_cast<const BoundConstantExpr&>(*bound->expr).value);
      };

      const std::optional<double> lo_d = extract_const_double(rng.range_low);
      const std::optional<double> hi_d = extract_const_double(rng.range_high);
      const bool lo_inc = rng.range_low ? rng.range_low->inclusive : true;
      const bool hi_inc = rng.range_high ? rng.range_high->inclusive : true;
      if ((rng.range_low.has_value() && !lo_d.has_value()) ||
          (rng.range_high.has_value() && !hi_d.has_value())) {
        const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
        sel *= std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0,
                          1.0);
      } else {
        sel *= EstimateRangeFraction(*cs, lo_d, lo_inc, hi_d, hi_inc);
      }
    } else {
      sel *= CostModel::kDefaultRangeSelectivity;
    }
  }

  if (rng.is_point_lookup && base_rows > 0.0) {
    sel = std::min(sel, 1.0 / base_rows);
  }
  return std::clamp(sel, 0.0, 1.0);
}

std::vector<ColumnStatSource> BuildScanColumnSources(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const Catalog* catalog) {
  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(table.table_id);
  }

  std::vector<ColumnStatSource> sources;
  sources.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    ColumnStatSource src;
    src.table_stats = tbl_stats;
    if (tbl_stats.has_value() && col_idx < table.columns.size()) {
      const ColumnStats* cs =
          FindColumnStats(*tbl_stats, table.columns[col_idx].col_id);
      if (cs != nullptr) {
        src.col_stats = *cs;
      }
    }
    sources.push_back(std::move(src));
  }
  return sources;
}

// (Replaced by `CostModel::EstimateIndexSpecSelectivity` below.)

std::vector<ColumnStatSource> ResolvePhysicalColumnSources(
    const PhysicalPlanNode& node, const Catalog* catalog) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      return BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                    catalog);
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      return BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                    catalog);
    }

    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::UNION:
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::FILTER:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
      if (!node.children.empty() && node.children[0] != nullptr) {
        return ResolvePhysicalColumnSources(*node.children[0], catalog);
      }
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSources(*proj.children[0], catalog);
      }
      std::vector<ColumnStatSource> out(proj.expressions.size());
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(proj.expressions[i].get())) {
          if (ref->col_idx < child_srcs.size()) {
            out[i] = child_srcs[ref->col_idx];
          }
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSources(*agg.children[0], catalog);
      }
      std::vector<ColumnStatSource> out(agg.schema.size());
      for (size_t i = 0; i < agg.group_by.size() && i < out.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
          if (ref->col_idx < child_srcs.size()) {
            out[i] = child_srcs[ref->col_idx];
          }
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(hj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSources(*hj.children[0], catalog);
      auto probe_srcs = ResolvePhysicalColumnSources(*hj.children[1], catalog);
      if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
        return probe_srcs;
      }
      std::vector<ColumnStatSource> out;
      out.reserve(build_srcs.size() + probe_srcs.size());
      if (hj.output_build_first) {
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
      } else {
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(nlj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSources(*nlj.children[0], catalog);
      if (nlj.join_type == JoinType::SEMI || nlj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSources(*nlj.children[1], catalog);
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(inlj.schema.size());
      }
      auto outer_srcs =
          ResolvePhysicalColumnSources(*inlj.children[0], catalog);
      if (inlj.join_type == JoinType::SEMI ||
          inlj.join_type == JoinType::ANTI) {
        return outer_srcs;
      }
      auto inner_srcs =
          ResolvePhysicalColumnSources(*inlj.children[1], catalog);
      std::vector<ColumnStatSource> out;
      out.reserve(outer_srcs.size() + inner_srcs.size());
      if (inlj.output_outer_first) {
        out.insert(out.end(), outer_srcs.begin(), outer_srcs.end());
        out.insert(out.end(), inner_srcs.begin(), inner_srcs.end());
      } else {
        out.insert(out.end(), inner_srcs.begin(), inner_srcs.end());
        out.insert(out.end(), outer_srcs.begin(), outer_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return std::vector<ColumnStatSource>(node.schema.size());
  }

  return {};
}

// Extracts a non-negative compile-time constant integer from a `LIMIT` or
// `OFFSET` `BoundExpr`, returning `std::nullopt` for dynamic expressions
// (parameters, scalar functions, or subqueries) or `NULL`.
std::optional<int64_t> ExtractConstLimitValue(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }

  const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return std::nullopt;
  }

  if (v.Type().id == TypeId::INT8) {
    return std::max<int64_t>(0, v.GetInt8());
  }
  if (v.Type().id == TypeId::INT4) {
    return std::max<int64_t>(0, static_cast<int64_t>(v.GetInt4()));
  }
  return std::nullopt;
}

// Estimates post-LIMIT/OFFSET row cardinality. Constant expressions use exact
// arithmetic; non-constant dynamic `LIMIT` expressions fall back to a
// conservative cap so upstream operators remain reasonably priced.
double EstimateLimitRows(double child_rows, const BoundExpr* limit_expr,
                         const BoundExpr* offset_expr) noexcept {
  const double offset_rows =
      static_cast<double>(ExtractConstLimitValue(offset_expr).value_or(0));
  double rem = std::max(0.0, child_rows - offset_rows);

  if (limit_expr != nullptr) {
    if (const auto const_limit = ExtractConstLimitValue(limit_expr);
        const_limit.has_value()) {
      rem = std::min(rem, static_cast<double>(*const_limit));
    } else {
      constexpr double kDefaultDynamicLimitRows = 10.0;
      rem = std::min(rem, kDefaultDynamicLimitRows);
    }
  }

  return rem;
}

}  // namespace

double CostModel::EstimateSelectivity(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources) {
  if (predicate == nullptr) {
    return 1.0;
  }

  switch (predicate->kind) {
    case BoundExprKind::CONSTANT: {
      const Value& v =
          static_cast<const BoundConstantExpr&>(*predicate).value;
      if (v.IsNull() || v.Type().id != TypeId::BOOLEAN) {
        return 0.0;
      }
      return v.GetBool() ? 1.0 : 0.0;
    }

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*predicate);
      if (ref.col_idx < col_sources.size() &&
          col_sources[ref.col_idx].col_stats.has_value()) {
        const double non_null =
            std::clamp(1.0 - col_sources[ref.col_idx].col_stats->null_frac,
                       0.0, 1.0);
        return non_null * 0.5;
      }
      return kDefaultOtherSelectivity;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*predicate);
      if (b.op == BoolOp::NOT) {
        if (b.args.empty()) {
          return kDefaultOtherSelectivity;
        }
        return std::clamp(1.0 - EstimateSelectivity(b.args[0].get(), col_sources),
                          0.0, 1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(predicate, &conjuncts);
        return EstimateAndConjunctsSelectivity(conjuncts, col_sources);
      }
      // BoolOp::OR: inclusion-exclusion independence assumption.
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *= (1.0 - EstimateSelectivity(arg.get(), col_sources));
      }
      return std::clamp(1.0 - fail_prob, 0.0, 1.0);
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*predicate);
      if (const auto* ref = UnwrapCastColumnRef(nt.arg.get())) {
        if (ref->col_idx < col_sources.size() &&
            col_sources[ref->col_idx].col_stats.has_value()) {
          const double nf =
              std::clamp(col_sources[ref->col_idx].col_stats->null_frac,
                         0.0, 1.0);
          return (nt.op == NullTestOp::IS_NULL) ? nf : (1.0 - nf);
        }
      }
      return (nt.op == NullTestOp::IS_NULL)
                 ? kDefaultNullTestSelectivity
                 : (1.0 - kDefaultNullTestSelectivity);
    }

    case BoundExprKind::BINARY:
      return EstimateSingleComparisonSelectivity(
          static_cast<const BoundBinaryExpr&>(*predicate), col_sources);

    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::SUBQUERY:
    case BoundExprKind::CAST:
    case BoundExprKind::CASE:
    case BoundExprKind::COALESCE:
    case BoundExprKind::SCALAR_FUNC:
    case BoundExprKind::UNARY:
    case BoundExprKind::AGGREGATE:
      return kDefaultOtherSelectivity;
  }

  return kDefaultOtherSelectivity;
}

double CostModel::EstimateAndConjunctsSelectivity(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources) {
  if (conjuncts.empty()) {
    return 1.0;
  }

  std::unordered_map<uint32_t, ColumnIntervalAccum> intervals;
  double other_sel = 1.0;

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt = ExtractColConstComparison(bin);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE) &&
          cmp_opt->col_idx < col_sources.size() &&
          col_sources[cmp_opt->col_idx].col_stats.has_value()) {
        const ColumnStats& cs = *col_sources[cmp_opt->col_idx].col_stats;
        const auto d = NumericLikeToDouble(cmp_opt->constant);
        if (cs.min_val.has_value() && cs.max_val.has_value() && d.has_value()) {
          auto& acc = intervals[cmp_opt->col_idx];
          if (cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE) {
            const bool inc = (cmp_opt->op == BinaryOp::GTE);
            if (!acc.has_low || *d > acc.low_val ||
                (*d == acc.low_val && !inc && acc.low_inc)) {
              acc.has_low = true;
              acc.low_val = *d;
              acc.low_inc = inc;
            }
          } else {
            const bool inc = (cmp_opt->op == BinaryOp::LTE);
            if (!acc.has_high || *d < acc.high_val ||
                (*d == acc.high_val && !inc && acc.high_inc)) {
              acc.has_high = true;
              acc.high_val = *d;
              acc.high_inc = inc;
            }
          }
          continue;
        }
      }
    }

    other_sel *= EstimateSelectivity(c, col_sources);
  }

  double range_sel = 1.0;
  for (const auto& [col_idx, acc] : intervals) {
    const ColumnStats& cs = *col_sources[col_idx].col_stats;
    std::optional<double> lo =
        acc.has_low ? std::optional<double>{acc.low_val} : std::nullopt;
    std::optional<double> hi =
        acc.has_high ? std::optional<double>{acc.high_val} : std::nullopt;
    range_sel *= EstimateRangeFraction(cs, lo, acc.low_inc, hi, acc.high_inc);
  }

  return std::clamp(other_sel * range_sel, 0.0, 1.0);
}

double CostModel::EstimateSeqScanRows(const TableCatalogEntry& table,
                                      const Catalog* catalog) {
  if (catalog != nullptr) {
    if (auto stats = catalog->GetTableStats(table.table_id); stats.has_value()) {
      return static_cast<double>(stats->row_count);
    }
  }
  return kDefaultTableRows;
}

double CostModel::EstimateSeqScanCost(double table_rows) noexcept {
  return std::max(0.0, table_rows) * 1.0;
}

double CostModel::EstimateIndexScanCost(double est_rows, bool no_extra_lookup,
                                        size_t range_count) noexcept {
  const double clamped = std::max(0.0, est_rows);
  const double seeks = static_cast<double>(std::max<size_t>(1, range_count));
  return clamped * (no_extra_lookup ? 1.2 : 4.0) + 2.0 * seeks;
}

double CostModel::EstimateIndexSpecSelectivity(const TableCatalogEntry& table,
                                               const IndexScanSpec& spec,
                                               const Catalog* catalog) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(table.table_id);
  }
  const double base_rows =
      (tbl_stats.has_value() && tbl_stats->row_count > 0)
          ? static_cast<double>(tbl_stats->row_count)
          : kDefaultTableRows;

  std::vector<uint32_t> key_cols;
  if (spec.index.has_value()) {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  } else {
    key_cols = table.pk_col_indices;
  }

  // Combine per-range selectivities using inclusion-exclusion independence so
  // overlapping multi-range OR/IN scans remain bounded cleanly in `[0, 1]`.
  double fail_prob = 1.0;
  for (const IndexScanRange& rng : spec.ranges) {
    const double rng_sel = EstimateSingleRangeSelectivity(
        table, key_cols, rng, tbl_stats, base_rows);
    fail_prob *= (1.0 - rng_sel);
  }
  return std::clamp(1.0 - fail_prob, 0.0, 1.0);
}

double CostModel::EstimateInljPerProbeRows(const TableCatalogEntry& table,
                                           const IndexScanSpec& spec,
                                           const Catalog* catalog) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  const double base_rows = EstimateSeqScanRows(table, catalog);
  const bool has_stats =
      (catalog != nullptr && catalog->GetTableStats(table.table_id).has_value());

  double sel = 0.0;
  if (has_stats) {
    sel = EstimateIndexSpecSelectivity(table, spec, catalog);
  } else {
    // Without table statistics, apply per-prefix equality selectivity (`0.1^m`)
    // so selective FK/PK equality probes accurately beat full-table HashJoin
    // while unfiltered large outer tables still prefer HashJoin.
    double fail_prob = 1.0;
    for (const IndexScanRange& rng : spec.ranges) {
      double r_sel = 1.0;
      if (rng.is_point_lookup) {
        r_sel = 1.0 / std::max(1.0, base_rows);
      } else {
        for (size_t i = 0; i < rng.eq_prefix_exprs.size(); ++i) {
          r_sel *= kDefaultEqSelectivity;
        }
        if (rng.range_low.has_value() || rng.range_high.has_value()) {
          r_sel *= kDefaultRangeSelectivity;
        }
      }
      fail_prob *= (1.0 - std::clamp(r_sel, 0.0, 1.0));
    }
    sel = std::clamp(1.0 - fail_prob, 0.0, 1.0);
  }

  double per_probe = base_rows * sel;
  if (spec.AllPointLookups()) {
    per_probe =
        std::min(per_probe, static_cast<double>(spec.ranges.size()));
  }
  return std::max(0.0, per_probe);
}

double CostModel::EstimateInljCost(const CostEstimate& outer_est,
                                   double per_probe_inner_rows,
                                   bool inner_no_extra_lookup,
                                   size_t inner_range_count, double out_rows,
                                   bool has_residual_filter) noexcept {
  const double outer_rows = std::max(0.0, outer_est.rows);
  const double clamped_inner = std::max(0.0, per_probe_inner_rows);
  const double seeks =
      static_cast<double>(std::max<size_t>(1, inner_range_count));
  const double row_factor =
      (inner_no_extra_lookup ? 1.2 : 4.0) + (has_residual_filter ? 0.5 : 0.0);
  const double per_probe_cost =
      clamped_inner * row_factor + kInljProbeSetupCost * seeks;
  return outer_est.cost + outer_rows * per_probe_cost +
         std::max(0.0, out_rows) * 0.2;
}

CostEstimate CostModel::EstimateJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join) {
  const double l_rows = std::max(0.0, left_est.rows);
  const double r_rows = std::max(0.0, right_est.rows);

  double out_rows = 0.0;
  if (join_type == JoinType::CROSS || condition == nullptr) {
    if (join_type == JoinType::SEMI) {
      out_rows = (r_rows > 0.0) ? l_rows : 0.0;
    } else if (join_type == JoinType::ANTI) {
      out_rows = (r_rows > 0.0) ? 0.0 : l_rows;
    } else {
      out_rows = l_rows * r_rows;
    }
  } else {
    // Split AND conjuncts into equi-join keys and residual filter predicates.
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(condition, &conjuncts);

    // Estimate left boundary from combined_sources by locating where left ends?
    // Note: an equi-join conjunct between two distinct columns `col_a = col_b`
    // uses `max(ndv_a, ndv_b)` regardless of left/right boundary!
    double total_sel = 1.0;
    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op == BinaryOp::EQ) {
          const auto* l_ref = UnwrapCastColumnRef(bin.left.get());
          const auto* r_ref = UnwrapCastColumnRef(bin.right.get());
          if (l_ref != nullptr && r_ref != nullptr &&
              l_ref->col_idx != r_ref->col_idx) {
            const auto* l_cs =
                (l_ref->col_idx < combined_sources.size() &&
                 combined_sources[l_ref->col_idx].col_stats.has_value())
                    ? &(*combined_sources[l_ref->col_idx].col_stats)
                    : nullptr;
            const auto* r_cs =
                (r_ref->col_idx < combined_sources.size() &&
                 combined_sources[r_ref->col_idx].col_stats.has_value())
                    ? &(*combined_sources[r_ref->col_idx].col_stats)
                    : nullptr;

            const double l_nf =
                (l_cs != nullptr) ? std::clamp(l_cs->null_frac, 0.0, 1.0) : 0.0;
            const double r_nf =
                (r_cs != nullptr) ? std::clamp(r_cs->null_frac, 0.0, 1.0) : 0.0;

            double ndv_max = 1.0;
            if (l_cs != nullptr && r_cs != nullptr) {
              ndv_max = static_cast<double>(
                  std::max<uint64_t>({1, l_cs->ndv, r_cs->ndv}));
            } else if (l_cs != nullptr) {
              ndv_max = std::max(
                  static_cast<double>(std::max<uint64_t>(1, l_cs->ndv)),
                  std::min(l_rows, r_rows));
            } else if (r_cs != nullptr) {
              ndv_max = std::max(
                  static_cast<double>(std::max<uint64_t>(1, r_cs->ndv)),
                  std::min(l_rows, r_rows));
            } else {
              ndv_max = std::max(1.0, std::max(l_rows, r_rows));
            }
            const double eq_sel = ((1.0 - l_nf) * (1.0 - r_nf)) / ndv_max;
            total_sel *= std::clamp(eq_sel, 0.0, 1.0);
            continue;
          }
        }
      }

      total_sel *= EstimateSelectivity(c, combined_sources);
    }

    const double inner_rows = l_rows * r_rows * total_sel;
    switch (join_type) {
      case JoinType::INNER:
      case JoinType::CROSS:
        out_rows = inner_rows;
        break;
      case JoinType::LEFT:
        out_rows = std::max(l_rows, inner_rows);
        break;
      case JoinType::RIGHT:
        out_rows = std::max(r_rows, inner_rows);
        break;
      case JoinType::FULL:
        out_rows = std::max(std::max(l_rows, r_rows), inner_rows);
        break;
      case JoinType::SEMI:
        out_rows = std::min(l_rows, std::max(0.0, inner_rows));
        break;
      case JoinType::ANTI:
        out_rows = std::max(0.0, l_rows - std::min(l_rows, std::max(0.0, inner_rows)));
        break;
    }
  }

  double step_cost = 0.0;
  if (is_hash_join) {
    const bool is_semi_anti =
        (join_type == JoinType::SEMI || join_type == JoinType::ANTI);
    const double build_rows = is_semi_anti ? r_rows : std::min(l_rows, r_rows);
    const double probe_rows = is_semi_anti ? l_rows : std::max(l_rows, r_rows);
    step_cost = left_est.cost + right_est.cost + build_rows * 1.5 +
                probe_rows * 1.0 + out_rows * 0.2;
  } else {
    step_cost = left_est.cost + right_est.cost + l_rows * r_rows * 0.5;
  }

  return CostEstimate{out_rows, step_cost};
}

CostEstimate CostModel::EstimateLogicalPlan(const LogicalPlanNode& node,
                                            const Catalog* catalog) {
  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      const double rows =
          get.table ? EstimateSeqScanRows(*get.table, catalog) : kDefaultTableRows;
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(node);
      const double rows = EstimateVirtualTableRows(vs.virtual_table, catalog);
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, 2.0};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      const double sel =
          EstimateIndexSpecSelectivity(*scan.table, scan.spec, catalog);
      double est_rows = base_rows * sel;
      if (scan.spec.AllPointLookups()) {
        est_rows = std::min(est_rows,
                            static_cast<double>(scan.spec.ranges.size()));
      }
      const bool no_extra =
          !scan.spec.index.has_value() || scan.spec.is_covering;
      return CostEstimate{
          est_rows,
          EstimateIndexScanCost(est_rows, no_extra, scan.spec.ranges.size())};
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(node);
      const double rows = static_cast<double>(vals.rows.size());
      return CostEstimate{rows, rows * 0.5};
    }

    case LogicalPlanKind::TABLE_FUNC:
      return CostEstimate{10.0, 5.0};

    case LogicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          const CostEstimate ce = EstimateLogicalPlan(*ch, catalog);
          total_rows += ce.rows;
          total_cost += ce.cost;
        }
      }
      return CostEstimate{total_rows, total_cost + total_rows * 0.05};
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*filter.children[0], catalog);
      const auto stat_map =
          ResolveLogicalColumnStatMap(*filter.children[0], catalog);
      const double sel =
          EstimateLogicalSelectivity(filter.predicate.get(), stat_map);
      return CostEstimate{child_est.rows * sel,
                          child_est.cost + child_est.rows * 0.1};
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*proj.children[0], catalog);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 0.05};
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      return EstimateLogicalPlan(*node.children[0], catalog);
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate l_est = EstimateLogicalPlan(*join.children[0], catalog);
      const CostEstimate r_est = EstimateLogicalPlan(*join.children[1], catalog);
      auto combined_stats =
          ResolveLogicalColumnStatMap(*join.children[0], catalog);
      auto r_stats = ResolveLogicalColumnStatMap(*join.children[1], catalog);
      for (auto& [b, src] : r_stats) {
        combined_stats.emplace(b, std::move(src));
      }

      const std::unordered_set<ColumnBinding> left_bindings(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_bindings(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());

      // Detect whether at least one equi-join pair spans left and right so DP
      // join ordering prices HashJoin vs NestedLoopJoin accurately.
      bool has_equi = false;
      if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(join.condition.get(), &conjuncts);
        for (const BoundExpr* c : conjuncts) {
          if (c == nullptr || c->kind != BoundExprKind::BINARY) {
            continue;
          }
          const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
          if (bin.op != BinaryOp::EQ) {
            continue;
          }
          std::unordered_set<ColumnBinding> lset;
          std::unordered_set<ColumnBinding> rset;
          CollectReferencedBindings(bin.left.get(), &lset);
          CollectReferencedBindings(bin.right.get(), &rset);

          auto all_in = [](const std::unordered_set<ColumnBinding>& refs,
                           const std::unordered_set<ColumnBinding>& side) {
            return !refs.empty() &&
                   std::all_of(refs.begin(), refs.end(),
                               [&](const ColumnBinding& b) {
                                 return side.contains(b);
                               });
          };
          if ((all_in(lset, left_bindings) && all_in(rset, right_bindings)) ||
              (all_in(lset, right_bindings) && all_in(rset, left_bindings))) {
            has_equi = true;
            break;
          }
        }
      }
      return EstimateLogicalJoinStep(join.join_type, l_est, r_est,
                                     join.condition.get(), combined_stats,
                                     has_equi);
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != LogicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0};
      }

      const CostEstimate outer_est =
          EstimateLogicalPlan(*inlj.children[0], catalog);
      const auto& inner_scan =
          static_cast<const LogicalIndexScan&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows =
          EstimateInljPerProbeRows(*inner_scan.table, inner_scan.spec, catalog);
      double residual_sel = 1.0;
      if (inlj.inner_residual_filter != nullptr) {
        const auto inner_stats =
            ResolveLogicalColumnStatMap(inner_scan, catalog);
        residual_sel *= EstimateLogicalSelectivity(
            inlj.inner_residual_filter.get(), inner_stats);
      }
      if (inlj.residual_condition != nullptr) {
        auto combined_stats =
            ResolveLogicalColumnStatMap(*inlj.children[0], catalog);
        auto inner_stats = ResolveLogicalColumnStatMap(inner_scan, catalog);
        for (auto& [b, src] : inner_stats) {
          combined_stats.emplace(b, std::move(src));
        }
        residual_sel *= EstimateLogicalSelectivity(
            inlj.residual_condition.get(), combined_stats);
      }

      const double matched_rows =
          outer_est.rows * per_probe_rows * std::clamp(residual_sel, 0.0, 1.0);
      double out_rows = matched_rows;
      if (inlj.join_type == JoinType::LEFT) {
        out_rows = std::max(outer_est.rows, matched_rows);
      } else if (inlj.join_type == JoinType::SEMI) {
        out_rows = std::min(outer_est.rows, std::max(0.0, matched_rows));
      } else if (inlj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0,
            outer_est.rows - std::min(outer_est.rows, std::max(0.0, matched_rows)));
      }

      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          out_rows, has_residual);
      return CostEstimate{out_rows, cost};
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*agg.children[0], catalog);
      if (agg.group_by.empty()) {
        return CostEstimate{1.0, child_est.cost + child_est.rows * 1.5};
      }
      const auto child_stats =
          ResolveLogicalColumnStatMap(*agg.children[0], catalog);
      double est_groups = 1.0;
      for (const auto& gb : agg.group_by) {
        if (const auto* ref = UnwrapCastColumnRef(gb.get())) {
          if (ref->binding.IsValid()) {
            const auto it = child_stats.find(ref->binding);
            if (it != child_stats.end() && it->second.col_stats.has_value()) {
              est_groups *= static_cast<double>(
                  std::max<uint64_t>(1, it->second.col_stats->ndv));
              continue;
            }
          }
        }
        est_groups *= 10.0;
      }
      const double out_rows = std::min(child_est.rows, est_groups);
      return CostEstimate{out_rows, child_est.cost + child_est.rows * 1.5};
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*sort.children[0], catalog);
      const double sort_cost =
          child_est.rows * std::log2(std::max(2.0, child_est.rows)) * 0.5;
      return CostEstimate{child_est.rows, child_est.cost + sort_cost};
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*lim.children[0], catalog);
      const double rem = EstimateLimitRows(child_est.rows, lim.limit.get(),
                                           lim.offset.get());
      return CostEstimate{rem, child_est.cost};
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(node);
      if (dist.children.empty() || dist.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*dist.children[0], catalog);
      return CostEstimate{child_est.rows * 0.7,
                          child_est.cost + child_est.rows * 1.2};
    }

    case LogicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*node.children[0], catalog);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 0.25};
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*node.children[0], catalog);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 2.0};
    }
  }

  return CostEstimate{1.0, 1.0};
}

CostEstimate CostModel::EstimatePhysicalNode(const PhysicalPlanNode& node,
                                             const Catalog* catalog) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      const double rows =
          scan.table ? EstimateSeqScanRows(*scan.table, catalog)
                     : kDefaultTableRows;
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const PhysicalVirtualScanNode&>(node);
      const double rows = EstimateVirtualTableRows(vs.virtual_table, catalog);
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, 2.0};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      const double sel =
          EstimateIndexSpecSelectivity(*scan.table, scan.spec, catalog);
      double est_rows = base_rows * sel;
      if (scan.spec.AllPointLookups()) {
        est_rows = std::min(est_rows,
                            static_cast<double>(scan.spec.ranges.size()));
      }
      const bool no_extra =
          !scan.spec.index.has_value() || scan.spec.is_covering;
      return CostEstimate{
          est_rows,
          EstimateIndexScanCost(est_rows, no_extra, scan.spec.ranges.size())};
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      const double rows = static_cast<double>(vals.rows.size());
      return CostEstimate{rows, rows * 0.5};
    }

    case PhysicalPlanKind::TABLE_FUNC:
      return CostEstimate{10.0, 5.0};

    case PhysicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          total_rows += ch->estimated_rows;
          total_cost += ch->estimated_cost;
        }
      }
      return CostEstimate{total_rows, total_cost + total_rows * 0.05};
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *filter.children[0];
      const auto col_srcs = ResolvePhysicalColumnSources(ch, catalog);
      const double sel =
          EstimateSelectivity(filter.predicate.get(), col_srcs);
      return CostEstimate{ch.estimated_rows * sel,
                          ch.estimated_cost + ch.estimated_rows * 0.1};
    }

    case PhysicalPlanKind::PROJECTION: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.05};
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& build = *hj.children[0];
      const PhysicalPlanNode& probe = *hj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost};

      // Reconstruct equi-pair selectivity over build_keys & probe_keys plus
      // optional residual condition over `hj.schema`.
      auto build_srcs = ResolvePhysicalColumnSources(build, catalog);
      auto probe_srcs = ResolvePhysicalColumnSources(probe, catalog);

      double total_sel = 1.0;
      const size_t n_keys = std::min(hj.build_keys.size(), hj.probe_keys.size());
      for (size_t i = 0; i < n_keys; ++i) {
        const auto* b_ref = UnwrapCastColumnRef(hj.build_keys[i].get());
        const auto* p_ref = UnwrapCastColumnRef(hj.probe_keys[i].get());
        const auto* b_cs =
            (b_ref != nullptr && b_ref->col_idx < build_srcs.size() &&
             build_srcs[b_ref->col_idx].col_stats.has_value())
                ? &(*build_srcs[b_ref->col_idx].col_stats)
                : nullptr;
        const auto* p_cs =
            (p_ref != nullptr && p_ref->col_idx < probe_srcs.size() &&
             probe_srcs[p_ref->col_idx].col_stats.has_value())
                ? &(*probe_srcs[p_ref->col_idx].col_stats)
                : nullptr;

        const double b_nf = b_cs ? std::clamp(b_cs->null_frac, 0.0, 1.0) : 0.0;
        const double p_nf = p_cs ? std::clamp(p_cs->null_frac, 0.0, 1.0) : 0.0;
        double ndv_max = 1.0;
        if (b_cs && p_cs) {
          ndv_max = static_cast<double>(
              std::max<uint64_t>({1, b_cs->ndv, p_cs->ndv}));
        } else if (b_cs) {
          ndv_max = std::max(
              static_cast<double>(std::max<uint64_t>(1, b_cs->ndv)),
              std::min(b_est.rows, p_est.rows));
        } else if (p_cs) {
          ndv_max = std::max(
              static_cast<double>(std::max<uint64_t>(1, p_cs->ndv)),
              std::min(b_est.rows, p_est.rows));
        } else {
          ndv_max = std::max(1.0, std::max(b_est.rows, p_est.rows));
        }
        total_sel *= std::clamp(((1.0 - b_nf) * (1.0 - p_nf)) / ndv_max, 0.0, 1.0);
      }

      if (hj.residual_condition != nullptr) {
        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
          std::vector<ColumnStatSource> cond_srcs;
          cond_srcs.reserve(probe_srcs.size() + build_srcs.size());
          cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                           probe_srcs.end());
          cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                           build_srcs.end());
          total_sel *=
              EstimateSelectivity(hj.residual_condition.get(), cond_srcs);
        } else {
          const auto out_srcs = ResolvePhysicalColumnSources(hj, catalog);
          total_sel *=
              EstimateSelectivity(hj.residual_condition.get(), out_srcs);
        }
      }

      const double inner_rows = b_est.rows * p_est.rows * total_sel;
      double out_rows = inner_rows;
      if (hj.join_type == JoinType::LEFT) {
        out_rows = std::max(b_est.rows, inner_rows);
      } else if (hj.join_type == JoinType::RIGHT) {
        out_rows = std::max(p_est.rows, inner_rows);
      } else if (hj.join_type == JoinType::FULL) {
        out_rows = std::max(std::max(b_est.rows, p_est.rows), inner_rows);
      } else if (hj.join_type == JoinType::SEMI) {
        out_rows = std::min(p_est.rows, std::max(0.0, inner_rows));
      } else if (hj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0, p_est.rows - std::min(p_est.rows, std::max(0.0, inner_rows)));
      }

      const double cost = b_est.cost + p_est.cost + b_est.rows * 1.5 +
                          p_est.rows * 1.0 + out_rows * 0.2;
      return CostEstimate{out_rows, cost};
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate l_est{nlj.children[0]->estimated_rows,
                               nlj.children[0]->estimated_cost};
      const CostEstimate r_est{nlj.children[1]->estimated_rows,
                               nlj.children[1]->estimated_cost};
      auto combined = ResolvePhysicalColumnSources(*nlj.children[0], catalog);
      auto r_srcs = ResolvePhysicalColumnSources(*nlj.children[1], catalog);
      combined.insert(combined.end(), r_srcs.begin(), r_srcs.end());
      return EstimateJoinStep(nlj.join_type, l_est, r_est, nlj.condition.get(),
                              combined, /*is_hash_join=*/false);
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != PhysicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0};
      }

      const CostEstimate outer_est{inlj.children[0]->estimated_rows,
                                   inlj.children[0]->estimated_cost};
      const auto& inner_scan =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows =
          EstimateInljPerProbeRows(*inner_scan.table, inner_scan.spec, catalog);
      double residual_sel = 1.0;
      if (inlj.inner_residual_filter != nullptr) {
        const auto inner_srcs =
            ResolvePhysicalColumnSources(inner_scan, catalog);
        residual_sel *=
            EstimateSelectivity(inlj.inner_residual_filter.get(), inner_srcs);
      }
      if (inlj.residual_condition != nullptr) {
        auto combined = ResolvePhysicalColumnSources(*inlj.children[0], catalog);
        auto inner_srcs = ResolvePhysicalColumnSources(inner_scan, catalog);
        combined.insert(combined.end(), inner_srcs.begin(), inner_srcs.end());
        residual_sel *=
            EstimateSelectivity(inlj.residual_condition.get(), combined);
      }

      const double matched_rows =
          outer_est.rows * per_probe_rows * std::clamp(residual_sel, 0.0, 1.0);
      double out_rows = matched_rows;
      if (inlj.join_type == JoinType::LEFT) {
        out_rows = std::max(outer_est.rows, matched_rows);
      } else if (inlj.join_type == JoinType::SEMI) {
        out_rows = std::min(outer_est.rows, std::max(0.0, matched_rows));
      } else if (inlj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0,
            outer_est.rows - std::min(outer_est.rows, std::max(0.0, matched_rows)));
      }

      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          out_rows, has_residual);
      return CostEstimate{out_rows, cost};
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0};
      }
      const PhysicalPlanNode& ch = *agg.children[0];
      if (agg.group_by.empty()) {
        return CostEstimate{1.0, ch.estimated_cost + ch.estimated_rows * 1.5};
      }
      const auto ch_srcs = ResolvePhysicalColumnSources(ch, catalog);
      double est_groups = 1.0;
      for (const auto& gb : agg.group_by) {
        if (const auto* ref = UnwrapCastColumnRef(gb.get())) {
          if (ref->col_idx < ch_srcs.size() &&
              ch_srcs[ref->col_idx].col_stats.has_value()) {
            est_groups *= static_cast<double>(
                std::max<uint64_t>(1, ch_srcs[ref->col_idx].col_stats->ndv));
            continue;
          }
        }
        est_groups *= 10.0;
      }
      const double out_rows = std::min(ch.estimated_rows, est_groups);
      return CostEstimate{out_rows,
                          ch.estimated_cost + ch.estimated_rows * 1.5};
    }

    case PhysicalPlanKind::SORT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const double sort_cost =
          ch.estimated_rows * std::log2(std::max(2.0, ch.estimated_rows)) * 0.5;
      return CostEstimate{ch.estimated_rows, ch.estimated_cost + sort_cost};
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *lim.children[0];
      const double rem = EstimateLimitRows(ch.estimated_rows, lim.limit.get(),
                                           lim.offset.get());
      return CostEstimate{rem, ch.estimated_cost};
    }

    case PhysicalPlanKind::DISTINCT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows * 0.7,
                          ch.estimated_cost + ch.estimated_rows * 1.2};
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.25};
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 2.0};
    }
  }

  return CostEstimate{1.0, 1.0};
}

// -----------------------------------------------------------------------------
// Position-Independent Logical Column-Binding Cost Estimation (P1.1)
// -----------------------------------------------------------------------------

namespace {

struct LogicalColComparison {
  ColumnBinding binding;
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

std::optional<LogicalColComparison> ExtractLogicalColConstComparison(
    const BoundBinaryExpr& bin) noexcept {
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundConstantExpr* const_expr = nullptr;
  BinaryOp op = bin.op;

  if ((col_ref = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             (col_ref = UnwrapCastColumnRef(bin.right.get())) != nullptr) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    op = FlipCmpOp(bin.op);
  } else {
    return std::nullopt;
  }

  if (!col_ref->binding.IsValid()) {
    return std::nullopt;
  }

  return LogicalColComparison{col_ref->binding, op, const_expr->value};
}

const ColumnStats* FindLogicalStats(
    ColumnBinding binding, const LogicalColumnStatMap& col_sources) noexcept {
  if (!binding.IsValid()) {
    return nullptr;
  }
  const auto it = col_sources.find(binding);
  if (it == col_sources.end() || !it->second.col_stats.has_value()) {
    return nullptr;
  }
  return &(*it->second.col_stats);
}

double EstimateLogicalEqualitySelectivity(
    ColumnBinding binding, const Value& constant,
    const LogicalColumnStatMap& col_sources) {
  if (constant.IsNull()) {
    return 0.0;
  }
  if (const ColumnStats* cs = FindLogicalStats(binding, col_sources);
      cs != nullptr) {
    const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
    const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
    return std::clamp(non_null / ndv, 0.0, 1.0);
  }
  return CostModel::kDefaultEqSelectivity;
}

double EstimateLogicalSingleComparisonSelectivity(
    const BoundBinaryExpr& bin, const LogicalColumnStatMap& col_sources) {
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  auto cmp_opt = ExtractLogicalColConstComparison(bin);
  if (!cmp_opt.has_value()) {
    // Dynamic scalar bound (`col <op> $1`, `col <op> outer#x`, etc.) uses the
    // logical column's NDV / `null_frac` so CBO prices parameterized index
    // scans accurately against `SeqScan`.
    const BoundColumnRefExpr* dyn_col = nullptr;
    BinaryOp dyn_op = bin.op;
    if ((dyn_col = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
        !HasLocalColumnRef(bin.right.get())) {
      // `col <op> dynamic_expr`
    } else if ((dyn_col = UnwrapCastColumnRef(bin.right.get())) != nullptr &&
               !HasLocalColumnRef(bin.left.get())) {
      dyn_op = FlipCmpOp(bin.op);
    } else {
      dyn_col = nullptr;
    }

    const ColumnStats* dyn_cs =
        (dyn_col != nullptr)
            ? FindLogicalStats(dyn_col->binding, col_sources)
            : nullptr;
    return EstimateDynamicComparisonSelectivity(dyn_op, dyn_cs);
  }

  const LogicalColComparison& cmp = *cmp_opt;
  if (cmp.constant.IsNull()) {
    return 0.0;
  }

  const ColumnStats* cs = FindLogicalStats(cmp.binding, col_sources);

  switch (cmp.op) {
    case BinaryOp::EQ:
      return EstimateLogicalEqualitySelectivity(cmp.binding, cmp.constant,
                                                col_sources);

    case BinaryOp::NEQ:
      return std::clamp(
          1.0 - EstimateLogicalEqualitySelectivity(cmp.binding, cmp.constant,
                                                   col_sources),
          0.0, 1.0);

    case BinaryOp::LT:
    case BinaryOp::LTE: {
      if (cs == nullptr) {
        return CostModel::kDefaultRangeSelectivity;
      }
      const auto d = NumericLikeToDouble(cmp.constant);
      if (!d.has_value()) {
        return std::clamp(1.0 - cs->null_frac, 0.0, 1.0) *
               CostModel::kDefaultRangeSelectivity;
      }
      return EstimateRangeFraction(*cs, std::nullopt, true, d,
                                   cmp.op == BinaryOp::LTE);
    }

    case BinaryOp::GT:
    case BinaryOp::GTE: {
      if (cs == nullptr) {
        return CostModel::kDefaultRangeSelectivity;
      }
      const auto d = NumericLikeToDouble(cmp.constant);
      if (!d.has_value()) {
        return std::clamp(1.0 - cs->null_frac, 0.0, 1.0) *
               CostModel::kDefaultRangeSelectivity;
      }
      return EstimateRangeFraction(*cs, d, cmp.op == BinaryOp::GTE,
                                   std::nullopt, true);
    }

    case BinaryOp::LIKE:
      if (bin.right != nullptr && bin.right->kind == BoundExprKind::CONSTANT &&
          cmp.constant.Type().id == TypeId::TEXT) {
        return EstimatePrefixLikeSelectivity(cmp.constant.GetText(), cs);
      }
      return CostModel::kDefaultRangeSelectivity;

    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
      return CostModel::kDefaultRangeSelectivity;

    default:
      return CostModel::kDefaultOtherSelectivity;
  }
}

LogicalColumnStatMap BuildLogicalScanStatMap(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const Catalog* catalog) {
  LogicalColumnStatMap out;
  const auto sources =
      BuildScanColumnSources(table, projected_col_indices, catalog);
  out.reserve(projected_col_indices.size());
  for (size_t i = 0; i < projected_col_indices.size() && i < sources.size();
       ++i) {
    out.emplace(ColumnBinding{table_index, projected_col_indices[i]},
                sources[i]);
  }
  return out;
}

}  // namespace

double CostModel::EstimateLogicalSelectivity(
    const BoundExpr* predicate, const LogicalColumnStatMap& col_sources) {
  if (predicate == nullptr) {
    return 1.0;
  }

  switch (predicate->kind) {
    case BoundExprKind::CONSTANT: {
      const Value& v =
          static_cast<const BoundConstantExpr&>(*predicate).value;
      if (v.IsNull() || v.Type().id != TypeId::BOOLEAN) {
        return 0.0;
      }
      return v.GetBool() ? 1.0 : 0.0;
    }

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*predicate);
      if (const ColumnStats* cs = FindLogicalStats(ref.binding, col_sources);
          cs != nullptr) {
        const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
        return non_null * 0.5;
      }
      return kDefaultOtherSelectivity;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*predicate);
      if (b.op == BoolOp::NOT) {
        if (b.args.empty()) {
          return kDefaultOtherSelectivity;
        }
        return std::clamp(
            1.0 - EstimateLogicalSelectivity(b.args[0].get(), col_sources), 0.0,
            1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(predicate, &conjuncts);
        return EstimateLogicalAndConjunctsSelectivity(conjuncts, col_sources);
      }
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *= (1.0 - EstimateLogicalSelectivity(arg.get(), col_sources));
      }
      return std::clamp(1.0 - fail_prob, 0.0, 1.0);
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*predicate);
      if (const auto* ref = UnwrapCastColumnRef(nt.arg.get())) {
        if (const ColumnStats* cs = FindLogicalStats(ref->binding, col_sources);
            cs != nullptr) {
          const double nf = std::clamp(cs->null_frac, 0.0, 1.0);
          return (nt.op == NullTestOp::IS_NULL) ? nf : (1.0 - nf);
        }
      }
      return (nt.op == NullTestOp::IS_NULL)
                 ? kDefaultNullTestSelectivity
                 : (1.0 - kDefaultNullTestSelectivity);
    }

    case BoundExprKind::BINARY:
      return EstimateLogicalSingleComparisonSelectivity(
          static_cast<const BoundBinaryExpr&>(*predicate), col_sources);

    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::SUBQUERY:
    case BoundExprKind::CAST:
    case BoundExprKind::CASE:
    case BoundExprKind::COALESCE:
    case BoundExprKind::SCALAR_FUNC:
    case BoundExprKind::UNARY:
    case BoundExprKind::AGGREGATE:
      return kDefaultOtherSelectivity;
  }

  return kDefaultOtherSelectivity;
}

double CostModel::EstimateLogicalAndConjunctsSelectivity(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources) {
  if (conjuncts.empty()) {
    return 1.0;
  }

  std::unordered_map<ColumnBinding, ColumnIntervalAccum> intervals;
  double other_sel = 1.0;

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt = ExtractLogicalColConstComparison(bin);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE)) {
        const ColumnStats* cs = FindLogicalStats(cmp_opt->binding, col_sources);
        const auto d = NumericLikeToDouble(cmp_opt->constant);
        if (cs != nullptr && cs->min_val.has_value() &&
            cs->max_val.has_value() && d.has_value()) {
          auto& acc = intervals[cmp_opt->binding];
          if (cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE) {
            const bool inc = (cmp_opt->op == BinaryOp::GTE);
            if (!acc.has_low || *d > acc.low_val ||
                (*d == acc.low_val && !inc && acc.low_inc)) {
              acc.has_low = true;
              acc.low_val = *d;
              acc.low_inc = inc;
            }
          } else {
            const bool inc = (cmp_opt->op == BinaryOp::LTE);
            if (!acc.has_high || *d < acc.high_val ||
                (*d == acc.high_val && !inc && acc.high_inc)) {
              acc.has_high = true;
              acc.high_val = *d;
              acc.high_inc = inc;
            }
          }
          continue;
        }
      }
    }

    other_sel *= EstimateLogicalSelectivity(c, col_sources);
  }

  double range_sel = 1.0;
  for (const auto& [binding, acc] : intervals) {
    const ColumnStats* cs = FindLogicalStats(binding, col_sources);
    if (cs == nullptr) {
      continue;
    }
    const std::optional<double> lo =
        acc.has_low ? std::optional<double>{acc.low_val} : std::nullopt;
    const std::optional<double> hi =
        acc.has_high ? std::optional<double>{acc.high_val} : std::nullopt;
    range_sel *= EstimateRangeFraction(*cs, lo, acc.low_inc, hi, acc.high_inc);
  }

  return std::clamp(other_sel * range_sel, 0.0, 1.0);
}

LogicalColumnStatMap CostModel::ResolveLogicalColumnStatMap(
    const LogicalPlanNode& node, const Catalog* catalog) {
  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      if (get.table == nullptr) {
        return {};
      }
      return BuildLogicalScanStatMap(get.table_index, *get.table,
                                     get.projected_col_indices, catalog);
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      return BuildLogicalScanStatMap(scan.table_index, *scan.table,
                                     scan.projected_col_indices, catalog);
    }

    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::UNION:
      return {};

    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS:
      if (!node.children.empty() && node.children[0] != nullptr) {
        return ResolveLogicalColumnStatMap(*node.children[0], catalog);
      }
      return {};

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return {};
      }
      const LogicalPlanNode& child = *node.children[0];
      const auto child_map = ResolveLogicalColumnStatMap(child, catalog);
      LogicalColumnStatMap out;
      out.reserve(node.bindings.size());
      for (size_t i = 0; i < node.bindings.size() && i < child.bindings.size();
           ++i) {
        if (const auto it = child_map.find(child.bindings[i]);
            it != child_map.end()) {
          out.emplace(node.bindings[i], it->second);
        }
      }
      return out;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      LogicalColumnStatMap child_map;
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        child_map = ResolveLogicalColumnStatMap(*proj.children[0], catalog);
      }
      LogicalColumnStatMap out;
      out.reserve(proj.expressions.size());
      for (size_t i = 0;
           i < proj.expressions.size() && i < proj.bindings.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(proj.expressions[i].get())) {
          if (const auto it = child_map.find(ref->binding);
              it != child_map.end()) {
            out.emplace(proj.bindings[i], it->second);
          }
        }
      }
      return out;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      LogicalColumnStatMap child_map;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_map = ResolveLogicalColumnStatMap(*agg.children[0], catalog);
      }
      LogicalColumnStatMap out;
      out.reserve(agg.group_by.size());
      for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
           ++i) {
        if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
          if (const auto it = child_map.find(ref->binding);
              it != child_map.end()) {
            out.emplace(agg.bindings[i], it->second);
          }
        }
      }
      return out;
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return {};
      }
      auto out = ResolveLogicalColumnStatMap(*join.children[0], catalog);
      if (join.join_type == JoinType::SEMI ||
          join.join_type == JoinType::ANTI) {
        return out;
      }
      auto r_map = ResolveLogicalColumnStatMap(*join.children[1], catalog);
      for (auto& [k, v] : r_map) {
        out.emplace(k, std::move(v));
      }
      return out;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return {};
      }
      auto out = ResolveLogicalColumnStatMap(*inlj.children[0], catalog);
      if (inlj.join_type == JoinType::SEMI ||
          inlj.join_type == JoinType::ANTI) {
        return out;
      }
      auto inner_map = ResolveLogicalColumnStatMap(*inlj.children[1], catalog);
      for (auto& [k, v] : inner_map) {
        out.emplace(k, std::move(v));
      }
      return out;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return {};
  }

  return {};
}

CostEstimate CostModel::EstimateLogicalJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join) {
  const double l_rows = std::max(0.0, left_est.rows);
  const double r_rows = std::max(0.0, right_est.rows);

  double out_rows = 0.0;
  if (join_type == JoinType::CROSS || condition == nullptr) {
    if (join_type == JoinType::SEMI) {
      out_rows = (r_rows > 0.0) ? l_rows : 0.0;
    } else if (join_type == JoinType::ANTI) {
      out_rows = (r_rows > 0.0) ? 0.0 : l_rows;
    } else {
      out_rows = l_rows * r_rows;
    }
  } else {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(condition, &conjuncts);

    double total_sel = 1.0;
    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op == BinaryOp::EQ) {
          const auto* l_ref = UnwrapCastColumnRef(bin.left.get());
          const auto* r_ref = UnwrapCastColumnRef(bin.right.get());
          if (l_ref != nullptr && r_ref != nullptr &&
              l_ref->binding.IsValid() && r_ref->binding.IsValid() &&
              l_ref->binding != r_ref->binding) {
            const ColumnStats* l_cs =
                FindLogicalStats(l_ref->binding, combined_sources);
            const ColumnStats* r_cs =
                FindLogicalStats(r_ref->binding, combined_sources);

            const double l_nf =
                (l_cs != nullptr) ? std::clamp(l_cs->null_frac, 0.0, 1.0) : 0.0;
            const double r_nf =
                (r_cs != nullptr) ? std::clamp(r_cs->null_frac, 0.0, 1.0) : 0.0;

            double ndv_max = 1.0;
            if (l_cs != nullptr && r_cs != nullptr) {
              ndv_max = static_cast<double>(
                  std::max<uint64_t>({1, l_cs->ndv, r_cs->ndv}));
            } else if (l_cs != nullptr) {
              ndv_max = std::max(
                  static_cast<double>(std::max<uint64_t>(1, l_cs->ndv)),
                  std::min(l_rows, r_rows));
            } else if (r_cs != nullptr) {
              ndv_max = std::max(
                  static_cast<double>(std::max<uint64_t>(1, r_cs->ndv)),
                  std::min(l_rows, r_rows));
            } else {
              ndv_max = std::max(1.0, std::max(l_rows, r_rows));
            }
            const double eq_sel = ((1.0 - l_nf) * (1.0 - r_nf)) / ndv_max;
            total_sel *= std::clamp(eq_sel, 0.0, 1.0);
            continue;
          }
        }
      }

      total_sel *= EstimateLogicalSelectivity(c, combined_sources);
    }

    const double inner_rows = l_rows * r_rows * total_sel;
    switch (join_type) {
      case JoinType::INNER:
      case JoinType::CROSS:
        out_rows = inner_rows;
        break;
      case JoinType::LEFT:
        out_rows = std::max(l_rows, inner_rows);
        break;
      case JoinType::RIGHT:
        out_rows = std::max(r_rows, inner_rows);
        break;
      case JoinType::FULL:
        out_rows = std::max(std::max(l_rows, r_rows), inner_rows);
        break;
      case JoinType::SEMI:
        out_rows = std::min(l_rows, std::max(0.0, inner_rows));
        break;
      case JoinType::ANTI:
        out_rows =
            std::max(0.0, l_rows - std::min(l_rows, std::max(0.0, inner_rows)));
        break;
    }
  }

  double step_cost = 0.0;
  if (is_hash_join) {
    const bool is_semi_anti =
        (join_type == JoinType::SEMI || join_type == JoinType::ANTI);
    const double build_rows = is_semi_anti ? r_rows : std::min(l_rows, r_rows);
    const double probe_rows = is_semi_anti ? l_rows : std::max(l_rows, r_rows);
    step_cost = left_est.cost + right_est.cost + build_rows * 1.5 +
                probe_rows * 1.0 + out_rows * 0.2;
  } else {
    step_cost = left_est.cost + right_est.cost + l_rows * r_rows * 0.5;
  }

  return CostEstimate{out_rows, step_cost};
}

}  // namespace rocksql
