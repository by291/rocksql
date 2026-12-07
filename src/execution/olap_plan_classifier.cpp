// =============================================================================
// execution/olap_plan_classifier.cpp — Deterministic Heavy-OLAP Plan Classifier
// =============================================================================
//
// Walks a compiled `PhysicalPlanNode` tree to distinguish lightweight OLTP
// queries from heavy analytical (OLAP) plans that must coordinate through
// `OlapAdmissionGate` and relinquish `MemoryClass::OLTP_SHIELDED` headroom.
// =============================================================================

#include "execution/olap_plan_classifier.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>

#include "planner/physical_expr.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {
namespace {

// Extracts a non-negative integer constant from a `PhysicalExpr` (used to cap
// effective scan rows under a constant `PhysicalLimitNode`).
std::optional<double> TryExtractConstNonNegLimit(
    const PhysicalExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != PhysicalExprKind::CONSTANT) {
    return std::nullopt;
  }

  const auto& c = static_cast<const PhysicalConstantExpr&>(*expr);
  if (c.value.IsNull()) {
    return std::nullopt;
  }

  switch (c.value.Type().id) {
    case TypeId::INT4:
      return static_cast<double>(std::max<int32_t>(0, c.value.GetInt4()));
    case TypeId::INT8:
      return static_cast<double>(std::max<int64_t>(0, c.value.GetInt8()));
    default:
      return std::nullopt;
  }
}

struct OlapPlanSummary {
  bool has_heavy_scan = false;
  bool has_analytical_op = false;
  double max_scan_effective_rows = 0.0;
};

void InspectPlanForOlap(const PhysicalPlanNode& node, double min_parallel_rows,
                        std::optional<double> limit_cap,
                        OlapPlanSummary* out) noexcept {
  // Propagate an enclosing constant `LIMIT + OFFSET` downward ONLY through
  // unfiltered pass-through operators (`LIMIT`, `PROJECTION`) so
  // `SELECT * FROM big_table LIMIT 5` is never misclassified as Heavy OLAP,
  // while `SELECT * FROM big_table WHERE rare = 1 LIMIT 5` or `ORDER BY ...
  // LIMIT 5` still accounts for scanning the full input.
  std::optional<double> child_cap = std::nullopt;

  switch (node.kind) {
    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      auto lim_opt = TryExtractConstNonNegLimit(lim.limit.get());
      if (lim_opt.has_value()) {
        double off = 0.0;
        if (lim.offset != nullptr) {
          auto off_opt = TryExtractConstNonNegLimit(lim.offset.get());
          if (off_opt.has_value()) {
            off = *off_opt;
          } else {
            // Dynamic OFFSET disables constant row capping.
            lim_opt.reset();
          }
        }
        if (lim_opt.has_value()) {
          const double bound = *lim_opt + off;
          child_cap =
              limit_cap.has_value() ? std::min(*limit_cap, bound) : bound;
        }
      } else {
        child_cap = limit_cap;
      }
      break;
    }

    case PhysicalPlanKind::PROJECTION:
      child_cap = limit_cap;
      break;

    case PhysicalPlanKind::SEQ_SCAN:
    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      double eff_rows = std::max(0.0, node.estimated_rows);
      if (limit_cap.has_value()) {
        eff_rows = std::min(eff_rows, *limit_cap);
      }
      out->max_scan_effective_rows =
          std::max(out->max_scan_effective_rows, eff_rows);
      if (eff_rows >= min_parallel_rows) {
        out->has_heavy_scan = true;
      }
      break;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      // Point lookups (`estimated_rows <= 2`) are always OLTP; only wide range
      // index scans contribute toward Heavy OLAP classification.
      double eff_rows = std::max(0.0, node.estimated_rows);
      if (limit_cap.has_value()) {
        eff_rows = std::min(eff_rows, *limit_cap);
      }
      if (eff_rows > 2.0) {
        out->max_scan_effective_rows =
            std::max(out->max_scan_effective_rows, eff_rows);
        if (eff_rows >= min_parallel_rows) {
          out->has_heavy_scan = true;
        }
      }
      break;
    }

    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case PhysicalPlanKind::RANGE_JOIN:
    case PhysicalPlanKind::ASOF_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::STREAM_AGG:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::RECURSIVE_UNION:
      out->has_analytical_op = true;
      break;

    default:
      break;
  }

  for (const auto& child : node.children) {
    if (child != nullptr) {
      InspectPlanForOlap(*child, min_parallel_rows, child_cap, out);
    }
  }
}

}  // namespace

bool IsHeavyOlapPlan(const PhysicalPlanNode& root,
                     double min_parallel_rows) noexcept {
  const double eff_threshold = std::max(1.0, min_parallel_rows);

  OlapPlanSummary summary;
  InspectPlanForOlap(root, eff_threshold, std::nullopt, &summary);

  if (summary.has_heavy_scan) {
    return true;
  }
  if (summary.has_analytical_op && root.estimated_cost >= 10000.0 &&
      summary.max_scan_effective_rows >= 1024.0) {
    return true;
  }
  return false;
}

}  // namespace rocksql
