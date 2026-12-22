// =============================================================================
// optimizer/logical_planner_gapfill.cpp — LogicalGapfill Stage Builder
// =============================================================================

#include "optimizer/logical_planner_gapfill.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"

namespace rocksql::optimizer_detail {

void BuildGapfillStage(const BoundSelect& sel,
                       std::unique_ptr<LogicalPlanNode>* plan,
                       std::vector<std::unique_ptr<BoundExpr>>* proj_exprs,
                       std::unique_ptr<BoundExpr>* having_expr,
                       std::vector<BoundOrderByItem>* order_items,
                       std::vector<std::unique_ptr<BoundWindowExpr>>* windows) {
  if (!sel.gapfill_spec.has_value() || plan == nullptr || *plan == nullptr) {
    return;
  }

  const BoundGapfillSpec& spec = *sel.gapfill_spec;
  LogicalPlanNode& agg_node = **plan;

  if (spec.bucket_group_by_idx >= agg_node.bindings.size()) {
    return;
  }

  const ColumnBinding bucket_binding =
      agg_node.bindings[spec.bucket_group_by_idx];
  std::vector<ColumnBinding> group_key_bindings;
  const size_t n_groups =
      std::min(sel.group_by.size(), agg_node.bindings.size());
  group_key_bindings.reserve(n_groups > 0 ? n_groups - 1 : 0);
  for (size_t i = 0; i < n_groups; ++i) {
    if (i != spec.bucket_group_by_idx) {
      group_key_bindings.push_back(agg_node.bindings[i]);
    }
  }

  const uint64_t gapfill_table_index = AllocateTableIndex();
  std::vector<LogicalGapfillFillSpec> fill_specs;
  std::vector<std::unique_ptr<BoundGapfillExpr>> seen_exprs;

  // Replaces every `BoundGapfillExpr` in `root` with a `BoundColumnRefExpr`
  // bound to `{gapfill_table_index, slot}`, deduplicating identical `locf` /
  // `interpolate` calls across `SELECT`, `HAVING`, `ORDER BY`, and `WINDOW`.
  auto rewrite_gapfill_refs = [&](std::unique_ptr<BoundExpr>& root) {
    if (root == nullptr) {
      return;
    }
    TransformBoundExpr(root, [&](std::unique_ptr<BoundExpr>& node) {
      if (node == nullptr || node->kind != BoundExprKind::GAPFILL_FUNC) {
        return VisitControl::CONTINUE;
      }

      const auto& gf = static_cast<const BoundGapfillExpr&>(*node);
      size_t slot = seen_exprs.size();
      for (size_t i = 0; i < seen_exprs.size(); ++i) {
        if (seen_exprs[i] != nullptr && BoundExprEquals(*seen_exprs[i], gf)) {
          slot = i;
          break;
        }
      }

      if (slot == seen_exprs.size()) {
        const std::string col_name =
            (gf.func_kind == GapfillFuncKind::LOCF ? "locf_" : "interpolate_") +
            std::to_string(slot);
        ColumnBinding out_binding{gapfill_table_index,
                                  static_cast<uint32_t>(slot)};
        seen_exprs.push_back(gf.CloneGapfill());
        fill_specs.push_back(LogicalGapfillFillSpec{
            .output_binding = out_binding,
            .func_kind = gf.func_kind,
            .treat_null_as_missing = gf.treat_null_as_missing,
            .input_expr = gf.arg ? gf.arg->Clone() : nullptr,
            .col_name = col_name,
        });
      }

      const LogicalGapfillFillSpec& fs = fill_specs[slot];
      node = std::make_unique<BoundColumnRefExpr>(fs.output_binding,
                                                  gf.return_type, fs.col_name);
      return VisitControl::SKIP_CHILDREN;
    });
  };

  if (proj_exprs != nullptr) {
    for (auto& expr : *proj_exprs) {
      rewrite_gapfill_refs(expr);
    }
  }
  if (having_expr != nullptr) {
    rewrite_gapfill_refs(*having_expr);
  }
  if (order_items != nullptr) {
    for (BoundOrderByItem& ob : *order_items) {
      rewrite_gapfill_refs(ob.expr);
    }
  }
  if (windows != nullptr) {
    for (auto& w : *windows) {
      if (w == nullptr) {
        continue;
      }
      for (auto& a : w->args) {
        rewrite_gapfill_refs(a);
      }
      rewrite_gapfill_refs(w->filter_expr);
      for (auto& p : w->partition_by) {
        rewrite_gapfill_refs(p);
      }
      for (auto& ob : w->order_by) {
        rewrite_gapfill_refs(ob.expr);
      }
    }
  }

  *plan = std::make_unique<LogicalGapfill>(
      bucket_binding, std::move(group_key_bindings),
      spec.width_expr ? spec.width_expr->Clone() : nullptr,
      spec.start_expr ? spec.start_expr->Clone() : nullptr,
      spec.finish_expr ? spec.finish_expr->Clone() : nullptr,
      spec.origin_expr ? spec.origin_expr->Clone() : nullptr,
      spec.offset_expr ? spec.offset_expr->Clone() : nullptr,
      spec.timezone_expr ? spec.timezone_expr->Clone() : nullptr,
      spec.start_exclusive, spec.finish_inclusive, std::move(fill_specs),
      std::move(*plan), gapfill_table_index);
}

}  // namespace rocksql::optimizer_detail
