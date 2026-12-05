// =============================================================================
// optimizer/runtime_filter_pushdown.cpp — HashJoin Runtime Filter Pushdown
// =============================================================================
//
// Post-lowering pass that traces HashJoin equi-join probe keys down to
// eligible SeqScan / IndexScan / MultiIndexScan probe leaves and attaches
// Runtime Bloom & Min/Max Filter producers/probes.
// =============================================================================

#include "optimizer/physical_optimizer_internal.hpp"

#include <cstdint>
#include <optional>
#include <vector>

#include "binder/bound_expr.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using optimizer_detail::ExprHasVolatileOrSubquery;

// Traces non-null-safe equi-join probe keys from probe-filtering `HashJoin`s
// (`INNER`, `SEMI`, Build-outer `LEFT`) down to Probe-side `SeqScan` /
// `IndexScan` leaves, attaching immutable `RuntimeFilterBuildSpec` and
// `RuntimeFilterProbeSpec` descriptors. Enforces strict C6 nullability and
// `SINGLE` `21000` safety across nested `HashJoin` nodes.
struct RfTargetScan {
  PhysicalPlanNode* scan_node = nullptr;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;
};

std::optional<RfTargetScan> TraceProbeColumnToScan(
    PhysicalPlanNode* node, uint32_t col_idx,
    const LogicalType& expected_type) {
  while (node != nullptr) {
    switch (node->kind) {
      case PhysicalPlanKind::SEQ_SCAN: {
        auto& scan = static_cast<PhysicalSeqScanNode&>(*node);
        if (col_idx >= scan.schema.size() ||
            col_idx >= scan.projected_col_indices.size()) {
          return std::nullopt;
        }
        if (scan.schema[col_idx].type != expected_type) {
          return std::nullopt;
        }
        return RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]};
      }

      case PhysicalPlanKind::INDEX_SCAN: {
        auto& scan = static_cast<PhysicalIndexScanNode&>(*node);
        if (col_idx >= scan.schema.size() ||
            col_idx >= scan.projected_col_indices.size()) {
          return std::nullopt;
        }
        if (scan.schema[col_idx].type != expected_type) {
          return std::nullopt;
        }
        return RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]};
      }

      case PhysicalPlanKind::MULTI_INDEX_SCAN: {
        auto& scan = static_cast<PhysicalMultiIndexScanNode&>(*node);
        if (col_idx >= scan.schema.size() ||
            col_idx >= scan.projected_col_indices.size()) {
          return std::nullopt;
        }
        if (scan.schema[col_idx].type != expected_type) {
          return std::nullopt;
        }
        return RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]};
      }

      case PhysicalPlanKind::FILTER: {
        const auto& filt = static_cast<const PhysicalFilterNode&>(*node);
        if (filt.children.size() != 1) {
          return std::nullopt;
        }
        // Never push a Runtime Filter below a filter containing a `VOLATILE`
        // scalar function or `BoundSubqueryExpr`, which could alter side-effect
        // invocation counts (e.g. `nextval()`).
        if (filt.predicate != nullptr &&
            AnyBoundExpr(*filt.predicate, [](const BoundExpr& e) {
              if (e.kind == BoundExprKind::SUBQUERY) {
                return true;
              }
              if (e.kind == BoundExprKind::SCALAR_FUNC) {
                const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
                return sf.func != nullptr &&
                       sf.func->volatility == FunctionVolatility::VOLATILE;
              }
              return false;
            })) {
          return std::nullopt;
        }
        node = filt.children[0].get();
        continue;
      }

      case PhysicalPlanKind::PROJECTION: {
        auto& proj = static_cast<PhysicalProjectionNode&>(*node);
        if (proj.children.size() != 1 || col_idx >= proj.expressions.size() ||
            proj.expressions[col_idx] == nullptr ||
            proj.expressions[col_idx]->kind != BoundExprKind::COLUMN_REF) {
          return std::nullopt;
        }
        // Never push a Runtime Filter below a projection evaluating ANY
        // `VOLATILE` scalar function or `BoundSubqueryExpr` (e.g. `nextval()`).
        for (const auto& expr : proj.expressions) {
          if (expr != nullptr &&
              AnyBoundExpr(*expr, [](const BoundExpr& e) {
                if (e.kind == BoundExprKind::SUBQUERY) {
                  return true;
                }
                if (e.kind == BoundExprKind::SCALAR_FUNC) {
                  const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
                  return sf.func != nullptr &&
                         sf.func->volatility == FunctionVolatility::VOLATILE;
                }
                return false;
              })) {
            return std::nullopt;
          }
        }
        col_idx =
            static_cast<const BoundColumnRefExpr&>(*proj.expressions[col_idx])
                .col_idx;
        node = proj.children[0].get();
        continue;
      }

      case PhysicalPlanKind::HASH_JOIN: {
        auto& hj = static_cast<PhysicalHashJoinNode&>(*node);
        if (hj.children.size() != 2 || hj.children[0] == nullptr ||
            hj.children[1] == nullptr) {
          return std::nullopt;
        }

        const size_t build_cols = hj.children[0]->schema.size();
        const size_t probe_cols = hj.children[1]->schema.size();

        bool trace_build = false;
        uint32_t child_col = 0;

        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
          if (col_idx >= probe_cols) {
            return std::nullopt;
          }
          trace_build = false;
          child_col = col_idx;
        } else if (hj.join_type == JoinType::MARK ||
                   hj.join_type == JoinType::SINGLE ||
                   hj.join_type == JoinType::FULL) {
          // Never push through MARK / SINGLE (preserves 3VL & `21000` errors)
          // or FULL outer joins.
          return std::nullopt;
        } else {
          if (hj.output_build_first) {
            if (col_idx < build_cols) {
              trace_build = true;
              child_col = col_idx;
            } else if (col_idx < build_cols + probe_cols) {
              trace_build = false;
              child_col = static_cast<uint32_t>(col_idx - build_cols);
            } else {
              return std::nullopt;
            }
          } else {
            if (col_idx < probe_cols) {
              trace_build = false;
              child_col = col_idx;
            } else if (col_idx < probe_cols + build_cols) {
              trace_build = true;
              child_col = static_cast<uint32_t>(col_idx - probe_cols);
            } else {
              return std::nullopt;
            }
          }
        }

        // Strict C6 safety check:
        //   - Into Build (`children[0]`): ONLY `INNER` / `LEFT`.
        //   - Into Probe (`children[1]`): ONLY `INNER` / `RIGHT` / `SEMI` /
        //     `ANTI`.
        if (trace_build) {
          if (hj.join_type != JoinType::INNER &&
              hj.join_type != JoinType::LEFT) {
            return std::nullopt;
          }
          node = hj.children[0].get();
        } else {
          if (hj.join_type != JoinType::INNER &&
              hj.join_type != JoinType::RIGHT &&
              hj.join_type != JoinType::SEMI &&
              hj.join_type != JoinType::ANTI) {
            return std::nullopt;
          }
          node = hj.children[1].get();
        }
        col_idx = child_col;
        continue;
      }

      default:
        return std::nullopt;
    }
  }
  return std::nullopt;
}

void AttachRuntimeFiltersRec(PhysicalPlanNode* node, uint32_t* next_filter_id) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == PhysicalPlanKind::HASH_JOIN) {
    auto& hj = static_cast<PhysicalHashJoinNode&>(*node);
    const bool eligible_join =
        (hj.join_type == JoinType::INNER || hj.join_type == JoinType::SEMI ||
         hj.join_type == JoinType::LEFT);
    if (eligible_join && hj.children.size() == 2 && hj.children[1] != nullptr) {
      const size_t n_keys =
          std::min(hj.build_keys.size(), hj.probe_keys.size());
      for (size_t k = 0; k < n_keys; ++k) {
        if (k < hj.null_safe_keys.size() && hj.null_safe_keys[k]) {
          continue;
        }
        const BoundExpr* b_key = hj.build_keys[k].get();
        const BoundExpr* p_key = hj.probe_keys[k].get();
        if (b_key == nullptr || p_key == nullptr ||
            p_key->kind != BoundExprKind::COLUMN_REF) {
          continue;
        }
        if (b_key->return_type.id == TypeId::SQL_NULL ||
            b_key->return_type.id == TypeId::INVALID ||
            b_key->return_type != p_key->return_type) {
          continue;
        }
        if (ExprHasVolatileOrSubquery(b_key) ||
            ExprHasVolatileOrSubquery(p_key)) {
          continue;
        }

        const uint32_t probe_col =
            static_cast<const BoundColumnRefExpr&>(*p_key).col_idx;
        auto target = TraceProbeColumnToScan(hj.children[1].get(), probe_col,
                                             b_key->return_type);
        if (!target.has_value()) {
          continue;
        }

        const uint32_t fid = (*next_filter_id)++;
        hj.rf_builds.push_back(RuntimeFilterBuildSpec{fid, k});
        const RuntimeFilterProbeSpec probe_spec{fid, target->probe_col_idx,
                                                target->table_col_idx};
        if (target->scan_node->kind == PhysicalPlanKind::SEQ_SCAN) {
          static_cast<PhysicalSeqScanNode*>(target->scan_node)
              ->rf_probes.push_back(probe_spec);
        } else if (target->scan_node->kind == PhysicalPlanKind::INDEX_SCAN) {
          static_cast<PhysicalIndexScanNode*>(target->scan_node)
              ->rf_probes.push_back(probe_spec);
        } else if (target->scan_node->kind ==
                   PhysicalPlanKind::MULTI_INDEX_SCAN) {
          static_cast<PhysicalMultiIndexScanNode*>(target->scan_node)
              ->rf_probes.push_back(probe_spec);
        }
      }
    }
  }

  for (auto& child : node->children) {
    AttachRuntimeFiltersRec(child.get(), next_filter_id);
  }
}

}  // namespace

void AttachRuntimeFilters(PhysicalPlanNode* root) {
  uint32_t next_filter_id = 0;
  AttachRuntimeFiltersRec(root, &next_filter_id);
}

}  // namespace rocksql::physical_opt_detail
