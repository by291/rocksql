// =============================================================================
// planner/physical_planner.cpp — LogicalPlanNode Lowering & Slot Resolution
// =============================================================================
//
// Implements `Planner::OptimizeLogicalPlan` (forwarding to `Optimizer`) and
// `Planner::CreatePhysicalPlan`, lowering an optimized `LogicalPlanNode` tree
// 1:1 into `PhysicalPlanNode` operators while performing the single, strict
// logical-to-physical boundary translation (`ResolvePhysicalSlots`):
//
//   - Converts every local `BoundColumnRefExpr::binding` -> physical 0-based
//     `col_idx` against the operator's direct input `LogicalPlanNode::bindings`,
//     failing fast with `SqlState::INTERNAL_ERROR` on any unresolved binding.
//   - Recursively resolves correlated `BoundOuterColRefExpr::binding` ->
//     `outer_col_idx` inside `BoundSubqueryExpr::subquery` strictly at
//     `outer_depth == target_depth`, leaving deeper outer-scope references
//     (`outer_depth > target_depth`, already lowered by ancestor scopes)
//     completely untouched.
//   - Partitions `LogicalJoin` predicates into hash equi-keys (`left_keys`
//     resolved in `left_slots`, `right_keys` resolved in `right_slots`) and
//     residual predicates (resolved in `left || right`), flipping Build/Probe
//     to put the smaller estimated input on Build (`PhysicalHashJoinNode`) or
//     falling back to `PhysicalNestedLoopJoinNode`.
//   - Lowers `LogicalLockRows` target `pk_col_bindings` -> `pk_col_positions`,
//     derives `epq_base_col_map` from surviving `epq_base_table_index` child
//     bindings, and resolves `epq_filter_predicate` against the full base-table
//     column layout.
//   - Eliminates `LogicalSubquery` barriers transparently while preserving
//     derived-table / CTE column aliases and annotates every lowered physical
//     node with `CostModel::EstimatePhysicalNode`.
// =============================================================================

#include "planner/planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/physical_properties.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql {
namespace {

using planner_detail::CloneAggList;
using planner_detail::CloneOrderByItems;
using planner_detail::CloneUpdateAssignments;
using SlotMap = std::unordered_map<ColumnBinding, uint32_t>;

// Immutable lowering environment threaded recursively through
// `LowerLogicalNode` and `ResolvePhysicalExpr` so nested `BoundSubqueryExpr`
// pre-planning observes the exact same catalog and MVCC `snapshot_read_ts` as
// the enclosing query.
struct LowerContext {
  const Catalog* catalog = nullptr;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
};

// Lowered physical subtree paired with its bottom-up `PhysicalProperties`
// expressed in the corresponding `LogicalPlanNode::bindings` space.
struct LoweredPlan {
  std::unique_ptr<PhysicalPlanNode> node;
  PhysicalProperties props;
};

Result<LoweredPlan> LowerLogicalNode(
    const LogicalPlanNode& logical, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx);

// Eagerly lowers an expression subquery's `BoundSelect` through the full
// `LogicalPlan -> OptimizeLogicalPlan -> PhysicalPlan` pipeline so
// `SubqueryExecutor` never invokes `Planner` at runtime and `EXPLAIN [ANALYZE]`
// can display and instrument the nested physical plan directly.
Result<std::shared_ptr<const PhysicalPlanNode>> CompileSubqueryPhysicalPlan(
    const BoundSelect& subquery, const LowerContext& lctx) {
  auto logical_res = Planner::CreateLogicalPlan(subquery);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> opt_logical = Planner::OptimizeLogicalPlan(
      std::move(logical_res).value(), lctx.catalog, lctx.snapshot_read_ts);

  auto phys_res = Planner::CreatePhysicalPlan(*opt_logical, lctx.catalog,
                                              lctx.snapshot_read_ts);
  if (!phys_res.ok()) {
    return phys_res.status();
  }

  return std::shared_ptr<const PhysicalPlanNode>(std::move(phys_res).value());
}

// -----------------------------------------------------------------------------
// Physical Slot Resolution (`ColumnBinding` -> Physical `DataChunk` Slot)
// -----------------------------------------------------------------------------

Result<SlotMap> BuildSlotMap(const std::vector<ColumnBinding>& bindings,
                             std::string_view context_label) {
  SlotMap slots;
  slots.reserve(bindings.size());
  for (size_t i = 0; i < bindings.size(); ++i) {
    if (!bindings[i].IsValid()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreatePhysicalPlan: invalid ColumnBinding in " +
              std::string(context_label));
    }
    const auto [it, inserted] =
        slots.try_emplace(bindings[i], static_cast<uint32_t>(i));
    if (!inserted) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreatePhysicalPlan: duplicate ColumnBinding (" +
              std::to_string(bindings[i].table_index) + ", " +
              std::to_string(bindings[i].column_index) + ") in " +
              std::string(context_label));
    }
  }
  return slots;
}

// Walks `sel` recursively and resolves `BoundOuterColRefExpr::outer_col_idx`
// strictly for references whose `outer_depth == target_depth`. Deeper outer
// refs (`outer_depth > target_depth`) belong to an enclosing ancestor scope
// whose `CreatePhysicalPlan` already resolved them, and shallower refs belong
// to nested subqueries resolved when those subqueries lower.
Status ResolveSubqueryOuterSlots(BoundSelect* sel, uint32_t target_depth,
                                 const SlotMap& outer_slots) {
  if (sel == nullptr) {
    return Status::Ok();
  }

  Status err = Status::Ok();
  VisitBoundSelectExprsMut(
      *sel, [target_depth, &outer_slots, &err](std::unique_ptr<BoundExpr>& e) {
        if (!err.ok() || e == nullptr) {
          return;
        }
        VisitBoundExprMut(*e, [target_depth, &outer_slots,
                               &err](BoundExpr& node) -> bool {
          if (!err.ok()) {
            return false;
          }

          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            auto& oref = static_cast<BoundOuterColRefExpr&>(node);
            if (oref.outer_depth == target_depth) {
              if (!oref.binding.IsValid()) {
                err = Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Planner::CreatePhysicalPlan: BoundOuterColRefExpr missing "
                    "ColumnBinding for '" +
                        oref.col_name + "'");
                return false;
              }
              const auto it = outer_slots.find(oref.binding);
              if (it == outer_slots.end()) {
                err = Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Planner::CreatePhysicalPlan: unresolved outer "
                    "ColumnBinding (" +
                        std::to_string(oref.binding.table_index) + ", " +
                        std::to_string(oref.binding.column_index) + ") for '" +
                        oref.col_name + "'");
                return false;
              }
              oref.outer_col_idx = it->second;
            }
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            auto& sub = static_cast<BoundSubqueryExpr&>(node);
            if (sub.subquery != nullptr) {
              Status nested = ResolveSubqueryOuterSlots(
                  sub.subquery.get(), target_depth + 1, outer_slots);
              if (!nested.ok()) {
                err = std::move(nested);
                return false;
              }
            }
          }
          return true;
        });
      });
  return err;
}

// Lowers every local `BoundColumnRefExpr::binding` -> `col_idx`, resolves
// correlated `BoundSubqueryExpr`'s `outer_depth == target_depth` outer column
// bindings -> `outer_col_idx` against `input_slots`, and eagerly compiles each
// `BoundSubqueryExpr::subquery` into its immutable `compiled_plan`.
Status ResolvePhysicalExpr(BoundExpr* expr, const SlotMap& input_slots,
                           const LowerContext& lctx) {
  if (expr == nullptr) {
    return Status::Ok();
  }

  Status err = Status::Ok();
  VisitBoundExprMut(*expr, [&input_slots, &lctx, &err](BoundExpr& node) -> bool {
    if (!err.ok()) {
      return false;
    }

    if (node.kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(node);
      if (!ref.binding.IsValid()) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: BoundColumnRefExpr missing "
            "ColumnBinding for '" +
                ref.col_name + "'");
        return false;
      }

      const auto it = input_slots.find(ref.binding);
      if (it == input_slots.end()) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: unresolved ColumnBinding (" +
                std::to_string(ref.binding.table_index) + ", " +
                std::to_string(ref.binding.column_index) + ") for '" +
                ref.col_name + "'");
        return false;
      }
      ref.col_idx = it->second;
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(node);
      if (sub.subquery == nullptr) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: BoundSubqueryExpr missing subquery");
        return false;
      }

      // 1. Resolve all outer references targeting this scope (`depth == 1` in
      //    `sub.subquery`, `depth == 2` in nested subqueries, etc.) strictly
      //    BEFORE compiling `sub.subquery`, so inner plans inherit finalized
      //    `outer_col_idx` values across arbitrary nesting depths.
      if (sub.is_correlated) {
        Status sub_st = ResolveSubqueryOuterSlots(
            sub.subquery.get(), /*target_depth=*/1, input_slots);
        if (!sub_st.ok()) {
          err = std::move(sub_st);
          return false;
        }
      }

      // Assign a fresh `subquery_id` for every newly compiled physical subplan
      // (both correlated `SubPlan` and uncorrelated `InitPlan`) so each distinct
      // `compiled_plan` tree owns a unique cache key and `EXPLAIN ANALYZE`
      // never reports false `(never executed)` on cloned `InitPlan`s.
      sub.ReassignSubqueryId();

      // 2. Eagerly compile the subquery into an immutable `PhysicalPlanNode`
      //    (recursively lowering any deeper nested subqueries inside it).
      auto compiled_res = CompileSubqueryPhysicalPlan(*sub.subquery, lctx);
      if (!compiled_res.ok()) {
        err = compiled_res.status();
        return false;
      }
      sub.compiled_plan = std::move(compiled_res).value();
    }
    return true;
  });
  return err;
}

Status ResolvePhysicalExprList(
    std::vector<std::unique_ptr<BoundExpr>>& exprs,
    const SlotMap& input_slots, const LowerContext& lctx) {
  for (auto& e : exprs) {
    if (Status st = ResolvePhysicalExpr(e.get(), input_slots, lctx); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Join Lowering & Child Validation Helpers
// -----------------------------------------------------------------------------

JoinType FlipOuterJoinType(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::LEFT:
      return JoinType::RIGHT;
    case JoinType::RIGHT:
      return JoinType::LEFT;
    case JoinType::INNER:
    case JoinType::FULL:
    case JoinType::CROSS:
    case JoinType::SEMI:
    case JoinType::ANTI:
      return jt;
  }
  return jt;
}

// Returns true iff `expr` references at least one binding and all referenced
// bindings belong exclusively to `allowed_slots`.
bool ExprUsesOnlyBindings(const BoundExpr* expr, const SlotMap& allowed_slots) {
  std::unordered_set<ColumnBinding> refs;
  CollectReferencedBindings(expr, &refs);
  if (refs.empty()) {
    return false;
  }
  for (const ColumnBinding& b : refs) {
    if (!allowed_slots.contains(b)) {
      return false;
    }
  }
  return true;
}

// Annotates a freshly constructed `PhysicalPlanNode` with its `CostModel`
// `(rows, cost, startup_cost)` estimates.
void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx) {
  const CostEstimate est = CostModel::EstimatePhysicalNode(*node, lctx.catalog);
  node->estimated_rows = est.rows;
  node->estimated_cost = est.cost;
  node->estimated_startup_cost = est.startup_cost;
}

// Validates and eagerly compiles every bound expression inside `spec->ranges`
// against an empty `SlotMap{}` so parameters, outer column refs, and
// uncorrelated scalar subqueries pass while illegal local column refs fail.
Status ResolveIndexScanSpecRanges(IndexScanSpec* spec,
                                  const LowerContext& lctx) {
  const SlotMap empty_slots;
  for (IndexScanRange& rng : spec->ranges) {
    if (Status st = ResolvePhysicalExprList(rng.eq_prefix_exprs, empty_slots,
                                            lctx);
        !st.ok()) {
      return st;
    }
    if (rng.range_low.has_value()) {
      if (Status st = ResolvePhysicalExpr(rng.range_low->expr.get(),
                                          empty_slots, lctx);
          !st.ok()) {
        return st;
      }
    }
    if (rng.range_high.has_value()) {
      if (Status st = ResolvePhysicalExpr(rng.range_high->expr.get(),
                                          empty_slots, lctx);
          !st.ok()) {
        return st;
      }
    }
  }
  return Status::Ok();
}

// Prices a candidate leaf plan under an enclosing `required_order` and optional
// constant `enclosing_limit_rows`:
//   - When `satisfies_order == true`, no parent `Sort`/`TopN` is needed and
//     streaming `LIMIT` early-stop prorates run cost.
//   - When `satisfies_order == false`, the parent must pay `TopN` (under
//     `LIMIT`) or full `Sort` above the candidate.
double ComputeEffectiveOrderedCost(
    const PhysicalPlanNode& node, bool satisfies_order,
    std::optional<double> enclosing_limit_rows) noexcept {
  const CostEstimate est{node.estimated_rows, node.estimated_cost,
                         node.estimated_startup_cost};
  if (satisfies_order) {
    if (enclosing_limit_rows.has_value()) {
      return CostModel::EstimateBoundedLimitCost(est, *enclosing_limit_rows)
          .cost;
    }
    return est.cost;
  }

  if (enclosing_limit_rows.has_value()) {
    return CostModel::EstimateTopNHeapCost(est, *enclosing_limit_rows).cost;
  }
  return CostModel::EstimateSortCost(est).cost;
}

// Lowers a `LogicalIndexScan` (optionally wrapped by `enclosing_filter`),
// flipping `scan_direction` and/or single-column `unique_nulls_first` when
// doing so satisfies `required_order` at zero additional scan cost.
Result<LoweredPlan> LowerIndexScanLeaf(const LogicalIndexScan& scan,
                                       const LogicalFilter* enclosing_filter,
                                       const OrderSpec& required_order,
                                       const LowerContext& lctx) {
  IndexScanSpec phys_spec = scan.spec.Clone();
  if (Status st = ResolveIndexScanSpecRanges(&phys_spec, lctx); !st.ok()) {
    return st;
  }

  auto scan_node = std::make_unique<PhysicalIndexScanNode>(
      scan.table, std::move(phys_spec), scan.projected_col_indices,
      scan.schema);
  AnnotateNodeCost(scan_node.get(), lctx);

  PhysicalProperties base_props;
  if (scan.table != nullptr) {
    base_props = DeriveIndexScanProperties(*scan.table, scan_node->spec,
                                           scan.projected_col_indices,
                                           scan.bindings);
  }

  // If `required_order` is not yet satisfied, probe direction / single-column
  // unique NULL-partition flips on the exact same index (preserving all bounds
  // and identical scan cost).
  if (!required_order.Empty() && scan.table != nullptr) {
    PhysicalProperties check_props =
        (enclosing_filter != nullptr)
            ? PropagateFilterProperties(base_props,
                                        enclosing_filter->predicate.get())
            : base_props;

    if (!OrderSatisfies(check_props, required_order)) {
      const bool is_single_col_unique =
          scan_node->spec.index.has_value() &&
          scan_node->spec.index->is_unique &&
          scan_node->spec.index->key_columns.size() == 1;

      std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
      variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
      variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      if (is_single_col_unique) {
        variants.emplace_back(ScanDirection::FORWARD, true);
        variants.emplace_back(ScanDirection::FORWARD, false);
        variants.emplace_back(ScanDirection::BACKWARD, true);
        variants.emplace_back(ScanDirection::BACKWARD, false);
      }

      const ScanDirection orig_dir = scan_node->spec.scan_direction;
      const std::optional<bool> orig_unf = scan_node->spec.unique_nulls_first;
      bool matched = false;

      for (const auto& [dir, unf] : variants) {
        scan_node->spec.scan_direction = dir;
        scan_node->spec.unique_nulls_first = unf;
        PhysicalProperties cand_props = DeriveIndexScanProperties(
            *scan.table, scan_node->spec, scan.projected_col_indices,
            scan.bindings);
        PhysicalProperties cand_post =
            (enclosing_filter != nullptr)
                ? PropagateFilterProperties(cand_props,
                                            enclosing_filter->predicate.get())
                : cand_props;
        if (OrderSatisfies(cand_post, required_order)) {
          base_props = std::move(cand_props);
          matched = true;
          break;
        }
      }

      if (!matched) {
        scan_node->spec.scan_direction = orig_dir;
        scan_node->spec.unique_nulls_first = orig_unf;
      }
    }
  }

  if (enclosing_filter == nullptr) {
    return LoweredPlan{std::move(scan_node), std::move(base_props)};
  }

  auto slots_res = BuildSlotMap(scan.bindings, "LogicalFilter");
  if (!slots_res.ok()) {
    return slots_res.status();
  }
  auto pred = enclosing_filter->predicate ? enclosing_filter->predicate->Clone()
                                          : nullptr;
  if (Status st = ResolvePhysicalExpr(pred.get(), slots_res.value(), lctx);
      !st.ok()) {
    return st;
  }

  auto filter_node = std::make_unique<PhysicalFilterNode>(
      std::move(pred), enclosing_filter->schema, std::move(scan_node));
  AnnotateNodeCost(filter_node.get(), lctx);

  PhysicalProperties out_props = PropagateFilterProperties(
      base_props, enclosing_filter->predicate.get());
  return LoweredPlan{std::move(filter_node), std::move(out_props)};
}

// Lowers a `LogicalGet` (optionally wrapped by `enclosing_filter`). When an
// ancestor requests `required_order` that the baseline `SeqScan` does not
// satisfy, enumerates PK + snapshot-visible secondary indexes in `FORWARD` /
// `BACKWARD` (and single-column unique `unique_nulls_first`) modes and picks
// the strictly lowest effective cost plan (`IndexScan [+ Filter]` vs
// `SeqScan [+ Filter] + Sort/TopN`, factoring in `enclosing_limit_rows`).
Result<LoweredPlan> LowerGetLeaf(const LogicalGet& get,
                                 const LogicalFilter* enclosing_filter,
                                 const OrderSpec& required_order,
                                 std::optional<double> enclosing_limit_rows,
                                 const LowerContext& lctx) {
  auto seq_node = std::make_unique<PhysicalSeqScanNode>(
      get.table, get.projected_col_indices, get.schema);
  AnnotateNodeCost(seq_node.get(), lctx);

  PhysicalProperties base_props = DeriveSeqScanProperties(get);
  std::unique_ptr<PhysicalPlanNode> base_node = std::move(seq_node);

  std::optional<SlotMap> get_slots;
  if (enclosing_filter != nullptr) {
    auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
    if (!slots_res.ok()) {
      return slots_res.status();
    }
    get_slots = std::move(slots_res).value();

    auto pred = enclosing_filter->predicate
                    ? enclosing_filter->predicate->Clone()
                    : nullptr;
    if (Status st = ResolvePhysicalExpr(pred.get(), *get_slots, lctx);
        !st.ok()) {
      return st;
    }

    auto filter_node = std::make_unique<PhysicalFilterNode>(
        std::move(pred), enclosing_filter->schema, std::move(base_node));
    AnnotateNodeCost(filter_node.get(), lctx);
    base_node = std::move(filter_node);
    base_props = PropagateFilterProperties(base_props,
                                           enclosing_filter->predicate.get());
  }

  // Fast path: no ordering requested, baseline already satisfies order (e.g.
  // PK-ordered `SeqScan` for `ORDER BY pk ASC`), or table metadata unavailable.
  if (required_order.Empty() || OrderSatisfies(base_props, required_order) ||
      get.table == nullptr) {
    return LoweredPlan{std::move(base_node), std::move(base_props)};
  }

  const BoundExpr* filter_pred =
      (enclosing_filter != nullptr) ? enclosing_filter->predicate.get()
                                    : nullptr;

  double best_cost = ComputeEffectiveOrderedCost(
      *base_node, /*satisfies_order=*/false, enclosing_limit_rows);
  LoweredPlan best_plan{std::move(base_node), std::move(base_props)};

  // Collect candidate access paths: explicit Primary Key + snapshot-visible
  // secondary indexes (`created_commit_ts <= snapshot_read_ts`).
  std::vector<std::optional<IndexCatalogEntry>> candidates;
  if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
    candidates.push_back(std::nullopt);
  }
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (idx.created_commit_ts > lctx.snapshot_read_ts) {
      continue;
    }
    candidates.push_back(idx);
  }

  for (const std::optional<IndexCatalogEntry>& idx_opt : candidates) {
    auto base_cand = BuildIndexCandidateForOrder(
        get, filter_pred, idx_opt, ScanDirection::FORWARD, std::nullopt,
        lctx.catalog);
    if (!base_cand.has_value()) {
      continue;
    }

    const bool is_single_col_unique =
        idx_opt.has_value() && idx_opt->is_unique &&
        idx_opt->key_columns.size() == 1;

    std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
    variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
    variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
    if (is_single_col_unique) {
      variants.emplace_back(ScanDirection::FORWARD, true);
      variants.emplace_back(ScanDirection::FORWARD, false);
      variants.emplace_back(ScanDirection::BACKWARD, true);
      variants.emplace_back(ScanDirection::BACKWARD, false);
    }

    for (const auto& [dir, unf] : variants) {
      base_cand->spec.scan_direction = dir;
      base_cand->spec.unique_nulls_first = unf;

      PhysicalProperties cand_props = DeriveIndexScanProperties(
          *get.table, base_cand->spec, get.projected_col_indices, get.bindings);
      if (filter_pred != nullptr) {
        cand_props = PropagateFilterProperties(cand_props, filter_pred);
      }

      if (!OrderSatisfies(cand_props, required_order)) {
        continue;
      }

      // Satisfies `required_order`: materialize and cost the physical subtree.
      IndexScanSpec phys_spec = base_cand->spec.Clone();
      if (Status st = ResolveIndexScanSpecRanges(&phys_spec, lctx); !st.ok()) {
        return st;
      }

      std::unique_ptr<PhysicalPlanNode> cand_node =
          std::make_unique<PhysicalIndexScanNode>(
              get.table, std::move(phys_spec), get.projected_col_indices,
              get.schema);
      AnnotateNodeCost(cand_node.get(), lctx);

      if (base_cand->residual_predicate != nullptr) {
        if (!get_slots.has_value()) {
          auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          get_slots = std::move(slots_res).value();
        }
        auto res_pred = base_cand->residual_predicate->Clone();
        if (Status st = ResolvePhysicalExpr(res_pred.get(), *get_slots, lctx);
            !st.ok()) {
          return st;
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred), enclosing_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx);
        cand_node = std::move(res_filter);
      }

      const double cand_cost = ComputeEffectiveOrderedCost(
          *cand_node, /*satisfies_order=*/true, enclosing_limit_rows);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_plan = LoweredPlan{std::move(cand_node), std::move(cand_props)};
      }

      // Cost of a single index is invariant across direction / NULL-partition
      // variants, so the first satisfying variant is optimal for this index.
      break;
    }
  }

  return best_plan;
}

// Validates that a unary logical operator has exactly 1 non-null child and
// recursively lowers that child into a physical node + properties.
Result<LoweredPlan> LowerSingleChild(const LogicalPlanNode& logical,
                                     std::string_view node_label,
                                     const OrderSpec& required_order,
                                     std::optional<double> enclosing_limit_rows,
                                     const LowerContext& lctx) {
  if (logical.children.size() != 1 || logical.children[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner: " + std::string(node_label) + " expected 1 child");
  }
  return LowerLogicalNode(*logical.children[0], required_order,
                          enclosing_limit_rows, lctx);
}

// Lowers a `LogicalJoin` into either `PhysicalHashJoinNode` (when at least one
// typed single-side equality conjunct can be extracted) or
// `PhysicalNestedLoopJoinNode` (for `CROSS` and pure non-equi joins).
Result<std::unique_ptr<PhysicalPlanNode>> LowerJoinNode(
    const LogicalJoin& join, const LowerContext& lctx) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalJoin expected 2 children");
  }

  auto left_res =
      LowerLogicalNode(*join.children[0], OrderSpec{}, std::nullopt, lctx);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res =
      LowerLogicalNode(*join.children[1], OrderSpec{}, std::nullopt, lctx);
  if (!right_res.ok()) {
    return right_res.status();
  }

  auto left_phys = std::move(left_res.value().node);
  auto right_phys = std::move(right_res.value().node);

  auto left_slots_res =
      BuildSlotMap(join.children[0]->bindings, "LogicalJoin.left");
  if (!left_slots_res.ok()) {
    return left_slots_res.status();
  }
  auto right_slots_res =
      BuildSlotMap(join.children[1]->bindings, "LogicalJoin.right");
  if (!right_slots_res.ok()) {
    return right_slots_res.status();
  }

  const SlotMap& left_slots = left_slots_res.value();
  const SlotMap& right_slots = right_slots_res.value();

  // Residual conditions and NestedLoopJoin predicates ALWAYS evaluate over
  // `logical_left || logical_right`, independent of Build/Probe flip or
  // `SEMI`/`ANTI` output truncation.
  std::vector<ColumnBinding> combined_bindings = join.children[0]->bindings;
  combined_bindings.insert(combined_bindings.end(),
                           join.children[1]->bindings.begin(),
                           join.children[1]->bindings.end());
  auto combined_slots_res =
      BuildSlotMap(combined_bindings, "LogicalJoin.combined");
  if (!combined_slots_res.ok()) {
    return combined_slots_res.status();
  }
  const SlotMap& combined_slots = combined_slots_res.value();

  // Partition `ON` conjuncts into equi-join `(left_key, right_key)` pairs vs
  // residual non-equi filter predicates using stable `ColumnBinding` sets.
  std::vector<std::unique_ptr<BoundExpr>> left_keys;
  std::vector<std::unique_ptr<BoundExpr>> right_keys;
  std::vector<std::unique_ptr<BoundExpr>> residual;

  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(join.condition.get(), &conjuncts);

    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op == BinaryOp::EQ && bin.left != nullptr &&
            bin.right != nullptr &&
            bin.left->return_type == bin.right->return_type) {
          if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
            left_keys.push_back(bin.left->Clone());
            right_keys.push_back(bin.right->Clone());
            continue;
          }
          if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
            left_keys.push_back(bin.right->Clone());
            right_keys.push_back(bin.left->Clone());
            continue;
          }
        }
      }
      residual.push_back(c->Clone());
    }
  }

  if (left_keys.empty()) {
    auto nlj_cond = join.condition ? join.condition->Clone() : nullptr;
    if (Status st = ResolvePhysicalExpr(nlj_cond.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
    return std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, std::move(nlj_cond), std::move(left_phys),
        std::move(right_phys));
  }

  // Resolve each side's hash keys against its own child's `SlotMap`, and
  // resolve residual predicates against `logical_left || logical_right`.
  if (Status st = ResolvePhysicalExprList(left_keys, left_slots, lctx);
      !st.ok()) {
    return st;
  }
  if (Status st = ResolvePhysicalExprList(right_keys, right_slots, lctx);
      !st.ok()) {
    return st;
  }
  if (Status st = ResolvePhysicalExprList(residual, combined_slots, lctx);
      !st.ok()) {
    return st;
  }

  const bool is_semi_anti =
      (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);

  // For `SEMI` / `ANTI`, `children[0]` is ALWAYS Build (subquery / logical
  // right), `children[1]` is ALWAYS Probe (outer / logical left),
  // `output_build_first = false`, and `schema` is `probe->schema` ONLY.
  // For `INNER` / `OUTER`, choose the smaller estimated input as Build.
  const bool build_is_left =
      is_semi_anti ? false
                   : (left_phys->estimated_rows <= right_phys->estimated_rows);

  JoinType phys_jt = join.join_type;
  bool output_build_first = true;
  std::unique_ptr<PhysicalPlanNode> build_child;
  std::unique_ptr<PhysicalPlanNode> probe_child;
  std::vector<std::unique_ptr<BoundExpr>> build_keys;
  std::vector<std::unique_ptr<BoundExpr>> probe_keys;

  if (build_is_left) {
    build_child = std::move(left_phys);
    probe_child = std::move(right_phys);
    build_keys = std::move(left_keys);
    probe_keys = std::move(right_keys);
    output_build_first = true;
  } else {
    build_child = std::move(right_phys);
    probe_child = std::move(left_phys);
    build_keys = std::move(right_keys);
    probe_keys = std::move(left_keys);
    phys_jt = is_semi_anti ? join.join_type : FlipOuterJoinType(join.join_type);
    output_build_first = false;
  }

  return std::make_unique<PhysicalHashJoinNode>(
      phys_jt, std::move(build_keys), std::move(probe_keys),
      CombineAndConjuncts(std::move(residual)), output_build_first, join.schema,
      std::move(build_child), std::move(probe_child));
}

// -----------------------------------------------------------------------------
// Recursive Logical -> Physical Lowering Dispatch
// -----------------------------------------------------------------------------

Result<LoweredPlan> LowerLogicalNode(
    const LogicalPlanNode& logical, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;

  switch (logical.kind) {
    case LogicalPlanKind::GET: {
      return LowerGetLeaf(static_cast<const LogicalGet&>(logical),
                          /*enclosing_filter=*/nullptr, required_order,
                          enclosing_limit_rows, lctx);
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(logical);
      phys = std::make_unique<PhysicalVirtualScanNode>(
          vs.virtual_table, vs.table_name, vs.projected_col_indices, vs.schema);
      break;
    }

    case LogicalPlanKind::INDEX_SCAN: {
      return LowerIndexScanLeaf(static_cast<const LogicalIndexScan&>(logical),
                                /*enclosing_filter=*/nullptr, required_order,
                                lctx);
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(logical);
      const SlotMap empty_slots;
      std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
      cloned_rows.reserve(vals.rows.size());
      for (const auto& row : vals.rows) {
        auto cloned = CloneExprList(row);
        if (Status st = ResolvePhysicalExprList(cloned, empty_slots, lctx);
            !st.ok()) {
          return st;
        }
        cloned_rows.push_back(std::move(cloned));
      }
      phys = std::make_unique<PhysicalValuesNode>(vals.schema,
                                                  std::move(cloned_rows));
      break;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(logical);
      const SlotMap empty_slots;
      auto args = CloneExprList(tf.args);
      if (Status st = ResolvePhysicalExprList(args, empty_slots, lctx);
          !st.ok()) {
        return st;
      }

      phys = std::make_unique<PhysicalTableFuncNode>(
          tf.func, std::move(args), tf.bind_data, tf.schema);
      break;
    }

    case LogicalPlanKind::UNION: {
      const auto& u = static_cast<const LogicalUnion&>(logical);
      if (u.children.size() < 2 || u.children[0] == nullptr ||
          u.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalUnion expected 2 children");
      }
      auto left_res =
          LowerLogicalNode(*u.children[0], OrderSpec{}, std::nullopt, lctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      auto right_res =
          LowerLogicalNode(*u.children[1], OrderSpec{}, std::nullopt, lctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      phys = std::make_unique<PhysicalUnionNode>(
          u.schema, std::move(left_res.value().node),
          std::move(right_res.value().node));
      break;
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(logical);
      if (filter.children.size() != 1 || filter.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalFilter expected 1 child");
      }

      // Fuse leaf-level `Filter(Get)` and `Filter(IndexScan)` lowering so
      // order-driven index selection sees the complete local predicate intact
      // and prices `Filter -> IndexScan` directly under `enclosing_limit_rows`.
      if (filter.children[0]->kind == LogicalPlanKind::GET) {
        return LowerGetLeaf(static_cast<const LogicalGet&>(*filter.children[0]),
                            &filter, required_order, enclosing_limit_rows,
                            lctx);
      }
      if (filter.children[0]->kind == LogicalPlanKind::INDEX_SCAN) {
        return LowerIndexScanLeaf(
            static_cast<const LogicalIndexScan&>(*filter.children[0]), &filter,
            required_order, lctx);
      }

      auto child = LowerLogicalNode(*filter.children[0], required_order,
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(filter.children[0]->bindings, "LogicalFilter");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto pred = filter.predicate ? filter.predicate->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(pred.get(), slots_res.value(), lctx);
          !st.ok()) {
        return st;
      }

      out_props = PropagateFilterProperties(child.value().props,
                                            filter.predicate.get());
      phys = std::make_unique<PhysicalFilterNode>(
          std::move(pred), filter.schema, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      const OrderSpec child_req =
          MapRequiredOrderThroughProjection(proj, required_order);
      auto child = LowerSingleChild(proj, "LogicalProjection", child_req,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(proj.children[0]->bindings, "LogicalProjection");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto exprs = CloneExprList(proj.expressions);
      if (Status st =
              ResolvePhysicalExprList(exprs, slots_res.value(), lctx);
          !st.ok()) {
        return st;
      }

      out_props = PropagateProjectionProperties(child.value().props, proj);
      phys = std::make_unique<PhysicalProjectionNode>(
          std::move(exprs), proj.schema, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(logical);
      const OrderSpec child_req =
          MapRequiredOrderThroughSubquery(sub, required_order);
      auto child = LowerSingleChild(sub, "LogicalSubquery", child_req,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      // Lower transparently to the child's physical plan while updating top
      // schema column names to match derived-table / CTE aliases and remapping
      // `PhysicalProperties` positionally into `sub.bindings`.
      LoweredPlan lowered = std::move(child).value();
      for (size_t i = 0; i < lowered.node->schema.size() && i < sub.schema.size();
           ++i) {
        lowered.node->schema[i].name = sub.schema[i].name;
      }
      lowered.props = PropagateSubqueryProperties(lowered.props, sub);
      return lowered;
    }

    case LogicalPlanKind::JOIN: {
      auto join_res =
          LowerJoinNode(static_cast<const LogicalJoin&>(logical), lctx);
      if (!join_res.ok()) {
        return join_res.status();
      }
      phys = std::move(join_res.value());
      break;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(logical);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != LogicalPlanKind::INDEX_SCAN) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerLogicalNode: LogicalIndexNestedLoopJoin requires outer and "
            "LogicalIndexScan inner children");
      }

      const OrderSpec outer_req =
          MapRequiredOrderThroughInljOuter(inlj, required_order);
      const std::optional<double> outer_limit =
          (inlj.join_type == JoinType::LEFT) ? enclosing_limit_rows
                                             : std::nullopt;
      auto outer_res =
          LowerLogicalNode(*inlj.children[0], outer_req, outer_limit, lctx);
      if (!outer_res.ok()) {
        return outer_res.status();
      }
      auto outer_phys = std::move(outer_res.value().node);
      out_props =
          PropagateInljProperties(outer_res.value().props, inlj.join_type);

      auto outer_slots_res =
          BuildSlotMap(inlj.children[0]->bindings, "INLJ.outer");
      if (!outer_slots_res.ok()) {
        return outer_slots_res.status();
      }
      const SlotMap& outer_slots = outer_slots_res.value();

      const auto& inner_logical =
          static_cast<const LogicalIndexScan&>(*inlj.children[1]);
      auto inner_slots_res =
          BuildSlotMap(inner_logical.bindings, "INLJ.inner");
      if (!inner_slots_res.ok()) {
        return inner_slots_res.status();
      }
      const SlotMap& inner_slots = inner_slots_res.value();

      // Resolve all inner `IndexScanSpec` lookup expressions against `outer`'s
      // `SlotMap` so `IndexNestedLoopProbeOp` can evaluate them directly on
      // outer input chunks.
      IndexScanSpec phys_spec = inner_logical.spec.Clone();
      for (IndexScanRange& rng : phys_spec.ranges) {
        if (Status st = ResolvePhysicalExprList(rng.eq_prefix_exprs,
                                                outer_slots, lctx);
            !st.ok()) {
          return st;
        }
        if (rng.range_low.has_value()) {
          if (Status st = ResolvePhysicalExpr(rng.range_low->expr.get(),
                                              outer_slots, lctx);
              !st.ok()) {
            return st;
          }
        }
        if (rng.range_high.has_value()) {
          if (Status st = ResolvePhysicalExpr(rng.range_high->expr.get(),
                                              outer_slots, lctx);
              !st.ok()) {
            return st;
          }
        }
      }

      auto inner_phys = std::make_unique<PhysicalIndexScanNode>(
          inner_logical.table, std::move(phys_spec),
          inner_logical.projected_col_indices, inner_logical.schema);
      if (inner_phys->table != nullptr) {
        const double per_probe_rows = CostModel::EstimateInljPerProbeRows(
            *inner_phys->table, inner_phys->spec, lctx.catalog);
        const bool no_extra =
            !inner_phys->spec.index.has_value() || inner_phys->spec.is_covering;
        inner_phys->estimated_rows = per_probe_rows;
        inner_phys->estimated_cost = CostModel::EstimateIndexScanCost(
            per_probe_rows, no_extra, inner_phys->spec.ranges.size());
        inner_phys->estimated_startup_cost =
            2.0 * static_cast<double>(
                      std::max<size_t>(1, inner_phys->spec.ranges.size()));
      }

      // Resolve `inner_residual_filter` against `inner_slots`, and resolve
      // `residual_condition` uniformly against `outer || inner` (matching
      // `IndexNestedLoopProbeOp`'s evaluation layout regardless of
      // `output_outer_first`).
      std::unique_ptr<BoundExpr> phys_inner_filter =
          inlj.inner_residual_filter ? inlj.inner_residual_filter->Clone()
                                     : nullptr;
      if (phys_inner_filter != nullptr) {
        if (Status st = ResolvePhysicalExpr(phys_inner_filter.get(),
                                            inner_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      std::unique_ptr<BoundExpr> phys_residual =
          inlj.residual_condition ? inlj.residual_condition->Clone() : nullptr;
      if (phys_residual != nullptr) {
        std::vector<ColumnBinding> outer_inner_bindings =
            inlj.children[0]->bindings;
        outer_inner_bindings.insert(outer_inner_bindings.end(),
                                    inner_logical.bindings.begin(),
                                    inner_logical.bindings.end());
        auto combined_slots_res =
            BuildSlotMap(outer_inner_bindings, "INLJ.outer_inner");
        if (!combined_slots_res.ok()) {
          return combined_slots_res.status();
        }
        if (Status st = ResolvePhysicalExpr(
                phys_residual.get(), combined_slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalIndexNestedLoopJoinNode>(
          inlj.join_type, inlj.output_outer_first, std::move(phys_inner_filter),
          std::move(phys_residual), inlj.schema, std::move(outer_phys),
          std::move(inner_phys));
      break;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(logical);
      auto child = LowerSingleChild(agg, "LogicalAggregate", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(agg.children[0]->bindings, "LogicalAggregate");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto group_by = CloneExprList(agg.group_by);
      if (Status st =
              ResolvePhysicalExprList(group_by, slots_res.value(), lctx);
          !st.ok()) {
        return st;
      }

      auto aggs = CloneAggList(agg.aggregates);
      for (auto& a : aggs) {
        if (Status st = ResolvePhysicalExpr(a.get(), slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalHashAggNode>(
          std::move(group_by), std::move(aggs), agg.schema,
          std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(logical);
      const std::optional<OrderSpec> sort_order_opt =
          OrderSpecFromOrderByItems(sort.order_by);
      const OrderSpec child_req =
          sort_order_opt.has_value() ? *sort_order_opt : OrderSpec{};

      auto child = LowerSingleChild(sort, "LogicalSort", child_req,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      // Sort elimination: when the child subtree already guarantees the
      // required ordering (e.g. PK `SeqScan`, `FORWARD`/`BACKWARD` `IndexScan`,
      // or an already-sorted upstream operator), elide `PhysicalSortNode`!
      if (sort_order_opt.has_value() &&
          OrderSatisfies(child.value().props, *sort_order_opt)) {
        return child;
      }

      auto slots_res = BuildSlotMap(sort.children[0]->bindings, "LogicalSort");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      out_props = DeriveSortProperties(child.value().props, sort.order_by);

      auto order_by = CloneOrderByItems(sort.order_by);
      for (auto& ob : order_by) {
        if (Status st =
                ResolvePhysicalExpr(ob.expr.get(), slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalSortNode>(
          std::move(order_by), std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(logical);
      if (lim.children.size() != 1 || lim.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalLimit expected 1 child");
      }

      // Compute combined static `offset + limit` fetch bound so downstream
      // ordered index scans and joins price streaming early-stop accurately.
      std::optional<double> child_limit_rows = enclosing_limit_rows;
      const auto const_limit = CostModel::ExtractConstLimitValue(lim.limit.get());
      const auto const_offset =
          (lim.offset == nullptr)
              ? std::optional<int64_t>{0}
              : CostModel::ExtractConstLimitValue(lim.offset.get());
      if (const_limit.has_value() && const_offset.has_value()) {
        const double fetch = static_cast<double>(*const_offset) +
                             static_cast<double>(*const_limit);
        child_limit_rows = enclosing_limit_rows.has_value()
                               ? std::min(*enclosing_limit_rows, fetch)
                               : fetch;
      } else if (lim.limit == nullptr && const_offset.has_value() &&
                 enclosing_limit_rows.has_value()) {
        child_limit_rows =
            *enclosing_limit_rows + static_cast<double>(*const_offset);
      }

      // Resolve `LIMIT` / `OFFSET` expressions against an empty `SlotMap{}`:
      // parameters and uncorrelated scalar subqueries pass cleanly (and get
      // eagerly pre-planned) while any illegal local `BoundColumnRefExpr`
      // fails fast at physical planning.
      auto limit_expr = lim.limit ? lim.limit->Clone() : nullptr;
      auto offset_expr = lim.offset ? lim.offset->Clone() : nullptr;
      const SlotMap empty_slots;
      if (Status st = ResolvePhysicalExpr(limit_expr.get(), empty_slots, lctx);
          !st.ok()) {
        return st;
      }
      if (Status st = ResolvePhysicalExpr(offset_expr.get(), empty_slots, lctx);
          !st.ok()) {
        return st;
      }

      // TopN Fusion (`PhysicalTopNNode`):
      // Eligible ONLY when `lim.limit != nullptr` (never pure `OFFSET`) and
      // the child matches:
      //   - Pattern 1: `LogicalLimit(LogicalSort(X))`
      //   - Pattern 2: `LogicalLimit(StripProjection(LogicalSort(X)))` where
      //     every projection expression is a pure `BoundColumnRefExpr` over
      //     `sort->bindings` (allowing `StripProjection` to pull ABOVE `TopN`
      //     so it runs on `<= limit` rows instead of all `N` rows).
      // Precedence: if `X` already satisfies `sort->order_by` (e.g. via
      // Forward/Backward IndexScan or PK SeqScan), emit `PhysicalLimitNode`
      // directly with `Sort` completely eliminated!
      if (lim.limit != nullptr) {
        const LogicalSort* fused_sort = nullptr;
        const LogicalProjection* strip_proj = nullptr;

        if (lim.children[0]->kind == LogicalPlanKind::SORT) {
          fused_sort = static_cast<const LogicalSort*>(lim.children[0].get());
        } else if (lim.children[0]->kind == LogicalPlanKind::PROJECTION) {
          const auto* proj =
              static_cast<const LogicalProjection*>(lim.children[0].get());
          if (proj->children.size() == 1 && proj->children[0] != nullptr &&
              proj->children[0]->kind == LogicalPlanKind::SORT) {
            const auto* inner_sort =
                static_cast<const LogicalSort*>(proj->children[0].get());
            std::unordered_set<ColumnBinding> sort_binding_set(
                inner_sort->bindings.begin(), inner_sort->bindings.end());
            bool all_strip_refs = true;
            for (const auto& e : proj->expressions) {
              if (e == nullptr || e->kind != BoundExprKind::COLUMN_REF) {
                all_strip_refs = false;
                break;
              }
              const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
              if (!ref.binding.IsValid() ||
                  !sort_binding_set.contains(ref.binding)) {
                all_strip_refs = false;
                break;
              }
            }
            if (all_strip_refs) {
              strip_proj = proj;
              fused_sort = inner_sort;
            }
          }
        }

        if (fused_sort != nullptr && fused_sort->children.size() == 1 &&
            fused_sort->children[0] != nullptr) {
          const std::optional<OrderSpec> sort_order_opt =
              OrderSpecFromOrderByItems(fused_sort->order_by);
          const OrderSpec child_req =
              sort_order_opt.has_value() ? *sort_order_opt : OrderSpec{};

          auto sort_child_res = LowerLogicalNode(
              *fused_sort->children[0], child_req, child_limit_rows, lctx);
          if (!sort_child_res.ok()) {
            return sort_child_res.status();
          }

          LoweredPlan sort_child = std::move(sort_child_res).value();

          // Precedence: if child ALREADY satisfies `sort_order_opt`, eliminate
          // `Sort` completely and emit streaming `PhysicalLimitNode`!
          if (sort_order_opt.has_value() &&
              OrderSatisfies(sort_child.props, *sort_order_opt)) {
            std::unique_ptr<PhysicalPlanNode> lim_child =
                std::move(sort_child.node);
            PhysicalProperties lim_props = std::move(sort_child.props);

            if (strip_proj != nullptr) {
              auto slots_res = BuildSlotMap(fused_sort->bindings,
                                            "LogicalProjection");
              if (!slots_res.ok()) {
                return slots_res.status();
              }
              auto exprs = CloneExprList(strip_proj->expressions);
              if (Status st = ResolvePhysicalExprList(
                      exprs, slots_res.value(), lctx);
                  !st.ok()) {
                return st;
              }
              lim_props =
                  PropagateProjectionProperties(lim_props, *strip_proj);
              auto proj_node = std::make_unique<PhysicalProjectionNode>(
                  std::move(exprs), strip_proj->schema, std::move(lim_child));
              AnnotateNodeCost(proj_node.get(), lctx);
              lim_child = std::move(proj_node);
            }

            auto lim_node = std::make_unique<PhysicalLimitNode>(
                std::move(limit_expr), std::move(offset_expr),
                std::move(lim_child));
            AnnotateNodeCost(lim_node.get(), lctx);
            return LoweredPlan{std::move(lim_node), std::move(lim_props)};
          }

          // Otherwise fuse `Limit + Sort` into bounded `PhysicalTopNNode`,
          // pulling any hidden-sort-column `StripProjection` above `TopN`!
          auto sort_slots_res =
              BuildSlotMap(fused_sort->children[0]->bindings, "LogicalSort");
          if (!sort_slots_res.ok()) {
            return sort_slots_res.status();
          }

          PhysicalProperties topn_props =
              DeriveSortProperties(sort_child.props, fused_sort->order_by);

          auto order_by = CloneOrderByItems(fused_sort->order_by);
          for (auto& ob : order_by) {
            if (Status st = ResolvePhysicalExpr(
                    ob.expr.get(), sort_slots_res.value(), lctx);
                !st.ok()) {
              return st;
            }
          }

          auto topn_node = std::make_unique<PhysicalTopNNode>(
              std::move(order_by), std::move(limit_expr),
              std::move(offset_expr), std::move(sort_child.node));
          AnnotateNodeCost(topn_node.get(), lctx);

          if (strip_proj != nullptr) {
            auto proj_slots_res =
                BuildSlotMap(fused_sort->bindings, "LogicalProjection");
            if (!proj_slots_res.ok()) {
              return proj_slots_res.status();
            }
            auto exprs = CloneExprList(strip_proj->expressions);
            if (Status st = ResolvePhysicalExprList(
                    exprs, proj_slots_res.value(), lctx);
                !st.ok()) {
              return st;
            }
            PhysicalProperties proj_props =
                PropagateProjectionProperties(topn_props, *strip_proj);
            auto proj_node = std::make_unique<PhysicalProjectionNode>(
                std::move(exprs), strip_proj->schema, std::move(topn_node));
            AnnotateNodeCost(proj_node.get(), lctx);
            return LoweredPlan{std::move(proj_node), std::move(proj_props)};
          }

          return LoweredPlan{std::move(topn_node), std::move(topn_props)};
        }
      }

      auto child = LowerSingleChild(lim, "LogicalLimit", required_order,
                                    child_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      out_props = std::move(child.value().props);
      phys = std::make_unique<PhysicalLimitNode>(
          std::move(limit_expr), std::move(offset_expr),
          std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(logical);
      auto child = LowerSingleChild(dist, "LogicalDistinct", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalDistinctNode>(
          std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const LogicalLockRows&>(logical);
      auto child = LowerSingleChild(lr, "LogicalLockRows", required_order,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      const auto& child_bindings = lr.children[0]->bindings;
      auto child_slots_res = BuildSlotMap(child_bindings, "LogicalLockRows");
      if (!child_slots_res.ok()) {
        return child_slots_res.status();
      }
      const SlotMap& child_slots = child_slots_res.value();

      // Resolve each target table's PK / `_rowid` bindings into physical
      // positions inside the child's output chunk.
      std::vector<RowLockPlanTarget> phys_targets;
      phys_targets.reserve(lr.logical_targets.size());
      for (const LogicalRowLockTarget& lt : lr.logical_targets) {
        RowLockPlanTarget pt;
        pt.table = lt.table;
        pt.mode = lt.mode;
        pt.wait_policy = lt.wait_policy;
        pt.pk_col_positions.reserve(lt.pk_col_bindings.size());
        for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
          const auto it = child_slots.find(pk_b);
          if (it == child_slots.end()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Planner::CreatePhysicalPlan: unresolved LockRows PK "
                "ColumnBinding (" +
                    std::to_string(pk_b.table_index) + ", " +
                    std::to_string(pk_b.column_index) + ")");
          }
          pt.pk_col_positions.push_back(it->second);
        }
        phys_targets.push_back(std::move(pt));
      }

      // Derive `epq_base_col_map` directly from surviving child bindings
      // belonging to `lr.epq_base_table_index`, mapping each surviving child
      // slot back to its full base-table column index.
      std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map;
      if (lr.single_base_table_epq &&
          lr.epq_base_table_index != ColumnBinding::kInvalidTableIndex) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(child_bindings.size());
             ++i) {
          if (child_bindings[i].table_index == lr.epq_base_table_index) {
            epq_base_col_map.emplace_back(i, child_bindings[i].column_index);
          }
        }
      }

      // Resolve `epq_filter_predicate` against the full base-table layout
      // (`{epq_base_table_index, c} -> c`) because EPQ re-evaluates the filter
      // on a complete re-fetched base-table row.
      auto epq_pred =
          lr.epq_filter_predicate ? lr.epq_filter_predicate->Clone() : nullptr;
      if (epq_pred != nullptr) {
        SlotMap full_table_slots;
        if (lr.epq_base_table_index != ColumnBinding::kInvalidTableIndex &&
            !lr.logical_targets.empty() &&
            lr.logical_targets[0].table != nullptr) {
          const size_t ncols = lr.logical_targets[0].table->columns.size();
          full_table_slots.reserve(ncols);
          for (uint32_t c = 0; c < static_cast<uint32_t>(ncols); ++c) {
            full_table_slots.emplace(
                ColumnBinding{lr.epq_base_table_index, c}, c);
          }
        }
        if (Status st =
                ResolvePhysicalExpr(epq_pred.get(), full_table_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      out_props = std::move(child.value().props);
      phys = std::make_unique<PhysicalLockRowsNode>(
          std::move(phys_targets), lr.single_base_table_epq,
          std::move(epq_base_col_map), std::move(epq_pred),
          lr.single_row_streaming, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(logical);
      auto child = LowerSingleChild(ins, "LogicalInsert", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      std::optional<BoundOnConflict> phys_conflict;
      if (ins.on_conflict.has_value()) {
        phys_conflict = ins.on_conflict->Clone();
        if (phys_conflict->action == ast::OnConflictAction::DO_UPDATE &&
            ins.table != nullptr) {
          // Lower `DO UPDATE SET` and `WHERE` expressions against a combined
          // `2 * user_col_count` slot layout:
          //   - `[0 .. user_cols - 1]`: existing target row (`ins.table_index`)
          //   - `[user_cols .. 2 * user_cols - 1]`: proposed `EXCLUDED` row
          const size_t total = ins.table->columns.size();
          const uint32_t user_cols =
              (ins.table->has_hidden_rowid && total > 0)
                  ? static_cast<uint32_t>(total - 1)
                  : static_cast<uint32_t>(total);

          SlotMap conflict_slots;
          conflict_slots.reserve(static_cast<size_t>(user_cols) * 2);
          for (uint32_t c = 0; c < user_cols; ++c) {
            conflict_slots.emplace(ColumnBinding{ins.table_index, c}, c);
            conflict_slots.emplace(
                ColumnBinding{phys_conflict->excluded_table_index, c},
                user_cols + c);
          }

          for (BoundUpdateAssignment& assign : phys_conflict->assignments) {
            if (Status st = ResolvePhysicalExpr(assign.value.get(),
                                                conflict_slots, lctx);
                !st.ok()) {
              return st;
            }
          }
          if (Status st = ResolvePhysicalExpr(phys_conflict->where_expr.get(),
                                              conflict_slots, lctx);
              !st.ok()) {
            return st;
          }
        }
      }

      std::vector<BoundCheckConstraint> phys_checks;
      if (!ins.check_constraints.empty() && ins.table != nullptr) {
        const size_t total = ins.table->columns.size();
        const uint32_t user_cols = static_cast<uint32_t>(
            (ins.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
        SlotMap check_slots;
        check_slots.reserve(user_cols);
        for (uint32_t c = 0; c < user_cols; ++c) {
          check_slots.emplace(ColumnBinding{ins.table_index, c}, c);
        }
        phys_checks.reserve(ins.check_constraints.size());
        for (const BoundCheckConstraint& chk : ins.check_constraints) {
          BoundCheckConstraint lowered = chk.Clone();
          if (Status st =
                  ResolvePhysicalExpr(lowered.expr.get(), check_slots, lctx);
              !st.ok()) {
            return st;
          }
          phys_checks.push_back(std::move(lowered));
        }
      }

      phys = std::make_unique<PhysicalInsertNode>(
          ins.table, ins.column_indices, std::move(child.value().node),
          ins.has_returning, ins.schema, std::move(phys_conflict),
          std::move(phys_checks));
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      auto child = LowerSingleChild(upd, "LogicalUpdate", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(upd.children[0]->bindings, "LogicalUpdate");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& slots = slots_res.value();

      // Resolve every target table column's physical slot in `child` so
      // `JoinOrder` may reorder `target` to either side of a `FROM` join.
      std::vector<uint32_t> target_col_slots;
      std::vector<uint32_t> extra_returning_col_slots;
      if (upd.has_from_clause && upd.table != nullptr) {
        const size_t total = upd.table->columns.size();
        target_col_slots.reserve(total);
        for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
          const auto it = slots.find(ColumnBinding{upd.table_index, c});
          if (it == slots.end()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Planner: LogicalUpdate missing target column binding in "
                "FROM child");
          }
          target_col_slots.push_back(it->second);
        }

        if (upd.has_returning) {
          const size_t user_cols =
              (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total;
          for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
            const auto it = slots.find(upd.bindings[i]);
            if (it == slots.end()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Planner: LogicalUpdate missing FROM RETURNING binding in "
                  "child");
            }
            extra_returning_col_slots.push_back(it->second);
          }
        }
      }

      auto assigns = CloneUpdateAssignments(upd.assignments);
      for (BoundUpdateAssignment& assign : assigns) {
        if (Status st = ResolvePhysicalExpr(assign.value.get(), slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      auto where_pred =
          upd.where_predicate ? upd.where_predicate->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(where_pred.get(), slots, lctx);
          !st.ok()) {
        return st;
      }

      std::vector<BoundCheckConstraint> phys_checks;
      if (!upd.check_constraints.empty() && upd.table != nullptr) {
        const size_t total = upd.table->columns.size();
        const uint32_t user_cols = static_cast<uint32_t>(
            (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
        SlotMap check_slots;
        check_slots.reserve(user_cols);
        for (uint32_t c = 0; c < user_cols; ++c) {
          check_slots.emplace(ColumnBinding{upd.table_index, c}, c);
        }
        phys_checks.reserve(upd.check_constraints.size());
        for (const BoundCheckConstraint& chk : upd.check_constraints) {
          BoundCheckConstraint lowered = chk.Clone();
          if (Status st =
                  ResolvePhysicalExpr(lowered.expr.get(), check_slots, lctx);
              !st.ok()) {
            return st;
          }
          phys_checks.push_back(std::move(lowered));
        }
      }

      phys = std::make_unique<PhysicalUpdateNode>(
          upd.table, std::move(assigns), std::move(child.value().node),
          std::move(where_pred), upd.has_returning, upd.schema,
          upd.has_from_clause, std::move(target_col_slots),
          std::move(extra_returning_col_slots), std::move(phys_checks));
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      auto child = LowerSingleChild(del, "LogicalDelete", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(del.children[0]->bindings, "LogicalDelete");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& slots = slots_res.value();

      std::vector<uint32_t> target_col_slots;
      std::vector<uint32_t> extra_returning_col_slots;
      if (del.has_from_clause && del.table != nullptr) {
        const size_t total = del.table->columns.size();
        target_col_slots.reserve(total);
        for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
          const auto it = slots.find(ColumnBinding{del.table_index, c});
          if (it == slots.end()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Planner: LogicalDelete missing target column binding in "
                "USING child");
          }
          target_col_slots.push_back(it->second);
        }

        if (del.has_returning) {
          const size_t user_cols =
              (del.table->has_hidden_rowid && total > 0) ? (total - 1) : total;
          for (size_t i = user_cols; i < del.bindings.size(); ++i) {
            const auto it = slots.find(del.bindings[i]);
            if (it == slots.end()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Planner: LogicalDelete missing USING RETURNING binding in "
                  "child");
            }
            extra_returning_col_slots.push_back(it->second);
          }
        }
      }

      auto where_pred =
          del.where_predicate ? del.where_predicate->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(where_pred.get(), slots, lctx);
          !st.ok()) {
        return st;
      }

      phys = std::make_unique<PhysicalDeleteNode>(
          del.table, std::move(child.value().node), std::move(where_pred),
          del.has_returning, del.schema, del.has_from_clause,
          std::move(target_col_slots), std::move(extra_returning_col_slots));
      break;
    }
  }

  if (phys == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
  }

  AnnotateNodeCost(phys.get(), lctx);
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Optimizer & Physical Lowering Entry Points
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> Planner::OptimizeLogicalPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  return Optimizer::Optimize(std::move(plan), catalog, snapshot_read_ts);
}

Result<std::unique_ptr<PhysicalPlanNode>> Planner::CreatePhysicalPlan(
    const LogicalPlanNode& logical, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  auto lowered_res = LowerLogicalNode(
      logical, OrderSpec{}, std::nullopt,
      LowerContext{catalog, snapshot_read_ts});
  if (!lowered_res.ok()) {
    return lowered_res.status();
  }
  return std::move(lowered_res.value().node);
}

}  // namespace rocksql
