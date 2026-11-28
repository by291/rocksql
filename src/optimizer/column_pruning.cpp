// =============================================================================
// optimizer/column_pruning.cpp — Multi-Table Column Pruning & Covering Flags
// =============================================================================
//
// Implements Pass 6 (`PruneColumnsInPlan` + `FinalizeCoveringFlags`):
//   1. `PruneColumnsInPlan`: walks the logical plan top-down tracking the set
//      of `needed_positions` at each operator boundary, compacts scan outputs
//      (`LogicalGet`, `LogicalVirtualScan`, `LogicalIndexScan`) and derived
//      `LogicalSubquery(LogicalProjection)` boundaries, and returns an
//      `old_to_new` column-index permutation upward so parent predicates,
//      join conditions, projections, aggregates, and sorts remap cleanly.
//      Invariants:
//        - `UPDATE` / `DELETE` set `preserve_all = true` down the target side
//          so physical DML operators receive full table schemas (including hidden
//          `_rowid`), while `SEMI` / `ANTI` right children still prune to join
//          condition columns only.
//        - `DISTINCT` and `UNION` preserve all child columns to keep set
//          deduplication and arm-alignment schemas intact.
//   2. `FinalizeCoveringFlags`: recomputes `IndexScanSpec::is_covering` via
//      `optimizer_detail::ComputeIsCovering` AFTER pruning has dropped unused
//      base columns, turning previously non-covering index scans covering when
//      only indexed/PK columns survive.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

std::vector<uint32_t> IdentityRemap(size_t width) {
  std::vector<uint32_t> map(width);
  for (size_t i = 0; i < width; ++i) {
    map[i] = static_cast<uint32_t>(i);
  }
  return map;
}

std::vector<uint32_t> PruneSubtree(LogicalPlanNode* node,
                                   const std::set<uint32_t>& needed_positions,
                                   bool preserve_all) {
  if (node == nullptr) {
    return {};
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN: {
      std::vector<uint32_t>* projected_cols = nullptr;
      std::vector<ColumnSchema>* scan_schema = nullptr;
      if (node->kind == LogicalPlanKind::GET) {
        auto& get = static_cast<LogicalGet&>(*node);
        projected_cols = &get.projected_col_indices;
        scan_schema = &get.schema;
      } else if (node->kind == LogicalPlanKind::VIRTUAL_SCAN) {
        auto& vs = static_cast<LogicalVirtualScan&>(*node);
        projected_cols = &vs.projected_col_indices;
        scan_schema = &vs.schema;
      } else {
        auto& idx_scan = static_cast<LogicalIndexScan&>(*node);
        projected_cols = &idx_scan.projected_col_indices;
        scan_schema = &idx_scan.schema;
      }

      const size_t prev_width = projected_cols->size();
      if (preserve_all) {
        return IdentityRemap(prev_width);
      }

      std::vector<uint32_t> old_to_new(prev_width, 0);
      std::vector<uint32_t> new_projected_cols;
      std::vector<ColumnSchema> new_scan_schema;
      new_projected_cols.reserve(needed_positions.size());
      new_scan_schema.reserve(needed_positions.size());

      uint32_t next_slot = 0;
      for (uint32_t old_pos : needed_positions) {
        if (old_pos >= prev_width) {
          continue;
        }
        old_to_new[old_pos] = next_slot++;
        new_projected_cols.push_back((*projected_cols)[old_pos]);
        new_scan_schema.push_back((*scan_schema)[old_pos]);
      }

      *projected_cols = std::move(new_projected_cols);
      *scan_schema = std::move(new_scan_schema);
      return old_to_new;
    }

    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
      return IdentityRemap(node->schema.size());

    case LogicalPlanKind::UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          std::set<uint32_t> all_cols;
          for (uint32_t i = 0; i < static_cast<uint32_t>(ch->schema.size());
               ++i) {
            all_cols.insert(i);
          }
          PruneSubtree(ch.get(), all_cols, /*preserve_all=*/false);
        }
      }
      return IdentityRemap(node->schema.size());
    }

    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return IdentityRemap(filter.schema.size());
      }
      if (preserve_all) {
        return PruneSubtree(filter.children[0].get(), {}, true);
      }
      std::set<uint32_t> child_needed = needed_positions;
      CollectReferencedColumns(filter.predicate.get(), &child_needed);
      auto child_remap =
          PruneSubtree(filter.children[0].get(), child_needed, false);
      filter.schema = filter.children[0]->schema;
      RemapColumnIndices(filter.predicate.get(), child_remap);
      return child_remap;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return IdentityRemap(join.schema.size());
      }

      const size_t old_left_w = join.children[0]->schema.size();
      const size_t old_right_w = join.children[1]->schema.size();
      const bool is_semi_anti =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI);

      std::set<uint32_t> left_needed;
      std::set<uint32_t> right_needed;

      auto add_cols = [&](const std::set<uint32_t>& cols) {
        for (uint32_t c : cols) {
          if (c < old_left_w) {
            left_needed.insert(c);
          } else if (c < old_left_w + old_right_w) {
            right_needed.insert(c - static_cast<uint32_t>(old_left_w));
          }
        }
      };

      if (preserve_all) {
        for (uint32_t i = 0; i < old_left_w; ++i) left_needed.insert(i);
        if (!is_semi_anti) {
          for (uint32_t j = 0; j < old_right_w; ++j) right_needed.insert(j);
        }
      } else {
        add_cols(needed_positions);
      }
      std::set<uint32_t> cond_cols;
      CollectReferencedColumns(join.condition.get(), &cond_cols);
      add_cols(cond_cols);

      auto left_remap =
          PruneSubtree(join.children[0].get(), left_needed, preserve_all);
      // Right child of SEMI/ANTI only supplies columns referenced by
      // `join.condition`, even under `UPDATE`/`DELETE` `preserve_all`.
      auto right_remap = PruneSubtree(
          join.children[1].get(), right_needed,
          is_semi_anti ? false : preserve_all);

      const uint32_t new_left_w =
          static_cast<uint32_t>(join.children[0]->schema.size());
      std::vector<uint32_t> cond_remap(old_left_w + old_right_w, 0);
      for (size_t i = 0; i < old_left_w && i < left_remap.size(); ++i) {
        cond_remap[i] = left_remap[i];
      }
      for (size_t j = 0; j < old_right_w && j < right_remap.size(); ++j) {
        cond_remap[old_left_w + j] = new_left_w + right_remap[j];
      }

      join.schema = LogicalJoin::JoinOutputSchema(
          join.join_type, join.children[0]->schema, join.children[1]->schema);
      RemapColumnIndices(join.condition.get(), cond_remap);
      if (is_semi_anti) {
        return left_remap;
      }
      return cond_remap;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return IdentityRemap(proj.schema.size());
      }
      std::set<uint32_t> child_needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedColumns(expr.get(), &child_needed);
      }
      auto child_remap =
          PruneSubtree(proj.children[0].get(), child_needed, false);
      for (auto& expr : proj.expressions) {
        RemapColumnIndices(expr.get(), child_remap);
      }
      return IdentityRemap(proj.schema.size());
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return IdentityRemap(sub.schema.size());
      }

      const size_t prev_width = sub.schema.size();
      if (!preserve_all &&
          sub.children[0]->kind == LogicalPlanKind::PROJECTION) {
        auto& proj = static_cast<LogicalProjection&>(*sub.children[0]);
        if (proj.schema.size() == prev_width &&
            proj.expressions.size() == prev_width) {
          std::vector<uint32_t> old_to_new(prev_width, 0);
          std::vector<std::unique_ptr<BoundExpr>> new_exprs;
          std::vector<ColumnSchema> new_proj_schema;
          std::vector<ColumnSchema> new_sub_schema;
          new_exprs.reserve(needed_positions.size());
          new_proj_schema.reserve(needed_positions.size());
          new_sub_schema.reserve(needed_positions.size());

          std::set<uint32_t> child_needed;
          uint32_t next_slot = 0;
          for (uint32_t old_pos : needed_positions) {
            if (old_pos >= prev_width) {
              continue;
            }
            old_to_new[old_pos] = next_slot++;
            CollectReferencedColumns(proj.expressions[old_pos].get(),
                                     &child_needed);
            new_exprs.push_back(std::move(proj.expressions[old_pos]));
            new_proj_schema.push_back(std::move(proj.schema[old_pos]));
            new_sub_schema.push_back(std::move(sub.schema[old_pos]));
          }

          proj.expressions = std::move(new_exprs);
          proj.schema = std::move(new_proj_schema);
          sub.schema = std::move(new_sub_schema);

          if (!proj.children.empty() && proj.children[0] != nullptr) {
            auto child_remap =
                PruneSubtree(proj.children[0].get(), child_needed, false);
            for (auto& expr : proj.expressions) {
              RemapColumnIndices(expr.get(), child_remap);
            }
          }
          return old_to_new;
        }
      }

      // Blocking/non-projection boundary (`DISTINCT`, `LIMIT`, `AGGREGATE`,
      // `SORT`, etc.): preserve all subquery output columns while still
      // pruning unused underlying table columns inside the subquery tree.
      std::set<uint32_t> all_cols;
      for (uint32_t i = 0;
           i < static_cast<uint32_t>(sub.children[0]->schema.size()); ++i) {
        all_cols.insert(i);
      }
      auto child_remap =
          PruneSubtree(sub.children[0].get(), all_cols, preserve_all);
      if (child_remap.size() == prev_width &&
          sub.children[0]->schema.size() == prev_width) {
        std::vector<ColumnSchema> new_schema(prev_width);
        for (size_t i = 0; i < prev_width; ++i) {
          new_schema[child_remap[i]] = std::move(sub.schema[i]);
        }
        sub.schema = std::move(new_schema);
        return child_remap;
      }
      return IdentityRemap(prev_width);
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return IdentityRemap(agg.schema.size());
      }
      std::set<uint32_t> child_needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedColumns(gb.get(), &child_needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedColumns(a.get(), &child_needed);
      }
      auto child_remap =
          PruneSubtree(agg.children[0].get(), child_needed, false);
      for (auto& gb : agg.group_by) {
        RemapColumnIndices(gb.get(), child_remap);
      }
      for (auto& a : agg.aggregates) {
        RemapColumnIndices(a.get(), child_remap);
      }
      return IdentityRemap(agg.schema.size());
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return IdentityRemap(sort.schema.size());
      }
      std::set<uint32_t> child_needed = needed_positions;
      for (const auto& ob : sort.order_by) {
        CollectReferencedColumns(ob.expr.get(), &child_needed);
      }
      auto child_remap =
          PruneSubtree(sort.children[0].get(), child_needed, preserve_all);
      sort.schema = sort.children[0]->schema;
      for (auto& ob : sort.order_by) {
        RemapColumnIndices(ob.expr.get(), child_remap);
      }
      return child_remap;
    }

    case LogicalPlanKind::LIMIT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return IdentityRemap(node->schema.size());
      }
      auto child_remap =
          PruneSubtree(node->children[0].get(), needed_positions, preserve_all);
      node->schema = node->children[0]->schema;
      return child_remap;
    }

    case LogicalPlanKind::DISTINCT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return IdentityRemap(node->schema.size());
      }
      // Distinct deduplicates across ALL columns of its child schema.
      std::set<uint32_t> all_cols;
      for (uint32_t i = 0;
           i < static_cast<uint32_t>(node->children[0]->schema.size()); ++i) {
        all_cols.insert(i);
      }
      auto child_remap =
          PruneSubtree(node->children[0].get(), all_cols, preserve_all);
      node->schema = node->children[0]->schema;
      return child_remap;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      if (lr.children.empty() || lr.children[0] == nullptr) {
        return IdentityRemap(lr.schema.size());
      }
      if (preserve_all) {
        return PruneSubtree(lr.children[0].get(), {}, true);
      }

      // Retain every target table's PK columns alongside upstream projection
      // columns so `PhysicalLockRows` can always encode the exact row logical
      // key even when PK columns are omitted from the `SELECT` target list.
      std::set<uint32_t> child_needed = needed_positions;
      for (const RowLockPlanTarget& target : lr.targets) {
        for (uint32_t pk_pos : target.pk_col_positions) {
          child_needed.insert(pk_pos);
        }
      }

      auto child_remap =
          PruneSubtree(lr.children[0].get(), child_needed, false);
      lr.schema = lr.children[0]->schema;

      for (RowLockPlanTarget& target : lr.targets) {
        for (uint32_t& pk_pos : target.pk_col_positions) {
          if (pk_pos < child_remap.size()) {
            pk_pos = child_remap[pk_pos];
          }
        }
      }

      // Filter `epq_base_col_map` strictly to columns present in
      // `child_needed` (preventing pruned slots whose `child_remap` defaults to
      // `0` from aliasing slot `0` during EPQ refresh) and remap positions.
      std::vector<std::pair<uint32_t, uint32_t>> pruned_epq_map;
      pruned_epq_map.reserve(lr.epq_base_col_map.size());
      for (const auto& [old_child_pos, table_col_idx] : lr.epq_base_col_map) {
        if (child_needed.contains(old_child_pos) &&
            old_child_pos < child_remap.size()) {
          pruned_epq_map.emplace_back(child_remap[old_child_pos],
                                      table_col_idx);
        }
      }
      lr.epq_base_col_map = std::move(pruned_epq_map);
      return child_remap;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        PruneSubtree(node->children[0].get(), {}, /*preserve_all=*/true);
      }
      return {};
    }
  }

  return {};
}

}  // namespace

void PruneColumnsInPlan(LogicalPlanNode* root) {
  if (root == nullptr) {
    return;
  }

  std::set<uint32_t> root_needed;
  for (uint32_t i = 0; i < static_cast<uint32_t>(root->schema.size()); ++i) {
    root_needed.insert(i);
  }
  PruneSubtree(root, root_needed, /*preserve_all=*/false);
}

void FinalizeCoveringFlags(LogicalPlanNode* node) {
  if (node == nullptr) {
    return;
  }

  for (auto& child : node->children) {
    FinalizeCoveringFlags(child.get());
  }

  if (node->kind == LogicalPlanKind::INDEX_SCAN) {
    auto& scan = static_cast<LogicalIndexScan&>(*node);
    if (scan.table != nullptr) {
      scan.spec.is_covering = optimizer_detail::ComputeIsCovering(
          *scan.table, scan.spec, scan.projected_col_indices);
    }
  }
}

}  // namespace rocksql
