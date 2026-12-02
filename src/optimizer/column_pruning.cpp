// =============================================================================
// optimizer/column_pruning.cpp — Multi-Table Column Pruning & Covering Flags
// =============================================================================
//
// Implements Pass 6 (`PruneColumnsInPlan` + `FinalizeCoveringFlags`):
//   1. `PruneColumnsInPlan`: walks the logical plan top-down tracking the set
//      of `needed_bindings` (`std::unordered_set<ColumnBinding>`) at each
//      operator boundary, compacting scan outputs (`LogicalGet`,
//      `LogicalVirtualScan`, `LogicalIndexScan`) and derived
//      `LogicalSubquery(LogicalProjection)` boundaries directly by binding
//      membership. Because every logical expression references columns by
//      stable `ColumnBinding`, pruning requires ZERO upward `old_to_new`
//      permutations and ZERO parent expression or `LockRows` remapping.
//      Invariants:
//        - `UPDATE` / `DELETE` set `preserve_all = true` down the target side
//          so physical DML operators receive full table schemas (including
//          hidden `_rowid`), while `SEMI` / `ANTI` right children still prune
//          to join condition columns only.
//        - `DISTINCT` and `UNION` preserve all child columns to keep set
//          deduplication and arm-alignment schemas intact.
//        - `LOCK_ROWS` retains every target table's `pk_col_bindings` alongside
//          upstream needed bindings so `PhysicalLockRows` always receives the
//          required row-lock keys even when PK / `_rowid` is absent from
//          `SELECT`.
//   2. `FinalizeCoveringFlags`: recomputes `IndexScanSpec::is_covering` via
//      `optimizer_detail::ComputeIsCovering` AFTER pruning has dropped unused
//      base columns, turning previously non-covering index scans covering when
//      only indexed/PK columns survive.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

void PruneSubtree(LogicalPlanNode* node,
                  const std::unordered_set<ColumnBinding>& needed_bindings,
                  bool preserve_all) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN: {
      if (preserve_all) {
        return;
      }

      std::vector<uint32_t>* projected_cols = nullptr;
      if (node->kind == LogicalPlanKind::GET) {
        projected_cols = &static_cast<LogicalGet&>(*node).projected_col_indices;
      } else if (node->kind == LogicalPlanKind::VIRTUAL_SCAN) {
        projected_cols =
            &static_cast<LogicalVirtualScan&>(*node).projected_col_indices;
      } else {
        projected_cols =
            &static_cast<LogicalIndexScan&>(*node).projected_col_indices;
      }

      const size_t prev_width = projected_cols->size();
      std::vector<uint32_t> new_projected_cols;
      std::vector<ColumnSchema> new_scan_schema;
      std::vector<ColumnBinding> new_bindings;
      new_projected_cols.reserve(needed_bindings.size());
      new_scan_schema.reserve(needed_bindings.size());
      new_bindings.reserve(needed_bindings.size());

      for (size_t i = 0;
           i < prev_width && i < node->schema.size() && i < node->bindings.size();
           ++i) {
        if (needed_bindings.contains(node->bindings[i])) {
          new_projected_cols.push_back((*projected_cols)[i]);
          new_scan_schema.push_back(std::move(node->schema[i]));
          new_bindings.push_back(node->bindings[i]);
        }
      }

      *projected_cols = std::move(new_projected_cols);
      node->schema = std::move(new_scan_schema);
      node->bindings = std::move(new_bindings);
      return;
    }

    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return;

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node->children.size() >= 2) {
        if (node->children[0] != nullptr) {
          std::unordered_set<ColumnBinding> prod_all(
              node->children[0]->bindings.begin(),
              node->children[0]->bindings.end());
          PruneSubtree(node->children[0].get(), prod_all,
                       /*preserve_all=*/false);
        }
        if (node->children[1] != nullptr) {
          PruneSubtree(node->children[1].get(), needed_bindings, preserve_all);
          node->schema = node->children[1]->schema;
          node->bindings = node->children[1]->bindings;
        }
      }
      return;
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          std::unordered_set<ColumnBinding> all_bindings(ch->bindings.begin(),
                                                         ch->bindings.end());
          PruneSubtree(ch.get(), all_bindings, /*preserve_all=*/false);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return;
      }

      if (preserve_all) {
        PruneSubtree(filter.children[0].get(), {}, /*preserve_all=*/true);
        filter.schema = filter.children[0]->schema;
        filter.bindings = filter.children[0]->bindings;
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      CollectReferencedBindings(filter.predicate.get(), &child_needed);
      PruneSubtree(filter.children[0].get(), child_needed,
                   /*preserve_all=*/false);
      filter.schema = filter.children[0]->schema;
      filter.bindings = filter.children[0]->bindings;
      return;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return;
      }

      const std::unordered_set<ColumnBinding> left_avail(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_avail(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());
      const bool is_semi_anti_mark =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI ||
           join.join_type == JoinType::MARK);

      std::unordered_set<ColumnBinding> left_needed;
      std::unordered_set<ColumnBinding> right_needed;

      auto add_bindings = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (left_avail.contains(b)) {
            left_needed.insert(b);
          } else if (right_avail.contains(b)) {
            right_needed.insert(b);
          }
        }
      };

      if (preserve_all) {
        left_needed = left_avail;
        if (!is_semi_anti_mark) {
          right_needed = right_avail;
        }
      } else {
        add_bindings(needed_bindings);
      }

      std::unordered_set<ColumnBinding> cond_bindings;
      CollectReferencedBindings(join.condition.get(), &cond_bindings);
      CollectReferencedBindings(join.mark_test_expr.get(), &cond_bindings);
      add_bindings(cond_bindings);

      PruneSubtree(join.children[0].get(), left_needed, preserve_all);
      // Right child of SEMI/ANTI/MARK only supplies columns referenced by
      // `join.condition` / `join.mark_test_expr`, even under `preserve_all`.
      PruneSubtree(join.children[1].get(), right_needed,
                   is_semi_anti_mark ? false : preserve_all);

      join.schema = LogicalJoin::JoinOutputSchema(
          join.join_type, join.children[0]->schema, join.children[1]->schema,
          join.mark_col_name);
      join.bindings = LogicalJoin::JoinOutputBindings(
          join.join_type, join.children[0]->bindings,
          join.children[1]->bindings, join.mark_binding);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return;
      }

      const std::unordered_set<ColumnBinding> left_avail(
          dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_avail(
          dj.children[1]->bindings.begin(), dj.children[1]->bindings.end());
      const bool is_semi_anti_mark =
          (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI ||
           dj.join_type == JoinType::MARK);

      std::unordered_set<ColumnBinding> left_needed;
      std::unordered_set<ColumnBinding> right_needed;

      auto add_bindings = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (left_avail.contains(b)) {
            left_needed.insert(b);
          } else if (right_avail.contains(b)) {
            right_needed.insert(b);
          }
        }
      };

      if (preserve_all) {
        left_needed = left_avail;
        if (!is_semi_anti_mark) {
          right_needed = right_avail;
        }
      } else {
        add_bindings(needed_bindings);
      }

      for (const ColumnBinding& cb : dj.correlated_bindings) {
        if (left_avail.contains(cb)) {
          left_needed.insert(cb);
        }
      }
      std::unordered_set<ColumnBinding> cond_bindings;
      CollectReferencedBindings(dj.condition.get(), &cond_bindings);
      CollectReferencedBindings(dj.mark_test_expr.get(), &cond_bindings);
      add_bindings(cond_bindings);

      PruneSubtree(dj.children[0].get(), left_needed, preserve_all);
      PruneSubtree(dj.children[1].get(), right_needed,
                   is_semi_anti_mark ? false : preserve_all);

      dj.schema = LogicalJoin::JoinOutputSchema(
          dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
          dj.mark_col_name);
      dj.bindings = LogicalJoin::JoinOutputBindings(
          dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
          dj.mark_binding);
      return;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      auto& inlj = static_cast<LogicalIndexNestedLoopJoin&>(*node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return;
      }

      const std::unordered_set<ColumnBinding> outer_avail(
          inlj.children[0]->bindings.begin(), inlj.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> inner_avail(
          inlj.children[1]->bindings.begin(), inlj.children[1]->bindings.end());
      const bool is_semi_anti = (inlj.join_type == JoinType::SEMI ||
                                 inlj.join_type == JoinType::ANTI);

      std::unordered_set<ColumnBinding> outer_needed;
      std::unordered_set<ColumnBinding> inner_needed;

      auto add_bindings = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (outer_avail.contains(b)) {
            outer_needed.insert(b);
          } else if (inner_avail.contains(b)) {
            inner_needed.insert(b);
          }
        }
      };

      if (preserve_all) {
        outer_needed = outer_avail;
        if (!is_semi_anti) {
          inner_needed = inner_avail;
        }
      } else {
        add_bindings(needed_bindings);
      }

      // Retain every outer binding referenced by the inner index lookup spec,
      // plus every binding referenced by `inner_residual_filter` or
      // `residual_condition`.
      std::unordered_set<ColumnBinding> expr_bindings;
      if (inlj.children[1]->kind == LogicalPlanKind::INDEX_SCAN) {
        const auto& inner_scan =
            static_cast<const LogicalIndexScan&>(*inlj.children[1]);
        for (const IndexScanRange& rng : inner_scan.spec.ranges) {
          for (const auto& e : rng.eq_prefix_exprs) {
            CollectReferencedBindings(e.get(), &expr_bindings);
          }
          if (rng.range_low.has_value()) {
            CollectReferencedBindings(rng.range_low->expr.get(), &expr_bindings);
          }
          if (rng.range_high.has_value()) {
            CollectReferencedBindings(rng.range_high->expr.get(),
                                      &expr_bindings);
          }
        }
      }
      CollectReferencedBindings(inlj.inner_residual_filter.get(),
                                &expr_bindings);
      CollectReferencedBindings(inlj.residual_condition.get(), &expr_bindings);
      add_bindings(expr_bindings);

      PruneSubtree(inlj.children[0].get(), outer_needed, preserve_all);
      // For `SEMI`/`ANTI` without residual inner columns, `inner_needed` is
      // empty so `FinalizeCoveringFlags` upgrades secondary probes to covering!
      PruneSubtree(inlj.children[1].get(), inner_needed,
                   is_semi_anti ? false : preserve_all);

      inlj.schema = LogicalIndexNestedLoopJoin::InljOutputSchema(
          inlj.join_type, inlj.output_outer_first, inlj.children[0]->schema,
          inlj.children[1]->schema);
      inlj.bindings = LogicalIndexNestedLoopJoin::InljOutputBindings(
          inlj.join_type, inlj.output_outer_first, inlj.children[0]->bindings,
          inlj.children[1]->bindings);
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedBindings(expr.get(), &child_needed);
      }
      PruneSubtree(proj.children[0].get(), child_needed,
                   /*preserve_all=*/false);
      return;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return;
      }

      const size_t prev_width = sub.bindings.size();
      if (!preserve_all &&
          sub.children[0]->kind == LogicalPlanKind::PROJECTION) {
        auto& proj = static_cast<LogicalProjection&>(*sub.children[0]);
        if (proj.schema.size() == prev_width &&
            proj.bindings.size() == prev_width &&
            proj.expressions.size() == prev_width &&
            sub.schema.size() == prev_width) {
          std::vector<std::unique_ptr<BoundExpr>> new_exprs;
          std::vector<ColumnSchema> new_proj_schema;
          std::vector<ColumnBinding> new_proj_bindings;
          std::vector<ColumnSchema> new_sub_schema;
          std::vector<ColumnBinding> new_sub_bindings;
          new_exprs.reserve(needed_bindings.size());
          new_proj_schema.reserve(needed_bindings.size());
          new_proj_bindings.reserve(needed_bindings.size());
          new_sub_schema.reserve(needed_bindings.size());
          new_sub_bindings.reserve(needed_bindings.size());

          std::unordered_set<ColumnBinding> child_needed;
          for (size_t i = 0; i < prev_width; ++i) {
            if (!needed_bindings.contains(sub.bindings[i])) {
              continue;
            }
            CollectReferencedBindings(proj.expressions[i].get(), &child_needed);
            new_exprs.push_back(std::move(proj.expressions[i]));
            new_proj_schema.push_back(std::move(proj.schema[i]));
            new_proj_bindings.push_back(proj.bindings[i]);
            new_sub_schema.push_back(std::move(sub.schema[i]));
            new_sub_bindings.push_back(sub.bindings[i]);
          }

          proj.expressions = std::move(new_exprs);
          proj.schema = std::move(new_proj_schema);
          proj.bindings = std::move(new_proj_bindings);
          sub.schema = std::move(new_sub_schema);
          sub.bindings = std::move(new_sub_bindings);

          if (!proj.children.empty() && proj.children[0] != nullptr) {
            PruneSubtree(proj.children[0].get(), child_needed,
                         /*preserve_all=*/false);
          }
          return;
        }
      }

      // Blocking/non-projection boundary (`DISTINCT`, `LIMIT`, `AGGREGATE`,
      // `SORT`, `UNION`, etc.): preserve all subquery output columns while
      // still pruning unused underlying table columns inside the subquery.
      std::unordered_set<ColumnBinding> all_child_bindings(
          sub.children[0]->bindings.begin(), sub.children[0]->bindings.end());
      PruneSubtree(sub.children[0].get(), all_child_bindings, preserve_all);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedBindings(gb.get(), &child_needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedBindings(a.get(), &child_needed);
      }
      PruneSubtree(agg.children[0].get(), child_needed,
                   /*preserve_all=*/false);
      return;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const auto& p : win.partition_by) {
        CollectReferencedBindings(p.get(), &child_needed);
      }
      for (const auto& ob : win.order_by) {
        CollectReferencedBindings(ob.expr.get(), &child_needed);
      }
      for (const auto& w : win.windows) {
        CollectReferencedBindings(w.get(), &child_needed);
      }

      PruneSubtree(win.children[0].get(), child_needed, preserve_all);

      // Rebuild pass-through prefix from pruned child while preserving
      // trailing window output columns `{win.table_index, 0..m-1}`.
      const size_t win_count = win.windows.size();
      const size_t old_prefix =
          (win.schema.size() >= win_count) ? (win.schema.size() - win_count)
                                           : 0;
      std::vector<ColumnSchema> new_schema = win.children[0]->schema;
      std::vector<ColumnBinding> new_bindings = win.children[0]->bindings;
      for (size_t i = old_prefix; i < win.schema.size(); ++i) {
        new_schema.push_back(std::move(win.schema[i]));
      }
      for (size_t i = old_prefix; i < win.bindings.size(); ++i) {
        new_bindings.push_back(win.bindings[i]);
      }
      win.schema = std::move(new_schema);
      win.bindings = std::move(new_bindings);
      return;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const auto& ob : sort.order_by) {
        CollectReferencedBindings(ob.expr.get(), &child_needed);
      }
      PruneSubtree(sort.children[0].get(), child_needed, preserve_all);
      sort.schema = sort.children[0]->schema;
      sort.bindings = sort.children[0]->bindings;
      return;
    }

    case LogicalPlanKind::LIMIT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }

      PruneSubtree(node->children[0].get(), needed_bindings, preserve_all);
      node->schema = node->children[0]->schema;
      node->bindings = node->children[0]->bindings;
      return;
    }

    case LogicalPlanKind::DISTINCT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }

      // Distinct deduplicates across ALL columns of its child schema.
      std::unordered_set<ColumnBinding> all_child_bindings(
          node->children[0]->bindings.begin(),
          node->children[0]->bindings.end());
      PruneSubtree(node->children[0].get(), all_child_bindings, preserve_all);
      node->schema = node->children[0]->schema;
      node->bindings = node->children[0]->bindings;
      return;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      if (lr.children.empty() || lr.children[0] == nullptr) {
        return;
      }

      if (preserve_all) {
        PruneSubtree(lr.children[0].get(), {}, /*preserve_all=*/true);
        lr.schema = lr.children[0]->schema;
        lr.bindings = lr.children[0]->bindings;
        return;
      }

      // Retain every target table's PK / `_rowid` bindings alongside upstream
      // needed bindings so `PhysicalLockRows` always receives the row-lock key
      // columns even when they are absent from the `SELECT` target list.
      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const LogicalRowLockTarget& lt : lr.logical_targets) {
        for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
          child_needed.insert(pk_b);
        }
      }

      PruneSubtree(lr.children[0].get(), child_needed, /*preserve_all=*/false);
      lr.schema = lr.children[0]->schema;
      lr.bindings = lr.children[0]->bindings;
      return;
    }

    case LogicalPlanKind::INSERT: {
      // `INSERT` consumes every output column of its child (`LogicalValues` or
      // the column-alignment `LogicalProjection` for `INSERT ... SELECT`), but
      // unused columns inside deeper source scans can be pruned cleanly.
      if (!node->children.empty() && node->children[0] != nullptr) {
        std::unordered_set<ColumnBinding> child_needed(
            node->children[0]->bindings.begin(),
            node->children[0]->bindings.end());
        PruneSubtree(node->children[0].get(), child_needed,
                     /*preserve_all=*/false);
      }
      return;
    }

    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }

      const bool has_from =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).has_from_clause
              : static_cast<const LogicalDelete&>(*node).has_from_clause;
      if (!has_from) {
        PruneSubtree(node->children[0].get(), {}, /*preserve_all=*/true);
        return;
      }

      // Multi-table `UPDATE ... FROM` / `DELETE ... USING`: preserve ALL
      // target table columns (including hidden `_rowid`) plus every binding
      // referenced in `SET` assignments or enclosing `RETURNING` projections,
      // while allowing unused `FROM`/`USING` columns to be pruned cleanly.
      const TableCatalogEntry* tbl =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).table.get()
              : static_cast<const LogicalDelete&>(*node).table.get();
      const uint64_t target_tbl_idx =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).table_index
              : static_cast<const LogicalDelete&>(*node).table_index;
      const bool has_returning =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).has_returning
              : static_cast<const LogicalDelete&>(*node).has_returning;

      std::unordered_set<ColumnBinding> child_needed;
      if (tbl != nullptr) {
        for (uint32_t c = 0; c < static_cast<uint32_t>(tbl->columns.size());
             ++c) {
          child_needed.insert(ColumnBinding{target_tbl_idx, c});
        }
      }

      if (node->kind == LogicalPlanKind::UPDATE) {
        const auto& upd = static_cast<const LogicalUpdate&>(*node);
        for (const BoundUpdateAssignment& assign : upd.assignments) {
          CollectReferencedBindings(assign.value.get(), &child_needed);
        }
      }

      for (const ColumnBinding& b : needed_bindings) {
        child_needed.insert(b);
      }

      PruneSubtree(node->children[0].get(), child_needed,
                   /*preserve_all=*/false);

      // Tighten `RETURNING`'s `from`-column suffix to retain ONLY bindings
      // present in BOTH `needed_bindings` AND `child->bindings` so join-only
      // or `SET`-only `FROM` columns are never copied into `DmlReturningState`.
      if (has_returning && tbl != nullptr) {
        const size_t total = tbl->columns.size();
        const size_t user_cols =
            (tbl->has_hidden_rowid && total > 0) ? (total - 1) : total;
        std::unordered_set<ColumnBinding> surviving_child(
            node->children[0]->bindings.begin(),
            node->children[0]->bindings.end());

        std::vector<ColumnSchema> new_schema;
        std::vector<ColumnBinding> new_bindings;
        new_schema.reserve(node->schema.size());
        new_bindings.reserve(node->bindings.size());

        for (size_t i = 0; i < node->bindings.size(); ++i) {
          if (i < user_cols ||
              (needed_bindings.contains(node->bindings[i]) &&
               surviving_child.contains(node->bindings[i]))) {
            new_schema.push_back(node->schema[i]);
            new_bindings.push_back(node->bindings[i]);
          }
        }
        node->schema = std::move(new_schema);
        node->bindings = std::move(new_bindings);
      }
      return;
    }
  }
}

}  // namespace

void PruneColumnsInPlan(LogicalPlanNode* root) {
  if (root == nullptr) {
    return;
  }

  std::unordered_set<ColumnBinding> root_needed(root->bindings.begin(),
                                                root->bindings.end());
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
