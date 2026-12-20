// =============================================================================
// optimizer/analysis/logical_properties.cpp — Memoized LogicalPropertyDeriver
// =============================================================================
//
// Implements bottom-up O(N) scoped memoization of `LogicalProperties` across
// scans, CTEs, joins, aggregates/windows, and set-ops/pass-through operators.
// Predicate/FD/uniqueness analysis and `ComputeFilterOrProjectionNode` live in
// `src/optimizer/analysis/predicate_properties.cpp`.
// =============================================================================

#include "optimizer/analysis/logical_properties.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties_internal.hpp"
#include "optimizer/cbo/cost_model_internal.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"

namespace rocksql {
namespace {

using namespace optimizer_detail;
using logical_props_detail::AppendCompositeJoinKeys;
using logical_props_detail::AppendKeyDerivedFds;
using logical_props_detail::AsDirectColRef;
using logical_props_detail::ExtractFdsFromPredicate;
using logical_props_detail::ExtractNonNullsFromPredicate;
using logical_props_detail::FinalizeProperties;
using logical_props_detail::IsConstFalseOrNull;
using logical_props_detail::IsNonNullExpr;
using logical_props_detail::MatchesAtMostOneRow;
using logical_props_detail::PopulateBaseTableConstraints;

// Builds `LogicalColumnStatMap` for a base-table scan (`GET` / `INDEX_SCAN`).
// Stamps every projected column with a non-zero `scan_instance_id` derived
// from `table_index` so self-joins (`t t1 JOIN t t2`) never cross-contaminate
// single-scan multi-column MCV / dependency / backoff statistics.
LogicalColumnStatMap BuildBaseScanStatMap(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const CatalogView& catalog, const IndexScanSpec* spec = nullptr) {
  LogicalColumnStatMap out;
  auto sources = BuildScanColumnSources(table, projected_col_indices, catalog);
  if (spec != nullptr) {
    ApplyIndexSpecPinnedConstants(table, *spec, projected_col_indices,
                                  &sources);
  }
  const uint64_t scan_id = (table_index + 1u) & 0x7FFFFFFFFFFFFFFFULL;
  out.reserve(projected_col_indices.size());
  for (size_t i = 0; i < projected_col_indices.size() && i < sources.size();
       ++i) {
    sources[i].scan_instance_id = (scan_id == 0) ? 1u : scan_id;
    out.emplace(ColumnBinding{table_index, projected_col_indices[i]},
                std::move(sources[i]));
  }
  return out;
}

// RAII scope guard for pushing/restoring one CTE or work-table entry inside
// `LogicalPropertyDeriver::active_ctes_`.
class ScopedCteEntry {
 public:
  ScopedCteEntry(
      ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map,
      uint64_t cte_id, CteProducerProperties entry)
      : map_(map), cte_id_(cte_id) {
    if (const auto it = map_->find(cte_id_); it != map_->end()) {
      prev_ = std::move(it->second);
      it->second = std::move(entry);
    } else {
      map_->emplace(cte_id_, std::move(entry));
    }
  }

  ~ScopedCteEntry() {
    if (prev_.has_value()) {
      (*map_)[cte_id_] = std::move(*prev_);
    } else {
      map_->erase(cte_id_);
    }
  }

  ScopedCteEntry(const ScopedCteEntry&) = delete;
  ScopedCteEntry& operator=(const ScopedCteEntry&) = delete;

 private:
  ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map_;
  uint64_t cte_id_;
  std::optional<CteProducerProperties> prev_;
};

}  // namespace

// =============================================================================
// `LogicalPropertyDeriver` Implementation
// =============================================================================

LogicalPropertyDeriver::LogicalPropertyDeriver(
    const CatalogView& catalog, uint64_t snapshot_read_ts,
    const CteLogicalPropertiesMap* outer_ctes, SelectivityConfig sel_cfg)
    : catalog_(catalog),
      snapshot_read_ts_(snapshot_read_ts),
      sel_cfg_(sel_cfg) {
  if (outer_ctes != nullptr) {
    active_ctes_ = *outer_ctes;
  }
}

void LogicalPropertyDeriver::Clear() noexcept {
  cache_index_.clear();
  cache_storage_.clear();
  cache_hits_ = 0;
  cache_misses_ = 0;
}

const LogicalProperties& LogicalPropertyDeriver::Derive(
    const LogicalPlanNode& node) {
  if (const auto it = cache_index_.find(&node); it != cache_index_.end()) {
    ++cache_hits_;
    return cache_storage_[it->second];
  }

  ++cache_misses_;
  LogicalProperties computed = ComputeNode(node);
  FinalizeProperties(&computed, node.bindings);

  const size_t slot = cache_storage_.size();
  cache_storage_.push_back(std::move(computed));
  cache_index_.emplace(&node, slot);
  return cache_storage_[slot];
}

LogicalProperties LogicalPropertyDeriver::ComputeNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
      return ComputeScanNode(node);

    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return ComputeCteNode(node);

    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
      return ComputeFilterOrProjectionNode(node);

    case LogicalPlanKind::JOIN:
    case LogicalPlanKind::DEPENDENT_JOIN:
      return ComputeJoinOrInljNode(node);

    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::DISTINCT:
      return ComputeAggregateOrWindowNode(node);

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return ComputeSetOpOrPassThroughNode(node);
  }
  return LogicalProperties{};
}

LogicalProperties LogicalPropertyDeriver::ComputeScanNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      LogicalProperties props;
      if (get.table == nullptr) {
        props.estimated_rows = CostModel::kDefaultTableRows;
        return props;
      }

      // For a partitioned parent after static pruning, price cardinality as
      // the exact sum of surviving child partitions so DPhyp join ordering
      // reflects partition pruning while keeping 1 join relation.
      if (get.table->IsPartitionedParent() &&
          get.partition_pruning.has_value() &&
          get.partition_pruning->static_pruning_applied) {
        const auto& pp = *get.partition_pruning;
        if (pp.surviving_child_ids.empty()) {
          props.estimated_rows = 0.0;
          props.known_empty = true;
          props.max_one_row = true;
          return props;
        }
        double sum_rows = 0.0;
        const double parent_rows =
            CostModel::EstimateSeqScanRows(*get.table, catalog_);
        const double fallback_share =
            (pp.total_partition_count > 0)
                ? (parent_rows / static_cast<double>(pp.total_partition_count))
                : parent_rows;
        for (uint32_t cid : pp.surviving_child_ids) {
          auto c_res = catalog_.GetTableById(cid);
          if (c_res.ok() && c_res.value() != nullptr) {
            const LiveTableStatsView cstats = catalog_.GetLiveTableStats(cid);
            if (cstats.base != nullptr) {
              sum_rows += static_cast<double>(cstats.EffectiveRowCount());
            } else {
              sum_rows += fallback_share;
            }
          }
        }
        props.estimated_rows = sum_rows;
      } else {
        props.estimated_rows =
            CostModel::EstimateSeqScanRows(*get.table, catalog_);
      }

      props.column_stats = BuildBaseScanStatMap(
          get.table_index, *get.table, get.projected_col_indices, catalog_);
      PopulateBaseTableConstraints(get.table_index, *get.table,
                                   get.projected_col_indices, snapshot_read_ts_,
                                   &props);
      return props;
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(node);
      LogicalProperties props;
      props.estimated_rows =
          EstimateVirtualTableRows(vs.virtual_table, catalog_);
      return props;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(node);
      LogicalProperties props;
      props.estimated_rows = static_cast<double>(vals.rows.size());
      props.known_empty = vals.rows.empty();
      props.max_one_row = (vals.rows.size() <= 1);
      if (vals.rows.empty() || vals.bindings.empty()) {
        return props;
      }

      const size_t ncols = vals.bindings.size();
      for (size_t c = 0; c < ncols; ++c) {
        bool all_const = true;
        bool all_non_null = true;
        uint64_t null_count = 0;
        std::vector<Value> distinct_non_nulls;

        for (const auto& row : vals.rows) {
          if (c >= row.size() || row[c] == nullptr ||
              row[c]->kind != BoundExprKind::CONSTANT) {
            all_const = false;
            all_non_null = false;
            break;
          }
          const Value& v = static_cast<const BoundConstantExpr&>(*row[c]).value;
          if (v.IsNull()) {
            all_non_null = false;
            ++null_count;
          } else {
            const bool seen =
                std::any_of(distinct_non_nulls.begin(),
                            distinct_non_nulls.end(), [&](const Value& prev) {
                              return prev.Type() == v.Type() &&
                                     CompareNonNullPgValues(prev, v) == 0;
                            });
            if (!seen) {
              distinct_non_nulls.push_back(v);
            }
          }
        }

        if (all_non_null) {
          props.non_null_bindings.insert(vals.bindings[c]);
        }

        if (all_const) {
          ColumnStatSource src;
          if (c < vals.schema.size()) {
            src.col_type = vals.schema[c].type;
          }
          ColumnStats cs;
          cs.col_id = static_cast<uint32_t>(c);
          cs.null_frac = static_cast<double>(null_count) /
                         static_cast<double>(vals.rows.size());
          cs.ndv = static_cast<uint64_t>(distinct_non_nulls.size());
          src.col_stats = std::make_shared<const ColumnStats>(std::move(cs));

          if (null_count == 0 && distinct_non_nulls.size() == 1) {
            src.pinned_constant = distinct_non_nulls[0];
            if (IsExactFdType(src.col_type)) {
              props.functional_dependencies.push_back(
                  FunctionalDependency{{}, {vals.bindings[c]}});
            }
          } else if (null_count == vals.rows.size()) {
            props.functional_dependencies.push_back(
                FunctionalDependency{{}, {vals.bindings[c]}});
          }
          props.column_stats.emplace(vals.bindings[c], std::move(src));
        }
      }
      return props;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(node);
      const optimizer_detail::TableFuncEstimate est =
          optimizer_detail::EstimateTableFuncProperties(tf.func, tf.args,
                                                        tf.schema);

      LogicalProperties props;
      props.estimated_rows = est.estimated_rows;
      props.known_empty = est.known_empty;
      props.max_one_row = est.max_one_row;

      const size_t n = std::min(tf.bindings.size(), est.col_sources.size());
      for (size_t i = 0; i < n; ++i) {
        if (est.col_sources[i].col_stats != nullptr) {
          props.column_stats[tf.bindings[i]] = est.col_sources[i];
        }
      }
      if (!tf.bindings.empty()) {
        if (est.col0_non_null) {
          props.non_null_bindings.insert(tf.bindings[0]);
        }
        if (est.col0_unique) {
          props.unique_keys.push_back(
              UniqueKey{{tf.bindings[0]}, /*nulls_distinct=*/false});
        }
      }
      return props;
    }

    case LogicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const LogicalJsonTable&>(node);
      auto max_depth = [](auto& self,
                          const BoundJsonTablePlanNode* plan) -> size_t {
        if (plan == nullptr || plan->nested_children.empty()) {
          return 0u;
        }
        size_t d = 0u;
        for (const auto& child : plan->nested_children) {
          d = std::max(d, 1u + self(self, child.get()));
        }
        return d;
      };
      const size_t nested_depth = max_depth(max_depth, jt.root_plan.get());
      double est_rows = 10.0;
      for (size_t i = 0; i < nested_depth && est_rows < 1000.0; ++i) {
        est_rows *= 2.0;
      }

      LogicalProperties props;
      props.estimated_rows = std::min(est_rows, 1000.0);
      if (jt.root_plan != nullptr) {
        // Top-level `FOR ORDINALITY` columns are always non-null (1-based),
        // and are unique across the entire output relation ONLY when there are
        // no `NESTED` child branches that can fan out parent rows.
        const bool root_only = jt.root_plan->nested_children.empty();
        for (const BoundJsonTableColumn& col : jt.root_plan->columns) {
          if (col.kind == JsonTableColKind::ORDINALITY &&
              col.output_col_idx < jt.bindings.size()) {
            const ColumnBinding b = jt.bindings[col.output_col_idx];
            props.non_null_bindings.insert(b);
            if (root_only) {
              props.unique_keys.push_back(
                  UniqueKey{{b}, /*nulls_distinct=*/false});
            }
          }
        }
      }
      return props;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeCteNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const LogicalCteAnchor&>(node);
      if (anc.children.size() < 2 || anc.children[0] == nullptr ||
          anc.children[1] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      const LogicalProperties prod_props = Derive(*anc.children[0]);
      ScopedCteEntry guard(
          &active_ctes_.cte_producers, anc.cte_id,
          CteProducerProperties{prod_props, anc.children[0]->bindings});
      return Derive(*anc.children[1]);
    }

    case LogicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const LogicalCteScan&>(node);
      if (const auto it = active_ctes_.cte_producers.find(cs.cte_id);
          it != active_ctes_.cte_producers.end()) {
        LogicalProperties remapped = RemapLogicalPropertiesByPosition(
            it->second.props, it->second.output_bindings, cs.bindings);

        // Assign fresh per-consumer `scan_instance_id`s for every non-zero
        // producer scan instance so CTE self-joins (`c c1 JOIN c c2`) remain
        // strictly isolated while columns from the same CTE scan stay grouped.
        ankerl::unordered_dense::map<uint64_t, uint64_t> id_remap;
        for (auto& [_, src] : remapped.column_stats) {
          if (src.scan_instance_id == 0) {
            continue;
          }
          auto [rit, inserted] = id_remap.try_emplace(src.scan_instance_id, 0u);
          if (inserted) {
            rit->second = 0x8000000000000000ULL | (++next_cte_scan_remap_id_);
          }
          src.scan_instance_id = rit->second;
        }
        return remapped;
      }
      LogicalProperties fallback;
      fallback.estimated_rows = 100.0;
      return fallback;
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      const auto& ru = static_cast<const LogicalRecursiveUnion&>(node);
      if (ru.children.size() < 2 || ru.children[0] == nullptr ||
          ru.children[1] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      const LogicalProperties anchor_props = Derive(*ru.children[0]);

      // Build conservative working-table summary from `anchor_props` (clearing
      // pinned constants, keys, and non-nulls because recursive iterations may
      // produce new values, duplicates, or NULLs).
      LogicalProperties wt_props;
      wt_props.estimated_rows = anchor_props.estimated_rows;
      wt_props.known_empty = anchor_props.known_empty;
      wt_props.column_stats = anchor_props.column_stats;
      ClearPinnedConstantsLogical(&wt_props.column_stats);

      LogicalProperties rec_props;
      {
        ScopedCteEntry guard(&active_ctes_.work_table_producers, ru.cte_id,
                             CteProducerProperties{std::move(wt_props),
                                                   ru.children[0]->bindings});
        rec_props = Derive(*ru.children[1]);
      }

      LogicalProperties out;
      if (anchor_props.known_empty) {
        out.known_empty = true;
        out.max_one_row = true;
        out.estimated_rows = 0.0;
      } else {
        out.estimated_rows = std::max(1.0, anchor_props.estimated_rows * 10.0);
      }

      // Inherit anchor column stats (without pinned constants or scan instance
      // correlation IDs) positionally.
      const size_t n_anc =
          std::min(ru.children[0]->bindings.size(), ru.bindings.size());
      for (size_t i = 0; i < n_anc; ++i) {
        if (const auto it =
                anchor_props.column_stats.find(ru.children[0]->bindings[i]);
            it != anchor_props.column_stats.end()) {
          ColumnStatSource src = it->second;
          src.pinned_constant.reset();
          src.scan_instance_id = 0;
          out.column_stats.emplace(ru.bindings[i], std::move(src));
        }
      }

      // Non-null intersection of anchor and recursive term.
      const size_t n_rec =
          std::min(ru.children[1]->bindings.size(), ru.bindings.size());
      const size_t n_common = std::min(n_anc, n_rec);
      for (size_t i = 0; i < n_common; ++i) {
        if (anchor_props.non_null_bindings.contains(
                ru.children[0]->bindings[i]) &&
            rec_props.non_null_bindings.contains(ru.children[1]->bindings[i])) {
          out.non_null_bindings.insert(ru.bindings[i]);
        }
      }

      // Deduplicated `UNION` guarantees full-row strict uniqueness.
      if (!ru.union_all && !ru.bindings.empty()) {
        out.unique_keys.push_back(UniqueKey{ru.bindings, false});
      }
      return out;
    }

    case LogicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wts = static_cast<const LogicalWorkTableScan&>(node);
      if (const auto it = active_ctes_.work_table_producers.find(wts.cte_id);
          it != active_ctes_.work_table_producers.end()) {
        return RemapLogicalPropertiesByPosition(
            it->second.props, it->second.output_bindings, wts.bindings);
      }
      LogicalProperties fallback;
      fallback.estimated_rows = 100.0;
      return fallback;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeJoinOrInljNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      const LogicalProperties left = Derive(*join.children[0]);
      const LogicalProperties right = Derive(*join.children[1]);

      const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const ankerl::unordered_dense::set<ColumnBinding> right_bindings(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());

      const bool cond_false = IsConstFalseOrNull(join.condition.get());

      LogicalProperties out;
      // 1. Exact 9-JoinType `known_empty`.
      switch (join.join_type) {
        case JoinType::INNER:
        case JoinType::CROSS:
        case JoinType::SEMI:
          out.known_empty = left.known_empty || right.known_empty || cond_false;
          break;
        case JoinType::LEFT:
        case JoinType::ANTI:
        case JoinType::MARK:
        case JoinType::SINGLE:
          out.known_empty = left.known_empty;
          break;
        case JoinType::RIGHT:
          out.known_empty = right.known_empty;
          break;
        case JoinType::FULL:
          out.known_empty = left.known_empty && right.known_empty;
          break;
      }

      // 2. Column statistics propagation.
      out.column_stats = left.column_stats;
      LogicalColumnStatMap combined_for_est = left.column_stats;
      for (const auto& [k, v] : right.column_stats) {
        combined_for_est.emplace(k, v);
      }

      if (join.join_type != JoinType::SEMI &&
          join.join_type != JoinType::ANTI &&
          join.join_type != JoinType::MARK) {
        LogicalColumnStatMap r_stats = right.column_stats;
        if (join.join_type == JoinType::LEFT ||
            join.join_type == JoinType::FULL ||
            join.join_type == JoinType::SINGLE) {
          ClearPinnedConstantsLogical(&r_stats);
        }
        if (join.join_type == JoinType::RIGHT ||
            join.join_type == JoinType::FULL) {
          ClearPinnedConstantsLogical(&out.column_stats);
        }
        for (auto& [k, v] : r_stats) {
          out.column_stats.emplace(k, std::move(v));
        }
      }

      // 3. Cardinality estimation.
      if (out.known_empty) {
        out.estimated_rows = 0.0;
      } else {
        const CostEstimate l_est{left.estimated_rows, left.estimated_rows};
        const CostEstimate r_est{right.estimated_rows, right.estimated_rows};
        JoinCostContext join_ctx;
        join_ctx.catalog = catalog_;
        join_ctx.snapshot_read_ts = snapshot_read_ts_;
        out.estimated_rows =
            EstimateJoinStepLogical(join.join_type, l_est, r_est,
                                    join.condition.get(), combined_for_est,
                                    /*is_hash_join=*/true,
                                    kDefaultCostParameters, sel_cfg_, &join_ctx)
                .rows;
      }

      // 4. `non_null_bindings`, `functional_dependencies`, `max_one_row`, and
      //    `unique_keys`.
      const bool r_at_most_one =
          MatchesAtMostOneRow(right, left_bindings, join.condition.get());
      const bool l_at_most_one =
          MatchesAtMostOneRow(left, right_bindings, join.condition.get());

      switch (join.join_type) {
        case JoinType::INNER:
        case JoinType::CROSS:
          out.non_null_bindings = left.non_null_bindings;
          out.non_null_bindings.insert(right.non_null_bindings.begin(),
                                       right.non_null_bindings.end());
          ExtractNonNullsFromPredicate(join.condition.get(),
                                       &out.non_null_bindings);

          out.functional_dependencies = left.functional_dependencies;
          out.functional_dependencies.insert(
              out.functional_dependencies.end(),
              right.functional_dependencies.begin(),
              right.functional_dependencies.end());
          AppendKeyDerivedFds(left, join.children[0]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          AppendKeyDerivedFds(right, join.children[1]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          ExtractFdsFromPredicate(join.condition.get(),
                                  &out.functional_dependencies);

          out.max_one_row = out.known_empty ||
                            (left.max_one_row && r_at_most_one) ||
                            (right.max_one_row && l_at_most_one);
          if (r_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   left.unique_keys.begin(),
                                   left.unique_keys.end());
          }
          if (l_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   right.unique_keys.begin(),
                                   right.unique_keys.end());
          }
          AppendCompositeJoinKeys(left.unique_keys, right.unique_keys,
                                  &out.unique_keys);
          break;

        case JoinType::LEFT:
          out.non_null_bindings = left.non_null_bindings;
          out.functional_dependencies = left.functional_dependencies;
          AppendKeyDerivedFds(left, join.children[0]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          AppendKeyDerivedFds(right, join.children[1]->bindings,
                              /*nullable_side=*/true,
                              &out.functional_dependencies);
          out.max_one_row =
              left.known_empty || (left.max_one_row && r_at_most_one);
          if (r_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   left.unique_keys.begin(),
                                   left.unique_keys.end());
          }
          AppendCompositeJoinKeys(left.unique_keys, right.unique_keys,
                                  &out.unique_keys);
          break;

        case JoinType::RIGHT:
          out.non_null_bindings = right.non_null_bindings;
          out.functional_dependencies = right.functional_dependencies;
          AppendKeyDerivedFds(right, join.children[1]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          AppendKeyDerivedFds(left, join.children[0]->bindings,
                              /*nullable_side=*/true,
                              &out.functional_dependencies);
          out.max_one_row =
              right.known_empty || (right.max_one_row && l_at_most_one);
          if (l_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   right.unique_keys.begin(),
                                   right.unique_keys.end());
          }
          AppendCompositeJoinKeys(left.unique_keys, right.unique_keys,
                                  &out.unique_keys);
          break;

        case JoinType::FULL:
          out.max_one_row = out.known_empty ||
                            (left.known_empty && right.max_one_row) ||
                            (right.known_empty && left.max_one_row);
          // Emit composite key ONLY when both sides have strict non-empty keys
          // containing >= 1 provably non-NULL column (disjoint unmatched/matched
          // buckets).
          for (const UniqueKey& lk : left.unique_keys) {
            if (lk.nulls_distinct || lk.columns.empty()) {
              continue;
            }
            const bool l_has_nn =
                std::any_of(lk.columns.begin(), lk.columns.end(),
                            [&](const ColumnBinding& b) {
                              return left.non_null_bindings.contains(b);
                            });
            if (!l_has_nn) {
              continue;
            }
            for (const UniqueKey& rk : right.unique_keys) {
              if (rk.nulls_distinct || rk.columns.empty()) {
                continue;
              }
              const bool r_has_nn =
                  std::any_of(rk.columns.begin(), rk.columns.end(),
                              [&](const ColumnBinding& b) {
                                return right.non_null_bindings.contains(b);
                              });
              if (!r_has_nn) {
                continue;
              }
              UniqueKey combined;
              combined.columns.reserve(lk.columns.size() + rk.columns.size());
              combined.columns.insert(combined.columns.end(),
                                      lk.columns.begin(), lk.columns.end());
              combined.columns.insert(combined.columns.end(),
                                      rk.columns.begin(), rk.columns.end());
              combined.nulls_distinct = false;
              out.unique_keys.push_back(std::move(combined));
              if (out.unique_keys.size() >= kMaxUniqueKeys * 2) {
                break;
              }
            }
          }
          break;

        case JoinType::SEMI:
        case JoinType::ANTI:
        case JoinType::SINGLE:
          out.non_null_bindings = left.non_null_bindings;
          out.functional_dependencies = left.functional_dependencies;
          out.unique_keys = left.unique_keys;
          out.max_one_row = out.known_empty || left.max_one_row;
          break;

        case JoinType::MARK:
          out.non_null_bindings = left.non_null_bindings;
          if ((!join.mark_null_aware || right.known_empty) &&
              join.mark_binding.IsValid()) {
            out.non_null_bindings.insert(join.mark_binding);
          }
          out.functional_dependencies = left.functional_dependencies;
          out.unique_keys = left.unique_keys;
          out.max_one_row = out.known_empty || left.max_one_row;
          break;
      }

      return out;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      const LogicalProperties left = Derive(*dj.children[0]);
      const LogicalProperties right = Derive(*dj.children[1]);

      LogicalProperties out;
      if (dj.join_type == JoinType::INNER || dj.join_type == JoinType::SEMI) {
        out.known_empty = left.known_empty || right.known_empty;
      } else {
        out.known_empty = left.known_empty;
      }

      out.column_stats = left.column_stats;
      if (dj.join_type != JoinType::SEMI && dj.join_type != JoinType::ANTI &&
          dj.join_type != JoinType::MARK) {
        LogicalColumnStatMap r_stats = right.column_stats;
        if (dj.join_type == JoinType::LEFT ||
            dj.join_type == JoinType::SINGLE) {
          ClearPinnedConstantsLogical(&r_stats);
        }
        for (auto& [k, v] : r_stats) {
          out.column_stats.emplace(k, std::move(v));
        }
      }

      if (out.known_empty) {
        out.estimated_rows = 0.0;
      } else if (dj.join_type == JoinType::INNER) {
        out.estimated_rows =
            left.estimated_rows * std::max(1.0, right.estimated_rows);
      } else if (dj.join_type == JoinType::LEFT) {
        out.estimated_rows = std::max(
            left.estimated_rows, left.estimated_rows * right.estimated_rows);
      } else if (dj.join_type == JoinType::SEMI ||
                 dj.join_type == JoinType::ANTI) {
        out.estimated_rows = left.estimated_rows * 0.5;
      } else {
        out.estimated_rows = left.estimated_rows;
      }

      out.non_null_bindings = left.non_null_bindings;
      out.functional_dependencies = left.functional_dependencies;
      if (dj.join_type == JoinType::INNER) {
        out.non_null_bindings.insert(right.non_null_bindings.begin(),
                                     right.non_null_bindings.end());
        out.functional_dependencies.insert(
            out.functional_dependencies.end(),
            right.functional_dependencies.begin(),
            right.functional_dependencies.end());
        out.max_one_row =
            out.known_empty || (left.max_one_row && right.max_one_row);
        if (right.max_one_row) {
          out.unique_keys = left.unique_keys;
        }
      } else if (dj.join_type == JoinType::LEFT) {
        out.max_one_row =
            left.known_empty || (left.max_one_row && right.max_one_row);
        if (right.max_one_row) {
          out.unique_keys = left.unique_keys;
        }
      } else {
        // `SEMI` / `ANTI` / `MARK` / `SINGLE`.
        if (dj.join_type == JoinType::MARK &&
            (!dj.mark_null_aware || right.known_empty) &&
            dj.mark_binding.IsValid()) {
          out.non_null_bindings.insert(dj.mark_binding);
        }
        out.unique_keys = left.unique_keys;
        out.max_one_row = out.known_empty || left.max_one_row;
      }

      return out;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeAggregateOrWindowNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 1.0, .max_one_row = true};
      }

      const LogicalProperties& child = Derive(*agg.children[0]);
      LogicalProperties out;

      // Count empty grouping sets accurately (`ROLLUP(a)` / `CUBE(a)` /
      // `GROUPING SETS ((a), ())` emit 1 row per empty set even on empty input).
      size_t empty_set_count = 0;
      if (agg.grouping_sets.empty()) {
        empty_set_count = agg.group_by.empty() ? 1 : 0;
      } else {
        for (const auto& gs : agg.grouping_sets) {
          if (gs.empty()) {
            ++empty_set_count;
          }
        }
      }

      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();

      if (child.known_empty) {
        out.known_empty = (empty_set_count == 0);
        out.max_one_row = (empty_set_count <= 1);
        out.estimated_rows = static_cast<double>(empty_set_count);
      } else if (agg.group_by.empty()) {
        out.estimated_rows = static_cast<double>(set_count);
        out.max_one_row = (set_count <= 1);
      } else {
        auto estimate_set_ndv = [&](const std::vector<size_t>& indices) {
          std::vector<const BoundExpr*> active_exprs;
          active_exprs.reserve(indices.size());
          for (size_t idx : indices) {
            if (idx < agg.group_by.size()) {
              active_exprs.push_back(agg.group_by[idx].get());
            } else {
              active_exprs.push_back(nullptr);
            }
          }
          return EstimateMultiColDistinctRowsLogical(
              active_exprs, child.column_stats, child.estimated_rows,
              sel_cfg_.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
        };

        double out_rows = 0.0;
        if (agg.grouping_sets.empty()) {
          std::vector<size_t> all_idx(agg.group_by.size());
          for (size_t i = 0; i < agg.group_by.size(); ++i) {
            all_idx[i] = i;
          }
          out_rows = estimate_set_ndv(all_idx);
        } else {
          for (const auto& gs : agg.grouping_sets) {
            out_rows += gs.empty() ? 1.0 : estimate_set_ndv(gs);
          }
        }
        out.estimated_rows = std::max(1.0, out_rows);
        out.max_one_row =
            (set_count <= 1 && (empty_set_count == 1 || child.max_one_row));
      }

      // Compute the intersection of active `group_by` indices across all
      // grouping sets (columns omitted by any set get NULL-padded).
      ankerl::unordered_dense::set<size_t> common_gb_indices;
      if (agg.grouping_sets.empty()) {
        for (size_t i = 0; i < agg.group_by.size(); ++i) {
          common_gb_indices.insert(i);
        }
      } else {
        common_gb_indices.insert(agg.grouping_sets[0].begin(),
                                 agg.grouping_sets[0].end());
        for (size_t s = 1; s < agg.grouping_sets.size(); ++s) {
          ankerl::unordered_dense::set<size_t> cur(agg.grouping_sets[s].begin(),
                                                   agg.grouping_sets[s].end());
          for (auto it = common_gb_indices.begin();
               it != common_gb_indices.end();) {
            if (!cur.contains(*it)) {
              it = common_gb_indices.erase(it);
            } else {
              ++it;
            }
          }
        }
      }

      // Propagate `group_by` column stats & non-nulls.
      for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
           ++i) {
        const bool in_all_sets = common_gb_indices.contains(i);
        if (in_all_sets) {
          if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
            if (const auto it = child.column_stats.find(ref->binding);
                it != child.column_stats.end()) {
              ColumnStatSource src =
                  ProjectColumnStatSource(agg.group_by[i].get(), it->second);
              out.column_stats.emplace(agg.bindings[i], std::move(src));
            }
          }
          if (IsNonNullExpr(agg.group_by[i].get(), child.non_null_bindings)) {
            out.non_null_bindings.insert(agg.bindings[i]);
          }
        }
      }

      // `COUNT(...)` aggregates and `GROUPING(...)` bitmasks are always non-NULL.
      const size_t gb_count = agg.group_by.size();
      for (size_t a = 0; a < agg.aggregates.size(); ++a) {
        const size_t slot = gb_count + a;
        if (slot < agg.bindings.size() && agg.aggregates[a] != nullptr &&
            agg.aggregates[a]->func != nullptr &&
            agg.aggregates[a]->func->name == "count") {
          out.non_null_bindings.insert(agg.bindings[slot]);
        }
      }
      const size_t gf_offset = gb_count + agg.aggregates.size();
      for (size_t f = 0; f < agg.grouping_func_args.size(); ++f) {
        const size_t slot = gf_offset + f;
        if (slot < agg.bindings.size()) {
          out.non_null_bindings.insert(agg.bindings[slot]);
        }
      }

      // Single grouping set: active `group_by` output bindings form a strict
      // unique key (`IS NOT DISTINCT FROM`).
      if (set_count == 1) {
        std::vector<ColumnBinding> key_cols;
        if (agg.grouping_sets.empty()) {
          for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
               ++i) {
            key_cols.push_back(agg.bindings[i]);
          }
        } else {
          for (size_t idx : agg.grouping_sets[0]) {
            if (idx < agg.bindings.size()) {
              key_cols.push_back(agg.bindings[idx]);
            }
          }
        }
        if (!key_cols.empty()) {
          out.unique_keys.push_back(UniqueKey{std::move(key_cols), false});
        }
      }

      return out;
    }

    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(node);
      if (gf.children.empty() || gf.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      LogicalProperties child_p = Derive(*gf.children[0]);
      LogicalProperties out;
      out.estimated_rows = std::max(child_p.estimated_rows, 1.0);
      // Ungrouped gapfill synthesizes `[aligned_start, finish)` rows even when
      // the child produces 0 rows; grouped gapfill emits 0 rows if child is
      // provably empty.
      out.known_empty =
          gf.group_key_bindings.empty() ? false : child_p.known_empty;
      out.max_one_row = false;

      // Synthetic missing rows carry SQL `NULL` for EVERY non-key passthrough
      // column (including `COUNT(*)`) and may carry `NULL` for leading gaps of
      // `locf`/`interpolate`. Therefore ONLY `bucket_binding` and non-null
      // `group_key_bindings` are provably non-NULL!
      out.non_null_bindings.insert(gf.bucket_binding);
      for (const ColumnBinding& gb : gf.group_key_bindings) {
        if (child_p.non_null_bindings.contains(gb)) {
          out.non_null_bindings.insert(gb);
        }
      }
      return out;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      LogicalProperties out = Derive(*win.children[0]);
      const size_t child_cols = win.children[0]->bindings.size();

      // Check whether `partition_by` consists purely of direct non-volatile
      // column references (for `ROW_NUMBER()` unique key derivation).
      std::vector<ColumnBinding> part_bindings;
      bool part_all_direct = true;
      for (const auto& p : win.partition_by) {
        if (const auto* ref = AsDirectColRef(p.get())) {
          part_bindings.push_back(ref->binding);
        } else {
          part_all_direct = false;
          break;
        }
      }

      for (size_t i = 0; i < win.windows.size(); ++i) {
        const size_t slot = child_cols + i;
        if (slot >= win.bindings.size() || win.windows[i] == nullptr) {
          continue;
        }
        const BoundWindowExpr& we = *win.windows[i];
        const ColumnBinding win_b = win.bindings[slot];

        switch (we.win_kind) {
          case WindowFuncKind::ROW_NUMBER:
            out.non_null_bindings.insert(win_b);
            if (part_all_direct) {
              std::vector<ColumnBinding> key = part_bindings;
              key.push_back(win_b);
              out.unique_keys.push_back(UniqueKey{std::move(key), false});
            }
            break;
          case WindowFuncKind::RANK:
          case WindowFuncKind::DENSE_RANK:
          case WindowFuncKind::PERCENT_RANK:
          case WindowFuncKind::CUME_DIST:
            out.non_null_bindings.insert(win_b);
            break;
          case WindowFuncKind::NTILE:
            // `NTILE(NULL)` returns SQL `NULL` (window.cpp:1234-1237).
            if (!we.args.empty() &&
                IsNonNullExpr(we.args[0].get(), out.non_null_bindings)) {
              out.non_null_bindings.insert(win_b);
            }
            break;
          case WindowFuncKind::AGGREGATE:
            if (we.agg_func != nullptr && we.agg_func->name == "count") {
              out.non_null_bindings.insert(win_b);
            }
            break;
          default:
            break;
        }
      }

      return out;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      LogicalProperties out = Derive(*ptn.children[0]);
      if (!out.known_empty) {
        double part_ndv = 1.0;
        if (!ptn.partition_by.empty()) {
          std::vector<const BoundExpr*> part_exprs;
          part_exprs.reserve(ptn.partition_by.size());
          for (const auto& p : ptn.partition_by) {
            part_exprs.push_back(p.get());
          }
          part_ndv = EstimateMultiColDistinctRowsLogical(
              part_exprs, out.column_stats, out.estimated_rows,
              sel_cfg_.enable_extended_stats,
              /*unknown_col_default_ndv=*/10.0);
        }
        const double est_cap =
            part_ndv * static_cast<double>(std::max<int64_t>(1, ptn.limit_k));
        out.estimated_rows =
            std::min(out.estimated_rows, std::max(1.0, est_cap));
        if (ptn.partition_by.empty() && ptn.limit_k <= 1 &&
            ptn.func_kind == PartitionedTopNFunc::ROW_NUMBER) {
          out.max_one_row = true;
        }
      }

      if (!ptn.bindings.empty()) {
        const ColumnBinding rank_b = ptn.bindings.back();
        out.non_null_bindings.insert(rank_b);
        if (ptn.func_kind == PartitionedTopNFunc::ROW_NUMBER) {
          std::vector<ColumnBinding> part_bindings;
          bool part_all_direct = true;
          for (const auto& p : ptn.partition_by) {
            if (const auto* ref = AsDirectColRef(p.get())) {
              part_bindings.push_back(ref->binding);
            } else {
              part_all_direct = false;
              break;
            }
          }
          if (part_all_direct) {
            part_bindings.push_back(rank_b);
            out.unique_keys.push_back(
                UniqueKey{std::move(part_bindings), false});
          }
        }
      }
      return out;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(node);
      if (dist.children.empty() || dist.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      LogicalProperties out = Derive(*dist.children[0]);
      if (out.known_empty) {
        out.estimated_rows = 0.0;
        return out;
      }

      const ankerl::unordered_dense::set<ColumnBinding> all_cols(
          dist.bindings.begin(), dist.bindings.end());
      if (!out.max_one_row &&
          !out.HasUniqueKeySubsetOf(all_cols, /*require_strict=*/true)) {
        if (const auto ext_rows = EstimateDistinctNodeRowsLogical(
                dist.bindings, out.column_stats, out.estimated_rows,
                sel_cfg_.enable_extended_stats);
            ext_rows.has_value()) {
          out.estimated_rows = *ext_rows;
        } else {
          out.estimated_rows = out.estimated_rows * 0.7;
        }
      }

      if (!dist.bindings.empty()) {
        out.unique_keys.push_back(UniqueKey{dist.bindings, false});
      }
      return out;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeSetOpOrPassThroughNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::UNION: {
      LogicalProperties out;
      out.estimated_rows = 0.0;

      std::vector<const LogicalPlanNode*> non_empty_nodes;
      std::vector<LogicalProperties> non_empty_props;
      for (const auto& ch : node.children) {
        if (ch == nullptr) {
          continue;
        }
        LogicalProperties cp = Derive(*ch);
        out.estimated_rows += cp.estimated_rows;
        if (!cp.known_empty) {
          non_empty_nodes.push_back(ch.get());
          non_empty_props.push_back(std::move(cp));
        }
      }

      if (non_empty_props.empty()) {
        out.known_empty = true;
        out.max_one_row = true;
        out.estimated_rows = 0.0;
        return out;
      }

      if (non_empty_props.size() == 1) {
        return RemapLogicalPropertiesByPosition(
            non_empty_props[0], non_empty_nodes[0]->bindings, node.bindings);
      }

      out.max_one_row = false;
      const size_t ncols = node.bindings.size();
      for (size_t c = 0; c < ncols; ++c) {
        // Non-null intersection across all non-empty branches.
        bool all_nn = true;
        bool all_have_stats = true;
        bool all_same_pin = true;
        std::optional<Value> first_pin;
        double weighted_nulls = 0.0;
        double total_rows = 0.0;
        uint64_t sum_ndv = 0;

        for (size_t b = 0; b < non_empty_props.size(); ++b) {
          const auto& br_bindings = non_empty_nodes[b]->bindings;
          const auto& br_props = non_empty_props[b];
          if (c >= br_bindings.size()) {
            all_nn = false;
            all_have_stats = false;
            all_same_pin = false;
            break;
          }
          const ColumnBinding br_b = br_bindings[c];
          if (!br_props.non_null_bindings.contains(br_b)) {
            all_nn = false;
          }

          const auto sit = br_props.column_stats.find(br_b);
          if (sit == br_props.column_stats.end()) {
            all_have_stats = false;
            all_same_pin = false;
            continue;
          }

          const ColumnStatSource& src = sit->second;
          if (!src.pinned_constant.has_value()) {
            all_same_pin = false;
          } else if (!first_pin.has_value()) {
            first_pin = src.pinned_constant;
          } else if (first_pin->Type() != src.pinned_constant->Type() ||
                     first_pin->IsNull() || src.pinned_constant->IsNull() ||
                     CompareNonNullPgValues(*first_pin, *src.pinned_constant) !=
                         0) {
            all_same_pin = false;
          }

          if (src.col_stats == nullptr) {
            all_have_stats = false;
          } else {
            const double br_rows = std::max(0.0, br_props.estimated_rows);
            total_rows += br_rows;
            weighted_nulls += br_rows * src.col_stats->null_frac;
            sum_ndv += src.col_stats->ndv;
          }
        }

        if (all_nn) {
          out.non_null_bindings.insert(node.bindings[c]);
        }

        if (all_have_stats || (all_same_pin && first_pin.has_value())) {
          ColumnStatSource merged;
          if (c < node.schema.size()) {
            merged.col_type = node.schema[c].type;
          }
          if (all_have_stats) {
            ColumnStats cs;
            cs.col_id = static_cast<uint32_t>(c);
            cs.null_frac =
                (total_rows > 0.0)
                    ? std::clamp(weighted_nulls / total_rows, 0.0, 1.0)
                    : 0.0;
            const double row_cap_d = std::max(1.0, out.estimated_rows);
            const double sum_ndv_d = static_cast<double>(sum_ndv);
            constexpr double kMaxU64Safe =
                18446744073709549568.0;  // 2^64 - 2048
            const double capped_ndv =
                std::min({sum_ndv_d, row_cap_d, kMaxU64Safe});
            cs.ndv = (capped_ndv >= kMaxU64Safe)
                         ? std::numeric_limits<uint64_t>::max()
                         : static_cast<uint64_t>(capped_ndv);
            merged.col_stats =
                std::make_shared<const ColumnStats>(std::move(cs));
          }
          if (all_same_pin && first_pin.has_value()) {
            merged.pinned_constant = *first_pin;
          }
          out.column_stats.emplace(node.bindings[c], std::move(merged));
        }
      }

      return out;
    }

    case LogicalPlanKind::SET_OP: {
      const auto& s = static_cast<const LogicalSetOp&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      const LogicalProperties left = Derive(*s.children[0]);
      const LogicalProperties right = Derive(*s.children[1]);

      const bool is_intersect = (s.op == ast::SetOpKind::INTERSECT ||
                                 s.op == ast::SetOpKind::INTERSECT_ALL);
      const bool is_dedup =
          (s.op == ast::SetOpKind::INTERSECT || s.op == ast::SetOpKind::EXCEPT);

      LogicalProperties out = RemapLogicalPropertiesByPosition(
          left, s.children[0]->bindings, s.bindings);

      // Set operations (`INTERSECT` / `EXCEPT`) alter joint multi-column
      // distributions across branches; clear `scan_instance_id` so downstream
      // operators do not reuse single-table extended stats over set-op outputs.
      for (auto& [_, src] : out.column_stats) {
        src.scan_instance_id = 0;
      }

      if (is_intersect) {
        out.known_empty = left.known_empty || right.known_empty;
        out.max_one_row =
            out.known_empty || left.max_one_row || right.max_one_row;
        // For `INTERSECT`, a row survives iff it appears in BOTH inputs, so
        // non-nulls and unique keys from `right` ALSO hold on output!
        const LogicalProperties right_remapped =
            RemapLogicalPropertiesByPosition(right, s.children[1]->bindings,
                                             s.bindings);
        out.non_null_bindings.insert(right_remapped.non_null_bindings.begin(),
                                     right_remapped.non_null_bindings.end());
        out.unique_keys.insert(out.unique_keys.end(),
                               right_remapped.unique_keys.begin(),
                               right_remapped.unique_keys.end());
      } else {
        out.known_empty = left.known_empty;
        out.max_one_row = out.known_empty || left.max_one_row;
      }

      if (out.known_empty) {
        out.estimated_rows = 0.0;
      } else {
        std::vector<const ColumnStatSource*> left_srcs;
        left_srcs.reserve(s.children[0]->bindings.size());
        for (const ColumnBinding& b : s.children[0]->bindings) {
          const auto it = left.column_stats.find(b);
          left_srcs.push_back((it != left.column_stats.end()) ? &it->second
                                                              : nullptr);
        }

        std::vector<const ColumnStatSource*> right_srcs;
        right_srcs.reserve(s.children[1]->bindings.size());
        for (const ColumnBinding& b : s.children[1]->bindings) {
          const auto it = right.column_stats.find(b);
          right_srcs.push_back((it != right.column_stats.end()) ? &it->second
                                                                : nullptr);
        }

        out.estimated_rows = optimizer_detail::EstimateSetOpRows(
            s.op, left.estimated_rows, right.estimated_rows, left_srcs,
            right_srcs, sel_cfg_.enable_extended_stats);
      }

      if (is_dedup && !s.bindings.empty()) {
        out.unique_keys.push_back(UniqueKey{s.bindings, false});
      }
      return out;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }
      return Derive(*node.children[0]);
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      LogicalProperties out = Derive(*lim.children[0]);
      const std::optional<int64_t> const_lim =
          CostModel::ExtractConstLimitValue(lim.limit.get());
      const std::optional<int64_t> const_off =
          CostModel::ExtractConstLimitValue(lim.offset.get());

      const bool zero_limit = (const_lim.has_value() && *const_lim == 0);
      const bool skipped_single =
          (out.max_one_row && const_off.has_value() && *const_off > 0);
      if (out.known_empty || zero_limit || skipped_single) {
        out.known_empty = true;
        out.max_one_row = true;
        out.estimated_rows = 0.0;
        return out;
      }

      out.estimated_rows = cost_detail::EstimateLimitRows(
          out.estimated_rows, lim.limit.get(), lim.offset.get());
      if (const_lim.has_value() && *const_lim == 1) {
        out.max_one_row = true;
      }
      return out;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      LogicalProperties out;
      if (!node.children.empty() && node.children[0] != nullptr) {
        const LogicalProperties& child = Derive(*node.children[0]);
        out.estimated_rows = child.estimated_rows;
        out.known_empty = child.known_empty;
        out.max_one_row = child.max_one_row;
      } else {
        out.estimated_rows = 0.0;
        out.known_empty = true;
        out.max_one_row = true;
      }
      return out;
    }

    default:
      return LogicalProperties{};
  }
}

}  // namespace rocksql
