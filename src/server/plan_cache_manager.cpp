// =============================================================================
// server/plan_cache_manager.cpp — Per-Table Versioned Plan Cache & PSP Dispatch
// =============================================================================
//
// Implements `PlanCacheManager`:
//   - Per-table / per-view `schema_epoch` + unqualified-name `PlanDependencySet`
//     collection and O(1) fast-path validation (`ValidateDependencies`),
//   - Zero-warmup, stats-immune `PointPlan` & `PointDML` dispatch via
//     `PointPlanner` ahead of `PspDispatcher` and `kCustomPlanWarmupCount`,
//   - Parameter-Sensitive Plan (PSP) sensitivity profiling & bucketed LRU
//     multi-variant caching,
//   - Bounded per-session LRU payload estimation & eviction helpers on
//     `PlanCacheState`, and
//   - MVCC metadata-creation timestamp gating (`max_meta_created_commit_ts`)
//     preventing older `REPEATABLE READ` snapshots from reusing or poisoning
//     plans built over newer indexes or constraints.
// =============================================================================

#include "server/plan_cache_manager.hpp"

#include <ankerl/unordered_dense.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/sql_ident.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "execution/exec_context.hpp"
#include "function/graph_query_provider.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/point_planner.hpp"
#include "parser/ast.hpp"
#include "parser/ast_visitor.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "server/session_internal.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

using CteNameSet = ankerl::unordered_dense::set<std::string_view>;

// Mixes a 64-bit value into a running FNV-1a hash.
inline void HashMix(uint64_t& h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
}

// Computes a deterministic structural hash of a compiled physical plan tree
// (operator kinds, table IDs, index IDs, covering/direction/range-bound
// structure, join types, runtime-filter probes, VALUES row counts, child
// topology, and compiled subquery subplans). When every custom warmup run and
// the candidate Generic Plan share the exact same physical operator shape,
// adopting the Generic Plan executes the identical runtime pipeline while
// eliminating per-execution Bind + Optimizer overhead (notably for
// parameterized `LIMIT $1` queries where the generic 10% fetch estimate
// exceeds a small constant custom limit).
// Expands any partitioned parent table in `tables` to also include every
// concrete child partition `TableCatalogEntry` from `cat`. Used across
// `PlanCacheManager` so child-local DDL (`CREATE INDEX ON child`,
// `SET (columnar_mode = 'replica')`, `TRUNCATE child`), `ANALYZE child`, and
// snapshot visibility checks (`AnyMetadataHiddenBySnapshot`,
// `CollectTablesMaxMetaCommitTs`) stay strictly consistent with cached plans
// targeting a partitioned parent.
std::vector<std::shared_ptr<const TableCatalogEntry>>
ExpandPartitionedBoundTables(
    std::vector<std::shared_ptr<const TableCatalogEntry>> tables,
    const CatalogView& cat) {
  if (!cat) {
    return tables;
  }
  ankerl::unordered_dense::set<uint32_t> seen;
  seen.reserve(tables.size());
  for (const auto& t : tables) {
    if (t != nullptr) {
      seen.insert(t->table_id);
    }
  }
  const size_t initial_count = tables.size();
  for (size_t i = 0; i < initial_count; ++i) {
    const auto& tbl = tables[i];
    if (tbl == nullptr || !tbl->IsPartitionedParent()) {
      continue;
    }
    for (uint32_t cid : cat.GetChildPartitionIds(tbl->table_id)) {
      if (!seen.insert(cid).second) {
        continue;
      }
      if (auto c_res = cat.GetTableById(cid);
          c_res.ok() && c_res.value() != nullptr) {
        tables.push_back(c_res.value());
      }
    }
  }
  return tables;
}

uint64_t ComputePhysicalPlanShapeHash(const PhysicalPlanNode& node) {
  uint64_t h = 14695981039346656037ULL;
  HashMix(h, static_cast<uint64_t>(node.kind));
  HashMix(h, static_cast<uint64_t>(node.schema.size()));
  HashMix(h, static_cast<uint64_t>(node.children.size()));

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& s = static_cast<const PhysicalSeqScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, static_cast<uint64_t>(s.scan_format));
      HashMix(h, s.preserve_order ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      HashMix(h, static_cast<uint64_t>(s.rf_probes.size()));
      break;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalIndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, s.spec.index.has_value() ? s.spec.index->index_id : 0u);
      HashMix(h, s.spec.is_covering ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.spec.scan_direction));
      HashMix(h, s.preserve_order ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      HashMix(h, static_cast<uint64_t>(s.rf_probes.size()));
      HashMix(h, static_cast<uint64_t>(s.spec.ranges.size()));
      for (const auto& r : s.spec.ranges) {
        HashMix(h, r.is_point_lookup ? 1u : 0u);
        HashMix(h, static_cast<uint64_t>(r.eq_prefix_exprs.size()));
        HashMix(h, r.range_low.has_value() ? 1u : 0u);
        HashMix(h, r.range_high.has_value() ? 1u : 0u);
        HashMix(h, r.exclude_range_col_nulls ? 1u : 0u);
      }
      break;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalMultiIndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, static_cast<uint64_t>(s.combine_op));
      HashMix(h, static_cast<uint64_t>(s.branches.size()));
      for (const PhysicalIndexScanSpec& br : s.branches) {
        HashMix(h, br.index.has_value() ? br.index->index_id : 0u);
        HashMix(h, br.is_covering ? 1u : 0u);
        HashMix(h, static_cast<uint64_t>(br.scan_direction));
        HashMix(h, static_cast<uint64_t>(br.ranges.size()));
      }
      break;
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalVectorIndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, s.index.index_id);
      HashMix(h, static_cast<uint64_t>(s.metric));
      HashMix(h, s.dim);
      HashMix(h, s.limit);
      HashMix(h, s.offset);
      HashMix(h, s.emit_distance_col ? 1u : 0u);
      HashMix(h, s.col_is_not_null ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      break;
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalBm25IndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, s.index.index_id);
      HashMix(h, s.ordered_by_score ? 1u : 0u);
      HashMix(h, s.require_match ? 1u : 0u);
      HashMix(h, s.limit);
      HashMix(h, s.offset);
      HashMix(h, s.emit_score_col ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      break;
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, s.index.index_id);
      HashMix(h, static_cast<uint64_t>(s.mode));
      HashMix(h, s.require_match ? 1u : 0u);
      HashMix(h, s.limit);
      HashMix(h, s.offset);
      HashMix(h, s.emit_similarity_col ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.pattern_dnf.size()));
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      break;
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalGinIndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, s.index.index_id);
      HashMix(h, static_cast<uint64_t>(s.estimated_term_count));
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      break;
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      HashMix(h, (s.table != nullptr) ? s.table->table_id : 0u);
      HashMix(h, s.index.index_id);
      HashMix(h, s.indexed_col_idx);
      HashMix(h, static_cast<uint64_t>(s.mode));
      HashMix(h, static_cast<uint64_t>(s.knn_metric));
      HashMix(h, s.limit);
      HashMix(h, s.offset);
      HashMix(h, s.emit_distance_col ? 1u : 0u);
      HashMix(h, s.col_is_not_null ? 1u : 0u);
      HashMix(h, s.filter_excludes_empty ? 1u : 0u);
      HashMix(h, s.index_path_exact_bbox_only ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(s.predicate_dnf.size()));
      for (const auto& branch : s.predicate_dnf) {
        HashMix(h, static_cast<uint64_t>(branch.size()));
        for (const SpatialPredicateAtom& atom : branch) {
          HashMix(h, static_cast<uint64_t>(atom.kind));
          HashMix(h, atom.radius_expr != nullptr ? 1u : 0u);
        }
      }
      HashMix(h, static_cast<uint64_t>(s.knn_window_atoms.size()));
      for (const SpatialPredicateAtom& atom : s.knn_window_atoms) {
        HashMix(h, static_cast<uint64_t>(atom.kind));
        HashMix(h, atom.radius_expr != nullptr ? 1u : 0u);
      }
      HashMix(h, static_cast<uint64_t>(s.projected_col_indices.size()));
      break;
    }

    case PhysicalPlanKind::VALUES: {
      const auto& v = static_cast<const PhysicalValuesNode&>(node);
      HashMix(h, static_cast<uint64_t>(v.rows.size()));
      break;
    }

    case PhysicalPlanKind::PARTITION_APPEND: {
      const auto& pa = static_cast<const PhysicalPartitionAppendNode&>(node);
      HashMix(h, (pa.parent_table != nullptr) ? pa.parent_table->table_id : 0u);
      HashMix(h, pa.preserve_order ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(pa.projected_col_indices.size()));
      HashMix(h, static_cast<uint64_t>(pa.dynamic_prune_clauses.size()));
      HashMix(h, static_cast<uint64_t>(pa.rf_probes.size()));
      for (uint32_t cid : pa.child_table_ids) {
        HashMix(h, cid);
      }
      break;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& j = static_cast<const PhysicalHashJoinNode&>(node);
      HashMix(h, static_cast<uint64_t>(j.join_type));
      HashMix(h, j.output_build_first ? 1u : 0u);
      HashMix(h, static_cast<uint64_t>(j.rf_builds.size()));
      break;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& j = static_cast<const PhysicalMergeJoinNode&>(node);
      HashMix(h, static_cast<uint64_t>(j.join_type));
      break;
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& j = static_cast<const PhysicalSpatialJoinNode&>(node);
      HashMix(h, static_cast<uint64_t>(j.join_type));
      HashMix(h, static_cast<uint64_t>(j.pred_kind));
      HashMix(h, j.output_build_first ? 1u : 0u);
      HashMix(h, j.probe_radius_expr != nullptr ? 1u : 0u);
      HashMix(h, j.residual_condition != nullptr ? 1u : 0u);
      break;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& j = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      HashMix(h, static_cast<uint64_t>(j.join_type));
      break;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& j = static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      HashMix(h, static_cast<uint64_t>(j.join_type));
      break;
    }

    default:
      break;
  }

  for (const auto& child : node.children) {
    HashMix(h, (child != nullptr) ? ComputePhysicalPlanShapeHash(*child) : 0u);
  }

  ForEachPhysicalNodeExpr(
      node,
      [&](const PhysicalExpr& root_expr) {
        VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& expr) {
          if (expr.kind == PhysicalExprKind::SUBQUERY) {
            const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
            HashMix(h, 0x53554251ULL);
            HashMix(h, (sub.compiled_plan != nullptr)
                           ? ComputePhysicalPlanShapeHash(*sub.compiled_plan)
                           : 0u);
          }
        });
      },
      /*include_epq_predicates=*/false);

  return (h == 0u) ? 1u : h;
}

// Recursively scans `node` (including INLJ inner index scans and precompiled
// `PhysicalSubqueryExpr::compiled_plan` subplans) to find the maximum
// `created_commit_ts` among all secondary/unique indexes referenced by the
// physical plan. Used to gate cached Generic Plan reuse under older
// `REPEATABLE READ` / `SERIALIZABLE` snapshots.
uint64_t CollectPlanMaxIndexCreatedCommitTs(const PhysicalPlanNode& node) {
  uint64_t max_ts = 0;

  if (node.kind == PhysicalPlanKind::INDEX_SCAN) {
    const auto& iscan = static_cast<const PhysicalIndexScanNode&>(node);
    if (iscan.spec.index.has_value()) {
      max_ts = std::max(max_ts, iscan.spec.index->created_commit_ts);
    }
  } else if (node.kind == PhysicalPlanKind::MULTI_INDEX_SCAN) {
    const auto& mscan = static_cast<const PhysicalMultiIndexScanNode&>(node);
    for (const PhysicalIndexScanSpec& br : mscan.branches) {
      if (br.index.has_value()) {
        max_ts = std::max(max_ts, br.index->created_commit_ts);
      }
    }
  } else if (node.kind == PhysicalPlanKind::VECTOR_INDEX_SCAN) {
    const auto& vscan = static_cast<const PhysicalVectorIndexScanNode&>(node);
    max_ts = std::max(max_ts, vscan.index.created_commit_ts);
  } else if (node.kind == PhysicalPlanKind::BM25_INDEX_SCAN) {
    const auto& bscan = static_cast<const PhysicalBm25IndexScanNode&>(node);
    max_ts = std::max(max_ts, bscan.index.created_commit_ts);
  } else if (node.kind == PhysicalPlanKind::TRIGRAM_INDEX_SCAN) {
    const auto& tscan = static_cast<const PhysicalTrigramIndexScanNode&>(node);
    max_ts = std::max(max_ts, tscan.index.created_commit_ts);
  } else if (node.kind == PhysicalPlanKind::GIN_INDEX_SCAN) {
    const auto& gscan = static_cast<const PhysicalGinIndexScanNode&>(node);
    max_ts = std::max(max_ts, gscan.index.created_commit_ts);
  } else if (node.kind == PhysicalPlanKind::SPATIAL_INDEX_SCAN) {
    const auto& sscan = static_cast<const PhysicalSpatialIndexScanNode&>(node);
    max_ts = std::max(max_ts, sscan.index.created_commit_ts);
  }

  for (const auto& child : node.children) {
    if (child != nullptr) {
      max_ts = std::max(max_ts, CollectPlanMaxIndexCreatedCommitTs(*child));
    }
  }

  ForEachPhysicalNodeExpr(
      node,
      [&](const PhysicalExpr& root_expr) {
        VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& expr) {
          if (expr.kind == PhysicalExprKind::SUBQUERY) {
            const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
            if (sub.compiled_plan != nullptr) {
              max_ts = std::max(max_ts, CollectPlanMaxIndexCreatedCommitTs(
                                            *sub.compiled_plan));
            }
          }
        });
      },
      /*include_epq_predicates=*/true);

  return max_ts;
}

// Captures the current monotonic optimizer statistics version for each
// referenced base table (already sorted & deduplicated by `table_id`).
std::vector<std::pair<uint32_t, uint64_t>> CollectTableStatsVersions(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>& tables,
    const Catalog* catalog) {
  std::vector<std::pair<uint32_t, uint64_t>> versions;
  if (catalog == nullptr) {
    return versions;
  }

  versions.reserve(tables.size());
  for (const auto& tbl : tables) {
    if (tbl != nullptr) {
      versions.emplace_back(tbl->table_id,
                            catalog->GetTableStatsVersion(tbl->table_id));
    }
  }
  return versions;
}

// Computes the highest commit timestamp among `min_compatible_read_ts`,
// secondary/unique indexes, `CHECK` constraints, `FOREIGN KEY` constraints,
// and `SET NOT NULL` columns across `tables`.
uint64_t CollectTablesMaxMetaCommitTs(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>&
        tables) noexcept {
  uint64_t max_ts = 0;
  for (const auto& tbl : tables) {
    if (tbl == nullptr) {
      continue;
    }
    max_ts = std::max(max_ts, tbl->min_compatible_read_ts);
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      max_ts = std::max(max_ts, idx.created_commit_ts);
    }
    for (const CheckConstraintDef& chk : tbl->check_constraints) {
      max_ts = std::max(max_ts, chk.created_commit_ts);
    }
    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      max_ts = std::max(max_ts, fk.created_commit_ts);
    }
    for (const ColumnDef& col : tbl->columns) {
      max_ts = std::max(max_ts, col.not_null_commit_ts);
    }
  }
  return max_ts;
}

// Returns true if any referenced table has a secondary/unique index, CHECK
// constraint, FOREIGN KEY, SET NOT NULL column, or `min_compatible_read_ts`
// newer than `snapshot_read_ts`. When true, a newly compiled plan or warmup
// sample is NOT persisted into `PlanCacheState` so an older `REPEATABLE READ`
// snapshot can never poison future transactions with a degraded plan.
bool AnyMetadataHiddenBySnapshot(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>& tables,
    uint64_t snapshot_read_ts) noexcept {
  return CollectTablesMaxMetaCommitTs(tables) > snapshot_read_ts;
}

// -----------------------------------------------------------------------------
// AST & Catalog Dependency Collector for `PlanDependencySet`
// -----------------------------------------------------------------------------

class AstDependencyCollector {
 public:
  explicit AstDependencyCollector(const CatalogView& cat) noexcept
      : cat_(cat) {}

  void WalkStatement(const ast::Statement& stmt) {
    switch (stmt.kind) {
      case ast::StmtKind::SELECT:
        WalkSelect(static_cast<const ast::SelectStmt&>(stmt), CteNameSet{});
        return;

      case ast::StmtKind::INSERT: {
        const auto& s = static_cast<const ast::InsertStmt&>(stmt);
        RecordTableRef(s.schema_name, s.table_name, /*active_ctes=*/{});

        CteNameSet ctes;
        if (s.with_recursive) {
          for (const ast::CteDef& cte : s.ctes) {
            if (!cte.name.empty()) {
              ctes.insert(cte.name);
            }
          }
        }
        for (const ast::CteDef& cte : s.ctes) {
          if (cte.query != nullptr) {
            WalkSelect(*cte.query, ctes);
          }
          if (!cte.name.empty()) {
            ctes.insert(cte.name);
          }
        }
        if (s.query != nullptr) {
          WalkSelect(*s.query, ctes);
        }
        for (const auto& row : s.values_rows) {
          for (const auto& cell : row) {
            WalkExpr(cell.get(), ctes);
          }
        }
        if (s.on_conflict.has_value()) {
          for (const ast::UpdateAssignment& assign :
               s.on_conflict->assignments) {
            WalkExpr(assign.value.get(), ctes);
          }
          WalkExpr(s.on_conflict->where_clause.get(), ctes);
        }
        for (const ast::TargetEntry& ret : s.returning) {
          WalkExpr(ret.expr.get(), ctes);
        }
        return;
      }

      case ast::StmtKind::UPDATE: {
        const auto& s = static_cast<const ast::UpdateStmt&>(stmt);
        RecordTableRef(s.target.schema_name, s.target.table_name,
                       /*active_ctes=*/{});

        CteNameSet ctes;
        if (s.with_recursive) {
          for (const ast::CteDef& cte : s.ctes) {
            if (!cte.name.empty()) {
              ctes.insert(cte.name);
            }
          }
        }
        for (const ast::CteDef& cte : s.ctes) {
          if (cte.query != nullptr) {
            WalkSelect(*cte.query, ctes);
          }
          if (!cte.name.empty()) {
            ctes.insert(cte.name);
          }
        }
        if (s.from_expr != nullptr) {
          WalkTableExpr(*s.from_expr, ctes);
        }
        for (const ast::UpdateAssignment& assign : s.assignments) {
          WalkExpr(assign.value.get(), ctes);
        }
        WalkExpr(s.where_clause.get(), ctes);
        for (const ast::TargetEntry& ret : s.returning) {
          WalkExpr(ret.expr.get(), ctes);
        }
        return;
      }

      case ast::StmtKind::DELETE: {
        const auto& s = static_cast<const ast::DeleteStmt&>(stmt);
        RecordTableRef(s.target.schema_name, s.target.table_name,
                       /*active_ctes=*/{});

        CteNameSet ctes;
        if (s.with_recursive) {
          for (const ast::CteDef& cte : s.ctes) {
            if (!cte.name.empty()) {
              ctes.insert(cte.name);
            }
          }
        }
        for (const ast::CteDef& cte : s.ctes) {
          if (cte.query != nullptr) {
            WalkSelect(*cte.query, ctes);
          }
          if (!cte.name.empty()) {
            ctes.insert(cte.name);
          }
        }
        if (s.using_expr != nullptr) {
          WalkTableExpr(*s.using_expr, ctes);
        }
        WalkExpr(s.where_clause.get(), ctes);
        for (const ast::TargetEntry& ret : s.returning) {
          WalkExpr(ret.expr.get(), ctes);
        }
        return;
      }

      default:
        require_exact_ddl_epoch_ = true;
        return;
    }
  }

  void AddTableId(uint32_t table_id) {
    if (table_id != 0) {
      table_ids_.insert(table_id);
    }
  }

  void AddViewId(uint32_t view_id) {
    if (view_id != 0) {
      view_ids_.insert(view_id);
    }
  }

  void AddMatviewId(uint32_t matview_id) {
    if (matview_id != 0) {
      matview_ids_.insert(matview_id);
    }
  }

  void SetRequireExactDdlEpoch() noexcept { require_exact_ddl_epoch_ = true; }

  // Expands transitive FK parents and children for a DML target table so
  // concurrent FK target/child DDL invalidates cached DML plans and MDL.
  void ExpandDmlFkClosure(uint32_t root_table_id) {
    if (root_table_id == 0 || !cat_) {
      return;
    }
    std::vector<uint32_t> queue;
    ankerl::unordered_dense::set<uint32_t> visited;
    visited.insert(root_table_id);
    queue.push_back(root_table_id);
    table_ids_.insert(root_table_id);

    for (size_t qi = 0; qi < queue.size(); ++qi) {
      auto tbl_res = cat_.GetTableById(queue[qi]);
      if (!tbl_res.ok() || tbl_res.value() == nullptr) {
        continue;
      }
      const TableCatalogEntry& tbl = *tbl_res.value();
      for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
        if (visited.insert(fk.ref_table_id).second) {
          table_ids_.insert(fk.ref_table_id);
          queue.push_back(fk.ref_table_id);
        }
      }
      for (const auto& [child_tbl, fk] :
           cat_.ListReferencingForeignKeys(tbl.table_id)) {
        (void)fk;
        if (child_tbl != nullptr &&
            visited.insert(child_tbl->table_id).second) {
          table_ids_.insert(child_tbl->table_id);
          queue.push_back(child_tbl->table_id);
        }
      }
    }
  }

  // Marks exact `ddl_epoch` validation when any collected table has a column
  // referencing a sequence in its `DEFAULT` expression (such as an unowned
  // `DEFAULT nextval('seq'::regclass)`). Dropping and recreating an unowned
  // sequence bumps global `Catalog::ddl_epoch()` without bumping the table's
  // `schema_epoch`, so requiring exact `ddl_epoch` keeps `CachedParseBind`,
  // `PointPlan`, `Generic`, `PSP`, and `warmup_tracked` invalidation
  // consistent across all DML tables (including FK `SET DEFAULT` children).
  void MarkExactDdlEpochIfAnyTableHasDefaultSeqRefs() {
    if (require_exact_ddl_epoch_ || !cat_) {
      return;
    }

    for (uint32_t tid : table_ids_) {
      auto tbl_res = cat_.GetTableById(tid);
      if (!tbl_res.ok() || tbl_res.value() == nullptr) {
        continue;
      }
      for (const ColumnDef& col : tbl_res.value()->columns) {
        if (!col.default_seq_refs.empty()) {
          require_exact_ddl_epoch_ = true;
          return;
        }
      }
    }
  }

  PlanDependencySet Finish() {
    // Expand transitive view dependencies so DDL on any nested view or
    // underlying base table invalidates cleanly.
    std::vector<uint32_t> view_queue(view_ids_.begin(), view_ids_.end());
    for (size_t qi = 0; qi < view_queue.size(); ++qi) {
      auto vres = cat_.GetViewById(view_queue[qi]);
      if (!vres.ok() || vres.value() == nullptr) {
        continue;
      }
      const ViewCatalogEntry& v = *vres.value();
      for (uint32_t dep_tid : v.dep_table_ids) {
        table_ids_.insert(dep_tid);
      }
      for (uint32_t dep_vid : v.dep_view_ids) {
        if (view_ids_.insert(dep_vid).second) {
          view_queue.push_back(dep_vid);
        }
      }
      for (uint32_t dep_mvid : v.dep_matview_ids) {
        matview_ids_.insert(dep_mvid);
      }
      if (!v.dep_type_ids.empty()) {
        require_exact_ddl_epoch_ = true;
      }
    }

    // Expand every referenced Continuous Aggregate into its source and hidden
    // backing tables (including partitioned child topologies) so DDL,
    // partition additions, or refresh watermark advances invalidate cleanly.
    for (uint32_t mvid : matview_ids_) {
      auto mv_res = cat_.GetMaterializedViewById(mvid);
      if (!mv_res.ok() || mv_res.value() == nullptr) {
        continue;
      }
      const MaterializedViewCatalogEntry& mv = *mv_res.value();
      auto add_with_children = [&](uint32_t tid) {
        if (tid == 0) {
          return;
        }
        table_ids_.insert(tid);
        if (auto t_res = cat_.GetTableById(tid);
            t_res.ok() && t_res.value() != nullptr &&
            t_res.value()->IsPartitionedParent()) {
          for (uint32_t cid : cat_.GetChildPartitionIds(tid)) {
            table_ids_.insert(cid);
          }
        }
      };
      add_with_children(mv.source_table_id);
      add_with_children(mv.backing_table_id);
    }

    // Include the parent partitioned table for any referenced child partition
    // so parent-level epoch mutations (e.g., `cagg_epoch` when a Continuous
    // Aggregate is created/dropped on the parent) invalidate direct
    // child-partition cached DML plans as well.
    std::vector<uint32_t> parent_tids;
    for (uint32_t tid : table_ids_) {
      if (auto t_res = cat_.GetTableById(tid);
          t_res.ok() && t_res.value() != nullptr &&
          t_res.value()->parent_table_id != 0) {
        parent_tids.push_back(t_res.value()->parent_table_id);
      }
    }
    for (uint32_t ptid : parent_tids) {
      table_ids_.insert(ptid);
    }

    PlanDependencySet deps;
    deps.validated_ddl_epoch = cat_.ddl_epoch();
    deps.schema_ddl_epoch = cat_.schema_ddl_epoch();
    deps.require_exact_ddl_epoch = require_exact_ddl_epoch_;

    deps.tables.reserve(table_ids_.size());
    for (uint32_t tid : table_ids_) {
      // Skip built-in virtual `pg_catalog` tables that have no entry in
      // `CatalogSnapshot::table_epochs` (`schema_epoch == 0`).
      const uint64_t schema_epoch = cat_.GetTableSchemaEpoch(tid);
      if (schema_epoch != 0) {
        const uint64_t replica_epoch = cat_.GetTableReplicaEpoch(tid);
        const uint64_t topology_epoch = cat_.GetTableTopologyEpoch(tid);
        const uint64_t storage_gen_epoch = cat_.GetTableStorageGenEpoch(tid);
        const uint64_t cagg_epoch = cat_.GetTableCaggEpoch(tid);
        deps.tables.push_back(TableEpochDep{tid, schema_epoch, replica_epoch,
                                            topology_epoch, storage_gen_epoch,
                                            cagg_epoch});
      }
    }
    std::sort(deps.tables.begin(), deps.tables.end(),
              [](const TableEpochDep& a, const TableEpochDep& b) {
                return a.table_id < b.table_id;
              });

    deps.views.reserve(view_ids_.size());
    for (uint32_t vid : view_ids_) {
      const uint64_t epoch = cat_.GetViewSchemaEpoch(vid);
      if (epoch != 0) {
        deps.views.push_back(ViewEpochDep{vid, epoch});
      }
    }
    std::sort(deps.views.begin(), deps.views.end(),
              [](const ViewEpochDep& a, const ViewEpochDep& b) {
                return a.view_id < b.view_id;
              });

    deps.matviews.reserve(matview_ids_.size());
    for (uint32_t mvid : matview_ids_) {
      const MatviewEpochState epochs = cat_.GetMatviewEpochs(mvid);
      if (epochs.schema_epoch != 0) {
        deps.matviews.push_back(MatviewEpochDep{mvid, epochs.schema_epoch,
                                                epochs.watermark_epoch});
      }
    }
    std::sort(deps.matviews.begin(), deps.matviews.end(),
              [](const MatviewEpochDep& a, const MatviewEpochDep& b) {
                return a.matview_id < b.matview_id;
              });

    deps.unqualified_names = std::move(unqualified_names_);
    std::sort(deps.unqualified_names.begin(), deps.unqualified_names.end(),
              [](const UnqualifiedNameDep& a, const UnqualifiedNameDep& b) {
                return a.rel_name < b.rel_name;
              });
    return deps;
  }

 private:
  void RecordTableRef(std::string_view schema_name, std::string_view rel_name,
                      const CteNameSet& active_ctes) {
    if (rel_name.empty()) {
      return;
    }
    if (schema_name.empty() && active_ctes.contains(rel_name)) {
      return;
    }

    if (schema_name.empty()) {
      if (seen_unqualified_.insert(std::string(rel_name)).second) {
        UnqualifiedNameDep udep;
        udep.rel_name = std::string(rel_name);
        if (auto rel_res = cat_.ResolveRelation("", rel_name); rel_res.ok()) {
          const ResolvedRelation& rel = rel_res.value();
          udep.kind = rel.kind;
          udep.resolved_schema = rel.schema_name;
          if (rel.kind == ResolvedRelationKind::TABLE && rel.table != nullptr) {
            udep.resolved_id = rel.table->table_id;
            if (rel.schema_name != Catalog::kPgCatalogSchema) {
              table_ids_.insert(rel.table->table_id);
            }
          } else if (rel.kind == ResolvedRelationKind::VIEW &&
                     rel.view != nullptr) {
            udep.resolved_id = rel.view->view_id;
            view_ids_.insert(rel.view->view_id);
          } else if (rel.kind == ResolvedRelationKind::MATVIEW &&
                     rel.matview != nullptr) {
            udep.resolved_id = rel.matview->matview_id;
            matview_ids_.insert(rel.matview->matview_id);
          } else if (rel.kind == ResolvedRelationKind::SEQUENCE &&
                     rel.sequence.has_value()) {
            udep.resolved_id = rel.sequence->seq_id;
            require_exact_ddl_epoch_ = true;
          }
        }
        unqualified_names_.push_back(std::move(udep));
      }
      return;
    }

    if (schema_name == Catalog::kPgCatalogSchema) {
      return;
    }

    if (auto tbl_res = cat_.GetTable(schema_name, rel_name);
        tbl_res.ok() && tbl_res.value() != nullptr) {
      table_ids_.insert(tbl_res.value()->table_id);
    } else if (auto v_res = cat_.GetView(schema_name, rel_name);
               v_res.ok() && v_res.value() != nullptr) {
      view_ids_.insert(v_res.value()->view_id);
    } else if (auto mv_res = cat_.GetMaterializedView(schema_name, rel_name);
               mv_res.ok() && mv_res.value() != nullptr) {
      matview_ids_.insert(mv_res.value()->matview_id);
    }
  }

  void WalkTableExpr(const ast::TableExpr& node,
                     const CteNameSet& active_ctes) {
    switch (node.kind) {
      case ast::TableExprKind::TABLE_REF: {
        const auto& tr = static_cast<const ast::TableRefExpr&>(node).ref;
        RecordTableRef(tr.schema_name, tr.table_name, active_ctes);
        return;
      }
      case ast::TableExprKind::SUBQUERY: {
        const auto& sub = static_cast<const ast::SubqueryTableExpr&>(node);
        if (sub.query != nullptr) {
          WalkSelect(*sub.query, active_ctes);
        }
        return;
      }
      case ast::TableExprKind::JOIN: {
        const auto& join = static_cast<const ast::JoinTableExpr&>(node);
        if (join.left != nullptr) {
          WalkTableExpr(*join.left, active_ctes);
        }
        if (join.right != nullptr) {
          WalkTableExpr(*join.right, active_ctes);
        }
        WalkExpr(join.condition.get(), active_ctes);
        return;
      }
      case ast::TableExprKind::TABLE_FUNC: {
        const auto& tf = static_cast<const ast::TableFuncExpr&>(node);
        if (IsGraphQueryBuiltinName(tf.func_name)) {
          CheckUnqualifiedGraphIndexArg(tf.args);
        }
        for (const auto& arg : tf.args) {
          WalkExpr(arg.get(), active_ctes);
        }
        return;
      }
      case ast::TableExprKind::JSON_TABLE: {
        const auto& jt = static_cast<const ast::JsonTableExpr&>(node);
        WalkExpr(jt.context_expr.get(), active_ctes);
        for (const ast::JsonPassingArg& p : jt.passing) {
          WalkExpr(p.expr.get(), active_ctes);
        }
        auto walk_cols = [&](auto& self,
                             const std::vector<ast::JsonTableColumnDef>& cols)
            -> void {
          for (const ast::JsonTableColumnDef& col : cols) {
            WalkExpr(col.on_empty.default_expr.get(), active_ctes);
            WalkExpr(col.on_error.default_expr.get(), active_ctes);
            self(self, col.nested_columns);
          }
        };
        walk_cols(walk_cols, jt.columns);
        return;
      }
    }
  }

  void WalkOrderAndLimit(const ast::SelectStmt& sel,
                         const CteNameSet& active_ctes) {
    for (const ast::OrderByItem& ob : sel.order_by) {
      WalkExpr(ob.expr.get(), active_ctes);
    }
    WalkExpr(sel.limit.get(), active_ctes);
    WalkExpr(sel.offset.get(), active_ctes);
  }

  void WalkGroupingSetItem(const ast::GroupingSetItem& item,
                           const CteNameSet& active_ctes) {
    for (const auto& e : item.exprs) {
      WalkExpr(e.get(), active_ctes);
    }
    for (const ast::GroupingSetItem& child : item.children) {
      WalkGroupingSetItem(child, active_ctes);
    }
  }

  void WalkWindowDef(const ast::WindowDef& wd, const CteNameSet& active_ctes) {
    for (const auto& p : wd.partition_by) {
      WalkExpr(p.get(), active_ctes);
    }
    for (const ast::OrderByItem& ob : wd.order_by) {
      WalkExpr(ob.expr.get(), active_ctes);
    }
    if (wd.frame.has_value()) {
      WalkExpr(wd.frame->start.offset.get(), active_ctes);
      WalkExpr(wd.frame->end.offset.get(), active_ctes);
    }
  }

  void WalkSelect(const ast::SelectStmt& sel, const CteNameSet& outer_ctes) {
    CteNameSet local_ctes = outer_ctes;
    if (sel.with_recursive) {
      for (const ast::CteDef& cte : sel.ctes) {
        if (!cte.name.empty()) {
          local_ctes.insert(cte.name);
        }
      }
    }
    for (const ast::CteDef& cte : sel.ctes) {
      if (cte.query != nullptr) {
        WalkSelect(*cte.query, local_ctes);
      }
      if (!cte.name.empty()) {
        local_ctes.insert(cte.name);
      }
    }

    if (sel.set_op != ast::SetOpKind::NONE) {
      if (sel.set_left != nullptr) {
        WalkSelect(*sel.set_left, local_ctes);
      }
      if (sel.set_right != nullptr) {
        WalkSelect(*sel.set_right, local_ctes);
      }
      WalkOrderAndLimit(sel, local_ctes);
      return;
    }

    if (!sel.values_rows.empty()) {
      for (const auto& row : sel.values_rows) {
        for (const auto& cell : row) {
          WalkExpr(cell.get(), local_ctes);
        }
      }
      WalkOrderAndLimit(sel, local_ctes);
      return;
    }

    if (sel.from_expr != nullptr) {
      WalkTableExpr(*sel.from_expr, local_ctes);
    } else if (sel.from_table.has_value()) {
      RecordTableRef(sel.from_table->schema_name, sel.from_table->table_name,
                     local_ctes);
    }

    WalkExpr(sel.where_clause.get(), local_ctes);
    for (const ast::TargetEntry& target : sel.targets) {
      WalkExpr(target.expr.get(), local_ctes);
    }
    for (const auto& gb : sel.group_by) {
      WalkExpr(gb.get(), local_ctes);
    }
    for (const ast::GroupingSetItem& gs : sel.grouping_sets) {
      WalkGroupingSetItem(gs, local_ctes);
    }
    WalkExpr(sel.having.get(), local_ctes);
    for (const ast::WindowDef& wd : sel.window_clause) {
      WalkWindowDef(wd, local_ctes);
    }
    WalkOrderAndLimit(sel, local_ctes);
  }

  void WalkExpr(const ast::Expr* expr, const CteNameSet& active_ctes) {
    ast::WalkExprPreOrder(expr, [&](const ast::Expr& node) {
      if (node.kind == ast::ExprKind::TYPE_CAST) {
        const auto& tc = static_cast<const ast::TypeCastExpr&>(node);
        if (tc.is_regclass || tc.is_regtype ||
            (!tc.type_ref.IsResolved() && !tc.type_ref.type_name.empty())) {
          require_exact_ddl_epoch_ = true;
        }
      } else if (node.kind == ast::ExprKind::FUNC_CALL) {
        const auto& f = static_cast<const ast::FuncCallExpr&>(node);
        if (f.func_name == "nextval" || f.func_name == "currval" ||
            f.func_name == "setval" || f.func_name == "lastval") {
          require_exact_ddl_epoch_ = true;
        } else if (IsGraphQueryBuiltinName(f.func_name)) {
          CheckUnqualifiedGraphIndexArg(f.args);
        }
      } else if (node.kind == ast::ExprKind::SUBQUERY) {
        const auto& s = static_cast<const ast::SubqueryExpr&>(node);
        if (s.subquery != nullptr) {
          WalkSelect(*s.subquery, active_ctes);
        }
      }
    });
  }

  void CheckUnqualifiedGraphIndexArg(
      const std::vector<std::unique_ptr<ast::Expr>>& args) {
    // An unqualified graph index name (e.g. `'idx'`) resolves through
    // `search_path`, so creating a same-named index on another table in an
    // earlier schema can shadow the currently bound table without touching the
    // bound table's `schema_epoch`. Pinning `require_exact_ddl_epoch_` forces
    // clean rebinding across any catalog DDL when the name is unqualified.
    if (args.empty() || args[0] == nullptr ||
        args[0]->kind != ast::ExprKind::LITERAL) {
      require_exact_ddl_epoch_ = true;
      return;
    }
    const auto& lit = static_cast<const ast::LiteralExpr&>(*args[0]);
    if (lit.value.IsNull() || lit.value.Type().id != TypeId::TEXT) {
      require_exact_ddl_epoch_ = true;
      return;
    }
    std::string schema_name;
    std::string index_name;
    if (!ParseQualifiedIdentifier(lit.value.GetText(), &schema_name,
                                  &index_name) ||
        schema_name.empty()) {
      require_exact_ddl_epoch_ = true;
    }
  }

  CatalogView cat_;
  ankerl::unordered_dense::set<uint32_t> table_ids_;
  ankerl::unordered_dense::set<uint32_t> view_ids_;
  ankerl::unordered_dense::set<uint32_t> matview_ids_;
  ankerl::unordered_dense::set<std::string> seen_unqualified_;
  std::vector<UnqualifiedNameDep> unqualified_names_;
  bool require_exact_ddl_epoch_ = false;
};

// -----------------------------------------------------------------------------
// Heap Byte Estimation Helpers for Bounded Per-Session LRU Eviction
// -----------------------------------------------------------------------------

uint64_t EstimateDepsBytes(const PlanDependencySet& deps) noexcept {
  uint64_t bytes = sizeof(PlanDependencySet);
  bytes += deps.tables.size() * sizeof(TableEpochDep);
  bytes += deps.views.size() * sizeof(ViewEpochDep);
  bytes += deps.matviews.size() * sizeof(MatviewEpochDep);
  for (const UnqualifiedNameDep& u : deps.unqualified_names) {
    bytes += sizeof(UnqualifiedNameDep) + u.rel_name.size() +
             u.resolved_schema.size();
  }
  return bytes;
}

uint64_t EstimatePhysicalPlanBytes(const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return 0;
  }
  uint64_t bytes = 512u + node->schema.size() * 64u;
  for (const auto& child : node->children) {
    bytes += EstimatePhysicalPlanBytes(child.get());
  }
  return bytes;
}

uint64_t EstimatePointPlanBytes(const PointPlan* plan) noexcept {
  if (plan == nullptr) {
    return 0;
  }
  uint64_t bytes = 512u;
  bytes += plan->key_exprs.size() * 128u;
  bytes += plan->select_exprs.size() * 128u;
  bytes += plan->output_schema.size() * 64u;
  if (plan->residual_filter != nullptr) {
    bytes += 256u;
  }
  if (plan->limit_expr != nullptr) {
    bytes += 128u;
  }
  if (plan->offset_expr != nullptr) {
    bytes += 128u;
  }
  return bytes;
}

uint64_t EstimateCachedGenericPlanBytes(const CachedGenericPlan& gp) noexcept {
  uint64_t bytes = 512u;
  bytes += EstimatePhysicalPlanBytes(gp.physical_plan.get());
  bytes += EstimatePointPlanBytes(gp.point_plan.get());
  bytes += gp.output_schema.size() * 64u;
  bytes += gp.post_bind_seq_mdl_targets.size() * 64u;
  bytes += EstimateDepsBytes(gp.deps);
  bytes +=
      gp.table_stats_versions.size() * sizeof(std::pair<uint32_t, uint64_t>);
  return bytes;
}

}  // namespace

PlanCacheState::PlanCacheState() = default;
PlanCacheState::~PlanCacheState() = default;

bool PlanCacheState::HasCachedPayloads() const noexcept {
  return generic_plan.has_value() || !psp_variants.empty() ||
         cached_parse_bind.has_value() || cached_stmt_mdl.has_value();
}

uint64_t PlanCacheState::EstimatedBytes() const noexcept {
  if (!HasCachedPayloads()) {
    return 0;
  }

  uint64_t bytes = 0;
  if (generic_plan.has_value()) {
    bytes += EstimateCachedGenericPlanBytes(*generic_plan);
  }
  for (const PspVariantEntry& v : psp_variants) {
    bytes += EstimateCachedGenericPlanBytes(v.plan);
  }
  if (cached_parse_bind.has_value()) {
    bytes += 2048u + EstimateDepsBytes(cached_parse_bind->deps);
  }
  if (cached_stmt_mdl.has_value()) {
    bytes += 128u + cached_stmt_mdl->targets.size() * 64u +
             EstimateDepsBytes(cached_stmt_mdl->deps);
  }
  return bytes;
}

void PlanCacheState::EvictCachedPlans() noexcept {
  cached_parse_bind.reset();
  generic_plan.reset();
  cached_stmt_mdl.reset();

  warmup_tracked = false;
  tracked_deps = PlanDependencySet{};
  tracked_search_path.clear();
  tracked_timezone.clear();
  tracked_param_types.clear();
  tracked_stats_versions.clear();
  tracked_optimizer_config = OptimizerConfig{};
  custom_plan_count = 0;
  total_custom_cost = 0.0;
  custom_shape_uniform = false;
  custom_shape_hash = 0;

  psp_profile_computed = false;
  psp_profile = PspStatementProfile{};
  psp_variants.clear();
}

OptimizerContext PlanCacheManager::BuildOptimizerContext(
    const CatalogView& catalog, const SessionConfig& config,
    uint64_t snapshot_read_ts) noexcept {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  ctx.config = config.effective().optimizer;
  return ctx;
}

bool PlanCacheManager::ValidateDependencies(const CatalogView& cat,
                                            PlanDependencySet* deps) {
  if (deps == nullptr || !cat) {
    return false;
  }

  // Fast path: 1 atomic load when no DDL has committed anywhere in the
  // database since this dependency fingerprint was last verified. Historical
  // snapshots MUST verify per-table epochs against their own `CatalogView`
  // rather than trusting the latest committed `ddl_epoch` shortcut, and must
  // never advance `validated_ddl_epoch` (which could mask newer DDL on
  // referenced tables for subsequent non-historical callers).
  const bool is_historical = cat.IsHistoricalSnapshot();
  const uint64_t cur_ddl_epoch = cat.ddl_epoch();
  if (!is_historical && cur_ddl_epoch == deps->validated_ddl_epoch) {
    return true;
  }

  if (deps->require_exact_ddl_epoch) {
    return false;
  }

  if (cat.schema_ddl_epoch() != deps->schema_ddl_epoch) {
    return false;
  }

  for (const TableEpochDep& dep : deps->tables) {
    if (dep.schema_epoch == 0 ||
        cat.GetTableSchemaEpoch(dep.table_id) != dep.schema_epoch ||
        cat.GetTableReplicaEpoch(dep.table_id) != dep.replica_epoch ||
        cat.GetTableTopologyEpoch(dep.table_id) != dep.topology_epoch ||
        cat.GetTableStorageGenEpoch(dep.table_id) != dep.storage_gen_epoch ||
        cat.GetTableCaggEpoch(dep.table_id) != dep.cagg_epoch) {
      return false;
    }
  }

  for (const ViewEpochDep& dep : deps->views) {
    if (dep.schema_epoch == 0 ||
        cat.GetViewSchemaEpoch(dep.view_id) != dep.schema_epoch) {
      return false;
    }
  }

  for (const MatviewEpochDep& dep : deps->matviews) {
    const MatviewEpochState cur = cat.GetMatviewEpochs(dep.matview_id);
    if (dep.schema_epoch == 0 || cur.schema_epoch != dep.schema_epoch ||
        cur.watermark_epoch != dep.watermark_epoch) {
      return false;
    }
  }

  for (const UnqualifiedNameDep& dep : deps->unqualified_names) {
    auto rel_res = cat.ResolveRelation("", dep.rel_name);
    if (!rel_res.ok()) {
      return false;
    }
    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind != dep.kind || rel.schema_name != dep.resolved_schema) {
      return false;
    }

    uint32_t cur_id = 0;
    if (rel.kind == ResolvedRelationKind::TABLE && rel.table != nullptr) {
      cur_id = rel.table->table_id;
    } else if (rel.kind == ResolvedRelationKind::VIEW && rel.view != nullptr) {
      cur_id = rel.view->view_id;
    } else if (rel.kind == ResolvedRelationKind::MATVIEW &&
               rel.matview != nullptr) {
      cur_id = rel.matview->matview_id;
    } else if (rel.kind == ResolvedRelationKind::SEQUENCE &&
               rel.sequence.has_value()) {
      cur_id = rel.sequence->seq_id;
    }
    if (cur_id != dep.resolved_id) {
      return false;
    }
  }

  // All referenced tables, views, schemas, and unqualified names still match:
  // advance `validated_ddl_epoch` for current (non-historical) snapshots so
  // subsequent calls resume the 1-atomic-load fast path with zero
  // invalidation.
  if (!is_historical) {
    deps->validated_ddl_epoch = cur_ddl_epoch;
  }
  return true;
}

PlanDependencySet PlanCacheManager::BuildPlanDependencySet(
    const ast::Statement& stmt, const BoundStatement* bound,
    const CatalogView& cat) {
  AstDependencyCollector collector(cat);
  collector.WalkStatement(stmt);

  if (bound != nullptr) {
    const auto bound_tables =
        ExpandPartitionedBoundTables(CollectBoundStatementTables(*bound), cat);
    for (const auto& tbl : bound_tables) {
      if (tbl != nullptr && tbl->schema_name != Catalog::kPgCatalogSchema) {
        collector.AddTableId(tbl->table_id);
      }
    }
    for (uint32_t func_tid : CollectBoundFunctionTableIds(*bound)) {
      collector.AddTableId(func_tid);
    }

    const bool is_dml = (bound->kind == BoundStmtKind::INSERT ||
                         bound->kind == BoundStmtKind::UPDATE ||
                         bound->kind == BoundStmtKind::DELETE);
    if (bound->kind == BoundStmtKind::INSERT) {
      const auto& ins = static_cast<const BoundInsert&>(*bound);
      if (ins.table != nullptr) {
        collector.ExpandDmlFkClosure(ins.table->table_id);
      }
    } else if (bound->kind == BoundStmtKind::UPDATE) {
      const auto& upd = static_cast<const BoundUpdate&>(*bound);
      if (upd.table != nullptr) {
        collector.ExpandDmlFkClosure(upd.table->table_id);
      }
    } else if (bound->kind == BoundStmtKind::DELETE) {
      const auto& del = static_cast<const BoundDelete&>(*bound);
      if (del.table != nullptr) {
        collector.ExpandDmlFkClosure(del.table->table_id);
      }
    }

    if (is_dml) {
      collector.MarkExactDdlEpochIfAnyTableHasDefaultSeqRefs();
    }
  }

  return collector.Finish();
}

std::optional<PlanDependencySet> PlanCacheManager::TryBuildMdlDependencySet(
    const ast::Statement& stmt,
    const std::vector<MdlLockTarget>& locked_targets, const CatalogView& cat) {
  if (!cat) {
    return std::nullopt;
  }

  AstDependencyCollector collector(cat);
  collector.WalkStatement(stmt);

  for (const MdlLockTarget& t : locked_targets) {
    if (t.domain == MdlObjectDomain::SCHEMA) {
      continue;
    }
    if (t.domain != MdlObjectDomain::TABLE) {
      collector.SetRequireExactDdlEpoch();
      continue;
    }
    if (t.schema == Catalog::kPgCatalogSchema) {
      continue;
    }

    const std::string_view sch = t.schema.empty()
                                     ? std::string_view{Catalog::kDefaultSchema}
                                     : std::string_view{t.schema};
    if (auto tbl_res = cat.GetTable(sch, t.name);
        tbl_res.ok() && tbl_res.value() != nullptr) {
      collector.AddTableId(tbl_res.value()->table_id);
    } else if (auto v_res = cat.GetView(sch, t.name);
               v_res.ok() && v_res.value() != nullptr) {
      collector.AddViewId(v_res.value()->view_id);
    } else if (auto mv_res = cat.GetMaterializedView(sch, t.name);
               mv_res.ok() && mv_res.value() != nullptr) {
      collector.AddMatviewId(mv_res.value()->matview_id);
    } else {
      // Locked relation does not currently exist (e.g., dropped table error
      // path): do not cache MDL targets for missing relations.
      return std::nullopt;
    }
  }

  PlanDependencySet deps = collector.Finish();

  // Defense-in-depth invariant: every resolved non-`pg_catalog` unqualified
  // relation referenced by `stmt` MUST appear in `locked_targets` under its
  // resolved schema. Rejecting any mismatch prevents caching an MDL target
  // list that omits a newly shadowed relation.
  for (const UnqualifiedNameDep& u : deps.unqualified_names) {
    if (u.kind == ResolvedRelationKind::NONE) {
      return std::nullopt;
    }
    if (u.resolved_schema == Catalog::kPgCatalogSchema) {
      continue;
    }
    const MdlObjectDomain expected_domain =
        (u.kind == ResolvedRelationKind::SEQUENCE) ? MdlObjectDomain::SEQUENCE
                                                   : MdlObjectDomain::TABLE;
    const bool found_locked = std::any_of(
        locked_targets.begin(), locked_targets.end(),
        [&](const MdlLockTarget& t) {
          if (t.domain != expected_domain || t.name != u.rel_name) {
            return false;
          }
          const std::string_view locked_schema =
              t.schema.empty() ? std::string_view{Catalog::kDefaultSchema}
                               : std::string_view{t.schema};
          return locked_schema == u.resolved_schema;
        });
    if (!found_locked) {
      return std::nullopt;
    }
  }

  return deps;
}

Result<PreparedExecutionPlan> PlanCacheManager::PreparePlan(
    Catalog* catalog, const MetadataLockPlanner& mdl_planner,
    const MdlExecContext& mdl_ctx, const SessionConfig& config,
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  const CatalogView cat_view =
      catalog->View(txn, config.effective().search_path);

  auto make_physical = [](std::shared_ptr<const PhysicalPlanNode> plan,
                          BoundStmtKind kind) {
    return PreparedExecutionPlan{std::move(plan), /*point_plan=*/nullptr, kind};
  };
  auto make_point = [](std::shared_ptr<const PointPlan> plan) {
    return PreparedExecutionPlan{/*physical_plan=*/nullptr, std::move(plan),
                                 BoundStmtKind::SELECT};
  };

  // Bypass persistent plan caching for Simple Query statements, non-DML/SELECT
  // statements, transactions with staged uncommitted DDL overlays (so RYOW
  // sees uncommitted schema changes and `ROLLBACK` can never leave a poisoned
  // plan in cache), and historical `REPEATABLE READ` / `SERIALIZABLE`
  // snapshots predating the latest committed DDL (compiling directly against
  // `VisibleSnapshot(txn)` with zero shared-cache ping-pong).
  //
  // Bypass the shared plan cache strictly for non-DML statements or
  // transactions with staged uncommitted DDL overlays (`HasMetaWrites()`), so
  // RYOW sees uncommitted schema changes and `ROLLBACK` can never leave a
  // poisoned plan in cache.
  //
  // Historical snapshots (`IsHistoricalSnapshot(txn)`) remain eligible to
  // validate and reuse an existing cached plan whenever all referenced tables'
  // epochs and unqualified-name resolutions match `cat_view` (e.g., when only
  // unrelated tables underwent concurrent DDL under default `REPEATABLE READ`
  // or `READ COMMITTED`), while `ValidateDependencies` refuses to advance
  // `validated_ddl_epoch` and `can_persist_to_cache()` prevents mutating or
  // clobbering `plan_cache` when a referenced table's epoch actually differs.
  const bool cache_eligible = plan_cache != nullptr &&
                              (stmt.kind == ast::StmtKind::SELECT ||
                               stmt.kind == ast::StmtKind::INSERT ||
                               stmt.kind == ast::StmtKind::UPDATE ||
                               stmt.kind == ast::StmtKind::DELETE) &&
                              (txn == nullptr || !txn->HasMetaWrites());

  // Compiles directly against `cat_view` without reading or mutating
  // `plan_cache` (used for uncacheable statements, RYOW overlays, and
  // historical `REPEATABLE READ` / `SERIALIZABLE` snapshots, including when a
  // concurrent DDL commits mid-preparation).
  auto compile_without_cache = [&]() -> Result<PreparedExecutionPlan> {
    auto bound_res =
        (param_type_hints != nullptr)
            ? Binder::BindWithParams(stmt, cat_view, *param_type_hints, nullptr)
            : Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    std::unique_ptr<BoundStatement> bound = std::move(bound_res).value();

    // Acquire canonical `SHARE` sequence MDL (`TABLE < SEQUENCE`) for any
    // `IDENTITY` or `DEFAULT nextval(...)` sequences referenced by target table
    // columns on `INSERT` / `UPDATE`.
    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), *bound, mdl_ctx);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    if (plan_cache != nullptr &&
        config.effective().plan_cache_mode ==
            PlanCacheMode::FORCE_CUSTOM_PLAN &&
        exec_ctx != nullptr && exec_ctx->config.params != nullptr &&
        !exec_ctx->config.params->empty()) {
      if (Status sub_st = SubstituteParamsInBoundStatement(
              bound.get(), *exec_ctx->config.params);
          !sub_st.ok()) {
        return sub_st;
      }
    }

    const OptimizerContext opt_ctx =
        BuildOptimizerContext(cat_view, config, txn->read_ts());

    if (bound->kind == BoundStmtKind::SELECT) {
      auto pt_res = PointPlanner::TryBuildPointSelectPlan(*bound, opt_ctx);
      if (!pt_res.ok()) {
        return pt_res.status();
      }
      if (pt_res.value() != nullptr) {
        return make_point(
            std::shared_ptr<const PointPlan>(std::move(pt_res).value()));
      }
    } else if (bound->kind == BoundStmtKind::INSERT ||
               bound->kind == BoundStmtKind::UPDATE ||
               bound->kind == BoundStmtKind::DELETE) {
      auto dml_res =
          PointPlanner::TryBuildPointDmlPhysicalPlan(*bound, opt_ctx);
      if (!dml_res.ok()) {
        return dml_res.status();
      }
      if (dml_res.value() != nullptr) {
        return make_physical(
            std::shared_ptr<const PhysicalPlanNode>(std::move(dml_res).value()),
            bound->kind);
      }
    }

    auto physical_res = session_detail::BuildPhysicalPlan(*bound, opt_ctx);
    if (!physical_res.ok()) {
      return physical_res.status();
    }
    return make_physical(std::shared_ptr<const PhysicalPlanNode>(
                             std::move(physical_res).value()),
                         bound->kind);
  };

  auto can_persist_to_cache = [&]() noexcept -> bool {
    return txn == nullptr || !catalog->IsHistoricalSnapshot(txn);
  };

  if (!cache_eligible) {
    return compile_without_cache();
  }

  // ---------------------------------------------------------------------------
  // Per-Table Versioned Plan Cache Validation (Schema Epochs, Unqualified Name
  // Resolution, `search_path`, `timezone`, Stats, `OptimizerConfig`)
  // ---------------------------------------------------------------------------
  const std::vector<std::string>& cur_search_path =
      config.effective().search_path;
  const std::string& cur_timezone = config.effective().timezone;
  const OptimizerConfig& cur_opt_config = config.effective().optimizer;
  const std::vector<LogicalType> cur_param_types =
      (param_type_hints != nullptr) ? *param_type_hints
                                    : std::vector<LogicalType>{};

  // Query `Catalog::GetTableStatsVersion(table_id)` at most once per unique
  // `table_id` across `generic_plan`, `warmup_tracked`, and `psp_variants`.
  ankerl::unordered_dense::map<uint32_t, uint64_t> observed_stats_versions;
  auto stats_versions_match =
      [catalog, &observed_stats_versions](
          const std::vector<std::pair<uint32_t, uint64_t>>& recorded) {
        for (const auto& [table_id, ver] : recorded) {
          auto [it, inserted] =
              observed_stats_versions.try_emplace(table_id, 0);
          if (inserted) {
            it->second = catalog->GetTableStatsVersion(table_id);
          }
          if (it->second != ver) {
            return false;
          }
        }
        return true;
      };

  const bool has_tracked_state =
      plan_cache->generic_plan.has_value() || plan_cache->warmup_tracked ||
      plan_cache->psp_profile_computed || !plan_cache->psp_variants.empty();

  // If this transaction's snapshot is historical (predates some newer committed
  // DDL), we can ONLY reuse an already-cached plan whose dependencies are still
  // identical in BOTH `cat_view` (this txn's snapshot) AND the latest committed
  // snapshot (i.e., only unrelated tables underwent DDL). An unwarmed statement
  // on a historical snapshot compiles directly without mutating cache counters.
  const bool is_historical_snapshot = !can_persist_to_cache();
  if (!has_tracked_state && is_historical_snapshot) {
    return compile_without_cache();
  }

  const CatalogView latest_cat_view =
      is_historical_snapshot ? catalog->View(/*txn=*/nullptr, cur_search_path)
                             : CatalogView{};
  auto validate_deps_for_reuse = [&](PlanDependencySet* deps) -> bool {
    if (!ValidateDependencies(cat_view, deps)) {
      return false;
    }
    if (is_historical_snapshot &&
        !ValidateDependencies(latest_cat_view, deps)) {
      return false;
    }
    return true;
  };

  if (has_tracked_state) {
    bool fingerprint_valid = true;
    if (plan_cache->generic_plan.has_value()) {
      CachedGenericPlan& gp = *plan_cache->generic_plan;
      fingerprint_valid = gp.search_path == cur_search_path &&
                          gp.timezone == cur_timezone &&
                          gp.param_types == cur_param_types &&
                          gp.optimizer_config == cur_opt_config &&
                          stats_versions_match(gp.table_stats_versions) &&
                          validate_deps_for_reuse(&gp.deps);
    }
    if (fingerprint_valid && plan_cache->warmup_tracked) {
      fingerprint_valid =
          plan_cache->tracked_search_path == cur_search_path &&
          plan_cache->tracked_timezone == cur_timezone &&
          plan_cache->tracked_param_types == cur_param_types &&
          plan_cache->tracked_optimizer_config == cur_opt_config &&
          stats_versions_match(plan_cache->tracked_stats_versions) &&
          validate_deps_for_reuse(&plan_cache->tracked_deps);
    }
    if (fingerprint_valid && !plan_cache->psp_variants.empty()) {
      CachedGenericPlan& vp = plan_cache->psp_variants.front().plan;
      fingerprint_valid = vp.search_path == cur_search_path &&
                          vp.timezone == cur_timezone &&
                          vp.param_types == cur_param_types &&
                          vp.optimizer_config == cur_opt_config &&
                          stats_versions_match(vp.table_stats_versions) &&
                          validate_deps_for_reuse(&vp.deps);
      if (fingerprint_valid) {
        // Keep all peer variants' `validated_ddl_epoch` synchronized so every
        // variant stays on the 1-atomic-load fast path after unrelated DDL.
        const uint64_t validated_ep = vp.deps.validated_ddl_epoch;
        for (size_t i = 1; i < plan_cache->psp_variants.size(); ++i) {
          plan_cache->psp_variants[i].plan.deps.validated_ddl_epoch =
              validated_ep;
        }
      }
    }

    if (!fingerprint_valid) {
      // If a concurrent DDL committed right after entry and turned `txn` into
      // a historical snapshot, avoid clobbering or poisoning `plan_cache` and
      // compile directly against `txn`'s historical catalog snapshot.
      if (!can_persist_to_cache()) {
        return compile_without_cache();
      }
      const bool had_generic = plan_cache->generic_plan.has_value();
      const size_t old_psp_variants = plan_cache->psp_variants.size();

      plan_cache->generic_plan.reset();
      plan_cache->warmup_tracked = false;
      plan_cache->tracked_deps = PlanDependencySet{};
      plan_cache->tracked_search_path.clear();
      plan_cache->tracked_timezone.clear();
      plan_cache->tracked_param_types.clear();
      plan_cache->tracked_stats_versions.clear();
      plan_cache->tracked_optimizer_config = OptimizerConfig{};
      plan_cache->custom_plan_count = 0;
      plan_cache->total_custom_cost = 0.0;
      plan_cache->custom_shape_uniform = false;
      plan_cache->custom_shape_hash = 0;
      plan_cache->psp_profile_computed = false;
      plan_cache->psp_profile = PspStatementProfile{};
      plan_cache->psp_variants.clear();
      plan_cache->cached_parse_bind.reset();
      ++plan_cache->total_invalidations;

      RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::PLAN_CACHE_INVALIDATE,
                        static_cast<int64_t>(plan_cache->total_invalidations),
                        static_cast<int64_t>(cat_view.ddl_epoch()),
                        static_cast<int64_t>(old_psp_variants));
      RSQL_LOG(OPTIMIZER, DEBUG, "plan_cache_invalidated",
               KV("total_invalidations", plan_cache->total_invalidations),
               KV("ddl_epoch", cat_view.ddl_epoch()),
               KV("had_generic", had_generic),
               KV("psp_variants", old_psp_variants));
    }
  }

  // Single-use consumer for `Session::Parse()`'s cached `BoundStatement`.
  // Validates `(deps, search_path, timezone, param_types)` and always clears
  // `cached_parse_bind` on consumption or staleness so no moved-out or
  // outdated `BoundStatement` can ever be reused.
  auto take_cached_parse_bind = [&]() -> std::unique_ptr<BoundStatement> {
    if (!plan_cache->cached_parse_bind.has_value()) {
      return nullptr;
    }
    auto& cpb = *plan_cache->cached_parse_bind;
    const bool valid =
        cpb.bound != nullptr && cpb.search_path == cur_search_path &&
        cpb.timezone == cur_timezone && cpb.param_types == cur_param_types &&
        ValidateDependencies(cat_view, &cpb.deps);
    std::unique_ptr<BoundStatement> taken;
    if (valid) {
      taken = std::move(cpb.bound);
      ++plan_cache->total_parse_bind_reuses;
    }
    plan_cache->cached_parse_bind.reset();
    return taken;
  };

  // Helper returning a freshly bound (or `CachedParseBind`-reused) statement.
  auto bind_once = [&]() -> Result<std::unique_ptr<BoundStatement>> {
    if (auto reused = take_cached_parse_bind(); reused != nullptr) {
      return reused;
    }
    return (param_type_hints != nullptr)
               ? Binder::BindWithParams(stmt, cat_view, *param_type_hints,
                                        nullptr)
               : Binder::Bind(stmt, cat_view);
  };

  // Helper returning a cached plan hit (acquiring any cached post-bind
  // sequence MDL and incrementing observability counters).
  auto return_cached_generic_hit =
      [&](const CachedGenericPlan& cached) -> Result<PreparedExecutionPlan> {
    if (!cached.post_bind_seq_mdl_targets.empty()) {
      if (Status seq_st = mdl_planner.AcquireMdlTargets(
              txn->txn_id(), cached.post_bind_seq_mdl_targets, mdl_ctx);
          !seq_st.ok()) {
        return seq_st;
      }
    }
    ++plan_cache->total_generic_executions;
    if (cached.point_plan != nullptr) {
      ++plan_cache->total_point_plan_executions;
      return make_point(cached.point_plan);
    }
    return make_physical(cached.physical_plan, cached.bound_kind);
  };

  // ---------------------------------------------------------------------------
  // Plan Builders (Point Fast Path, Custom Plan, and Generic Plan)
  // ---------------------------------------------------------------------------
  struct BuiltCustomPlan {
    std::unique_ptr<PhysicalPlanNode> physical_plan;
    std::unique_ptr<PointPlan> point_plan;
    BoundStmtKind bound_kind = BoundStmtKind::SELECT;
    double estimated_cost = 0.0;
    uint64_t plan_shape_hash = 0;
    std::vector<std::pair<uint32_t, uint64_t>> stats_versions;
    PlanDependencySet deps;
    bool any_metadata_hidden_by_snapshot = false;
  };

  struct BuiltGenericPlan {
    CachedGenericPlan entry;
    bool any_index_hidden_by_snapshot = false;
  };

  // Attempts `PointPlanner` (`TryBuildPointSelectPlan` /
  // `TryBuildPointDmlPhysicalPlan`) on an already-bound statement. Returns
  // `std::nullopt` (with `Status::Ok`) when `bound` is not eligible.
  auto try_build_point_generic = [&](const BoundStatement& bound)
      -> Result<std::optional<BuiltGenericPlan>> {
    const OptimizerContext opt_ctx =
        BuildOptimizerContext(cat_view, config, txn->read_ts());

    std::unique_ptr<PointPlan> point_plan;
    std::unique_ptr<PhysicalPlanNode> dml_plan;
    if (bound.kind == BoundStmtKind::SELECT) {
      auto pt_res = PointPlanner::TryBuildPointSelectPlan(bound, opt_ctx);
      if (!pt_res.ok()) {
        return pt_res.status();
      }
      point_plan = std::move(pt_res).value();
      if (point_plan == nullptr) {
        return std::optional<BuiltGenericPlan>{std::nullopt};
      }
    } else if (bound.kind == BoundStmtKind::INSERT ||
               bound.kind == BoundStmtKind::UPDATE ||
               bound.kind == BoundStmtKind::DELETE) {
      auto dml_res = PointPlanner::TryBuildPointDmlPhysicalPlan(bound, opt_ctx);
      if (!dml_res.ok()) {
        return dml_res.status();
      }
      dml_plan = std::move(dml_res).value();
      if (dml_plan == nullptr) {
        return std::optional<BuiltGenericPlan>{std::nullopt};
      }
    } else {
      return std::optional<BuiltGenericPlan>{std::nullopt};
    }

    std::vector<MdlLockTarget> seq_targets;
    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), bound, mdl_ctx, &seq_targets);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    const auto bound_tables =
        ExpandPartitionedBoundTables(CollectBoundStatementTables(bound), cat_view);
    const bool any_hidden =
        AnyMetadataHiddenBySnapshot(bound_tables, txn->read_ts());

    CachedGenericPlan entry;
    entry.bound_kind = bound.kind;
    entry.post_bind_seq_mdl_targets = std::move(seq_targets);
    entry.is_point_fast_path = true;
    entry.deps = BuildPlanDependencySet(stmt, &bound, cat_view);
    if (!entry.post_bind_seq_mdl_targets.empty()) {
      entry.deps.require_exact_ddl_epoch = true;
    }
    entry.search_path = cur_search_path;
    entry.timezone = cur_timezone;
    entry.param_types = cur_param_types;
    // Intentionally leave `table_stats_versions` empty: point lookups and
    // literal `INSERT VALUES` have optimal plan shapes strictly invariant to
    // table statistics, so `ANALYZE` / `AUTO-ANALYZE` never invalidates them.
    entry.optimizer_config = cur_opt_config;

    if (point_plan != nullptr) {
      const uint64_t pt_idx_ts = point_plan->max_index_created_commit_ts;
      entry.output_schema = point_plan->output_schema;
      entry.estimated_cost =
          static_cast<double>(point_plan->estimated_cost_micros);
      entry.point_plan =
          std::shared_ptr<const PointPlan>(std::move(point_plan));
      entry.max_meta_created_commit_ts =
          std::max(pt_idx_ts, CollectTablesMaxMetaCommitTs(bound_tables));
    } else {
      entry.output_schema = dml_plan->schema;
      entry.estimated_cost = dml_plan->estimated_cost;
      entry.physical_plan =
          std::shared_ptr<const PhysicalPlanNode>(std::move(dml_plan));
      entry.max_meta_created_commit_ts =
          std::max(CollectPlanMaxIndexCreatedCommitTs(*entry.physical_plan),
                   CollectTablesMaxMetaCommitTs(bound_tables));
    }

    return std::optional<BuiltGenericPlan>(
        BuiltGenericPlan{std::move(entry), any_hidden});
  };

  auto build_custom_plan =
      [&](std::unique_ptr<BoundStatement> prebound = nullptr,
          bool allow_point_planner = false) -> Result<BuiltCustomPlan> {
    std::unique_ptr<BoundStatement> bound = std::move(prebound);
    if (bound == nullptr) {
      auto bound_res = bind_once();
      if (!bound_res.ok()) {
        return bound_res.status();
      }
      bound = std::move(bound_res).value();
    }

    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), *bound, mdl_ctx);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    // Collect referenced base tables and dependency fingerprint BEFORE
    // parameter substitution & constant folding so tables eliminated by
    // dead-branch folding during warmup still trigger invalidation on DDL or
    // `ANALYZE`.
    const auto bound_tables =
        ExpandPartitionedBoundTables(CollectBoundStatementTables(*bound), cat_view);
    auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);
    PlanDependencySet deps =
        BuildPlanDependencySet(stmt, bound.get(), cat_view);
    const bool any_hidden =
        AnyMetadataHiddenBySnapshot(bound_tables, txn->read_ts());

    if (exec_ctx != nullptr && exec_ctx->config.params != nullptr &&
        !exec_ctx->config.params->empty()) {
      if (Status sub_st = SubstituteParamsInBoundStatement(
              bound.get(), *exec_ctx->config.params);
          !sub_st.ok()) {
        return sub_st;
      }
    }

    const OptimizerContext opt_ctx =
        BuildOptimizerContext(cat_view, config, txn->read_ts());

    if (allow_point_planner) {
      if (bound->kind == BoundStmtKind::SELECT) {
        auto pt_res = PointPlanner::TryBuildPointSelectPlan(*bound, opt_ctx);
        if (!pt_res.ok()) {
          return pt_res.status();
        }
        if (pt_res.value() != nullptr) {
          BuiltCustomPlan out;
          out.bound_kind = BoundStmtKind::SELECT;
          out.estimated_cost =
              static_cast<double>(pt_res.value()->estimated_cost_micros);
          out.point_plan = std::move(pt_res).value();
          out.stats_versions = std::move(stats_versions);
          out.deps = std::move(deps);
          out.any_metadata_hidden_by_snapshot = any_hidden;
          return out;
        }
      } else if (bound->kind == BoundStmtKind::INSERT ||
                 bound->kind == BoundStmtKind::UPDATE ||
                 bound->kind == BoundStmtKind::DELETE) {
        auto dml_res =
            PointPlanner::TryBuildPointDmlPhysicalPlan(*bound, opt_ctx);
        if (!dml_res.ok()) {
          return dml_res.status();
        }
        if (dml_res.value() != nullptr) {
          BuiltCustomPlan out;
          out.bound_kind = bound->kind;
          out.estimated_cost = dml_res.value()->estimated_cost;
          out.physical_plan = std::move(dml_res).value();
          out.stats_versions = std::move(stats_versions);
          out.deps = std::move(deps);
          out.any_metadata_hidden_by_snapshot = any_hidden;
          return out;
        }
      }
    }

    auto physical_res = session_detail::BuildPhysicalPlan(*bound, opt_ctx);
    if (!physical_res.ok()) {
      return physical_res.status();
    }

    BuiltCustomPlan out;
    out.bound_kind = bound->kind;
    out.estimated_cost = physical_res.value()->estimated_cost;
    out.plan_shape_hash = ComputePhysicalPlanShapeHash(*physical_res.value());
    out.physical_plan = std::move(physical_res).value();
    out.stats_versions = std::move(stats_versions);
    out.deps = std::move(deps);
    out.any_metadata_hidden_by_snapshot = any_hidden;
    return out;
  };

  auto build_generic_plan =
      [&](const std::vector<Value>* psp_sample_params = nullptr,
          std::unique_ptr<BoundStatement> prebound = nullptr,
          bool try_point_planner = false) -> Result<BuiltGenericPlan> {
    std::unique_ptr<BoundStatement> bound = std::move(prebound);
    if (bound == nullptr) {
      auto bound_res = bind_once();
      if (!bound_res.ok()) {
        return bound_res.status();
      }
      bound = std::move(bound_res).value();
    }

    if (try_point_planner && psp_sample_params == nullptr) {
      auto pt_res = try_build_point_generic(*bound);
      if (!pt_res.ok()) {
        return pt_res.status();
      }
      if (pt_res.value().has_value()) {
        return std::move(*pt_res.value());
      }
    }

    std::vector<MdlLockTarget> seq_targets;
    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), *bound, mdl_ctx, &seq_targets);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    const auto bound_tables =
        ExpandPartitionedBoundTables(CollectBoundStatementTables(*bound), cat_view);
    auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);
    const bool any_hidden =
        AnyMetadataHiddenBySnapshot(bound_tables, txn->read_ts());

    OptimizerContext opt_ctx =
        BuildOptimizerContext(cat_view, config, txn->read_ts());
    opt_ctx.psp_sample_params = psp_sample_params;
    auto physical_res = session_detail::BuildPhysicalPlan(*bound, opt_ctx);
    if (!physical_res.ok()) {
      return physical_res.status();
    }

    CachedGenericPlan entry;
    entry.physical_plan = std::shared_ptr<const PhysicalPlanNode>(
        std::move(physical_res).value());
    entry.bound_kind = bound->kind;
    entry.output_schema = entry.physical_plan->schema;
    entry.post_bind_seq_mdl_targets = std::move(seq_targets);
    entry.estimated_cost = entry.physical_plan->estimated_cost;
    entry.plan_shape_hash = ComputePhysicalPlanShapeHash(*entry.physical_plan);
    entry.deps = BuildPlanDependencySet(stmt, bound.get(), cat_view);
    if (!entry.post_bind_seq_mdl_targets.empty()) {
      entry.deps.require_exact_ddl_epoch = true;
    }
    entry.search_path = cur_search_path;
    entry.timezone = cur_timezone;
    entry.param_types = cur_param_types;
    entry.table_stats_versions = std::move(stats_versions);
    entry.optimizer_config = cur_opt_config;
    entry.max_meta_created_commit_ts =
        std::max(CollectPlanMaxIndexCreatedCommitTs(*entry.physical_plan),
                 CollectTablesMaxMetaCommitTs(bound_tables));

    return BuiltGenericPlan{std::move(entry), any_hidden};
  };

  // ---------------------------------------------------------------------------
  // Plan Cache Mode Decision Matrix
  // ---------------------------------------------------------------------------
  const PlanCacheMode mode = config.effective().plan_cache_mode;

  // 1. `force_custom_plan`: always bind fresh, substitute params, never write
  //    `generic_plan`, while allowing `PointPlanner` to compile the substituted
  //    `BoundStatement` ahead of the full OLAP optimizer.
  if (mode == PlanCacheMode::FORCE_CUSTOM_PLAN) {
    auto custom_res =
        build_custom_plan(/*prebound=*/nullptr, /*allow_point_planner=*/true);
    if (!custom_res.ok()) {
      return custom_res.status();
    }
    BuiltCustomPlan custom = std::move(custom_res).value();
    ++plan_cache->total_custom_executions;
    if (custom.point_plan != nullptr) {
      ++plan_cache->total_point_plan_executions;
      return make_point(
          std::shared_ptr<const PointPlan>(std::move(custom.point_plan)));
    }
    return make_physical(std::shared_ptr<const PhysicalPlanNode>(
                             std::move(custom.physical_plan)),
                         custom.bound_kind);
  }

  // 2. `force_generic_plan` OR `auto` with 0 parameters:
  //    Cache and reuse a Generic (or Point) Plan starting from execution #1.
  if (mode == PlanCacheMode::FORCE_GENERIC_PLAN || cur_param_types.empty()) {
    if (plan_cache->generic_plan.has_value() &&
        txn->read_ts() >=
            plan_cache->generic_plan->max_meta_created_commit_ts) {
      return return_cached_generic_hit(*plan_cache->generic_plan);
    }

    auto generic_res =
        build_generic_plan(/*psp_sample_params=*/nullptr, /*prebound=*/nullptr,
                           /*try_point_planner=*/true);
    if (!generic_res.ok()) {
      return generic_res.status();
    }
    BuiltGenericPlan local_generic = std::move(generic_res).value();

    // Persist into the session cache strictly when this snapshot is still
    // non-historical and saw every committed index & constraint on referenced
    // tables, preventing an older `REPEATABLE READ` snapshot (or one racing
    // concurrent DDL) from poisoning future transactions.
    if (can_persist_to_cache() && !local_generic.any_index_hidden_by_snapshot &&
        !plan_cache->generic_plan.has_value()) {
      plan_cache->generic_plan = local_generic.entry;
    }

    ++plan_cache->total_generic_executions;
    if (local_generic.entry.point_plan != nullptr) {
      ++plan_cache->total_point_plan_executions;
      return make_point(local_generic.entry.point_plan);
    }
    return make_physical(local_generic.entry.physical_plan,
                         local_generic.entry.bound_kind);
  }

  // 3. `auto` with parameters:
  //    - Fast path A: Reuse a cached zero-warmup PointPlan / PointDML generic
  //      entry immediately when snapshot-safe (`custom_plan_count == 0`).
  if (plan_cache->generic_plan.has_value() &&
      plan_cache->custom_plan_count == 0) {
    if (txn->read_ts() >=
        plan_cache->generic_plan->max_meta_created_commit_ts) {
      return return_cached_generic_hit(*plan_cache->generic_plan);
    }

    // Older `REPEATABLE READ` snapshot cannot reuse the newer cached point
    // plan: compile and run locally without mutating or poisoning the cache.
    auto local_res =
        build_generic_plan(/*psp_sample_params=*/nullptr, /*prebound=*/nullptr,
                           /*try_point_planner=*/true);
    if (!local_res.ok()) {
      return local_res.status();
    }
    BuiltGenericPlan local_plan = std::move(local_res).value();
    ++plan_cache->total_generic_executions;
    if (local_plan.entry.point_plan != nullptr) {
      ++plan_cache->total_point_plan_executions;
      return make_point(local_plan.entry.point_plan);
    }
    return make_physical(local_plan.entry.physical_plan,
                         local_plan.entry.bound_kind);
  }

  //    - Fast path B: On execution #1 (before `PspDispatcher` and
  //      `kCustomPlanWarmupCount`), bind once and try `PointPlanner`.
  //      Eligible single-table PK / unique-index `SELECT` and point DML
  //      (`INSERT VALUES`, PK / unique-index `UPDATE` / `DELETE`) cache
  //      immediately with 0 custom warmups, `psp_enabled_for_stmt = false`,
  //      and empty `table_stats_versions` (immune to `AUTO-ANALYZE`).
  std::unique_ptr<BoundStatement> first_bound;
  if (plan_cache->custom_plan_count == 0 && !plan_cache->psp_profile_computed &&
      !plan_cache->generic_plan.has_value()) {
    auto bound_res = bind_once();
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    first_bound = std::move(bound_res).value();

    auto pt_res = try_build_point_generic(*first_bound);
    if (!pt_res.ok()) {
      return pt_res.status();
    }
    if (pt_res.value().has_value()) {
      BuiltGenericPlan built = std::move(*pt_res.value());
      std::shared_ptr<const PointPlan> pt_ptr = built.entry.point_plan;
      std::shared_ptr<const PhysicalPlanNode> phys_ptr =
          built.entry.physical_plan;
      const BoundStmtKind kind = built.entry.bound_kind;
      if (can_persist_to_cache() && !built.any_index_hidden_by_snapshot) {
        plan_cache->generic_plan = std::move(built.entry);
      }
      ++plan_cache->total_generic_executions;
      if (pt_ptr != nullptr) {
        ++plan_cache->total_point_plan_executions;
        return make_point(std::move(pt_ptr));
      }
      return make_physical(std::move(phys_ptr), kind);
    }
  }

  //    - PSP path (when `enable_psp_cache = on`): lazily analyze parameter
  //      sensitivity once per valid cache epoch. Sensitive statements route to
  //      a bounded multi-variant LRU cache (`kMaxPspVariants = 8`) keyed by
  //      2-bit-per-parameter selectivity buckets.
  if (config.effective().enable_psp_cache && exec_ctx != nullptr &&
      exec_ctx->config.params != nullptr && !exec_ctx->config.params->empty()) {
    PspStatementProfile local_profile;
    const PspStatementProfile* active_profile = nullptr;
    if (plan_cache->psp_profile_computed) {
      active_profile = &plan_cache->psp_profile;
    } else {
      if (first_bound == nullptr) {
        auto bound_res = bind_once();
        if (!bound_res.ok()) {
          return bound_res.status();
        }
        first_bound = std::move(bound_res).value();
      }
      const auto bound_tables = ExpandPartitionedBoundTables(
          CollectBoundStatementTables(*first_bound), cat_view);
      auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);
      const bool any_hidden =
          AnyMetadataHiddenBySnapshot(bound_tables, txn->read_ts());
      local_profile =
          AnalyzePspSensitivity(*first_bound, cat_view, txn->read_ts());
      if (can_persist_to_cache() && !any_hidden) {
        plan_cache->psp_profile_computed = true;
        plan_cache->psp_profile = local_profile;
        plan_cache->warmup_tracked = true;
        plan_cache->tracked_deps =
            BuildPlanDependencySet(stmt, first_bound.get(), cat_view);
        plan_cache->tracked_search_path = cur_search_path;
        plan_cache->tracked_timezone = cur_timezone;
        plan_cache->tracked_param_types = cur_param_types;
        plan_cache->tracked_stats_versions = std::move(stats_versions);
        plan_cache->tracked_optimizer_config = cur_opt_config;
        active_profile = &plan_cache->psp_profile;
      } else {
        active_profile = &local_profile;
      }
    }

    if (active_profile != nullptr && active_profile->is_sensitive) {
      const uint32_t bucket_key = ClassifyPspBucket(
          *active_profile, *exec_ctx->config.params, cat_view);
      auto& variants = plan_cache->psp_variants;
      auto hit_it =
          std::find_if(variants.begin(), variants.end(),
                       [bucket_key](const PlanCacheState::PspVariantEntry& e) {
                         return e.bucket_key == bucket_key;
                       });
      if (hit_it != variants.end() &&
          txn->read_ts() >= hit_it->plan.max_meta_created_commit_ts) {
        if (!hit_it->plan.post_bind_seq_mdl_targets.empty()) {
          if (Status seq_st = mdl_planner.AcquireMdlTargets(
                  txn->txn_id(), hit_it->plan.post_bind_seq_mdl_targets,
                  mdl_ctx);
              !seq_st.ok()) {
            return seq_st;
          }
        }
        if (hit_it + 1 != variants.end()) {
          std::rotate(hit_it, hit_it + 1, variants.end());
        }
        ++plan_cache->total_psp_hits;
        ++plan_cache->total_generic_executions;

        RSQL_LOG(OPTIMIZER, DEBUG, "psp_cache_hit",
                 KV("bucket_key", bucket_key),
                 KV("psp_hits", plan_cache->total_psp_hits));

        return make_physical(variants.back().plan.physical_plan,
                             variants.back().plan.bound_kind);
      }

      auto variant_res =
          build_generic_plan(exec_ctx->config.params, std::move(first_bound),
                             /*try_point_planner=*/false);
      if (!variant_res.ok()) {
        return variant_res.status();
      }
      BuiltGenericPlan built = std::move(variant_res).value();
      std::optional<uint32_t> evicted_bucket;
      if (can_persist_to_cache() && !built.any_index_hidden_by_snapshot) {
        variants.erase(
            std::remove_if(
                variants.begin(), variants.end(),
                [bucket_key](const PlanCacheState::PspVariantEntry& e) {
                  return e.bucket_key == bucket_key;
                }),
            variants.end());
        variants.push_back(
            PlanCacheState::PspVariantEntry{bucket_key, built.entry});
        if (variants.size() > PlanCacheState::kMaxPspVariants) {
          evicted_bucket = variants.front().bucket_key;
          variants.erase(variants.begin());
        }
      }
      ++plan_cache->total_psp_misses;
      ++plan_cache->total_generic_executions;

      if (evicted_bucket.has_value()) {
        RecordFlightEvent(
            LogComp::OPTIMIZER, FlightEvent::PSP_VARIANT_EVICT,
            static_cast<int64_t>(bucket_key),
            static_cast<int64_t>(*evicted_bucket),
            static_cast<int64_t>(PlanCacheState::kMaxPspVariants));
        RSQL_LOG_EVERY_N_MS(OPTIMIZER, WARN, 5000, "psp_variant_evicted",
                            KV("new_bucket", bucket_key),
                            KV("evicted_bucket", *evicted_bucket),
                            KV("max_variants", PlanCacheState::kMaxPspVariants),
                            KV("psp_hits", plan_cache->total_psp_hits),
                            KV("psp_misses", plan_cache->total_psp_misses));
      }
      RSQL_LOG(OPTIMIZER, DEBUG, "psp_cache_miss", KV("bucket_key", bucket_key),
               KV("psp_misses", plan_cache->total_psp_misses));

      return make_physical(built.entry.physical_plan, built.entry.bound_kind);
    }
  }

  //    - Runs 1..5: execute Custom Plans to collect average custom cost.
  //    - Runs 6+: evaluate Generic Plan cost vs `avg_custom_cost`; adopt the
  //      Generic Plan iff `generic_cost <= avg_custom_cost + 1e-9`.
  if (plan_cache->custom_plan_count < PlanCacheState::kCustomPlanWarmupCount) {
    auto custom_res = build_custom_plan(std::move(first_bound),
                                        /*allow_point_planner=*/false);
    if (!custom_res.ok()) {
      return custom_res.status();
    }
    BuiltCustomPlan custom = std::move(custom_res).value();

    // Only advance the persistent warmup tracker when this snapshot observes
    // all committed metadata on referenced tables (so an older `REPEATABLE
    // READ` snapshot hiding a newly created unique index cannot advance
    // `custom_plan_count` and suppress zero-warmup `PointPlan` adoption for
    // subsequent transactions).
    if (can_persist_to_cache() && !custom.any_metadata_hidden_by_snapshot) {
      plan_cache->warmup_tracked = true;
      plan_cache->tracked_deps = std::move(custom.deps);
      plan_cache->tracked_search_path = cur_search_path;
      plan_cache->tracked_timezone = cur_timezone;
      plan_cache->tracked_param_types = cur_param_types;
      plan_cache->tracked_stats_versions = std::move(custom.stats_versions);
      plan_cache->tracked_optimizer_config = cur_opt_config;
      if (plan_cache->custom_plan_count == 0) {
        plan_cache->custom_shape_uniform = (custom.plan_shape_hash != 0);
        plan_cache->custom_shape_hash = custom.plan_shape_hash;
      } else if (plan_cache->custom_shape_hash != custom.plan_shape_hash) {
        plan_cache->custom_shape_uniform = false;
      }
      ++plan_cache->custom_plan_count;
      plan_cache->total_custom_cost += custom.estimated_cost;
    }
    ++plan_cache->total_custom_executions;

    return make_physical(std::shared_ptr<const PhysicalPlanNode>(
                             std::move(custom.physical_plan)),
                         custom.bound_kind);
  }

  // Obtain candidate Generic Plan (reuse cached entry when snapshot-safe;
  // otherwise build a local candidate once without poisoning the cache).
  std::optional<CachedGenericPlan> local_generic_holder;
  const CachedGenericPlan* candidate = nullptr;
  bool candidate_from_cache = false;

  if (plan_cache->generic_plan.has_value() &&
      txn->read_ts() >= plan_cache->generic_plan->max_meta_created_commit_ts) {
    candidate = &(*plan_cache->generic_plan);
    candidate_from_cache = true;
  } else {
    auto generic_res =
        build_generic_plan(/*psp_sample_params=*/nullptr, /*prebound=*/nullptr,
                           /*try_point_planner=*/false);
    if (!generic_res.ok()) {
      return generic_res.status();
    }
    BuiltGenericPlan built = std::move(generic_res).value();

    if (can_persist_to_cache() && !built.any_index_hidden_by_snapshot &&
        !plan_cache->generic_plan.has_value()) {
      plan_cache->generic_plan = std::move(built.entry);
      candidate = &(*plan_cache->generic_plan);
    } else {
      local_generic_holder = std::move(built.entry);
      candidate = &(*local_generic_holder);
    }
  }

  const double avg_custom_cost =
      plan_cache->total_custom_cost /
      static_cast<double>(plan_cache->custom_plan_count);
  const bool same_plan_shape =
      plan_cache->custom_shape_uniform && candidate->plan_shape_hash != 0 &&
      candidate->plan_shape_hash == plan_cache->custom_shape_hash;

  if (candidate->estimated_cost <= avg_custom_cost + 1e-9 || same_plan_shape) {
    if (candidate_from_cache && !candidate->post_bind_seq_mdl_targets.empty()) {
      if (Status seq_st = mdl_planner.AcquireMdlTargets(
              txn->txn_id(), candidate->post_bind_seq_mdl_targets, mdl_ctx);
          !seq_st.ok()) {
        return seq_st;
      }
    }
    ++plan_cache->total_generic_executions;

    RSQL_LOG(OPTIMIZER, DEBUG, "plan_cache_mode_decision",
             KV("chosen", "generic"),
             KV("avg_custom_cost", LogFixed2{avg_custom_cost}),
             KV("generic_cost", LogFixed2{candidate->estimated_cost}),
             KV("same_shape", same_plan_shape),
             KV("custom_count", plan_cache->custom_plan_count));

    return make_physical(candidate->physical_plan, candidate->bound_kind);
  }

  // Generic Plan is strictly more expensive than `avg_custom_cost` (e.g.,
  // `WHERE name LIKE $1` where custom plans use prefix `IndexScan` while the
  // generic plan falls back to `SeqScan`): stay on a fresh Custom Plan.
  auto custom_res =
      build_custom_plan(/*prebound=*/nullptr, /*allow_point_planner=*/false);
  if (!custom_res.ok()) {
    return custom_res.status();
  }
  BuiltCustomPlan custom = std::move(custom_res).value();

  if (can_persist_to_cache() && !custom.any_metadata_hidden_by_snapshot) {
    ++plan_cache->custom_plan_count;
    plan_cache->total_custom_cost += custom.estimated_cost;
  }
  ++plan_cache->total_custom_executions;

  RSQL_LOG(OPTIMIZER, DEBUG, "plan_cache_mode_decision", KV("chosen", "custom"),
           KV("avg_custom_cost", LogFixed2{avg_custom_cost}),
           KV("generic_cost", LogFixed2{candidate->estimated_cost}),
           KV("same_shape", same_plan_shape),
           KV("custom_count", plan_cache->custom_plan_count));

  return make_physical(
      std::shared_ptr<const PhysicalPlanNode>(std::move(custom.physical_plan)),
      custom.bound_kind);
}

}  // namespace rocksql
