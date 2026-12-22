// =============================================================================
// optimizer/cbo/cost_model_physical.cpp — Physical Plan Cost & Stat Resolution
// =============================================================================
//
// Implements bottom-up physical column-statistic resolution
// (`ResolvePhysicalColumnSources`), `CostModel::EstimatePhysicalNode`, and
// `CostModel::PhysicalSubtreeHasParallelSource`.
// =============================================================================

#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/cost_model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/index_am.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "plan/physical_expr_visitor.hpp"

namespace rocksql {
namespace {

using namespace cost_detail;
using namespace optimizer_detail;

// Mirrors `ForEachPhysicalNodeExpr` for `PhysicalHashJoinNode`.
bool HasUnsafePhysicalHashJoinExpr(const PhysicalHashJoinNode& hj) {
  for (const auto& k : hj.build_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  for (const auto& k : hj.probe_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  return HasUnsafeParallelExpr(hj.residual_condition.get()) ||
         HasUnsafeParallelExpr(hj.mark_test_expr.get());
}

// Mirrors `ForEachPhysicalNodeExpr` for `PhysicalRangeJoinNode`.
bool HasUnsafePhysicalRangeJoinExpr(const PhysicalRangeJoinNode& rj) {
  for (const auto& k : rj.build_equi_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  for (const auto& k : rj.probe_equi_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  return HasUnsafeParallelExpr(rj.probe_range_key.get()) ||
         HasUnsafeParallelExpr(rj.build_lo_key.get()) ||
         HasUnsafeParallelExpr(rj.build_hi_key.get()) ||
         HasUnsafeParallelExpr(rj.residual_condition.get());
}

// Mirrors `ForEachPhysicalNodeExpr` for `PhysicalSpatialJoinNode`.
bool HasUnsafePhysicalSpatialJoinExpr(const PhysicalSpatialJoinNode& sj) {
  return HasUnsafeParallelExpr(sj.build_geom_expr.get()) ||
         HasUnsafeParallelExpr(sj.probe_geom_expr.get()) ||
         HasUnsafeParallelExpr(sj.probe_radius_expr.get()) ||
         HasUnsafeParallelExpr(sj.residual_condition.get());
}

// Estimates per-row SIMD distance evaluation overhead across a `PhysicalExpr`
// tree so `SeqScan/IndexScan + Projection/Sort/TopN` accurately accounts for
// high-dimensional `VECTOR(dim)` distance computations in 3-way CBO costing.
[[nodiscard]] double EstimateExprVectorDistCost(
    const PhysicalExpr* expr, const CostParameters& params) noexcept {
  if (expr == nullptr) {
    return 0.0;
  }
  double cost = 0.0;
  VisitPhysicalExpr(*expr, [&](const PhysicalExpr& e) {
    if (e.kind != PhysicalExprKind::SCALAR_FUNC) {
      return;
    }
    const auto& fn = static_cast<const PhysicalScalarFuncExpr&>(e);
    if (fn.func == nullptr || fn.args.size() != 2) {
      return;
    }
    const std::string_view name = fn.func->name;
    if (name != "l2_distance" && name != "cosine_distance" &&
        name != "neg_inner_product" && name != "inner_product") {
      return;
    }
    uint16_t dim = 0;
    for (const auto& arg : fn.args) {
      if (arg != nullptr && arg->return_type.id == TypeId::VECTOR &&
          arg->return_type.vector_dim > dim) {
        dim = arg->return_type.vector_dim;
      }
    }
    cost += CostModel::SimdDistCost(dim > 0 ? dim : 64, params);
  });
  return cost;
}

}  // namespace

double CostModel::SimdDistCost(uint16_t dim,
                               const CostParameters& params) noexcept {
  return params.seq_page_cost * std::max(0.10, static_cast<double>(dim) / 64.0);
}

CostEstimate CostModel::EstimateVectorIndexScanCost(
    double table_rows, uint64_t k, uint32_t ef_search, double selectivity,
    uint16_t dim, uint16_t m, VectorQuantization quantization,
    const CostParameters& params) noexcept {
  const double rows = std::max(0.0, table_rows);
  const double sel = std::clamp(selectivity, 1e-4, 1.0);
  const double need = static_cast<double>(k);
  const double est_rows = std::min(need, rows * sel);
  if (need <= 0.0) {
    return CostEstimate{0.0, 0.0, 0.0};
  }

  // Quantized graphs accelerate per-hop SIMD distance evaluations while
  // oversampling exact `float32` verification lookups by
  // `DefaultRerankFactor(quantization)`.
  const double quant_hop_factor = [&]() noexcept -> double {
    switch (quantization) {
      case VectorQuantization::NONE:
        return 1.00;
      case VectorQuantization::FP16:
        return 0.70;
      case VectorQuantization::SQ8:
        return 0.45;
      case VectorQuantization::BQ:
        return 0.15;
    }
    return 1.00;
  }();
  const double rerank_mult =
      static_cast<double>(DefaultRerankFactor(quantization));
  const double rerank_need = need * rerank_mult;

  const double eff_ef = std::min(
      std::max(rows, 1.0),
      std::max(static_cast<double>(ef_search), std::max(1.0, rerank_need)));
  const double log_n = std::log2(std::max(rows, 2.0));
  const double beam_pops = std::min(std::max(rows, 1.0), (0.5 * eff_ef) / sel);
  const double dist_evals =
      (log_n + beam_pops) * static_cast<double>(std::max<uint16_t>(m, 4));
  const double verify_lookups =
      std::min(std::max(rows, 1.0),
               std::max(std::max(1.0, rerank_need), 0.5 * eff_ef) / sel);

  const double total_cost =
      params.index_seek_cost +
      dist_evals * (quant_hop_factor * SimdDistCost(dim, params)) +
      verify_lookups * params.random_page_cost;
  return CostEstimate{est_rows, total_cost, total_cost};
}

CostEstimate CostModel::EstimateBm25IndexScanCost(
    double table_rows, uint64_t k, bool ordered_by_score,
    double text_selectivity, double residual_selectivity, size_t num_fields,
    const CostParameters& params) noexcept {
  const double rows = std::max(0.0, table_rows);
  const double txt_sel = std::clamp(text_selectivity, 1e-4, 1.0);
  const double res_sel = std::clamp(residual_selectivity, 1e-4, 1.0);
  const double matching_docs = rows * txt_sel;
  const double field_factor =
      1.0 + 0.10 * static_cast<double>(std::max<size_t>(1, num_fields) - 1u);

  if (ordered_by_score) {
    const double need = static_cast<double>(k);
    if (need <= 0.0) {
      return CostEstimate{0.0, 0.0, 0.0};
    }
    const double est_rows = std::min(need, matching_docs * res_sel);
    const double wand_docs =
        std::min(matching_docs, std::max(16.0, need * 4.0) / res_sel);
    const double verify_lookups =
        std::min(matching_docs, std::max(need, 8.0) / res_sel);
    const double total_cost =
        params.index_seek_cost +
        wand_docs * (params.seq_page_cost * 0.05 * field_factor) +
        verify_lookups * params.random_page_cost;
    return CostEstimate{est_rows, total_cost, total_cost};
  }

  // Unordered `@@@` / `bm25_match` filter streaming mode.
  const double est_rows = matching_docs * res_sel;
  const double total_cost =
      params.index_seek_cost +
      matching_docs * (params.seq_page_cost * 0.05 * field_factor +
                       params.random_page_cost);
  return CostEstimate{est_rows, total_cost, params.index_seek_cost};
}

CostEstimate CostModel::EstimateTrigramIndexScanCost(
    double table_rows, TrigramScanMode mode, uint64_t k,
    double trigram_selectivity, double residual_selectivity, size_t num_grams,
    const CostParameters& params) noexcept {
  const double rows = std::max(0.0, table_rows);
  const double tri_sel = std::clamp(trigram_selectivity, 1e-4, 1.0);
  const double res_sel = std::clamp(residual_selectivity, 1e-4, 1.0);
  const double cand_docs = rows * tri_sel;
  const double gram_seek_factor =
      static_cast<double>(std::clamp<size_t>(num_grams, 1u, 16u));

  if (mode == TrigramScanMode::SIMILARITY_TOPK) {
    const double need = static_cast<double>(k);
    if (need <= 0.0) {
      return CostEstimate{0.0, 0.0, 0.0};
    }
    const double est_rows = std::min(need, cand_docs * res_sel);
    const double wand_docs =
        std::min(cand_docs, std::max(16.0, need * 4.0) / res_sel);
    const double verify_lookups =
        std::min(cand_docs, std::max(need, 8.0) / res_sel);
    const double total_cost =
        params.index_seek_cost * (1.0 + 0.1 * gram_seek_factor) +
        wand_docs * (params.seq_page_cost * 0.05) +
        verify_lookups * params.random_page_cost;
    return CostEstimate{est_rows, total_cost, total_cost};
  }

  // Batched `MultiGet` verification amortizes per-candidate RocksDB lookup
  // overhead, while still allowing B-Tree prefix `IndexScan` (contiguous range,
  // zero false-positive rechecks) to win for leading-prefix `LIKE 'abc%'`.
  const double est_rows = cand_docs * res_sel;
  const double seek_cost =
      params.index_seek_cost * (1.0 + 0.08 * gram_seek_factor);
  const double verify_unit =
      params.seq_page_cost * 0.04 + params.random_page_cost * 0.65;
  const double total_cost = seek_cost + cand_docs * verify_unit;
  return CostEstimate{est_rows, total_cost, seek_cost};
}

CostEstimate CostModel::EstimateGinIndexScanCost(
    double table_rows, double gin_matched_sel, double indexed_frac,
    double est_out_rows, uint32_t term_count, bool is_path_ops,
    double table_width_bytes, const CostParameters& params) noexcept {
  const double rows = std::max(0.0, table_rows);
  const double frac = std::clamp(indexed_frac, 1e-4, 1.0);
  const double gsel = std::clamp(gin_matched_sel, 0.0, 1.0);
  const double indexed_rows = rows * frac;
  const double cand_docs = std::clamp(indexed_rows * gsel, 0.0, indexed_rows);

  // Per-term `TermCursor::Open` seek + posting traversal + batched `MultiGet`
  // base-row lookup + vectorized JSONB `residual_filter` exact recheck.
  // `jsonb_path_ops` carries compact 9-byte fixed keys with fewer terms per
  // `@>` query and lower posting scan overhead than `jsonb_ops`. Base-row
  // lookup cost scales with `WidthFactor(table_width_bytes, params)` just like
  // `ROW_SEQ_SCAN` and `SECONDARY_INDEX_LOOKUP`, so wide JSONB documents keep
  // an accurate selectivity crossover (~30-35%) against `SeqScan`.
  const double terms =
      static_cast<double>(std::clamp<uint32_t>(term_count, 1u, 64u));
  const double term_open_cost = terms * (params.index_seek_cost * 0.25);
  const double posting_unit = is_path_ops ? 0.04 : 0.07;
  const double posting_cost =
      cand_docs * posting_unit * (1.0 + 0.12 * std::log2(terms + 1.0)) +
      indexed_rows * 0.002 * (is_path_ops ? 0.75 : 1.0);
  const double width_factor = WidthFactor(table_width_bytes, params);
  const double fetch_unit = params.random_page_cost * 0.70 * width_factor;
  const double recheck_unit = params.seq_page_cost * 0.08;
  const double total_cost =
      term_open_cost + posting_cost + cand_docs * (fetch_unit + recheck_unit);

  const double out_rows = std::clamp(est_out_rows, 0.0, rows);
  return CostEstimate{out_rows, total_cost, term_open_cost};
}

CostEstimate CostModel::EstimateSpatialIndexScanCost(
    double table_rows, SpatialScanMode mode, uint64_t k, uint16_t node_capacity,
    double spatial_selectivity, double filter_selectivity, bool exact_bbox_only,
    const CostParameters& params) noexcept {
  const double rows =
      std::isfinite(table_rows) ? std::max(0.0, table_rows) : 0.0;
  const double cap = std::max<double>(static_cast<double>(node_capacity), 4.0);
  const double log_cap = std::log(cap);
  const double tree_height = std::ceil(std::log(std::max(rows, 2.0)) / log_cap);
  const double raw_sp_sel =
      std::isfinite(spatial_selectivity) ? spatial_selectivity : 0.05;
  const double sp_sel = std::clamp(raw_sp_sel, 1e-4, 1.0);
  const double raw_filt_sel =
      std::isfinite(filter_selectivity) ? filter_selectivity : 1.0;
  const double filt_sel = std::clamp(raw_filt_sel, 1e-4, 1.0);

  // Per-node traversal & per-candidate batched base-table MultiGet + Refine
  // costs calibrated in `seq_page_cost` / `random_page_cost` units so
  // selective predicates and KNN Top-K beat `SeqScan` (`+ TopN`) on tables
  // >= ~100 rows while broad unselective scans fall back to `SeqScan`.
  const double node_visit_cost = params.seq_page_cost * 0.10;
  const double tuple_fetch_cost =
      params.random_page_cost * 0.25 + params.seq_page_cost * 0.05;

  if (mode == SpatialScanMode::KNN_TOPK) {
    if (k == 0) {
      return CostEstimate{0.0, 0.0, 0.0};
    }
    const double need = static_cast<double>(k);
    if (rows <= 0.0) {
      return CostEstimate{0.0, params.index_seek_cost, params.index_seek_cost};
    }

    const double window_candidates =
        std::clamp(rows * sp_sel, std::min(rows, 1.0), rows);
    const double est_rows = std::min(rows * sp_sel * filt_sel, need);
    // `knn_window_atoms` pre-prunes the STR-Tree traversal to
    // `window_candidates` (`sp_sel == 1.0` when unclipped), while `filt_sel`
    // represents only unindexed residual predicates inside that window.
    const double est_visited =
        std::min(window_candidates, std::ceil((need / filt_sel) * 1.5));
    const double tree_nodes =
        tree_height * 2.0 + std::ceil(est_visited / std::max(cap * 0.5, 1.0));
    const double dist_cpu =
        params.seq_page_cost * 0.15 +
        std::log2(std::max(2.0, need)) * 0.01 * params.seq_page_cost;
    const double total_cost = params.index_seek_cost +
                              tree_nodes * node_visit_cost +
                              est_visited * (tuple_fetch_cost + dist_cpu);
    return CostEstimate{est_rows, total_cost, total_cost};
  }

  // `SpatialScanMode::PREDICATE_FILTER`
  if (rows <= 0.0) {
    return CostEstimate{0.0, params.index_seek_cost, params.index_seek_cost};
  }

  const double est_rows = std::clamp(rows * sp_sel * filt_sel, 0.0, rows);
  const double est_candidates =
      std::clamp(rows * sp_sel, std::min(rows, 1.0), rows);
  const double leaf_nodes =
      std::ceil(est_candidates / std::max(cap * 0.5, 1.0));
  const double refine_cpu =
      (exact_bbox_only ? 0.02 : 0.15) * params.seq_page_cost;
  const double startup_cost =
      params.index_seek_cost + tree_height * node_visit_cost;
  const double total_cost = startup_cost + leaf_nodes * node_visit_cost +
                            est_candidates * (tuple_fetch_cost + refine_cpu);
  return CostEstimate{est_rows, total_cost, std::min(total_cost, startup_cost)};
}

namespace {

// resolved `child_srcs` (shared between `ResolvePhysicalColumnSourcesImpl` and
// `EstimatePhysicalNode(HASH_AGG)` to eliminate redundant subtree re-walks).
std::vector<ColumnStatSource> ProjectHashAggColumnSources(
    const PhysicalHashAggNode& agg,
    const std::vector<ColumnStatSource>& child_srcs) {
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

  std::vector<ColumnStatSource> out(agg.schema.size());
  for (size_t i = 0; i < agg.group_by.size() && i < out.size(); ++i) {
    if (!common_gb_indices.contains(i)) {
      continue;
    }
    if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
      if (ref->col_idx < child_srcs.size()) {
        out[i] = ProjectColumnStatSource(agg.group_by[i].get(),
                                         child_srcs[ref->col_idx]);
      }
    }
  }
  return out;
}

// Projects `PhysicalStreamAggNode` output column stat sources from already
// resolved `child_srcs` (every `group_by` slot projects directly).
std::vector<ColumnStatSource> ProjectStreamAggColumnSources(
    const PhysicalStreamAggNode& agg,
    const std::vector<ColumnStatSource>& child_srcs) {
  std::vector<ColumnStatSource> out(agg.schema.size());
  for (size_t i = 0; i < agg.group_by.size() && i < out.size(); ++i) {
    if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
      if (ref->col_idx < child_srcs.size()) {
        out[i] = ProjectColumnStatSource(agg.group_by[i].get(),
                                         child_srcs[ref->col_idx]);
      }
    }
  }
  return out;
}

// Estimates the physical row width of `node`, using its O(1) bottom-up cached
// `estimated_row_width_bytes` when populated by `AnnotateNodeCost` to avoid
// `O(N^2)` subtree re-walks on deep physical join spines.
double EstimatePhysicalOutputWidth(const PhysicalPlanNode& node,
                                   const OptimizerContext& ctx) {
  if (node.estimated_row_width_bytes > 0.0) {
    return node.estimated_row_width_bytes;
  }
  const auto srcs = CostModel::ResolvePhysicalColumnSources(node, ctx);
  return CostModel::EstimateSchemaRowWidthBytes(node.schema, srcs);
}

std::vector<ColumnStatSource> ResolvePhysicalColumnSourcesImpl(
    const PhysicalPlanNode& node, const CatalogView& catalog,
    const PhysicalCteStatsMap* cte_stats, uint64_t* next_scan_id) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      return srcs;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      ApplyIndexSpecPinnedConstants(*scan.table, scan.spec,
                                    scan.projected_col_indices, &srcs);
      return srcs;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      if (scan.combine_op == MultiIndexCombineOp::BITMAP_AND) {
        for (const PhysicalIndexScanSpec& br : scan.branches) {
          ApplyIndexSpecPinnedConstants(*scan.table, br,
                                        scan.projected_col_indices, &srcs);
        }
      }
      return srcs;
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalVectorIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return std::vector<ColumnStatSource>(node.schema.size());
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      if (scan.emit_distance_col) {
        srcs.emplace_back();
      }
      return srcs;
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalBm25IndexScanNode&>(node);
      if (scan.table == nullptr) {
        return std::vector<ColumnStatSource>(node.schema.size());
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      if (scan.emit_score_col) {
        srcs.emplace_back();
      }
      return srcs;
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return std::vector<ColumnStatSource>(node.schema.size());
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      if (scan.emit_similarity_col) {
        srcs.emplace_back();
      }
      return srcs;
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalGinIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return std::vector<ColumnStatSource>(node.schema.size());
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      return srcs;
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return std::vector<ColumnStatSource>(node.schema.size());
      }
      auto srcs = BuildScanColumnSources(*scan.table,
                                         scan.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      if (scan.emit_distance_col) {
        srcs.emplace_back();
      }
      return srcs;
    }

    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::JSON_TABLE:
    case PhysicalPlanKind::UNION:
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::PARTITION_APPEND: {
      const auto& pa = static_cast<const PhysicalPartitionAppendNode&>(node);
      if (pa.parent_table == nullptr) {
        return std::vector<ColumnStatSource>(node.schema.size());
      }
      auto srcs = BuildScanColumnSources(*pa.parent_table,
                                         pa.projected_col_indices, catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      srcs.resize(node.schema.size());
      return srcs;
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      return EstimateTableFuncProperties(tf.func, tf.args, tf.schema)
          .col_sources;
    }

    case PhysicalPlanKind::SET_OP: {
      if (!node.children.empty() && node.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                     cte_stats, next_scan_id);
        for (ColumnStatSource& s : srcs) {
          s.scan_instance_id = 0;
        }
        srcs.resize(node.schema.size());
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      if (cte_stats != nullptr) {
        if (const auto it = cte_stats->cte_producers.find(cs.cte_id);
            it != cte_stats->cte_producers.end()) {
          auto srcs = it->second.col_sources;
          ankerl::unordered_dense::map<uint64_t, uint64_t> id_remap;
          for (ColumnStatSource& s : srcs) {
            if (s.scan_instance_id == 0) {
              continue;
            }
            auto [rit, inserted] = id_remap.try_emplace(s.scan_instance_id, 0u);
            if (inserted) {
              rit->second = ++(*next_scan_id);
            }
            s.scan_instance_id = rit->second;
          }
          srcs.resize(node.schema.size());
          return srcs;
        }
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wts = static_cast<const PhysicalWorkTableScanNode&>(node);
      if (cte_stats != nullptr) {
        if (const auto it = cte_stats->work_table_producers.find(wts.cte_id);
            it != cte_stats->work_table_producers.end()) {
          auto srcs = it->second.col_sources;
          srcs.resize(node.schema.size());
          return srcs;
        }
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (!node.children.empty() && node.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                     cte_stats, next_scan_id);
        ClearPinnedConstantsPhysical(&srcs);
        srcs.resize(node.schema.size());
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(node);
      if (anc.children.size() >= 2 && anc.children[0] != nullptr &&
          anc.children[1] != nullptr) {
        auto prod_srcs = ResolvePhysicalColumnSourcesImpl(
            *anc.children[0], catalog, cte_stats, next_scan_id);
        PhysicalCteStatsMap extended;
        if (cte_stats != nullptr) {
          extended = *cte_stats;
        }
        extended.cte_producers[anc.cte_id] = PhysicalCteStats{
            anc.children[0]->estimated_rows, std::move(prod_srcs)};
        return ResolvePhysicalColumnSourcesImpl(*anc.children[1], catalog,
                                                &extended, next_scan_id);
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (!filter.children.empty() && filter.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSourcesImpl(
            *filter.children[0], catalog, cte_stats, next_scan_id);
        ApplyFilterPinnedConstantsPhysical(filter.predicate.get(), &srcs);
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
      if (!node.children.empty() && node.children[0] != nullptr) {
        return ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                cte_stats, next_scan_id);
      }
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::GAPFILL:
    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      std::vector<ColumnStatSource> srcs;
      if (!node.children.empty() && node.children[0] != nullptr) {
        srcs = ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                cte_stats, next_scan_id);
      }
      srcs.resize(node.schema.size());
      return srcs;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSourcesImpl(
            *proj.children[0], catalog, cte_stats, next_scan_id);
      }
      std::vector<ColumnStatSource> out(proj.expressions.size());
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(proj.expressions[i].get())) {
          if (ref->col_idx < child_srcs.size()) {
            out[i] = ProjectColumnStatSource(proj.expressions[i].get(),
                                             child_srcs[ref->col_idx]);
          }
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSourcesImpl(*agg.children[0], catalog,
                                                      cte_stats, next_scan_id);
      }
      return ProjectHashAggColumnSources(agg, child_srcs);
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSourcesImpl(*agg.children[0], catalog,
                                                      cte_stats, next_scan_id);
      }
      return ProjectStreamAggColumnSources(agg, child_srcs);
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(hj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          *hj.children[0], catalog, cte_stats, next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          *hj.children[1], catalog, cte_stats, next_scan_id);
      if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
        return hj.output_build_first ? build_srcs : probe_srcs;
      }
      if (hj.join_type == JoinType::MARK) {
        probe_srcs.emplace_back();
        return probe_srcs;
      }
      if (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&probe_srcs);
      }
      if (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL ||
          hj.join_type == JoinType::SINGLE) {
        ClearPinnedConstantsPhysical(&build_srcs);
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

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() < 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(mj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*mj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      if (mj.join_type == JoinType::SEMI || mj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*mj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (mj.join_type == JoinType::LEFT || mj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
      if (mj.join_type == JoinType::RIGHT || mj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&l_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() < 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(rj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          *rj.children[0], catalog, cte_stats, next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          *rj.children[1], catalog, cte_stats, next_scan_id);
      if (rj.join_type == JoinType::SEMI || rj.join_type == JoinType::ANTI) {
        return probe_srcs;
      }
      if (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&probe_srcs);
      }
      if (rj.join_type == JoinType::RIGHT || rj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&build_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(build_srcs.size() + probe_srcs.size());
      if (rj.output_build_first) {
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
      } else {
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      if (sj.children.size() < 2 || sj.children[0] == nullptr ||
          sj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(sj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          *sj.children[0], catalog, cte_stats, next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          *sj.children[1], catalog, cte_stats, next_scan_id);
      if (sj.join_type == JoinType::SEMI || sj.join_type == JoinType::ANTI) {
        return probe_srcs;
      }
      // Flipped physical `join_type` matches `PhysicalRangeJoinNode`.
      if (sj.join_type == JoinType::LEFT || sj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&probe_srcs);
      }
      if (sj.join_type == JoinType::RIGHT || sj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&build_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(build_srcs.size() + probe_srcs.size());
      if (sj.output_build_first) {
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
      } else {
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      if (aj.children.size() < 2 || aj.children[0] == nullptr ||
          aj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(aj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*aj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*aj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (aj.join_type == JoinType::LEFT) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(nlj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*nlj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      if (nlj.join_type == JoinType::SEMI || nlj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      if (nlj.join_type == JoinType::MARK) {
        l_srcs.emplace_back();
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*nlj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (nlj.join_type == JoinType::LEFT || nlj.join_type == JoinType::FULL ||
          nlj.join_type == JoinType::SINGLE) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
      if (nlj.join_type == JoinType::RIGHT || nlj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&l_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(dj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*dj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      if (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      if (dj.join_type == JoinType::MARK) {
        l_srcs.emplace_back();
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*dj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (dj.join_type == JoinType::LEFT || dj.join_type == JoinType::SINGLE) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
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
      auto outer_srcs = ResolvePhysicalColumnSourcesImpl(
          *inlj.children[0], catalog, cte_stats, next_scan_id);
      if (inlj.join_type == JoinType::SEMI ||
          inlj.join_type == JoinType::ANTI) {
        return outer_srcs;
      }
      auto inner_srcs = ResolvePhysicalColumnSourcesImpl(
          *inlj.children[1], catalog, cte_stats, next_scan_id);
      if (inlj.join_type == JoinType::LEFT ||
          inlj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&inner_srcs);
      }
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

// Computes combined equi-key selectivity across physical join key vectors
// shared by `HASH_JOIN`, `MERGE_JOIN`, and `RANGE_JOIN` when `logical_props`
// is absent.
double EstimatePhysicalEquiKeysSelectivity(
    const std::vector<std::unique_ptr<PhysicalExpr>>& left_keys,
    const std::vector<std::unique_ptr<PhysicalExpr>>& right_keys,
    const std::vector<bool>* null_safe_keys,
    const std::vector<ColumnStatSource>& left_srcs,
    const std::vector<ColumnStatSource>& right_srcs, double left_rows,
    double right_rows, const CatalogView& catalog, uint64_t snapshot_read_ts) {
  const size_t n_keys = std::min(left_keys.size(), right_keys.size());
  if (n_keys == 0) {
    return 1.0;
  }

  std::vector<EquiJoinPairSpec> equi_pairs;
  equi_pairs.reserve(n_keys);
  for (size_t i = 0; i < n_keys; ++i) {
    const auto* l_ref = UnwrapCastColumnRef(left_keys[i].get());
    const auto* r_ref = UnwrapCastColumnRef(right_keys[i].get());
    const ColumnStatSource* l_src =
        (l_ref != nullptr && l_ref->col_idx < left_srcs.size())
            ? &left_srcs[l_ref->col_idx]
            : nullptr;
    const ColumnStatSource* r_src =
        (r_ref != nullptr && r_ref->col_idx < right_srcs.size())
            ? &right_srcs[r_ref->col_idx]
            : nullptr;
    const bool null_safe = (null_safe_keys != nullptr &&
                            i < null_safe_keys->size() && (*null_safe_keys)[i]);
    const bool fk_cast_safe =
        (UnwrapLosslessJoinColRef(left_keys[i].get()) != nullptr &&
         UnwrapLosslessJoinColRef(right_keys[i].get()) != nullptr);
    equi_pairs.push_back(
        EquiJoinPairSpec{l_src, r_src, null_safe, fk_cast_safe});
  }

  return EstimateEquiJoinPairsSelectivity(equi_pairs, left_rows, right_rows,
                                          catalog, snapshot_read_ts);
}

// Maps `(join_type, l_rows, r_rows, total_sel)` to output cardinality for
// physical join fallback estimation. `semi_uses_right` is `true` for
// `HASH_JOIN` and `RANGE_JOIN` (`children[0]=Build`, `children[1]=Probe`) and
// `false` for `MERGE_JOIN` (`children[0]=Left`, `children[1]=Right`).
double EstimatePhysicalJoinRowsFromSelectivity(JoinType jt, double l_rows,
                                               double r_rows, double total_sel,
                                               bool semi_uses_right) noexcept {
  const double left_clamped = std::max(0.0, l_rows);
  const double right_clamped = std::max(0.0, r_rows);
  const double inner_rows = left_clamped * right_clamped * total_sel;
  const double semi_base = semi_uses_right ? right_clamped : left_clamped;

  switch (jt) {
    case JoinType::LEFT:
      return std::max(left_clamped, inner_rows);
    case JoinType::RIGHT:
      return std::max(right_clamped, inner_rows);
    case JoinType::FULL:
      return std::max(std::max(left_clamped, right_clamped), inner_rows);
    case JoinType::SEMI:
      return std::min(semi_base, std::max(0.0, inner_rows));
    case JoinType::ANTI:
      return std::max(
          0.0, semi_base - std::min(semi_base, std::max(0.0, inner_rows)));
    case JoinType::MARK:
    case JoinType::SINGLE:
      return semi_base;
    case JoinType::INNER:
    case JoinType::CROSS:
      return inner_rows;
  }

  return inner_rows;
}

std::vector<ColumnStatSource> ResolvePhysicalColumnSourcesRoot(
    const PhysicalPlanNode& node, const CatalogView& catalog,
    const PhysicalCteStatsMap* cte_stats) {
  uint64_t next_scan_id = 0;
  return ResolvePhysicalColumnSourcesImpl(node, catalog, cte_stats,
                                          &next_scan_id);
}

}  // namespace

using namespace cost_detail;
using namespace optimizer_detail;

CostEstimate CostModel::EstimatePhysicalNode(
    const PhysicalPlanNode& node, const OptimizerContext& ctx,
    const LogicalProperties* logical_props) {
  const CatalogView& catalog = ctx.catalog;
  const CostParameters& params = ctx.config.cost;
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(ctx);

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      // Match `PhysicalSeqScan::SupportsParallel()`: ordered scans execute on
      // a single worker so parallel speedup must be disabled when
      // `preserve_order` is set.
      const uint32_t eff_workers =
          scan.preserve_order ? 1u : ctx.config.max_parallel_workers;
      const double rows =
          (logical_props != nullptr)
              ? logical_props->estimated_rows
              : (scan.table ? EstimateSeqScanRows(*scan.table, catalog)
                            : kDefaultTableRows);
      if (scan.table != nullptr) {
        const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
        const StorageAccessPath path = BuildSeqScanAccessPath(
            *scan.table, scan.projected_col_indices, rows, tbl_stats,
            /*supports_parallel=*/!scan.preserve_order,
            scan.estimated_zonemap_skip_ratio, scan.scan_format);
        return EstimateAccessPathCost(path, params, eff_workers);
      }
      return CostEstimate{
          rows, EstimateSeqScanCost(rows, params, 64.0, eff_workers), 0.0};
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const PhysicalVirtualScanNode&>(node);
      const double rows =
          (logical_props != nullptr)
              ? logical_props->estimated_rows
              : EstimateVirtualTableRows(vs.virtual_table, catalog);
      return CostEstimate{rows, EstimateSeqScanCost(rows, params)};
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, params.index_seek_cost};
      }
      double est_rows = 0.0;
      if (logical_props != nullptr) {
        // Consume logical cardinality directly, while still clamping unique
        // point lookups by `ranges.size()` so un-analyzed PK/Unique tables do
        // not inflate point-lookup scan rows from default filter selectivity.
        est_rows =
            logical_props->known_empty ? 0.0 : logical_props->estimated_rows;
        if (scan.spec.AllPointLookups()) {
          est_rows =
              std::min(est_rows, static_cast<double>(scan.spec.ranges.size()));
        }
      } else {
        const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
        const double sel = EstimateIndexSpecSelectivity(*scan.table, scan.spec,
                                                        catalog, sel_cfg);
        est_rows = base_rows * sel;
        if (scan.spec.AllPointLookups()) {
          est_rows =
              std::min(est_rows, static_cast<double>(scan.spec.ranges.size()));
        }
      }
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const StorageAccessPath path = BuildIndexScanAccessPath(
          *scan.table, scan.spec, est_rows, tbl_stats, scan.preserve_order);
      return EstimateAccessPathCost(path, params,
                                    ctx.config.max_parallel_workers);
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalVectorIndexScanNode&>(node);
      const double base_rows = (scan.table != nullptr)
                                   ? EstimateSeqScanRows(*scan.table, catalog)
                                   : 1000.0;
      const uint64_t need = scan.limit + scan.offset;
      const HnswIndexSpec* hnsw_spec = scan.index.SpecAs<HnswIndexSpec>();
      const uint16_t m = (hnsw_spec != nullptr) ? hnsw_spec->m : 16;
      const VectorQuantization quant = (hnsw_spec != nullptr)
                                           ? hnsw_spec->quantization
                                           : VectorQuantization::NONE;
      return EstimateVectorIndexScanCost(base_rows, need, kDefaultHnswEfSearch,
                                         scan.filter_selectivity, scan.dim, m,
                                         quant, params);
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalBm25IndexScanNode&>(node);
      const double base_rows = (scan.table != nullptr)
                                   ? EstimateSeqScanRows(*scan.table, catalog)
                                   : 1000.0;
      const uint64_t need = scan.limit + scan.offset;
      return EstimateBm25IndexScanCost(
          base_rows, need, scan.ordered_by_score, scan.text_selectivity,
          scan.filter_selectivity, scan.indexed_col_indices.size(), params);
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      const double base_rows = (scan.table != nullptr)
                                   ? EstimateSeqScanRows(*scan.table, catalog)
                                   : 1000.0;
      const uint64_t need = scan.limit + scan.offset;
      return EstimateTrigramIndexScanCost(
          base_rows, scan.mode, need, scan.trigram_selectivity,
          scan.filter_selectivity, scan.estimated_grams, params);
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalGinIndexScanNode&>(node);
      const double base_rows = (scan.table != nullptr)
                                   ? EstimateSeqScanRows(*scan.table, catalog)
                                   : 1000.0;
      const GinIndexSpec* gspec = scan.index.SpecAs<GinIndexSpec>();
      const bool is_path_ops =
          (gspec != nullptr &&
           gspec->opclass == GinOpClassKind::JSONB_PATH_OPS);
      const double width =
          (scan.table != nullptr)
              ? EstimateTableRowWidthBytes(
                    *scan.table, catalog.GetTableStats(scan.table->table_id))
              : 128.0;
      const double out_rows = (logical_props != nullptr)
                                  ? logical_props->estimated_rows
                                  : ((scan.estimated_rows > 0.0)
                                         ? scan.estimated_rows
                                         : (base_rows * scan.indexed_frac *
                                            scan.estimated_gin_selectivity));
      return EstimateGinIndexScanCost(
          base_rows, scan.estimated_gin_selectivity, scan.indexed_frac,
          out_rows, scan.estimated_term_count, is_path_ops, width, params);
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      const double base_rows = (scan.table != nullptr)
                                   ? EstimateSeqScanRows(*scan.table, catalog)
                                   : kDefaultTableRows;
      const SpatialIndexSpec* sspec = scan.index.SpecAs<SpatialIndexSpec>();
      const uint16_t node_cap = (sspec != nullptr)
                                    ? sspec->node_capacity
                                    : kDefaultSpatialNodeCapacity;
      const uint64_t need =
          (scan.mode == SpatialScanMode::KNN_TOPK)
              ? ((scan.limit >
                  std::numeric_limits<uint64_t>::max() - scan.offset)
                     ? std::numeric_limits<uint64_t>::max()
                     : (scan.limit + scan.offset))
              : 0ULL;
      CostEstimate est = EstimateSpatialIndexScanCost(
          base_rows, scan.mode, need, node_cap, scan.spatial_selectivity,
          scan.filter_selectivity, scan.index_path_exact_bbox_only, params);
      if (scan.mode == SpatialScanMode::KNN_TOPK) {
        est.rows = std::min(est.rows, static_cast<double>(scan.limit));
      }
      return est;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, params.index_seek_cost};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      std::vector<double> branch_rows;
      std::vector<size_t> branch_range_counts;
      branch_rows.reserve(scan.branches.size());
      branch_range_counts.reserve(scan.branches.size());
      double combined_sel =
          (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) ? 0.0 : 1.0;
      double prod_miss = 1.0;
      for (const PhysicalIndexScanSpec& br : scan.branches) {
        const double bsel = EstimateIndexSpecSelectivity(
            *scan.table, br, catalog, SelectivityConfigFrom(ctx));
        double brows = base_rows * bsel;
        if (br.AllPointLookups()) {
          brows = std::min(brows, static_cast<double>(br.ranges.size()));
        }
        branch_rows.push_back(brows);
        branch_range_counts.push_back(br.ranges.size());
        if (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) {
          prod_miss *= (1.0 - std::clamp(bsel, 0.0, 1.0));
        } else {
          combined_sel *= std::clamp(bsel, 0.0, 1.0);
        }
      }
      double est_rows = 0.0;
      if (logical_props != nullptr) {
        est_rows = logical_props->estimated_rows;
      } else {
        if (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) {
          combined_sel = 1.0 - prod_miss;
        }
        est_rows = std::max(1.0, base_rows * combined_sel);
        if (scan.fallback_predicate != nullptr) {
          std::vector<uint32_t> full_cols(scan.table->columns.size());
          for (uint32_t c = 0; c < static_cast<uint32_t>(full_cols.size());
               ++c) {
            full_cols[c] = c;
          }
          auto full_srcs =
              BuildScanColumnSources(*scan.table, full_cols, catalog);
          for (ColumnStatSource& s : full_srcs) {
            s.scan_instance_id = 1;
          }
          const double pred_sel = EstimateSelectivity(
              scan.fallback_predicate.get(), full_srcs, sel_cfg);
          est_rows = std::max(1.0, base_rows * pred_sel);
        }
      }
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const double table_width =
          EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      const double total_cost = EstimateMultiIndexScanCost(
          scan.combine_op, branch_rows, branch_range_counts, est_rows,
          scan.projected_col_indices.empty(), params, table_width);
      return CostEstimate{est_rows, total_cost, total_cost * 0.5};
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      const double rows = (logical_props != nullptr)
                              ? logical_props->estimated_rows
                              : static_cast<double>(vals.rows.size());
      return CostEstimate{rows, rows * 0.5, 0.0};
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      const double rows =
          (logical_props != nullptr)
              ? logical_props->estimated_rows
              : EstimateTableFuncProperties(tf.func, tf.args, tf.schema)
                    .estimated_rows;
      return CostEstimate{rows, rows * 0.5, 0.0};
    }

    case PhysicalPlanKind::JSON_TABLE: {
      const double rows =
          (logical_props != nullptr) ? logical_props->estimated_rows : 10.0;
      return CostEstimate{rows, rows * 0.5, 0.0};
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      if (logical_props != nullptr) {
        const double rows = std::max(0.0, logical_props->estimated_rows);
        return CostEstimate{rows, rows * 0.1, 0.0};
      }
      if (ctx.physical_cte_stats != nullptr) {
        if (const auto it =
                ctx.physical_cte_stats->cte_producers.find(cs.cte_id);
            it != ctx.physical_cte_stats->cte_producers.end()) {
          const double rows = std::max(0.0, it->second.estimated_rows);
          return CostEstimate{rows, rows * 0.1, 0.0};
        }
      }
      return CostEstimate{100.0, 10.0, 0.0};
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wts = static_cast<const PhysicalWorkTableScanNode&>(node);
      if (logical_props != nullptr) {
        const double rows = std::max(0.0, logical_props->estimated_rows);
        return CostEstimate{rows, rows * 0.1, 0.0};
      }
      if (ctx.physical_cte_stats != nullptr) {
        if (const auto it =
                ctx.physical_cte_stats->work_table_producers.find(wts.cte_id);
            it != ctx.physical_cte_stats->work_table_producers.end()) {
          const double rows = std::max(0.0, it->second.estimated_rows);
          return CostEstimate{rows, rows * 0.1, 0.0};
        }
      }
      return CostEstimate{100.0, 10.0, 0.0};
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& prod = *node.children[0];
      const PhysicalPlanNode& cons = *node.children[1];
      const double rows = (logical_props != nullptr)
                              ? logical_props->estimated_rows
                              : cons.estimated_rows;
      return CostEstimate{rows, prod.estimated_cost + cons.estimated_cost,
                          prod.estimated_cost + cons.estimated_startup_cost};
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& anc = *node.children[0];
      const PhysicalPlanNode& rec = *node.children[1];
      const double est_rows = (logical_props != nullptr)
                                  ? logical_props->estimated_rows
                                  : std::max(1.0, anc.estimated_rows * 10.0);
      return CostEstimate{est_rows,
                          anc.estimated_cost + rec.estimated_cost * 10.0,
                          anc.estimated_startup_cost};
    }

    case PhysicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const PhysicalGapfillNode&>(node);
      if (gf.children.empty() || gf.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double child_rows = gf.children[0]->estimated_rows;
      const double out_rows = (logical_props != nullptr)
                                  ? logical_props->estimated_rows
                                  : std::max(child_rows, 1.0);
      const double gf_cpu =
          std::max(child_rows, 1.0) * 1.1 *
          static_cast<double>(std::max<size_t>(1, gf.fill_specs.size()));
      return CostEstimate{out_rows, gf.children[0]->estimated_cost + gf_cpu,
                          gf.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double child_rows = win.children[0]->estimated_rows;
      const double out_rows = (logical_props != nullptr)
                                  ? logical_props->estimated_rows
                                  : child_rows;
      const double win_cpu =
          child_rows * 1.2 *
          static_cast<double>(std::max<size_t>(1, win.windows.size()));
      return CostEstimate{out_rows, win.children[0]->estimated_cost + win_cpu,
                          win.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const PhysicalPartitionedTopNNode&>(node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& child = *ptn.children[0];
      const CostEstimate ce{child.estimated_rows, child.estimated_cost,
                            child.estimated_startup_cost};
      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        double part_ndv = 1.0;
        if (!ptn.partition_by.empty()) {
          const auto child_srcs = ResolvePhysicalColumnSourcesRoot(
              child, catalog, ctx.physical_cte_stats);
          std::vector<const PhysicalExpr*> part_exprs;
          part_exprs.reserve(ptn.partition_by.size());
          for (const auto& p : ptn.partition_by) {
            part_exprs.push_back(p.get());
          }
          part_ndv = EstimateMultiColDistinctRowsPhysical(
              part_exprs, child_srcs, child.estimated_rows,
              sel_cfg.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
        }
        out_rows = std::min(
            child.estimated_rows,
            std::max(1.0, part_ndv * static_cast<double>(
                                         std::max<int64_t>(1, ptn.limit_k))));
      }
      const double row_width = EstimatePhysicalOutputWidth(child, ctx);
      return EstimatePartitionedTopNCost(
          ce, out_rows, ptn.limit_k, row_width, ctx.config.work_mem_bytes,
          params, ptn.input_presorted, !ptn.partition_by.empty());
    }

    case PhysicalPlanKind::SET_OP: {
      const auto& s = static_cast<const PhysicalSetOpNode&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double lr = s.children[0]->estimated_rows;
      const double rr = s.children[1]->estimated_rows;
      double est_rows = 0.0;
      if (logical_props != nullptr) {
        est_rows = logical_props->estimated_rows;
      } else {
        const auto l_src_vec = ResolvePhysicalColumnSourcesRoot(
            *s.children[0], catalog, ctx.physical_cte_stats);
        const auto r_src_vec = ResolvePhysicalColumnSourcesRoot(
            *s.children[1], catalog, ctx.physical_cte_stats);
        std::vector<const ColumnStatSource*> l_ptrs;
        l_ptrs.reserve(l_src_vec.size());
        for (const ColumnStatSource& src : l_src_vec) {
          l_ptrs.push_back(&src);
        }
        std::vector<const ColumnStatSource*> r_ptrs;
        r_ptrs.reserve(r_src_vec.size());
        for (const ColumnStatSource& src : r_src_vec) {
          r_ptrs.push_back(&src);
        }
        est_rows = EstimateSetOpRows(s.op, lr, rr, l_ptrs, r_ptrs,
                                     sel_cfg.enable_extended_stats);
      }
      const double total = s.children[0]->estimated_cost +
                           s.children[1]->estimated_cost + (lr + rr) * 1.5;
      return CostEstimate{est_rows, total, total};
    }

    case PhysicalPlanKind::PARTITION_APPEND:
      return EstimatePartitionAppendCost(
          static_cast<const PhysicalPartitionAppendNode&>(node), logical_props,
          ctx.config.max_parallel_workers);

    case PhysicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      double first_startup = 0.0;
      bool saw_child = false;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          if (!saw_child) {
            first_startup = ch->estimated_startup_cost;
            saw_child = true;
          }
          total_rows += ch->estimated_rows;
          total_cost += ch->estimated_cost;
        }
      }
      const double out_rows = (logical_props != nullptr)
                                  ? logical_props->estimated_rows
                                  : total_rows;
      return CostEstimate{out_rows, total_cost + total_rows * 0.05,
                          first_startup};
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *filter.children[0];
      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        const auto col_srcs = ResolvePhysicalColumnSourcesRoot(
            ch, catalog, ctx.physical_cte_stats);
        const double sel =
            EstimateSelectivity(filter.predicate.get(), col_srcs, sel_cfg);
        out_rows = ch.estimated_rows * sel;
      }
      return CostEstimate{out_rows, ch.estimated_cost + ch.estimated_rows * 0.1,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *proj.children[0];
      const double out_rows = (logical_props != nullptr)
                                  ? logical_props->estimated_rows
                                  : ch.estimated_rows;
      double per_row_expr_cost = 0.05;
      for (const auto& expr : proj.expressions) {
        per_row_expr_cost += EstimateExprVectorDistCost(expr.get(), params);
      }
      return CostEstimate{
          out_rows, ch.estimated_cost + ch.estimated_rows * per_row_expr_cost,
          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& build = *hj.children[0];
      const PhysicalPlanNode& probe = *hj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost,
                               build.estimated_startup_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost,
                               probe.estimated_startup_cost};

      double out_rows = 0.0;
      double build_width = build.estimated_row_width_bytes;
      double probe_width = probe.estimated_row_width_bytes;

      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
        if (build_width <= 0.0) {
          build_width = EstimatePhysicalOutputWidth(build, ctx);
        }
        if (probe_width <= 0.0) {
          probe_width = EstimatePhysicalOutputWidth(probe, ctx);
        }
      } else {
        // Reconstruct equi-pair selectivity over build_keys & probe_keys plus
        // optional residual condition over `hj.schema`. Share one monotonic
        // `next_scan_id` counter across both children so self-joins remain
        // strictly isolated.
        uint64_t next_scan_id = 0;
        auto build_srcs = ResolvePhysicalColumnSourcesImpl(
            build, catalog, ctx.physical_cte_stats, &next_scan_id);
        auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
            probe, catalog, ctx.physical_cte_stats, &next_scan_id);

        double total_sel = EstimatePhysicalEquiKeysSelectivity(
            hj.build_keys, hj.probe_keys, &hj.null_safe_keys, build_srcs,
            probe_srcs, b_est.rows, p_est.rows, catalog, ctx.snapshot_read_ts);

        if (hj.residual_condition != nullptr) {
          // Evaluate `residual_condition` against pre-null-padding `build_srcs`
          // and `probe_srcs` (which share `next_scan_id` for self-join
          // isolation) because `ON` residuals are tested BEFORE outer-join
          // NULL-padding.
          std::vector<ColumnStatSource> cond_srcs;
          cond_srcs.reserve(build_srcs.size() + probe_srcs.size());
          if (hj.join_type == JoinType::MARK || !hj.output_build_first) {
            cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                             probe_srcs.end());
            cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                             build_srcs.end());
          } else {
            cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                             build_srcs.end());
            cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                             probe_srcs.end());
          }
          total_sel *= EstimateSelectivity(hj.residual_condition.get(),
                                           cond_srcs, sel_cfg);
        }

        out_rows = EstimatePhysicalJoinRowsFromSelectivity(
            hj.join_type, b_est.rows, p_est.rows, total_sel,
            /*semi_uses_right=*/!hj.output_build_first);
        if (build_width <= 0.0) {
          build_width = EstimateSchemaRowWidthBytes(build.schema, build_srcs);
        }
        if (probe_width <= 0.0) {
          probe_width = EstimateSchemaRowWidthBytes(probe.schema, probe_srcs);
        }
      }

      JoinCostContext join_ctx;
      join_ctx.catalog = catalog;
      join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
      join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
      join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
      join_ctx.left_width_bytes = build_width;
      join_ctx.right_width_bytes = probe_width;
      const bool unsafe_hj_expr = HasUnsafePhysicalHashJoinExpr(hj);
      join_ctx.left_parallel_eligible =
          !unsafe_hj_expr && PhysicalSubtreeHasParallelSource(build, &ctx);
      join_ctx.right_parallel_eligible =
          !unsafe_hj_expr && PhysicalSubtreeHasParallelSource(probe, &ctx);
      join_ctx.forced_semi_anti_build_is_outer = hj.output_build_first;
      return EstimateHashJoinStepCost(hj.join_type, b_est, p_est, out_rows,
                                      params, &join_ctx,
                                      /*forced_left_is_build=*/true);
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() < 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& left = *mj.children[0];
      const PhysicalPlanNode& right = *mj.children[1];
      const CostEstimate l_est{left.estimated_rows, left.estimated_cost,
                               left.estimated_startup_cost};
      const CostEstimate r_est{right.estimated_rows, right.estimated_cost,
                               right.estimated_startup_cost};

      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        uint64_t next_scan_id = 0;
        auto left_srcs = ResolvePhysicalColumnSourcesImpl(
            left, catalog, ctx.physical_cte_stats, &next_scan_id);
        auto right_srcs = ResolvePhysicalColumnSourcesImpl(
            right, catalog, ctx.physical_cte_stats, &next_scan_id);

        double total_sel = EstimatePhysicalEquiKeysSelectivity(
            mj.left_keys, mj.right_keys, /*null_safe_keys=*/nullptr, left_srcs,
            right_srcs, l_est.rows, r_est.rows, catalog, ctx.snapshot_read_ts);

        if (mj.residual_condition != nullptr) {
          std::vector<ColumnStatSource> cond_srcs;
          cond_srcs.reserve(left_srcs.size() + right_srcs.size());
          cond_srcs.insert(cond_srcs.end(), left_srcs.begin(), left_srcs.end());
          cond_srcs.insert(cond_srcs.end(), right_srcs.begin(),
                           right_srcs.end());
          total_sel *= EstimateSelectivity(mj.residual_condition.get(),
                                           cond_srcs, sel_cfg);
        }

        out_rows = EstimatePhysicalJoinRowsFromSelectivity(
            mj.join_type, l_est.rows, r_est.rows, total_sel,
            /*semi_uses_right=*/false);
      }

      return EstimateMergeJoinCost(l_est, r_est, out_rows, params);
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() < 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& build = *rj.children[0];
      const PhysicalPlanNode& probe = *rj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost,
                               build.estimated_startup_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost,
                               probe.estimated_startup_cost};

      uint64_t next_scan_id = 0;
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          build, catalog, ctx.physical_cte_stats, &next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          probe, catalog, ctx.physical_cte_stats, &next_scan_id);

      // Equi-key selectivity is always needed for per-group binary-search
      // fan-in sizing inside `EstimateRangeJoinCost`.
      const double equi_sel = EstimatePhysicalEquiKeysSelectivity(
          rj.build_equi_keys, rj.probe_equi_keys, /*null_safe_keys=*/nullptr,
          build_srcs, probe_srcs, b_est.rows, p_est.rows, catalog,
          ctx.snapshot_read_ts);

      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        const double range_sel =
            (rj.mode == RangeJoinMode::INTERVAL) ? 0.09 : 0.33;
        double total_sel = equi_sel * range_sel;

        if (rj.residual_condition != nullptr) {
          std::vector<ColumnStatSource> cond_srcs;
          cond_srcs.reserve(build_srcs.size() + probe_srcs.size());
          if (rj.output_build_first) {
            cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                             build_srcs.end());
            cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                             probe_srcs.end());
          } else {
            cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                             probe_srcs.end());
            cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                             build_srcs.end());
          }
          total_sel *= EstimateSelectivity(rj.residual_condition.get(),
                                           cond_srcs, sel_cfg);
        }

        out_rows = EstimatePhysicalJoinRowsFromSelectivity(
            rj.join_type, b_est.rows, p_est.rows, total_sel,
            /*semi_uses_right=*/true);
      }

      const double build_w =
          (build.estimated_row_width_bytes > 0.0)
              ? build.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(build.schema, build_srcs);
      const double probe_w =
          (probe.estimated_row_width_bytes > 0.0)
              ? probe.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(probe.schema, probe_srcs);
      const bool build_outer =
          (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL);
      const bool probe_par_cand = !HasUnsafePhysicalRangeJoinExpr(rj) &&
                                  PhysicalSubtreeHasParallelSource(probe, &ctx);

      return EstimateRangeJoinCost(
          build_outer, rj.mode, b_est, p_est, out_rows, equi_sel, params,
          build_w, probe_w, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, probe_par_cand);
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      if (sj.children.size() < 2 || sj.children[0] == nullptr ||
          sj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& build = *sj.children[0];
      const PhysicalPlanNode& probe = *sj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost,
                               build.estimated_startup_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost,
                               probe.estimated_startup_cost};

      uint64_t next_scan_id = 0;
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          build, catalog, ctx.physical_cte_stats, &next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          probe, catalog, ctx.physical_cte_stats, &next_scan_id);

      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        double total_sel =
            (sj.pred_kind == SpatialPredKind::EQUALS)
                ? 0.005
                : ((sj.pred_kind == SpatialPredKind::BBOX_OVERLAPS ||
                    sj.pred_kind == SpatialPredKind::INTERSECTS ||
                    sj.pred_kind == SpatialPredKind::DWITHIN ||
                    sj.pred_kind == SpatialPredKind::DWITHIN_SPHERE)
                       ? 0.05
                       : 0.02);
        if (sj.residual_condition != nullptr) {
          std::vector<ColumnStatSource> cond_srcs;
          cond_srcs.reserve(build_srcs.size() + probe_srcs.size());
          if (sj.output_build_first) {
            cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                             build_srcs.end());
            cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                             probe_srcs.end());
          } else {
            cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                             probe_srcs.end());
            cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                             build_srcs.end());
          }
          total_sel *= EstimateSelectivity(sj.residual_condition.get(),
                                           cond_srcs, sel_cfg);
        }
        out_rows = EstimatePhysicalJoinRowsFromSelectivity(
            sj.join_type, b_est.rows, p_est.rows, total_sel,
            /*semi_uses_right=*/true);
      }

      const double build_w =
          (build.estimated_row_width_bytes > 0.0)
              ? build.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(build.schema, build_srcs);
      const double probe_w =
          (probe.estimated_row_width_bytes > 0.0)
              ? probe.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(probe.schema, probe_srcs);
      const bool build_outer =
          (sj.join_type == JoinType::LEFT || sj.join_type == JoinType::FULL);
      const bool probe_par_cand = !HasUnsafePhysicalSpatialJoinExpr(sj) &&
                                  PhysicalSubtreeHasParallelSource(probe, &ctx);

      return EstimateSpatialJoinCost(
          build_outer, sj.pred_kind, b_est, p_est, out_rows, params, build_w,
          probe_w, ctx.config.work_mem_bytes, ctx.config.max_parallel_workers,
          probe_par_cand);
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      if (aj.children.size() < 2 || aj.children[0] == nullptr ||
          aj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate l_est{aj.children[0]->estimated_rows,
                               aj.children[0]->estimated_cost,
                               aj.children[0]->estimated_startup_cost};
      const CostEstimate r_est{aj.children[1]->estimated_rows,
                               aj.children[1]->estimated_cost,
                               aj.children[1]->estimated_startup_cost};
      const double out_rows =
          (logical_props != nullptr)
              ? logical_props->estimated_rows
              : ((aj.join_type == JoinType::LEFT)
                     ? std::max(0.0, l_est.rows)
                     : ((r_est.rows > 0.0) ? std::max(0.0, l_est.rows) : 0.0));
      return EstimateMergeJoinCost(l_est, r_est, out_rows, params);
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate l_est{nlj.children[0]->estimated_rows,
                               nlj.children[0]->estimated_cost,
                               nlj.children[0]->estimated_startup_cost};
      const CostEstimate r_est{nlj.children[1]->estimated_rows,
                               nlj.children[1]->estimated_cost,
                               nlj.children[1]->estimated_startup_cost};
      if (logical_props != nullptr) {
        const double l_rows = std::max(0.0, l_est.rows);
        const double r_rows = std::max(0.0, r_est.rows);
        const double step_cost =
            l_est.cost + r_est.cost + l_rows * r_rows * params.nlj_pair_cost;
        const bool right_outer = (nlj.join_type == JoinType::RIGHT ||
                                  nlj.join_type == JoinType::FULL);
        const double startup_cost =
            right_outer ? step_cost : (r_est.cost + l_est.startup_cost);
        return CostEstimate{logical_props->estimated_rows, step_cost,
                            std::min(startup_cost, step_cost)};
      }
      uint64_t next_scan_id = 0;
      auto combined = ResolvePhysicalColumnSourcesImpl(
          *nlj.children[0], catalog, ctx.physical_cte_stats, &next_scan_id);
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(
          *nlj.children[1], catalog, ctx.physical_cte_stats, &next_scan_id);
      combined.insert(combined.end(), r_srcs.begin(), r_srcs.end());
      JoinCostContext join_ctx;
      join_ctx.catalog = catalog;
      join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
      join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
      join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
      return EstimateJoinStep(nlj.join_type, l_est, r_est, nlj.condition.get(),
                              combined, /*is_hash_join=*/false, params, sel_cfg,
                              &join_ctx);
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double l_rows = std::max(0.0, dj.children[0]->estimated_rows);
      const double r_rows = std::max(0.0, dj.children[1]->estimated_rows);
      double out_rows = l_rows;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else if (dj.join_type == JoinType::INNER) {
        out_rows = l_rows * std::max(1.0, r_rows);
      } else if (dj.join_type == JoinType::LEFT) {
        out_rows = std::max(l_rows, l_rows * r_rows);
      } else if (dj.join_type == JoinType::SEMI ||
                 dj.join_type == JoinType::ANTI) {
        out_rows = l_rows * 0.5;
      }
      const double cost =
          dj.children[0]->estimated_cost +
          l_rows * std::max(1.0, dj.children[1]->estimated_cost);
      return CostEstimate{out_rows, cost,
                          dj.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != PhysicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0, 0.0};
      }

      const CostEstimate outer_est{inlj.children[0]->estimated_rows,
                                   inlj.children[0]->estimated_cost,
                                   inlj.children[0]->estimated_startup_cost};
      const auto& inner_scan =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows = EstimateInljPerProbeRows(
          *inner_scan.table, inner_scan.spec, catalog, sel_cfg);
      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        double residual_sel = 1.0;
        if (inlj.inner_residual_filter != nullptr) {
          const auto inner_srcs = ResolvePhysicalColumnSourcesRoot(
              inner_scan, catalog, ctx.physical_cte_stats);
          residual_sel *= EstimateSelectivity(inlj.inner_residual_filter.get(),
                                              inner_srcs, sel_cfg);
        }
        if (inlj.residual_condition != nullptr) {
          uint64_t next_scan_id = 0;
          auto combined = ResolvePhysicalColumnSourcesImpl(
              *inlj.children[0], catalog, ctx.physical_cte_stats,
              &next_scan_id);
          auto inner_srcs = ResolvePhysicalColumnSourcesImpl(
              inner_scan, catalog, ctx.physical_cte_stats, &next_scan_id);
          combined.insert(combined.end(), inner_srcs.begin(), inner_srcs.end());
          residual_sel *= EstimateSelectivity(inlj.residual_condition.get(),
                                              combined, sel_cfg);
        }

        const double matched_rows = outer_est.rows * per_probe_rows *
                                    std::clamp(residual_sel, 0.0, 1.0);
        out_rows = matched_rows;
        if (inlj.join_type == JoinType::LEFT) {
          out_rows = std::max(outer_est.rows, matched_rows);
        } else if (inlj.join_type == JoinType::SEMI) {
          out_rows = std::min(outer_est.rows, std::max(0.0, matched_rows));
        } else if (inlj.join_type == JoinType::ANTI) {
          out_rows = std::max(
              0.0, outer_est.rows -
                       std::min(outer_est.rows, std::max(0.0, matched_rows)));
        }
      }

      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const auto inner_tbl_stats =
          LookupTableStats(inner_scan.table.get(), catalog);
      const double inner_table_width =
          EstimateTableRowWidthBytes(*inner_scan.table, inner_tbl_stats);
      const double inner_index_width = EstimateIndexKeyWidthBytes(
          *inner_scan.table, inner_scan.spec, inner_tbl_stats);
      const bool is_bka_point_lookup =
          IsInljBkaPointLookup(*inner_scan.table, inner_scan.spec);
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          out_rows, has_residual, params, inner_table_width, inner_index_width,
          is_bka_point_lookup);
      return CostEstimate{out_rows, cost, outer_est.startup_cost};
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 1.0};
      }
      const PhysicalPlanNode& ch = *agg.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();
      const auto ch_srcs =
          ResolvePhysicalColumnSourcesRoot(ch, catalog, ctx.physical_cte_stats);
      const double child_width =
          (ch.estimated_row_width_bytes > 0.0)
              ? ch.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(ch.schema, ch_srcs);
      const auto agg_srcs = ProjectHashAggColumnSources(agg, ch_srcs);
      const double out_width =
          EstimateSchemaRowWidthBytes(agg.schema, agg_srcs);
      const bool has_distinct_agg = AggListHasDistinct(agg.aggregates);
      const bool child_par = !HasUnsafeAggExpr(agg.group_by, agg.aggregates) &&
                             PhysicalSubtreeHasParallelSource(ch, &ctx);

      if (logical_props != nullptr) {
        return EstimateHashAggCost(
            ch_est, logical_props->estimated_rows, set_count, has_distinct_agg,
            out_width, child_width, ctx.config.work_mem_bytes,
            ctx.config.max_parallel_workers, child_par, params);
      }

      if (agg.group_by.empty()) {
        return EstimateHashAggCost(
            ch_est, static_cast<double>(set_count), set_count, has_distinct_agg,
            out_width, child_width, ctx.config.work_mem_bytes,
            ctx.config.max_parallel_workers, child_par, params);
      }

      auto estimate_set_ndv = [&](const std::vector<size_t>& indices) {
        std::vector<const PhysicalExpr*> active_exprs;
        active_exprs.reserve(indices.size());
        for (size_t idx : indices) {
          if (idx < agg.group_by.size()) {
            active_exprs.push_back(agg.group_by[idx].get());
          } else {
            active_exprs.push_back(nullptr);
          }
        }
        return EstimateMultiColDistinctRowsPhysical(
            active_exprs, ch_srcs, ch.estimated_rows,
            sel_cfg.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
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
      return EstimateHashAggCost(
          ch_est, std::max(1.0, out_rows), set_count, has_distinct_agg,
          out_width, child_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par, params);
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 0.0};
      }
      const PhysicalPlanNode& ch = *agg.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      if (logical_props != nullptr) {
        return EstimateStreamAggCost(ch_est, logical_props->estimated_rows,
                                     params);
      }
      if (agg.group_by.empty()) {
        return EstimateStreamAggCost(ch_est, 1.0, params);
      }

      const auto ch_srcs =
          ResolvePhysicalColumnSourcesRoot(ch, catalog, ctx.physical_cte_stats);
      std::vector<const PhysicalExpr*> active_exprs;
      active_exprs.reserve(agg.group_by.size());
      for (const auto& gb : agg.group_by) {
        active_exprs.push_back(gb.get());
      }
      const double out_rows = EstimateMultiColDistinctRowsPhysical(
          active_exprs, ch_srcs, ch.estimated_rows,
          sel_cfg.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
      return EstimateStreamAggCost(ch_est, std::max(1.0, out_rows), params);
    }

    case PhysicalPlanKind::SORT: {
      const auto& sort = static_cast<const PhysicalSortNode&>(node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *sort.children[0];
      const double sort_width = EstimatePhysicalOutputWidth(ch, ctx);
      const bool child_par =
          !HasUnsafeOrderExpr(sort.order_by, nullptr, nullptr) &&
          PhysicalSubtreeHasParallelSource(ch, &ctx);
      CostEstimate est =
          EstimateSortCost(CostEstimate{ch.estimated_rows, ch.estimated_cost,
                                        ch.estimated_startup_cost},
                           params, sort_width, ctx.config.work_mem_bytes,
                           ctx.config.max_parallel_workers, child_par);
      double key_dist_cost = 0.0;
      for (const auto& ob : sort.order_by) {
        key_dist_cost += EstimateExprVectorDistCost(ob.expr.get(), params);
      }
      if (key_dist_cost > 0.0) {
        const double extra = ch.estimated_rows * key_dist_cost;
        est.cost += extra;
        est.startup_cost += extra;
      }
      if (logical_props != nullptr) {
        est.rows = logical_props->estimated_rows;
      }
      return est;
    }

    case PhysicalPlanKind::TOP_N: {
      const auto& topn = static_cast<const PhysicalTopNNode&>(node);
      if (topn.children.empty() || topn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *topn.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      double key_dist_cost = 0.0;
      for (const auto& ob : topn.order_by) {
        key_dist_cost += EstimateExprVectorDistCost(ob.expr.get(), params);
      }
      const double extra_dist_cost = ch.estimated_rows * key_dist_cost;
      const double topn_width = EstimatePhysicalOutputWidth(ch, ctx);
      const bool child_par =
          !HasUnsafeOrderExpr(topn.order_by, topn.limit.get(),
                              topn.offset.get()) &&
          PhysicalSubtreeHasParallelSource(ch, &ctx);

      const auto const_limit = ExtractConstLimitValue(topn.limit.get());
      const auto const_offset = (topn.offset == nullptr)
                                    ? std::optional<int64_t>{0}
                                    : ExtractConstLimitValue(topn.offset.get());

      if (const_limit.has_value() && const_offset.has_value()) {
        if (*const_limit == 0) {
          return CostEstimate{0.0, 0.0, 0.0};
        }
        const double fetch_k = static_cast<double>(*const_offset) +
                               static_cast<double>(*const_limit);
        const CostEstimate heap_est = EstimateTopNHeapCost(
            ch_est, fetch_k, params, topn_width, ctx.config.work_mem_bytes,
            ctx.config.max_parallel_workers, child_par);
        const double out_rows =
            (logical_props != nullptr)
                ? logical_props->estimated_rows
                : std::min(static_cast<double>(*const_limit),
                           std::max(0.0, ch_est.rows - static_cast<double>(
                                                           *const_offset)));
        return CostEstimate{out_rows, heap_est.cost + extra_dist_cost,
                            heap_est.startup_cost + extra_dist_cost};
      }

      // Dynamic `LIMIT` / `OFFSET`: conservatively price as full Sort with
      // clamped row estimate.
      const CostEstimate sort_est = EstimateSortCost(
          ch_est, params, topn_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par);
      const double out_rows =
          (logical_props != nullptr)
              ? logical_props->estimated_rows
              : EstimateLimitRows(ch_est.rows, topn.limit.get(),
                                  topn.offset.get());
      return CostEstimate{out_rows, sort_est.cost + extra_dist_cost,
                          sort_est.startup_cost + extra_dist_cost};
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *lim.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      CostEstimate est =
          EstimateLimitCost(ch_est, lim.limit.get(), lim.offset.get());
      if (logical_props != nullptr) {
        est.rows = logical_props->estimated_rows;
      }

      // Guard against residual filter under-pricing (e.g., Index-Only MIN/MAX
      // `Limit(1)` over a selective residual `Filter` whose estimated rows
      // rounded to `0.0` over a non-empty scan): finding 1 match may scan the
      // entire underlying index rather than stopping at `startup_cost`.
      const bool known_empty =
          (logical_props != nullptr && logical_props->known_empty);
      const auto const_limit = ExtractConstLimitValue(lim.limit.get());
      if (!known_empty && (!const_limit.has_value() || *const_limit > 0) &&
          ch.kind == PhysicalPlanKind::FILTER && ch_est.rows <= 0.0 &&
          !ch.children.empty() && ch.children[0] != nullptr &&
          ch.children[0]->estimated_rows > 0.0) {
        est.cost = ch_est.cost;
        est.startup_cost = std::min(est.startup_cost, est.cost);
      }

      return est;
    }

    case PhysicalPlanKind::DISTINCT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      const bool child_par = PhysicalSubtreeHasParallelSource(ch, &ctx);
      double dist_width = ch.estimated_row_width_bytes;
      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
        if (dist_width <= 0.0) {
          dist_width = EstimatePhysicalOutputWidth(ch, ctx);
        }
      } else {
        const auto ch_srcs = ResolvePhysicalColumnSourcesRoot(
            ch, catalog, ctx.physical_cte_stats);
        if (dist_width <= 0.0) {
          dist_width = EstimateSchemaRowWidthBytes(ch.schema, ch_srcs);
        }
        out_rows = ch.estimated_rows * 0.7;
        if (sel_cfg.enable_extended_stats && ch.estimated_rows > 0.0) {
          if (const auto ext_rows = EstimateDistinctNodeRowsPhysical(
                  ch_srcs, ch.estimated_rows, sel_cfg.enable_extended_stats);
              ext_rows.has_value()) {
            out_rows = *ext_rows;
          }
        }
      }
      return EstimateDistinctCost(
          ch_est, out_rows, dist_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par, params);
    }

    case PhysicalPlanKind::SORTED_DISTINCT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      double out_rows = 0.0;
      if (logical_props != nullptr) {
        out_rows = logical_props->estimated_rows;
      } else {
        const auto ch_srcs = ResolvePhysicalColumnSourcesRoot(
            ch, catalog, ctx.physical_cte_stats);
        out_rows = ch.estimated_rows * 0.7;
        if (sel_cfg.enable_extended_stats && ch.estimated_rows > 0.0) {
          if (const auto ext_rows = EstimateDistinctNodeRowsPhysical(
                  ch_srcs, ch.estimated_rows, sel_cfg.enable_extended_stats);
              ext_rows.has_value()) {
            out_rows = *ext_rows;
          }
        }
      }
      return EstimateSortedDistinctCost(ch_est, out_rows, params);
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.25,
                          ch.estimated_startup_cost};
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

std::vector<ColumnStatSource> CostModel::ResolvePhysicalColumnSources(
    const PhysicalPlanNode& node, const OptimizerContext& ctx) {
  return ResolvePhysicalColumnSourcesRoot(node, ctx.catalog,
                                          ctx.physical_cte_stats);
}

bool CostModel::PhysicalSubtreeHasParallelSource(const PhysicalPlanNode& node,
                                                 const OptimizerContext* ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      if (scan.preserve_order) {
        return false;
      }
      if (scan.max_batch_rows > 0 && scan.max_batch_rows <= 16 &&
          scan.rf_probes.empty()) {
        return false;
      }
      return true;
    }
    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      return !scan.preserve_order && scan.max_batch_rows == 0 &&
             (!scan.spec.AllPointLookups() ||
              scan.spec.ranges.size() >= kMinParallelIndexPointKeys);
    }
    case PhysicalPlanKind::CTE_SCAN:
      return true;

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (node.children.size() < 2 || node.children[1] == nullptr) {
        return false;
      }
      return PhysicalSubtreeHasParallelSource(*node.children[1], ctx);
    }

    case PhysicalPlanKind::FILTER: {
      const auto& f = static_cast<const PhysicalFilterNode&>(node);
      if (HasUnsafeParallelExpr(f.predicate.get()) || f.children.empty() ||
          f.children[0] == nullptr) {
        return false;
      }
      return PhysicalSubtreeHasParallelSource(*f.children[0], ctx);
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const PhysicalProjectionNode&>(node);
      if (p.children.empty() || p.children[0] == nullptr) {
        return false;
      }
      for (const auto& e : p.expressions) {
        if (HasUnsafeParallelExpr(e.get())) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*p.children[0], ctx);
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return false;
      }
      const bool build_drains_on_coordinator =
          (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL ||
           ((hj.join_type == JoinType::SEMI ||
             hj.join_type == JoinType::ANTI) &&
            hj.output_build_first));
      if (build_drains_on_coordinator || HasUnsafePhysicalHashJoinExpr(hj)) {
        return false;
      }
      if (ctx != nullptr && ctx->config.work_mem_bytes > 0) {
        constexpr double kHashJoinBuildOverheadBytes = 48.0;
        const double build_w =
            EstimatePhysicalOutputWidth(*hj.children[0], *ctx);
        const double build_mem = std::max(0.0, hj.children[0]->estimated_rows) *
                                 (build_w + kHashJoinBuildOverheadBytes);
        if (build_mem > static_cast<double>(ctx->config.work_mem_bytes)) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*hj.children[1], ctx);
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() < 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return false;
      }
      const bool build_outer =
          (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL);
      if (build_outer || HasUnsafePhysicalRangeJoinExpr(rj)) {
        return false;
      }
      if (ctx != nullptr && ctx->config.work_mem_bytes > 0) {
        const double overhead =
            (rj.mode == RangeJoinMode::INTERVAL) ? 24.0 : 8.0;
        const double build_w =
            EstimatePhysicalOutputWidth(*rj.children[0], *ctx);
        const double build_mem = std::max(0.0, rj.children[0]->estimated_rows) *
                                 (build_w + overhead);
        if (build_mem > static_cast<double>(ctx->config.work_mem_bytes) * 0.5) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*rj.children[1], ctx);
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      if (sj.children.size() < 2 || sj.children[0] == nullptr ||
          sj.children[1] == nullptr) {
        return false;
      }
      const bool build_outer =
          (sj.join_type == JoinType::LEFT || sj.join_type == JoinType::FULL);
      if (build_outer || HasUnsafePhysicalSpatialJoinExpr(sj)) {
        return false;
      }
      if (ctx != nullptr && ctx->config.work_mem_bytes > 0) {
        constexpr double kSpatialJoinBuildOverheadBytes = 96.0;
        const double eff_wm = static_cast<double>(
            std::max<uint64_t>(kMinWorkMemBytes, ctx->config.work_mem_bytes));
        const double block_budget = std::max<double>(
            static_cast<double>(kMinWorkMemBytes / 4), eff_wm / 4.0);
        const double build_w =
            EstimatePhysicalOutputWidth(*sj.children[0], *ctx);
        const double build_mem = std::max(0.0, sj.children[0]->estimated_rows) *
                                 (build_w + kSpatialJoinBuildOverheadBytes);
        if (build_mem > block_budget * 1.5) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*sj.children[1], ctx);
    }

    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::MULTI_INDEX_SCAN:
    case PhysicalPlanKind::VECTOR_INDEX_SCAN:
    case PhysicalPlanKind::BM25_INDEX_SCAN:
    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN:
    case PhysicalPlanKind::GIN_INDEX_SCAN:
    case PhysicalPlanKind::SPATIAL_INDEX_SCAN:
    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::JSON_TABLE:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::GAPFILL:
    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::PARTITION_APPEND:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::ASOF_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::STREAM_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return false;
  }
  return false;
}

}  // namespace rocksql
