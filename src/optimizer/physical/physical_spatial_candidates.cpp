// =============================================================================
// optimizer/physical/physical_spatial_candidates.cpp — GiST Spatial Candidates
// =============================================================================
//
// Builds costed `PhysicalSpatialIndexScanNode` candidates for:
//   1. `PREDICATE_FILTER` (`TryBuildSpatialFilterCandidate`):
//      Matches all 12 spatial predicates (`&&`/`st_bbox_overlaps`,
//      `st_intersects`, `st_contains`, `st_within`, `st_covers`,
//      `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`,
//      `st_dwithin`, `st_dwithinsphere`) with argument symmetry/flip
//      normalization, multi-conjunct `AND` narrowing, bounded `OR` DNF
//      branches (`<= kMaxSpatialDnfBranches = 16`), pure-`&&` zero-column
//      `COUNT(*)` shrinking (`index_path_exact_bbox_only`), and lossless full
//      `residual_filter` preservation.
//   2. `KNN_TOPK` (`TryBuildSpatialKnnCandidate`):
//      Matches `ORDER BY (<-> | st_distance | st_distancesphere)(col, q) ASC
//      LIMIT K [OFFSET O]`, absorbs conjunctive spatial window predicates into
//      `knn_window_atoms`, tracks `col_is_not_null` and
//      `filter_excludes_empty` (rejecting dynamic/EMPTY `ST_Equals` under
//      `NULLS FIRST`), and supports direct `emit_distance_col` output reuse.
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/index_am.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;
using ::rocksql::LowerBoundExprToPhysical;

struct SpatialPredSpec {
  std::string_view func_name;
  size_t arity = 2;
  SpatialPredKind fwd_kind = SpatialPredKind::BBOX_OVERLAPS;
  SpatialPredKind rev_kind = SpatialPredKind::BBOX_OVERLAPS;
};

constexpr std::array<SpatialPredSpec, 12> kSpatialPredTable = {{
    {"st_bbox_overlaps", 2, SpatialPredKind::BBOX_OVERLAPS,
     SpatialPredKind::BBOX_OVERLAPS},
    {"st_intersects", 2, SpatialPredKind::INTERSECTS,
     SpatialPredKind::INTERSECTS},
    {"st_contains", 2, SpatialPredKind::CONTAINS, SpatialPredKind::WITHIN},
    {"st_within", 2, SpatialPredKind::WITHIN, SpatialPredKind::CONTAINS},
    {"st_covers", 2, SpatialPredKind::COVERS, SpatialPredKind::COVERED_BY},
    {"st_coveredby", 2, SpatialPredKind::COVERED_BY, SpatialPredKind::COVERS},
    {"st_touches", 2, SpatialPredKind::TOUCHES, SpatialPredKind::TOUCHES},
    {"st_crosses", 2, SpatialPredKind::CROSSES, SpatialPredKind::CROSSES},
    {"st_overlaps", 2, SpatialPredKind::OVERLAPS, SpatialPredKind::OVERLAPS},
    {"st_equals", 2, SpatialPredKind::EQUALS, SpatialPredKind::EQUALS},
    {"st_dwithin", 3, SpatialPredKind::DWITHIN, SpatialPredKind::DWITHIN},
    {"st_dwithinsphere", 3, SpatialPredKind::DWITHIN_SPHERE,
     SpatialPredKind::DWITHIN_SPHERE},
}};

[[nodiscard]] const SpatialPredSpec* LookupSpatialPredSpec(
    std::string_view func_name) noexcept {
  for (const SpatialPredSpec& spec : kSpatialPredTable) {
    if (spec.func_name == func_name) {
      return &spec;
    }
  }
  return nullptr;
}

void CollectAndConjuncts(const BoundExpr* expr,
                         std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        CollectAndConjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

void CollectOrDisjuncts(const BoundExpr* expr,
                        std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        CollectOrDisjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Unwraps identity or widening unconstrained `GEOMETRY` casts (`GEOMETRY(T, S)`
// -> `GEOMETRY` or identical typmod) while refusing narrowing typmod casts
// that enforce subtype/SRID validation at runtime.
[[nodiscard]] const BoundExpr* StripIdentityGeometryCast(
    const BoundExpr* e) noexcept {
  while (e != nullptr && e->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*e);
    if (cast.arg != nullptr && cast.arg->return_type.id == TypeId::GEOMETRY &&
        cast.return_type.id == TypeId::GEOMETRY &&
        (cast.return_type == cast.arg->return_type ||
         (cast.return_type.GeomSubtype() == GeometrySubtype::ANY &&
          cast.return_type.GeomSrid() == 0))) {
      e = cast.arg.get();
    } else {
      break;
    }
  }
  return e;
}

[[nodiscard]] std::optional<std::pair<uint32_t, ColumnBinding>>
TryMatchLocalGeomColRef(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col) noexcept {
  const BoundExpr* stripped = StripIdentityGeometryCast(expr);
  if (stripped == nullptr || stripped->kind != BoundExprKind::COLUMN_REF ||
      stripped->return_type.id != TypeId::GEOMETRY) {
    return std::nullopt;
  }
  const auto& ref = static_cast<const BoundColumnRefExpr&>(*stripped);
  const auto it = get_binding_to_col.find(ref.binding);
  if (it == get_binding_to_col.end()) {
    return std::nullopt;
  }
  return std::make_pair(it->second, ref.binding);
}

[[nodiscard]] bool IsScanInvariantGeomQuery(const BoundExpr* expr) noexcept {
  return expr != nullptr && expr->return_type.id == TypeId::GEOMETRY &&
         !BoundExprHasLocalColumnRef(*expr) &&
         !BoundExprHasVolatileOrSubquery(*expr);
}

struct MatchedSpatialAtom {
  uint32_t col_idx = 0;
  ColumnBinding col_binding;
  SpatialPredKind kind = SpatialPredKind::BBOX_OVERLAPS;
  const BoundExpr* orig_expr = nullptr;
  const BoundExpr* query_geom_expr = nullptr;
  const BoundExpr* radius_expr = nullptr;
};

[[nodiscard]] std::optional<MatchedSpatialAtom> MatchSingleSpatialPred(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::SCALAR_FUNC) {
    return std::nullopt;
  }
  const auto& fn = static_cast<const BoundScalarFuncExpr&>(*expr);
  if (fn.func == nullptr) {
    return std::nullopt;
  }

  const SpatialPredSpec* spec = LookupSpatialPredSpec(fn.func->name);
  if (spec == nullptr || fn.args.size() != spec->arity) {
    return std::nullopt;
  }
  for (const auto& arg : fn.args) {
    if (arg == nullptr) {
      return std::nullopt;
    }
  }

  const BoundExpr* radius_expr = nullptr;
  if (spec->arity == 3u) {
    radius_expr = fn.args[2].get();
    if (BoundExprHasLocalColumnRef(*radius_expr) ||
        BoundExprHasVolatileOrSubquery(*radius_expr)) {
      return std::nullopt;
    }
  }

  const BoundExpr* arg0 = fn.args[0].get();
  const BoundExpr* arg1 = fn.args[1].get();

  if (const auto m0 = TryMatchLocalGeomColRef(arg0, get_binding_to_col);
      m0.has_value() && IsScanInvariantGeomQuery(arg1)) {
    return MatchedSpatialAtom{
        .col_idx = m0->first,
        .col_binding = m0->second,
        .kind = spec->fwd_kind,
        .orig_expr = expr,
        .query_geom_expr = arg1,
        .radius_expr = radius_expr,
    };
  }

  if (const auto m1 = TryMatchLocalGeomColRef(arg1, get_binding_to_col);
      m1.has_value() && IsScanInvariantGeomQuery(arg0)) {
    return MatchedSpatialAtom{
        .col_idx = m1->first,
        .col_binding = m1->second,
        .kind = spec->rev_kind,
        .orig_expr = expr,
        .query_geom_expr = arg0,
        .radius_expr = radius_expr,
    };
  }

  return std::nullopt;
}

// Returns true iff `atom` provably rejects `EMPTY` geometry column values.
// Only `ST_Equals` can return TRUE on an `EMPTY` row (when the query is also
// `EMPTY`), so `EQUALS` is safe ONLY when its query operand is a statically
// non-NULL, non-`EMPTY` constant `GEOMETRY`.
[[nodiscard]] bool AtomExcludesEmpty(const MatchedSpatialAtom& atom) noexcept {
  if (atom.kind != SpatialPredKind::EQUALS) {
    return true;
  }
  if (atom.query_geom_expr == nullptr ||
      atom.query_geom_expr->kind != BoundExprKind::CONSTANT) {
    return false;
  }
  const Value& val =
      static_cast<const BoundConstantExpr&>(*atom.query_geom_expr).value;
  if (val.IsNull() || val.Type().id != TypeId::GEOMETRY) {
    return false;
  }
  auto hdr_res = geometry_codec::ReadHeader(val.GetGeometryBytes());
  return hdr_res.ok() && !hdr_res.value().is_empty();
}

// Returns the lowest-`index_id` MVCC-visible GiST spatial index on `col_idx`
// (or `nullptr` if none exists).
[[nodiscard]] const IndexCatalogEntry* FindMatchingSpatialIndex(
    const TableCatalogEntry& table, uint32_t col_idx,
    uint64_t snapshot_read_ts) noexcept {
  if (col_idx >= table.columns.size() ||
      table.columns[col_idx].type.id != TypeId::GEOMETRY) {
    return nullptr;
  }
  const IndexCatalogEntry* chosen = nullptr;
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsGist() || idx.SpecAs<SpatialIndexSpec>() == nullptr ||
        idx.HasPredicate() || idx.key_columns.size() != 1u ||
        idx.key_columns[0].is_expression ||
        idx.key_columns[0].col_idx != col_idx ||
        idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }
    if (chosen == nullptr || idx.index_id < chosen->index_id) {
      chosen = &idx;
    }
  }
  return chosen;
}

// Attempts to match one top-level `AND`-conjunct as a bounded `OR`-of-`AND`s
// targeting `target_col_idx`. Sets `*out_exact_bbox_only` to `true` iff every
// arm had zero unpushed sub-conjuncts and every pushed atom was
// `SpatialPredKind::BBOX_OVERLAPS`, and sets `*out_has_stripped_subconj` when
// any non-spatial or other-column sub-conjunct was skipped inside an arm.
[[nodiscard]] bool MatchSpatialConjunctDnfForCol(
    const BoundExpr* conjunct, uint32_t target_col_idx,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    std::vector<std::vector<MatchedSpatialAtom>>* out_dnf,
    bool* out_exact_bbox_only, bool* out_has_stripped_subconj) {
  out_dnf->clear();
  *out_exact_bbox_only = true;
  *out_has_stripped_subconj = false;

  std::vector<const BoundExpr*> or_arms;
  CollectOrDisjuncts(conjunct, &or_arms);
  if (or_arms.empty() || or_arms.size() > kMaxSpatialDnfBranches) {
    *out_exact_bbox_only = false;
    return false;
  }

  out_dnf->reserve(or_arms.size());
  for (const BoundExpr* arm : or_arms) {
    std::vector<const BoundExpr*> arm_conjs;
    CollectAndConjuncts(arm, &arm_conjs);
    std::vector<MatchedSpatialAtom> branch_atoms;
    for (const BoundExpr* sub : arm_conjs) {
      auto m = MatchSingleSpatialPred(sub, get_binding_to_col);
      if (!m.has_value() || m->col_idx != target_col_idx) {
        *out_exact_bbox_only = false;
        *out_has_stripped_subconj = true;
        continue;
      }
      if (m->kind != SpatialPredKind::BBOX_OVERLAPS) {
        *out_exact_bbox_only = false;
      }
      branch_atoms.push_back(*m);
    }
    // Every disjunctive arm must contribute at least one spatial atom on
    // `target_col_idx`; otherwise that arm would match arbitrary rows.
    if (branch_atoms.empty()) {
      out_dnf->clear();
      *out_exact_bbox_only = false;
      *out_has_stripped_subconj = false;
      return false;
    }
    out_dnf->push_back(std::move(branch_atoms));
  }

  return !out_dnf->empty();
}

[[nodiscard]] double EstimateSpatialDnfSelectivity(
    const std::vector<std::vector<MatchedSpatialAtom>>& dnf) noexcept {
  if (dnf.empty()) {
    return 0.05;
  }
  auto branch_sel = [](size_t atom_count) noexcept -> double {
    if (atom_count <= 1u) {
      return 0.05;
    }
    const double narrowed =
        0.05 * std::pow(0.5, static_cast<double>(atom_count - 1u));
    return std::clamp(narrowed, 0.01, 0.05);
  };
  if (dnf.size() == 1u) {
    return branch_sel(dnf[0].size());
  }

  double miss_prod = 1.0;
  for (const auto& branch : dnf) {
    miss_prod *= (1.0 - branch_sel(branch.size()));
  }
  return std::clamp(1.0 - miss_prod, 0.01, 0.45);
}

[[nodiscard]] Result<SpatialPredicateAtom> LowerSpatialAtom(
    const MatchedSpatialAtom& atom, const LowerContext& lctx) {
  const SlotMap empty_slots;
  auto q_res =
      LowerBoundExprToPhysical(atom.query_geom_expr, empty_slots, lctx);
  if (!q_res.ok()) {
    return q_res.status();
  }
  std::unique_ptr<PhysicalExpr> phys_radius;
  if (atom.radius_expr != nullptr) {
    auto r_res = LowerBoundExprToPhysical(atom.radius_expr, empty_slots, lctx);
    if (!r_res.ok()) {
      return r_res.status();
    }
    phys_radius = std::move(r_res).value();
  }
  return SpatialPredicateAtom{
      .kind = atom.kind,
      .query_geom_expr = std::move(q_res).value(),
      .radius_expr = std::move(phys_radius),
  };
}

[[nodiscard]] Result<std::unique_ptr<PhysicalExpr>> LowerSinglePredicateForBase(
    const LogicalGet& get, const BoundExpr* pred,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    const SlotMap& base_slots, const LowerContext& lctx) {
  std::unique_ptr<BoundExpr> rewritten;
  if (get.table != nullptr) {
    rewritten = RewriteBm25MatchForTableTokenizers(
        pred, *get.table, get_binding_to_col, lctx.opt_ctx.snapshot_read_ts);
  }
  const BoundExpr* eff_pred = rewritten ? rewritten.get() : pred;
  return LowerBoundExprToPhysical(eff_pred, base_slots, lctx);
}

[[nodiscard]] std::optional<SpatialKnnMetric> MatchSpatialKnnMetric(
    std::string_view func_name) noexcept {
  if (func_name == "st_distance") {
    return SpatialKnnMetric::EUCLIDEAN;
  }
  if (func_name == "st_distancesphere") {
    return SpatialKnnMetric::SPHERICAL;
  }
  return std::nullopt;
}

}  // namespace

// -----------------------------------------------------------------------------
// GiST Spatial Filter Candidate Builder (`LowerGetLeaf` Candidate 2f)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildSpatialFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const LowerContext& lctx,
    bool zero_output_cols) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan ||
      !lctx.opt_ctx.config.toggles.enable_spatial_indexscan ||
      get.table == nullptr || enclosing_filter.predicate == nullptr ||
      get.bindings.size() != get.projected_col_indices.size() ||
      BoundExprHasVolatileOrSubquery(*enclosing_filter.predicate)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Collect distinct indexed `GEOMETRY` columns with MVCC-visible GiST indexes
  // (picking the lowest `index_id` deterministically per column).
  std::vector<std::pair<uint32_t, const IndexCatalogEntry*>> visible_indexes;
  for (uint32_t c = 0; c < static_cast<uint32_t>(get.table->columns.size());
       ++c) {
    if (const IndexCatalogEntry* idx = FindMatchingSpatialIndex(
            *get.table, c, lctx.opt_ctx.snapshot_read_ts)) {
      visible_indexes.emplace_back(c, idx);
    }
  }
  if (visible_indexes.empty()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  SlotMap base_slots;
  get_binding_to_col.reserve(get.bindings.size());
  base_slots.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    get_binding_to_col.emplace(get.bindings[i], get.projected_col_indices[i]);
    base_slots.emplace(get.bindings[i], get.projected_col_indices[i]);
  }

  std::vector<const BoundExpr*> top_conjuncts;
  CollectAndConjuncts(enclosing_filter.predicate.get(), &top_conjuncts);
  if (top_conjuncts.empty()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Lower the complete exact `WHERE` predicate once against full base-table
  // column slots so fallback scans and exact GEOS Refine remain 100% lossless.
  auto full_res_filt = LowerSinglePredicateForBase(
      get, enclosing_filter.predicate.get(), get_binding_to_col, base_slots,
      lctx);
  if (!full_res_filt.ok()) {
    return full_res_filt.status();
  }
  std::unique_ptr<PhysicalExpr> base_residual =
      std::move(full_res_filt).value();

  const LogicalProperties* get_props = LookupLogicalProps(get, lctx);
  const LogicalProperties* filt_props =
      LookupLogicalProps(enclosing_filter, lctx);
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx);

  const std::vector<uint32_t> empty_cols;
  const std::vector<ColumnSchema> empty_schema;

  std::optional<LoweredPlan> best_plan;
  double best_eff_cost = std::numeric_limits<double>::infinity();

  for (const auto& [col_idx, idx] : visible_indexes) {
    struct MatchedTopConj {
      const BoundExpr* orig_conj = nullptr;
      std::vector<std::vector<MatchedSpatialAtom>> raw_dnf;
      bool exact_bbox_only = false;
      bool has_stripped_subconj = false;
    };

    std::vector<MatchedTopConj> matched_conjs;
    std::vector<const BoundExpr*> unpushed_conjuncts;

    for (const BoundExpr* conj : top_conjuncts) {
      std::vector<std::vector<MatchedSpatialAtom>> raw_dnf;
      bool exact_bbox = false;
      bool has_stripped = false;
      if (MatchSpatialConjunctDnfForCol(conj, col_idx, get_binding_to_col,
                                        &raw_dnf, &exact_bbox, &has_stripped)) {
        matched_conjs.push_back(MatchedTopConj{
            .orig_conj = conj,
            .raw_dnf = std::move(raw_dnf),
            .exact_bbox_only = exact_bbox,
            .has_stripped_subconj = has_stripped,
        });
      } else {
        unpushed_conjuncts.push_back(conj);
      }
    }

    if (matched_conjs.empty()) {
      continue;
    }

    // Fold single-branch `AND`-conjuncts first so bounded Cartesian product
    // across `OR`-conjuncts never drops an unconditional `AND` spatial filter.
    std::stable_sort(matched_conjs.begin(), matched_conjs.end(),
                     [](const MatchedTopConj& a, const MatchedTopConj& b) {
                       return a.raw_dnf.size() < b.raw_dnf.size();
                     });

    std::vector<std::vector<MatchedSpatialAtom>> combined_dnf =
        std::move(matched_conjs[0].raw_dnf);
    bool all_pushed_exact_bbox = matched_conjs[0].exact_bbox_only;
    bool any_stripped_subconj = matched_conjs[0].has_stripped_subconj;
    std::vector<const BoundExpr*> pushed_conjuncts;
    pushed_conjuncts.reserve(matched_conjs.size());
    pushed_conjuncts.push_back(matched_conjs[0].orig_conj);

    for (size_t i = 1; i < matched_conjs.size(); ++i) {
      const auto& mc = matched_conjs[i];
      if (combined_dnf.size() <=
          kMaxSpatialDnfBranches / std::max<size_t>(1u, mc.raw_dnf.size())) {
        std::vector<std::vector<MatchedSpatialAtom>> next;
        next.reserve(combined_dnf.size() * mc.raw_dnf.size());
        for (const auto& prev_branch : combined_dnf) {
          for (const auto& rhs_branch : mc.raw_dnf) {
            std::vector<MatchedSpatialAtom> merged;
            merged.reserve(prev_branch.size() + rhs_branch.size());
            merged.insert(merged.end(), prev_branch.begin(), prev_branch.end());
            merged.insert(merged.end(), rhs_branch.begin(), rhs_branch.end());
            next.push_back(std::move(merged));
          }
        }
        combined_dnf = std::move(next);
        all_pushed_exact_bbox = all_pushed_exact_bbox && mc.exact_bbox_only;
        any_stripped_subconj = any_stripped_subconj || mc.has_stripped_subconj;
        pushed_conjuncts.push_back(mc.orig_conj);
      } else {
        unpushed_conjuncts.push_back(mc.orig_conj);
      }
    }

    const bool index_path_exact_bbox_only =
        unpushed_conjuncts.empty() && all_pushed_exact_bbox;
    const bool shrink_zero_cols = zero_output_cols && required_order.Empty() &&
                                  index_path_exact_bbox_only;

    std::vector<std::vector<SpatialPredicateAtom>> phys_dnf;
    phys_dnf.reserve(combined_dnf.size());
    for (const auto& branch : combined_dnf) {
      std::vector<SpatialPredicateAtom> phys_branch;
      phys_branch.reserve(branch.size());
      for (const MatchedSpatialAtom& atom : branch) {
        auto atom_res = LowerSpatialAtom(atom, lctx);
        if (!atom_res.ok()) {
          return atom_res.status();
        }
        phys_branch.push_back(std::move(atom_res).value());
      }
      phys_dnf.push_back(std::move(phys_branch));
    }

    double spatial_sel = EstimateSpatialDnfSelectivity(combined_dnf);
    double extra_stripped_filter_sel = 1.0;
    if (get_props != nullptr && !pushed_conjuncts.empty()) {
      if (!any_stripped_subconj) {
        const double est_sel = CostModel::EstimateLogicalAndConjunctsSelectivity(
            pushed_conjuncts, get_props->column_stats, sel_cfg);
        if (std::isfinite(est_sel)) {
          spatial_sel = std::clamp(est_sel, 1e-4, 1.0);
        }
      } else {
        // When an `OR` arm contained non-spatial or other-column sub-conjuncts
        // skipped by DNF extraction, price `spatial_sel` strictly from the
        // pushed spatial atoms so STR-Tree candidate visits are never
        // underestimated, and push the stripped selectivity remainder into
        // `filter_sel` so output cardinality remains accurate.
        double miss_prod = 1.0;
        bool all_branches_valid = !combined_dnf.empty();
        std::vector<const BoundExpr*> branch_exprs;
        for (const auto& branch : combined_dnf) {
          branch_exprs.clear();
          branch_exprs.reserve(branch.size());
          for (const MatchedSpatialAtom& atom : branch) {
            if (atom.orig_expr == nullptr) {
              all_branches_valid = false;
              break;
            }
            branch_exprs.push_back(atom.orig_expr);
          }
          if (!all_branches_valid) {
            break;
          }
          const double branch_sel =
              CostModel::EstimateLogicalAndConjunctsSelectivity(
                  branch_exprs, get_props->column_stats, sel_cfg);
          if (!std::isfinite(branch_sel)) {
            all_branches_valid = false;
            break;
          }
          miss_prod *= (1.0 - std::clamp(branch_sel, 0.0, 1.0));
        }
        if (all_branches_valid) {
          spatial_sel = std::clamp(1.0 - miss_prod, 1e-4, 1.0);
          const double full_pushed_sel =
              CostModel::EstimateLogicalAndConjunctsSelectivity(
                  pushed_conjuncts, get_props->column_stats, sel_cfg);
          if (std::isfinite(full_pushed_sel)) {
            extra_stripped_filter_sel = std::clamp(
                full_pushed_sel / std::max(spatial_sel, 1e-6), 1e-4, 1.0);
          }
        }
      }
    }
    double filter_sel = extra_stripped_filter_sel;
    if (!unpushed_conjuncts.empty()) {
      if (get_props != nullptr) {
        filter_sel = std::clamp(
            extra_stripped_filter_sel *
                CostModel::EstimateLogicalAndConjunctsSelectivity(
                    unpushed_conjuncts, get_props->column_stats, sel_cfg),
            1e-4, 1.0);
      } else {
        filter_sel = std::clamp(extra_stripped_filter_sel * 0.25, 1e-4, 1.0);
      }
    }

    auto sscan = std::make_unique<PhysicalSpatialIndexScanNode>(
        get.table, *idx, col_idx, SpatialScanMode::PREDICATE_FILTER,
        shrink_zero_cols ? empty_cols : get.projected_col_indices,
        shrink_zero_cols ? empty_schema : get.schema,
        base_residual ? base_residual->Clone() : nullptr, spatial_sel,
        filter_sel);
    sscan->predicate_dnf = std::move(phys_dnf);
    sscan->index_path_exact_bbox_only = index_path_exact_bbox_only;
    AnnotateNodeCost(sscan.get(), lctx, filt_props);

    const double cand_cost = ComputeEffectiveOrderedCost(
        *sscan, /*satisfies_order=*/false, std::nullopt, lctx);
    if (cand_cost < best_eff_cost) {
      best_eff_cost = cand_cost;
      best_plan = LoweredPlan{std::move(sscan), PhysicalProperties{}};
    }
  }

  return best_plan;
}

// -----------------------------------------------------------------------------
// GiST Spatial KNN Top-K Candidate Builder (`LowerLimitNode`)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildSpatialKnnCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset, const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan ||
      !lctx.opt_ctx.config.toggles.enable_spatial_indexscan) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (!const_limit.has_value() || !const_offset.has_value() ||
      *const_limit <= 0 || *const_offset < 0) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (fused_sort.order_by.size() != 1u || fused_sort.order_by[0].is_desc ||
      fused_sort.order_by[0].expr == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (fused_sort.children.size() != 1u || fused_sort.children[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Unwrap optional `LogicalProjection` and optional chain of `LogicalFilter`s
  // down to a single base-table `LogicalGet`.
  const LogicalPlanNode* cur = fused_sort.children[0].get();
  const LogicalProjection* inner_proj = nullptr;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.size() != 1u ||
        inner_proj->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = inner_proj->children[0].get();
  }

  std::vector<const LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* filt = static_cast<const LogicalFilter*>(cur);
    if (filt->children.size() != 1u || filt->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    filters.push_back(filt);
    cur = filt->children[0].get();
  }

  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto* get = static_cast<const LogicalGet*>(cur);
  if (get->table == nullptr ||
      get->bindings.size() != get->projected_col_indices.size()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get->bindings.size());
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    get_binding_to_col.emplace(get->bindings[i], get->projected_col_indices[i]);
  }

  // Resolve primary `ORDER BY` distance expression into `get`'s binding
  // space and verify `st_distance` (`EUCLIDEAN`) or `st_distancesphere`
  // (`SPHERICAL`).
  const BoundExpr* raw_dist_expr =
      ResolveSingleProjRef(fused_sort.order_by[0].expr.get(), inner_proj);
  if (raw_dist_expr == nullptr ||
      raw_dist_expr->kind != BoundExprKind::SCALAR_FUNC) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto& dist_fn = static_cast<const BoundScalarFuncExpr&>(*raw_dist_expr);
  if (dist_fn.func == nullptr || dist_fn.args.size() != 2u ||
      dist_fn.args[0] == nullptr || dist_fn.args[1] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const auto metric_opt = MatchSpatialKnnMetric(dist_fn.func->name);
  if (!metric_opt.has_value()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const SpatialKnnMetric metric = *metric_opt;

  const BoundExpr* arg0 =
      ResolveSingleProjRef(dist_fn.args[0].get(), inner_proj);
  const BoundExpr* arg1 =
      ResolveSingleProjRef(dist_fn.args[1].get(), inner_proj);
  if (arg0 == nullptr || arg1 == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  uint32_t indexed_col_idx = 0;
  ColumnBinding indexed_col_binding;
  const BoundExpr* query_bound_expr = nullptr;

  if (const auto m0 = TryMatchLocalGeomColRef(arg0, get_binding_to_col);
      m0.has_value() && IsScanInvariantGeomQuery(arg1)) {
    indexed_col_idx = m0->first;
    indexed_col_binding = m0->second;
    query_bound_expr = arg1;
  } else if (const auto m1 = TryMatchLocalGeomColRef(arg1, get_binding_to_col);
             m1.has_value() && IsScanInvariantGeomQuery(arg0)) {
    indexed_col_idx = m1->first;
    indexed_col_binding = m1->second;
    query_bound_expr = arg0;
  } else {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Canonical `dist_expr_in_get` always uses `get`-space operands so
  // `BoundExprEquals` matches `final_exprs` even if `fused_sort` referenced a
  // pass-through binding in `inner_proj`.
  std::unique_ptr<BoundExpr> owned_dist_in_get;
  const BoundExpr* dist_expr = raw_dist_expr;
  if (arg0 != dist_fn.args[0].get() || arg1 != dist_fn.args[1].get()) {
    std::vector<std::unique_ptr<BoundExpr>> resolved_args;
    resolved_args.reserve(2);
    resolved_args.push_back(arg0->Clone());
    resolved_args.push_back(arg1->Clone());
    owned_dist_in_get = std::make_unique<BoundScalarFuncExpr>(
        dist_fn.func, dist_fn.return_type, std::move(resolved_args));
    dist_expr = owned_dist_in_get.get();
  }

  const IndexCatalogEntry* chosen_idx = FindMatchingSpatialIndex(
      *get->table, indexed_col_idx, lctx.opt_ctx.snapshot_read_ts);
  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Reject filters containing volatile expressions or subqueries, determine
  // NULL rejection and EMPTY exclusion, and collect conjunctive window clip
  // atoms on `indexed_col_idx`.
  const ColumnDef& geom_col = get->table->columns[indexed_col_idx];
  bool col_is_not_null = !geom_col.nullable;
  bool filter_excludes_empty = false;
  std::vector<MatchedSpatialAtom> matched_window_atoms;
  std::vector<const BoundExpr*> window_conjuncts;
  std::vector<const BoundExpr*> residual_conjuncts;
  const ankerl::unordered_dense::set<ColumnBinding> col_set{
      indexed_col_binding};

  for (const LogicalFilter* filt : filters) {
    if (filt->predicate == nullptr) {
      continue;
    }
    if (BoundExprHasVolatileOrSubquery(*filt->predicate)) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    if (!col_is_not_null && RejectsNulls(*filt->predicate, col_set)) {
      col_is_not_null = true;
    }

    std::vector<const BoundExpr*> conjs;
    CollectAndConjuncts(filt->predicate.get(), &conjs);
    for (const BoundExpr* c : conjs) {
      auto m = MatchSingleSpatialPred(c, get_binding_to_col);
      if (!m.has_value() || m->col_idx != indexed_col_idx) {
        residual_conjuncts.push_back(c);
        continue;
      }
      if (AtomExcludesEmpty(*m)) {
        filter_excludes_empty = true;
      }
      matched_window_atoms.push_back(*m);
      window_conjuncts.push_back(c);
    }
  }

  // `ORDER BY geom <-> q NULLS FIRST` puts BOTH `NULL` and `EMPTY` geometries
  // first (since both produce `NULL` distance), whereas STR-Tree omits them.
  // Require both `col_is_not_null` and `filter_excludes_empty`.
  if (fused_sort.order_by[0].nulls_first &&
      !(col_is_not_null && filter_excludes_empty)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Resolve final output expressions (at `lim` output) in `get`'s binding
  // space.
  std::vector<const BoundExpr*> final_exprs;
  std::vector<std::unique_ptr<BoundExpr>> synth_get_refs;
  if (strip_proj != nullptr) {
    final_exprs.reserve(strip_proj->expressions.size());
    for (const auto& e : strip_proj->expressions) {
      const BoundExpr* resolved = ResolveSingleProjRef(e.get(), inner_proj);
      if (resolved == nullptr || BoundExprHasVolatileOrSubquery(*resolved)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(resolved);
    }
  } else if (inner_proj != nullptr) {
    final_exprs.reserve(inner_proj->expressions.size());
    for (const auto& e : inner_proj->expressions) {
      if (e == nullptr || BoundExprHasVolatileOrSubquery(*e)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(e.get());
    }
  } else {
    final_exprs.reserve(get->bindings.size());
    synth_get_refs.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      synth_get_refs.push_back(std::make_unique<BoundColumnRefExpr>(
          get->bindings[i], get->schema[i].type));
      final_exprs.push_back(synth_get_refs.back().get());
    }
  }

  // Collect required base columns and detect direct or compound reuse of the
  // exact distance expression via `emit_distance_col`.
  std::vector<uint32_t> scan_projected_cols;
  ankerl::unordered_dense::map<uint32_t, size_t> base_col_to_scan_slot;
  auto ensure_scan_col = [&](uint32_t base_col) -> size_t {
    const auto it = base_col_to_scan_slot.find(base_col);
    if (it != base_col_to_scan_slot.end()) {
      return it->second;
    }
    const size_t slot = scan_projected_cols.size();
    scan_projected_cols.push_back(base_col);
    base_col_to_scan_slot.emplace(base_col, slot);
    return slot;
  };

  bool emit_distance_col = false;
  bool direct_identity_output = true;
  std::vector<int64_t> direct_slots;
  direct_slots.reserve(final_exprs.size());

  for (const BoundExpr* expr : final_exprs) {
    if (BoundExprEquals(*expr, *dist_expr)) {
      emit_distance_col = true;
      direct_slots.push_back(-1);  // Sentinel for trailing distance column.
      continue;
    }

    if (expr->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      const auto it = get_binding_to_col.find(ref.binding);
      if (it == get_binding_to_col.end()) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const size_t slot = ensure_scan_col(it->second);
      direct_slots.push_back(static_cast<int64_t>(slot));
      continue;
    }

    direct_identity_output = false;
    bool all_refs_in_get = true;
    VisitBoundExpr(*expr, [&](const BoundExpr& sub) {
      if (BoundExprEquals(sub, *dist_expr)) {
        emit_distance_col = true;
        return VisitControl::SKIP_CHILDREN;
      }
      if (sub.kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(sub);
        const auto it = get_binding_to_col.find(ref.binding);
        if (it == get_binding_to_col.end()) {
          all_refs_in_get = false;
        } else {
          (void)ensure_scan_col(it->second);
        }
      }
      return VisitControl::CONTINUE;
    });
    if (!all_refs_in_get) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
  }

  if (direct_identity_output) {
    const size_t expected_total =
        scan_projected_cols.size() + (emit_distance_col ? 1u : 0u);
    if (direct_slots.size() != expected_total) {
      direct_identity_output = false;
    } else {
      for (size_t i = 0; i < direct_slots.size(); ++i) {
        const int64_t want =
            (emit_distance_col && i == scan_projected_cols.size())
                ? -1
                : static_cast<int64_t>(i);
        if (direct_slots[i] != want) {
          direct_identity_output = false;
          break;
        }
      }
    }
  }

  const SlotMap empty_slots;
  auto phys_query_res =
      LowerBoundExprToPhysical(query_bound_expr, empty_slots, lctx);
  if (!phys_query_res.ok()) {
    return phys_query_res.status();
  }

  std::vector<SpatialPredicateAtom> phys_window_atoms;
  phys_window_atoms.reserve(matched_window_atoms.size());
  for (const MatchedSpatialAtom& wa : matched_window_atoms) {
    auto wa_res = LowerSpatialAtom(wa, lctx);
    if (!wa_res.ok()) {
      return wa_res.status();
    }
    phys_window_atoms.push_back(std::move(wa_res).value());
  }

  // Lower complete `WHERE` filters against full base-table column slots.
  // Price STR-Tree-absorbed `window_conjuncts` separately from unindexed
  // `residual_conjuncts` so `EstimateSpatialIndexScanCost` bounds KNN visits
  // by the pruned spatial window instead of dividing `k` by window selectivity.
  std::unique_ptr<PhysicalExpr> phys_residual_filter;
  double spatial_selectivity = 1.0;
  double filter_selectivity = 1.0;
  if (!filters.empty()) {
    std::vector<std::unique_ptr<PhysicalExpr>> lowered_preds;
    lowered_preds.reserve(filters.size());
    for (const LogicalFilter* filt : filters) {
      if (filt->predicate == nullptr) {
        continue;
      }
      auto pred_res = LowerSinglePredicateForBase(
          *get, filt->predicate.get(), get_binding_to_col, get_binding_to_col,
          lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      lowered_preds.push_back(std::move(pred_res).value());
    }

    if (lowered_preds.size() == 1u) {
      phys_residual_filter = std::move(lowered_preds[0]);
    } else if (lowered_preds.size() > 1u) {
      phys_residual_filter = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(lowered_preds));
    }

    const LogicalProperties* get_props = LookupLogicalProps(*get, lctx);
    const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx);
    if (!window_conjuncts.empty()) {
      if (get_props != nullptr) {
        const double est_win = CostModel::EstimateLogicalAndConjunctsSelectivity(
            window_conjuncts, get_props->column_stats, sel_cfg);
        spatial_selectivity =
            std::isfinite(est_win) ? std::clamp(est_win, 1e-4, 1.0) : 0.05;
      } else {
        spatial_selectivity = 0.05;
      }
    }
    if (!residual_conjuncts.empty()) {
      if (get_props != nullptr) {
        const double est_res = CostModel::EstimateLogicalAndConjunctsSelectivity(
            residual_conjuncts, get_props->column_stats, sel_cfg);
        filter_selectivity =
            std::isfinite(est_res) ? std::clamp(est_res, 1e-4, 1.0) : 0.25;
      } else {
        filter_selectivity = 0.25;
      }
    }
  }

  std::vector<ColumnSchema> scan_schema;
  if (direct_identity_output) {
    scan_schema = lim.schema;
  } else {
    scan_schema.reserve(scan_projected_cols.size() +
                        (emit_distance_col ? 1u : 0u));
    for (uint32_t base_col : scan_projected_cols) {
      const ColumnDef& cd = get->table->columns[base_col];
      scan_schema.push_back(ColumnSchema{cd.name, cd.type});
    }
    if (emit_distance_col) {
      scan_schema.push_back(
          ColumnSchema{"_spatial_dist", LogicalType{TypeId::FLOAT8}});
    }
  }

  auto sscan = std::make_unique<PhysicalSpatialIndexScanNode>(
      get->table, *chosen_idx, indexed_col_idx, SpatialScanMode::KNN_TOPK,
      scan_projected_cols, std::move(scan_schema),
      std::move(phys_residual_filter), spatial_selectivity,
      filter_selectivity);
  sscan->knn_metric = metric;
  sscan->knn_query_expr = std::move(phys_query_res).value();
  sscan->knn_window_atoms = std::move(phys_window_atoms);
  sscan->limit = static_cast<uint64_t>(*const_limit);
  sscan->offset = static_cast<uint64_t>(*const_offset);
  sscan->emit_distance_col = emit_distance_col;
  sscan->col_is_not_null = col_is_not_null;
  sscan->filter_excludes_empty = filter_excludes_empty;
  AnnotateNodeCost(sscan.get(), lctx, LookupLogicalProps(lim, lctx));

  PhysicalProperties out_props =
      DeriveSortProperties(PhysicalProperties{}, fused_sort.order_by);
  if (strip_proj != nullptr) {
    out_props = PropagateProjectionProperties(out_props, *strip_proj);
  }

  if (direct_identity_output) {
    return std::optional<LoweredPlan>{
        LoweredPlan{std::move(sscan), std::move(out_props)}};
  }

  // Wrap in a lightweight `PhysicalProjectionNode`, substituting both top-level
  // and nested occurrences of `*dist_expr` with the emitted distance column.
  SlotMap scan_slots;
  scan_slots.reserve(get->bindings.size() + 1u);
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    const auto it = base_col_to_scan_slot.find(get->projected_col_indices[i]);
    if (it != base_col_to_scan_slot.end()) {
      scan_slots.emplace(get->bindings[i], static_cast<uint32_t>(it->second));
    }
  }
  ColumnBinding dist_binding;
  if (emit_distance_col) {
    dist_binding = ColumnBinding{AllocateTableIndex(), 0};
    const uint32_t dist_col_slot =
        static_cast<uint32_t>(scan_projected_cols.size());
    scan_slots.emplace(dist_binding, dist_col_slot);
  }

  std::vector<std::unique_ptr<PhysicalExpr>> phys_proj_exprs;
  phys_proj_exprs.reserve(final_exprs.size());
  for (const BoundExpr* expr : final_exprs) {
    std::unique_ptr<BoundExpr> subbed;
    const BoundExpr* eff_expr = expr;
    if (emit_distance_col) {
      subbed = expr->Clone();
      TransformBoundExpr(subbed, [&](std::unique_ptr<BoundExpr>& node) {
        if (node != nullptr && BoundExprEquals(*node, *dist_expr)) {
          node = std::make_unique<BoundColumnRefExpr>(
              dist_binding, LogicalType{TypeId::FLOAT8});
          return VisitControl::SKIP_CHILDREN;
        }
        return VisitControl::CONTINUE;
      });
      eff_expr = subbed.get();
    }
    auto lowered_res = LowerBoundExprToPhysical(eff_expr, scan_slots, lctx);
    if (!lowered_res.ok()) {
      return lowered_res.status();
    }
    phys_proj_exprs.push_back(std::move(lowered_res).value());
  }

  auto proj_node = std::make_unique<PhysicalProjectionNode>(
      std::move(phys_proj_exprs), lim.schema, std::move(sscan));
  AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(proj_node), std::move(out_props)}};
}

bool IsPushableSpatialZoneMapPredicate(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::SCALAR_FUNC) {
    return false;
  }
  const auto& fn = static_cast<const BoundScalarFuncExpr&>(*expr);
  if (fn.func == nullptr) {
    return false;
  }

  const SpatialPredSpec* spec = LookupSpatialPredSpec(fn.func->name);
  if (spec == nullptr || fn.args.size() != spec->arity) {
    return false;
  }
  for (const auto& arg : fn.args) {
    if (arg == nullptr) {
      return false;
    }
  }

  if (spec->arity == 3u) {
    if (BoundExprHasLocalColumnRef(*fn.args[2]) ||
        BoundExprHasVolatileOrSubquery(*fn.args[2])) {
      return false;
    }
  }

  auto is_geom_col_ref = [](const BoundExpr* e) noexcept -> bool {
    const BoundExpr* stripped = StripIdentityGeometryCast(e);
    return stripped != nullptr && stripped->kind == BoundExprKind::COLUMN_REF &&
           stripped->return_type.id == TypeId::GEOMETRY;
  };

  const BoundExpr* arg0 = fn.args[0].get();
  const BoundExpr* arg1 = fn.args[1].get();
  return (is_geom_col_ref(arg0) && IsScanInvariantGeomQuery(arg1)) ||
         (is_geom_col_ref(arg1) && IsScanInvariantGeomQuery(arg0));
}

}  // namespace rocksql::physical_opt_detail
