// =============================================================================
// optimizer/physical/physical_bm25_candidates.cpp — BM25 Full-Text Scan Candidates
// =============================================================================
//
// Matches BM25 / BM25F Top-K ranked searches (`ORDER BY bm25_score(...) DESC
// LIMIT k`) and unordered filter searches (`@@@` / `bm25_match(...)`), builds
// costed `PhysicalBm25IndexScanNode` candidates competing in `LowerGetLeaf` and
// `LowerLimitNode`, and rewrites non-`STANDARD` BM25 calls into tokenizer-pinned
// `__bm25_match_tok` / `__bm25_score_tok` calls for fallback plan invariance.
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/index_am.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

struct MatchedBm25Call {
  std::vector<uint32_t> col_indices;
  const BoundExpr* query_expr = nullptr;
};

// Matches `bm25_score(c1 [, ...], q)` or `bm25_match(c1 [, ...], q)` where
// `c1 .. cN` resolve through optional `inner_proj` to local `LogicalGet`
// columns and `q` is a local-column-free, non-volatile query expression.
[[nodiscard]] std::optional<MatchedBm25Call> MatchBm25Call(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    const LogicalProjection* inner_proj, std::string_view expected_func_name) {
  const BoundExpr* resolved = ResolveSingleProjRef(expr, inner_proj);
  if (resolved == nullptr || resolved->kind != BoundExprKind::SCALAR_FUNC) {
    return std::nullopt;
  }
  const auto& fn = static_cast<const BoundScalarFuncExpr&>(*resolved);
  if (fn.func == nullptr || fn.func->name != expected_func_name ||
      fn.args.size() < 2u || fn.args.size() > 9u) {
    return std::nullopt;
  }

  const BoundExpr* q_expr =
      ResolveSingleProjRef(fn.args.back().get(), inner_proj);
  if (q_expr == nullptr || BoundExprHasLocalColumnRef(*q_expr) ||
      BoundExprHasVolatileOrSubquery(*q_expr)) {
    return std::nullopt;
  }

  MatchedBm25Call out;
  out.query_expr = q_expr;
  out.col_indices.reserve(fn.args.size() - 1u);
  for (size_t i = 0; i + 1u < fn.args.size(); ++i) {
    const BoundExpr* arg = ResolveSingleProjRef(fn.args[i].get(), inner_proj);
    if (arg == nullptr || arg->kind != BoundExprKind::COLUMN_REF) {
      return std::nullopt;
    }
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*arg);
    const auto it = get_binding_to_col.find(ref.binding);
    if (it == get_binding_to_col.end()) {
      return std::nullopt;
    }
    out.col_indices.push_back(it->second);
  }
  return out;
}

// Finds the lowest-`index_id` MVCC-visible BM25 index on `table` whose ordered
// `key_columns` match `col_indices` exactly.
[[nodiscard]] const IndexCatalogEntry* FindMatchingBm25Index(
    const TableCatalogEntry& table, const std::vector<uint32_t>& col_indices,
    uint64_t snapshot_read_ts) noexcept {
  const IndexCatalogEntry* chosen = nullptr;
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsBm25() || idx.created_commit_ts > snapshot_read_ts ||
        idx.key_columns.size() != col_indices.size()) {
      continue;
    }
    bool cols_match = true;
    for (size_t i = 0; i < col_indices.size(); ++i) {
      if (idx.key_columns[i].col_idx != col_indices[i]) {
        cols_match = false;
        break;
      }
    }
    if (!cols_match) {
      continue;
    }
    if (chosen == nullptr || idx.index_id < chosen->index_id) {
      chosen = &idx;
    }
  }
  return chosen;
}

// Flattens top-level `AND` conjuncts into `out`.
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

// Walks unary pass-through wrappers (`FILTER`/`SORT`/`LIMIT`/`LOCK_ROWS`) to
// locate an underlying single base-table `LogicalGet`, returning `nullptr` if
// any multi-input or non-passthrough operator intervenes.
[[nodiscard]] const LogicalGet* FindUnderlyingSingleGet(
    const LogicalPlanNode* node) noexcept {
  const LogicalPlanNode* cur = node;
  while (cur != nullptr) {
    if (cur->kind == LogicalPlanKind::GET) {
      return static_cast<const LogicalGet*>(cur);
    }
    if ((cur->kind == LogicalPlanKind::FILTER ||
         cur->kind == LogicalPlanKind::SORT ||
         cur->kind == LogicalPlanKind::LIMIT ||
         cur->kind == LogicalPlanKind::LOCK_ROWS) &&
        cur->children.size() == 1u) {
      cur = cur->children[0].get();
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

// Estimates combined selectivity strictly over `remaining_conjuncts` against
// `get`'s base table statistics (returns `1.0` when empty).
[[nodiscard]] double EstimateRemainingConjunctSelectivity(
    const LogicalGet& get,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    const std::vector<const BoundExpr*>& remaining_conjuncts,
    const LowerContext& lctx) {
  if (remaining_conjuncts.empty() || get.table == nullptr) {
    return 1.0;
  }
  auto tbl_stats = lctx.opt_ctx.catalog.GetTableStats(get.table->table_id);

  double sel = 1.0;
  for (const BoundExpr* conj : remaining_conjuncts) {
    if (conj == nullptr) {
      continue;
    }

    double c_sel = 0.25;
    if (conj->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
      if (bin.op == BinaryOp::EQ) {
        c_sel = 0.05;
        const BoundColumnRefExpr* col_ref = nullptr;
        if (bin.left != nullptr &&
            bin.left->kind == BoundExprKind::COLUMN_REF &&
            bin.right != nullptr &&
            (bin.right->kind == BoundExprKind::CONSTANT ||
             bin.right->kind == BoundExprKind::PARAM)) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        } else if (bin.right != nullptr &&
                   bin.right->kind == BoundExprKind::COLUMN_REF &&
                   bin.left != nullptr &&
                   (bin.left->kind == BoundExprKind::CONSTANT ||
                    bin.left->kind == BoundExprKind::PARAM)) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        }
        if (col_ref != nullptr && tbl_stats != nullptr) {
          const auto bit = get_binding_to_col.find(col_ref->binding);
          if (bit != get_binding_to_col.end() &&
              bit->second < get.table->columns.size()) {
            const ColumnStats* cs = tbl_stats->FindColumnStats(
                get.table->columns[bit->second].col_id);
            if (cs != nullptr && cs->ndv > 0) {
              c_sel = std::clamp(
                  (1.0 - cs->null_frac) / static_cast<double>(cs->ndv), 1e-4,
                  1.0);
            }
          }
        }
      } else if (bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
                 bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE) {
        c_sel = 0.33;
      } else if (bin.op == BinaryOp::NEQ) {
        c_sel = 0.90;
      }
    } else if (conj->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*conj);
      c_sel = (nt.op == NullTestOp::IS_NOT_NULL) ? 0.95 : 0.05;
    }
    sel = std::clamp(sel * c_sel, 1e-4, 1.0);
  }
  return sel;
}

// Returns `true` iff `expr` (or any descendant) calls `bm25_score(...)`.
[[nodiscard]] bool BoundExprContainsBm25Score(const BoundExpr& expr) noexcept {
  bool found = false;
  VisitBoundExpr(expr, [&](const BoundExpr& sub) {
    if (sub.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(sub);
      if (fn.func != nullptr && fn.func->name == "bm25_score") {
        found = true;
        return VisitControl::STOP;
      }
    }
    return VisitControl::CONTINUE;
  });
  return found;
}

}  // namespace

// -----------------------------------------------------------------------------
// BM25 Tokenizer-Invariance Rewriters & CBO Candidate Builders
// -----------------------------------------------------------------------------

// Rewrites `bm25_match(c1, ..., q)` and `bm25_score(c1, ..., q)` calls
// targeting columns covered by an MVCC-visible non-`STANDARD` BM25 index into
// internal `__bm25_match_tok` / `__bm25_score_tok` so non-BM25 fallback plans
// (`SeqScan`, `B-Tree + Filter`, `VectorIndexScan`, `Projection`, `Sort`/`TopN`)
// preserve exact tokenizer plan invariance. Returns `nullptr` when no rewrite
// is needed.
[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25MatchForTableTokenizers(
    const BoundExpr* pred, const TableCatalogEntry& table,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    uint64_t snapshot_read_ts) {
  if (pred == nullptr) {
    return nullptr;
  }

  bool has_non_standard_bm25 = false;
  for (const IndexCatalogEntry& idx : table.indexes) {
    const Bm25IndexSpec* bm25 = idx.SpecAs<Bm25IndexSpec>();
    if (bm25 != nullptr && idx.created_commit_ts <= snapshot_read_ts &&
        bm25->tokenizer != TextTokenizerKind::STANDARD) {
      has_non_standard_bm25 = true;
      break;
    }
  }
  if (!has_non_standard_bm25) {
    return nullptr;
  }

  const ScalarFunction* match_tok_fn =
      FunctionRegistry::Instance().LookupScalar("__bm25_match_tok");
  const ScalarFunction* score_tok_fn =
      FunctionRegistry::Instance().LookupScalar("__bm25_score_tok");
  if (match_tok_fn == nullptr && score_tok_fn == nullptr) {
    return nullptr;
  }

  auto try_find_target_idx =
      [&](const BoundExpr& e, const ScalarFunction** out_tok_fn,
          LogicalType* out_ret_type) -> const IndexCatalogEntry* {
    if (e.kind != BoundExprKind::SCALAR_FUNC) {
      return nullptr;
    }
    const auto& fn = static_cast<const BoundScalarFuncExpr&>(e);
    if (fn.func == nullptr) {
      return nullptr;
    }
    const ScalarFunction* target_fn = nullptr;
    LogicalType ret_type{TypeId::BOOLEAN};
    std::string_view expected_name;
    if (fn.func->name == "bm25_match" && match_tok_fn != nullptr) {
      target_fn = match_tok_fn;
      ret_type = LogicalType{TypeId::BOOLEAN};
      expected_name = "bm25_match";
    } else if (fn.func->name == "bm25_score" && score_tok_fn != nullptr) {
      target_fn = score_tok_fn;
      ret_type = LogicalType{TypeId::FLOAT8};
      expected_name = "bm25_score";
    } else {
      return nullptr;
    }

    auto matched = MatchBm25Call(&e, get_binding_to_col, /*inner_proj=*/nullptr,
                                 expected_name);
    if (!matched.has_value()) {
      return nullptr;
    }
    const IndexCatalogEntry* idx =
        FindMatchingBm25Index(table, matched->col_indices, snapshot_read_ts);
    const Bm25IndexSpec* bm25 =
        (idx != nullptr) ? idx->SpecAs<Bm25IndexSpec>() : nullptr;
    if (bm25 == nullptr || bm25->tokenizer == TextTokenizerKind::STANDARD) {
      return nullptr;
    }
    if (out_tok_fn != nullptr) {
      *out_tok_fn = target_fn;
    }
    if (out_ret_type != nullptr) {
      *out_ret_type = std::move(ret_type);
    }
    return idx;
  };

  bool needs_rewrite = false;
  VisitBoundExpr(*pred, [&](const BoundExpr& e) {
    if (!needs_rewrite && try_find_target_idx(e, nullptr, nullptr) != nullptr) {
      needs_rewrite = true;
    }
  });
  if (!needs_rewrite) {
    return nullptr;
  }

  std::unique_ptr<BoundExpr> cloned = pred->Clone();
  TransformBoundExpr(cloned, [&](std::unique_ptr<BoundExpr>& node) {
    if (node == nullptr) {
      return VisitControl::CONTINUE;
    }
    const ScalarFunction* target_fn = nullptr;
    LogicalType ret_type{TypeId::BOOLEAN};
    const IndexCatalogEntry* idx =
        try_find_target_idx(*node, &target_fn, &ret_type);
    if (idx == nullptr || target_fn == nullptr) {
      return VisitControl::CONTINUE;
    }

    auto& fn = static_cast<BoundScalarFuncExpr&>(*node);
    std::vector<std::unique_ptr<BoundExpr>> new_args;
    new_args.reserve(fn.args.size() + 1u);
    for (auto& a : fn.args) {
      new_args.push_back(std::move(a));
    }
    new_args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt4(
        static_cast<int32_t>(idx->SpecAs<Bm25IndexSpec>()->tokenizer))));
    node = std::make_unique<BoundScalarFuncExpr>(target_fn, ret_type,
                                                 std::move(new_args));
    return VisitControl::SKIP_CHILDREN;
  });
  return cloned;
}

// Attempts to match a Top-K BM25/BM25F ranked search pattern rooted at
// `LogicalLimit( [StripProjection(] LogicalSort( [Projection(] [Filter*(]
// LogicalGet ) ) ) )` ordered by `bm25_score(c1 [, ...], q) DESC [NULLS LAST]`
// and synthesize a costed `PhysicalBm25IndexScanNode` candidate.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25TopKCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset, const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (!const_limit.has_value() || !const_offset.has_value() ||
      *const_limit <= 0 || *const_offset < 0) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  // Both `DESC NULLS FIRST` (PostgreSQL default for `DESC`) and `DESC NULLS
  // LAST` are valid because `bm25_score` produces non-NULL `FLOAT8 >= 0.0` for
  // every row on any non-NULL query (including NULL text fields) and uniform
  // `NULL` across every row on a NULL query.
  if (fused_sort.order_by.size() != 1 || !fused_sort.order_by[0].is_desc ||
      fused_sort.order_by[0].expr == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (fused_sort.children.size() != 1 || fused_sort.children[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const LogicalPlanNode* cur = fused_sort.children[0].get();
  const LogicalProjection* inner_proj = nullptr;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.size() != 1 ||
        inner_proj->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = inner_proj->children[0].get();
  }

  std::vector<const LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* filt = static_cast<const LogicalFilter*>(cur);
    if (filt->children.size() != 1 || filt->children[0] == nullptr) {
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

  const BoundExpr* score_expr =
      ResolveSingleProjRef(fused_sort.order_by[0].expr.get(), inner_proj);
  auto matched = MatchBm25Call(score_expr, get_binding_to_col,
                               /*inner_proj=*/nullptr, "bm25_score");
  if (!matched.has_value()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const IndexCatalogEntry* chosen_idx = FindMatchingBm25Index(
      *get->table, matched->col_indices, lctx.opt_ctx.snapshot_read_ts);
  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Split all `WHERE` conjuncts into absorbed matching `bm25_match` / `@@@`
  // predicates (`require_match = true`) vs remaining residual filters.
  bool require_match = false;
  std::vector<const BoundExpr*> remaining_conjuncts;
  for (const LogicalFilter* filt : filters) {
    if (filt->predicate == nullptr) {
      continue;
    }
    if (BoundExprHasVolatileOrSubquery(*filt->predicate)) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    std::vector<const BoundExpr*> conjs;
    CollectAndConjuncts(filt->predicate.get(), &conjs);
    for (const BoundExpr* c : conjs) {
      auto m_match = MatchBm25Call(c, get_binding_to_col,
                                   /*inner_proj=*/nullptr, "bm25_match");
      if (m_match.has_value() && m_match->col_indices == matched->col_indices &&
          BoundExprEquals(*m_match->query_expr, *matched->query_expr)) {
        require_match = true;
        continue;
      }
      // Decline `Bm25IndexScan` when a residual `WHERE` conjunct invokes
      // `bm25_score(...)` (e.g. `WHERE bm25_score(...) > 0.5`) so filtering
      // and projection never mix standalone single-doc and corpus-IDF scores.
      if (c != nullptr && BoundExprContainsBm25Score(*c)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      remaining_conjuncts.push_back(c);
    }
  }

  // Resolve final output expressions in terms of `get`'s bindings.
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

  // Detect both top-level and nested compound `bm25_score(...)` occurrences so
  // expressions like `ROUND(bm25_score(body, 'q')::numeric, 4)` substitute the
  // true corpus-IDF BM25 score column emitted by `PhysicalBm25IndexScanNode`.
  bool emit_score_col = false;
  bool direct_identity_output = true;
  std::vector<int64_t> direct_slots;
  direct_slots.reserve(final_exprs.size());

  for (const BoundExpr* expr : final_exprs) {
    if (BoundExprEquals(*expr, *score_expr)) {
      emit_score_col = true;
      direct_slots.push_back(-1);  // Sentinel for trailing score column.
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
      if (BoundExprEquals(sub, *score_expr)) {
        emit_score_col = true;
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
        scan_projected_cols.size() + (emit_score_col ? 1u : 0u);
    if (direct_slots.size() != expected_total) {
      direct_identity_output = false;
    } else {
      for (size_t i = 0; i < direct_slots.size(); ++i) {
        const int64_t want = (emit_score_col && i == scan_projected_cols.size())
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
      LowerBoundExprToPhysical(matched->query_expr, empty_slots, lctx);
  if (!phys_query_res.ok()) {
    return phys_query_res.status();
  }

  // Lower remaining residual filters against full base-table slots.
  std::unique_ptr<PhysicalExpr> phys_residual_filter;
  const double filter_selectivity = EstimateRemainingConjunctSelectivity(
      *get, get_binding_to_col, remaining_conjuncts, lctx);
  if (!remaining_conjuncts.empty()) {
    SlotMap base_slots;
    base_slots.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      base_slots.emplace(get->bindings[i], get->projected_col_indices[i]);
    }
    std::vector<std::unique_ptr<PhysicalExpr>> lowered_preds;
    lowered_preds.reserve(remaining_conjuncts.size());
    for (const BoundExpr* conj : remaining_conjuncts) {
      auto rewritten = RewriteBm25MatchForTableTokenizers(
          conj, *get->table, get_binding_to_col, lctx.opt_ctx.snapshot_read_ts);
      const BoundExpr* eff = rewritten ? rewritten.get() : conj;
      auto pred_res = LowerBoundExprToPhysical(eff, base_slots, lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      lowered_preds.push_back(std::move(pred_res).value());
    }
    if (lowered_preds.size() == 1) {
      phys_residual_filter = std::move(lowered_preds[0]);
    } else if (lowered_preds.size() > 1) {
      phys_residual_filter = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(lowered_preds));
    }
  }

  std::vector<ColumnSchema> scan_schema;
  if (direct_identity_output) {
    scan_schema = lim.schema;
  } else {
    scan_schema.reserve(scan_projected_cols.size() +
                        (emit_score_col ? 1u : 0u));
    for (uint32_t base_col : scan_projected_cols) {
      const ColumnDef& cd = get->table->columns[base_col];
      scan_schema.push_back(ColumnSchema{cd.name, cd.type});
    }
    if (emit_score_col) {
      scan_schema.push_back(
          ColumnSchema{"_bm25_score", LogicalType{TypeId::FLOAT8}});
    }
  }

  auto bscan_node = std::make_unique<PhysicalBm25IndexScanNode>(
      get->table, *chosen_idx, matched->col_indices,
      std::move(phys_query_res).value(), /*ordered=*/true, require_match,
      static_cast<uint64_t>(*const_limit), static_cast<uint64_t>(*const_offset),
      scan_projected_cols, emit_score_col, std::move(scan_schema),
      std::move(phys_residual_filter), /*txt_sel=*/0.05, filter_selectivity);
  AnnotateNodeCost(bscan_node.get(), lctx, LookupLogicalProps(lim, lctx));

  PhysicalProperties out_props;
  if (direct_identity_output) {
    return std::optional<LoweredPlan>{
        LoweredPlan{std::move(bscan_node), std::move(out_props)}};
  }

  // Wrap in a lightweight `PhysicalProjectionNode`, substituting both top-level
  // and nested compound `bm25_score(...)` occurrences with the emitted score
  // column slot via `TransformBoundExpr`.
  SlotMap scan_slots;
  scan_slots.reserve(get->bindings.size() + 1u);
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    const auto it = base_col_to_scan_slot.find(get->projected_col_indices[i]);
    if (it != base_col_to_scan_slot.end()) {
      scan_slots.emplace(get->bindings[i], it->second);
    }
  }
  const size_t score_col_slot = scan_projected_cols.size();
  const ColumnBinding score_binding{AllocateTableIndex(), 0};
  if (emit_score_col) {
    scan_slots.emplace(score_binding, score_col_slot);
  }

  std::vector<std::unique_ptr<PhysicalExpr>> phys_proj_exprs;
  phys_proj_exprs.reserve(final_exprs.size());
  for (const BoundExpr* expr : final_exprs) {
    if (emit_score_col) {
      std::unique_ptr<BoundExpr> subbed = expr->Clone();
      TransformBoundExpr(subbed, [&](std::unique_ptr<BoundExpr>& node) {
        if (node != nullptr && BoundExprEquals(*node, *score_expr)) {
          node = std::make_unique<BoundColumnRefExpr>(
              score_binding, LogicalType{TypeId::FLOAT8});
          return VisitControl::SKIP_CHILDREN;
        }
        return VisitControl::CONTINUE;
      });
      auto lowered_res =
          LowerBoundExprToPhysical(subbed.get(), scan_slots, lctx);
      if (!lowered_res.ok()) {
        return lowered_res.status();
      }
      phys_proj_exprs.push_back(std::move(lowered_res).value());
    } else {
      auto lowered_res = LowerBoundExprToPhysical(expr, scan_slots, lctx);
      if (!lowered_res.ok()) {
        return lowered_res.status();
      }
      phys_proj_exprs.push_back(std::move(lowered_res).value());
    }
  }

  auto proj_node = std::make_unique<PhysicalProjectionNode>(
      std::move(phys_proj_exprs), lim.schema, std::move(bscan_node));
  AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(proj_node), std::move(out_props)}};
}

// Attempts to match an unordered `@@@` / `bm25_match` filter predicate inside
// `LowerGetLeaf` and construct a costed `PhysicalBm25IndexScanNode` (with
// `zero_output_cols` `COUNT(*)` shrinking when no residual filter remains).
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25FilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const LowerContext& lctx,
    bool zero_output_cols) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan || get.table == nullptr ||
      enclosing_filter.predicate == nullptr ||
      get.bindings.size() != get.projected_col_indices.size() ||
      BoundExprHasVolatileOrSubquery(*enclosing_filter.predicate)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    get_binding_to_col.emplace(get.bindings[i], get.projected_col_indices[i]);
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(enclosing_filter.predicate.get(), &conjuncts);

  const IndexCatalogEntry* chosen_idx = nullptr;
  MatchedBm25Call chosen_match;
  size_t absorbed_idx = conjuncts.size();

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    auto m = MatchBm25Call(conjuncts[i], get_binding_to_col,
                           /*inner_proj=*/nullptr, "bm25_match");
    if (!m.has_value()) {
      continue;
    }
    const IndexCatalogEntry* idx = FindMatchingBm25Index(
        *get.table, m->col_indices, lctx.opt_ctx.snapshot_read_ts);
    if (idx != nullptr) {
      chosen_idx = idx;
      chosen_match = std::move(*m);
      absorbed_idx = i;
      break;
    }
  }
  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  std::vector<const BoundExpr*> remaining_conjuncts;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (i == absorbed_idx) {
      continue;
    }
    // Also absorb duplicate identical `bm25_match` conjuncts.
    auto dup = MatchBm25Call(conjuncts[i], get_binding_to_col,
                             /*inner_proj=*/nullptr, "bm25_match");
    if (dup.has_value() && dup->col_indices == chosen_match.col_indices &&
        BoundExprEquals(*dup->query_expr, *chosen_match.query_expr)) {
      continue;
    }
    remaining_conjuncts.push_back(conjuncts[i]);
  }

  const SlotMap empty_slots;
  auto phys_query_res =
      LowerBoundExprToPhysical(chosen_match.query_expr, empty_slots, lctx);
  if (!phys_query_res.ok()) {
    return phys_query_res.status();
  }

  std::unique_ptr<PhysicalExpr> phys_residual_filter;
  const double filter_selectivity = EstimateRemainingConjunctSelectivity(
      get, get_binding_to_col, remaining_conjuncts, lctx);
  if (!remaining_conjuncts.empty()) {
    SlotMap base_slots;
    base_slots.reserve(get.bindings.size());
    for (size_t i = 0; i < get.bindings.size(); ++i) {
      base_slots.emplace(get.bindings[i], get.projected_col_indices[i]);
    }
    std::vector<std::unique_ptr<PhysicalExpr>> lowered_preds;
    lowered_preds.reserve(remaining_conjuncts.size());
    for (const BoundExpr* conj : remaining_conjuncts) {
      auto rewritten = RewriteBm25MatchForTableTokenizers(
          conj, *get.table, get_binding_to_col, lctx.opt_ctx.snapshot_read_ts);
      const BoundExpr* eff = rewritten ? rewritten.get() : conj;
      auto pred_res = LowerBoundExprToPhysical(eff, base_slots, lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      lowered_preds.push_back(std::move(pred_res).value());
    }
    if (lowered_preds.size() == 1) {
      phys_residual_filter = std::move(lowered_preds[0]);
    } else if (lowered_preds.size() > 1) {
      phys_residual_filter = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(lowered_preds));
    }
  }

  const bool shrink_zero_cols = zero_output_cols && required_order.Empty() &&
                                phys_residual_filter == nullptr;
  const std::vector<uint32_t> empty_cols;
  const std::vector<ColumnSchema> empty_schema;

  auto bscan_node = std::make_unique<PhysicalBm25IndexScanNode>(
      get.table, *chosen_idx, chosen_match.col_indices,
      std::move(phys_query_res).value(), /*ordered=*/false,
      /*req_match=*/true, /*lim=*/0, /*off=*/0,
      shrink_zero_cols ? empty_cols : get.projected_col_indices,
      /*emit_score=*/false, shrink_zero_cols ? empty_schema : get.schema,
      std::move(phys_residual_filter), /*txt_sel=*/0.05, filter_selectivity);
  AnnotateNodeCost(bscan_node.get(), lctx,
                   LookupLogicalProps(enclosing_filter, lctx));

  PhysicalProperties out_props;
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(bscan_node), std::move(out_props)}};
}

std::unique_ptr<BoundExpr> RewriteBm25CallsOverLogicalChild(
    const BoundExpr* expr, const LogicalPlanNode* child,
    uint64_t snapshot_read_ts) {
  if (expr == nullptr || child == nullptr) {
    return nullptr;
  }
  const LogicalGet* get = FindUnderlyingSingleGet(child);
  if (get == nullptr || get->table == nullptr) {
    return nullptr;
  }
  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  for (size_t i = 0;
       i < get->bindings.size() && i < get->projected_col_indices.size(); ++i) {
    get_binding_to_col.emplace(get->bindings[i], get->projected_col_indices[i]);
  }
  return RewriteBm25MatchForTableTokenizers(
      expr, *get->table, get_binding_to_col, snapshot_read_ts);
}

}  // namespace rocksql::physical_opt_detail
