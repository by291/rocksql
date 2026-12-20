// =============================================================================
// optimizer/cbo/selectivity_extended.cpp — Multi-Column & Predicate Selectivity
// =============================================================================
//
// Implements multi-column extended statistics (`MCV -> Dependencies
// -> Exponential Backoff`), predicate tree selectivity (`AND`/`OR`/`NOT`/`IN`/
// `BETWEEN`/`IS NULL`), and single-range index scan selectivity across both
// physical (`col_idx`) and logical (`ColumnBinding`) plan representations.
// =============================================================================

#include "optimizer/cbo/selectivity_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "binder/predicate_implication.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::optimizer_detail {

// Filters `stats->extended_stats` to retain only entries whose `stat_id`
// exists in `table.extended_stats`, giving immediate RYOW accuracy for
// uncommitted `DROP STATISTICS`. Fast path returns `stats` untouched with
// zero copies whenever all persisted extended stats remain visible.
std::shared_ptr<const TableStats> FilterExtendedStatsForTable(
    const TableCatalogEntry& table,
    const std::shared_ptr<const TableStats>& stats) {
  if (!stats || stats->extended_stats.empty()) {
    return stats;
  }

  if (table.extended_stats.empty()) {
    auto copy = std::make_shared<TableStats>(*stats);
    copy->extended_stats.clear();
    return copy;
  }

  ankerl::unordered_dense::set<uint32_t> visible_ids;
  visible_ids.reserve(table.extended_stats.size());
  for (const ExtendedStatDef& def : table.extended_stats) {
    visible_ids.insert(def.stat_id);
  }

  bool needs_filter = false;
  for (const ExtendedStatData& d : stats->extended_stats) {
    if (!visible_ids.contains(d.stat_id)) {
      needs_filter = true;
      break;
    }
  }
  if (!needs_filter) {
    return stats;
  }

  auto copy = std::make_shared<TableStats>(*stats);
  std::erase_if(copy->extended_stats, [&](const ExtendedStatData& d) {
    return !visible_ids.contains(d.stat_id);
  });
  return copy;
}

namespace {

LiveColumnRangeContext BuildLiveRangeCtx(const ColumnStatSource& src) noexcept {
  LiveColumnRangeContext ctx;
  if (src.table_stats != nullptr && src.table_stats->row_count > 0) {
    ctx.base_table_rows = static_cast<double>(src.table_stats->row_count);
  }
  ctx.live_row_delta = src.live_row_delta;
  if (src.live_min_pk_key.has_value()) {
    ctx.live_min_pk_key = &(*src.live_min_pk_key);
  }
  if (src.live_max_pk_key.has_value()) {
    ctx.live_max_pk_key = &(*src.live_max_pk_key);
  }
  return ctx;
}

template <typename Traits>
struct ColComparisonT {
  typename Traits::Key key{};
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

template <typename Traits>
std::optional<ColComparisonT<Traits>> ExtractColConstComparisonT(
    const typename Traits::Expr::Binary& bin,
    const std::vector<Value>* sample_params = nullptr) {
  using ET = typename Traits::Expr;
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const typename ET::ColumnRef* col_ref = nullptr;
  std::optional<Value> const_val;
  BinaryOp op = bin.op;

  const auto* left_col =
      UnwrapCastColumnRefT<typename ET::Expr>(bin.left.get());
  if (left_col != nullptr) {
    const_val = ResolveConstantOrSampleParam(bin.right.get(), sample_params);
  }
  if (left_col != nullptr && const_val.has_value()) {
    col_ref = left_col;
    // `col <op> const_or_param`
  } else {
    const_val = ResolveConstantOrSampleParam(bin.left.get(), sample_params);
    const auto* right_col =
        const_val.has_value()
            ? UnwrapCastColumnRefT<typename ET::Expr>(bin.right.get())
            : nullptr;
    if (right_col != nullptr) {
      col_ref = right_col;
      op = FlipComparisonOp(bin.op);
    } else {
      return std::nullopt;
    }
  }

  typename Traits::Key key{};
  if (!Traits::ExtractKey(*col_ref, &key)) {
    return std::nullopt;
  }
  return ColComparisonT<Traits>{key, op, std::move(*const_val)};
}

template <typename Traits>
double EstimateEqualitySelectivityT(typename Traits::Key key,
                                    const Value& constant,
                                    const typename Traits::Map& col_sources) {
  if (constant.IsNull()) {
    return 0.0;
  }
  if (const ColumnStatSource* src = Traits::Find(key, col_sources);
      src != nullptr && src->col_stats != nullptr) {
    return EstimateColumnEqualitySelectivity(*src->col_stats,
                                             InferStatColumnType(*src),
                                             constant, InferTableRows(*src));
  }
  return CostModel::kDefaultEqSelectivity;
}

// Attempts to estimate selectivity for a comparison `<expr> <op> <const>`
// (or flipped `<const> <op> <expr>`) over a single base table using collected
// expression-index `IndexStats::expr_key_stats`.
//
// Partial-Index Safety Guard (Review Focus #5):
//   A partial expression index's `expr_key_stats` describe ONLY the conditional
//   distribution of rows satisfying `idx.predicate_sql`. Therefore a partial
//   index is consulted ONLY when `PredicateImplies(enclosing_conjuncts, pred)`
//   holds — preventing subset distributions from contaminating unrelated
//   queries. When an implied partial index matches, it is preferred over an
//   unconditional full expression index because `P(expr | pred)` yields more
//   accurate conditional selectivity inside `WHERE pred AND expr <op> c`.
template <typename Traits>
std::optional<double> TryEstimateExprIndexComparisonSelectivityT(
    const BoundBinaryExpr& bin, const typename Traits::Map& col_sources,
    const SelectivityConfig& sel_cfg) {
  if (sel_cfg.catalog == nullptr || !(*sel_cfg.catalog)) {
    return std::nullopt;
  }

  const bool supported_op =
      (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
       bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
       bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE ||
       bin.op == BinaryOp::LIKE);
  if (!supported_op || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundExpr* expr_side = nullptr;
  BinaryOp op = bin.op;
  std::optional<Value> const_val =
      ResolveConstantOrSampleParam(bin.right.get(), sel_cfg.sample_params);
  if (const_val.has_value()) {
    expr_side = bin.left.get();
  } else if (bin.op != BinaryOp::LIKE) {
    const_val =
        ResolveConstantOrSampleParam(bin.left.get(), sel_cfg.sample_params);
    if (const_val.has_value()) {
      expr_side = bin.right.get();
      op = FlipComparisonOp(bin.op);
    }
  }
  if (expr_side == nullptr || !const_val.has_value()) {
    return std::nullopt;
  }
  if (const_val->IsNull()) {
    return 0.0;
  }

  // Verify `expr_side` references at least one column of a single base scan
  // whose `TableStats` has non-empty `index_stats`, with no outer/subquery/
  // parameter/volatile constructs, and collect `(slot_idx, col_id)` pairs so
  // we reject post-projection reordered columns that no longer match base
  // table positions.
  bool valid = true;
  bool saw_col = false;
  uint32_t table_id = 0;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  uint64_t scan_instance_id = 0;
  const ColumnStatSource* sample_src = nullptr;
  std::vector<std::pair<uint32_t, uint32_t>> ref_slot_col_ids;

  VisitBoundExpr(*expr_side, [&](const BoundExpr& node) -> VisitControl {
    switch (node.kind) {
      case BoundExprKind::COLUMN_REF: {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
        typename Traits::Key key{};
        if (!Traits::ExtractKey(ref, &key)) {
          valid = false;
          return VisitControl::STOP;
        }
        const ColumnStatSource* src = Traits::Find(key, col_sources);
        if (src == nullptr || src->table_id == 0 || src->col_id == 0 ||
            src->table_stats == nullptr ||
            src->table_stats->index_stats.empty()) {
          valid = false;
          return VisitControl::STOP;
        }
        const uint64_t cur_tidx = ref.binding.IsValid()
                                      ? ref.binding.table_index
                                      : ColumnBinding::kInvalidTableIndex;
        const uint32_t cur_slot = ref.binding.IsValid()
                                      ? ref.binding.column_index
                                      : ref.col_idx;
        if (!saw_col) {
          saw_col = true;
          table_id = src->table_id;
          table_index = cur_tidx;
          scan_instance_id = src->scan_instance_id;
          sample_src = src;
        } else if (src->table_id != table_id || cur_tidx != table_index ||
                   src->scan_instance_id != scan_instance_id) {
          valid = false;
          return VisitControl::STOP;
        }
        ref_slot_col_ids.emplace_back(cur_slot, src->col_id);
        return VisitControl::CONTINUE;
      }

      case BoundExprKind::SUBQUERY:
      case BoundExprKind::OUTER_COLUMN_REF:
      case BoundExprKind::AGGREGATE:
      case BoundExprKind::GROUPING_FUNC:
      case BoundExprKind::GAPFILL_FUNC:
      case BoundExprKind::WINDOW:
      case BoundExprKind::PARAM:
        valid = false;
        return VisitControl::STOP;

      default:
        return VisitControl::CONTINUE;
    }
  });

  if (!valid || !saw_col || sample_src == nullptr) {
    return std::nullopt;
  }

  auto table_res = sel_cfg.catalog->GetTableById(table_id);
  if (!table_res.ok() || table_res.value() == nullptr) {
    return std::nullopt;
  }
  const TableCatalogEntry& table = *table_res.value();

  // Guard against post-projection / post-subquery column reordering (e.g.
  // `SELECT doc2 AS a, doc1 AS b FROM t LIMIT 500`): every referenced slot
  // MUST match the base table column's `col_id` at that exact index.
  for (const auto& [slot_idx, col_id] : ref_slot_col_ids) {
    if (slot_idx >= table.columns.size() ||
        table.columns[slot_idx].col_id != col_id) {
      return std::nullopt;
    }
  }

  const std::shared_ptr<const TableStats>& tbl_stats = sample_src->table_stats;
  const double table_rows = InferTableRows(*sample_src);

  std::unique_ptr<BoundExpr> canon_lhs =
      CanonicalizeExprForIndexMatch(*expr_side);
  std::unique_ptr<BoundExpr> canon_bin;
  const BoundExpr* single_env_ptr = nullptr;
  std::vector<const BoundExpr*> other_env;
  bool other_env_built = false;

  struct MatchedExprStat {
    const ColumnStats* cs = nullptr;
    LogicalType type{TypeId::SQL_NULL};
    double pop_rows = 1.0;
    double scale_factor = 1.0;
  };
  std::optional<MatchedExprStat> matched_partial;
  std::optional<MatchedExprStat> matched_full;

  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsBtree() || !idx.HasExpressions() ||
        idx.created_commit_ts > sel_cfg.snapshot_read_ts) {
      continue;
    }
    const IndexStats* is = tbl_stats->FindIndexStats(idx.index_id);
    if (is == nullptr || is->expr_key_stats.empty()) {
      continue;
    }

    double partial_scale = 1.0;
    if (idx.HasPredicate()) {
      auto pred_res = Binder::BindTableIndexExprSql(
          table, table_index, *idx.predicate_sql, *sel_cfg.catalog,
          /*require_boolean=*/true);
      if (!pred_res.ok()) {
        continue;
      }
      std::unique_ptr<BoundExpr> canon_pred =
          CanonicalizeExprForIndexMatch(*pred_res.value());

      if (!canon_bin) {
        canon_bin = CanonicalizeExprForIndexMatch(bin);
        single_env_ptr = canon_bin.get();
      }

      std::span<const BoundExpr* const> full_env;
      if (sel_cfg.enclosing_conjuncts != nullptr) {
        full_env = *sel_cfg.enclosing_conjuncts;
        if (!other_env_built) {
          other_env.reserve(sel_cfg.enclosing_conjuncts->size());
          for (const BoundExpr* ec : *sel_cfg.enclosing_conjuncts) {
            if (ec != nullptr && !BoundExprEquals(*ec, *canon_bin)) {
              other_env.push_back(ec);
            }
          }
          other_env_built = true;
        }
      } else {
        full_env = std::span<const BoundExpr* const>(&single_env_ptr, 1);
      }

      // Distinguish TWO valid partial-implication cases:
      //   1. Sibling conjuncts (`other_env`) ALREADY imply `canon_pred` (e.g.
      //      `WHERE active = true AND doc->>'city' = 'rare'`): sibling
      //      conjuncts already contribute `P(pred)`, so return unscaled
      //      conditional `P(expr <op> c | pred)` (`partial_scale = 1.0`).
      //   2. Only `full_env` (including `bin` itself) implies `canon_pred`
      //      (e.g. `WHERE doc->>'tier' = 'pro'` over `WHERE doc->>'tier' IS
      //      NOT NULL`): no sibling conjunct accounts for `P(pred)`, so scale
      //      conditional selectivity by `is->indexed_frac` to produce exact
      //      table-level `P(pred AND expr <op> c) = P(expr <op> c)`.
      const bool implied_by_others =
          !other_env.empty() && PredicateImplies(other_env, *canon_pred);
      const bool implied_by_full =
          implied_by_others || PredicateImplies(full_env, *canon_pred);
      if (!implied_by_full) {
        continue;
      }
      if (!implied_by_others) {
        partial_scale = std::clamp(is->indexed_frac, 0.0, 1.0);
      }
    }

    for (uint32_t k = 0; k < idx.key_columns.size(); ++k) {
      const IndexColumnDef& kc = idx.key_columns[k];
      if (!kc.is_expression) {
        continue;
      }
      const ColumnStats* expr_cs = is->FindExprKeyStats(k);
      if (expr_cs == nullptr) {
        continue;
      }

      auto key_res = Binder::BindTableIndexExprSql(
          table, table_index, kc.expr_sql, *sel_cfg.catalog,
          /*require_boolean=*/false);
      if (!key_res.ok()) {
        continue;
      }
      std::unique_ptr<BoundExpr> canon_key =
          CanonicalizeExprForIndexMatch(*key_res.value());
      if (!BoundExprEquals(*canon_lhs, *canon_key)) {
        continue;
      }

      const double pop_rows =
          idx.HasPredicate()
              ? std::max<double>(1.0, static_cast<double>(is->indexed_row_count))
              : table_rows;
      MatchedExprStat m{expr_cs, kc.expr_type, pop_rows, partial_scale};
      if (idx.HasPredicate()) {
        if (!matched_partial.has_value()) {
          matched_partial = m;
        }
      } else if (!matched_full.has_value()) {
        matched_full = m;
      }
      break;
    }
  }

  const std::optional<MatchedExprStat>& chosen =
      matched_partial.has_value() ? matched_partial : matched_full;
  if (!chosen.has_value() || chosen->cs == nullptr) {
    return std::nullopt;
  }

  const ColumnStats& cs = *chosen->cs;
  const LogicalType& key_type = chosen->type;
  const double pop_rows = chosen->pop_rows;
  const double scale = chosen->scale_factor;

  double raw_sel = 0.0;
  switch (op) {
    case BinaryOp::EQ:
      raw_sel =
          EstimateColumnEqualitySelectivity(cs, key_type, *const_val, pop_rows);
      break;

    case BinaryOp::NEQ: {
      const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
      raw_sel = std::clamp(non_null - EstimateColumnEqualitySelectivity(
                                          cs, key_type, *const_val, pop_rows),
                           0.0, 1.0);
      break;
    }

    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE: {
      ColumnStatSource syn;
      syn.col_type = key_type;
      syn.table_stats = tbl_stats;
      syn.col_stats = std::shared_ptr<const ColumnStats>(tbl_stats, &cs);
      ColumnIntervalAccum acc;
      if (!AccumulateRangeBound(syn, op, *const_val, &acc)) {
        raw_sel = std::clamp(1.0 - cs.null_frac, 0.0, 1.0) *
                  CostModel::kDefaultRangeSelectivity;
      } else if (acc.contradictory()) {
        return 0.0;
      } else {
        raw_sel = EstimateColumnRangeSelectivity(
            cs, key_type, acc.low_val(), acc.low_inc(), acc.high_val(),
            acc.high_inc(), pop_rows, LiveColumnRangeContext{});
      }
      break;
    }

    case BinaryOp::LIKE:
      if (bin.right != nullptr && bin.right->kind == BoundExprKind::CONSTANT &&
          const_val->Type().id == TypeId::TEXT) {
        raw_sel = EstimatePrefixLikeSelectivity(const_val->GetText(), &cs);
      } else {
        raw_sel = CostModel::kDefaultRangeSelectivity;
      }
      break;

    default:
      return std::nullopt;
  }
  return std::clamp(raw_sel * scale, 0.0, 1.0);
}

template <typename Traits>
double EstimateSingleComparisonSelectivityT(
    const typename Traits::Expr::Binary& bin,
    const typename Traits::Map& col_sources, SelectivityConfig sel_cfg = {}) {
  using ET = typename Traits::Expr;
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  if (auto jsonb_sel =
          TryEstimateJsonbOpSelectivity(bin, col_sources, sel_cfg);
      jsonb_sel.has_value()) {
    return *jsonb_sel;
  }

  auto cmp_opt = ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
  if (!cmp_opt.has_value()) {
    if constexpr (std::is_same_v<typename ET::Expr, BoundExpr>) {
      if (auto expr_sel = TryEstimateExprIndexComparisonSelectivityT<Traits>(
              bin, col_sources, sel_cfg);
          expr_sel.has_value()) {
        return *expr_sel;
      }
    }
    if (auto path_sel =
            TryEstimateJsonbPathEqSelectivity(bin, col_sources, sel_cfg);
        path_sel.has_value()) {
      return *path_sel;
    }
    const typename ET::ColumnRef* dyn_col = nullptr;
    BinaryOp dyn_op = bin.op;
    const auto* left_dyn_col =
        UnwrapCastColumnRefT<typename ET::Expr>(bin.left.get());
    if (left_dyn_col != nullptr && !HasLocalColumnRef(bin.right.get())) {
      dyn_col = left_dyn_col;
      // `col <op> dynamic_expr`
    } else {
      const auto* right_dyn_col =
          UnwrapCastColumnRefT<typename ET::Expr>(bin.right.get());
      if (right_dyn_col != nullptr && !HasLocalColumnRef(bin.left.get())) {
        dyn_col = right_dyn_col;
        dyn_op = FlipComparisonOp(bin.op);
      }
    }

    const ColumnStats* dyn_cs = nullptr;
    if (dyn_col != nullptr) {
      typename Traits::Key key{};
      if (Traits::ExtractKey(*dyn_col, &key)) {
        if (const ColumnStatSource* src = Traits::Find(key, col_sources);
            src != nullptr && src->col_stats != nullptr) {
          dyn_cs = src->col_stats.get();
        }
      }
    }
    return EstimateDynamicComparisonSelectivity(dyn_op, dyn_cs);
  }

  const ColComparisonT<Traits>& cmp = *cmp_opt;
  if (cmp.constant.IsNull()) {
    return 0.0;
  }

  const ColumnStatSource* src = Traits::Find(cmp.key, col_sources);
  const ColumnStats* cs = (src != nullptr && src->col_stats != nullptr)
                              ? src->col_stats.get()
                              : nullptr;

  switch (cmp.op) {
    case BinaryOp::EQ:
      return EstimateEqualitySelectivityT<Traits>(cmp.key, cmp.constant,
                                                  col_sources);

    case BinaryOp::NEQ: {
      const double non_null =
          (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
      return std::clamp(non_null - EstimateEqualitySelectivityT<Traits>(
                                       cmp.key, cmp.constant, col_sources),
                        0.0, 1.0);
    }

    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE: {
      if (cs == nullptr || src == nullptr) {
        return CostModel::kDefaultRangeSelectivity;
      }
      ColumnIntervalAccum acc;
      if (!AccumulateRangeBound(*src, cmp.op, cmp.constant, &acc)) {
        return std::clamp(1.0 - cs->null_frac, 0.0, 1.0) *
               CostModel::kDefaultRangeSelectivity;
      }
      if (acc.contradictory()) {
        return 0.0;
      }
      return EstimateColumnRangeSelectivity(
          *cs, InferStatColumnType(*src), acc.low_val(), acc.low_inc(),
          acc.high_val(), acc.high_inc(), InferTableRows(*src),
          BuildLiveRangeCtx(*src));
    }

    case BinaryOp::LIKE:
      if (bin.right != nullptr && bin.right->kind == ET::Kind::CONSTANT &&
          cmp.constant.Type().id == TypeId::TEXT) {
        return EstimatePrefixLikeSelectivity(cmp.constant.GetText(), cs);
      }
      return CostModel::kDefaultRangeSelectivity;

    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
      return CostModel::kDefaultRangeSelectivity;

    default:
      return CostModel::kDefaultOtherSelectivity;
  }
}

// Atomic MCV-evaluable predicate on one `col_id`, or an `OR`-disjunction of
// atomic predicates (e.g., `IN (...)` or `a = 1 OR b = 2`).
struct McvAtom {
  enum class Kind : uint8_t {
    CMP,
    IS_NULL,
    IS_NOT_NULL,
    ALWAYS_FALSE,
    ALWAYS_TRUE_NON_NULL,
  };

  uint32_t col_id = 0;
  Kind kind = Kind::ALWAYS_FALSE;
  BinaryOp op = BinaryOp::EQ;
  Value value;
};

struct McvClause {
  // True if ANY atom in `or_atoms` evaluates to true on the tuple.
  std::vector<McvAtom> or_atoms;
};

bool EvalMcvAtomOnTuple(
    const McvAtom& atom,
    const ankerl::unordered_dense::map<uint32_t, size_t>& cid_to_slot,
    const std::vector<Value>& tuple_vals) {
  const auto it = cid_to_slot.find(atom.col_id);
  if (it == cid_to_slot.end() || it->second >= tuple_vals.size()) {
    return false;
  }
  const Value& tv = tuple_vals[it->second];

  switch (atom.kind) {
    case McvAtom::Kind::ALWAYS_FALSE:
      return false;
    case McvAtom::Kind::IS_NULL:
      return tv.IsNull();
    case McvAtom::Kind::IS_NOT_NULL:
    case McvAtom::Kind::ALWAYS_TRUE_NON_NULL:
      return !tv.IsNull();
    case McvAtom::Kind::CMP: {
      if (tv.IsNull() || atom.value.IsNull()) {
        return false;
      }
      const int cmp = CompareCanonicalAsc(tv, atom.value);
      switch (atom.op) {
        case BinaryOp::EQ:
          return cmp == 0;
        case BinaryOp::NEQ:
          return cmp != 0;
        case BinaryOp::LT:
          return cmp < 0;
        case BinaryOp::LTE:
          return cmp <= 0;
        case BinaryOp::GT:
          return cmp > 0;
        case BinaryOp::GTE:
          return cmp >= 0;
        default:
          return false;
      }
    }
  }
  return false;
}

bool EvalMcvClauseOnTuple(
    const McvClause& clause,
    const ankerl::unordered_dense::map<uint32_t, size_t>& cid_to_slot,
    const std::vector<Value>& tuple_vals) {
  for (const McvAtom& atom : clause.or_atoms) {
    if (EvalMcvAtomOnTuple(atom, cid_to_slot, tuple_vals)) {
      return true;
    }
  }
  return false;
}

// PostgreSQL `mcv_clauselist_selectivity`: combines exact frequency over
// matching MCV tuples with the clamped non-MCV residual `simple_sel -
// mcv_basesel <= 1.0 - mcv_totalsel`.
double EvaluateMcvSelectivity(const ExtendedStatData& ext,
                              const std::vector<const McvClause*>& clauses,
                              double simple_sel) {
  ankerl::unordered_dense::map<uint32_t, size_t> cid_to_slot;
  cid_to_slot.reserve(ext.col_ids.size());
  for (size_t i = 0; i < ext.col_ids.size(); ++i) {
    cid_to_slot.emplace(ext.col_ids[i], i);
  }

  double mcv_sel = 0.0;
  double mcv_basesel = 0.0;
  double mcv_totalsel = 0.0;

  for (const MultiColMcvEntry& entry : ext.mcv) {
    mcv_totalsel += entry.freq;
    bool matches = true;
    for (const McvClause* cl : clauses) {
      if (cl == nullptr ||
          !EvalMcvClauseOnTuple(*cl, cid_to_slot, entry.values)) {
        matches = false;
        break;
      }
    }
    if (matches) {
      mcv_sel += entry.freq;
      mcv_basesel += entry.base_freq;
    }
  }

  const double non_mcv_cap = std::max(0.0, 1.0 - mcv_totalsel);
  const double other_sel =
      std::clamp(simple_sel - mcv_basesel, 0.0, non_mcv_cap);
  return std::clamp(mcv_sel + other_sel, 0.0, 1.0);
}

// Exponential backoff multi-predicate combination: sorts factors `< 1.0`
// ascending (`s_0 <= s_1 <= ...`) and multiplies `s_0 * s_1^(1/2) * s_2^(1/4)
// * ...`. Short-circuits immediately to `0.0` on any zero factor.
double CombineExponentialBackoff(const std::vector<double>& raw_factors) {
  std::vector<double> active;
  active.reserve(raw_factors.size());
  for (double f : raw_factors) {
    if (f <= 0.0) {
      return 0.0;
    }
    if (f < 1.0) {
      active.push_back(f);
    }
  }
  if (active.empty()) {
    return 1.0;
  }
  if (active.size() == 1) {
    return active[0];
  }

  std::sort(active.begin(), active.end());
  double result = 1.0;
  for (size_t i = 0; i < active.size(); ++i) {
    const double exp =
        std::ldexp(1.0, -static_cast<int>(std::min<size_t>(i, 16)));
    result *= std::pow(active[i], exp);
  }
  return std::clamp(result, 0.0, 1.0);
}

// Descriptor for one clause (or merged same-column range group) belonging to a
// single `(scan_instance_id, table_id)` scan occurrence.
struct TableClauseItem {
  std::vector<uint32_t> col_ids;  // Distinct referenced `col_id`s
  double single_sel = 1.0;
  bool is_equality = false;       // Single-column `col = const` or dynamic EQ
  std::optional<Value> eq_const;  // Non-null constant when `col = const`
  std::vector<McvClause> mcv_clauses;  // Non-empty iff fully MCV-evaluable
};

// Descriptor for one upstream pinned equality (`ColumnStatSource::pinned_constant`)
// on a sibling column of the same `(scan_instance_id, table_id)` (e.g., from a
// single-column `IndexScan` beneath a residual `Filter`).
struct PinnedPriorItem {
  uint32_t col_id = 0;
  double single_sel = 1.0;
  McvClause mcv_clause;
};

// Evaluates all clauses for one `(scan_instance_id, table_id)` scan instance
// using the 3-stage priority pipeline:
//   Stage 1: Multi-Column MCV (`mcv_clauselist_selectivity`)
//   Stage 2: Functional Dependencies (`dependencies_clauselist_selectivity`)
//   Stage 3: Exponential Backoff Fallback (`s_0 * s_1^(1/2) * s_2^(1/4) ...`)
// Conditioned on `priors` (`P(items | priors)`) when sibling pinned equalities
// exist from an upstream single-column `IndexScan`.
double EstimateSingleScanMultiColGroup(
    const TableStats* tbl_stats, const std::vector<TableClauseItem>& items,
    const std::vector<PinnedPriorItem>& priors, SelectivityConfig sel_cfg) {
  if (items.empty()) {
    return 1.0;
  }

  for (const TableClauseItem& it : items) {
    if (it.single_sel <= 0.0) {
      return 0.0;
    }
  }

  const size_t n_items = items.size();
  const size_t n_priors = priors.size();
  std::vector<bool> item_consumed(n_items, false);
  std::vector<bool> prior_consumed(n_priors, false);

  double total_sel = 1.0;

  // Check for contradictory constant equalities on the same `col_id` inside
  // `items` (e.g. `a = 1 AND a = 2`).
  {
    ankerl::unordered_dense::map<uint32_t, const Value*> eq_seen;
    for (const TableClauseItem& it : items) {
      if (it.is_equality && it.col_ids.size() == 1 && it.eq_const.has_value()) {
        const uint32_t cid = it.col_ids[0];
        auto [pos, ins] = eq_seen.emplace(cid, &(*it.eq_const));
        if (!ins && pos->second->Type() == it.eq_const->Type() &&
            CompareCanonicalAsc(*pos->second, *it.eq_const) != 0) {
          return 0.0;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 1: Multi-Column MCV (`mcv`)
  // ---------------------------------------------------------------------------
  if (sel_cfg.enable_extended_stats && tbl_stats != nullptr &&
      !tbl_stats->extended_stats.empty()) {
    ankerl::unordered_dense::set<uint32_t> used_mcv_stat_ids;

    while (true) {
      const ExtendedStatData* best_ext = nullptr;
      size_t best_col_cover = 0;
      size_t best_item_cover = 0;
      std::vector<size_t> best_item_idxs;
      std::vector<size_t> best_prior_idxs;

      for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
        if (ext.mcv.empty() || used_mcv_stat_ids.contains(ext.stat_id)) {
          continue;
        }
        ankerl::unordered_dense::set<uint32_t> ext_cids(ext.col_ids.begin(),
                                                        ext.col_ids.end());

        std::vector<size_t> matched_items;
        std::vector<size_t> matched_priors;
        ankerl::unordered_dense::set<uint32_t> covered_cols;

        for (size_t i = 0; i < n_items; ++i) {
          if (item_consumed[i] || items[i].mcv_clauses.empty() ||
              items[i].col_ids.empty()) {
            continue;
          }
          bool all_in = true;
          for (uint32_t cid : items[i].col_ids) {
            if (!ext_cids.contains(cid)) {
              all_in = false;
              break;
            }
          }
          if (all_in) {
            matched_items.push_back(i);
            for (uint32_t cid : items[i].col_ids) {
              covered_cols.insert(cid);
            }
          }
        }

        if (matched_items.empty()) {
          continue;
        }

        for (size_t p = 0; p < n_priors; ++p) {
          if (!prior_consumed[p] && ext_cids.contains(priors[p].col_id)) {
            matched_priors.push_back(p);
            covered_cols.insert(priors[p].col_id);
          }
        }

        if (covered_cols.size() < 2) {
          continue;
        }

        const bool better = (best_ext == nullptr) ||
                            (covered_cols.size() > best_col_cover) ||
                            (covered_cols.size() == best_col_cover &&
                             matched_items.size() > best_item_cover) ||
                            (covered_cols.size() == best_col_cover &&
                             matched_items.size() == best_item_cover &&
                             ext.stat_id < best_ext->stat_id);
        if (better) {
          best_ext = &ext;
          best_col_cover = covered_cols.size();
          best_item_cover = matched_items.size();
          best_item_idxs = std::move(matched_items);
          best_prior_idxs = std::move(matched_priors);
        }
      }

      if (best_ext == nullptr) {
        break;
      }

      used_mcv_stat_ids.insert(best_ext->stat_id);

      std::vector<const McvClause*> joint_clauses;
      double joint_simple = 1.0;
      for (size_t i : best_item_idxs) {
        for (const McvClause& cl : items[i].mcv_clauses) {
          joint_clauses.push_back(&cl);
        }
        joint_simple *= items[i].single_sel;
        item_consumed[i] = true;
      }

      std::vector<const McvClause*> prior_clauses;
      double prior_simple = 1.0;
      for (size_t p : best_prior_idxs) {
        joint_clauses.push_back(&priors[p].mcv_clause);
        prior_clauses.push_back(&priors[p].mcv_clause);
        joint_simple *= priors[p].single_sel;
        prior_simple *= priors[p].single_sel;
        prior_consumed[p] = true;
      }

      const double joint_sel =
          EvaluateMcvSelectivity(*best_ext, joint_clauses, joint_simple);
      if (prior_clauses.empty()) {
        total_sel *= joint_sel;
      } else {
        const double prior_sel =
            EvaluateMcvSelectivity(*best_ext, prior_clauses, prior_simple);
        const double cond_sel =
            (prior_sel > 0.0) ? std::clamp(joint_sel / prior_sel, 0.0, 1.0)
                              : 0.0;
        total_sel *= cond_sel;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 2: Functional Dependencies (`dependencies`)
  // ---------------------------------------------------------------------------
  if (sel_cfg.enable_extended_stats && tbl_stats != nullptr &&
      !tbl_stats->extended_stats.empty()) {
    // Any equality-constrained column (unpaid, prior pinned, or MCV-consumed)
    // can serve as a determinant `A`; only unpaid equalities can be reduced as
    // dependent `b`.
    ankerl::unordered_dense::set<uint32_t> all_eq_cols;
    ankerl::unordered_dense::map<uint32_t, std::vector<size_t>> unpaid_eq_items;
    ankerl::unordered_dense::map<uint32_t, double> unpaid_eq_sel;

    for (size_t i = 0; i < n_items; ++i) {
      if (items[i].is_equality && items[i].col_ids.size() == 1) {
        const uint32_t cid = items[i].col_ids[0];
        all_eq_cols.insert(cid);
        if (!item_consumed[i]) {
          unpaid_eq_items[cid].push_back(i);
          auto [it, ins] = unpaid_eq_sel.emplace(cid, items[i].single_sel);
          if (!ins) {
            it->second = std::min(it->second, items[i].single_sel);
          }
        }
      }
    }
    for (size_t p = 0; p < n_priors; ++p) {
      all_eq_cols.insert(priors[p].col_id);
    }

    if (!unpaid_eq_items.empty() && all_eq_cols.size() >= 2) {
      struct DepCandidate {
        std::vector<uint32_t> det;
        uint32_t dep = 0;
        double degree = 0.0;
        double dep_sel = 1.0;
      };

      std::vector<DepCandidate> candidates;
      for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
        for (const DependencyEntry& dep : ext.dependencies) {
          if (dep.degree <= 0.0 || !unpaid_eq_items.contains(dep.dep_col_id)) {
            continue;
          }
          bool all_det = true;
          for (uint32_t dcid : dep.det_col_ids) {
            if (!all_eq_cols.contains(dcid)) {
              all_det = false;
              break;
            }
          }
          if (all_det) {
            candidates.push_back(DepCandidate{
                dep.det_col_ids,
                dep.dep_col_id,
                dep.degree,
                unpaid_eq_sel[dep.dep_col_id],
            });
          }
        }
      }

      // Sort by highest `degree`, tie-breaking equal degrees by dropping the
      // LESS selective (larger `dep_sel`) column so the most selective column
      // remains the root determinant on 1:1 bijections.
      std::sort(candidates.begin(), candidates.end(),
                [](const DepCandidate& a, const DepCandidate& b) {
                  if (a.degree != b.degree)
                    return a.degree > b.degree;
                  if (a.dep_sel != b.dep_sel)
                    return a.dep_sel > b.dep_sel;
                  if (a.det.size() != b.det.size()) {
                    return a.det.size() < b.det.size();
                  }
                  if (a.det != b.det)
                    return a.det < b.det;
                  return a.dep < b.dep;
                });

      ankerl::unordered_dense::map<uint32_t, std::vector<uint32_t>> dep_edges;
      ankerl::unordered_dense::set<uint32_t> reduced_deps;
      ankerl::unordered_dense::set<uint32_t> dep_roots;

      auto would_create_cycle = [&](const std::vector<uint32_t>& det,
                                    uint32_t dep) -> bool {
        // Adding `det -> dep` creates a cycle iff `dep` can already reach any
        // `d in det` following `dep -> det` reverse edges (`dep_edges`).
        ankerl::unordered_dense::set<uint32_t> visited;
        std::vector<uint32_t> stack(det.begin(), det.end());
        while (!stack.empty()) {
          const uint32_t cur = stack.back();
          stack.pop_back();
          if (cur == dep) {
            return true;
          }
          if (!visited.insert(cur).second) {
            continue;
          }
          if (const auto it = dep_edges.find(cur); it != dep_edges.end()) {
            for (uint32_t prev : it->second) {
              stack.push_back(prev);
            }
          }
        }
        return false;
      };

      for (const DepCandidate& cand : candidates) {
        if (reduced_deps.contains(cand.dep)) {
          continue;
        }
        if (would_create_cycle(cand.det, cand.dep)) {
          continue;
        }

        const double cond_sel = std::clamp(
            cand.degree + (1.0 - cand.degree) * cand.dep_sel, 0.0, 1.0);
        total_sel *= cond_sel;
        reduced_deps.insert(cand.dep);
        dep_edges[cand.dep] = cand.det;

        for (size_t idx : unpaid_eq_items[cand.dep]) {
          item_consumed[idx] = true;
        }
        for (uint32_t dcid : cand.det) {
          dep_roots.insert(dcid);
        }
      }

      // Pay root determinants that participated in a dependency chain once and
      // mark them consumed so Stage 3 backoff does not re-dampen them.
      for (uint32_t root_cid : dep_roots) {
        if (reduced_deps.contains(root_cid)) {
          continue;
        }
        if (const auto it = unpaid_eq_items.find(root_cid);
            it != unpaid_eq_items.end()) {
          total_sel *= unpaid_eq_sel[root_cid];
          for (size_t idx : it->second) {
            item_consumed[idx] = true;
          }
        }
        for (size_t p = 0; p < n_priors; ++p) {
          if (priors[p].col_id == root_cid) {
            prior_consumed[p] = true;
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 3: Exponential Backoff Fallback (Unconsumed Per-Column Factors)
  // ---------------------------------------------------------------------------
  ankerl::unordered_dense::map<uint32_t, double> unpaid_by_col;
  std::vector<double> multi_col_unpaid;
  for (size_t i = 0; i < n_items; ++i) {
    if (item_consumed[i]) {
      continue;
    }
    if (items[i].col_ids.size() == 1) {
      const uint32_t cid = items[i].col_ids[0];
      auto [it, ins] = unpaid_by_col.emplace(cid, items[i].single_sel);
      if (!ins) {
        it->second *= items[i].single_sel;
      }
    } else {
      multi_col_unpaid.push_back(items[i].single_sel);
    }
  }

  std::vector<double> unpaid_factors;
  unpaid_factors.reserve(unpaid_by_col.size() + multi_col_unpaid.size());
  for (const auto& [cid, s] : unpaid_by_col) {
    (void)cid;
    unpaid_factors.push_back(s);
  }
  for (double s : multi_col_unpaid) {
    unpaid_factors.push_back(s);
  }

  if (!unpaid_factors.empty()) {
    if (!sel_cfg.enable_exponential_backoff) {
      for (double f : unpaid_factors) {
        total_sel *= f;
      }
    } else {
      // Prior-only consumption pass: mark sibling priors (`>= 2` pinned
      // columns) already accounted for by an upstream scan's MCV or functional
      // dependency statistics as consumed so Stage 3 backoff does not falsely
      // dampen an unrelated residual filter column against them.
      if (sel_cfg.enable_extended_stats && tbl_stats != nullptr &&
          !tbl_stats->extended_stats.empty() && n_priors >= 2) {
        // 1. Greedy prior-only MCV cover.
        ankerl::unordered_dense::set<uint32_t> prior_mcv_used;
        while (true) {
          const ExtendedStatData* best_ext = nullptr;
          std::vector<size_t> best_priors;
          for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
            if (ext.mcv.empty() || ext.col_ids.size() < 2 ||
                prior_mcv_used.contains(ext.stat_id)) {
              continue;
            }
            ankerl::unordered_dense::set<uint32_t> ext_cids(ext.col_ids.begin(),
                                                            ext.col_ids.end());
            std::vector<size_t> covered;
            for (size_t p = 0; p < n_priors; ++p) {
              if (!prior_consumed[p] && ext_cids.contains(priors[p].col_id)) {
                covered.push_back(p);
              }
            }
            if (covered.size() >= 2 &&
                (best_ext == nullptr || covered.size() > best_priors.size() ||
                 (covered.size() == best_priors.size() &&
                  ext.stat_id < best_ext->stat_id))) {
              best_ext = &ext;
              best_priors = std::move(covered);
            }
          }
          if (best_ext == nullptr) {
            break;
          }
          prior_mcv_used.insert(best_ext->stat_id);
          for (size_t p : best_priors) {
            prior_consumed[p] = true;
          }
        }

        // 2. Prior-only functional dependency cover (both dependent and root
        //    determinant priors are already paid in the upstream scan).
        ankerl::unordered_dense::map<uint32_t, size_t> unconsumed_prior_by_col;
        for (size_t p = 0; p < n_priors; ++p) {
          if (!prior_consumed[p]) {
            unconsumed_prior_by_col.emplace(priors[p].col_id, p);
          }
        }
        if (unconsumed_prior_by_col.size() >= 2) {
          ankerl::unordered_dense::set<uint32_t> prior_eq_cols;
          for (size_t p = 0; p < n_priors; ++p) {
            prior_eq_cols.insert(priors[p].col_id);
          }
          std::vector<size_t> dep_covered_priors;
          for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
            for (const DependencyEntry& dep : ext.dependencies) {
              if (dep.degree <= 0.0 ||
                  !unconsumed_prior_by_col.contains(dep.dep_col_id)) {
                continue;
              }
              bool all_det = true;
              for (uint32_t dcid : dep.det_col_ids) {
                if (!prior_eq_cols.contains(dcid)) {
                  all_det = false;
                  break;
                }
              }
              if (all_det) {
                dep_covered_priors.push_back(
                    unconsumed_prior_by_col[dep.dep_col_id]);
                for (uint32_t dcid : dep.det_col_ids) {
                  if (const auto dit = unconsumed_prior_by_col.find(dcid);
                      dit != unconsumed_prior_by_col.end()) {
                    dep_covered_priors.push_back(dit->second);
                  }
                }
              }
            }
          }
          for (size_t p : dep_covered_priors) {
            prior_consumed[p] = true;
          }
        }
      }

      std::vector<double> prior_factors;
      for (size_t p = 0; p < n_priors; ++p) {
        if (!prior_consumed[p]) {
          prior_factors.push_back(priors[p].single_sel);
        }
      }
      if (prior_factors.empty()) {
        total_sel *= CombineExponentialBackoff(unpaid_factors);
      } else {
        std::vector<double> combined = prior_factors;
        combined.insert(combined.end(), unpaid_factors.begin(),
                        unpaid_factors.end());
        const double p_bo = CombineExponentialBackoff(prior_factors);
        const double j_bo = CombineExponentialBackoff(combined);
        total_sel *= (p_bo > 0.0) ? std::clamp(j_bo / p_bo, 0.0, 1.0) : 0.0;
      }
    }
  }

  return std::clamp(total_sel, 0.0, 1.0);
}

// Builds a single `McvAtom` for a single-column comparison `col op const`
// using `CoerceConstantToColumnTypeForStats`.
std::optional<McvAtom> BuildMcvAtomForColConst(const ColumnStatSource& src,
                                               BinaryOp op, const Value& val) {
  if (src.table_id == 0 || val.IsNull()) {
    return std::nullopt;
  }
  if (op != BinaryOp::EQ && op != BinaryOp::NEQ && op != BinaryOp::LT &&
      op != BinaryOp::LTE && op != BinaryOp::GT && op != BinaryOp::GTE) {
    return std::nullopt;
  }
  const CoercedStatComparison coerced =
      CoerceConstantToColumnTypeForStats(val, InferStatColumnType(src), op);
  switch (coerced.kind) {
    case CoercedStatComparison::Kind::EXACT:
      return McvAtom{src.col_id, McvAtom::Kind::CMP, coerced.op, coerced.value};
    case CoercedStatComparison::Kind::ALWAYS_FALSE:
      return McvAtom{src.col_id, McvAtom::Kind::ALWAYS_FALSE, op, Value{}};
    case CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL:
      return McvAtom{src.col_id, McvAtom::Kind::ALWAYS_TRUE_NON_NULL, op,
                     Value{}};
    case CoercedStatComparison::Kind::UNCOERCIBLE:
      return std::nullopt;
  }
  return std::nullopt;
}

// Extracts an `McvClause` and owning `(scan_instance_id, table_id, col_ids)`
// from a single predicate (`col op const`, `col IS [NOT] NULL`, or bounded
// `OR` disjunction of atomic single-table predicates).
template <typename Traits>
bool TryExtractMcvClauseT(const typename Traits::Expr::Expr* expr,
                          const typename Traits::Map& col_sources,
                          SelectivityConfig sel_cfg, uint64_t* out_scan_id,
                          uint32_t* out_table_id,
                          std::vector<uint32_t>* out_col_ids,
                          McvClause* out_clause) {
  using ET = typename Traits::Expr;
  if (expr == nullptr) {
    return false;
  }

  if (expr->kind == ET::Kind::BINARY) {
    const auto& bin = static_cast<const typename ET::Binary&>(*expr);
    auto cmp_opt =
        ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
    if (!cmp_opt.has_value() || cmp_opt->constant.IsNull()) {
      return false;
    }
    const ColumnStatSource* src = Traits::Find(cmp_opt->key, col_sources);
    if (src == nullptr || src->scan_instance_id == 0 || src->table_id == 0) {
      return false;
    }
    auto atom = BuildMcvAtomForColConst(*src, cmp_opt->op, cmp_opt->constant);
    if (!atom.has_value()) {
      return false;
    }
    *out_scan_id = src->scan_instance_id;
    *out_table_id = src->table_id;
    out_col_ids->assign(1, src->col_id);
    out_clause->or_atoms.assign(1, std::move(*atom));
    return true;
  }

  if (expr->kind == ET::Kind::NULL_TEST) {
    const auto& nt = static_cast<const typename ET::NullTest&>(*expr);
    const auto* ref = UnwrapCastColumnRefT<typename ET::Expr>(nt.arg.get());
    if (ref == nullptr) {
      return false;
    }
    typename Traits::Key key{};
    if (!Traits::ExtractKey(*ref, &key)) {
      return false;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || src->scan_instance_id == 0 || src->table_id == 0) {
      return false;
    }
    *out_scan_id = src->scan_instance_id;
    *out_table_id = src->table_id;
    out_col_ids->assign(1, src->col_id);
    out_clause->or_atoms.assign(
        1, McvAtom{src->col_id,
                   (nt.op == NullTestOp::IS_NULL) ? McvAtom::Kind::IS_NULL
                                                  : McvAtom::Kind::IS_NOT_NULL,
                   BinaryOp::EQ, Value{}});
    return true;
  }

  if (expr->kind == ET::Kind::BOOL) {
    const auto& b = static_cast<const typename ET::Bool&>(*expr);
    if (b.op != BoolOp::OR || b.args.empty()) {
      return false;
    }
    uint64_t common_scan = 0;
    uint32_t common_tid = 0;
    ankerl::unordered_dense::set<uint32_t> cid_set;
    McvClause combined;

    // Flatten nested OR branches up to 128 atoms.
    std::vector<const typename ET::Expr*> stack;
    for (auto it = b.args.rbegin(); it != b.args.rend(); ++it) {
      stack.push_back(it->get());
    }
    while (!stack.empty()) {
      const typename ET::Expr* cur = stack.back();
      stack.pop_back();
      if (cur == nullptr) {
        return false;
      }
      if (cur->kind == ET::Kind::BOOL &&
          static_cast<const typename ET::Bool&>(*cur).op == BoolOp::OR) {
        const auto& inner = static_cast<const typename ET::Bool&>(*cur);
        for (auto it = inner.args.rbegin(); it != inner.args.rend(); ++it) {
          stack.push_back(it->get());
        }
        continue;
      }
      if (combined.or_atoms.size() >= 128) {
        return false;
      }
      uint64_t s_id = 0;
      uint32_t t_id = 0;
      std::vector<uint32_t> cids;
      McvClause leaf;
      if (!TryExtractMcvClauseT<Traits>(cur, col_sources, sel_cfg, &s_id, &t_id,
                                        &cids, &leaf) ||
          leaf.or_atoms.size() != 1) {
        return false;
      }
      if (common_scan == 0) {
        common_scan = s_id;
        common_tid = t_id;
      } else if (common_scan != s_id || common_tid != t_id) {
        return false;
      }
      for (uint32_t cid : cids) {
        cid_set.insert(cid);
      }
      combined.or_atoms.push_back(std::move(leaf.or_atoms[0]));
    }

    if (common_scan == 0 || combined.or_atoms.empty()) {
      return false;
    }
    *out_scan_id = common_scan;
    *out_table_id = common_tid;
    out_col_ids->assign(cid_set.begin(), cid_set.end());
    std::sort(out_col_ids->begin(), out_col_ids->end());
    *out_clause = std::move(combined);
    return true;
  }

  return false;
}

// Collects distinct `(scan_instance_id, table_id, col_id)` referenced by an
// arbitrary single-table expression (returning false if the expression touches
// zero columns, any column with `scan_instance_id == 0`, or `>= 2` scan
// instances).
template <typename Traits>
bool TryExtractSingleScanExprColsT(const typename Traits::Expr::Expr* expr,
                                   const typename Traits::Map& col_sources,
                                   uint64_t* out_scan_id,
                                   uint32_t* out_table_id,
                                   std::vector<uint32_t>* out_col_ids) {
  using ET = typename Traits::Expr;
  if (expr == nullptr) {
    return false;
  }
  uint64_t scan_id = 0;
  uint32_t tid = 0;
  bool valid = true;
  ankerl::unordered_dense::set<uint32_t> cids;

  ET::Visit(*expr, [&](const typename ET::Expr& e) {
    if (!valid || e.kind != ET::Kind::COLUMN_REF) {
      return;
    }
    const auto& ref = static_cast<const typename ET::ColumnRef&>(e);
    typename Traits::Key key{};
    if (!Traits::ExtractKey(ref, &key)) {
      valid = false;
      return;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || src->scan_instance_id == 0 || src->table_id == 0) {
      valid = false;
      return;
    }
    if (scan_id == 0) {
      scan_id = src->scan_instance_id;
      tid = src->table_id;
    } else if (scan_id != src->scan_instance_id || tid != src->table_id) {
      valid = false;
      return;
    }
    cids.insert(src->col_id);
  });

  if (!valid || scan_id == 0 || cids.empty()) {
    return false;
  }
  *out_scan_id = scan_id;
  *out_table_id = tid;
  out_col_ids->assign(cids.begin(), cids.end());
  std::sort(out_col_ids->begin(), out_col_ids->end());
  return true;
}

template <typename Traits>
double EstimateAndConjunctsSelectivityT(
    const std::vector<const typename Traits::Expr::Expr*>& conjuncts,
    const typename Traits::Map& col_sources, SelectivityConfig sel_cfg = {});

template <typename Traits>
double EstimateSelectivityT(const typename Traits::Expr::Expr* predicate,
                            const typename Traits::Map& col_sources,
                            SelectivityConfig sel_cfg = {}) {
  using ET = typename Traits::Expr;
  if (predicate == nullptr) {
    return 1.0;
  }

  switch (predicate->kind) {
    case ET::Kind::CONSTANT: {
      const Value& v =
          static_cast<const typename ET::Constant&>(*predicate).value;
      if (v.IsNull() || v.Type().id != TypeId::BOOLEAN) {
        return 0.0;
      }
      return v.GetBool() ? 1.0 : 0.0;
    }

    case ET::Kind::COLUMN_REF: {
      const auto& ref = static_cast<const typename ET::ColumnRef&>(*predicate);
      typename Traits::Key key{};
      if (Traits::ExtractKey(ref, &key)) {
        if (const ColumnStatSource* src = Traits::Find(key, col_sources);
            src != nullptr && src->col_stats != nullptr) {
          const double non_null =
              std::clamp(1.0 - src->col_stats->null_frac, 0.0, 1.0);
          return non_null * 0.5;
        }
      }
      return CostModel::kDefaultOtherSelectivity;
    }

    case ET::Kind::BOOL: {
      const auto& b = static_cast<const typename ET::Bool&>(*predicate);
      if (b.op == BoolOp::NOT) {
        if (b.args.empty()) {
          return CostModel::kDefaultOtherSelectivity;
        }
        return std::clamp(1.0 - EstimateSelectivityT<Traits>(
                                    b.args[0].get(), col_sources, sel_cfg),
                          0.0, 1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const typename ET::Expr*> conjuncts;
        CollectAndConjunctViewsT<typename ET::Expr>(predicate, &conjuncts);
        return EstimateAndConjunctsSelectivityT<Traits>(conjuncts, col_sources,
                                                        sel_cfg);
      }
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *= (1.0 - EstimateSelectivityT<Traits>(arg.get(), col_sources,
                                                         sel_cfg));
      }
      return std::clamp(1.0 - fail_prob, 0.0, 1.0);
    }

    case ET::Kind::NULL_TEST: {
      const auto& nt = static_cast<const typename ET::NullTest&>(*predicate);
      if (const auto* ref =
              UnwrapCastColumnRefT<typename ET::Expr>(nt.arg.get())) {
        typename Traits::Key key{};
        if (Traits::ExtractKey(*ref, &key)) {
          if (const ColumnStatSource* src = Traits::Find(key, col_sources);
              src != nullptr && src->col_stats != nullptr) {
            const double nf = std::clamp(src->col_stats->null_frac, 0.0, 1.0);
            return (nt.op == NullTestOp::IS_NULL) ? nf : (1.0 - nf);
          }
        }
      }
      return (nt.op == NullTestOp::IS_NULL)
                 ? CostModel::kDefaultNullTestSelectivity
                 : (1.0 - CostModel::kDefaultNullTestSelectivity);
    }

    case ET::Kind::BINARY:
      return EstimateSingleComparisonSelectivityT<Traits>(
          static_cast<const typename ET::Binary&>(*predicate), col_sources,
          sel_cfg);

    case ET::Kind::SCALAR_FUNC: {
      if (const auto jsonb_fn_sel = TryEstimateJsonbFuncSelectivity(
              static_cast<const typename ET::ScalarFunc&>(*predicate),
              col_sources, sel_cfg);
          jsonb_fn_sel.has_value()) {
        return *jsonb_fn_sel;
      }
      if (const auto spatial_fn_sel = TryEstimateSpatialFuncSelectivity(
              static_cast<const typename ET::ScalarFunc&>(*predicate),
              col_sources, sel_cfg);
          spatial_fn_sel.has_value()) {
        return *spatial_fn_sel;
      }
      return CostModel::kDefaultOtherSelectivity;
    }

    case ET::Kind::JSON_EXPR: {
      if (const auto json_expr_sel = TryEstimateJsonExprSelectivity(
              static_cast<const typename ET::JsonExpr&>(*predicate),
              col_sources, sel_cfg);
          json_expr_sel.has_value()) {
        return *json_expr_sel;
      }
      return CostModel::kDefaultOtherSelectivity;
    }

    default:
      return CostModel::kDefaultOtherSelectivity;
  }
}

template <typename Traits>
double EstimateAndConjunctsSelectivityT(
    const std::vector<const typename Traits::Expr::Expr*>& conjuncts,
    const typename Traits::Map& col_sources, SelectivityConfig sel_cfg) {
  using ET = typename Traits::Expr;
  if (conjuncts.empty()) {
    return 1.0;
  }

  struct RangeGroupAccum {
    ColumnIntervalAccum interval;
    std::vector<McvClause> raw_mcv_clauses;
  };

  ankerl::unordered_dense::map<typename Traits::Key, RangeGroupAccum> intervals;
  std::vector<const typename ET::Expr*> non_range_conjuncts;
  non_range_conjuncts.reserve(conjuncts.size());

  // 1. Merge same-column range bounds (`<`, `<=`, `>`, `>=`) into tight
  //    single-column intervals while retaining raw MCV clauses for Stage 1.
  for (const typename ET::Expr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == ET::Kind::BINARY) {
      const auto& bin = static_cast<const typename ET::Binary&>(*c);
      auto cmp_opt =
          ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE)) {
        const ColumnStatSource* src = Traits::Find(cmp_opt->key, col_sources);
        if (src != nullptr && src->col_stats != nullptr) {
          auto& grp = intervals[cmp_opt->key];
          if (AccumulateRangeBound(*src, cmp_opt->op, cmp_opt->constant,
                                   &grp.interval)) {
            if (auto atom = BuildMcvAtomForColConst(*src, cmp_opt->op,
                                                    cmp_opt->constant);
                atom.has_value()) {
              grp.raw_mcv_clauses.push_back(McvClause{{std::move(*atom)}});
            }
            continue;
          }
        }
      }
    }

    non_range_conjuncts.push_back(c);
  }

  struct ScanGroup {
    uint64_t scan_id = 0;
    uint32_t table_id = 0;
    const TableStats* tbl_stats = nullptr;
    std::vector<TableClauseItem> items;
    ankerl::unordered_dense::set<uint32_t> constrained_col_ids;
  };

  ankerl::unordered_dense::map<uint64_t, ScanGroup> scan_groups;
  double ungrouped_sel = 1.0;

  auto get_or_create_group = [&](uint64_t scan_id, uint32_t tid,
                                 const TableStats* ts) -> ScanGroup& {
    auto [it, ins] =
        scan_groups.emplace(scan_id, ScanGroup{scan_id, tid, ts, {}, {}});
    if (!ins && it->second.tbl_stats == nullptr && ts != nullptr) {
      it->second.tbl_stats = ts;
    }
    return it->second;
  };

  // 2. Add merged same-column ranges into their scan-instance groups.
  for (auto& [key, grp] : intervals) {
    if (!grp.interval.touched) {
      continue;
    }
    if (grp.interval.contradictory()) {
      return 0.0;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || src->col_stats == nullptr) {
      continue;
    }
    const double r_sel = EstimateColumnRangeSelectivity(
        *src->col_stats, InferStatColumnType(*src), grp.interval.low_val(),
        grp.interval.low_inc(), grp.interval.high_val(),
        grp.interval.high_inc(), InferTableRows(*src), BuildLiveRangeCtx(*src));

    if (src->scan_instance_id != 0 && src->table_id != 0) {
      const TableStats* ts = src->table_stats.get();
      ScanGroup& sg =
          get_or_create_group(src->scan_instance_id, src->table_id, ts);
      TableClauseItem item;
      item.col_ids = {src->col_id};
      item.single_sel = r_sel;
      item.is_equality = false;
      item.mcv_clauses = std::move(grp.raw_mcv_clauses);
      sg.constrained_col_ids.insert(src->col_id);
      sg.items.push_back(std::move(item));
    } else {
      ungrouped_sel *= r_sel;
    }
  }

  // 3. Classify remaining conjuncts into per-scan-instance groups vs
  //    cross-table / constant ungrouped conjuncts.
  //    When evaluating `BoundExpr` conjuncts on tables that carry collected
  //    `IndexStats`, canonicalize all enclosing conjuncts once so partial-index
  //    expression stats can safely verify `PredicateImplies(enclosing, pred)`.
  SelectivityConfig conjunct_sel_cfg = sel_cfg;
  std::vector<std::unique_ptr<BoundExpr>> owned_canon_conjuncts;
  std::vector<const BoundExpr*> canon_conjunct_ptrs;
  if constexpr (std::is_same_v<typename ET::Expr, BoundExpr>) {
    if (sel_cfg.enclosing_conjuncts == nullptr && sel_cfg.catalog != nullptr &&
        *sel_cfg.catalog) {
      bool any_index_stats = false;
      Traits::ForEachSource(col_sources, [&](const ColumnStatSource& src) {
        if (!any_index_stats && src.table_stats != nullptr &&
            !src.table_stats->index_stats.empty()) {
          any_index_stats = true;
        }
      });
      if (any_index_stats) {
        owned_canon_conjuncts.reserve(conjuncts.size());
        canon_conjunct_ptrs.reserve(conjuncts.size());
        for (const BoundExpr* c : conjuncts) {
          if (c != nullptr) {
            owned_canon_conjuncts.push_back(CanonicalizeExprForIndexMatch(*c));
            canon_conjunct_ptrs.push_back(owned_canon_conjuncts.back().get());
          }
        }
        conjunct_sel_cfg.enclosing_conjuncts = &canon_conjunct_ptrs;
      }
    }
  }

  for (const typename ET::Expr* c : non_range_conjuncts) {
    const double c_sel =
        EstimateSelectivityT<Traits>(c, col_sources, conjunct_sel_cfg);

    uint64_t scan_id = 0;
    uint32_t tid = 0;
    std::vector<uint32_t> cids;
    McvClause mcv_cl;
    const bool has_mcv = TryExtractMcvClauseT<Traits>(
        c, col_sources, sel_cfg, &scan_id, &tid, &cids, &mcv_cl);

    if (!has_mcv && !TryExtractSingleScanExprColsT<Traits>(
                        c, col_sources, &scan_id, &tid, &cids)) {
      ungrouped_sel *= c_sel;
      continue;
    }

    // Locate `TableStats*` from any column of this scan instance.
    const TableStats* ts = nullptr;
    Traits::ForEachSource(col_sources, [&](const ColumnStatSource& src) {
      if (ts == nullptr && src.scan_instance_id == scan_id &&
          src.table_id == tid && src.table_stats != nullptr) {
        ts = src.table_stats.get();
      }
    });

    ScanGroup& sg = get_or_create_group(scan_id, tid, ts);
    TableClauseItem item;
    item.col_ids = cids;
    item.single_sel = c_sel;

    if (c->kind == ET::Kind::BINARY) {
      const auto& bin = static_cast<const typename ET::Binary&>(*c);
      auto cmp_opt =
          ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
      if (cmp_opt.has_value() && cmp_opt->op == BinaryOp::EQ &&
          !cmp_opt->constant.IsNull() && cids.size() == 1) {
        item.is_equality = true;
        item.eq_const = cmp_opt->constant;
      }
    }
    if (has_mcv) {
      item.mcv_clauses.push_back(std::move(mcv_cl));
    }

    for (uint32_t cid : cids) {
      sg.constrained_col_ids.insert(cid);
    }
    sg.items.push_back(std::move(item));
  }

  // 4. Evaluate each scan-instance group with sibling `pinned_constant`
  //    conditioning (split `IndexScan + Filter` parity).
  double grouped_sel = 1.0;
  for (const auto& [scan_id, sg] : scan_groups) {
    std::vector<PinnedPriorItem> priors;
    ankerl::unordered_dense::set<uint32_t> seen_prior_cids;

    Traits::ForEachSource(col_sources, [&](const ColumnStatSource& src) {
      if (src.scan_instance_id != scan_id || src.table_id != sg.table_id ||
          !src.pinned_constant.has_value() ||
          sg.constrained_col_ids.contains(src.col_id) ||
          !seen_prior_cids.insert(src.col_id).second) {
        return;
      }
      auto atom =
          BuildMcvAtomForColConst(src, BinaryOp::EQ, *src.pinned_constant);
      if (!atom.has_value()) {
        return;
      }
      double p_sel = CostModel::kDefaultEqSelectivity;
      if (src.col_stats != nullptr) {
        p_sel = EstimateColumnEqualitySelectivity(
            *src.col_stats, InferStatColumnType(src), *src.pinned_constant,
            InferTableRows(src));
      }
      priors.push_back(
          PinnedPriorItem{src.col_id, p_sel, McvClause{{std::move(*atom)}}});
    });

    grouped_sel *= EstimateSingleScanMultiColGroup(sg.tbl_stats, sg.items,
                                                   priors, sel_cfg);
  }

  return std::clamp(ungrouped_sel * grouped_sel, 0.0, 1.0);
}

template <typename ExprT>
double EstimateSingleRangeSelectivityT(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const IndexScanRangeT<ExprT>& rng,
    const std::shared_ptr<const TableStats>& tbl_stats, double base_rows,
    SelectivityConfig sel_cfg, const LiveTableStatsView* live_stats,
    const IndexCatalogEntry* index = nullptr) {
  // Unbounded full-index scan (`ORDER BY` / `MergeJoin` index scan) always
  // covers 100% of the index regardless of whether table stats exist yet.
  if (!rng.is_point_lookup && rng.eq_prefix_exprs.empty() &&
      !rng.range_low.has_value() && !rng.range_high.has_value() &&
      !rng.exclude_range_col_nulls) {
    return 1.0;
  }

  // Any SQL NULL constant (or NULL PSP sample parameter) in an equality prefix
  // or range bound can never match a B-tree key under SQL 3VL comparisons,
  // yielding 0.0 selectivity even when table statistics are absent.
  auto is_null_bound = [&](const ExprT* e) {
    auto val = ResolveConstantOrSampleParam(e, sel_cfg.sample_params);
    return val.has_value() && val->IsNull();
  };
  for (const auto& eq_expr : rng.eq_prefix_exprs) {
    if (is_null_bound(eq_expr.get())) {
      return 0.0;
    }
  }
  if ((rng.range_low.has_value() && is_null_bound(rng.range_low->expr.get())) ||
      (rng.range_high.has_value() &&
       is_null_bound(rng.range_high->expr.get()))) {
    return 0.0;
  }

  const uint64_t eff_rows_u64 =
      (live_stats != nullptr && live_stats->base != nullptr)
          ? live_stats->EffectiveRowCount()
          : (tbl_stats != nullptr ? tbl_stats->row_count : uint64_t{0});
  if (!tbl_stats || eff_rows_u64 == 0) {
    if (rng.is_point_lookup) {
      return 0.01;
    }
    if (!rng.range_low.has_value() && !rng.range_high.has_value() &&
        rng.eq_prefix_exprs.empty() && rng.exclude_range_col_nulls) {
      if (!key_cols.empty() && key_cols[0] < table.columns.size() &&
          !table.columns[key_cols[0]].nullable) {
        return 1.0;
      }
      return 0.95;
    }
    if (rng.range_low.has_value() || rng.range_high.has_value()) {
      if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
              rng.range_low, rng.range_high, nullptr);
          text_sel.has_value()) {
        return *text_sel;
      }
    }
    return CostModel::kDefaultRangeSelectivity;
  }

  // Filter `extended_stats` against `table.extended_stats` for RYOW safety
  // (zero-copy fast path whenever all extended stats remain visible).
  const std::shared_ptr<const TableStats> filtered_stats =
      FilterExtendedStatsForTable(table, tbl_stats);

  // Resolve per-index expression-key `IndexStats` when available. For a partial
  // index, `expr_key_stats` describe the conditional distribution over
  // `indexed_row_count`, whereas plain columns describe the full table.
  const IndexStats* idx_stats =
      (index != nullptr && filtered_stats != nullptr)
          ? filtered_stats->FindIndexStats(index->index_id)
          : nullptr;
  const double expr_pop_rows =
      (index != nullptr && index->HasPredicate() && idx_stats != nullptr)
          ? static_cast<double>(std::max<uint64_t>(1, idx_stats->indexed_row_count))
          : base_rows;

  auto resolve_key_stats =
      [&](size_t pos, const ColumnStats** out_cs, LogicalType* out_type,
          double* out_pop_rows, bool* out_is_plain_col) {
        const uint32_t col_idx = key_cols[pos];
        if (col_idx < table.columns.size()) {
          *out_is_plain_col = true;
          *out_cs =
              FindColumnStats(*filtered_stats, table.columns[col_idx].col_id);
          *out_type = table.columns[col_idx].type;
          *out_pop_rows = base_rows;
          return;
        }
        *out_is_plain_col = false;
        if (index != nullptr && pos < index->key_columns.size() &&
            index->key_columns[pos].is_expression) {
          *out_cs = (idx_stats != nullptr)
                        ? idx_stats->FindExprKeyStats(static_cast<uint32_t>(pos))
                        : nullptr;
          *out_type = index->key_columns[pos].expr_type;
          *out_pop_rows = expr_pop_rows;
          return;
        }
        *out_cs = nullptr;
        *out_type = LogicalType{TypeId::SQL_NULL};
        *out_pop_rows = base_rows;
      };

  std::vector<TableClauseItem> items;
  items.reserve(rng.eq_prefix_exprs.size() + 1);

  for (size_t i = 0; i < rng.eq_prefix_exprs.size() && i < key_cols.size();
       ++i) {
    const ColumnStats* cs = nullptr;
    LogicalType key_type{TypeId::SQL_NULL};
    double key_pop_rows = base_rows;
    bool valid_col = false;
    resolve_key_stats(i, &cs, &key_type, &key_pop_rows, &valid_col);
    const uint32_t col_idx = key_cols[i];

    double eq_sel = CostModel::kDefaultEqSelectivity;
    TableClauseItem item;
    item.is_equality = true;
    if (valid_col) {
      item.col_ids = {table.columns[col_idx].col_id};
    }

    const ExprT* eq_expr = rng.eq_prefix_exprs[i].get();
    if (cs != nullptr) {
      if (auto eq_val_opt =
              ResolveConstantOrSampleParam(eq_expr, sel_cfg.sample_params);
          eq_val_opt.has_value()) {
        const Value& eq_val = *eq_val_opt;
        eq_sel = EstimateColumnEqualitySelectivity(*cs, key_type, eq_val,
                                                   key_pop_rows);
        item.eq_const = eq_val;

        if (valid_col) {
          ColumnStatSource syn;
          syn.col_type = key_type;
          syn.table_id = table.table_id;
          syn.col_id = table.columns[col_idx].col_id;
          if (auto atom = BuildMcvAtomForColConst(syn, BinaryOp::EQ, eq_val);
              atom.has_value()) {
            item.mcv_clauses.push_back(McvClause{{std::move(*atom)}});
          }
        }
      } else {
        // Dynamic non-constant equality (e.g., composite `INLJ` probe
        // `inner.c1 = outer.c1 AND inner.c2 = outer.c2`): participates in
        // Stage 2 (`dependencies`) and Stage 3 (`exponential_backoff`).
        const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
        const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
        eq_sel = std::clamp(non_null / ndv, 0.0, 1.0);
      }
    }

    item.single_sel = eq_sel;
    items.push_back(std::move(item));
  }

  const size_t range_pos = rng.eq_prefix_exprs.size();
  if ((rng.range_low.has_value() || rng.range_high.has_value()) &&
      range_pos < key_cols.size()) {
    const ColumnStats* cs = nullptr;
    LogicalType col_type{TypeId::SQL_NULL};
    double key_pop_rows = base_rows;
    bool valid_col = false;
    resolve_key_stats(range_pos, &cs, &col_type, &key_pop_rows, &valid_col);
    const uint32_t col_idx = key_cols[range_pos];
    const bool has_hist_or_mcv =
        (cs != nullptr && (!cs->histogram_bounds.empty() || !cs->mcv.empty()));

    TableClauseItem rng_item;
    if (valid_col) {
      rng_item.col_ids = {table.columns[col_idx].col_id};
    }

    bool handled_text_prefix = false;
    if (!has_hist_or_mcv) {
      if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
              rng.range_low, rng.range_high, cs);
          text_sel.has_value()) {
        rng_item.single_sel = *text_sel;
        handled_text_prefix = true;
      }
    }

    if (!handled_text_prefix) {
      if (cs != nullptr) {
        ColumnStatSource synthetic_src;
        synthetic_src.col_type = col_type;
        synthetic_src.table_stats = filtered_stats;
        synthetic_src.col_stats =
            std::shared_ptr<const ColumnStats>(filtered_stats, cs);
        synthetic_src.table_id = table.table_id;
        synthetic_src.col_id = valid_col ? table.columns[col_idx].col_id : 0u;

        ColumnIntervalAccum acc;
        bool dynamic_or_uncoercible = false;

        if (rng.range_low.has_value()) {
          if (auto v_opt = ResolveConstantOrSampleParam(
                  rng.range_low->expr.get(), sel_cfg.sample_params);
              v_opt.has_value()) {
            const Value& v = *v_opt;
            const BinaryOp op =
                rng.range_low->inclusive ? BinaryOp::GTE : BinaryOp::GT;
            if (v.IsNull()) {
              return 0.0;
            }
            if (!AccumulateRangeBound(synthetic_src, op, v, &acc)) {
              dynamic_or_uncoercible = true;
            } else if (valid_col) {
              if (auto atom = BuildMcvAtomForColConst(synthetic_src, op, v);
                  atom.has_value()) {
                rng_item.mcv_clauses.push_back(McvClause{{std::move(*atom)}});
              }
            }
          } else {
            dynamic_or_uncoercible = true;
          }
        }

        if (rng.range_high.has_value()) {
          if (auto v_opt = ResolveConstantOrSampleParam(
                  rng.range_high->expr.get(), sel_cfg.sample_params);
              v_opt.has_value()) {
            const Value& v = *v_opt;
            const BinaryOp op =
                rng.range_high->inclusive ? BinaryOp::LTE : BinaryOp::LT;
            if (v.IsNull()) {
              return 0.0;
            }
            if (!AccumulateRangeBound(synthetic_src, op, v, &acc)) {
              dynamic_or_uncoercible = true;
            } else if (valid_col) {
              if (auto atom = BuildMcvAtomForColConst(synthetic_src, op, v);
                  atom.has_value()) {
                rng_item.mcv_clauses.push_back(McvClause{{std::move(*atom)}});
              }
            }
          } else {
            dynamic_or_uncoercible = true;
          }
        }

        if (acc.contradictory()) {
          return 0.0;
        }
        if (dynamic_or_uncoercible) {
          const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
          rng_item.single_sel = std::clamp(
              non_null * CostModel::kDefaultRangeSelectivity, 0.0, 1.0);
          rng_item.mcv_clauses.clear();
        } else {
          LiveColumnRangeContext live_ctx;
          if (valid_col && filtered_stats != nullptr &&
              filtered_stats->row_count > 0) {
            live_ctx.base_table_rows =
                static_cast<double>(filtered_stats->row_count);
          }
          if (valid_col && live_stats != nullptr) {
            live_ctx.live_row_delta = live_stats->live_row_delta;
            const bool is_leading_pk = !table.has_hidden_rowid &&
                                       !table.pk_col_indices.empty() &&
                                       table.pk_col_indices[0] == col_idx;
            if (is_leading_pk) {
              if (live_stats->live_min_pk_key.has_value()) {
                live_ctx.live_min_pk_key = &(*live_stats->live_min_pk_key);
              }
              if (live_stats->live_max_pk_key.has_value()) {
                live_ctx.live_max_pk_key = &(*live_stats->live_max_pk_key);
              }
            }
          }
          rng_item.single_sel = EstimateColumnRangeSelectivity(
              *cs, col_type, acc.low_val(), acc.low_inc(), acc.high_val(),
              acc.high_inc(), key_pop_rows, live_ctx);
        }
      } else {
        rng_item.single_sel = CostModel::kDefaultRangeSelectivity;
      }
    }

    items.push_back(std::move(rng_item));
  } else if (rng.exclude_range_col_nulls && range_pos < key_cols.size()) {
    const ColumnStats* cs = nullptr;
    LogicalType col_type{TypeId::SQL_NULL};
    double key_pop_rows = base_rows;
    bool valid_col = false;
    resolve_key_stats(range_pos, &cs, &col_type, &key_pop_rows, &valid_col);
    const uint32_t col_idx = key_cols[range_pos];
    TableClauseItem nn_item;
    if (valid_col) {
      nn_item.col_ids = {table.columns[col_idx].col_id};
    }
    nn_item.single_sel =
        (cs != nullptr)
            ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0)
            : ((valid_col && !table.columns[col_idx].nullable) ? 1.0 : 0.95);
    items.push_back(std::move(nn_item));
  }

  double sel = 1.0;
  if (items.size() == 1) {
    sel = items[0].single_sel;
  } else if (items.size() >= 2) {
    sel = EstimateSingleScanMultiColGroup(filtered_stats.get(), items, {},
                                          sel_cfg);
  }

  if (rng.is_point_lookup && base_rows > 0.0) {
    sel = std::min(sel, 1.0 / base_rows);
  }
  return std::clamp(sel, 0.0, 1.0);
}

}  // namespace

double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const IndexScanRange& rng,
    const std::shared_ptr<const TableStats>& tbl_stats, double base_rows,
    SelectivityConfig sel_cfg, const LiveTableStatsView* live_stats,
    const IndexCatalogEntry* index) {
  return EstimateSingleRangeSelectivityT<BoundExpr>(
      table, key_cols, rng, tbl_stats, base_rows, sel_cfg, live_stats, index);
}

double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const PhysicalIndexScanRange& rng,
    const std::shared_ptr<const TableStats>& tbl_stats, double base_rows,
    SelectivityConfig sel_cfg, const LiveTableStatsView* live_stats,
    const IndexCatalogEntry* index) {
  return EstimateSingleRangeSelectivityT<PhysicalExpr>(
      table, key_cols, rng, tbl_stats, base_rows, sel_cfg, live_stats, index);
}

double EstimateSelectivityPhysical(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return EstimateSelectivityT<PhysicalColLookup>(predicate, col_sources,
                                                 sel_cfg);
}

double EstimateSelectivityPhysical(
    const PhysicalExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return EstimateSelectivityT<PhysicalExprColLookup>(predicate, col_sources,
                                                     sel_cfg);
}

double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return EstimateAndConjunctsSelectivityT<PhysicalColLookup>(
      conjuncts, col_sources, sel_cfg);
}

double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const PhysicalExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return EstimateAndConjunctsSelectivityT<PhysicalExprColLookup>(
      conjuncts, col_sources, sel_cfg);
}

double EstimateSelectivityLogical(const BoundExpr* predicate,
                                  const LogicalColumnStatMap& col_sources,
                                  SelectivityConfig sel_cfg) {
  return EstimateSelectivityT<LogicalColLookup>(predicate, col_sources,
                                                sel_cfg);
}

double EstimateAndConjunctsSelectivityLogical(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources, SelectivityConfig sel_cfg) {
  return EstimateAndConjunctsSelectivityT<LogicalColLookup>(
      conjuncts, col_sources, sel_cfg);
}

}  // namespace rocksql::optimizer_detail
