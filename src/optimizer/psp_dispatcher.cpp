// =============================================================================
// optimizer/psp_dispatcher.cpp — Parameter-Sensitive Plan Cache (PSP) Analysis
// =============================================================================

#include "optimizer/psp_dispatcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {

namespace {

using optimizer_detail::FindColumnStats;
using optimizer_detail::FlipComparisonOp;

const BoundParamExpr* UnwrapCastParamExpr(const BoundExpr* expr) noexcept {
  while (expr != nullptr && expr->kind == BoundExprKind::CAST) {
    expr = static_cast<const BoundCastExpr*>(expr)->arg.get();
  }
  if (expr != nullptr && expr->kind == BoundExprKind::PARAM) {
    return static_cast<const BoundParamExpr*>(expr);
  }
  return nullptr;
}

bool IsSupportedPspOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::LT || op == BinaryOp::LTE ||
         op == BinaryOp::GT || op == BinaryOp::GTE;
}

bool IsLeadingIndexedColumn(const TableCatalogEntry& table, uint32_t col_idx,
                            uint64_t snapshot_read_ts) noexcept {
  if (!table.has_hidden_rowid && !table.pk_col_indices.empty() &&
      table.pk_col_indices[0] == col_idx) {
    return true;
  }
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (idx.created_commit_ts <= snapshot_read_ts && !idx.key_columns.empty() &&
        idx.key_columns[0].col_idx == col_idx) {
      return true;
    }
  }
  return false;
}

bool ColumnPassesSkewOrRangeCriterion(const ColumnStats& cs,
                                      BinaryOp op) noexcept {
  if (op == BinaryOp::EQ) {
    if (cs.mcv.empty()) {
      return false;
    }
    const double max_mcv_freq = cs.mcv.front().freq;
    if (max_mcv_freq >= PspStatementProfile::kMinMcvFreq) {
      return true;
    }
    double sum_mcv = 0.0;
    for (const McvEntry& e : cs.mcv) {
      sum_mcv += e.freq;
    }
    const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
    const double rem_mass = std::max(0.0, non_null - sum_mcv);
    if (rem_mass > 1e-12) {
      const double rem_ndv = std::max(
          1.0, static_cast<double>(cs.ndv) - static_cast<double>(cs.mcv.size()));
      const double non_mcv_avg = rem_mass / rem_ndv;
      if (non_mcv_avg > 0.0 &&
          max_mcv_freq >= PspStatementProfile::kMinMcvSkewRatio * non_mcv_avg) {
        return true;
      }
    } else if (cs.mcv.size() >= 2 && cs.mcv.back().freq > 0.0 &&
               max_mcv_freq >=
                   PspStatementProfile::kMinMcvSkewRatio * cs.mcv.back().freq) {
      return true;
    }
    return false;
  }

  // Range predicate (`LT`, `LTE`, `GT`, `GTE`): require an equi-depth
  // histogram with at least 2 boundary points.
  return cs.histogram_bounds.size() >= 2;
}

struct RawCandidate {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  uint32_t table_id = 0;
  uint32_t col_id = 0;
  LogicalType col_type{TypeId::INVALID};
  LogicalType cmp_type{TypeId::INVALID};
  uint32_t param_idx = 0;
  BinaryOp op = BinaryOp::EQ;
  bool is_leading_pk = false;
};

struct ScopeContext {
  ankerl::unordered_dense::map<uint64_t, const TableCatalogEntry*> base_tables;
  size_t base_table_count = 0;
};

void CollectScopeBaseTables(const BoundTableRef* ref, ScopeContext* scope) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& bt = static_cast<const BoundBaseTableRef&>(*ref);
      if (bt.table != nullptr &&
          bt.table_index != ColumnBinding::kInvalidTableIndex) {
        scope->base_tables[bt.table_index] = bt.table.get();
        ++scope->base_table_count;
      }
      break;
    }
    case BoundTableRefKind::JOIN: {
      const auto& jr = static_cast<const BoundJoinRef&>(*ref);
      CollectScopeBaseTables(jr.left.get(), scope);
      CollectScopeBaseTables(jr.right.get(), scope);
      break;
    }
    case BoundTableRefKind::SUBQUERY:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::TABLE_FUNC:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      break;
  }
}

void AnalyzeBoundSelect(const BoundSelect& sel, const CatalogView& catalog,
                        uint64_t snapshot_read_ts,
                        std::vector<RawCandidate>* out_candidates);

void ScanExprForNestedSubqueries(const BoundExpr* expr, const CatalogView& catalog,
                                 uint64_t snapshot_read_ts,
                                 std::vector<RawCandidate>* out_candidates) {
  if (expr == nullptr) {
    return;
  }
  VisitBoundExpr(*expr, [&](const BoundExpr& n) {
    if (n.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(n);
      if (sub.subquery != nullptr) {
        AnalyzeBoundSelect(*sub.subquery, catalog, snapshot_read_ts,
                           out_candidates);
      }
    }
  });
}

void ExtractCandidatesFromPredicate(const BoundExpr* expr,
                                    const ScopeContext& scope,
                                    const CatalogView& catalog,
                                    uint64_t snapshot_read_ts,
                                    std::vector<RawCandidate>* out_candidates) {
  if (expr == nullptr) {
    return;
  }

  // Always recurse into any nested subqueries inside `expr` (even across OR /
  // NOT / CASE boundaries).
  ScanExprForNestedSubqueries(expr, catalog, snapshot_read_ts, out_candidates);

  // Decompose top-level `AND` conjunctions so each conjunct is analyzed.
  std::vector<const BoundExpr*> stack{expr};
  while (!stack.empty()) {
    const BoundExpr* cur = stack.back();
    stack.pop_back();
    if (cur == nullptr) {
      continue;
    }
    if (cur->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*cur);
      if (b.op == BoolOp::AND) {
        for (auto it = b.args.rbegin(); it != b.args.rend(); ++it) {
          stack.push_back(it->get());
        }
      }
      continue;
    }
    if (cur->kind != BoundExprKind::BINARY) {
      continue;
    }

    const auto& bin = static_cast<const BoundBinaryExpr&>(*cur);
    if (!IsSupportedPspOp(bin.op) || bin.left == nullptr ||
        bin.right == nullptr) {
      continue;
    }

    const BoundColumnRefExpr* col_ref = nullptr;
    const BoundParamExpr* param_expr = nullptr;
    const BoundExpr* col_side = nullptr;
    BinaryOp norm_op = bin.op;
    LogicalType cmp_type{TypeId::INVALID};

    if ((col_ref = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
        (param_expr = UnwrapCastParamExpr(bin.right.get())) != nullptr) {
      col_side = bin.left.get();
      cmp_type = bin.right->return_type;
    } else if ((param_expr = UnwrapCastParamExpr(bin.left.get())) != nullptr &&
               (col_ref = UnwrapCastColumnRef(bin.right.get())) != nullptr) {
      col_side = bin.right.get();
      norm_op = FlipComparisonOp(bin.op);
      cmp_type = bin.left->return_type;
    } else {
      continue;
    }

    if (param_expr->param_idx < 1 || !col_ref->binding.IsValid()) {
      continue;
    }
    auto tbl_it = scope.base_tables.find(col_ref->binding.table_index);
    if (tbl_it == scope.base_tables.end() || tbl_it->second == nullptr) {
      continue;
    }

    const TableCatalogEntry& table = *tbl_it->second;
    const uint32_t col_idx = col_ref->binding.column_index;
    if (col_idx >= table.columns.size()) {
      continue;
    }

    const LiveTableStatsView live = catalog.GetLiveTableStats(table.table_id);
    if (!live.base || std::max(live.base->row_count, live.EffectiveRowCount()) <
                          PspStatementProfile::kMinTableRows) {
      continue;
    }
    const ColumnDef& col_def = table.columns[col_idx];
    const ColumnStats* cs = FindColumnStats(*live.base, col_def.col_id);
    if (cs == nullptr) {
      continue;
    }

    if (!ColumnPassesSkewOrRangeCriterion(*cs, norm_op)) {
      continue;
    }

    // A type-changing cast on the column (e.g. `int_col::TEXT = $1`) disables
    // B-tree index usage and cannot be coerced reliably for index selection.
    const bool col_had_type_cast =
        (col_side != nullptr && col_side->return_type != col_def.type);
    const bool has_plan_impact =
        (!col_had_type_cast &&
         IsLeadingIndexedColumn(table, col_idx, snapshot_read_ts)) ||
        scope.base_table_count >= 2;
    if (!has_plan_impact) {
      continue;
    }

    RawCandidate cand;
    cand.table_index = col_ref->binding.table_index;
    cand.table_id = table.table_id;
    cand.col_id = col_def.col_id;
    cand.col_type = col_def.type;
    cand.cmp_type =
        (cmp_type.id != TypeId::INVALID) ? cmp_type : col_def.type;
    cand.param_idx = param_expr->param_idx;
    cand.op = norm_op;
    cand.is_leading_pk =
        (!table.has_hidden_rowid && !table.pk_col_indices.empty() &&
         table.pk_col_indices[0] == col_idx);
    out_candidates->push_back(std::move(cand));
  }
}

void AnalyzeTableRefTree(const BoundTableRef* ref, const ScopeContext& scope,
                         const CatalogView& catalog, uint64_t snapshot_read_ts,
                         std::vector<RawCandidate>* out_candidates) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::JOIN: {
      const auto& jr = static_cast<const BoundJoinRef&>(*ref);
      AnalyzeTableRefTree(jr.left.get(), scope, catalog, snapshot_read_ts,
                          out_candidates);
      AnalyzeTableRefTree(jr.right.get(), scope, catalog, snapshot_read_ts,
                          out_candidates);
      ExtractCandidatesFromPredicate(jr.condition.get(), scope, catalog,
                                     snapshot_read_ts, out_candidates);
      break;
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (sub.subquery != nullptr) {
        AnalyzeBoundSelect(*sub.subquery, catalog, snapshot_read_ts,
                           out_candidates);
      }
      break;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& arg : tf.args) {
        ScanExprForNestedSubqueries(arg.get(), catalog, snapshot_read_ts,
                                    out_candidates);
      }
      break;
    }
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      break;
  }
}

void AnalyzeCteDefs(const std::vector<std::unique_ptr<BoundCteDef>>& ctes,
                    const CatalogView& catalog, uint64_t snapshot_read_ts,
                    std::vector<RawCandidate>* out_candidates) {
  for (const auto& cte : ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr) {
      AnalyzeBoundSelect(*cte->query, catalog, snapshot_read_ts,
                         out_candidates);
    }
    if (cte->anchor_query != nullptr) {
      AnalyzeBoundSelect(*cte->anchor_query, catalog, snapshot_read_ts,
                         out_candidates);
    }
    if (cte->recursive_query != nullptr) {
      AnalyzeBoundSelect(*cte->recursive_query, catalog, snapshot_read_ts,
                         out_candidates);
    }
  }
}

void AnalyzeBoundSelect(const BoundSelect& sel, const CatalogView& catalog,
                        uint64_t snapshot_read_ts,
                        std::vector<RawCandidate>* out_candidates) {
  AnalyzeCteDefs(sel.ctes, catalog, snapshot_read_ts, out_candidates);

  if (sel.set_left != nullptr) {
    AnalyzeBoundSelect(*sel.set_left, catalog, snapshot_read_ts,
                       out_candidates);
  }
  if (sel.set_right != nullptr) {
    AnalyzeBoundSelect(*sel.set_right, catalog, snapshot_read_ts,
                       out_candidates);
  }

  ScopeContext scope;
  CollectScopeBaseTables(sel.from_ref.get(), &scope);
  if (sel.from_ref == nullptr && sel.table != nullptr &&
      sel.output_table_index != ColumnBinding::kInvalidTableIndex) {
    scope.base_tables[sel.output_table_index] = sel.table.get();
    ++scope.base_table_count;
  }

  AnalyzeTableRefTree(sel.from_ref.get(), scope, catalog, snapshot_read_ts,
                      out_candidates);
  ExtractCandidatesFromPredicate(sel.where_expr.get(), scope, catalog,
                                 snapshot_read_ts, out_candidates);
  ScanExprForNestedSubqueries(sel.having_expr.get(), catalog, snapshot_read_ts,
                              out_candidates);
  for (const BoundSelectItem& item : sel.select_list) {
    ScanExprForNestedSubqueries(item.expr.get(), catalog, snapshot_read_ts,
                                out_candidates);
  }
}

PspSelectivityBucket SelectivityToBucket(double sel) noexcept {
  if (sel < PspStatementProfile::kLowSelectivityThreshold) {
    return PspSelectivityBucket::LOW;
  }
  if (sel < PspStatementProfile::kHighSelectivityThreshold) {
    return PspSelectivityBucket::MEDIUM;
  }
  return PspSelectivityBucket::HIGH;
}

std::optional<Value> ReadAndCastParam(const std::vector<Value>& bound_params,
                                      uint32_t param_idx,
                                      LogicalType target_type) {
  if (param_idx < 1 || param_idx > bound_params.size()) {
    return std::nullopt;
  }
  const Value& raw = bound_params[param_idx - 1];
  if (raw.IsNull()) {
    return std::nullopt;
  }
  if (target_type.id == TypeId::INVALID || raw.Type() == target_type) {
    return raw;
  }
  auto cast_res = raw.CastTo(target_type);
  if (!cast_res.ok() || cast_res.value().IsNull()) {
    return std::nullopt;
  }
  return std::move(cast_res).value();
}

}  // namespace

PspStatementProfile AnalyzePspSensitivity(const BoundStatement& stmt,
                                          const CatalogView& catalog,
                                          uint64_t snapshot_read_ts) {
  PspStatementProfile profile;
  std::vector<RawCandidate> raw;

  switch (stmt.kind) {
    case BoundStmtKind::SELECT:
      AnalyzeBoundSelect(static_cast<const BoundSelect&>(stmt), catalog,
                         snapshot_read_ts, &raw);
      break;

    case BoundStmtKind::UPDATE: {
      const auto& upd = static_cast<const BoundUpdate&>(stmt);
      AnalyzeCteDefs(upd.ctes, catalog, snapshot_read_ts, &raw);
      ScopeContext scope;
      if (upd.table != nullptr &&
          upd.table_index != ColumnBinding::kInvalidTableIndex) {
        scope.base_tables[upd.table_index] = upd.table.get();
        ++scope.base_table_count;
      }
      CollectScopeBaseTables(upd.from_ref.get(), &scope);
      AnalyzeTableRefTree(upd.from_ref.get(), scope, catalog, snapshot_read_ts,
                          &raw);
      ExtractCandidatesFromPredicate(upd.where_expr.get(), scope, catalog,
                                     snapshot_read_ts, &raw);
      for (const BoundUpdateAssignment& a : upd.assignments) {
        ScanExprForNestedSubqueries(a.value.get(), catalog, snapshot_read_ts,
                                    &raw);
      }
      break;
    }

    case BoundStmtKind::DELETE: {
      const auto& del = static_cast<const BoundDelete&>(stmt);
      AnalyzeCteDefs(del.ctes, catalog, snapshot_read_ts, &raw);
      ScopeContext scope;
      if (del.table != nullptr &&
          del.table_index != ColumnBinding::kInvalidTableIndex) {
        scope.base_tables[del.table_index] = del.table.get();
        ++scope.base_table_count;
      }
      CollectScopeBaseTables(del.using_ref.get(), &scope);
      AnalyzeTableRefTree(del.using_ref.get(), scope, catalog, snapshot_read_ts,
                          &raw);
      ExtractCandidatesFromPredicate(del.where_expr.get(), scope, catalog,
                                     snapshot_read_ts, &raw);
      break;
    }

    case BoundStmtKind::INSERT: {
      const auto& ins = static_cast<const BoundInsert&>(stmt);
      AnalyzeCteDefs(ins.ctes, catalog, snapshot_read_ts, &raw);
      if (ins.source_query != nullptr) {
        AnalyzeBoundSelect(*ins.source_query, catalog, snapshot_read_ts, &raw);
      }
      break;
    }

    default:
      return profile;
  }

  if (raw.empty()) {
    return profile;
  }

  // Pair two-sided parameterized ranges on the same `(table_index, table_id,
  // col_id)` (`col >/>= $p_low AND col </<= $p_high`) into a single
  // `RANGE_PAIR` spec so `BETWEEN $1 AND $2` buckets on actual interval width.
  std::vector<bool> consumed(raw.size(), false);
  std::vector<PspTrackedSpec> specs;
  specs.reserve(raw.size());

  for (size_t i = 0; i < raw.size(); ++i) {
    if (consumed[i]) {
      continue;
    }
    const RawCandidate& a = raw[i];
    const bool a_is_low = (a.op == BinaryOp::GT || a.op == BinaryOp::GTE);
    const bool a_is_high = (a.op == BinaryOp::LT || a.op == BinaryOp::LTE);
    if (a_is_low || a_is_high) {
      for (size_t j = i + 1; j < raw.size(); ++j) {
        if (consumed[j]) {
          continue;
        }
        const RawCandidate& b = raw[j];
        if (b.table_index != a.table_index || b.table_id != a.table_id ||
            b.col_id != a.col_id) {
          continue;
        }
        const bool b_is_low = (b.op == BinaryOp::GT || b.op == BinaryOp::GTE);
        const bool b_is_high = (b.op == BinaryOp::LT || b.op == BinaryOp::LTE);
        if ((a_is_low && b_is_high) || (a_is_high && b_is_low)) {
          const RawCandidate& lo = a_is_low ? a : b;
          const RawCandidate& hi = a_is_low ? b : a;
          PspTrackedSpec sp;
          sp.kind = PspSpecKind::RANGE_PAIR;
          sp.table_id = lo.table_id;
          sp.col_id = lo.col_id;
          sp.col_type = lo.col_type;
          sp.cmp_type = lo.cmp_type;
          sp.high_cmp_type = hi.cmp_type;
          sp.param_idx = lo.param_idx;
          sp.high_param_idx = hi.param_idx;
          sp.low_inclusive = (lo.op == BinaryOp::GTE);
          sp.high_inclusive = (hi.op == BinaryOp::LTE);
          sp.is_leading_pk = lo.is_leading_pk;
          specs.push_back(std::move(sp));
          consumed[i] = true;
          consumed[j] = true;
          break;
        }
      }
    }
    if (!consumed[i]) {
      PspTrackedSpec sp;
      sp.kind = PspSpecKind::SINGLE;
      sp.table_id = a.table_id;
      sp.col_id = a.col_id;
      sp.col_type = a.col_type;
      sp.cmp_type = a.cmp_type;
      sp.param_idx = a.param_idx;
      sp.op = a.op;
      sp.is_leading_pk = a.is_leading_pk;
      specs.push_back(std::move(sp));
      consumed[i] = true;
    }
  }

  // Sort deterministically and deduplicate identical specs.
  auto spec_key = [](const PspTrackedSpec& s) {
    return std::make_tuple(s.param_idx, s.high_param_idx,
                           static_cast<uint8_t>(s.kind), s.table_id, s.col_id,
                           static_cast<uint8_t>(s.op), s.low_inclusive,
                           s.high_inclusive, s.is_leading_pk);
  };
  std::sort(specs.begin(), specs.end(),
            [&](const PspTrackedSpec& lhs, const PspTrackedSpec& rhs) {
              return spec_key(lhs) < spec_key(rhs);
            });
  specs.erase(
      std::unique(specs.begin(), specs.end(),
                  [&](const PspTrackedSpec& lhs, const PspTrackedSpec& rhs) {
                    return spec_key(lhs) == spec_key(rhs);
                  }),
      specs.end());

  if (specs.size() > PspStatementProfile::kMaxTrackedParams) {
    specs.resize(PspStatementProfile::kMaxTrackedParams);
  }

  profile.is_sensitive = !specs.empty();
  profile.specs = std::move(specs);
  return profile;
}

uint32_t ClassifyPspBucket(const PspStatementProfile& profile,
                           const std::vector<Value>& bound_params,
                           const CatalogView& catalog) {
  uint32_t key = 0;
  const size_t n =
      std::min(profile.specs.size(), PspStatementProfile::kMaxTrackedParams);

  for (size_t i = 0; i < n; ++i) {
    const PspTrackedSpec& sp = profile.specs[i];
    PspSelectivityBucket bucket = PspSelectivityBucket::MEDIUM;

    const LiveTableStatsView live = catalog.GetLiveTableStats(sp.table_id);
    const ColumnStats* cs =
        (live.base != nullptr) ? FindColumnStats(*live.base, sp.col_id)
                               : nullptr;

    if (cs != nullptr) {
      const double table_rows =
          std::max(1.0, static_cast<double>(live.EffectiveRowCount()));
      LiveColumnRangeContext live_ctx;
      live_ctx.base_table_rows = static_cast<double>(live.base->row_count);
      live_ctx.live_row_delta = live.live_row_delta;
      if (sp.is_leading_pk) {
        if (live.live_min_pk_key.has_value()) {
          live_ctx.live_min_pk_key = &(*live.live_min_pk_key);
        }
        if (live.live_max_pk_key.has_value()) {
          live_ctx.live_max_pk_key = &(*live.live_max_pk_key);
        }
      }

      if (sp.kind == PspSpecKind::SINGLE) {
        auto val_opt = ReadAndCastParam(bound_params, sp.param_idx, sp.cmp_type);
        if (!val_opt.has_value()) {
          bucket = PspSelectivityBucket::NULL_VAL;
        } else {
          const double sel = CostModel::EstimateColumnParamSelectivity(
              *cs, sp.col_type, sp.op, *val_opt, table_rows, &live_ctx);
          bucket = SelectivityToBucket(sel);
        }
      } else {
        auto lo_opt = ReadAndCastParam(bound_params, sp.param_idx, sp.cmp_type);
        auto hi_opt = ReadAndCastParam(bound_params, sp.high_param_idx,
                                       sp.high_cmp_type);
        if (!lo_opt.has_value() || !hi_opt.has_value()) {
          bucket = PspSelectivityBucket::NULL_VAL;
        } else {
          const double sel = CostModel::EstimateColumnRangeSelectivity(
              *cs, sp.col_type, *lo_opt, sp.low_inclusive, *hi_opt,
              sp.high_inclusive, table_rows, &live_ctx);
          bucket = SelectivityToBucket(sel);
        }
      }
    }

    key |= (static_cast<uint32_t>(bucket) << (2u * static_cast<uint32_t>(i)));
  }

  return key;
}

}  // namespace rocksql
