// =============================================================================
// optimizer/psp_dispatcher.cpp — Parameter-Sensitive Plan Cache (PSP) Analysis
// =============================================================================

#include "optimizer/psp_dispatcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "common/obs/logging.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "storage/key_codec.hpp"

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

// Returns true iff `col_idx` is the leading key column (`pos == 0`) OR a
// trailing key column (`pos > 0`) of the primary key or an MVCC-visible
// secondary index whose entire preceding prefix `0 .. pos - 1` has equality
// predicates in the same conjunction (`eq_cols`).
bool IsIndexedColumnWithBoundPrefix(
    const TableCatalogEntry& table, uint32_t col_idx, uint64_t snapshot_read_ts,
    const ankerl::unordered_dense::set<uint32_t>* eq_cols) noexcept {
  auto prefix_all_eq = [&](auto get_col, size_t pos) noexcept -> bool {
    if (pos == 0) {
      return true;
    }
    if (eq_cols == nullptr) {
      return false;
    }
    for (size_t p = 0; p < pos; ++p) {
      if (!eq_cols->contains(get_col(p))) {
        return false;
      }
    }
    return true;
  };

  if (!table.has_hidden_rowid && !table.pk_col_indices.empty()) {
    for (size_t pos = 0; pos < table.pk_col_indices.size(); ++pos) {
      if (table.pk_col_indices[pos] == col_idx &&
          prefix_all_eq([&](size_t p) { return table.pk_col_indices[p]; },
                        pos)) {
        return true;
      }
    }
  }
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsPlainBtree() || idx.created_commit_ts > snapshot_read_ts ||
        idx.key_columns.empty()) {
      continue;
    }
    for (size_t pos = 0; pos < idx.key_columns.size(); ++pos) {
      if (idx.key_columns[pos].col_idx == col_idx &&
          prefix_all_eq([&](size_t p) { return idx.key_columns[p].col_idx; },
                        pos)) {
        return true;
      }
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
      const double rem_ndv =
          std::max(1.0, static_cast<double>(cs.ndv) -
                            static_cast<double>(cs.mcv.size()));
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
  PspSpecKind kind = PspSpecKind::SINGLE;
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
    case BoundTableRefKind::JSON_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      break;
  }
}

void AnalyzeBoundSelect(const BoundSelect& sel, const CatalogView& catalog,
                        uint64_t snapshot_read_ts,
                        std::vector<RawCandidate>* out_candidates);

void ScanExprForNestedSubqueries(const BoundExpr* expr,
                                 const CatalogView& catalog,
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

  // 1. Decompose top-level `AND` conjunctions into a flat conjunct list.
  std::vector<const BoundExpr*> conjuncts;
  {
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
          for (const auto& arg : std::views::reverse(b.args)) {
            stack.push_back(arg.get());
          }
          continue;
        }
      }
      conjuncts.push_back(cur);
    }
  }

  // 2. Collect all equality-bound base columns per `table_index` in this
  //    conjunction (without type-changing casts on the column, and only when
  //    equated to a non-NULL constant, parameter, or a column from a different
  //    table) so trailing composite index columns `idx.key_columns[pos]`
  //    qualify whenever prefix columns `0 .. pos - 1` have true index-usable
  //    equality predicates.
  ankerl::unordered_dense::map<uint64_t, ankerl::unordered_dense::set<uint32_t>>
      eq_cols_by_table;
  auto is_valid_prefix_eq_rhs = [&](const BoundExpr* other,
                                    uint64_t col_table_index) noexcept -> bool {
    if (other == nullptr) {
      return false;
    }
    if (UnwrapCastParamExpr(other) != nullptr) {
      return true;
    }
    const BoundExpr* unwrapped = other;
    while (unwrapped != nullptr && unwrapped->kind == BoundExprKind::CAST) {
      unwrapped = static_cast<const BoundCastExpr*>(unwrapped)->arg.get();
    }
    if (unwrapped != nullptr && unwrapped->kind == BoundExprKind::CONSTANT) {
      return !static_cast<const BoundConstantExpr*>(unwrapped)->value.IsNull();
    }
    if (const BoundColumnRefExpr* other_ref = UnwrapCastColumnRef(other);
        other_ref != nullptr && other_ref->binding.IsValid()) {
      return other_ref->binding.table_index != col_table_index;
    }
    return false;
  };
  auto record_eq_col = [&](const BoundExpr* side, const BoundExpr* other) {
    const BoundColumnRefExpr* ref = UnwrapCastColumnRef(side);
    if (ref == nullptr || !ref->binding.IsValid()) {
      return;
    }
    if (!is_valid_prefix_eq_rhs(other, ref->binding.table_index)) {
      return;
    }
    auto tbl_it = scope.base_tables.find(ref->binding.table_index);
    if (tbl_it == scope.base_tables.end() || tbl_it->second == nullptr) {
      return;
    }
    const TableCatalogEntry& tbl = *tbl_it->second;
    const uint32_t col_idx = ref->binding.column_index;
    if (col_idx >= tbl.columns.size() ||
        side->return_type != tbl.columns[col_idx].type) {
      return;
    }
    eq_cols_by_table[ref->binding.table_index].insert(col_idx);
  };

  for (const BoundExpr* cur : conjuncts) {
    if (cur->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*cur);
      if (bin.op == BinaryOp::EQ) {
        record_eq_col(bin.left.get(), bin.right.get());
        record_eq_col(bin.right.get(), bin.left.get());
      }
    }
  }

  // Helper validating table stats, MCV/histogram sensitivity, and index/join
  // plan impact before appending a `RawCandidate`.
  auto try_emit_candidate = [&](const BoundColumnRefExpr* col_ref,
                                const BoundExpr* col_side, uint32_t param_idx,
                                BinaryOp norm_op, const LogicalType& cmp_type,
                                PspSpecKind cand_kind) {
    if (col_ref == nullptr || param_idx < 1 || !col_ref->binding.IsValid()) {
      return;
    }
    auto tbl_it = scope.base_tables.find(col_ref->binding.table_index);
    if (tbl_it == scope.base_tables.end() || tbl_it->second == nullptr) {
      return;
    }

    const TableCatalogEntry& table = *tbl_it->second;
    const uint32_t col_idx = col_ref->binding.column_index;
    if (col_idx >= table.columns.size()) {
      return;
    }

    const LiveTableStatsView live = catalog.GetLiveTableStats(table.table_id);
    if (!live.base || std::max(live.base->row_count, live.EffectiveRowCount()) <
                          PspStatementProfile::kMinTableRows) {
      return;
    }
    const ColumnDef& col_def = table.columns[col_idx];
    const ColumnStats* cs = FindColumnStats(*live.base, col_def.col_id);
    if (cs == nullptr || !ColumnPassesSkewOrRangeCriterion(*cs, norm_op)) {
      return;
    }

    // A type-changing cast on the column (e.g. `int_col::TEXT = $1`) disables
    // B-tree index usage and cannot be coerced reliably for index selection.
    const bool col_had_type_cast =
        (col_side != nullptr && col_side->return_type != col_def.type);
    const auto eq_it = eq_cols_by_table.find(col_ref->binding.table_index);
    const ankerl::unordered_dense::set<uint32_t>* eq_cols =
        (eq_it != eq_cols_by_table.end()) ? &eq_it->second : nullptr;
    const bool has_plan_impact =
        (!col_had_type_cast &&
         IsIndexedColumnWithBoundPrefix(table, col_idx, snapshot_read_ts,
                                        eq_cols)) ||
        scope.base_table_count >= 2;
    if (!has_plan_impact) {
      return;
    }

    RawCandidate cand;
    cand.table_index = col_ref->binding.table_index;
    cand.table_id = table.table_id;
    cand.col_id = col_def.col_id;
    cand.col_type = col_def.type;
    cand.cmp_type = (cmp_type.id != TypeId::INVALID) ? cmp_type : col_def.type;
    cand.param_idx = param_idx;
    cand.op = norm_op;
    cand.kind = cand_kind;
    cand.is_leading_pk =
        (!table.has_hidden_rowid && !table.pk_col_indices.empty() &&
         table.pk_col_indices[0] == col_idx);
    out_candidates->push_back(std::move(cand));
  };

  // 3. Inspect each conjunct for binary `col <op> $p`, `IN ($1, ...)` OR-list
  //    equalities, and `col = ANY($1)` / `col = ANY(ARRAY[$1, ...])` predicates.
  for (const BoundExpr* cur : conjuncts) {
    if (cur->kind == BoundExprKind::BINARY) {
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

      const BoundColumnRefExpr* left_col = UnwrapCastColumnRef(bin.left.get());
      const BoundParamExpr* right_param =
          left_col != nullptr ? UnwrapCastParamExpr(bin.right.get()) : nullptr;
      if (left_col != nullptr && right_param != nullptr) {
        col_ref = left_col;
        param_expr = right_param;
        col_side = bin.left.get();
        cmp_type = bin.right->return_type;
      } else {
        const BoundParamExpr* left_param = UnwrapCastParamExpr(bin.left.get());
        const BoundColumnRefExpr* right_col =
            left_param != nullptr ? UnwrapCastColumnRef(bin.right.get())
                                  : nullptr;
        if (left_param != nullptr && right_col != nullptr) {
          param_expr = left_param;
          col_ref = right_col;
          col_side = bin.right.get();
          norm_op = FlipComparisonOp(bin.op);
          cmp_type = bin.left->return_type;
        } else {
          continue;
        }
      }

      try_emit_candidate(col_ref, col_side, param_expr->param_idx, norm_op,
                         cmp_type, PspSpecKind::SINGLE);
      continue;
    }

    // Parameterized `col IN ($1, $2, ...)` lowers in Parser/Binder to a
    // `BoundBoolExpr(BoolOp::OR)` whose branches are all `col = <param|const>`
    // on the exact same base column.
    if (cur->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*cur);
      if (b.op != BoolOp::OR || b.args.empty()) {
        continue;
      }

      std::optional<ColumnBinding> shared_binding;
      const BoundColumnRefExpr* shared_col_ref = nullptr;
      const BoundExpr* shared_col_side = nullptr;
      bool valid_in_list = true;
      std::vector<std::pair<uint32_t, LogicalType>> in_params;

      for (const auto& branch_ptr : b.args) {
        if (branch_ptr == nullptr ||
            branch_ptr->kind != BoundExprKind::BINARY) {
          valid_in_list = false;
          break;
        }
        const auto& bin = static_cast<const BoundBinaryExpr&>(*branch_ptr);
        if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
            bin.right == nullptr) {
          valid_in_list = false;
          break;
        }

        const BoundColumnRefExpr* col_ref = UnwrapCastColumnRef(bin.left.get());
        const BoundExpr* col_side = nullptr;
        const BoundExpr* val_side = nullptr;
        if (col_ref != nullptr) {
          col_side = bin.left.get();
          val_side = bin.right.get();
        } else {
          col_ref = UnwrapCastColumnRef(bin.right.get());
          if (col_ref != nullptr) {
            col_side = bin.right.get();
            val_side = bin.left.get();
          } else {
            valid_in_list = false;
            break;
          }
        }

        if (!col_ref->binding.IsValid()) {
          valid_in_list = false;
          break;
        }
        if (!shared_binding.has_value()) {
          shared_binding = col_ref->binding;
          shared_col_ref = col_ref;
          shared_col_side = col_side;
        } else if (*shared_binding != col_ref->binding ||
                   shared_col_side->return_type != col_side->return_type) {
          valid_in_list = false;
          break;
        }

        if (const BoundParamExpr* p = UnwrapCastParamExpr(val_side)) {
          in_params.emplace_back(p->param_idx, val_side->return_type);
        } else if (val_side->kind == BoundExprKind::CONSTANT ||
                   (val_side->kind == BoundExprKind::CAST &&
                    static_cast<const BoundCastExpr*>(val_side)->arg !=
                        nullptr &&
                    static_cast<const BoundCastExpr*>(val_side)->arg->kind ==
                        BoundExprKind::CONSTANT)) {
          // Mixed literal + parameter `IN ($1, 'RARE_2')` is valid; only the
          // parameterized entries need PSP tracking.
        } else {
          valid_in_list = false;
          break;
        }
      }

      if (valid_in_list && shared_col_ref != nullptr) {
        for (const auto& [p_idx, cmp_t] : in_params) {
          try_emit_candidate(shared_col_ref, shared_col_side, p_idx,
                             BinaryOp::EQ, cmp_t, PspSpecKind::SINGLE);
        }
      }
      continue;
    }

    // Parameterized `col = ANY($1)` (array param) and `col = ANY(ARRAY[$1,
    // ...])` lower in Parser/Binder to `__array_op_any('=', col, rhs)`.
    if (cur->kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(*cur);
      if (sf.func == nullptr || sf.func->name != "__array_op_any" ||
          sf.args.size() != 3 || sf.args[0] == nullptr ||
          sf.args[1] == nullptr || sf.args[2] == nullptr) {
        continue;
      }
      if (sf.args[0]->kind != BoundExprKind::CONSTANT) {
        continue;
      }
      const Value& op_val =
          static_cast<const BoundConstantExpr&>(*sf.args[0]).value;
      if (op_val.IsNull() || op_val.Type().id != TypeId::TEXT ||
          op_val.GetText() != "=") {
        continue;
      }

      const BoundColumnRefExpr* col_ref = UnwrapCastColumnRef(sf.args[1].get());
      if (col_ref == nullptr) {
        continue;
      }
      const BoundExpr* col_side = sf.args[1].get();
      const BoundExpr* rhs = sf.args[2].get();

      // Case A: `col = ANY($1)` where `$1` is an `ARRAY` parameter.
      if (const BoundParamExpr* arr_param = UnwrapCastParamExpr(rhs)) {
        LogicalType elem_type = col_side->return_type;
        if (rhs->return_type.id == TypeId::ARRAY) {
          elem_type = rhs->return_type.ArrayElemType();
        }
        try_emit_candidate(col_ref, col_side, arr_param->param_idx,
                           BinaryOp::EQ, elem_type, PspSpecKind::ANY_ARRAY);
        continue;
      }

      // Case B: `col = ANY(ARRAY[$1, $2, ...])` (`__make_array`).
      const BoundExpr* unwrapped_rhs = rhs;
      while (unwrapped_rhs != nullptr &&
             unwrapped_rhs->kind == BoundExprKind::CAST) {
        unwrapped_rhs =
            static_cast<const BoundCastExpr*>(unwrapped_rhs)->arg.get();
      }
      if (unwrapped_rhs != nullptr &&
          unwrapped_rhs->kind == BoundExprKind::SCALAR_FUNC) {
        const auto& arr_ctor =
            static_cast<const BoundScalarFuncExpr&>(*unwrapped_rhs);
        if (arr_ctor.func != nullptr && arr_ctor.func->name == "__make_array") {
          for (const auto& elem_ptr : arr_ctor.args) {
            if (const BoundParamExpr* p = UnwrapCastParamExpr(elem_ptr.get())) {
              try_emit_candidate(col_ref, col_side, p->param_idx, BinaryOp::EQ,
                                 elem_ptr->return_type, PspSpecKind::SINGLE);
            }
          }
        }
      }
    }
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
    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(*ref);
      ScanExprForNestedSubqueries(jt.context_expr.get(), catalog,
                                  snapshot_read_ts, out_candidates);
      for (const BoundJsonPassingArg& p : jt.passing) {
        ScanExprForNestedSubqueries(p.expr.get(), catalog, snapshot_read_ts,
                                    out_candidates);
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          ScanExprForNestedSubqueries(col.on_empty_expr.get(), catalog,
                                      snapshot_read_ts, out_candidates);
          ScanExprForNestedSubqueries(col.on_error_expr.get(), catalog,
                                      snapshot_read_ts, out_candidates);
        }
        for (const auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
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
                                      const LogicalType& target_type) {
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
      sp.kind = a.kind;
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
    const size_t orig_size = specs.size();
    specs.resize(PspStatementProfile::kMaxTrackedParams);

    RSQL_LOG_EVERY_N_MS(
        OPTIMIZER, WARN, 5000, "psp_tracked_params_truncated",
        KV("total_params", orig_size),
        KV("max_tracked", PspStatementProfile::kMaxTrackedParams));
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
    const ColumnStats* cs = (live.base != nullptr)
                                ? FindColumnStats(*live.base, sp.col_id)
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
        auto val_opt =
            ReadAndCastParam(bound_params, sp.param_idx, sp.cmp_type);
        if (!val_opt.has_value()) {
          bucket = PspSelectivityBucket::NULL_VAL;
        } else {
          const double sel = CostModel::EstimateColumnParamSelectivity(
              *cs, sp.col_type, sp.op, *val_opt, table_rows, &live_ctx);
          bucket = SelectivityToBucket(sel);
        }
      } else if (sp.kind == PspSpecKind::ANY_ARRAY) {
        if (sp.param_idx < 1 || sp.param_idx > bound_params.size()) {
          bucket = PspSelectivityBucket::NULL_VAL;
        } else {
          const Value& raw = bound_params[sp.param_idx - 1];
          if (raw.IsNull() || raw.Type().id != TypeId::ARRAY) {
            bucket = PspSelectivityBucket::NULL_VAL;
          } else {
            const std::vector<Value>& elems = raw.GetArray();
            if (elems.empty()) {
              bucket = PspSelectivityBucket::LOW;
            } else {
              double prob_none = 1.0;
              bool any_non_null = false;
              ankerl::unordered_dense::set<std::string> seen_elems;
              seen_elems.reserve(elems.size());
              std::string encoded_elem;
              for (const Value& elem : elems) {
                if (elem.IsNull()) {
                  continue;
                }
                std::optional<Value> cast_elem;
                if (sp.cmp_type.id == TypeId::INVALID ||
                    elem.Type() == sp.cmp_type) {
                  cast_elem = elem;
                } else {
                  auto cr = elem.CastTo(sp.cmp_type);
                  if (cr.ok() && !cr.value().IsNull()) {
                    cast_elem = std::move(cr).value();
                  }
                }
                if (!cast_elem.has_value()) {
                  continue;
                }
                any_non_null = true;

                // Deduplicate canonical non-NULL elements so repeated copies
                // of a selective value do not artificially inflate union
                // selectivity into MEDIUM/HIGH.
                encoded_elem.clear();
                KeyCodec::EncodeValueAsc(*cast_elem, &encoded_elem);
                if (!seen_elems.insert(encoded_elem).second) {
                  continue;
                }

                const double elem_sel =
                    std::clamp(CostModel::EstimateColumnParamSelectivity(
                                   *cs, sp.col_type, BinaryOp::EQ, *cast_elem,
                                   table_rows, &live_ctx),
                               0.0, 1.0);
                prob_none *= (1.0 - elem_sel);
              }
              if (!any_non_null) {
                bucket = PspSelectivityBucket::NULL_VAL;
              } else {
                bucket =
                    SelectivityToBucket(std::clamp(1.0 - prob_none, 0.0, 1.0));
              }
            }
          }
        }
      } else {
        auto lo_opt = ReadAndCastParam(bound_params, sp.param_idx, sp.cmp_type);
        auto hi_opt =
            ReadAndCastParam(bound_params, sp.high_param_idx, sp.high_cmp_type);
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

  RSQL_LOG(OPTIMIZER, DEBUG, "psp_bucket_classified", KV("specs", n),
           KV("bucket_key", key));

  return key;
}

}  // namespace rocksql
