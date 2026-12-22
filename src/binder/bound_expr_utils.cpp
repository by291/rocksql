// =============================================================================
// binder/bound_expr_utils.cpp — Bound IR Cloning, Equality & Chain Flattening
// =============================================================================
//
// Houses the single authoritative implementation of `BoundSubqueryExpr`
// lifecycle methods, `CloneBoundTableRef`, `CloneBoundSelect`, structural
// equality (`BoundExprEquals`, `BoundTableRefEquals`, `BoundSelectEquals`),
// `CollectSelectOuterRefs`, and non-owning boolean chain flattening helpers
// (`CollectAndConjuncts`, `CollectOrDisjuncts`, `CollectOrDisjunctsBounded`)
// shared by `Binder`, `Planner`, and `Optimizer`.
// =============================================================================

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

uint64_t AllocateTableIndex() noexcept {
  static std::atomic<uint64_t> next_table_index{1};
  return next_table_index.fetch_add(1, std::memory_order_relaxed);
}

uint64_t AllocateCteId() noexcept {
  static std::atomic<uint64_t> next_cte_id{1};
  return next_cte_id.fetch_add(1, std::memory_order_relaxed);
}

namespace {

uint64_t NextBoundSubqueryId() noexcept {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

// Scoped alpha-equivalence bijection mapping inner-introduced `table_index`
// values from left (`a`) to right (`b`) while comparing two `BoundSelect` /
// `BoundTableRef` / `BoundExpr` trees.
//
// Invariants:
//   - Pairs registered inside a `BoundSelect` comparison establish a strict
//     1-to-1 bijection (`a_id <-> b_id`) for relations introduced inside that
//     subquery scope.
//   - Any `table_index` NOT present in `pairs` is a free (outer-scope)
//     reference and must match literally (`ta == tb`).
struct TableIndexEnv {
  std::vector<std::pair<uint64_t, uint64_t>> pairs;
  std::vector<std::pair<uint64_t, uint64_t>> cte_pairs;

  // Registers `ta <-> tb` as an alpha-equivalent inner relation pair.
  // Returns false if either side is already mapped to a different partner.
  [[nodiscard]] bool BindPair(uint64_t ta, uint64_t tb) {
    if (ta == ColumnBinding::kInvalidTableIndex &&
        tb == ColumnBinding::kInvalidTableIndex) {
      return true;
    }
    if (ta == ColumnBinding::kInvalidTableIndex ||
        tb == ColumnBinding::kInvalidTableIndex) {
      return false;
    }

    for (const auto& [lhs, rhs] : pairs) {
      if (lhs == ta) {
        return rhs == tb;
      }
      if (rhs == tb) {
        return false;
      }
    }

    pairs.emplace_back(ta, tb);
    return true;
  }

  // Registers `ca <-> cb` as an alpha-equivalent inner CTE pair.
  [[nodiscard]] bool BindCtePair(uint64_t ca, uint64_t cb) {
    if (ca == 0 && cb == 0) {
      return true;
    }
    if (ca == 0 || cb == 0) {
      return false;
    }

    for (const auto& [lhs, rhs] : cte_pairs) {
      if (lhs == ca) {
        return rhs == cb;
      }
      if (rhs == cb) {
        return false;
      }
    }

    cte_pairs.emplace_back(ca, cb);
    return true;
  }

  // Compares two `cte_id` values under this scope.
  [[nodiscard]] bool CteIdMatches(uint64_t ca, uint64_t cb) const noexcept {
    for (const auto& [lhs, rhs] : cte_pairs) {
      if (lhs == ca) {
        return rhs == cb;
      }
      if (rhs == cb) {
        return false;
      }
    }
    return ca == cb;
  }

  // Compares two `table_index` values under this scope: bound inner tables
  // must obey the registered bijection; unbound free tables must match literally.
  [[nodiscard]] bool TableIndexMatches(uint64_t ta,
                                       uint64_t tb) const noexcept {
    for (const auto& [lhs, rhs] : pairs) {
      if (lhs == ta) {
        return rhs == tb;
      }
      if (rhs == tb) {
        return false;
      }
    }
    return ta == tb;
  }

  // Compares two valid `ColumnBinding`s under this scope.
  [[nodiscard]] bool BindingsMatch(ColumnBinding a,
                                   ColumnBinding b) const noexcept {
    return a.column_index == b.column_index &&
           TableIndexMatches(a.table_index, b.table_index);
  }
};

bool BoundExprEqualsImpl(const BoundExpr& a, const BoundExpr& b,
                         const TableIndexEnv& env);
bool BoundTableRefEqualsImpl(const BoundTableRef* a, const BoundTableRef* b,
                             TableIndexEnv* env);
bool BoundSelectEqualsImpl(const BoundSelect& a, const BoundSelect& b,
                           const TableIndexEnv& parent_env);

bool NullableBoundExprEqualsImpl(const BoundExpr* a, const BoundExpr* b,
                                 const TableIndexEnv& env) {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  return BoundExprEqualsImpl(*a, *b, env);
}

}  // namespace

// -----------------------------------------------------------------------------
// BoundSubqueryExpr Out-of-Line Lifecycle & Cloning
// -----------------------------------------------------------------------------

BoundSubqueryExpr::BoundSubqueryExpr(SubqueryKind kind_in, LogicalType ret_type,
                                     std::unique_ptr<BoundExpr> test,
                                     std::unique_ptr<BoundSelect> sub,
                                     std::vector<ColumnBinding> outer_bindings,
                                     bool correlated, uint64_t id,
                                     BinaryOp cmp_op)
    : BoundExpr(BoundExprKind::SUBQUERY, std::move(ret_type)),
      sub_kind(kind_in),
      test_expr(std::move(test)),
      subquery(std::move(sub)),
      outer_col_bindings(std::move(outer_bindings)),
      is_correlated(correlated),
      subquery_id(id != 0 ? id : NextBoundSubqueryId()),
      compare_op(cmp_op) {}

BoundSubqueryExpr::~BoundSubqueryExpr() = default;

void BoundSubqueryExpr::ReassignSubqueryId() noexcept {
  subquery_id = NextBoundSubqueryId();
}

std::unique_ptr<BoundExpr> BoundSubqueryExpr::Clone() const {
  // Always assign a fresh logical `subquery_id` (`0`) when cloning a logical
  // `BoundSubqueryExpr` (e.g. during `PredicatePushdown` or `ORDER BY` alias
  // expansion).
  auto cloned = std::make_unique<BoundSubqueryExpr>(
      sub_kind, return_type, test_expr ? test_expr->Clone() : nullptr,
      subquery ? CloneBoundSelect(*subquery) : nullptr, outer_col_bindings,
      is_correlated, /*id=*/0, compare_op);
  cloned->json_absent_on_null = json_absent_on_null;
  cloned->json_elem_format = json_elem_format;
  return cloned;
}

// -----------------------------------------------------------------------------
// Deep Cloning for BoundTableRef & BoundSelect
// -----------------------------------------------------------------------------

std::unique_ptr<BoundTableRef> CloneBoundTableRef(const BoundTableRef& ref) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& b = static_cast<const BoundBaseTableRef&>(ref);
      std::vector<BoundCheckConstraint> cloned_checks;
      cloned_checks.reserve(b.check_constraints.size());
      for (const BoundCheckConstraint& chk : b.check_constraints) {
        cloned_checks.push_back(chk.Clone());
      }
      return std::make_unique<BoundBaseTableRef>(
          b.table, b.alias, b.table_index, std::move(cloned_checks));
    }

    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& v = static_cast<const BoundVirtualTableRef&>(ref);
      return std::make_unique<BoundVirtualTableRef>(
          v.virtual_table, v.table_name, v.alias, v.table_index);
    }

    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(ref);
      return std::make_unique<BoundSubqueryTableRef>(
          s.subquery ? CloneBoundSelect(*s.subquery) : nullptr, s.alias,
          s.col_names, s.table_index, s.is_lateral, s.lateral_outer_bindings);
    }

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(ref);
      return std::make_unique<BoundJoinRef>(
          j.join_type, j.left ? CloneBoundTableRef(*j.left) : nullptr,
          j.right ? CloneBoundTableRef(*j.right) : nullptr,
          j.condition ? j.condition->Clone() : nullptr);
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
      std::vector<std::unique_ptr<BoundExpr>> cloned_args;
      cloned_args.reserve(tf.args.size());
      for (const auto& a : tf.args) {
        cloned_args.push_back(a ? a->Clone() : nullptr);
      }
      return std::make_unique<BoundTableFuncRef>(
          tf.func, std::move(cloned_args), tf.bind_data, tf.alias, tf.columns,
          tf.table_index, tf.is_lateral, tf.lateral_outer_bindings,
          tf.referenced_table_ids, tf.with_ordinality);
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(ref);
      std::vector<BoundJsonPassingArg> cloned_passing;
      cloned_passing.reserve(jt.passing.size());
      for (const BoundJsonPassingArg& p : jt.passing) {
        cloned_passing.push_back(BoundJsonPassingArg{
            .name = p.name,
            .expr = p.expr ? p.expr->Clone() : nullptr,
            .format = p.format,
        });
      }
      return std::make_unique<BoundJsonTableRef>(
          jt.context_expr ? jt.context_expr->Clone() : nullptr,
          jt.context_format, std::move(cloned_passing),
          jt.root_plan ? jt.root_plan->Clone() : nullptr, jt.on_error, jt.alias,
          jt.columns, jt.table_index, jt.is_lateral, jt.lateral_outer_bindings);
    }

    case BoundTableRefKind::CTE_SCAN: {
      const auto& cs = static_cast<const BoundCteScanRef&>(ref);
      return std::make_unique<BoundCteScanRef>(cs.cte_id, cs.cte_name, cs.alias,
                                               cs.col_names, cs.col_types,
                                               cs.table_index);
    }

    case BoundTableRefKind::WORK_TABLE: {
      const auto& wt = static_cast<const BoundWorkTableRef&>(ref);
      return std::make_unique<BoundWorkTableRef>(wt.cte_id, wt.cte_name,
                                                 wt.alias, wt.col_names,
                                                 wt.col_types, wt.table_index);
    }
  }

  return nullptr;
}

std::unique_ptr<BoundCteDef> CloneBoundCteDef(const BoundCteDef& src) {
  auto copy = std::make_unique<BoundCteDef>();
  copy->cte_id = src.cte_id;
  copy->name = src.name;
  copy->materialize = src.materialize;
  copy->col_names = src.col_names;
  copy->col_types = src.col_types;
  copy->query = src.query ? CloneBoundSelect(*src.query) : nullptr;
  copy->is_recursive = src.is_recursive;
  copy->union_all = src.union_all;
  copy->anchor_query =
      src.anchor_query ? CloneBoundSelect(*src.anchor_query) : nullptr;
  copy->recursive_query =
      src.recursive_query ? CloneBoundSelect(*src.recursive_query) : nullptr;
  copy->recursive_output_table_index = src.recursive_output_table_index;
  copy->recursive_order_by.reserve(src.recursive_order_by.size());
  for (const BoundOrderByItem& ob : src.recursive_order_by) {
    copy->recursive_order_by.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  copy->recursive_limit =
      src.recursive_limit ? src.recursive_limit->Clone() : nullptr;
  copy->recursive_offset =
      src.recursive_offset ? src.recursive_offset->Clone() : nullptr;
  copy->ref_count = src.ref_count;
  copy->contains_volatile = src.contains_volatile;
  copy->referenced_in_subquery = src.referenced_in_subquery;
  return copy;
}

std::unique_ptr<BoundSelect> CloneBoundSelect(const BoundSelect& src) {
  auto copy = std::make_unique<BoundSelect>();
  copy->ctes.reserve(src.ctes.size());
  for (const auto& cte : src.ctes) {
    copy->ctes.push_back(cte ? CloneBoundCteDef(*cte) : nullptr);
  }
  copy->set_op = src.set_op;
  copy->set_left = src.set_left ? CloneBoundSelect(*src.set_left) : nullptr;
  copy->set_right = src.set_right ? CloneBoundSelect(*src.set_right) : nullptr;

  copy->values_rows.reserve(src.values_rows.size());
  for (const auto& row : src.values_rows) {
    std::vector<std::unique_ptr<BoundExpr>> cloned_row;
    cloned_row.reserve(row.size());
    for (const auto& cell : row) {
      cloned_row.push_back(cell ? cell->Clone() : nullptr);
    }
    copy->values_rows.push_back(std::move(cloned_row));
  }

  copy->table = src.table;
  copy->from_ref = src.from_ref ? CloneBoundTableRef(*src.from_ref) : nullptr;

  copy->select_list.reserve(src.select_list.size());
  for (const BoundSelectItem& item : src.select_list) {
    copy->select_list.push_back(BoundSelectItem{
        item.name,
        item.expr ? item.expr->Clone() : nullptr,
    });
  }

  copy->where_expr = src.where_expr ? src.where_expr->Clone() : nullptr;
  copy->is_distinct = src.is_distinct;

  copy->group_by.reserve(src.group_by.size());
  for (const auto& gb : src.group_by) {
    copy->group_by.push_back(gb ? gb->Clone() : nullptr);
  }
  copy->grouping_sets = src.grouping_sets;

  copy->aggregates.reserve(src.aggregates.size());
  for (const auto& agg : src.aggregates) {
    copy->aggregates.push_back(agg ? agg->CloneAgg() : nullptr);
  }

  copy->grouping_funcs.reserve(src.grouping_funcs.size());
  for (const auto& gf : src.grouping_funcs) {
    copy->grouping_funcs.push_back(gf ? gf->CloneGrouping() : nullptr);
  }

  if (src.gapfill_spec.has_value()) {
    copy->gapfill_spec = src.gapfill_spec->Clone();
  }
  copy->gapfill_exprs.reserve(src.gapfill_exprs.size());
  for (const auto& gfe : src.gapfill_exprs) {
    copy->gapfill_exprs.push_back(gfe ? gfe->CloneGapfill() : nullptr);
  }

  copy->having_expr = src.having_expr ? src.having_expr->Clone() : nullptr;

  copy->windows.reserve(src.windows.size());
  for (const auto& w : src.windows) {
    copy->windows.push_back(w ? w->CloneWindow() : nullptr);
  }

  copy->order_by.reserve(src.order_by.size());
  for (const BoundOrderByItem& ob : src.order_by) {
    copy->order_by.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }

  copy->limit = src.limit ? src.limit->Clone() : nullptr;
  copy->offset = src.offset ? src.offset->Clone() : nullptr;
  copy->row_locks = src.row_locks;
  copy->output_table_index = src.output_table_index;
  return copy;
}

// -----------------------------------------------------------------------------
// Canonical Structural Equality (with Scoped Alpha-Equivalence)
// -----------------------------------------------------------------------------

namespace {

bool BoundTableRefEqualsImpl(const BoundTableRef* a, const BoundTableRef* b,
                             TableIndexEnv* env) {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  if (a->kind != b->kind) {
    return false;
  }

  switch (a->kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& ba = static_cast<const BoundBaseTableRef&>(*a);
      const auto& bb = static_cast<const BoundBaseTableRef&>(*b);
      if (ba.table != bb.table || ba.alias != bb.alias) {
        return false;
      }
      return env->BindPair(ba.table_index, bb.table_index);
    }

    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& va = static_cast<const BoundVirtualTableRef&>(*a);
      const auto& vb = static_cast<const BoundVirtualTableRef&>(*b);
      const bool same_table =
          (va.virtual_table == vb.virtual_table) ||
          (va.virtual_table != nullptr && vb.virtual_table != nullptr &&
           va.virtual_table->name == vb.virtual_table->name);
      if (!same_table || va.table_name != vb.table_name ||
          va.alias != vb.alias) {
        return false;
      }
      return env->BindPair(va.table_index, vb.table_index);
    }

    case BoundTableRefKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryTableRef&>(*a);
      const auto& sb = static_cast<const BoundSubqueryTableRef&>(*b);
      if (sa.alias != sb.alias || sa.col_names != sb.col_names ||
          sa.is_lateral != sb.is_lateral) {
        return false;
      }
      if (!env->BindPair(sa.table_index, sb.table_index)) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectEqualsImpl(*sa.subquery, *sb.subquery, *env);
    }

    case BoundTableRefKind::JOIN: {
      const auto& ja = static_cast<const BoundJoinRef&>(*a);
      const auto& jb = static_cast<const BoundJoinRef&>(*b);
      return ja.join_type == jb.join_type &&
             BoundTableRefEqualsImpl(ja.left.get(), jb.left.get(), env) &&
             BoundTableRefEqualsImpl(ja.right.get(), jb.right.get(), env) &&
             NullableBoundExprEqualsImpl(ja.condition.get(), jb.condition.get(),
                                         *env);
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& ta = static_cast<const BoundTableFuncRef&>(*a);
      const auto& tb = static_cast<const BoundTableFuncRef&>(*b);
      const bool same_func =
          (ta.func == tb.func) || (ta.func != nullptr && tb.func != nullptr &&
                                   ta.func->name == tb.func->name);
      if (!same_func || ta.alias != tb.alias || ta.columns != tb.columns ||
          ta.is_lateral != tb.is_lateral ||
          ta.with_ordinality != tb.with_ordinality ||
          ta.args.size() != tb.args.size()) {
        return false;
      }
      if (!env->BindPair(ta.table_index, tb.table_index)) {
        return false;
      }
      for (size_t i = 0; i < ta.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(ta.args[i].get(), tb.args[i].get(),
                                         *env)) {
          return false;
        }
      }
      return true;
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& ja = static_cast<const BoundJsonTableRef&>(*a);
      const auto& jb = static_cast<const BoundJsonTableRef&>(*b);
      if (ja.context_format != jb.context_format || ja.on_error != jb.on_error ||
          ja.alias != jb.alias || ja.columns != jb.columns ||
          ja.is_lateral != jb.is_lateral ||
          ja.passing.size() != jb.passing.size()) {
        return false;
      }
      if (!env->BindPair(ja.table_index, jb.table_index)) {
        return false;
      }
      if (!NullableBoundExprEqualsImpl(ja.context_expr.get(),
                                       jb.context_expr.get(), *env)) {
        return false;
      }
      for (size_t i = 0; i < ja.passing.size(); ++i) {
        if (ja.passing[i].name != jb.passing[i].name ||
            ja.passing[i].format != jb.passing[i].format ||
            !NullableBoundExprEqualsImpl(ja.passing[i].expr.get(),
                                         jb.passing[i].expr.get(), *env)) {
          return false;
        }
      }
      auto plan_eq = [&](auto& self, const BoundJsonTablePlanNode* pa,
                         const BoundJsonTablePlanNode* pb) -> bool {
        if (pa == nullptr || pb == nullptr) {
          return pa == pb;
        }
        if (pa->path_canonical != pb->path_canonical ||
            pa->path_name != pb->path_name ||
            pa->columns.size() != pb->columns.size() ||
            pa->nested_children.size() != pb->nested_children.size()) {
          return false;
        }
        for (size_t i = 0; i < pa->columns.size(); ++i) {
          const auto& ca = pa->columns[i];
          const auto& cb = pb->columns[i];
          if (ca.kind != cb.kind || ca.name != cb.name || ca.type != cb.type ||
              ca.output_col_idx != cb.output_col_idx ||
              ca.path_canonical != cb.path_canonical ||
              ca.format != cb.format || ca.wrapper != cb.wrapper ||
              ca.quotes != cb.quotes || ca.on_empty != cb.on_empty ||
              ca.on_error != cb.on_error ||
              !NullableBoundExprEqualsImpl(ca.on_empty_expr.get(),
                                           cb.on_empty_expr.get(), *env) ||
              !NullableBoundExprEqualsImpl(ca.on_error_expr.get(),
                                           cb.on_error_expr.get(), *env)) {
            return false;
          }
        }
        for (size_t i = 0; i < pa->nested_children.size(); ++i) {
          if (!self(self, pa->nested_children[i].get(),
                    pb->nested_children[i].get())) {
            return false;
          }
        }
        return true;
      };
      return plan_eq(plan_eq, ja.root_plan.get(), jb.root_plan.get());
    }

    case BoundTableRefKind::CTE_SCAN: {
      const auto& ca = static_cast<const BoundCteScanRef&>(*a);
      const auto& cb = static_cast<const BoundCteScanRef&>(*b);
      if (!env->CteIdMatches(ca.cte_id, cb.cte_id) ||
          ca.cte_name != cb.cte_name || ca.alias != cb.alias ||
          ca.col_names != cb.col_names || ca.col_types != cb.col_types) {
        return false;
      }
      return env->BindPair(ca.table_index, cb.table_index);
    }

    case BoundTableRefKind::WORK_TABLE: {
      const auto& wa = static_cast<const BoundWorkTableRef&>(*a);
      const auto& wb = static_cast<const BoundWorkTableRef&>(*b);
      if (!env->CteIdMatches(wa.cte_id, wb.cte_id) ||
          wa.cte_name != wb.cte_name || wa.alias != wb.alias ||
          wa.col_names != wb.col_names || wa.col_types != wb.col_types) {
        return false;
      }
      return env->BindPair(wa.table_index, wb.table_index);
    }
  }

  return false;
}

bool BoundCteDefEqualsImpl(const BoundCteDef& a, const BoundCteDef& b,
                           TableIndexEnv* env) {
  if (a.name != b.name || a.materialize != b.materialize ||
      a.col_names != b.col_names || a.col_types != b.col_types ||
      a.is_recursive != b.is_recursive || a.union_all != b.union_all ||
      a.recursive_order_by.size() != b.recursive_order_by.size()) {
    return false;
  }

  if (!env->BindCtePair(a.cte_id, b.cte_id)) {
    return false;
  }

  if ((a.query == nullptr) != (b.query == nullptr) ||
      (a.query != nullptr &&
       !BoundSelectEqualsImpl(*a.query, *b.query, *env))) {
    return false;
  }
  if ((a.anchor_query == nullptr) != (b.anchor_query == nullptr) ||
      (a.anchor_query != nullptr &&
       !BoundSelectEqualsImpl(*a.anchor_query, *b.anchor_query, *env))) {
    return false;
  }
  if ((a.recursive_query == nullptr) != (b.recursive_query == nullptr) ||
      (a.recursive_query != nullptr &&
       !BoundSelectEqualsImpl(*a.recursive_query, *b.recursive_query, *env))) {
    return false;
  }

  TableIndexEnv rec_env = *env;
  if (!rec_env.BindPair(a.recursive_output_table_index,
                        b.recursive_output_table_index)) {
    return false;
  }
  for (size_t i = 0; i < a.recursive_order_by.size(); ++i) {
    if (a.recursive_order_by[i].is_desc != b.recursive_order_by[i].is_desc ||
        a.recursive_order_by[i].nulls_first !=
            b.recursive_order_by[i].nulls_first ||
        !NullableBoundExprEqualsImpl(a.recursive_order_by[i].expr.get(),
                                     b.recursive_order_by[i].expr.get(),
                                     rec_env)) {
      return false;
    }
  }
  return NullableBoundExprEqualsImpl(a.recursive_limit.get(),
                                     b.recursive_limit.get(), rec_env) &&
         NullableBoundExprEqualsImpl(a.recursive_offset.get(),
                                     b.recursive_offset.get(), rec_env);
}

bool BoundSelectEqualsImpl(const BoundSelect& a, const BoundSelect& b,
                           const TableIndexEnv& parent_env) {
  if (a.ctes.size() != b.ctes.size() || a.set_op != b.set_op ||
      a.table != b.table || a.is_distinct != b.is_distinct ||
      a.values_rows.size() != b.values_rows.size() ||
      a.select_list.size() != b.select_list.size() ||
      a.group_by.size() != b.group_by.size() ||
      a.grouping_sets != b.grouping_sets ||
      a.aggregates.size() != b.aggregates.size() ||
      a.grouping_funcs.size() != b.grouping_funcs.size() ||
      a.gapfill_spec.has_value() != b.gapfill_spec.has_value() ||
      a.gapfill_exprs.size() != b.gapfill_exprs.size() ||
      a.windows.size() != b.windows.size() ||
      a.order_by.size() != b.order_by.size() ||
      a.row_locks.size() != b.row_locks.size()) {
    return false;
  }

  // Open a child alpha-equivalence environment inheriting enclosing mappings so
  // inner-introduced `table_index`es pair up without polluting outer scopes.
  TableIndexEnv env = parent_env;
  if (!env.BindPair(a.output_table_index, b.output_table_index)) {
    return false;
  }

  for (size_t i = 0; i < a.ctes.size(); ++i) {
    if ((a.ctes[i] == nullptr) != (b.ctes[i] == nullptr) ||
        (a.ctes[i] != nullptr &&
         !BoundCteDefEqualsImpl(*a.ctes[i], *b.ctes[i], &env))) {
      return false;
    }
  }

  if ((a.set_left == nullptr) != (b.set_left == nullptr) ||
      (a.set_left != nullptr &&
       !BoundSelectEqualsImpl(*a.set_left, *b.set_left, env)) ||
      (a.set_right == nullptr) != (b.set_right == nullptr) ||
      (a.set_right != nullptr &&
       !BoundSelectEqualsImpl(*a.set_right, *b.set_right, env))) {
    return false;
  }

  if (!BoundTableRefEqualsImpl(a.from_ref.get(), b.from_ref.get(), &env)) {
    return false;
  }

  for (size_t i = 0; i < a.row_locks.size(); ++i) {
    if (a.row_locks[i].table != b.row_locks[i].table ||
        !env.TableIndexMatches(a.row_locks[i].table_index,
                               b.row_locks[i].table_index) ||
        a.row_locks[i].mode != b.row_locks[i].mode ||
        a.row_locks[i].wait_policy != b.row_locks[i].wait_policy) {
      return false;
    }
  }

  for (size_t r = 0; r < a.values_rows.size(); ++r) {
    if (a.values_rows[r].size() != b.values_rows[r].size()) {
      return false;
    }
    for (size_t c = 0; c < a.values_rows[r].size(); ++c) {
      if (!NullableBoundExprEqualsImpl(a.values_rows[r][c].get(),
                                       b.values_rows[r][c].get(), env)) {
        return false;
      }
    }
  }

  if (!NullableBoundExprEqualsImpl(a.where_expr.get(), b.where_expr.get(),
                                   env) ||
      !NullableBoundExprEqualsImpl(a.having_expr.get(), b.having_expr.get(),
                                   env)) {
    return false;
  }

  for (size_t i = 0; i < a.select_list.size(); ++i) {
    if (a.select_list[i].name != b.select_list[i].name ||
        !NullableBoundExprEqualsImpl(a.select_list[i].expr.get(),
                                     b.select_list[i].expr.get(), env)) {
      return false;
    }
  }

  for (size_t i = 0; i < a.group_by.size(); ++i) {
    if (!NullableBoundExprEqualsImpl(a.group_by[i].get(), b.group_by[i].get(),
                                     env)) {
      return false;
    }
  }

  for (size_t i = 0; i < a.aggregates.size(); ++i) {
    if (!NullableBoundExprEqualsImpl(a.aggregates[i].get(),
                                     b.aggregates[i].get(), env)) {
      return false;
    }
  }

  for (size_t i = 0; i < a.grouping_funcs.size(); ++i) {
    if (!NullableBoundExprEqualsImpl(a.grouping_funcs[i].get(),
                                     b.grouping_funcs[i].get(), env)) {
      return false;
    }
  }

  if (a.gapfill_spec.has_value()) {
    const BoundGapfillSpec& ga = *a.gapfill_spec;
    const BoundGapfillSpec& gb = *b.gapfill_spec;
    if (ga.bucket_group_by_idx != gb.bucket_group_by_idx ||
        ga.start_exclusive != gb.start_exclusive ||
        ga.finish_inclusive != gb.finish_inclusive ||
        !NullableBoundExprEqualsImpl(ga.bucket_expr.get(), gb.bucket_expr.get(),
                                     env) ||
        !NullableBoundExprEqualsImpl(ga.ts_expr.get(), gb.ts_expr.get(), env) ||
        !NullableBoundExprEqualsImpl(ga.width_expr.get(), gb.width_expr.get(),
                                     env) ||
        !NullableBoundExprEqualsImpl(ga.start_expr.get(), gb.start_expr.get(),
                                     env) ||
        !NullableBoundExprEqualsImpl(ga.finish_expr.get(), gb.finish_expr.get(),
                                     env) ||
        !NullableBoundExprEqualsImpl(ga.origin_expr.get(), gb.origin_expr.get(),
                                     env) ||
        !NullableBoundExprEqualsImpl(ga.offset_expr.get(), gb.offset_expr.get(),
                                     env) ||
        !NullableBoundExprEqualsImpl(ga.timezone_expr.get(),
                                     gb.timezone_expr.get(), env)) {
      return false;
    }
  }

  for (size_t i = 0; i < a.gapfill_exprs.size(); ++i) {
    if (!NullableBoundExprEqualsImpl(a.gapfill_exprs[i].get(),
                                     b.gapfill_exprs[i].get(), env)) {
      return false;
    }
  }

  for (size_t i = 0; i < a.windows.size(); ++i) {
    if (!NullableBoundExprEqualsImpl(a.windows[i].get(), b.windows[i].get(),
                                     env)) {
      return false;
    }
  }

  for (size_t i = 0; i < a.order_by.size(); ++i) {
    if (a.order_by[i].is_desc != b.order_by[i].is_desc ||
        a.order_by[i].nulls_first != b.order_by[i].nulls_first ||
        !NullableBoundExprEqualsImpl(a.order_by[i].expr.get(),
                                     b.order_by[i].expr.get(), env)) {
      return false;
    }
  }

  return NullableBoundExprEqualsImpl(a.limit.get(), b.limit.get(), env) &&
         NullableBoundExprEqualsImpl(a.offset.get(), b.offset.get(), env);
}

bool BoundExprEqualsImpl(const BoundExpr& a, const BoundExpr& b,
                         const TableIndexEnv& env) {
  if (a.kind != b.kind || a.return_type != b.return_type) {
    return false;
  }

  switch (a.kind) {
    case BoundExprKind::CONSTANT: {
      const Value& va = static_cast<const BoundConstantExpr&>(a).value;
      const Value& vb = static_cast<const BoundConstantExpr&>(b).value;
      if (va.IsNull() && vb.IsNull()) {
        return true;
      }
      if (va.IsNull() != vb.IsNull()) {
        return false;
      }
      // IEEE NaN equals NaN structurally here (matching PostgreSQL expression
      // grouping and constant deduplication rules); `-0.0 == +0.0` holds in
      // `Value::operator==`.
      if (va.Type().id == TypeId::FLOAT8 && vb.Type().id == TypeId::FLOAT8 &&
          std::isnan(va.GetFloat8()) && std::isnan(vb.GetFloat8())) {
        return true;
      }
      return va == vb;
    }

    case BoundExprKind::COLUMN_REF: {
      const auto& ca = static_cast<const BoundColumnRefExpr&>(a);
      const auto& cb = static_cast<const BoundColumnRefExpr&>(b);
      if (ca.binding.IsValid() && cb.binding.IsValid()) {
        return env.BindingsMatch(ca.binding, cb.binding);
      }
      if (!ca.binding.IsValid() && !cb.binding.IsValid()) {
        return ca.col_idx == cb.col_idx;
      }
      return false;
    }

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oa = static_cast<const BoundOuterColRefExpr&>(a);
      const auto& ob = static_cast<const BoundOuterColRefExpr&>(b);
      if (oa.outer_depth != ob.outer_depth) {
        return false;
      }
      if (oa.binding.IsValid() && ob.binding.IsValid()) {
        return env.BindingsMatch(oa.binding, ob.binding);
      }
      if (!oa.binding.IsValid() && !ob.binding.IsValid()) {
        return oa.outer_col_idx == ob.outer_col_idx;
      }
      return false;
    }

    case BoundExprKind::PARAM:
      return static_cast<const BoundParamExpr&>(a).param_idx ==
             static_cast<const BoundParamExpr&>(b).param_idx;

    case BoundExprKind::UNARY: {
      const auto& ua = static_cast<const BoundUnaryExpr&>(a);
      const auto& ub = static_cast<const BoundUnaryExpr&>(b);
      return ua.op == ub.op &&
             NullableBoundExprEqualsImpl(ua.arg.get(), ub.arg.get(), env);
    }

    case BoundExprKind::BINARY: {
      const auto& ba = static_cast<const BoundBinaryExpr&>(a);
      const auto& bb = static_cast<const BoundBinaryExpr&>(b);
      return ba.op == bb.op &&
             NullableBoundExprEqualsImpl(ba.left.get(), bb.left.get(), env) &&
             NullableBoundExprEqualsImpl(ba.right.get(), bb.right.get(), env);
    }

    case BoundExprKind::BOOL: {
      const auto& ba = static_cast<const BoundBoolExpr&>(a);
      const auto& bb = static_cast<const BoundBoolExpr&>(b);
      if (ba.op != bb.op || ba.args.size() != bb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ba.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(ba.args[i].get(), bb.args[i].get(),
                                         env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& na = static_cast<const BoundNullTestExpr&>(a);
      const auto& nb = static_cast<const BoundNullTestExpr&>(b);
      return na.op == nb.op &&
             NullableBoundExprEqualsImpl(na.arg.get(), nb.arg.get(), env);
    }

    case BoundExprKind::CAST:
      return NullableBoundExprEqualsImpl(
          static_cast<const BoundCastExpr&>(a).arg.get(),
          static_cast<const BoundCastExpr&>(b).arg.get(), env);

    case BoundExprKind::CASE: {
      const auto& ca = static_cast<const BoundCaseExpr&>(a);
      const auto& cb = static_cast<const BoundCaseExpr&>(b);
      if (ca.whens.size() != cb.whens.size() ||
          !NullableBoundExprEqualsImpl(ca.else_expr.get(), cb.else_expr.get(),
                                       env)) {
        return false;
      }
      for (size_t i = 0; i < ca.whens.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(ca.whens[i].cond.get(),
                                         cb.whens[i].cond.get(), env) ||
            !NullableBoundExprEqualsImpl(ca.whens[i].result.get(),
                                         cb.whens[i].result.get(), env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::COALESCE: {
      const auto& ca = static_cast<const BoundCoalesceExpr&>(a);
      const auto& cb = static_cast<const BoundCoalesceExpr&>(b);
      if (ca.args.size() != cb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ca.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(ca.args[i].get(), cb.args[i].get(),
                                         env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sa = static_cast<const BoundScalarFuncExpr&>(a);
      const auto& sb = static_cast<const BoundScalarFuncExpr&>(b);
      const bool same_func =
          (sa.func == sb.func) || (sa.func != nullptr && sb.func != nullptr &&
                                   sa.func->name == sb.func->name);
      if (!same_func || sa.args.size() != sb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < sa.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(sa.args[i].get(), sb.args[i].get(),
                                         env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::AGGREGATE: {
      const auto& aa = static_cast<const BoundAggExpr&>(a);
      const auto& ab = static_cast<const BoundAggExpr&>(b);
      const bool same_func =
          (aa.func == ab.func) || (aa.func != nullptr && ab.func != nullptr &&
                                   aa.func->name == ab.func->name);
      if (!same_func || aa.is_star != ab.is_star ||
          aa.is_distinct != ab.is_distinct ||
          aa.agg_flags != ab.agg_flags ||
          aa.args.size() != ab.args.size() ||
          aa.order_by.size() != ab.order_by.size() ||
          !NullableBoundExprEqualsImpl(aa.filter_expr.get(),
                                       ab.filter_expr.get(), env)) {
        return false;
      }
      for (size_t i = 0; i < aa.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(aa.args[i].get(), ab.args[i].get(),
                                         env)) {
          return false;
        }
      }
      for (size_t i = 0; i < aa.order_by.size(); ++i) {
        if (aa.order_by[i].is_desc != ab.order_by[i].is_desc ||
            aa.order_by[i].nulls_first != ab.order_by[i].nulls_first ||
            !NullableBoundExprEqualsImpl(aa.order_by[i].expr.get(),
                                         ab.order_by[i].expr.get(), env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::GROUPING_FUNC: {
      const auto& ga = static_cast<const BoundGroupingExpr&>(a);
      const auto& gb = static_cast<const BoundGroupingExpr&>(b);
      if (ga.args.size() != gb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ga.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(ga.args[i].get(), gb.args[i].get(),
                                         env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::GAPFILL_FUNC: {
      const auto& ga = static_cast<const BoundGapfillExpr&>(a);
      const auto& gb = static_cast<const BoundGapfillExpr&>(b);
      return ga.func_kind == gb.func_kind &&
             ga.treat_null_as_missing == gb.treat_null_as_missing &&
             NullableBoundExprEqualsImpl(ga.arg.get(), gb.arg.get(), env);
    }

    case BoundExprKind::WINDOW: {
      const auto& wa = static_cast<const BoundWindowExpr&>(a);
      const auto& wb = static_cast<const BoundWindowExpr&>(b);
      const bool same_agg = (wa.agg_func == wb.agg_func) ||
                            (wa.agg_func != nullptr && wb.agg_func != nullptr &&
                             wa.agg_func->name == wb.agg_func->name);
      if (wa.win_kind != wb.win_kind || !same_agg || wa.is_star != wb.is_star ||
          wa.args.size() != wb.args.size() ||
          wa.partition_by.size() != wb.partition_by.size() ||
          wa.order_by.size() != wb.order_by.size() ||
          wa.frame.mode != wb.frame.mode ||
          wa.frame.start.kind != wb.frame.start.kind ||
          wa.frame.end.kind != wb.frame.end.kind ||
          wa.frame.exclude != wb.frame.exclude ||
          !NullableBoundExprEqualsImpl(wa.filter_expr.get(),
                                       wb.filter_expr.get(), env) ||
          !NullableBoundExprEqualsImpl(wa.frame.start.offset.get(),
                                       wb.frame.start.offset.get(), env) ||
          !NullableBoundExprEqualsImpl(wa.frame.end.offset.get(),
                                       wb.frame.end.offset.get(), env)) {
        return false;
      }
      for (size_t i = 0; i < wa.args.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(wa.args[i].get(), wb.args[i].get(),
                                         env)) {
          return false;
        }
      }
      for (size_t i = 0; i < wa.partition_by.size(); ++i) {
        if (!NullableBoundExprEqualsImpl(wa.partition_by[i].get(),
                                         wb.partition_by[i].get(), env)) {
          return false;
        }
      }
      for (size_t i = 0; i < wa.order_by.size(); ++i) {
        if (wa.order_by[i].is_desc != wb.order_by[i].is_desc ||
            wa.order_by[i].nulls_first != wb.order_by[i].nulls_first ||
            !NullableBoundExprEqualsImpl(wa.order_by[i].expr.get(),
                                         wb.order_by[i].expr.get(), env)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryExpr&>(a);
      const auto& sb = static_cast<const BoundSubqueryExpr&>(b);
      if (sa.sub_kind != sb.sub_kind || sa.compare_op != sb.compare_op ||
          sa.json_absent_on_null != sb.json_absent_on_null ||
          sa.json_elem_format != sb.json_elem_format ||
          !NullableBoundExprEqualsImpl(sa.test_expr.get(), sb.test_expr.get(),
                                       env)) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectEqualsImpl(*sa.subquery, *sb.subquery, env);
    }

    case BoundExprKind::JSON_EXPR: {
      const auto& ja = static_cast<const BoundJsonExpr&>(a);
      const auto& jb = static_cast<const BoundJsonExpr&>(b);
      if (ja.op != jb.op || ja.context_format != jb.context_format ||
          ja.wrapper != jb.wrapper || ja.quotes != jb.quotes ||
          ja.on_empty != jb.on_empty || ja.on_error != jb.on_error ||
          ja.passing.size() != jb.passing.size() ||
          !NullableBoundExprEqualsImpl(ja.context_expr.get(),
                                       jb.context_expr.get(), env) ||
          !NullableBoundExprEqualsImpl(ja.path_expr.get(), jb.path_expr.get(),
                                       env) ||
          !NullableBoundExprEqualsImpl(ja.on_empty_expr.get(),
                                       jb.on_empty_expr.get(), env) ||
          !NullableBoundExprEqualsImpl(ja.on_error_expr.get(),
                                       jb.on_error_expr.get(), env)) {
        return false;
      }
      for (size_t i = 0; i < ja.passing.size(); ++i) {
        if (ja.passing[i].name != jb.passing[i].name ||
            ja.passing[i].format != jb.passing[i].format ||
            !NullableBoundExprEqualsImpl(ja.passing[i].expr.get(),
                                         jb.passing[i].expr.get(), env)) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

}  // namespace

bool BoundTableRefEquals(const BoundTableRef* a,
                         const BoundTableRef* b) noexcept {
  TableIndexEnv env;
  return BoundTableRefEqualsImpl(a, b, &env);
}

bool BoundSelectEquals(const BoundSelect& a, const BoundSelect& b) noexcept {
  TableIndexEnv env;
  return BoundSelectEqualsImpl(a, b, env);
}

bool BoundExprEquals(const BoundExpr& a, const BoundExpr& b) noexcept {
  TableIndexEnv env;
  return BoundExprEqualsImpl(a, b, env);
}

// -----------------------------------------------------------------------------
// Shared Outer-Column Binding Collector
// -----------------------------------------------------------------------------

void CollectSelectOuterBindings(const BoundSelect& sel, uint32_t target_depth,
                                std::set<ColumnBinding>* out_bindings,
                                bool* out_any_outer_ref) {
  if (out_bindings == nullptr || out_any_outer_ref == nullptr) {
    return;
  }

  VisitBoundSelectAtDepth(
      sel, target_depth, [&](const BoundExpr& expr, uint32_t cur_depth) {
        VisitBoundExpr(expr, [&](const BoundExpr& node) {
          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
            if (oref.outer_depth == cur_depth) {
              if (oref.binding.IsValid()) {
                out_bindings->insert(oref.binding);
              }
              *out_any_outer_ref = true;
            } else if (oref.outer_depth > cur_depth) {
              *out_any_outer_ref = true;
            }
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
            if (sub.subquery != nullptr) {
              CollectSelectOuterBindings(*sub.subquery, cur_depth + 1,
                                         out_bindings, out_any_outer_ref);
            }
          }
        });
      });
}

void RefreshSubqueryOuterRefs(BoundSubqueryExpr* sub) {
  if (sub == nullptr) {
    return;
  }

  std::set<ColumnBinding> outer_bindings;
  bool any_outer_binding = false;
  if (sub->subquery != nullptr) {
    CollectSelectOuterBindings(*sub->subquery, /*target_depth=*/1,
                               &outer_bindings, &any_outer_binding);
  }

  sub->outer_col_bindings.assign(outer_bindings.begin(), outer_bindings.end());
  sub->is_correlated = any_outer_binding;
}

// -----------------------------------------------------------------------------
// Non-Owning Boolean Chain Flattening Helpers
// -----------------------------------------------------------------------------

namespace {

void CollectBoolChainLeaves(const BoundExpr* expr, BoolOp target_op,
                            std::vector<const BoundExpr*>* out) {
  if (expr == nullptr || out == nullptr) {
    return;
  }

  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == target_op) {
      for (const auto& arg : b.args) {
        CollectBoolChainLeaves(arg.get(), target_op, out);
      }
      return;
    }
  }

  out->push_back(expr);
}

}  // namespace

void CollectAndConjuncts(const BoundExpr* expr,
                         std::vector<const BoundExpr*>* out) {
  CollectBoolChainLeaves(expr, BoolOp::AND, out);
}

void CollectOrDisjuncts(const BoundExpr* expr,
                        std::vector<const BoundExpr*>* out) {
  CollectBoolChainLeaves(expr, BoolOp::OR, out);
}

bool CollectOrDisjunctsBounded(const BoundExpr* expr, size_t max_disjuncts,
                               std::vector<const BoundExpr*>* out) {
  if (expr == nullptr || out == nullptr) {
    return false;
  }

  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        if (!CollectOrDisjunctsBounded(arg.get(), max_disjuncts, out)) {
          return false;
        }
      }
      return true;
    }
  }

  if (out->size() >= max_disjuncts) {
    return false;
  }

  out->push_back(expr);
  return true;
}

}  // namespace rocksql
