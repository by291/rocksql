// =============================================================================
// optimizer/optimizer.cpp — 4-Stage Logical Optimizer & Bounded Rewrite Loop
// =============================================================================
//
// Orchestrates RockSQL's 4-stage context-aware logical optimizer pipeline
// (`Optimizer::Optimize`):
//
//   Stage 1 — Pre-Rewrite Normalization & Decorrelation (Single Pass):
//     1. `constant_folding`       (`constant_folding.cpp`)
//        Bottom-up constant evaluation, 3VL simplification, and `WHERE FALSE`
//        pruning prior to subquery unnesting.
//     2. `subquery_decorrelation` (`subquery_decorrelate.cpp`)
//        Neumann-Kemper general subquery and `LATERAL` unnesting.
//
//   Stage 2 — Bounded Fixed-Point Rewrite Group:
//     Iterates up to `clamp(ctx.config.max_rewrite_iterations, 1, 16)` rounds
//     until canonical `PlanRewriteSignature` stabilizes:
//       1. `outer_join_simplification` (`outer_join_simplify.cpp`)
//       2. `predicate_pushdown`        (`predicate_pushdown.cpp`)
//       3. `equivalence_classes`       (`equivalence_class.cpp`)
//       4. `constant_folding`          (`constant_folding.cpp`)
//
//   Stage 3 — Context-Aware CBO Enumeration & Access Paths (Single Pass):
//     1. `join_reordering`  (`join_order.cpp`)
//     2. `index_selection`  (`index_selection.cpp`)
//
//   Stage 4 — Post-Optimization Cleanup (Single Pass):
//     1. `column_pruning`   (`column_pruning.cpp`) + `FinalizeCoveringFlags`
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/aggregate_function.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Canonical, Pointer-Independent `PlanRewriteSignature`
// =============================================================================
//
// Computes a deterministic dual-seed structural fingerprint over a
// `LogicalPlanNode` tree so Stage 2 detects rewrite fixed-point convergence
// accurately in O(plan_nodes + expr_nodes) time without deep tree cloning or
// pointer-address dependence.

struct PlanRewriteSignature {
  uint64_t h1 = 0;
  uint64_t h2 = 0;
  uint32_t node_count = 0;

  bool operator==(const PlanRewriteSignature&) const noexcept = default;
};

class SignatureHasher {
 public:
  void MixU64(uint64_t v) noexcept {
    h1_ = SplitMix64(h1_ ^ (v + 0x9e3779b97f4a7c15ULL));
    h2_ = SplitMix64((h2_ * 11400714819323198485ULL) ^ (v + 0xbf58476d1ce4e5b9ULL));
  }

  void MixBool(bool b) noexcept { MixU64(b ? 1ULL : 0ULL); }

  void MixBytes(std::string_view sv) noexcept {
    MixU64(static_cast<uint64_t>(sv.size()));
    uint64_t acc = 0;
    size_t k = 0;
    for (unsigned char ch : sv) {
      acc = (acc << 8) | static_cast<uint64_t>(ch);
      if (++k == 8) {
        MixU64(acc);
        acc = 0;
        k = 0;
      }
    }
    if (k > 0) {
      MixU64(acc);
    }
  }

  void MixBinding(const ColumnBinding& b) noexcept {
    MixU64(b.table_index);
    MixU64(b.column_index);
  }

  void MixType(const LogicalType& t) noexcept {
    MixU64(static_cast<uint64_t>(t.id));
    MixU64(static_cast<uint64_t>(t.precision));
    MixU64(static_cast<uint64_t>(t.scale));
    if (t.extra_info == nullptr) {
      MixU64(0ULL);
      return;
    }
    MixU64(static_cast<uint64_t>(t.extra_info->kind));
    if (t.extra_info->kind == ExtraTypeInfoKind::ARRAY) {
      const auto& ai = static_cast<const ArrayTypeInfo&>(*t.extra_info);
      MixType(ai.elem_type);
    } else if (t.extra_info->kind == ExtraTypeInfoKind::STRUCT) {
      const auto& si = static_cast<const StructTypeInfo&>(*t.extra_info);
      MixBytes(si.type_name);
      MixU64(si.type_oid);
      MixU64(si.fields.size());
      for (const StructField& f : si.fields) {
        MixBytes(f.name);
        MixType(f.type);
      }
    }
  }

  void MixOrderByItem(const BoundOrderByItem& ob) {
    MixBool(ob.is_desc);
    MixBool(ob.nulls_first);
    MixExpr(ob.expr.get());
  }

  void MixExpr(const BoundExpr* expr) {
    if (expr == nullptr) {
      MixU64(0xdeadbeefULL);
      return;
    }

    MixU64(static_cast<uint64_t>(expr->kind));
    MixType(expr->return_type);

    switch (expr->kind) {
      case BoundExprKind::CONSTANT: {
        const auto& c = static_cast<const BoundConstantExpr&>(*expr);
        MixBool(c.value.IsNull());
        MixType(c.value.Type());
        if (!c.value.IsNull()) {
          std::string enc;
          KeyCodec::EncodeValueAsc(c.value, &enc);
          MixBytes(enc);
        }
        return;
      }

      case BoundExprKind::PARAM: {
        const auto& p = static_cast<const BoundParamExpr&>(*expr);
        MixU64(p.param_idx);
        return;
      }

      case BoundExprKind::COLUMN_REF: {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
        MixBinding(ref.binding);
        MixU64(ref.col_idx);
        return;
      }

      case BoundExprKind::OUTER_COLUMN_REF: {
        const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
        MixU64(oref.outer_depth);
        MixBinding(oref.binding);
        MixU64(oref.outer_col_idx);
        return;
      }

      case BoundExprKind::UNARY: {
        const auto& u = static_cast<const BoundUnaryExpr&>(*expr);
        MixU64(static_cast<uint64_t>(u.op));
        MixExpr(u.arg.get());
        return;
      }

      case BoundExprKind::BINARY: {
        const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
        MixU64(static_cast<uint64_t>(b.op));
        MixExpr(b.left.get());
        MixExpr(b.right.get());
        return;
      }

      case BoundExprKind::BOOL: {
        const auto& b = static_cast<const BoundBoolExpr&>(*expr);
        MixU64(static_cast<uint64_t>(b.op));
        MixU64(b.args.size());
        for (const auto& arg : b.args) {
          MixExpr(arg.get());
        }
        return;
      }

      case BoundExprKind::NULL_TEST: {
        const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
        MixU64(static_cast<uint64_t>(nt.op));
        MixExpr(nt.arg.get());
        return;
      }

      case BoundExprKind::CAST: {
        const auto& c = static_cast<const BoundCastExpr&>(*expr);
        MixExpr(c.arg.get());
        return;
      }

      case BoundExprKind::CASE: {
        const auto& c = static_cast<const BoundCaseExpr&>(*expr);
        MixU64(c.whens.size());
        for (const BoundCaseWhen& br : c.whens) {
          MixExpr(br.cond.get());
          MixExpr(br.result.get());
        }
        MixExpr(c.else_expr.get());
        return;
      }

      case BoundExprKind::COALESCE: {
        const auto& c = static_cast<const BoundCoalesceExpr&>(*expr);
        MixU64(c.args.size());
        for (const auto& arg : c.args) {
          MixExpr(arg.get());
        }
        return;
      }

      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(*expr);
        MixBytes(sf.func != nullptr ? std::string_view(sf.func->name)
                                    : std::string_view{});
        MixU64(sf.args.size());
        for (const auto& arg : sf.args) {
          MixExpr(arg.get());
        }
        return;
      }

      case BoundExprKind::AGGREGATE: {
        const auto& agg = static_cast<const BoundAggExpr&>(*expr);
        MixBytes(agg.func != nullptr ? std::string_view(agg.func->name)
                                     : std::string_view{});
        MixBool(agg.is_star);
        MixBool(agg.is_distinct);
        MixU64(agg.args.size());
        for (const auto& arg : agg.args) {
          MixExpr(arg.get());
        }
        MixExpr(agg.filter_expr.get());
        return;
      }

      case BoundExprKind::GROUPING_FUNC: {
        const auto& grp = static_cast<const BoundGroupingExpr&>(*expr);
        MixU64(grp.group_by_indices.size());
        for (size_t idx : grp.group_by_indices) {
          MixU64(idx);
        }
        MixU64(grp.args.size());
        for (const auto& arg : grp.args) {
          MixExpr(arg.get());
        }
        return;
      }

      case BoundExprKind::WINDOW: {
        const auto& w = static_cast<const BoundWindowExpr&>(*expr);
        MixU64(static_cast<uint64_t>(w.win_kind));
        MixBytes(w.agg_func != nullptr ? std::string_view(w.agg_func->name)
                                       : std::string_view{});
        MixBool(w.is_star);
        MixU64(w.args.size());
        for (const auto& arg : w.args) {
          MixExpr(arg.get());
        }
        MixExpr(w.filter_expr.get());
        MixU64(w.partition_by.size());
        for (const auto& p : w.partition_by) {
          MixExpr(p.get());
        }
        MixU64(w.order_by.size());
        for (const auto& ob : w.order_by) {
          MixOrderByItem(ob);
        }
        MixU64(static_cast<uint64_t>(w.frame.mode));
        MixU64(static_cast<uint64_t>(w.frame.start.kind));
        MixExpr(w.frame.start.offset.get());
        MixU64(static_cast<uint64_t>(w.frame.end.kind));
        MixExpr(w.frame.end.offset.get());
        MixU64(static_cast<uint64_t>(w.frame.exclude));
        return;
      }

      case BoundExprKind::SUBQUERY: {
        const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
        MixU64(static_cast<uint64_t>(sub.sub_kind));
        MixU64(static_cast<uint64_t>(sub.compare_op));
        MixU64(sub.subquery_id);
        MixBool(sub.is_correlated);
        MixExpr(sub.test_expr.get());
        MixU64(sub.outer_col_bindings.size());
        for (const ColumnBinding& b : sub.outer_col_bindings) {
          MixBinding(b);
        }
        MixBoundSelect(sub.subquery.get());
        return;
      }
    }
  }

  void MixBoundTableRef(const BoundTableRef* ref) {
    if (ref == nullptr) {
      MixU64(0xdeadbeefULL);
      return;
    }
    MixU64(static_cast<uint64_t>(ref->kind));
    switch (ref->kind) {
      case BoundTableRefKind::BASE_TABLE: {
        const auto& bt = static_cast<const BoundBaseTableRef&>(*ref);
        MixU64(bt.table != nullptr ? bt.table->table_id : 0ULL);
        MixU64(bt.table_index);
        break;
      }
      case BoundTableRefKind::VIRTUAL_TABLE: {
        const auto& vt = static_cast<const BoundVirtualTableRef&>(*ref);
        MixBytes(vt.table_name);
        MixU64(vt.table_index);
        break;
      }
      case BoundTableRefKind::SUBQUERY: {
        const auto& sq = static_cast<const BoundSubqueryTableRef&>(*ref);
        MixU64(sq.table_index);
        MixBool(sq.is_lateral);
        MixU64(sq.lateral_outer_bindings.size());
        for (const ColumnBinding& b : sq.lateral_outer_bindings) {
          MixBinding(b);
        }
        MixBoundSelect(sq.subquery.get());
        break;
      }
      case BoundTableRefKind::JOIN: {
        const auto& j = static_cast<const BoundJoinRef&>(*ref);
        MixU64(static_cast<uint64_t>(j.join_type));
        MixBoundTableRef(j.left.get());
        MixBoundTableRef(j.right.get());
        MixExpr(j.condition.get());
        break;
      }
      case BoundTableRefKind::TABLE_FUNC: {
        const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
        MixBytes(tf.func != nullptr ? tf.func->name : std::string_view{});
        MixU64(tf.table_index);
        MixBool(tf.is_lateral);
        MixU64(tf.args.size());
        for (const auto& a : tf.args) {
          MixExpr(a.get());
        }
        MixU64(tf.lateral_outer_bindings.size());
        for (const ColumnBinding& b : tf.lateral_outer_bindings) {
          MixBinding(b);
        }
        break;
      }
      case BoundTableRefKind::CTE_SCAN: {
        const auto& cs = static_cast<const BoundCteScanRef&>(*ref);
        MixU64(cs.cte_id);
        MixU64(cs.table_index);
        break;
      }
      case BoundTableRefKind::WORK_TABLE: {
        const auto& wt = static_cast<const BoundWorkTableRef&>(*ref);
        MixU64(wt.cte_id);
        MixU64(wt.table_index);
        break;
      }
    }
  }

  void MixBoundSelect(const BoundSelect* sel) {
    if (sel == nullptr) {
      MixU64(0xfeedfaceULL);
      return;
    }
    MixU64(static_cast<uint64_t>(sel->set_op));
    MixBool(sel->is_distinct);
    MixU64(sel->output_table_index);
    MixU64(sel->ctes.size());
    for (const auto& cte : sel->ctes) {
      if (cte == nullptr) {
        MixU64(0ULL);
        continue;
      }
      MixU64(cte->cte_id);
      MixU64(static_cast<uint64_t>(cte->materialize));
      MixBool(cte->is_recursive);
      MixBool(cte->union_all);
      MixBoundSelect(cte->query.get());
      MixBoundSelect(cte->anchor_query.get());
      MixBoundSelect(cte->recursive_query.get());
      for (const auto& ob : cte->recursive_order_by) {
        MixOrderByItem(ob);
      }
      MixExpr(cte->recursive_limit.get());
      MixExpr(cte->recursive_offset.get());
    }
    MixBoundSelect(sel->set_left.get());
    MixBoundSelect(sel->set_right.get());
    MixU64(sel->values_rows.size());
    for (const auto& row : sel->values_rows) {
      MixU64(row.size());
      for (const auto& e : row) {
        MixExpr(e.get());
      }
    }
    MixBoundTableRef(sel->from_ref.get());
    MixU64(sel->select_list.size());
    for (const auto& item : sel->select_list) {
      MixExpr(item.expr.get());
    }
    MixExpr(sel->where_expr.get());
    MixU64(sel->group_by.size());
    for (const auto& g : sel->group_by) {
      MixExpr(g.get());
    }
    MixU64(sel->grouping_sets.size());
    for (const auto& gs : sel->grouping_sets) {
      MixU64(gs.size());
      for (size_t idx : gs) {
        MixU64(idx);
      }
    }
    MixU64(sel->aggregates.size());
    for (const auto& a : sel->aggregates) {
      MixExpr(a.get());
    }
    MixExpr(sel->having_expr.get());
    MixU64(sel->windows.size());
    for (const auto& w : sel->windows) {
      MixExpr(w.get());
    }
    MixU64(sel->order_by.size());
    for (const auto& ob : sel->order_by) {
      MixOrderByItem(ob);
    }
    MixExpr(sel->limit.get());
    MixExpr(sel->offset.get());
  }

  void MixPlanNode(const LogicalPlanNode* node) {
    if (node == nullptr) {
      MixU64(0xcafebabeULL);
      return;
    }

    ++node_count_;
    MixU64(static_cast<uint64_t>(node->kind));
    MixU64(node->children.size());
    MixU64(node->bindings.size());
    for (const ColumnBinding& b : node->bindings) {
      MixBinding(b);
    }
    MixU64(node->schema.size());
    for (const ColumnSchema& col : node->schema) {
      MixType(col.type);
    }

    // Mix all non-expression node metadata via exhaustive switch.
    switch (node->kind) {
      case LogicalPlanKind::GET: {
        const auto& get = static_cast<const LogicalGet&>(*node);
        MixU64(get.table != nullptr ? get.table->table_id : 0ULL);
        MixU64(get.table_index);
        MixU64(get.projected_col_indices.size());
        for (uint32_t c : get.projected_col_indices) {
          MixU64(c);
        }
        break;
      }

      case LogicalPlanKind::VIRTUAL_SCAN: {
        const auto& vs = static_cast<const LogicalVirtualScan&>(*node);
        MixBytes(vs.table_name);
        MixU64(vs.table_index);
        MixU64(vs.projected_col_indices.size());
        for (uint32_t c : vs.projected_col_indices) {
          MixU64(c);
        }
        break;
      }

      case LogicalPlanKind::INDEX_SCAN: {
        const auto& scan = static_cast<const LogicalIndexScan&>(*node);
        MixU64(scan.table != nullptr ? scan.table->table_id : 0ULL);
        MixU64(scan.table_index);
        MixBool(scan.spec.index.has_value());
        if (scan.spec.index.has_value()) {
          MixU64(scan.spec.index->index_id);
        }
        MixBool(scan.spec.is_covering);
        MixU64(static_cast<uint64_t>(scan.spec.scan_direction));
        MixBool(scan.spec.unique_nulls_first.has_value());
        if (scan.spec.unique_nulls_first.has_value()) {
          MixBool(*scan.spec.unique_nulls_first);
        }
        MixU64(scan.spec.ranges.size());
        for (const IndexScanRange& r : scan.spec.ranges) {
          MixU64(r.eq_prefix_exprs.size());
          MixBool(r.range_low.has_value());
          if (r.range_low.has_value()) {
            MixBool(r.range_low->inclusive);
          }
          MixBool(r.range_high.has_value());
          if (r.range_high.has_value()) {
            MixBool(r.range_high->inclusive);
          }
          MixBool(r.is_point_lookup);
          MixBool(r.exclude_range_col_nulls);
        }
        break;
      }

      case LogicalPlanKind::MULTI_INDEX_SCAN: {
        const auto& scan = static_cast<const LogicalMultiIndexScan&>(*node);
        MixU64(scan.table != nullptr ? scan.table->table_id : 0ULL);
        MixU64(scan.table_index);
        MixU64(static_cast<uint64_t>(scan.combine_op));
        MixU64(scan.branches.size());
        for (const IndexScanSpec& br : scan.branches) {
          MixBool(br.index.has_value());
          if (br.index.has_value()) {
            MixU64(br.index->index_id);
          }
          MixU64(br.ranges.size());
        }
        break;
      }

      case LogicalPlanKind::TABLE_FUNC: {
        const auto& tf = static_cast<const LogicalTableFunc&>(*node);
        MixBytes(tf.func != nullptr ? std::string_view(tf.func->name)
                                    : std::string_view{});
        MixU64(tf.table_index);
        break;
      }

      case LogicalPlanKind::VALUES: {
        const auto& vals = static_cast<const LogicalValues&>(*node);
        MixU64(vals.rows.size());
        break;
      }

      case LogicalPlanKind::UNION:
        break;

      case LogicalPlanKind::SET_OP: {
        const auto& s = static_cast<const LogicalSetOp&>(*node);
        MixU64(static_cast<uint64_t>(s.op));
        break;
      }

      case LogicalPlanKind::CTE_ANCHOR: {
        const auto& anc = static_cast<const LogicalCteAnchor&>(*node);
        MixU64(anc.cte_id);
        MixBool(anc.is_recursive);
        MixBool(anc.explicit_materialized);
        break;
      }

      case LogicalPlanKind::CTE_SCAN: {
        const auto& cs = static_cast<const LogicalCteScan&>(*node);
        MixU64(cs.cte_id);
        MixU64(cs.table_index);
        break;
      }

      case LogicalPlanKind::RECURSIVE_UNION: {
        const auto& ru = static_cast<const LogicalRecursiveUnion&>(*node);
        MixU64(ru.cte_id);
        MixBool(ru.union_all);
        break;
      }

      case LogicalPlanKind::WORK_TABLE_SCAN: {
        const auto& wt = static_cast<const LogicalWorkTableScan&>(*node);
        MixU64(wt.cte_id);
        MixU64(wt.table_index);
        break;
      }

      case LogicalPlanKind::FILTER:
      case LogicalPlanKind::PROJECTION:
      case LogicalPlanKind::SUBQUERY:
      case LogicalPlanKind::DISTINCT:
      case LogicalPlanKind::LIMIT:
        break;

      case LogicalPlanKind::JOIN: {
        const auto& j = static_cast<const LogicalJoin&>(*node);
        MixU64(static_cast<uint64_t>(j.join_type));
        MixBool(j.mark_null_aware);
        MixBinding(j.mark_binding);
        break;
      }

      case LogicalPlanKind::DEPENDENT_JOIN: {
        const auto& dj = static_cast<const LogicalDependentJoin&>(*node);
        MixU64(static_cast<uint64_t>(dj.join_type));
        MixBool(dj.mark_null_aware);
        MixBinding(dj.mark_binding);
        break;
      }

      case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
        const auto& inlj =
            static_cast<const LogicalIndexNestedLoopJoin&>(*node);
        MixU64(static_cast<uint64_t>(inlj.join_type));
        MixBool(inlj.output_outer_first);
        break;
      }

      case LogicalPlanKind::AGGREGATE: {
        const auto& agg = static_cast<const LogicalAggregate&>(*node);
        MixU64(agg.grouping_sets.size());
        for (const auto& gs : agg.grouping_sets) {
          MixU64(gs.size());
          for (size_t idx : gs) {
            MixU64(idx);
          }
        }
        MixU64(agg.grouping_func_args.size());
        for (const auto& gf : agg.grouping_func_args) {
          MixU64(gf.size());
          for (size_t idx : gf) {
            MixU64(idx);
          }
        }
        MixU64(agg.aggregates.size());
        break;
      }

      case LogicalPlanKind::WINDOW: {
        const auto& win = static_cast<const LogicalWindow&>(*node);
        MixU64(win.order_by.size());
        for (const auto& ob : win.order_by) {
          MixBool(ob.is_desc);
          MixBool(ob.nulls_first);
        }
        MixU64(win.windows.size());
        break;
      }

      case LogicalPlanKind::PARTITIONED_TOP_N: {
        const auto& ptn = static_cast<const LogicalPartitionedTopN&>(*node);
        MixU64(static_cast<uint64_t>(ptn.func_kind));
        MixU64(static_cast<uint64_t>(ptn.limit_k));
        MixU64(ptn.partition_by.size());
        MixU64(ptn.order_by.size());
        for (const auto& ob : ptn.order_by) {
          MixBool(ob.is_desc);
          MixBool(ob.nulls_first);
        }
        break;
      }

      case LogicalPlanKind::SORT: {
        const auto& sort = static_cast<const LogicalSort&>(*node);
        MixU64(sort.order_by.size());
        for (const auto& ob : sort.order_by) {
          MixBool(ob.is_desc);
          MixBool(ob.nulls_first);
        }
        break;
      }

      case LogicalPlanKind::LOCK_ROWS: {
        const auto& lr = static_cast<const LogicalLockRows&>(*node);
        MixBool(lr.single_base_table_epq);
        MixU64(lr.epq_base_table_index);
        MixBool(lr.single_row_streaming);
        MixU64(lr.logical_targets.size());
        for (const auto& tgt : lr.logical_targets) {
          MixU64(tgt.table != nullptr ? tgt.table->table_id : 0ULL);
          MixU64(static_cast<uint64_t>(tgt.mode));
          MixU64(static_cast<uint64_t>(tgt.wait_policy));
          for (const ColumnBinding& b : tgt.pk_col_bindings) {
            MixBinding(b);
          }
        }
        break;
      }

      case LogicalPlanKind::INSERT: {
        const auto& ins = static_cast<const LogicalInsert&>(*node);
        MixU64(ins.table != nullptr ? ins.table->table_id : 0ULL);
        MixBool(ins.has_returning);
        MixU64(ins.column_indices.size());
        for (uint32_t c : ins.column_indices) {
          MixU64(c);
        }
        MixBool(ins.on_conflict.has_value());
        if (ins.on_conflict.has_value()) {
          MixU64(static_cast<uint64_t>(ins.on_conflict->action));
          MixU64(static_cast<uint64_t>(ins.on_conflict->arbiter_kind));
          MixU64(ins.on_conflict->arbiter_index_id);
          MixU64(ins.on_conflict->excluded_table_index);
          for (const BoundUpdateAssignment& a : ins.on_conflict->assignments) {
            MixU64(a.col_idx);
          }
        }
        break;
      }

      case LogicalPlanKind::UPDATE: {
        const auto& upd = static_cast<const LogicalUpdate&>(*node);
        MixU64(upd.table != nullptr ? upd.table->table_id : 0ULL);
        MixU64(upd.table_index);
        MixBool(upd.has_returning);
        MixBool(upd.has_from_clause);
        MixU64(upd.assignments.size());
        for (const BoundUpdateAssignment& a : upd.assignments) {
          MixU64(a.col_idx);
        }
        break;
      }

      case LogicalPlanKind::DELETE: {
        const auto& del = static_cast<const LogicalDelete&>(*node);
        MixU64(del.table != nullptr ? del.table->table_id : 0ULL);
        MixU64(del.table_index);
        MixBool(del.has_returning);
        MixBool(del.has_from_clause);
        break;
      }
    }

    // Uniformly hash every owned `BoundExpr` on this logical node.
    ForEachLogicalNodeExpr(
        *node, [this](const BoundExpr& expr) { MixExpr(&expr); });

    for (const auto& child : node->children) {
      MixPlanNode(child.get());
    }
  }

  [[nodiscard]] PlanRewriteSignature Finish() const noexcept {
    return PlanRewriteSignature{h1_, h2_, node_count_};
  }

 private:
  static constexpr uint64_t SplitMix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  uint64_t h1_ = 0x243f6a8885a308d3ULL;
  uint64_t h2_ = 0x13198a2e03707344ULL;
  uint32_t node_count_ = 0;
};

PlanRewriteSignature ComputePlanRewriteSignature(const LogicalPlanNode* root) {
  SignatureHasher hasher;
  hasher.MixPlanNode(root);
  return hasher.Finish();
}

}  // namespace

std::unique_ptr<LogicalPlanNode> Optimizer::Optimize(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Stage 1a: Pre-rewrite constant folding & trivial simplification.
  // Runs before BOTH the OLTP fast-path check and subquery decorrelation so
  // `WHERE id = 1 + 2` folds to `WHERE id = 3` and `WHERE FALSE` collapses to
  // empty `LogicalValues` immediately.
  plan = FoldConstantsAndSimplifyPlan(std::move(plan));
  if (plan == nullptr) {
    return nullptr;
  }

  // Phase 6.2 H6.1 — Single-Table OLTP Fast-Path Bypass:
  //   Simple linear single-table plans (`SELECT/UPDATE/DELETE WHERE pk = $1`,
  //   `INSERT VALUES`, small `LIMIT`, `FOR UPDATE`) with zero joins, CTEs,
  //   subqueries, aggregates, windows, `OR`/`NEQ`/`IS NULL` predicates,
  //   same-column contradictions, or `CHECK` constraints (when constraint
  //   rewrites are enabled) skip `DecorrelateSubqueries`, the entire Stage 2
  //   fixed-point loop + double `ComputePlanRewriteSignature` tree hashing,
  //   Stage 2.5 CTE/Eager-Agg, and Stage 3 Join-Reorder / Large-IN passes.
  auto is_simple_oltp_plan = [&](const LogicalPlanNode* root) -> bool {
    auto expr_has_subquery = [](const BoundExpr* e) -> bool {
      if (e == nullptr) {
        return false;
      }
      bool found = false;
      VisitBoundExpr(*e, [&](const BoundExpr& n) {
        if (n.kind == BoundExprKind::SUBQUERY) {
          found = true;
        }
      });
      return found;
    };

    auto filter_is_simple_conjunction = [&](const BoundExpr* pred) -> bool {
      if (pred == nullptr) {
        return true;
      }
      std::vector<const BoundExpr*> stack{pred};
      std::unordered_set<uint64_t> seen_cols;
      while (!stack.empty()) {
        const BoundExpr* cur = stack.back();
        stack.pop_back();
        if (cur == nullptr) {
          continue;
        }
        if (cur->kind == BoundExprKind::BOOL) {
          const auto& b = static_cast<const BoundBoolExpr&>(*cur);
          if (b.op == BoolOp::AND) {
            for (const auto& arg : b.args) {
              stack.push_back(arg.get());
            }
            continue;
          }
          return false;
        }
        if (cur->kind != BoundExprKind::BINARY) {
          return false;
        }
        const auto& bin = static_cast<const BoundBinaryExpr&>(*cur);
        const bool allowed_op =
            (bin.op == BinaryOp::EQ || bin.op == BinaryOp::LT ||
             bin.op == BinaryOp::LTE || bin.op == BinaryOp::GT ||
             bin.op == BinaryOp::GTE);
        if (!allowed_op || bin.left == nullptr || bin.right == nullptr) {
          return false;
        }

        const BoundColumnRefExpr* col = nullptr;
        const BoundExpr* rhs = nullptr;
        if (bin.left->kind == BoundExprKind::COLUMN_REF &&
            (bin.right->kind == BoundExprKind::CONSTANT ||
             bin.right->kind == BoundExprKind::PARAM)) {
          col = static_cast<const BoundColumnRefExpr*>(bin.left.get());
          rhs = bin.right.get();
        } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                   (bin.left->kind == BoundExprKind::CONSTANT ||
                    bin.left->kind == BoundExprKind::PARAM)) {
          col = static_cast<const BoundColumnRefExpr*>(bin.right.get());
          rhs = bin.left.get();
        } else {
          return false;
        }
        (void)rhs;

        // Require each column to appear at most once across conjuncts so
        // same-column contradictions (`id = 1 AND id = 2`, `id = 5 AND id > 5`)
        // still pass through `EquivalenceClassSet`.
        const uint64_t col_key =
            (col->binding.table_index << 32) ^ col->binding.column_index;
        if (!seen_cols.insert(col_key).second) {
          return false;
        }
      }
      return true;
    };

    bool seen_filter = false;
    const LogicalPlanNode* cur = root;
    while (cur != nullptr) {
      if (cur->children.size() > 1) {
        return false;
      }

      switch (cur->kind) {
        case LogicalPlanKind::PROJECTION: {
          // Reject `Filter(Projection(...))` so predicate pushdown still runs.
          if (seen_filter) {
            return false;
          }
          const auto& p = static_cast<const LogicalProjection&>(*cur);
          for (const auto& e : p.expressions) {
            if (expr_has_subquery(e.get())) {
              return false;
            }
          }
          break;
        }
        case LogicalPlanKind::FILTER: {
          if (seen_filter) {
            return false;
          }
          seen_filter = true;
          const auto& f = static_cast<const LogicalFilter&>(*cur);
          if (expr_has_subquery(f.predicate.get()) ||
              !filter_is_simple_conjunction(f.predicate.get())) {
            return false;
          }
          break;
        }
        case LogicalPlanKind::LIMIT: {
          const auto& l = static_cast<const LogicalLimit&>(*cur);
          if (expr_has_subquery(l.limit.get()) ||
              expr_has_subquery(l.offset.get())) {
            return false;
          }
          break;
        }
        case LogicalPlanKind::LOCK_ROWS:
          break;
        case LogicalPlanKind::UPDATE: {
          const auto& u = static_cast<const LogicalUpdate&>(*cur);
          if (u.has_from_clause || expr_has_subquery(u.where_predicate.get())) {
            return false;
          }
          for (const auto& a : u.assignments) {
            if (expr_has_subquery(a.value.get())) {
              return false;
            }
          }
          break;
        }
        case LogicalPlanKind::DELETE: {
          const auto& d = static_cast<const LogicalDelete&>(*cur);
          if (d.has_from_clause || expr_has_subquery(d.where_predicate.get())) {
            return false;
          }
          break;
        }
        case LogicalPlanKind::INSERT: {
          const auto& ins = static_cast<const LogicalInsert&>(*cur);
          if (ins.on_conflict.has_value()) {
            if (expr_has_subquery(ins.on_conflict->where_expr.get())) {
              return false;
            }
            for (const auto& a : ins.on_conflict->assignments) {
              if (expr_has_subquery(a.value.get())) {
                return false;
              }
            }
          }
          break;
        }
        case LogicalPlanKind::VALUES: {
          const auto& v = static_cast<const LogicalValues&>(*cur);
          for (const auto& row : v.rows) {
            for (const auto& e : row) {
              if (expr_has_subquery(e.get())) {
                return false;
              }
            }
          }
          break;
        }
        case LogicalPlanKind::GET: {
          const auto& g = static_cast<const LogicalGet&>(*cur);
          if (ctx.config.enable_constraint_rewrites &&
              (!g.check_constraints.empty() ||
               (g.table != nullptr && !g.table->check_constraints.empty()))) {
            return false;
          }
          break;
        }
        default:
          return false;
      }

      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    return true;
  };

  if (is_simple_oltp_plan(plan.get())) {
    if (ctx.stats != nullptr) {
      ctx.stats->rewrite_iterations = 0;
      ctx.stats->rewrite_converged = true;
    }

    plan = SelectIndexesInPlan(std::move(plan), ctx);
    if (plan == nullptr) {
      return nullptr;
    }

    PruneColumnsInPlan(plan.get(), ctx.catalog);
    FinalizeCoveringFlags(plan.get());
    return plan;
  }

  // Stage 1b: Subquery & LATERAL decorrelation (full OLAP / complex path).
  plan = Optimizer::DecorrelateSubqueries(std::move(plan));
  if (plan == nullptr) {
    return nullptr;
  }

  // Stage 2: Bounded fixed-point rewrite group.
  // Iterates `outer_join_simplification -> predicate_pushdown ->
  // equivalence_classes -> constant_folding` until the plan's canonical
  // structural signature stabilizes or `max_iters` is reached.
  const uint32_t max_iters =
      std::clamp(ctx.config.max_rewrite_iterations, 1u,
                 kMaxRewriteIterationsLimit);
  uint32_t iterations_run = 0;
  bool converged = false;

  PlanRewriteSignature prev_sig = ComputePlanRewriteSignature(plan.get());
  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    ++iterations_run;

    plan = SimplifyOuterJoinsInPlan(std::move(plan));
    if (plan == nullptr) {
      return nullptr;
    }

    plan = PushDownPredicatesInPlan(std::move(plan));
    if (plan == nullptr) {
      return nullptr;
    }

    plan = ApplyEquivalenceClassesInPlan(std::move(plan));
    if (plan == nullptr) {
      return nullptr;
    }

    if (ctx.config.enable_constraint_rewrites) {
      plan = ApplyConstraintRewritesInPlan(std::move(plan), ctx);
      if (plan == nullptr) {
        return nullptr;
      }
    }

    if (ctx.config.toggles.enable_partitioned_topn) {
      plan = RewritePartitionedTopNInPlan(std::move(plan), ctx);
      if (plan == nullptr) {
        return nullptr;
      }
    }

    plan = FoldConstantsAndSimplifyPlan(std::move(plan));
    if (plan == nullptr) {
      return nullptr;
    }

    const PlanRewriteSignature next_sig =
        ComputePlanRewriteSignature(plan.get());
    if (next_sig == prev_sig) {
      converged = true;
      break;
    }
    prev_sig = next_sig;
  }

  if (ctx.stats != nullptr) {
    ctx.stats->rewrite_iterations = iterations_run;
    ctx.stats->rewrite_converged = converged;
  }

  // Stage 2.5: Post-rewrite CBO structural rewrites:
  //   1. Cost-Based CTE materialization vs inlining (runs before Eager Agg &
  //      Stage 3 so pushed consumer filters & inlined joins optimize globally).
  //   2. Cost-Based Eager Aggregation (runs right before Stage 3 so DPhyp join
  //      ordering sees reduced `PartialAgg(F)` cardinalities).
  plan = OptimizeCteDecisionsInPlan(std::move(plan), ctx);
  if (plan == nullptr) {
    return nullptr;
  }

  plan = ApplyEagerAggregationInPlan(std::move(plan), ctx);
  if (plan == nullptr) {
    return nullptr;
  }

  // Stage 3: Context-aware CBO join ordering & access-path selection.
  plan = ReorderJoinsInPlan(std::move(plan), ctx);
  if (plan == nullptr) {
    return nullptr;
  }

  plan = SelectIndexesInPlan(std::move(plan), ctx);
  if (plan == nullptr) {
    return nullptr;
  }

  plan = RewriteLargeInListsInPlan(std::move(plan), ctx);
  if (plan == nullptr) {
    return nullptr;
  }

  // Stage 4: Top-down column pruning & covering-index finalization.
  PruneColumnsInPlan(plan.get(), ctx.catalog);
  FinalizeCoveringFlags(plan.get());

  return plan;
}

std::unique_ptr<LogicalPlanNode> Optimizer::Optimize(
    std::unique_ptr<LogicalPlanNode> plan, const CatalogView& catalog,
    uint64_t snapshot_read_ts) {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  return Optimize(std::move(plan), ctx);
}

}  // namespace rocksql
