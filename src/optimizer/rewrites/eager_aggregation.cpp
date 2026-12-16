// =============================================================================
// optimizer/rewrites/eager_aggregation.cpp — Cost-Based Eager Aggregation Pass
// =============================================================================
//
// Stage 2.5 CBO pass pushing algebraic partial aggregation below
// `INNER` and `LEFT` joins onto a high-fan-in child relation `F` prior to
// Stage 3 DPhyp join ordering:
//
//   Before:
//     LogicalAggregate(G, aggs(F))
//       -> [Transparent Projection]
//       -> LogicalJoin(INNER | LEFT, cond, F, D)
//
//   After (non-AVG):
//     LogicalAggregate(G', final_aggs)   [preserves orig table_index/bindings]
//       -> LogicalJoin(INNER | LEFT, cond', PartialAgg(G_partial, partial_aggs)(F), D)
//
//   After (with AVG on INT4/INT8/FLOAT8):
//     LogicalProjection(orig_bindings)   [preserves orig table_index/bindings]
//       -> LogicalAggregate(G', final_aggs) [fresh table_index]
//         -> LogicalJoin(INNER | LEFT, cond', PartialAgg(F), D)
//
// Key Safety Invariants:
//   1. Non-empty `partial_group_by` (`k >= 1`): pushing a scalar (`k == 0`)
//      partial aggregate would synthesize 1 bogus row when `F` is empty.
//   2. `LEFT JOIN` nullable RHS (`F = children[1]`): strictly excludes `COUNT`
//      (`COUNT(*)` and `COUNT(r.x)`) because unmatched LHS rows turn partial
//      counts into `NULL` (`SUM(NULL) = NULL != 0`).
//   3. Exact 128-bit `AVG(INT4/INT8)` accumulation: accumulates partial sum in
//      `NUMERIC(38, 0)` so 64-bit sums (`> INT64_MAX`) never overflow and
//      large values (`> 2^53`) never lose IEEE-754 mantissa precision.
//   4. Non-exact FD types (`FLOAT8`, `INTERVAL`, `JSONB`): blocks grouping on
//      non-congruent expressions (e.g., `f::TEXT` distinguishing `-0.0`/`+0.0`)
//      or non-congruent join predicates.
//   5. Pure/fault-free expression safety: rejects `VOLATILE`, `SUBQUERY`,
//      `OUTER_COLUMN_REF`, `DISTINCT`, `GROUPING SETS`, and
//      `MayRaiseRuntimeError` expressions.
//   6. CBO cost gate: requires `|F| >= 64`, `partial_rows <= 0.5 * |F|`, and
//      `rewritten_cost < 0.95 * original_cost`.
// =============================================================================

#include "optimizer/rewrites/eager_aggregation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace {

constexpr double kMinEagerAggInputRows = 64.0;
constexpr double kMaxPartialReductionRatio = 0.50;
constexpr double kMinCostImprovementRatio = 0.95;

// Scoped RAII helper maintaining `CteLogicalPropertiesMap` entries during
// top-down recursion through `LogicalCteAnchor` and `LogicalRecursiveUnion`.
class ScopedCteEntry {
 public:
  ScopedCteEntry(
      ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map,
      uint64_t cte_id, CteProducerProperties props)
      : map_(map), cte_id_(cte_id) {
    auto it = map_->find(cte_id_);
    if (it != map_->end()) {
      prev_ = std::move(it->second);
      it->second = std::move(props);
    } else {
      map_->emplace(cte_id_, std::move(props));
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

// Returns true if `expr` contains `VOLATILE`, `SUBQUERY`, `OUTER_COLUMN_REF`,
// or an operation that `MayRaiseRuntimeError`.
bool ExprIsUnsafeForEagerAgg(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropOuterRef |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

bool ExprReferencesBinding(const BoundExpr* expr, ColumnBinding b) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [b](const BoundExpr& n) {
    return n.kind == BoundExprKind::COLUMN_REF &&
           static_cast<const BoundColumnRefExpr&>(n).binding == b;
  });
}

bool AllBindingsInSet(
    const BoundExpr* expr,
    const ankerl::unordered_dense::set<ColumnBinding>& allowed) {
  if (expr == nullptr) {
    return true;
  }
  return !AnyBoundExpr(*expr, [&](const BoundExpr& n) {
    if (n.kind == BoundExprKind::COLUMN_REF) {
      return !allowed.contains(
          static_cast<const BoundColumnRefExpr&>(n).binding);
    }
    return false;
  });
}

// Returns true iff `expr` is provably SQL NULL whenever every binding in
// `f_bindings` is NULL (used to prove a `LEFT JOIN` nullable-RHS aggregate
// ignores unmatched NULL-padded LHS rows).
bool IsNullWhenAllBindingsNull(
    const BoundExpr* expr,
    const ankerl::unordered_dense::set<ColumnBinding>& f_bindings) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      return f_bindings.contains(ref.binding);
    }
    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(*expr);
      return IsNullWhenAllBindingsNull(c.arg.get(), f_bindings);
    }
    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(*expr);
      return IsNullWhenAllBindingsNull(u.arg.get(), f_bindings);
    }
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      switch (b.op) {
        case BinaryOp::ADD:
        case BinaryOp::SUB:
        case BinaryOp::MUL:
        case BinaryOp::DIV:
        case BinaryOp::MOD:
        case BinaryOp::EQ:
        case BinaryOp::NEQ:
        case BinaryOp::LT:
        case BinaryOp::LTE:
        case BinaryOp::GT:
        case BinaryOp::GTE:
        case BinaryOp::CONCAT:
        case BinaryOp::LIKE:
        case BinaryOp::ILIKE:
        case BinaryOp::REGEX_MATCH:
        case BinaryOp::REGEX_NOT_MATCH:
        case BinaryOp::REGEX_IMATCH:
        case BinaryOp::REGEX_NOT_IMATCH:
          return IsNullWhenAllBindingsNull(b.left.get(), f_bindings) ||
                 IsNullWhenAllBindingsNull(b.right.get(), f_bindings);
        default:
          return false;
      }
    }
    case BoundExprKind::BOOL: {
      const auto& bo = static_cast<const BoundBoolExpr&>(*expr);
      if (bo.args.empty()) {
        return false;
      }
      if (bo.op == BoolOp::NOT) {
        return IsNullWhenAllBindingsNull(bo.args[0].get(), f_bindings);
      }
      for (const auto& a : bo.args) {
        if (!IsNullWhenAllBindingsNull(a.get(), f_bindings)) {
          return false;
        }
      }
      return true;
    }
    default:
      return false;
  }
}

// Returns true iff `expr` is provably NOT `TRUE` (i.e. `FALSE` or `NULL`)
// whenever every binding in `f_bindings` is NULL (used for aggregate
// `FILTER (WHERE ...)` on a `LEFT JOIN` nullable RHS).
bool IsNotTrueWhenAllBindingsNull(
    const BoundExpr* expr,
    const ankerl::unordered_dense::set<ColumnBinding>& f_bindings) noexcept {
  if (expr == nullptr) {
    return false;
  }
  if (IsNullWhenAllBindingsNull(expr, f_bindings)) {
    return true;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT: {
      const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
      return v.IsNull() || (v.Type().id == TypeId::BOOLEAN && !v.GetBool());
    }
    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      // `x IS NOT NULL` evaluates to `FALSE` when `x` is NULL.
      return nt.op == NullTestOp::IS_NOT_NULL &&
             IsNullWhenAllBindingsNull(nt.arg.get(), f_bindings);
    }
    case BoundExprKind::BOOL: {
      const auto& bo = static_cast<const BoundBoolExpr&>(*expr);
      if (bo.args.empty()) {
        return false;
      }
      if (bo.op == BoolOp::AND) {
        for (const auto& a : bo.args) {
          if (IsNotTrueWhenAllBindingsNull(a.get(), f_bindings)) {
            return true;
          }
        }
        return false;
      }
      if (bo.op == BoolOp::OR) {
        for (const auto& a : bo.args) {
          if (!IsNotTrueWhenAllBindingsNull(a.get(), f_bindings)) {
            return false;
          }
        }
        return true;
      }
      return false;
    }
    default:
      return false;
  }
}

enum class DecompKind : uint8_t {
  COUNT_TO_SUM,
  SUM_TO_SUM,
  SUM_INT_TO_NUMERIC_SUM,
  MIN_TO_MIN,
  MAX_TO_MAX,
  BOOL_AND_TO_BOOL_AND,
  BOOL_OR_TO_BOOL_OR,
  AVG_INT_TO_NUMERIC_SUM_COUNT,
  AVG_FLOAT_TO_FLOAT_SUM_COUNT,
};

struct AggDecompPlan {
  DecompKind kind;
  LogicalType orig_ret_type{TypeId::INVALID};
};

std::optional<AggDecompPlan> ClassifyAggregate(
    const BoundAggExpr* agg_expr, bool is_nullable_rhs, bool all_f_rows_survive,
    const ankerl::unordered_dense::set<ColumnBinding>& f_bindings) {
  if (agg_expr == nullptr || agg_expr->func == nullptr ||
      agg_expr->is_distinct || !agg_expr->order_by.empty()) {
    return std::nullopt;
  }
  if (agg_expr->return_type.id == TypeId::SQL_NULL ||
      agg_expr->return_type.id == TypeId::INVALID) {
    return std::nullopt;
  }
  if (ExprIsUnsafeForEagerAgg(agg_expr->filter_expr.get()) ||
      !AllBindingsInSet(agg_expr->filter_expr.get(), f_bindings)) {
    return std::nullopt;
  }
  for (const auto& arg : agg_expr->args) {
    if (arg == nullptr || arg->return_type.id == TypeId::SQL_NULL ||
        arg->return_type.id == TypeId::INVALID ||
        ExprIsUnsafeForEagerAgg(arg.get()) ||
        !AllBindingsInSet(arg.get(), f_bindings)) {
      return std::nullopt;
    }
  }

  const std::string_view name = agg_expr->func->name;
  if (name == "count") {
    // On `LEFT JOIN` nullable RHS, unmatched LHS rows produce NULL for partial
    // counts, turning `COUNT = 0` into `SUM(NULL) = NULL`. Strictly exclude.
    if (is_nullable_rhs) {
      return std::nullopt;
    }
    if (!agg_expr->is_star && agg_expr->args.size() != 1) {
      return std::nullopt;
    }
    return AggDecompPlan{DecompKind::COUNT_TO_SUM, agg_expr->return_type};
  }

  if (agg_expr->is_star || agg_expr->args.size() != 1) {
    return std::nullopt;
  }

  // On `LEFT JOIN` nullable RHS, unmatched LHS rows produce a NULL-padded `F`
  // tuple in the original query. Pushing `PartialAgg(F)` produces no matching
  // RHS group (so `FinalAgg` receives `NULL`), which is sound ONLY if the
  // aggregate provably ignores a NULL-padded `F` tuple — i.e. its argument
  // evaluates to `NULL` OR its `FILTER` clause evaluates to non-`TRUE` when
  // every `F` binding is `NULL`.
  if (is_nullable_rhs) {
    const bool arg_is_null =
        IsNullWhenAllBindingsNull(agg_expr->args[0].get(), f_bindings);
    const bool filter_skips =
        agg_expr->filter_expr != nullptr &&
        IsNotTrueWhenAllBindingsNull(agg_expr->filter_expr.get(), f_bindings);
    if (!arg_is_null && !filter_skips) {
      return std::nullopt;
    }
  }

  if (name == "sum") {
    const TypeId rt = agg_expr->return_type.id;
    if (rt == TypeId::INT8) {
      // When join may discard unmatched `F` rows (`!all_f_rows_survive`),
      // accumulate partial sums in exact 128-bit `NUMERIC(38, 0)` and cast
      // back to `INT8` after `FinalAgg` so join-discarded groups never raise a
      // spurious `22003 bigint out of range` overflow before the join.
      return AggDecompPlan{all_f_rows_survive
                               ? DecompKind::SUM_TO_SUM
                               : DecompKind::SUM_INT_TO_NUMERIC_SUM,
                           agg_expr->return_type};
    }
    if (rt == TypeId::FLOAT8 || rt == TypeId::NUMERIC ||
        rt == TypeId::INTERVAL) {
      // `FLOAT8`, `NUMERIC`, and `INTERVAL` sums can raise `22003` overflow on
      // join-discarded groups unless every `F` row is guaranteed to survive
      // (`LEFT JOIN` preserved LHS).
      if (!all_f_rows_survive) {
        return std::nullopt;
      }
      return AggDecompPlan{DecompKind::SUM_TO_SUM, agg_expr->return_type};
    }
    return std::nullopt;
  }

  if (name == "min") {
    return AggDecompPlan{DecompKind::MIN_TO_MIN, agg_expr->return_type};
  }

  if (name == "max") {
    return AggDecompPlan{DecompKind::MAX_TO_MAX, agg_expr->return_type};
  }

  if (name == "bool_and") {
    return AggDecompPlan{DecompKind::BOOL_AND_TO_BOOL_AND,
                         agg_expr->return_type};
  }

  if (name == "bool_or") {
    return AggDecompPlan{DecompKind::BOOL_OR_TO_BOOL_OR, agg_expr->return_type};
  }

  if (name == "avg") {
    const TypeId arg_t = agg_expr->args[0]->return_type.id;
    if (arg_t == TypeId::INT4 || arg_t == TypeId::INT8) {
      return AggDecompPlan{DecompKind::AVG_INT_TO_NUMERIC_SUM_COUNT,
                           agg_expr->return_type};
    }
    if (arg_t == TypeId::FLOAT8) {
      // `SUM(FLOAT8)` in `PartialAgg(F)` can overflow on join-discarded rows
      // (`CheckedAddFloat8` -> `22003`) unless every `F` row survives the join.
      if (!all_f_rows_survive) {
        return std::nullopt;
      }
      return AggDecompPlan{DecompKind::AVG_FLOAT_TO_FLOAT_SUM_COUNT,
                           agg_expr->return_type};
    }
    // Exclude AVG(NUMERIC) and AVG(INTERVAL) per specification.
    return std::nullopt;
  }

  return std::nullopt;
}

// Clones `work_aggs` + `work_group_by` + `join.condition` and builds the
// candidate `FinalAgg -> Join(PartialAgg(F), D)` (plus wrapper `Projection`
// when `AVG` is present), temporarily moving `join->children[0..1]` inside.
// Populates `*out_partial_agg` so the caller can read `partial_agg`'s derived
// cardinality and later restore `join->children` if the candidate is rejected.
struct BuiltCandidate {
  std::unique_ptr<LogicalPlanNode> root;
  LogicalJoin* cand_join = nullptr;
  LogicalAggregate* partial_agg = nullptr;
  size_t f_side = 0;
};

BuiltCandidate BuildCandidateTree(
    const LogicalAggregate& orig_agg, const LogicalJoin& orig_join,
    std::unique_ptr<LogicalPlanNode> f_child,
    std::unique_ptr<LogicalPlanNode> d_child, size_t f_side,
    const std::vector<ColumnBinding>& partial_gb_bindings,
    const ankerl::unordered_dense::map<ColumnBinding, size_t>& f_binding_to_idx,
    const std::vector<std::unique_ptr<BoundExpr>>& work_group_by,
    const std::vector<std::unique_ptr<BoundAggExpr>>& work_aggs,
    const std::vector<AggDecompPlan>& decomps) {
  const auto& registry = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = registry.LookupAggregate("sum");
  const AggregateFunction* count_fn = registry.LookupAggregate("count");

  const uint64_t partial_tbl_idx = AllocateTableIndex();
  const LogicalType numeric38_0 =
      LogicalType::Numeric(LogicalType::kMaxNumericPrecision, 0);
  const LogicalType int8_type{TypeId::INT8};
  const LogicalType float8_type{TypeId::FLOAT8};

  // 1. Build PartialAgg(F) group_by keys & remap map `f_binding -> partial_ref`.
  std::vector<std::unique_ptr<BoundExpr>> partial_gb;
  std::vector<ColumnSchema> partial_schema;
  partial_gb.reserve(partial_gb_bindings.size());
  partial_schema.reserve(partial_gb_bindings.size() + decomps.size() * 2);

  std::vector<std::unique_ptr<BoundColumnRefExpr>> owned_partial_refs;
  owned_partial_refs.reserve(partial_gb_bindings.size());
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> f_to_partial;

  for (size_t i = 0; i < partial_gb_bindings.size(); ++i) {
    const ColumnBinding orig_b = partial_gb_bindings[i];
    const size_t col_pos = f_binding_to_idx.at(orig_b);
    const ColumnSchema& cs = f_child->schema[col_pos];

    partial_gb.push_back(
        std::make_unique<BoundColumnRefExpr>(orig_b, cs.type, cs.name));
    partial_schema.push_back(cs);

    owned_partial_refs.push_back(std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{partial_tbl_idx, static_cast<uint32_t>(i)}, cs.type,
        cs.name));
    f_to_partial.emplace(orig_b, owned_partial_refs.back().get());
  }

  // 2. Build PartialAgg aggregates & record slot offsets for FinalAgg.
  std::vector<std::unique_ptr<BoundAggExpr>> partial_aggs;
  struct PartialSlotMapping {
    size_t primary_slot = 0;  // PartialAgg column index (sum/cnt/min/max/bool)
    size_t secondary_slot = 0;  // PartialAgg column index for AVG count
  };
  std::vector<PartialSlotMapping> slot_maps;
  slot_maps.reserve(decomps.size());

  bool needs_wrapper_projection = false;
  for (size_t i = 0; i < decomps.size(); ++i) {
    const BoundAggExpr& src = *work_aggs[i];
    const AggDecompPlan& dp = decomps[i];
    const size_t base_col = partial_schema.size();

    if (dp.kind == DecompKind::AVG_INT_TO_NUMERIC_SUM_COUNT ||
        dp.kind == DecompKind::AVG_FLOAT_TO_FLOAT_SUM_COUNT) {
      needs_wrapper_projection = true;

      // Partial #1: SUM(CAST(e AS NUMERIC(38, 0))) or SUM(e).
      std::vector<std::unique_ptr<BoundExpr>> sum_args;
      LogicalType sum_ret_type = float8_type;
      if (dp.kind == DecompKind::AVG_INT_TO_NUMERIC_SUM_COUNT) {
        sum_args.push_back(
            std::make_unique<BoundCastExpr>(src.args[0]->Clone(), numeric38_0));
        sum_ret_type = numeric38_0;
      } else {
        sum_args.push_back(src.args[0]->Clone());
      }
      partial_aggs.push_back(std::make_unique<BoundAggExpr>(
          sum_fn, sum_ret_type, std::move(sum_args), /*star=*/false,
          /*distinct=*/false,
          src.filter_expr ? src.filter_expr->Clone() : nullptr));
      partial_schema.push_back(
          ColumnSchema{"__p_avg_sum_" + std::to_string(i), sum_ret_type});

      // Partial #2: COUNT(e) preserving filter_expr.
      std::vector<std::unique_ptr<BoundExpr>> cnt_args;
      cnt_args.push_back(src.args[0]->Clone());
      partial_aggs.push_back(std::make_unique<BoundAggExpr>(
          count_fn, int8_type, std::move(cnt_args), /*star=*/false,
          /*distinct=*/false,
          src.filter_expr ? src.filter_expr->Clone() : nullptr));
      partial_schema.push_back(
          ColumnSchema{"__p_avg_cnt_" + std::to_string(i), int8_type});

      slot_maps.push_back(PartialSlotMapping{base_col, base_col + 1});
    } else if (dp.kind == DecompKind::SUM_INT_TO_NUMERIC_SUM) {
      needs_wrapper_projection = true;

      // Accumulate partial integer sum in 128-bit `NUMERIC(38, 0)` so groups
      // discarded by the join never raise spurious `INT8` overflow.
      std::vector<std::unique_ptr<BoundExpr>> sum_args;
      sum_args.push_back(
          std::make_unique<BoundCastExpr>(src.args[0]->Clone(), numeric38_0));
      partial_aggs.push_back(std::make_unique<BoundAggExpr>(
          sum_fn, numeric38_0, std::move(sum_args), /*star=*/false,
          /*distinct=*/false,
          src.filter_expr ? src.filter_expr->Clone() : nullptr));
      partial_schema.push_back(
          ColumnSchema{"__p_sum_num_" + std::to_string(i), numeric38_0});
      slot_maps.push_back(PartialSlotMapping{base_col, 0});
    } else {
      partial_aggs.push_back(src.CloneAgg());
      partial_schema.push_back(
          ColumnSchema{"__p_agg_" + std::to_string(i), src.return_type});
      slot_maps.push_back(PartialSlotMapping{base_col, 0});
    }
  }

  auto partial_agg_node = std::make_unique<LogicalAggregate>(
      std::move(partial_gb), std::move(partial_aggs), std::move(partial_schema),
      std::move(f_child), partial_tbl_idx);
  LogicalAggregate* partial_agg_ptr = partial_agg_node.get();

  // 3. Build rewritten Join(PartialAgg(F), D) with remapped join condition.
  std::unique_ptr<BoundExpr> new_cond =
      orig_join.condition ? optimizer_detail::SubstituteColumnBindings(
                                orig_join.condition->Clone(), f_to_partial)
                          : nullptr;

  std::unique_ptr<LogicalPlanNode> left_in =
      (f_side == 0)
          ? std::unique_ptr<LogicalPlanNode>(std::move(partial_agg_node))
          : std::move(d_child);
  std::unique_ptr<LogicalPlanNode> right_in =
      (f_side == 0)
          ? std::move(d_child)
          : std::unique_ptr<LogicalPlanNode>(std::move(partial_agg_node));

  auto cand_join_node =
      std::make_unique<LogicalJoin>(orig_join.join_type, std::move(new_cond),
                                    std::move(left_in), std::move(right_in));
  LogicalJoin* cand_join_ptr = cand_join_node.get();

  // 4. Build FinalAgg group_by keys (remapped from F to PartialAgg).
  std::vector<std::unique_ptr<BoundExpr>> final_gb;
  final_gb.reserve(work_group_by.size());
  for (const auto& gb : work_group_by) {
    final_gb.push_back(
        optimizer_detail::SubstituteColumnBindings(gb->Clone(), f_to_partial));
  }

  // 5. Build FinalAgg aggregates.
  std::vector<std::unique_ptr<BoundAggExpr>> final_aggs;
  std::vector<ColumnSchema> final_schema;
  if (needs_wrapper_projection) {
    final_schema.reserve(orig_agg.group_by.size() + decomps.size() * 2);
    for (size_t i = 0; i < orig_agg.group_by.size(); ++i) {
      final_schema.push_back(orig_agg.schema[i]);
    }
  }

  struct FinalSlotMapping {
    size_t primary_slot = 0;
    size_t secondary_slot = 0;
  };
  std::vector<FinalSlotMapping> final_slots;
  final_slots.reserve(decomps.size());

  for (size_t i = 0; i < decomps.size(); ++i) {
    const AggDecompPlan& dp = decomps[i];
    const PartialSlotMapping& psm = slot_maps[i];
    const ColumnBinding p_primary_b =
        partial_agg_ptr->bindings[psm.primary_slot];
    const ColumnSchema& p_primary_cs =
        partial_agg_ptr->schema[psm.primary_slot];

    auto make_final_agg = [](const AggregateFunction* fn,
                             const LogicalType& ret_t, ColumnBinding ref_b,
                             const ColumnSchema& ref_cs) {
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.push_back(std::make_unique<BoundColumnRefExpr>(ref_b, ref_cs.type,
                                                          ref_cs.name));
      return std::make_unique<BoundAggExpr>(fn, ret_t, std::move(args));
    };

    if (dp.kind == DecompKind::AVG_INT_TO_NUMERIC_SUM_COUNT ||
        dp.kind == DecompKind::AVG_FLOAT_TO_FLOAT_SUM_COUNT) {
      const size_t f_base = final_schema.size();
      const ColumnBinding p_cnt_b =
          partial_agg_ptr->bindings[psm.secondary_slot];
      const ColumnSchema& p_cnt_cs =
          partial_agg_ptr->schema[psm.secondary_slot];

      final_aggs.push_back(
          make_final_agg(sum_fn, p_primary_cs.type, p_primary_b, p_primary_cs));
      final_schema.push_back(
          ColumnSchema{"__f_avg_sum_" + std::to_string(i), p_primary_cs.type});

      final_aggs.push_back(
          make_final_agg(sum_fn, int8_type, p_cnt_b, p_cnt_cs));
      final_schema.push_back(
          ColumnSchema{"__f_avg_cnt_" + std::to_string(i), int8_type});

      final_slots.push_back(FinalSlotMapping{f_base, f_base + 1});
    } else if (dp.kind == DecompKind::SUM_INT_TO_NUMERIC_SUM) {
      const size_t f_col = final_schema.size();
      final_aggs.push_back(
          make_final_agg(sum_fn, numeric38_0, p_primary_b, p_primary_cs));
      final_schema.push_back(
          ColumnSchema{"__f_sum_num_" + std::to_string(i), numeric38_0});
      final_slots.push_back(FinalSlotMapping{f_col, 0});
    } else {
      const AggregateFunction* final_fn =
          (dp.kind == DecompKind::COUNT_TO_SUM) ? sum_fn : work_aggs[i]->func;
      final_aggs.push_back(make_final_agg(final_fn, dp.orig_ret_type,
                                          p_primary_b, p_primary_cs));
      if (needs_wrapper_projection) {
        const size_t f_col = final_schema.size();
        final_schema.push_back(orig_agg.schema[orig_agg.group_by.size() + i]);
        final_slots.push_back(FinalSlotMapping{f_col, 0});
      }
    }
  }

  std::unique_ptr<LogicalPlanNode> root;
  if (!needs_wrapper_projection) {
    // Preserve exact original `table_index`, `schema`, and `bindings` so zero
    // parent nodes require remapping.
    root = std::make_unique<LogicalAggregate>(
        std::move(final_gb), std::move(final_aggs), orig_agg.schema,
        std::move(cand_join_node), orig_agg.table_index,
        std::vector<std::vector<size_t>>{}, std::vector<std::vector<size_t>>{},
        orig_agg.bindings);
  } else {
    const uint64_t final_tbl_idx = AllocateTableIndex();
    auto final_agg_node = std::make_unique<LogicalAggregate>(
        std::move(final_gb), std::move(final_aggs), std::move(final_schema),
        std::move(cand_join_node), final_tbl_idx);

    std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
    proj_exprs.reserve(orig_agg.schema.size());

    // Forward group_by columns 1:1.
    for (size_t i = 0; i < orig_agg.group_by.size(); ++i) {
      proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          final_agg_node->bindings[i], final_agg_node->schema[i].type,
          final_agg_node->schema[i].name));
    }

    // Forward direct aggregates, cast widened integer sums, and compute exact
    // AVG ratios.
    for (size_t i = 0; i < decomps.size(); ++i) {
      const AggDecompPlan& dp = decomps[i];
      const FinalSlotMapping& fsm = final_slots[i];
      const ColumnBinding sum_b = final_agg_node->bindings[fsm.primary_slot];
      const ColumnSchema& sum_cs = final_agg_node->schema[fsm.primary_slot];

      if (dp.kind == DecompKind::AVG_INT_TO_NUMERIC_SUM_COUNT ||
          dp.kind == DecompKind::AVG_FLOAT_TO_FLOAT_SUM_COUNT) {
        const ColumnBinding cnt_b =
            final_agg_node->bindings[fsm.secondary_slot];
        const ColumnSchema& cnt_cs = final_agg_node->schema[fsm.secondary_slot];

        // CASE WHEN cnt IS NULL OR cnt = 0::INT8 THEN NULL::FLOAT8
        //      ELSE CAST(sum AS FLOAT8) / CAST(cnt AS FLOAT8) END
        auto cond_is_null = std::make_unique<BoundNullTestExpr>(
            NullTestOp::IS_NULL, std::make_unique<BoundColumnRefExpr>(
                                     cnt_b, cnt_cs.type, cnt_cs.name));
        auto cond_eq_zero = std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<BoundColumnRefExpr>(cnt_b, cnt_cs.type,
                                                 cnt_cs.name),
            std::make_unique<BoundConstantExpr>(Value::MakeInt8(0)));
        auto when_cond = std::make_unique<BoundBoolExpr>(
            BoolOp::OR, std::move(cond_is_null), std::move(cond_eq_zero));

        auto null_float =
            std::make_unique<BoundConstantExpr>(Value::Null(float8_type));

        std::unique_ptr<BoundExpr> numer = std::make_unique<BoundColumnRefExpr>(
            sum_b, sum_cs.type, sum_cs.name);
        if (sum_cs.type.id != TypeId::FLOAT8) {
          numer =
              std::make_unique<BoundCastExpr>(std::move(numer), float8_type);
        }
        auto denom = std::make_unique<BoundCastExpr>(
            std::make_unique<BoundColumnRefExpr>(cnt_b, cnt_cs.type,
                                                 cnt_cs.name),
            float8_type);
        auto quotient = std::make_unique<BoundBinaryExpr>(
            BinaryOp::DIV, float8_type, std::move(numer), std::move(denom));

        std::vector<BoundCaseWhen> whens;
        whens.push_back(
            BoundCaseWhen{std::move(when_cond), std::move(null_float)});
        proj_exprs.push_back(std::make_unique<BoundCaseExpr>(
            float8_type, std::move(whens), std::move(quotient)));
      } else if (dp.kind == DecompKind::SUM_INT_TO_NUMERIC_SUM) {
        proj_exprs.push_back(std::make_unique<BoundCastExpr>(
            std::make_unique<BoundColumnRefExpr>(sum_b, sum_cs.type,
                                                 sum_cs.name),
            dp.orig_ret_type));
      } else {
        proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            sum_b, sum_cs.type, sum_cs.name));
      }
    }

    // Wrapper Projection preserves exact original `table_index`, `schema`, and
    // `bindings` so parent nodes stay untouched.
    root = std::make_unique<LogicalProjection>(
        std::move(proj_exprs), orig_agg.schema, std::move(final_agg_node),
        orig_agg.table_index, orig_agg.bindings);
  }

  return BuiltCandidate{std::move(root), cand_join_ptr, partial_agg_ptr,
                        f_side};
}

// Restores `F` and `D` from a discarded `BuiltCandidate` back into `orig_join`.
void RestoreJoinChildren(LogicalJoin* orig_join, BuiltCandidate* cand) {
  std::unique_ptr<LogicalPlanNode> f_child =
      std::move(cand->partial_agg->children[0]);
  std::unique_ptr<LogicalPlanNode> d_child =
      std::move(cand->cand_join->children[1 - cand->f_side]);
  orig_join->children[cand->f_side] = std::move(f_child);
  orig_join->children[1 - cand->f_side] = std::move(d_child);
}

std::unique_ptr<LogicalPlanNode> TryEagerAggregation(
    std::unique_ptr<LogicalPlanNode> agg_node, const OptimizerContext& ctx) {
  auto& agg = static_cast<LogicalAggregate&>(*agg_node);

  // 1. Preconditions on LogicalAggregate: single-set non-empty GROUP BY.
  if (agg.group_by.empty() || !agg.grouping_sets.empty() ||
      !agg.grouping_func_args.empty() || agg.children.size() != 1 ||
      agg.children[0] == nullptr) {
    return agg_node;
  }

  // 2. Match `LogicalAggregate -> [Transparent Projection] -> LogicalJoin`.
  LogicalJoin* join = nullptr;
  const LogicalProjection* transparent_proj = nullptr;
  if (agg.children[0]->kind == LogicalPlanKind::JOIN) {
    join = static_cast<LogicalJoin*>(agg.children[0].get());
  } else if (agg.children[0]->kind == LogicalPlanKind::PROJECTION) {
    const auto* proj =
        static_cast<const LogicalProjection*>(agg.children[0].get());
    if (proj->children.size() == 1 && proj->children[0] != nullptr &&
        proj->children[0]->kind == LogicalPlanKind::JOIN) {
      auto* j = static_cast<LogicalJoin*>(proj->children[0].get());
      ankerl::unordered_dense::set<ColumnBinding> join_bindings(
          j->bindings.begin(), j->bindings.end());
      bool all_direct_col_refs =
          (proj->expressions.size() == proj->bindings.size());
      for (const auto& e : proj->expressions) {
        if (e == nullptr || e->kind != BoundExprKind::COLUMN_REF ||
            !join_bindings.contains(
                static_cast<const BoundColumnRefExpr&>(*e).binding)) {
          all_direct_col_refs = false;
          break;
        }
      }
      if (all_direct_col_refs) {
        transparent_proj = proj;
        join = j;
      }
    }
  }

  if (join == nullptr ||
      (join->join_type != JoinType::INNER &&
       join->join_type != JoinType::LEFT) ||
      join->children.size() != 2 || join->children[0] == nullptr ||
      join->children[1] == nullptr) {
    return agg_node;
  }

  // 3. Build working copies of `group_by` and `aggregates` (unwrapping any
  //    transparent `LogicalProjection` cleanly without mutating `agg`).
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> proj_map;
  if (transparent_proj != nullptr) {
    for (size_t i = 0; i < transparent_proj->bindings.size(); ++i) {
      proj_map.emplace(transparent_proj->bindings[i],
                       transparent_proj->expressions[i].get());
    }
  }

  std::vector<std::unique_ptr<BoundExpr>> work_group_by;
  work_group_by.reserve(agg.group_by.size());
  for (const auto& gb : agg.group_by) {
    if (gb == nullptr) {
      return agg_node;
    }
    auto cloned = gb->Clone();
    if (!proj_map.empty()) {
      cloned = optimizer_detail::SubstituteColumnBindings(std::move(cloned),
                                                          proj_map);
    }
    if (ExprIsUnsafeForEagerAgg(cloned.get())) {
      return agg_node;
    }
    work_group_by.push_back(std::move(cloned));
  }

  if (ExprIsUnsafeForEagerAgg(join->condition.get())) {
    return agg_node;
  }

  std::vector<std::unique_ptr<BoundAggExpr>> work_aggs;
  work_aggs.reserve(agg.aggregates.size());
  for (const auto& a : agg.aggregates) {
    if (a == nullptr) {
      return agg_node;
    }
    auto cloned = a->CloneAgg();
    if (!proj_map.empty()) {
      for (auto& arg : cloned->args) {
        if (arg != nullptr) {
          arg = optimizer_detail::SubstituteColumnBindings(std::move(arg),
                                                           proj_map);
        }
      }
      if (cloned->filter_expr != nullptr) {
        cloned->filter_expr = optimizer_detail::SubstituteColumnBindings(
            std::move(cloned->filter_expr), proj_map);
      }
    }
    work_aggs.push_back(std::move(cloned));
  }

  // 4. Derive baseline properties & cost ONCE before evaluating sides.
  OptimizerContext eval_ctx = ctx;
  eval_ctx.logical_props = nullptr;

  LogicalPropertyDeriver base_deriver(
      eval_ctx.catalog, eval_ctx.snapshot_read_ts, eval_ctx.cte_props,
      SelectivityConfigFrom(eval_ctx));
  const double orig_cost =
      CostModel::EstimateLogicalPlan(*agg_node, eval_ctx).cost;

  // Collect bindings referenced by `join->condition` and `work_group_by`.
  ankerl::unordered_dense::set<ColumnBinding> required_by_join_or_gb;
  CollectReferencedBindings(join->condition.get(), &required_by_join_or_gb);
  for (const auto& gb : work_group_by) {
    CollectReferencedBindings(gb.get(), &required_by_join_or_gb);
  }

  struct SidePlan {
    size_t side = 0;
    double cost = 0.0;
    std::vector<ColumnBinding> partial_gb_bindings;
    ankerl::unordered_dense::map<ColumnBinding, size_t> f_binding_to_idx;
    std::vector<AggDecompPlan> decomps;
  };
  std::optional<SidePlan> best_side;

  // 5. Evaluate pushing PartialAgg onto side 0 (LHS) and side 1 (RHS).
  for (size_t side = 0; side < 2; ++side) {
    const LogicalPlanNode& f_ref = *join->children[side];
    const bool is_nullable_rhs =
        (join->join_type == JoinType::LEFT && side == 1);

    const LogicalProperties& f_props = base_deriver.Derive(f_ref);
    if (f_props.known_empty || f_props.estimated_rows < kMinEagerAggInputRows) {
      continue;
    }

    ankerl::unordered_dense::set<ColumnBinding> f_bindings(
        f_ref.bindings.begin(), f_ref.bindings.end());
    ankerl::unordered_dense::map<ColumnBinding, size_t> f_binding_to_idx;
    f_binding_to_idx.reserve(f_ref.bindings.size());
    for (size_t i = 0; i < f_ref.bindings.size(); ++i) {
      f_binding_to_idx.emplace(f_ref.bindings[i], i);
    }

    // Collect `partial_group_by` bindings of `F` in deterministic schema order.
    std::vector<ColumnBinding> partial_gb_bindings;
    for (const ColumnBinding& b : f_ref.bindings) {
      if (required_by_join_or_gb.contains(b)) {
        partial_gb_bindings.push_back(b);
      }
    }

    // Mandatory Gate: `k >= 1` (never push scalar `k == 0` partial agg).
    if (partial_gb_bindings.empty()) {
      continue;
    }

    // Skip immediately if `partial_group_by` already contains a strict unique
    // key of `F` (zero grouping reduction possible).
    ankerl::unordered_dense::set<ColumnBinding> pgb_set(
        partial_gb_bindings.begin(), partial_gb_bindings.end());
    if (f_props.HasUniqueKeySubsetOf(pgb_set, /*require_strict=*/true)) {
      continue;
    }

    // Exact FD Type Safety: non-exact columns (`FLOAT8`, `INTERVAL`, `JSONB`)
    // may only be grouped early if they appear strictly as bare column refs in
    // `work_group_by` and SQL-equality-congruent comparisons in `join.condition`.
    bool fd_types_ok = true;
    for (const ColumnBinding& b : partial_gb_bindings) {
      const LogicalType& col_type = f_ref.schema[f_binding_to_idx[b]].type;
      if (!IsExactFdType(col_type)) {
        for (const auto& gb : work_group_by) {
          if (ExprReferencesBinding(gb.get(), b)) {
            if (gb->kind != BoundExprKind::COLUMN_REF ||
                static_cast<const BoundColumnRefExpr&>(*gb).binding != b) {
              fd_types_ok = false;
              break;
            }
          }
        }
        if (!fd_types_ok) {
          break;
        }
        ankerl::unordered_dense::set<ColumnBinding> single_non_exact{b};
        if (!optimizer_detail::IsCongruentForSqlEquality(join->condition.get(),
                                                         single_non_exact)) {
          fd_types_ok = false;
          break;
        }
      }
    }
    if (!fd_types_ok) {
      continue;
    }

    // Validate all aggregates against `F`, `is_nullable_rhs`, and whether
    // every `F` row is guaranteed to survive the join (`LEFT JOIN` LHS).
    const bool all_f_rows_survive =
        (join->join_type == JoinType::LEFT && side == 0);
    std::vector<AggDecompPlan> decomps;
    decomps.reserve(work_aggs.size());
    bool all_aggs_ok = true;
    for (const auto& a : work_aggs) {
      auto dp = ClassifyAggregate(a.get(), is_nullable_rhs, all_f_rows_survive,
                                  f_bindings);
      if (!dp.has_value()) {
        all_aggs_ok = false;
        break;
      }
      decomps.push_back(*dp);
    }
    if (!all_aggs_ok) {
      continue;
    }

    // Temporarily move `F` and `D` into candidate tree to measure reduction
    // and full subtree cost, then immediately restore `join->children`.
    BuiltCandidate cand = BuildCandidateTree(
        agg, *join, std::move(join->children[side]),
        std::move(join->children[1 - side]), side, partial_gb_bindings,
        f_binding_to_idx, work_group_by, work_aggs, decomps);

    LogicalPropertyDeriver cand_deriver(
        eval_ctx.catalog, eval_ctx.snapshot_read_ts, eval_ctx.cte_props,
        SelectivityConfigFrom(eval_ctx));
    const double partial_rows =
        cand_deriver.Derive(*cand.partial_agg).estimated_rows;

    double cand_cost = orig_cost;
    const bool passes_reduction =
        (partial_rows <= f_props.estimated_rows * kMaxPartialReductionRatio);
    if (passes_reduction) {
      cand_cost = CostModel::EstimateLogicalPlan(*cand.root, eval_ctx).cost;
    }

    RestoreJoinChildren(join, &cand);

    if (passes_reduction && cand_cost < orig_cost * kMinCostImprovementRatio) {
      if (!best_side.has_value() || cand_cost < best_side->cost) {
        best_side = SidePlan{side, cand_cost, std::move(partial_gb_bindings),
                             std::move(f_binding_to_idx), std::move(decomps)};
      }
    }
  }

  if (!best_side.has_value()) {
    return agg_node;
  }

  // 6. Commit the winning candidate side.
  BuiltCandidate winner = BuildCandidateTree(
      agg, *join, std::move(join->children[best_side->side]),
      std::move(join->children[1 - best_side->side]), best_side->side,
      best_side->partial_gb_bindings, best_side->f_binding_to_idx,
      work_group_by, work_aggs, best_side->decomps);

  if (ctx.stats != nullptr) {
    ++ctx.stats->eager_agg_rewrites;
  }
  return std::move(winner.root);
}

std::unique_ptr<LogicalPlanNode> ApplyEagerAggRecursive(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx,
    CteLogicalPropertiesMap* local_ctes) {
  if (node == nullptr) {
    return nullptr;
  }

  if (node->kind == LogicalPlanKind::CTE_ANCHOR) {
    auto& anchor = static_cast<LogicalCteAnchor&>(*node);
    if (anchor.children.size() == 2) {
      anchor.children[0] = ApplyEagerAggRecursive(std::move(anchor.children[0]),
                                                  ctx, local_ctes);
      if (anchor.children[0] != nullptr) {
        LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts,
                                       local_ctes, SelectivityConfigFrom(ctx));
        CteProducerProperties prod{deriver.Derive(*anchor.children[0]),
                                   anchor.children[0]->bindings};
        ScopedCteEntry guard(&local_ctes->cte_producers, anchor.cte_id,
                             std::move(prod));
        anchor.children[1] = ApplyEagerAggRecursive(
            std::move(anchor.children[1]), ctx, local_ctes);
      } else {
        anchor.children[1] = ApplyEagerAggRecursive(
            std::move(anchor.children[1]), ctx, local_ctes);
      }
    }
    return node;
  }

  if (node->kind == LogicalPlanKind::RECURSIVE_UNION) {
    auto& ru = static_cast<LogicalRecursiveUnion&>(*node);
    if (ru.children.size() == 2) {
      ru.children[0] =
          ApplyEagerAggRecursive(std::move(ru.children[0]), ctx, local_ctes);
      if (ru.children[0] != nullptr) {
        LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts,
                                       local_ctes, SelectivityConfigFrom(ctx));
        CteProducerProperties prod{deriver.Derive(*ru.children[0]),
                                   ru.children[0]->bindings};
        ScopedCteEntry guard(&local_ctes->work_table_producers, ru.cte_id,
                             std::move(prod));
        ru.children[1] =
            ApplyEagerAggRecursive(std::move(ru.children[1]), ctx, local_ctes);
      } else {
        ru.children[1] =
            ApplyEagerAggRecursive(std::move(ru.children[1]), ctx, local_ctes);
      }
    }
    return node;
  }

  for (auto& ch : node->children) {
    ch = ApplyEagerAggRecursive(std::move(ch), ctx, local_ctes);
  }

  if (node->kind == LogicalPlanKind::AGGREGATE) {
    OptimizerContext scoped_ctx = ctx;
    scoped_ctx.cte_props = local_ctes;
    scoped_ctx.logical_props = nullptr;
    return TryEagerAggregation(std::move(node), scoped_ctx);
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> ApplyEagerAggregationInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr || !ctx.config.toggles.enable_eager_aggregation) {
    return plan;
  }

  CteLogicalPropertiesMap local_ctes;
  if (ctx.cte_props != nullptr) {
    local_ctes = *ctx.cte_props;
  }
  return ApplyEagerAggRecursive(std::move(plan), ctx, &local_ctes);
}

}  // namespace rocksql
