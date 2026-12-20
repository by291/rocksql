// =============================================================================
// optimizer/rewrites/time_bucket_pushdown.cpp — Monotonic Bucket Range Pushdown
// =============================================================================

#include "optimizer/rewrites/time_bucket_pushdown.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/types/time_bucket_math.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/logical_plan_visitor.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::optimizer_detail {
namespace {

constexpr int64_t kDstSafetyPadUsecs = 26LL * 3600LL * rocksql::kUsecsPerSec;

// Extracts a session-independent compile-time constant value from `expr`.
// Handles direct `BoundConstantExpr` as well as `CAST(TEXT -> TIMESTAMPTZ)`
// whose literal carries an explicit timezone offset (verified by parsing under
// two distinct offsets and requiring identical UTC microseconds so cached
// plans remain 100% session-timezone-independent).
[[nodiscard]] std::optional<Value> TryExtractImmutableConstant(
    const BoundExpr* expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (expr->kind == BoundExprKind::CONSTANT) {
    const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
    if (v.IsNull()) {
      return std::nullopt;
    }
    return v;
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& c = static_cast<const BoundCastExpr&>(*expr);
    auto inner = TryExtractImmutableConstant(c.arg.get());
    if (!inner.has_value()) {
      return std::nullopt;
    }

    if (c.return_type.id == TypeId::TIMESTAMPTZ) {
      if (inner->Type().id == TypeId::TIMESTAMPTZ) {
        return inner;
      }
      if (inner->Type().id == TypeId::TEXT) {
        static const std::shared_ptr<const TimeZoneSpec> kPlusOne =
            TimeZoneSpec::MakeFixed("+01:00", 3600, "+01");
        auto utc_res = Value::ParseFromText(
            LogicalType{TypeId::TIMESTAMPTZ}, inner->GetText(),
            UtcTimeZone().get());
        auto off_res = Value::ParseFromText(
            LogicalType{TypeId::TIMESTAMPTZ}, inner->GetText(), kPlusOne.get());
        if (utc_res.ok() && off_res.ok() &&
            utc_res.value().GetTimestampTz() ==
                off_res.value().GetTimestampTz()) {
          return std::move(utc_res).value();
        }
      }
      return std::nullopt;
    }

    if (inner->Type().id != TypeId::TIMESTAMPTZ) {
      auto cast_res = inner->CastTo(c.return_type);
      if (cast_res.ok() && !cast_res.value().IsNull()) {
        return std::move(cast_res).value();
      }
    }
  }
  return std::nullopt;
}

// Flattens nested `BoolOp::AND` expressions into a non-owning conjunct view.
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

// Returns true iff `expr` represents a simple bound `target_binding <op> const`
// (or flipped `const <op> target_binding`) that is identical to or strictly
// tighter than `cand` (`target_binding cand_op cand_val`).
bool ConjunctImpliesRangeBound(const BoundExpr* expr,
                               ColumnBinding target_binding,
                               BinaryOp cand_op, int64_t cand_val,
                               TypeId col_type_id) {
  if (expr == nullptr || expr->kind != BoundExprKind::BINARY) {
    return false;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  const BoundColumnRefExpr* col = nullptr;
  const BoundConstantExpr* cst = nullptr;
  BinaryOp op = bin.op;

  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    col = static_cast<const BoundColumnRefExpr*>(bin.left.get());
    cst = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             bin.right->kind == BoundExprKind::COLUMN_REF) {
    col = static_cast<const BoundColumnRefExpr*>(bin.right.get());
    cst = static_cast<const BoundConstantExpr*>(bin.left.get());
    op = FlipComparisonOp(bin.op);
  } else {
    return false;
  }

  if (col->binding != target_binding || cst->value.IsNull() ||
      cst->value.Type().id != col_type_id) {
    return false;
  }

  int64_t v = 0;
  if (col_type_id == TypeId::TIMESTAMP) {
    v = cst->value.GetTimestamp();
  } else if (col_type_id == TypeId::TIMESTAMPTZ) {
    v = cst->value.GetTimestampTz();
  } else if (col_type_id == TypeId::INT8) {
    v = cst->value.GetInt8();
  } else {
    return false;
  }

  // Lower bound candidate `col >= cand_val`: implied by `col >= v` (v >= cand),
  // `col > v` (v >= cand), or `col = v` (v >= cand).
  if (cand_op == BinaryOp::GTE) {
    if (op == BinaryOp::GTE || op == BinaryOp::GT || op == BinaryOp::EQ) {
      return v >= cand_val;
    }
    return false;
  }

  // Upper bound candidate `col < cand_val`: implied by `col < v` (v <= cand),
  // `col <= v` (v < cand), or `col = v` (v < cand).
  if (cand_op == BinaryOp::LT) {
    if (op == BinaryOp::LT) {
      return v <= cand_val;
    }
    if (op == BinaryOp::LTE || op == BinaryOp::EQ) {
      return v < cand_val;
    }
    return false;
  }

  return false;
}

bool PredicateListImpliesBound(const BoundExpr* pred,
                               ColumnBinding target_binding, BinaryOp cand_op,
                               int64_t cand_val, TypeId col_type_id) {
  std::vector<const BoundExpr*> conjs;
  CollectAndConjuncts(pred, &conjs);
  for (const BoundExpr* c : conjs) {
    if (ConjunctImpliesRangeBound(c, target_binding, cand_op, cand_val,
                                  col_type_id)) {
      return true;
    }
  }
  return false;
}

// Walks the subtree below a `LogicalFilter` to detect whether an equivalent or
// tighter bound on `target_binding` already exists (for example after
// `PushDownPredicatesInPlan` pushed our derived bound below a `LogicalJoin`,
// `LogicalProjection`, or `LogicalUnion` in a previous Stage 2 iteration).
// Guarantees 1-pass fixed-point convergence with zero re-derivation loops.
bool SubtreeAlreadyEnforcesBound(const LogicalPlanNode* node,
                                 ColumnBinding target_binding,
                                 BinaryOp cand_op, int64_t cand_val,
                                 TypeId col_type_id) {
  if (node == nullptr) {
    return false;
  }

  switch (node->kind) {
    case LogicalPlanKind::VALUES: {
      // Empty relation already pruned; no need to inject redundant bounds.
      return static_cast<const LogicalValues&>(*node).rows.empty();
    }

    case LogicalPlanKind::FILTER: {
      const auto& f = static_cast<const LogicalFilter&>(*node);
      if (PredicateListImpliesBound(f.predicate.get(), target_binding, cand_op,
                                    cand_val, col_type_id)) {
        return true;
      }
      return !f.children.empty() &&
             SubtreeAlreadyEnforcesBound(f.children[0].get(), target_binding,
                                         cand_op, cand_val, col_type_id);
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const LogicalProjection&>(*node);
      if (p.children.empty()) {
        return false;
      }
      // Remap `target_binding` through passthrough projection slots.
      for (size_t i = 0; i < p.bindings.size() && i < p.expressions.size();
           ++i) {
        if (p.bindings[i] == target_binding && p.expressions[i] != nullptr &&
            p.expressions[i]->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref =
              static_cast<const BoundColumnRefExpr&>(*p.expressions[i]);
          return SubtreeAlreadyEnforcesBound(p.children[0].get(), ref.binding,
                                             cand_op, cand_val, col_type_id);
        }
      }
      return false;
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if ((j.join_type == JoinType::INNER || j.join_type == JoinType::SEMI) &&
          PredicateListImpliesBound(j.condition.get(), target_binding, cand_op,
                                    cand_val, col_type_id)) {
        return true;
      }
      for (const auto& child : j.children) {
        if (child == nullptr) {
          continue;
        }
        bool owns_binding = false;
        for (const ColumnBinding& b : child->bindings) {
          if (b == target_binding) {
            owns_binding = true;
            break;
          }
        }
        if (owns_binding) {
          return SubtreeAlreadyEnforcesBound(child.get(), target_binding,
                                             cand_op, cand_val, col_type_id);
        }
      }
      return false;
    }

    case LogicalPlanKind::UNION: {
      // Bound is enforced above a `UNION` iff EVERY branch enforces the
      // corresponding remapped column binding.
      const auto& u = static_cast<const LogicalUnion&>(*node);
      if (u.children.empty()) {
        return false;
      }
      size_t slot = u.bindings.size();
      for (size_t i = 0; i < u.bindings.size(); ++i) {
        if (u.bindings[i] == target_binding) {
          slot = i;
          break;
        }
      }
      if (slot >= u.bindings.size()) {
        return false;
      }
      for (const auto& child : u.children) {
        if (child == nullptr || slot >= child->bindings.size()) {
          return false;
        }
        if (!SubtreeAlreadyEnforcesBound(child.get(), child->bindings[slot],
                                         cand_op, cand_val, col_type_id)) {
          return false;
        }
      }
      return true;
    }

    case LogicalPlanKind::AGGREGATE: {
      // Only non-grouping-set aggregates preserve a 1:1 mapping from output
      // `bindings[i]` back to `group_by[i]` (`GROUPING SETS` can synthesize
      // NULLs in grouping columns).
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      if (!agg.grouping_sets.empty() || agg.children.empty()) {
        return false;
      }
      for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
           ++i) {
        if (agg.bindings[i] == target_binding && agg.group_by[i] != nullptr &&
            agg.group_by[i]->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref =
              static_cast<const BoundColumnRefExpr&>(*agg.group_by[i]);
          return SubtreeAlreadyEnforcesBound(agg.children[0].get(), ref.binding,
                                             cand_op, cand_val, col_type_id);
        }
      }
      return false;
    }

    case LogicalPlanKind::GAPFILL: {
      // Only group-key bindings pass through `LogicalGapfill` unmodified;
      // the bucket column and fill outputs can be synthesized by gapfill.
      const auto& gf = static_cast<const LogicalGapfill&>(*node);
      if (gf.children.empty()) {
        return false;
      }
      for (const ColumnBinding& kb : gf.group_key_bindings) {
        if (kb == target_binding) {
          return SubtreeAlreadyEnforcesBound(gf.children[0].get(),
                                             target_binding, cand_op, cand_val,
                                             col_type_id);
        }
      }
      return false;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return false;
      }
      const auto& inner_b = sub.children[0]->bindings;
      for (size_t i = 0; i < sub.bindings.size() && i < inner_b.size(); ++i) {
        if (sub.bindings[i] == target_binding) {
          return SubtreeAlreadyEnforcesBound(sub.children[0].get(), inner_b[i],
                                             cand_op, cand_val, col_type_id);
        }
      }
      return SubtreeAlreadyEnforcesBound(sub.children[0].get(), target_binding,
                                         cand_op, cand_val, col_type_id);
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      return !node->children.empty() &&
             SubtreeAlreadyEnforcesBound(node->children[0].get(),
                                         target_binding, cand_op, cand_val,
                                         col_type_id);
    }

    default:
      return false;
  }
}

struct DerivedBound {
  bool is_always_false = false;
  BinaryOp op = BinaryOp::GTE;
  int64_t bound_val = 0;
};

// Extracts sound implied range bounds on `col` from a single binary comparison
// involving `time_bucket(...)` or `date_bin(...)` and a non-NULL constant.
// When `agg_below != nullptr`, also resolves `GROUP BY` output column refs
// (e.g. `HAVING time_bucket(...) >= C`) back to `agg_below->group_by[idx]` so
// implied scan bounds can be pushed directly below the aggregate.
void TryDeriveFromComparison(const BoundBinaryExpr& bin,
                             const LogicalAggregate* agg_below,
                             const BoundColumnRefExpr** out_col,
                             bool* out_from_agg_group,
                             std::vector<DerivedBound>* out_bounds) {
  if (bin.left == nullptr || bin.right == nullptr) {
    return;
  }

  auto resolve_fn =
      [&](const BoundExpr* side,
          bool* from_agg) -> const BoundScalarFuncExpr* {
    if (side == nullptr) {
      return nullptr;
    }
    if (side->kind == BoundExprKind::SCALAR_FUNC) {
      *from_agg = false;
      return static_cast<const BoundScalarFuncExpr*>(side);
    }
    if (agg_below != nullptr && side->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*side);
      const size_t n_groups =
          std::min(agg_below->group_by.size(), agg_below->bindings.size());
      for (size_t i = 0; i < n_groups; ++i) {
        if (agg_below->bindings[i] == ref.binding &&
            agg_below->group_by[i] != nullptr &&
            agg_below->group_by[i]->kind == BoundExprKind::SCALAR_FUNC) {
          *from_agg = true;
          return static_cast<const BoundScalarFuncExpr*>(
              agg_below->group_by[i].get());
        }
      }
    }
    return nullptr;
  };

  const BoundScalarFuncExpr* fn = nullptr;
  std::optional<Value> rhs_val;
  BinaryOp op = bin.op;
  bool from_agg = false;

  if (const BoundScalarFuncExpr* lfn = resolve_fn(bin.left.get(), &from_agg);
      lfn != nullptr) {
    rhs_val = TryExtractImmutableConstant(bin.right.get());
    if (rhs_val.has_value()) {
      fn = lfn;
    }
  }
  if (fn == nullptr) {
    if (const BoundScalarFuncExpr* rfn = resolve_fn(bin.right.get(), &from_agg);
        rfn != nullptr) {
      rhs_val = TryExtractImmutableConstant(bin.left.get());
      if (rhs_val.has_value()) {
        fn = rfn;
        op = FlipComparisonOp(bin.op);
      }
    }
  }
  if (fn == nullptr || !rhs_val.has_value()) {
    return;
  }

  if (op != BinaryOp::EQ && op != BinaryOp::GTE && op != BinaryOp::GT &&
      op != BinaryOp::LTE && op != BinaryOp::LT) {
    return;
  }

  if (fn->func == nullptr) {
    return;
  }

  const std::string_view fname = fn->func->name;
  const bool is_time_bucket = (fname == "time_bucket");
  const bool is_date_bin = (fname == "date_bin");
  if (!is_time_bucket && !is_date_bin) {
    return;
  }

  if (fn->args.size() < 2 || fn->args[0] == nullptr || fn->args[1] == nullptr) {
    return;
  }
  if (fn->args[1]->kind != BoundExprKind::COLUMN_REF) {
    return;
  }

  const auto& col_ref = static_cast<const BoundColumnRefExpr&>(*fn->args[1]);
  if (ExprHasOuterRef(&col_ref)) {
    return;
  }
  const TypeId col_tid = col_ref.return_type.id;
  if (rhs_val->Type().id != col_tid) {
    return;
  }

  // Every parameter besides `col` (width, optional origin/offset/timezone)
  // must be a non-NULL session-independent compile-time constant.
  std::vector<Value> const_args(fn->args.size());
  for (size_t i = 0; i < fn->args.size(); ++i) {
    if (i == 1) {
      continue;
    }
    auto arg_v = TryExtractImmutableConstant(fn->args[i].get());
    if (!arg_v.has_value()) {
      return;
    }
    const_args[i] = std::move(*arg_v);
  }

  *out_col = &col_ref;
  *out_from_agg_group = from_agg;

  // --- Integer `time_bucket(INT8, col[, offset])` ---------------------------
  if (col_tid == TypeId::INT8) {
    if (!is_time_bucket) {
      return;
    }
    const int64_t width = const_args[0].GetInt8();
    const int64_t offset =
        (fn->args.size() >= 3) ? const_args[2].GetInt8() : 0;
    const int64_t c_val = rhs_val->GetInt8();

    auto pos_res = time_bucket_math::LocateIntBucket(c_val, width, offset);
    if (!pos_res.ok()) {
      return;
    }
    const int64_t f = pos_res.value().bucket_start;
    if (pos_res.value().bucket_index == std::numeric_limits<int64_t>::max()) {
      return;
    }
    auto next_res = time_bucket_math::IntBucketStartAtIndex(
        pos_res.value().bucket_index + 1, width, offset);
    if (!next_res.ok()) {
      return;
    }
    const int64_t f_next = next_res.value();
    const int64_t ceil_c = (f == c_val) ? c_val : f_next;

    switch (op) {
      case BinaryOp::EQ:
        if (f != c_val) {
          out_bounds->push_back(DerivedBound{.is_always_false = true});
        } else {
          out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, c_val});
          out_bounds->push_back(DerivedBound{false, BinaryOp::LT, f_next});
        }
        return;
      case BinaryOp::GTE:
        out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, ceil_c});
        return;
      case BinaryOp::GT:
        out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, f_next});
        return;
      case BinaryOp::LTE:
        out_bounds->push_back(DerivedBound{false, BinaryOp::LT, f_next});
        return;
      case BinaryOp::LT:
        out_bounds->push_back(DerivedBound{false, BinaryOp::LT, ceil_c});
        return;
      default:
        return;
    }
  }

  // --- Temporal `time_bucket` / `date_bin` (`TIMESTAMP` / `TIMESTAMPTZ`) ---
  if (col_tid != TypeId::TIMESTAMP && col_tid != TypeId::TIMESTAMPTZ) {
    return;
  }

  const bool is_tz = (col_tid == TypeId::TIMESTAMPTZ);
  const bool has_explicit_tz =
      (is_time_bucket && fn->args.size() == 3 &&
       fn->args[2]->return_type.id == TypeId::TEXT);

  std::shared_ptr<const TimeZoneSpec> tz_holder;
  const TimeZoneSpec* tz_ptr = nullptr;
  if (has_explicit_tz) {
    auto tz_res = ResolveTimeZone(const_args[2].GetText());
    if (!tz_res.ok()) {
      return;
    }
    tz_holder = std::move(tz_res).value();
    tz_ptr = tz_holder.get();
  }

  const PgInterval width_iv = const_args[0].GetInterval();
  auto stride_res = time_bucket_math::ValidateBucketInterval(
      width_iv, /*allow_months=*/is_time_bucket, has_explicit_tz);
  if (!stride_res.ok()) {
    return;
  }

  time_bucket_math::BucketGridSpec grid{
      .stride = stride_res.value(),
      .origin_usecs = time_bucket_math::DefaultBucketOrigin(stride_res.value()),
      .offset_usecs = 0,
      .tz = tz_ptr,
  };

  if (is_date_bin) {
    if (fn->args.size() != 3) {
      return;
    }
    grid.origin_usecs =
        is_tz ? const_args[2].GetTimestampTz() : const_args[2].GetTimestamp();
  } else if (fn->args.size() == 3 && !has_explicit_tz) {
    if (const_args[2].Type().id == TypeId::INTERVAL) {
      auto off_res =
          time_bucket_math::ValidateBucketOffset(const_args[2].GetInterval());
      if (!off_res.ok()) {
        return;
      }
      grid.offset_usecs = off_res.value();
    } else {
      grid.origin_usecs = is_tz ? const_args[2].GetTimestampTz()
                                : const_args[2].GetTimestamp();
    }
  } else if (fn->args.size() == 4) {
    grid.origin_usecs =
        is_tz ? const_args[2].GetTimestampTz() : const_args[2].GetTimestamp();
    auto off_res =
        time_bucket_math::ValidateBucketOffset(const_args[3].GetInterval());
    if (!off_res.ok()) {
      return;
    }
    grid.offset_usecs = off_res.value();
  }

  const int64_t c_val =
      is_tz ? rhs_val->GetTimestampTz() : rhs_val->GetTimestamp();
  auto pos_res = time_bucket_math::LocateBucket(c_val, grid);
  if (!pos_res.ok()) {
    return;
  }

  const int64_t f = pos_res.value().bucket_start;
  if (pos_res.value().bucket_index == std::numeric_limits<int64_t>::max()) {
    return;
  }
  auto next_res =
      time_bucket_math::BucketStartAtIndex(pos_res.value().bucket_index + 1, grid);
  if (!next_res.ok()) {
    return;
  }
  const int64_t f_next = next_res.value();
  const int64_t ceil_c = (f == c_val) ? c_val : f_next;

  const bool is_dst_varying = (tz_ptr != nullptr && !tz_ptr->is_fixed());

  if (!is_dst_varying) {
    // Case A: Exact monotonic grid (fixed stride, UTC/TIMESTAMP calendar
    // stride, or fixed-offset named timezone).
    switch (op) {
      case BinaryOp::EQ:
        if (f != c_val) {
          out_bounds->push_back(DerivedBound{.is_always_false = true});
        } else {
          out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, c_val});
          out_bounds->push_back(DerivedBound{false, BinaryOp::LT, f_next});
        }
        return;
      case BinaryOp::GTE:
        out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, ceil_c});
        return;
      case BinaryOp::GT:
        out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, f_next});
        return;
      case BinaryOp::LTE:
        out_bounds->push_back(DerivedBound{false, BinaryOp::LT, f_next});
        return;
      case BinaryOp::LT:
        out_bounds->push_back(DerivedBound{false, BinaryOp::LT, ceil_c});
        return;
      default:
        return;
    }
  }

  // Case B: DST-varying named timezone — NEVER emit `FALSE` for `= C`; always
  // widen lower bounds by `-26h` and upper bounds by `+26h` (with overflow
  // guards) so DST fall-back / spring-forward transitions never falsely prune.
  auto push_padded_lo = [&](int64_t lo) {
    int64_t padded = 0;
    if (!__builtin_sub_overflow(lo, kDstSafetyPadUsecs, &padded)) {
      out_bounds->push_back(DerivedBound{false, BinaryOp::GTE, padded});
    }
  };
  auto push_padded_hi = [&](int64_t hi) {
    int64_t padded = 0;
    if (!__builtin_add_overflow(hi, kDstSafetyPadUsecs, &padded)) {
      out_bounds->push_back(DerivedBound{false, BinaryOp::LT, padded});
    }
  };

  switch (op) {
    case BinaryOp::EQ:
      push_padded_lo(f);
      push_padded_hi(f_next);
      return;
    case BinaryOp::GTE:
    case BinaryOp::GT:
      push_padded_lo(f);
      return;
    case BinaryOp::LTE:
    case BinaryOp::LT:
      push_padded_hi(f_next);
      return;
    default:
      return;
  }
}

Value MakeTypedScalarValue(TypeId tid, int64_t raw) {
  if (tid == TypeId::TIMESTAMP) {
    return Value::MakeTimestamp(raw);
  }
  if (tid == TypeId::TIMESTAMPTZ) {
    return Value::MakeTimestampTz(raw);
  }
  return Value::MakeInt8(raw);
}

// Prepends derived fault-free `col OP constant` monotonic bounds ahead of the
// original conjuncts so `PhysicalSeqScan`'s left-to-right predicate pushdown
// (`ExtractPushedAndResidualPredicates`) extracts them for PAX ZoneMap pruning
// before encountering potentially-faulting `time_bucket(...)` / `CAST(...)`
// expressions.
void ConjoinBoundsIntoFilter(LogicalFilter& filter,
                             std::vector<std::unique_ptr<BoundExpr>>&& to_add) {
  std::vector<std::unique_ptr<BoundExpr>> combined;
  combined.reserve(to_add.size() + 4);
  for (auto& extra : to_add) {
    combined.push_back(std::move(extra));
  }
  if (filter.predicate != nullptr) {
    if (filter.predicate->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*filter.predicate).op == BoolOp::AND) {
      auto& and_expr = static_cast<BoundBoolExpr&>(*filter.predicate);
      for (auto& existing_arg : and_expr.args) {
        combined.push_back(std::move(existing_arg));
      }
    } else {
      combined.push_back(std::move(filter.predicate));
    }
  }
  if (combined.size() == 1) {
    filter.predicate = std::move(combined[0]);
  } else {
    filter.predicate =
        std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(combined));
  }
}

void RewriteFilterNode(LogicalFilter& filter, bool* changed) {
  if (filter.predicate == nullptr) {
    return;
  }

  std::vector<const BoundExpr*> existing;
  CollectAndConjuncts(filter.predicate.get(), &existing);

  LogicalPlanNode* child =
      filter.children.empty() ? nullptr : filter.children[0].get();
  LogicalAggregate* agg_below =
      (child != nullptr && child->kind == LogicalPlanKind::AGGREGATE &&
       static_cast<LogicalAggregate*>(child)->grouping_sets.empty() &&
       !child->children.empty())
          ? static_cast<LogicalAggregate*>(child)
          : nullptr;

  std::vector<std::unique_ptr<BoundExpr>> to_add_here;
  std::vector<std::unique_ptr<BoundExpr>> to_add_below_agg;
  bool saw_unsafe = false;

  for (const BoundExpr* conj : existing) {
    if (conj == nullptr) {
      continue;
    }

    const BoundColumnRefExpr* col_ref = nullptr;
    bool from_agg = false;
    std::vector<DerivedBound> derived;
    if (!saw_unsafe && conj->kind == BoundExprKind::BINARY) {
      TryDeriveFromComparison(static_cast<const BoundBinaryExpr&>(*conj),
                              agg_below, &col_ref, &from_agg, &derived);
    }

    if (col_ref == nullptr || derived.empty()) {
      // Unrelated potentially-faulting / volatile / subquery conjuncts act as a
      // left-to-right short-circuit barrier (e.g. `(1 / x > 0) AND
      // time_bucket(...) >= C`) so prepending/pushing later derived bounds
      // never suppresses an earlier runtime error.
      if (HasAnyExprProp(ComputeExprProperties(conj),
                         kExprPropMayFaultCore | kExprPropVolatile |
                             kExprPropSubquery)) {
        saw_unsafe = true;
      }
      continue;
    }

    const TypeId col_tid = col_ref->return_type.id;
    const LogicalPlanNode* check_root =
        (from_agg && agg_below != nullptr) ? agg_below->children[0].get()
                                           : child;

    for (const DerivedBound& db : derived) {
      std::unique_ptr<BoundExpr> cand;
      if (db.is_always_false) {
        cand = std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
      } else {
        // Skip if an equal or tighter bound already exists on this filter or
        // anywhere in the target subtree (prevents re-derivation after
        // pushdown!).
        if ((!from_agg &&
             PredicateListImpliesBound(filter.predicate.get(), col_ref->binding,
                                       db.op, db.bound_val, col_tid)) ||
            SubtreeAlreadyEnforcesBound(check_root, col_ref->binding, db.op,
                                        db.bound_val, col_tid)) {
          continue;
        }
        cand = std::make_unique<BoundBinaryExpr>(
            db.op, LogicalType{TypeId::BOOLEAN}, col_ref->Clone(),
            std::make_unique<BoundConstantExpr>(
                MakeTypedScalarValue(col_tid, db.bound_val)));
      }

      auto& target_vec =
          (from_agg && !db.is_always_false) ? to_add_below_agg : to_add_here;

      bool dup = false;
      if (!from_agg || db.is_always_false) {
        for (const BoundExpr* e : existing) {
          if (e != nullptr && BoundExprEquals(*e, *cand)) {
            dup = true;
            break;
          }
        }
      }
      if (!dup) {
        for (const auto& q : target_vec) {
          if (BoundExprEquals(*q, *cand)) {
            dup = true;
            break;
          }
        }
      }
      if (!dup) {
        target_vec.push_back(std::move(cand));
      }
    }
  }

  if (!to_add_here.empty()) {
    ConjoinBoundsIntoFilter(filter, std::move(to_add_here));
    if (changed != nullptr) {
      *changed = true;
    }
  }

  if (!to_add_below_agg.empty() && agg_below != nullptr &&
      !agg_below->children.empty() && agg_below->children[0] != nullptr) {
    if (agg_below->children[0]->kind == LogicalPlanKind::FILTER) {
      ConjoinBoundsIntoFilter(
          static_cast<LogicalFilter&>(*agg_below->children[0]),
          std::move(to_add_below_agg));
    } else {
      std::unique_ptr<BoundExpr> pred;
      if (to_add_below_agg.size() == 1) {
        pred = std::move(to_add_below_agg[0]);
      } else {
        pred = std::make_unique<BoundBoolExpr>(BoolOp::AND,
                                               std::move(to_add_below_agg));
      }
      agg_below->children[0] = std::make_unique<LogicalFilter>(
          std::move(pred), std::move(agg_below->children[0]));
    }
    if (changed != nullptr) {
      *changed = true;
    }
  }
}

}  // namespace

std::unique_ptr<LogicalPlanNode> DeriveTimeBucketRangeConjuncts(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed) {
  if (plan == nullptr) {
    return nullptr;
  }

  bool local_changed = false;
  VisitLogicalPlanMut(*plan, [&](LogicalPlanNode& node) {
    if (node.kind == LogicalPlanKind::FILTER) {
      RewriteFilterNode(static_cast<LogicalFilter&>(node), &local_changed);
    }
  });

  if (changed != nullptr && local_changed) {
    *changed = true;
  }
  return plan;
}

}  // namespace rocksql::optimizer_detail
