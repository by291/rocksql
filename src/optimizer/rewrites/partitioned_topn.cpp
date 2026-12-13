// =============================================================================
// optimizer/rewrites/partitioned_topn.cpp — Partitioned Top-N Window Rewrite Pass
// =============================================================================
//
// Stage 2 rewrite pass recognizing:
//   `LogicalFilter(pred)` -> [LogicalSubquery | safe LogicalProjection |
//                             safe LogicalFilter]* -> `LogicalWindow`
// where `LogicalWindow` has a single ranking function (`ROW_NUMBER`, `RANK`, or
// `DENSE_RANK`) without a `FILTER` clause or volatile/subquery/outer-ref keys,
// and `pred` contains one or more constant integer upper-bound conjuncts on the
// window's rank binding (`rn <= C`, `rn < C`, `rn = C`, or flipped forms).
//
// Safety Invariants:
//   1. `effective_k <= 0`: replaces ONLY the matching rank conjunct(s) with
//      `FALSE`, leaving all sibling conjuncts intact so `FoldConstants` honors
//      `MayRaiseRuntimeError` and `VOLATILE` short-circuit semantics.
//   2. `1 <= effective_k <= kMaxPartitionedTopNK (1024)`: replaces
//      `LogicalWindow` in place with `LogicalPartitionedTopN` reusing
//      `win.table_index` so every upstream binding stays invariant, removes
//      strictly consumed conjuncts (`<= C`, `< C`, and `= 1`), retains `= C`
//      (`C > 1`) and all non-rank conjuncts, and unwraps `LogicalFilter` when
//      all conjuncts are consumed.
//   3. Transparent `LogicalProjection` / `LogicalFilter` traversal strictly
//      checks for absence of `VOLATILE`, `SUBQUERY`, and `MayRaiseRuntimeError`
//      expressions so discarding rows early never alters side effects or
//      runtime exceptions.
// =============================================================================

#include "optimizer/rewrites/partitioned_topn.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace {

using optimizer_detail::ExprHasOuterRef;

constexpr int64_t kMaxPartitionedTopNK = 1024;

bool ExprIsSafeForTopNBoundary(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return !optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropOuterRef |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

// Extracts an exact compile-time integer constant (`INT4`/`INT8`) from `expr`,
// unwrapping lossless integer casts (`INT4 -> INT8`). Returns `std::nullopt`
// for NULL, floats, parameters, or non-constant expressions.
std::optional<int64_t> ExtractConstInt64(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& c = static_cast<const BoundCastExpr&>(*expr);
    if (c.return_type.id == TypeId::INT8 || c.return_type.id == TypeId::INT4) {
      return ExtractConstInt64(c.arg.get());
    }
    return std::nullopt;
  }
  if (expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }
  const auto& k = static_cast<const BoundConstantExpr&>(*expr);
  if (k.value.IsNull()) {
    return std::nullopt;
  }
  if (k.value.Type().id == TypeId::INT4) {
    return static_cast<int64_t>(k.value.GetInt4());
  }
  if (k.value.Type().id == TypeId::INT8) {
    return k.value.GetInt8();
  }
  return std::nullopt;
}

// Unwraps top-level `AND` connectives into a flat owned vector of conjuncts.
void SplitAndConjunctsOwned(std::unique_ptr<BoundExpr> expr,
                            std::vector<std::unique_ptr<BoundExpr>>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    auto& b = static_cast<BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (auto& arg : b.args) {
        SplitAndConjunctsOwned(std::move(arg), out);
      }
      return;
    }
  }
  out->push_back(std::move(expr));
}

struct RankBoundMatch {
  int64_t upper_k = 0;
  bool is_equality = false;
};

// Matches `b <= C`, `b < C`, `b = C`, `C >= b`, `C > b`, `C = b` where `b` is
// in `rank_bindings` and `C` is a non-NULL integer constant.
std::optional<RankBoundMatch> MatchRankUpperBound(
    const BoundExpr* conjunct,
    const ankerl::unordered_dense::set<ColumnBinding>& rank_bindings) noexcept {
  if (conjunct == nullptr || conjunct->kind != BoundExprKind::BINARY) {
    return std::nullopt;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(*conjunct);

  auto is_rank_col = [&](const BoundExpr* e) noexcept -> bool {
    if (e == nullptr) {
      return false;
    }
    if (e->kind == BoundExprKind::CAST) {
      const auto& c = static_cast<const BoundCastExpr&>(*e);
      if (c.return_type.id == TypeId::INT8 && c.arg != nullptr &&
          c.arg->kind == BoundExprKind::COLUMN_REF) {
        return rank_bindings.contains(
            static_cast<const BoundColumnRefExpr&>(*c.arg).binding);
      }
      return false;
    }
    return e->kind == BoundExprKind::COLUMN_REF &&
           rank_bindings.contains(
               static_cast<const BoundColumnRefExpr&>(*e).binding);
  };

  auto check_dir = [](BinaryOp op,
                      int64_t c) noexcept -> std::optional<RankBoundMatch> {
    if (op == BinaryOp::LTE) {
      return RankBoundMatch{c, /*is_equality=*/false};
    }
    if (op == BinaryOp::LT) {
      const int64_t k = (c == std::numeric_limits<int64_t>::min())
                            ? std::numeric_limits<int64_t>::min()
                            : (c - 1);
      return RankBoundMatch{k, /*is_equality=*/false};
    }
    if (op == BinaryOp::EQ) {
      return RankBoundMatch{c, /*is_equality=*/true};
    }
    return std::nullopt;
  };

  if (is_rank_col(bin.left.get())) {
    if (auto c = ExtractConstInt64(bin.right.get()); c.has_value()) {
      return check_dir(bin.op, *c);
    }
  }
  if (is_rank_col(bin.right.get())) {
    if (auto c = ExtractConstInt64(bin.left.get()); c.has_value()) {
      BinaryOp flipped = bin.op;
      if (bin.op == BinaryOp::GTE) {
        flipped = BinaryOp::LTE;
      } else if (bin.op == BinaryOp::GT) {
        flipped = BinaryOp::LT;
      } else if (bin.op == BinaryOp::EQ) {
        flipped = BinaryOp::EQ;
      } else {
        return std::nullopt;
      }
      return check_dir(flipped, *c);
    }
  }

  return std::nullopt;
}

std::optional<PartitionedTopNFunc> ToPartitionedTopNFunc(
    WindowFuncKind wk) noexcept {
  switch (wk) {
    case WindowFuncKind::ROW_NUMBER:
      return PartitionedTopNFunc::ROW_NUMBER;
    case WindowFuncKind::RANK:
      return PartitionedTopNFunc::RANK;
    case WindowFuncKind::DENSE_RANK:
      return PartitionedTopNFunc::DENSE_RANK;
    default:
      return std::nullopt;
  }
}

// Walks downward from `slot` through transparent `LogicalSubquery`,
// volatile/fault-free `LogicalProjection`, and volatile/fault-free
// `LogicalFilter` layers to locate an eligible `LogicalWindow`, mapping
// `{win.table_index, 0}` upward into the `LogicalFilter`'s binding space.
struct LocatedWindow {
  std::unique_ptr<LogicalPlanNode>* win_slot = nullptr;
  ankerl::unordered_dense::set<ColumnBinding> mapped_rank_bindings;
};

std::optional<LocatedWindow> LocateEligibleWindow(
    std::unique_ptr<LogicalPlanNode>* cur_slot) {
  if (cur_slot == nullptr || *cur_slot == nullptr) {
    return std::nullopt;
  }

  std::vector<LogicalPlanNode*> layers;
  std::unique_ptr<LogicalPlanNode>* slot = cur_slot;

  while (slot != nullptr && *slot != nullptr) {
    LogicalPlanNode* node = slot->get();
    if (node->kind == LogicalPlanKind::WINDOW) {
      const auto& win = static_cast<const LogicalWindow&>(*node);
      if (win.windows.size() != 1 || win.windows[0] == nullptr ||
          win.children.size() != 1 || win.children[0] == nullptr) {
        return std::nullopt;
      }
      const BoundWindowExpr& we = *win.windows[0];
      if (!ToPartitionedTopNFunc(we.win_kind).has_value() ||
          we.filter_expr != nullptr) {
        return std::nullopt;
      }
      // Reject volatile, subquery, or outer-ref partition/order expressions.
      for (const auto& p : win.partition_by) {
        if (p == nullptr ||
            optimizer_detail::ExprHasVolatileOrSubquery(p.get()) ||
            ExprHasOuterRef(p.get())) {
          return std::nullopt;
        }
      }
      for (const auto& ob : win.order_by) {
        if (ob.expr == nullptr ||
            optimizer_detail::ExprHasVolatileOrSubquery(ob.expr.get()) ||
            ExprHasOuterRef(ob.expr.get())) {
          return std::nullopt;
        }
      }

      // Map `{win.table_index, 0}` upward through all traversed layers.
      ankerl::unordered_dense::set<ColumnBinding> cur_bindings;
      cur_bindings.insert(ColumnBinding{win.table_index, 0});

      for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        LogicalPlanNode* layer = *it;
        if (layer->kind == LogicalPlanKind::SUBQUERY) {
          const auto& sub = static_cast<const LogicalSubquery&>(*layer);
          const auto& child_b = sub.children[0]->bindings;
          ankerl::unordered_dense::set<ColumnBinding> next;
          const size_t n = std::min(sub.bindings.size(), child_b.size());
          for (size_t i = 0; i < n; ++i) {
            if (cur_bindings.contains(child_b[i])) {
              next.insert(sub.bindings[i]);
            }
          }
          cur_bindings = std::move(next);
        } else if (layer->kind == LogicalPlanKind::PROJECTION) {
          const auto& proj = static_cast<const LogicalProjection&>(*layer);
          ankerl::unordered_dense::set<ColumnBinding> next;
          const size_t n =
              std::min(proj.bindings.size(), proj.expressions.size());
          for (size_t i = 0; i < n; ++i) {
            const BoundExpr* e = proj.expressions[i].get();
            if (e != nullptr && e->kind == BoundExprKind::COLUMN_REF &&
                cur_bindings.contains(
                    static_cast<const BoundColumnRefExpr&>(*e).binding)) {
              next.insert(proj.bindings[i]);
            }
          }
          cur_bindings = std::move(next);
        }
        // `LogicalFilter` preserves child bindings 1:1.
        if (cur_bindings.empty()) {
          return std::nullopt;
        }
      }

      return LocatedWindow{slot, std::move(cur_bindings)};
    }

    if (node->kind == LogicalPlanKind::SUBQUERY) {
      if (node->children.size() != 1 || node->children[0] == nullptr) {
        return std::nullopt;
      }
      layers.push_back(node);
      slot = &node->children[0];
      continue;
    }

    if (node->kind == LogicalPlanKind::PROJECTION) {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (proj.children.size() != 1 || proj.children[0] == nullptr) {
        return std::nullopt;
      }
      for (const auto& e : proj.expressions) {
        if (!ExprIsSafeForTopNBoundary(e.get())) {
          return std::nullopt;
        }
      }
      layers.push_back(node);
      slot = &node->children[0];
      continue;
    }

    if (node->kind == LogicalPlanKind::FILTER) {
      const auto& flt = static_cast<const LogicalFilter&>(*node);
      if (flt.children.size() != 1 || flt.children[0] == nullptr ||
          !ExprIsSafeForTopNBoundary(flt.predicate.get())) {
        return std::nullopt;
      }
      layers.push_back(node);
      slot = &node->children[0];
      continue;
    }

    return std::nullopt;
  }

  return std::nullopt;
}

std::unique_ptr<LogicalPlanNode> RewriteRecursive(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx,
    bool* changed) {
  if (node == nullptr) {
    return nullptr;
  }

  for (auto& ch : node->children) {
    ch = RewriteRecursive(std::move(ch), ctx, changed);
  }

  if (node->kind != LogicalPlanKind::FILTER) {
    return node;
  }

  auto& filter = static_cast<LogicalFilter&>(*node);
  if (filter.predicate == nullptr || filter.children.size() != 1 ||
      filter.children[0] == nullptr) {
    return node;
  }

  auto located = LocateEligibleWindow(&filter.children[0]);
  if (!located.has_value()) {
    return node;
  }

  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  SplitAndConjunctsOwned(filter.predicate->Clone(), &conjuncts);

  std::vector<std::optional<RankBoundMatch>> matches(conjuncts.size());
  std::optional<int64_t> min_k;
  size_t max_matched_idx = 0;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    matches[i] =
        MatchRankUpperBound(conjuncts[i].get(), located->mapped_rank_bindings);
    if (matches[i].has_value()) {
      max_matched_idx = i;
      if (!min_k.has_value() || matches[i]->upper_k < *min_k) {
        min_k = matches[i]->upper_k;
      }
    }
  }

  if (!min_k.has_value()) {
    return node;
  }

  const int64_t effective_k = *min_k;

  // Case 1: `effective_k <= 0` (always impossible since ranks start at 1).
  // Replace ONLY matching rank conjunct(s) with `FALSE`, never overwriting
  // sibling `MayRaiseRuntimeError` or `VOLATILE` conjuncts.
  if (effective_k <= 0) {
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (matches[i].has_value() && matches[i]->upper_k <= 0) {
        conjuncts[i] =
            std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
      }
    }
    filter.predicate = CombineAndConjuncts(std::move(conjuncts));
    if (changed != nullptr) {
      *changed = true;
    }
    return node;
  }

  // Case 2: Large `K` exceeds in-memory Top-N threshold -> keep `LogicalWindow`.
  if (effective_k > kMaxPartitionedTopNK) {
    return node;
  }

  // Safety gate: never push `effective_k` below a preceding sibling conjunct
  // in the same `LogicalFilter` that may raise a runtime error or execute a
  // `VOLATILE` side effect (e.g. `WHERE (CASE ... 1/0 ...) AND rn <= 2`).
  for (size_t i = 0; i < max_matched_idx; ++i) {
    if (!matches[i].has_value() &&
        !ExprIsSafeForTopNBoundary(conjuncts[i].get())) {
      return node;
    }
  }

  // Case 3: `1 <= effective_k <= kMaxPartitionedTopNK` -> replace
  // `LogicalWindow` in place with `LogicalPartitionedTopN`.
  auto& win = static_cast<LogicalWindow&>(**located->win_slot);
  const PartitionedTopNFunc fk =
      *ToPartitionedTopNFunc(win.windows[0]->win_kind);
  ColumnSchema rank_schema = win.schema.back();

  auto ptn = std::make_unique<LogicalPartitionedTopN>(
      fk, effective_k, std::move(win.partition_by), std::move(win.order_by),
      std::move(rank_schema), std::move(win.children[0]), win.table_index);
  *located->win_slot = std::move(ptn);

  // Strip strictly consumed conjuncts (`<= C`, `< C`, and `= 1` when
  // `effective_k == 1`). Retain `= C` for `C > 1` and all non-rank conjuncts.
  std::vector<std::unique_ptr<BoundExpr>> remaining;
  remaining.reserve(conjuncts.size());
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (matches[i].has_value()) {
      const bool strictly_consumed =
          !matches[i]->is_equality ||
          (matches[i]->upper_k == 1 && effective_k == 1);
      if (strictly_consumed) {
        continue;
      }
    }
    remaining.push_back(std::move(conjuncts[i]));
  }

  if (ctx.stats != nullptr) {
    ++ctx.stats->partitioned_topn_rewrites;
  }
  if (changed != nullptr) {
    *changed = true;
  }

  if (remaining.empty()) {
    // Cleanly unwrap `LogicalFilter` when every conjunct was consumed.
    return std::move(filter.children[0]);
  }

  filter.predicate = CombineAndConjuncts(std::move(remaining));
  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  return RewritePartitionedTopNInPlan(std::move(plan), ctx, nullptr);
}

std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed) {
  if (plan == nullptr || !ctx.config.toggles.enable_partitioned_topn) {
    return plan;
  }
  return RewriteRecursive(std::move(plan), ctx, changed);
}

}  // namespace rocksql
