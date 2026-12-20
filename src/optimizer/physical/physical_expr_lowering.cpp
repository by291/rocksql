// =============================================================================
// optimizer/physical/physical_expr_lowering.cpp — BoundExpr -> PhysicalExpr Lowering
// =============================================================================
//
// Translates validated logical `BoundExpr` trees and bound operator specs into
// slot-indexed, binder-free `PhysicalExpr` / `Physical*Spec` structures without
// ever mutating the source `LogicalPlanNode` or `BoundSelect`.
// =============================================================================

#include "optimizer/physical/physical_expr_lowering.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"

namespace rocksql {
namespace {

// Walks a locally cloned `BoundSelect` tree and stamps
// `BoundOuterColRefExpr::outer_col_idx` strictly for references whose
// `outer_depth == target_depth`. Because the caller always clones `BoundSelect`
// first, the original `const LogicalPlanNode` is never mutated across competing
// physical join candidates.
Status StampClonedSubqueryOuterSlots(
    BoundSelect* sel, uint32_t target_depth,
    const planner_detail::SlotMap& outer_slots) {
  if (sel == nullptr) {
    return Status::Ok();
  }

  Status err = Status::Ok();
  VisitBoundSelectAtDepthMut(
      *sel, target_depth,
      [&outer_slots, &err](std::unique_ptr<BoundExpr>& e, uint32_t cur_depth) {
        if (!err.ok() || e == nullptr) {
          return;
        }

        VisitBoundExprMut(
            *e, [cur_depth, &outer_slots, &err](BoundExpr& node) -> bool {
              if (!err.ok()) {
                return false;
              }

              if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
                auto& oref = static_cast<BoundOuterColRefExpr&>(node);
                if (oref.outer_depth == cur_depth) {
                  if (!oref.binding.IsValid()) {
                    err = Status::Error(SqlState::INTERNAL_ERROR,
                                        "LowerBoundExprToPhysical: "
                                        "BoundOuterColRefExpr missing "
                                        "ColumnBinding for '" +
                                            oref.col_name + "'");
                    return false;
                  }

                  const auto it = outer_slots.find(oref.binding);
                  if (it == outer_slots.end()) {
                    err = Status::Error(
                        SqlState::INTERNAL_ERROR,
                        "LowerBoundExprToPhysical: unresolved outer "
                        "ColumnBinding (" +
                            std::to_string(oref.binding.table_index) + ", " +
                            std::to_string(oref.binding.column_index) +
                            ") for '" + oref.col_name + "'");
                    return false;
                  }
                  oref.outer_col_idx = it->second;
                }
              } else if (node.kind == BoundExprKind::SUBQUERY) {
                auto& sub = static_cast<BoundSubqueryExpr&>(node);
                if (sub.subquery != nullptr) {
                  Status nested = StampClonedSubqueryOuterSlots(
                      sub.subquery.get(), cur_depth + 1, outer_slots);
                  if (!nested.ok()) {
                    err = std::move(nested);
                    return false;
                  }
                }
              }

              return true;
            });
      });

  return err;
}

// Read-only pre-pass collecting every outer column reference's resolved
// `{table_index, col_idx, physical_slot}` binding across `input_slots`
// (`outer_depth == cur_depth`) and `outer_slot_stack` (`outer_depth ==
// cur_depth + k + 1`) BEFORE allocating any temporary `cloned_sub`.
Status CollectSubqueryOuterSlotFingerprint(
    const BoundSelect& sel, uint32_t base_depth,
    const planner_detail::SlotMap& input_slots,
    const std::vector<const planner_detail::SlotMap*>& outer_slot_stack,
    std::vector<planner_detail::OuterSlotBindingEntry>* out_fingerprint) {
  Status err = Status::Ok();
  VisitBoundSelectAtDepth(
      sel, base_depth,
      [&input_slots, &outer_slot_stack, out_fingerprint, &err](
          const BoundExpr& expr, uint32_t cur_depth) -> bool {
        if (!err.ok()) {
          return false;
        }
        VisitBoundExpr(expr, [&](const BoundExpr& node) -> bool {
          if (!err.ok()) {
            return false;
          }
          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
            if (oref.outer_depth < cur_depth) {
              return true;
            }
            const planner_detail::SlotMap* frame = nullptr;
            if (oref.outer_depth == cur_depth) {
              frame = &input_slots;
            } else {
              const size_t k =
                  static_cast<size_t>(oref.outer_depth - cur_depth - 1);
              if (k < outer_slot_stack.size()) {
                frame = outer_slot_stack[outer_slot_stack.size() - 1 - k];
              }
            }
            if (frame == nullptr) {
              return true;
            }
            if (!oref.binding.IsValid()) {
              err = Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "LowerBoundExprToPhysical: BoundOuterColRefExpr missing "
                  "ColumnBinding for '" +
                      oref.col_name + "'");
              return false;
            }
            const auto it = frame->find(oref.binding);
            if (it == frame->end()) {
              err = Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "LowerBoundExprToPhysical: unresolved outer ColumnBinding (" +
                      std::to_string(oref.binding.table_index) + ", " +
                      std::to_string(oref.binding.column_index) + ") for '" +
                      oref.col_name + "'");
              return false;
            }
            out_fingerprint->push_back(planner_detail::OuterSlotBindingEntry{
                oref.binding.table_index, oref.binding.column_index,
                it->second});
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            const auto& nested = static_cast<const BoundSubqueryExpr&>(node);
            if (nested.subquery != nullptr) {
              Status nested_st = CollectSubqueryOuterSlotFingerprint(
                  *nested.subquery, cur_depth + 1, input_slots,
                  outer_slot_stack, out_fingerprint);
              if (!nested_st.ok()) {
                err = std::move(nested_st);
                return false;
              }
            }
          }
          return true;
        });
        return err.ok();
      });
  return err;
}

// Lowers a `BoundExpr` in one of two modes:
//   - `input_slots != nullptr`: full physical lowering (`SlotMap` +
//     `LowerContext`, supporting `OUTER_COLUMN_REF` and `SUBQUERY`).
//   - `input_slots == nullptr`: simple standalone lowering (pre-resolved
//     `col_idx`, rejecting `OUTER_COLUMN_REF` and `SUBQUERY`).
Result<std::unique_ptr<PhysicalExpr>> LowerBoundExprImpl(
    const BoundExpr& expr, const planner_detail::SlotMap* input_slots,
    const planner_detail::LowerContext* lctx) {
  auto lower_child =
      [&](const BoundExpr* child) -> Result<std::unique_ptr<PhysicalExpr>> {
    if (child == nullptr) {
      return std::unique_ptr<PhysicalExpr>{};
    }
    return LowerBoundExprImpl(*child, input_slots, lctx);
  };

  auto lower_list = [&](const std::vector<std::unique_ptr<BoundExpr>>& args)
      -> Result<std::vector<std::unique_ptr<PhysicalExpr>>> {
    std::vector<std::unique_ptr<PhysicalExpr>> out;
    out.reserve(args.size());
    for (const auto& a : args) {
      auto res = lower_child(a.get());
      if (!res.ok()) {
        return res.status();
      }
      out.push_back(std::move(res).value());
    }
    return out;
  };

  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      return std::make_unique<PhysicalConstantExpr>(c.value);
    }

    case BoundExprKind::PARAM: {
      const auto& p = static_cast<const BoundParamExpr&>(expr);
      return std::make_unique<PhysicalParamExpr>(p.param_idx, p.return_type);
    }

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(expr);
      if (input_slots == nullptr) {
        if (ref.col_idx == BoundColumnRefExpr::kInvalidSlot) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "LowerSimpleBoundExprToPhysical: BoundColumnRefExpr has "
              "unresolved col_idx for '" +
                  ref.col_name + "'");
        }
        return std::make_unique<PhysicalColumnRefExpr>(
            ref.col_idx, ref.return_type, ref.col_name);
      }

      if (!ref.binding.IsValid()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerBoundExprToPhysical: BoundColumnRefExpr missing "
            "ColumnBinding for '" +
                ref.col_name + "'");
      }

      const auto it = input_slots->find(ref.binding);
      if (it == input_slots->end()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerBoundExprToPhysical: unresolved ColumnBinding (" +
                std::to_string(ref.binding.table_index) + ", " +
                std::to_string(ref.binding.column_index) + ") for '" +
                ref.col_name + "'");
      }

      return std::make_unique<PhysicalColumnRefExpr>(
          it->second, ref.return_type, ref.col_name);
    }

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(expr);
      if (input_slots == nullptr || lctx == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerSimpleBoundExprToPhysical: OUTER_COLUMN_REF is not allowed "
            "in standalone expression lowering");
      }

      uint32_t resolved_slot = oref.outer_col_idx;
      if (oref.outer_depth >= 1 &&
          oref.outer_depth <= lctx->outer_slot_stack.size()) {
        const planner_detail::SlotMap* frame =
            lctx->outer_slot_stack[lctx->outer_slot_stack.size() -
                                   oref.outer_depth];
        if (frame == nullptr || !oref.binding.IsValid()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "LowerBoundExprToPhysical: invalid outer frame/binding for '" +
                  oref.col_name + "'");
        }

        const auto it = frame->find(oref.binding);
        if (it == frame->end()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "LowerBoundExprToPhysical: unresolved outer ColumnBinding (" +
                  std::to_string(oref.binding.table_index) + ", " +
                  std::to_string(oref.binding.column_index) + ") for '" +
                  oref.col_name + "'");
        }
        resolved_slot = it->second;
      }

      return std::make_unique<PhysicalOuterColRefExpr>(
          oref.outer_depth, resolved_slot, oref.return_type, oref.col_name);
    }

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      auto arg_res = lower_child(u.arg.get());
      if (!arg_res.ok()) {
        return arg_res.status();
      }
      return std::make_unique<PhysicalUnaryExpr>(u.op, u.return_type,
                                                 std::move(arg_res).value());
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      auto lhs_res = lower_child(b.left.get());
      if (!lhs_res.ok()) {
        return lhs_res.status();
      }
      auto rhs_res = lower_child(b.right.get());
      if (!rhs_res.ok()) {
        return rhs_res.status();
      }
      return std::make_unique<PhysicalBinaryExpr>(b.op, b.return_type,
                                                  std::move(lhs_res).value(),
                                                  std::move(rhs_res).value());
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      auto args_res = lower_list(b.args);
      if (!args_res.ok()) {
        return args_res.status();
      }
      return std::make_unique<PhysicalBoolExpr>(b.op,
                                                std::move(args_res).value());
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      auto arg_res = lower_child(nt.arg.get());
      if (!arg_res.ok()) {
        return arg_res.status();
      }
      return std::make_unique<PhysicalNullTestExpr>(nt.op,
                                                    std::move(arg_res).value());
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      auto arg_res = lower_child(c.arg.get());
      if (!arg_res.ok()) {
        return arg_res.status();
      }
      return std::make_unique<PhysicalCastExpr>(std::move(arg_res).value(),
                                                c.return_type);
    }

    case BoundExprKind::CASE: {
      const auto& c = static_cast<const BoundCaseExpr&>(expr);
      std::vector<PhysicalCaseWhen> phys_whens;
      phys_whens.reserve(c.whens.size());
      for (const BoundCaseWhen& w : c.whens) {
        auto cond_res = lower_child(w.cond.get());
        if (!cond_res.ok()) {
          return cond_res.status();
        }
        auto val_res = lower_child(w.result.get());
        if (!val_res.ok()) {
          return val_res.status();
        }
        phys_whens.push_back(PhysicalCaseWhen{std::move(cond_res).value(),
                                              std::move(val_res).value()});
      }

      auto else_res = lower_child(c.else_expr.get());
      if (!else_res.ok()) {
        return else_res.status();
      }

      return std::make_unique<PhysicalCaseExpr>(
          c.return_type, std::move(phys_whens), std::move(else_res).value());
    }

    case BoundExprKind::COALESCE: {
      const auto& c = static_cast<const BoundCoalesceExpr&>(expr);
      auto args_res = lower_list(c.args);
      if (!args_res.ok()) {
        return args_res.status();
      }
      return std::make_unique<PhysicalCoalesceExpr>(
          c.return_type, std::move(args_res).value());
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      auto args_res = lower_list(sf.args);
      if (!args_res.ok()) {
        return args_res.status();
      }
      return std::make_unique<PhysicalScalarFuncExpr>(
          sf.func, sf.return_type, std::move(args_res).value());
    }

    case BoundExprKind::JSON_EXPR: {
      const auto& je = static_cast<const BoundJsonExpr&>(expr);
      auto ctx_res = lower_child(je.context_expr.get());
      if (!ctx_res.ok()) {
        return ctx_res.status();
      }
      auto path_res = lower_child(je.path_expr.get());
      if (!path_res.ok()) {
        return path_res.status();
      }

      std::vector<PhysicalJsonPassingArg> phys_passing;
      phys_passing.reserve(je.passing.size());
      for (const auto& p : je.passing) {
        auto p_res = lower_child(p.expr.get());
        if (!p_res.ok()) {
          return p_res.status();
        }
        phys_passing.push_back(PhysicalJsonPassingArg{
            .name = p.name,
            .expr = std::move(p_res).value(),
            .format = p.format,
        });
      }

      auto empty_res = lower_child(je.on_empty_expr.get());
      if (!empty_res.ok()) {
        return empty_res.status();
      }
      auto err_res = lower_child(je.on_error_expr.get());
      if (!err_res.ok()) {
        return err_res.status();
      }

      return std::make_unique<PhysicalJsonExpr>(
          je.op, je.return_type, std::move(ctx_res).value(), je.context_format,
          std::move(path_res).value(), std::move(phys_passing), je.wrapper,
          je.quotes, je.on_empty, std::move(empty_res).value(), je.on_error,
          std::move(err_res).value());
    }

    case BoundExprKind::SUBQUERY: {
      if (input_slots == nullptr || lctx == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerSimpleBoundExprToPhysical: SUBQUERY is not allowed in "
            "standalone expression lowering");
      }

      const auto& sub = static_cast<const BoundSubqueryExpr&>(expr);
      if (sub.subquery == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerBoundExprToPhysical: BoundSubqueryExpr missing subquery");
      }
      const PhysicalOptimizer::SubqueryCompileFn compile_fn =
          (lctx->compile_subquery != nullptr)
              ? lctx->compile_subquery
              : &planner_detail::CompileSubqueryPhysicalPlan;

      auto test_res = lower_child(sub.test_expr.get());
      if (!test_res.ok()) {
        return test_res.status();
      }

      // Per-compile subquery compilation memoization strictly BEFORE allocating
      // temporary `cloned_sub`: keyed by `(orig_subquery,
      // outer_slot_fingerprint)` where `outer_slot_fingerprint` is empty for
      // uncorrelated subqueries and holds sorted unique resolved outer slot
      // bindings for correlated subqueries.
      planner_detail::SubqueryCompileMemo* memo = lctx->opt_ctx.subquery_memo;
      planner_detail::SubqueryMemoKey memo_key;
      if (memo != nullptr) {
        memo_key.orig_subquery = sub.subquery.get();
        if (sub.is_correlated) {
          Status fp_st = CollectSubqueryOuterSlotFingerprint(
              *sub.subquery, /*base_depth=*/1, *input_slots,
              lctx->outer_slot_stack, &memo_key.outer_slot_fingerprint);
          if (!fp_st.ok()) {
            return fp_st;
          }
          std::sort(memo_key.outer_slot_fingerprint.begin(),
                    memo_key.outer_slot_fingerprint.end());
          memo_key.outer_slot_fingerprint.erase(
              std::unique(memo_key.outer_slot_fingerprint.begin(),
                          memo_key.outer_slot_fingerprint.end()),
              memo_key.outer_slot_fingerprint.end());
        }

        if (const auto hit = memo->cache.find(memo_key);
            hit != memo->cache.end()) {
          ++memo->hits;
          if (lctx->opt_ctx.stats != nullptr) {
            ++lctx->opt_ctx.stats->subquery_memo_hits;
          }
          const uint64_t phys_subquery_id = AllocatePhysicalSubqueryId();
          auto phys_sub = std::make_unique<PhysicalSubqueryExpr>(
              sub.sub_kind, sub.return_type, std::move(test_res).value(),
              sub.is_correlated, phys_subquery_id, hit->second, sub.compare_op);
          phys_sub->json_absent_on_null = sub.json_absent_on_null;
          phys_sub->json_elem_format = sub.json_elem_format;
          return phys_sub;
        }
        ++memo->misses;
        if (lctx->opt_ctx.stats != nullptr) {
          ++lctx->opt_ctx.stats->subquery_memo_misses;
        }
      }

      // For correlated subqueries, deep-clone `sub.subquery` locally before
      // pre-stamping correlated outer slot indices so competing physical join
      // orientations lowering the same `const LogicalPlanNode` never overwrite
      // each other's outer slots. Uncorrelated subqueries require no stamping
      // and can be compiled directly without cloning.
      std::unique_ptr<BoundSelect> cloned_sub;
      const BoundSelect* sub_to_compile = sub.subquery.get();
      if (sub.is_correlated) {
        cloned_sub = CloneBoundSelect(*sub.subquery);
        Status sub_st = StampClonedSubqueryOuterSlots(
            cloned_sub.get(), /*target_depth=*/1, *input_slots);
        if (!sub_st.ok()) {
          return sub_st;
        }

        for (size_t k = 0; k < lctx->outer_slot_stack.size(); ++k) {
          const planner_detail::SlotMap* frame =
              lctx->outer_slot_stack[lctx->outer_slot_stack.size() - 1 - k];
          if (frame != nullptr) {
            Status outer_st = StampClonedSubqueryOuterSlots(
                cloned_sub.get(), static_cast<uint32_t>(k + 2), *frame);
            if (!outer_st.ok()) {
              return outer_st;
            }
          }
        }
        sub_to_compile = cloned_sub.get();
      }

      // Never leak transient `cloned_sub` addresses into the enclosing query's
      // `subquery_memo` when compiling a correlated clone (nested subqueries
      // inside `cloned_sub` receive their own scoped memo inside
      // `PhysicalOptimizer::Optimize`).
      OptimizerContext compile_ctx = lctx->opt_ctx;
      if (cloned_sub != nullptr) {
        compile_ctx.subquery_memo = nullptr;
      }
      auto compiled_res = compile_fn(*sub_to_compile, compile_ctx);
      if (!compiled_res.ok()) {
        return compiled_res.status();
      }

      std::shared_ptr<const PhysicalPlanNode> compiled_plan =
          std::move(compiled_res).value();
      if (memo != nullptr) {
        memo->cache.emplace(std::move(memo_key), compiled_plan);
      }

      // Allocate a fresh `subquery_id` for each newly compiled physical
      // subplan so every distinct `compiled_plan` owns an isolated cache slot.
      const uint64_t phys_subquery_id = AllocatePhysicalSubqueryId();
      auto phys_sub = std::make_unique<PhysicalSubqueryExpr>(
          sub.sub_kind, sub.return_type, std::move(test_res).value(),
          sub.is_correlated, phys_subquery_id, std::move(compiled_plan),
          sub.compare_op);
      phys_sub->json_absent_on_null = sub.json_absent_on_null;
      phys_sub->json_elem_format = sub.json_elem_format;
      return phys_sub;
    }

    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::GAPFILL_FUNC:
    case BoundExprKind::WINDOW:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "LowerBoundExprToPhysical: logical-only "
          "AGGREGATE/GROUPING/GAPFILL/WINDOW expressions cannot be lowered to "
          "scalar PhysicalExpr");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "LowerBoundExprToPhysical: unknown BoundExprKind");
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Lowering Entry Points
// -----------------------------------------------------------------------------

Result<std::unique_ptr<PhysicalExpr>> LowerSimpleBoundExprToPhysical(
    const BoundExpr& expr) {
  return LowerBoundExprImpl(expr, /*input_slots=*/nullptr, /*lctx=*/nullptr);
}

Result<std::unique_ptr<PhysicalExpr>> LowerBoundExprToPhysical(
    const BoundExpr* expr, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  if (expr == nullptr) {
    return std::unique_ptr<PhysicalExpr>{};
  }
  return LowerBoundExprImpl(*expr, &input_slots, &lctx);
}

Result<std::vector<std::unique_ptr<PhysicalExpr>>> LowerBoundExprListToPhysical(
    const std::vector<std::unique_ptr<BoundExpr>>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<std::unique_ptr<PhysicalExpr>> out;
  out.reserve(src.size());
  for (const auto& e : src) {
    auto res = LowerBoundExprToPhysical(e.get(), input_slots, lctx);
    if (!res.ok()) {
      return res.status();
    }
    out.push_back(std::move(res).value());
  }
  return out;
}

Result<PhysicalAggSpec> LowerAggSpec(const BoundAggExpr& agg,
                                     const planner_detail::SlotMap& input_slots,
                                     const planner_detail::LowerContext& lctx) {
  auto args_res = LowerBoundExprListToPhysical(agg.args, input_slots, lctx);
  if (!args_res.ok()) {
    return args_res.status();
  }

  auto filter_res =
      LowerBoundExprToPhysical(agg.filter_expr.get(), input_slots, lctx);
  if (!filter_res.ok()) {
    return filter_res.status();
  }

  std::vector<PhysicalOrderByItem> phys_order;
  phys_order.reserve(agg.order_by.size());
  for (const BoundOrderByItem& ob : agg.order_by) {
    auto ob_res = LowerBoundExprToPhysical(ob.expr.get(), input_slots, lctx);
    if (!ob_res.ok()) {
      return ob_res.status();
    }
    phys_order.push_back(PhysicalOrderByItem{
        std::move(ob_res).value(),
        ob.is_desc,
        ob.nulls_first,
    });
  }

  return PhysicalAggSpec(agg.func, agg.return_type, std::move(args_res).value(),
                         agg.is_star, agg.is_distinct,
                         std::move(filter_res).value(), std::move(phys_order),
                         agg.agg_flags);
}

Result<std::vector<PhysicalAggSpec>> LowerAggSpecList(
    const std::vector<std::unique_ptr<BoundAggExpr>>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<PhysicalAggSpec> out;
  out.reserve(src.size());
  for (const auto& agg : src) {
    if (agg == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "LowerAggSpecList: null BoundAggExpr");
    }
    auto res = LowerAggSpec(*agg, input_slots, lctx);
    if (!res.ok()) {
      return res.status();
    }
    out.push_back(std::move(res).value());
  }
  return out;
}

Result<PhysicalWindowSpec> LowerWindowSpec(
    const BoundWindowExpr& win, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  auto args_res = LowerBoundExprListToPhysical(win.args, input_slots, lctx);
  if (!args_res.ok()) {
    return args_res.status();
  }

  auto filter_res =
      LowerBoundExprToPhysical(win.filter_expr.get(), input_slots, lctx);
  if (!filter_res.ok()) {
    return filter_res.status();
  }

  auto start_off_res =
      LowerBoundExprToPhysical(win.frame.start.offset.get(), input_slots, lctx);
  if (!start_off_res.ok()) {
    return start_off_res.status();
  }

  auto end_off_res =
      LowerBoundExprToPhysical(win.frame.end.offset.get(), input_slots, lctx);
  if (!end_off_res.ok()) {
    return end_off_res.status();
  }

  PhysicalWindowFrame phys_frame;
  phys_frame.mode = win.frame.mode;
  phys_frame.start = PhysicalWindowFrameBound{win.frame.start.kind,
                                              std::move(start_off_res).value()};
  phys_frame.end = PhysicalWindowFrameBound{win.frame.end.kind,
                                            std::move(end_off_res).value()};
  phys_frame.exclude = win.frame.exclude;

  // Per-window `partition_by` and `order_by` are intentionally dropped here:
  // they are stored once on `PhysicalWindowNode` so subqueries inside window
  // clauses are never lowered or labeled twice.
  return PhysicalWindowSpec(
      win.win_kind, win.agg_func, win.return_type, std::move(args_res).value(),
      win.is_star, std::move(filter_res).value(), std::move(phys_frame));
}

Result<std::vector<PhysicalWindowSpec>> LowerWindowSpecList(
    const std::vector<std::unique_ptr<BoundWindowExpr>>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<PhysicalWindowSpec> out;
  out.reserve(src.size());
  for (const auto& win : src) {
    if (win == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "LowerWindowSpecList: null BoundWindowExpr");
    }
    auto res = LowerWindowSpec(*win, input_slots, lctx);
    if (!res.ok()) {
      return res.status();
    }
    out.push_back(std::move(res).value());
  }
  return out;
}

Result<std::vector<PhysicalOrderByItem>> LowerOrderByItems(
    const std::vector<BoundOrderByItem>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<PhysicalOrderByItem> out;
  out.reserve(src.size());
  for (const BoundOrderByItem& ob : src) {
    auto expr_res = LowerBoundExprToPhysical(ob.expr.get(), input_slots, lctx);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    out.push_back(PhysicalOrderByItem{std::move(expr_res).value(), ob.is_desc,
                                      ob.nulls_first});
  }
  return out;
}

Result<std::vector<PhysicalCheckConstraint>> LowerCheckConstraints(
    const std::vector<BoundCheckConstraint>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<PhysicalCheckConstraint> out;
  out.reserve(src.size());
  for (const BoundCheckConstraint& chk : src) {
    auto expr_res = LowerBoundExprToPhysical(chk.expr.get(), input_slots, lctx);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    out.push_back(PhysicalCheckConstraint{chk.name, std::move(expr_res).value(),
                                          chk.target_table_id});
  }
  return out;
}

Result<std::vector<CompiledGeneratedCol>> LowerGeneratedCols(
    const std::vector<BoundGeneratedCol>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<CompiledGeneratedCol> out;
  out.reserve(src.size());
  for (const BoundGeneratedCol& gc : src) {
    auto expr_res = LowerBoundExprToPhysical(gc.expr.get(), input_slots, lctx);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    CompiledGeneratedCol phys_gc;
    phys_gc.col_idx = gc.col_idx;
    phys_gc.col_id = gc.col_id;
    phys_gc.referenced_col_indices = gc.referenced_col_indices;
    phys_gc.expr = std::move(expr_res).value();
    out.push_back(std::move(phys_gc));
  }
  return out;
}

Result<CompiledInlineIndex> LowerSimpleInlineIndex(
    const BoundInlineIndex& src) {
  CompiledInlineIndex out;
  out.index_pos = src.index_pos;
  out.index_id = src.index_id;
  out.access_method = src.access_method;
  out.gin_opclass = src.gin_opclass;
  out.is_unique = src.is_unique;
  out.referenced_col_indices = src.referenced_col_indices;

  if (src.predicate != nullptr) {
    auto pred_res = LowerSimpleBoundExprToPhysical(*src.predicate);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    out.predicate = std::move(pred_res).value();
  }

  out.keys.reserve(src.keys.size());
  for (const BoundInlineIndexKey& k : src.keys) {
    CompiledIndexKey pk;
    pk.is_expression = k.is_expression;
    pk.col_idx = k.col_idx;
    pk.is_desc = k.is_desc;
    pk.key_type = k.key_type;
    if (k.expr != nullptr) {
      auto key_res = LowerSimpleBoundExprToPhysical(*k.expr);
      if (!key_res.ok()) {
        return key_res.status();
      }
      pk.expr = std::move(key_res).value();
    }
    out.keys.push_back(std::move(pk));
  }
  return out;
}

Result<std::vector<CompiledInlineIndex>> LowerSimpleInlineIndexes(
    const std::vector<BoundInlineIndex>& src) {
  std::vector<CompiledInlineIndex> out;
  out.reserve(src.size());
  for (const BoundInlineIndex& idx : src) {
    auto lowered = LowerSimpleInlineIndex(idx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    out.push_back(std::move(lowered).value());
  }
  return out;
}

Result<std::vector<CompiledInlineIndex>> LowerInlineIndexes(
    const std::vector<BoundInlineIndex>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<CompiledInlineIndex> out;
  out.reserve(src.size());
  for (const BoundInlineIndex& idx : src) {
    CompiledInlineIndex phys_idx;
    phys_idx.index_pos = idx.index_pos;
    phys_idx.index_id = idx.index_id;
    phys_idx.access_method = idx.access_method;
    phys_idx.gin_opclass = idx.gin_opclass;
    phys_idx.is_unique = idx.is_unique;
    phys_idx.referenced_col_indices = idx.referenced_col_indices;

    if (idx.predicate != nullptr) {
      auto pred_res =
          LowerBoundExprToPhysical(idx.predicate.get(), input_slots, lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      phys_idx.predicate = std::move(pred_res).value();
    }

    phys_idx.keys.reserve(idx.keys.size());
    for (const BoundInlineIndexKey& k : idx.keys) {
      CompiledIndexKey pk;
      pk.is_expression = k.is_expression;
      pk.col_idx = k.col_idx;
      pk.is_desc = k.is_desc;
      pk.key_type = k.key_type;
      if (k.expr != nullptr) {
        auto key_res =
            LowerBoundExprToPhysical(k.expr.get(), input_slots, lctx);
        if (!key_res.ok()) {
          return key_res.status();
        }
        pk.expr = std::move(key_res).value();
      }
      phys_idx.keys.push_back(std::move(pk));
    }
    out.push_back(std::move(phys_idx));
  }
  return out;
}

Result<std::vector<PhysicalUpdateAssignment>> LowerUpdateAssignments(
    const std::vector<BoundUpdateAssignment>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  std::vector<PhysicalUpdateAssignment> out;
  out.reserve(src.size());
  for (const BoundUpdateAssignment& a : src) {
    auto val_res = LowerBoundExprToPhysical(a.value.get(), input_slots, lctx);
    if (!val_res.ok()) {
      return val_res.status();
    }
    out.push_back(
        PhysicalUpdateAssignment{a.col_idx, std::move(val_res).value()});
  }
  return out;
}

Result<std::optional<PhysicalOnConflict>> LowerOnConflict(
    const std::optional<BoundOnConflict>& src,
    const planner_detail::SlotMap& combined_slots,
    const planner_detail::LowerContext& lctx) {
  if (!src.has_value()) {
    return std::optional<PhysicalOnConflict>{};
  }

  auto assign_res =
      LowerUpdateAssignments(src->assignments, combined_slots, lctx);
  if (!assign_res.ok()) {
    return assign_res.status();
  }

  auto where_res =
      LowerBoundExprToPhysical(src->where_expr.get(), combined_slots, lctx);
  if (!where_res.ok()) {
    return where_res.status();
  }

  PhysicalOnConflict out;
  out.action = src->action;
  out.arbiter_kind = src->arbiter_kind;
  out.arbiter_index_id = src->arbiter_index_id;
  out.assignments = std::move(assign_res).value();
  out.where_expr = std::move(where_res).value();
  return std::optional<PhysicalOnConflict>(std::move(out));
}

Result<PhysicalIndexScanSpec> LowerIndexScanSpec(
    const IndexScanSpec& spec, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx) {
  PhysicalIndexScanSpec out;
  out.index = spec.index;
  out.is_covering = spec.is_covering;
  out.scan_direction = spec.scan_direction;
  out.unique_nulls_first = spec.unique_nulls_first;
  out.ranges.reserve(spec.ranges.size());

  for (const IndexScanRange& r : spec.ranges) {
    PhysicalIndexScanRange pr;
    auto eq_res =
        LowerBoundExprListToPhysical(r.eq_prefix_exprs, input_slots, lctx);
    if (!eq_res.ok()) {
      return eq_res.status();
    }
    pr.eq_prefix_exprs = std::move(eq_res).value();

    if (r.range_low.has_value()) {
      auto low_res =
          LowerBoundExprToPhysical(r.range_low->expr.get(), input_slots, lctx);
      if (!low_res.ok()) {
        return low_res.status();
      }
      pr.range_low = PhysicalIndexKeyBound{std::move(low_res).value(),
                                           r.range_low->inclusive};
    }

    if (r.range_high.has_value()) {
      auto high_res =
          LowerBoundExprToPhysical(r.range_high->expr.get(), input_slots, lctx);
      if (!high_res.ok()) {
        return high_res.status();
      }
      pr.range_high = PhysicalIndexKeyBound{std::move(high_res).value(),
                                            r.range_high->inclusive};
    }

    pr.is_point_lookup = r.is_point_lookup;
    pr.exclude_range_col_nulls = r.exclude_range_col_nulls;
    out.ranges.push_back(std::move(pr));
  }

  return out;
}

Result<PhysicalFkCascadeExprMap> LowerFkCascadeExprMap(
    const FkCascadeExprMap& src) {
  PhysicalFkCascadeExprMap out;
  out.reserve(src.size());

  for (const auto& [table_id, entry] : src) {
    PhysicalFkCascadeTableExprs phys_entry;
    phys_entry.check_constraints.reserve(entry.check_constraints.size());

    for (const BoundCheckConstraint& chk : entry.check_constraints) {
      std::unique_ptr<PhysicalExpr> phys_expr;
      if (chk.expr != nullptr) {
        auto res = LowerSimpleBoundExprToPhysical(*chk.expr);
        if (!res.ok()) {
          return res.status();
        }
        phys_expr = std::move(res).value();
      }
      phys_entry.check_constraints.push_back(
          PhysicalCheckConstraint{chk.name, std::move(phys_expr)});
    }

    phys_entry.col_defaults.reserve(entry.col_defaults.size());
    for (const auto& [col_id, expr] : entry.col_defaults) {
      std::unique_ptr<PhysicalExpr> phys_expr;
      if (expr != nullptr) {
        auto res = LowerSimpleBoundExprToPhysical(*expr);
        if (!res.ok()) {
          return res.status();
        }
        phys_expr = std::move(res).value();
      }
      phys_entry.col_defaults.emplace(col_id, std::move(phys_expr));
    }

    phys_entry.generated_cols.reserve(entry.generated_cols.size());
    for (const BoundGeneratedCol& gc : entry.generated_cols) {
      std::unique_ptr<PhysicalExpr> phys_expr;
      if (gc.expr != nullptr) {
        auto res = LowerSimpleBoundExprToPhysical(*gc.expr);
        if (!res.ok()) {
          return res.status();
        }
        phys_expr = std::move(res).value();
      }
      CompiledGeneratedCol phys_gc;
      phys_gc.col_idx = gc.col_idx;
      phys_gc.col_id = gc.col_id;
      phys_gc.referenced_col_indices = gc.referenced_col_indices;
      phys_gc.expr = std::move(phys_expr);
      phys_entry.generated_cols.push_back(std::move(phys_gc));
    }

    auto inline_idx_res = LowerSimpleInlineIndexes(entry.inline_indexes);
    if (!inline_idx_res.ok()) {
      return inline_idx_res.status();
    }
    phys_entry.inline_indexes = std::move(inline_idx_res).value();

    out.emplace(table_id, std::move(phys_entry));
  }

  return out;
}

}  // namespace rocksql
