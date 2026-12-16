// =============================================================================
// optimizer/physical/physical_gin_candidates.cpp — Inline GIN Scan Candidates
// =============================================================================
//
// Builds costed `PhysicalGinIndexScanNode` candidates for `USING gin` inverted
// indexes (plain JSONB columns, expression GIN keys such as `(doc->'tags')`,
// and partial GIN indexes with `WHERE` predicates) over `@>`, `<@` (flipped),
// `?`, `?|`, and `?&` filter expressions (including nested `AND`/`OR` trees
// and parameterized `$1` RHS expressions).
//
// Soundness Invariants:
//   - Inside `AND`, any subset of matching conjuncts may be extracted; every
//     original conjunct remains in `residual_filter`.
//   - Inside `OR`, EVERY disjunct must produce a valid non-`FULL_SCAN_REQUIRED`
//     GIN sub-expression; otherwise the `OR` branch is rejected cleanly.
//   - Compile-time constant trees that simplify to `FULL_SCAN_REQUIRED` (such
//     as `doc @> '{}'` or `OR` > 64 terms) are declined so `SeqScan` runs
//     directly without fallback overhead.
//   - Uses `ankerl::unordered_dense` strictly (zero `std::unordered_*`).
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "binder/predicate_implication.hpp"
#include "catalog/index_am.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/jsonb_gin.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/timezone.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/planner_internal.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;
using ::rocksql::LowerBoundExprToPhysical;

// Bound-level intermediate tree mirroring `GinScanExpr` before lowering leaf
// RHS expressions into binder-free `PhysicalExpr`.
struct BoundGinMatchNode {
  GinScanExprKind kind = GinScanExprKind::PREDICATE;
  BinaryOp op = BinaryOp::JSON_CONTAINS;
  const BoundExpr* rhs_expr = nullptr;
  const BoundExpr* vars_expr = nullptr;
  std::shared_ptr<BoundExpr> owned_vars_expr;
  const BoundExpr* silent_expr = nullptr;
  bool default_silent = true;
  const BoundExpr* orig_pred = nullptr;
  std::vector<BoundGinMatchNode> children;
};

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

void CollectOrDisjuncts(const BoundExpr* expr,
                        std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        CollectOrDisjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Resolves a compile-time constant (or unfolded `__make_array` of constants) so
// the optimizer can statically check `FULL_SCAN_REQUIRED` / `EMPTY_MATCH` and
// count exact posting terms. Returns `std::nullopt` for dynamic `$1` params.
std::optional<Value> TryEvalStaticRhs(const BoundExpr* expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (expr->kind == BoundExprKind::CONSTANT) {
    return static_cast<const BoundConstantExpr&>(*expr).value;
  }
  if (expr->kind == BoundExprKind::SCALAR_FUNC &&
      expr->return_type.id == TypeId::ARRAY &&
      expr->return_type.ArrayElemType().id == TypeId::TEXT) {
    const auto& fn = static_cast<const BoundScalarFuncExpr&>(*expr);
    if (fn.func != nullptr && fn.func->name == "__make_array") {
      std::vector<Value> elems;
      elems.reserve(fn.args.size());
      for (const auto& arg : fn.args) {
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          return std::nullopt;
        }
        elems.push_back(static_cast<const BoundConstantExpr&>(*arg).value);
      }
      return Value::MakeArray(expr->return_type, std::move(elems));
    }
  }

  // Statically assemble synthesized `__sql_json_object` `PASSING` vars when
  // all bound arguments are constants (enables static `jsonb_path_ops` /
  // `jsonb_ops` equality probes without waiting for runtime evaluation).
  if (expr->kind == BoundExprKind::SCALAR_FUNC &&
      expr->return_type.id == TypeId::JSONB) {
    const auto& fn = static_cast<const BoundScalarFuncExpr&>(*expr);
    if (fn.func != nullptr && fn.func->name == "__sql_json_object" &&
        fn.args.size() >= 3u && ((fn.args.size() - 3u) % 3u) == 0u) {
      for (const auto& arg : fn.args) {
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          return std::nullopt;
        }
      }
      const size_t pair_count = (fn.args.size() - 3u) / 3u;
      std::vector<std::pair<std::string, std::string>> owned;
      owned.reserve(pair_count);
      const TimeZoneSpec* utc = UtcTimeZone().get();
      for (size_t i = 0; i < pair_count; ++i) {
        const Value& kv =
            static_cast<const BoundConstantExpr&>(*fn.args[3u + i * 3u]).value;
        const Value& vv =
            static_cast<const BoundConstantExpr&>(*fn.args[4u + i * 3u]).value;
        const Value& fv =
            static_cast<const BoundConstantExpr&>(*fn.args[5u + i * 3u]).value;
        if (kv.IsNull() || kv.Type().id != TypeId::TEXT || fv.IsNull() ||
            fv.Type().id != TypeId::INT4) {
          return std::nullopt;
        }
        if (vv.IsNull()) {
          auto nb = jsonb::ValueToJsonbBinary(Value::Null(), utc);
          if (!nb.ok()) {
            return std::nullopt;
          }
          owned.emplace_back(kv.GetText(), std::move(nb).value());
        } else {
          if (vv.Type().TypeContains(TypeId::TIMESTAMPTZ)) {
            return std::nullopt;
          }
          auto fmt = static_cast<JsonFormatKind>(fv.GetInt4());
          auto vb =
              sql_json::CoerceJsonInputToBinary(vv, fmt, false, false, utc);
          if (!vb.ok()) {
            return std::nullopt;
          }
          owned.emplace_back(kv.GetText(), std::move(vb).value());
        }
      }
      std::vector<std::pair<std::string_view, std::string_view>> views;
      views.reserve(owned.size());
      for (const auto& [k, v] : owned) {
        views.emplace_back(k, v);
      }
      auto obj = jsonb::BuildBinaryJsonbObject(views, false);
      if (!obj.ok()) {
        return std::nullopt;
      }
      return Value::MakeJsonb(std::move(obj).value());
    }
  }
  return std::nullopt;
}

// Returns true iff `rhs` is scan-invariant (no local column references, no
// subqueries, no volatile expressions — `$1` params & outer refs are allowed).
bool IsGinRhsScanInvariant(const BoundExpr* expr) {
  if (expr == nullptr) {
    return false;
  }
  return !BoundExprHasLocalColumnRef(*expr) &&
         !BoundExprHasVolatileOrSubquery(*expr);
}

// Matches a single leaf JSONB predicate (`@>`, `<@`, `?`, `?|`, `?&`, `@?`,
// `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`) against the
// canonical GIN target key.
std::optional<BoundGinMatchNode> MatchGinLeaf(
    const BoundExpr* expr, GinOpClassKind opclass,
    const BoundExpr& canon_target) {
  if (expr == nullptr) {
    return std::nullopt;
  }

  // Match first-class `JSON_EXISTS(doc, path [PASSING ...] [ON ERROR])`.
  if (expr->kind == BoundExprKind::JSON_EXPR) {
    const auto& je = static_cast<const BoundJsonExpr&>(*expr);
    if (je.op != JsonQueryOp::EXISTS || je.context_expr == nullptr ||
        je.path_expr == nullptr ||
        je.context_expr->return_type.id != TypeId::JSONB ||
        je.path_expr->return_type.id != TypeId::JSONPATH) {
      return std::nullopt;
    }

    // Soundness guard: `TRUE ON ERROR` causes erroring rows to pass the WHERE
    // filter, so GIN MUST NOT prune non-matching candidate rows.
    if (je.on_error == JsonBehaviorKind::TRUE_VAL) {
      return std::nullopt;
    }

    if (!IsGinRhsScanInvariant(je.path_expr.get())) {
      return std::nullopt;
    }
    for (const auto& p : je.passing) {
      if (p.expr == nullptr || !IsGinRhsScanInvariant(p.expr.get())) {
        return std::nullopt;
      }
    }

    auto canon_lhs = CanonicalizeExprForIndexMatch(*je.context_expr);
    if (canon_lhs == nullptr || !BoundExprEquals(*canon_lhs, canon_target)) {
      return std::nullopt;
    }

    std::shared_ptr<BoundExpr> synth_vars;
    if (!je.passing.empty()) {
      const ScalarFunction* obj_fn =
          FunctionRegistry::Instance().LookupScalar("__sql_json_object");
      if (obj_fn == nullptr) {
        return std::nullopt;
      }
      std::vector<std::unique_ptr<BoundExpr>> obj_args;
      obj_args.reserve(3u + je.passing.size() * 3u);
      obj_args.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeBool(false)));
      obj_args.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeBool(false)));
      obj_args.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeInt4(0)));
      for (const auto& p : je.passing) {
        obj_args.push_back(
            std::make_unique<BoundConstantExpr>(Value::MakeText(p.name)));
        obj_args.push_back(p.expr->Clone());
        obj_args.push_back(std::make_unique<BoundConstantExpr>(
            Value::MakeInt4(static_cast<int32_t>(p.format))));
      }
      synth_vars = std::make_shared<BoundScalarFuncExpr>(
          obj_fn, LogicalType{TypeId::JSONB}, std::move(obj_args));
    }

    // `FALSE ON ERROR` (default) and `UNKNOWN ON ERROR` both reject erroring
    // rows in `WHERE`, matching `silent = true`; `ERROR ON ERROR` requires
    // `silent = false` so `ExtractJsonPathGinQueryPlan` preserves exact error
    // parity on `strict` / throwing paths.
    const bool default_silent = (je.on_error != JsonBehaviorKind::ERROR_VAL);

    return BoundGinMatchNode{
        .kind = GinScanExprKind::PREDICATE,
        .op = BinaryOp::JSON_PATH_EXISTS,
        .rhs_expr = je.path_expr.get(),
        .vars_expr = synth_vars.get(),
        .owned_vars_expr = std::move(synth_vars),
        .silent_expr = nullptr,
        .default_silent = default_silent,
        .orig_pred = expr,
        .children = {},
    };
  }

  // Match `jsonb_path_exists[_tz]` and `jsonb_path_match[_tz]` scalar calls
  // (2..4 args) against both `jsonb_ops` and `jsonb_path_ops`.
  if (expr->kind == BoundExprKind::SCALAR_FUNC) {
    const auto& sf = static_cast<const BoundScalarFuncExpr&>(*expr);
    if (sf.func == nullptr || sf.args.size() < 2u || sf.args.size() > 4u ||
        sf.args[0] == nullptr || sf.args[1] == nullptr ||
        sf.args[0]->return_type.id != TypeId::JSONB ||
        sf.args[1]->return_type.id != TypeId::JSONPATH) {
      return std::nullopt;
    }

    BinaryOp norm_op = BinaryOp::JSON_PATH_EXISTS;
    if (sf.func->name == "jsonb_path_exists" ||
        sf.func->name == "jsonb_path_exists_tz") {
      norm_op = BinaryOp::JSON_PATH_EXISTS;
    } else if (sf.func->name == "jsonb_path_match" ||
               sf.func->name == "jsonb_path_match_tz") {
      norm_op = BinaryOp::JSON_PATH_MATCH;
    } else {
      return std::nullopt;
    }

    const BoundExpr* path_expr = sf.args[1].get();
    const BoundExpr* vars_expr =
        (sf.args.size() >= 3u) ? sf.args[2].get() : nullptr;
    const BoundExpr* silent_expr =
        (sf.args.size() >= 4u) ? sf.args[3].get() : nullptr;

    if (!IsGinRhsScanInvariant(path_expr) ||
        (vars_expr != nullptr && !IsGinRhsScanInvariant(vars_expr)) ||
        (silent_expr != nullptr && !IsGinRhsScanInvariant(silent_expr))) {
      return std::nullopt;
    }

    auto canon_lhs = CanonicalizeExprForIndexMatch(*sf.args[0]);
    if (canon_lhs == nullptr || !BoundExprEquals(*canon_lhs, canon_target)) {
      return std::nullopt;
    }

    return BoundGinMatchNode{
        .kind = GinScanExprKind::PREDICATE,
        .op = norm_op,
        .rhs_expr = path_expr,
        .vars_expr = vars_expr,
        .silent_expr = silent_expr,
        .default_silent = false,
        .orig_pred = expr,
        .children = {},
    };
  }

  if (expr->kind != BoundExprKind::BINARY) {
    return std::nullopt;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  BinaryOp norm_op = bin.op;
  const BoundExpr* lhs_side = nullptr;
  const BoundExpr* rhs_side = nullptr;

  if (bin.op == BinaryOp::JSON_CONTAINS) {
    if (bin.left->return_type.id != TypeId::JSONB ||
        bin.right->return_type.id != TypeId::JSONB) {
      return std::nullopt;
    }
    norm_op = BinaryOp::JSON_CONTAINS;
    lhs_side = bin.left.get();
    rhs_side = bin.right.get();
  } else if (bin.op == BinaryOp::JSON_CONTAINED_BY) {
    if (bin.left->return_type.id != TypeId::JSONB ||
        bin.right->return_type.id != TypeId::JSONB) {
      return std::nullopt;
    }
    // Flip `rhs <@ doc` -> normalized `doc @> rhs`.
    norm_op = BinaryOp::JSON_CONTAINS;
    lhs_side = bin.right.get();
    rhs_side = bin.left.get();
  } else if (bin.op == BinaryOp::JSON_PATH_EXISTS ||
             bin.op == BinaryOp::JSON_PATH_MATCH) {
    if (bin.left->return_type.id != TypeId::JSONB ||
        bin.right->return_type.id != TypeId::JSONPATH) {
      return std::nullopt;
    }
    norm_op = bin.op;
    lhs_side = bin.left.get();
    rhs_side = bin.right.get();
  } else if (opclass == GinOpClassKind::JSONB_OPS &&
             (bin.op == BinaryOp::JSON_EXISTS ||
              bin.op == BinaryOp::JSON_EXISTS_ANY ||
              bin.op == BinaryOp::JSON_EXISTS_ALL)) {
    if (bin.left->return_type.id != TypeId::JSONB) {
      return std::nullopt;
    }
    norm_op = bin.op;
    lhs_side = bin.left.get();
    rhs_side = bin.right.get();
  } else {
    return std::nullopt;
  }

  if (!IsGinRhsScanInvariant(rhs_side)) {
    return std::nullopt;
  }

  auto canon_lhs = CanonicalizeExprForIndexMatch(*lhs_side);
  if (canon_lhs == nullptr || !BoundExprEquals(*canon_lhs, canon_target)) {
    return std::nullopt;
  }

  return BoundGinMatchNode{
      .kind = GinScanExprKind::PREDICATE,
      .op = norm_op,
      .rhs_expr = rhs_side,
      .vars_expr = nullptr,
      .silent_expr = nullptr,
      .default_silent = true,
      .orig_pred = expr,
      .children = {},
  };
}

// Recursively extracts a sound `BoundGinMatchNode` from `expr`.
std::optional<BoundGinMatchNode> MatchGinExprTree(
    const BoundExpr* expr, GinOpClassKind opclass,
    const BoundExpr& canon_target) {
  if (expr == nullptr) {
    return std::nullopt;
  }

  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      std::vector<const BoundExpr*> conjuncts;
      CollectAndConjuncts(expr, &conjuncts);

      std::vector<BoundGinMatchNode> matched;
      for (const BoundExpr* c : conjuncts) {
        if (auto sub = MatchGinExprTree(c, opclass, canon_target);
            sub.has_value()) {
          matched.push_back(std::move(*sub));
        }
      }
      if (matched.empty()) {
        return std::nullopt;
      }
      if (matched.size() == 1u) {
        return std::move(matched[0]);
      }
      return BoundGinMatchNode{
          .kind = GinScanExprKind::AND,
          .op = BinaryOp::JSON_CONTAINS,
          .rhs_expr = nullptr,
          .orig_pred = nullptr,
          .children = std::move(matched),
      };
    }

    if (b.op == BoolOp::OR) {
      std::vector<const BoundExpr*> disjuncts;
      CollectOrDisjuncts(expr, &disjuncts);

      // Soundness: EVERY disjunct MUST match the GIN index!
      std::vector<BoundGinMatchNode> matched;
      matched.reserve(disjuncts.size());
      for (const BoundExpr* d : disjuncts) {
        auto sub = MatchGinExprTree(d, opclass, canon_target);
        if (!sub.has_value()) {
          return std::nullopt;
        }
        matched.push_back(std::move(*sub));
      }
      if (matched.empty()) {
        return std::nullopt;
      }
      if (matched.size() == 1u) {
        return std::move(matched[0]);
      }
      return BoundGinMatchNode{
          .kind = GinScanExprKind::OR,
          .op = BinaryOp::JSON_CONTAINS,
          .rhs_expr = nullptr,
          .orig_pred = nullptr,
          .children = std::move(matched),
      };
    }
    return std::nullopt;
  }

  return MatchGinLeaf(expr, opclass, canon_target);
}

// Statically simulates `GinQueryNode` over a matched tree where dynamic `$1`
// leaves are treated as synthetic 1-term placeholders so we can still detect
// static `FULL_SCAN_REQUIRED` (e.g. `doc @> '{}'`) and estimate term counts.
struct StaticPlanSummary {
  bool is_full_scan = false;
  bool is_empty_match = false;
  uint32_t est_terms = 1;
};

jsonb::GinQueryNode SimulateStaticPlanRec(const BoundGinMatchNode& node,
                                          GinOpClassKind opclass,
                                          uint32_t* dyn_counter) {
  auto make_dyn_term = [&]() {
    return jsonb::GinQueryNode{
        jsonb::GinQueryNodeKind::TERM,
        "__dyn_" + std::to_string((*dyn_counter)++),
        {},
    };
  };

  if (node.kind == GinScanExprKind::PREDICATE) {
    if (node.op == BinaryOp::JSON_PATH_EXISTS ||
        node.op == BinaryOp::JSON_PATH_MATCH) {
      const bool is_match = (node.op == BinaryOp::JSON_PATH_MATCH);
      auto path_val = TryEvalStaticRhs(node.rhs_expr);
      if (!path_val.has_value()) {
        // Dynamic `$1` path parameter: allow GIN candidate (runtime fallback
        // handles non-prunable paths safely).
        return make_dyn_term();
      }
      if (path_val->IsNull()) {
        return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::EMPTY_MATCH, {}, {}};
      }
      if (path_val->Type().id != TypeId::JSONPATH) {
        return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED,
                                   {},
                                   {}};
      }

      std::optional<Value> vars_val;
      std::optional<std::string_view> vars_sv;
      bool vars_is_dynamic = false;
      if (node.vars_expr != nullptr) {
        vars_val = TryEvalStaticRhs(node.vars_expr);
        if (!vars_val.has_value()) {
          vars_is_dynamic = true;
        } else if (vars_val->IsNull()) {
          return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::EMPTY_MATCH, {},
                                     {}};
        } else if (vars_val->Type().id == TypeId::JSONB) {
          vars_sv = vars_val->GetJsonb();
        }
      }

      bool silent = node.default_silent;
      bool silent_is_dynamic = false;
      if (node.silent_expr != nullptr) {
        auto s_val = TryEvalStaticRhs(node.silent_expr);
        if (!s_val.has_value()) {
          silent_is_dynamic = true;
          silent = true;  // Check whether pushdown is possible when silent=true.
        } else if (s_val->IsNull()) {
          return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::EMPTY_MATCH, {},
                                     {}};
        } else {
          silent = s_val->GetBool();
        }
      }

      auto parsed = jsonpath::ParseJsonPath(path_val->GetJsonpath());
      if (!parsed.ok()) {
        return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED,
                                   {},
                                   {}};
      }

      // If `vars` is dynamic (`$1`), statically check error parity first; if
      // the path itself is statically unpushable (`!is_match &&
      // is_predicate_root`, or `strict` with static `silent == false`), reject
      // immediately. Otherwise allow the candidate so runtime `$1` values can
      // unlock `jsonb_path_ops` / `jsonb_ops` equality probes.
      if (vars_is_dynamic) {
        if (!is_match && parsed.value()->is_predicate_root()) {
          return jsonb::GinQueryNode{
              jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
        }
        if (!silent && !silent_is_dynamic && parsed.value()->is_strict()) {
          return jsonb::GinQueryNode{
              jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
        }
        jsonb::GinQueryNode static_plan = jsonpath::ExtractJsonPathGinQueryPlan(
            opclass, is_match, *parsed.value(), std::nullopt, silent);
        if (static_plan.kind != jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED) {
          return static_plan;
        }
        return make_dyn_term();
      }

      return jsonpath::ExtractJsonPathGinQueryPlan(
          opclass, is_match, *parsed.value(), vars_sv, silent);
    }

    if (auto val = TryEvalStaticRhs(node.rhs_expr); val.has_value()) {
      return jsonb::ExtractGinQueryPlan(opclass, node.op, *val);
    }
    // Dynamic `$1` placeholder: assume 1 selective term (distinct placeholder
    // key so sibling dynamic predicates aren't falsely deduplicated).
    return make_dyn_term();
  }

  jsonb::GinQueryNode out;
  out.kind = (node.kind == GinScanExprKind::AND) ? jsonb::GinQueryNodeKind::AND
                                                 : jsonb::GinQueryNodeKind::OR;
  out.children.reserve(node.children.size());
  for (const BoundGinMatchNode& c : node.children) {
    out.children.push_back(SimulateStaticPlanRec(c, opclass, dyn_counter));
  }
  return out;
}

StaticPlanSummary SummarizeStaticPlan(const BoundGinMatchNode& root,
                                      GinOpClassKind opclass) {
  uint32_t dyn_counter = 0;
  jsonb::GinQueryNode simp = jsonb::SimplifyGinQueryNode(
      SimulateStaticPlanRec(root, opclass, &dyn_counter));
  if (simp.kind == jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED) {
    return StaticPlanSummary{true, false, 0};
  }
  if (simp.kind == jsonb::GinQueryNodeKind::EMPTY_MATCH) {
    return StaticPlanSummary{false, true, 0};
  }
  return StaticPlanSummary{false, false,
                           std::max<uint32_t>(1u, jsonb::CountGinQueryTerms(simp))};
}

// Estimates the selectivity of the GIN-matched sub-tree alone (excluding any
// partial-index `WHERE` predicate so `EstimateGinIndexScanCost` never double-
// counts `indexed_frac`). For expression GIN indexes, falls back cleanly to
// operator heuristics (`0.05` / `0.10` / `0.20`).
double EstimateGinMatchSelectivity(
    const BoundGinMatchNode& node, bool is_expr_index,
    const ankerl::unordered_dense::map<ColumnBinding, ColumnStatSource>&
        col_sources,
    const SelectivityConfig& sel_cfg) {
  if (node.kind == GinScanExprKind::PREDICATE) {
    if (!is_expr_index && node.orig_pred != nullptr) {
      return std::clamp(
          CostModel::EstimateLogicalSelectivity(node.orig_pred, col_sources,
                                                sel_cfg),
          1e-6, 1.0);
    }
    if (node.op == BinaryOp::JSON_CONTAINS ||
        node.op == BinaryOp::JSON_PATH_EXISTS ||
        node.op == BinaryOp::JSON_PATH_MATCH) {
      return 0.05;
    }
    if (node.op == BinaryOp::JSON_EXISTS_ANY) {
      return 0.20;
    }
    return 0.10;
  }

  if (node.kind == GinScanExprKind::AND) {
    std::vector<double> sels;
    sels.reserve(node.children.size());
    for (const BoundGinMatchNode& c : node.children) {
      sels.push_back(
          EstimateGinMatchSelectivity(c, is_expr_index, col_sources, sel_cfg));
    }
    std::sort(sels.begin(), sels.end());
    double res = 1.0;
    double exp = 1.0;
    for (double s : sels) {
      res *= std::pow(std::clamp(s, 1e-6, 1.0), exp);
      exp *= 0.5;
    }
    return std::clamp(res, 1e-6, 1.0);
  }

  double prod_miss = 1.0;
  for (const BoundGinMatchNode& c : node.children) {
    const double s =
        EstimateGinMatchSelectivity(c, is_expr_index, col_sources, sel_cfg);
    prod_miss *= (1.0 - std::clamp(s, 0.0, 1.0));
  }
  return std::clamp(1.0 - prod_miss, 1e-6, 1.0);
}

Result<GinScanExpr> LowerGinMatchTree(const BoundGinMatchNode& node,
                                      const SlotMap& empty_slots,
                                      const LowerContext& lctx) {
  GinScanExpr out;
  out.kind = node.kind;
  out.op = node.op;
  if (node.kind == GinScanExprKind::PREDICATE) {
    auto rhs_res = LowerBoundExprToPhysical(node.rhs_expr, empty_slots, lctx);
    if (!rhs_res.ok()) {
      return rhs_res.status();
    }
    out.rhs_expr = std::move(rhs_res).value();
    if (node.vars_expr != nullptr) {
      auto vars_res =
          LowerBoundExprToPhysical(node.vars_expr, empty_slots, lctx);
      if (!vars_res.ok()) {
        return vars_res.status();
      }
      out.vars_expr = std::move(vars_res).value();
    }
    if (node.silent_expr != nullptr) {
      auto silent_res =
          LowerBoundExprToPhysical(node.silent_expr, empty_slots, lctx);
      if (!silent_res.ok()) {
        return silent_res.status();
      }
      out.silent_expr = std::move(silent_res).value();
    }
    out.default_silent = node.default_silent;
    return out;
  }

  out.children.reserve(node.children.size());
  for (const BoundGinMatchNode& c : node.children) {
    auto sub = LowerGinMatchTree(c, empty_slots, lctx);
    if (!sub.ok()) {
      return sub.status();
    }
    out.children.push_back(std::move(sub).value());
  }
  return out;
}

}  // namespace

Result<std::optional<LoweredPlan>> TryBuildGinFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const LowerContext& lctx,
    bool zero_output_cols) {
  (void)required_order;
  if (!lctx.opt_ctx.config.toggles.enable_indexscan || get.table == nullptr ||
      enclosing_filter.predicate == nullptr ||
      get.bindings.size() != get.projected_col_indices.size() ||
      BoundExprHasVolatileOrSubquery(*enclosing_filter.predicate)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Fast exit if the table has zero MVCC-visible GIN indexes.
  bool has_visible_gin = false;
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (idx.IsGin() && idx.created_commit_ts <= lctx.opt_ctx.snapshot_read_ts) {
      has_visible_gin = true;
      break;
    }
  }
  if (!has_visible_gin) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Build base-table column-source map & binding-to-base-col map.
  ankerl::unordered_dense::map<ColumnBinding, uint32_t> binding_to_col;
  binding_to_col.reserve(get.bindings.size());
  SlotMap base_slots;
  base_slots.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    binding_to_col.emplace(get.bindings[i], get.projected_col_indices[i]);
    base_slots.emplace(get.bindings[i], get.projected_col_indices[i]);
  }

  const uint64_t table_index =
      !get.bindings.empty() ? get.bindings[0].table_index
                            : ColumnBinding::kInvalidTableIndex;

  // Canonicalize top-level filter conjuncts once for partial-GIN implication.
  std::vector<const BoundExpr*> filter_conjuncts;
  CollectAndConjuncts(enclosing_filter.predicate.get(), &filter_conjuncts);
  std::vector<std::unique_ptr<BoundExpr>> owned_canon_conjuncts;
  std::vector<const BoundExpr*> canon_conjunct_ptrs;
  owned_canon_conjuncts.reserve(filter_conjuncts.size());
  canon_conjunct_ptrs.reserve(filter_conjuncts.size());
  for (const BoundExpr* c : filter_conjuncts) {
    owned_canon_conjuncts.push_back(CanonicalizeExprForIndexMatch(*c));
    canon_conjunct_ptrs.push_back(owned_canon_conjuncts.back().get());
  }

  // Build `ColumnStatSource` map for JSONB selectivity estimation.
  const std::shared_ptr<const TableStats> tbl_stats =
      lctx.opt_ctx.catalog.GetTableStats(get.table->table_id);
  ankerl::unordered_dense::map<ColumnBinding, ColumnStatSource> col_sources;
  col_sources.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    const uint32_t base_col = get.projected_col_indices[i];
    if (base_col >= get.table->columns.size()) {
      continue;
    }
    ColumnStatSource src;
    src.col_type = get.table->columns[base_col].type;
    src.table_stats = tbl_stats;
    src.table_id = get.table->table_id;
    src.col_id = get.table->columns[base_col].col_id;
    src.scan_instance_id = 1;
    if (tbl_stats != nullptr) {
      for (const ColumnStats& cs : tbl_stats->column_stats) {
        if (cs.col_id == src.col_id) {
          src.col_stats = std::shared_ptr<const ColumnStats>(tbl_stats, &cs);
          break;
        }
      }
    }
    col_sources.emplace(get.bindings[i], std::move(src));
  }

  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx);

  // Lower the full mandatory exact recheck predicate against base-table slots
  // once (reused across all competing GIN indexes on this table).
  auto res_filt_res =
      LowerBoundExprToPhysical(enclosing_filter.predicate.get(), base_slots,
                               lctx);
  if (!res_filt_res.ok()) {
    return res_filt_res.status();
  }
  std::unique_ptr<PhysicalExpr> base_residual = std::move(res_filt_res).value();

  // Compute `fetch_col_indices` = union(projected_col_indices, cols referenced
  // by `enclosing_filter.predicate`).
  std::vector<uint32_t> fetch_cols;
  const std::vector<uint32_t>& out_proj_cols =
      zero_output_cols ? std::vector<uint32_t>{} : get.projected_col_indices;
  const std::vector<ColumnSchema>& out_schema =
      zero_output_cols ? std::vector<ColumnSchema>{} : get.schema;
  fetch_cols.insert(fetch_cols.end(), out_proj_cols.begin(),
                    out_proj_cols.end());
  VisitBoundExpr(*enclosing_filter.predicate,
                 [&](const BoundExpr& expr) -> VisitControl {
                   if (expr.kind == BoundExprKind::COLUMN_REF) {
                     const auto& ref =
                         static_cast<const BoundColumnRefExpr&>(expr);
                     if (auto it = binding_to_col.find(ref.binding);
                         it != binding_to_col.end()) {
                       fetch_cols.push_back(it->second);
                     }
                   }
                   return VisitControl::CONTINUE;
                 });
  std::sort(fetch_cols.begin(), fetch_cols.end());
  fetch_cols.erase(std::unique(fetch_cols.begin(), fetch_cols.end()),
                   fetch_cols.end());

  const LogicalProperties* filt_props =
      LookupLogicalProps(enclosing_filter, lctx);

  std::optional<LoweredPlan> best_gin_plan;
  double best_gin_cost = std::numeric_limits<double>::infinity();
  const SlotMap empty_slots;

  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (!idx.IsGin() || idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts ||
        idx.key_columns.size() != 1u) {
      continue;
    }

    const GinIndexSpec* gspec = idx.SpecAs<GinIndexSpec>();
    const GinOpClassKind opclass =
        (gspec != nullptr) ? gspec->opclass : GinOpClassKind::JSONB_OPS;

    // Verify partial GIN predicate implication before matching.
    if (idx.HasPredicate()) {
      if (!lctx.opt_ctx.catalog) {
        continue;
      }
      auto pred_res = Binder::BindTableIndexExprSql(
          *get.table, table_index, *idx.predicate_sql, lctx.opt_ctx.catalog,
          /*require_boolean=*/true);
      if (!pred_res.ok()) {
        continue;
      }
      auto canon_pred = CanonicalizeExprForIndexMatch(*pred_res.value());
      if (canon_pred == nullptr ||
          !PredicateImplies(canon_conjunct_ptrs, *canon_pred)) {
        continue;
      }
    }

    // Build canonical target expression for this GIN index key.
    const IndexColumnDef& kc = idx.key_columns[0];
    std::unique_ptr<BoundExpr> canon_target;
    if (kc.is_expression) {
      if (!lctx.opt_ctx.catalog) {
        continue;
      }
      auto key_res = Binder::BindTableIndexExprSql(
          *get.table, table_index, kc.expr_sql, lctx.opt_ctx.catalog,
          /*require_boolean=*/false);
      if (!key_res.ok()) {
        continue;
      }
      canon_target = CanonicalizeExprForIndexMatch(*key_res.value());
    } else {
      if (kc.col_idx >= get.table->columns.size()) {
        continue;
      }
      // Locate the `ColumnBinding` used by `get` for `kc.col_idx` (or fall back
      // to `{table_index, kc.col_idx}`).
      ColumnBinding target_binding{table_index, kc.col_idx};
      for (size_t i = 0; i < get.projected_col_indices.size(); ++i) {
        if (get.projected_col_indices[i] == kc.col_idx) {
          target_binding = get.bindings[i];
          break;
        }
      }
      const ColumnDef& col = get.table->columns[kc.col_idx];
      auto ref = std::make_unique<BoundColumnRefExpr>(target_binding,
                                                      kc.col_idx, col.type,
                                                      col.name);
      canon_target = CanonicalizeExprForIndexMatch(*ref);
    }
    if (canon_target == nullptr) {
      continue;
    }

    auto matched_opt =
        MatchGinExprTree(enclosing_filter.predicate.get(), opclass,
                         *canon_target);
    if (!matched_opt.has_value()) {
      continue;
    }

    const StaticPlanSummary summary =
        SummarizeStaticPlan(*matched_opt, opclass);
    if (summary.is_full_scan) {
      continue;  // Decline non-prunable constant queries (e.g. `doc @> '{}'`)
    }

    auto lowered_expr_res =
        LowerGinMatchTree(*matched_opt, empty_slots, lctx);
    if (!lowered_expr_res.ok()) {
      return lowered_expr_res.status();
    }

    double indexed_frac = 1.0;
    if (idx.HasPredicate()) {
      indexed_frac = 0.25;  // Default heuristic for unanalyzed partial GIN
      if (tbl_stats != nullptr) {
        for (const IndexStats& is : tbl_stats->index_stats) {
          if (is.index_id == idx.index_id) {
            indexed_frac = std::clamp(is.indexed_frac, 1e-4, 1.0);
            break;
          }
        }
      }
    }

    const double gin_sel =
        summary.is_empty_match
            ? 0.0
            : EstimateGinMatchSelectivity(*matched_opt, kc.is_expression,
                                          col_sources, sel_cfg);

    auto gscan = std::make_unique<PhysicalGinIndexScanNode>(
        get.table, idx, std::move(lowered_expr_res).value(), out_proj_cols,
        fetch_cols, out_schema, base_residual ? base_residual->Clone() : nullptr,
        gin_sel, indexed_frac, summary.est_terms);
    AnnotateNodeCost(gscan.get(), lctx, filt_props);

    if (gscan->estimated_cost < best_gin_cost) {
      best_gin_cost = gscan->estimated_cost;
      best_gin_plan = LoweredPlan{std::move(gscan), PhysicalProperties{}};
    }
  }

  return best_gin_plan;
}

}  // namespace rocksql::physical_opt_detail
