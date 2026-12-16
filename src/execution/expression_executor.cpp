// =============================================================================
// execution/expression_executor.cpp — ExpressionState, DAG CSE & Fused Select
// =============================================================================
//
// Implements:
//   - `ExpressionState` tree construction and size-ordered DAG CSE planning.
//   - Fused predicate selection (`SelectNode`) compiling `AND` chains,
//     `IS [NOT] NULL`, comparisons, `LIKE`/`ILIKE`, and POSIX regexes directly
//     into `SelectionVector`s with zero intermediate boolean vectors.
//   - Public `ExpressionExecutor` lifecycle, `BatchScope`, `Evaluate`, and
//     `Select` entry points.
// =============================================================================

#include "execution/expression_executor.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"
#include "execution/expr/expr_internal.hpp"
#include "execution/expr/vector_kernels.hpp"
#include "plan/const_eval.hpp"

namespace rocksql {
namespace {

// Builds an `ExpressionState` tree mirroring `expr` defensively (tolerating
// malformed null child pointers so runtime evaluation reports `INTERNAL_ERROR`
// cleanly without crashing in `AddExpression()`).
std::unique_ptr<ExpressionState> InitExpressionState(const PhysicalExpr& expr) {
  auto state = std::make_unique<ExpressionState>();
  state->expr = &expr;

  auto add_child = [&](const PhysicalExpr* child) {
    if (child == nullptr) {
      state->children.push_back(nullptr);
      state->child_vecs.emplace_back(LogicalType{TypeId::INVALID}, 0);
      return;
    }
    state->children.push_back(InitExpressionState(*child));
    // Lazy-size intermediate child vectors at capacity `0`: `expr_detail::EvaluateNode()`
    // calls `out->Reset(count)` / `SetConstant()` / `Reference()` on first
    // use, so 1-row OLTP expressions allocate 1-slot buffers while 1024-row
    // OLAP batches grow once to `1024` and reuse cleanly across all chunks.
    state->child_vecs.emplace_back(child->return_type, 0u);
  };

  switch (expr.kind) {
    case PhysicalExprKind::UNARY: {
      const auto& u = static_cast<const PhysicalUnaryExpr&>(expr);
      add_child(u.arg.get());
      break;
    }
    case PhysicalExprKind::BINARY: {
      const auto& b = static_cast<const PhysicalBinaryExpr&>(expr);
      add_child(b.left.get());
      add_child(b.right.get());
      break;
    }
    case PhysicalExprKind::BOOL: {
      const auto& bl = static_cast<const PhysicalBoolExpr&>(expr);
      state->children.reserve(bl.args.size());
      state->child_vecs.reserve(bl.args.size());
      for (const auto& arg : bl.args) {
        add_child(arg.get());
      }
      break;
    }
    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(expr);
      add_child(nt.arg.get());
      break;
    }
    case PhysicalExprKind::CAST: {
      const auto& c = static_cast<const PhysicalCastExpr&>(expr);
      add_child(c.arg.get());
      break;
    }
    case PhysicalExprKind::CASE: {
      const auto& cs = static_cast<const PhysicalCaseExpr&>(expr);
      const size_t n = cs.whens.size() * 2 + (cs.else_expr ? 1u : 0u);
      state->children.reserve(n);
      state->child_vecs.reserve(n);
      for (const PhysicalCaseWhen& w : cs.whens) {
        add_child(w.cond.get());
        add_child(w.result.get());
      }
      if (cs.else_expr != nullptr) {
        add_child(cs.else_expr.get());
      }
      break;
    }
    case PhysicalExprKind::COALESCE: {
      const auto& co = static_cast<const PhysicalCoalesceExpr&>(expr);
      state->children.reserve(co.args.size());
      state->child_vecs.reserve(co.args.size());
      for (const auto& arg : co.args) {
        add_child(arg.get());
      }
      break;
    }
    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(expr);
      state->children.reserve(sf.args.size());
      state->child_vecs.reserve(sf.args.size());
      for (const auto& arg : sf.args) {
        add_child(arg.get());
      }
      break;
    }
    case PhysicalExprKind::SUBQUERY: {
      const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
      if (sub.test_expr != nullptr) {
        add_child(sub.test_expr.get());
      }
      break;
    }
    case PhysicalExprKind::JSON_EXPR: {
      const auto& je = static_cast<const PhysicalJsonExpr&>(expr);
      const size_t n = 4u + je.passing.size();
      state->children.reserve(n);
      state->child_vecs.reserve(n);
      add_child(je.context_expr.get());
      add_child(je.path_expr.get());
      for (const auto& p : je.passing) {
        add_child(p.expr.get());
      }
      add_child(je.on_empty_expr.get());
      add_child(je.on_error_expr.get());
      break;
    }
    case PhysicalExprKind::CONSTANT:
    case PhysicalExprKind::PARAM:
    case PhysicalExprKind::COLUMN_REF:
    case PhysicalExprKind::OUTER_COLUMN_REF:
      break;
  }

  return state;
}

// -----------------------------------------------------------------------------
// Size-Ordered, Nested-Safe DAG CSE Collection Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] inline uint64_t HashCombine64(uint64_t seed,
                                            uint64_t value) noexcept {
  seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
  return seed;
}

[[nodiscard]] inline uint64_t HashLogicalTypeTag(
    const LogicalType& t) noexcept {
  uint64_t h = static_cast<uint64_t>(t.id);
  h = HashCombine64(h, static_cast<uint64_t>(t.precision));
  h = HashCombine64(h, static_cast<uint64_t>(t.scale));
  return h;
}

// Flat DFS pre-order record for one eligible pure non-leaf AST node.
// `owner_slot` points to the owning `std::unique_ptr<ExpressionState>` inside
// either `ExpressionExecutor::states_` or a parent `ExpressionState::children`
// vector. Moving an ancestor's `std::unique_ptr` into `CseSlot::state` keeps
// the heap-allocated `ExpressionState` (and its `children` buffer) at the exact
// same address, so descendant `owner_slot` pointers remain valid throughout
// `RebuildCse()` as long as they stay `active`.
struct CseNodeRecord {
  const PhysicalExpr* expr = nullptr;
  std::unique_ptr<ExpressionState>* owner_slot = nullptr;
  size_t subtree_size = 0;
  uint64_t structural_hash = 0;
  size_t enter = 0;
  size_t exit = 0;
  bool active = false;
};

struct CseWalkResult {
  bool pure = false;
  size_t subtree_size = 0;
  uint64_t hash = 0;
};

// Recursively walks an unconditional expression subtree, collecting pure
// non-leaf candidate nodes (`UNARY`, `BINARY`, `NULL_TEST`, `CAST`, non-
// volatile `SCALAR_FUNC`) in DFS pre-order so every subtree spans `[enter,
// exit)` in `*nodes`.
//
// Hard barriers (NEVER descend into or deduplicate across):
//   - `CASE`, `COALESCE`, `BOOL` (`AND`/`OR`/`NOT`): short-circuiting and
//     sliced `working_chunk` evaluation make hoisting unsafe.
//   - `SUBQUERY`: may invoke subplan execution / correlated outer frames.
//   - `SCALAR_FUNC` with `func == nullptr`, `eval == nullptr`, or
//     `FunctionVolatility::VOLATILE` (`random()`, `nextval()`, etc.).
//   - Any malformed null `PhysicalExpr*` or `ExpressionState*` child.
CseWalkResult CollectCseNodes(const PhysicalExpr* expr,
                              std::unique_ptr<ExpressionState>* owner_slot,
                              std::vector<CseNodeRecord>* nodes) {
  if (expr == nullptr || owner_slot == nullptr || *owner_slot == nullptr) {
    return CseWalkResult{false, 0, 0};
  }

  ExpressionState* state = owner_slot->get();
  uint64_t h = HashCombine64(static_cast<uint64_t>(expr->kind),
                             HashLogicalTypeTag(expr->return_type));

  switch (expr->kind) {
    // Leaves are O(1) zero-copy / constant and are never placed in CSE slots,
    // but contribute to parent `subtree_size` and `structural_hash`.
    case PhysicalExprKind::CONSTANT: {
      const auto& c = static_cast<const PhysicalConstantExpr&>(*expr);
      h = HashCombine64(h, c.value.IsNull() ? 1ULL : 2ULL);
      return CseWalkResult{true, 1, h};
    }
    case PhysicalExprKind::PARAM: {
      const auto& p = static_cast<const PhysicalParamExpr&>(*expr);
      h = HashCombine64(h, static_cast<uint64_t>(p.param_idx));
      return CseWalkResult{true, 1, h};
    }
    case PhysicalExprKind::COLUMN_REF: {
      const auto& col = static_cast<const PhysicalColumnRefExpr&>(*expr);
      h = HashCombine64(h, static_cast<uint64_t>(col.col_idx));
      return CseWalkResult{true, 1, h};
    }
    case PhysicalExprKind::OUTER_COLUMN_REF: {
      const auto& oc = static_cast<const PhysicalOuterColRefExpr&>(*expr);
      h = HashCombine64(h, static_cast<uint64_t>(oc.outer_depth));
      h = HashCombine64(h, static_cast<uint64_t>(oc.outer_col_idx));
      return CseWalkResult{true, 1, h};
    }

    // Hard descent barriers: never collect or descend into short-circuiting,
    // subquery, or lazy SQL/JSON expressions.
    case PhysicalExprKind::BOOL:
    case PhysicalExprKind::CASE:
    case PhysicalExprKind::COALESCE:
    case PhysicalExprKind::SUBQUERY:
    case PhysicalExprKind::JSON_EXPR:
      return CseWalkResult{false, 0, 0};

    case PhysicalExprKind::UNARY: {
      const auto& u = static_cast<const PhysicalUnaryExpr&>(*expr);
      if (u.arg == nullptr || state->children.empty() ||
          state->children[0] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult child =
          CollectCseNodes(u.arg.get(), &state->children[0], nodes);
      const size_t exit = nodes->size();
      if (!child.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, static_cast<uint64_t>(u.op));
      h = HashCombine64(h, child.hash);
      const size_t sz = 1 + child.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] =
          CseNodeRecord{expr, owner_slot, sz, h, enter, exit, eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::BINARY: {
      const auto& b = static_cast<const PhysicalBinaryExpr&>(*expr);
      if (b.left == nullptr || b.right == nullptr ||
          state->children.size() < 2 || state->children[0] == nullptr ||
          state->children[1] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult lhs =
          CollectCseNodes(b.left.get(), &state->children[0], nodes);
      const CseWalkResult rhs =
          CollectCseNodes(b.right.get(), &state->children[1], nodes);
      const size_t exit = nodes->size();
      if (!lhs.pure || !rhs.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, static_cast<uint64_t>(b.op));
      h = HashCombine64(h, lhs.hash);
      h = HashCombine64(h, rhs.hash);
      const size_t sz = 1 + lhs.subtree_size + rhs.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] =
          CseNodeRecord{expr, owner_slot, sz, h, enter, exit, eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(*expr);
      if (nt.arg == nullptr || state->children.empty() ||
          state->children[0] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult child =
          CollectCseNodes(nt.arg.get(), &state->children[0], nodes);
      const size_t exit = nodes->size();
      if (!child.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, static_cast<uint64_t>(nt.op));
      h = HashCombine64(h, child.hash);
      const size_t sz = 1 + child.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] =
          CseNodeRecord{expr, owner_slot, sz, h, enter, exit, eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::CAST: {
      const auto& c = static_cast<const PhysicalCastExpr&>(*expr);
      if (c.arg == nullptr || state->children.empty() ||
          state->children[0] == nullptr) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      const CseWalkResult child =
          CollectCseNodes(c.arg.get(), &state->children[0], nodes);
      const size_t exit = nodes->size();
      if (!child.pure) {
        return CseWalkResult{false, 0, 0};
      }
      h = HashCombine64(h, child.hash);
      const size_t sz = 1 + child.subtree_size;
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] =
          CseNodeRecord{expr, owner_slot, sz, h, enter, exit, eligible};
      return CseWalkResult{true, sz, h};
    }

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(*expr);
      if (sf.func == nullptr || sf.func->eval == nullptr ||
          sf.func->volatility == FunctionVolatility::VOLATILE ||
          state->children.size() < sf.args.size()) {
        return CseWalkResult{false, 0, 0};
      }
      const size_t enter = nodes->size();
      nodes->push_back(CseNodeRecord{});
      h = HashCombine64(h, reinterpret_cast<uintptr_t>(sf.func));
      size_t sz = 1;
      bool all_pure = true;
      for (size_t i = 0; i < sf.args.size(); ++i) {
        if (sf.args[i] == nullptr || state->children[i] == nullptr) {
          all_pure = false;
          continue;
        }
        const CseWalkResult arg =
            CollectCseNodes(sf.args[i].get(), &state->children[i], nodes);
        if (!arg.pure) {
          all_pure = false;
        } else {
          sz += arg.subtree_size;
          h = HashCombine64(h, arg.hash);
        }
      }
      const size_t exit = nodes->size();
      if (!all_pure) {
        return CseWalkResult{false, 0, 0};
      }
      const bool eligible = (expr->return_type.id != TypeId::SQL_NULL &&
                             expr->return_type.id != TypeId::INVALID);
      (*nodes)[enter] =
          CseNodeRecord{expr, owner_slot, sz, h, enter, exit, eligible};
      return CseWalkResult{true, sz, h};
    }
  }

  return CseWalkResult{false, 0, 0};
}

// Fills `sel` with contiguous indices `[0, count)`.
inline void FillAllSelectionRows(size_t count, SelectionVector* sel) {
  sel->resize(count);
  uint32_t* __restrict dst = sel->indices.data();
  for (size_t i = 0; i < count; ++i) {
    dst[i] = static_cast<uint32_t>(i);
  }
}

// Returns true iff `expr` is strictly guaranteed to never return a runtime
// error `Status` on valid input rows. Used by fused `SelectNode(AND)` so
// dropping `NULL` rows early can never swallow a runtime exception in a
// subsequent conjunct (preserving PostgreSQL 3VL `NULL AND (10 / 0 > 1)` ->
// `22012` while keeping 100% fused short-circuiting for error-free chains).
[[nodiscard]] bool ExprCannotFailAtRuntime(const PhysicalExpr& expr) noexcept {
  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT:
    case PhysicalExprKind::COLUMN_REF:
      return true;

    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(expr);
      return nt.arg != nullptr && ExprCannotFailAtRuntime(*nt.arg);
    }

    case PhysicalExprKind::BOOL: {
      const auto& b = static_cast<const PhysicalBoolExpr&>(expr);
      for (const auto& arg : b.args) {
        if (arg == nullptr || !ExprCannotFailAtRuntime(*arg)) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::BINARY: {
      const auto& bin = static_cast<const PhysicalBinaryExpr&>(expr);
      if (bin.left == nullptr || bin.right == nullptr ||
          !ExprCannotFailAtRuntime(*bin.left) ||
          !ExprCannotFailAtRuntime(*bin.right)) {
        return false;
      }

      const LogicalType lt = bin.left->return_type;
      const LogicalType rt = bin.right->return_type;
      if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
        return (lt.id == TypeId::TEXT || lt.id == TypeId::SQL_NULL) &&
               (rt.id == TypeId::TEXT || rt.id == TypeId::SQL_NULL);
      }

      if (expr_detail::IsComparisonOp(bin.op) ||
          expr_detail::IsDistinctOp(bin.op)) {
        if (lt.id == TypeId::SQL_NULL || rt.id == TypeId::SQL_NULL) {
          return true;
        }
        if (lt.id != rt.id ||
            !expr_detail::IsFusedSelectCoreScalarType(lt.id)) {
          return false;
        }
        if (lt.id == TypeId::NUMERIC) {
          auto norm = [](const LogicalType& t) noexcept {
            return (t.precision == 0 && t.scale == 0)
                       ? LogicalType::Numeric(
                             LogicalType::kDefaultNumericPrecision,
                             LogicalType::kDefaultNumericScale)
                       : t;
          };
          return norm(lt) == norm(rt);
        }
        return true;
      }
      return false;
    }

    default:
      // Conservative: arithmetic (`DIV`/`MOD`/overflow), `REGEX_*`, `CAST`,
      // `CASE`, `COALESCE`, `PARAM`, `OUTER_COLUMN_REF`, `SCALAR_FUNC`,
      // `SUBQUERY`, etc. may raise runtime errors and therefore preserve
      // strict 3VL `FALSE`-only short-circuiting inside `expr_detail::EvalBool(AND)`.
      return false;
  }
}

// Checks BEFORE evaluating children whether a `PhysicalBinaryExpr` is eligible for
// fused direct-to-`SelectionVector` evaluation so cold binary predicates
// (`JSONB @>`, `ARRAY @>`, `STRUCT` cmp, etc.) never evaluate children twice.
[[nodiscard]] bool CanFuseSelectBinary(const PhysicalBinaryExpr& bin) noexcept {
  if (bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  const TypeId l_tid = bin.left->return_type.id;
  const TypeId r_tid = bin.right->return_type.id;

  if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE ||
      expr_detail::IsRegexBinaryOp(bin.op)) {
    return (l_tid == TypeId::TEXT || l_tid == TypeId::SQL_NULL) &&
           (r_tid == TypeId::TEXT || r_tid == TypeId::SQL_NULL);
  }

  if (expr_detail::IsComparisonOp(bin.op) ||
      expr_detail::IsDistinctOp(bin.op)) {
    const bool l_ok = (l_tid == TypeId::SQL_NULL) ||
                      expr_detail::IsFusedSelectCoreScalarType(l_tid);
    const bool r_ok = (r_tid == TypeId::SQL_NULL) ||
                      expr_detail::IsFusedSelectCoreScalarType(r_tid);
    return l_ok && r_ok &&
           (l_tid == r_tid || l_tid == TypeId::SQL_NULL ||
            r_tid == TypeId::SQL_NULL);
  }

  return false;
}

// Evaluates `TEXT LIKE/ILIKE TEXT` directly into `sel`, reusing
// `ExpressionState`'s 1-slot `CompiledLikePattern` cache.
Result<size_t> SelectTextLikeBinary(BinaryOp op, const Vector& left_vec,
                                    const Vector& right_vec, size_t count,
                                    ExpressionState* state,
                                    SelectionVector* sel) {
  sel->clear();
  if (count == 0 || left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    return size_t{0};
  }

  const bool icase = (op == BinaryOp::ILIKE);
  auto ensure_like = [&](std::string_view pat) {
    if (!state->has_like_cache || state->like_cache_icase != icase ||
        state->like_cache_pat != pat) {
      state->compiled_like =
          text_utils::CompiledLikePattern::Compile(pat, icase);
      state->like_cache_pat.assign(pat);
      state->like_cache_icase = icase;
      state->has_like_cache = true;
    }
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    ensure_like(right_vec.GetText(0));
    if (state->compiled_like.Match(left_vec.GetText(0))) {
      FillAllSelectionRows(count, sel);
      return count;
    }
    return size_t{0};
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  sel->indices.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      ensure_like(r_svs[ri]);
      rhs_ready = true;
    }
    if (state->compiled_like.Match(l_svs[li])) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
  return sel->size();
}

// Evaluates `TEXT ~ / !~ / ~* / !~* TEXT` directly into `sel`, reusing
// `ExpressionState`'s lazy NULL-safe 1-slot `CompiledPosixRegex` (RE2) cache.
// Invalid patterns return SQLSTATE `2201B` ONLY when a non-NULL pair is
// evaluated (so `NULL ~ '['` returns 0 rows without error).
Result<size_t> SelectTextRegexBinary(BinaryOp op, const Vector& left_vec,
                                     const Vector& right_vec, size_t count,
                                     ExpressionState* state,
                                     SelectionVector* sel) {
  sel->clear();
  if (count == 0 || left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    return size_t{0};
  }

  const bool icase =
      (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
  const bool negated =
      (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);

  auto ensure_regex = [&](std::string_view pat) -> Status {
    if (!state->has_regex_cache || state->regex_cache_icase != icase ||
        state->regex_cache_pat != pat) {
      auto compiled = text_utils::CompiledPosixRegex::Compile(pat, icase);
      if (!compiled.ok()) {
        return compiled.status();
      }
      state->compiled_regex = std::move(compiled.value());
      state->regex_cache_pat.assign(pat);
      state->regex_cache_icase = icase;
      state->has_regex_cache = true;
    }
    return Status::Ok();
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (Status st = ensure_regex(right_vec.GetText(0)); !st.ok()) {
      return st;
    }
    const bool matched =
        state->compiled_regex.PartialMatch(left_vec.GetText(0));
    if (negated ? !matched : matched) {
      FillAllSelectionRows(count, sel);
      return count;
    }
    return size_t{0};
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  sel->indices.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      if (Status st = ensure_regex(r_svs[ri]); !st.ok()) {
        return st;
      }
      rhs_ready = true;
    }
    const bool matched = state->compiled_regex.PartialMatch(l_svs[li]);
    if (negated ? !matched : matched) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
  return sel->size();
}

Result<size_t> SelectNode(const PhysicalExpr& predicate, ExpressionState* state,
                          const DataChunk& chunk, SelectionVector* sel,
                          const ExecContext* ctx, CsePlan* cse = nullptr) {
  if (sel == nullptr || state == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Select: null sel or state");
  }

  if (predicate.return_type.id != TypeId::BOOLEAN &&
      predicate.return_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of WHERE must be type BOOLEAN, not type " +
                             predicate.return_type.Name());
  }

  sel->clear();
  const size_t count = chunk.size();
  if (count == 0) {
    return size_t{0};
  }

  // ---------------------------------------------------------------------------
  // 1. Fused Conjunctive `AND` Short-Circuit (Zero Intermediate BOOLEAN Vector)
  // ---------------------------------------------------------------------------
  // Under SQL 3VL, a top-level conjunction `(p_0 AND p_1 AND ... AND p_{k-1})`
  // satisfies `WHERE` iff EVERY conjunct evaluates to non-NULL `TRUE`. When
  // every trailing conjunct `p_1 .. p_{k-1}` is guaranteed error-free
  // (`ExprCannotFailAtRuntime`), dropping both `FALSE` and `NULL` rows
  // immediately after each conjunct is 100% observationally equivalent to full
  // 3VL while eliminating intermediate `BOOLEAN` vector materialization. When
  // any trailing conjunct may raise a runtime error (e.g. `10 / v > 1` or
  // `s ~ pat`), fall through to `expr_detail::EvalBool(AND)` so `FALSE` short-circuits
  // while `NULL AND (10 / 0 > 1)` still raises `22012` per PostgreSQL 3VL.
  if (predicate.kind == PhysicalExprKind::BOOL) {
    const auto& bool_expr = static_cast<const PhysicalBoolExpr&>(predicate);
    if (bool_expr.op == BoolOp::AND) {
      if (bool_expr.args.empty()) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      if (bool_expr.args.size() != state->children.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalBoolExpr(AND) state child count mismatch");
      }
      if (bool_expr.args[0] == nullptr || state->children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalBoolExpr(AND) missing operand");
      }
      if (bool_expr.args.size() == 1) {
        // Hard CSE barrier: never propagate `cse` across `BOOL`.
        return SelectNode(*bool_expr.args[0], state->children[0].get(), chunk,
                          sel, ctx, nullptr);
      }

      bool trailing_error_free = true;
      for (size_t i = 1; i < bool_expr.args.size(); ++i) {
        if (bool_expr.args[i] == nullptr ||
            !ExprCannotFailAtRuntime(*bool_expr.args[i])) {
          trailing_error_free = false;
          break;
        }
      }

      if (trailing_error_free) {
        expr_detail::WorkingChunkClearGuard chunk_guard{state};
        // Hard CSE barrier: fused `AND` slices `chunk` into `working_chunk`,
        // so pass `cse = nullptr` to all conjuncts.
        auto r0 = SelectNode(*bool_expr.args[0], state->children[0].get(),
                             chunk, sel, ctx, nullptr);
        if (!r0.ok() || r0.value() == 0) {
          return r0;
        }

        for (size_t arg_idx = 1; arg_idx < bool_expr.args.size(); ++arg_idx) {
          if (bool_expr.args[arg_idx] == nullptr ||
              state->children[arg_idx] == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PhysicalBoolExpr(AND) missing operand");
          }

          // All rows survived so far: skip shallow chunk slicing and evaluate
          // directly against `chunk`.
          if (sel->size() == count) {
            auto rk = SelectNode(*bool_expr.args[arg_idx],
                                 state->children[arg_idx].get(), chunk,
                                 &state->match_sel, ctx, nullptr);
            if (!rk.ok()) {
              return rk.status();
            }
            sel->indices.swap(state->match_sel.indices);
            if (sel->empty()) {
              return size_t{0};
            }
            continue;
          }

          state->working_chunk.Reference(chunk);
          state->working_chunk.Slice(*sel, sel->size());
          auto rk = SelectNode(
              *bool_expr.args[arg_idx], state->children[arg_idx].get(),
              state->working_chunk, &state->match_sel, ctx, nullptr);
          // Release shallow slices immediately so upstream buffers are never
          // pinned across iterations or on error.
          state->working_chunk.Clear();
          if (!rk.ok()) {
            return rk.status();
          }
          if (rk.value() == 0) {
            sel->clear();
            return size_t{0};
          }

          // Compose surviving subset indices in-place back to `chunk`
          // coordinates.
          const size_t m = state->match_sel.size();
          for (size_t k = 0; k < m; ++k) {
            sel->indices[k] = sel->indices[state->match_sel.indices[k]];
          }
          sel->indices.resize(m);
        }
        return sel->size();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Fused `IS [NOT] NULL` (`PhysicalNullTestExpr`)
  // ---------------------------------------------------------------------------
  if (predicate.kind == PhysicalExprKind::NULL_TEST) {
    const auto& nt = static_cast<const PhysicalNullTestExpr&>(predicate);
    if (nt.arg == nullptr || state->children.empty() ||
        state->children[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalNullTestExpr missing operand");
    }

    expr_detail::ChildVecReleaseGuard release_guard{&state->child_vecs};
    Vector& arg_vec = state->child_vecs[0];
    Status st = expr_detail::EvaluateNode(*nt.arg, state->children[0].get(),
                                          chunk, &arg_vec, ctx, cse);
    if (!st.ok()) {
      return st;
    }

    const bool want_null = (nt.op == NullTestOp::IS_NULL);
    if (arg_vec.type().id == TypeId::SQL_NULL) {
      if (want_null) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      return size_t{0};
    }

    if (arg_vec.vector_type() == VectorType::CONSTANT) {
      const bool is_null = arg_vec.IsNull(0);
      if (want_null ? is_null : !is_null) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      return size_t{0};
    }

    arg_vec.ToUnifiedFormat(count, &state->left_fmt);
    if (state->left_fmt.all_valid) {
      if (!want_null) {
        FillAllSelectionRows(count, sel);
        return count;
      }
      return size_t{0};
    }

    sel->indices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const bool is_valid =
          state->left_fmt.IsValid(state->left_fmt.get_index(i));
      if (want_null ? !is_valid : is_valid) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return sel->size();
  }

  // ---------------------------------------------------------------------------
  // 3. Fused Binary Predicates (Comparisons, `IS [NOT] DISTINCT FROM`,
  //    `LIKE`/`ILIKE`, and RE2 `REGEX_*`)
  // ---------------------------------------------------------------------------
  if (predicate.kind == PhysicalExprKind::BINARY) {
    const auto& bin = static_cast<const PhysicalBinaryExpr&>(predicate);
    if (CanFuseSelectBinary(bin)) {
      if (state->children.size() < 2 || state->children[0] == nullptr ||
          state->children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalBinaryExpr missing operand");
      }

      expr_detail::ChildVecReleaseGuard release_guard{&state->child_vecs};
      Vector& left_vec = state->child_vecs[0];
      Status st = expr_detail::EvaluateNode(*bin.left, state->children[0].get(),
                                            chunk, &left_vec, ctx, cse);
      if (!st.ok()) {
        return st;
      }

      Vector& right_vec = state->child_vecs[1];
      st = expr_detail::EvaluateNode(*bin.right, state->children[1].get(),
                                     chunk, &right_vec, ctx, cse);
      if (!st.ok()) {
        return st;
      }

      if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
        return SelectTextLikeBinary(bin.op, left_vec, right_vec, count, state,
                                    sel);
      }

      if (expr_detail::IsRegexBinaryOp(bin.op)) {
        return SelectTextRegexBinary(bin.op, left_vec, right_vec, count, state,
                                     sel);
      }

      if (expr_detail::IsDistinctOp(bin.op)) {
        const bool want_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM);
        bool handled = false;
        st = expr_detail::TrySelectDistinctVectorized(
            want_distinct, left_vec, right_vec, count, &state->left_fmt,
            &state->right_fmt, sel, &handled);
        if (!st.ok()) {
          return st;
        }
        if (handled) {
          return sel->size();
        }
      } else {
        // Constant+Constant fast path for scalar comparisons.
        if (left_vec.vector_type() == VectorType::CONSTANT &&
            right_vec.vector_type() == VectorType::CONSTANT) {
          if (left_vec.type().id == TypeId::SQL_NULL ||
              right_vec.type().id == TypeId::SQL_NULL || left_vec.IsNull(0) ||
              right_vec.IsNull(0)) {
            return size_t{0};
          }
          Vector& tmp =
              expr_detail::GetConstScratch(state, LogicalType{TypeId::BOOLEAN});
          const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
          st = expr_detail::EvalBinaryNonNullRow(bin.op, left_vec, right_vec, 0,
                                                 &tmp, 0, tz);
          if (!st.ok()) {
            return st;
          }
          if (!tmp.IsNull(0) && tmp.GetBool(0)) {
            FillAllSelectionRows(count, sel);
            return count;
          }
          return size_t{0};
        }

        bool handled = false;
        st = expr_detail::TrySelectBinaryVectorized(
            bin.op, left_vec, right_vec, count, &state->left_fmt,
            &state->right_fmt, sel, &handled);
        if (!st.ok()) {
          return st;
        }
        if (handled) {
          return sel->size();
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 4. General Fallback (`OR`, `NOT`, `CASE`, `COALESCE`, `SCALAR_FUNC`,
  //    `SUBQUERY`, `COLUMN_REF`, `CONSTANT`, `PARAM`, `CAST`, cold `BINARY`)
  // ---------------------------------------------------------------------------
  if (!state->select_pred_vec.has_value()) {
    state->select_pred_vec.emplace(LogicalType{TypeId::BOOLEAN}, count);
  } else if (state->select_pred_vec->capacity() < count) {
    state->select_pred_vec->Reset(count);
  }

  // Always release any shared reference held by `select_pred_vec` (e.g. direct
  // `WHERE flag` `COLUMN_REF` or identity `CAST`) so upstream chunks are never
  // pinned across batches.
  struct PredReleaseGuard {
    Vector* v = nullptr;
    ~PredReleaseGuard() noexcept {
      if (v != nullptr) {
        v->ReleaseSharedRef();
      }
    }
  } pred_guard{&*state->select_pred_vec};

  Vector& pred_vec = *state->select_pred_vec;
  Status st =
      expr_detail::EvaluateNode(predicate, state, chunk, &pred_vec, ctx, cse);
  if (!st.ok()) {
    return st;
  }

  if (pred_vec.type().id == TypeId::SQL_NULL) {
    return size_t{0};
  }

  if (pred_vec.vector_type() == VectorType::CONSTANT) {
    if (pred_vec.IsNull(0) || !pred_vec.GetBool(0)) {
      return size_t{0};
    }
    FillAllSelectionRows(count, sel);
    return count;
  }

  pred_vec.ToUnifiedFormat(count, &state->left_fmt);
  const uint8_t* flags = state->left_fmt.GetData<uint8_t>();
  sel->reserve(count);

  if (state->left_fmt.all_valid) {
    for (size_t i = 0; i < count; ++i) {
      if (flags[state->left_fmt.get_index(i)] != 0) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t idx = state->left_fmt.get_index(i);
      if (state->left_fmt.IsValid(idx) && flags[idx] != 0) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
  }
  return sel->size();
}

}  // namespace

// -----------------------------------------------------------------------------
// Public ExpressionExecutor Lifecycle & Entry Points
// -----------------------------------------------------------------------------

ExpressionExecutor::BatchScope::BatchScope(ExpressionExecutor* owner) noexcept
    : owner_(owner) {}

ExpressionExecutor::BatchScope::~BatchScope() noexcept {
  if (owner_ != nullptr) {
    owner_->EndBatch();
    owner_ = nullptr;
  }
}

ExpressionExecutor::BatchScope::BatchScope(BatchScope&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}

ExpressionExecutor::BatchScope& ExpressionExecutor::BatchScope::operator=(
    BatchScope&& other) noexcept {
  if (this != &other) {
    if (owner_ != nullptr) {
      owner_->EndBatch();
    }
    owner_ = std::exchange(other.owner_, nullptr);
  }
  return *this;
}

ExpressionExecutor::ExpressionExecutor(const ExecContext* ctx) : ctx_(ctx) {
  execution::EnsureConstEvalRegistered();
}

ExpressionExecutor::ExpressionExecutor(const PhysicalExpr& expr,
                                       const ExecContext* ctx)
    : ctx_(ctx) {
  execution::EnsureConstEvalRegistered();
  AddExpression(expr);
}

namespace execution {

namespace {

// Bridges `optimizer/constant_folding.cpp` to `ExpressionExecutor::Evaluate`
// via `rocksql_physical_plan` without any `optimizer -> execution` edge.
Result<Value> ExpressionExecutorConstEval(const PhysicalExpr& expr,
                                          const std::vector<Value>* params,
                                          const TimeZoneSpec* tz) {
  DataChunk one_row;
  one_row.Initialize(std::vector<LogicalType>{}, 1);
  one_row.SetCardinality(1);

  Vector out(expr.return_type, 1);
  ExecContext ctx;
  ctx.config.params = params;
  if (tz != nullptr) {
    ctx.config.timezone = std::make_shared<TimeZoneSpec>(*tz);
  }

  Status st = ExpressionExecutor::Evaluate(expr, one_row, &out, &ctx);
  if (!st.ok()) {
    return st;
  }
  return out.GetValue(0);
}

}  // namespace

void EnsureConstEvalRegistered() {
  static std::once_flag kConstEvalOnce;
  std::call_once(kConstEvalOnce,
                 []() { SetDefaultConstEvalFn(&ExpressionExecutorConstEval); });
}

}  // namespace execution

ExpressionExecutor::~ExpressionExecutor() {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor destroyed while BatchScope is active");
}

ExpressionExecutor::ExpressionExecutor(ExpressionExecutor&& other) noexcept
    : ctx_(std::exchange(other.ctx_, nullptr)),
      expressions_(std::move(other.expressions_)),
      states_(std::move(other.states_)),
      cse_plan_(std::move(other.cse_plan_)),
      in_batch_scope_(std::exchange(other.in_batch_scope_, false)),
      cse_dirty_(std::exchange(other.cse_dirty_, false)),
      has_pruned_state_(std::exchange(other.has_pruned_state_, false)) {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor moved while BatchScope is active");
}

ExpressionExecutor& ExpressionExecutor::operator=(
    ExpressionExecutor&& other) noexcept {
  if (this != &other) {
    assert(!in_batch_scope_ &&
           "ExpressionExecutor move-assigned while BatchScope is active");
    assert(!other.in_batch_scope_ &&
           "ExpressionExecutor moved from while BatchScope is active");
    ctx_ = std::exchange(other.ctx_, nullptr);
    expressions_ = std::move(other.expressions_);
    states_ = std::move(other.states_);
    cse_plan_ = std::move(other.cse_plan_);
    in_batch_scope_ = std::exchange(other.in_batch_scope_, false);
    cse_dirty_ = std::exchange(other.cse_dirty_, false);
    has_pruned_state_ = std::exchange(other.has_pruned_state_, false);
  }
  return *this;
}

void ExpressionExecutor::AddExpression(const PhysicalExpr& expr) {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor::AddExpression called while BatchScope is active");
  expressions_.push_back(&expr);
  states_.push_back(InitExpressionState(expr));
  cse_dirty_ = true;
}

void ExpressionExecutor::ClearExpressions() noexcept {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor::ClearExpressions called while BatchScope is "
         "active");
  expressions_.clear();
  states_.clear();
  cse_plan_.reset();
  cse_dirty_ = false;
  has_pruned_state_ = false;
}

size_t ExpressionExecutor::cse_slot_count() const noexcept {
  return (cse_plan_ != nullptr) ? cse_plan_->slots.size() : 0u;
}

ExpressionExecutor::BatchScope ExpressionExecutor::BeginBatch() noexcept {
  assert(!in_batch_scope_ &&
         "ExpressionExecutor::BeginBatch() must not be nested");
  if (in_batch_scope_) {
    return BatchScope{};
  }

  in_batch_scope_ = true;
  if (cse_plan_ != nullptr) {
    ++cse_plan_->current_epoch;
    if (cse_plan_->current_epoch == 0) {
      for (CseSlot& slot : cse_plan_->slots) {
        slot.eval_epoch = 0;
      }
      cse_plan_->current_epoch = 1;
    }
    cse_plan_->batch_chunk = nullptr;
  }
  return BatchScope{this};
}

void ExpressionExecutor::EndBatch() noexcept {
  if (cse_plan_ != nullptr) {
    for (CseSlot& slot : cse_plan_->slots) {
      if (slot.borrowed_from_input) {
        slot.value.ReleaseSharedRef();
        slot.borrowed_from_input = false;
      }
    }
    cse_plan_->batch_chunk = nullptr;
  }
  in_batch_scope_ = false;
}

void ExpressionExecutor::RebuildCse() {
  if (has_pruned_state_) {
    if (cse_plan_ != nullptr) {
      cse_plan_->slots.clear();
      cse_plan_->batch_chunk = nullptr;
    }
    for (size_t i = 0; i < expressions_.size(); ++i) {
      states_[i] = (expressions_[i] != nullptr)
                       ? InitExpressionState(*expressions_[i])
                       : nullptr;
    }
    has_pruned_state_ = false;
  }

  if (expressions_.empty()) {
    cse_plan_.reset();
    cse_dirty_ = false;
    return;
  }

  // 1. Walk all unconditional pure non-leaf nodes across `states_[0..N-1]`,
  //    computing `subtree_size`, bottom-up `structural_hash`, and flat DFS
  //    pre-order spans `[enter, exit)`.
  std::vector<CseNodeRecord> nodes;
  for (size_t i = 0; i < expressions_.size(); ++i) {
    if (expressions_[i] == nullptr || states_[i] == nullptr) {
      continue;
    }
    (void)CollectCseNodes(expressions_[i], &states_[i], &nodes);
  }

  // 2. Group structurally equivalent nodes (`PhysicalExprEquals`) into
  //    equivalence classes using bottom-up structural hashes as bucket keys.
  struct EquivClass {
    size_t subtree_size = 0;
    size_t first_enter = 0;
    const PhysicalExpr* rep = nullptr;
    std::vector<size_t> member_indices;
  };
  std::vector<EquivClass> classes;
  std::unordered_map<uint64_t, std::vector<size_t>> hash_buckets;
  hash_buckets.reserve(nodes.size());

  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    const CseNodeRecord& rec = nodes[idx];
    if (!rec.active || rec.expr == nullptr) {
      continue;
    }
    auto& bucket = hash_buckets[rec.structural_hash];
    bool matched = false;
    for (size_t cls_idx : bucket) {
      EquivClass& cls = classes[cls_idx];
      if (cls.subtree_size == rec.subtree_size &&
          PhysicalExprEquals(*cls.rep, *rec.expr)) {
        cls.member_indices.push_back(idx);
        matched = true;
        break;
      }
    }
    if (!matched) {
      const size_t new_cls_idx = classes.size();
      classes.push_back(EquivClass{rec.subtree_size, rec.enter, rec.expr,
                                   std::vector<size_t>{idx}});
      bucket.push_back(new_cls_idx);
    }
  }

  // 3. Process classes with >= 2 occurrences in strictly decreasing
  //    `subtree_size` order (tie-breaking by pre-order `first_enter`) so every
  //    ancestor class is decided strictly before all strict descendant classes.
  std::vector<size_t> class_order;
  class_order.reserve(classes.size());
  for (size_t i = 0; i < classes.size(); ++i) {
    if (classes[i].member_indices.size() >= 2) {
      class_order.push_back(i);
    }
  }
  std::sort(class_order.begin(), class_order.end(),
            [&](size_t a, size_t b) noexcept {
              if (classes[a].subtree_size != classes[b].subtree_size) {
                return classes[a].subtree_size > classes[b].subtree_size;
              }
              return classes[a].first_enter < classes[b].first_enter;
            });

  // 4. Materialize a `CseSlot` for each equivalence class with >= 2 still-
  //    active occurrences. Keep occurrence `0`'s strict descendants `active`
  //    inside `slot.state` so nested CSEs (e.g. `Expr0 = f(x)`, `Expr1 =
  //    f(x)+1`, `Expr2 = (f(x)+1)*2`, `Expr3 = (f(x)+1)*2+3` or
  //    `(f(x)+f(x))*(f(x)+f(x))`) are still discovered and deduplicated, while
  //    deactivating occurrences `1..K-1` and all their `[enter, exit)`
  //    descendants.
  std::vector<CseSlot> built_slots;
  std::vector<size_t> active_occ;
  for (size_t cls_idx : class_order) {
    const EquivClass& cls = classes[cls_idx];
    active_occ.clear();
    for (size_t node_idx : cls.member_indices) {
      if (nodes[node_idx].active) {
        active_occ.push_back(node_idx);
      }
    }
    if (active_occ.size() < 2) {
      continue;
    }

    const int32_t slot_id = static_cast<int32_t>(built_slots.size());
    CseNodeRecord& canon = nodes[active_occ[0]];

    CseSlot slot;
    slot.expr = canon.expr;
    slot.state = std::move(*canon.owner_slot);
    slot.value = Vector(canon.expr->return_type, 0u);
    slot.eval_epoch = 0;
    slot.borrowed_from_input = false;
    built_slots.push_back(std::move(slot));

    auto make_cse_ref_state = [slot_id](const PhysicalExpr* e) {
      auto ref = std::make_unique<ExpressionState>();
      ref->expr = e;
      ref->cse_slot_id = slot_id;
      return ref;
    };

    *canon.owner_slot = make_cse_ref_state(canon.expr);
    canon.active = false;

    for (size_t k = 1; k < active_occ.size(); ++k) {
      CseNodeRecord& dup = nodes[active_occ[k]];
      for (size_t sub_idx = dup.enter; sub_idx < dup.exit; ++sub_idx) {
        nodes[sub_idx].active = false;
      }
      *dup.owner_slot = make_cse_ref_state(dup.expr);
    }
  }

  if (built_slots.empty()) {
    cse_plan_.reset();
    has_pruned_state_ = false;
  } else {
    if (cse_plan_ == nullptr) {
      cse_plan_ = std::make_unique<CsePlan>();
    }
    cse_plan_->slots = std::move(built_slots);
    if (cse_plan_->current_epoch == 0) {
      cse_plan_->current_epoch = 1;
    }
    cse_plan_->batch_chunk = nullptr;
    has_pruned_state_ = true;
  }
  cse_dirty_ = false;
}

Status ExpressionExecutor::Evaluate(const DataChunk& chunk, DataChunk* result) {
  if (result == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Evaluate: result chunk is null");
  }
  if (result->column_count() != expressions_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Evaluate: result column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    result->Reset();
    result->SetCardinality(0);
    return Status::Ok();
  }

  // Release externally shared buffers on `result` columns BEFORE opening a
  // `BatchScope` so previous chunks' `CseSlot::value` buffers drop back to
  // `use_count == 1` for zero-alloc in-place reuse, without `result->Reset()`
  // eagerly CoW-allocating throwaway buffers on columns overwritten by
  // `Reference()`.
  for (size_t i = 0; i < expressions_.size(); ++i) {
    result->data(i).ReleaseSharedRef();
  }

  if (cse_dirty_) {
    RebuildCse();
  }

  BatchScope local_scope;
  if (!in_batch_scope_) {
    local_scope = BeginBatch();
  }

  for (size_t i = 0; i < expressions_.size(); ++i) {
    if (Status st = EvaluateExpression(i, chunk, &result->data(i)); !st.ok()) {
      return st;
    }
  }

  result->SetCardinality(row_count);
  return Status::Ok();
}

Status ExpressionExecutor::EvaluateExpression(size_t expr_idx,
                                              const DataChunk& chunk,
                                              Vector* out) {
  if (expr_idx >= expressions_.size() || expressions_[expr_idx] == nullptr ||
      states_[expr_idx] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::EvaluateExpression: expression index out of "
        "bounds");
  }

  if (cse_dirty_) {
    RebuildCse();
  }

  BatchScope local_scope;
  if (!in_batch_scope_) {
    local_scope = BeginBatch();
  }

  CsePlan* cse = (cse_plan_ != nullptr && !cse_plan_->slots.empty())
                     ? cse_plan_.get()
                     : nullptr;
  return expr_detail::EvaluateNode(
      *expressions_[expr_idx], states_[expr_idx].get(), chunk, out, ctx_, cse);
}

Status ExpressionExecutor::EvaluateExpression(const DataChunk& chunk,
                                              Vector* out) {
  return EvaluateExpression(0, chunk, out);
}

Result<size_t> ExpressionExecutor::Select(const DataChunk& chunk,
                                          SelectionVector* sel) {
  if (expressions_.size() != 1 || expressions_[0] == nullptr ||
      states_[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Select requires exactly one registered predicate");
  }

  if (cse_dirty_) {
    RebuildCse();
  }

  BatchScope local_scope;
  if (!in_batch_scope_) {
    local_scope = BeginBatch();
  }

  CsePlan* cse = (cse_plan_ != nullptr && !cse_plan_->slots.empty())
                     ? cse_plan_.get()
                     : nullptr;
  return SelectNode(*expressions_[0], states_[0].get(), chunk, sel, ctx_, cse);
}

Status ExpressionExecutor::Evaluate(const PhysicalExpr& expr,
                                    const DataChunk& chunk, Vector* out,
                                    const ExecContext* ctx) {
  ExpressionExecutor exec(expr, ctx);
  return exec.EvaluateExpression(0, chunk, out);
}

Result<size_t> ExpressionExecutor::Select(const PhysicalExpr& predicate,
                                          const DataChunk& chunk,
                                          SelectionVector* sel,
                                          const ExecContext* ctx) {
  ExpressionExecutor exec(predicate, ctx);
  return exec.Select(chunk, sel);
}

}  // namespace rocksql
