// =============================================================================
// binder/predicate_implication.cpp — Sound Partial-Index Predicate Implication
// =============================================================================

#include "binder/predicate_implication.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "common/types/jsonb_utils.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// Maximum recursion depth for nested AND/OR decomposition to guard against
// pathological expressions.
constexpr size_t kMaxImplicationDepth = 32;

// Flattens top-level `AND` connectives into a list of atomic conjuncts.
void SplitAndConjuncts(const BoundExpr& expr,
                       std::vector<const BoundExpr*>* out) {
  if (expr.kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        if (arg != nullptr) {
          SplitAndConjuncts(*arg, out);
        }
      }
      return;
    }
  }
  out->push_back(&expr);
}

// Returns true iff `op` is a strict binary predicate that evaluates to NULL
// (never TRUE) whenever either operand is NULL.
bool IsStrictBinaryPredicateOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
      return true;
    default:
      return false;
  }
}

// Compares two non-NULL same-type constant `Value`s in canonical MemComparable
// ascending order. Returns `std::nullopt` if types differ, either value is
// NULL, or either value is floating-point NaN (which violates strict order).
std::optional<int> CompareNonNullSameTypeConstants(const Value& a,
                                                   const Value& b) {
  if (a.IsNull() || b.IsNull() || a.Type() != b.Type()) {
    return std::nullopt;
  }
  if (a.Type().id == TypeId::FLOAT8 &&
      (std::isnan(a.GetFloat8()) || std::isnan(b.GetFloat8()))) {
    return std::nullopt;
  }
  if (a.Type().id == TypeId::JSONB) {
    return jsonb::CompareBinary(a.GetJsonb(), b.GetJsonb());
  }

  std::string enc_a;
  std::string enc_b;
  KeyCodec::EncodeValueAsc(a, &enc_a);
  KeyCodec::EncodeValueAsc(b, &enc_b);
  if (enc_a < enc_b) {
    return -1;
  }
  if (enc_a > enc_b) {
    return 1;
  }
  return 0;
}

// Evaluates a pure constant expression (`BoundConstantExpr`, or deterministic
// `BoundCastExpr` / `BoundUnaryExpr(MINUS/PLUS)` wrapping a constant) so
// implication works both before and after optimizer constant folding (e.g.
// `'{"a": 1}'::jsonb` or `-5` in `ON CONFLICT ... WHERE`).
std::optional<Value> TryExtractConstantValue(const BoundExpr& expr) {
  if (expr.kind == BoundExprKind::CONSTANT) {
    const auto& c = static_cast<const BoundConstantExpr&>(expr);
    if (c.value.IsNull()) {
      return std::nullopt;
    }
    return c.value;
  }

  if (expr.kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(expr);
    if (cast.arg == nullptr) {
      return std::nullopt;
    }
    // Never fold timezone-sensitive casts without an explicit session TZ.
    if (cast.arg->return_type.id == TypeId::TIMESTAMPTZ ||
        cast.return_type.id == TypeId::TIMESTAMPTZ) {
      return std::nullopt;
    }
    auto inner = TryExtractConstantValue(*cast.arg);
    if (!inner.has_value()) {
      return std::nullopt;
    }
    auto casted = inner->CastTo(cast.return_type);
    if (!casted.ok() || casted.value().IsNull()) {
      return std::nullopt;
    }
    return std::move(casted).value();
  }

  return std::nullopt;
}

// Extracts `(target_expr, op, const_value)` from a canonicalized binary
// comparison `E <op> c` where `c` is a non-NULL constant (or cast of constant).
struct SimpleConstCmp {
  const BoundExpr* target = nullptr;
  BinaryOp op = BinaryOp::EQ;
  Value rhs;
};

std::optional<SimpleConstCmp> ExtractSimpleConstCmp(const BoundExpr& expr) {
  if (expr.kind != BoundExprKind::BINARY) {
    return std::nullopt;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }
  auto rhs_val = TryExtractConstantValue(*bin.right);
  if (!rhs_val.has_value()) {
    return std::nullopt;
  }
  return SimpleConstCmp{bin.left.get(), bin.op, std::move(*rhs_val)};
}

// Returns true iff a single canonical query atom `q` implies a single
// canonical index predicate atom `p`.
bool SingleAtomImplies(const BoundExpr& q, const BoundExpr& p) {
  // Rule 1: Exact structural match after canonicalization.
  if (BoundExprEquals(q, p)) {
    return true;
  }

  // Rule 3: Strict binary predicate on `E` implies `E IS NOT NULL`.
  if (p.kind == BoundExprKind::NULL_TEST) {
    const auto& p_nt = static_cast<const BoundNullTestExpr&>(p);
    if (p_nt.op == NullTestOp::IS_NOT_NULL && p_nt.arg != nullptr) {
      if (q.kind == BoundExprKind::BINARY) {
        const auto& q_bin = static_cast<const BoundBinaryExpr&>(q);
        if (IsStrictBinaryPredicateOp(q_bin.op)) {
          if (q_bin.left != nullptr &&
              BoundExprEquals(*q_bin.left, *p_nt.arg)) {
            return true;
          }
          if (q_bin.right != nullptr &&
              BoundExprEquals(*q_bin.right, *p_nt.arg)) {
            return true;
          }
        }
      }
      if (q.kind == BoundExprKind::SCALAR_FUNC) {
        const auto& q_sf = static_cast<const BoundScalarFuncExpr&>(q);
        if (q_sf.func != nullptr &&
            (q_sf.func->name == "jsonb_path_exists" ||
             q_sf.func->name == "jsonb_path_match" ||
             q_sf.func->name == "jsonb_path_exists_tz" ||
             q_sf.func->name == "jsonb_path_match_tz")) {
          for (const auto& arg : q_sf.args) {
            if (arg != nullptr && BoundExprEquals(*arg, *p_nt.arg)) {
              return true;
            }
          }
        }
      }
      if (q.kind == BoundExprKind::JSON_EXPR) {
        const auto& q_je = static_cast<const BoundJsonExpr&>(q);
        // `JSON_EXISTS`, `JSON_VALUE`, and `JSON_QUERY` strictly return SQL
        // NULL when `context_expr` or `path_expr` is NULL, so a truthy
        // predicate implies both are NOT NULL.
        if ((q_je.context_expr != nullptr &&
             BoundExprEquals(*q_je.context_expr, *p_nt.arg)) ||
            (q_je.path_expr != nullptr &&
             BoundExprEquals(*q_je.path_expr, *p_nt.arg))) {
          return true;
        }
      }
      // `E = true` / bare boolean column `E` implies `E IS NOT NULL`.
      if (q.return_type.id == TypeId::BOOLEAN &&
          BoundExprEquals(q, *p_nt.arg)) {
        return true;
      }
    }
    return false;
  }

  // Boolean column shorthand: `b = true` <-> bare `b`.
  if (q.kind == BoundExprKind::BINARY && p.return_type.id == TypeId::BOOLEAN) {
    const auto& q_bin = static_cast<const BoundBinaryExpr&>(q);
    if (q_bin.op == BinaryOp::EQ && q_bin.right != nullptr &&
        q_bin.right->kind == BoundExprKind::CONSTANT) {
      const auto& c = static_cast<const BoundConstantExpr&>(*q_bin.right);
      if (!c.value.IsNull() && c.value.Type().id == TypeId::BOOLEAN &&
          c.value.GetBool() && q_bin.left != nullptr &&
          BoundExprEquals(*q_bin.left, p)) {
        return true;
      }
    }
  }
  if (p.kind == BoundExprKind::BINARY && q.return_type.id == TypeId::BOOLEAN) {
    const auto& p_bin = static_cast<const BoundBinaryExpr&>(p);
    if (p_bin.op == BinaryOp::EQ && p_bin.right != nullptr &&
        p_bin.right->kind == BoundExprKind::CONSTANT) {
      const auto& c = static_cast<const BoundConstantExpr&>(*p_bin.right);
      if (!c.value.IsNull() && c.value.Type().id == TypeId::BOOLEAN &&
          c.value.GetBool() && p_bin.left != nullptr &&
          BoundExprEquals(*p_bin.left, q)) {
        return true;
      }
    }
  }

  // Rule 2: Constant-domain / range / JSONB implication on the same target `E`.
  const auto q_cmp = ExtractSimpleConstCmp(q);
  const auto p_cmp = ExtractSimpleConstCmp(p);
  if (!q_cmp.has_value() || !p_cmp.has_value() ||
      !BoundExprEquals(*q_cmp->target, *p_cmp->target)) {
    return false;
  }

  // JSONB containment implications:
  //   - `doc @> c1` => `doc ? k` iff `BinaryExists(c1, k)`
  //   - `doc @> c1` => `doc @> c2` iff `BinaryContains(c1, c2)`
  if (q_cmp->op == BinaryOp::JSON_CONTAINS &&
      q_cmp->rhs.Type().id == TypeId::JSONB) {
    if (p_cmp->op == BinaryOp::JSON_EXISTS &&
        p_cmp->rhs.Type().id == TypeId::TEXT) {
      return jsonb::BinaryExists(q_cmp->rhs.GetJsonb(), p_cmp->rhs.GetText());
    }
    if (p_cmp->op == BinaryOp::JSON_CONTAINS &&
        p_cmp->rhs.Type().id == TypeId::JSONB) {
      return jsonb::BinaryContains(q_cmp->rhs.GetJsonb(),
                                   p_cmp->rhs.GetJsonb());
    }
    return false;
  }

  // Ordered constant domain comparisons (`=`, `<`, `<=`, `>`, `>=`, `<>`).
  const auto cmp_opt = CompareNonNullSameTypeConstants(q_cmp->rhs, p_cmp->rhs);
  if (!cmp_opt.has_value()) {
    return false;
  }
  const int cmp = *cmp_opt;  // sign(q_val - p_val)

  switch (q_cmp->op) {
    case BinaryOp::EQ:
      switch (p_cmp->op) {
        case BinaryOp::EQ:
          return cmp == 0;
        case BinaryOp::NEQ:
          return cmp != 0;
        case BinaryOp::GT:
          return cmp > 0;
        case BinaryOp::GTE:
          return cmp >= 0;
        case BinaryOp::LT:
          return cmp < 0;
        case BinaryOp::LTE:
          return cmp <= 0;
        default:
          return false;
      }

    case BinaryOp::GT:
      switch (p_cmp->op) {
        case BinaryOp::GT:
        case BinaryOp::GTE:
        case BinaryOp::NEQ:
          return cmp >= 0;
        default:
          return false;
      }

    case BinaryOp::GTE:
      switch (p_cmp->op) {
        case BinaryOp::GT:
        case BinaryOp::NEQ:
          return cmp > 0;
        case BinaryOp::GTE:
          return cmp >= 0;
        default:
          return false;
      }

    case BinaryOp::LT:
      switch (p_cmp->op) {
        case BinaryOp::LT:
        case BinaryOp::LTE:
        case BinaryOp::NEQ:
          return cmp <= 0;
        default:
          return false;
      }

    case BinaryOp::LTE:
      switch (p_cmp->op) {
        case BinaryOp::LT:
        case BinaryOp::NEQ:
          return cmp < 0;
        case BinaryOp::LTE:
          return cmp <= 0;
        default:
          return false;
      }

    default:
      return false;
  }
}

bool ConjunctsImplyExpr(const std::vector<const BoundExpr*>& q_conjuncts,
                        const BoundExpr& p_expr, size_t depth);

// Returns true iff a single canonical query conjunct `q` (which may itself be a
// disjunction `Q_1 OR ... OR Q_k`, e.g., from `x IN (1, 2, 3)`) implies `p`.
bool SingleQueryConjunctImpliesAtom(const BoundExpr& q, const BoundExpr& p,
                                    size_t depth) {
  if (depth >= kMaxImplicationDepth) {
    return false;
  }

  if (SingleAtomImplies(q, p)) {
    return true;
  }

  // Rule 4b: `(Q_1 OR ... OR Q_k) => P` iff every `Q_i => P`.
  if (q.kind == BoundExprKind::BOOL) {
    const auto& q_bool = static_cast<const BoundBoolExpr&>(q);
    if (q_bool.op == BoolOp::OR && !q_bool.args.empty()) {
      for (const auto& branch : q_bool.args) {
        if (branch == nullptr) {
          return false;
        }
        std::vector<const BoundExpr*> branch_conjuncts;
        SplitAndConjuncts(*branch, &branch_conjuncts);
        if (!ConjunctsImplyExpr(branch_conjuncts, p, depth + 1)) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

bool ConjunctsImplyExpr(const std::vector<const BoundExpr*>& q_conjuncts,
                        const BoundExpr& p_expr, size_t depth) {
  if (depth >= kMaxImplicationDepth) {
    return false;
  }

  // Decompose `P = P_1 ∧ ... ∧ P_m`: all conjuncts of `P` must be implied.
  if (p_expr.kind == BoundExprKind::BOOL) {
    const auto& p_bool = static_cast<const BoundBoolExpr&>(p_expr);
    if (p_bool.op == BoolOp::AND) {
      for (const auto& arg : p_bool.args) {
        if (arg == nullptr ||
            !ConjunctsImplyExpr(q_conjuncts, *arg, depth + 1)) {
          return false;
        }
      }
      return true;
    }

    // Rule 4a: `Q => (P_1 OR ... OR P_m)` if `Q` implies ANY branch `P_j`.
    if (p_bool.op == BoolOp::OR) {
      for (const auto& branch : p_bool.args) {
        if (branch != nullptr &&
            ConjunctsImplyExpr(q_conjuncts, *branch, depth + 1)) {
          return true;
        }
      }
      // Also allow exact match against the full OR expression (or an OR in Q
      // whose every branch implies the OR in P).
      for (const BoundExpr* q : q_conjuncts) {
        if (q != nullptr &&
            SingleQueryConjunctImpliesAtom(*q, p_expr, depth + 1)) {
          return true;
        }
      }
      return false;
    }
  }

  for (const BoundExpr* q : q_conjuncts) {
    if (q != nullptr && SingleQueryConjunctImpliesAtom(*q, p_expr, depth + 1)) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool PredicateImplies(std::span<const BoundExpr* const> query_conjuncts,
                      const BoundExpr& index_predicate) {
  if (query_conjuncts.empty()) {
    return false;
  }

  // Canonicalize all inputs once so `__jsonb_subscript`, identity casts, and
  // reversed comparisons match uniformly across every rule.
  std::vector<std::unique_ptr<BoundExpr>> owned_q;
  owned_q.reserve(query_conjuncts.size());
  std::vector<const BoundExpr*> canon_q;
  canon_q.reserve(query_conjuncts.size());
  for (const BoundExpr* q : query_conjuncts) {
    if (q == nullptr) {
      continue;
    }
    owned_q.push_back(CanonicalizeExprForIndexMatch(*q));
    SplitAndConjuncts(*owned_q.back(), &canon_q);
  }
  if (canon_q.empty()) {
    return false;
  }

  auto canon_p = CanonicalizeExprForIndexMatch(index_predicate);
  if (canon_p == nullptr) {
    return false;
  }

  return ConjunctsImplyExpr(canon_q, *canon_p, /*depth=*/0);
}

}  // namespace rocksql
