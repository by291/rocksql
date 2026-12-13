// =============================================================================
// optimizer/analysis/value_domain.cpp — Unified Constant-Interval & Contradiction Solver
// =============================================================================

#include "optimizer/analysis/value_domain.hpp"

#include <cmath>

#include "common/types/value_compare.hpp"

namespace rocksql::optimizer_detail {

bool IsFloatNanValue(const Value& v) noexcept {
  return !v.IsNull() && v.Type().id == TypeId::FLOAT8 &&
         std::isnan(v.GetFloat8());
}

bool IsOrderableDomainType(const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
      return true;
    default:
      return false;
  }
}

bool EvalNonNullComparison(BinaryOp op, const Value& a,
                           const Value& b) noexcept {
  const int cmp = CompareNonNullPgValues(a, b);

  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    default:
      return false;
  }
}

bool ValueDomain::TightenLower(const Value& v, bool inclusive,
                               bool pin_singleton) {
  bool tightened = false;

  if (!lower_.has_value()) {
    lower_ = ScalarBound{v, inclusive};
    tightened = true;
  } else {
    const int cmp = CompareNonNullPgValues(v, lower_->value);
    if (cmp > 0 || (cmp == 0 && !inclusive && lower_->inclusive)) {
      lower_ = ScalarBound{v, inclusive};
      tightened = true;
    }
  }

  RefreshState(pin_singleton);
  return tightened;
}

bool ValueDomain::TightenUpper(const Value& v, bool inclusive,
                               bool pin_singleton) {
  bool tightened = false;

  if (!upper_.has_value()) {
    upper_ = ScalarBound{v, inclusive};
    tightened = true;
  } else {
    const int cmp = CompareNonNullPgValues(v, upper_->value);
    if (cmp < 0 || (cmp == 0 && !inclusive && upper_->inclusive)) {
      upper_ = ScalarBound{v, inclusive};
      tightened = true;
    }
  }

  RefreshState(pin_singleton);
  return tightened;
}

bool ValueDomain::AddEqual(const Value& v, bool tighten_bounds) {
  bool newly_pinned = false;

  if (!eq_const_.has_value()) {
    eq_const_ = v;
    newly_pinned = true;
  } else if (CompareNonNullPgValues(*eq_const_, v) != 0) {
    // Two canonically unequal equalities on the same column are contradictory.
    contradicted_ = true;
  }

  if (tighten_bounds) {
    TightenLower(v, /*inclusive=*/true, /*pin_singleton=*/false);
    TightenUpper(v, /*inclusive=*/true, /*pin_singleton=*/false);
  } else {
    RefreshState(/*pin_singleton=*/false);
  }

  return newly_pinned;
}

void ValueDomain::AddNotEqual(const Value& v) {
  for (const Value& existing : neq_consts_) {
    if (CompareNonNullPgValues(existing, v) == 0) {
      return;
    }
  }

  neq_consts_.push_back(v);
  RefreshState(/*pin_singleton=*/false);
}

void ValueDomain::IntersectInSet(const std::vector<Value>& values) {
  if (!in_set_.has_value()) {
    in_set_ = values;
  } else {
    std::vector<Value> intersected;
    intersected.reserve(in_set_->size());

    for (const Value& existing : *in_set_) {
      for (const Value& incoming : values) {
        if (CompareNonNullPgValues(existing, incoming) == 0) {
          intersected.push_back(existing);
          break;
        }
      }
    }

    in_set_ = std::move(intersected);
  }

  RefreshState(/*pin_singleton=*/false);
}

void ValueDomain::MarkKnownNull() noexcept {
  is_known_null_ = true;
  if (is_known_not_null_) {
    contradicted_ = true;
  }
}

void ValueDomain::MarkKnownNotNull() noexcept {
  is_known_not_null_ = true;
  if (is_known_null_) {
    contradicted_ = true;
  }
}

void ValueDomain::MergeFrom(const ValueDomain& other, bool pin_singleton) {
  if (other.contradicted_) {
    contradicted_ = true;
  }
  if (other.is_known_null_) {
    MarkKnownNull();
  }
  if (other.is_known_not_null_) {
    MarkKnownNotNull();
  }
  if (other.eq_const_.has_value()) {
    AddEqual(*other.eq_const_, /*tighten_bounds=*/false);
  }
  for (const Value& neq : other.neq_consts_) {
    AddNotEqual(neq);
  }
  if (other.lower_.has_value()) {
    TightenLower(other.lower_->value, other.lower_->inclusive, pin_singleton);
  }
  if (other.upper_.has_value()) {
    TightenUpper(other.upper_->value, other.upper_->inclusive, pin_singleton);
  }
  if (other.in_set_.has_value()) {
    IntersectInSet(*other.in_set_);
  }

  RefreshState(pin_singleton);
}

void ValueDomain::RefreshState(bool pin_singleton) {
  if (is_known_null_ && is_known_not_null_) {
    contradicted_ = true;
  }

  if (lower_.has_value() && upper_.has_value()) {
    const int cmp = CompareNonNullPgValues(lower_->value, upper_->value);
    if (cmp > 0 || (cmp == 0 && (!lower_->inclusive || !upper_->inclusive))) {
      contradicted_ = true;
      return;
    }

    // Tight singleton `[C, C]` implies `col = C`: unconditionally verify that
    // `C` is not excluded by `neq_consts_` (even when `pin_singleton == false`
    // so `x >= 5 AND x <= 5 AND x <> 5` is always detected as contradicted!),
    // then pin `eq_const_` when requested.
    if (cmp == 0 && lower_->inclusive && upper_->inclusive) {
      if (!ValueSatisfiesBounds(lower_->value)) {
        contradicted_ = true;
        return;
      }
      if (pin_singleton) {
        if (!eq_const_.has_value()) {
          eq_const_ = lower_->value;
        } else if (CompareNonNullPgValues(*eq_const_, lower_->value) != 0) {
          contradicted_ = true;
        }
      }
    }
  }

  if (eq_const_.has_value() && !ValueSatisfiesBounds(*eq_const_)) {
    contradicted_ = true;
  }

  if (in_set_.has_value()) {
    bool any_viable = false;
    for (const Value& v : *in_set_) {
      if (ValueSatisfiesBounds(v)) {
        any_viable = true;
        break;
      }
    }
    if (!any_viable) {
      contradicted_ = true;
    }
  }
}

bool ValueDomain::IsContradicted() const noexcept {
  return contradicted_;
}

bool ValueDomain::ValueSatisfiesBounds(const Value& v) const noexcept {
  if (eq_const_.has_value() && CompareNonNullPgValues(v, *eq_const_) != 0) {
    return false;
  }

  for (const Value& neq : neq_consts_) {
    if (CompareNonNullPgValues(v, neq) == 0) {
      return false;
    }
  }

  if (lower_.has_value()) {
    const int cmp = CompareNonNullPgValues(v, lower_->value);
    if (cmp < 0 || (cmp == 0 && !lower_->inclusive)) {
      return false;
    }
  }

  if (upper_.has_value()) {
    const int cmp = CompareNonNullPgValues(v, upper_->value);
    if (cmp > 0 || (cmp == 0 && !upper_->inclusive)) {
      return false;
    }
  }

  return true;
}

bool ValueDomain::ValueSatisfies(const Value& v) const noexcept {
  if (contradicted_ || !ValueSatisfiesBounds(v)) {
    return false;
  }

  if (in_set_.has_value()) {
    for (const Value& candidate : *in_set_) {
      if (CompareNonNullPgValues(v, candidate) == 0) {
        return true;
      }
    }
    return false;
  }

  return true;
}

bool ValueDomain::ImpliesComparison(BinaryOp op,
                                    const Value& target) const noexcept {
  if (contradicted_) {
    return false;
  }

  if (eq_const_.has_value()) {
    return EvalNonNullComparison(op, *eq_const_, target);
  }

  if (in_set_.has_value()) {
    bool any_viable = false;
    for (const Value& v : *in_set_) {
      if (!ValueSatisfiesBounds(v)) {
        continue;
      }
      any_viable = true;
      if (!EvalNonNullComparison(op, v, target)) {
        return false;
      }
    }
    return any_viable;
  }

  switch (op) {
    case BinaryOp::EQ:
      return lower_.has_value() && upper_.has_value() && lower_->inclusive &&
             upper_->inclusive &&
             CompareNonNullPgValues(lower_->value, target) == 0 &&
             CompareNonNullPgValues(upper_->value, target) == 0;

    case BinaryOp::NEQ:
      return !ValueSatisfiesBounds(target);

    case BinaryOp::GT:
      if (lower_.has_value()) {
        const int cmp = CompareNonNullPgValues(lower_->value, target);
        return cmp > 0 || (cmp == 0 && !lower_->inclusive);
      }
      return false;

    case BinaryOp::GTE:
      return lower_.has_value() &&
             CompareNonNullPgValues(lower_->value, target) >= 0;

    case BinaryOp::LT:
      if (upper_.has_value()) {
        const int cmp = CompareNonNullPgValues(upper_->value, target);
        return cmp < 0 || (cmp == 0 && !upper_->inclusive);
      }
      return false;

    case BinaryOp::LTE:
      return upper_.has_value() &&
             CompareNonNullPgValues(upper_->value, target) <= 0;

    default:
      return false;
  }
}

bool ValueDomain::RefutesComparison(BinaryOp op,
                                    const Value& target) const noexcept {
  if (contradicted_) {
    return true;
  }

  if (eq_const_.has_value()) {
    return !EvalNonNullComparison(op, *eq_const_, target);
  }

  if (in_set_.has_value()) {
    for (const Value& v : *in_set_) {
      if (ValueSatisfiesBounds(v) && EvalNonNullComparison(op, v, target)) {
        return false;
      }
    }
    return true;
  }

  switch (op) {
    case BinaryOp::EQ:
      return !ValueSatisfiesBounds(target);

    case BinaryOp::NEQ:
      return lower_.has_value() && upper_.has_value() && lower_->inclusive &&
             upper_->inclusive &&
             CompareNonNullPgValues(lower_->value, target) == 0 &&
             CompareNonNullPgValues(upper_->value, target) == 0;

    case BinaryOp::GT:
      return upper_.has_value() &&
             CompareNonNullPgValues(upper_->value, target) <= 0;

    case BinaryOp::GTE:
      if (upper_.has_value()) {
        const int cmp = CompareNonNullPgValues(upper_->value, target);
        return cmp < 0 || (cmp == 0 && !upper_->inclusive);
      }
      return false;

    case BinaryOp::LT:
      return lower_.has_value() &&
             CompareNonNullPgValues(lower_->value, target) >= 0;

    case BinaryOp::LTE:
      if (lower_.has_value()) {
        const int cmp = CompareNonNullPgValues(lower_->value, target);
        return cmp > 0 || (cmp == 0 && !lower_->inclusive);
      }
      return false;

    default:
      return false;
  }
}

}  // namespace rocksql::optimizer_detail
