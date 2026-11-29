// =============================================================================
// execution/operators/hash_agg.cpp — Hash Grouping & Aggregation Breaker
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

constexpr std::array<UInt128, 39> BuildPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kPow10 = BuildPow10Table();

constexpr LogicalType NormalizeNumericSpec(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

constexpr void SplitSignedNumeric(Int128 val, bool* out_neg,
                                  UInt128* out_mag) noexcept {
  *out_neg = (val < 0);
  // Compute two's-complement magnitude in UInt128 to avoid UB on MIN_INT128.
  *out_mag = *out_neg ? (UInt128{0} - static_cast<UInt128>(val))
                      : static_cast<UInt128>(val);
}

constexpr Int128 JoinSignedNumeric(bool neg, UInt128 mag) noexcept {
  if (mag == 0) {
    return 0;
  }
  return neg ? -static_cast<Int128>(mag) : static_cast<Int128>(mag);
}

// Signed 256-bit magnitude addition (`acc += signed_val`) used by
// `AVG(NUMERIC)` so intermediate sums across large groups never overflow 128
// bits before dividing by `count`.
void AccumulateSigned256(bool val_neg, UInt128 val_mag, bool* acc_neg,
                         UInt128* acc_hi, UInt128* acc_lo) noexcept {
  if (val_mag == 0) {
    return;
  }

  if (*acc_hi == 0 && *acc_lo == 0) {
    *acc_neg = val_neg;
    *acc_hi = 0;
    *acc_lo = val_mag;
    return;
  }

  if (*acc_neg == val_neg) {
    const UInt128 new_lo = *acc_lo + val_mag;
    const UInt128 carry = (new_lo < *acc_lo) ? UInt128{1} : UInt128{0};
    *acc_lo = new_lo;
    *acc_hi += carry;
    return;
  }

  // Opposite signs: subtract the smaller 256-bit magnitude from the larger one.
  if (*acc_hi > 0 || *acc_lo >= val_mag) {
    const UInt128 borrow = (*acc_lo < val_mag) ? UInt128{1} : UInt128{0};
    *acc_lo -= val_mag;
    *acc_hi -= borrow;
  } else {
    *acc_lo = val_mag - *acc_lo;
    *acc_hi = 0;
    *acc_neg = val_neg;
  }

  if (*acc_hi == 0 && *acc_lo == 0) {
    *acc_neg = false;
  }
}

// Updates `acc` with one row's non-aggregate/aggregate argument value.
Status UpdateAccumulator(const HashAggSpec& spec, const Vector* arg_vec,
                         const Vector* delim_vec, size_t row_idx,
                         HashAggAccumulator* acc) {
  if (spec.func == AggFuncKind::COUNT_STAR) {
    ++acc->count;
    return Status::Ok();
  }

  if (arg_vec == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink: missing argument vector");
  }

  if (arg_vec->IsNull(row_idx)) {
    return Status::Ok();
  }

  switch (spec.func) {
    case AggFuncKind::COUNT_STAR:
      ++acc->count;
      return Status::Ok();

    case AggFuncKind::COUNT:
      ++acc->count;
      return Status::Ok();

    case AggFuncKind::SUM: {
      switch (spec.arg_type.id) {
        case TypeId::INT4:
        case TypeId::INT8: {
          const int64_t v =
              (spec.arg_type.id == TypeId::INT4)
                  ? static_cast<int64_t>(arg_vec->GetInt4(row_idx))
                  : arg_vec->GetInt8(row_idx);
          if (!acc->has_value) {
            acc->int_sum = v;
            acc->has_value = true;
          } else if (__builtin_add_overflow(acc->int_sum, v, &acc->int_sum)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          return Status::Ok();
        }

        case TypeId::FLOAT8: {
          const double v = arg_vec->GetFloat8(row_idx);
          if (!acc->has_value) {
            acc->float_sum = v;
            acc->has_value = true;
          } else {
            const double next = acc->float_sum + v;
            if (std::isfinite(acc->float_sum) && std::isfinite(v) &&
                !std::isfinite(next)) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "value out of range: overflow");
            }
            acc->float_sum = next;
          }
          return Status::Ok();
        }

        case TypeId::NUMERIC: {
          bool val_neg = false;
          UInt128 val_mag = 0;
          SplitSignedNumeric(arg_vec->GetNumeric(row_idx), &val_neg, &val_mag);
          if (!acc->has_value) {
            acc->num_neg = (val_mag != 0) && val_neg;
            acc->num_mag_lo = val_mag;
            acc->has_value = true;
          } else {
            // Both magnitudes are < 10^38 < 2^127, so unsigned addition
            // `< 2 * 10^38 < 2^128` never wraps before checking `10^38`.
            UInt128 dummy_hi = 0;
            AccumulateSigned256(val_neg, val_mag, &acc->num_neg, &dummy_hi,
                                &acc->num_mag_lo);
            if (dummy_hi != 0 ||
                acc->num_mag_lo >= kPow10[LogicalType::kMaxNumericPrecision]) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "numeric field overflow");
            }
          }
          return Status::Ok();
        }

        default:
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "SUM unsupported for type " + spec.arg_type.Name());
      }
    }

    case AggFuncKind::AVG: {
      ++acc->count;
      switch (spec.arg_type.id) {
        case TypeId::INT4:
        case TypeId::INT8: {
          const int64_t v =
              (spec.arg_type.id == TypeId::INT4)
                  ? static_cast<int64_t>(arg_vec->GetInt4(row_idx))
                  : arg_vec->GetInt8(row_idx);
          // Accumulate into Int128 (`max ~1.7e38`) so averaging large INT8
          // columns never overflows 64-bit integers.
          acc->int128_sum += static_cast<Int128>(v);
          return Status::Ok();
        }

        case TypeId::FLOAT8: {
          const double v = arg_vec->GetFloat8(row_idx);
          if (!acc->has_value) {
            acc->float_sum = v;
            acc->has_value = true;
          } else {
            const double next = acc->float_sum + v;
            if (std::isfinite(acc->float_sum) && std::isfinite(v) &&
                !std::isfinite(next)) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "value out of range: overflow");
            }
            acc->float_sum = next;
          }
          return Status::Ok();
        }

        case TypeId::NUMERIC: {
          bool val_neg = false;
          UInt128 val_mag = 0;
          SplitSignedNumeric(arg_vec->GetNumeric(row_idx), &val_neg, &val_mag);
          AccumulateSigned256(val_neg, val_mag, &acc->num_neg,
                              &acc->num_mag_hi, &acc->num_mag_lo);
          return Status::Ok();
        }

        default:
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "AVG unsupported for type " + spec.arg_type.Name());
      }
    }

    case AggFuncKind::MIN:
    case AggFuncKind::MAX: {
      Value v = arg_vec->GetValue(row_idx);
      if (!acc->min_max_val.has_value()) {
        acc->min_max_val = std::move(v);
        return Status::Ok();
      }
      const int cmp = CompareNonNullPgValues(v, *acc->min_max_val);
      if ((spec.func == AggFuncKind::MIN && cmp < 0) ||
          (spec.func == AggFuncKind::MAX && cmp > 0)) {
        acc->min_max_val = std::move(v);
      }
      return Status::Ok();
    }

    case AggFuncKind::STRING_AGG: {
      const std::string_view val = arg_vec->GetText(row_idx);
      if (!acc->has_value) {
        acc->str_acc.assign(val.data(), val.size());
        acc->has_value = true;
      } else {
        if (delim_vec != nullptr && !delim_vec->IsNull(row_idx)) {
          const std::string_view d = delim_vec->GetText(row_idx);
          acc->str_acc.append(d.data(), d.size());
        }
        acc->str_acc.append(val.data(), val.size());
      }
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown AggFuncKind");
}

// Finalizes exact fixed-point `AVG(NUMERIC(p, in_s))` into `NUMERIC(38, out_s)`
// (`out_s = max(6, in_s)`) using 256-bit division by `count` and half-away-
// from-zero rounding.
Result<Value> FinalizeNumericAvg(const HashAggAccumulator& acc,
                                 const HashAggSpec& spec) {
  const LogicalType in_type = NormalizeNumericSpec(spec.arg_type);
  const LogicalType out_type = NormalizeNumericSpec(spec.return_type);
  if (out_type.scale < in_type.scale) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAgg: invalid NUMERIC AVG target scale");
  }

  const uint64_t divisor = static_cast<uint64_t>(acc.count);
  const UInt128 div128 = static_cast<UInt128>(divisor);
  const UInt128 limit = kPow10[out_type.precision];
  const UInt128 pre_mul_limit = kPow10[out_type.precision - 1];

  // Divide 256-bit `(num_mag_hi, num_mag_lo)` by 64-bit `divisor`. Because
  // `rem < divisor <= INT64_MAX < 2^63`, combining `rem` with each 64-bit limb
  // stays strictly below `2^127`, fitting cleanly in `UInt128`.
  const UInt128 q_hi = acc.num_mag_hi / div128;
  if (q_hi != 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }
  uint64_t rem = static_cast<uint64_t>(acc.num_mag_hi % div128);

  const UInt128 mid_num =
      (static_cast<UInt128>(rem) << 64) | (acc.num_mag_lo >> 64);
  const UInt128 q1 = mid_num / div128;
  rem = static_cast<uint64_t>(mid_num % div128);

  const UInt128 low_num =
      (static_cast<UInt128>(rem) << 64) | static_cast<uint64_t>(acc.num_mag_lo);
  const UInt128 q0 = low_num / div128;
  rem = static_cast<uint64_t>(low_num % div128);

  if ((q1 >> 64) != 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  UInt128 q = (q1 << 64) | q0;
  if (q >= limit) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  // Shift decimal scale from `in_type.scale` up to `out_type.scale`. Because
  // `rem < divisor < 2^63`, `10 * rem < 2^67` fits natively inside `UInt128`.
  const uint32_t shift =
      static_cast<uint32_t>(out_type.scale - in_type.scale);
  for (uint32_t step = 0; step < shift; ++step) {
    if (q >= pre_mul_limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    const UInt128 ten_rem = static_cast<UInt128>(rem) * UInt128{10};
    const UInt128 digit = ten_rem / div128;
    rem = static_cast<uint64_t>(ten_rem % div128);
    q = q * UInt128{10} + digit;
  }

  if (q >= limit) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  // Round half away from zero (`2 * rem >= divisor`).
  if (static_cast<UInt128>(rem) * UInt128{2} >= div128) {
    q += UInt128{1};
    if (q >= limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
  }

  return Value::MakeNumeric(JoinSignedNumeric(acc.num_neg, q),
                            out_type.precision, out_type.scale);
}

Result<Value> FinalizeAccumulator(const HashAggSpec& spec,
                                  const HashAggAccumulator& acc) {
  switch (spec.func) {
    case AggFuncKind::COUNT_STAR:
    case AggFuncKind::COUNT:
      return Value::MakeInt8(acc.count);

    case AggFuncKind::SUM: {
      if (!acc.has_value) {
        return Value::Null(spec.return_type);
      }
      if (spec.return_type.id == TypeId::INT8) {
        return Value::MakeInt8(acc.int_sum);
      }
      if (spec.return_type.id == TypeId::FLOAT8) {
        return Value::MakeFloat8(acc.float_sum);
      }
      if (spec.return_type.id == TypeId::NUMERIC) {
        const LogicalType out_type = NormalizeNumericSpec(spec.return_type);
        return Value::MakeNumeric(
            JoinSignedNumeric(acc.num_neg, acc.num_mag_lo),
            out_type.precision, out_type.scale);
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAgg: unexpected SUM return type");
    }

    case AggFuncKind::AVG: {
      if (acc.count == 0) {
        return Value::Null(spec.return_type);
      }
      if (spec.arg_type.id == TypeId::INT4 ||
          spec.arg_type.id == TypeId::INT8) {
        return Value::MakeFloat8(static_cast<double>(acc.int128_sum) /
                                 static_cast<double>(acc.count));
      }
      if (spec.arg_type.id == TypeId::FLOAT8) {
        return Value::MakeFloat8(acc.float_sum /
                                 static_cast<double>(acc.count));
      }
      if (spec.arg_type.id == TypeId::NUMERIC) {
        return FinalizeNumericAvg(acc, spec);
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAgg: unexpected AVG argument type");
    }

    case AggFuncKind::MIN:
    case AggFuncKind::MAX:
      if (!acc.min_max_val.has_value()) {
        return Value::Null(spec.return_type);
      }
      return *acc.min_max_val;

    case AggFuncKind::STRING_AGG:
      if (!acc.has_value) {
        return Value::Null(spec.return_type);
      }
      return Value::MakeText(acc.str_acc);
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown AggFuncKind");
}

}  // namespace

// -----------------------------------------------------------------------------
// HashAggSink
// -----------------------------------------------------------------------------

HashAggSink::HashAggSink(std::shared_ptr<HashAggState> state,
                         std::vector<std::unique_ptr<BoundExpr>> group_by,
                         std::vector<std::unique_ptr<BoundAggExpr>> aggregates,
                         const ExecContext* exec_ctx)
    : state_(std::move(state)),
      group_by_(std::move(group_by)),
      aggregates_(std::move(aggregates)),
      exec_ctx_(exec_ctx) {
  if (state_ != nullptr) {
    state_->num_group_cols = group_by_.size();
    state_->agg_specs.reserve(aggregates_.size());
    for (const auto& agg : aggregates_) {
      if (agg == nullptr) {
        state_->agg_specs.push_back(HashAggSpec{});
        continue;
      }
      LogicalType arg_t =
          (agg->arg != nullptr) ? agg->arg->return_type : LogicalType{TypeId::INVALID};
      state_->agg_specs.push_back(
          HashAggSpec{agg->func, arg_t, agg->return_type});
    }
  }
}

Result<SinkResult> HashAggSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume called with null state");
  }

  if (state_->output_types.size() !=
      group_by_.size() + aggregates_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume: schema arity mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  // 1. Evaluate all GROUP BY key expressions over the incoming batch.
  std::vector<Vector> gb_vecs;
  gb_vecs.reserve(group_by_.size());
  for (const auto& gb : group_by_) {
    if (gb == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggSink encountered null group_by expression");
    }
    gb_vecs.emplace_back(gb->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*gb, chunk, &gb_vecs.back(),
                                                 exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  // 2. Evaluate each aggregate argument expression (plus optional STRING_AGG
  //    delimiter expressions).
  std::vector<std::optional<Vector>> arg_vecs(aggregates_.size());
  std::vector<std::optional<Vector>> delim_vecs(aggregates_.size());
  for (size_t j = 0; j < aggregates_.size(); ++j) {
    const auto& agg = aggregates_[j];
    if (agg == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggSink encountered null aggregate expr");
    }
    if (agg->func == AggFuncKind::COUNT_STAR) {
      continue;
    }
    if (agg->arg == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggSink: aggregate missing argument expr");
    }
    arg_vecs[j].emplace(agg->arg->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*agg->arg, chunk, &*arg_vecs[j],
                                                 exec_ctx_);
        !st.ok()) {
      return st;
    }
    if (agg->func == AggFuncKind::STRING_AGG && agg->delim != nullptr) {
      delim_vecs[j].emplace(agg->delim->return_type, row_count);
      if (Status st = ExpressionExecutor::Evaluate(*agg->delim, chunk,
                                                   &*delim_vecs[j], exec_ctx_);
          !st.ok()) {
        return st;
      }
    }
  }

  // 3. Group rows by canonicalized PostgreSQL composite key (`NULL == NULL`,
  //    `-0.0 == +0.0`, `NaN == NaN`) and update per-group accumulators.
  std::string key_buf;
  const size_t g = group_by_.size();
  const size_t a = aggregates_.size();

  for (size_t r = 0; r < row_count; ++r) {
    EncodeVectorTupleKey(gb_vecs, r, &key_buf);

    size_t group_idx = 0;
    auto it = state_->group_index.find(key_buf);
    if (it != state_->group_index.end()) {
      group_idx = it->second;
    } else {
      HashAggGroupState new_group;
      new_group.group_values.reserve(g);
      for (size_t i = 0; i < g; ++i) {
        Value v = gb_vecs[i].GetValue(r);
        if (v.IsNull() && v.Type().id == TypeId::SQL_NULL) {
          v = Value::Null(state_->output_types[i]);
        }
        new_group.group_values.push_back(std::move(v));
      }
      new_group.aggs.resize(a);

      group_idx = state_->groups.size();
      state_->groups.push_back(std::move(new_group));
      state_->group_index.emplace(key_buf, group_idx);
    }

    HashAggGroupState& grp = state_->groups[group_idx];
    for (size_t j = 0; j < a; ++j) {
      const Vector* arg_ptr = arg_vecs[j].has_value() ? &*arg_vecs[j] : nullptr;
      const Vector* delim_ptr =
          delim_vecs[j].has_value() ? &*delim_vecs[j] : nullptr;
      if (Status st = UpdateAccumulator(state_->agg_specs[j], arg_ptr,
                                        delim_ptr, r, &grp.aggs[j]);
          !st.ok()) {
        return st;
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashAggSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize called with null state");
  }

  if (state_->finalized) {
    return Status::Ok();
  }

  if (state_->output_types.size() !=
      state_->num_group_cols + state_->agg_specs.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize: schema arity mismatch");
  }

  // Empty-table SQL semantics (Review Focus #3):
  //   - Ungrouped global aggregate (`GROUP BY` absent) with 0 input rows MUST
  //     synthesize 1 default group emitting `(0, NULL, NULL, ...)`.
  //   - Grouped aggregate (`GROUP BY` present) with 0 input rows emits 0 rows.
  if (state_->num_group_cols == 0 && state_->groups.empty()) {
    HashAggGroupState global_empty;
    global_empty.aggs.resize(state_->agg_specs.size());
    state_->groups.push_back(std::move(global_empty));
  }

  const size_t g = state_->num_group_cols;
  const size_t a = state_->agg_specs.size();

  state_->result_rows.reserve(state_->groups.size());
  for (HashAggGroupState& grp : state_->groups) {
    std::vector<Value> row;
    row.reserve(g + a);
    for (size_t i = 0; i < g; ++i) {
      row.push_back(std::move(grp.group_values[i]));
    }
    for (size_t j = 0; j < a; ++j) {
      auto val_res = FinalizeAccumulator(state_->agg_specs[j], grp.aggs[j]);
      if (!val_res.ok()) {
        return val_res.status();
      }
      row.push_back(std::move(val_res).value());
    }
    state_->result_rows.push_back(std::move(row));
  }

  // Free hash table and per-group accumulator storage before downstream starts.
  std::unordered_map<std::string, size_t>{}.swap(state_->group_index);
  std::vector<HashAggGroupState>{}.swap(state_->groups);
  state_->finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// HashAggSource
// -----------------------------------------------------------------------------

HashAggSource::HashAggSource(std::shared_ptr<HashAggState> state,
                             std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> HashAggSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSource::GetData called with unfinalized state");
  }
  return EmitMaterializedRows(state_->result_rows, output_types_.size(),
                              &cursor_, chunk);
}

}  // namespace rocksql
