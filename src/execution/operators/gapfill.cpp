// =============================================================================
// execution/operators/gapfill.cpp — O(1)-RAM Streaming PhysicalGapfillOperator
// =============================================================================

#include "execution/operators/gapfill.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "common/types/value_compare.hpp"

namespace rocksql {
namespace {

constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();

// Normalizes unparameterized `NUMERIC(0, 0)` before calling `Value::MakeNumeric`
// so Debug `precision >= 1` assertions always hold.
LogicalType NormalizeNumeric(const LogicalType& t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

Value ReadVectorValueSafe(const Vector& vec, size_t row_idx) {
  if (vec.IsNull(row_idx)) {
    return Value::Null(vec.type());
  }
  if (vec.type().id == TypeId::NUMERIC && vec.type().precision == 0) {
    const LogicalType nt = NormalizeNumeric(vec.type());
    return Value::MakeNumeric(vec.GetNumeric(row_idx), nt.precision, nt.scale);
  }
  return vec.GetValue(row_idx);
}

int64_t ReadRawBucketKey(const Vector& vec, size_t row_idx) noexcept {
  switch (vec.type().id) {
    case TypeId::INT8:
      return vec.GetInt8(row_idx);
    case TypeId::TIMESTAMP:
      return vec.GetTimestamp(row_idx);
    case TypeId::TIMESTAMPTZ:
      return vec.GetTimestampTz(row_idx);
    default:
      return 0;
  }
}

void WriteBucketKey(Vector* vec, size_t row_idx, int64_t raw_val) {
  switch (vec->type().id) {
    case TypeId::INT8:
      vec->SetInt8(row_idx, raw_val);
      return;
    case TypeId::TIMESTAMP:
      vec->SetTimestamp(row_idx, raw_val);
      return;
    case TypeId::TIMESTAMPTZ:
      vec->SetTimestampTz(row_idx, raw_val);
      return;
    default:
      vec->SetNull(row_idx);
      return;
  }
}

bool SqlGroupKeysEqual(const std::vector<Value>& a,
                       const std::vector<Value>& b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].IsNull() && b[i].IsNull()) {
      continue;
    }
    if (a[i].IsNull() != b[i].IsNull()) {
      return false;
    }
    if (CompareNonNullPgValues(a[i], b[i]) != 0) {
      return false;
    }
  }
  return true;
}

// Extracts a finite IEEE-754 `double` from a non-NULL numeric SQL `Value` for
// linear interpolation.
Result<double> NumericValueToDouble(const Value& v) {
  switch (v.Type().id) {
    case TypeId::INT4:
      return static_cast<double>(v.GetInt4());
    case TypeId::INT8:
      return static_cast<double>(v.GetInt8());
    case TypeId::FLOAT8:
      return v.GetFloat8();
    case TypeId::NUMERIC:
      return scalar_cast::NumericToFloat8(v.GetNumeric(), v.Type().scale);
    default:
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "interpolate: unsupported numeric type {}",
                            v.Type().Name());
  }
}

// Converts an interpolated `double` back into the fill column's exact SQL type.
Result<Value> DoubleToNumericValue(double d, const LogicalType& target) {
  if (!std::isfinite(d)) {
    if (target.id == TypeId::FLOAT8) {
      return Value::MakeFloat8(d);
    }
    return Value::Null(target);
  }

  switch (target.id) {
    case TypeId::FLOAT8:
      return Value::MakeFloat8(d);

    case TypeId::INT4: {
      const double r = std::round(d);
      const double lo =
          static_cast<double>(std::numeric_limits<int32_t>::min());
      const double hi =
          static_cast<double>(std::numeric_limits<int32_t>::max());
      const double clamped = std::clamp(r, lo, hi);
      return Value::MakeInt4(static_cast<int32_t>(clamped));
    }

    case TypeId::INT8: {
      const double r = std::round(d);
      if (r <= static_cast<double>(kI64Min)) {
        return Value::MakeInt8(kI64Min);
      }
      // `double(INT64_MAX)` rounds up to `2^63`, which overflows `int64_t`
      // conversion under UBSan; guard strictly below `9223372036854775808.0`.
      if (r >= 9223372036854775808.0) {
        return Value::MakeInt8(kI64Max);
      }
      return Value::MakeInt8(static_cast<int64_t>(r));
    }

    case TypeId::NUMERIC: {
      const LogicalType nt = NormalizeNumeric(target);
      auto raw_res = scalar_cast::Float8ToNumericRaw(d, nt);
      if (!raw_res.ok()) {
        return raw_res.status();
      }
      return Value::MakeNumeric(raw_res.value(), nt.precision, nt.scale);
    }

    default:
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "interpolate: unexpected target type {}",
                            target.Name());
  }
}

size_t EstimateValueBytes(const Value& v) noexcept {
  if (v.IsNull()) {
    return 0u;
  }
  switch (v.Type().id) {
    case TypeId::TEXT:
      return v.GetText().size();
    case TypeId::BYTEA:
      return v.GetBytea().size();
    case TypeId::JSONB:
      return v.GetJsonb().size();
    case TypeId::JSONPATH:
      return v.GetJsonpath().size();
    case TypeId::VECTOR:
      return v.GetVectorBytes().size();
    case TypeId::GEOMETRY:
      return v.GetGeometryBytes().size();
    case TypeId::ARRAY: {
      size_t total = 0u;
      for (const Value& elem : v.GetArray()) {
        total += sizeof(Value) + EstimateValueBytes(elem);
      }
      return total;
    }
    case TypeId::STRUCT: {
      size_t total = 0u;
      for (const Value& field : v.GetStruct()) {
        total += sizeof(Value) + EstimateValueBytes(field);
      }
      return total;
    }
    default:
      return 0u;
  }
}

size_t EstimateRowBytes(const std::vector<Value>& passthrough,
                        const std::vector<Value>& fills) noexcept {
  size_t bytes =
      sizeof(Value) * (passthrough.size() + fills.size()) + 128u;
  for (const Value& v : passthrough) {
    bytes += EstimateValueBytes(v);
  }
  for (const Value& v : fills) {
    bytes += EstimateValueBytes(v);
  }
  return bytes;
}

Result<Value> EvalScalarGridExpr(const PhysicalExpr& expr,
                                 const ExecContext* exec_ctx) {
  DataChunk one_row;
  one_row.SetCardinality(1);
  Vector out(expr.return_type, 1);
  if (Status st = ExpressionExecutor::Evaluate(expr, one_row, &out, exec_ctx);
      !st.ok()) {
    return st;
  }
  return ReadVectorValueSafe(out, 0);
}

}  // namespace

PhysicalGapfillOperator::PhysicalGapfillOperator(
    uint32_t bucket_col_idx, std::vector<uint32_t> group_key_col_indices,
    std::unique_ptr<PhysicalExpr> width_expr,
    std::unique_ptr<PhysicalExpr> start_expr,
    std::unique_ptr<PhysicalExpr> finish_expr,
    std::unique_ptr<PhysicalExpr> origin_expr,
    std::unique_ptr<PhysicalExpr> offset_expr,
    std::unique_ptr<PhysicalExpr> timezone_expr, bool start_exclusive,
    bool finish_inclusive, std::vector<PhysicalGapfillFillSpec> fill_specs,
    std::vector<LogicalType> child_types, std::vector<LogicalType> out_types,
    const ExecContext* exec_ctx)
    : bucket_col_idx_(bucket_col_idx),
      group_key_col_indices_(std::move(group_key_col_indices)),
      col_to_group_key_pos_(child_types.size(), -1),
      width_expr_(std::move(width_expr)),
      start_expr_(std::move(start_expr)),
      finish_expr_(std::move(finish_expr)),
      origin_expr_(std::move(origin_expr)),
      offset_expr_(std::move(offset_expr)),
      timezone_expr_(std::move(timezone_expr)),
      start_exclusive_(start_exclusive),
      finish_inclusive_(finish_inclusive),
      fill_specs_(std::move(fill_specs)),
      child_types_(std::move(child_types)),
      out_types_(std::move(out_types)),
      exec_ctx_(exec_ctx),
      mem_pool_(MakeOperatorPool(exec_ctx, /*is_spillable=*/false)) {
  for (size_t i = 0; i < group_key_col_indices_.size(); ++i) {
    if (group_key_col_indices_[i] < col_to_group_key_pos_.size()) {
      col_to_group_key_pos_[group_key_col_indices_[i]] =
          static_cast<int32_t>(i);
    }
  }

  fill_executors_.reserve(fill_specs_.size());
  eval_fill_vecs_.reserve(fill_specs_.size());
  locf_vals_.resize(fill_specs_.size());
  interp_states_.resize(fill_specs_.size());

  for (size_t i = 0; i < fill_specs_.size(); ++i) {
    if (fill_specs_[i].func_kind == PhysicalGapfillFuncKind::INTERPOLATE) {
      has_interpolate_ = true;
    }
    fill_executors_.emplace_back(*fill_specs_[i].input_expr, exec_ctx_);
    eval_fill_vecs_.emplace_back(fill_specs_[i].return_type,
                                 kStandardVectorSize);
    locf_vals_[i] = Value::Null(fill_specs_[i].return_type);
  }
}

PhysicalGapfillOperator::~PhysicalGapfillOperator() {
  ClearPendingObserved();
}

void PhysicalGapfillOperator::Close() noexcept {
  ClearPendingObserved();
}

void PhysicalGapfillOperator::ClearPendingObserved() noexcept {
  pending_observed_.clear();
  if (pending_tracked_bytes_ > 0) {
    mem_pool_.Release(pending_tracked_bytes_);
    pending_tracked_bytes_ = 0;
  }
}

void PhysicalGapfillOperator::ResetGroupState() {
  ClearPendingObserved();
  next_bucket_idx_ = start_bucket_idx_;
  for (size_t i = 0; i < fill_specs_.size(); ++i) {
    locf_vals_[i] = Value::Null(fill_specs_[i].return_type);
    interp_states_[i] = InterpAnchorState{};
  }
}

Status PhysicalGapfillOperator::EnsureInitialized() {
  if (initialized_) {
    return Status::Ok();
  }
  initialized_ = true;

  if (bucket_col_idx_ >= child_types_.size() || width_expr_ == nullptr ||
      start_expr_ == nullptr || finish_expr_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalGapfillOperator missing required grid spec");
  }

  const TypeId b_tid = child_types_[bucket_col_idx_].id;
  is_int_domain_ = (b_tid == TypeId::INT8);
  is_tz_domain_ = (b_tid == TypeId::TIMESTAMPTZ);
  if (!is_int_domain_ && b_tid != TypeId::TIMESTAMP && !is_tz_domain_) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PhysicalGapfillOperator unsupported bucket type {}",
                          child_types_[bucket_col_idx_].Name());
  }

  auto width_res = EvalScalarGridExpr(*width_expr_, exec_ctx_);
  if (!width_res.ok()) {
    return width_res.status();
  }
  auto start_res = EvalScalarGridExpr(*start_expr_, exec_ctx_);
  if (!start_res.ok()) {
    return start_res.status();
  }
  auto finish_res = EvalScalarGridExpr(*finish_expr_, exec_ctx_);
  if (!finish_res.ok()) {
    return finish_res.status();
  }

  if (width_res.value().IsNull() || start_res.value().IsNull() ||
      finish_res.value().IsNull()) {
    grid_empty_ = true;
    return Status::Ok();
  }

  if (is_int_domain_) {
    int_stride_ = width_res.value().GetInt8();
    if (int_stride_ <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }

    if (offset_expr_ != nullptr) {
      auto off_res = EvalScalarGridExpr(*offset_expr_, exec_ctx_);
      if (!off_res.ok()) {
        return off_res.status();
      }
      if (off_res.value().IsNull()) {
        grid_empty_ = true;
        return Status::Ok();
      }
      int_offset_ = off_res.value().GetInt8();
    }

    int64_t start_raw = start_res.value().GetInt8();
    const int64_t finish_raw = finish_res.value().GetInt8();
    if (start_exclusive_) {
      if (start_raw == kI64Max) {
        grid_empty_ = true;
        return Status::Ok();
      }
      ++start_raw;
    }

    if (finish_inclusive_ ? (start_raw > finish_raw)
                          : (start_raw >= finish_raw)) {
      grid_empty_ = true;
      return Status::Ok();
    }

    auto start_pos =
        time_bucket_math::LocateIntBucket(start_raw, int_stride_, int_offset_);
    if (!start_pos.ok()) {
      return start_pos.status();
    }
    auto fin_pos =
        time_bucket_math::LocateIntBucket(finish_raw, int_stride_, int_offset_);
    if (!fin_pos.ok()) {
      return fin_pos.status();
    }

    start_bucket_idx_ = start_pos.value().bucket_index;
    if (finish_inclusive_ || fin_pos.value().bucket_start < finish_raw) {
      if (fin_pos.value().bucket_index == kI64Max) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "time_bucket_gapfill range overflow");
      }
      end_bucket_idx_ = fin_pos.value().bucket_index + 1;
    } else {
      end_bucket_idx_ = fin_pos.value().bucket_index;
    }
  } else {
    const bool has_tz = (timezone_expr_ != nullptr);
    if (has_tz) {
      auto tz_val_res = EvalScalarGridExpr(*timezone_expr_, exec_ctx_);
      if (!tz_val_res.ok()) {
        return tz_val_res.status();
      }
      if (tz_val_res.value().IsNull()) {
        grid_empty_ = true;
        return Status::Ok();
      }
      auto resolved_tz = ResolveTimeZone(tz_val_res.value().GetText());
      if (!resolved_tz.ok()) {
        return resolved_tz.status();
      }
      tz_holder_ = std::move(resolved_tz).value();
    }

    auto stride_res = time_bucket_math::ValidateBucketInterval(
        width_res.value().GetInterval(), /*allow_months=*/true, has_tz);
    if (!stride_res.ok()) {
      return stride_res.status();
    }

    grid_ = time_bucket_math::BucketGridSpec{
        .stride = stride_res.value(),
        .origin_usecs =
            time_bucket_math::DefaultBucketOrigin(stride_res.value()),
        .offset_usecs = 0,
        .tz = tz_holder_.get(),
    };

    if (origin_expr_ != nullptr) {
      auto orig_res = EvalScalarGridExpr(*origin_expr_, exec_ctx_);
      if (!orig_res.ok()) {
        return orig_res.status();
      }
      if (orig_res.value().IsNull()) {
        grid_empty_ = true;
        return Status::Ok();
      }
      grid_.origin_usecs = is_tz_domain_ ? orig_res.value().GetTimestampTz()
                                         : orig_res.value().GetTimestamp();
    }

    if (offset_expr_ != nullptr) {
      auto off_res = EvalScalarGridExpr(*offset_expr_, exec_ctx_);
      if (!off_res.ok()) {
        return off_res.status();
      }
      if (off_res.value().IsNull()) {
        grid_empty_ = true;
        return Status::Ok();
      }
      auto off_usecs =
          time_bucket_math::ValidateBucketOffset(off_res.value().GetInterval());
      if (!off_usecs.ok()) {
        return off_usecs.status();
      }
      grid_.offset_usecs = off_usecs.value();
    }

    int64_t start_raw = is_tz_domain_ ? start_res.value().GetTimestampTz()
                                      : start_res.value().GetTimestamp();
    const int64_t finish_raw = is_tz_domain_
                                   ? finish_res.value().GetTimestampTz()
                                   : finish_res.value().GetTimestamp();
    if (start_exclusive_) {
      if (start_raw == kI64Max) {
        grid_empty_ = true;
        return Status::Ok();
      }
      ++start_raw;
    }

    if (finish_inclusive_ ? (start_raw > finish_raw)
                          : (start_raw >= finish_raw)) {
      grid_empty_ = true;
      return Status::Ok();
    }

    auto start_pos = time_bucket_math::LocateBucket(start_raw, grid_);
    if (!start_pos.ok()) {
      return start_pos.status();
    }
    auto fin_pos = time_bucket_math::LocateBucket(finish_raw, grid_);
    if (!fin_pos.ok()) {
      return fin_pos.status();
    }

    start_bucket_idx_ = start_pos.value().bucket_index;
    if (finish_inclusive_ || fin_pos.value().bucket_start < finish_raw) {
      if (fin_pos.value().bucket_index == kI64Max) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "time_bucket_gapfill range overflow");
      }
      end_bucket_idx_ = fin_pos.value().bucket_index + 1;
    } else {
      end_bucket_idx_ = fin_pos.value().bucket_index;
    }
  }

  if (end_bucket_idx_ <= start_bucket_idx_) {
    grid_empty_ = true;
    return Status::Ok();
  }

  const Int128 total_buckets = static_cast<Int128>(end_bucket_idx_) -
                               static_cast<Int128>(start_bucket_idx_);
  const uint64_t limit = (exec_ctx_ != nullptr)
                             ? exec_ctx_->config.max_gapfill_buckets
                             : kDefaultMaxGapfillBuckets;
  if (total_buckets > static_cast<Int128>(limit)) {
    return Status::Errorf(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "time_bucket_gapfill exceeds rocksql.max_gapfill_buckets ({})", limit);
  }

  return Status::Ok();
}

Result<time_bucket_math::BucketPosition>
PhysicalGapfillOperator::LocateGridBucket(int64_t raw_val) const {
  if (is_int_domain_) {
    return time_bucket_math::LocateIntBucket(raw_val, int_stride_, int_offset_);
  }
  return time_bucket_math::LocateBucket(raw_val, grid_);
}

Result<int64_t> PhysicalGapfillOperator::GridBucketStart(
    int64_t bucket_idx) const {
  if (is_int_domain_) {
    return time_bucket_math::IntBucketStartAtIndex(bucket_idx, int_stride_,
                                                   int_offset_);
  }
  return time_bucket_math::BucketStartAtIndex(bucket_idx, grid_);
}

void PhysicalGapfillOperator::RefreshInterpNextAnchor(
    size_t fill_idx) noexcept {
  InterpAnchorState& st = interp_states_[fill_idx];
  st.has_next = false;

  for (const ObservedRow& row : pending_observed_) {
    if (fill_idx < row.fill_input_vals.size() &&
        !row.fill_input_vals[fill_idx].IsNull()) {
      auto d_res = NumericValueToDouble(row.fill_input_vals[fill_idx]);
      if (d_res.ok() && std::isfinite(d_res.value())) {
        st.has_next = true;
        st.next_t = row.bucket_val;
        st.next_v = d_res.value();
        return;
      }
    }
  }
}

bool PhysicalGapfillOperator::CanEmitInterpolated(
    bool group_closed) const noexcept {
  if (next_bucket_idx_ >= end_bucket_idx_) {
    return false;
  }
  if (group_closed) {
    return true;
  }
  if (pending_observed_.empty()) {
    return false;
  }

  for (size_t f = 0; f < fill_specs_.size(); ++f) {
    if (fill_specs_[f].func_kind != PhysicalGapfillFuncKind::INTERPOLATE) {
      continue;
    }
    // If we have seen a left anchor (`has_prev == true`) and do not yet have a
    // right anchor (`!has_next`), we must wait for more observed rows in this
    // group before emitting bucket `next_bucket_idx_`.
    if (interp_states_[f].has_prev && !interp_states_[f].has_next) {
      return false;
    }
  }
  return true;
}

Status PhysicalGapfillOperator::EmitSyntheticBucketRow(
    DataChunk* output, size_t out_row_idx, int64_t bucket_val) const {
  const size_t n_pass = child_types_.size();
  for (size_t c = 0; c < n_pass; ++c) {
    if (c == bucket_col_idx_) {
      WriteBucketKey(&output->data(c), out_row_idx, bucket_val);
    } else if (col_to_group_key_pos_[c] >= 0) {
      output->data(c).SetValue(
          out_row_idx,
          cur_group_keys_[static_cast<size_t>(col_to_group_key_pos_[c])]);
    } else {
      // Synthetic missing buckets emit SQL NULL for every non-key passthrough
      // column (including raw aggregates like `COUNT(*)`).
      output->data(c).SetNull(out_row_idx);
    }
  }

  for (size_t f = 0; f < fill_specs_.size(); ++f) {
    Vector& dst = output->data(n_pass + f);
    if (fill_specs_[f].func_kind == PhysicalGapfillFuncKind::LOCF) {
      dst.SetValue(out_row_idx, locf_vals_[f]);
    } else {
      const InterpAnchorState& st = interp_states_[f];
      if (st.has_prev && st.has_next && st.next_t > st.prev_t) {
        const double ratio =
            static_cast<double>(static_cast<Int128>(bucket_val) -
                                static_cast<Int128>(st.prev_t)) /
            static_cast<double>(static_cast<Int128>(st.next_t) -
                                static_cast<Int128>(st.prev_t));
        const double interp_v = st.prev_v + (st.next_v - st.prev_v) * ratio;
        auto val_res =
            DoubleToNumericValue(interp_v, fill_specs_[f].return_type);
        if (!val_res.ok()) {
          return val_res.status();
        }
        dst.SetValue(out_row_idx, val_res.value());
      } else {
        dst.SetNull(out_row_idx);
      }
    }
  }

  return Status::Ok();
}

Status PhysicalGapfillOperator::EmitObservedFastPathRow(const DataChunk& input,
                                                        size_t in_row,
                                                        DataChunk* output,
                                                        size_t out_row_idx) {
  const size_t n_pass = child_types_.size();
  for (size_t c = 0; c < n_pass; ++c) {
    output->data(c).SetValue(out_row_idx,
                             ReadVectorValueSafe(input.data(c), in_row));
  }

  for (size_t f = 0; f < fill_specs_.size(); ++f) {
    Vector& dst = output->data(n_pass + f);
    Value v = ReadVectorValueSafe(eval_fill_vecs_[f], in_row);
    if (!v.IsNull()) {
      locf_vals_[f] = v;
      dst.SetValue(out_row_idx, v);
    } else if (fill_specs_[f].treat_null_as_missing) {
      dst.SetValue(out_row_idx, locf_vals_[f]);
    } else {
      locf_vals_[f] = Value::Null(fill_specs_[f].return_type);
      dst.SetNull(out_row_idx);
    }
  }
  return Status::Ok();
}

Status PhysicalGapfillOperator::EmitObservedInterpolatedRow(
    const ObservedRow& row, DataChunk* output, size_t out_row_idx) {
  const size_t n_pass = child_types_.size();
  for (size_t c = 0; c < n_pass; ++c) {
    output->data(c).SetValue(out_row_idx, row.passthrough_vals[c]);
  }

  for (size_t f = 0; f < fill_specs_.size(); ++f) {
    Vector& dst = output->data(n_pass + f);
    const Value& v = row.fill_input_vals[f];
    if (fill_specs_[f].func_kind == PhysicalGapfillFuncKind::LOCF) {
      if (!v.IsNull()) {
        locf_vals_[f] = v;
        dst.SetValue(out_row_idx, v);
      } else if (fill_specs_[f].treat_null_as_missing) {
        dst.SetValue(out_row_idx, locf_vals_[f]);
      } else {
        locf_vals_[f] = Value::Null(fill_specs_[f].return_type);
        dst.SetNull(out_row_idx);
      }
    } else {
      if (!v.IsNull()) {
        dst.SetValue(out_row_idx, v);
        auto d_res = NumericValueToDouble(v);
        if (d_res.ok() && std::isfinite(d_res.value())) {
          interp_states_[f].has_prev = true;
          interp_states_[f].prev_t = row.bucket_val;
          interp_states_[f].prev_v = d_res.value();
        }
      } else {
        // Observed row whose interpolated column evaluated to NULL: interpolate
        // smoothly between `prev` and `next` if both anchors exist!
        const InterpAnchorState& st = interp_states_[f];
        if (st.has_prev && st.has_next && st.next_t > st.prev_t) {
          const double ratio =
              static_cast<double>(static_cast<Int128>(row.bucket_val) -
                                  static_cast<Int128>(st.prev_t)) /
              static_cast<double>(static_cast<Int128>(st.next_t) -
                                  static_cast<Int128>(st.prev_t));
          const double interp_v = st.prev_v + (st.next_v - st.prev_v) * ratio;
          auto val_res =
              DoubleToNumericValue(interp_v, fill_specs_[f].return_type);
          if (!val_res.ok()) {
            return val_res.status();
          }
          dst.SetValue(out_row_idx, val_res.value());
        } else {
          dst.SetNull(out_row_idx);
        }
      }
    }
  }

  return Status::Ok();
}

Result<size_t> PhysicalGapfillOperator::EmitReadyInterpolatedChunk(
    DataChunk* output, size_t out_rows, bool group_closed) {
  while (out_rows < kStandardVectorSize && CanEmitInterpolated(group_closed)) {
    if (!pending_observed_.empty() &&
        pending_observed_.front().bucket_idx == next_bucket_idx_) {
      ObservedRow row = std::move(pending_observed_.front());
      pending_observed_.pop_front();
      if (row.est_bytes <= pending_tracked_bytes_) {
        mem_pool_.Release(row.est_bytes);
        pending_tracked_bytes_ -= row.est_bytes;
      }

      if (Status st = EmitObservedInterpolatedRow(row, output, out_rows);
          !st.ok()) {
        return st;
      }

      // Advance `next_anchor` for any `INTERPOLATE` column that just consumed
      // its current `next` anchor.
      for (size_t f = 0; f < fill_specs_.size(); ++f) {
        if (fill_specs_[f].func_kind == PhysicalGapfillFuncKind::INTERPOLATE &&
            interp_states_[f].has_next &&
            interp_states_[f].next_t <= row.bucket_val) {
          RefreshInterpNextAnchor(f);
        }
      }
    } else {
      auto b_start = GridBucketStart(next_bucket_idx_);
      if (!b_start.ok()) {
        return b_start.status();
      }
      if (Status st = EmitSyntheticBucketRow(output, out_rows, b_start.value());
          !st.ok()) {
        return st;
      }
    }

    ++next_bucket_idx_;
    ++out_rows;
  }

  return out_rows;
}

Result<OperatorResult> PhysicalGapfillOperator::Execute(const DataChunk& input,
                                                        DataChunk* output) {
  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (Status st = EnsureInitialized(); !st.ok()) {
    return st;
  }

  output->Reset();
  if (grid_empty_ || input.size() == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Evaluate fill input expressions once per incoming `DataChunk` (reused
  // across `HAVE_MORE_OUTPUT` resumes for the same chunk).
  if (!eval_fill_vecs_ready_) {
    for (size_t f = 0; f < fill_specs_.size(); ++f) {
      eval_fill_vecs_[f].Reset();
      if (Status st =
              fill_executors_[f].EvaluateExpression(input, &eval_fill_vecs_[f]);
          !st.ok()) {
        return st;
      }
    }
    eval_fill_vecs_ready_ = true;
  }

  size_t out_rows = 0;
  std::vector<Value> row_group_keys(group_key_col_indices_.size());

  // --- Mode A: Zero-Buffer Fast Path (no `INTERPOLATE` columns) -------------
  if (!has_interpolate_) {
    while (in_cursor_ < input.size()) {
      if (flushing_closing_group_) {
        while (next_bucket_idx_ < end_bucket_idx_ &&
               out_rows < kStandardVectorSize) {
          auto b_start = GridBucketStart(next_bucket_idx_);
          if (!b_start.ok()) {
            return b_start.status();
          }
          if (Status st =
                  EmitSyntheticBucketRow(output, out_rows, b_start.value());
              !st.ok()) {
            return st;
          }
          ++next_bucket_idx_;
          ++out_rows;
        }
        if (next_bucket_idx_ < end_bucket_idx_) {
          output->SetCardinality(out_rows);
          return OperatorResult::HAVE_MORE_OUTPUT;
        }
        flushing_closing_group_ = false;
        has_active_group_ = false;
        if (out_rows == kStandardVectorSize) {
          output->SetCardinality(out_rows);
          return OperatorResult::HAVE_MORE_OUTPUT;
        }
      }

      if (input.data(bucket_col_idx_).IsNull(in_cursor_)) {
        ++in_cursor_;
        continue;
      }

      // Check the `[start, finish)` grid window BEFORE opening/closing any
      // group so groups whose observed rows all fall outside `[start, finish)`
      // never emit phantom all-NULL grids.
      const int64_t raw_bucket =
          ReadRawBucketKey(input.data(bucket_col_idx_), in_cursor_);
      auto pos_res = LocateGridBucket(raw_bucket);
      if (!pos_res.ok()) {
        return pos_res.status();
      }
      const int64_t in_bucket_idx = pos_res.value().bucket_index;

      if (in_bucket_idx < start_bucket_idx_ ||
          in_bucket_idx >= end_bucket_idx_) {
        ++in_cursor_;
        continue;
      }

      for (size_t g = 0; g < group_key_col_indices_.size(); ++g) {
        row_group_keys[g] = ReadVectorValueSafe(
            input.data(group_key_col_indices_[g]), in_cursor_);
      }

      if (has_active_group_ &&
          !SqlGroupKeysEqual(cur_group_keys_, row_group_keys)) {
        flushing_closing_group_ = true;
        continue;
      }

      if (!has_active_group_) {
        saw_any_input_ = true;
        has_active_group_ = true;
        cur_group_keys_ = row_group_keys;
        ResetGroupState();
      }

      if (in_bucket_idx < next_bucket_idx_) {
        ++in_cursor_;
        continue;
      }

      while (next_bucket_idx_ < in_bucket_idx &&
             out_rows < kStandardVectorSize) {
        auto b_start = GridBucketStart(next_bucket_idx_);
        if (!b_start.ok()) {
          return b_start.status();
        }
        if (Status st =
                EmitSyntheticBucketRow(output, out_rows, b_start.value());
            !st.ok()) {
          return st;
        }
        ++next_bucket_idx_;
        ++out_rows;
      }

      if (out_rows == kStandardVectorSize) {
        output->SetCardinality(out_rows);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }

      if (Status st =
              EmitObservedFastPathRow(input, in_cursor_, output, out_rows);
          !st.ok()) {
        return st;
      }
      next_bucket_idx_ = in_bucket_idx + 1;
      ++out_rows;
      ++in_cursor_;

      if (out_rows == kStandardVectorSize && in_cursor_ < input.size()) {
        output->SetCardinality(out_rows);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
    }

    in_cursor_ = 0;
    eval_fill_vecs_ready_ = false;
    output->SetCardinality(out_rows);
    return OperatorResult::NEED_MORE_INPUT;
  }

  // --- Mode B: O(1)-Gap-RAM Lazy Interpolation Path -------------------------
  while (true) {
    if (flushing_closing_group_) {
      auto emitted = EmitReadyInterpolatedChunk(output, out_rows,
                                                /*group_closed=*/true);
      if (!emitted.ok()) {
        return emitted.status();
      }
      out_rows = emitted.value();
      if (next_bucket_idx_ < end_bucket_idx_) {
        output->SetCardinality(out_rows);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      flushing_closing_group_ = false;
      has_active_group_ = false;
      ClearPendingObserved();
      if (out_rows == kStandardVectorSize) {
        output->SetCardinality(out_rows);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
    }

    if (has_active_group_) {
      auto emitted = EmitReadyInterpolatedChunk(output, out_rows,
                                                /*group_closed=*/false);
      if (!emitted.ok()) {
        return emitted.status();
      }
      out_rows = emitted.value();
      if (out_rows == kStandardVectorSize) {
        output->SetCardinality(out_rows);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
    }

    if (in_cursor_ >= input.size()) {
      break;
    }

    if (input.data(bucket_col_idx_).IsNull(in_cursor_)) {
      ++in_cursor_;
      continue;
    }

    // Check the `[start, finish)` grid window BEFORE opening/closing any group
    // so groups whose observed rows all fall outside `[start, finish)` never
    // emit phantom all-NULL grids.
    const int64_t raw_bucket =
        ReadRawBucketKey(input.data(bucket_col_idx_), in_cursor_);
    auto pos_res = LocateGridBucket(raw_bucket);
    if (!pos_res.ok()) {
      return pos_res.status();
    }
    const int64_t in_bucket_idx = pos_res.value().bucket_index;
    const int64_t in_bucket_val = pos_res.value().bucket_start;

    if (in_bucket_idx < start_bucket_idx_ || in_bucket_idx >= end_bucket_idx_) {
      ++in_cursor_;
      continue;
    }

    for (size_t g = 0; g < group_key_col_indices_.size(); ++g) {
      row_group_keys[g] = ReadVectorValueSafe(
          input.data(group_key_col_indices_[g]), in_cursor_);
    }

    if (has_active_group_ &&
        !SqlGroupKeysEqual(cur_group_keys_, row_group_keys)) {
      flushing_closing_group_ = true;
      continue;
    }

    if (!has_active_group_) {
      saw_any_input_ = true;
      has_active_group_ = true;
      cur_group_keys_ = row_group_keys;
      ResetGroupState();
    }

    if (in_bucket_idx < next_bucket_idx_) {
      ++in_cursor_;
      continue;
    }

    // Buffer strictly the observed row in `pending_observed_` (tracked under
    // `OperatorMemoryPool` — synthetic gaps are NEVER buffered!).
    ObservedRow obs;
    obs.bucket_idx = in_bucket_idx;
    obs.bucket_val = in_bucket_val;
    obs.passthrough_vals.reserve(child_types_.size());
    for (size_t c = 0; c < child_types_.size(); ++c) {
      obs.passthrough_vals.push_back(
          ReadVectorValueSafe(input.data(c), in_cursor_));
    }
    obs.fill_input_vals.reserve(fill_specs_.size());
    for (size_t f = 0; f < fill_specs_.size(); ++f) {
      obs.fill_input_vals.push_back(
          ReadVectorValueSafe(eval_fill_vecs_[f], in_cursor_));
    }
    obs.est_bytes = EstimateRowBytes(obs.passthrough_vals, obs.fill_input_vals);

    if (!mem_pool_.TryReserve(obs.est_bytes)) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "time_bucket_gapfill() INTERPOLATE lookahead exceeded memory limit "
          "({} bytes buffered); increase memory limit or reduce gap width",
          pending_tracked_bytes_);
    }
    pending_tracked_bytes_ += obs.est_bytes;

    // If any `INTERPOLATE` column was waiting for a right anchor, capture this
    // newly arrived non-NULL point immediately.
    for (size_t f = 0; f < fill_specs_.size(); ++f) {
      if (fill_specs_[f].func_kind == PhysicalGapfillFuncKind::INTERPOLATE &&
          !interp_states_[f].has_next && !obs.fill_input_vals[f].IsNull()) {
        auto d_res = NumericValueToDouble(obs.fill_input_vals[f]);
        if (d_res.ok() && std::isfinite(d_res.value())) {
          interp_states_[f].has_next = true;
          interp_states_[f].next_t = obs.bucket_val;
          interp_states_[f].next_v = d_res.value();
        }
      }
    }

    pending_observed_.push_back(std::move(obs));
    ++in_cursor_;
  }

  in_cursor_ = 0;
  eval_fill_vecs_ready_ = false;
  output->SetCardinality(out_rows);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> PhysicalGapfillOperator::Drain(DataChunk* output) {
  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (Status st = EnsureInitialized(); !st.ok()) {
    return st;
  }

  output->Reset();
  if (grid_empty_) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  // Global ungrouped gapfill over 0 input rows synthesizes the full
  // `[start_bucket_idx_, end_bucket_idx_)` empty-bucket sequence.
  if (!has_active_group_ && !saw_any_input_ && group_key_col_indices_.empty()) {
    saw_any_input_ = true;
    has_active_group_ = true;
    cur_group_keys_.clear();
    ResetGroupState();
  }

  if (!has_active_group_) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  size_t out_rows = 0;
  if (!has_interpolate_) {
    while (next_bucket_idx_ < end_bucket_idx_ &&
           out_rows < kStandardVectorSize) {
      auto b_start = GridBucketStart(next_bucket_idx_);
      if (!b_start.ok()) {
        return b_start.status();
      }
      if (Status st = EmitSyntheticBucketRow(output, out_rows, b_start.value());
          !st.ok()) {
        return st;
      }
      ++next_bucket_idx_;
      ++out_rows;
    }
  } else {
    auto emitted =
        EmitReadyInterpolatedChunk(output, 0, /*group_closed=*/true);
    if (!emitted.ok()) {
      return emitted.status();
    }
    out_rows = emitted.value();
  }

  output->SetCardinality(out_rows);
  if (next_bucket_idx_ < end_bucket_idx_) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  has_active_group_ = false;
  ClearPendingObserved();
  return OperatorResult::FINISHED;
}

}  // namespace rocksql
