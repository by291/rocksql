// =============================================================================
// function/aggregate_functions.cpp — Built-In SQL Aggregate Functions
// =============================================================================
//
// Implements and registers all built-in SQL aggregates inside
// `FunctionRegistry`:
//   - `count` (`COUNT(*)` and `COUNT(x)`)
//   - `sum` (`INT4` / `INT8` -> `INT8`, `FLOAT8` -> `FLOAT8`, `NUMERIC` ->
//     `NUMERIC(38, s)`)
//   - `avg` (`INT4` / `INT8` / `FLOAT8` -> `FLOAT8`, `NUMERIC` ->
//     `NUMERIC(38, max(6, s))` with 256-bit exact accumulation & rounding)
//   - `min` / `max` (all SQL scalar types using PostgreSQL total ordering)
//   - `string_agg(val, delim)` (associative `Combine` preserving per-row delims)
//   - `bool_and` (alias `every`) & `bool_or` (PostgreSQL boolean aggregates)
//
// Each aggregate owns its compact, self-contained state struct together with
// `Bind`, `Init`, `Update`, `Combine`, `Finalize`, and optional `Destroy`
// callbacks. `HashAgg` packs these states into strictly over-aligned per-group
// buffers with RAII teardown.
// =============================================================================

#include "function/function_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/jsonb_utils.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/tuple_utils.hpp"
#include "execution/vector.hpp"
#include "function/aggregate_function.hpp"
#include "storage/row_codec.hpp"

namespace rocksql::function_detail {
namespace {

using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::EnsureCast;

// -----------------------------------------------------------------------------
// Shared Bind & 256-Bit Fixed-Point Numeric Helpers
// -----------------------------------------------------------------------------

// Builds a child `BindContext` for aggregate arguments that preserves active
// FROM/outer bindings while blocking nested aggregates (`SUM(COUNT(*))`).
// When binding the arguments of a *window* aggregate (`ctx.binding_window_agg`),
// regular aggregates remain permitted inside the window argument (`SUM(SUM(x))
// OVER ()`) while still blocking nested windows and 2-level nested aggregates.
BindContext MakeAggArgContext(const BindContext& ctx) noexcept {
  BindContext arg_ctx = ctx;
  if (ctx.binding_window_agg) {
    arg_ctx.binding_window_agg = false;
    arg_ctx.inside_aggregate = false;
    arg_ctx.inside_window = true;
    arg_ctx.allow_windows = false;
  } else {
    arg_ctx.inside_aggregate = true;
    arg_ctx.collected_aggs = nullptr;
    arg_ctx.allow_windows = false;
  }
  return arg_ctx;
}

// Validates single-argument arity (rejecting `func(*)`) and binds `fc.args[0]`
// inside `MakeAggArgContext(ctx)`.
Result<std::unique_ptr<BoundExpr>> BindUnaryAggArg(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    LogicalType expected_type = LogicalType{TypeId::INVALID}) {
  if (fc.agg_star) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(*) does not exist");
  }

  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  BindContext arg_ctx = MakeAggArgContext(ctx);
  return BindExpr(*fc.args[0], arg_ctx, expected_type);
}

std::unique_ptr<BoundExpr> MakeBoundAgg(
    const AggregateFunction& self, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args, bool is_star = false) {
  return std::make_unique<BoundAggExpr>(&self, ret_type, std::move(args),
                                        is_star);
}

constexpr std::array<UInt128, 39> BuildPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kPow10 = BuildPow10Table();

LogicalType NormalizeNumericSpec(LogicalType t) noexcept {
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

// Signed 256-bit magnitude addition (`acc += signed(val_hi, val_lo)`).
// Used by both `AVG(NUMERIC)::Update` (`val_hi == 0`) and `AVG(NUMERIC)::Combine`
// (arbitrary 256-bit partial sums) so large groups never overflow 128 bits
// before final division by `count`.
void AccumulateSigned256(bool val_neg, UInt128 val_hi, UInt128 val_lo,
                         bool* acc_neg, UInt128* acc_hi,
                         UInt128* acc_lo) noexcept {
  if (val_hi == 0 && val_lo == 0) {
    return;
  }

  if (*acc_hi == 0 && *acc_lo == 0) {
    *acc_neg = val_neg;
    *acc_hi = val_hi;
    *acc_lo = val_lo;
    return;
  }

  if (*acc_neg == val_neg) {
    const UInt128 new_lo = *acc_lo + val_lo;
    const UInt128 carry = (new_lo < *acc_lo) ? UInt128{1} : UInt128{0};
    *acc_lo = new_lo;
    *acc_hi = *acc_hi + val_hi + carry;
    return;
  }

  // Opposite signs: subtract the smaller 256-bit magnitude from the larger one.
  const bool acc_ge_val =
      (*acc_hi > val_hi) || (*acc_hi == val_hi && *acc_lo >= val_lo);
  if (acc_ge_val) {
    const UInt128 borrow = (*acc_lo < val_lo) ? UInt128{1} : UInt128{0};
    *acc_lo -= val_lo;
    *acc_hi = *acc_hi - val_hi - borrow;
  } else {
    const UInt128 borrow = (val_lo < *acc_lo) ? UInt128{1} : UInt128{0};
    *acc_lo = val_lo - *acc_lo;
    *acc_hi = val_hi - *acc_hi - borrow;
    *acc_neg = val_neg;
  }

  if (*acc_hi == 0 && *acc_lo == 0) {
    *acc_neg = false;
  }
}

Status CheckedAddFloat8(double cur, double delta, double* out) {
  const double next = cur + delta;
  if (std::isfinite(cur) && std::isfinite(delta) && !std::isfinite(next)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "value out of range: overflow");
  }
  *out = next;
  return Status::Ok();
}

// Returns true iff `vec` is unconditionally NULL across all rows (`SQL_NULL`
// type or broadcast `CONSTANT` NULL), enabling O(1) batch aggregate no-ops.
[[nodiscard]] inline bool IsAllNullArgVector(const Vector& vec) noexcept {
  return vec.type().id == TypeId::SQL_NULL ||
         (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0));
}

// PG total-order comparison for non-NULL `FLOAT8` values (`-Inf < finite <
// +Inf < NaN`, `NaN == NaN`, `-0.0 == +0.0`).
[[nodiscard]] inline int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan || b_nan) {
    return (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
  }
  return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

// Unsigned byte comparison guarding `min_len > 0` before `std::memcmp` so
// empty `std::string_view`s with `data() == nullptr` never trigger UB.
[[nodiscard]] inline int CompareUnsignedBytesSafe(
    std::string_view a, std::string_view b) noexcept {
  const size_t min_len = std::min(a.size(), b.size());
  if (min_len > 0) {
    const int cmp = std::memcmp(a.data(), b.data(), min_len);
    if (cmp != 0) {
      return (cmp < 0) ? -1 : 1;
    }
  }
  return (a.size() < b.size()) ? -1 : ((a.size() > b.size()) ? 1 : 0);
}

// Checked `int64_t` increment helper for `COUNT` and `AVG` batch counters.
[[nodiscard]] inline Status CheckedAddCount64(int64_t* dst,
                                              size_t delta) noexcept {
  if (delta > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      __builtin_add_overflow(*dst, static_cast<int64_t>(delta), dst)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Compact Binary Serialization Helpers for Spilled Parallel Aggregate States
// -----------------------------------------------------------------------------

template <typename T>
void AppendPod(std::string* out, const T& val) {
  const char* ptr = reinterpret_cast<const char*>(&val);
  out->append(ptr, sizeof(T));
}

template <typename T>
bool ReadPod(std::string_view* sv, T* out) noexcept {
  if (sv->size() < sizeof(T)) {
    return false;
  }
  std::memcpy(out, sv->data(), sizeof(T));
  sv->remove_prefix(sizeof(T));
  return true;
}

void AppendBytes(std::string* out, std::string_view bytes) {
  const uint32_t len = static_cast<uint32_t>(bytes.size());
  AppendPod(out, len);
  out->append(bytes.data(), bytes.size());
}

bool ReadBytes(std::string_view* sv, std::string* out) {
  uint32_t len = 0;
  if (!ReadPod(sv, &len) || sv->size() < len) {
    return false;
  }
  out->assign(sv->data(), len);
  sv->remove_prefix(len);
  return true;
}

Status SerializeNonNullValue(const Value& val, std::string* out) {
  const LogicalType t = val.Type();
  AppendPod(out, static_cast<uint8_t>(t.id));
  AppendPod(out, t.precision);
  AppendPod(out, t.scale);

  switch (t.id) {
    case TypeId::BOOLEAN: {
      const uint8_t b = val.GetBool() ? 1 : 0;
      AppendPod(out, b);
      return Status::Ok();
    }
    case TypeId::INT4:
      AppendPod(out, val.GetInt4());
      return Status::Ok();
    case TypeId::DATE:
      AppendPod(out, val.GetDate());
      return Status::Ok();
    case TypeId::INT8:
      AppendPod(out, val.GetInt8());
      return Status::Ok();
    case TypeId::TIMESTAMP:
      AppendPod(out, val.GetTimestamp());
      return Status::Ok();
    case TypeId::TIMESTAMPTZ:
      AppendPod(out, val.GetTimestampTz());
      return Status::Ok();
    case TypeId::FLOAT8:
      AppendPod(out, val.GetFloat8());
      return Status::Ok();
    case TypeId::NUMERIC:
      AppendPod(out, val.GetNumeric());
      return Status::Ok();
    case TypeId::INTERVAL:
      AppendPod(out, val.GetInterval());
      return Status::Ok();
    case TypeId::UUID:
      AppendPod(out, val.GetUuid());
      return Status::Ok();
    case TypeId::TEXT:
      AppendBytes(out, val.GetText());
      return Status::Ok();
    case TypeId::BYTEA:
      AppendBytes(out, val.GetBytea());
      return Status::Ok();
    case TypeId::JSONB:
      AppendBytes(out, val.GetJsonb());
      return Status::Ok();
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string encoded;
      RowCodec::EncodeCompositeCell(val, &encoded);
      AppendBytes(out, encoded);
      return Status::Ok();
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SerializeNonNullValue: unsupported NULL/INVALID");
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "SerializeNonNullValue: unknown TypeId");
}

Result<Value> DeserializeNonNullValue(std::string_view* sv,
                                      const LogicalType& expected_type) {
  uint8_t tid_raw = 0;
  uint8_t prec = 0;
  uint8_t scale = 0;
  if (!ReadPod(sv, &tid_raw) || !ReadPod(sv, &prec) || !ReadPod(sv, &scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeNonNullValue: truncated header");
  }
  const TypeId tid = static_cast<TypeId>(tid_raw);
  switch (tid) {
    case TypeId::BOOLEAN: {
      uint8_t b = 0;
      if (!ReadPod(sv, &b)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated BOOLEAN");
      }
      return Value::MakeBool(b != 0);
    }
    case TypeId::INT4: {
      int32_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated INT4");
      }
      return Value::MakeInt4(v);
    }
    case TypeId::DATE: {
      int32_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated DATE");
      }
      return Value::MakeDate(v);
    }
    case TypeId::INT8: {
      int64_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated INT8");
      }
      return Value::MakeInt8(v);
    }
    case TypeId::TIMESTAMP: {
      int64_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated TIMESTAMP");
      }
      return Value::MakeTimestamp(v);
    }
    case TypeId::TIMESTAMPTZ: {
      int64_t v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated TIMESTAMPTZ");
      }
      return Value::MakeTimestampTz(v);
    }
    case TypeId::FLOAT8: {
      double v = 0.0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated FLOAT8");
      }
      return Value::MakeFloat8(v);
    }
    case TypeId::NUMERIC: {
      Int128 v = 0;
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated NUMERIC");
      }
      return Value::MakeNumeric(v, prec, scale);
    }
    case TypeId::INTERVAL: {
      PgInterval v{};
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated INTERVAL");
      }
      return Value::MakeInterval(v);
    }
    case TypeId::UUID: {
      PgUuid v{};
      if (!ReadPod(sv, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated UUID");
      }
      return Value::MakeUuid(v);
    }
    case TypeId::TEXT: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated TEXT");
      }
      return Value::MakeText(std::move(s));
    }
    case TypeId::BYTEA: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated BYTEA");
      }
      return Value::MakeBytea(std::move(s));
    }
    case TypeId::JSONB: {
      std::string s;
      if (!ReadBytes(sv, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR, "truncated JSONB");
      }
      return Value::MakeJsonb(std::move(s));
    }
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string encoded;
      if (!ReadBytes(sv, &encoded)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "DeserializeNonNullValue: truncated composite");
      }
      if (expected_type.id != tid) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "DeserializeNonNullValue: composite type mismatch");
      }
      return RowCodec::DecodeCompositeCell(expected_type, encoded);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeNonNullValue: unexpected NULL/INVALID");
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "DeserializeNonNullValue: unknown TypeId");
}

// -----------------------------------------------------------------------------
// 1. COUNT (`COUNT(*)` and `COUNT(expr)`)
// -----------------------------------------------------------------------------

struct CountState {
  int64_t count = 0;
};

Result<std::unique_ptr<BoundExpr>> BindCountAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.agg_star) {
    if (!fc.args.empty()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "(*) does not exist");
    }
    return MakeBoundAgg(self, LogicalType{TypeId::INT8}, {}, /*is_star=*/true);
  }

  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeBoundAgg(self, LogicalType{TypeId::INT8}, std::move(args),
                      /*is_star=*/false);
}

void InitCountState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) CountState{};
}

Status UpdateCountState(const AggregateExecSpec& spec,
                        const std::vector<const Vector*>& arg_vecs,
                        size_t row_idx, uint8_t* state) {
  auto* st = reinterpret_cast<CountState*>(state);
  if (spec.is_star) {
    ++st->count;
    return Status::Ok();
  }

  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COUNT aggregate missing argument vector");
  }
  if (!arg_vecs[0]->IsNull(row_idx)) {
    ++st->count;
  }
  return Status::Ok();
}

Status CombineCountState(const AggregateExecSpec& /*spec*/,
                         const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const CountState*>(src_state);
  auto* dst = reinterpret_cast<CountState*>(dst_state);
  if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  return Status::Ok();
}

Result<Value> FinalizeCountState(const AggregateExecSpec& /*spec*/,
                                 const uint8_t* state) {
  return Value::MakeInt8(reinterpret_cast<const CountState*>(state)->count);
}

Status SerializeCountState(const AggregateExecSpec& /*spec*/,
                           const uint8_t* state, std::string* out) {
  AppendPod(out, reinterpret_cast<const CountState*>(state)->count);
  return Status::Ok();
}

Status DeserializeCountState(const AggregateExecSpec& /*spec*/,
                             std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<CountState*>(state);
  if (!ReadPod(&data, &st->count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeCountState: truncated payload");
  }
  return Status::Ok();
}

Status UpdateCountBatch(const AggregateExecSpec& spec,
                        const std::vector<const Vector*>& arg_vecs,
                        size_t input_row_count, const uint32_t* row_indices,
                        size_t count, uint8_t* const* group_states,
                        uint8_t* single_state, size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }

  // Helper for `COUNT(*)` and `all_valid` `COUNT(x)` where every selected row
  // increments its target counter unconditionally.
  auto count_all_rows = [&]() -> Status {
    if (group_states == nullptr) {
      auto* st = reinterpret_cast<CountState*>(single_state + state_offset);
      return CheckedAddCount64(&st->count, count);
    }

    for (size_t i = 0; i < count; ++i) {
      auto* st = reinterpret_cast<CountState*>(group_states[i] + state_offset);
      if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
    }
    return Status::Ok();
  };

  if (spec.is_star) {
    return count_all_rows();
  }

  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COUNT aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  if (fmt.all_valid) {
    return count_all_rows();
  }

  const uint32_t* sel = fmt.sel;
  if (group_states == nullptr) {
    size_t delta = 0;
    if (row_indices == nullptr) {
      for (size_t i = 0; i < count; ++i) {
        if (fmt.IsValid(sel[i])) {
          ++delta;
        }
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        if (fmt.IsValid(sel[row_indices[i]])) {
          ++delta;
        }
      }
    }
    auto* st = reinterpret_cast<CountState*>(single_state + state_offset);
    return CheckedAddCount64(&st->count, delta);
  }

  for (size_t i = 0; i < count; ++i) {
    const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
    if (!fmt.IsValid(sel[r])) {
      continue;
    }
    auto* st = reinterpret_cast<CountState*>(group_states[i] + state_offset);
    if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bigint out of range");
    }
  }
  return Status::Ok();
}

Status CombineCountBatch(const AggregateExecSpec& /*spec*/,
                         const uint8_t* const* src_group_states,
                         uint8_t* const* dst_group_states, size_t count,
                         size_t state_offset) {
  for (size_t i = 0; i < count; ++i) {
    const auto* src =
        reinterpret_cast<const CountState*>(src_group_states[i] + state_offset);
    auto* dst =
        reinterpret_cast<CountState*>(dst_group_states[i] + state_offset);
    if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bigint out of range");
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. SUM (`INT4`/`INT8` -> `INT8`, `FLOAT8` -> `FLOAT8`, `NUMERIC` -> `NUMERIC`,
//    `INTERVAL` -> `INTERVAL`)
// -----------------------------------------------------------------------------

struct SumState {
  bool has_value = false;
  bool num_neg = false;
  int64_t int_sum = 0;
  double float_sum = 0.0;
  UInt128 num_mag = 0;
  PgInterval iv_sum{};
};

Result<std::unique_ptr<BoundExpr>> BindSumAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  // Defer final return-type validation when `$n` (or an expression wrapping
  // `$n`, e.g. `SUM(-$1)`) is still unresolved so the Binder's fixed-point
  // parameter inference loop can converge cleanly.
  if (arg_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  LogicalType ret_type{TypeId::INVALID};
  if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8) {
    ret_type = LogicalType{TypeId::INT8};
  } else if (arg_type.id == TypeId::FLOAT8) {
    ret_type = LogicalType{TypeId::FLOAT8};
  } else if (arg_type.id == TypeId::NUMERIC) {
    const uint8_t s = (arg_type.precision == 0)
                          ? LogicalType::kDefaultNumericScale
                          : arg_type.scale;
    ret_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision, s);
  } else if (arg_type.id == TypeId::INTERVAL) {
    ret_type = LogicalType{TypeId::INTERVAL};
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function sum(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}

void InitSumState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) SumState{};
}

Status AddNumericToSumState(bool val_neg, UInt128 val_mag, SumState* st) {
  if (!st->has_value) {
    st->num_neg = (val_mag != 0) && val_neg;
    st->num_mag = val_mag;
    st->has_value = true;
    return Status::Ok();
  }

  // Both magnitudes are < 10^38 < 2^127, so unsigned addition stays < 2^128
  // before checking the 38-digit precision ceiling.
  UInt128 dummy_hi = 0;
  AccumulateSigned256(val_neg, /*val_hi=*/0, val_mag, &st->num_neg, &dummy_hi,
                      &st->num_mag);
  if (dummy_hi != 0 ||
      st->num_mag >= kPow10[LogicalType::kMaxNumericPrecision]) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }
  return Status::Ok();
}

Status UpdateSumState(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SUM aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<SumState*>(state);
  const LogicalType arg_type = spec.arg_types[0];

  switch (arg_type.id) {
    case TypeId::INT4:
    case TypeId::INT8: {
      const int64_t v =
          (arg_type.id == TypeId::INT4)
              ? static_cast<int64_t>(arg_vecs[0]->GetInt4(row_idx))
              : arg_vecs[0]->GetInt8(row_idx);
      if (!st->has_value) {
        st->int_sum = v;
        st->has_value = true;
      } else if (__builtin_add_overflow(st->int_sum, v, &st->int_sum)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      const double v = arg_vecs[0]->GetFloat8(row_idx);
      if (!st->has_value) {
        st->float_sum = v;
        st->has_value = true;
        return Status::Ok();
      }
      return CheckedAddFloat8(st->float_sum, v, &st->float_sum);
    }

    case TypeId::NUMERIC: {
      bool val_neg = false;
      UInt128 val_mag = 0;
      SplitSignedNumeric(arg_vecs[0]->GetNumeric(row_idx), &val_neg, &val_mag);
      return AddNumericToSumState(val_neg, val_mag, st);
    }

    case TypeId::INTERVAL: {
      const PgInterval v = arg_vecs[0]->GetInterval(row_idx);
      if (!st->has_value) {
        st->iv_sum = v;
        st->has_value = true;
        return Status::Ok();
      }
      auto added = datetime_utils::AddIntervals(st->iv_sum, v);
      if (!added.ok()) {
        return added.status();
      }
      st->iv_sum = added.value();
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "SUM unsupported for type " + arg_type.Name());
  }
}

Status CombineSumState(const AggregateExecSpec& spec, const uint8_t* src_state,
                       uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const SumState*>(src_state);
  auto* dst = reinterpret_cast<SumState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }
  if (!dst->has_value) {
    *dst = *src;
    return Status::Ok();
  }

  switch (spec.return_type.id) {
    case TypeId::INT8:
      if (__builtin_add_overflow(dst->int_sum, src->int_sum, &dst->int_sum)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      return Status::Ok();

    case TypeId::FLOAT8:
      return CheckedAddFloat8(dst->float_sum, src->float_sum, &dst->float_sum);

    case TypeId::NUMERIC:
      return AddNumericToSumState(src->num_neg, src->num_mag, dst);

    case TypeId::INTERVAL: {
      auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
      if (!added.ok()) {
        return added.status();
      }
      dst->iv_sum = added.value();
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SUM::Combine unexpected return type");
  }
}

Result<Value> FinalizeSumState(const AggregateExecSpec& spec,
                               const uint8_t* state) {
  const auto* st = reinterpret_cast<const SumState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }

  if (spec.return_type.id == TypeId::INT8) {
    return Value::MakeInt8(st->int_sum);
  }
  if (spec.return_type.id == TypeId::FLOAT8) {
    return Value::MakeFloat8(st->float_sum);
  }
  if (spec.return_type.id == TypeId::NUMERIC) {
    const LogicalType out_type = NormalizeNumericSpec(spec.return_type);
    return Value::MakeNumeric(JoinSignedNumeric(st->num_neg, st->num_mag),
                              out_type.precision, out_type.scale);
  }
  if (spec.return_type.id == TypeId::INTERVAL) {
    return Value::MakeInterval(st->iv_sum);
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "SUM::Finalize unexpected return type");
}

Status SerializeSumState(const AggregateExecSpec& /*spec*/,
                         const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const SumState*>(state);
  const uint8_t flags = static_cast<uint8_t>((st->has_value ? 1u : 0u) |
                                             (st->num_neg ? 2u : 0u));
  AppendPod(out, flags);
  AppendPod(out, st->int_sum);
  AppendPod(out, st->float_sum);
  AppendPod(out, st->num_mag);
  AppendPod(out, st->iv_sum);
  return Status::Ok();
}

Status DeserializeSumState(const AggregateExecSpec& /*spec*/,
                           std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<SumState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &flags) || !ReadPod(&data, &st->int_sum) ||
      !ReadPod(&data, &st->float_sum) || !ReadPod(&data, &st->num_mag) ||
      !ReadPod(&data, &st->iv_sum)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeSumState: truncated payload");
  }
  st->has_value = (flags & 1u) != 0;
  st->num_neg = (flags & 2u) != 0;
  return Status::Ok();
}

Status UpdateSumBatch(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t input_row_count, const uint32_t* row_indices,
                      size_t count, uint8_t* const* group_states,
                      uint8_t* single_state, size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SUM aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const LogicalType arg_type = spec.arg_types[0];

  // Single-target integer helper: initializes register state directly from
  // `*st` so left-to-right non-associative overflow semantics stay bit-exact
  // with scalar `UpdateSumState` across chunk boundaries.
  auto sum_int_kernel = [&]<typename ElemT>() -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      auto* st = reinterpret_cast<SumState*>(single_state + state_offset);
      bool has_val = st->has_value;
      int64_t acc = st->int_sum;

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        const int64_t v = static_cast<int64_t>(data[phys]);
        if (!has_val) {
          acc = v;
          has_val = true;
        } else if (__builtin_add_overflow(acc, v, &acc)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
      }

      st->has_value = has_val;
      st->int_sum = acc;
      return Status::Ok();
    }

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      auto* st = reinterpret_cast<SumState*>(group_states[i] + state_offset);
      const int64_t v = static_cast<int64_t>(data[phys]);
      if (!st->has_value) {
        st->int_sum = v;
        st->has_value = true;
      } else if (__builtin_add_overflow(st->int_sum, v, &st->int_sum)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
    }
    return Status::Ok();
  };

  switch (arg_type.id) {
    case TypeId::INT4:
      return sum_int_kernel.template operator()<int32_t>();

    case TypeId::INT8:
      return sum_int_kernel.template operator()<int64_t>();

    case TypeId::FLOAT8: {
      const auto* data = fmt.GetData<double>();
      if (group_states == nullptr) {
        auto* st = reinterpret_cast<SumState*>(single_state + state_offset);
        bool has_val = st->has_value;
        double acc = st->float_sum;

        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          const double v = data[phys];
          if (!has_val) {
            // Assign directly so `-0.0` sign bit is preserved identically to
            // scalar `UpdateSumState`.
            acc = v;
            has_val = true;
          } else if (Status err = CheckedAddFloat8(acc, v, &acc); !err.ok()) {
            return err;
          }
        }

        st->has_value = has_val;
        st->float_sum = acc;
        return Status::Ok();
      }

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<SumState*>(group_states[i] + state_offset);
        const double v = data[phys];
        if (!st->has_value) {
          st->float_sum = v;
          st->has_value = true;
        } else if (Status err =
                       CheckedAddFloat8(st->float_sum, v, &st->float_sum);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      const auto* data = fmt.GetData<Int128>();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<SumState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        bool val_neg = false;
        UInt128 val_mag = 0;
        SplitSignedNumeric(data[phys], &val_neg, &val_mag);
        if (Status err = AddNumericToSumState(val_neg, val_mag, st); !err.ok()) {
          return err;
        }
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const auto* data = fmt.GetData<PgInterval>();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<SumState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        if (!st->has_value) {
          st->iv_sum = data[phys];
          st->has_value = true;
        } else {
          auto added = datetime_utils::AddIntervals(st->iv_sum, data[phys]);
          if (!added.ok()) {
            return added.status();
          }
          st->iv_sum = added.value();
        }
      }
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "SUM unsupported for type " + arg_type.Name());
  }
}

Status CombineSumBatch(const AggregateExecSpec& spec,
                       const uint8_t* const* src_group_states,
                       uint8_t* const* dst_group_states, size_t count,
                       size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }

  switch (spec.return_type.id) {
    case TypeId::INT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else if (__builtin_add_overflow(dst->int_sum, src->int_sum,
                                          &dst->int_sum)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
      }
      return Status::Ok();

    case TypeId::FLOAT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else if (Status err = CheckedAddFloat8(dst->float_sum, src->float_sum,
                                                 &dst->float_sum);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();

    case TypeId::NUMERIC:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else if (Status err =
                       AddNumericToSumState(src->num_neg, src->num_mag, dst);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();

    case TypeId::INTERVAL:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const SumState*>(
            src_group_states[i] + state_offset);
        if (!src->has_value) {
          continue;
        }
        auto* dst =
            reinterpret_cast<SumState*>(dst_group_states[i] + state_offset);
        if (!dst->has_value) {
          *dst = *src;
        } else {
          auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
          if (!added.ok()) {
            return added.status();
          }
          dst->iv_sum = added.value();
        }
      }
      return Status::Ok();

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SUM::CombineBatch unexpected return type");
  }
}

// -----------------------------------------------------------------------------
// 3. AVG (`INT4`/`INT8`/`FLOAT8` -> `FLOAT8`, `NUMERIC` -> 256-bit exact,
//    `INTERVAL` -> `INTERVAL`)
// -----------------------------------------------------------------------------

struct AvgState {
  int64_t count = 0;
  bool has_value = false;
  bool num_neg = false;
  Int128 int128_sum = 0;
  double float_sum = 0.0;
  UInt128 num_mag_hi = 0;
  UInt128 num_mag_lo = 0;
  PgInterval iv_sum{};
};

Result<std::unique_ptr<BoundExpr>> BindAvgAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  if (arg_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  LogicalType ret_type{TypeId::INVALID};
  if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8 ||
      arg_type.id == TypeId::FLOAT8) {
    ret_type = LogicalType{TypeId::FLOAT8};
  } else if (arg_type.id == TypeId::NUMERIC) {
    const uint8_t in_s = (arg_type.precision == 0)
                             ? LogicalType::kDefaultNumericScale
                             : arg_type.scale;
    const uint8_t out_s =
        std::max<uint8_t>(LogicalType::kDefaultNumericScale, in_s);
    ret_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision, out_s);
  } else if (arg_type.id == TypeId::INTERVAL) {
    ret_type = LogicalType{TypeId::INTERVAL};
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function avg(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}

void InitAvgState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) AvgState{};
}

Status UpdateAvgState(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<AvgState*>(state);
  const LogicalType arg_type = spec.arg_types[0];

  switch (arg_type.id) {
    case TypeId::INT4:
    case TypeId::INT8: {
      ++st->count;
      const int64_t v =
          (arg_type.id == TypeId::INT4)
              ? static_cast<int64_t>(arg_vecs[0]->GetInt4(row_idx))
              : arg_vecs[0]->GetInt8(row_idx);
      st->int128_sum += static_cast<Int128>(v);
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      ++st->count;
      const double v = arg_vecs[0]->GetFloat8(row_idx);
      if (!st->has_value) {
        st->float_sum = v;
        st->has_value = true;
        return Status::Ok();
      }
      return CheckedAddFloat8(st->float_sum, v, &st->float_sum);
    }

    case TypeId::NUMERIC: {
      ++st->count;
      bool val_neg = false;
      UInt128 val_mag = 0;
      SplitSignedNumeric(arg_vecs[0]->GetNumeric(row_idx), &val_neg, &val_mag);
      AccumulateSigned256(val_neg, /*val_hi=*/0, val_mag, &st->num_neg,
                          &st->num_mag_hi, &st->num_mag_lo);
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const PgInterval v = arg_vecs[0]->GetInterval(row_idx);
      if (st->count == 0) {
        st->iv_sum = v;
        st->count = 1;
        return Status::Ok();
      }
      auto added = datetime_utils::AddIntervals(st->iv_sum, v);
      if (!added.ok()) {
        return added.status();
      }
      st->iv_sum = added.value();
      ++st->count;
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "AVG unsupported for type " + arg_type.Name());
  }
}

Status CombineAvgState(const AggregateExecSpec& spec, const uint8_t* src_state,
                       uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const AvgState*>(src_state);
  auto* dst = reinterpret_cast<AvgState*>(dst_state);
  if (src->count == 0) {
    return Status::Ok();
  }
  if (dst->count == 0) {
    *dst = *src;
    return Status::Ok();
  }

  if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::Combine missing argument type");
  }

  const LogicalType arg_type = spec.arg_types[0];
  switch (arg_type.id) {
    case TypeId::INT4:
    case TypeId::INT8:
      dst->int128_sum += src->int128_sum;
      return Status::Ok();

    case TypeId::FLOAT8:
      return CheckedAddFloat8(dst->float_sum, src->float_sum, &dst->float_sum);

    case TypeId::NUMERIC:
      AccumulateSigned256(src->num_neg, src->num_mag_hi, src->num_mag_lo,
                          &dst->num_neg, &dst->num_mag_hi, &dst->num_mag_lo);
      return Status::Ok();

    case TypeId::INTERVAL: {
      auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
      if (!added.ok()) {
        return added.status();
      }
      dst->iv_sum = added.value();
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AVG::Combine unexpected argument type");
  }
}

// Finalizes exact fixed-point `AVG(NUMERIC(p, in_s))` into `NUMERIC(38, out_s)`
// (`out_s = max(6, in_s)`) using 256-bit division by `count` and half-away-
// from-zero rounding.
Result<Value> FinalizeNumericAvg(const AvgState& acc,
                                 const AggregateExecSpec& spec) {
  const LogicalType in_type = NormalizeNumericSpec(spec.arg_types[0]);
  const LogicalType out_type = NormalizeNumericSpec(spec.return_type);
  if (out_type.scale < in_type.scale) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG: invalid NUMERIC target scale");
  }

  const uint64_t divisor = static_cast<uint64_t>(acc.count);
  const UInt128 div128 = static_cast<UInt128>(divisor);
  const UInt128 limit = kPow10[out_type.precision];
  const UInt128 pre_mul_limit = kPow10[out_type.precision - 1];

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

Result<Value> FinalizeAvgState(const AggregateExecSpec& spec,
                               const uint8_t* state) {
  const auto* st = reinterpret_cast<const AvgState*>(state);
  if (st->count == 0) {
    return Value::Null(spec.return_type);
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::Finalize missing argument type");
  }

  const LogicalType arg_type = spec.arg_types[0];
  if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8) {
    return Value::MakeFloat8(static_cast<double>(st->int128_sum) /
                             static_cast<double>(st->count));
  }
  if (arg_type.id == TypeId::FLOAT8) {
    return Value::MakeFloat8(st->float_sum / static_cast<double>(st->count));
  }
  if (arg_type.id == TypeId::NUMERIC) {
    return FinalizeNumericAvg(*st, spec);
  }
  if (arg_type.id == TypeId::INTERVAL) {
    auto avg_iv = datetime_utils::DivideInterval(
        st->iv_sum, static_cast<double>(st->count));
    if (!avg_iv.ok()) {
      return avg_iv.status();
    }
    return Value::MakeInterval(avg_iv.value());
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "AVG::Finalize unexpected argument type");
}

Status SerializeAvgState(const AggregateExecSpec& /*spec*/,
                         const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const AvgState*>(state);
  const uint8_t flags = static_cast<uint8_t>((st->has_value ? 1u : 0u) |
                                             (st->num_neg ? 2u : 0u));
  AppendPod(out, st->count);
  AppendPod(out, flags);
  AppendPod(out, st->int128_sum);
  AppendPod(out, st->float_sum);
  AppendPod(out, st->num_mag_hi);
  AppendPod(out, st->num_mag_lo);
  AppendPod(out, st->iv_sum);
  return Status::Ok();
}

Status DeserializeAvgState(const AggregateExecSpec& /*spec*/,
                           std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<AvgState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &st->count) || !ReadPod(&data, &flags) ||
      !ReadPod(&data, &st->int128_sum) || !ReadPod(&data, &st->float_sum) ||
      !ReadPod(&data, &st->num_mag_hi) || !ReadPod(&data, &st->num_mag_lo) ||
      !ReadPod(&data, &st->iv_sum)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeAvgState: truncated payload");
  }
  st->has_value = (flags & 1u) != 0;
  st->num_neg = (flags & 2u) != 0;
  return Status::Ok();
}

Status UpdateAvgBatch(const AggregateExecSpec& spec,
                      const std::vector<const Vector*>& arg_vecs,
                      size_t input_row_count, const uint32_t* row_indices,
                      size_t count, uint8_t* const* group_states,
                      uint8_t* single_state, size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr || spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const LogicalType arg_type = spec.arg_types[0];

  auto avg_int_kernel = [&]<typename ElemT>() -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      // `Int128` addition is associative and cannot overflow for `INT4`/`INT8`
      // within `int64_t` count limits, so a pure register loop is exact.
      Int128 local_sum = 0;
      size_t local_cnt = 0;
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        local_sum += static_cast<Int128>(data[phys]);
        ++local_cnt;
      }

      auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
      if (Status err = CheckedAddCount64(&st->count, local_cnt); !err.ok()) {
        return err;
      }
      st->int128_sum += local_sum;
      return Status::Ok();
    }

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      auto* st = reinterpret_cast<AvgState*>(group_states[i] + state_offset);
      if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "bigint out of range");
      }
      st->int128_sum += static_cast<Int128>(data[phys]);
    }
    return Status::Ok();
  };

  switch (arg_type.id) {
    case TypeId::INT4:
      return avg_int_kernel.template operator()<int32_t>();

    case TypeId::INT8:
      return avg_int_kernel.template operator()<int64_t>();

    case TypeId::FLOAT8: {
      const auto* data = fmt.GetData<double>();
      if (group_states == nullptr) {
        // Initialize directly from `*st` to preserve left-to-right overflow
        // and `-0.0` semantics identically to scalar `UpdateAvgState`.
        auto* st = reinterpret_cast<AvgState*>(single_state + state_offset);
        bool has_val = st->has_value;
        double acc = st->float_sum;
        int64_t cnt = st->count;

        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          if (__builtin_add_overflow(cnt, int64_t{1}, &cnt)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          const double v = data[phys];
          if (!has_val) {
            acc = v;
            has_val = true;
          } else if (Status err = CheckedAddFloat8(acc, v, &acc); !err.ok()) {
            return err;
          }
        }

        st->has_value = has_val;
        st->float_sum = acc;
        st->count = cnt;
        return Status::Ok();
      }

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<AvgState*>(group_states[i] + state_offset);
        if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        const double v = data[phys];
        if (!st->has_value) {
          st->float_sum = v;
          st->has_value = true;
        } else if (Status err =
                       CheckedAddFloat8(st->float_sum, v, &st->float_sum);
                   !err.ok()) {
          return err;
        }
      }
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      const auto* data = fmt.GetData<Int128>();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<AvgState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        bool val_neg = false;
        UInt128 val_mag = 0;
        SplitSignedNumeric(data[phys], &val_neg, &val_mag);
        AccumulateSigned256(val_neg, /*val_hi=*/0, val_mag, &st->num_neg,
                            &st->num_mag_hi, &st->num_mag_lo);
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      const auto* data = fmt.GetData<PgInterval>();
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st = reinterpret_cast<AvgState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        if (st->count == 0) {
          st->iv_sum = data[phys];
          st->count = 1;
        } else {
          auto added = datetime_utils::AddIntervals(st->iv_sum, data[phys]);
          if (!added.ok()) {
            return added.status();
          }
          if (__builtin_add_overflow(st->count, int64_t{1}, &st->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          st->iv_sum = added.value();
        }
      }
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "AVG unsupported for type " + arg_type.Name());
  }
}

Status CombineAvgBatch(const AggregateExecSpec& spec,
                       const uint8_t* const* src_group_states,
                       uint8_t* const* dst_group_states, size_t count,
                       size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }
  if (spec.arg_types.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AVG::CombineBatch missing argument type");
  }

  switch (spec.arg_types[0].id) {
    case TypeId::INT4:
    case TypeId::INT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
        if (src->count == 0) {
          continue;
        }
        auto* dst =
            reinterpret_cast<AvgState*>(dst_group_states[i] + state_offset);
        if (dst->count == 0) {
          *dst = *src;
        } else {
          if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          dst->int128_sum += src->int128_sum;
        }
      }
      return Status::Ok();

    case TypeId::FLOAT8:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
        if (src->count == 0) {
          continue;
        }
        auto* dst =
            reinterpret_cast<AvgState*>(dst_group_states[i] + state_offset);
        if (dst->count == 0) {
          *dst = *src;
        } else {
          if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          if (Status err = CheckedAddFloat8(dst->float_sum, src->float_sum,
                                            &dst->float_sum);
              !err.ok()) {
            return err;
          }
        }
      }
      return Status::Ok();

    case TypeId::NUMERIC:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
        if (src->count == 0) {
          continue;
        }
        auto* dst =
            reinterpret_cast<AvgState*>(dst_group_states[i] + state_offset);
        if (dst->count == 0) {
          *dst = *src;
        } else {
          if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          AccumulateSigned256(src->num_neg, src->num_mag_hi, src->num_mag_lo,
                              &dst->num_neg, &dst->num_mag_hi,
                              &dst->num_mag_lo);
        }
      }
      return Status::Ok();

    case TypeId::INTERVAL:
      for (size_t i = 0; i < count; ++i) {
        const auto* src = reinterpret_cast<const AvgState*>(
            src_group_states[i] + state_offset);
        if (src->count == 0) {
          continue;
        }
        auto* dst =
            reinterpret_cast<AvgState*>(dst_group_states[i] + state_offset);
        if (dst->count == 0) {
          *dst = *src;
        } else {
          if (__builtin_add_overflow(dst->count, src->count, &dst->count)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          auto added = datetime_utils::AddIntervals(dst->iv_sum, src->iv_sum);
          if (!added.ok()) {
            return added.status();
          }
          dst->iv_sum = added.value();
        }
      }
      return Status::Ok();

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "AVG::CombineBatch unexpected argument type");
  }
}

// -----------------------------------------------------------------------------
// 4. MIN & MAX (All Ordered SQL Scalar Types, Non-Trivial State with Destroy)
// -----------------------------------------------------------------------------

struct MinMaxState {
  std::optional<Value> val;
};

Result<std::unique_ptr<BoundExpr>> BindMinMaxAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;
  if (arg_type.id == TypeId::INVALID) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + fc.func_name + "(" + arg_type.Name() +
                             ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, arg_type, std::move(args));
}

void InitMinMaxState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) MinMaxState{};
}

void DestroyMinMaxState(const AggregateExecSpec& /*spec*/,
                        uint8_t* state) noexcept {
  reinterpret_cast<MinMaxState*>(state)->~MinMaxState();
}

template <bool IsMin>
Status UpdateMinMaxState(const AggregateExecSpec& /*spec*/,
                         const std::vector<const Vector*>& arg_vecs,
                         size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MIN/MAX aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<MinMaxState*>(state);
  Value v = arg_vecs[0]->GetValue(row_idx);
  if (!st->val.has_value()) {
    st->val = std::move(v);
    return Status::Ok();
  }

  const int cmp = CompareNonNullPgValues(v, *st->val);
  if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
    st->val = std::move(v);
  }
  return Status::Ok();
}

template <bool IsMin>
Status CombineMinMaxState(const AggregateExecSpec& /*spec*/,
                          const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const MinMaxState*>(src_state);
  auto* dst = reinterpret_cast<MinMaxState*>(dst_state);
  if (!src->val.has_value()) {
    return Status::Ok();
  }
  if (!dst->val.has_value()) {
    dst->val = src->val;
    return Status::Ok();
  }

  const int cmp = CompareNonNullPgValues(*src->val, *dst->val);
  if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
    dst->val = src->val;
  }
  return Status::Ok();
}

Result<Value> FinalizeMinMaxState(const AggregateExecSpec& spec,
                                  const uint8_t* state) {
  const auto* st = reinterpret_cast<const MinMaxState*>(state);
  if (!st->val.has_value()) {
    return Value::Null(spec.return_type);
  }
  return *st->val;
}

Status SerializeMinMaxState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const MinMaxState*>(state);
  const uint8_t has_val = st->val.has_value() ? 1 : 0;
  AppendPod(out, has_val);
  if (st->val.has_value()) {
    return SerializeNonNullValue(*st->val, out);
  }
  return Status::Ok();
}

Status DeserializeMinMaxState(const AggregateExecSpec& spec,
                              std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<MinMaxState*>(state);
  uint8_t has_val = 0;
  if (!ReadPod(&data, &has_val)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeMinMaxState: truncated payload");
  }
  if (has_val == 0) {
    st->val.reset();
    return Status::Ok();
  }
  auto val_res = DeserializeNonNullValue(&data, spec.return_type);
  if (!val_res.ok()) {
    return val_res.status();
  }
  st->val = std::move(val_res).value();
  return Status::Ok();
}

template <bool IsMin>
Status UpdateMinMaxBatch(const AggregateExecSpec& /*spec*/,
                         const std::vector<const Vector*>& arg_vecs,
                         size_t input_row_count, const uint32_t* row_indices,
                         size_t count, uint8_t* const* group_states,
                         uint8_t* single_state, size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MIN/MAX aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;

  auto is_better = [](int cmp) noexcept {
    return IsMin ? (cmp < 0) : (cmp > 0);
  };

  // Generic primitive kernel: scans single-target batches purely in registers
  // (constructing at most ONE `Value` per batch) and avoids constructing
  // `Value` on non-improving rows in grouped scatter mode.
  auto minmax_primitive = [&]<typename ElemT, typename CmpFn, typename ExtractFn,
                              typename MakeValFn>(
                              CmpFn cmp_fn, ExtractFn extract_fn,
                              MakeValFn make_val_fn) -> Status {
    const auto* data = fmt.GetData<ElemT>();
    if (group_states == nullptr) {
      bool found = false;
      ElemT best{};

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        const ElemT v = data[phys];
        if (!found || is_better(cmp_fn(v, best))) {
          best = v;
          found = true;
        }
      }

      if (found) {
        auto* st =
            reinterpret_cast<MinMaxState*>(single_state + state_offset);
        if (!st->val.has_value() ||
            is_better(cmp_fn(best, extract_fn(*st->val)))) {
          st->val = make_val_fn(best);
        }
      }
      return Status::Ok();
    }

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      auto* st =
          reinterpret_cast<MinMaxState*>(group_states[i] + state_offset);
      const ElemT v = data[phys];
      if (!st->val.has_value() || is_better(cmp_fn(v, extract_fn(*st->val)))) {
        st->val = make_val_fn(v);
      }
    }
    return Status::Ok();
  };

  auto cmp_ordered = [](auto a, auto b) noexcept -> int {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  };

  switch (vec.type().id) {
    case TypeId::BOOLEAN:
      return minmax_primitive.template operator()<uint8_t>(
          [](uint8_t a, uint8_t b) noexcept {
            const int ba = (a != 0) ? 1 : 0;
            const int bb = (b != 0) ? 1 : 0;
            return ba - bb;
          },
          [](const Value& v) {
            return static_cast<uint8_t>(v.GetBool() ? 1 : 0);
          },
          [](uint8_t b) { return Value::MakeBool(b != 0); });

    case TypeId::INT4:
      return minmax_primitive.template operator()<int32_t>(
          cmp_ordered, [](const Value& v) { return v.GetInt4(); },
          [](int32_t x) { return Value::MakeInt4(x); });

    case TypeId::DATE:
      return minmax_primitive.template operator()<int32_t>(
          cmp_ordered, [](const Value& v) { return v.GetDate(); },
          [](int32_t x) { return Value::MakeDate(x); });

    case TypeId::INT8:
      return minmax_primitive.template operator()<int64_t>(
          cmp_ordered, [](const Value& v) { return v.GetInt8(); },
          [](int64_t x) { return Value::MakeInt8(x); });

    case TypeId::TIMESTAMP:
      return minmax_primitive.template operator()<int64_t>(
          cmp_ordered, [](const Value& v) { return v.GetTimestamp(); },
          [](int64_t x) { return Value::MakeTimestamp(x); });

    case TypeId::TIMESTAMPTZ:
      return minmax_primitive.template operator()<int64_t>(
          cmp_ordered, [](const Value& v) { return v.GetTimestampTz(); },
          [](int64_t x) { return Value::MakeTimestampTz(x); });

    case TypeId::FLOAT8:
      return minmax_primitive.template operator()<double>(
          CompareFloat8Pg, [](const Value& v) { return v.GetFloat8(); },
          [](double x) { return Value::MakeFloat8(x); });

    case TypeId::NUMERIC: {
      if (vec.type().precision > 0) {
        const uint8_t prec = vec.type().precision;
        const uint8_t scale = vec.type().scale;
        return minmax_primitive.template operator()<Int128>(
            cmp_ordered, [](const Value& v) { return v.GetNumeric(); },
            [prec, scale](Int128 x) {
              return Value::MakeNumeric(x, prec, scale);
            });
      }

      // Unparameterized `NUMERIC(0, 0)` cannot call `Value::MakeNumeric`
      // (which asserts `precision >= 1`); materialize winning rows through
      // `vec.GetValue(r)` so `Value::type()` matches scalar `UpdateMinMaxState`
      // bit-for-bit without normalizing `(0, 0)` to `(18, 6)`.
      const auto* data = fmt.GetData<Int128>();
      if (group_states == nullptr) {
        bool found = false;
        Int128 best = 0;
        size_t best_r = 0;

        for (size_t i = 0; i < count; ++i) {
          const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
          const uint32_t phys = sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            continue;
          }
          const Int128 v = data[phys];
          if (!found || is_better(cmp_ordered(v, best))) {
            best = v;
            best_r = r;
            found = true;
          }
        }

        if (found) {
          auto* st =
              reinterpret_cast<MinMaxState*>(single_state + state_offset);
          if (!st->val.has_value() ||
              is_better(cmp_ordered(best, st->val->GetNumeric()))) {
            st->val = vec.GetValue(best_r);
          }
        }
        return Status::Ok();
      }

      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        auto* st =
            reinterpret_cast<MinMaxState*>(group_states[i] + state_offset);
        const Int128 v = data[phys];
        if (!st->val.has_value() ||
            is_better(cmp_ordered(v, st->val->GetNumeric()))) {
          st->val = vec.GetValue(r);
        }
      }
      return Status::Ok();
    }

    case TypeId::INTERVAL:
      return minmax_primitive.template operator()<PgInterval>(
          ComparePgInterval, [](const Value& v) { return v.GetInterval(); },
          [](const PgInterval& x) { return Value::MakeInterval(x); });

    case TypeId::UUID:
      return minmax_primitive.template operator()<PgUuid>(
          ComparePgUuid, [](const Value& v) { return v.GetUuid(); },
          [](const PgUuid& x) { return Value::MakeUuid(x); });

    case TypeId::TEXT:
      return minmax_primitive.template operator()<std::string_view>(
          CompareUnsignedBytesSafe,
          [](const Value& v) -> std::string_view { return v.GetText(); },
          [](std::string_view sv) { return Value::MakeText(std::string(sv)); });

    case TypeId::BYTEA:
      return minmax_primitive.template operator()<std::string_view>(
          CompareUnsignedBytesSafe,
          [](const Value& v) -> std::string_view { return v.GetBytea(); },
          [](std::string_view sv) {
            return Value::MakeBytea(std::string(sv));
          });

    case TypeId::JSONB:
      return minmax_primitive.template operator()<std::string_view>(
          jsonb::CompareJsonbText,
          [](const Value& v) -> std::string_view { return v.GetJsonb(); },
          [](std::string_view sv) {
            return Value::MakeJsonb(std::string(sv));
          });

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      // Composite `GetValue` takes the *logical* row index `r` (not `phys`) so
      // `DICTIONARY` selections apply once.
      for (size_t i = 0; i < count; ++i) {
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        if (!all_valid && !fmt.IsValid(sel[r])) {
          continue;
        }
        auto* st = reinterpret_cast<MinMaxState*>(
            ((group_states != nullptr) ? group_states[i] : single_state) +
            state_offset);
        Value v = vec.GetValue(r);
        if (!st->val.has_value() ||
            is_better(CompareNonNullPgValues(v, *st->val))) {
          st->val = std::move(v);
        }
      }
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Ok();
  }
  return Status::Ok();
}

template <bool IsMin>
Status CombineMinMaxBatch(const AggregateExecSpec& /*spec*/,
                          const uint8_t* const* src_group_states,
                          uint8_t* const* dst_group_states, size_t count,
                          size_t state_offset) {
  for (size_t i = 0; i < count; ++i) {
    const auto* src = reinterpret_cast<const MinMaxState*>(
        src_group_states[i] + state_offset);
    if (!src->val.has_value()) {
      continue;
    }
    auto* dst =
        reinterpret_cast<MinMaxState*>(dst_group_states[i] + state_offset);
    if (!dst->val.has_value()) {
      dst->val = src->val;
      continue;
    }
    const int cmp = CompareNonNullPgValues(*src->val, *dst->val);
    if ((IsMin && cmp < 0) || (!IsMin && cmp > 0)) {
      dst->val = src->val;
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 5. STRING_AGG(value, delimiter) (Non-Trivial State with Associative Combine)
// -----------------------------------------------------------------------------

struct StringAggState {
  bool has_value = false;
  bool has_first_delim = false;
  std::string first_delim;
  std::string acc;
};

Result<std::unique_ptr<BoundExpr>> BindStringAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.agg_star) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(*) does not exist");
  }

  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function string_agg expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  BindContext arg_ctx = MakeAggArgContext(ctx);
  auto val_res = BindExpr(*fc.args[0], arg_ctx, LogicalType{TypeId::TEXT});
  if (!val_res.ok()) {
    return val_res.status();
  }
  auto sep_res = BindExpr(*fc.args[1], arg_ctx, LogicalType{TypeId::TEXT});
  if (!sep_res.ok()) {
    return sep_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(2);
  args.push_back(
      EnsureCast(std::move(val_res.value()), LogicalType{TypeId::TEXT}));
  args.push_back(
      EnsureCast(std::move(sep_res.value()), LogicalType{TypeId::TEXT}));
  return MakeBoundAgg(self, LogicalType{TypeId::TEXT}, std::move(args));
}

void InitStringAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) StringAggState{};
}

void DestroyStringAggState(const AggregateExecSpec& /*spec*/,
                           uint8_t* state) noexcept {
  reinterpret_cast<StringAggState*>(state)->~StringAggState();
}

Status UpdateStringAggState(const AggregateExecSpec& /*spec*/,
                            const std::vector<const Vector*>& arg_vecs,
                            size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "STRING_AGG aggregate missing value vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<StringAggState*>(state);
  const std::string_view val = arg_vecs[0]->GetText(row_idx);
  const Vector* delim_vec = (arg_vecs.size() > 1) ? arg_vecs[1] : nullptr;
  const bool has_delim = (delim_vec != nullptr && !delim_vec->IsNull(row_idx));

  if (!st->has_value) {
    st->acc.assign(val.data(), val.size());
    st->has_value = true;
    // Capture the delimiter from the first non-NULL row of this partial state
    // so `Combine(src, dst)` joins partition boundaries with exact fidelity.
    if (has_delim) {
      const std::string_view d = delim_vec->GetText(row_idx);
      st->first_delim.assign(d.data(), d.size());
      st->has_first_delim = true;
    }
  } else {
    if (has_delim) {
      const std::string_view d = delim_vec->GetText(row_idx);
      st->acc.append(d.data(), d.size());
    }
    st->acc.append(val.data(), val.size());
  }

  return Status::Ok();
}

Status CombineStringAggState(const AggregateExecSpec& /*spec*/,
                             const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const StringAggState*>(src_state);
  auto* dst = reinterpret_cast<StringAggState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }
  if (!dst->has_value) {
    *dst = *src;
    return Status::Ok();
  }

  if (src->has_first_delim) {
    dst->acc.append(src->first_delim);
  }
  dst->acc.append(src->acc);
  return Status::Ok();
}

Result<Value> FinalizeStringAggState(const AggregateExecSpec& spec,
                                     const uint8_t* state) {
  const auto* st = reinterpret_cast<const StringAggState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return Value::MakeText(st->acc);
}

Status SerializeStringAggState(const AggregateExecSpec& /*spec*/,
                               const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const StringAggState*>(state);
  const uint8_t flags = static_cast<uint8_t>((st->has_value ? 1u : 0u) |
                                             (st->has_first_delim ? 2u : 0u));
  AppendPod(out, flags);
  if (st->has_value) {
    if (st->has_first_delim) {
      AppendBytes(out, st->first_delim);
    }
    AppendBytes(out, st->acc);
  }
  return Status::Ok();
}

Status DeserializeStringAggState(const AggregateExecSpec& /*spec*/,
                                 std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<StringAggState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &flags)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStringAggState: truncated flags");
  }
  st->has_value = (flags & 1u) != 0;
  st->has_first_delim = (flags & 2u) != 0;
  if (!st->has_value) {
    st->first_delim.clear();
    st->acc.clear();
    return Status::Ok();
  }
  if (st->has_first_delim) {
    if (!ReadBytes(&data, &st->first_delim)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeStringAggState: truncated first_delim");
    }
  } else {
    st->first_delim.clear();
  }
  if (!ReadBytes(&data, &st->acc)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStringAggState: truncated acc");
  }
  return Status::Ok();
}

uint64_t DynamicBytesStringAggState(const AggregateExecSpec& /*spec*/,
                                    const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const StringAggState*>(state);
  return static_cast<uint64_t>(st->acc.capacity() + st->first_delim.capacity());
}

// -----------------------------------------------------------------------------
// 6. BOOL_AND (alias EVERY) & BOOL_OR
// -----------------------------------------------------------------------------

struct BoolAggState {
  bool has_value = false;
  bool acc = false;
};

Result<std::unique_ptr<BoundExpr>> BindBoolAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  auto arg_res = BindUnaryAggArg(fc, ctx, LogicalType{TypeId::BOOLEAN});
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;

  if (arg_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  if (arg_type.id != TypeId::BOOLEAN && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arg), LogicalType{TypeId::BOOLEAN}));
  return MakeBoundAgg(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

void InitBoolAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) BoolAggState{};
}

template <bool IsAnd>
Status UpdateBoolAggState(const AggregateExecSpec& /*spec*/,
                          const std::vector<const Vector*>& arg_vecs,
                          size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BOOL_AND/BOOL_OR aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  auto* st = reinterpret_cast<BoolAggState*>(state);
  const bool v = arg_vecs[0]->GetBool(row_idx);
  if (!st->has_value) {
    st->acc = v;
    st->has_value = true;
  } else {
    st->acc = IsAnd ? (st->acc && v) : (st->acc || v);
  }
  return Status::Ok();
}

template <bool IsAnd>
Status CombineBoolAggState(const AggregateExecSpec& /*spec*/,
                           const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const BoolAggState*>(src_state);
  auto* dst = reinterpret_cast<BoolAggState*>(dst_state);
  if (!src->has_value) {
    return Status::Ok();
  }
  if (!dst->has_value) {
    *dst = *src;
    return Status::Ok();
  }

  dst->acc = IsAnd ? (dst->acc && src->acc) : (dst->acc || src->acc);
  return Status::Ok();
}

Result<Value> FinalizeBoolAggState(const AggregateExecSpec& spec,
                                   const uint8_t* state) {
  const auto* st = reinterpret_cast<const BoolAggState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return Value::MakeBool(st->acc);
}

Status SerializeBoolAggState(const AggregateExecSpec& /*spec*/,
                             const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const BoolAggState*>(state);
  const uint8_t flags = static_cast<uint8_t>((st->has_value ? 1u : 0u) |
                                             (st->acc ? 2u : 0u));
  AppendPod(out, flags);
  return Status::Ok();
}

Status DeserializeBoolAggState(const AggregateExecSpec& /*spec*/,
                               std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<BoolAggState*>(state);
  uint8_t flags = 0;
  if (!ReadPod(&data, &flags)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeBoolAggState: truncated payload");
  }
  st->has_value = (flags & 1u) != 0;
  st->acc = (flags & 2u) != 0;
  return Status::Ok();
}

template <bool IsAnd>
Status UpdateBoolAggBatch(const AggregateExecSpec& /*spec*/,
                          const std::vector<const Vector*>& arg_vecs,
                          size_t input_row_count, const uint32_t* row_indices,
                          size_t count, uint8_t* const* group_states,
                          uint8_t* single_state, size_t state_offset) {
  if (count == 0) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BOOL_AND/BOOL_OR aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const auto* data = fmt.GetData<uint8_t>();

  if (group_states == nullptr) {
    auto* st = reinterpret_cast<BoolAggState*>(single_state + state_offset);
    // Only short-circuit upfront when the absorbing value (`false` for AND,
    // `true` for OR) has ALREADY been observed on a valid row!
    if (st->has_value && st->acc == !IsAnd) {
      return Status::Ok();
    }

    bool has_val = st->has_value;
    bool acc = has_val ? st->acc : IsAnd;

    for (size_t i = 0; i < count; ++i) {
      const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
      const uint32_t phys = sel[r];
      if (!all_valid && !fmt.IsValid(phys)) {
        continue;
      }
      const bool v = (data[phys] != 0);
      has_val = true;
      if (v == !IsAnd) {
        acc = !IsAnd;
        break;
      }
    }

    st->has_value = has_val;
    st->acc = acc;
    return Status::Ok();
  }

  for (size_t i = 0; i < count; ++i) {
    const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
    const uint32_t phys = sel[r];
    if (!all_valid && !fmt.IsValid(phys)) {
      continue;
    }
    auto* st =
        reinterpret_cast<BoolAggState*>(group_states[i] + state_offset);
    const bool v = (data[phys] != 0);
    if (!st->has_value) {
      st->acc = v;
      st->has_value = true;
    } else {
      st->acc = IsAnd ? (st->acc && v) : (st->acc || v);
    }
  }
  return Status::Ok();
}

template <bool IsAnd>
Status CombineBoolAggBatch(const AggregateExecSpec& /*spec*/,
                           const uint8_t* const* src_group_states,
                           uint8_t* const* dst_group_states, size_t count,
                           size_t state_offset) {
  for (size_t i = 0; i < count; ++i) {
    const auto* src = reinterpret_cast<const BoolAggState*>(
        src_group_states[i] + state_offset);
    if (!src->has_value) {
      continue;
    }
    auto* dst =
        reinterpret_cast<BoolAggState*>(dst_group_states[i] + state_offset);
    if (!dst->has_value) {
      *dst = *src;
    } else {
      dst->acc = IsAnd ? (dst->acc && src->acc) : (dst->acc || src->acc);
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. ARRAY_AGG(expr) (Collects All Elements Including NULLs; Empty -> SQL NULL)
// -----------------------------------------------------------------------------

uint64_t EstimateValueHeapBytes(const Value& val) noexcept {
  if (val.IsNull()) {
    return 0;
  }
  switch (val.Type().id) {
    case TypeId::TEXT:
      return static_cast<uint64_t>(val.GetText().size());
    case TypeId::BYTEA:
      return static_cast<uint64_t>(val.GetBytea().size());
    case TypeId::JSONB:
      return static_cast<uint64_t>(val.GetJsonb().size());
    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      uint64_t total = static_cast<uint64_t>(elems.capacity()) * sizeof(Value);
      for (const Value& e : elems) {
        total += EstimateValueHeapBytes(e);
      }
      return total;
    }
    case TypeId::STRUCT: {
      const auto& fields = val.GetStruct();
      uint64_t total = static_cast<uint64_t>(fields.capacity()) * sizeof(Value);
      for (const Value& f : fields) {
        total += EstimateValueHeapBytes(f);
      }
      return total;
    }
    default:
      return 0;
  }
}

struct ArrayAggState {
  std::vector<Value> elems;
  uint64_t payload_bytes = 0;
};

Result<std::unique_ptr<BoundExpr>> BindArrayAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  const LogicalType elem_hint =
      (expected_type.id == TypeId::ARRAY) ? expected_type.ArrayElemType()
                                          : LogicalType{TypeId::INVALID};
  auto arg_res = BindUnaryAggArg(fc, ctx, elem_hint);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  LogicalType elem_type = arg->return_type;
  if (elem_type.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_agg(" + elem_type.Name() + ") does not exist");
  }

  if (elem_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  if (elem_type.id == TypeId::SQL_NULL) {
    elem_type = (elem_hint.id != TypeId::INVALID &&
                 elem_hint.id != TypeId::SQL_NULL)
                    ? elem_hint
                    : LogicalType{TypeId::TEXT};
    arg = EnsureCast(std::move(arg), elem_type);
  }

  const LogicalType ret_type = LogicalType::Array(elem_type);
  if (ret_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array nesting depth {} exceeds maximum {}",
                          ret_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}

void InitArrayAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) ArrayAggState{};
}

void DestroyArrayAggState(const AggregateExecSpec& /*spec*/,
                          uint8_t* state) noexcept {
  reinterpret_cast<ArrayAggState*>(state)->~ArrayAggState();
}

Status UpdateArrayAggState(const AggregateExecSpec& spec,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ARRAY_AGG aggregate missing argument vector");
  }
  auto* st = reinterpret_cast<ArrayAggState*>(state);
  const LogicalType elem_type = (spec.return_type.id == TypeId::ARRAY)
                                    ? spec.return_type.ArrayElemType()
                                    : LogicalType{TypeId::TEXT};

  // PostgreSQL `array_agg` collects EVERY input row including SQL NULLs.
  if (arg_vecs[0]->IsNull(row_idx)) {
    st->elems.push_back(Value::Null(elem_type));
  } else {
    Value v = arg_vecs[0]->GetValue(row_idx);
    st->payload_bytes += EstimateValueHeapBytes(v);
    st->elems.push_back(std::move(v));
  }
  return Status::Ok();
}

Status CombineArrayAggState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const ArrayAggState*>(src_state);
  auto* dst = reinterpret_cast<ArrayAggState*>(dst_state);
  if (src->elems.empty()) {
    return Status::Ok();
  }
  dst->elems.reserve(dst->elems.size() + src->elems.size());
  dst->elems.insert(dst->elems.end(), src->elems.begin(), src->elems.end());
  dst->payload_bytes += src->payload_bytes;
  return Status::Ok();
}

Result<Value> FinalizeArrayAggState(const AggregateExecSpec& spec,
                                    const uint8_t* state) {
  const auto* st = reinterpret_cast<const ArrayAggState*>(state);
  if (st->elems.empty()) {
    return Value::Null(spec.return_type);
  }
  return Value::MakeArray(spec.return_type, st->elems);
}

Status SerializeArrayAggState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const ArrayAggState*>(state);
  const uint32_t count = static_cast<uint32_t>(st->elems.size());
  AppendPod(out, count);
  for (const Value& elem : st->elems) {
    const uint8_t is_null = elem.IsNull() ? 1u : 0u;
    AppendPod(out, is_null);
    if (!elem.IsNull()) {
      if (Status st_ser = SerializeNonNullValue(elem, out); !st_ser.ok()) {
        return st_ser;
      }
    }
  }
  return Status::Ok();
}

Status DeserializeArrayAggState(const AggregateExecSpec& spec,
                                std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<ArrayAggState*>(state);
  uint32_t count = 0;
  if (!ReadPod(&data, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeArrayAggState: truncated count");
  }
  const LogicalType elem_type = (spec.return_type.id == TypeId::ARRAY)
                                    ? spec.return_type.ArrayElemType()
                                    : LogicalType{TypeId::TEXT};

  st->elems.clear();
  st->elems.reserve(count);
  st->payload_bytes = 0;

  for (uint32_t i = 0; i < count; ++i) {
    uint8_t is_null = 0;
    if (!ReadPod(&data, &is_null)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeArrayAggState: truncated null flag");
    }
    if (is_null != 0) {
      st->elems.push_back(Value::Null(elem_type));
      continue;
    }
    auto elem_res = DeserializeNonNullValue(&data, elem_type);
    if (!elem_res.ok()) {
      return elem_res.status();
    }
    st->payload_bytes += EstimateValueHeapBytes(elem_res.value());
    st->elems.push_back(std::move(elem_res).value());
  }
  return Status::Ok();
}

uint64_t DynamicBytesArrayAggState(const AggregateExecSpec& /*spec*/,
                                   const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const ArrayAggState*>(state);
  return static_cast<uint64_t>(st->elems.capacity()) * sizeof(Value) +
         st->payload_bytes;
}

// -----------------------------------------------------------------------------
// 9. ANY_VALUE (`anyelement -> anyelement`, PostgreSQL 16 standard)
// -----------------------------------------------------------------------------
//
// Captures the first non-NULL input value observed per group in O(1) with zero
// value comparisons, skipping all subsequent inputs once `has_value == true`.
// Supports every RockSQL `LogicalType` (scalars, `NUMERIC`, `TEXT`, `JSONB`,
// `ARRAY`, `STRUCT`), parallel `Combine`, and `work_mem` HashAgg spill.
// Also serves as the zero-comparison carrier for Phase 4.2b `GROUP BY`
// functional-dependency key pruning.

struct AnyValueState {
  bool has_value = false;
  Value val;
  uint64_t payload_bytes = 0;
};

Result<std::unique_ptr<BoundExpr>> BindAnyValueAgg(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  auto arg_res = BindUnaryAggArg(fc, ctx, expected_type);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  LogicalType ret_type = arg->return_type;
  if (ret_type.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function any_value(" + ret_type.Name() + ") does not exist");
  }

  if (ret_type.id == TypeId::SQL_NULL && ContainsUnresolvedParam(*arg)) {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(arg));
    return MakeBoundAgg(self, LogicalType{TypeId::SQL_NULL}, std::move(args));
  }

  if (ret_type.id == TypeId::SQL_NULL) {
    ret_type = (expected_type.id != TypeId::INVALID &&
                expected_type.id != TypeId::SQL_NULL)
                   ? expected_type
                   : LogicalType{TypeId::TEXT};
    arg = EnsureCast(std::move(arg), ret_type);
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeBoundAgg(self, ret_type, std::move(args));
}

void InitAnyValueState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) AnyValueState{};
}

void DestroyAnyValueState(const AggregateExecSpec& /*spec*/,
                          uint8_t* state) noexcept {
  reinterpret_cast<AnyValueState*>(state)->~AnyValueState();
}

Status UpdateAnyValueState(const AggregateExecSpec& /*spec*/,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ANY_VALUE aggregate missing argument vector");
  }

  auto* st = reinterpret_cast<AnyValueState*>(state);
  if (st->has_value || arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }

  st->val = arg_vecs[0]->GetValue(row_idx);
  st->payload_bytes = EstimateValueHeapBytes(st->val);
  st->has_value = true;
  return Status::Ok();
}

Status CombineAnyValueState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const AnyValueState*>(src_state);
  auto* dst = reinterpret_cast<AnyValueState*>(dst_state);
  if (!dst->has_value && src->has_value) {
    dst->val = src->val;
    dst->payload_bytes = src->payload_bytes;
    dst->has_value = true;
  }
  return Status::Ok();
}

Result<Value> FinalizeAnyValueState(const AggregateExecSpec& spec,
                                    const uint8_t* state) {
  const auto* st = reinterpret_cast<const AnyValueState*>(state);
  if (!st->has_value) {
    return Value::Null(spec.return_type);
  }
  return st->val;
}

Status SerializeAnyValueState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const AnyValueState*>(state);
  const uint8_t present = st->has_value ? 1u : 0u;
  AppendPod(out, present);
  if (st->has_value) {
    return SerializeNonNullValue(st->val, out);
  }
  return Status::Ok();
}

Status DeserializeAnyValueState(const AggregateExecSpec& spec,
                                std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<AnyValueState*>(state);
  uint8_t present = 0;
  if (!ReadPod(&data, &present)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeAnyValueState: truncated presence flag");
  }

  if (present == 0) {
    st->has_value = false;
    st->val = Value::Null(spec.return_type);
    st->payload_bytes = 0;
    return Status::Ok();
  }

  auto val_res = DeserializeNonNullValue(&data, spec.return_type);
  if (!val_res.ok()) {
    return val_res.status();
  }
  st->val = std::move(val_res).value();
  st->payload_bytes = EstimateValueHeapBytes(st->val);
  st->has_value = true;
  return Status::Ok();
}

uint64_t DynamicBytesAnyValueState(const AggregateExecSpec& /*spec*/,
                                   const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const AnyValueState*>(state);
  return st->has_value ? st->payload_bytes : 0;
}

}  // namespace

// -----------------------------------------------------------------------------
// Aggregate Function Registrar Entry Point
// -----------------------------------------------------------------------------

void RegisterAggregateFunctions(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "count",
      .explain_name = "COUNT",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .allow_star = true,
      .state_size = sizeof(CountState),
      .state_align = alignof(CountState),
      .bind = &BindCountAgg,
      .init = &InitCountState,
      .update = &UpdateCountState,
      .combine = &CombineCountState,
      .finalize = &FinalizeCountState,
      .destroy = nullptr,
      .serialize = &SerializeCountState,
      .deserialize = &DeserializeCountState,
      .update_batch = &UpdateCountBatch,
      .combine_batch = &CombineCountBatch,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "sum",
      .explain_name = "SUM",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(SumState),
      .state_align = alignof(SumState),
      .bind = &BindSumAgg,
      .init = &InitSumState,
      .update = &UpdateSumState,
      .combine = &CombineSumState,
      .finalize = &FinalizeSumState,
      .destroy = nullptr,
      .serialize = &SerializeSumState,
      .deserialize = &DeserializeSumState,
      .update_batch = &UpdateSumBatch,
      .combine_batch = &CombineSumBatch,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "avg",
      .explain_name = "AVG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(AvgState),
      .state_align = alignof(AvgState),
      .bind = &BindAvgAgg,
      .init = &InitAvgState,
      .update = &UpdateAvgState,
      .combine = &CombineAvgState,
      .finalize = &FinalizeAvgState,
      .destroy = nullptr,
      .serialize = &SerializeAvgState,
      .deserialize = &DeserializeAvgState,
      .update_batch = &UpdateAvgBatch,
      .combine_batch = &CombineAvgBatch,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "min",
      .explain_name = "MIN",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(MinMaxState),
      .state_align = alignof(MinMaxState),
      .bind = &BindMinMaxAgg,
      .init = &InitMinMaxState,
      .update = &UpdateMinMaxState</*IsMin=*/true>,
      .combine = &CombineMinMaxState</*IsMin=*/true>,
      .finalize = &FinalizeMinMaxState,
      .destroy = &DestroyMinMaxState,
      .serialize = &SerializeMinMaxState,
      .deserialize = &DeserializeMinMaxState,
      .update_batch = &UpdateMinMaxBatch</*IsMin=*/true>,
      .combine_batch = &CombineMinMaxBatch</*IsMin=*/true>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "max",
      .explain_name = "MAX",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(MinMaxState),
      .state_align = alignof(MinMaxState),
      .bind = &BindMinMaxAgg,
      .init = &InitMinMaxState,
      .update = &UpdateMinMaxState</*IsMin=*/false>,
      .combine = &CombineMinMaxState</*IsMin=*/false>,
      .finalize = &FinalizeMinMaxState,
      .destroy = &DestroyMinMaxState,
      .serialize = &SerializeMinMaxState,
      .deserialize = &DeserializeMinMaxState,
      .update_batch = &UpdateMinMaxBatch</*IsMin=*/false>,
      .combine_batch = &CombineMinMaxBatch</*IsMin=*/false>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "string_agg",
      .explain_name = "STRING_AGG",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(StringAggState),
      .state_align = alignof(StringAggState),
      .bind = &BindStringAgg,
      .init = &InitStringAggState,
      .update = &UpdateStringAggState,
      .combine = &CombineStringAggState,
      .finalize = &FinalizeStringAggState,
      .destroy = &DestroyStringAggState,
      .serialize = &SerializeStringAggState,
      .deserialize = &DeserializeStringAggState,
      .dynamic_bytes = &DynamicBytesStringAggState,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "bool_and",
      .explain_name = "BOOL_AND",
      .aliases = {"every"},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(BoolAggState),
      .state_align = alignof(BoolAggState),
      .bind = &BindBoolAgg,
      .init = &InitBoolAggState,
      .update = &UpdateBoolAggState</*IsAnd=*/true>,
      .combine = &CombineBoolAggState</*IsAnd=*/true>,
      .finalize = &FinalizeBoolAggState,
      .destroy = nullptr,
      .serialize = &SerializeBoolAggState,
      .deserialize = &DeserializeBoolAggState,
      .update_batch = &UpdateBoolAggBatch</*IsAnd=*/true>,
      .combine_batch = &CombineBoolAggBatch</*IsAnd=*/true>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "bool_or",
      .explain_name = "BOOL_OR",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(BoolAggState),
      .state_align = alignof(BoolAggState),
      .bind = &BindBoolAgg,
      .init = &InitBoolAggState,
      .update = &UpdateBoolAggState</*IsAnd=*/false>,
      .combine = &CombineBoolAggState</*IsAnd=*/false>,
      .finalize = &FinalizeBoolAggState,
      .destroy = nullptr,
      .serialize = &SerializeBoolAggState,
      .deserialize = &DeserializeBoolAggState,
      .update_batch = &UpdateBoolAggBatch</*IsAnd=*/false>,
      .combine_batch = &CombineBoolAggBatch</*IsAnd=*/false>,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "array_agg",
      .explain_name = "ARRAY_AGG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(ArrayAggState),
      .state_align = alignof(ArrayAggState),
      .bind = &BindArrayAgg,
      .init = &InitArrayAggState,
      .update = &UpdateArrayAggState,
      .combine = &CombineArrayAggState,
      .finalize = &FinalizeArrayAggState,
      .destroy = &DestroyArrayAggState,
      .serialize = &SerializeArrayAggState,
      .deserialize = &DeserializeArrayAggState,
      .dynamic_bytes = &DynamicBytesArrayAggState,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "any_value",
      .explain_name = "ANY_VALUE",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(AnyValueState),
      .state_align = alignof(AnyValueState),
      .bind = &BindAnyValueAgg,
      .init = &InitAnyValueState,
      .update = &UpdateAnyValueState,
      .combine = &CombineAnyValueState,
      .finalize = &FinalizeAnyValueState,
      .destroy = &DestroyAnyValueState,
      .serialize = &SerializeAnyValueState,
      .deserialize = &DeserializeAnyValueState,
      .dynamic_bytes = &DynamicBytesAnyValueState,
  });
}

}  // namespace rocksql::function_detail
