// =============================================================================
// execution/operators/window.cpp — Streaming Partitioned Window Operator
// =============================================================================
//
// Implements `PhysicalWindowOperator` (a streaming `PhysicalOperator` wired
// directly into pipelines via `Execute` + `Drain` + `Close`):
//
//   1. Partition-by-Partition Streaming:
//      Ingests upstream rows until `partition_by` changes under PostgreSQL
//      `IS NOT DISTINCT FROM` (`RowLayout::EqualCompactRowRangeToVectors`),
//      evaluates the completed partition, emits `kStandardVectorSize` chunks
//      via `OperatorResult::HAVE_MORE_OUTPUT`, and immediately frees partition
//      RAM before starting the next partition. Final partition flushes in
//      `Drain()`.
//
//   2. Complete Frame Semantics (`ROWS`, `GROUPS`, `RANGE`) & 4 `EXCLUDE` Modes:
//      - `ROWS` and `GROUPS` offset bounds (INT8, rejecting NULL / `< 0` with
//        SQLSTATE `22013`).
//      - `RANGE` offset bounds over numeric (`INT4`, `INT8`, `FLOAT8`,
//        `NUMERIC`) and temporal (`DATE +/- INT/INTERVAL`,
//        `TIMESTAMP/TIMESTAMPTZ +/- INTERVAL`, `INTERVAL +/- INTERVAL`) types,
//        strictly isolating `NULL` rows from non-`NULL` offset searches and
//        validating negative/NULL/NaN offsets with SQLSTATE `22013`.
//      - All 4 `EXCLUDE` modes (`NO_OTHERS`, `CURRENT_ROW`, `GROUP`, `TIES`),
//        decomposing any frame `[lo, hi)` into 0..3 disjoint, strictly
//        left-to-right contiguous sub-intervals `[a_k, b_k)`.
//
//   3. All 11 Dedicated Functions & 3-Tier Window Aggregate Engine:
//      - Ranking & navigation: `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`
//        (`2201G` on `<= 0`), `PERCENT_RANK`, `CUME_DIST`, `LAG`, `LEAD`,
//        `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE` (`22014` on `<= 0`).
//      - Window aggregates (with optional `FILTER (WHERE ...)`):
//          * Fast Path 1 ($O(N)$): whole-partition `UNBOUNDED PRECEDING ..
//            UNBOUNDED FOLLOWING` (`EXCLUDE NO OTHERS`).
//          * Fast Path 2 ($O(N)$): monotonic prefix `UNBOUNDED PRECEDING ..
//            CURRENT ROW` (`EXCLUDE NO OTHERS`, both `ROWS` and peer-aware
//            `RANGE`/`GROUPS`).
//          * General Path ($O(N \log N)$): power-of-2 iterative bottom-up
//            **strict left-to-right Segment Tree** over
//            `AggregateFunction::{init, update, combine, finalize, destroy}`,
//            combining `left_nodes` ascending then `right_nodes` descending so
//            non-commutative aggregates (such as `STRING_AGG`) preserve exact
//            row order, with RAII `destroy` cleanup and `MemoryTracker`
//            accounting.
//
//   4. Oversized Single-Partition Spill (`SequentialSpillFile`):
//      When a single partition exceeds `work_mem`, resident tuples are flushed
//      to `SequentialSpillFile` and dropped from RAM. Streaming-eligible
//      windows evaluate in 2-pass $O(1)$-RAM streaming mode directly off disk;
//      general sliding/navigation frames reload & unlink cleanly. `Close()`
//      deterministically resets readers before unlinking spill files (even on
//      early `LIMIT` termination or error).
// =============================================================================

#include "execution/operators/window_setop_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/value.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;
constexpr int64_t kUsecsPerDay = 86400LL * 1'000'000LL;
constexpr uint64_t kMinWindowPageTargetBytes = 8ULL * 1024ULL;

// Process-wide monotonic worker sequence counter so parallel workers created
// via `PhysicalWindowOperator::CloneForWorker()` never collide on spill
// filenames inside a shared `spill_dir_`.
std::atomic<uint64_t> g_window_operator_seq{0};

// Helper extracting the `LogicalType` list from a vector of `BoundExpr`s.
std::vector<LogicalType> ExtractExprTypes(
    const std::vector<std::unique_ptr<BoundExpr>>& exprs) {
  std::vector<LogicalType> types;
  types.reserve(exprs.size());
  for (const auto& e : exprs) {
    types.push_back(e != nullptr ? e->return_type : LogicalType{TypeId::SQL_NULL});
  }
  return types;
}

std::vector<LogicalType> ExtractOrderTypes(
    const std::vector<BoundOrderByItem>& items) {
  std::vector<LogicalType> types;
  types.reserve(items.size());
  for (const BoundOrderByItem& ob : items) {
    types.push_back(ob.expr != nullptr ? ob.expr->return_type
                                       : LogicalType{TypeId::SQL_NULL});
  }
  return types;
}

std::vector<LogicalType> ExtractWindowTypes(
    const std::vector<std::unique_ptr<BoundWindowExpr>>& wins) {
  std::vector<LogicalType> types;
  types.reserve(wins.size());
  for (const auto& w : wins) {
    types.push_back(w != nullptr ? w->return_type : LogicalType{TypeId::SQL_NULL});
  }
  return types;
}

// Half-open row interval `[lo, hi)` within a partition (`0 <= lo < hi <= N`).
struct RowInterval {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

// Fixed-capacity small vector holding the 0..3 disjoint contiguous intervals
// produced by applying a `WindowFrameExclude` mode to a frame `[lo, hi)`.
struct FrameIntervals {
  RowInterval items[3];
  size_t count = 0;

  void Push(uint64_t a, uint64_t b) noexcept {
    if (a < b && count < 3) {
      items[count++] = RowInterval{a, b};
    }
  }

  [[nodiscard]] uint64_t TotalRows() const noexcept {
    uint64_t total = 0;
    for (size_t k = 0; k < count; ++k) {
      total += (items[k].hi - items[k].lo);
    }
    return total;
  }
};

// Applies PostgreSQL frame exclusion (`NO_OTHERS`, `CURRENT_ROW`, `GROUP`,
// `TIES`) to `[lo, hi)` for row `row_idx` with peer bounds `[p_lo, p_hi)`.
[[nodiscard]] FrameIntervals ApplyFrameExclude(
    uint64_t lo, uint64_t hi, uint64_t row_idx, uint64_t p_lo, uint64_t p_hi,
    WindowFrameExclude exclude) noexcept {
  FrameIntervals out;
  if (lo >= hi) {
    return out;
  }

  switch (exclude) {
    case WindowFrameExclude::NO_OTHERS:
      out.Push(lo, hi);
      return out;

    case WindowFrameExclude::CURRENT_ROW:
      out.Push(lo, std::min(hi, row_idx));
      out.Push(std::max(lo, row_idx + 1), hi);
      return out;

    case WindowFrameExclude::GROUP:
      out.Push(lo, std::min(hi, p_lo));
      out.Push(std::max(lo, p_hi), hi);
      return out;

    case WindowFrameExclude::TIES:
      // Exclude all peers of `row_idx` except `row_idx` itself (preserving
      // `row_idx` only when it fell inside `[lo, hi)`).
      out.Push(lo, std::min(hi, p_lo));
      if (lo <= row_idx && row_idx < hi) {
        out.Push(row_idx, row_idx + 1);
      }
      out.Push(std::max(lo, p_hi), hi);
      return out;
  }
  return out;
}

// Precomputed peer-group and NULL-slice metadata for a materialized partition.
struct PartitionPeerMeta {
  uint64_t row_count = 0;
  std::vector<uint64_t> peer_start;
  std::vector<uint64_t> peer_end;
  std::vector<uint64_t> peer_group_of;
  std::vector<uint64_t> group_starts;
  std::vector<uint64_t> group_ends;
  // For single-column `ORDER BY`, contiguous range of non-NULL rows in `[0, N)`.
  uint64_t non_null_begin = 0;
  uint64_t non_null_end = 0;
};

// Computes peer-group boundaries and non-NULL bounds for `N` rows.
PartitionPeerMeta BuildPartitionPeerMeta(
    uint64_t n, const TupleDataCollection* order_tuples,
    const RowLayout& order_layout, const std::vector<BoundOrderByItem>& order_by) {
  PartitionPeerMeta meta;
  meta.row_count = n;
  meta.peer_start.resize(n);
  meta.peer_end.resize(n);
  meta.peer_group_of.resize(n);

  if (n == 0) {
    return meta;
  }

  if (order_by.empty() || order_tuples == nullptr) {
    meta.group_starts.push_back(0);
    meta.group_ends.push_back(n);
    std::fill(meta.peer_start.begin(), meta.peer_start.end(), 0);
    std::fill(meta.peer_end.begin(), meta.peer_end.end(), n);
    std::fill(meta.peer_group_of.begin(), meta.peer_group_of.end(), 0);
    meta.non_null_begin = 0;
    meta.non_null_end = n;
    return meta;
  }

  uint64_t g_start = 0;
  uint64_t g_idx = 0;
  for (uint64_t i = 0; i < n; ++i) {
    if (i > 0 && !order_layout.EqualCompactRows(order_tuples->RowPtr(i - 1),
                                                order_tuples->RowPtr(i))) {
      meta.group_starts.push_back(g_start);
      meta.group_ends.push_back(i);
      for (uint64_t r = g_start; r < i; ++r) {
        meta.peer_start[r] = g_start;
        meta.peer_end[r] = i;
        meta.peer_group_of[r] = g_idx;
      }
      g_start = i;
      ++g_idx;
    }
  }
  meta.group_starts.push_back(g_start);
  meta.group_ends.push_back(n);
  for (uint64_t r = g_start; r < n; ++r) {
    meta.peer_start[r] = g_start;
    meta.peer_end[r] = n;
    meta.peer_group_of[r] = g_idx;
  }

  // Locate contiguous `[non_null_begin, non_null_end)` slice on `order_by[0]`
  // for `RANGE` offset binary searches (which strictly isolate NULL rows).
  if (order_by.size() == 1) {
    if (order_by[0].nulls_first) {
      uint64_t lo = 0;
      uint64_t hi = n;
      while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (RowLayout::IsNull(order_tuples->RowPtr(mid), 0)) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      meta.non_null_begin = lo;
      meta.non_null_end = n;
    } else {
      uint64_t lo = 0;
      uint64_t hi = n;
      while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (!RowLayout::IsNull(order_tuples->RowPtr(mid), 0)) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      meta.non_null_begin = 0;
      meta.non_null_end = lo;
    }
  }

  return meta;
}

// Evaluates a list of expressions across all `N` rows of `tuples` in vectorized
// `kStandardVectorSize` chunks, appending the evaluated columns into a compact
// `TupleDataCollection`.
Status EvalExprsOverCollection(
    const TupleDataCollection& tuples, const RowLayout& child_layout,
    const std::vector<const BoundExpr*>& exprs, const ExecContext* exec_ctx,
    MemoryTracker* tracker, std::unique_ptr<TupleDataCollection>* out_coll) {
  std::vector<LogicalType> col_types;
  col_types.reserve(exprs.size());
  for (const BoundExpr* e : exprs) {
    col_types.push_back(e != nullptr ? e->return_type
                                     : LogicalType{TypeId::SQL_NULL});
  }

  auto coll = std::make_unique<TupleDataCollection>(col_types, tracker);
  const uint64_t n = tuples.RowCount();
  if (n == 0 || exprs.empty()) {
    *out_coll = std::move(coll);
    return Status::Ok();
  }

  DataChunk batch;
  batch.Initialize(child_layout.types(), kStandardVectorSize);

  ExpressionExecutor exec(exec_ctx);
  for (const BoundExpr* e : exprs) {
    if (e == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "EvalExprsOverCollection encountered null expression");
    }
    exec.AddExpression(*e);
  }

  std::vector<Vector> eval_vecs;
  eval_vecs.reserve(exprs.size());
  for (const LogicalType& t : col_types) {
    eval_vecs.emplace_back(t, kStandardVectorSize);
  }

  uint64_t cursor = 0;
  while (cursor < n) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    batch.Reset();
    const size_t take = static_cast<size_t>(
        std::min<uint64_t>(kStandardVectorSize, n - cursor));
    tuples.GatherRangeToChunk(cursor, take, 0, child_layout.column_count(),
                              &batch);

    for (size_t c = 0; c < exprs.size(); ++c) {
      if (Status st = exec.EvaluateExpression(c, batch, &eval_vecs[c]);
          !st.ok()) {
        return st;
      }
    }

    for (size_t r = 0; r < take; ++r) {
      (void)coll->AppendRowFromVectors(eval_vecs, r);
    }

    // Drop any shallow shared references into `batch` before the next
    // iteration calls `batch.Reset()`.
    for (Vector& v : eval_vecs) {
      v.ReleaseSharedRef();
    }

    cursor += take;
  }

  *out_coll = std::move(coll);
  return Status::Ok();
}

// Reads a single `Value` from compact `row` column `col` in `layout`.
Value ReadCompactValue(const RowLayout& layout, const uint8_t* row,
                       size_t col) {
  const LogicalType t = layout.types()[col];
  if (RowLayout::IsNull(row, col)) {
    return Value::Null(t);
  }
  switch (t.id) {
    case TypeId::BOOLEAN:
      return Value::MakeBool(layout.GetBool(row, col));
    case TypeId::INT4:
      return Value::MakeInt4(layout.GetInt4(row, col));
    case TypeId::INT8:
      return Value::MakeInt8(layout.GetInt8(row, col));
    case TypeId::FLOAT8:
      return Value::MakeFloat8(layout.GetFloat8(row, col));
    case TypeId::NUMERIC:
      return Value::MakeNumeric(layout.GetNumeric(row, col), t.precision,
                                t.scale);
    case TypeId::TEXT:
      return Value::MakeText(std::string(layout.GetStringView(row, col)));
    case TypeId::BYTEA:
      return Value::MakeBytea(std::string(layout.GetStringView(row, col)));
    case TypeId::JSONB:
      return Value::MakeJsonb(std::string(layout.GetStringView(row, col)));
    case TypeId::DATE:
      return Value::MakeDate(layout.GetDate(row, col));
    case TypeId::TIMESTAMP:
      return Value::MakeTimestamp(layout.GetTimestamp(row, col));
    case TypeId::TIMESTAMPTZ:
      return Value::MakeTimestampTz(layout.GetTimestampTz(row, col));
    case TypeId::INTERVAL:
      return Value::MakeInterval(layout.GetInterval(row, col));
    case TypeId::UUID:
      return Value::MakeUuid(layout.GetUuid(row, col));
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      auto res = RowCodec::DecodeCompositeCell(t, layout.GetStringView(row, col));
      return res.ok() ? std::move(res).value() : Value::Null(t);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Value::Null(t);
  }
  return Value::Null(t);
}

// Helper computing `10^exp` as `Int128` for decimal rescaling (`exp <= 38`).
Int128 Pow10Int128(uint8_t exp) noexcept {
  Int128 p = 1;
  for (uint8_t i = 0; i < exp; ++i) {
    p *= 10;
  }
  return p;
}

// Helper computing `10^exp` as `long double` for unscaled numeric fallback
// comparisons when a probe value overflows `Int128` at `target_scale`.
long double Pow10LongDouble(uint8_t exp) noexcept {
  long double p = 1.0L;
  for (uint8_t i = 0; i < exp; ++i) {
    p *= 10.0L;
  }
  return p;
}

// Validates that a `RANGE` offset value is non-NULL, non-negative, and
// non-NaN, returning SQLSTATE `22013` (`INVALID_PRECEDING_OR_FOLLOWING_SIZE`)
// on violation.
Status ValidateRangeOffsetValue(const Value& off) {
  if (off.IsNull()) {
    return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                         "frame offset must not be null");
  }
  switch (off.Type().id) {
    case TypeId::INT4:
      if (off.GetInt4() < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    case TypeId::INT8:
      if (off.GetInt8() < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    case TypeId::FLOAT8: {
      const double d = off.GetFloat8();
      if (std::isnan(d) || d < 0.0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative or NaN");
      }
      return Status::Ok();
    }
    case TypeId::NUMERIC:
      if (off.GetNumeric() < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    case TypeId::INTERVAL:
      if (ComparePgInterval(off.GetInterval(), PgInterval{0, 0, 0}) < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    default:
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "unsupported RANGE frame offset type");
  }
}

// Converts an exact numeric value (`INT4`, `INT8`, `NUMERIC`) to `double`.
double NumericToDouble(const Value& v) noexcept {
  switch (v.Type().id) {
    case TypeId::INT4:
      return static_cast<double>(v.GetInt4());
    case TypeId::INT8:
      return static_cast<double>(v.GetInt8());
    case TypeId::FLOAT8:
      return v.GetFloat8();
    case TypeId::NUMERIC: {
      double scale_div = 1.0;
      for (uint8_t i = 0; i < v.Type().scale; ++i) {
        scale_div *= 10.0;
      }
      return static_cast<double>(v.GetNumeric()) / scale_div;
    }
    default:
      return 0.0;
  }
}

// Extracts an `Int128` scaled by `10^target_scale` from an `INT4`/`INT8`/
// `NUMERIC` value (returning `false` if multiplying overflows `Int128`).
bool NumericToScaledInt128(const Value& v, uint8_t target_scale,
                           Int128* out) noexcept {
  Int128 raw = 0;
  uint8_t src_scale = 0;
  switch (v.Type().id) {
    case TypeId::INT4:
      raw = static_cast<Int128>(v.GetInt4());
      break;
    case TypeId::INT8:
      raw = static_cast<Int128>(v.GetInt8());
      break;
    case TypeId::NUMERIC:
      raw = v.GetNumeric();
      src_scale = v.Type().scale;
      break;
    default:
      return false;
  }
  const uint8_t diff =
      (target_scale >= src_scale) ? (target_scale - src_scale) : 0;
  if (diff == 0) {
    *out = raw;
    return true;
  }
  const Int128 mult = Pow10Int128(diff);
  if (__builtin_mul_overflow(raw, mult, out)) {
    return false;
  }
  return true;
}

// Binary-searches `[non_null_begin, non_null_end)` for a `RANGE` offset bound.
//   - `add_offset == true` computes `cur + off`; `false` computes `cur - off`.
//   - `is_start == true` returns the first row included in the frame;
//     `is_start == false` returns the first row AFTER the frame (exclusive hi).
Result<uint64_t> FindRangeOffsetBound(
    uint64_t row_idx, bool is_start, bool is_following, const Value& off_val,
    const TupleDataCollection& order_tuples, const RowLayout& order_layout,
    const BoundOrderByItem& ob, const PartitionPeerMeta& meta,
    const ExecContext* /*exec_ctx*/) {
  if (Status st = ValidateRangeOffsetValue(off_val); !st.ok()) {
    return st;
  }

  // PostgreSQL `NULL` Isolation Rule: if current row's sort key is NULL,
  // offset bounds stay strictly on the NULL peer group and never cross into
  // non-NULL rows.
  const uint8_t* cur_row = order_tuples.RowPtr(row_idx);
  if (RowLayout::IsNull(cur_row, 0)) {
    return is_start ? meta.peer_start[row_idx] : meta.peer_end[row_idx];
  }

  // In `ASC` order: PRECEDING subtracts (`cur - off`), FOLLOWING adds
  // (`cur + off`). In `DESC` order: PRECEDING adds (`cur + off`), FOLLOWING
  // subtracts (`cur - off`).
  const bool is_desc = ob.is_desc;
  const bool add_offset = (is_desc != is_following);
  const LogicalType ord_type = order_layout.types()[0];
  const LogicalType off_type = off_val.Type();

  const uint64_t nn_lo = meta.non_null_begin;
  const uint64_t nn_hi = meta.non_null_end;

  // Generic binary search over `[nn_lo, nn_hi)` given `cmp_row(j)` returning
  // `-1 / 0 / +1` for `val[j] <=> target` in natural ascending value order.
  auto search_with = [&](auto&& cmp_val_to_target) -> uint64_t {
    uint64_t lo = nn_lo;
    uint64_t hi = nn_hi;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      const int c = cmp_val_to_target(mid);
      // In ASC:
      //   is_start -> first j with val[j] >= target (advance while c < 0)
      //   !is_start -> first j with val[j] > target (advance while c <= 0)
      // In DESC:
      //   is_start -> first j with val[j] <= target (advance while c > 0)
      //   !is_start -> first j with val[j] < target (advance while c >= 0)
      const bool advance = is_desc ? (is_start ? (c > 0) : (c >= 0))
                                   : (is_start ? (c < 0) : (c <= 0));
      if (advance) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  // Clamp helper when `cur +/- off` overflows past representable range:
  //   `plus_inf == true` means target = +infinity; `false` means target = -inf.
  auto clamp_inf = [&](bool plus_inf) -> uint64_t {
    if (!is_desc) {
      return plus_inf ? nn_hi : nn_lo;
    }
    return plus_inf ? nn_lo : nn_hi;
  };

  // 1. FLOAT8 (either order key or offset is FLOAT8).
  if (ord_type.id == TypeId::FLOAT8 || off_type.id == TypeId::FLOAT8) {
    const Value cur_v = ReadCompactValue(order_layout, cur_row, 0);
    const double cur_d = NumericToDouble(cur_v);
    const double off_d = NumericToDouble(off_val);

    // PG `in_range_float8`: NaN only matches NaN (its own peer group).
    if (std::isnan(cur_d)) {
      return is_start ? meta.peer_start[row_idx] : meta.peer_end[row_idx];
    }

    double target = 0.0;
    if (std::isinf(cur_d) && std::isinf(off_d)) {
      if ((cur_d > 0.0 && !add_offset) || (cur_d < 0.0 && add_offset)) {
        // `+Inf - +Inf` or `-Inf + +Inf` clamps to the extreme opposite end.
        return clamp_inf(add_offset);
      }
      target = cur_d;
    } else {
      target = add_offset ? (cur_d + off_d) : (cur_d - off_d);
    }

    return search_with([&](uint64_t j) -> int {
      const double v =
          NumericToDouble(ReadCompactValue(order_layout, order_tuples.RowPtr(j), 0));
      // PG total order places NaN greater than +Infinity.
      if (std::isnan(v)) {
        return 1;
      }
      if (v < target) return -1;
      if (v > target) return 1;
      return 0;
    });
  }

  // 2. Integer / NUMERIC (`INT4`, `INT8`, `NUMERIC`).
  if (ord_type.id == TypeId::INT4 || ord_type.id == TypeId::INT8 ||
      ord_type.id == TypeId::NUMERIC) {
    const Value cur_v = ReadCompactValue(order_layout, cur_row, 0);
    const uint8_t target_scale = std::max<uint8_t>(
        ord_type.id == TypeId::NUMERIC ? ord_type.scale : 0,
        off_type.id == TypeId::NUMERIC ? off_type.scale : 0);

    Int128 cur_s = 0;
    Int128 off_s = 0;
    Int128 target_s = 0;
    const bool exact_ok =
        NumericToScaledInt128(cur_v, target_scale, &cur_s) &&
        NumericToScaledInt128(off_val, target_scale, &off_s) &&
        (add_offset ? !__builtin_add_overflow(cur_s, off_s, &target_s)
                    : !__builtin_sub_overflow(cur_s, off_s, &target_s));

    if (exact_ok) {
      return search_with([&](uint64_t j) -> int {
        const Value jv =
            ReadCompactValue(order_layout, order_tuples.RowPtr(j), 0);
        Int128 js = 0;
        if (!NumericToScaledInt128(jv, target_scale, &js)) {
          const long double jd = static_cast<long double>(NumericToDouble(jv));
          const long double td =
              static_cast<long double>(target_s) / Pow10LongDouble(target_scale);
          return (jd < td) ? -1 : ((jd > td) ? 1 : 0);
        }
        if (js < target_s) return -1;
        if (js > target_s) return 1;
        return 0;
      });
    }

    // Fallback when rescaling `cur_v` or `off_val` to `target_scale` overflows
    // `Int128` (e.g. `NUMERIC(38, 0)` paired with `NUMERIC(38, 20)`): evaluate
    // `cur +/- off` in unscaled `long double` before clamping on infinity.
    const long double cur_ld = static_cast<long double>(NumericToDouble(cur_v));
    const long double off_ld =
        static_cast<long double>(NumericToDouble(off_val));
    const long double target_ld =
        add_offset ? (cur_ld + off_ld) : (cur_ld - off_ld);
    if (std::isinf(target_ld)) {
      return clamp_inf(target_ld > 0.0L);
    }
    return search_with([&](uint64_t j) -> int {
      const long double jd = static_cast<long double>(NumericToDouble(
          ReadCompactValue(order_layout, order_tuples.RowPtr(j), 0)));
      if (jd < target_ld) return -1;
      if (jd > target_ld) return 1;
      return 0;
    });
  }

  // 3. DATE +/- INT4/INT8 (days) or DATE +/- INTERVAL (promoted to TIMESTAMP).
  if (ord_type.id == TypeId::DATE) {
    const int64_t cur_days = static_cast<int64_t>(order_layout.GetDate(cur_row, 0));
    if (off_type.id == TypeId::INT4 || off_type.id == TypeId::INT8) {
      const int64_t off_days =
          (off_type.id == TypeId::INT4) ? static_cast<int64_t>(off_val.GetInt4())
                                        : off_val.GetInt8();
      Int128 target_days =
          add_offset ? (static_cast<Int128>(cur_days) + off_days)
                     : (static_cast<Int128>(cur_days) - off_days);
      return search_with([&](uint64_t j) -> int {
        const Int128 jd =
            static_cast<Int128>(order_layout.GetDate(order_tuples.RowPtr(j), 0));
        if (jd < target_days) return -1;
        if (jd > target_days) return 1;
        return 0;
      });
    }

    // `DATE +/- INTERVAL`: promote DATE midnight to TIMESTAMP microseconds.
    PgInterval iv = off_val.GetInterval();
    if (!add_offset) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return clamp_inf(false);
      }
      iv = neg.value();
    }
    const int64_t cur_ts = cur_days * kUsecsPerDay;
    auto shifted = datetime_utils::AddIntervalToTimestamp(cur_ts, iv);
    if (!shifted.ok()) {
      return clamp_inf(add_offset);
    }
    const int64_t target_ts = shifted.value();
    return search_with([&](uint64_t j) -> int {
      const int64_t j_ts =
          static_cast<int64_t>(order_layout.GetDate(order_tuples.RowPtr(j), 0)) *
          kUsecsPerDay;
      if (j_ts < target_ts) return -1;
      if (j_ts > target_ts) return 1;
      return 0;
    });
  }

  // 4. TIMESTAMP / TIMESTAMPTZ +/- INTERVAL.
  if (ord_type.id == TypeId::TIMESTAMP || ord_type.id == TypeId::TIMESTAMPTZ) {
    PgInterval iv = off_val.GetInterval();
    if (!add_offset) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return clamp_inf(false);
      }
      iv = neg.value();
    }

    const int64_t cur_us =
        (ord_type.id == TypeId::TIMESTAMP)
            ? order_layout.GetTimestamp(cur_row, 0)
            : order_layout.GetTimestampTz(cur_row, 0);
    auto shifted = (ord_type.id == TypeId::TIMESTAMP)
                       ? datetime_utils::AddIntervalToTimestamp(cur_us, iv)
                       : datetime_utils::AddIntervalToTimestampTz(cur_us, iv);
    if (!shifted.ok()) {
      return clamp_inf(add_offset);
    }
    const int64_t target_us = shifted.value();
    return search_with([&](uint64_t j) -> int {
      const uint8_t* rj = order_tuples.RowPtr(j);
      const int64_t j_us = (ord_type.id == TypeId::TIMESTAMP)
                               ? order_layout.GetTimestamp(rj, 0)
                               : order_layout.GetTimestampTz(rj, 0);
      if (j_us < target_us) return -1;
      if (j_us > target_us) return 1;
      return 0;
    });
  }

  // 5. INTERVAL +/- INTERVAL.
  if (ord_type.id == TypeId::INTERVAL) {
    const PgInterval cur_iv = order_layout.GetInterval(cur_row, 0);
    const PgInterval off_iv = off_val.GetInterval();
    auto shifted = add_offset ? datetime_utils::AddIntervals(cur_iv, off_iv)
                              : datetime_utils::SubIntervals(cur_iv, off_iv);
    if (!shifted.ok()) {
      return clamp_inf(add_offset);
    }
    const PgInterval target_iv = shifted.value();
    return search_with([&](uint64_t j) -> int {
      const PgInterval j_iv =
          order_layout.GetInterval(order_tuples.RowPtr(j), 0);
      return ComparePgInterval(j_iv, target_iv);
    });
  }

  return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                       "unsupported RANGE frame order type");
}

// Computes base half-open frame `[lo, hi)` (before `EXCLUDE`) for row `row_idx`.
Result<std::pair<uint64_t, uint64_t>> ComputeFrameBounds(
    uint64_t row_idx, const BoundWindowFrame& frame,
    const TupleDataCollection* start_off_tuples,
    const RowLayout& start_off_layout,
    const TupleDataCollection* end_off_tuples, const RowLayout& end_off_layout,
    const TupleDataCollection* order_tuples, const RowLayout& order_layout,
    const std::vector<BoundOrderByItem>& order_by,
    const PartitionPeerMeta& meta, const ExecContext* exec_ctx) {
  const uint64_t n = meta.row_count;
  uint64_t lo = 0;
  uint64_t hi = n;

  auto read_int8_offset = [&](const TupleDataCollection* coll,
                              const RowLayout& layout) -> Result<uint64_t> {
    if (coll == nullptr) {
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "frame offset must not be null");
    }
    const uint8_t* ptr = coll->RowPtr(row_idx);
    if (RowLayout::IsNull(ptr, 0)) {
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "frame offset must not be null");
    }
    const int64_t v = layout.GetInt8(ptr, 0);
    if (v < 0) {
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "frame offset must not be negative");
    }
    return static_cast<uint64_t>(v);
  };

  if (frame.mode == WindowFrameMode::ROWS) {
    switch (frame.start.kind) {
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        lo = 0;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        lo = row_idx;
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int8_offset(start_off_tuples, start_off_layout);
        if (!off_res.ok()) return off_res.status();
        lo = (off_res.value() > row_idx) ? 0 : (row_idx - off_res.value());
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int8_offset(start_off_tuples, start_off_layout);
        if (!off_res.ok()) return off_res.status();
        lo = (off_res.value() >= n - row_idx) ? n : (row_idx + off_res.value());
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        lo = n;
        break;
    }

    switch (frame.end.kind) {
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        hi = n;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        hi = row_idx + 1;
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int8_offset(end_off_tuples, end_off_layout);
        if (!off_res.ok()) return off_res.status();
        hi = (off_res.value() > row_idx) ? 0 : (row_idx - off_res.value() + 1);
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int8_offset(end_off_tuples, end_off_layout);
        if (!off_res.ok()) return off_res.status();
        hi = (off_res.value() >= n - 1 - row_idx)
                 ? n
                 : (row_idx + off_res.value() + 1);
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        hi = 0;
        break;
    }
  } else if (frame.mode == WindowFrameMode::GROUPS) {
    const uint64_t g = meta.peer_group_of[row_idx];
    const uint64_t num_groups = meta.group_starts.size();

    switch (frame.start.kind) {
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        lo = 0;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        lo = meta.group_starts[g];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int8_offset(start_off_tuples, start_off_layout);
        if (!off_res.ok()) return off_res.status();
        const uint64_t tg = (off_res.value() > g) ? 0 : (g - off_res.value());
        lo = meta.group_starts[tg];
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int8_offset(start_off_tuples, start_off_layout);
        if (!off_res.ok()) return off_res.status();
        lo = (off_res.value() >= num_groups - g)
                 ? n
                 : meta.group_starts[g + off_res.value()];
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        lo = n;
        break;
    }

    switch (frame.end.kind) {
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        hi = n;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        hi = meta.group_ends[g];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int8_offset(end_off_tuples, end_off_layout);
        if (!off_res.ok()) return off_res.status();
        hi = (off_res.value() > g) ? 0 : meta.group_ends[g - off_res.value()];
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int8_offset(end_off_tuples, end_off_layout);
        if (!off_res.ok()) return off_res.status();
        hi = (off_res.value() >= num_groups - 1 - g)
                 ? n
                 : meta.group_ends[g + off_res.value()];
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        hi = 0;
        break;
    }
  } else {
    // `RANGE` mode.
    switch (frame.start.kind) {
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        lo = 0;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        lo = meta.peer_start[row_idx];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING:
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        const Value off_v =
            (start_off_tuples != nullptr)
                ? ReadCompactValue(start_off_layout,
                                   start_off_tuples->RowPtr(row_idx), 0)
                : Value::Null(TypeId::SQL_NULL);
        auto b_res = FindRangeOffsetBound(
            row_idx, /*is_start=*/true,
            frame.start.kind == WindowFrameBoundKind::OFFSET_FOLLOWING, off_v,
            *order_tuples, order_layout, order_by[0], meta, exec_ctx);
        if (!b_res.ok()) return b_res.status();
        lo = b_res.value();
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        lo = n;
        break;
    }

    switch (frame.end.kind) {
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        hi = n;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        hi = meta.peer_end[row_idx];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING:
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        const Value off_v =
            (end_off_tuples != nullptr)
                ? ReadCompactValue(end_off_layout,
                                   end_off_tuples->RowPtr(row_idx), 0)
                : Value::Null(TypeId::SQL_NULL);
        auto b_res = FindRangeOffsetBound(
            row_idx, /*is_start=*/false,
            frame.end.kind == WindowFrameBoundKind::OFFSET_FOLLOWING, off_v,
            *order_tuples, order_layout, order_by[0], meta, exec_ctx);
        if (!b_res.ok()) return b_res.status();
        hi = b_res.value();
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        hi = 0;
        break;
    }
  }

  if (lo > hi) {
    hi = lo;
  }
  return std::pair<uint64_t, uint64_t>{lo, hi};
}

// Helper computing an aligned stride >= `size` matching `align`.
size_t AlignUp(size_t size, size_t align) noexcept {
  const size_t mask = align - 1;
  return (size + mask) & ~mask;
}

// RAII single-slot aligned aggregate state buffer.
struct ScopedAggState {
  const AggregateExecSpec* spec = nullptr;
  std::vector<uint8_t> raw;
  size_t base_offset = 0;
  bool initialized = false;

  ScopedAggState(const AggregateExecSpec& s) : spec(&s) {
    const size_t align =
        std::max<size_t>(s.func->state_align, alignof(std::max_align_t));
    raw.resize(s.func->state_size + align);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
    const uintptr_t aligned = (addr + align - 1) & ~(align - 1);
    base_offset = static_cast<size_t>(aligned - addr);
    s.func->init(s, Ptr());
    initialized = true;
  }

  ~ScopedAggState() noexcept {
    if (initialized && spec != nullptr && spec->func != nullptr &&
        spec->func->destroy != nullptr) {
      spec->func->destroy(*spec, Ptr());
    }
  }

  ScopedAggState(const ScopedAggState&) = delete;
  ScopedAggState& operator=(const ScopedAggState&) = delete;

  [[nodiscard]] uint8_t* Ptr() noexcept { return raw.data() + base_offset; }
  [[nodiscard]] const uint8_t* Ptr() const noexcept {
    return raw.data() + base_offset;
  }
};

// Power-of-2 iterative bottom-up **strict left-to-right Segment Tree** over
// `AggregateFunction::{init, update, combine, finalize, destroy}`.
//
// Ordering Invariant:
//   `leaf_base_` is always a power of two (`>= N`), guaranteeing that for
//   every internal node `p`, left child `2*p` strictly precedes right child
//   `2*p + 1` in partition row order, and every `QueryInterval(l, r)` combines
//   `left_nodes` ascending followed by `right_nodes` descending so
//   non-commutative aggregates (`STRING_AGG`) produce bit-for-bit exact output.
class WindowSegmentTree {
 public:
  WindowSegmentTree(const AggregateExecSpec& spec, uint64_t n,
                    MemoryTracker* tracker)
      : spec_(spec), tracker_(tracker) {
    leaf_base_ = 1;
    while (leaf_base_ < n) {
      leaf_base_ <<= 1;
    }
    const size_t align =
        std::max<size_t>(spec_.func->state_align, alignof(std::max_align_t));
    stride_ = AlignUp(spec_.func->state_size, align);
    const size_t total_nodes = static_cast<size_t>(2 * leaf_base_);
    const size_t total_bytes = total_nodes * stride_ + align;

    storage_.resize(total_bytes);
    populated_.assign(total_nodes, 0);

    const uintptr_t addr = reinterpret_cast<uintptr_t>(storage_.data());
    const uintptr_t aligned = (addr + align - 1) & ~(align - 1);
    base_offset_ = static_cast<size_t>(aligned - addr);

    tracked_bytes_ = total_bytes + total_nodes;
    if (tracker_ != nullptr) {
      tracker_->Reserve(tracked_bytes_);
    }
  }

  ~WindowSegmentTree() noexcept {
    if (spec_.func != nullptr && spec_.func->destroy != nullptr) {
      for (size_t idx = 0; idx < populated_.size(); ++idx) {
        if (populated_[idx] != 0) {
          spec_.func->destroy(spec_, NodePtr(idx));
        }
      }
    }
    if (tracker_ != nullptr && tracked_bytes_ > 0) {
      tracker_->Release(tracked_bytes_);
    }
  }

  WindowSegmentTree(const WindowSegmentTree&) = delete;
  WindowSegmentTree& operator=(const WindowSegmentTree&) = delete;

  // Initializes leaf `row_idx` and updates it with one row's argument vectors.
  Status SetLeaf(uint64_t row_idx, const std::vector<const Vector*>& arg_vecs,
                 size_t vec_row) {
    const size_t idx = static_cast<size_t>(leaf_base_ + row_idx);
    uint8_t* ptr = NodePtr(idx);
    spec_.func->init(spec_, ptr);
    populated_[idx] = 1;
    return spec_.func->update(spec_, arg_vecs, vec_row, ptr);
  }

  // Builds all internal nodes bottom-up strictly left child then right child.
  Status Build() {
    for (size_t p = static_cast<size_t>(leaf_base_) - 1; p >= 1; --p) {
      const size_t lc = 2 * p;
      const size_t rc = 2 * p + 1;
      if (populated_[lc] == 0 && populated_[rc] == 0) {
        continue;
      }
      uint8_t* dst = NodePtr(p);
      spec_.func->init(spec_, dst);
      populated_[p] = 1;
      if (populated_[lc] != 0) {
        if (Status st = spec_.func->combine(spec_, NodePtr(lc), dst); !st.ok()) {
          return st;
        }
      }
      if (populated_[rc] != 0) {
        if (Status st = spec_.func->combine(spec_, NodePtr(rc), dst); !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  }

  // Combines all populated leaves in half-open `[l, r)` into `dst` strictly
  // left-to-right.
  Status CombineInterval(uint64_t l, uint64_t r, uint8_t* dst,
                         std::vector<size_t>* left_nodes,
                         std::vector<size_t>* right_nodes) const {
    if (l >= r) {
      return Status::Ok();
    }
    left_nodes->clear();
    right_nodes->clear();

    size_t L = static_cast<size_t>(leaf_base_ + l);
    size_t R = static_cast<size_t>(leaf_base_ + r);
    while (L < R) {
      if (L & 1U) {
        left_nodes->push_back(L++);
      }
      if (R & 1U) {
        right_nodes->push_back(--R);
      }
      L >>= 1;
      R >>= 1;
    }

    for (size_t idx : *left_nodes) {
      if (populated_[idx] != 0) {
        if (Status st = spec_.func->combine(spec_, NodePtr(idx), dst); !st.ok()) {
          return st;
        }
      }
    }
    for (size_t k = right_nodes->size(); k-- > 0;) {
      const size_t idx = (*right_nodes)[k];
      if (populated_[idx] != 0) {
        if (Status st = spec_.func->combine(spec_, NodePtr(idx), dst); !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  }

 private:
  [[nodiscard]] uint8_t* NodePtr(size_t idx) noexcept {
    return storage_.data() + base_offset_ + idx * stride_;
  }
  [[nodiscard]] const uint8_t* NodePtr(size_t idx) const noexcept {
    return storage_.data() + base_offset_ + idx * stride_;
  }

  AggregateExecSpec spec_;
  MemoryTracker* tracker_ = nullptr;
  uint64_t leaf_base_ = 1;
  size_t stride_ = 0;
  size_t base_offset_ = 0;
  uint64_t tracked_bytes_ = 0;
  std::vector<uint8_t> storage_;
  std::vector<uint8_t> populated_;
};

// Computes PostgreSQL `NTILE(num_buckets)` bucket index (1-based) for row
// `row_idx` inside a partition of `n` rows.
int32_t ComputeNtileBucket(uint64_t row_idx, uint64_t n,
                           int32_t num_buckets) noexcept {
  const uint64_t b = static_cast<uint64_t>(num_buckets);
  const uint64_t q = n / b;
  const uint64_t rem = n % b;
  const uint64_t big_rows = rem * (q + 1);
  if (row_idx < big_rows) {
    return static_cast<int32_t>(row_idx / (q + 1) + 1);
  }
  return static_cast<int32_t>(rem + (row_idx - big_rows) / q + 1);
}

// Evaluates a single `BoundWindowExpr` over the in-memory partition `tuples`
// (`N` rows) and writes its `N` output `Value`s into `out_values`.
Status EvaluateOneWindowInMemory(
    const BoundWindowExpr& win, const TupleDataCollection& tuples,
    const RowLayout& child_layout, const TupleDataCollection* order_tuples,
    const RowLayout& order_layout, const std::vector<BoundOrderByItem>& order_by,
    const PartitionPeerMeta& meta, const ExecContext* exec_ctx,
    MemoryTracker* tracker, std::vector<Value>* out_values) {
  const uint64_t n = meta.row_count;
  out_values->assign(n, Value::Null(win.return_type));
  if (n == 0) {
    return Status::Ok();
  }

  // --- Dedicated Ranking Functions (0 or 1 arg, frame-independent) -----------

  if (win.win_kind == WindowFuncKind::ROW_NUMBER) {
    for (uint64_t i = 0; i < n; ++i) {
      (*out_values)[i] = Value::MakeInt8(static_cast<int64_t>(i + 1));
    }
    return Status::Ok();
  }

  if (win.win_kind == WindowFuncKind::RANK) {
    for (uint64_t i = 0; i < n; ++i) {
      (*out_values)[i] =
          Value::MakeInt8(static_cast<int64_t>(meta.peer_start[i] + 1));
    }
    return Status::Ok();
  }

  if (win.win_kind == WindowFuncKind::DENSE_RANK) {
    for (uint64_t i = 0; i < n; ++i) {
      (*out_values)[i] =
          Value::MakeInt8(static_cast<int64_t>(meta.peer_group_of[i] + 1));
    }
    return Status::Ok();
  }

  if (win.win_kind == WindowFuncKind::PERCENT_RANK) {
    for (uint64_t i = 0; i < n; ++i) {
      const double val =
          (n <= 1) ? 0.0
                   : static_cast<double>(meta.peer_start[i]) /
                         static_cast<double>(n - 1);
      (*out_values)[i] = Value::MakeFloat8(val);
    }
    return Status::Ok();
  }

  if (win.win_kind == WindowFuncKind::CUME_DIST) {
    for (uint64_t i = 0; i < n; ++i) {
      const double val =
          static_cast<double>(meta.peer_end[i]) / static_cast<double>(n);
      (*out_values)[i] = Value::MakeFloat8(val);
    }
    return Status::Ok();
  }

  if (win.win_kind == WindowFuncKind::NTILE) {
    std::vector<const BoundExpr*> exprs{win.args[0].get()};
    std::unique_ptr<TupleDataCollection> arg_coll;
    if (Status st = EvalExprsOverCollection(tuples, child_layout, exprs,
                                            exec_ctx, tracker, &arg_coll);
        !st.ok()) {
      return st;
    }
    const RowLayout& arg_layout = arg_coll->layout();
    for (uint64_t i = 0; i < n; ++i) {
      const uint8_t* ptr = arg_coll->RowPtr(i);
      if (RowLayout::IsNull(ptr, 0)) {
        (*out_values)[i] = Value::Null(LogicalType{TypeId::INT4});
        continue;
      }
      const int32_t k = arg_layout.GetInt4(ptr, 0);
      if (k <= 0) {
        return Status::Error(SqlState::INVALID_ARGUMENT_FOR_NTILE,
                             "argument of ntile must be greater than zero");
      }
      (*out_values)[i] = Value::MakeInt4(ComputeNtileBucket(i, n, k));
    }
    return Status::Ok();
  }

  // --- Dedicated Partition-Navigation Functions (`LAG`, `LEAD`) --------------

  if (win.win_kind == WindowFuncKind::LAG ||
      win.win_kind == WindowFuncKind::LEAD) {
    std::vector<const BoundExpr*> exprs;
    exprs.reserve(win.args.size());
    for (const auto& a : win.args) {
      exprs.push_back(a.get());
    }
    std::unique_ptr<TupleDataCollection> arg_coll;
    if (Status st = EvalExprsOverCollection(tuples, child_layout, exprs,
                                            exec_ctx, tracker, &arg_coll);
        !st.ok()) {
      return st;
    }
    const RowLayout& arg_layout = arg_coll->layout();
    const bool is_lead = (win.win_kind == WindowFuncKind::LEAD);

    for (uint64_t i = 0; i < n; ++i) {
      const uint8_t* ptr = arg_coll->RowPtr(i);
      if (RowLayout::IsNull(ptr, 1)) {
        // PostgreSQL returns NULL when LAG/LEAD offset evaluates to NULL.
        (*out_values)[i] = Value::Null(win.return_type);
        continue;
      }
      const int64_t off = static_cast<int64_t>(arg_layout.GetInt4(ptr, 1));
      const int64_t target =
          is_lead ? (static_cast<int64_t>(i) + off)
                  : (static_cast<int64_t>(i) - off);
      if (target < 0 || target >= static_cast<int64_t>(n)) {
        (*out_values)[i] = ReadCompactValue(arg_layout, ptr, 2);
      } else {
        (*out_values)[i] = ReadCompactValue(
            arg_layout, arg_coll->RowPtr(static_cast<uint64_t>(target)), 0);
      }
    }
    return Status::Ok();
  }

  // --- Pre-evaluate Frame Offset Expressions (if present) --------------------

  std::unique_ptr<TupleDataCollection> start_off_coll;
  std::unique_ptr<TupleDataCollection> end_off_coll;
  RowLayout start_off_layout;
  RowLayout end_off_layout;

  if (win.frame.start.offset != nullptr) {
    std::vector<const BoundExpr*> e{win.frame.start.offset.get()};
    if (Status st = EvalExprsOverCollection(tuples, child_layout, e, exec_ctx,
                                            tracker, &start_off_coll);
        !st.ok()) {
      return st;
    }
    start_off_layout = start_off_coll->layout();
  }
  if (win.frame.end.offset != nullptr) {
    std::vector<const BoundExpr*> e{win.frame.end.offset.get()};
    if (Status st = EvalExprsOverCollection(tuples, child_layout, e, exec_ctx,
                                            tracker, &end_off_coll);
        !st.ok()) {
      return st;
    }
    end_off_layout = end_off_coll->layout();
  }

  // --- Frame-Navigation Functions (`FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE`) -

  if (win.win_kind == WindowFuncKind::FIRST_VALUE ||
      win.win_kind == WindowFuncKind::LAST_VALUE ||
      win.win_kind == WindowFuncKind::NTH_VALUE) {
    std::vector<const BoundExpr*> exprs;
    exprs.reserve(win.args.size());
    for (const auto& a : win.args) {
      exprs.push_back(a.get());
    }
    std::unique_ptr<TupleDataCollection> arg_coll;
    if (Status st = EvalExprsOverCollection(tuples, child_layout, exprs,
                                            exec_ctx, tracker, &arg_coll);
        !st.ok()) {
      return st;
    }
    const RowLayout& arg_layout = arg_coll->layout();

    for (uint64_t i = 0; i < n; ++i) {
      if ((i % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      auto bounds_res = ComputeFrameBounds(
          i, win.frame, start_off_coll.get(), start_off_layout,
          end_off_coll.get(), end_off_layout, order_tuples, order_layout,
          order_by, meta, exec_ctx);
      if (!bounds_res.ok()) {
        return bounds_res.status();
      }
      const auto [lo, hi] = bounds_res.value();
      const FrameIntervals ivs = ApplyFrameExclude(
          lo, hi, i, meta.peer_start[i], meta.peer_end[i], win.frame.exclude);

      if (win.win_kind == WindowFuncKind::NTH_VALUE) {
        const uint8_t* ptr = arg_coll->RowPtr(i);
        if (RowLayout::IsNull(ptr, 1)) {
          (*out_values)[i] = Value::Null(win.return_type);
          continue;
        }
        const int32_t nth = arg_layout.GetInt4(ptr, 1);
        if (nth <= 0) {
          return Status::Error(
              SqlState::INVALID_ARGUMENT_FOR_NTH_VALUE,
              "argument of nth_value must be greater than zero");
        }
        uint64_t rem = static_cast<uint64_t>(nth - 1);
        bool found = false;
        for (size_t k = 0; k < ivs.count; ++k) {
          const uint64_t seg_len = ivs.items[k].hi - ivs.items[k].lo;
          if (rem < seg_len) {
            (*out_values)[i] = ReadCompactValue(
                arg_layout, arg_coll->RowPtr(ivs.items[k].lo + rem), 0);
            found = true;
            break;
          }
          rem -= seg_len;
        }
        if (!found) {
          (*out_values)[i] = Value::Null(win.return_type);
        }
      } else if (ivs.count == 0) {
        (*out_values)[i] = Value::Null(win.return_type);
      } else if (win.win_kind == WindowFuncKind::FIRST_VALUE) {
        (*out_values)[i] = ReadCompactValue(
            arg_layout, arg_coll->RowPtr(ivs.items[0].lo), 0);
      } else {
        (*out_values)[i] = ReadCompactValue(
            arg_layout, arg_coll->RowPtr(ivs.items[ivs.count - 1].hi - 1), 0);
      }
    }
    return Status::Ok();
  }

  // --- Window Aggregate Functions (3-Tier Dispatch) --------------------------

  if (win.agg_func == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "WindowOperator: missing AggregateFunction");
  }

  AggregateExecSpec spec;
  spec.func = win.agg_func;
  spec.is_star = win.is_star;
  spec.arg_types = ExtractExprTypes(win.args);
  spec.return_type = win.return_type;
  spec.state_offset = 0;
  spec.is_distinct = false;
  spec.has_filter = (win.filter_expr != nullptr);

  // Evaluate aggregate argument expressions and optional `FILTER (WHERE ...)`.
  std::vector<const BoundExpr*> eval_exprs;
  eval_exprs.reserve(win.args.size() + (spec.has_filter ? 1 : 0));
  for (const auto& a : win.args) {
    eval_exprs.push_back(a.get());
  }
  if (spec.has_filter) {
    eval_exprs.push_back(win.filter_expr.get());
  }

  std::unique_ptr<TupleDataCollection> agg_in_coll;
  if (!eval_exprs.empty()) {
    if (Status st = EvalExprsOverCollection(tuples, child_layout, eval_exprs,
                                            exec_ctx, tracker, &agg_in_coll);
        !st.ok()) {
      return st;
    }
  }

  const size_t num_args = win.args.size();
  const size_t filter_col = num_args;

  // Reusable batch chunk for feeding `AggregateFunction::update` cleanly.
  DataChunk agg_batch;
  if (agg_in_coll != nullptr) {
    agg_batch.Initialize(agg_in_coll->layout().types(), kStandardVectorSize);
  }
  std::vector<const Vector*> arg_vec_ptrs(num_args, nullptr);

  auto row_passes_filter = [&](size_t batch_row) -> bool {
    if (!spec.has_filter) {
      return true;
    }
    const Vector& fv = agg_batch.data(filter_col);
    return !fv.IsNull(batch_row) && fv.GetBool(batch_row);
  };

  auto load_agg_batch = [&](uint64_t start_row, size_t count) {
    if (agg_in_coll == nullptr) {
      return;
    }
    agg_batch.Reset();
    agg_in_coll->GatherRangeToChunk(start_row, count, 0,
                                    agg_in_coll->layout().column_count(),
                                    &agg_batch);
    for (size_t a = 0; a < num_args; ++a) {
      arg_vec_ptrs[a] = &agg_batch.data(a);
    }
  };

  const bool no_exclude = (win.frame.exclude == WindowFrameExclude::NO_OTHERS);
  const bool is_whole_partition =
      no_exclude &&
      win.frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
      win.frame.end.kind == WindowFrameBoundKind::UNBOUNDED_FOLLOWING;
  const bool is_monotonic_prefix =
      no_exclude &&
      win.frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
      win.frame.end.kind == WindowFrameBoundKind::CURRENT_ROW;

  // Fast Path 1 ($O(N)$): Whole partition (`UNBOUNDED PRECEDING .. UNBOUNDED
  // FOLLOWING`, `EXCLUDE NO OTHERS`).
  if (is_whole_partition) {
    ScopedAggState state(spec);
    uint64_t cursor = 0;
    while (cursor < n) {
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      const size_t take = static_cast<size_t>(
          std::min<uint64_t>(kStandardVectorSize, n - cursor));
      load_agg_batch(cursor, take);
      for (size_t r = 0; r < take; ++r) {
        if (row_passes_filter(r)) {
          if (Status st = spec.func->update(spec, arg_vec_ptrs, r, state.Ptr());
              !st.ok()) {
            return st;
          }
        }
      }
      cursor += take;
    }

    auto fin_res = spec.func->finalize(spec, state.Ptr());
    if (!fin_res.ok()) {
      return fin_res.status();
    }
    std::fill(out_values->begin(), out_values->end(), fin_res.value());
    return Status::Ok();
  }

  // Fast Path 2 ($O(N)$): Monotonic prefix (`UNBOUNDED PRECEDING .. CURRENT
  // ROW`, `EXCLUDE NO OTHERS`), handling both `ROWS` and peer-grouped
  // `RANGE`/`GROUPS`.
  if (is_monotonic_prefix) {
    ScopedAggState state(spec);
    const bool peer_grouped = (win.frame.mode != WindowFrameMode::ROWS);

    uint64_t cursor = 0;
    while (cursor < n) {
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      const size_t take = static_cast<size_t>(
          std::min<uint64_t>(kStandardVectorSize, n - cursor));
      load_agg_batch(cursor, take);

      for (size_t r = 0; r < take; ++r) {
        const uint64_t row_idx = cursor + r;
        if (row_passes_filter(r)) {
          if (Status st = spec.func->update(spec, arg_vec_ptrs, r, state.Ptr());
              !st.ok()) {
            return st;
          }
        }

        if (!peer_grouped) {
          auto fin_res = spec.func->finalize(spec, state.Ptr());
          if (!fin_res.ok()) {
            return fin_res.status();
          }
          (*out_values)[row_idx] = std::move(fin_res.value());
        } else if (row_idx + 1 == meta.peer_end[row_idx]) {
          // Last row of peer group: finalize once and broadcast to the whole
          // peer group `[peer_start[row_idx], peer_end[row_idx])`.
          auto fin_res = spec.func->finalize(spec, state.Ptr());
          if (!fin_res.ok()) {
            return fin_res.status();
          }
          const Value& v = fin_res.value();
          for (uint64_t p = meta.peer_start[row_idx]; p < meta.peer_end[row_idx];
               ++p) {
            (*out_values)[p] = v;
          }
        }
      }

      cursor += take;
    }
    return Status::Ok();
  }

  // General Path ($O(N \log N)$): Power-of-2 strict left-to-right iterative
  // Segment Tree over `AggregateFunction::combine`.
  WindowSegmentTree seg_tree(spec, n, tracker);

  uint64_t cursor = 0;
  while (cursor < n) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const size_t take = static_cast<size_t>(
        std::min<uint64_t>(kStandardVectorSize, n - cursor));
    load_agg_batch(cursor, take);
    for (size_t r = 0; r < take; ++r) {
      if (row_passes_filter(r)) {
        if (Status st = seg_tree.SetLeaf(cursor + r, arg_vec_ptrs, r);
            !st.ok()) {
          return st;
        }
      }
    }
    cursor += take;
  }

  if (Status st = seg_tree.Build(); !st.ok()) {
    return st;
  }

  std::vector<size_t> left_nodes;
  std::vector<size_t> right_nodes;
  left_nodes.reserve(64);
  right_nodes.reserve(64);

  for (uint64_t i = 0; i < n; ++i) {
    if ((i % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto bounds_res = ComputeFrameBounds(
        i, win.frame, start_off_coll.get(), start_off_layout,
        end_off_coll.get(), end_off_layout, order_tuples, order_layout,
        order_by, meta, exec_ctx);
    if (!bounds_res.ok()) {
      return bounds_res.status();
    }
    const auto [lo, hi] = bounds_res.value();
    const FrameIntervals ivs = ApplyFrameExclude(
        lo, hi, i, meta.peer_start[i], meta.peer_end[i], win.frame.exclude);

    ScopedAggState acc(spec);
    for (size_t k = 0; k < ivs.count; ++k) {
      if (Status st = seg_tree.CombineInterval(ivs.items[k].lo, ivs.items[k].hi,
                                               acc.Ptr(), &left_nodes,
                                               &right_nodes);
          !st.ok()) {
        return st;
      }
    }
    auto fin_res = spec.func->finalize(spec, acc.Ptr());
    if (!fin_res.ok()) {
      return fin_res.status();
    }
    (*out_values)[i] = std::move(fin_res.value());
  }

  return Status::Ok();
}

}  // namespace

// =============================================================================
// PhysicalWindowOperator::StreamingAggSlot
// =============================================================================

PhysicalWindowOperator::StreamingAggSlot::~StreamingAggSlot() noexcept {
  Destroy();
}

PhysicalWindowOperator::StreamingAggSlot::StreamingAggSlot(
    StreamingAggSlot&& other) noexcept
    : spec(std::move(other.spec)),
      buf(std::move(other.buf)),
      initialized(other.initialized) {
  other.initialized = false;
}

PhysicalWindowOperator::StreamingAggSlot&
PhysicalWindowOperator::StreamingAggSlot::operator=(
    StreamingAggSlot&& other) noexcept {
  if (this != &other) {
    Destroy();
    spec = std::move(other.spec);
    buf = std::move(other.buf);
    initialized = other.initialized;
    other.initialized = false;
  }
  return *this;
}

uint8_t* PhysicalWindowOperator::StreamingAggSlot::StatePtr() noexcept {
  const size_t align =
      std::max<size_t>(spec.func->state_align, alignof(std::max_align_t));
  const uintptr_t addr = reinterpret_cast<uintptr_t>(buf.data());
  const uintptr_t aligned = (addr + align - 1) & ~(align - 1);
  return reinterpret_cast<uint8_t*>(aligned);
}

const uint8_t* PhysicalWindowOperator::StreamingAggSlot::StatePtr()
    const noexcept {
  const size_t align =
      std::max<size_t>(spec.func->state_align, alignof(std::max_align_t));
  const uintptr_t addr = reinterpret_cast<uintptr_t>(buf.data());
  const uintptr_t aligned = (addr + align - 1) & ~(align - 1);
  return reinterpret_cast<const uint8_t*>(aligned);
}

void PhysicalWindowOperator::StreamingAggSlot::Init(AggregateExecSpec s) {
  Destroy();
  spec = std::move(s);
  const size_t align =
      std::max<size_t>(spec.func->state_align, alignof(std::max_align_t));
  buf.resize(spec.func->state_size + align);
  spec.func->init(spec, StatePtr());
  initialized = true;
}

void PhysicalWindowOperator::StreamingAggSlot::Destroy() noexcept {
  if (initialized && spec.func != nullptr && spec.func->destroy != nullptr) {
    spec.func->destroy(spec, StatePtr());
  }
  initialized = false;
  buf.clear();
}

// =============================================================================
// PhysicalWindowOperator::WindowPageCache & PinnedPageGuard
// =============================================================================
//
// Single-representation (`DataChunk` only — zero dual `TupleDataCollection`)
// bounded LRU cache over frame-aligned pages inside `emit_spill_file_`.
//
// Invariants:
//   - Every resident page's memory (`EstimateChunkMemoryBytes(chunk)`) is
//     reserved in `tracker_` on load and released immediately on eviction or
//     `Clear()` / destruction.
//   - Callers MUST pin pages strictly through `PinnedPageGuard` and NEVER hold
//     more than 2 pages pinned simultaneously (output page + boundary/frame
//     page), guaranteeing forward progress even under tight `work_mem`.
// =============================================================================

struct CachedWindowPage {
  uint32_t page_idx = 0;
  uint64_t start_row = 0;
  uint32_t row_count = 0;
  uint64_t lru_tick = 0;
  uint32_t pin_count = 0;
  uint64_t tracked_bytes = 0;
  DataChunk chunk;
};

class PhysicalWindowOperator::PinnedPageGuard {
 public:
  PinnedPageGuard() = default;
  PinnedPageGuard(WindowPageCache* cache, CachedWindowPage* page) noexcept
      : cache_(cache), page_(page) {}

  ~PinnedPageGuard() noexcept { Reset(); }

  PinnedPageGuard(const PinnedPageGuard&) = delete;
  PinnedPageGuard& operator=(const PinnedPageGuard&) = delete;

  PinnedPageGuard(PinnedPageGuard&& other) noexcept
      : cache_(other.cache_), page_(other.page_) {
    other.cache_ = nullptr;
    other.page_ = nullptr;
  }

  PinnedPageGuard& operator=(PinnedPageGuard&& other) noexcept {
    if (this != &other) {
      Reset();
      cache_ = other.cache_;
      page_ = other.page_;
      other.cache_ = nullptr;
      other.page_ = nullptr;
    }
    return *this;
  }

  void Reset() noexcept;

  [[nodiscard]] CachedWindowPage* get() const noexcept { return page_; }
  [[nodiscard]] CachedWindowPage* operator->() const noexcept { return page_; }
  [[nodiscard]] explicit operator bool() const noexcept {
    return page_ != nullptr;
  }

 private:
  WindowPageCache* cache_ = nullptr;
  CachedWindowPage* page_ = nullptr;
};

class PhysicalWindowOperator::WindowPageCache {
 public:
  WindowPageCache(SequentialSpillFile* spill_file,
                  const std::vector<WindowPageMeta>* pages,
                  const RowLayout* child_layout,
                  const std::vector<LogicalType>* child_types,
                  MemoryTracker* tracker, uint64_t budget_bytes) noexcept
      : spill_file_(spill_file),
        pages_(pages),
        child_layout_(child_layout),
        child_types_(child_types),
        tracker_(tracker),
        budget_bytes_(budget_bytes) {}

  ~WindowPageCache() noexcept { Clear(); }

  WindowPageCache(const WindowPageCache&) = delete;
  WindowPageCache& operator=(const WindowPageCache&) = delete;

  // Pins page `page_idx`, loading its frame-aligned byte range via
  // `SequentialSpillFile::NewRangeReader` on cache miss and evicting unpinned
  // LRU entries to stay within `budget_bytes_`.
  [[nodiscard]] Result<PinnedPageGuard> PinPage(uint32_t page_idx) {
    if (pages_ == nullptr || page_idx >= pages_->size() ||
        spill_file_ == nullptr || child_layout_ == nullptr ||
        child_types_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "WindowPageCache::PinPage: invalid page index");
    }

    // Fast path: cache hit.
    if (auto it = cache_.find(page_idx); it != cache_.end()) {
      CachedWindowPage& entry = *it->second;
      ++entry.pin_count;
      entry.lru_tick = ++lru_clock_;
      return PinnedPageGuard(this, &entry);
    }

    const WindowPageMeta& meta = (*pages_)[page_idx];

    // Pre-evict unpinned LRU pages before allocating the incoming chunk so
    // transient memory never spikes unnecessarily.
    const uint64_t approx_incoming =
        (meta.end_offset > meta.start_offset)
            ? (meta.end_offset - meta.start_offset)
            : 0;
    EvictToFit(approx_incoming);

    auto entry = std::make_unique<CachedWindowPage>();
    entry->page_idx = page_idx;
    entry->start_row = meta.start_row;
    entry->row_count = meta.row_count;
    entry->chunk.Initialize(*child_types_, meta.row_count);

    SequentialSpillFile::Reader reader =
        spill_file_->NewRangeReader(meta.start_offset, meta.end_offset);
    if (!reader.status().ok()) {
      return reader.status();
    }

    const size_t col_count = child_layout_->column_count();
    uint32_t loaded = 0;
    while (reader.Valid() && loaded < meta.row_count) {
      if (Status st = child_layout_->DeserializeRowToChunk(
              reader.Payload(), 0, col_count, &entry->chunk, loaded);
          !st.ok()) {
        return st;
      }
      ++loaded;
      reader.Next();
    }
    if (!reader.status().ok()) {
      return reader.status();
    }
    if (loaded != meta.row_count) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "WindowPageCache::PinPage: page {} row count mismatch ({} vs {})",
          page_idx, loaded, meta.row_count);
    }

    entry->chunk.SetCardinality(loaded);
    entry->tracked_bytes = EstimateChunkMemoryBytes(entry->chunk);
    entry->pin_count = 1;
    entry->lru_tick = ++lru_clock_;

    if (tracker_ != nullptr && entry->tracked_bytes > 0) {
      tracker_->Reserve(entry->tracked_bytes);
    }
    cached_bytes_ += entry->tracked_bytes;

    CachedWindowPage* raw_ptr = entry.get();
    cache_.emplace(page_idx, std::move(entry));

    // Post-load eviction trims any remaining unpinned pages if actual decoded
    // bytes exceeded the compressed disk size estimate.
    EvictToFit(/*incoming_bytes=*/0);
    return PinnedPageGuard(this, raw_ptr);
  }

  void Unpin(CachedWindowPage* page) noexcept {
    if (page == nullptr) {
      return;
    }
    assert(page->pin_count > 0);
    --page->pin_count;
    if (cached_bytes_ > budget_bytes_) {
      EvictToFit(/*incoming_bytes=*/0);
    }
  }

  void Clear() noexcept {
    if (tracker_ != nullptr && cached_bytes_ > 0) {
      tracker_->Release(cached_bytes_);
    }
    cached_bytes_ = 0;
    cache_.clear();
  }

  [[nodiscard]] uint64_t cached_bytes() const noexcept { return cached_bytes_; }
  [[nodiscard]] size_t resident_page_count() const noexcept {
    return cache_.size();
  }

 private:
  void EvictToFit(uint64_t incoming_bytes) noexcept {
    while (!cache_.empty() &&
           cached_bytes_ + incoming_bytes > budget_bytes_) {
      auto victim = cache_.end();
      uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
      for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if (it->second->pin_count == 0 && it->second->lru_tick < oldest_tick) {
          oldest_tick = it->second->lru_tick;
          victim = it;
        }
      }

      // All resident pages are currently pinned (at most 2 pinned guards):
      // stop evicting safely to guarantee forward progress.
      if (victim == cache_.end()) {
        break;
      }

      const uint64_t freed = victim->second->tracked_bytes;
      if (tracker_ != nullptr && freed > 0) {
        tracker_->Release(freed);
      }
      cached_bytes_ = (cached_bytes_ >= freed) ? (cached_bytes_ - freed) : 0;
      cache_.erase(victim);
    }
  }

  SequentialSpillFile* spill_file_ = nullptr;
  const std::vector<WindowPageMeta>* pages_ = nullptr;
  const RowLayout* child_layout_ = nullptr;
  const std::vector<LogicalType>* child_types_ = nullptr;
  MemoryTracker* tracker_ = nullptr;
  uint64_t budget_bytes_ = 0;
  uint64_t cached_bytes_ = 0;
  uint64_t lru_clock_ = 0;
  std::unordered_map<uint32_t, std::unique_ptr<CachedWindowPage>> cache_;
};

void PhysicalWindowOperator::PinnedPageGuard::Reset() noexcept {
  if (cache_ != nullptr && page_ != nullptr) {
    cache_->Unpin(page_);
  }
  cache_ = nullptr;
  page_ = nullptr;
}

// =============================================================================
// PhysicalWindowOperator
// =============================================================================

PhysicalWindowOperator::PhysicalWindowOperator(
    std::vector<std::unique_ptr<BoundExpr>> partition_by,
    std::vector<BoundOrderByItem> order_by,
    std::vector<std::unique_ptr<BoundWindowExpr>> windows,
    std::vector<LogicalType> child_types, std::vector<LogicalType> output_types,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : tracker_((exec_ctx != nullptr) ? exec_ctx->memory_manager : nullptr,
               (exec_ctx != nullptr) ? exec_ctx->work_mem_bytes
                                     : kDefaultWorkMemBytes),
      telemetry_(telemetry),
      plan_node_(plan_node),
      exec_ctx_(exec_ctx),
      spill_dir_((exec_ctx != nullptr) ? exec_ctx->spill_dir : std::string{}),
      partition_by_(std::move(partition_by)),
      order_by_(std::move(order_by)),
      windows_(std::move(windows)),
      child_types_(std::move(child_types)),
      output_types_(std::move(output_types)),
      win_types_(ExtractWindowTypes(windows_)),
      part_exec_(exec_ctx),
      order_exec_(exec_ctx),
      child_layout_(child_types_),
      part_layout_(ExtractExprTypes(partition_by_)),
      order_layout_(ExtractOrderTypes(order_by_)),
      win_layout_(win_types_),
      spill_prefix_(fmt::format(
          "window_w{}",
          g_window_operator_seq.fetch_add(1, std::memory_order_relaxed) + 1)),
      active_tuples_(
          std::make_unique<TupleDataCollection>(child_layout_, &tracker_)) {
  part_vecs_.reserve(partition_by_.size());
  for (const auto& p : partition_by_) {
    if (p == nullptr) {
      part_exec_valid_ = false;
      part_exec_.ClearExpressions();
      part_vecs_.clear();
      break;
    }
    part_exec_.AddExpression(*p);
    part_vecs_.emplace_back(p->return_type, kStandardVectorSize);
  }

  order_vecs_.reserve(order_by_.size());
  for (const BoundOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      order_exec_valid_ = false;
      order_exec_.ClearExpressions();
      order_vecs_.clear();
      break;
    }
    order_exec_.AddExpression(*ob.expr);
    order_vecs_.emplace_back(ob.expr->return_type, kStandardVectorSize);
  }

  win_slots_.resize(windows_.size());
  for (size_t wi = 0; wi < windows_.size(); ++wi) {
    WinExprSlots& slot = win_slots_[wi];
    slot.arg_exec.SetContext(exec_ctx);
    slot.filter_exec.SetContext(exec_ctx);
    const auto& w = windows_[wi];
    if (w == nullptr) {
      continue;
    }

    slot.arg_vecs.reserve(w->args.size());
    for (const auto& a : w->args) {
      if (a != nullptr) {
        slot.arg_exec.AddExpression(*a);
        slot.arg_vecs.emplace_back(a->return_type, kStandardVectorSize);
      }
    }

    if (w->filter_expr != nullptr) {
      slot.filter_exec.AddExpression(*w->filter_expr);
      slot.filter_vec.emplace(LogicalType{TypeId::BOOLEAN},
                              kStandardVectorSize);
    }
  }
}

PhysicalWindowOperator::~PhysicalWindowOperator() noexcept { Close(); }

void PhysicalWindowOperator::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry_, plan_node_, tracker_,
                       &reported_spilled_bytes_, &reported_spill_runs_,
                       &reported_spilled_uncompressed_bytes_);
}

void PhysicalWindowOperator::ResetEmitState() noexcept {
  // Always destroy cached pages and readers strictly BEFORE unlinking
  // `emit_spill_file_` so tracked bytes release cleanly and no reader holds a
  // stale fd.
  if (paged_cache_ != nullptr) {
    paged_cache_->Clear();
    paged_cache_.reset();
  }
  emit_pages_.clear();
  emit_spill_reader_.reset();
  emit_spill_file_.Reset();

  if (emit_tuples_ != nullptr) {
    emit_tuples_->Reset();
    emit_tuples_.reset();
  }
  if (emit_win_tuples_ != nullptr) {
    emit_win_tuples_->Reset();
    emit_win_tuples_.reset();
  }

  stream_whole_part_values_.clear();
  stream_running_aggs_.clear();
  stream_first_values_.clear();
  stream_last_values_.clear();
  stream_prev_order_key_.Clear();
  stream_has_prev_order_key_ = false;
  stream_peer_start_ = 0;
  stream_peer_group_idx_ = 0;
  stream_peer_ends_.clear();
  stream_multi_peer_aggs_.clear();

  emitting_partition_ = false;
  emit_is_spilled_stream_ = false;
  emit_total_rows_ = 0;
  emit_cursor_ = 0;
}

void PhysicalWindowOperator::Close() noexcept {
  if (closed_) {
    return;
  }
  closed_ = true;

  ResetEmitState();
  active_spill_file_.Reset();
  active_pages_.clear();
  active_page_start_row_ = 0;
  active_page_rows_ = 0;
  active_page_bytes_ = 0;
  active_page_start_offset_ = 0;
  if (active_tuples_ != nullptr) {
    active_tuples_->Reset();
    active_tuples_.reset();
  }
  active_part_key_.Clear();
  has_active_partition_ = false;
  active_spilled_ = false;
  active_row_count_ = 0;
  input_resume_row_ = 0;

  ReportTelemetry();
}

Status PhysicalWindowOperator::FlushActiveSpillPage() {
  if (active_page_rows_ == 0) {
    return Status::Ok();
  }

  // Flush the active `SequentialSpillFile` buffer so this page ends on an
  // exact frame boundary readable independently via `NewRangeReader()`.
  if (Status st = active_spill_file_.Flush(); !st.ok()) {
    return st;
  }

  const uint64_t end_offset = active_spill_file_.CurrentWriteOffset();
  WindowPageMeta meta;
  meta.start_row = active_page_start_row_;
  meta.row_count = active_page_rows_;
  meta.start_offset = active_page_start_offset_;
  meta.end_offset = end_offset;
  active_pages_.push_back(std::move(meta));

  active_page_start_row_ += active_page_rows_;
  active_page_rows_ = 0;
  active_page_bytes_ = 0;
  active_page_start_offset_ = end_offset;
  return Status::Ok();
}

Status PhysicalWindowOperator::SpillActivePartition() {
  if (active_spilled_) {
    return Status::Ok();
  }

  // Derive byte-and-row page limits from the current cooperative effective
  // `work_mem` budget (minimum 1 row per page, NO 64-row minimum floor so wide
  // rows never blow past `target_page_bytes`).
  const uint64_t eff_wm = (tracker_.EffectiveWorkMemBytes() > 0)
                              ? tracker_.EffectiveWorkMemBytes()
                              : MemoryManager::kMinArbitratedWorkMemBytes;
  active_target_page_bytes_ =
      std::max<uint64_t>(kMinWindowPageTargetBytes, eff_wm / 8u);
  active_max_page_rows_ = static_cast<uint32_t>(kStandardVectorSize);
  active_page_start_row_ = 0;
  active_page_rows_ = 0;
  active_page_bytes_ = 0;
  active_page_start_offset_ = 0;
  active_pages_.clear();

  active_spill_file_ = SequentialSpillFile(
      spill_dir_, fmt::format("{}_p{}", spill_prefix_, ++spill_seq_),
      SpillCompressionEnabled(exec_ctx_));

  // Slice ALL accumulated resident rows into byte-and-row-bounded pages so
  // Page 0 never exceeds `active_target_page_bytes_` even if `active_tuples_`
  // grew large before `ShouldSpill()` fired.
  const uint64_t resident =
      (active_tuples_ != nullptr) ? active_tuples_->RowCount() : 0;
  for (uint64_t r = 0; r < resident; ++r) {
    if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = child_layout_.SerializeRow(active_tuples_->RowPtr(r),
                                               &spill_serialize_buf_);
        !st.ok()) {
      return st;
    }
    if (Status st = active_spill_file_.AppendRecord(spill_serialize_buf_);
        !st.ok()) {
      return st;
    }

    ++active_page_rows_;
    active_page_bytes_ += static_cast<uint64_t>(spill_serialize_buf_.size());
    if (active_page_rows_ >= active_max_page_rows_ ||
        active_page_bytes_ >= active_target_page_bytes_) {
      if (Status st = FlushActiveSpillPage(); !st.ok()) {
        return st;
      }
    }
  }

  if (active_tuples_ != nullptr) {
    active_tuples_->Reset();
  }
  active_spilled_ = true;
  return Status::Ok();
}

bool PhysicalWindowOperator::AllWindowsSpillStreamEligible() const noexcept {
  for (const auto& w : windows_) {
    if (w == nullptr) {
      continue;
    }
    switch (w->win_kind) {
      case WindowFuncKind::ROW_NUMBER:
      case WindowFuncKind::RANK:
      case WindowFuncKind::DENSE_RANK:
      case WindowFuncKind::PERCENT_RANK:
      case WindowFuncKind::CUME_DIST:
      case WindowFuncKind::NTILE:
        continue;

      case WindowFuncKind::FIRST_VALUE:
        // Safe to broadcast row 0 only when the frame cannot become empty at
        // the start of the partition (i.e. `end` is at least `CURRENT ROW` or
        // `FOLLOWING`, never `PRECEDING`).
        if (w->frame.exclude == WindowFrameExclude::NO_OTHERS &&
            w->frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
            w->frame.end.kind != WindowFrameBoundKind::OFFSET_PRECEDING &&
            w->frame.end.kind != WindowFrameBoundKind::UNBOUNDED_PRECEDING) {
          continue;
        }
        return false;

      case WindowFuncKind::LAST_VALUE:
        // Safe to broadcast row N-1 only when the frame cannot become empty at
        // the end of the partition (i.e. `start` is at most `CURRENT ROW` or
        // `PRECEDING`, never `FOLLOWING`).
        if (w->frame.exclude == WindowFrameExclude::NO_OTHERS &&
            w->frame.end.kind == WindowFrameBoundKind::UNBOUNDED_FOLLOWING &&
            w->frame.start.kind != WindowFrameBoundKind::OFFSET_FOLLOWING &&
            w->frame.start.kind != WindowFrameBoundKind::UNBOUNDED_FOLLOWING) {
          continue;
        }
        return false;

      case WindowFuncKind::AGGREGATE: {
        if (w->frame.exclude != WindowFrameExclude::NO_OTHERS) {
          return false;
        }
        const bool whole_part =
            w->frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
            w->frame.end.kind == WindowFrameBoundKind::UNBOUNDED_FOLLOWING;
        const bool monotonic_prefix =
            w->frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
            w->frame.end.kind == WindowFrameBoundKind::CURRENT_ROW;
        if (whole_part || monotonic_prefix) {
          continue;
        }
        return false;
      }

      case WindowFuncKind::LAG:
      case WindowFuncKind::LEAD:
      case WindowFuncKind::NTH_VALUE:
        return false;
    }
  }
  return true;
}

Status PhysicalWindowOperator::PrepareSpilledStreamingPartition() {
  // Pass 1 ($O(1)$ RAM): scan `emit_spill_file_` in 1024-row chunks to
  // compute whole-partition aggregates, `FIRST_VALUE` / `LAST_VALUE` values,
  // and peer-group end indices (when `CUME_DIST` is present).
  const size_t nwin = windows_.size();
  stream_whole_part_values_.assign(nwin, Value::Null(TypeId::SQL_NULL));
  stream_first_values_.assign(nwin, Value::Null(TypeId::SQL_NULL));
  stream_last_values_.assign(nwin, Value::Null(TypeId::SQL_NULL));
  stream_running_aggs_.resize(nwin);
  stream_peer_ends_.clear();
  stream_multi_peer_aggs_.assign(nwin, {});

  bool need_peer_ends = false;
  bool any_peer_prefix_agg = false;
  std::vector<StreamingAggSlot> whole_aggs(nwin);
  std::vector<StreamingAggSlot> peer_pass1_aggs(nwin);
  std::vector<bool> has_first(nwin, false);

  for (size_t wi = 0; wi < nwin; ++wi) {
    const BoundWindowExpr& w = *windows_[wi];
    if (w.win_kind == WindowFuncKind::CUME_DIST) {
      need_peer_ends = true;
    }
    if (w.win_kind == WindowFuncKind::AGGREGATE) {
      AggregateExecSpec spec;
      spec.func = w.agg_func;
      spec.is_star = w.is_star;
      spec.arg_types = ExtractExprTypes(w.args);
      spec.return_type = w.return_type;
      spec.state_offset = 0;
      spec.is_distinct = false;
      spec.has_filter = (w.filter_expr != nullptr);

      if (w.frame.end.kind == WindowFrameBoundKind::UNBOUNDED_FOLLOWING) {
        whole_aggs[wi].Init(std::move(spec));
      } else {
        if (w.frame.mode != WindowFrameMode::ROWS && !order_by_.empty()) {
          peer_pass1_aggs[wi].Init(spec);
          any_peer_prefix_agg = true;
        }
        stream_running_aggs_[wi].Init(std::move(spec));
      }
    }
  }

  DataChunk batch;
  batch.Initialize(child_types_, kStandardVectorSize);

  // RAII guard ensures reusable `order_vecs_` and `win_slots_` drop any shallow
  // shared references into `batch` on every exit path.
  struct SpilledPass1RefGuard {
    std::vector<Vector>* order_vecs;
    std::vector<WinExprSlots>* slots;
    void Release() noexcept {
      for (Vector& v : *order_vecs) {
        v.ReleaseSharedRef();
      }
      for (WinExprSlots& slot : *slots) {
        for (Vector& v : slot.arg_vecs) {
          v.ReleaseSharedRef();
        }
        if (slot.filter_vec.has_value()) {
          slot.filter_vec->ReleaseSharedRef();
        }
      }
    }
    ~SpilledPass1RefGuard() noexcept { Release(); }
  } ref_guard{&order_vecs_, &win_slots_};

  RowLayout::RowBuffer prev_ord_key;
  bool has_prev_ord = false;
  uint64_t row_idx = 0;
  uint64_t cur_peer_group_id = 0;
  uint64_t cur_peer_group_size = 0;

  {
    SequentialSpillFile::Reader reader = emit_spill_file_.NewReader();
    if (!reader.status().ok()) {
      return reader.status();
    }

    while (reader.Valid()) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      ref_guard.Release();
      batch.Reset();
      size_t count = 0;
      while (count < kStandardVectorSize && reader.Valid()) {
        if (Status st = child_layout_.DeserializeRowToChunk(
                reader.Payload(), 0, child_layout_.column_count(), &batch,
                count);
            !st.ok()) {
          return st;
        }
        ++count;
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
      if (count == 0) {
        break;
      }
      batch.SetCardinality(count);

      // Track peer-group transitions for this batch (used by `CUME_DIST` and
      // peer-grouped `RANGE`/`GROUPS` monotonic-prefix aggregates).
      std::vector<bool> starts_new_group;
      std::vector<uint64_t> closed_group_id;
      std::vector<uint64_t> closed_group_size;
      if ((need_peer_ends || any_peer_prefix_agg) && !order_by_.empty()) {
        if (!order_exec_valid_ ||
            order_exec_.expression_count() != order_by_.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalWindowOperator encountered null order_by expr");
        }
        starts_new_group.assign(count, false);
        closed_group_id.assign(count, 0);
        closed_group_size.assign(count, 0);
        for (size_t oi = 0; oi < order_by_.size(); ++oi) {
          if (Status st =
                  order_exec_.EvaluateExpression(oi, batch, &order_vecs_[oi]);
              !st.ok()) {
            return st;
          }
        }
        for (size_t r = 0; r < count; ++r) {
          if (has_prev_ord &&
              !order_layout_.EqualCompactRowRangeToVectors(
                  prev_ord_key.Data(), 0, order_vecs_, r)) {
            if (need_peer_ends) {
              stream_peer_ends_.push_back(row_idx + r);
            }
            starts_new_group[r] = true;
            closed_group_id[r] = cur_peer_group_id;
            closed_group_size[r] = cur_peer_group_size;
            ++cur_peer_group_id;
            cur_peer_group_size = 1;
            order_layout_.PackVectorTupleToBuffer(order_vecs_, r,
                                                  &prev_ord_key);
          } else if (!has_prev_ord) {
            order_layout_.PackVectorTupleToBuffer(order_vecs_, r,
                                                  &prev_ord_key);
            has_prev_ord = true;
            cur_peer_group_id = 0;
            cur_peer_group_size = 1;
          } else {
            ++cur_peer_group_size;
          }
        }
      }

      for (size_t wi = 0; wi < nwin; ++wi) {
        const BoundWindowExpr& w = *windows_[wi];
        WinExprSlots& win_slot = win_slots_[wi];
        if (w.win_kind == WindowFuncKind::FIRST_VALUE && !has_first[wi]) {
          if (Status st = win_slot.arg_exec.EvaluateExpression(
                  0, batch, &win_slot.arg_vecs[0]);
              !st.ok()) {
            return st;
          }
          stream_first_values_[wi] = win_slot.arg_vecs[0].GetValue(0);
          has_first[wi] = true;
        } else if (w.win_kind == WindowFuncKind::LAST_VALUE &&
                   row_idx + count == emit_total_rows_) {
          if (Status st = win_slot.arg_exec.EvaluateExpression(
                  0, batch, &win_slot.arg_vecs[0]);
              !st.ok()) {
            return st;
          }
          stream_last_values_[wi] = win_slot.arg_vecs[0].GetValue(count - 1);
        } else if (w.win_kind == WindowFuncKind::AGGREGATE &&
                   (whole_aggs[wi].initialized ||
                    peer_pass1_aggs[wi].initialized)) {
          std::vector<const Vector*> arg_ptrs;
          arg_ptrs.reserve(w.args.size());
          for (size_t ai = 0; ai < w.args.size(); ++ai) {
            if (Status st = win_slot.arg_exec.EvaluateExpression(
                    ai, batch, &win_slot.arg_vecs[ai]);
                !st.ok()) {
              return st;
            }
          }
          for (const Vector& av : win_slot.arg_vecs) {
            arg_ptrs.push_back(&av);
          }

          if (w.filter_expr != nullptr) {
            if (Status st = win_slot.filter_exec.EvaluateExpression(
                    0, batch, &(*win_slot.filter_vec));
                !st.ok()) {
              return st;
            }
          }

          StreamingAggSlot& slot = whole_aggs[wi].initialized
                                       ? whole_aggs[wi]
                                       : peer_pass1_aggs[wi];
          const bool track_peer = peer_pass1_aggs[wi].initialized;

          for (size_t r = 0; r < count; ++r) {
            if (track_peer && starts_new_group[r] &&
                closed_group_size[r] > 1) {
              auto fin_res =
                  slot.spec.func->finalize(slot.spec, slot.StatePtr());
              if (!fin_res.ok()) {
                return fin_res.status();
              }
              stream_multi_peer_aggs_[wi].emplace(closed_group_id[r],
                                                  std::move(fin_res.value()));
            }
            if (w.filter_expr != nullptr &&
                (win_slot.filter_vec->IsNull(r) ||
                 !win_slot.filter_vec->GetBool(r))) {
              continue;
            }
            if (Status st = slot.spec.func->update(slot.spec, arg_ptrs, r,
                                                   slot.StatePtr());
                !st.ok()) {
              return st;
            }
          }
        }
      }

      row_idx += count;
    }
  }

  if (need_peer_ends) {
    stream_peer_ends_.push_back(emit_total_rows_);
  }

  for (size_t wi = 0; wi < nwin; ++wi) {
    if (whole_aggs[wi].initialized) {
      auto fin_res = whole_aggs[wi].spec.func->finalize(
          whole_aggs[wi].spec, whole_aggs[wi].StatePtr());
      if (!fin_res.ok()) {
        return fin_res.status();
      }
      stream_whole_part_values_[wi] = std::move(fin_res.value());
    } else if (peer_pass1_aggs[wi].initialized && cur_peer_group_size > 1) {
      auto fin_res = peer_pass1_aggs[wi].spec.func->finalize(
          peer_pass1_aggs[wi].spec, peer_pass1_aggs[wi].StatePtr());
      if (!fin_res.ok()) {
        return fin_res.status();
      }
      stream_multi_peer_aggs_[wi].emplace(cur_peer_group_id,
                                          std::move(fin_res.value()));
    }
  }

  // Open Pass 2 streaming reader.
  emit_spill_reader_.emplace(emit_spill_file_.NewReader());
  if (!emit_spill_reader_->status().ok()) {
    return emit_spill_reader_->status();
  }

  emit_is_spilled_stream_ = true;
  emit_cursor_ = 0;
  stream_has_prev_order_key_ = false;
  stream_peer_start_ = 0;
  stream_peer_group_idx_ = 0;
  emitting_partition_ = true;
  return Status::Ok();
}

Status PhysicalWindowOperator::EvaluateInMemoryPartition() {
  const uint64_t n = emit_tuples_->RowCount();
  emit_total_rows_ = n;
  emit_cursor_ = 0;
  emit_is_spilled_stream_ = false;

  // Evaluate `order_by` keys once per partition if needed for peer groups or
  // `RANGE` frames.
  std::unique_ptr<TupleDataCollection> order_coll;
  if (!order_by_.empty()) {
    std::vector<const BoundExpr*> order_exprs;
    order_exprs.reserve(order_by_.size());
    for (const BoundOrderByItem& ob : order_by_) {
      order_exprs.push_back(ob.expr.get());
    }
    if (Status st = EvalExprsOverCollection(*emit_tuples_, child_layout_,
                                            order_exprs, exec_ctx_, &tracker_,
                                            &order_coll);
        !st.ok()) {
      return st;
    }
  }

  const PartitionPeerMeta meta = BuildPartitionPeerMeta(
      n, order_coll.get(), order_layout_, order_by_);

  // Evaluate every window function in this group, accounting for temporary
  // `win_cols` storage in `tracker_` via RAII until packed into
  // `emit_win_tuples_`.
  struct ScopedWinColsReservation {
    MemoryTracker* tracker = nullptr;
    uint64_t bytes = 0;
    void Reserve(uint64_t delta) noexcept {
      if (tracker != nullptr && delta > 0) {
        tracker->Reserve(delta);
        bytes += delta;
      }
    }
    ~ScopedWinColsReservation() noexcept {
      if (tracker != nullptr && bytes > 0) {
        tracker->Release(bytes);
      }
    }
  } win_cols_guard{&tracker_, 0};

  const size_t nwin = windows_.size();
  std::vector<std::vector<Value>> win_cols(nwin);
  for (size_t wi = 0; wi < nwin; ++wi) {
    if (Status st = EvaluateOneWindowInMemory(
            *windows_[wi], *emit_tuples_, child_layout_, order_coll.get(),
            order_layout_, order_by_, meta, exec_ctx_, &tracker_,
            &win_cols[wi]);
        !st.ok()) {
      return st;
    }
    win_cols_guard.Reserve(win_cols[wi].capacity() * sizeof(Value));
  }

  // Pack window outputs into a compact `TupleDataCollection` so streaming
  // emission copies directly into output `DataChunk`s with zero per-row
  // overhead across batches.
  emit_win_tuples_ =
      std::make_unique<TupleDataCollection>(win_layout_, &tracker_);
  std::vector<Vector> pack_vecs;
  pack_vecs.reserve(nwin);
  for (size_t wi = 0; wi < nwin; ++wi) {
    pack_vecs.emplace_back(win_types_[wi], kStandardVectorSize);
  }

  uint64_t cursor = 0;
  while (cursor < n) {
    const size_t take = static_cast<size_t>(
        std::min<uint64_t>(kStandardVectorSize, n - cursor));
    for (size_t wi = 0; wi < nwin; ++wi) {
      pack_vecs[wi].Reset();
      for (size_t r = 0; r < take; ++r) {
        pack_vecs[wi].SetValue(r, win_cols[wi][cursor + r]);
      }
    }
    for (size_t r = 0; r < take; ++r) {
      (void)emit_win_tuples_->AppendRowFromVectors(pack_vecs, r);
    }
    cursor += take;
  }

  emitting_partition_ = true;
  return Status::Ok();
}

Status PhysicalWindowOperator::PreparePartitionForEmit() {
  ResetEmitState();

  const uint64_t total = active_row_count_;
  const bool was_spilled = active_spilled_;

  has_active_partition_ = false;
  active_spilled_ = false;
  active_row_count_ = 0;
  active_part_key_.Clear();

  if (total == 0) {
    return Status::Ok();
  }

  if (!was_spilled) {
    emit_tuples_ = std::move(active_tuples_);
    active_tuples_ =
        std::make_unique<TupleDataCollection>(child_layout_, &tracker_);
    return EvaluateInMemoryPartition();
  }

  // Flush any trailing partial spill page and record disk spill telemetry.
  if (Status st = FlushActiveSpillPage(); !st.ok()) {
    active_spill_file_.Reset();
    active_pages_.clear();
    return st;
  }
  if (Status st = active_spill_file_.Flush(); !st.ok()) {
    active_spill_file_.Reset();
    active_pages_.clear();
    return st;
  }

  last_spilled_page_count_ = active_pages_.size();
  last_spilled_max_page_rows_ = 0;
  for (const WindowPageMeta& pm : active_pages_) {
    last_spilled_max_page_rows_ =
        std::max(last_spilled_max_page_rows_, pm.row_count);
  }

  tracker_.RecordSpill(active_spill_file_.TotalDiskBytes(), 1,
                       active_spill_file_.TotalUncompressedBytes());
  ReportTelemetry();

  emit_spill_file_ = std::move(active_spill_file_);
  emit_pages_ = std::move(active_pages_);
  active_pages_.clear();
  active_page_start_row_ = 0;
  active_page_rows_ = 0;
  active_page_bytes_ = 0;
  active_page_start_offset_ = 0;
  emit_total_rows_ = total;

  // Prefer 2-pass $O(1)$-RAM disk streaming whenever all windows in this group
  // are streaming-eligible.
  if (AllWindowsSpillStreamEligible()) {
    return PrepareSpilledStreamingPartition();
  }

  // General fallback for complex sliding frames / `EXCLUDE` / `LAG`/`LEAD` on
  // a spilled partition: reload from `emit_spill_file_`, unlink eagerly, and
  // evaluate via the full in-memory engine (including Segment Tree).
  emit_tuples_ =
      std::make_unique<TupleDataCollection>(child_layout_, &tracker_);
  {
    SequentialSpillFile::Reader reader = emit_spill_file_.NewReader();
    if (!reader.status().ok()) {
      emit_spill_file_.Reset();
      return reader.status();
    }
    size_t seen = 0;
    while (reader.Valid()) {
      if ((seen % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          emit_spill_file_.Reset();
          return st;
        }
      }
      auto app_res = emit_tuples_->AppendSerializedRow(reader.Payload());
      if (!app_res.ok()) {
        emit_spill_file_.Reset();
        return app_res.status();
      }
      reader.Next();
      ++seen;
    }
    if (!reader.status().ok()) {
      emit_spill_file_.Reset();
      return reader.status();
    }
  }
  emit_spill_file_.Reset();
  return EvaluateInMemoryPartition();
}

Status PhysicalWindowOperator::EmitNextSpilledStreamBatch(DataChunk* output) {
  output->Reset();
  const size_t child_cols = child_layout_.column_count();
  const size_t nwin = windows_.size();

  if (!emit_spill_reader_.has_value() || !emit_spill_reader_->Valid()) {
    output->SetCardinality(0);
    ResetEmitState();
    return Status::Ok();
  }

  // Read up to `kStandardVectorSize` rows from `emit_spill_reader_` into a
  // temporary child batch and copy them into output columns `[0..child_cols)`.
  DataChunk child_batch;
  child_batch.Initialize(child_types_, kStandardVectorSize);

  size_t count = 0;
  while (count < kStandardVectorSize && emit_spill_reader_->Valid()) {
    const std::string_view rec = emit_spill_reader_->Payload();
    if (Status st = child_layout_.DeserializeRowToChunk(rec, 0, child_cols,
                                                        &child_batch, count);
        !st.ok()) {
      return st;
    }
    if (Status st = child_layout_.DeserializeRowToChunkAt(
            rec, 0, child_cols, output, count, 0);
        !st.ok()) {
      return st;
    }
    ++count;
    emit_spill_reader_->Next();
  }
  if (!emit_spill_reader_->status().ok()) {
    return emit_spill_reader_->status();
  }

  if (count == 0) {
    output->SetCardinality(0);
    ResetEmitState();
    return Status::Ok();
  }
  child_batch.SetCardinality(count);

  // RAII guard ensures reusable `order_vecs_` and `win_slots_` drop any shallow
  // shared references into `child_batch` before returning.
  struct SpilledPass2RefGuard {
    std::vector<Vector>* order_vecs;
    std::vector<WinExprSlots>* slots;
    ~SpilledPass2RefGuard() noexcept {
      for (Vector& v : *order_vecs) {
        v.ReleaseSharedRef();
      }
      for (WinExprSlots& slot : *slots) {
        for (Vector& v : slot.arg_vecs) {
          v.ReleaseSharedRef();
        }
        if (slot.filter_vec.has_value()) {
          slot.filter_vec->ReleaseSharedRef();
        }
      }
    }
  } ref_guard{&order_vecs_, &win_slots_};

  // Track peer-group transitions across this batch if `order_by_` is non-empty.
  if (!order_by_.empty()) {
    if (!order_exec_valid_ ||
        order_exec_.expression_count() != order_by_.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalWindowOperator encountered null order_by expr");
    }
    for (size_t oi = 0; oi < order_by_.size(); ++oi) {
      if (Status st =
              order_exec_.EvaluateExpression(oi, child_batch, &order_vecs_[oi]);
          !st.ok()) {
        return st;
      }
    }
  }

  std::vector<uint64_t> row_peer_starts(count, 0);
  std::vector<uint64_t> row_peer_groups(count, 0);
  for (size_t r = 0; r < count; ++r) {
    const uint64_t g_row = emit_cursor_ + r;
    if (order_by_.empty()) {
      row_peer_starts[r] = 0;
      row_peer_groups[r] = 0;
    } else {
      if (!stream_has_prev_order_key_) {
        order_layout_.PackVectorTupleToBuffer(order_vecs_, r,
                                              &stream_prev_order_key_);
        stream_has_prev_order_key_ = true;
        stream_peer_start_ = g_row;
        stream_peer_group_idx_ = 0;
      } else if (!order_layout_.EqualCompactRowRangeToVectors(
                     stream_prev_order_key_.Data(), 0, order_vecs_, r)) {
        order_layout_.PackVectorTupleToBuffer(order_vecs_, r,
                                              &stream_prev_order_key_);
        stream_peer_start_ = g_row;
        ++stream_peer_group_idx_;
      }
      row_peer_starts[r] = stream_peer_start_;
      row_peer_groups[r] = stream_peer_group_idx_;
    }
  }

  // Evaluate each window column for this batch.
  for (size_t wi = 0; wi < nwin; ++wi) {
    const BoundWindowExpr& w = *windows_[wi];
    WinExprSlots& win_slot = win_slots_[wi];
    Vector& dst_vec = output->data(child_cols + wi);

    switch (w.win_kind) {
      case WindowFuncKind::ROW_NUMBER:
        for (size_t r = 0; r < count; ++r) {
          dst_vec.SetValue(
              r, Value::MakeInt8(static_cast<int64_t>(emit_cursor_ + r + 1)));
        }
        break;

      case WindowFuncKind::RANK:
        for (size_t r = 0; r < count; ++r) {
          dst_vec.SetValue(
              r, Value::MakeInt8(static_cast<int64_t>(row_peer_starts[r] + 1)));
        }
        break;

      case WindowFuncKind::DENSE_RANK:
        for (size_t r = 0; r < count; ++r) {
          dst_vec.SetValue(
              r, Value::MakeInt8(static_cast<int64_t>(row_peer_groups[r] + 1)));
        }
        break;

      case WindowFuncKind::PERCENT_RANK:
        for (size_t r = 0; r < count; ++r) {
          const double v = (emit_total_rows_ <= 1)
                               ? 0.0
                               : static_cast<double>(row_peer_starts[r]) /
                                     static_cast<double>(emit_total_rows_ - 1);
          dst_vec.SetValue(r, Value::MakeFloat8(v));
        }
        break;

      case WindowFuncKind::CUME_DIST:
        for (size_t r = 0; r < count; ++r) {
          const uint64_t p_end =
              (row_peer_groups[r] < stream_peer_ends_.size())
                  ? stream_peer_ends_[row_peer_groups[r]]
                  : emit_total_rows_;
          dst_vec.SetValue(
              r, Value::MakeFloat8(static_cast<double>(p_end) /
                                   static_cast<double>(emit_total_rows_)));
        }
        break;

      case WindowFuncKind::NTILE: {
        Vector& k_vec = win_slot.arg_vecs[0];
        if (Status st =
                win_slot.arg_exec.EvaluateExpression(0, child_batch, &k_vec);
            !st.ok()) {
          return st;
        }
        for (size_t r = 0; r < count; ++r) {
          if (k_vec.IsNull(r)) {
            dst_vec.SetValue(r, Value::Null(LogicalType{TypeId::INT4}));
            continue;
          }
          const int32_t k = k_vec.GetInt4(r);
          if (k <= 0) {
            return Status::Error(
                SqlState::INVALID_ARGUMENT_FOR_NTILE,
                "argument of ntile must be greater than zero");
          }
          dst_vec.SetValue(
              r, Value::MakeInt4(
                     ComputeNtileBucket(emit_cursor_ + r, emit_total_rows_, k)));
        }
        break;
      }

      case WindowFuncKind::FIRST_VALUE:
        for (size_t r = 0; r < count; ++r) {
          dst_vec.SetValue(r, stream_first_values_[wi]);
        }
        break;

      case WindowFuncKind::LAST_VALUE:
        for (size_t r = 0; r < count; ++r) {
          dst_vec.SetValue(r, stream_last_values_[wi]);
        }
        break;

      case WindowFuncKind::AGGREGATE: {
        if (!stream_running_aggs_[wi].initialized) {
          // Whole-partition aggregate finalized in Pass 1.
          for (size_t r = 0; r < count; ++r) {
            dst_vec.SetValue(r, stream_whole_part_values_[wi]);
          }
        } else {
          // Running `ROWS` prefix aggregate updated row-by-row.
          std::vector<const Vector*> arg_ptrs;
          arg_ptrs.reserve(w.args.size());
          for (size_t ai = 0; ai < w.args.size(); ++ai) {
            if (Status st = win_slot.arg_exec.EvaluateExpression(
                    ai, child_batch, &win_slot.arg_vecs[ai]);
                !st.ok()) {
              return st;
            }
          }
          for (const Vector& av : win_slot.arg_vecs) {
            arg_ptrs.push_back(&av);
          }

          if (w.filter_expr != nullptr) {
            if (Status st = win_slot.filter_exec.EvaluateExpression(
                    0, child_batch, &(*win_slot.filter_vec));
                !st.ok()) {
              return st;
            }
          }

          StreamingAggSlot& slot = stream_running_aggs_[wi];
          const bool peer_grouped =
              (w.frame.mode != WindowFrameMode::ROWS) && !order_by_.empty();
          const auto& peer_finals = stream_multi_peer_aggs_[wi];
          for (size_t r = 0; r < count; ++r) {
            if (w.filter_expr == nullptr ||
                (!win_slot.filter_vec->IsNull(r) &&
                 win_slot.filter_vec->GetBool(r))) {
              if (Status st = slot.spec.func->update(slot.spec, arg_ptrs, r,
                                                     slot.StatePtr());
                  !st.ok()) {
                return st;
              }
            }
            if (peer_grouped) {
              auto pit = peer_finals.find(row_peer_groups[r]);
              if (pit != peer_finals.end()) {
                dst_vec.SetValue(r, pit->second);
                continue;
              }
            }
            auto fin_res =
                slot.spec.func->finalize(slot.spec, slot.StatePtr());
            if (!fin_res.ok()) {
              return fin_res.status();
            }
            dst_vec.SetValue(r, fin_res.value());
          }
        }
        break;
      }

      case WindowFuncKind::LAG:
      case WindowFuncKind::LEAD:
      case WindowFuncKind::NTH_VALUE:
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "WindowOperator: non-streamable function in spilled stream path");
    }
  }

  output->SetCardinality(count);
  emit_cursor_ += count;

  if (emit_cursor_ >= emit_total_rows_ || !emit_spill_reader_->Valid()) {
    ResetEmitState();
  }
  return Status::Ok();
}

Status PhysicalWindowOperator::EmitNextOutputBatch(DataChunk* output) {
  if (emit_is_spilled_stream_) {
    return EmitNextSpilledStreamBatch(output);
  }

  output->Reset();
  if (emit_tuples_ == nullptr || emit_cursor_ >= emit_total_rows_) {
    output->SetCardinality(0);
    ResetEmitState();
    return Status::Ok();
  }

  const size_t child_cols = child_layout_.column_count();
  const size_t win_cols = win_layout_.column_count();
  const size_t take = static_cast<size_t>(
      std::min<uint64_t>(kStandardVectorSize, emit_total_rows_ - emit_cursor_));

  for (size_t r = 0; r < take; ++r) {
    const uint64_t row_id = emit_cursor_ + r;
    child_layout_.WriteCompactRowToChunkAt(emit_tuples_->RowPtr(row_id), 0,
                                           child_cols, output, r, 0);
    win_layout_.WriteCompactRowToChunkAt(emit_win_tuples_->RowPtr(row_id), 0,
                                         win_cols, output, r, child_cols);
  }
  output->SetCardinality(take);
  emit_cursor_ += take;

  if (emit_cursor_ >= emit_total_rows_) {
    ResetEmitState();
  }
  return Status::Ok();
}

Result<OperatorResult> PhysicalWindowOperator::Execute(const DataChunk& input,
                                                       DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalWindowOperator::Execute got null output");
  }

  // 1. If a completed partition is still draining chunks, emit the next chunk
  //    before resuming ingestion of `input` at `input_resume_row_`.
  if (emitting_partition_) {
    if (Status st = EmitNextOutputBatch(output); !st.ok()) {
      Close();
      return st;
    }
    ReportTelemetry();
    if (emitting_partition_) {
      return OperatorResult::HAVE_MORE_OUTPUT;
    }
    if (input_resume_row_ < input.size()) {
      return OperatorResult::HAVE_MORE_OUTPUT;
    }
    input_resume_row_ = 0;
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (input.size() == 0) {
    output->Reset();
    output->SetCardinality(0);
    input_resume_row_ = 0;
    return OperatorResult::NEED_MORE_INPUT;
  }

  // 2. Evaluate `partition_by` keys on `input` (when partitioned), using an
  //    RAII guard so reusable `part_vecs_` always release shallow shared
  //    references into `input` before `Execute()` returns.
  struct PartKeyRefGuard {
    std::vector<Vector>* vecs;
    ~PartKeyRefGuard() noexcept {
      for (Vector& v : *vecs) {
        v.ReleaseSharedRef();
      }
    }
  } part_ref_guard{&part_vecs_};

  if (!partition_by_.empty()) {
    if (!part_exec_valid_ ||
        part_exec_.expression_count() != partition_by_.size()) {
      Close();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalWindowOperator encountered null partition_by expr");
    }
    for (size_t pi = 0; pi < partition_by_.size(); ++pi) {
      if (Status st = part_exec_.EvaluateExpression(pi, input, &part_vecs_[pi]);
          !st.ok()) {
        Close();
        return st;
      }
    }
  }

  // 3. Stream rows from `input_resume_row_` into the active partition,
  //    flushing immediately whenever `partition_by` changes.
  for (size_t r = input_resume_row_; r < input.size(); ++r) {
    if (has_active_partition_ && !partition_by_.empty() &&
        !part_layout_.EqualCompactRowRangeToVectors(active_part_key_.Data(), 0,
                                                    part_vecs_, r)) {
      input_resume_row_ = r;
      if (Status st = PreparePartitionForEmit(); !st.ok()) {
        Close();
        return st;
      }
      if (Status st = EmitNextOutputBatch(output); !st.ok()) {
        Close();
        return st;
      }
      ReportTelemetry();
      return OperatorResult::HAVE_MORE_OUTPUT;
    }

    if (!has_active_partition_) {
      has_active_partition_ = true;
      if (!partition_by_.empty()) {
        part_layout_.PackVectorTupleToBuffer(part_vecs_, r, &active_part_key_);
      }
    }

    if (!active_spilled_) {
      (void)active_tuples_->AppendRow(input, r);
      ++active_row_count_;
      if (tracker_.ShouldSpill()) {
        if (Status st = SpillActivePartition(); !st.ok()) {
          Close();
          return st;
        }
      }
    } else {
      if (Status st =
              child_layout_.SerializeChunkRow(input, r, &spill_serialize_buf_);
          !st.ok()) {
        Close();
        return st;
      }
      if (Status st = active_spill_file_.AppendRecord(spill_serialize_buf_);
          !st.ok()) {
        Close();
        return st;
      }
      ++active_row_count_;
      ++active_page_rows_;
      active_page_bytes_ += static_cast<uint64_t>(spill_serialize_buf_.size());
      if (active_page_rows_ >= active_max_page_rows_ ||
          active_page_bytes_ >= active_target_page_bytes_) {
        if (Status st = FlushActiveSpillPage(); !st.ok()) {
          Close();
          return st;
        }
      }
    }
  }

  input_resume_row_ = 0;
  output->Reset();
  output->SetCardinality(0);
  ReportTelemetry();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> PhysicalWindowOperator::Drain(DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalWindowOperator::Drain got null output");
  }

  if (emitting_partition_) {
    if (Status st = EmitNextOutputBatch(output); !st.ok()) {
      Close();
      return st;
    }
    ReportTelemetry();
    if (emitting_partition_ || has_active_partition_) {
      return OperatorResult::HAVE_MORE_OUTPUT;
    }
    return OperatorResult::FINISHED;
  }

  if (has_active_partition_) {
    if (Status st = PreparePartitionForEmit(); !st.ok()) {
      Close();
      return st;
    }
    if (Status st = EmitNextOutputBatch(output); !st.ok()) {
      Close();
      return st;
    }
    ReportTelemetry();
    return emitting_partition_ ? OperatorResult::HAVE_MORE_OUTPUT
                               : OperatorResult::FINISHED;
  }

  output->Reset();
  output->SetCardinality(0);
  ReportTelemetry();
  return OperatorResult::FINISHED;
}

std::unique_ptr<PhysicalOperator> PhysicalWindowOperator::CloneForWorker()
    const {
  std::vector<std::unique_ptr<BoundExpr>> cloned_pby;
  cloned_pby.reserve(partition_by_.size());
  for (const auto& e : partition_by_) {
    cloned_pby.push_back(e ? e->Clone() : nullptr);
  }

  std::vector<BoundOrderByItem> cloned_ob;
  cloned_ob.reserve(order_by_.size());
  for (const BoundOrderByItem& ob : order_by_) {
    cloned_ob.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr, ob.is_desc, ob.nulls_first});
  }

  std::vector<std::unique_ptr<BoundWindowExpr>> cloned_wins;
  cloned_wins.reserve(windows_.size());
  for (const auto& w : windows_) {
    cloned_wins.push_back(w ? w->CloneWindow() : nullptr);
  }

  // Retains `exec_ctx_` (sharing `MemoryManager` across worker trackers) and
  // thread-safe `telemetry_` / `plan_node_` for spill/peak memory accounting.
  return std::make_unique<PhysicalWindowOperator>(
      std::move(cloned_pby), std::move(cloned_ob), std::move(cloned_wins),
      child_types_, output_types_, exec_ctx_, telemetry_, plan_node_);
}

}  // namespace rocksql
