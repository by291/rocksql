// =============================================================================
// execution/operators/range_join.cpp — Sorted / Interval-Tree Range & Band Join
// =============================================================================
//
// Implements `PhysicalRangeJoin` (`RangeJoinState`, `RangeJoinBuildSink`, and
// `RangeJoinProbeOp`) for inequality and interval/band joins across all 6 join
// types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`):
//
//   1. Compact Build Materialization (`RangeJoinBuildSink`):
//      Packs `[equi_keys..., build_lo_key, (build_hi_key?), payload...]` into a
//      single `TupleDataCollection` tracked by `MemoryTracker`. When the build
//      side fits within `work_mem / 2`, sorts searchable row IDs by
//      `(equi_keys... ASC, build_lo_key ASC)` under exact PostgreSQL total
//      ordering (`FLOAT8 NaN` is NEVER dropped: `-Inf < finite < +Inf < NaN`),
//      slices contiguous equi-key groups, and in `INTERVAL` mode constructs a
//      flat array-backed Max-Hi Segment Tree (`O((N + M) log M + K)` even when
//      wide intervals span the full domain).
//
//   2. Out-of-Core Block-Spill Fallback (`spilled == true`):
//      When the build side exceeds `work_mem / 4`, flushes bounded frame-aligned
//      build blocks (`<= eff_wm / 4`) into `SequentialSpillFile`. During probe,
//      buffers probe batches up to `<= eff_wm / 4` and streams each build block
//      through its resident sorted index / Max-Hi tree, tracking per-probe
//      matches across all blocks (`RIGHT`/`FULL`/`SEMI`/`ANTI`) and persisting
//      per-block `build_matched` bitsets until final `Drain()` (`LEFT`/`FULL`).
//
//   3. Native Parallel Probe (`!spilled`):
//      When the build side fits in memory, probe workers share the immutable
//      sorted index + Max-Hi tree and mark `build_matched[b]` via lock-free
//      `std::atomic<uint8_t>` stores; the coordinator emits unmatched
//      `LEFT`/`FULL` build rows via `Drain()`.
// =============================================================================

#include "execution/operators/join_operators.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common/value.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/spill_partition_set.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

// PostgreSQL total-order comparison for two non-NULL IEEE-754 doubles
// (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`), matching
// `CompareNonNullPgValues` and `RowLayout::CompareColumn` verbatim.
inline int ComparePgFloat8(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan || b_nan) {
    if (a_nan && b_nan) {
      return 0;
    }
    return a_nan ? 1 : -1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

// Compares two non-NULL compact cells of identical ordered `LogicalType` stored
// at `(layout_a, row_a, col_a)` and `(layout_b, row_b, col_b)` under exact
// PostgreSQL total ordering with zero `Value` boxing on hot fixed/varlen types.
int CompareNonNullCompactCells(const RowLayout& layout_a, const uint8_t* row_a,
                               size_t col_a, const RowLayout& layout_b,
                               const uint8_t* row_b, size_t col_b) noexcept {
  const TypeId id = layout_a.types()[col_a].id;
  switch (id) {
    case TypeId::INT4: {
      const int32_t a = layout_a.GetInt4(row_a, col_a);
      const int32_t b = layout_b.GetInt4(row_b, col_b);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::INT8: {
      const int64_t a = layout_a.GetInt8(row_a, col_a);
      const int64_t b = layout_b.GetInt8(row_b, col_b);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::FLOAT8:
      return ComparePgFloat8(layout_a.GetFloat8(row_a, col_a),
                             layout_b.GetFloat8(row_b, col_b));

    case TypeId::NUMERIC: {
      const Int128 a = layout_a.GetNumeric(row_a, col_a);
      const Int128 b = layout_b.GetNumeric(row_b, col_b);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::DATE: {
      const int32_t a = layout_a.GetDate(row_a, col_a);
      const int32_t b = layout_b.GetDate(row_b, col_b);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::TIMESTAMP: {
      const int64_t a = layout_a.GetTimestamp(row_a, col_a);
      const int64_t b = layout_b.GetTimestamp(row_b, col_b);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::TIMESTAMPTZ: {
      const int64_t a = layout_a.GetTimestampTz(row_a, col_a);
      const int64_t b = layout_b.GetTimestampTz(row_b, col_b);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::INTERVAL:
      return ComparePgInterval(layout_a.GetInterval(row_a, col_a),
                               layout_b.GetInterval(row_b, col_b));

    case TypeId::UUID: {
      const PgUuid a = layout_a.GetUuid(row_a, col_a);
      const PgUuid b = layout_b.GetUuid(row_b, col_b);
      const int c = std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size());
      return (c < 0) ? -1 : ((c > 0) ? 1 : 0);
    }

    case TypeId::TEXT:
    case TypeId::BYTEA: {
      const std::string_view a = layout_a.GetStringView(row_a, col_a);
      const std::string_view b = layout_b.GetStringView(row_b, col_b);
      const size_t min_len = std::min(a.size(), b.size());
      const int c = (min_len > 0) ? std::memcmp(a.data(), b.data(), min_len) : 0;
      if (c != 0) {
        return (c < 0) ? -1 : 1;
      }
      return (a.size() < b.size()) ? -1 : ((a.size() > b.size()) ? 1 : 0);
    }

    default:
      return 0;
  }
}

// Writes `col_count` NULL cells into `dst` columns `[dst_col_offset .. +count)`
// at row `dst_row`.
void WriteNullColumns(DataChunk* dst, size_t dst_col_offset, size_t col_count,
                      size_t dst_row) {
  for (size_t c = 0; c < col_count; ++c) {
    dst->data(dst_col_offset + c).SetNull(dst_row);
  }
}

// Copies one logical cell from `src[src_row]` into `dst[dst_row]` without
// `Value` boxing across all scalar and composite types.
void CopyVectorCell(const Vector& src, size_t src_row, Vector* dst,
                    size_t dst_row) {
  const TypeId tid = src.type().id;
  if (tid == TypeId::SQL_NULL || src.IsNull(src_row)) {
    dst->SetNull(dst_row);
    return;
  }

  switch (tid) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      dst->SetNull(dst_row);
      return;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      dst->CopySlotFrom(dst_row, src, src_row);
      return;
    case TypeId::BOOLEAN:
      dst->SetBool(dst_row, src.GetBool(src_row));
      return;
    case TypeId::INT4:
      dst->SetInt4(dst_row, src.GetInt4(src_row));
      return;
    case TypeId::INT8:
      dst->SetInt8(dst_row, src.GetInt8(src_row));
      return;
    case TypeId::FLOAT8:
      dst->SetFloat8(dst_row, src.GetFloat8(src_row));
      return;
    case TypeId::TEXT:
      dst->SetText(dst_row, src.GetText(src_row));
      return;
    case TypeId::NUMERIC:
      dst->SetNumeric(dst_row, src.GetNumeric(src_row));
      return;
    case TypeId::DATE:
      dst->SetDate(dst_row, src.GetDate(src_row));
      return;
    case TypeId::TIMESTAMP:
      dst->SetTimestamp(dst_row, src.GetTimestamp(src_row));
      return;
    case TypeId::TIMESTAMPTZ:
      dst->SetTimestampTz(dst_row, src.GetTimestampTz(src_row));
      return;
    case TypeId::INTERVAL:
      dst->SetInterval(dst_row, src.GetInterval(src_row));
      return;
    case TypeId::UUID:
      dst->SetUuid(dst_row, src.GetUuid(src_row));
      return;
    case TypeId::BYTEA:
      dst->SetBytea(dst_row, src.GetBytea(src_row));
      return;
    case TypeId::JSONB:
      dst->SetJsonb(dst_row, src.GetJsonb(src_row));
      return;
  }
}

// Copies `col_count` cells from `src` at `src_row` into `dst` starting at
// `dst_col_offset` at `dst_row`.
void CopyChunkRowAt(const DataChunk& src, size_t src_row, DataChunk* dst,
                    size_t dst_col_offset, size_t dst_row) {
  const size_t n = src.column_count();
  for (size_t c = 0; c < n; ++c) {
    CopyVectorCell(src.data(c), src_row, &dst->data(dst_col_offset + c),
                   dst_row);
  }
}

// Bitset helpers for persistent per-block `spilled_build_matched`.
inline void SetBit(std::vector<uint8_t>& bits, uint64_t idx) noexcept {
  bits[static_cast<size_t>(idx >> 3)] |=
      static_cast<uint8_t>(1U << (idx & 7U));
}

inline bool TestBit(const std::vector<uint8_t>& bits, uint64_t idx) noexcept {
  return (bits[static_cast<size_t>(idx >> 3)] &
          static_cast<uint8_t>(1U << (idx & 7U))) != 0;
}

}  // namespace

// =============================================================================
// RangeJoinState
// =============================================================================

RangeJoinState::RangeJoinState(const ExecContext* ctx,
                               detail::PipelineTelemetryTable* tel,
                               const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->spill_dir : std::string{}) {
  const uint64_t eff_wm =
      std::max<uint64_t>(kMinWorkMemBytes, tracker.work_mem_bytes());
  block_budget_bytes = std::max<uint64_t>(kMinWorkMemBytes / 4, eff_wm / 4);
}

RangeJoinState::~RangeJoinState() noexcept { Cleanup(); }

void RangeJoinState::ClearIndex() noexcept {
  std::vector<uint32_t>().swap(sorted_ids);
  std::vector<EquiGroup>().swap(equi_groups);
  std::vector<uint32_t>().swap(seg_max_hi_row);
  if (tracked_index_bytes > 0) {
    tracker.Release(tracked_index_bytes);
    tracked_index_bytes = 0;
  }
}

Status RangeJoinState::BuildIndexForResidentTuples() {
  ClearIndex();

  if (build_tuples == nullptr || build_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  const uint64_t total_rows = build_tuples->RowCount();
  if (total_rows > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RangeJoinState: resident build block exceeds uint32_t row limit");
  }

  const size_t n_equi = equi_types.size();
  sorted_ids.reserve(static_cast<size_t>(total_rows));

  // Filter out build rows with NULL equi/range keys or statically empty
  // intervals (`lo > hi`, or `lo == hi` with strict `>` or `<`). Excluded rows
  // remain in `build_tuples` so `LEFT`/`FULL` `Drain()` emits them cleanly.
  // NOTE: `FLOAT8 NaN` is NOT NULL and is NEVER dropped here!
  for (uint64_t r = 0; r < total_rows; ++r) {
    const uint8_t* ptr = build_tuples->RowPtr(r);

    bool has_null = false;
    for (size_t e = 0; e < n_equi; ++e) {
      if (RowLayout::IsNull(ptr, e)) {
        has_null = true;
        break;
      }
    }
    if (has_null || RowLayout::IsNull(ptr, lo_col_idx)) {
      continue;
    }

    if (mode == RangeJoinMode::INTERVAL) {
      if (RowLayout::IsNull(ptr, hi_col_idx)) {
        continue;
      }
      const int lh_cmp = CompareNonNullCompactCells(
          build_row_layout, ptr, lo_col_idx, build_row_layout, ptr, hi_col_idx);
      if (lh_cmp > 0) {
        continue;
      }
      if (lh_cmp == 0 &&
          (lo_op == BinaryOp::GT || hi_op == BinaryOp::LT)) {
        continue;
      }
    }

    sorted_ids.push_back(static_cast<uint32_t>(r));
  }

  if (sorted_ids.empty()) {
    return Status::Ok();
  }

  // Sort searchable build row IDs ascending by `(equi_keys..., build_lo_key)`
  // using PG total-order comparison (`RowLayout::CompareRows`).
  const TupleDataCollection* tuples = build_tuples.get();
  const RowLayout* layout = &build_row_layout;
  const std::span<const SortOrderSpec> specs(sort_order_specs);
  std::sort(sorted_ids.begin(), sorted_ids.end(),
            [tuples, layout, specs](uint32_t a, uint32_t b) {
              const int c = layout->CompareRows(tuples->RowPtr(a),
                                                tuples->RowPtr(b), specs);
              return (c != 0) ? (c < 0) : (a < b);
            });

  // Partition `sorted_ids` into contiguous equi-key groups.
  const uint32_t n_valid = static_cast<uint32_t>(sorted_ids.size());
  if (n_equi == 0) {
    equi_groups.push_back(EquiGroup{0u, n_valid});
  } else {
    uint32_t g_start = 0;
    for (uint32_t i = 1; i < n_valid; ++i) {
      const uint8_t* prev_ptr = tuples->RowPtr(sorted_ids[g_start]);
      const uint8_t* cur_ptr = tuples->RowPtr(sorted_ids[i]);
      if (!layout->EqualCompactRowRanges(prev_ptr, cur_ptr, 0, n_equi)) {
        equi_groups.push_back(EquiGroup{g_start, i});
        g_start = i;
      }
    }
    equi_groups.push_back(EquiGroup{g_start, n_valid});
  }

  // For `INTERVAL` mode, construct the flat array-backed Max-Hi Segment Tree
  // over `sorted_ids[0 .. n_valid - 1]`. Every internal node stores the build
  // `row_id` with maximum `build_hi_key` in its subrange, giving `O(log M + K)`
  // point-in-interval pruning even with spanning `[0, +Inf]` intervals.
  if (mode == RangeJoinMode::INTERVAL) {
    seg_max_hi_row.assign(static_cast<size_t>(n_valid) * 4u, 0u);

    auto build_seg = [&](auto& self, uint32_t node_idx, uint32_t l,
                         uint32_t r) -> void {
      if (r - l == 1u) {
        seg_max_hi_row[node_idx] = sorted_ids[l];
        return;
      }
      const uint32_t mid = l + (r - l) / 2u;
      const uint32_t lc = node_idx * 2u;
      const uint32_t rc = lc + 1u;
      self(self, lc, l, mid);
      self(self, rc, mid, r);

      const uint32_t l_row = seg_max_hi_row[lc];
      const uint32_t r_row = seg_max_hi_row[rc];
      const int cmp = CompareNonNullCompactCells(
          *layout, tuples->RowPtr(l_row), hi_col_idx, *layout,
          tuples->RowPtr(r_row), hi_col_idx);
      seg_max_hi_row[node_idx] = (cmp >= 0) ? l_row : r_row;
    };

    build_seg(build_seg, 1u, 0u, n_valid);
  }

  // Account exact index array footprints in `MemoryTracker`.
  tracked_index_bytes =
      sorted_ids.capacity() * sizeof(uint32_t) +
      equi_groups.capacity() * sizeof(EquiGroup) +
      seg_max_hi_row.capacity() * sizeof(uint32_t);
  if (tracked_index_bytes > 0) {
    tracker.Reserve(tracked_index_bytes);
  }

  return Status::Ok();
}

Status RangeJoinState::FlushResidentBuildBlock() {
  if (build_tuples == nullptr || build_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  if (!spilled) {
    build_spill_file.Configure(spill_dir, "range_join_build",
                               SpillCompressionEnabled(exec_ctx));
    spilled = true;
  }

  const uint64_t start_off = build_spill_file.CurrentWriteOffset();
  const uint64_t row_count = build_tuples->RowCount();

  for (uint64_t r = 0; r < row_count; ++r) {
    if (exec_ctx != nullptr && (r % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st =
            build_row_layout.SerializeRow(build_tuples->RowPtr(r), &spill_rec_buf);
        !st.ok()) {
      return st;
    }
    if (Status st = build_spill_file.AppendRecord(spill_rec_buf); !st.ok()) {
      return st;
    }
  }

  if (Status st = build_spill_file.Flush(); !st.ok()) {
    return st;
  }

  const uint64_t end_off = build_spill_file.CurrentWriteOffset();
  build_blocks.push_back(BuildBlockDesc{start_off, end_off, row_count});
  build_tuples->Reset();
  ClearIndex();
  return Status::Ok();
}

Status RangeJoinState::LoadSpilledBuildBlock(size_t block_idx) {
  if (block_idx >= build_blocks.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RangeJoinState: build block index out of bounds");
  }

  ClearIndex();
  build_tuples->Reset();

  const BuildBlockDesc& desc = build_blocks[block_idx];
  SequentialSpillFile::Reader reader =
      build_spill_file.NewRangeReader(desc.start_offset, desc.end_offset);

  uint64_t loaded = 0;
  while (reader.Valid()) {
    if (exec_ctx != nullptr && (loaded % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    auto row_res = build_tuples->AppendSerializedRow(reader.Payload());
    if (!row_res.ok()) {
      return row_res.status();
    }
    ++loaded;
    reader.Next();
  }
  if (!reader.status().ok()) {
    return reader.status();
  }

  return BuildIndexForResidentTuples();
}

void RangeJoinState::ReportTelemetry() noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  const uint64_t total_disk = build_spill_file.TotalDiskBytes();
  const uint64_t total_uncomp = build_spill_file.TotalUncompressedBytes();
  const uint32_t total_runs = static_cast<uint32_t>(build_blocks.size());

  const uint64_t delta_disk =
      (total_disk > reported_spilled_bytes)
          ? (total_disk - reported_spilled_bytes)
          : 0u;
  const uint64_t delta_uncomp =
      (total_uncomp > reported_spilled_uncompressed_bytes)
          ? (total_uncomp - reported_spilled_uncompressed_bytes)
          : 0u;
  const uint32_t delta_runs =
      (total_runs > reported_spill_runs) ? (total_runs - reported_spill_runs)
                                         : 0u;

  if (tracker.peak_bytes() > 0 || delta_disk > 0 || delta_runs > 0 ||
      delta_uncomp > 0) {
    telemetry->RecordMemoryStats(plan_node, tracker.peak_bytes(), delta_disk,
                                 delta_runs, delta_uncomp);
    reported_spilled_bytes += delta_disk;
    reported_spilled_uncompressed_bytes += delta_uncomp;
    reported_spill_runs += delta_runs;
  }
}

void RangeJoinState::Cleanup() noexcept {
  if (closed) {
    return;
  }

  ClearIndex();

  if (build_tuples != nullptr) {
    build_tuples->Reset();
  }

  build_matched.reset();
  build_matched_count = 0;
  if (tracked_matched_bytes > 0) {
    tracker.Release(tracked_matched_bytes);
    tracked_matched_bytes = 0;
  }

  std::vector<std::vector<uint8_t>>().swap(spilled_build_matched);
  if (tracked_spilled_matched_bytes > 0) {
    tracker.Release(tracked_spilled_matched_bytes);
    tracked_spilled_matched_bytes = 0;
  }

  ReportTelemetry();
  build_spill_file.Reset();
  build_blocks.clear();
  std::string().swap(spill_rec_buf);
  closed = true;
}

// =============================================================================
// RangeJoinBuildSink
// =============================================================================

RangeJoinBuildSink::RangeJoinBuildSink(
    std::shared_ptr<RangeJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> build_equi_keys,
    std::unique_ptr<BoundExpr> build_lo_key,
    std::unique_ptr<BoundExpr> build_hi_key, const ExecContext* exec_ctx)
    : state_(std::move(state)),
      build_equi_keys_(std::move(build_equi_keys)),
      build_lo_key_(std::move(build_lo_key)),
      build_hi_key_(std::move(build_hi_key)),
      exec_ctx_(exec_ctx),
      key_exec_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }

  // Construct compact Build row schema:
  //   `[equi_keys..., build_lo_key, (build_hi_key?), payload...]`
  std::vector<LogicalType> row_types;
  const size_t n_equi = build_equi_keys_.size();
  const size_t n_range_keys =
      (state_->mode == RangeJoinMode::INTERVAL) ? 2u : 1u;
  row_types.reserve(n_equi + n_range_keys + state_->build_types.size());

  state_->equi_order_specs.clear();
  state_->sort_order_specs.clear();
  for (size_t i = 0; i < n_equi; ++i) {
    row_types.push_back(state_->equi_types[i]);
    state_->equi_order_specs.push_back(
        SortOrderSpec{/*is_desc=*/false, /*nulls_first=*/false});
    state_->sort_order_specs.push_back(
        SortOrderSpec{/*is_desc=*/false, /*nulls_first=*/false});
    key_exec_.AddExpression(*build_equi_keys_[i]);
  }

  state_->lo_col_idx = n_equi;
  row_types.push_back(state_->range_type);
  state_->sort_order_specs.push_back(
      SortOrderSpec{/*is_desc=*/false, /*nulls_first=*/false});
  key_exec_.AddExpression(*build_lo_key_);

  if (state_->mode == RangeJoinMode::INTERVAL) {
    state_->hi_col_idx = n_equi + 1u;
    row_types.push_back(state_->range_type);
    key_exec_.AddExpression(*build_hi_key_);
  } else {
    state_->hi_col_idx = 0;
  }

  state_->payload_offset = n_equi + n_range_keys;
  for (const LogicalType& t : state_->build_types) {
    row_types.push_back(t);
  }

  key_vecs_.reserve(n_equi + n_range_keys);
  for (size_t i = 0; i < n_equi + n_range_keys; ++i) {
    key_vecs_.emplace_back(row_types[i]);
  }
  combined_cols_.reserve(row_types.size());
  for (const LogicalType& t : row_types) {
    combined_cols_.emplace_back(t);
  }

  state_->build_row_layout = RowLayout(std::move(row_types));
  state_->build_tuples = std::make_unique<TupleDataCollection>(
      state_->build_row_layout, &state_->tracker);
}

Result<SinkResult> RangeJoinBuildSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RangeJoinBuildSink::Consume called with null state");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  const size_t n_keys = state_->payload_offset;
  for (size_t k = 0; k < n_keys; ++k) {
    if (Status st = key_exec_.EvaluateExpression(k, chunk, &key_vecs_[k]);
        !st.ok()) {
      for (size_t j = 0; j < k; ++j) {
        key_vecs_[j].ReleaseSharedRef();
      }
      state_->Cleanup();
      return st;
    }
  }

  for (size_t k = 0; k < n_keys; ++k) {
    combined_cols_[k].Reference(key_vecs_[k]);
  }
  for (size_t c = 0; c < state_->build_types.size(); ++c) {
    combined_cols_[n_keys + c].Reference(chunk.data(c));
  }

  auto release_refs = [&]() noexcept {
    for (Vector& v : combined_cols_) {
      v.ReleaseSharedRef();
    }
    for (Vector& v : key_vecs_) {
      v.ReleaseSharedRef();
    }
  };

  for (size_t r = 0; r < row_count; ++r) {
    (void)state_->build_tuples->AppendRowFromVectors(combined_cols_, r);

    // Flush bounded `<= eff_wm / 4` build blocks to `SequentialSpillFile` when
    // resident data exceeds the block budget.
    if (state_->build_tuples->ResidentBytes() >= state_->block_budget_bytes &&
        state_->build_tuples->RowCount() > 0) {
      if (Status st = state_->FlushResidentBuildBlock(); !st.ok()) {
        release_refs();
        state_->Cleanup();
        return st;
      }
    }
  }

  release_refs();
  return SinkResult::NEED_MORE_INPUT;
}

Status RangeJoinBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RangeJoinBuildSink::Finalize called with null state");
  }

  const uint64_t eff_wm =
      std::max<uint64_t>(kMinWorkMemBytes, state_->tracker.work_mem_bytes());
  const uint64_t in_mem_limit =
      std::max<uint64_t>(kMinWorkMemBytes / 2, eff_wm / 2);

  if (!state_->spilled && state_->build_tuples != nullptr &&
      state_->build_tuples->RowCount() > 0) {
    const uint64_t n = state_->build_tuples->RowCount();
    const uint64_t index_est =
        n * sizeof(uint32_t) +
        (state_->mode == RangeJoinMode::INTERVAL ? n * 4u * sizeof(uint32_t)
                                                 : 0u) +
        (state_->build_outer ? n : 0u);

    if (state_->build_tuples->ResidentBytes() + index_est > in_mem_limit) {
      if (Status st = state_->FlushResidentBuildBlock(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
  }

  if (state_->spilled) {
    if (state_->build_tuples != nullptr &&
        state_->build_tuples->RowCount() > 0) {
      if (Status st = state_->FlushResidentBuildBlock(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }

    if (state_->build_outer && !state_->build_blocks.empty()) {
      state_->spilled_build_matched.resize(state_->build_blocks.size());
      uint64_t total_bit_bytes = 0;
      for (size_t b = 0; b < state_->build_blocks.size(); ++b) {
        const size_t n_bytes =
            static_cast<size_t>((state_->build_blocks[b].row_count + 7u) / 8u);
        state_->spilled_build_matched[b].assign(n_bytes, 0u);
        total_bit_bytes += state_->spilled_build_matched[b].capacity();
      }
      state_->tracked_spilled_matched_bytes = total_bit_bytes;
      if (total_bit_bytes > 0) {
        state_->tracker.Reserve(total_bit_bytes);
      }
    }
  } else {
    if (Status st = state_->BuildIndexForResidentTuples(); !st.ok()) {
      state_->Cleanup();
      return st;
    }

    if (state_->build_outer && state_->build_tuples != nullptr &&
        state_->build_tuples->RowCount() > 0) {
      const uint64_t n = state_->build_tuples->RowCount();
      state_->build_matched = std::make_unique<std::atomic<uint8_t>[]>(
          static_cast<size_t>(n));
      for (uint64_t i = 0; i < n; ++i) {
        state_->build_matched[static_cast<size_t>(i)].store(
            0u, std::memory_order_relaxed);
      }
      state_->build_matched_count = n;
      state_->tracked_matched_bytes = n * sizeof(std::atomic<uint8_t>);
      state_->tracker.Reserve(state_->tracked_matched_bytes);
    }
  }

  state_->build_finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

// =============================================================================
// RangeJoinProbeOp
// =============================================================================

RangeJoinProbeOp::RangeJoinProbeOp(
    std::shared_ptr<RangeJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> probe_equi_keys,
    std::unique_ptr<BoundExpr> probe_range_key,
    std::unique_ptr<BoundExpr> residual_condition, const ExecContext* exec_ctx,
    bool owns_shared_cleanup)
    : state_(std::move(state)),
      probe_equi_keys_(std::move(probe_equi_keys)),
      probe_range_key_(std::move(probe_range_key)),
      residual_condition_(std::move(residual_condition)),
      exec_ctx_(exec_ctx),
      owns_shared_cleanup_(owns_shared_cleanup),
      probe_key_exec_(exec_ctx),
      residual_exec_(exec_ctx),
      eval_out_(LogicalType{TypeId::BOOLEAN}) {
  if (state_ == nullptr) {
    return;
  }

  const size_t n_equi = probe_equi_keys_.size();
  active_key_vecs_.reserve(n_equi + 1u);
  for (size_t i = 0; i < n_equi; ++i) {
    probe_key_exec_.AddExpression(*probe_equi_keys_[i]);
    active_key_vecs_.emplace_back(state_->equi_types[i]);
  }
  probe_key_exec_.AddExpression(*probe_range_key_);
  active_key_vecs_.emplace_back(state_->range_type);

  if (residual_condition_ != nullptr) {
    residual_exec_.AddExpression(*residual_condition_);
  }

  // Construct compact layout for spilled probe buffering:
  //   `[probe_equi_keys..., probe_range_key, probe_payload...]`
  std::vector<LogicalType> pbuf_types;
  pbuf_types.reserve(n_equi + 1u + state_->probe_types.size());
  for (const LogicalType& t : state_->equi_types) {
    pbuf_types.push_back(t);
  }
  probe_buf_range_col_ = n_equi;
  pbuf_types.push_back(state_->range_type);
  probe_buf_payload_offset_ = n_equi + 1u;
  for (const LogicalType& t : state_->probe_types) {
    pbuf_types.push_back(t);
  }
  probe_combined_cols_.reserve(pbuf_types.size());
  for (const LogicalType& t : pbuf_types) {
    probe_combined_cols_.emplace_back(t);
  }
  probe_buf_layout_ = RowLayout(std::move(pbuf_types));
}

RangeJoinProbeOp::~RangeJoinProbeOp() noexcept { Close(); }

std::unique_ptr<PhysicalOperator> RangeJoinProbeOp::CloneForWorker() const {
  std::vector<std::unique_ptr<BoundExpr>> cloned_equi;
  cloned_equi.reserve(probe_equi_keys_.size());
  for (const auto& k : probe_equi_keys_) {
    cloned_equi.push_back(k ? k->Clone() : nullptr);
  }
  return std::make_unique<RangeJoinProbeOp>(
      state_, std::move(cloned_equi),
      probe_range_key_ ? probe_range_key_->Clone() : nullptr,
      residual_condition_ ? residual_condition_->Clone() : nullptr, exec_ctx_,
      /*owns_shared_cleanup=*/false);
}

void RangeJoinProbeOp::ReleaseSpilledProbeBuffer() noexcept {
  if (probe_buf_ != nullptr) {
    probe_buf_->Reset();
  }
  std::vector<uint8_t>().swap(probe_buf_matched_);
  if (tracked_probe_matched_bytes_ > 0 && state_ != nullptr) {
    state_->tracker.Release(tracked_probe_matched_bytes_);
    tracked_probe_matched_bytes_ = 0;
  }
}

void RangeJoinProbeOp::Close() noexcept {
  for (Vector& v : active_key_vecs_) {
    v.ReleaseSharedRef();
  }
  for (Vector& v : probe_combined_cols_) {
    v.ReleaseSharedRef();
  }
  ReleaseSpilledProbeBuffer();
  probe_buf_.reset();
  if (owns_shared_cleanup_ && state_ != nullptr) {
    state_->Cleanup();
  }
}

void RangeJoinProbeOp::CollectCandidateMatchesForVectors(
    std::span<const Vector> equi_vecs, const Vector& range_vec,
    size_t row_idx) {
  cand_build_rows_.clear();

  if (state_->sorted_ids.empty() || state_->equi_groups.empty()) {
    return;
  }

  // SQL 3VL: any NULL equi or range key yields zero matches.
  // (`FLOAT8 NaN` is NOT NULL and proceeds into PG total-order search!)
  for (const Vector& ev : equi_vecs) {
    if (ev.IsNull(row_idx)) {
      return;
    }
  }
  if (range_vec.IsNull(row_idx)) {
    return;
  }

  const TupleDataCollection* tuples = state_->build_tuples.get();
  const RowLayout& b_layout = state_->build_row_layout;
  const std::vector<uint32_t>& sorted_ids = state_->sorted_ids;

  // 1. Locate matching equi-key group slice `[g_start, g_end)` in O(log G).
  uint32_t g_start = 0;
  uint32_t g_end = 0;
  if (equi_vecs.empty()) {
    g_start = state_->equi_groups[0].start;
    g_end = state_->equi_groups[0].end;
  } else {
    const std::span<const SortOrderSpec> eq_specs(state_->equi_order_specs);
    size_t lo = 0;
    size_t hi = state_->equi_groups.size();
    bool found = false;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2u;
      const uint8_t* rep =
          tuples->RowPtr(sorted_ids[state_->equi_groups[mid].start]);
      const int cmp = b_layout.CompareVectorsToCompactRow(equi_vecs, row_idx, rep,
                                                          eq_specs, 0);
      if (cmp == 0) {
        g_start = state_->equi_groups[mid].start;
        g_end = state_->equi_groups[mid].end;
        found = true;
        break;
      }
      if (cmp < 0) {
        hi = mid;
      } else {
        lo = mid + 1u;
      }
    }
    if (!found) {
      return;
    }
  }

  const std::span<const Vector> range_span(&range_vec, 1u);
  const SortOrderSpec asc_one{/*is_desc=*/false, /*nulls_first=*/false};
  const std::span<const SortOrderSpec> one_spec(&asc_one, 1u);

  // Returns compare(probe_range_key, build_row[col_idx]) in {-1, 0, +1}.
  auto cmp_probe_vs_build = [&](uint32_t b_row_id, size_t col_idx) -> int {
    return b_layout.CompareVectorsToCompactRow(
        range_span, row_idx, tuples->RowPtr(b_row_id), one_spec, col_idx);
  };

  // lower_bound: first index i in [g_start, g_end) with build_lo >= probe
  //              (equivalently, cmp(probe, build_lo) <= 0).
  auto find_lower_bound = [&]() -> uint32_t {
    uint32_t lo = g_start;
    uint32_t hi = g_end;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2u;
      if (cmp_probe_vs_build(sorted_ids[mid], state_->lo_col_idx) > 0) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  // upper_bound: first index i in [g_start, g_end) with build_lo > probe
  //              (equivalently, cmp(probe, build_lo) < 0).
  auto find_upper_bound = [&]() -> uint32_t {
    uint32_t lo = g_start;
    uint32_t hi = g_end;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2u;
      if (cmp_probe_vs_build(sorted_ids[mid], state_->lo_col_idx) >= 0) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  // 2a. SINGLE_INEQ mode: O(log M) binary search yields one contiguous slice.
  if (state_->mode == RangeJoinMode::SINGLE_INEQ) {
    uint32_t match_lo = g_start;
    uint32_t match_hi = g_start;
    switch (state_->lo_op) {
      case BinaryOp::GTE:  // probe >= build_lo  <=> build_lo <= probe
        match_lo = g_start;
        match_hi = find_upper_bound();
        break;
      case BinaryOp::GT:   // probe > build_lo   <=> build_lo < probe
        match_lo = g_start;
        match_hi = find_lower_bound();
        break;
      case BinaryOp::LTE:  // probe <= build_lo  <=> build_lo >= probe
        match_lo = find_lower_bound();
        match_hi = g_end;
        break;
      case BinaryOp::LT:   // probe < build_lo   <=> build_lo > probe
        match_lo = find_upper_bound();
        match_hi = g_end;
        break;
      default:
        return;
    }

    cand_build_rows_.reserve(static_cast<size_t>(match_hi - match_lo));
    for (uint32_t i = match_lo; i < match_hi; ++i) {
      cand_build_rows_.push_back(sorted_ids[i]);
    }
    return;
  }

  // 2b. INTERVAL mode: find lower-bound prefix [g_start, hi_bound), then walk
  //     the Max-Hi Segment Tree iteratively in O(log M + K) pruning any subtree
  //     whose max `build_hi_key` cannot satisfy `probe <hi_op> max_hi`.
  const uint32_t hi_bound =
      (state_->lo_op == BinaryOp::GTE) ? find_upper_bound() : find_lower_bound();
  if (hi_bound <= g_start) {
    return;
  }

  const uint32_t n_valid = static_cast<uint32_t>(sorted_ids.size());
  seg_stack_.clear();
  seg_stack_.emplace_back(1u, 0u, n_valid);

  while (!seg_stack_.empty()) {
    const auto [node_idx, nl, nr] = seg_stack_.back();
    seg_stack_.pop_back();

    if (nr <= g_start || nl >= hi_bound) {
      continue;
    }

    const uint32_t max_row_id = state_->seg_max_hi_row[node_idx];
    const int hi_cmp = cmp_probe_vs_build(max_row_id, state_->hi_col_idx);
    if (state_->hi_op == BinaryOp::LTE) {
      // Need probe <= build_hi; prune if probe > max_hi.
      if (hi_cmp > 0) {
        continue;
      }
    } else {
      // Need probe < build_hi; prune if probe >= max_hi.
      if (hi_cmp >= 0) {
        continue;
      }
    }

    if (nr - nl == 1u) {
      cand_build_rows_.push_back(sorted_ids[nl]);
      continue;
    }

    const uint32_t mid = nl + (nr - nl) / 2u;
    const uint32_t lc = node_idx * 2u;
    const uint32_t rc = lc + 1u;
    // Push right child first so left child pops first (deterministic order).
    if (mid < hi_bound && nr > g_start) {
      seg_stack_.emplace_back(rc, mid, nr);
    }
    if (nl < hi_bound && mid > g_start) {
      seg_stack_.emplace_back(lc, nl, mid);
    }
  }
}

void RangeJoinProbeOp::CollectCandidateMatchesForCompactProbe(
    const uint8_t* probe_row_ptr) {
  cand_build_rows_.clear();

  if (state_->sorted_ids.empty() || state_->equi_groups.empty()) {
    return;
  }

  const size_t n_equi = state_->equi_types.size();
  for (size_t e = 0; e < n_equi; ++e) {
    if (RowLayout::IsNull(probe_row_ptr, e)) {
      return;
    }
  }
  if (RowLayout::IsNull(probe_row_ptr, probe_buf_range_col_)) {
    return;
  }

  const TupleDataCollection* tuples = state_->build_tuples.get();
  const RowLayout& b_layout = state_->build_row_layout;
  const std::vector<uint32_t>& sorted_ids = state_->sorted_ids;

  // 1. Locate equi-key group slice [g_start, g_end) in O(log G).
  uint32_t g_start = 0;
  uint32_t g_end = 0;
  if (n_equi == 0) {
    g_start = state_->equi_groups[0].start;
    g_end = state_->equi_groups[0].end;
  } else {
    size_t lo = 0;
    size_t hi = state_->equi_groups.size();
    bool found = false;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2u;
      const uint8_t* rep =
          tuples->RowPtr(sorted_ids[state_->equi_groups[mid].start]);
      int cmp = 0;
      for (size_t e = 0; e < n_equi; ++e) {
        cmp = CompareNonNullCompactCells(probe_buf_layout_, probe_row_ptr, e,
                                         b_layout, rep, e);
        if (cmp != 0) {
          break;
        }
      }
      if (cmp == 0) {
        g_start = state_->equi_groups[mid].start;
        g_end = state_->equi_groups[mid].end;
        found = true;
        break;
      }
      if (cmp < 0) {
        hi = mid;
      } else {
        lo = mid + 1u;
      }
    }
    if (!found) {
      return;
    }
  }

  auto cmp_probe_vs_build = [&](uint32_t b_row_id, size_t col_idx) -> int {
    return CompareNonNullCompactCells(
        probe_buf_layout_, probe_row_ptr, probe_buf_range_col_, b_layout,
        tuples->RowPtr(b_row_id), col_idx);
  };

  auto find_lower_bound = [&]() -> uint32_t {
    uint32_t lo = g_start;
    uint32_t hi = g_end;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2u;
      if (cmp_probe_vs_build(sorted_ids[mid], state_->lo_col_idx) > 0) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  auto find_upper_bound = [&]() -> uint32_t {
    uint32_t lo = g_start;
    uint32_t hi = g_end;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2u;
      if (cmp_probe_vs_build(sorted_ids[mid], state_->lo_col_idx) >= 0) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  if (state_->mode == RangeJoinMode::SINGLE_INEQ) {
    uint32_t match_lo = g_start;
    uint32_t match_hi = g_start;
    switch (state_->lo_op) {
      case BinaryOp::GTE:
        match_lo = g_start;
        match_hi = find_upper_bound();
        break;
      case BinaryOp::GT:
        match_lo = g_start;
        match_hi = find_lower_bound();
        break;
      case BinaryOp::LTE:
        match_lo = find_lower_bound();
        match_hi = g_end;
        break;
      case BinaryOp::LT:
        match_lo = find_upper_bound();
        match_hi = g_end;
        break;
      default:
        return;
    }

    cand_build_rows_.reserve(static_cast<size_t>(match_hi - match_lo));
    for (uint32_t i = match_lo; i < match_hi; ++i) {
      cand_build_rows_.push_back(sorted_ids[i]);
    }
    return;
  }

  const uint32_t hi_bound =
      (state_->lo_op == BinaryOp::GTE) ? find_upper_bound() : find_lower_bound();
  if (hi_bound <= g_start) {
    return;
  }

  const uint32_t n_valid = static_cast<uint32_t>(sorted_ids.size());
  seg_stack_.clear();
  seg_stack_.emplace_back(1u, 0u, n_valid);

  while (!seg_stack_.empty()) {
    const auto [node_idx, nl, nr] = seg_stack_.back();
    seg_stack_.pop_back();

    if (nr <= g_start || nl >= hi_bound) {
      continue;
    }

    const uint32_t max_row_id = state_->seg_max_hi_row[node_idx];
    const int hi_cmp = cmp_probe_vs_build(max_row_id, state_->hi_col_idx);
    if (state_->hi_op == BinaryOp::LTE) {
      if (hi_cmp > 0) {
        continue;
      }
    } else {
      if (hi_cmp >= 0) {
        continue;
      }
    }

    if (nr - nl == 1u) {
      cand_build_rows_.push_back(sorted_ids[nl]);
      continue;
    }

    const uint32_t mid = nl + (nr - nl) / 2u;
    const uint32_t lc = node_idx * 2u;
    const uint32_t rc = lc + 1u;
    if (mid < hi_bound && nr > g_start) {
      seg_stack_.emplace_back(rc, mid, nr);
    }
    if (nl < hi_bound && mid > g_start) {
      seg_stack_.emplace_back(lc, nl, mid);
    }
  }
}

Result<bool> RangeJoinProbeOp::EvaluateResidualForVectorProbe(
    const DataChunk& probe_chunk, size_t probe_row,
    const uint8_t* build_row_ptr) {
  if (residual_condition_ == nullptr) {
    return true;
  }

  if (!eval_chunk_init_) {
    std::vector<LogicalType> eval_types;
    eval_types.reserve(state_->build_types.size() + state_->probe_types.size());
    if (state_->output_build_first) {
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
    } else {
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
    }
    eval_chunk_.Initialize(eval_types, 1);
    eval_chunk_init_ = true;
  }

  eval_chunk_.Reset();
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        &eval_chunk_, 0, 0);
    CopyChunkRowAt(probe_chunk, probe_row, &eval_chunk_,
                   state_->build_types.size(), 0);
  } else {
    CopyChunkRowAt(probe_chunk, probe_row, &eval_chunk_, 0, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        &eval_chunk_, 0, state_->probe_types.size());
  }
  eval_chunk_.SetCardinality(1);

  if (Status st = residual_exec_.EvaluateExpression(0, eval_chunk_, &eval_out_);
      !st.ok()) {
    return st;
  }
  return !eval_out_.IsNull(0) && eval_out_.GetBool(0);
}

Result<bool> RangeJoinProbeOp::EvaluateResidualForCompactProbe(
    const uint8_t* probe_row_ptr, const uint8_t* build_row_ptr) {
  if (residual_condition_ == nullptr) {
    return true;
  }

  if (!eval_chunk_init_) {
    std::vector<LogicalType> eval_types;
    eval_types.reserve(state_->build_types.size() + state_->probe_types.size());
    if (state_->output_build_first) {
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
    } else {
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
    }
    eval_chunk_.Initialize(eval_types, 1);
    eval_chunk_init_ = true;
  }

  eval_chunk_.Reset();
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        &eval_chunk_, 0, 0);
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        &eval_chunk_, 0, state_->build_types.size());
  } else {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        &eval_chunk_, 0, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        &eval_chunk_, 0, state_->probe_types.size());
  }
  eval_chunk_.SetCardinality(1);

  if (Status st = residual_exec_.EvaluateExpression(0, eval_chunk_, &eval_out_);
      !st.ok()) {
    return st;
  }
  return !eval_out_.IsNull(0) && eval_out_.GetBool(0);
}

void RangeJoinProbeOp::EmitMatchedVectorRow(const DataChunk& probe_chunk,
                                            size_t probe_row,
                                            const uint8_t* build_row_ptr,
                                            DataChunk* output,
                                            size_t out_row) const {
  if (state_->join_type == JoinType::SEMI) {
    CopyChunkRowAt(probe_chunk, probe_row, output, 0, out_row);
    return;
  }
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        output, out_row, 0);
    CopyChunkRowAt(probe_chunk, probe_row, output, state_->build_types.size(),
                   out_row);
  } else {
    CopyChunkRowAt(probe_chunk, probe_row, output, 0, out_row);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        output, out_row, state_->probe_types.size());
  }
}

void RangeJoinProbeOp::EmitUnmatchedVectorProbeRow(
    const DataChunk& probe_chunk, size_t probe_row, DataChunk* output,
    size_t out_row) const {
  if (state_->join_type == JoinType::ANTI) {
    CopyChunkRowAt(probe_chunk, probe_row, output, 0, out_row);
    return;
  }
  if (state_->output_build_first) {
    WriteNullColumns(output, 0, state_->build_types.size(), out_row);
    CopyChunkRowAt(probe_chunk, probe_row, output, state_->build_types.size(),
                   out_row);
  } else {
    CopyChunkRowAt(probe_chunk, probe_row, output, 0, out_row);
    WriteNullColumns(output, state_->probe_types.size(),
                     state_->build_types.size(), out_row);
  }
}

void RangeJoinProbeOp::EmitMatchedCompactRow(const uint8_t* probe_row_ptr,
                                             const uint8_t* build_row_ptr,
                                             DataChunk* output,
                                             size_t out_row) const {
  if (state_->join_type == JoinType::SEMI) {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    return;
  }
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        output, out_row, 0);
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, state_->build_types.size());
  } else {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        output, out_row, state_->probe_types.size());
  }
}

void RangeJoinProbeOp::EmitUnmatchedCompactProbeRow(
    const uint8_t* probe_row_ptr, DataChunk* output, size_t out_row) const {
  if (state_->join_type == JoinType::ANTI) {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    return;
  }
  if (state_->output_build_first) {
    WriteNullColumns(output, 0, state_->build_types.size(), out_row);
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, state_->build_types.size());
  } else {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    WriteNullColumns(output, state_->probe_types.size(),
                     state_->build_types.size(), out_row);
  }
}

void RangeJoinProbeOp::EmitUnmatchedBuildRow(const uint8_t* build_row_ptr,
                                             DataChunk* output,
                                             size_t out_row) const {
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        output, out_row, 0);
    WriteNullColumns(output, state_->build_types.size(),
                     state_->probe_types.size(), out_row);
  } else {
    WriteNullColumns(output, 0, state_->probe_types.size(), out_row);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, state_->payload_offset, state_->build_types.size(),
        output, out_row, state_->probe_types.size());
  }
}

Result<OperatorResult> RangeJoinProbeOp::ExecuteInMemory(const DataChunk& input,
                                                         DataChunk* output) {
  const size_t n_rows = input.size();
  if (n_rows == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  const size_t n_equi = probe_equi_keys_.size();

  if (!active_chunk_ready_) {
    for (size_t k = 0; k < n_equi + 1u; ++k) {
      if (Status st =
              probe_key_exec_.EvaluateExpression(k, input, &active_key_vecs_[k]);
          !st.ok()) {
        for (size_t j = 0; j < k; ++j) {
          active_key_vecs_[j].ReleaseSharedRef();
        }
        return st;
      }
    }
    active_chunk_ready_ = true;
    active_probe_row_ = 0;
    active_cand_idx_ = 0;
    active_probe_matched_ = false;
    cand_build_rows_.clear();
  }

  const std::span<const Vector> equi_span(active_key_vecs_.data(), n_equi);
  const Vector& range_vec = active_key_vecs_[n_equi];

  size_t out_row = 0;
  size_t cancel_ticks = 0;
  const bool is_semi = (state_->join_type == JoinType::SEMI);
  const bool is_anti = (state_->join_type == JoinType::ANTI);

  while (active_probe_row_ < n_rows) {
    if (exec_ctx_ != nullptr && (++cancel_ticks % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (active_cand_idx_ == 0 && !active_probe_matched_) {
      CollectCandidateMatchesForVectors(equi_span, range_vec,
                                        active_probe_row_);
    }

    while (active_cand_idx_ < cand_build_rows_.size()) {
      if (out_row >= kStandardVectorSize) {
        output->SetCardinality(out_row);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }

      const uint32_t b_row_id = cand_build_rows_[active_cand_idx_++];
      const uint8_t* b_ptr = state_->build_tuples->RowPtr(b_row_id);

      auto pred_res =
          EvaluateResidualForVectorProbe(input, active_probe_row_, b_ptr);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      if (!pred_res.value()) {
        continue;
      }

      active_probe_matched_ = true;
      if (state_->build_outer && b_row_id < state_->build_matched_count) {
        state_->build_matched[b_row_id].store(1u, std::memory_order_relaxed);
      }

      if (is_anti) {
        // First match disqualifies this probe row for `ANTI`.
        active_cand_idx_ = cand_build_rows_.size();
        break;
      }

      EmitMatchedVectorRow(input, active_probe_row_, b_ptr, output, out_row++);

      if (is_semi) {
        // Emit probe row at most once for `SEMI`.
        active_cand_idx_ = cand_build_rows_.size();
        break;
      }
    }

    if (!active_probe_matched_ && (state_->probe_outer || is_anti)) {
      if (out_row >= kStandardVectorSize) {
        output->SetCardinality(out_row);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      EmitUnmatchedVectorProbeRow(input, active_probe_row_, output, out_row++);
    }

    ++active_probe_row_;
    active_cand_idx_ = 0;
    active_probe_matched_ = false;
  }

  for (Vector& v : active_key_vecs_) {
    v.ReleaseSharedRef();
  }
  active_chunk_ready_ = false;
  output->SetCardinality(out_row);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> RangeJoinProbeOp::ExecuteSpilledProbeBatch(
    DataChunk* output) {
  if (probe_buf_ == nullptr || probe_buf_->RowCount() == 0) {
    spill_probe_phase_ = SpillProbePhase::BUFFERING;
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  const uint64_t n_probes = probe_buf_->RowCount();
  const bool is_semi = (state_->join_type == JoinType::SEMI);
  const bool is_anti = (state_->join_type == JoinType::ANTI);
  const bool track_probe_match = (state_->probe_outer || is_semi || is_anti);

  size_t out_row = 0;
  size_t cancel_ticks = 0;

  while (true) {
    if (spill_probe_phase_ == SpillProbePhase::PROBING_BLOCKS) {
      if (spill_block_idx_ >= state_->build_blocks.size()) {
        // Finished probing all build blocks for this buffered probe batch.
        state_->ClearIndex();
        state_->build_tuples->Reset();
        spill_block_loaded_ = false;

        if (state_->probe_outer || is_anti) {
          spill_probe_phase_ = SpillProbePhase::EMITTING_UNMATCHED_PROBES;
          spill_probe_row_ = 0;
          continue;
        }

        ReleaseSpilledProbeBuffer();
        spill_probe_phase_ = SpillProbePhase::BUFFERING;
        output->SetCardinality(out_row);
        return OperatorResult::NEED_MORE_INPUT;
      }

      if (!spill_block_loaded_) {
        if (Status st = state_->LoadSpilledBuildBlock(spill_block_idx_);
            !st.ok()) {
          return st;
        }
        spill_block_loaded_ = true;
        spill_probe_row_ = 0;
        spill_cand_idx_ = 0;
        cand_build_rows_.clear();
      }

      while (spill_probe_row_ < n_probes) {
        if (exec_ctx_ != nullptr && (++cancel_ticks % kCancelCheckStride) == 0) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        // Skip probe rows already matched in an earlier build block for
        // `SEMI`/`ANTI` (guarantees single emission / exact anti semantics).
        if ((is_semi || is_anti) &&
            probe_buf_matched_[static_cast<size_t>(spill_probe_row_)] != 0u) {
          ++spill_probe_row_;
          spill_cand_idx_ = 0;
          continue;
        }

        const uint8_t* p_ptr = probe_buf_->RowPtr(spill_probe_row_);
        if (spill_cand_idx_ == 0) {
          CollectCandidateMatchesForCompactProbe(p_ptr);
        }

        while (spill_cand_idx_ < cand_build_rows_.size()) {
          if (out_row >= kStandardVectorSize) {
            output->SetCardinality(out_row);
            return OperatorResult::HAVE_MORE_OUTPUT;
          }

          const uint32_t b_row_id = cand_build_rows_[spill_cand_idx_++];
          const uint8_t* b_ptr = state_->build_tuples->RowPtr(b_row_id);

          auto pred_res = EvaluateResidualForCompactProbe(p_ptr, b_ptr);
          if (!pred_res.ok()) {
            return pred_res.status();
          }
          if (!pred_res.value()) {
            continue;
          }

          if (track_probe_match) {
            probe_buf_matched_[static_cast<size_t>(spill_probe_row_)] = 1u;
          }
          if (state_->build_outer &&
              spill_block_idx_ < state_->spilled_build_matched.size()) {
            SetBit(state_->spilled_build_matched[spill_block_idx_], b_row_id);
          }

          if (is_anti) {
            spill_cand_idx_ = cand_build_rows_.size();
            break;
          }

          EmitMatchedCompactRow(p_ptr, b_ptr, output, out_row++);

          if (is_semi) {
            spill_cand_idx_ = cand_build_rows_.size();
            break;
          }
        }

        ++spill_probe_row_;
        spill_cand_idx_ = 0;
      }

      ++spill_block_idx_;
      spill_block_loaded_ = false;
      continue;
    }

    if (spill_probe_phase_ == SpillProbePhase::EMITTING_UNMATCHED_PROBES) {
      while (spill_probe_row_ < n_probes) {
        if (out_row >= kStandardVectorSize) {
          output->SetCardinality(out_row);
          return OperatorResult::HAVE_MORE_OUTPUT;
        }
        if (probe_buf_matched_[static_cast<size_t>(spill_probe_row_)] == 0u) {
          EmitUnmatchedCompactProbeRow(probe_buf_->RowPtr(spill_probe_row_),
                                       output, out_row++);
        }
        ++spill_probe_row_;
      }

      ReleaseSpilledProbeBuffer();
      spill_probe_phase_ = SpillProbePhase::BUFFERING;
      output->SetCardinality(out_row);
      return OperatorResult::NEED_MORE_INPUT;
    }

    break;
  }

  output->SetCardinality(out_row);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> RangeJoinProbeOp::Execute(const DataChunk& input,
                                                 DataChunk* output) {
  if (state_ == nullptr || output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RangeJoinProbeOp::Execute called with null state");
  }

  output->Reset();

  if (!state_->spilled) {
    return ExecuteInMemory(input, output);
  }

  // Spilled block-probe path: if we are resuming a multi-chunk emission from
  // `probe_buf_`, continue without re-appending `input`.
  if (spill_probe_phase_ != SpillProbePhase::BUFFERING) {
    return ExecuteSpilledProbeBatch(output);
  }

  const size_t n_rows = input.size();
  if (n_rows == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (probe_buf_ == nullptr) {
    probe_buf_ = std::make_unique<TupleDataCollection>(probe_buf_layout_,
                                                       &state_->tracker);
  }

  const size_t n_equi = probe_equi_keys_.size();
  for (size_t k = 0; k < n_equi + 1u; ++k) {
    if (Status st =
            probe_key_exec_.EvaluateExpression(k, input, &active_key_vecs_[k]);
        !st.ok()) {
      for (size_t j = 0; j < k; ++j) {
        active_key_vecs_[j].ReleaseSharedRef();
      }
      return st;
    }
  }

  for (size_t k = 0; k < n_equi + 1u; ++k) {
    probe_combined_cols_[k].Reference(active_key_vecs_[k]);
  }
  for (size_t c = 0; c < state_->probe_types.size(); ++c) {
    probe_combined_cols_[probe_buf_payload_offset_ + c].Reference(
        input.data(c));
  }

  for (size_t r = 0; r < n_rows; ++r) {
    (void)probe_buf_->AppendRowFromVectors(probe_combined_cols_, r);
  }

  for (Vector& v : probe_combined_cols_) {
    v.ReleaseSharedRef();
  }
  for (Vector& v : active_key_vecs_) {
    v.ReleaseSharedRef();
  }

  const bool track_probe_match =
      (state_->probe_outer || state_->join_type == JoinType::SEMI ||
       state_->join_type == JoinType::ANTI);
  if (track_probe_match) {
    const size_t needed = static_cast<size_t>(probe_buf_->RowCount());
    const uint64_t prev_cap = tracked_probe_matched_bytes_;
    probe_buf_matched_.resize(needed, 0u);
    const uint64_t new_cap = probe_buf_matched_.capacity();
    if (new_cap > prev_cap) {
      state_->tracker.Reserve(new_cap - prev_cap);
      tracked_probe_matched_bytes_ = new_cap;
    }
  }

  if (probe_buf_->ResidentBytes() >= state_->block_budget_bytes) {
    spill_probe_phase_ = SpillProbePhase::PROBING_BLOCKS;
    spill_block_idx_ = 0;
    spill_probe_row_ = 0;
    spill_cand_idx_ = 0;
    spill_block_loaded_ = false;
    return ExecuteSpilledProbeBatch(output);
  }

  output->SetCardinality(0);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> RangeJoinProbeOp::Drain(DataChunk* output) {
  if (state_ == nullptr || output == nullptr) {
    return OperatorResult::FINISHED;
  }

  output->Reset();

  if (!state_->spilled) {
    if (!state_->build_outer || state_->build_tuples == nullptr) {
      output->SetCardinality(0);
      return OperatorResult::FINISHED;
    }

    const uint64_t total_build = state_->build_tuples->RowCount();
    size_t out_row = 0;
    while (in_mem_drain_cursor_ < total_build &&
           out_row < kStandardVectorSize) {
      const uint64_t b = in_mem_drain_cursor_++;
      const bool matched =
          (b < state_->build_matched_count &&
           state_->build_matched[static_cast<size_t>(b)].load(
               std::memory_order_relaxed) != 0u);
      if (!matched) {
        EmitUnmatchedBuildRow(state_->build_tuples->RowPtr(b), output,
                              out_row++);
      }
    }

    output->SetCardinality(out_row);
    return (in_mem_drain_cursor_ < total_build)
               ? OperatorResult::HAVE_MORE_OUTPUT
               : OperatorResult::FINISHED;
  }

  // Spilled Drain Phase 1: flush any final partial buffered probe batch.
  if (!spill_drain_flushed_buf_) {
    if (probe_buf_ != nullptr && probe_buf_->RowCount() > 0) {
      if (spill_probe_phase_ == SpillProbePhase::BUFFERING) {
        spill_probe_phase_ = SpillProbePhase::PROBING_BLOCKS;
        spill_block_idx_ = 0;
        spill_probe_row_ = 0;
        spill_cand_idx_ = 0;
        spill_block_loaded_ = false;
      }
      auto res = ExecuteSpilledProbeBatch(output);
      if (!res.ok()) {
        return res.status();
      }
      if (res.value() == OperatorResult::HAVE_MORE_OUTPUT) {
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      spill_drain_flushed_buf_ = true;
      if (output->size() > 0) {
        return state_->build_outer ? OperatorResult::HAVE_MORE_OUTPUT
                                   : OperatorResult::FINISHED;
      }
    } else {
      spill_drain_flushed_buf_ = true;
    }
  }

  // Spilled Drain Phase 2: emit unmatched build rows (`LEFT`/`FULL`) across
  // every spilled build block using persistent `spilled_build_matched[b]`.
  if (!state_->build_outer) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  size_t out_row = 0;
  while (spill_drain_block_idx_ < state_->build_blocks.size()) {
    if (!spill_drain_block_loaded_) {
      // Load raw build block tuples without constructing any search index.
      state_->ClearIndex();
      state_->build_tuples->Reset();
      const auto& desc = state_->build_blocks[spill_drain_block_idx_];
      SequentialSpillFile::Reader reader =
          state_->build_spill_file.NewRangeReader(desc.start_offset,
                                                  desc.end_offset);
      while (reader.Valid()) {
        auto row_res = state_->build_tuples->AppendSerializedRow(reader.Payload());
        if (!row_res.ok()) {
          return row_res.status();
        }
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
      spill_drain_block_loaded_ = true;
      spill_drain_row_idx_ = 0;
    }

    const uint64_t block_rows = state_->build_tuples->RowCount();
    const auto& matched_bits =
        state_->spilled_build_matched[spill_drain_block_idx_];

    while (spill_drain_row_idx_ < block_rows) {
      if (out_row >= kStandardVectorSize) {
        output->SetCardinality(out_row);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      const uint64_t r = spill_drain_row_idx_++;
      if (!TestBit(matched_bits, r)) {
        EmitUnmatchedBuildRow(state_->build_tuples->RowPtr(r), output,
                              out_row++);
      }
    }

    ++spill_drain_block_idx_;
    spill_drain_block_loaded_ = false;
    state_->build_tuples->Reset();
  }

  output->SetCardinality(out_row);
  return OperatorResult::FINISHED;
}

}  // namespace rocksql
