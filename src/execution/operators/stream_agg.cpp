// =============================================================================
// execution/operators/stream_agg.cpp — Streaming Ordered Agg & Sorted Distinct
// =============================================================================
//
// Implements `PhysicalStreamAgg` and `PhysicalSortedDistinct`:
//   - `PhysicalStreamAgg`:
//       Single-active-group O(1)-memory streaming `GROUP BY` operator over an
//       input ordered by a permutation of `group_by`. Compares group keys
//       directly via `RowLayout::EqualCompactRowRangeToVectors` (zero per-row
//       `Value` boxing, exact PG distinctness across all types), tracks
//       aggregate `dynamic_bytes` deltas on `OperatorMemoryPool`, and drains
//       spilled group-local `agg(DISTINCT ...)` partitions strictly BEFORE
//       `spec.func->finalize()` on every group boundary and in `Drain()`.
//   - `PhysicalSortedDistinct`:
//       O(1)-memory streaming duplicate elimination over an input ordered by a
//       permutation of all output columns, comparing directly via
//       `RowLayout::EqualCompactRowToChunk` and slicing unique rows zero-copy
//       via `Vector::Reference` / `Vector::ReferenceAndSlice`.
// =============================================================================

#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

constexpr bool IsPowerOfTwo(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

constexpr size_t AlignUp(size_t offset, size_t align) noexcept {
  return (offset + align - 1) & ~(align - 1);
}

[[nodiscard]] inline bool RowPassesAggFilter(const Vector* filter_vec,
                                             size_t r) noexcept {
  if (filter_vec == nullptr) {
    return true;
  }
  return !filter_vec->IsNull(r) && filter_vec->GetBool(r);
}

}  // namespace

// =============================================================================
// PhysicalStreamAgg
// =============================================================================

PhysicalStreamAgg::PhysicalStreamAgg(
    std::vector<std::unique_ptr<PhysicalExpr>> group_by,
    std::vector<PhysicalAggSpec> aggregates,
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : tracker_(MakeOperatorPool(
          exec_ctx,
          (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                : kDefaultWorkMemBytes,
          ((exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes) > 0)),
      spill_scratch_pool_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                           /*is_spillable=*/false)),
      telemetry_(telemetry),
      plan_node_(plan_node),
      exec_ctx_(exec_ctx),
      spill_dir_((exec_ctx != nullptr)
                     ? std::string(exec_ctx->config.effective_spill_dir())
                     : std::string{}),
      group_by_(std::move(group_by)),
      aggregates_(std::move(aggregates)),
      output_types_(std::move(output_types)),
      gb_exec_(exec_ctx),
      unfiltered_arg_exec_(exec_ctx) {
  std::vector<LogicalType> group_types;
  group_types.reserve(group_by_.size());
  for (size_t i = 0; i < group_by_.size(); ++i) {
    if (i < output_types_.size()) {
      group_types.push_back(output_types_[i]);
    } else if (group_by_[i] != nullptr) {
      group_types.push_back(group_by_[i]->return_type);
    } else {
      group_types.push_back(LogicalType{TypeId::SQL_NULL});
    }
  }
  group_key_layout_ = RowLayout(std::move(group_types));

  // Pre-allocate `gb_vecs_` typed from `group_by_[i]->return_type` (falling
  // back to `SQL_NULL`) so `ExpressionExecutor` always matches the exact
  // expression return type even when `output_types_` carries a coerced width.
  gb_vecs_.reserve(group_by_.size());
  for (const auto& gb : group_by_) {
    if (gb == nullptr) {
      gb_exec_valid_ = false;
      gb_exec_.ClearExpressions();
      gb_vecs_.clear();
      break;
    }
    gb_exec_.AddExpression(*gb);
    gb_vecs_.emplace_back(gb->return_type, kStandardVectorSize);
  }

  agg_slots_.resize(aggregates_.size());
  for (size_t j = 0; j < aggregates_.size(); ++j) {
    AggExprSlots& slot = agg_slots_[j];
    slot.filter_exec.SetContext(exec_ctx);
    slot.arg_exec.SetContext(exec_ctx);
    slot.order_exec.SetContext(exec_ctx);
    const PhysicalAggSpec& agg = aggregates_[j];

    if (agg.filter_expr != nullptr) {
      slot.filter_exec.AddExpression(*agg.filter_expr);
      slot.filter_vec.emplace(LogicalType{TypeId::BOOLEAN},
                              kStandardVectorSize);
      slot.arg_vecs.reserve(agg.args.size());
      slot.eval_vecs.reserve(agg.args.size());
      for (const auto& arg : agg.args) {
        if (arg == nullptr) {
          slot.arg_exec_valid = false;
          slot.arg_exec.ClearExpressions();
          slot.arg_vecs.clear();
          slot.eval_vecs.clear();
          break;
        }
        slot.arg_exec.AddExpression(*arg);
        slot.arg_vecs.emplace_back(arg->return_type, kStandardVectorSize);
        slot.eval_vecs.emplace_back(arg->return_type, kStandardVectorSize);
      }

      slot.order_vecs.reserve(agg.order_by.size());
      slot.order_eval_vecs.reserve(agg.order_by.size());
      for (const PhysicalOrderByItem& ob : agg.order_by) {
        if (ob.expr == nullptr) {
          slot.order_exec_valid = false;
          slot.order_exec.ClearExpressions();
          slot.order_vecs.clear();
          slot.order_eval_vecs.clear();
          break;
        }
        slot.order_exec.AddExpression(*ob.expr);
        slot.order_vecs.emplace_back(ob.expr->return_type, kStandardVectorSize);
        slot.order_eval_vecs.emplace_back(ob.expr->return_type,
                                          kStandardVectorSize);
      }
    } else {
      // Unfiltered aggregate: validate all argument pointers upfront before
      // registering into the shared `unfiltered_arg_exec_` so malformed
      // `nullptr` args never leave partial expressions registered.
      bool all_args_valid = true;
      for (const auto& arg : agg.args) {
        if (arg == nullptr) {
          all_args_valid = false;
          break;
        }
      }
      if (!all_args_valid) {
        slot.arg_exec_valid = false;
      } else {
        slot.unfiltered_arg_indices.reserve(agg.args.size());
        slot.arg_vecs.reserve(agg.args.size());
        for (const auto& arg : agg.args) {
          slot.unfiltered_arg_indices.push_back(
              unfiltered_arg_exec_.expression_count());
          unfiltered_arg_exec_.AddExpression(*arg);
          slot.arg_vecs.emplace_back(arg->return_type, kStandardVectorSize);
        }
      }

      bool all_orders_valid = true;
      for (const PhysicalOrderByItem& ob : agg.order_by) {
        if (ob.expr == nullptr) {
          all_orders_valid = false;
          break;
        }
      }
      if (!all_orders_valid) {
        slot.order_exec_valid = false;
      } else {
        slot.unfiltered_order_indices.reserve(agg.order_by.size());
        slot.order_vecs.reserve(agg.order_by.size());
        for (const PhysicalOrderByItem& ob : agg.order_by) {
          slot.unfiltered_order_indices.push_back(
              unfiltered_arg_exec_.expression_count());
          unfiltered_arg_exec_.AddExpression(*ob.expr);
          slot.order_vecs.emplace_back(ob.expr->return_type,
                                       kStandardVectorSize);
        }
      }
    }
  }

  agg_specs_.reserve(aggregates_.size());
  distinct_trackers_.reserve(aggregates_.size());
  ordered_trackers_.reserve(aggregates_.size());

  size_t cur_offset = 0;
  size_t max_align = alignof(std::max_align_t);

  for (size_t j = 0; j < aggregates_.size(); ++j) {
    const PhysicalAggSpec& agg = aggregates_[j];
    AggregateExecSpec spec;
    spec.func = agg.func;
    spec.is_star = agg.is_star;
    spec.is_distinct = agg.is_distinct;
    spec.has_filter = (agg.filter_expr != nullptr);
    spec.has_order_by = !agg.order_by.empty();
    spec.agg_flags = agg.agg_flags;
    spec.timezone = (exec_ctx_ != nullptr) ? exec_ctx_->TimeZone() : nullptr;
    spec.return_type = agg.return_type;
    spec.arg_types.reserve(agg.args.size());
    for (const auto& arg : agg.args) {
      spec.arg_types.push_back(arg ? arg->return_type
                                   : LogicalType{TypeId::INVALID});
    }

    if (spec.is_distinct && !spec.has_order_by) {
      distinct_trackers_.push_back(std::make_unique<StreamAggDistinctTracker>(
          RowLayout(spec.arg_types), &tracker_));
    } else {
      distinct_trackers_.push_back(nullptr);
    }

    if (spec.has_order_by) {
      ordered_trackers_.push_back(std::make_unique<OrderedAggTracker>(
          spec.arg_types, agg.order_by, spec.is_distinct, &tracker_,
          &spill_scratch_pool_, exec_ctx_, spill_dir_,
          fmt::format("streamagg_ord_a{}", j)));
    } else {
      ordered_trackers_.push_back(nullptr);
    }

    if (spec.func == nullptr) {
      layout_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalStreamAgg: aggregate expression missing AggregateFunction");
    } else if (spec.func->state_size == 0 ||
               !IsPowerOfTwo(spec.func->state_align)) {
      layout_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalStreamAgg: aggregate descriptor has invalid state layout");
    } else {
      cur_offset = AlignUp(cur_offset, spec.func->state_align);
      spec.state_offset = cur_offset;
      cur_offset += spec.func->state_size;
      max_align = std::max(max_align, spec.func->state_align);
    }
    agg_specs_.push_back(std::move(spec));
  }

  group_state_align_ = max_align;
  group_state_bytes_ = (cur_offset > 0) ? AlignUp(cur_offset, max_align) : 0;
}

PhysicalStreamAgg::~PhysicalStreamAgg() noexcept {
  Close();
}

void PhysicalStreamAgg::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry_, plan_node_, tracker_,
                       &reported_spilled_bytes_, &reported_spill_runs_,
                       &reported_spilled_uncompressed_bytes_);
}

void PhysicalStreamAgg::AdjustTrackedAggDynamicBytes(uint64_t before,
                                                     uint64_t after) noexcept {
  if (after > before) {
    const uint64_t delta = after - before;
    tracked_dynamic_bytes_ += delta;
    tracker_.Reserve(delta);
  } else if (before > after) {
    const uint64_t delta = std::min(before - after, tracked_dynamic_bytes_);
    tracked_dynamic_bytes_ -= delta;
    tracker_.Release(delta);
  }
}

Status PhysicalStreamAgg::InitActiveGroupState() {
  if (agg_specs_.empty() || group_state_bytes_ == 0) {
    initialized_agg_count_ = 0;
    return Status::Ok();
  }

  if (state_buf_ == nullptr) {
    state_buf_ = static_cast<uint8_t*>(::operator new(
        group_state_bytes_, std::align_val_t{group_state_align_}));
    tracker_.Reserve(static_cast<uint64_t>(group_state_bytes_));
  }

  initialized_agg_count_ = 0;
  for (size_t j = 0; j < agg_specs_.size(); ++j) {
    const AggregateExecSpec& spec = agg_specs_[j];
    if (spec.func == nullptr || spec.func->init == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalStreamAgg: aggregate spec missing AggregateFunction::init");
    }
    spec.func->init(spec, state_buf_ + spec.state_offset);
    initialized_agg_count_ = j + 1;
  }
  return Status::Ok();
}

void PhysicalStreamAgg::DestroyActiveGroupState() noexcept {
  if (state_buf_ != nullptr) {
    for (size_t j = 0; j < initialized_agg_count_ && j < agg_specs_.size();
         ++j) {
      const AggregateExecSpec& spec = agg_specs_[j];
      if (spec.func != nullptr && spec.func->destroy != nullptr) {
        spec.func->destroy(spec, state_buf_ + spec.state_offset);
      }
    }
    initialized_agg_count_ = 0;
  }

  if (tracked_dynamic_bytes_ > 0) {
    tracker_.Release(tracked_dynamic_bytes_);
    tracked_dynamic_bytes_ = 0;
  }

  for (auto& dt : distinct_trackers_) {
    if (dt != nullptr) {
      dt->Reset();
    }
  }

  for (auto& ot : ordered_trackers_) {
    if (ot != nullptr) {
      ot->Reset();
    }
  }
}

void PhysicalStreamAgg::Close() noexcept {
  if (closed_) {
    return;
  }

  DestroyActiveGroupState();
  if (state_buf_ != nullptr) {
    ::operator delete(state_buf_, std::align_val_t{group_state_align_});
    state_buf_ = nullptr;
    tracker_.Release(static_cast<uint64_t>(group_state_bytes_));
  }
  active_key_buf_.Clear();
  has_active_group_ = false;
  ReportTelemetry();
  closed_ = true;
}

Status PhysicalStreamAgg::UpdateSlotWithTracking(
    const AggregateExecSpec& spec, const std::vector<const Vector*>& arg_ptrs,
    size_t row_idx, uint8_t* slot) {
  const bool track_dyn = SpecNeedsDynamicBytesTracking(spec);
  const uint64_t before = track_dyn ? spec.func->dynamic_bytes(spec, slot) : 0;
  Status st = spec.func->update(spec, arg_ptrs, row_idx, slot);
  if (track_dyn) {
    const uint64_t after = spec.func->dynamic_bytes(spec, slot);
    AdjustTrackedAggDynamicBytes(before, after);
  }
  return st;
}

Status PhysicalStreamAgg::UpdateActiveGroupAggregate(
    size_t agg_idx, const std::vector<Vector>& arg_vecs,
    const std::vector<const Vector*>& arg_ptrs,
    std::span<const Vector* const> order_ptrs, const Vector* filter_vec,
    size_t row_idx, std::string* jsonb_scratch, std::string* spill_buf) {
  if (!RowPassesAggFilter(filter_vec, row_idx)) {
    return Status::Ok();
  }

  const AggregateExecSpec& spec = agg_specs_[agg_idx];
  uint8_t* slot =
      (state_buf_ != nullptr) ? (state_buf_ + spec.state_offset) : nullptr;

  if (spec.has_order_by) {
    OrderedAggTracker* ot = (agg_idx < ordered_trackers_.size())
                                ? ordered_trackers_[agg_idx].get()
                                : nullptr;
    if (ot == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalStreamAgg: missing OrderedAggTracker for ORDER BY "
          "aggregate");
    }
    return ot->AppendRow(/*group_id=*/0, order_ptrs, arg_ptrs, row_idx);
  }

  if (!spec.is_distinct) {
    return UpdateSlotWithTracking(spec, arg_ptrs, row_idx, slot);
  }

  StreamAggDistinctTracker* dt = (agg_idx < distinct_trackers_.size())
                                     ? distinct_trackers_[agg_idx].get()
                                     : nullptr;
  if (dt == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalStreamAgg: missing distinct tracker for DISTINCT aggregate");
  }

  const uint64_t seed0 = SpillHashSeedForDepth(0);
  const uint64_t h =
      dt->layout.HashVectorTuple(arg_vecs, row_idx, seed0, jsonb_scratch);

  const uint64_t* found = dt->ht.Find(h, [&](uint64_t existing_row) {
    return dt->layout.EqualCompactRowRangeToVectors(
        dt->keys->RowPtr(existing_row), 0, arg_vecs, row_idx);
  });
  if (found != nullptr) {
    return Status::Ok();
  }

  auto init_distinct_spill_partitions = [&]() {
    dt->spill_partitions.Init(
        StreamAggDistinctTracker::kNumPartitions, spill_dir_,
        fmt::format("streamagg_dist_g{}_a{}_d0", group_seq_, agg_idx),
        SpillCompressionForExec(exec_ctx_), SpillEngineForExec(exec_ctx_),
        &spill_scratch_pool_);
    dt->spilled = true;
  };

  // Trigger Partition-Freeze spill for a single giant group whose distinct
  // argument set exceeds `work_mem`.
  if (!dt->spilled && !spill_dir_.empty() && dt->keys->RowCount() > 0 &&
      tracker_.ShouldSpill(dt->ht.NextGrowthBytes())) {
    init_distinct_spill_partitions();
  }

  if (dt->spilled) {
    if (Status st =
            dt->layout.SerializeVectorTuple(arg_vecs, row_idx, spill_buf);
        !st.ok()) {
      return st;
    }
    const size_t part_idx =
        SpillPartitionOfHash(h, StreamAggDistinctTracker::kNumPartitions);
    return dt->spill_partitions.AppendRecord(part_idx, *spill_buf);
  }

  const uint64_t new_row = dt->keys->AppendRowFromVectors(arg_vecs, row_idx);
  (void)dt->ht.InsertUnique(h, new_row);

  if (Status st = UpdateSlotWithTracking(spec, arg_ptrs, row_idx, slot);
      !st.ok()) {
    return st;
  }

  // Post-append check for wide variable-length distinct payloads (`TEXT`,
  // `BYTEA`, `JSONB`).
  if (!dt->spilled && !spill_dir_.empty() && tracker_.ShouldSpill()) {
    init_distinct_spill_partitions();
  }

  return Status::Ok();
}

Status PhysicalStreamAgg::DrainSpilledDistinctTrackers() {
  std::string jsonb_scratch;
  std::string spill_buf;

  struct PendingDistPart {
    SpillPartitionHandle part;
    uint32_t depth = 0;
  };

  for (size_t j = 0; j < distinct_trackers_.size(); ++j) {
    StreamAggDistinctTracker* dt = distinct_trackers_[j].get();
    if (dt == nullptr || !dt->spilled) {
      continue;
    }

    const AggregateExecSpec& spec = agg_specs_[j];
    uint8_t* slot =
        (state_buf_ != nullptr) ? (state_buf_ + spec.state_offset) : nullptr;

    if (Status st = dt->spill_partitions.FlushAllAndRecord(&tracker_);
        !st.ok()) {
      return st;
    }
    dt->spill_partitions.ReleaseWriteBuffers();

    std::vector<PendingDistPart> worklist;
    for (size_t p = 0; p < dt->spill_partitions.NumPartitions(); ++p) {
      SpillPartitionHandle h = dt->spill_partitions.TakePartition(p);
      if (!h.Empty()) {
        worklist.push_back(PendingDistPart{std::move(h), /*depth=*/0});
      }
    }
    dt->spill_partitions.Reset();

    // Drop frozen in-memory hash table & keys to reclaim RAM before loading
    // spilled distinct partitions one at a time.
    dt->ht.Reset();
    if (dt->keys != nullptr) {
      dt->keys->Reset();
    }
    dt->spilled = false;

    DataChunk d_batch;
    d_batch.Initialize(dt->layout.types(), kStandardVectorSize);

    const size_t arity = spec.arg_types.size();
    std::vector<const Vector*> arg_ptrs;
    arg_ptrs.reserve(arity);
    for (size_t a = 0; a < arity; ++a) {
      arg_ptrs.push_back(&d_batch.data(a));
    }

    while (!worklist.empty()) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      PendingDistPart part = std::move(worklist.back());
      worklist.pop_back();

      dt->ht.Reset();
      dt->keys->Reset();

      const uint32_t next_depth = part.depth + 1;
      const uint64_t cur_seed = SpillHashSeedForDepth(next_depth);
      const bool can_resplit =
          !spill_dir_.empty() &&
          (next_depth < StreamAggDistinctTracker::kMaxPartitionDepth);

      // Single-FD writer per recursion level (1 fd instead of 16 fds); RAII
      // guarantees backing-file cleanup on all normal and error/cancel paths.
      PartitionedSpillWriter child_parts;
      bool resplit_active = false;

      {
        SpillPartitionHandle::Reader reader =
            part.part.NewReader(&spill_scratch_pool_);
        if (!reader.status().ok()) {
          return reader.status();
        }

        auto flush_batch = [&]() -> Status {
          const size_t n = d_batch.size();
          for (size_t r = 0; r < n; ++r) {
            if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }

            const uint64_t h =
                dt->layout.HashChunkRow(d_batch, r, cur_seed, &jsonb_scratch);
            const uint64_t* found = dt->ht.Find(h, [&](uint64_t existing_row) {
              return dt->layout.EqualCompactRowToChunk(
                  dt->keys->RowPtr(existing_row), d_batch, r);
            });
            if (found != nullptr) {
              continue;
            }

            if (!resplit_active && can_resplit && dt->keys->RowCount() > 0 &&
                tracker_.ShouldSpill(dt->ht.NextGrowthBytes())) {
              child_parts.Init(
                  StreamAggDistinctTracker::kNumPartitions, spill_dir_,
                  fmt::format("streamagg_dist_g{}_a{}_d{}", group_seq_, j,
                              next_depth),
                  SpillCompressionForExec(exec_ctx_),
                  SpillEngineForExec(exec_ctx_), &spill_scratch_pool_);
              resplit_active = true;
            }

            if (resplit_active) {
              if (Status st =
                      dt->layout.SerializeChunkRow(d_batch, r, &spill_buf);
                  !st.ok()) {
                return st;
              }
              const size_t cidx = SpillPartitionOfHash(
                  h, StreamAggDistinctTracker::kNumPartitions);
              if (Status st = child_parts.AppendRecord(cidx, spill_buf);
                  !st.ok()) {
                return st;
              }
              continue;
            }

            const uint64_t new_row = dt->keys->AppendRow(d_batch, r);
            (void)dt->ht.InsertUnique(h, new_row);
            if (Status st = UpdateSlotWithTracking(spec, arg_ptrs, r, slot);
                !st.ok()) {
              return st;
            }
          }
          d_batch.Reset();
          return Status::Ok();
        };

        size_t batch_row = 0;
        for (; reader.Valid(); reader.Next()) {
          if (Status st = dt->layout.DeserializeRowToChunk(
                  reader.Payload(), 0, arity, &d_batch, batch_row);
              !st.ok()) {
            return st;
          }
          ++batch_row;
          d_batch.SetCardinality(batch_row);
          if (batch_row == kStandardVectorSize) {
            if (Status st = flush_batch(); !st.ok()) {
              return st;
            }
            batch_row = 0;
          }
        }
        if (!reader.status().ok()) {
          return reader.status();
        }

        if (batch_row > 0) {
          if (Status st = flush_batch(); !st.ok()) {
            return st;
          }
        }
      }

      // Drop consumed parent handle immediately so its backing file unlinks
      // once all sibling handles at this level complete.
      part.part.Reset();

      if (resplit_active) {
        if (Status st = child_parts.FlushAllAndRecord(&tracker_); !st.ok()) {
          return st;
        }
        child_parts.ReleaseWriteBuffers();
        for (size_t c = 0; c < child_parts.NumPartitions(); ++c) {
          SpillPartitionHandle ch = child_parts.TakePartition(c);
          if (!ch.Empty()) {
            worklist.push_back(PendingDistPart{std::move(ch), next_depth});
          }
        }
        child_parts.Reset();
      }
    }

    dt->ht.Reset();
    if (dt->keys != nullptr) {
      dt->keys->Reset();
    }
    ReportTelemetry();
  }

  return Status::Ok();
}

Status PhysicalStreamAgg::DrainOrderedTrackers() {
  for (size_t j = 0; j < ordered_trackers_.size(); ++j) {
    OrderedAggTracker* ot = ordered_trackers_[j].get();
    if (ot == nullptr || ot->Empty()) {
      continue;
    }

    const AggregateExecSpec& spec = agg_specs_[j];
    uint8_t* slot =
        (state_buf_ != nullptr) ? (state_buf_ + spec.state_offset) : nullptr;
    if (Status st =
            ot->DrainInto([&](int64_t /*group_id*/,
                              const std::vector<const Vector*>& arg_ptrs,
                              size_t batch_row_idx) -> Status {
              return UpdateSlotWithTracking(spec, arg_ptrs, batch_row_idx,
                                            slot);
            });
        !st.ok()) {
      return st;
    }
    ReportTelemetry();
  }
  return Status::Ok();
}

Status PhysicalStreamAgg::FinalizeAndEmitActiveGroup(DataChunk* output,
                                                     size_t out_row) {
  // Drain any spilled group-local `agg(DISTINCT ...)` partitions and
  // per-aggregate `ORDER BY` trackers strictly BEFORE finalizing aggregate
  // states so every value updates `slot` in exact sorted/distinct order.
  if (Status st = DrainSpilledDistinctTrackers(); !st.ok()) {
    return st;
  }
  if (Status st = DrainOrderedTrackers(); !st.ok()) {
    return st;
  }

  const size_t num_gb = group_by_.size();
  if (num_gb > 0) {
    group_key_layout_.WriteCompactRowToChunkAt(active_key_buf_.Data(), 0,
                                               num_gb, output, out_row, 0);
  }

  for (size_t j = 0; j < agg_specs_.size(); ++j) {
    const AggregateExecSpec& spec = agg_specs_[j];
    if (spec.func == nullptr || spec.func->finalize == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalStreamAgg: aggregate spec missing finalize callback");
    }
    auto val_res = spec.func->finalize(spec, state_buf_ + spec.state_offset);
    if (!val_res.ok()) {
      return val_res.status();
    }
    output->data(num_gb + j).SetValue(out_row, val_res.value());
  }
  return Status::Ok();
}

Result<OperatorResult> PhysicalStreamAgg::Execute(const DataChunk& input,
                                                  DataChunk* output) {
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalStreamAgg::Execute: null output chunk");
  }

  const size_t row_count = input.size();
  const size_t needed_cap = std::max<size_t>(row_count, 1);
  if (output->column_count() != output_types_.size() ||
      output->capacity() < needed_cap) {
    output->Initialize(output_types_,
                       std::max(needed_cap, kStandardVectorSize));
  } else {
    output->Reset();
  }
  output->SetCardinality(0);

  if (row_count == 0) {
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // RAII guard releases shallow shared buffer references held by reusable
  // `gb_vecs_` and `agg_slots_` on every exit path so upstream `input` is
  // never pinned across chunks.
  struct ExecuteRefGuard {
    std::vector<Vector>* gb_vecs;
    std::vector<AggExprSlots>* slots;
    ~ExecuteRefGuard() noexcept {
      for (AggExprSlots& slot : *slots) {
        if (slot.filter_vec.has_value()) {
          slot.filter_vec->ReleaseSharedRef();
        }
        for (Vector& v : slot.arg_vecs) {
          v.ReleaseSharedRef();
        }
        for (Vector& v : slot.eval_vecs) {
          v.ReleaseSharedRef();
        }
        for (Vector& v : slot.order_vecs) {
          v.ReleaseSharedRef();
        }
        for (Vector& v : slot.order_eval_vecs) {
          v.ReleaseSharedRef();
        }
      }
      for (Vector& v : *gb_vecs) {
        v.ReleaseSharedRef();
      }
    }
  } ref_guard{&gb_vecs_, &agg_slots_};

  // Evaluate all `group_by` expressions once for the entire batch.
  const size_t num_gb = group_by_.size();
  if (!gb_exec_valid_ || gb_exec_.expression_count() != num_gb) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalStreamAgg encountered null group_by expression");
  }
  {
    auto gb_cse_batch = gb_exec_.BeginBatch();
    for (size_t i = 0; i < num_gb; ++i) {
      if (Status st = gb_exec_.EvaluateExpression(i, input, &gb_vecs_[i]);
          !st.ok()) {
        return st;
      }
    }
  }

  // Evaluate every aggregate's optional `FILTER (WHERE ...)` FIRST, then
  // evaluate `agg.args` strictly on the passing rows (matching
  // `HashAggSink::Consume` so throwing or side-effecting expressions like
  // `1 / v` or `nextval(...)` are NEVER evaluated on filtered-out rows).
  // Unfiltered aggregates share one CSE `BatchScope` so repeated subexpressions
  // execute once per chunk.
  const size_t num_aggs = aggregates_.size();
  std::vector<std::vector<const Vector*>> agg_arg_ptrs(num_aggs);
  std::vector<std::vector<const Vector*>> agg_order_ptrs(num_aggs);

  {
    auto arg_cse_batch = unfiltered_arg_exec_.BeginBatch();
    for (size_t j = 0; j < num_aggs; ++j) {
      const PhysicalAggSpec& agg = aggregates_[j];
      AggExprSlots& slot = agg_slots_[j];

      if (agg.filter_expr == nullptr) {
        if (!slot.arg_exec_valid ||
            slot.unfiltered_arg_indices.size() != agg.args.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalStreamAgg: aggregate missing argument expression");
        }

        agg_arg_ptrs[j].reserve(agg.args.size());
        for (size_t a = 0; a < agg.args.size(); ++a) {
          Vector& dst_vec = slot.arg_vecs[a];
          if (Status st = unfiltered_arg_exec_.EvaluateExpression(
                  slot.unfiltered_arg_indices[a], input, &dst_vec);
              !st.ok()) {
            return st;
          }
        }

        if (!agg.order_by.empty()) {
          if (!slot.order_exec_valid ||
              slot.unfiltered_order_indices.size() != agg.order_by.size()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "PhysicalStreamAgg: aggregate missing ORDER BY expression");
          }
          agg_order_ptrs[j].reserve(agg.order_by.size());
          for (size_t k = 0; k < agg.order_by.size(); ++k) {
            Vector& dst_vec = slot.order_vecs[k];
            if (Status st = unfiltered_arg_exec_.EvaluateExpression(
                    slot.unfiltered_order_indices[k], input, &dst_vec);
                !st.ok()) {
              return st;
            }
          }
        }
      } else {
        filter_sel_.indices.clear();
        if (Status st = slot.filter_exec.EvaluateExpression(
                0, input, &(*slot.filter_vec));
            !st.ok()) {
          return st;
        }

        const Vector& fvec = *slot.filter_vec;
        filter_sel_.reserve(row_count);
        for (size_t r = 0; r < row_count; ++r) {
          if (!fvec.IsNull(r) && fvec.GetBool(r)) {
            filter_sel_.indices.push_back(static_cast<uint32_t>(r));
          }
        }
        const size_t pass_count = filter_sel_.size();
        const bool has_selective_filter = (pass_count < row_count);

        DataChunk filtered_input;
        if (has_selective_filter && pass_count > 0) {
          filtered_input.Reference(input);
          filtered_input.Slice(filter_sel_, pass_count);
        }

        if (!slot.arg_exec_valid ||
            slot.arg_exec.expression_count() != agg.args.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalStreamAgg: aggregate missing argument expression");
        }

        agg_arg_ptrs[j].reserve(agg.args.size());
        for (size_t a = 0; a < agg.args.size(); ++a) {
          Vector& dst_vec = slot.arg_vecs[a];
          if (!has_selective_filter) {
            if (Status st =
                    slot.arg_exec.EvaluateExpression(a, input, &dst_vec);
                !st.ok()) {
              return st;
            }
          } else {
            dst_vec.Reset(row_count);
            for (size_t r = 0; r < row_count; ++r) {
              dst_vec.SetNull(r);
            }
            if (pass_count > 0) {
              Vector& eval_vec = slot.eval_vecs[a];
              if (Status st = slot.arg_exec.EvaluateExpression(
                      a, filtered_input, &eval_vec);
                  !st.ok()) {
                return st;
              }
              for (size_t idx = 0; idx < pass_count; ++idx) {
                const size_t dst_row = filter_sel_.indices[idx];
                if (eval_vec.type().id == TypeId::SQL_NULL ||
                    eval_vec.IsNull(idx)) {
                  dst_vec.SetNull(dst_row);
                } else {
                  dst_vec.SetValue(dst_row, eval_vec.GetValue(idx));
                }
              }
              eval_vec.ReleaseSharedRef();
            }
          }
        }

        if (!agg.order_by.empty()) {
          if (!slot.order_exec_valid ||
              slot.order_exec.expression_count() != agg.order_by.size()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "PhysicalStreamAgg: aggregate missing ORDER BY expression");
          }
          agg_order_ptrs[j].reserve(agg.order_by.size());
          for (size_t k = 0; k < agg.order_by.size(); ++k) {
            Vector& dst_vec = slot.order_vecs[k];
            if (!has_selective_filter) {
              if (Status st =
                      slot.order_exec.EvaluateExpression(k, input, &dst_vec);
                  !st.ok()) {
                return st;
              }
            } else {
              dst_vec.Reset(row_count);
              for (size_t r = 0; r < row_count; ++r) {
                dst_vec.SetNull(r);
              }
              if (pass_count > 0) {
                Vector& eval_vec = slot.order_eval_vecs[k];
                if (Status st = slot.order_exec.EvaluateExpression(
                        k, filtered_input, &eval_vec);
                    !st.ok()) {
                  return st;
                }
                for (size_t idx = 0; idx < pass_count; ++idx) {
                  const size_t dst_row = filter_sel_.indices[idx];
                  if (eval_vec.type().id == TypeId::SQL_NULL ||
                      eval_vec.IsNull(idx)) {
                    dst_vec.SetNull(dst_row);
                  } else {
                    dst_vec.SetValue(dst_row, eval_vec.GetValue(idx));
                  }
                }
                eval_vec.ReleaseSharedRef();
              }
            }
          }
        }
      }
      for (const Vector& v : slot.arg_vecs) {
        agg_arg_ptrs[j].push_back(&v);
      }
      for (const Vector& v : slot.order_vecs) {
        agg_order_ptrs[j].push_back(&v);
      }
    }
  }

  std::string jsonb_scratch;
  std::string spill_buf;
  size_t out_rows = 0;
  size_t next_cancel_check = kCancelCheckStride;

  // Contiguous run-batching loop: detect maximal runs `[run_start, run_end)`
  // sharing `active_key_buf_` and feed each run directly into single-target
  // `AggregateFunction::update_batch` (falling back to scalar `update` for
  // `DISTINCT` or aggregates without `update_batch`).
  size_t run_start = 0;
  while (run_start < row_count) {
    if (run_start >= next_cancel_check && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
      next_cancel_check = run_start + kCancelCheckStride;
    }

    if (!has_active_group_) {
      if (num_gb > 0) {
        group_key_layout_.PackVectorTupleToBuffer(gb_vecs_, run_start,
                                                  &active_key_buf_);
      }
      if (Status st = InitActiveGroupState(); !st.ok()) {
        return st;
      }
      has_active_group_ = true;
      ++group_seq_;
    } else if (num_gb > 0 &&
               !group_key_layout_.EqualCompactRowRangeToVectors(
                   active_key_buf_.Data(), 0, gb_vecs_, run_start)) {
      // Group boundary detected: finalize & emit the completed active group,
      // reset the single reusable state buffer, and open the new group.
      if (Status st = FinalizeAndEmitActiveGroup(output, out_rows); !st.ok()) {
        return st;
      }
      ++out_rows;

      DestroyActiveGroupState();
      group_key_layout_.PackVectorTupleToBuffer(gb_vecs_, run_start,
                                                &active_key_buf_);
      if (Status st = InitActiveGroupState(); !st.ok()) {
        return st;
      }
      ++group_seq_;
    }

    size_t run_end = row_count;
    if (num_gb > 0) {
      run_end = run_start + 1;
      while (run_end < row_count &&
             group_key_layout_.EqualCompactRowRangeToVectors(
                 active_key_buf_.Data(), 0, gb_vecs_, run_end)) {
        ++run_end;
      }
    }

    for (size_t j = 0; j < num_aggs; ++j) {
      const AggregateExecSpec& spec = agg_specs_[j];
      const Vector* filter_ptr = agg_slots_[j].filter_vec.has_value()
                                     ? &(*agg_slots_[j].filter_vec)
                                     : nullptr;

      if (!spec.is_distinct && !spec.has_order_by &&
          spec.func->update_batch != nullptr) {
        uint8_t* slot = (state_buf_ != nullptr)
                            ? (state_buf_ + spec.state_offset)
                            : nullptr;
        const bool track_dyn = SpecNeedsDynamicBytesTracking(spec);
        const uint64_t before =
            track_dyn ? spec.func->dynamic_bytes(spec, slot) : 0;
        Status st = Status::Ok();
        if (filter_ptr == nullptr && run_start == 0 && run_end == row_count) {
          st = spec.func->update_batch(spec, agg_arg_ptrs[j], row_count,
                                       /*row_indices=*/nullptr, row_count,
                                       /*group_states=*/nullptr, state_buf_,
                                       spec.state_offset,
                                       /*out_dynamic_bytes_delta=*/nullptr);
        } else {
          run_row_indices_.clear();
          run_row_indices_.reserve(run_end - run_start);
          for (size_t r = run_start; r < run_end; ++r) {
            if (RowPassesAggFilter(filter_ptr, r)) {
              run_row_indices_.push_back(static_cast<uint32_t>(r));
            }
          }
          if (!run_row_indices_.empty()) {
            st = spec.func->update_batch(
                spec, agg_arg_ptrs[j], row_count, run_row_indices_.data(),
                run_row_indices_.size(), /*group_states=*/nullptr, state_buf_,
                spec.state_offset, /*out_dynamic_bytes_delta=*/nullptr);
          }
        }
        if (track_dyn) {
          const uint64_t after = spec.func->dynamic_bytes(spec, slot);
          AdjustTrackedAggDynamicBytes(before, after);
        }
        if (!st.ok()) {
          return st;
        }
      } else {
        for (size_t r = run_start; r < run_end; ++r) {
          if (Status st = UpdateActiveGroupAggregate(
                  j, agg_slots_[j].arg_vecs, agg_arg_ptrs[j], agg_order_ptrs[j],
                  filter_ptr, r, &jsonb_scratch, &spill_buf);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    run_start = run_end;
  }

  output->SetCardinality(out_rows);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> PhysicalStreamAgg::Drain(DataChunk* output) {
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalStreamAgg::Drain: null output chunk");
  }

  if (output->column_count() != output_types_.size() ||
      output->capacity() < 1) {
    output->Initialize(output_types_, 1);
  } else {
    output->Reset();
  }
  output->SetCardinality(0);

  if (!has_active_group_) {
    ReportTelemetry();
    return OperatorResult::FINISHED;
  }

  if (Status st = FinalizeAndEmitActiveGroup(output, /*out_row=*/0); !st.ok()) {
    DestroyActiveGroupState();
    has_active_group_ = false;
    return st;
  }

  output->SetCardinality(1);
  DestroyActiveGroupState();
  active_key_buf_.Clear();
  has_active_group_ = false;
  ReportTelemetry();
  return OperatorResult::FINISHED;
}

// =============================================================================
// PhysicalSortedDistinct
// =============================================================================

PhysicalSortedDistinct::PhysicalSortedDistinct(
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx)
    : output_types_(std::move(output_types)),
      layout_(output_types_),
      exec_ctx_(exec_ctx) {}

void PhysicalSortedDistinct::Close() noexcept {
  last_key_buf_.Clear();
  has_last_key_ = false;
}

Result<OperatorResult> PhysicalSortedDistinct::Execute(const DataChunk& input,
                                                       DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalSortedDistinct::Execute: null output chunk");
  }

  const size_t row_count = input.size();
  if (row_count == 0) {
    output->Reset();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const size_t col_count = input.column_count();
  if (col_count != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSortedDistinct::Execute: chunk column count mismatch");
  }

  if (output->column_count() != col_count || output->capacity() < row_count) {
    output->Initialize(output_types_, std::max(row_count, kStandardVectorSize));
  } else {
    output->Reset();
  }

  SelectionVector sel;
  sel.reserve(row_count);

  for (size_t r = 0; r < row_count; ++r) {
    const bool is_new = !has_last_key_ ||
                        (col_count > 0 && !layout_.EqualCompactRowToChunk(
                                              last_key_buf_.Data(), input, r));
    if (is_new) {
      has_last_key_ = true;
      if (col_count > 0) {
        layout_.PackVectorTupleToBuffer(input.columns(), r, &last_key_buf_);
      }
      sel.indices.push_back(static_cast<uint32_t>(r));
    }
  }

  const size_t kept_count = sel.size();
  if (kept_count == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (kept_count == row_count) {
    for (size_t c = 0; c < col_count; ++c) {
      output->data(c).Reference(input.data(c));
    }
    output->SetCardinality(kept_count);
    return OperatorResult::NEED_MORE_INPUT;
  }

  for (size_t c = 0; c < col_count; ++c) {
    output->data(c).ReferenceAndSlice(input.data(c), sel, kept_count);
  }
  output->SetCardinality(kept_count);
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
