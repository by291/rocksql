// =============================================================================
// execution/operators/hash_agg_sink.cpp — Serial Hash Aggregate Sink Phase
// =============================================================================
//
// Implements `HashAggSink` construction, serial `Consume` (ungrouped global
// fast path, grouped Partition-Freeze batch & dynamic-bytes paths, and single-
// pass `GROUPING SETS` / `ROLLUP` / `CUBE` expansion), `Finalize`,
// `HasDistinctAgg`, and `CreateWorkerSink`.
// =============================================================================

#include "execution/operators/hash_agg_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "execution/expression_executor.hpp"

namespace rocksql {

using hash_agg_detail::AlignUp;
using hash_agg_detail::ComputeBoundedHtBudgetBytes;
using hash_agg_detail::EnsurePendingHandleSlots;
using hash_agg_detail::EnsureSinkPartitions;
using hash_agg_detail::FinalizeActiveGroupsToResults;
using hash_agg_detail::HashSeedForDepth;
using hash_agg_detail::HasUnboundedDynamicBytesAgg;
using hash_agg_detail::InitGroupAggBuffer;
using hash_agg_detail::IsPowerOfTwo;
using hash_agg_detail::kMaxEstimatedPreSizeEntries;
using hash_agg_detail::kSpillCheckStrideMask;
using hash_agg_detail::NextNewGroupGrowthBytes;
using hash_agg_detail::PartitionOfHash;
using hash_agg_detail::PlannedReserveBoundedBytes;
using hash_agg_detail::ReplayUngroupedPartialFile;
using hash_agg_detail::RunAggUpdateBatchWithTracking;
using hash_agg_detail::SpillResidentGroupsToPartialPartitions;
using hash_agg_detail::SpillUngroupedGlobalToPartial;
using hash_agg_detail::UpdateGroupAggregate;

// =============================================================================
// HashAggSink — Construction, Serial Consume & Finalize
// =============================================================================

HashAggSink::HashAggSink(
    std::shared_ptr<HashAggState> state,
    std::vector<std::unique_ptr<PhysicalExpr>> group_by,
    std::vector<PhysicalAggSpec> aggregates, const ExecContext* exec_ctx,
    std::vector<std::vector<size_t>> grouping_sets,
    const std::vector<std::vector<size_t>>& grouping_func_args,
    uint64_t estimated_groups)
    : state_(std::move(state)),
      group_by_(std::move(group_by)),
      aggregates_(std::move(aggregates)),
      grouping_sets_orig_(grouping_sets),
      grouping_func_args_orig_(grouping_func_args),
      exec_ctx_(exec_ctx),
      estimated_groups_(estimated_groups),
      gb_exec_(exec_ctx),
      unfiltered_arg_exec_(exec_ctx) {
  // Initialize persistent stateful executors for `group_by_` and every
  // aggregate's optional `FILTER` and argument expressions.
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

  if (state_ == nullptr) {
    return;
  }

  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }

  state_->num_group_cols = group_by_.size();
  state_->num_grouping_funcs = grouping_func_args.size();
  state_->grouping_sets = std::move(grouping_sets);
  state_->has_set_id_col = !state_->grouping_sets.empty();
  state_->total_input_rows = 0;

  // Precompute `INT4` `GROUPING(...)` bitmasks for every `(set_id, func_idx)`:
  // bit `(k - 1 - i)` is 1 iff `arg_i` is rolled up (absent from `set_id`).
  state_->grouping_bitmasks.clear();
  if (state_->has_set_id_col && state_->num_grouping_funcs > 0) {
    state_->grouping_bitmasks.resize(state_->grouping_sets.size());
    for (size_t s = 0; s < state_->grouping_sets.size(); ++s) {
      const auto& active = state_->grouping_sets[s];
      state_->grouping_bitmasks[s].reserve(state_->num_grouping_funcs);
      for (const auto& gb_indices : grouping_func_args) {
        int32_t mask = 0;
        const size_t k = gb_indices.size();
        for (size_t i = 0; i < k; ++i) {
          const bool is_active =
              std::binary_search(active.begin(), active.end(), gb_indices[i]);
          if (!is_active) {
            mask |= (static_cast<int32_t>(1) << (k - 1 - i));
          }
        }
        state_->grouping_bitmasks[s].push_back(mask);
      }
    }
  }

  state_->agg_specs.clear();
  state_->agg_specs.reserve(aggregates_.size());

  // Build group key layout: prepend `INT4 set_id` when `has_set_id_col == true`,
  // followed by `output_types[0..g)` (falling back to expression return types).
  std::vector<LogicalType> group_types;
  group_types.reserve(state_->NumKeyCols());
  if (state_->has_set_id_col) {
    group_types.push_back(LogicalType{TypeId::INT4});
  }
  for (size_t i = 0; i < group_by_.size(); ++i) {
    if (i < state_->output_types.size()) {
      group_types.push_back(state_->output_types[i]);
    } else if (group_by_[i] != nullptr) {
      group_types.push_back(group_by_[i]->return_type);
    } else {
      group_types.push_back(LogicalType{TypeId::SQL_NULL});
    }
  }

  std::vector<LogicalType> spill_types = group_types;
  state_->arg_col_offsets.clear();
  state_->arg_col_offsets.reserve(aggregates_.size());
  state_->order_col_offsets.clear();
  state_->order_col_offsets.reserve(aggregates_.size());
  state_->filter_col_offsets.clear();
  state_->filter_col_offsets.reserve(aggregates_.size());
  state_->agg_order_keys.clear();
  state_->agg_order_keys.reserve(aggregates_.size());
  state_->distinct_trackers.clear();
  state_->distinct_trackers.reserve(aggregates_.size());
  state_->ordered_trackers.clear();
  state_->ordered_trackers.reserve(aggregates_.size());

  size_t cur_offset = 0;
  size_t max_align = alignof(std::max_align_t);

  for (size_t j = 0; j < aggregates_.size(); ++j) {
    const PhysicalAggSpec& agg = aggregates_[j];
    AggregateExecSpec spec;
    state_->arg_col_offsets.push_back(spill_types.size());
    state_->order_col_offsets.push_back(HashAggState::kInvalidColOffset);
    state_->filter_col_offsets.push_back(HashAggState::kInvalidColOffset);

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
      const LogicalType arg_t =
          arg ? arg->return_type : LogicalType{TypeId::INVALID};
      spec.arg_types.push_back(arg_t);
      spill_types.push_back(arg_t);
    }

    std::vector<OrderedAggTracker::KeySpec> key_specs;
    key_specs.reserve(agg.order_by.size());
    for (const PhysicalOrderByItem& ob : agg.order_by) {
      key_specs.push_back(OrderedAggTracker::KeySpec{
          .type =
              ob.expr ? ob.expr->return_type : LogicalType{TypeId::SQL_NULL},
          .is_desc = ob.is_desc,
          .nulls_first = ob.nulls_first,
      });
    }

    if (spec.is_distinct && !spec.has_order_by) {
      std::vector<LogicalType> dist_key_types;
      dist_key_types.reserve(1 + spec.arg_types.size());
      dist_key_types.push_back(LogicalType{TypeId::INT8});
      for (const LogicalType& t : spec.arg_types) {
        dist_key_types.push_back(t);
      }
      state_->distinct_trackers.push_back(
          std::make_unique<HashAggState::DistinctAggTracker>(
              RowLayout(std::move(dist_key_types)), &state_->tracker));
    } else {
      state_->distinct_trackers.push_back(nullptr);
    }

    if (spec.has_order_by) {
      state_->ordered_trackers.push_back(std::make_unique<OrderedAggTracker>(
          spec.arg_types, key_specs, spec.is_distinct, &state_->tracker,
          &state_->spill_scratch_pool, state_->exec_ctx, state_->spill_dir,
          fmt::format("hashagg_ord_a{}", j)));
    } else {
      state_->ordered_trackers.push_back(nullptr);
    }
    state_->agg_order_keys.push_back(std::move(key_specs));

    if (spec.func == nullptr) {
      layout_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAggSink: aggregate expression missing AggregateFunction");
    } else if (spec.func->state_size == 0 ||
               !IsPowerOfTwo(spec.func->state_align)) {
      layout_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAggSink: aggregate descriptor has invalid state layout");
    } else {
      cur_offset = AlignUp(cur_offset, spec.func->state_align);
      spec.state_offset = cur_offset;
      cur_offset += spec.func->state_size;
      max_align = std::max(max_align, spec.func->state_align);
    }

    state_->agg_specs.push_back(std::move(spec));
  }

  // Append per-aggregate `ORDER BY` key columns to `spill_types` so raw
  // Partition-Freeze spill preserves sort keys for `LoadSingleHashAggPartition`.
  for (size_t j = 0; j < state_->agg_order_keys.size(); ++j) {
    if (!state_->agg_order_keys[j].empty()) {
      state_->order_col_offsets[j] = spill_types.size();
      for (const OrderedAggTracker::KeySpec& ks : state_->agg_order_keys[j]) {
        spill_types.push_back(ks.type);
      }
    }
  }

  // Append one `BOOLEAN` pass-flag column per filtered aggregate at the tail of
  // `spill_types` so Partition-Freeze replay does not need original input
  // columns.
  for (size_t j = 0; j < state_->agg_specs.size(); ++j) {
    if (state_->agg_specs[j].has_filter) {
      state_->filter_col_offsets[j] = spill_types.size();
      spill_types.push_back(LogicalType{TypeId::BOOLEAN});
    }
  }

  state_->group_state_align = max_align;
  state_->group_state_bytes =
      (cur_offset > 0) ? AlignUp(cur_offset, max_align) : 0;
  state_->group_layout = RowLayout(std::move(group_types));
  state_->spill_layout = RowLayout(std::move(spill_types));
  state_->group_keys = std::make_unique<TupleDataCollection>(
      state_->group_layout, &state_->tracker);
}

Result<SinkResult> HashAggSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }

  if (state_->output_types.size() !=
      group_by_.size() + aggregates_.size() + state_->num_grouping_funcs) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume: schema arity mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }
  state_->total_input_rows += row_count;

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  // RAII guard ensures every reusable `Vector` (including shallow copies inside
  // `distinct_vecs`) releases upstream `chunk` buffer references before
  // `Consume()` returns so `source_chunk.Reset()` reuses its buffers in-place.
  struct ConsumeRefGuard {
    std::vector<Vector>* gb_vecs;
    std::vector<AggExprSlots>* slots;

    ~ConsumeRefGuard() noexcept {
      for (AggExprSlots& slot : *slots) {
        slot.distinct_vecs.clear();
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

  // 1. Evaluate all GROUP BY key expressions over the incoming batch.
  if (!gb_exec_valid_ || gb_exec_.expression_count() != group_by_.size()) {
    state_->Cleanup();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink encountered null group_by expression");
  }
  {
    auto gb_cse_batch = gb_exec_.BeginBatch();
    for (size_t i = 0; i < group_by_.size(); ++i) {
      if (Status st = gb_exec_.EvaluateExpression(i, chunk, &gb_vecs_[i]);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
  }

  // 2. Evaluate every argument expression and optional `FILTER (WHERE ...)`
  //    predicate of every registered aggregate once for the batch.
  //    Share one CSE `BatchScope` across all unfiltered aggregates so repeated
  //    subexpressions evaluate once per chunk while filtered aggregates keep
  //    isolated per-slot evaluation over passing rows only.
  const size_t agg_count = aggregates_.size();
  std::vector<std::vector<const Vector*>> agg_arg_ptrs(agg_count);
  std::vector<std::vector<const Vector*>> agg_order_ptrs(agg_count);
  std::vector<const Vector*> agg_filter_ptrs(agg_count, nullptr);

  {
    auto arg_cse_batch = unfiltered_arg_exec_.BeginBatch();
    for (size_t j = 0; j < agg_count; ++j) {
      const PhysicalAggSpec& agg = aggregates_[j];
      AggExprSlots& slot = agg_slots_[j];
      if (agg.func == nullptr || agg.func->update == nullptr) {
        state_->Cleanup();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAggSink encountered null aggregate expr or descriptor");
      }

      if (agg.filter_expr == nullptr) {
        if (!slot.arg_exec_valid ||
            slot.unfiltered_arg_indices.size() != agg.args.size()) {
          state_->Cleanup();
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "HashAggSink: aggregate missing argument expr");
        }

        agg_arg_ptrs[j].reserve(agg.args.size());
        for (size_t a = 0; a < agg.args.size(); ++a) {
          Vector& dst_vec = slot.arg_vecs[a];
          if (Status st = unfiltered_arg_exec_.EvaluateExpression(
                  slot.unfiltered_arg_indices[a], chunk, &dst_vec);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
        }

        if (!agg.order_by.empty()) {
          if (!slot.order_exec_valid ||
              slot.unfiltered_order_indices.size() != agg.order_by.size()) {
            state_->Cleanup();
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "HashAggSink: aggregate missing ORDER BY expr");
          }
          agg_order_ptrs[j].reserve(agg.order_by.size());
          for (size_t k = 0; k < agg.order_by.size(); ++k) {
            Vector& dst_vec = slot.order_vecs[k];
            if (Status st = unfiltered_arg_exec_.EvaluateExpression(
                    slot.unfiltered_order_indices[k], chunk, &dst_vec);
                !st.ok()) {
              state_->Cleanup();
              return st;
            }
          }
        }
      } else {
        // Evaluate optional `FILTER (WHERE ...)` FIRST so argument and
        // `ORDER BY` expressions (which may divide by zero, cast invalid text,
        // or invoke volatile functions like `nextval`) are NEVER evaluated on
        // rows excluded by the filter (essential for Count-Bug-free
        // `D LEFT JOIN` NULL-padded rows!).
        filter_sel_.indices.clear();
        if (Status st = slot.filter_exec.EvaluateExpression(
                0, chunk, &(*slot.filter_vec));
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        agg_filter_ptrs[j] = &(*slot.filter_vec);

        const Vector& fvec = *slot.filter_vec;
        filter_sel_.reserve(row_count);
        for (size_t r = 0; r < row_count; ++r) {
          if (!fvec.IsNull(r) && fvec.GetBool(r)) {
            filter_sel_.indices.push_back(static_cast<uint32_t>(r));
          }
        }
        const size_t pass_count = filter_sel_.size();
        const bool has_selective_filter = (pass_count < row_count);

        DataChunk filtered_chunk;
        if (has_selective_filter && pass_count > 0) {
          filtered_chunk.Reference(chunk);
          filtered_chunk.Slice(filter_sel_, pass_count);
        }

        if (!slot.arg_exec_valid ||
            slot.arg_exec.expression_count() != agg.args.size()) {
          state_->Cleanup();
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "HashAggSink: aggregate missing argument expr");
        }

        agg_arg_ptrs[j].reserve(agg.args.size());
        for (size_t a = 0; a < agg.args.size(); ++a) {
          Vector& dst_vec = slot.arg_vecs[a];
          if (!has_selective_filter) {
            if (Status st =
                    slot.arg_exec.EvaluateExpression(a, chunk, &dst_vec);
                !st.ok()) {
              state_->Cleanup();
              return st;
            }
          } else {
            // Pre-fill excluded slots with typed NULLs so spill serialization
            // of excluded rows never touches uninitialized slots, and evaluate
            // `arg` strictly on the `pass_count` passing rows.
            dst_vec.Reset(row_count);
            for (size_t r = 0; r < row_count; ++r) {
              dst_vec.SetNull(r);
            }

            if (pass_count > 0) {
              Vector& eval_vec = slot.eval_vecs[a];
              if (Status st = slot.arg_exec.EvaluateExpression(
                      a, filtered_chunk, &eval_vec);
                  !st.ok()) {
                state_->Cleanup();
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
            state_->Cleanup();
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "HashAggSink: aggregate missing ORDER BY expr");
          }

          agg_order_ptrs[j].reserve(agg.order_by.size());
          for (size_t k = 0; k < agg.order_by.size(); ++k) {
            Vector& dst_vec = slot.order_vecs[k];
            if (!has_selective_filter) {
              if (Status st =
                      slot.order_exec.EvaluateExpression(k, chunk, &dst_vec);
                  !st.ok()) {
                state_->Cleanup();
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
                        k, filtered_chunk, &eval_vec);
                    !st.ok()) {
                  state_->Cleanup();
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

      slot.distinct_vecs.clear();
      if (agg.is_distinct && agg.order_by.empty()) {
        slot.distinct_vecs.reserve(1 + slot.arg_vecs.size());
        slot.distinct_vecs.emplace_back(Value::MakeInt8(0));
        for (const Vector& v : slot.arg_vecs) {
          slot.distinct_vecs.push_back(v);
        }
      }
    }
  }

  auto init_sink_partitions = [&]() {
    const bool first_spill = !state_->spilled;
    EnsureSinkPartitions(state_.get());
    state_->spilled = true;
    if (first_spill) {
      RecordFlightEvent(
          LogComp::EXEC, FlightEvent::OP_SPILL_START,
          static_cast<int64_t>(state_->group_keys->RowCount()),
          static_cast<int64_t>(state_->tracker.UsedBytes()),
          static_cast<int64_t>(state_->tracker.EffectiveWorkMemBytes()));
      RSQL_LOG(EXEC, DEBUG, "hash_agg_spill_started",
               KV("groups", state_->group_keys->RowCount()),
               KV("used_bytes", state_->tracker.UsedBytes()),
               KV("work_mem_bytes", state_->tracker.EffectiveWorkMemBytes()));
    }
  };

  const bool has_distinct_or_ordered_agg = HasDistinctOrOrderedAgg();
  const bool has_unbounded_dynamic_agg =
      HasUnboundedDynamicBytesAgg(state_->agg_specs);

  // 3. Ungrouped global aggregate fast path (`GROUP BY` absent and no explicit
  //    grouping sets): single group; any `agg(DISTINCT ...)` or `ORDER BY`
  //    spills independently via `DistinctAggTracker` / `OrderedAggTracker`,
  //    while unbounded variable-size accumulators (`array_agg`, `string_agg`)
  //    flush partial states to disk whenever `work_mem` is exceeded.
  //    `BOUNDED_PER_GROUP` accumulators (`min`, `max`, `any_value`) execute via
  //    `update_batch` and track signed varlen/composite heap deltas for
  //    post-chunk spill flushing.
  if (!state_->has_set_id_col && state_->num_group_cols == 0) {
    if (state_->groups.empty()) {
      state_->groups.emplace_back();
      state_->SyncGroupVecTrackedBytes();
      if (Status init_st = InitGroupAggBuffer(state_.get(), &state_->groups[0]);
          !init_st.ok()) {
        state_->Cleanup();
        return init_st;
      }
    }

    if (!has_distinct_or_ordered_agg && !has_unbounded_dynamic_agg) {
      uint8_t* single_state = state_->groups[0].state_buf;
      for (size_t j = 0; j < agg_count; ++j) {
        const AggregateExecSpec& spec = state_->agg_specs[j];
        if (spec.func->update_batch != nullptr) {
          if (Status st = RunAggUpdateBatchWithTracking(
                  state_.get(), spec, agg_arg_ptrs[j], agg_filter_ptrs[j],
                  row_count, /*active_rows=*/nullptr, row_count,
                  /*active_states=*/nullptr, single_state,
                  &batch_filtered_rows_, /*filtered_states=*/nullptr);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
        } else {
          for (size_t r = 0; r < row_count; ++r) {
            if (Status st = UpdateGroupAggregate(
                    state_.get(), j, 0, agg_arg_ptrs[j], agg_order_ptrs[j],
                    agg_filter_ptrs[j], &agg_slots_[j].distinct_vecs, r,
                    &jsonb_scratch_, &spill_buf_);
                !st.ok()) {
              state_->Cleanup();
              return st;
            }
          }
        }
      }

      if (!state_->spill_dir.empty() && state_->tracked_agg_dynamic_bytes > 0 &&
          state_->tracker.ShouldSpill()) {
        if (Status st = SpillUngroupedGlobalToPartial(
                state_.get(), state_.get(), &agg_buf_, &rec_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->DestroyActiveGroups();
        state_->groups.emplace_back();
        state_->SyncGroupVecTrackedBytes();
        if (Status init_st =
                InitGroupAggBuffer(state_.get(), &state_->groups[0]);
            !init_st.ok()) {
          state_->Cleanup();
          return init_st;
        }
        state_->spilled = true;
        state_->resident_flushed_to_partial = true;
      }
      return SinkResult::NEED_MORE_INPUT;
    }

    for (size_t r = 0; r < row_count; ++r) {
      for (size_t j = 0; j < agg_count; ++j) {
        if (Status st = UpdateGroupAggregate(
                state_.get(), j, 0, agg_arg_ptrs[j], agg_order_ptrs[j],
                agg_filter_ptrs[j], &agg_slots_[j].distinct_vecs, r,
                &jsonb_scratch_, &spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }

      if (!has_distinct_or_ordered_agg && !state_->spill_dir.empty() &&
          state_->tracked_agg_dynamic_bytes > 0 &&
          state_->tracker.ShouldSpill()) {
        if (Status st = SpillUngroupedGlobalToPartial(
                state_.get(), state_.get(), &agg_buf_, &rec_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->DestroyActiveGroups();
        state_->groups.emplace_back();
        state_->SyncGroupVecTrackedBytes();
        if (Status init_st =
                InitGroupAggBuffer(state_.get(), &state_->groups[0]);
            !init_st.ok()) {
          state_->Cleanup();
          return init_st;
        }
        state_->spilled = true;
        state_->resident_flushed_to_partial = true;
      }
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // 4. Grouped aggregation using compact `TupleDataCollection` +
  //    `LinearProbingHashTable` + `AggStateArena` with Partition-Freeze
  //    spilling.
  //
  //    Lazily pre-size `group_ht` on the first non-empty grouped chunk
  //    (strictly AFTER the ungrouped global fast path above so ungrouped
  //    queries never allocate an unused hash table). Bound the reservation to
  //    at most `kMaxEstimatedPreSizeEntries` and 1/4 of effective `work_mem`
  //    (and skip if `ShouldSpill(planned_bytes)` would fire) so wildly
  //    overestimated plans never trigger a false premature spill.
  if (!state_->spilled && state_->group_ht.Capacity() == 0 &&
      estimated_groups_ > 0u) {
    const size_t expected = static_cast<size_t>(
        std::min<uint64_t>(estimated_groups_, kMaxEstimatedPreSizeEntries));
    const uint64_t max_ht_bytes = ComputeBoundedHtBudgetBytes(state_->tracker);
    const uint64_t planned_bytes =
        PlannedReserveBoundedBytes(expected, max_ht_bytes);
    if (planned_bytes > 0u && !state_->tracker.ShouldSpill(planned_bytes)) {
      state_->group_ht.ReserveBounded(expected, max_ht_bytes);
    }
  }

  //    Shared lambda processes one `(key_vecs)` view across all rows of `chunk`
  //    so standard `GROUP BY` runs once and `GROUPING SETS / ROLLUP / CUBE`
  //    loops over `set_id = 0..K-1` reusing already-evaluated vectors.
  const RowLayout& group_layout = state_->group_layout;
  const uint64_t seed0 = HashSeedForDepth(0);

  auto consume_key_view = [&](std::span<const Vector> key_vecs) -> Status {
    std::vector<Vector> local_spill_cols;
    auto ensure_local_spill = [&]() {
      if (!local_spill_cols.empty() ||
          state_->spill_layout.column_count() == 0) {
        return;
      }
      local_spill_cols.reserve(state_->spill_layout.column_count());
      for (const Vector& v : key_vecs) {
        local_spill_cols.push_back(v);
      }
      for (size_t j = 0; j < agg_count; ++j) {
        for (const Vector& v : agg_slots_[j].arg_vecs) {
          local_spill_cols.push_back(v);
        }
      }
      for (size_t j = 0; j < agg_count; ++j) {
        for (const Vector& v : agg_slots_[j].order_vecs) {
          local_spill_cols.push_back(v);
        }
      }
      for (size_t j = 0; j < agg_count; ++j) {
        if (agg_slots_[j].filter_vec.has_value()) {
          local_spill_cols.push_back(*agg_slots_[j].filter_vec);
        }
      }
    };

    // Stage 1: Unpack every key column once into `key_fmts_` and batch-hash
    // the entire chunk. Unpacking inside `consume_key_view` guarantees
    // `GROUPING SETS` synthetic `[CONSTANT INT4(set_id), active ? gb : NULL]`
    // views are unpacked accurately per grouping set and reused across
    // hashing, probe equality, and new-group insertion.
    key_fmts_.resize(key_vecs.size());
    for (size_t c = 0; c < key_vecs.size(); ++c) {
      key_vecs[c].ToUnifiedFormat(row_count, &key_fmts_[c]);
    }
    batch_hashes_.resize(row_count);
    group_layout.HashVectorTupleBatchUnified(key_vecs, key_fmts_, row_count,
                                             seed0, batch_hashes_.data(),
                                             &jsonb_scratch_);

    constexpr size_t kPrefetchDist = 16;

    // Stage 2 (Unbounded per-row dynamic-bytes path): retain per-row hot-group
    // partial flush guards because `STRING_AGG` / `ARRAY_AGG` can OOM a single
    // hot group mid-chunk while still benefitting from batch hashing,
    // prefetching, and arena state slots.
    if (has_unbounded_dynamic_agg) {
      uint64_t new_groups_checked = 0;

      auto maybe_spill_after_dynamic_update = [&]() -> Status {
        // Hot-group dynamic-accumulator spill guard: when unbounded
        // accumulators (`array_agg`, `string_agg`) exceed `work_mem`, flush
        // resident groups into `partial_agg_partitions` and reclaim RAM.
        if (!has_distinct_or_ordered_agg && !state_->spill_dir.empty() &&
            state_->tracked_agg_dynamic_bytes > 0 &&
            state_->group_keys->RowCount() > 0 &&
            state_->tracker.ShouldSpill()) {
          if (Status st = SpillResidentGroupsToPartialPartitions(
                  state_.get(), state_.get(), &jsonb_scratch_, &key_buf_,
                  &agg_buf_, &rec_buf_);
              !st.ok()) {
            return st;
          }
          state_->DestroyActiveGroups();
          state_->spilled = true;
          state_->resident_flushed_to_partial = true;
        } else if (state_->sink_partitions.NumPartitions() == 0 &&
                   !state_->spill_dir.empty() &&
                   state_->group_keys->RowCount() > 0 &&
                   state_->tracker.ShouldSpill()) {
          init_sink_partitions();
        }
        return Status::Ok();
      };

      for (size_t r = 0; r < row_count; ++r) {
        if (r + kPrefetchDist < row_count) {
          state_->group_ht.PrefetchGroup(batch_hashes_[r + kPrefetchDist]);
        }
        const uint64_t h = batch_hashes_[r];

        const uint64_t* found =
            state_->group_ht.Find(h, [&](uint64_t existing_gid) {
              return group_layout.EqualCompactRowRangeToUnified(
                  state_->group_keys->RowPtr(existing_gid), 0, key_vecs,
                  key_fmts_, r);
            });

        size_t group_idx = 0;
        if (found != nullptr) {
          group_idx = static_cast<size_t>(*found);
        } else {
          const bool raw_frozen =
              state_->spilled && state_->sink_partitions.NumPartitions() > 0;
          if (!raw_frozen && !state_->spill_dir.empty() &&
              state_->group_keys->RowCount() > 0) {
            const uint64_t growth = NextNewGroupGrowthBytes(*state_);
            if ((growth > 0u ||
                 (new_groups_checked++ & kSpillCheckStrideMask) == 0u) &&
                state_->tracker.ShouldSpill(growth)) {
              init_sink_partitions();
            }
          }

          if (state_->spilled && state_->sink_partitions.NumPartitions() > 0) {
            ensure_local_spill();
            if (Status st = state_->spill_layout.SerializeVectorTuple(
                    local_spill_cols, r, &spill_buf_);
                !st.ok()) {
              return st;
            }
            const size_t part_idx = PartitionOfHash(h);
            if (Status st =
                    state_->sink_partitions.AppendRecord(part_idx, spill_buf_);
                !st.ok()) {
              return st;
            }
            continue;
          }

          const uint64_t used_before = state_->tracker.UsedBytes();
          const uint64_t new_gid =
              state_->group_keys->AppendRowFromUnified(key_vecs, key_fmts_, r);
          group_idx = static_cast<size_t>(new_gid);
          state_->groups.emplace_back();
          state_->SyncGroupVecTrackedBytes();
          if (Status init_st =
                  InitGroupAggBuffer(state_.get(), &state_->groups[group_idx]);
              !init_st.ok()) {
            return init_st;
          }
          (void)state_->group_ht.InsertUnique(h, new_gid);

          if (!state_->spill_dir.empty() &&
              state_->sink_partitions.NumPartitions() == 0 &&
              state_->tracker.UsedBytes() != used_before &&
              state_->tracker.ShouldSpill()) {
            init_sink_partitions();
          }
        }

        const uint64_t dyn_used_before = state_->tracker.UsedBytes();
        for (size_t j = 0; j < agg_count; ++j) {
          if (Status st = UpdateGroupAggregate(
                  state_.get(), j, group_idx, agg_arg_ptrs[j],
                  agg_order_ptrs[j], agg_filter_ptrs[j],
                  &agg_slots_[j].distinct_vecs, r, &jsonb_scratch_,
                  &spill_buf_);
              !st.ok()) {
            return st;
          }
        }

        if (state_->tracker.UsedBytes() != dyn_used_before) {
          if (Status st = maybe_spill_after_dynamic_update(); !st.ok()) {
            return st;
          }
        }
      }

      // Per-chunk safety check so concurrent external memory pressure is still
      // observed promptly even when all rows in this chunk fit inside already
      // reserved dynamic accumulator capacities.
      if (Status st = maybe_spill_after_dynamic_update(); !st.ok()) {
        return st;
      }
      return Status::Ok();
    }

    // Stage 2 (Standard analytical batch path): resolve / allocate every
    // resident group with software prefetching and collect ONLY resident rows
    // into `(batch_active_rows_, batch_group_ids_, batch_active_states_)`.
    // Spilled rows skip insertion cleanly without relying on `state_buf ==
    // nullptr` as a sentinel (so 0-aggregate `GROUP BY` works seamlessly).
    batch_active_rows_.clear();
    batch_group_ids_.clear();
    batch_active_states_.clear();
    batch_active_rows_.reserve(row_count);
    batch_group_ids_.reserve(row_count);
    batch_active_states_.reserve(row_count);

    uint64_t new_groups_checked = 0;
    for (size_t r = 0; r < row_count; ++r) {
      if (r + kPrefetchDist < row_count) {
        state_->group_ht.PrefetchGroup(batch_hashes_[r + kPrefetchDist]);
      }
      const uint64_t h = batch_hashes_[r];

      const uint64_t* found =
          state_->group_ht.Find(h, [&](uint64_t existing_gid) {
            return group_layout.EqualCompactRowRangeToUnified(
                state_->group_keys->RowPtr(existing_gid), 0, key_vecs,
                key_fmts_, r);
          });

      size_t group_idx = 0;
      if (found != nullptr) {
        group_idx = static_cast<size_t>(*found);
      } else {
        const bool raw_frozen =
            state_->spilled && state_->sink_partitions.NumPartitions() > 0;
        if (!raw_frozen && !state_->spill_dir.empty() &&
            state_->group_keys->RowCount() > 0) {
          const uint64_t growth = NextNewGroupGrowthBytes(*state_);
          if ((growth > 0u ||
               (new_groups_checked++ & kSpillCheckStrideMask) == 0u) &&
              state_->tracker.ShouldSpill(growth)) {
            init_sink_partitions();
          }
        }

        if (state_->spilled && state_->sink_partitions.NumPartitions() > 0) {
          ensure_local_spill();
          if (Status st = state_->spill_layout.SerializeVectorTuple(
                  local_spill_cols, r, &spill_buf_);
              !st.ok()) {
            return st;
          }
          const size_t part_idx = PartitionOfHash(h);
          if (Status st =
                  state_->sink_partitions.AppendRecord(part_idx, spill_buf_);
              !st.ok()) {
            return st;
          }
          continue;
        }

        const uint64_t used_before = state_->tracker.UsedBytes();
        const uint64_t new_gid =
            state_->group_keys->AppendRowFromUnified(key_vecs, key_fmts_, r);
        group_idx = static_cast<size_t>(new_gid);
        state_->groups.emplace_back();
        state_->SyncGroupVecTrackedBytes();
        if (Status init_st =
                InitGroupAggBuffer(state_.get(), &state_->groups[group_idx]);
            !init_st.ok()) {
          return init_st;
        }
        (void)state_->group_ht.InsertUnique(h, new_gid);

        if (!state_->spill_dir.empty() &&
            state_->sink_partitions.NumPartitions() == 0 &&
            state_->tracker.UsedBytes() != used_before &&
            state_->tracker.ShouldSpill()) {
          init_sink_partitions();
        }
      }

      batch_active_rows_.push_back(static_cast<uint32_t>(r));
      batch_group_ids_.push_back(group_idx);
      batch_active_states_.push_back(state_->groups[group_idx].state_buf);
    }

    // Stage 3: Column-major batch aggregate updates across all resident rows.
    const size_t active_count = batch_active_rows_.size();
    if (active_count == 0) {
      return Status::Ok();
    }

    int64_t chunk_dynamic_delta = 0;
    for (size_t j = 0; j < agg_count; ++j) {
      const AggregateExecSpec& spec = state_->agg_specs[j];
      if (!spec.is_distinct && !spec.has_order_by &&
          spec.func->update_batch != nullptr) {
        if (Status st = RunAggUpdateBatchWithTracking(
                state_.get(), spec, agg_arg_ptrs[j], agg_filter_ptrs[j],
                row_count, batch_active_rows_.data(), active_count,
                batch_active_states_.data(), /*single_state=*/nullptr,
                &batch_filtered_rows_, &batch_filtered_states_,
                &chunk_dynamic_delta);
            !st.ok()) {
          return st;
        }
      } else {
        for (size_t idx = 0; idx < active_count; ++idx) {
          if (Status st = UpdateGroupAggregate(
                  state_.get(), j, batch_group_ids_[idx], agg_arg_ptrs[j],
                  agg_order_ptrs[j], agg_filter_ptrs[j],
                  &agg_slots_[j].distinct_vecs, batch_active_rows_[idx],
                  &jsonb_scratch_, &spill_buf_);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    // Deterministic post-Stage-3 spill policy:
    //   1. If varlen/composite `BOUNDED_PER_GROUP` payloads (`ANY_VALUE`,
    //      `MIN`, `MAX` on `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT`) grew RAM
    //      past `dyn_flush_threshold` (`eff_wm / 2`, or `UsedBytes / 2` under
    //      global pool pressure) during this chunk, flush resident groups to
    //      `partial_agg_partitions` and destroy active groups to reclaim RAM.
    //   2. Otherwise (cardinality-driven spill or `DISTINCT`/`ORDER BY` tracker
    //      growth), open `sink_partitions` once via Partition-Freeze.
    if (!state_->spill_dir.empty() && state_->group_keys->RowCount() > 0 &&
        state_->tracker.ShouldSpill()) {
      const uint64_t eff_wm = state_->tracker.EffectiveWorkMemBytes();
      const uint64_t dyn_flush_threshold =
          (eff_wm > 0u) ? (eff_wm / 2u) : (state_->tracker.UsedBytes() / 2u);
      if (!has_distinct_or_ordered_agg && chunk_dynamic_delta > 0 &&
          state_->tracked_agg_dynamic_bytes > 0 &&
          state_->tracked_agg_dynamic_bytes >= dyn_flush_threshold) {
        if (Status st = SpillResidentGroupsToPartialPartitions(
                state_.get(), state_.get(), &jsonb_scratch_, &key_buf_,
                &agg_buf_, &rec_buf_);
            !st.ok()) {
          return st;
        }
        state_->DestroyActiveGroups();
        state_->spilled = true;
        state_->resident_flushed_to_partial = true;
      } else if (state_->sink_partitions.NumPartitions() == 0) {
        init_sink_partitions();
      }
    }

    return Status::Ok();
  };

  if (!state_->has_set_id_col) {
    if (Status st = consume_key_view(gb_vecs_); !st.ok()) {
      state_->Cleanup();
      return st;
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // Multi-set / explicit grouping-set single-pass loop: prepend `CONSTANT
  // INT4(set_id)` and mask inactive columns to `CONSTANT NULL` per set.
  std::vector<Vector> null_gb_vecs;
  null_gb_vecs.reserve(gb_vecs_.size());
  for (size_t i = 0; i < gb_vecs_.size(); ++i) {
    null_gb_vecs.emplace_back(Value::Null(group_layout.types()[1 + i]));
  }

  std::vector<Vector> set_key_vecs;
  set_key_vecs.reserve(state_->NumKeyCols());
  for (size_t set_id = 0; set_id < state_->grouping_sets.size(); ++set_id) {
    const auto& active = state_->grouping_sets[set_id];
    set_key_vecs.clear();
    set_key_vecs.emplace_back(Value::MakeInt4(static_cast<int32_t>(set_id)));
    for (size_t i = 0; i < gb_vecs_.size(); ++i) {
      const bool is_active =
          std::binary_search(active.begin(), active.end(), i);
      set_key_vecs.push_back(is_active ? gb_vecs_[i] : null_gb_vecs[i]);
    }
    if (Status st = consume_key_view(set_key_vecs); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashAggSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (state_->finalized) {
    return Status::Ok();
  }

  if (state_->output_types.size() != state_->num_group_cols +
                                         state_->agg_specs.size() +
                                         state_->num_grouping_funcs) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize: schema arity mismatch");
  }

  // Reconcile any hot-group partial aggregate flushes before finalizing active
  // groups so no group key is ever double-emitted across RAM and disk. Running
  // this before empty-table synthesis also avoids creating an unnecessary
  // coordinator spill file when all ungrouped partial records arrived via
  // zero-copy worker handles.
  if (state_->resident_flushed_to_partial) {
    std::string jsonb_scratch;
    std::string key_buf;
    std::string agg_buf;
    std::string rec_buf;
    if (!state_->has_set_id_col && state_->num_group_cols == 0) {
      if (!state_->groups.empty()) {
        if (Status st = SpillUngroupedGlobalToPartial(
                state_.get(), state_.get(), &agg_buf, &rec_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->DestroyActiveGroups();
      }
      if (state_->partial_agg_partitions.NumPartitions() > 0) {
        if (Status st = state_->partial_agg_partitions.FlushAllAndRecord(
                &state_->tracker);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->partial_agg_partitions.ReleaseWriteBuffers();
        state_->ungrouped_partial_handle.Append(
            state_->partial_agg_partitions.TakePartition(0));
        state_->partial_agg_partitions.Reset();
      }
      state_->worker_spill_file.reset();
      if (!state_->ungrouped_partial_handle.Empty()) {
        if (Status st = ReplayUngroupedPartialFile(
                state_.get(), &state_->ungrouped_partial_handle);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
      state_->spilled = false;
      state_->resident_flushed_to_partial = false;
    } else if (!state_->groups.empty()) {
      if (Status st = SpillResidentGroupsToPartialPartitions(
              state_.get(), state_.get(), &jsonb_scratch, &key_buf, &agg_buf,
              &rec_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->DestroyActiveGroups();
    }
  }

  // Empty-table SQL semantics:
  //   - Ungrouped global aggregate (`GROUP BY` absent, `!has_set_id_col`) with
  //     0 input rows synthesizes 1 default group emitting `(0, NULL, ...)`.
  //   - Explicit grouping sets (`has_set_id_col`) with 0 input rows synthesize
  //     1 empty-group row for EVERY grouping set `s` whose active set is empty
  //     `{}` (so `ROLLUP(a)` emits 1 grand-total row, `GROUPING SETS ((), ())`
  //     emits 2 rows, and `GROUPING SETS ((a))` emits 0 rows).
  //   - Ordinary grouped aggregate (`GROUP BY a`) with 0 input rows emits 0
  //     rows.
  if (!state_->has_set_id_col && state_->num_group_cols == 0 &&
      state_->groups.empty()) {
    state_->groups.emplace_back();
    state_->SyncGroupVecTrackedBytes();
    if (Status init_st =
            InitGroupAggBuffer(state_.get(), &state_->groups.back());
        !init_st.ok()) {
      state_->Cleanup();
      return init_st;
    }
  } else if (state_->has_set_id_col && state_->total_input_rows == 0) {
    for (size_t s = 0; s < state_->grouping_sets.size(); ++s) {
      if (!state_->grouping_sets[s].empty()) {
        continue;
      }
      std::vector<Vector> empty_key_vecs;
      empty_key_vecs.reserve(state_->NumKeyCols());
      empty_key_vecs.emplace_back(Value::MakeInt4(static_cast<int32_t>(s)));
      for (size_t i = 0; i < state_->num_group_cols; ++i) {
        empty_key_vecs.emplace_back(
            Value::Null(state_->group_layout.types()[1 + i]));
      }
      (void)state_->group_keys->AppendRowFromVectors(empty_key_vecs, 0);
      state_->groups.emplace_back();
      state_->SyncGroupVecTrackedBytes();
      if (Status init_st =
              InitGroupAggBuffer(state_.get(), &state_->groups.back());
          !init_st.ok()) {
        state_->Cleanup();
        return init_st;
      }
    }
  }

  if (Status st = FinalizeActiveGroupsToResults(state_.get()); !st.ok()) {
    state_->Cleanup();
    return st;
  }

  // Flush coordinator writers, fold into fixed 16-slot handles alongside any
  // zero-copy worker handles, release all write scratch (`UsedBytes() == 0`),
  // and compact non-empty slots into at most one `PendingPartition` per `p`.
  if (state_->spilled || state_->resident_flushed_to_partial ||
      state_->sink_partitions.NumPartitions() > 0 ||
      state_->partial_agg_partitions.NumPartitions() > 0 ||
      !state_->pending_raw_handles.empty() ||
      !state_->pending_partial_handles.empty()) {
    if (state_->sink_partitions.NumPartitions() > 0) {
      if (Status st =
              state_->sink_partitions.FlushAllAndRecord(&state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->sink_partitions.ReleaseWriteBuffers();
      EnsurePendingHandleSlots(state_.get());
      for (size_t p = 0; p < state_->sink_partitions.NumPartitions(); ++p) {
        state_->pending_raw_handles[p].Append(
            state_->sink_partitions.TakePartition(p));
      }
      state_->sink_partitions.Reset();
    }

    if (state_->partial_agg_partitions.NumPartitions() > 0) {
      if (Status st = state_->partial_agg_partitions.FlushAllAndRecord(
              &state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->partial_agg_partitions.ReleaseWriteBuffers();
      EnsurePendingHandleSlots(state_.get());
      for (size_t p = 0; p < state_->partial_agg_partitions.NumPartitions();
           ++p) {
        state_->pending_partial_handles[p].Append(
            state_->partial_agg_partitions.TakePartition(p));
      }
      state_->partial_agg_partitions.Reset();
    }

    // Release coordinator's direct backing-file handle; live
    // `SpillPartitionHandle`s retain `std::shared_ptr<SpillBackingFile>` until
    // drained.
    state_->worker_spill_file.reset();

    if (!state_->pending_raw_handles.empty() ||
        !state_->pending_partial_handles.empty()) {
      for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
        SpillPartitionHandle raw_part;
        if (p < state_->pending_raw_handles.size()) {
          raw_part = std::move(state_->pending_raw_handles[p]);
        }
        SpillPartitionHandle partial_part;
        if (p < state_->pending_partial_handles.size()) {
          partial_part = std::move(state_->pending_partial_handles[p]);
        }
        if (!raw_part.Empty() || !partial_part.Empty()) {
          state_->pending_partitions.push_back(HashAggState::PendingPartition{
              std::move(raw_part), std::move(partial_part), /*depth=*/0});
        }
      }
      state_->pending_raw_handles.clear();
      state_->pending_partial_handles.clear();
    }
  }

  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

bool HashAggSink::HasDistinctAgg() const noexcept {
  for (const PhysicalAggSpec& agg : aggregates_) {
    if (agg.is_distinct) {
      return true;
    }
  }
  if (state_ != nullptr) {
    for (const AggregateExecSpec& spec : state_->agg_specs) {
      if (spec.is_distinct) {
        return true;
      }
    }
  }
  return false;
}

bool HashAggSink::HasOrderedAgg() const noexcept {
  for (const PhysicalAggSpec& agg : aggregates_) {
    if (!agg.order_by.empty()) {
      return true;
    }
  }
  if (state_ != nullptr) {
    for (const AggregateExecSpec& spec : state_->agg_specs) {
      if (spec.has_order_by) {
        return true;
      }
    }
  }
  return false;
}

std::unique_ptr<PhysicalSink> HashAggSink::CreateWorkerSink() const {
  auto local_state = std::make_shared<HashAggState>(exec_ctx_, /*tel=*/nullptr,
                                                    /*node=*/nullptr);
  if (state_ != nullptr) {
    local_state->output_types = state_->output_types;
    local_state->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }

  std::vector<std::unique_ptr<PhysicalExpr>> gb_clone;
  gb_clone.reserve(group_by_.size());
  for (const auto& e : group_by_) {
    gb_clone.push_back(e ? e->Clone() : nullptr);
  }

  std::vector<PhysicalAggSpec> agg_clone;
  agg_clone.reserve(aggregates_.size());
  for (const PhysicalAggSpec& a : aggregates_) {
    agg_clone.push_back(a.Clone());
  }

  return std::make_unique<HashAggSink>(
      std::move(local_state), std::move(gb_clone), std::move(agg_clone),
      exec_ctx_, grouping_sets_orig_, grouping_func_args_orig_,
      estimated_groups_);
}

}  // namespace rocksql
