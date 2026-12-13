// =============================================================================
// execution/operators/window.cpp — Unified Paged Window Operator
// =============================================================================
//
// Implements `PhysicalWindowOperator` using ONE unified paged evaluator over
// `SpillEngine` (`WindowPartitionStore` + `WindowPageSegmentTree` +
// `ComputeFrameBounds` / `FindRangeOffsetBound` in `window_frame.cpp`):
//
//   - Zero serialization and zero disk I/O for partitions that fit in RAM
//     (resident `DataChunk` pages returned in O(1) from `WindowPartitionStore`).
//   - Transparent transition to `SpillEngine` blocks with LZ4/Zstd
//     compression and `OperatorMemoryPool`-governed LRU eviction when
//     `ShouldSpill()` fires (or clean in-memory stay when `spill_dir_` is
//     empty).
//   - Unified Pass 1 (`PreparePartitionForEmit`) + Pass 2 (`EmitNextOutputBatch`)
//     evaluating all 11 dedicated window functions and `AGGREGATE` windows
//     (with O(N) `WHOLE_PARTITION` and `MONOTONIC_PREFIX` fast paths and
//     O(log P) `WindowPageSegmentTree` summaries for `SLIDING_FRAME`).
//   - Native partition-aligned parallel execution via `CloneForWorker()` sharing
//     one `SpillableStageGroup` token across coordinator and workers.
// =============================================================================

#include "execution/functions/builtin_kernels.hpp"
#include "execution/operators/window_operator.hpp"
#include "runtime/observability/logging.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "execution/operators/window_internal.hpp"
#include "execution/pipeline.hpp"
#include "execution/spill_telemetry.hpp"

namespace rocksql {
namespace {

using window_detail::AggStrategy;
using window_detail::ApplyFrameExclude;
using window_detail::ComputeFrameBounds;
using window_detail::ComputeNtileBucket;
using window_detail::CrossingPeerSpan;
using window_detail::ExtractExprTypes;
using window_detail::ExtractOrderTypes;
using window_detail::FrameIntervals;
using window_detail::FrameLookupContext;
using window_detail::kDefaultUnlimitedPageTargetBytes;
using window_detail::kMinWindowPageTargetBytes;
using window_detail::kSlidingMaxPageRows;
using window_detail::kUnlimitedSummaryBudgetBytes;
using window_detail::ScopedAggState;
using window_detail::WindowPageMeta;
using window_detail::WindowPageSegmentTree;
using window_detail::WindowPartitionStore;

constexpr uint32_t kInvalidPageIdx = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kRowCancelCheckStride = 256;

// Classifies an `AGGREGATE` window into its optimal unified evaluation strategy.
[[nodiscard]] AggStrategy ClassifyAggStrategy(const PhysicalWindowSpec& w,
                                              bool has_order) noexcept {
  if (w.win_kind != WindowFuncKind::AGGREGATE) {
    return AggStrategy::NONE;
  }

  if (w.frame.exclude == WindowFrameExclude::NO_OTHERS) {
    if (w.frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
        w.frame.end.kind == WindowFrameBoundKind::UNBOUNDED_FOLLOWING) {
      return AggStrategy::WHOLE_PARTITION;
    }

    if (w.frame.start.kind == WindowFrameBoundKind::UNBOUNDED_PRECEDING &&
        w.frame.end.kind == WindowFrameBoundKind::CURRENT_ROW) {
      // Without `ORDER BY`, all rows share one peer group so `RANGE`/`GROUPS`
      // `UNBOUNDED PRECEDING .. CURRENT ROW` covers the entire partition.
      if (!has_order && w.frame.mode != WindowFrameMode::ROWS) {
        return AggStrategy::WHOLE_PARTITION;
      }
      return AggStrategy::MONOTONIC_PREFIX;
    }
  }

  return AggStrategy::SLIDING_FRAME;
}

// Builds an `AggregateExecSpec` for window expression `w`.
[[nodiscard]] AggregateExecSpec BuildWindowAggSpec(const PhysicalWindowSpec& w) {
  AggregateExecSpec spec;
  spec.func = w.agg_func;
  spec.is_star = w.is_star;
  spec.arg_types = ExtractExprTypes(w.args);
  spec.return_type = w.return_type;
  spec.state_offset = 0;
  spec.is_distinct = false;
  spec.has_filter = (w.filter_expr != nullptr);
  return spec;
}

}  // namespace

// =============================================================================
// PhysicalWindowOperator — Construction, Lifecycle & Telemetry
// =============================================================================

PhysicalWindowOperator::PhysicalWindowOperator(
    std::vector<std::unique_ptr<PhysicalExpr>> partition_by,
    std::vector<PhysicalOrderByItem> order_by,
    std::vector<PhysicalWindowSpec> windows,
    std::vector<LogicalType> child_types, std::vector<LogicalType> output_types,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : tracker_(MakeOperatorPool(
          exec_ctx,
          (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                : kDefaultWorkMemBytes,
          ((exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes) > 0)),
      telemetry_(telemetry),
      plan_node_(plan_node),
      exec_ctx_(exec_ctx),
      spill_dir_((exec_ctx != nullptr) ? exec_ctx->config.spill_dir
                                       : std::string{}),
      partition_by_(std::move(partition_by)),
      order_by_(std::move(order_by)),
      windows_(std::move(windows)),
      child_types_(std::move(child_types)),
      output_types_(std::move(output_types)),
      part_exec_(exec_ctx),
      order_exec_(exec_ctx),
      child_layout_(child_types_),
      part_layout_(ExtractExprTypes(partition_by_)),
      order_layout_(ExtractOrderTypes(order_by_)) {
  execution::EnsureBuiltinFunctionKernelsRegistered();

  // Detect whether any window requires sliding-frame segment-tree evaluation so
  // in-memory sliding partitions cut crisp 256-row pages for fast O(log P)
  // interior aggregation.
  const bool has_order = !order_by_.empty();
  for (const PhysicalWindowSpec& w : windows_) {
    if (ClassifyAggStrategy(w, has_order) == AggStrategy::SLIDING_FRAME) {
      has_sliding_agg_ = true;
      break;
    }
  }

  // Initialize persistent `PARTITION BY` expression executor and scratch vecs.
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

  // Initialize persistent `ORDER BY` expression executor and scratch vecs.
  order_vecs_.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      order_exec_valid_ = false;
      order_exec_.ClearExpressions();
      order_vecs_.clear();
      break;
    }
    order_exec_.AddExpression(*ob.expr);
    order_vecs_.emplace_back(ob.expr->return_type, kStandardVectorSize);
  }

  // Initialize persistent per-window argument and `FILTER` executors.
  win_slots_.resize(windows_.size());
  for (size_t wi = 0; wi < windows_.size(); ++wi) {
    WinExprSlots& slot = win_slots_[wi];
    slot.arg_exec.SetContext(exec_ctx);
    slot.filter_exec.SetContext(exec_ctx);
    const PhysicalWindowSpec& w = windows_[wi];

    slot.arg_vecs.reserve(w.args.size());
    for (const auto& a : w.args) {
      if (a != nullptr) {
        slot.arg_exec.AddExpression(*a);
        slot.arg_vecs.emplace_back(a->return_type, kStandardVectorSize);
      }
    }

    if (w.filter_expr != nullptr) {
      slot.filter_exec.AddExpression(*w.filter_expr);
      slot.filter_vec.emplace(LogicalType{TypeId::BOOLEAN},
                              kStandardVectorSize);
    }
  }

  // Construct paired ingestion/emission `WindowPartitionStore`s sharing this
  // operator's `SpillEngine` resolver for O(1) partition handoff via swap.
  auto engine_resolver = [this]() -> SpillEngine* {
    return ResolveSpillEngine();
  };
  active_store_ = std::make_unique<WindowPartitionStore>(
      child_types_, child_layout_, &tracker_, exec_ctx_, spill_dir_,
      engine_resolver);
  emit_store_ = std::make_unique<WindowPartitionStore>(
      child_types_, child_layout_, &tracker_, exec_ctx_, spill_dir_,
      engine_resolver);
}

PhysicalWindowOperator::~PhysicalWindowOperator() noexcept { Close(); }

SpillEngine* PhysicalWindowOperator::ResolveSpillEngine() {
  if (SpillEngine* ctx_engine = SpillEngineForExec(exec_ctx_);
      ctx_engine != nullptr) {
    return ctx_engine;
  }
  if (spill_dir_.empty()) {
    return nullptr;
  }
  if (owned_spill_engine_ == nullptr) {
    owned_spill_engine_ = std::make_unique<SpillEngine>(spill_dir_);
  }
  return owned_spill_engine_.get();
}

void PhysicalWindowOperator::ComputePartitionPageLimits(
    uint64_t* out_target_bytes, uint32_t* out_max_rows) const noexcept {
  const uint64_t eff_wm = tracker_.EffectiveWorkMemBytes();
  *out_target_bytes =
      (eff_wm > 0) ? std::max<uint64_t>(kMinWindowPageTargetBytes, eff_wm / 8u)
                   : kDefaultUnlimitedPageTargetBytes;
  *out_max_rows = has_sliding_agg_
                      ? kSlidingMaxPageRows
                      : static_cast<uint32_t>(kStandardVectorSize);
}

void PhysicalWindowOperator::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry_, plan_node_, tracker_,
                       &reported_spilled_bytes_, &reported_spill_runs_,
                       &reported_spilled_uncompressed_bytes_);
}

void PhysicalWindowOperator::ResetEmitState() noexcept {
  // Destroy segment trees and prefix states strictly before releasing blocks on
  // `emit_store_` so all tracked bytes unwind cleanly to 0.
  page_seg_trees_.clear();
  running_prefix_aggs_.clear();
  running_prefix_cursors_.clear();
  running_prefix_has_val_.clear();
  running_prefix_last_hi_.clear();
  running_prefix_last_val_.clear();
  whole_part_values_.clear();
  agg_strategies_.clear();

  if (emit_store_ != nullptr) {
    emit_store_->SetAuxSwitchHook(nullptr);
    emit_store_->Reset();
  }

  emitting_partition_ = false;
  emit_page_idx_ = 0;
}

void PhysicalWindowOperator::Close() noexcept {
  if (closed_) {
    return;
  }
  closed_ = true;

  // Release any shallow `VectorBuffer` refs held by reusable vectors first.
  for (Vector& v : part_vecs_) {
    v.ReleaseSharedRef();
  }
  for (Vector& v : order_vecs_) {
    v.ReleaseSharedRef();
  }
  for (WinExprSlots& slot : win_slots_) {
    for (Vector& v : slot.arg_vecs) {
      v.ReleaseSharedRef();
    }
    if (slot.filter_vec.has_value()) {
      slot.filter_vec->ReleaseSharedRef();
    }
  }

  ResetEmitState();
  if (active_store_ != nullptr) {
    active_store_->SetAuxSwitchHook(nullptr);
    active_store_->Reset();
  }
  active_part_key_.Clear();
  has_active_partition_ = false;
  input_resume_row_ = 0;

  ReportTelemetry();
}

// =============================================================================
// Unified Pass 1: PreparePartitionForEmit()
// =============================================================================

Status PhysicalWindowOperator::PreparePartitionForEmit() {
  ResetEmitState();

  if (!has_active_partition_ || active_store_ == nullptr) {
    return Status::Ok();
  }

  // Finish ingestion on `active_store_` and hand it off to `emit_store_` in
  // O(1) via `std::swap`, immediately freeing `active_store_` for the next
  // partition.
  if (Status st = active_store_->FinishIngestion(); !st.ok()) {
    return st;
  }

  std::swap(active_store_, emit_store_);
  active_store_->Reset();
  has_active_partition_ = false;
  active_part_key_.Clear();

  if (emit_store_->spilled()) {
    last_spilled_page_count_ = emit_store_->page_count();
    last_spilled_max_page_rows_ = emit_store_->max_page_rows_observed();
    ReportTelemetry();
  }

  const size_t num_pages = emit_store_->page_count();
  const uint64_t total_rows = emit_store_->total_rows();
  const size_t nwin = windows_.size();
  if (num_pages == 0 || total_rows == 0) {
    ResetEmitState();
    return Status::Ok();
  }

  const bool has_order = !order_by_.empty();
  const bool single_order = (order_by_.size() == 1);

  // Shared memory budget across ALL sliding-frame `WindowPageSegmentTree`s
  // combined: 25% of effective `work_mem` when bounded, or 64 MiB when
  // unlimited (`work_mem == 0`).
  const uint64_t eff_wm = tracker_.EffectiveWorkMemBytes();
  const uint64_t total_summary_budget =
      (eff_wm > 0) ? (eff_wm / 4u) : kUnlimitedSummaryBudgetBytes;

  agg_strategies_.assign(nwin, AggStrategy::NONE);
  whole_part_values_.assign(nwin, Value{});
  page_seg_trees_.clear();
  page_seg_trees_.resize(nwin);
  running_prefix_aggs_.clear();
  running_prefix_aggs_.resize(nwin);
  running_prefix_cursors_.assign(nwin, 0);
  running_prefix_has_val_.assign(nwin, 0);
  running_prefix_last_hi_.assign(nwin, 0);
  running_prefix_last_val_.assign(nwin, Value{});

  std::vector<std::unique_ptr<ScopedAggState>> whole_accs(nwin);
  uint64_t shared_summary_used = 0;

  for (size_t wi = 0; wi < nwin; ++wi) {
    const PhysicalWindowSpec& w = windows_[wi];
    const AggStrategy strat = ClassifyAggStrategy(w, has_order);
    agg_strategies_[wi] = strat;

    if (strat == AggStrategy::NONE) {
      continue;
    }
    if (w.agg_func == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalWindowOperator: missing AggregateFunction");
    }

    AggregateExecSpec spec = BuildWindowAggSpec(w);
    if (strat == AggStrategy::WHOLE_PARTITION) {
      whole_accs[wi] = std::make_unique<ScopedAggState>(std::move(spec));
    } else if (strat == AggStrategy::MONOTONIC_PREFIX) {
      running_prefix_aggs_[wi] =
          std::make_unique<ScopedAggState>(std::move(spec));
    } else if (strat == AggStrategy::SLIDING_FRAME &&
               w.agg_func->combine != nullptr) {
      const uint64_t fixed_bytes =
          WindowPageSegmentTree::EstimateFixedBytes(spec, num_pages);
      if (shared_summary_used + fixed_bytes <= total_summary_budget) {
        page_seg_trees_[wi] =
            std::make_unique<WindowPageSegmentTree>(spec, num_pages, &tracker_);
        shared_summary_used += page_seg_trees_[wi]->tracked_bytes();
      } else {
        RSQL_LOG_EVERY_N_MS(
            EXEC, WARN, 5000, "window_segment_tree_budget_fallback",
            KV("phase", "init"), KV("window_idx", wi),
            KV("num_pages", num_pages), KV("fixed_bytes", fixed_bytes),
            KV("budget_bytes", total_summary_budget));
      }
    }
  }

  // RAII guard ensures reusable `PRIMARY` scratch vectors always drop shallow
  // `VectorBuffer` refs before switching pages or exiting Pass 1.
  struct Pass1RefGuard {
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
    ~Pass1RefGuard() noexcept { Release(); }
  } ref_guard{&order_vecs_, &win_slots_};

  auto& crossing_peers = emit_store_->crossing_peer_bounds();
  crossing_peers.clear();

  RowLayout::RowBuffer prev_ord_key;
  bool has_prev_ord = false;
  uint64_t cur_group_id = 0;
  uint64_t cur_group_start_row = 0;
  uint32_t cur_group_start_page = 0;
  bool saw_any_non_null = false;
  uint64_t global_nn_begin = total_rows;
  uint64_t global_nn_end = 0;

  // Single sequential pass over pages `0 .. num_pages - 1`:
  //   1. Compute per-page `[first_peer_group, last_peer_group]` and O(P)
  //      `crossing_peer_bounds` for peer groups spanning page boundaries.
  //   2. Compute global & per-page single-column non-NULL `RANGE` fences.
  //   3. Fold `WHOLE_PARTITION` accumulators and budget-admitted sliding-frame
  //      `WindowPageSegmentTree` leaves.
  for (size_t p = 0; p < num_pages; ++p) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Release shallow references to the previous page before loading page `p`.
    ref_guard.Release();

    auto page_res = emit_store_->LoadPage(
        static_cast<uint32_t>(p), WindowPartitionStore::PinSlot::PRIMARY);
    if (!page_res.ok()) {
      return page_res.status();
    }
    const DataChunk& page_chunk = *page_res.value();
    WindowPageMeta& meta = emit_store_->mutable_page(p);
    const uint32_t page_rows = meta.row_count;

    // 1. Evaluate `order_by_` keys and track peer groups + `RANGE` fences.
    if (has_order) {
      if (!order_exec_valid_ ||
          order_exec_.expression_count() != order_by_.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalWindowOperator encountered null order_by expr");
      }
      for (size_t oi = 0; oi < order_by_.size(); ++oi) {
        if (Status st = order_exec_.EvaluateExpression(oi, page_chunk,
                                                       &order_vecs_[oi]);
            !st.ok()) {
          return st;
        }
      }
    }

    meta.non_null_begin = 0;
    meta.non_null_end = 0;
    for (uint32_t r = 0; r < page_rows; ++r) {
      const uint64_t g_row = meta.start_row + r;
      if (!has_order) {
        meta.first_peer_group = 0;
        meta.last_peer_group = 0;
      } else {
        if (!has_prev_ord) {
          order_layout_.PackVectorTupleToBuffer(order_vecs_, r, &prev_ord_key);
          has_prev_ord = true;
          cur_group_id = 0;
          cur_group_start_row = g_row;
          cur_group_start_page = static_cast<uint32_t>(p);
        } else if (!order_layout_.EqualCompactRowRangeToVectors(
                       prev_ord_key.Data(), 0, order_vecs_, r)) {
          const uint32_t prev_end_page =
              (r == 0) ? static_cast<uint32_t>(p - 1)
                       : static_cast<uint32_t>(p);
          if (cur_group_start_page != prev_end_page) {
            crossing_peers.emplace(
                cur_group_id, CrossingPeerSpan{cur_group_start_row, g_row});
          }
          order_layout_.PackVectorTupleToBuffer(order_vecs_, r, &prev_ord_key);
          ++cur_group_id;
          cur_group_start_row = g_row;
          cur_group_start_page = static_cast<uint32_t>(p);
        }

        if (r == 0) {
          meta.first_peer_group = cur_group_id;
        }
        meta.last_peer_group = cur_group_id;
      }

      if (single_order && !order_vecs_[0].IsNull(r)) {
        if (!saw_any_non_null) {
          global_nn_begin = g_row;
          saw_any_non_null = true;
        }
        global_nn_end = g_row + 1;

        if (meta.non_null_end == meta.non_null_begin) {
          meta.non_null_begin = g_row;
          meta.first_non_null_range_val = order_vecs_[0].GetValue(r);
        }
        meta.non_null_end = g_row + 1;
        meta.last_non_null_range_val = order_vecs_[0].GetValue(r);
      }
    }

    // 2. Fold page `p` into `WHOLE_PARTITION` accumulators and active
    //    `SLIDING_FRAME` segment-tree leaves.
    for (size_t wi = 0; wi < nwin; ++wi) {
      const bool need_whole = (whole_accs[wi] != nullptr);
      const bool need_seg = (page_seg_trees_[wi] != nullptr);
      if (!need_whole && !need_seg) {
        continue;
      }

      const PhysicalWindowSpec& w = windows_[wi];
      WinExprSlots& slot = win_slots_[wi];

      std::vector<const Vector*> arg_ptrs;
      arg_ptrs.reserve(w.args.size());
      for (size_t ai = 0; ai < w.args.size(); ++ai) {
        if (Status st = slot.arg_exec.EvaluateExpression(ai, page_chunk,
                                                         &slot.arg_vecs[ai]);
            !st.ok()) {
          return st;
        }
        arg_ptrs.push_back(&slot.arg_vecs[ai]);
      }

      // Evaluate `FILTER (WHERE ...)` independently of `w.args` so `COUNT(*)`
      // (`w.args.empty()`) with a `FILTER` clause evaluates accurately.
      const Vector* filter_ptr = nullptr;
      if (w.filter_expr != nullptr && slot.filter_vec.has_value()) {
        if (Status st = slot.filter_exec.EvaluateExpression(
                0, page_chunk, &(*slot.filter_vec));
            !st.ok()) {
          return st;
        }
        filter_ptr = &(*slot.filter_vec);
      }

      if (need_whole) {
        ScopedAggState& acc = *whole_accs[wi];
        const AggregateExecSpec& spec = acc.spec();
        for (uint32_t r = 0; r < page_rows; ++r) {
          if (filter_ptr != nullptr &&
              (filter_ptr->IsNull(r) || !filter_ptr->GetBool(r))) {
            continue;
          }
          if (Status st = spec.func->update(spec, arg_ptrs, r, acc.Ptr());
              !st.ok()) {
            return st;
          }
        }
      } else {
        for (uint32_t r = 0; r < page_rows; ++r) {
          if (filter_ptr != nullptr &&
              (filter_ptr->IsNull(r) || !filter_ptr->GetBool(r))) {
            continue;
          }
          if (Status st = page_seg_trees_[wi]->UpdateLeaf(p, arg_ptrs, r);
              !st.ok()) {
            return st;
          }
        }

        if (!page_seg_trees_[wi]->SyncLeafDynamicBytes(p, &shared_summary_used,
                                                       total_summary_budget)) {
          const uint64_t freed = page_seg_trees_[wi]->tracked_bytes();
          shared_summary_used = (shared_summary_used >= freed)
                                    ? (shared_summary_used - freed)
                                    : 0;
          page_seg_trees_[wi].reset();
        }
      }
    }
  }

  ref_guard.Release();

  // Finalize trailing peer-group span and partition-wide peer/NULL metadata.
  if (!has_order) {
    emit_store_->set_total_peer_groups(1);
    if (num_pages > 1) {
      crossing_peers.emplace(0u, CrossingPeerSpan{0, total_rows});
    }
  } else {
    emit_store_->set_total_peer_groups(cur_group_id + 1);
    if (cur_group_start_page != static_cast<uint32_t>(num_pages - 1)) {
      crossing_peers.emplace(cur_group_id,
                             CrossingPeerSpan{cur_group_start_row, total_rows});
    }
  }

  if (saw_any_non_null) {
    emit_store_->set_global_non_null_range(global_nn_begin, global_nn_end);
  } else {
    emit_store_->set_global_non_null_range(0, 0);
  }

  // Finalize all `WHOLE_PARTITION` constants and build bottom-up internal nodes
  // for all surviving budget-admitted `WindowPageSegmentTree`s.
  for (size_t wi = 0; wi < nwin; ++wi) {
    if (whole_accs[wi] != nullptr) {
      const AggregateExecSpec& spec = whole_accs[wi]->spec();
      auto fin_res = spec.func->finalize(spec, whole_accs[wi]->Ptr());
      if (!fin_res.ok()) {
        return fin_res.status();
      }
      whole_part_values_[wi] = std::move(fin_res).value();
      whole_accs[wi].reset();
    }

    if (page_seg_trees_[wi] != nullptr) {
      auto build_res = page_seg_trees_[wi]->Build(
          &shared_summary_used, total_summary_budget, exec_ctx_);
      if (!build_res.ok()) {
        return build_res.status();
      }
      if (!build_res.value()) {
        const uint64_t freed = page_seg_trees_[wi]->tracked_bytes();
        shared_summary_used = (shared_summary_used >= freed)
                                  ? (shared_summary_used - freed)
                                  : 0;
        page_seg_trees_[wi].reset();
        RSQL_LOG_EVERY_N_MS(
            EXEC, WARN, 5000, "window_segment_tree_budget_fallback",
            KV("phase", "build"), KV("window_idx", wi),
            KV("num_pages", num_pages), KV("freed_bytes", freed),
            KV("budget_bytes", total_summary_budget));
      }
    }
  }

  // Drop the last Pass 1 decoded slot before Pass 2 begins so Page 0 starts
  // cleanly with zero extra decoded pages held.
  emit_store_->ReleaseDecodedSlots();

  emit_page_idx_ = 0;
  emitting_partition_ = true;
  return Status::Ok();
}

// =============================================================================
// Unified Pass 2: EmitNextOutputBatch()
// =============================================================================

Status PhysicalWindowOperator::EmitNextOutputBatch(DataChunk* output) {
  output->Reset();
  if (emit_store_ == nullptr || emit_page_idx_ >= emit_store_->page_count()) {
    output->SetCardinality(0);
    ResetEmitState();
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const uint32_t cur_page_idx = static_cast<uint32_t>(emit_page_idx_);
  const WindowPageMeta& cur_meta = emit_store_->page(cur_page_idx);
  const uint32_t page_rows = cur_meta.row_count;
  const uint64_t total_rows = emit_store_->total_rows();
  const size_t child_cols = child_layout_.column_count();
  const size_t nwin = windows_.size();

  // Auxiliary single-page `order_by` cache (reused across rows hitting the same
  // boundary page during `GROUPS` peer lookups or `RANGE` binary searches).
  ExpressionExecutor aux_order_exec(exec_ctx_);
  std::vector<Vector> aux_order_vecs;
  bool aux_order_exec_init = false;
  uint32_t aux_order_cached_page = kInvalidPageIdx;
  std::unordered_map<uint64_t, CrossingPeerSpan> aux_peer_cached_groups;
  uint32_t aux_peer_cached_page = kInvalidPageIdx;

  // Per-window `AUX` clear callback installed while evaluating a window that
  // caches evaluated `AUX` vectors (`LAG`/`LEAD`, `FIRST`/`LAST`/`NTH_VALUE`,
  // `MONOTONIC_PREFIX`, `SLIDING_FRAME`).
  std::function<void()> aux_win_clear_fn;

  auto release_aux_order_refs = [&]() noexcept {
    for (Vector& v : aux_order_vecs) {
      v.ReleaseSharedRef();
    }
    aux_order_cached_page = kInvalidPageIdx;
    aux_peer_cached_page = kInvalidPageIdx;
    aux_peer_cached_groups.clear();
  };

  // Register `AuxSwitchHook` so EVERY eviction/overwrite of `slots_[AUX]` drops
  // all shallow `VectorBuffer` refs strictly before `slots_[AUX]` clears.
  emit_store_->SetAuxSwitchHook([&]() noexcept {
    if (aux_win_clear_fn) {
      aux_win_clear_fn();
    }
    release_aux_order_refs();
  });

  struct EmitCleanupGuard {
    WindowPartitionStore* store;
    std::vector<Vector>* order_vecs;
    std::vector<Vector>* aux_order_vecs;
    std::vector<WinExprSlots>* slots;
    void Release() noexcept {
      store->SetAuxSwitchHook(nullptr);
      for (Vector& v : *order_vecs) {
        v.ReleaseSharedRef();
      }
      for (Vector& v : *aux_order_vecs) {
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
    ~EmitCleanupGuard() noexcept { Release(); }
  } cleanup_guard{emit_store_.get(), &order_vecs_, &aux_order_vecs,
                  &win_slots_};

  // Load current output page into `PinSlot::PRIMARY`. It stays stable for the
  // entire duration of this batch (only `PinSlot::AUX` is touched below).
  auto cur_res = emit_store_->LoadPage(cur_page_idx,
                                       WindowPartitionStore::PinSlot::PRIMARY);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  const DataChunk& cur_chunk = *cur_res.value();

  // Copy base child columns `[0 .. child_cols)` directly into `output` without
  // `Value` boxing.
  for (size_t c = 0; c < child_cols; ++c) {
    Vector& dst_col = output->data(c);
    const Vector& src_col = cur_chunk.data(c);
    for (uint32_t r = 0; r < page_rows; ++r) {
      dst_col.CopySlotFrom(r, src_col, r);
    }
  }

  // Evaluate `order_by_` keys on `cur_chunk` and reconstruct exact per-row
  // peer-group IDs and global `[p_lo, p_hi)` bounds in one linear pass.
  const bool has_order = !order_by_.empty();
  if (has_order) {
    if (!order_exec_valid_ ||
        order_exec_.expression_count() != order_by_.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalWindowOperator encountered null order_by expr");
    }
    for (size_t oi = 0; oi < order_by_.size(); ++oi) {
      if (Status st = order_exec_.EvaluateExpression(oi, cur_chunk,
                                                     &order_vecs_[oi]);
          !st.ok()) {
        return st;
      }
    }
  }

  const auto& crossing_peers = emit_store_->crossing_peer_bounds();
  std::vector<uint64_t> cur_peer_group(page_rows, 0);
  std::vector<uint64_t> cur_peer_lo(page_rows, 0);
  std::vector<uint64_t> cur_peer_hi(page_rows, total_rows);
  std::unordered_map<uint64_t, CrossingPeerSpan> cur_page_local_groups;

  if (has_order) {
    RowLayout::RowBuffer key_buf;
    uint64_t g = cur_meta.first_peer_group;
    uint32_t run_start = 0;
    order_layout_.PackVectorTupleToBuffer(order_vecs_, 0, &key_buf);

    auto finish_run = [&](uint32_t run_lo, uint32_t run_hi, uint64_t gid) {
      CrossingPeerSpan span{cur_meta.start_row + run_lo,
                            cur_meta.start_row + run_hi};
      if (auto it = crossing_peers.find(gid); it != crossing_peers.end()) {
        span = it->second;
      }
      cur_page_local_groups.emplace(gid, span);
      for (uint32_t i = run_lo; i < run_hi; ++i) {
        cur_peer_group[i] = gid;
        cur_peer_lo[i] = span.lo;
        cur_peer_hi[i] = span.hi;
      }
    };

    for (uint32_t r = 1; r < page_rows; ++r) {
      if (!order_layout_.EqualCompactRowRangeToVectors(key_buf.Data(), 0,
                                                       order_vecs_, r)) {
        finish_run(run_start, r, g);
        order_layout_.PackVectorTupleToBuffer(order_vecs_, r, &key_buf);
        ++g;
        run_start = r;
      }
    }
    finish_run(run_start, page_rows, g);
  } else {
    cur_page_local_groups.emplace(0u, CrossingPeerSpan{0, total_rows});
  }

  // Ensures `aux_order_vecs` holds evaluated `order_by_` columns for `page_idx`
  // (using `PinSlot::AUX`).
  auto ensure_aux_order_evaluated =
      [&](uint32_t target_page, const DataChunk& target_chunk) -> Status {
    if (aux_order_cached_page == target_page) {
      return Status::Ok();
    }
    if (!aux_order_exec_init) {
      for (const PhysicalOrderByItem& ob : order_by_) {
        aux_order_exec.AddExpression(*ob.expr);
        aux_order_vecs.emplace_back(ob.expr->return_type, kStandardVectorSize);
      }
      aux_order_exec_init = true;
    }
    for (Vector& v : aux_order_vecs) {
      v.ReleaseSharedRef();
    }
    for (size_t oi = 0; oi < order_by_.size(); ++oi) {
      if (Status st = aux_order_exec.EvaluateExpression(oi, target_chunk,
                                                        &aux_order_vecs[oi]);
          !st.ok()) {
        return st;
      }
    }
    aux_order_cached_page = target_page;
    return Status::Ok();
  };

  // Build unified `FrameLookupContext` for `ComputeFrameBounds` /
  // `FindRangeOffsetBound` in `window_frame.cpp`.
  FrameLookupContext frame_ctx;
  frame_ctx.store = emit_store_.get();
  frame_ctx.cur_page_idx = cur_page_idx;
  frame_ctx.order_by = &order_by_;
  frame_ctx.order_layout = &order_layout_;
  frame_ctx.cur_order_vecs = &order_vecs_;
  frame_ctx.cur_peer_group = cur_peer_group;
  frame_ctx.cur_peer_lo = cur_peer_lo;
  frame_ctx.cur_peer_hi = cur_peer_hi;
  frame_ctx.exec_ctx = exec_ctx_;

  frame_ctx.get_order0_vec =
      [&](uint32_t target_page) -> Result<const Vector*> {
    if (target_page == cur_page_idx) {
      return &order_vecs_[0];
    }
    auto p_res = emit_store_->LoadPage(target_page,
                                       WindowPartitionStore::PinSlot::AUX);
    if (!p_res.ok()) {
      return p_res.status();
    }
    if (Status st = ensure_aux_order_evaluated(target_page, *p_res.value());
        !st.ok()) {
      return st;
    }
    return &aux_order_vecs[0];
  };

  frame_ctx.find_peer_group =
      [&](uint64_t target_group) -> Result<CrossingPeerSpan> {
    if (auto it = crossing_peers.find(target_group);
        it != crossing_peers.end()) {
      return it->second;
    }
    if (auto it = cur_page_local_groups.find(target_group);
        it != cur_page_local_groups.end()) {
      return it->second;
    }
    if (aux_peer_cached_page != kInvalidPageIdx) {
      if (auto it = aux_peer_cached_groups.find(target_group);
          it != aux_peer_cached_groups.end()) {
        return it->second;
      }
    }

    // Binary-search `emit_store_->pages()` by `first_peer_group`.
    const auto& pages = emit_store_->pages();
    size_t lo = 0;
    size_t hi = pages.size();
    while (lo + 1 < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (pages[mid].first_peer_group <= target_group) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    const uint32_t target_page = static_cast<uint32_t>(lo);
    auto p_res = emit_store_->LoadPage(target_page,
                                       WindowPartitionStore::PinSlot::AUX);
    if (!p_res.ok()) {
      return p_res.status();
    }
    if (Status st = ensure_aux_order_evaluated(target_page, *p_res.value());
        !st.ok()) {
      return st;
    }

    aux_peer_cached_groups.clear();
    aux_peer_cached_page = target_page;
    const WindowPageMeta& pm = emit_store_->page(target_page);

    RowLayout::RowBuffer key_buf;
    uint64_t g = pm.first_peer_group;
    uint32_t run_start = 0;
    order_layout_.PackVectorTupleToBuffer(aux_order_vecs, 0, &key_buf);

    for (uint32_t i = 1; i < pm.row_count; ++i) {
      if (!order_layout_.EqualCompactRowRangeToVectors(key_buf.Data(), 0,
                                                       aux_order_vecs, i)) {
        CrossingPeerSpan sp{pm.start_row + run_start, pm.start_row + i};
        if (auto cit = crossing_peers.find(g); cit != crossing_peers.end()) {
          sp = cit->second;
        }
        aux_peer_cached_groups.emplace(g, sp);
        order_layout_.PackVectorTupleToBuffer(aux_order_vecs, i, &key_buf);
        ++g;
        run_start = i;
      }
    }
    {
      CrossingPeerSpan sp{pm.start_row + run_start,
                          pm.start_row + pm.row_count};
      if (auto cit = crossing_peers.find(g); cit != crossing_peers.end()) {
        sp = cit->second;
      }
      aux_peer_cached_groups.emplace(g, sp);
    }

    if (auto it = aux_peer_cached_groups.find(target_group);
        it != aux_peer_cached_groups.end()) {
      return it->second;
    }
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalWindowOperator: peer group not found in target page");
  };

  // Evaluate each window column `wi = 0 .. nwin - 1` (ONE single
  // implementation per window function for both resident and spilled modes).
  std::vector<size_t> seg_left_nodes;
  std::vector<size_t> seg_right_nodes;

  for (size_t wi = 0; wi < nwin; ++wi) {
    const PhysicalWindowSpec& w = windows_[wi];
    WinExprSlots& slot = win_slots_[wi];
    Vector& dst_vec = output->data(child_cols + wi);
    aux_win_clear_fn = nullptr;

    switch (w.win_kind) {
      case WindowFuncKind::ROW_NUMBER:
        for (uint32_t r = 0; r < page_rows; ++r) {
          dst_vec.SetInt8(r, static_cast<int64_t>(cur_meta.start_row + r + 1));
        }
        break;

      case WindowFuncKind::RANK:
        for (uint32_t r = 0; r < page_rows; ++r) {
          dst_vec.SetInt8(r, static_cast<int64_t>(cur_peer_lo[r] + 1));
        }
        break;

      case WindowFuncKind::DENSE_RANK:
        for (uint32_t r = 0; r < page_rows; ++r) {
          dst_vec.SetInt8(r, static_cast<int64_t>(cur_peer_group[r] + 1));
        }
        break;

      case WindowFuncKind::PERCENT_RANK:
        for (uint32_t r = 0; r < page_rows; ++r) {
          const double v = (total_rows <= 1)
                               ? 0.0
                               : static_cast<double>(cur_peer_lo[r]) /
                                     static_cast<double>(total_rows - 1);
          dst_vec.SetFloat8(r, v);
        }
        break;

      case WindowFuncKind::CUME_DIST:
        for (uint32_t r = 0; r < page_rows; ++r) {
          dst_vec.SetFloat8(r, static_cast<double>(cur_peer_hi[r]) /
                                   static_cast<double>(total_rows));
        }
        break;

      case WindowFuncKind::NTILE: {
        Vector& k_vec = slot.arg_vecs[0];
        if (Status st = slot.arg_exec.EvaluateExpression(0, cur_chunk, &k_vec);
            !st.ok()) {
          return st;
        }
        for (uint32_t r = 0; r < page_rows; ++r) {
          if (k_vec.IsNull(r)) {
            dst_vec.SetNull(r);
            continue;
          }
          const int32_t k = k_vec.GetInt4(r);
          if (k <= 0) {
            return Status::Error(SqlState::INVALID_ARGUMENT_FOR_NTILE,
                                 "argument of ntile must be greater than zero");
          }
          dst_vec.SetInt4(
              r, ComputeNtileBucket(cur_meta.start_row + r, total_rows, k));
        }
        break;
      }

      case WindowFuncKind::LAG:
      case WindowFuncKind::LEAD: {
        const bool is_lead = (w.win_kind == WindowFuncKind::LEAD);
        for (size_t ai = 0; ai < w.args.size(); ++ai) {
          if (Status st = slot.arg_exec.EvaluateExpression(ai, cur_chunk,
                                                           &slot.arg_vecs[ai]);
              !st.ok()) {
            return st;
          }
        }

        ExpressionExecutor aux_arg0_exec(exec_ctx_);
        aux_arg0_exec.AddExpression(*w.args[0]);
        Vector aux_arg0_vec(w.args[0]->return_type, kStandardVectorSize);
        uint32_t aux_arg0_page = kInvalidPageIdx;
        aux_win_clear_fn = [&]() noexcept {
          aux_arg0_vec.ReleaseSharedRef();
          aux_arg0_page = kInvalidPageIdx;
        };
        struct AuxArg0Guard {
          std::function<void()>* clear_fn;
          Vector* vec;
          ~AuxArg0Guard() noexcept {
            *clear_fn = nullptr;
            vec->ReleaseSharedRef();
          }
        } aux_arg0_guard{&aux_win_clear_fn, &aux_arg0_vec};

        for (uint32_t r = 0; r < page_rows; ++r) {
          // PostgreSQL: NULL LAG/LEAD offset ALWAYS returns NULL even when a
          // default value (`args[2]`) is specified.
          if (w.args.size() >= 2 && slot.arg_vecs[1].IsNull(r)) {
            dst_vec.SetNull(r);
            continue;
          }

          const int64_t off =
              (w.args.size() >= 2)
                  ? static_cast<int64_t>(slot.arg_vecs[1].GetInt4(r))
                  : 1;
          const int64_t g_row = static_cast<int64_t>(cur_meta.start_row + r);
          const int64_t target = is_lead ? (g_row + off) : (g_row - off);
          if (target < 0 || target >= static_cast<int64_t>(total_rows)) {
            if (w.args.size() >= 3) {
              dst_vec.CopySlotFrom(r, slot.arg_vecs[2], r);
            } else {
              dst_vec.SetNull(r);
            }
            continue;
          }

          const uint64_t u_target = static_cast<uint64_t>(target);
          if (u_target >= cur_meta.start_row &&
              u_target < cur_meta.start_row + page_rows) {
            dst_vec.CopySlotFrom(
                r, slot.arg_vecs[0],
                static_cast<size_t>(u_target - cur_meta.start_row));
          } else {
            const uint32_t tp = emit_store_->PageIndexForRow(u_target);
            auto p_res = emit_store_->LoadPage(
                tp, WindowPartitionStore::PinSlot::AUX);
            if (!p_res.ok()) {
              return p_res.status();
            }
            const WindowPageMeta& tm = emit_store_->page(tp);
            if (aux_arg0_page != tp) {
              aux_arg0_vec.ReleaseSharedRef();
              if (Status st = aux_arg0_exec.EvaluateExpression(
                      0, *p_res.value(), &aux_arg0_vec);
                  !st.ok()) {
                return st;
              }
              aux_arg0_page = tp;
            }
            dst_vec.CopySlotFrom(r, aux_arg0_vec,
                                 static_cast<size_t>(u_target - tm.start_row));
          }
        }
        break;
      }

      case WindowFuncKind::FIRST_VALUE:
      case WindowFuncKind::LAST_VALUE:
      case WindowFuncKind::NTH_VALUE: {
        for (size_t ai = 0; ai < w.args.size(); ++ai) {
          if (Status st = slot.arg_exec.EvaluateExpression(ai, cur_chunk,
                                                           &slot.arg_vecs[ai]);
              !st.ok()) {
            return st;
          }
        }

        std::optional<Vector> start_off_vec;
        std::optional<Vector> end_off_vec;
        ExpressionExecutor off_exec(exec_ctx_);
        size_t start_off_idx = 0;
        size_t end_off_idx = 0;
        if (w.frame.start.offset != nullptr) {
          start_off_idx = off_exec.expression_count();
          off_exec.AddExpression(*w.frame.start.offset);
          start_off_vec.emplace(w.frame.start.offset->return_type,
                                kStandardVectorSize);
        }
        if (w.frame.end.offset != nullptr) {
          end_off_idx = off_exec.expression_count();
          off_exec.AddExpression(*w.frame.end.offset);
          end_off_vec.emplace(w.frame.end.offset->return_type,
                              kStandardVectorSize);
        }
        struct OffVecGuard {
          std::optional<Vector>* s;
          std::optional<Vector>* e;
          ~OffVecGuard() noexcept {
            if (s->has_value()) (*s)->ReleaseSharedRef();
            if (e->has_value()) (*e)->ReleaseSharedRef();
          }
        } off_guard{&start_off_vec, &end_off_vec};

        if (start_off_vec.has_value()) {
          if (Status st = off_exec.EvaluateExpression(
                  start_off_idx, cur_chunk, &(*start_off_vec));
              !st.ok()) {
            return st;
          }
        }
        if (end_off_vec.has_value()) {
          if (Status st = off_exec.EvaluateExpression(end_off_idx, cur_chunk,
                                                      &(*end_off_vec));
              !st.ok()) {
            return st;
          }
        }

        ExpressionExecutor aux_arg0_exec(exec_ctx_);
        aux_arg0_exec.AddExpression(*w.args[0]);
        Vector aux_arg0_vec(w.args[0]->return_type, kStandardVectorSize);
        uint32_t aux_arg0_page = kInvalidPageIdx;
        aux_win_clear_fn = [&]() noexcept {
          aux_arg0_vec.ReleaseSharedRef();
          aux_arg0_page = kInvalidPageIdx;
        };
        struct AuxArg0Guard {
          std::function<void()>* clear_fn;
          Vector* vec;
          ~AuxArg0Guard() noexcept {
            *clear_fn = nullptr;
            vec->ReleaseSharedRef();
          }
        } aux_arg0_guard{&aux_win_clear_fn, &aux_arg0_vec};

        for (uint32_t r = 0; r < page_rows; ++r) {
          if ((r % kRowCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          auto b_res = ComputeFrameBounds(
              frame_ctx, r, w.frame,
              start_off_vec.has_value() ? &(*start_off_vec) : nullptr,
              end_off_vec.has_value() ? &(*end_off_vec) : nullptr);
          if (!b_res.ok()) {
            return b_res.status();
          }
          const auto [lo, hi] = b_res.value();
          const FrameIntervals ivs = ApplyFrameExclude(
              lo, hi, cur_meta.start_row + r, cur_peer_lo[r], cur_peer_hi[r],
              w.frame.exclude);

          std::optional<uint64_t> target_row;
          if (w.win_kind == WindowFuncKind::NTH_VALUE) {
            if (slot.arg_vecs[1].IsNull(r)) {
              dst_vec.SetNull(r);
              continue;
            }
            const int32_t nth = slot.arg_vecs[1].GetInt4(r);
            if (nth <= 0) {
              return Status::Error(
                  SqlState::INVALID_ARGUMENT_FOR_NTH_VALUE,
                  "argument of nth_value must be greater than zero");
            }
            uint64_t rem = static_cast<uint64_t>(nth - 1);
            for (size_t k = 0; k < ivs.count; ++k) {
              const uint64_t seg_len = ivs.items[k].hi - ivs.items[k].lo;
              if (rem < seg_len) {
                target_row = ivs.items[k].lo + rem;
                break;
              }
              rem -= seg_len;
            }
          } else if (ivs.count > 0) {
            target_row = (w.win_kind == WindowFuncKind::FIRST_VALUE)
                             ? ivs.items[0].lo
                             : (ivs.items[ivs.count - 1].hi - 1);
          }

          if (!target_row.has_value()) {
            dst_vec.SetNull(r);
            continue;
          }

          const uint64_t u_target = *target_row;
          if (u_target >= cur_meta.start_row &&
              u_target < cur_meta.start_row + page_rows) {
            dst_vec.CopySlotFrom(
                r, slot.arg_vecs[0],
                static_cast<size_t>(u_target - cur_meta.start_row));
          } else {
            const uint32_t tp = emit_store_->PageIndexForRow(u_target);
            auto p_res = emit_store_->LoadPage(
                tp, WindowPartitionStore::PinSlot::AUX);
            if (!p_res.ok()) {
              return p_res.status();
            }
            const WindowPageMeta& tm = emit_store_->page(tp);
            if (aux_arg0_page != tp) {
              aux_arg0_vec.ReleaseSharedRef();
              if (Status st = aux_arg0_exec.EvaluateExpression(
                      0, *p_res.value(), &aux_arg0_vec);
                  !st.ok()) {
                return st;
              }
              aux_arg0_page = tp;
            }
            dst_vec.CopySlotFrom(r, aux_arg0_vec,
                                 static_cast<size_t>(u_target - tm.start_row));
          }
        }
        break;
      }

      case WindowFuncKind::AGGREGATE: {
        const AggStrategy strat = agg_strategies_[wi];

        // Fast Path 1 (O(1) per row): `WHOLE_PARTITION` finalized in Pass 1.
        if (strat == AggStrategy::WHOLE_PARTITION) {
          const Value& v = whole_part_values_[wi];
          for (uint32_t r = 0; r < page_rows; ++r) {
            dst_vec.SetValue(r, v);
          }
          break;
        }

        if (w.agg_func == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PhysicalWindowOperator: missing AggregateFunction");
        }

        AggregateExecSpec spec = BuildWindowAggSpec(w);

        // Pre-evaluate `PRIMARY` page's aggregate args and optional `FILTER`.
        std::vector<const Vector*> cur_arg_ptrs;
        cur_arg_ptrs.reserve(w.args.size());
        for (size_t ai = 0; ai < w.args.size(); ++ai) {
          if (Status st = slot.arg_exec.EvaluateExpression(ai, cur_chunk,
                                                           &slot.arg_vecs[ai]);
              !st.ok()) {
            return st;
          }
          cur_arg_ptrs.push_back(&slot.arg_vecs[ai]);
        }

        const Vector* cur_filter_ptr = nullptr;
        if (spec.has_filter && slot.filter_vec.has_value()) {
          if (Status st = slot.filter_exec.EvaluateExpression(
                  0, cur_chunk, &(*slot.filter_vec));
              !st.ok()) {
            return st;
          }
          cur_filter_ptr = &(*slot.filter_vec);
        }

        // Dedicated `AUX` single-page evaluator for folding rows on pages
        // other than `cur_page_idx` without clobbering `PRIMARY` vectors.
        ExpressionExecutor aux_arg_exec(exec_ctx_);
        ExpressionExecutor aux_filter_exec(exec_ctx_);
        std::vector<Vector> aux_arg_vecs;
        std::vector<const Vector*> aux_arg_ptrs;
        std::optional<Vector> aux_filter_vec;
        aux_arg_vecs.reserve(w.args.size());
        aux_arg_ptrs.reserve(w.args.size());
        for (const auto& a : w.args) {
          aux_arg_exec.AddExpression(*a);
          aux_arg_vecs.emplace_back(a->return_type, kStandardVectorSize);
        }
        for (const Vector& v : aux_arg_vecs) {
          aux_arg_ptrs.push_back(&v);
        }
        if (spec.has_filter) {
          aux_filter_exec.AddExpression(*w.filter_expr);
          aux_filter_vec.emplace(LogicalType{TypeId::BOOLEAN},
                                 kStandardVectorSize);
        }

        uint32_t aux_agg_cached_page = kInvalidPageIdx;
        aux_win_clear_fn = [&]() noexcept {
          for (Vector& v : aux_arg_vecs) {
            v.ReleaseSharedRef();
          }
          if (aux_filter_vec.has_value()) {
            aux_filter_vec->ReleaseSharedRef();
          }
          aux_agg_cached_page = kInvalidPageIdx;
        };
        struct AuxAggGuard {
          std::function<void()>* clear_fn;
          std::vector<Vector>* av;
          std::optional<Vector>* fv;
          ~AuxAggGuard() noexcept {
            *clear_fn = nullptr;
            for (Vector& v : *av) {
              v.ReleaseSharedRef();
            }
            if (fv->has_value()) {
              (*fv)->ReleaseSharedRef();
            }
          }
        } aux_agg_guard{&aux_win_clear_fn, &aux_arg_vecs, &aux_filter_vec};

        auto fold_page_slice = [&](uint32_t p_idx, uint64_t g_lo, uint64_t g_hi,
                                   uint8_t* acc_ptr) -> Status {
          if (g_lo >= g_hi) {
            return Status::Ok();
          }

          if (p_idx == cur_page_idx) {
            const uint32_t l_lo =
                static_cast<uint32_t>(g_lo - cur_meta.start_row);
            const uint32_t l_hi =
                static_cast<uint32_t>(g_hi - cur_meta.start_row);
            for (uint32_t k = l_lo; k < l_hi; ++k) {
              if (cur_filter_ptr != nullptr &&
                  (cur_filter_ptr->IsNull(k) || !cur_filter_ptr->GetBool(k))) {
                continue;
              }
              if (Status st =
                      spec.func->update(spec, cur_arg_ptrs, k, acc_ptr);
                  !st.ok()) {
                return st;
              }
            }
            return Status::Ok();
          }

          auto p_res = emit_store_->LoadPage(
              p_idx, WindowPartitionStore::PinSlot::AUX);
          if (!p_res.ok()) {
            return p_res.status();
          }
          const DataChunk& target_chunk = *p_res.value();
          const WindowPageMeta& tm = emit_store_->page(p_idx);

          if (aux_agg_cached_page != p_idx) {
            for (Vector& v : aux_arg_vecs) {
              v.ReleaseSharedRef();
            }
            if (aux_filter_vec.has_value()) {
              aux_filter_vec->ReleaseSharedRef();
            }
            for (size_t ai = 0; ai < w.args.size(); ++ai) {
              if (Status st = aux_arg_exec.EvaluateExpression(
                      ai, target_chunk, &aux_arg_vecs[ai]);
                  !st.ok()) {
                return st;
              }
            }
            if (spec.has_filter && aux_filter_vec.has_value()) {
              if (Status st = aux_filter_exec.EvaluateExpression(
                      0, target_chunk, &(*aux_filter_vec));
                  !st.ok()) {
                return st;
              }
            }
            aux_agg_cached_page = p_idx;
          }

          const Vector* filt =
              aux_filter_vec.has_value() ? &(*aux_filter_vec) : nullptr;
          const uint32_t l_lo = static_cast<uint32_t>(g_lo - tm.start_row);
          const uint32_t l_hi = static_cast<uint32_t>(g_hi - tm.start_row);
          for (uint32_t k = l_lo; k < l_hi; ++k) {
            if (filt != nullptr && (filt->IsNull(k) || !filt->GetBool(k))) {
              continue;
            }
            if (Status st = spec.func->update(spec, aux_arg_ptrs, k, acc_ptr);
                !st.ok()) {
              return st;
            }
          }
          return Status::Ok();
        };

        // Fast Path 2 (O(N) across entire partition): `MONOTONIC_PREFIX`
        // (`UNBOUNDED PRECEDING .. CURRENT ROW`, `EXCLUDE NO OTHERS`).
        // Advances `running_prefix_cursors_[wi]` strictly forward across
        // `PRIMARY` and `AUX` pages, caching `(last_hi, last_val)` so multi-row
        // peer groups call `finalize()` once per distinct peer group.
        if (strat == AggStrategy::MONOTONIC_PREFIX) {
          ScopedAggState& prefix_state = *running_prefix_aggs_[wi];
          uint64_t& cursor = running_prefix_cursors_[wi];
          const bool peer_grouped = (w.frame.mode != WindowFrameMode::ROWS);

          for (uint32_t r = 0; r < page_rows; ++r) {
            if ((r % kRowCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }

            const uint64_t target_hi =
                peer_grouped ? cur_peer_hi[r] : (cur_meta.start_row + r + 1);

            while (cursor < target_hi) {
              const uint32_t tp = emit_store_->PageIndexForRow(cursor);
              const WindowPageMeta& tm = emit_store_->page(tp);
              const uint64_t seg_end =
                  std::min(target_hi, tm.start_row + tm.row_count);
              if (Status st = fold_page_slice(tp, cursor, seg_end,
                                              prefix_state.Ptr());
                  !st.ok()) {
                return st;
              }
              cursor = seg_end;
            }

            if (running_prefix_has_val_[wi] == 0 ||
                running_prefix_last_hi_[wi] != target_hi) {
              auto fin_res = spec.func->finalize(spec, prefix_state.Ptr());
              if (!fin_res.ok()) {
                return fin_res.status();
              }
              running_prefix_last_val_[wi] = std::move(fin_res).value();
              running_prefix_last_hi_[wi] = target_hi;
              running_prefix_has_val_[wi] = 1;
            }
            dst_vec.SetValue(r, running_prefix_last_val_[wi]);
          }
          break;
        }

        // General Path: `SLIDING_FRAME` using `WindowPageSegmentTree` over
        // interior complete pages + `fold_page_slice` over at most 2 partial
        // edge slices (or direct page scan when over budget / non-combinable).
        std::optional<Vector> start_off_vec;
        std::optional<Vector> end_off_vec;
        ExpressionExecutor off_exec(exec_ctx_);
        size_t start_off_idx = 0;
        size_t end_off_idx = 0;
        if (w.frame.start.offset != nullptr) {
          start_off_idx = off_exec.expression_count();
          off_exec.AddExpression(*w.frame.start.offset);
          start_off_vec.emplace(w.frame.start.offset->return_type,
                                kStandardVectorSize);
        }
        if (w.frame.end.offset != nullptr) {
          end_off_idx = off_exec.expression_count();
          off_exec.AddExpression(*w.frame.end.offset);
          end_off_vec.emplace(w.frame.end.offset->return_type,
                              kStandardVectorSize);
        }
        struct OffVecGuard {
          std::optional<Vector>* s;
          std::optional<Vector>* e;
          ~OffVecGuard() noexcept {
            if (s->has_value()) (*s)->ReleaseSharedRef();
            if (e->has_value()) (*e)->ReleaseSharedRef();
          }
        } off_guard{&start_off_vec, &end_off_vec};

        if (start_off_vec.has_value()) {
          if (Status st = off_exec.EvaluateExpression(
                  start_off_idx, cur_chunk, &(*start_off_vec));
              !st.ok()) {
            return st;
          }
        }
        if (end_off_vec.has_value()) {
          if (Status st = off_exec.EvaluateExpression(end_off_idx, cur_chunk,
                                                      &(*end_off_vec));
              !st.ok()) {
            return st;
          }
        }

        const WindowPageSegmentTree* seg_tree = page_seg_trees_[wi].get();

        for (uint32_t r = 0; r < page_rows; ++r) {
          if ((r % kRowCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          auto b_res = ComputeFrameBounds(
              frame_ctx, r, w.frame,
              start_off_vec.has_value() ? &(*start_off_vec) : nullptr,
              end_off_vec.has_value() ? &(*end_off_vec) : nullptr);
          if (!b_res.ok()) {
            return b_res.status();
          }
          const auto [lo, hi] = b_res.value();
          const FrameIntervals ivs = ApplyFrameExclude(
              lo, hi, cur_meta.start_row + r, cur_peer_lo[r], cur_peer_hi[r],
              w.frame.exclude);

          ScopedAggState acc(spec);
          for (size_t k = 0; k < ivs.count; ++k) {
            const uint64_t a = ivs.items[k].lo;
            const uint64_t b = ivs.items[k].hi;
            if (a >= b) {
              continue;
            }

            const uint32_t p_a = emit_store_->PageIndexForRow(a);
            const uint32_t p_b = emit_store_->PageIndexForRow(b - 1);
            const WindowPageMeta& ma = emit_store_->page(p_a);
            const WindowPageMeta& mb = emit_store_->page(p_b);

            const size_t full_lo =
                (a == ma.start_row) ? static_cast<size_t>(p_a)
                                    : static_cast<size_t>(p_a) + 1;
            const size_t full_hi = (b == mb.start_row + mb.row_count)
                                       ? static_cast<size_t>(p_b) + 1
                                       : static_cast<size_t>(p_b);

            if (seg_tree != nullptr && full_lo < full_hi) {
              // 1. Left partial boundary page (if any).
              if (static_cast<size_t>(p_a) < full_lo) {
                if (Status st = fold_page_slice(
                        p_a, a, ma.start_row + ma.row_count, acc.Ptr());
                    !st.ok()) {
                  return st;
                }
              }

              // 2. Interior complete pages combined strictly left-to-right in
              //    O(log P) with zero page loads.
              if (Status st = seg_tree->CombineInterval(
                      full_lo, full_hi, acc.Ptr(), &seg_left_nodes,
                      &seg_right_nodes);
                  !st.ok()) {
                return st;
              }

              // 3. Right partial boundary page (if any).
              if (full_hi <= static_cast<size_t>(p_b)) {
                if (Status st =
                        fold_page_slice(p_b, mb.start_row, b, acc.Ptr());
                    !st.ok()) {
                  return st;
                }
              }
            } else {
              // Direct scan over touched pages `[p_a .. p_b]`.
              for (uint32_t p = p_a; p <= p_b; ++p) {
                const WindowPageMeta& mp = emit_store_->page(p);
                const uint64_t seg_a = std::max(a, mp.start_row);
                const uint64_t seg_b =
                    std::min(b, mp.start_row + mp.row_count);
                if (Status st = fold_page_slice(p, seg_a, seg_b, acc.Ptr());
                    !st.ok()) {
                  return st;
                }
              }
            }
          }

          auto fin_res = spec.func->finalize(spec, acc.Ptr());
          if (!fin_res.ok()) {
            return fin_res.status();
          }
          dst_vec.SetValue(r, fin_res.value());
        }
        break;
      }
    }
  }

  output->SetCardinality(page_rows);
  ++emit_page_idx_;

  // Drop all shallow vector references strictly BEFORE releasing emit state on
  // partition EOF.
  cleanup_guard.Release();

  if (emit_page_idx_ >= emit_store_->page_count()) {
    ReportTelemetry();
    ResetEmitState();
  }
  return Status::Ok();
}

// =============================================================================
// Streaming Pipeline Entry Points (`Execute`, `Drain`, `CloneForWorker`)
// =============================================================================

Result<OperatorResult> PhysicalWindowOperator::Execute(const DataChunk& input,
                                                       DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalWindowOperator::Execute got null output");
  }

  // 1. If a completed partition is still draining pages, emit the next page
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

  // 2. Evaluate `partition_by_` keys on `input` (when partitioned), using an
  //    RAII guard so reusable `part_vecs_` always release shallow shared refs
  //    into `input` before `Execute()` returns.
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

  // 3. Stream rows from `input_resume_row_` into `active_store_`, triggering
  //    Pass 1 + first Pass 2 page immediately whenever `partition_by_` changes.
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
      uint64_t target_bytes = kDefaultUnlimitedPageTargetBytes;
      uint32_t max_rows = static_cast<uint32_t>(kStandardVectorSize);
      ComputePartitionPageLimits(&target_bytes, &max_rows);
      active_store_->BeginPartition(target_bytes, max_rows);

      has_active_partition_ = true;
      if (!partition_by_.empty()) {
        part_layout_.PackVectorTupleToBuffer(part_vecs_, r, &active_part_key_);
      }
    }

    if (Status st = active_store_->AppendRow(input, r); !st.ok()) {
      Close();
      return st;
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
  std::vector<std::unique_ptr<PhysicalExpr>> cloned_pby;
  cloned_pby.reserve(partition_by_.size());
  for (const auto& e : partition_by_) {
    cloned_pby.push_back(e ? e->Clone() : nullptr);
  }

  std::vector<PhysicalOrderByItem> cloned_ob;
  cloned_ob.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    cloned_ob.push_back(PhysicalOrderByItem{ob.expr ? ob.expr->Clone() : nullptr,
                                            ob.is_desc, ob.nulls_first});
  }

  std::vector<PhysicalWindowSpec> cloned_wins;
  cloned_wins.reserve(windows_.size());
  for (const PhysicalWindowSpec& w : windows_) {
    cloned_wins.push_back(w.Clone());
  }

  // Retains `exec_ctx_` (sharing `RootMemoryPool`, `SpillEngine`, and one
  // stage-level `SpillableStageGroup` across worker clones) and thread-safe
  // `telemetry_` / `plan_node_` for spill/peak memory accounting.
  auto cloned = std::make_unique<PhysicalWindowOperator>(
      std::move(cloned_pby), std::move(cloned_ob), std::move(cloned_wins),
      child_types_, output_types_, exec_ctx_, telemetry_, plan_node_);
  cloned->tracker_.AttachStageGroup(tracker_.EnsureStageGroup());
  return cloned;
}

}  // namespace rocksql
