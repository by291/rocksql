// =============================================================================
// graph_index/graph_index.cpp — Per-Index Native CSR/CSC Runtime & Row Decoder
// =============================================================================

#include "graph_index/graph_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/table_row_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "graph_index/graph_format.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {
namespace {

[[nodiscard]] GraphSchemaConfig MakeSchemaConfig(
    const GraphIndexSpec& spec) noexcept {
  return GraphSchemaConfig{
      .key_kind = spec.key_kind,
      .directed = spec.directed,
      .has_weights = spec.weight_col_id.has_value(),
      .has_labels = spec.label_col_id.has_value(),
  };
}

[[nodiscard]] Result<GraphNodeKey> ExtractNodeKey(const Value& val,
                                                  GraphNodeKeyKind kind) {
  switch (kind) {
    case GraphNodeKeyKind::INT64:
      if (val.Type().id == TypeId::INT4) {
        return GraphNodeKey::Int64(static_cast<int64_t>(val.GetInt4()));
      }
      if (val.Type().id == TypeId::INT8) {
        return GraphNodeKey::Int64(val.GetInt8());
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphEdgeRowDecoder: expected INT4/INT8 node key, "
                            "got {}",
                            val.Type().Name());

    case GraphNodeKeyKind::UUID:
      if (val.Type().id != TypeId::UUID) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "GraphEdgeRowDecoder: expected UUID node key, "
                              "got {}",
                              val.Type().Name());
      }
      return GraphNodeKey::Uuid(val.GetUuid());

    case GraphNodeKeyKind::TEXT:
      if (val.Type().id != TypeId::TEXT) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "GraphEdgeRowDecoder: expected TEXT node key, "
                              "got {}",
                              val.Type().Name());
      }
      return GraphNodeKey::Text(std::string(val.GetText()));
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "GraphEdgeRowDecoder: invalid GraphNodeKeyKind");
}

[[nodiscard]] Result<double> ExtractWeight(const Value& val) {
  if (val.IsNull()) {
    return 1.0;
  }

  double w = 1.0;
  switch (val.Type().id) {
    case TypeId::INT4:
      w = static_cast<double>(val.GetInt4());
      break;
    case TypeId::INT8:
      w = static_cast<double>(val.GetInt8());
      break;
    case TypeId::FLOAT8:
      w = val.GetFloat8();
      break;
    case TypeId::NUMERIC: {
      auto num_res =
          scalar_cast::NumericToFloat8(val.GetNumeric(), val.Type().scale);
      if (!num_res.ok()) {
        return num_res.status();
      }
      w = num_res.value();
      break;
    }
    default:
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphEdgeRowDecoder: unsupported weight column "
                            "type {}",
                            val.Type().Name());
  }

  // Normalize NaN weights to 1.0 so downstream shortest-path/analytics never
  // corrupt priority queues or accumulate NaN scores.
  if (std::isnan(w)) {
    return 1.0;
  }
  return w;
}

}  // namespace

// =============================================================================
// GraphEdgeRowDecoder
// =============================================================================

Result<GraphEdgeRowDecoder> GraphEdgeRowDecoder::Create(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    const GraphIndexSpec& spec) {
  if (index_entry.key_columns.size() != 2u) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "GraphEdgeRowDecoder: graph index \"{}\" must have 2 key columns",
        index_entry.index_name);
  }

  const uint32_t src_col_idx = index_entry.key_columns[0].col_idx;
  const uint32_t dst_col_idx = index_entry.key_columns[1].col_idx;
  if (src_col_idx >= table.columns.size() ||
      dst_col_idx >= table.columns.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "GraphEdgeRowDecoder: endpoint column index out of bounds on table "
        "\"{}\"",
        table.table_name);
  }

  std::optional<uint32_t> weight_col_idx;
  if (spec.weight_col_id.has_value()) {
    weight_col_idx = table.FindColumnIndexById(*spec.weight_col_id);
    if (!weight_col_idx.has_value()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "GraphEdgeRowDecoder: weight_col_id {} missing on table \"{}\"",
          *spec.weight_col_id, table.table_name);
    }
  }

  std::optional<uint32_t> label_col_idx;
  if (spec.label_col_id.has_value()) {
    label_col_idx = table.FindColumnIndexById(*spec.label_col_id);
    if (!label_col_idx.has_value()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "GraphEdgeRowDecoder: label_col_id {} missing on table \"{}\"",
          *spec.label_col_id, table.table_name);
    }
  }

  GraphEdgeRowDecoder dec;
  dec.schema_ = MakeSchemaConfig(spec);
  dec.full_schema_.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    dec.full_schema_.push_back(col.type);
  }

  // Deduplicate projected column indices while recording each logical field's
  // slot position within the decoded tuple.
  auto add_projected = [&](uint32_t col_idx) -> uint32_t {
    for (uint32_t i = 0; i < dec.projected_col_indices_.size(); ++i) {
      if (dec.projected_col_indices_[i] == col_idx) {
        return i;
      }
    }
    const auto slot = static_cast<uint32_t>(dec.projected_col_indices_.size());
    dec.projected_col_indices_.push_back(col_idx);
    return slot;
  };

  dec.src_slot_ = add_projected(src_col_idx);
  dec.dst_slot_ = add_projected(dst_col_idx);
  if (weight_col_idx.has_value()) {
    dec.weight_slot_ = add_projected(*weight_col_idx);
  }
  if (label_col_idx.has_value()) {
    dec.label_slot_ = add_projected(*label_col_idx);
  }

  return dec;
}

Result<std::optional<DecodedGraphEdge>> GraphEdgeRowDecoder::DecodeRow(
    const TableCatalogEntry& table, std::string_view raw_row_val,
    const ToastResolver* toast_resolver) const {
  auto row_res = DecodeTableRow(table, raw_row_val, full_schema_,
                                projected_col_indices_, toast_resolver);
  if (!row_res.ok()) {
    return row_res.status();
  }
  return DecodeProjectedValues(row_res.value());
}

Result<std::optional<DecodedGraphEdge>>
GraphEdgeRowDecoder::DecodeProjectedValues(std::span<const Value> cells) const {
  if (cells.size() < projected_col_indices_.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "GraphEdgeRowDecoder: projected cell count {} < expected {}",
        cells.size(), projected_col_indices_.size());
  }

  const Value& src_val = cells[src_slot_];
  const Value& dst_val = cells[dst_slot_];
  if (src_val.IsNull() || dst_val.IsNull()) {
    return std::optional<DecodedGraphEdge>{std::nullopt};
  }

  auto src_key = ExtractNodeKey(src_val, schema_.key_kind);
  if (!src_key.ok()) {
    return src_key.status();
  }
  auto dst_key = ExtractNodeKey(dst_val, schema_.key_kind);
  if (!dst_key.ok()) {
    return dst_key.status();
  }

  double weight = 1.0;
  if (weight_slot_.has_value()) {
    auto w_res = ExtractWeight(cells[*weight_slot_]);
    if (!w_res.ok()) {
      return w_res.status();
    }
    weight = w_res.value();
  }

  std::optional<std::string> label;
  if (label_slot_.has_value()) {
    const Value& l_val = cells[*label_slot_];
    if (!l_val.IsNull()) {
      if (l_val.Type().id != TypeId::TEXT) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "GraphEdgeRowDecoder: expected TEXT label column, got {}",
            l_val.Type().Name());
      }
      label = std::string(l_val.GetText());
    }
  }

  return DecodedGraphEdge{
      .src = std::move(src_key).value(),
      .dst = std::move(dst_key).value(),
      .weight = weight,
      .label = std::move(label),
  };
}

// =============================================================================
// GraphIndex
// =============================================================================

uint64_t GraphIndex::SteadyNowNs() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

GraphIndex::GraphIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    IndexCatalogEntry index_entry, GraphIndexSpec spec,
    GraphEdgeRowDecoder decoder, std::filesystem::path artifact_dir,
    RootMemoryPool* memory_pool,
    std::shared_ptr<const GraphSegment> initial_segment,
    uint64_t initial_durable_applied_ts, uint64_t initial_visible_ts,
    uint64_t initial_gen, uint64_t initial_segment_bytes,
    uint64_t initial_delta_bytes, ChangeStream::Subscription subscription,
    uint64_t initial_min_visible_snapshot_ts,
    std::optional<GraphDeltaStore> initial_delta, bool start_evicted,
    std::shared_ptr<ArtifactIoGate> io_gate, uint64_t initial_node_count,
    uint64_t initial_live_edge_count, uint64_t initial_deleted_edge_count)
    : table_id_(index_entry.table_id),
      index_id_(index_entry.index_id),
      artifact_id_(index_entry.sidecar_artifact_id),
      spec_(std::move(spec)),
      schema_(MakeSchemaConfig(spec_)),
      index_name_(std::move(index_entry.index_name)),
      artifact_dir_(std::move(artifact_dir)),
      memory_pool_(memory_pool),
      io_gate_(std::move(io_gate)),
      visible_ts_(std::max(initial_durable_applied_ts, initial_visible_ts)),
      durable_applied_ts_(initial_durable_applied_ts),
      active_gen_(initial_gen),
      min_visible_snapshot_ts_(initial_min_visible_snapshot_ts),
      tracked_bytes_(
          start_evicted ? 0u : (initial_segment_bytes + initial_delta_bytes)),
      table_(std::move(table)),
      decoder_(std::move(decoder)),
      segment_(start_evicted ? nullptr : std::move(initial_segment)),
      delta_(initial_delta.has_value()
                 ? std::move(*initial_delta)
                 : GraphDeltaStore(schema_, segment_.get())),
      tracked_segment_bytes_(start_evicted ? 0u : initial_segment_bytes),
      tracked_delta_bytes_(start_evicted ? 0u : initial_delta_bytes),
      last_node_count_(initial_node_count),
      last_live_edge_count_(initial_live_edge_count),
      last_deleted_edge_count_(initial_deleted_edge_count),
      sub_(std::move(subscription)) {
  residency_gate_.TouchLru(SteadyNowNs());

  if (start_evicted) {
    delta_.Clear(nullptr);
    // Initialize directly in `EVICTED` without inflating `evict_count_`.
    residency_gate_.InitializeEvicted();
  } else {
    if (segment_ != nullptr) {
      last_node_count_ = segment_->num_nodes();
      last_live_edge_count_ = segment_->live_edge_count();
      last_deleted_edge_count_ = segment_->deleted_edge_count();
    }
    PublishDeltaSnapshotsLocked();
  }
}

GraphIndex::~GraphIndex() noexcept {
  MarkDroppingAndClose();
}

void GraphIndex::PublishDeltaSnapshotsLocked() {
  if (delta_.Empty()) {
    published_delta_snap_.reset();
    published_tombstones_.reset();
  } else {
    published_delta_snap_ = delta_.BuildSnapshot();
    published_tombstones_ = delta_.BuildTombstoneSnapshot();
  }
  delta_dirty_ = false;
}

void GraphIndex::ReleaseTrackedBytesLocked(uint64_t bytes) noexcept {
  if (memory_pool_ != nullptr && bytes > 0) {
    memory_pool_->ReleaseGraphIndex(bytes);
  }
  tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                       std::memory_order_relaxed);
}

void GraphIndex::EvictSelfUnderLockLocked() noexcept {
  const uint64_t epoch = residency_gate_.current_epoch();
  if (!residency_gate_.TryMarkEvicted(epoch)) {
    return;
  }
  const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
  segment_.reset();
  delta_.Clear(nullptr);
  published_delta_snap_.reset();
  published_tombstones_.reset();
  delta_dirty_ = false;
  tracked_segment_bytes_ = 0;
  tracked_delta_bytes_ = 0;
  ReleaseTrackedBytesLocked(total);
}

void GraphIndex::NotifyWaiters() noexcept {
  { std::lock_guard<std::mutex> lk(wait_mu_); }
  wait_cv_.notify_all();
}

std::optional<GraphPinnedHandles> GraphIndex::PinHandles(
    uint64_t read_ts) const {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return std::nullopt;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      segment_ == nullptr ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return std::nullopt;
  }

  residency_gate_.TouchLru(SteadyNowNs());
  return GraphPinnedHandles{
      .base = segment_,
      .tombstones = published_tombstones_,
      .delta = published_delta_snap_,
  };
}

std::optional<GraphReadView> GraphIndex::PinReadView(
    uint64_t read_ts, std::shared_ptr<const GraphRyowOverlay> ryow) const {
  auto handles = PinHandles(read_ts);
  if (!handles.has_value()) {
    return std::nullopt;
  }

  return GraphReadView(std::move(handles->base), std::move(handles->tombstones),
                       std::move(handles->delta), std::move(ryow), read_ts);
}

Result<bool> GraphIndex::WaitForVisibleTs(
    uint64_t target_ts, uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  auto check_cancelled = [&]() -> Status {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }
    if (activity != nullptr) {
      return activity->CheckCancelled();
    }
    return Status::Ok();
  };

  if (Status st = check_cancelled(); !st.ok()) {
    return st;
  }

  auto check_ready = [&]() -> std::optional<bool> {
    if (dropping_.load(std::memory_order_acquire)) {
      return false;
    }
    const SidecarResidencyState st = residency_gate_.state();
    if (st == SidecarResidencyState::READY &&
        visible_ts_.load(std::memory_order_acquire) >= target_ts) {
      return true;
    }
    if (st != SidecarResidencyState::READY &&
        st != SidecarResidencyState::RELOADING) {
      return false;
    }
    return std::nullopt;
  };

  if (const auto immediate = check_ready(); immediate.has_value()) {
    return *immediate;
  }
  if (timeout_ms == 0) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  ScopedBlockingWait blocking_guard;

  std::unique_lock<std::mutex> lk(wait_mu_);
  for (;;) {
    // Poll cancellation strictly outside `wait_mu_` so user callbacks never
    // run under leaf mutexes.
    lk.unlock();
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }
    lk.lock();

    if (const auto done = check_ready(); done.has_value()) {
      return *done;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const auto slice = std::min(deadline, now + std::chrono::milliseconds(10));
    wait_cv_.wait_until(lk, slice);
  }
}

Status GraphIndex::ApplySingleEvent(const ChangeEvent& ev,
                                    const StorageAccess* storage) {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  if (ev.op == ChangeOp::TRUNCATE) {
    auto empty_seg_res = GraphSegmentBuilder(schema_).Build();
    if (!empty_seg_res.ok()) {
      return empty_seg_res.status();
    }
    auto empty_seg =
        std::make_shared<const GraphSegment>(std::move(empty_seg_res).value());
    const uint64_t new_seg_bytes = empty_seg->EstimatedMemoryBytes();

    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_ = std::move(empty_seg);
    delta_.Clear(segment_.get());
    published_delta_snap_.reset();
    published_tombstones_.reset();
    delta_dirty_ = false;
    last_node_count_ = 0;
    last_live_edge_count_ = 0;
    last_deleted_edge_count_ = 0;

    if (new_seg_bytes > old_total && memory_pool_ != nullptr) {
      if (!memory_pool_->ReserveGraphIndex(new_seg_bytes - old_total)) {
        EvictSelfUnderLockLocked();
        lk.unlock();
        NotifyWaiters();
        return Status::Ok();
      }
      tracked_segment_bytes_ = new_seg_bytes;
      tracked_delta_bytes_ = 0;
      tracked_bytes_.store(new_seg_bytes, std::memory_order_relaxed);
    } else {
      tracked_segment_bytes_ = new_seg_bytes;
      tracked_delta_bytes_ = 0;
      ReleaseTrackedBytesLocked(old_total - new_seg_bytes);
    }
    return Status::Ok();
  }

  if (ev.op == ChangeOp::DELETE) {
    bool evicted = false;
    {
      std::unique_lock<std::shared_mutex> lk(mu_);
      if (dropping_.load(std::memory_order_acquire) ||
          residency_gate_.state() != SidecarResidencyState::READY) {
        return Status::Ok();
      }
      if (Status st = delta_.ApplyDelete(ev.logical_pk, ev.commit_ts);
          !st.ok()) {
        return st;
      }
      delta_dirty_ = true;

      const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
      if (new_delta_bytes > tracked_delta_bytes_) {
        const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
        if (memory_pool_ == nullptr || memory_pool_->ReserveGraphIndex(diff)) {
          tracked_delta_bytes_ = new_delta_bytes;
          tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                               std::memory_order_relaxed);
        } else {
          EvictSelfUnderLockLocked();
          evicted = true;
        }
      }
    }
    if (evicted) {
      NotifyWaiters();
    }
    return Status::Ok();
  }

  // Decode the edge row strictly outside any exclusive lock.
  std::shared_ptr<const TableCatalogEntry> tbl;
  GraphEdgeRowDecoder dec_copy;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    tbl = table_;
    dec_copy = decoder_;
  }
  if (tbl == nullptr) {
    return Status::Ok();
  }

  std::optional<SnapshotToastResolver> snap_resolver;
  const ToastResolver* resolver_ptr = nullptr;
  if (storage != nullptr) {
    snap_resolver.emplace(storage,
                          std::max(ev.commit_ts, storage->FullHistoryTsLow()),
                          kOlapScanReadOptions);
    resolver_ptr = &(*snap_resolver);
  }
  auto decoded_res = dec_copy.DecodeRow(*tbl, ev.row_payload, resolver_ptr);
  if (!decoded_res.ok()) {
    return decoded_res.status();
  }

  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }

    if (!decoded_res.value().has_value()) {
      // Updated row has a NULL endpoint; delete any previously live edge for
      // `ev.logical_pk` so no zombie edge survives at `ev.commit_ts`.
      if (Status st = delta_.ApplyDelete(ev.logical_pk, ev.commit_ts);
          !st.ok()) {
        return st;
      }
    } else {
      const DecodedGraphEdge& edge = *decoded_res.value();
      std::optional<std::string_view> lbl_view;
      if (edge.label.has_value()) {
        lbl_view = std::string_view(*edge.label);
      }
      if (Status st =
              delta_.ApplyPut(ev.logical_pk, ev.commit_ts, edge.src.AsView(),
                              edge.dst.AsView(), edge.weight, lbl_view);
          !st.ok()) {
        return st;
      }
    }
    delta_dirty_ = true;

    const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
    if (new_delta_bytes > tracked_delta_bytes_) {
      const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
      if (memory_pool_ == nullptr || memory_pool_->ReserveGraphIndex(diff)) {
        tracked_delta_bytes_ = new_delta_bytes;
        tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                             std::memory_order_relaxed);
      } else {
        RSQL_LOG(OPS, WARN, "graph_index_evicted_on_delta_cap",
                 KV("index_id", index_id_), KV("artifact_id", artifact_id_),
                 KV("delta_bytes", new_delta_bytes));
        EvictSelfUnderLockLocked();
        evicted = true;
      }
    }
  }
  if (evicted) {
    NotifyWaiters();
  }
  return Status::Ok();
}

void GraphIndex::AdvanceVisibleTs(uint64_t ts) noexcept {
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    bool evicted_on_publish = false;
    if (!dropping_.load(std::memory_order_acquire) &&
        residency_gate_.state() == SidecarResidencyState::READY &&
        delta_dirty_) {
      PublishDeltaSnapshotsLocked();

      // Reconcile tracked delta bytes now that the immutable read snapshot is
      // cached inside `delta_`.
      const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
      if (new_delta_bytes > tracked_delta_bytes_) {
        const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
        if (memory_pool_ == nullptr || memory_pool_->ReserveGraphIndex(diff)) {
          tracked_delta_bytes_ = new_delta_bytes;
          tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                               std::memory_order_relaxed);
        } else {
          RSQL_LOG(OPS, WARN, "graph_index_evicted_on_publish_cap",
                   KV("index_id", index_id_), KV("artifact_id", artifact_id_),
                   KV("delta_bytes", new_delta_bytes));
          EvictSelfUnderLockLocked();
          evicted_on_publish = true;
        }
      } else if (new_delta_bytes < tracked_delta_bytes_) {
        const uint64_t diff = tracked_delta_bytes_ - new_delta_bytes;
        tracked_delta_bytes_ = new_delta_bytes;
        ReleaseTrackedBytesLocked(diff);
      }
    }

    // Do NOT advance `visible_ts_` if the index self-evicted (discarding the
    // uncheckpointed delta) or is no longer `READY`, so `rocksql_graph_indexes`
    // accurately reflects lag and cold reload replays the discarded tail.
    if (!evicted_on_publish && !dropping_.load(std::memory_order_acquire) &&
        residency_gate_.state() == SidecarResidencyState::READY) {
      uint64_t cur = visible_ts_.load(std::memory_order_acquire);
      while (cur < ts && !visible_ts_.compare_exchange_weak(
                             cur, ts, std::memory_order_release,
                             std::memory_order_relaxed)) {}
    }
  }
  NotifyWaiters();
}

void GraphIndex::AdvanceMinVisibleSnapshotTs(uint64_t ts) noexcept {
  uint64_t cur = min_visible_snapshot_ts_.load(std::memory_order_acquire);
  while (cur < ts &&
         !min_visible_snapshot_ts_.compare_exchange_weak(
             cur, ts, std::memory_order_release, std::memory_order_relaxed)) {}
}

void GraphIndex::ClearDeltaForReplay() noexcept {
  std::unique_lock<std::shared_mutex> lk(mu_);
  delta_.Clear(segment_.get());
  published_delta_snap_.reset();
  published_tombstones_.reset();
  delta_dirty_ = false;
  if (tracked_delta_bytes_ > 0) {
    const uint64_t old_delta = tracked_delta_bytes_;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(old_delta);
  }
}

bool GraphIndex::NeedsCompaction(size_t delta_merge_threshold,
                                 double delete_ratio_threshold) const {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (segment_ == nullptr) {
    return false;
  }
  if (delta_.MutationCount() + delta_.TombstoneCount() >=
      delta_merge_threshold) {
    return true;
  }

  const uint64_t total_edges = segment_->num_edges();
  if (total_edges > 0) {
    const uint64_t total_deleted =
        segment_->deleted_edge_count() + delta_.TombstoneCount();
    const double del_ratio =
        static_cast<double>(total_deleted) / static_cast<double>(total_edges);
    if (del_ratio >= delete_ratio_threshold) {
      return true;
    }
  }
  return false;
}

Status GraphIndex::CompactAndCheckpoint(uint64_t safe_gc_ts, bool force) {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  // Phase 1: Snapshot immutable base segment, tombstones, and delta versions up
  // to `compact_ts` under shared lock so concurrent readers never block on
  // compaction or disk I/O.
  std::shared_ptr<const GraphSegment> base_seg;
  std::shared_ptr<const GraphTombstoneMap> base_tombstones;
  std::unique_ptr<GraphDeltaStore> delta_copy;
  uint64_t compact_ts = 0;
  uint64_t old_gen = 0;
  uint64_t cur_min_visible = 0;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY ||
        segment_ == nullptr) {
      return Status::Ok();
    }
    compact_ts = visible_ts_.load(std::memory_order_acquire);
    const uint64_t cur_durable =
        durable_applied_ts_.load(std::memory_order_acquire);
    if (!force && delta_.Empty() && compact_ts <= cur_durable &&
        segment_->deleted_edge_count() == 0) {
      return Status::Ok();
    }

    base_seg = segment_;
    base_tombstones = published_tombstones_;
    old_gen = active_gen_.load(std::memory_order_acquire);
    cur_min_visible = min_visible_snapshot_ts_.load(std::memory_order_acquire);

    delta_copy = std::make_unique<GraphDeltaStore>(schema_, base_seg.get());
    for (const auto& [pk, chain] : delta_.chains()) {
      for (size_t i = 0; i < chain.size(); ++i) {
        const GraphDeltaVersion& ver = chain[i];
        if (ver.create_ts > compact_ts) {
          break;
        }
        std::optional<std::string_view> lbl;
        if (ver.label.has_value()) {
          lbl = std::string_view(*ver.label);
        }
        if (Status st =
                delta_copy->ApplyPut(pk, ver.create_ts, ver.src.AsView(),
                                     ver.dst.AsView(), ver.weight, lbl);
            !st.ok()) {
          return st;
        }
        const bool next_overwrites_at_delete =
            (i + 1 < chain.size() && chain[i + 1].create_ts == ver.delete_ts &&
             chain[i + 1].create_ts <= compact_ts);
        if (ver.delete_ts <= compact_ts && !next_overwrites_at_delete) {
          if (Status st = delta_copy->ApplyDelete(pk, ver.delete_ts);
              !st.ok()) {
            return st;
          }
        }
      }
    }
  }

  // Phase 2: Off-lock CSR/CSC compaction folding `base + tombstones + delta`.
  // Purging tombstones at `effective_gc_ts` means snapshots older than
  // `new_min_visible` may no longer read this segment and must fall back to an
  // ephemeral snapshot build; passing `new_min_visible` allows Format v2 to
  // elide `edge_create_ts_` whenever all surviving edges are `<= new_min_visible`.
  const uint64_t effective_gc_ts = std::min(safe_gc_ts, compact_ts);
  const uint64_t new_min_visible = std::max(cur_min_visible, effective_gc_ts);
  auto compacted_res =
      CompactGraphSegment(*base_seg, base_tombstones.get(), delta_copy.get(),
                          compact_ts, effective_gc_ts, new_min_visible);
  if (!compacted_res.ok()) {
    return compacted_res.status();
  }
  GraphSegment new_seg = std::move(compacted_res).value();

  // Phase 3: Durably persist `seg_<next_gen>.graph` + atomic `manifest.bin`
  // BEFORE swapping in memory or unlinking `seg_<old_gen>.graph`. Hold an
  // `ArtifactIoGate` write guard so concurrent `DROP` + `VACUUM` reclamation
  // can never race with disk writes and leave an orphan directory.
  ArtifactIoGate::ScopedWriteGuard io_guard;
  if (io_gate_ != nullptr) {
    io_guard = io_gate_->TryBeginWrite(artifact_id_);
    if (!io_guard || dropping_.load(std::memory_order_acquire)) {
      return Status::Ok();
    }
  }

  const uint64_t next_gen = old_gen + 1u;
  const auto new_seg_path =
      graph_format::SegmentFilePath(artifact_dir_, next_gen);
  if (Status st = graph_format::SaveSegmentToFile(new_seg_path, new_seg,
                                                  artifact_id_, compact_ts);
      !st.ok()) {
    return st;
  }

  GraphIndexManifest manifest;
  manifest.artifact_id = artifact_id_;
  manifest.active_gen = next_gen;
  manifest.applied_ts = compact_ts;
  manifest.durable_applied_ts = compact_ts;
  manifest.min_visible_snapshot_ts = new_min_visible;
  manifest.node_count = new_seg.num_nodes();
  manifest.live_edge_count = new_seg.live_edge_count();
  manifest.deleted_edge_count = new_seg.deleted_edge_count();
  manifest.schema = schema_;

  if (Status st = graph_format::SaveManifest(artifact_dir_, manifest);
      !st.ok()) {
    std::error_code ec;
    std::filesystem::remove(new_seg_path, ec);
    return st;
  }

  // Phase 4: Re-anchor & prune `delta_` at `compact_ts` BEFORE checking net
  // memory growth so compactions that shrink the combined footprint never
  // spuriously evict under a tight `GRAPH_INDEX` budget.
  const uint64_t new_seg_bytes = new_seg.EstimatedMemoryBytes();
  auto new_seg_ptr = std::make_shared<const GraphSegment>(std::move(new_seg));

  bool evicted_for_budget = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }

    delta_.PruneAtOrBelow(compact_ts, new_seg_ptr.get());
    PublishDeltaSnapshotsLocked();

    const uint64_t remaining_delta_bytes = delta_.EstimatedMemoryBytes();
    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    const uint64_t new_total = new_seg_bytes + remaining_delta_bytes;

    if (new_total > old_total && memory_pool_ != nullptr) {
      if (!memory_pool_->ReserveGraphIndex(new_total - old_total)) {
        evicted_for_budget = true;
      }
    } else if (new_total < old_total) {
      ReleaseTrackedBytesLocked(old_total - new_total);
    }

    durable_applied_ts_.store(compact_ts, std::memory_order_release);
    active_gen_.store(next_gen, std::memory_order_release);
    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible, std::memory_order_release,
               std::memory_order_relaxed)) {}

    last_node_count_ = new_seg_ptr->num_nodes();
    last_live_edge_count_ = new_seg_ptr->live_edge_count();
    last_deleted_edge_count_ = new_seg_ptr->deleted_edge_count();

    if (evicted_for_budget) {
      EvictSelfUnderLockLocked();
    } else {
      segment_ = std::move(new_seg_ptr);
      tracked_segment_bytes_ = new_seg_bytes;
      tracked_delta_bytes_ = remaining_delta_bytes;
      tracked_bytes_.store(new_total, std::memory_order_relaxed);
      compaction_count_.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  if (evicted_for_budget) {
    NotifyWaiters();
  }

  // Phase 5: Unlink superseded `seg_<old_gen>.graph` strictly after
  // `manifest.bin` is durably fsynced.
  if (old_gen > 0) {
    std::error_code ec;
    std::filesystem::remove(
        graph_format::SegmentFilePath(artifact_dir_, old_gen), ec);
  }
  return Status::Ok();
}

bool GraphIndex::TryEvictFromMemory(uint64_t expected_epoch) noexcept {
  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire)) {
      return false;
    }
    if (!residency_gate_.TryMarkEvicted(expected_epoch)) {
      return false;
    }

    const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_.reset();
    delta_.Clear(nullptr);
    published_delta_snap_.reset();
    published_tombstones_.reset();
    delta_dirty_ = false;
    tracked_segment_bytes_ = 0;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(total);
    evicted = true;
  }

  if (evicted) {
    NotifyWaiters();
  }
  return evicted;
}

void GraphIndex::MarkDroppingAndClose() noexcept {
  dropping_.store(true, std::memory_order_release);
  residency_gate_.MarkFailed("index dropped");

  // Strict lock ordering: `sync_mu_` -> `mu_`, matching
  // `InstallReloadedSegment` and `InstallResyncedSegment`.
  {
    std::lock_guard<std::mutex> slk(sync_mu_);
    sub_.Close();
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_.reset();
    delta_.Clear(nullptr);
    published_delta_snap_.reset();
    published_tombstones_.reset();
    delta_dirty_ = false;
    tracked_segment_bytes_ = 0;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(total);
  }
  NotifyWaiters();
}

bool GraphIndex::TryBeginReload(uint64_t* reload_epoch_out) noexcept {
  if (dropping_.load(std::memory_order_acquire)) {
    return false;
  }
  return residency_gate_.TryBeginReload(SteadyNowNs(), reload_epoch_out);
}

void GraphIndex::AbortReloadToEvicted(uint64_t reload_epoch,
                                      uint64_t backoff_ns,
                                      std::string err) noexcept {
  residency_gate_.AbortReloadToEvicted(reload_epoch, SteadyNowNs(), backoff_ns,
                                       std::move(err));
  NotifyWaiters();
}

bool GraphIndex::TryBeginResync(uint64_t* resync_epoch_out) noexcept {
  if (dropping_.load(std::memory_order_acquire)) {
    return false;
  }
  if (!residency_gate_.TryBeginResync(resync_epoch_out)) {
    return false;
  }
  NotifyWaiters();
  return true;
}

void GraphIndex::AbortResyncToEvicted(uint64_t resync_epoch) noexcept {
  // Caller holds `sync_mu_`, preserving lock ordering `sync_mu_ -> mu_`.
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    residency_gate_.AbortResyncToEvicted(resync_epoch);
    if (residency_gate_.state() == SidecarResidencyState::EVICTED) {
      sub_.Close();
      const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
      segment_.reset();
      delta_.Clear(nullptr);
      published_delta_snap_.reset();
      published_tombstones_.reset();
      delta_dirty_ = false;
      tracked_segment_bytes_ = 0;
      tracked_delta_bytes_ = 0;
      ReleaseTrackedBytesLocked(total);
    }
  }
  NotifyWaiters();
}

bool GraphIndex::InstallReloadedSegment(
    uint64_t reload_epoch, std::shared_ptr<const GraphSegment> new_segment,
    GraphDeltaStore new_delta, uint64_t new_durable_applied_ts,
    uint64_t new_visible_ts, uint64_t new_gen, uint64_t new_segment_bytes,
    uint64_t new_delta_bytes, ChangeStream::Subscription new_sub,
    uint64_t new_min_visible_snapshot_ts) {
  std::lock_guard<std::mutex> slk(sync_mu_);
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        !residency_gate_.CompleteReload(reload_epoch)) {
      new_sub.Close();
      const uint64_t total_new = new_segment_bytes + new_delta_bytes;
      if (memory_pool_ != nullptr && total_new > 0) {
        memory_pool_->ReleaseGraphIndex(total_new);
      }
      return false;
    }

    sub_.Close();
    sub_ = std::move(new_sub);

    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_ = std::move(new_segment);
    delta_ = std::move(new_delta);
    PublishDeltaSnapshotsLocked();

    if (segment_ != nullptr) {
      last_node_count_ = segment_->num_nodes();
      last_live_edge_count_ = segment_->live_edge_count();
      last_deleted_edge_count_ = segment_->deleted_edge_count();
    }

    tracked_segment_bytes_ = new_segment_bytes;
    tracked_delta_bytes_ = new_delta_bytes;
    ReleaseTrackedBytesLocked(old_total);

    const uint64_t eff_vis = std::max(new_durable_applied_ts, new_visible_ts);
    durable_applied_ts_.store(new_durable_applied_ts,
                              std::memory_order_release);
    visible_ts_.store(eff_vis, std::memory_order_release);
    active_gen_.store(new_gen, std::memory_order_release);

    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible_snapshot_ts &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible_snapshot_ts, std::memory_order_release,
               std::memory_order_relaxed)) {}

    residency_gate_.TouchLru(SteadyNowNs());
  }
  NotifyWaiters();
  return true;
}

bool GraphIndex::InstallResyncedSegment(
    uint64_t resync_epoch, std::shared_ptr<const GraphSegment> new_segment,
    uint64_t new_durable_applied_ts, uint64_t new_gen,
    uint64_t new_tracked_bytes, ChangeStream::Subscription new_sub,
    uint64_t new_min_visible_snapshot_ts) {
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        !residency_gate_.CompleteResync(resync_epoch)) {
      new_sub.Close();
      if (memory_pool_ != nullptr && new_tracked_bytes > 0) {
        memory_pool_->ReleaseGraphIndex(new_tracked_bytes);
      }
      return false;
    }

    sub_.Close();
    sub_ = std::move(new_sub);

    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_ = std::move(new_segment);
    delta_.Clear(segment_.get());
    published_delta_snap_.reset();
    published_tombstones_.reset();
    delta_dirty_ = false;

    if (segment_ != nullptr) {
      last_node_count_ = segment_->num_nodes();
      last_live_edge_count_ = segment_->live_edge_count();
      last_deleted_edge_count_ = segment_->deleted_edge_count();
    }

    tracked_segment_bytes_ = new_tracked_bytes;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(old_total);

    durable_applied_ts_.store(new_durable_applied_ts,
                              std::memory_order_release);
    visible_ts_.store(new_durable_applied_ts, std::memory_order_release);
    active_gen_.store(new_gen, std::memory_order_release);

    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible_snapshot_ts &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible_snapshot_ts, std::memory_order_release,
               std::memory_order_relaxed)) {}

    residency_gate_.TouchLru(SteadyNowNs());
  }
  NotifyWaiters();
  return true;
}

void GraphIndex::RefreshTable(std::shared_ptr<const TableCatalogEntry> table,
                              GraphEdgeRowDecoder new_decoder) {
  if (table == nullptr) {
    return;
  }
  std::unique_lock<std::shared_mutex> lk(mu_);
  // Enforce monotonic schema_version upgrades so a detached cold reload
  // running against an older table snapshot can never clobber a newer O(1)
  // `ALTER TABLE` schema back to an older version.
  if (table_ != nullptr && table->schema_version <= table_->schema_version) {
    return;
  }
  table_ = std::move(table);
  decoder_ = std::move(new_decoder);
}

GraphIndexTelemetryRow GraphIndex::GetTelemetryRow(
    uint64_t current_global_ts) const {
  GraphIndexTelemetryRow row;
  row.index_id = index_id_;
  row.index_name = index_name_;
  row.key_type = std::string(GraphNodeKeyKindName(spec_.key_kind));
  row.directed = spec_.directed;
  row.has_weights = spec_.weight_col_id.has_value();
  row.has_labels = spec_.label_col_id.has_value();

  // Sample residency state, timestamps, segment counts, and tracked bytes
  // together under `mu_` (strictly following lock order `mu_ ->
  // residency_gate_.mu_`) so concurrent eviction/reload never produces a torn
  // telemetry row.
  std::shared_lock<std::shared_mutex> lk(mu_);
  row.state =
      dropping_.load(std::memory_order_acquire)
          ? std::string("DROPPING")
          : std::string(SidecarResidencyStateName(residency_gate_.state()));
  row.segment_gen = active_gen_.load(std::memory_order_acquire);
  row.applied_ts = visible_ts_.load(std::memory_order_acquire);
  row.durable_applied_ts = durable_applied_ts_.load(std::memory_order_acquire);
  row.lag_ts = (current_global_ts > row.applied_ts)
                   ? (current_global_ts - row.applied_ts)
                   : 0u;
  row.evict_count = residency_gate_.evict_count();
  row.reload_count = residency_gate_.reload_count();
  row.last_error = residency_gate_.last_error();

  if (table_ != nullptr) {
    row.schema_name = table_->schema_name;
    row.table_name = table_->table_name;
  }
  if (segment_ != nullptr) {
    row.node_count = segment_->num_nodes();
    row.live_edge_count = segment_->live_edge_count();
    row.deleted_edge_count = segment_->deleted_edge_count();
  } else {
    row.node_count = last_node_count_;
    row.live_edge_count = last_live_edge_count_;
    row.deleted_edge_count = last_deleted_edge_count_;
  }
  row.delta_edge_count = delta_.MutationCount();
  row.resident_bytes = tracked_segment_bytes_ + tracked_delta_bytes_;
  return row;
}

}  // namespace rocksql
