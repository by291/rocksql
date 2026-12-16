// =============================================================================
// execution/graph_query_adapter.cpp — Statement-Scoped Graph Query Provider
// =============================================================================
//
// Implements `GraphQueryProvider` by unifying:
//   1. Shared `SidecarScanHelper` primitives (`PrepareSidecarScanPrefix`,
//      `TryCatchUpSidecar`, `ScanUncommittedTableRows`) — zero parallel MVCC /
//      SSI / RYOW plumbing.
//   2. Thread-safe statement-scoped pinned `GraphReadView` + `GraphRyowOverlay`
//      cache (`view_cache_`) so `LATERAL` GraphRAG queries (10–1,000 seed rows)
//      and parallel scalar scans pin the graph index strictly ONCE per
//      statement.
//   3. Exact runtime fallback contract (Design Spec §5.5):
//        - Historical `TRUNCATE` generation or `read_ts < min_visible_snapshot_ts`
//          -> transparent `BuildEphemeralSegmentAtSnapshot` (still layering
//          same-transaction RYOW!) reported as `fallback=ephemeral_mvcc`.
//        - Un-reloadable `EVICTED` index (exceeds `GRAPH_INDEX` sub-cap) ->
//          fail fast with `53200 OUT_OF_MEMORY` (never amplifies RAM).
//        - Catch-up timeout / `RESYNCING` -> fail fast with `57014`.
//        - Dropped / missing index -> fail fast with `42704 UNDEFINED_OBJECT`.
//   4. Memory-governed streaming `GraphTableFuncState` cursors with `path`
//      column pruning (`projected_columns`) and structured `FormatTelemetry()`
//      for `EXPLAIN (ANALYZE, BUFFERS)`.
// =============================================================================

#include "execution/graph_query_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <fmt/format.h>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/index_enums.hpp"
#include "common/base/sql_ident.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/sidecar_scan_helper.hpp"
#include "function/function_context.hpp"
#include "graph_index/graph_algorithms.hpp"
#include "graph_index/graph_delta_store.hpp"
#include "graph_index/graph_index.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "graph_index/graph_read_view.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Transparent `std::string_view` hasher for `name_to_index_id_` so statement-
// scoped scalar cache lookups incur zero temporary `std::string` allocations.
struct TransparentStringHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(sv);
  }
};

constexpr int32_t kDefaultScalarMaxHops = 16;
constexpr size_t kScalarCancelStride = 256u;

[[nodiscard]] bool IsCompatibleNodeKeyType(
    const LogicalType& type, GraphNodeKeyKind expected_kind) noexcept {
  switch (expected_kind) {
    case GraphNodeKeyKind::INT64:
      return type.id == TypeId::INT8 || type.id == TypeId::INT4;
    case GraphNodeKeyKind::UUID:
      return type.id == TypeId::UUID;
    case GraphNodeKeyKind::TEXT:
      return type.id == TypeId::TEXT;
  }
  return false;
}

[[nodiscard]] Status NodeKeyTypeMismatchError(GraphNodeKeyKind expected_kind) {
  switch (expected_kind) {
    case GraphNodeKeyKind::INT64:
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "expected integer node key for BIGINT graph index");
    case GraphNodeKeyKind::UUID:
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "expected UUID node key for UUID graph index");
    case GraphNodeKeyKind::TEXT:
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "expected TEXT node key for TEXT graph index");
  }
  return Status::Error(SqlState::INTERNAL_ERROR, "unknown GraphNodeKeyKind");
}

// Reads a non-NULL external node key directly from a `UnifiedVectorFormat`
// slot without `Value` boxing or `TEXT` string copies. Precondition: caller
// has verified `IsCompatibleNodeKeyType(uf.type, expected_kind)` and
// `uf.IsValid(phys)`.
[[nodiscard]] inline GraphNodeKeyView ReadNodeKeyViewFromUnified(
    const UnifiedVectorFormat& uf, size_t phys,
    GraphNodeKeyKind expected_kind) noexcept {
  switch (expected_kind) {
    case GraphNodeKeyKind::INT64:
      if (uf.type.id == TypeId::INT8) {
        return GraphNodeKeyView::Int64(uf.GetData<int64_t>()[phys]);
      }
      return GraphNodeKeyView::Int64(
          static_cast<int64_t>(uf.GetData<int32_t>()[phys]));
    case GraphNodeKeyKind::UUID:
      return GraphNodeKeyView::Uuid(uf.GetData<PgUuid>()[phys]);
    case GraphNodeKeyKind::TEXT:
      return GraphNodeKeyView::Text(uf.GetData<std::string_view>()[phys]);
  }
  return GraphNodeKeyView::Int64(0);
}

[[nodiscard]] Status ExtractDirectionFromUnified(std::string_view fn_name,
                                                 const UnifiedVectorFormat& uf,
                                                 size_t phys,
                                                 GraphDirection* out) {
  if (!uf.IsValid(phys) || uf.type.id != TypeId::TEXT || uf.data == nullptr) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: direction must be 'out', 'in', or 'both'",
                          fn_name);
  }
  const std::string_view raw = uf.GetData<std::string_view>()[phys];
  if (!ParseGraphDirection(raw, out)) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "{}: invalid graph direction \"{}\"; expected 'out', 'in', or 'both'",
        fn_name, raw);
  }
  return Status::Ok();
}

[[nodiscard]] std::optional<std::string_view> ExtractOptLabelFromUnified(
    const UnifiedVectorFormat& uf, size_t phys) noexcept {
  if (!uf.IsValid(phys) || uf.type.id != TypeId::TEXT || uf.data == nullptr) {
    return std::nullopt;
  }
  return uf.GetData<std::string_view>()[phys];
}

[[nodiscard]] Result<int32_t> ExtractMaxHopsFromUnified(
    std::string_view fn_name, const UnifiedVectorFormat& uf, size_t phys,
    uint32_t max_hops_limit) {
  if (!uf.IsValid(phys) || uf.data == nullptr) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops must not be NULL", fn_name);
  }
  int64_t raw = 0;
  if (uf.type.id == TypeId::INT4) {
    raw = static_cast<int64_t>(uf.GetData<int32_t>()[phys]);
  } else if (uf.type.id == TypeId::INT8) {
    raw = uf.GetData<int64_t>()[phys];
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops must be an integer", fn_name);
  }
  if (raw < 0 ||
      raw > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops {} is out of range", fn_name, raw);
  }
  if (static_cast<uint64_t>(raw) > static_cast<uint64_t>(max_hops_limit)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops {} out of allowed range [0, {}]",
                          fn_name, raw, max_hops_limit);
  }
  return static_cast<int32_t>(raw);
}

// Formats structured operator telemetry surfaced by `PhysicalTableFuncSource`
// into `EXPLAIN (ANALYZE, BUFFERS)` (`OperatorTelemetry::custom_note`).
[[nodiscard]] std::string FormatGraphTelemetryNote(
    std::string_view index_name, bool used_ephemeral_fallback,
    const GraphTraversalCounters& c, uint64_t ephemeral_peak_bytes = 0) {
  std::string out;
  if (used_ephemeral_fallback) {
    out = fmt::format(
        "index={}, fallback=ephemeral_mvcc, visited_nodes={}, "
        "expanded_edges={}, csr_hits={}, delta_hits={}, ryow_edges={}",
        index_name, c.visited_nodes, c.expanded_edges, c.csr_hits, c.delta_hits,
        c.ryow_edges);
  } else {
    out = fmt::format(
        "index={}, visited_nodes={}, expanded_edges={}, csr_hits={}, "
        "delta_hits={}, ryow_edges={}",
        index_name, c.visited_nodes, c.expanded_edges, c.csr_hits, c.delta_hits,
        c.ryow_edges);
  }
  if (ephemeral_peak_bytes > 0u) {
    fmt::format_to(std::back_inserter(out), ", ephemeral_bytes={}",
                   ephemeral_peak_bytes);
  }
  if (c.parallel_workers > 1u) {
    fmt::format_to(std::back_inserter(out), ", workers={}", c.parallel_workers);
  }
  return out;
}

// Writes `n` non-NULL external node keys directly into `col`'s flat typed
// storage (zero `Value` boxing, zero `TEXT` `std::string` temporaries).
// Precondition: `chunk->Reset()` was called so `col` is uniquely owned `FLAT`
// and all-valid with capacity >= `n`.
template <typename RowT, typename KeyAccessor>
void WriteNodeKeyColumn(Vector* col, GraphNodeKeyKind kind, const RowT* rows,
                        size_t n, KeyAccessor&& get_key) {
  switch (kind) {
    case GraphNodeKeyKind::INT64: {
      int64_t* dst = col->GetData<int64_t>();
      for (size_t i = 0; i < n; ++i) {
        dst[i] = get_key(rows[i]).as_int64();
      }
      return;
    }
    case GraphNodeKeyKind::UUID: {
      PgUuid* dst = col->GetData<PgUuid>();
      for (size_t i = 0; i < n; ++i) {
        dst[i] = get_key(rows[i]).as_uuid();
      }
      return;
    }
    case GraphNodeKeyKind::TEXT: {
      auto* dst = col->GetData<std::string_view>();
      StringHeap& heap = col->GetStringHeapMutable();
      for (size_t i = 0; i < n; ++i) {
        dst[i] = heap.AddString(get_key(rows[i]).as_text());
      }
      return;
    }
  }
}

// Writes `n` nullable external node keys directly into `col`'s flat typed
// storage and `ValidityMask`.
template <typename RowT, typename OptKeyAccessor>
void WriteOptNodeKeyColumn(Vector* col, GraphNodeKeyKind kind, const RowT* rows,
                           size_t n, OptKeyAccessor&& get_opt_key) {
  ValidityMask& val = col->validity();
  switch (kind) {
    case GraphNodeKeyKind::INT64: {
      int64_t* dst = col->GetData<int64_t>();
      for (size_t i = 0; i < n; ++i) {
        const auto& opt = get_opt_key(rows[i]);
        if (opt.has_value()) {
          dst[i] = opt->as_int64();
        } else {
          val.SetInvalid(i);
        }
      }
      return;
    }
    case GraphNodeKeyKind::UUID: {
      PgUuid* dst = col->GetData<PgUuid>();
      for (size_t i = 0; i < n; ++i) {
        const auto& opt = get_opt_key(rows[i]);
        if (opt.has_value()) {
          dst[i] = opt->as_uuid();
        } else {
          val.SetInvalid(i);
        }
      }
      return;
    }
    case GraphNodeKeyKind::TEXT: {
      auto* dst = col->GetData<std::string_view>();
      StringHeap& heap = col->GetStringHeapMutable();
      for (size_t i = 0; i < n; ++i) {
        const auto& opt = get_opt_key(rows[i]);
        if (opt.has_value()) {
          dst[i] = heap.AddString(opt->as_text());
        } else {
          val.SetInvalid(i);
        }
      }
      return;
    }
  }
}

// Writes `n` nullable `TEXT` strings directly into `col`'s `StringHeap` +
// `std::string_view` flat array and `ValidityMask`.
template <typename RowT, typename OptTextAccessor>
void WriteOptTextColumn(Vector* col, const RowT* rows, size_t n,
                        OptTextAccessor&& get_opt_text) {
  auto* dst = col->GetData<std::string_view>();
  StringHeap& heap = col->GetStringHeapMutable();
  ValidityMask& val = col->validity();
  for (size_t i = 0; i < n; ++i) {
    const auto& opt = get_opt_text(rows[i]);
    if (opt.has_value()) {
      dst[i] = heap.AddString(*opt);
    } else {
      val.SetInvalid(i);
    }
  }
}

// One immutable pinned graph snapshot cached per `index_id` for the duration
// of a single statement execution.
struct PinnedGraphEntry {
  uint32_t index_id = 0;
  uint64_t artifact_id = 0;
  std::string index_name;
  GraphSchemaConfig schema{};
  bool used_ephemeral_fallback = false;

  // Per-index ephemeral memory footprint (ephemeral MVCC `GraphSegment` bytes
  // plus same-transaction `GraphRyowOverlay` reservation) surfaced in
  // `FormatTelemetry()` without cross-index statement-wide bleed.
  uint64_t ephemeral_bytes = 0;

  // Holds the `OperatorMemoryPool` reservation for `ryow_overlay` when present
  // (ephemeral `GraphSegment` reservations are held inside the aliasing
  // `std::shared_ptr<const GraphSegment>` returned by
  // `BuildEphemeralSegmentAtSnapshot`).
  TrackedReservation ryow_reservation;

  // Immutable lock-free read view pinning `(base, tombstones, delta, ryow)`.
  std::shared_ptr<const GraphReadView> view;
};

// -----------------------------------------------------------------------------
// Streaming `GraphTableFuncState` Cursors
// -----------------------------------------------------------------------------

// Empty 0-row cursor returned cleanly when a TVF receives a SQL `NULL` node
// endpoint (preserving exact per-index telemetry without invoking traversal).
class EmptyGraphCursor final : public GraphTableFuncState {
 public:
  EmptyGraphCursor(std::string index_name, bool used_ephemeral_fallback,
                   uint64_t ephemeral_bytes)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (chunk != nullptr) {
      chunk->Reset();
    }
    return false;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    GraphTraversalCounters{}, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
};

class GraphNeighborsCursor final : public GraphTableFuncState {
 public:
  GraphNeighborsCursor(std::string index_name, bool used_ephemeral_fallback,
                       uint64_t ephemeral_bytes, GraphNodeKeyKind key_kind,
                       std::vector<GraphNeighborRow> rows,
                       GraphTraversalCounters counters,
                       const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphNeighborRow* batch = rows_.data() + cursor_;

    WriteNodeKeyColumn(
        &chunk->data(0), key_kind_, batch, n,
        [](const GraphNeighborRow& r) noexcept { return r.node_id.AsView(); });
    WriteOptTextColumn(&chunk->data(1), batch, n,
                       [](const GraphNeighborRow& r) noexcept -> const auto& {
                         return r.label;
                       });

    double* w_dst = chunk->data(2).GetData<double>();
    for (size_t i = 0; i < n; ++i) {
      w_dst[i] = batch[i].weight;
    }

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  std::vector<GraphNeighborRow> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

class GraphBfsCursor final : public GraphTableFuncState {
 public:
  GraphBfsCursor(std::string index_name, bool used_ephemeral_fallback,
                 uint64_t ephemeral_bytes, GraphNodeKeyKind key_kind,
                 bool emit_path, std::vector<GraphBfsRow> rows,
                 GraphTraversalCounters counters,
                 const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        emit_path_(emit_path),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphBfsRow* batch = rows_.data() + cursor_;

    WriteNodeKeyColumn(
        &chunk->data(0), key_kind_, batch, n,
        [](const GraphBfsRow& r) noexcept { return r.node_id.AsView(); });

    int32_t* hop_dst = chunk->data(1).GetData<int32_t>();
    double* weight_dst = chunk->data(4).GetData<double>();
    for (size_t i = 0; i < n; ++i) {
      hop_dst[i] = batch[i].hop;
      weight_dst[i] = batch[i].path_weight;
    }

    WriteOptNodeKeyColumn(&chunk->data(2), key_kind_, batch, n,
                          [](const GraphBfsRow& r) noexcept -> const auto& {
                            return r.parent_id;
                          });

    Vector& c_path = chunk->data(3);
    if (emit_path_) {
      std::vector<Value> elems;
      for (size_t i = 0; i < n; ++i) {
        elems.clear();
        elems.reserve(batch[i].path.size());
        for (const GraphNodeKey& k : batch[i].path) {
          elems.push_back(GraphNodeKeyToSqlValue(k.AsView()));
        }
        c_path.SetArray(i, elems);
      }
    } else {
      ValidityMask& path_val = c_path.validity();
      for (size_t i = 0; i < n; ++i) {
        path_val.SetInvalid(i);
      }
    }

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  bool emit_path_ = true;
  std::vector<GraphBfsRow> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

class GraphShortestPathCursor final : public GraphTableFuncState {
 public:
  GraphShortestPathCursor(std::string index_name, bool used_ephemeral_fallback,
                          uint64_t ephemeral_bytes, GraphNodeKeyKind key_kind,
                          std::vector<GraphPathStepRow> rows,
                          GraphTraversalCounters counters,
                          const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphPathStepRow* batch = rows_.data() + cursor_;

    int32_t* step_dst = chunk->data(0).GetData<int32_t>();
    double* w_dst = chunk->data(3).GetData<double>();
    for (size_t i = 0; i < n; ++i) {
      step_dst[i] = batch[i].step;
      w_dst[i] = batch[i].weight;
    }

    WriteNodeKeyColumn(
        &chunk->data(1), key_kind_, batch, n,
        [](const GraphPathStepRow& r) noexcept { return r.node_id.AsView(); });
    WriteOptTextColumn(&chunk->data(2), batch, n,
                       [](const GraphPathStepRow& r) noexcept -> const auto& {
                         return r.label;
                       });

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  std::vector<GraphPathStepRow> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

class GraphDijkstraCursor final : public GraphTableFuncState {
 public:
  GraphDijkstraCursor(std::string index_name, bool used_ephemeral_fallback,
                      uint64_t ephemeral_bytes, GraphNodeKeyKind key_kind,
                      std::vector<GraphDijkstraStepRow> rows,
                      GraphTraversalCounters counters,
                      const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphDijkstraStepRow* batch = rows_.data() + cursor_;

    int32_t* step_dst = chunk->data(0).GetData<int32_t>();
    double* ew_dst = chunk->data(3).GetData<double>();
    double* cw_dst = chunk->data(4).GetData<double>();
    for (size_t i = 0; i < n; ++i) {
      step_dst[i] = batch[i].step;
      ew_dst[i] = batch[i].edge_weight;
      cw_dst[i] = batch[i].cum_weight;
    }

    WriteNodeKeyColumn(&chunk->data(1), key_kind_, batch, n,
                       [](const GraphDijkstraStepRow& r) noexcept {
                         return r.node_id.AsView();
                       });
    WriteOptTextColumn(
        &chunk->data(2), batch, n,
        [](const GraphDijkstraStepRow& r) noexcept -> const auto& {
          return r.label;
        });

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  std::vector<GraphDijkstraStepRow> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

// Streaming cursor for `graph_pagerank` emitting `(node_id <NodeT>, score
// FLOAT8)` in `kStandardVectorSize`-row batches.
class GraphPageRankCursor final : public GraphTableFuncState {
 public:
  GraphPageRankCursor(std::string index_name, bool used_ephemeral_fallback,
                      uint64_t ephemeral_bytes, GraphNodeKeyKind key_kind,
                      std::vector<GraphPageRankRow> rows,
                      GraphTraversalCounters counters,
                      const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphPageRankRow* batch = rows_.data() + cursor_;

    WriteNodeKeyColumn(
        &chunk->data(0), key_kind_, batch, n,
        [](const GraphPageRankRow& r) noexcept { return r.node_id.AsView(); });

    double* score_dst = chunk->data(1).GetData<double>();
    for (size_t i = 0; i < n; ++i) {
      score_dst[i] = batch[i].score;
    }

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  std::vector<GraphPageRankRow> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

// Streaming cursor for `graph_wcc` emitting `(node_id <NodeT>, component_id
// <NodeT>)` in `kStandardVectorSize`-row batches.
class GraphWccCursor final : public GraphTableFuncState {
 public:
  GraphWccCursor(std::string index_name, bool used_ephemeral_fallback,
                 uint64_t ephemeral_bytes, GraphNodeKeyKind key_kind,
                 std::vector<GraphWccRow> rows, GraphTraversalCounters counters,
                 const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphWccRow* batch = rows_.data() + cursor_;

    WriteNodeKeyColumn(
        &chunk->data(0), key_kind_, batch, n,
        [](const GraphWccRow& r) noexcept { return r.node_id.AsView(); });
    WriteNodeKeyColumn(
        &chunk->data(1), key_kind_, batch, n,
        [](const GraphWccRow& r) noexcept { return r.component_id.AsView(); });

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  std::vector<GraphWccRow> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

// Streaming cursor for `graph_common_neighbors` emitting `(node_id <NodeT>)`
// in deterministic ascending order.
class GraphCommonNeighborsCursor final : public GraphTableFuncState {
 public:
  GraphCommonNeighborsCursor(std::string index_name,
                             bool used_ephemeral_fallback,
                             uint64_t ephemeral_bytes,
                             GraphNodeKeyKind key_kind,
                             std::vector<GraphNodeKey> rows,
                             GraphTraversalCounters counters,
                             const SessionActivity* activity)
      : index_name_(std::move(index_name)),
        used_ephemeral_fallback_(used_ephemeral_fallback),
        ephemeral_bytes_(ephemeral_bytes),
        key_kind_(key_kind),
        rows_(std::move(rows)),
        counters_(counters),
        activity_(activity) {}

  [[nodiscard]] Result<bool> NextChunk(DataChunk* chunk) override {
    if (activity_ != nullptr) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cursor_ >= rows_.size()) {
      return false;
    }
    if (chunk == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph TVF cursor NextChunk called with null chunk");
    }

    chunk->Reset();
    const size_t n = std::min(kStandardVectorSize, rows_.size() - cursor_);
    const GraphNodeKey* batch = rows_.data() + cursor_;

    WriteNodeKeyColumn(
        &chunk->data(0), key_kind_, batch, n,
        [](const GraphNodeKey& k) noexcept { return k.AsView(); });

    chunk->SetCardinality(n);
    cursor_ += n;
    return true;
  }

  [[nodiscard]] std::string FormatTelemetry() const override {
    return FormatGraphTelemetryNote(index_name_, used_ephemeral_fallback_,
                                    counters_, ephemeral_bytes_);
  }

 private:
  std::string index_name_;
  bool used_ephemeral_fallback_ = false;
  uint64_t ephemeral_bytes_ = 0;
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  std::vector<GraphNodeKey> rows_;
  GraphTraversalCounters counters_{};
  const SessionActivity* activity_ = nullptr;
  size_t cursor_ = 0;
};

// -----------------------------------------------------------------------------
// Statement-Scoped `ExecGraphQueryAdapter`
// -----------------------------------------------------------------------------

class ExecGraphQueryAdapter final : public GraphQueryProvider {
 public:
  explicit ExecGraphQueryAdapter(const ExecContext& exec_ctx)
      : mgr_(exec_ctx.services.graph_index_manager),
        catalog_(exec_ctx.services.catalog),
        memory_pool_(exec_ctx.services.memory_pool),
        scheduler_(exec_ctx.services.scheduler),
        activity_(exec_ctx.services.activity),
        txn_(exec_ctx.config.txn),
        search_path_(exec_ctx.config.search_path),
        query_memory_pool_(exec_ctx.state.query_memory_pool),
        workload_budget_(exec_ctx.state.workload_budget),
        work_mem_bytes_(exec_ctx.config.work_mem_bytes),
        max_parallel_workers_(exec_ctx.config.max_parallel_workers),
        sync_wait_timeout_ms_(exec_ctx.config.graph_sync_wait_timeout_ms),
        graph_max_hops_(exec_ctx.config.graph_max_hops),
        graph_max_visited_nodes_(exec_ctx.config.graph_max_visited_nodes),
        ephemeral_pool_(MakeOperatorPool(&exec_ctx, work_mem_bytes_,
                                         /*is_spillable=*/false)) {}

  ~ExecGraphQueryAdapter() override {
    // Release every cached ephemeral `GraphSegment` / `GraphRyowOverlay`
    // reservation strictly BEFORE `ephemeral_pool_` is destroyed.
    std::lock_guard<std::mutex> lk(cache_mu_);
    view_cache_.clear();
    name_to_index_id_.clear();
  }

  // --- Table-Valued Traversal Openers ----------------------------------------

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>> OpenNeighbors(
      const GraphTableFuncBindData& bind, const Value& node_id,
      GraphDirection dir, std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (node_id.IsNull()) {
      return std::make_unique<EmptyGraphCursor>(pinned->index_name,
                                                pinned->used_ephemeral_fallback,
                                                pinned->ephemeral_bytes);
    }

    auto key_res = GraphNodeKeyFromSqlValue(node_id, pinned->schema.key_kind);
    if (!key_res.ok()) {
      return key_res.status();
    }

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &fallback_pool, /*materialize_path=*/true, &counters);

    auto rows_res = GraphNeighbors(*pinned->view, key_res.value().AsView(), dir,
                                   label, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphNeighborsCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>> OpenBfs(
      const GraphTableFuncBindData& bind, const Value& start_id,
      int32_t max_hops, GraphDirection dir,
      std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (max_hops < 0 || static_cast<uint32_t>(max_hops) > graph_max_hops_) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "graph_bfs: max_hops {} out of allowed range [0, {}]", max_hops,
          graph_max_hops_);
    }
    if (start_id.IsNull()) {
      return std::make_unique<EmptyGraphCursor>(pinned->index_name,
                                                pinned->used_ephemeral_fallback,
                                                pinned->ephemeral_bytes);
    }

    auto key_res = GraphNodeKeyFromSqlValue(start_id, pinned->schema.key_kind);
    if (!key_res.ok()) {
      return key_res.status();
    }

    // Honor `PhysicalTableFuncNode::projected_columns`: skip constructing
    // per-row `path <NodeT>[]` arrays when column 3 (`path`) is not selected.
    const bool materialize_path = ctx.projected_columns.empty() ||
                                  ctx.projected_columns.size() < 4u ||
                                  ctx.projected_columns[3] != 0u;

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx =
        MakeGraphExecContext(ctx, &fallback_pool, materialize_path, &counters);

    auto rows_res = GraphBfs(*pinned->view, key_res.value().AsView(), max_hops,
                             dir, label, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphBfsCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind, materialize_path,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>> OpenShortestPath(
      const GraphTableFuncBindData& bind, const Value& src_id,
      const Value& dst_id, int32_t max_hops, GraphDirection dir,
      std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (max_hops < 0 || static_cast<uint32_t>(max_hops) > graph_max_hops_) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "graph_shortest_path: max_hops {} out of allowed range [0, {}]",
          max_hops, graph_max_hops_);
    }
    if (src_id.IsNull() || dst_id.IsNull()) {
      return std::make_unique<EmptyGraphCursor>(pinned->index_name,
                                                pinned->used_ephemeral_fallback,
                                                pinned->ephemeral_bytes);
    }

    auto src_key = GraphNodeKeyFromSqlValue(src_id, pinned->schema.key_kind);
    if (!src_key.ok()) {
      return src_key.status();
    }
    auto dst_key = GraphNodeKeyFromSqlValue(dst_id, pinned->schema.key_kind);
    if (!dst_key.ok()) {
      return dst_key.status();
    }

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &fallback_pool, /*materialize_path=*/true, &counters);

    auto rows_res =
        GraphShortestPath(*pinned->view, src_key.value().AsView(),
                          dst_key.value().AsView(), max_hops, dir, label, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphShortestPathCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>> OpenDijkstra(
      const GraphTableFuncBindData& bind, const Value& src_id,
      const Value& dst_id, std::optional<double> max_weight, GraphDirection dir,
      std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (src_id.IsNull() || dst_id.IsNull()) {
      return std::make_unique<EmptyGraphCursor>(pinned->index_name,
                                                pinned->used_ephemeral_fallback,
                                                pinned->ephemeral_bytes);
    }

    auto src_key = GraphNodeKeyFromSqlValue(src_id, pinned->schema.key_kind);
    if (!src_key.ok()) {
      return src_key.status();
    }
    auto dst_key = GraphNodeKeyFromSqlValue(dst_id, pinned->schema.key_kind);
    if (!dst_key.ok()) {
      return dst_key.status();
    }

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &fallback_pool, /*materialize_path=*/true, &counters);

    auto rows_res =
        GraphDijkstra(*pinned->view, src_key.value().AsView(),
                      dst_key.value().AsView(), max_weight, dir, label, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphDijkstraCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  // --- Table-Valued Analytics Cursors ----------------------------------------

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>> OpenPageRank(
      const GraphTableFuncBindData& bind, double damping, int32_t max_iters,
      double tolerance, bool weighted, const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &fallback_pool, /*materialize_path=*/false, &counters);

    auto rows_res = GraphPageRank(*pinned->view, damping, max_iters, tolerance,
                                  weighted, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphPageRankCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>> OpenWcc(
      const GraphTableFuncBindData& bind, const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &fallback_pool, /*materialize_path=*/false, &counters);

    auto rows_res = GraphWcc(*pinned->view, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphWccCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  [[nodiscard]] Result<std::unique_ptr<GraphTableFuncState>>
  OpenCommonNeighbors(const GraphTableFuncBindData& bind, const Value& node_a,
                      const Value& node_b, GraphDirection dir,
                      std::optional<std::string_view> label,
                      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryById(bind.table_id, bind.index_id,
                                            bind.index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (node_a.IsNull() || node_b.IsNull()) {
      return std::make_unique<EmptyGraphCursor>(pinned->index_name,
                                                pinned->used_ephemeral_fallback,
                                                pinned->ephemeral_bytes);
    }

    auto key_a = GraphNodeKeyFromSqlValue(node_a, pinned->schema.key_kind);
    if (!key_a.ok()) {
      return key_a.status();
    }
    auto key_b = GraphNodeKeyFromSqlValue(node_b, pinned->schema.key_kind);
    if (!key_b.ok()) {
      return key_b.status();
    }

    OperatorMemoryPool fallback_pool = MakeScopedOperatorPool();
    GraphTraversalCounters counters{};
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &fallback_pool, /*materialize_path=*/false, &counters);

    auto rows_res =
        GraphCommonNeighbors(*pinned->view, key_a.value().AsView(),
                             key_b.value().AsView(), dir, label, gctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    return std::make_unique<GraphCommonNeighborsCursor>(
        pinned->index_name, pinned->used_ephemeral_fallback,
        pinned->ephemeral_bytes, pinned->schema.key_kind,
        std::move(rows_res).value(), counters, EffectiveActivity(ctx));
  }

  // --- Scalar Traversal & Analytics Evaluators -------------------------------

  [[nodiscard]] Result<std::optional<int64_t>> EvalDegree(
      std::string_view raw_index_name, const Value& node_id, GraphDirection dir,
      std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryByName(raw_index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (node_id.IsNull()) {
      return std::optional<int64_t>{std::nullopt};
    }

    auto key_res = GraphNodeKeyFromSqlValue(node_id, pinned->schema.key_kind);
    if (!key_res.ok()) {
      return key_res.status();
    }

    OperatorMemoryPool scalar_pool = MakeScopedOperatorPool();
    GraphExecContext gctx =
        MakeGraphExecContext(ctx, &scalar_pool, /*materialize_path=*/false,
                             /*counters=*/nullptr);

    auto deg =
        GraphDegree(*pinned->view, key_res.value().AsView(), dir, label, gctx);
    if (!deg.ok()) {
      return deg.status();
    }
    return std::optional<int64_t>{deg.value()};
  }

  [[nodiscard]] Result<std::optional<bool>> EvalReachable(
      std::string_view raw_index_name, const Value& src_id, const Value& dst_id,
      int32_t max_hops, GraphDirection dir,
      std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryByName(raw_index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (max_hops < 0 || static_cast<uint32_t>(max_hops) > graph_max_hops_) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "graph_reachable: max_hops {} out of allowed range [0, {}]", max_hops,
          graph_max_hops_);
    }
    if (src_id.IsNull() || dst_id.IsNull()) {
      return std::optional<bool>{std::nullopt};
    }

    auto src_key = GraphNodeKeyFromSqlValue(src_id, pinned->schema.key_kind);
    if (!src_key.ok()) {
      return src_key.status();
    }
    auto dst_key = GraphNodeKeyFromSqlValue(dst_id, pinned->schema.key_kind);
    if (!dst_key.ok()) {
      return dst_key.status();
    }

    OperatorMemoryPool scalar_pool = MakeScopedOperatorPool();
    GraphExecContext gctx =
        MakeGraphExecContext(ctx, &scalar_pool, /*materialize_path=*/false,
                             /*counters=*/nullptr);

    auto reach =
        GraphReachable(*pinned->view, src_key.value().AsView(),
                       dst_key.value().AsView(), max_hops, dir, label, gctx);
    if (!reach.ok()) {
      return reach.status();
    }
    return std::optional<bool>{reach.value()};
  }

  [[nodiscard]] Result<std::optional<double>> EvalJaccard(
      std::string_view raw_index_name, const Value& node_a, const Value& node_b,
      GraphDirection dir, std::optional<std::string_view> label,
      const FunctionContext& ctx) override {
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryByName(raw_index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema, label);
        !st.ok()) {
      return st;
    }
    if (node_a.IsNull() || node_b.IsNull()) {
      return std::optional<double>{std::nullopt};
    }

    auto key_a = GraphNodeKeyFromSqlValue(node_a, pinned->schema.key_kind);
    if (!key_a.ok()) {
      return key_a.status();
    }
    auto key_b = GraphNodeKeyFromSqlValue(node_b, pinned->schema.key_kind);
    if (!key_b.ok()) {
      return key_b.status();
    }

    OperatorMemoryPool scalar_pool = MakeScopedOperatorPool();
    GraphExecContext gctx = MakeGraphExecContext(
        ctx, &scalar_pool, /*materialize_path=*/false, /*counters=*/nullptr);

    auto score = GraphJaccard(*pinned->view, key_a.value().AsView(),
                              key_b.value().AsView(), dir, label, gctx);
    if (!score.ok()) {
      return score.status();
    }
    return std::optional<double>{score.value()};
  }

  // --- Vectorized Chunk Scalar Evaluators ------------------------------------

  [[nodiscard]] Status EvalDegreeChunk(std::string_view raw_index_name,
                                       const Vector& node_ids,
                                       const Vector* dir_vec,
                                       const Vector* label_vec, size_t count,
                                       Vector* out,
                                       const FunctionContext& ctx) override {
    if (out == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph_degree: null output vector");
    }
    if (count == 0u) {
      out->Reset(0);
      return Status::Ok();
    }
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    // Pin the graph index strictly ONCE for the entire chunk.
    auto entry_res = AcquirePinnedEntryByName(raw_index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();
    const GraphReadView& view = *pinned->view;

    // Hoist constant `dir` and `label` validation + `GraphLabelFilter`
    // preparation outside the row loop while preserving exact row-0 error
    // precedence (validated BEFORE checking whether `node_ids` is NULL).
    bool has_const_dir = true;
    GraphDirection const_dir = GraphDirection::OUT;
    UnifiedVectorFormat dir_uf;
    if (dir_vec != nullptr) {
      if (dir_vec->vector_type() == VectorType::CONSTANT) {
        dir_vec->ToUnifiedFormat(1u, &dir_uf);
        if (Status st = ExtractDirectionFromUnified("graph_degree", dir_uf, 0u,
                                                    &const_dir);
            !st.ok()) {
          return st;
        }
      } else {
        has_const_dir = false;
        dir_vec->ToUnifiedFormat(count, &dir_uf);
      }
    }

    bool has_const_label = true;
    std::optional<std::string_view> const_label;
    GraphLabelFilter const_filter;
    UnifiedVectorFormat label_uf;
    if (label_vec != nullptr) {
      if (label_vec->vector_type() == VectorType::CONSTANT) {
        label_vec->ToUnifiedFormat(1u, &label_uf);
        const_label = ExtractOptLabelFromUnified(label_uf, 0u);
        if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema,
                                         const_label);
            !st.ok()) {
          return st;
        }
        const_filter = view.PrepareLabelFilter(const_label);
      } else {
        has_const_label = false;
        label_vec->ToUnifiedFormat(count, &label_uf);
      }
    } else {
      const_filter = view.PrepareLabelFilter(std::nullopt);
    }

    UnifiedVectorFormat node_uf;
    node_ids.ToUnifiedFormat(count, &node_uf);
    const bool key_type_ok =
        IsCompatibleNodeKeyType(node_uf.type, pinned->schema.key_kind);

    out->Reset(count);
    int64_t* out_data = out->GetData<int64_t>();
    ValidityMask& out_val = out->validity();

    // Fast path: both `dir` and `label` are constant across the chunk (99.9%
    // of SQL calls). Specializes key extraction outside the row loop so the
    // inner loop executes zero `Value` boxing, zero mutex locks, and zero
    // `PrepareLabelFilter` calls.
    if (has_const_dir && has_const_label) {
      if (node_uf.type.id == TypeId::SQL_NULL ||
          node_uf.type.id == TypeId::INVALID) {
        for (size_t i = 0; i < count; ++i) {
          out_val.SetInvalid(i);
        }
        return Status::Ok();
      }
      if (!key_type_ok) {
        for (size_t i = 0; i < count; ++i) {
          if (node_uf.IsValid(node_uf.get_index(i))) {
            return NodeKeyTypeMismatchError(pinned->schema.key_kind);
          }
          out_val.SetInvalid(i);
        }
        return Status::Ok();
      }
      if (const_filter.matches_nothing()) {
        for (size_t i = 0; i < count; ++i) {
          if (!node_uf.IsValid(node_uf.get_index(i))) {
            out_val.SetInvalid(i);
          } else {
            out_data[i] = 0;
          }
        }
        return Status::Ok();
      }

      auto eval_typed_loop = [&](auto read_key_fn) -> Status {
        if (node_uf.all_valid) {
          for (size_t i = 0; i < count; ++i) {
            if (i > 0u && (i & (kScalarCancelStride - 1u)) == 0u) {
              if (Status st = CheckCancelled(ctx); !st.ok()) {
                return st;
              }
            }
            const auto vid = view.LookupNode(read_key_fn(node_uf.get_index(i)));
            out_data[i] = vid.has_value()
                              ? static_cast<int64_t>(view.Degree(
                                    *vid, const_dir, const_filter, nullptr))
                              : int64_t{0};
          }
        } else {
          for (size_t i = 0; i < count; ++i) {
            if (i > 0u && (i & (kScalarCancelStride - 1u)) == 0u) {
              if (Status st = CheckCancelled(ctx); !st.ok()) {
                return st;
              }
            }
            const uint32_t phys = node_uf.get_index(i);
            if (!node_uf.IsValid(phys)) {
              out_val.SetInvalid(i);
              continue;
            }
            const auto vid = view.LookupNode(read_key_fn(phys));
            out_data[i] = vid.has_value()
                              ? static_cast<int64_t>(view.Degree(
                                    *vid, const_dir, const_filter, nullptr))
                              : int64_t{0};
          }
        }
        return Status::Ok();
      };

      switch (pinned->schema.key_kind) {
        case GraphNodeKeyKind::INT64:
          if (node_uf.type.id == TypeId::INT8) {
            const int64_t* keys = node_uf.GetData<int64_t>();
            return eval_typed_loop([keys](uint32_t p) noexcept {
              return GraphNodeKeyView::Int64(keys[p]);
            });
          } else {
            const int32_t* keys = node_uf.GetData<int32_t>();
            return eval_typed_loop([keys](uint32_t p) noexcept {
              return GraphNodeKeyView::Int64(static_cast<int64_t>(keys[p]));
            });
          }
        case GraphNodeKeyKind::UUID: {
          const PgUuid* keys = node_uf.GetData<PgUuid>();
          return eval_typed_loop([keys](uint32_t p) noexcept {
            return GraphNodeKeyView::Uuid(keys[p]);
          });
        }
        case GraphNodeKeyKind::TEXT: {
          const std::string_view* keys = node_uf.GetData<std::string_view>();
          return eval_typed_loop([keys](uint32_t p) noexcept {
            return GraphNodeKeyView::Text(keys[p]);
          });
        }
      }
      return Status::Ok();
    }

    // General path: dynamic per-row `dir` and/or `label` columns.
    for (size_t i = 0; i < count; ++i) {
      if (i > 0u && (i & (kScalarCancelStride - 1u)) == 0u) {
        if (Status st = CheckCancelled(ctx); !st.ok()) {
          return st;
        }
      }

      GraphDirection row_dir = const_dir;
      if (!has_const_dir) {
        if (Status st = ExtractDirectionFromUnified(
                "graph_degree", dir_uf, dir_uf.get_index(i), &row_dir);
            !st.ok()) {
          return st;
        }
      }

      std::optional<std::string_view> row_label = const_label;
      if (!has_const_label) {
        row_label = ExtractOptLabelFromUnified(label_uf, label_uf.get_index(i));
        if (Status st =
                ValidateLabelArg(pinned->index_name, pinned->schema, row_label);
            !st.ok()) {
          return st;
        }
      }

      const uint32_t phys = node_uf.get_index(i);
      if (!node_uf.IsValid(phys)) {
        out_val.SetInvalid(i);
        continue;
      }
      if (!key_type_ok) {
        return NodeKeyTypeMismatchError(pinned->schema.key_kind);
      }

      const GraphNodeKeyView key =
          ReadNodeKeyViewFromUnified(node_uf, phys, pinned->schema.key_kind);
      const auto vid = view.LookupNode(key);
      if (!vid.has_value()) {
        out_data[i] = 0;
        continue;
      }
      const GraphLabelFilter filter =
          has_const_label ? const_filter : view.PrepareLabelFilter(row_label);
      out_data[i] =
          static_cast<int64_t>(view.Degree(*vid, row_dir, filter, nullptr));
    }
    return Status::Ok();
  }

  [[nodiscard]] Status EvalReachableChunk(
      std::string_view raw_index_name, const Vector& src_ids,
      const Vector& dst_ids, const Vector* max_hops_vec, const Vector* dir_vec,
      const Vector* label_vec, size_t count, Vector* out,
      const FunctionContext& ctx) override {
    if (out == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph_reachable: null output vector");
    }
    if (count == 0u) {
      out->Reset(0);
      return Status::Ok();
    }
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryByName(raw_index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();

    // Hoist constant `max_hops`, `dir`, and `label` validation once per chunk,
    // matching exact `EvalGraphReachableRow` + `EvalReachable` precedence.
    bool has_const_hops = true;
    int32_t const_hops = kDefaultScalarMaxHops;
    UnifiedVectorFormat hops_uf;
    if (max_hops_vec != nullptr) {
      if (max_hops_vec->vector_type() == VectorType::CONSTANT) {
        max_hops_vec->ToUnifiedFormat(1u, &hops_uf);
        auto hr = ExtractMaxHopsFromUnified("graph_reachable", hops_uf, 0u,
                                            graph_max_hops_);
        if (!hr.ok()) {
          return hr.status();
        }
        const_hops = hr.value();
      } else {
        has_const_hops = false;
        max_hops_vec->ToUnifiedFormat(count, &hops_uf);
      }
    } else if (static_cast<uint32_t>(const_hops) > graph_max_hops_) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "graph_reachable: max_hops {} out of allowed range [0, {}]",
          const_hops, graph_max_hops_);
    }

    bool has_const_dir = true;
    GraphDirection const_dir = GraphDirection::OUT;
    UnifiedVectorFormat dir_uf;
    if (dir_vec != nullptr) {
      if (dir_vec->vector_type() == VectorType::CONSTANT) {
        dir_vec->ToUnifiedFormat(1u, &dir_uf);
        if (Status st = ExtractDirectionFromUnified("graph_reachable", dir_uf,
                                                    0u, &const_dir);
            !st.ok()) {
          return st;
        }
      } else {
        has_const_dir = false;
        dir_vec->ToUnifiedFormat(count, &dir_uf);
      }
    }

    bool has_const_label = true;
    std::optional<std::string_view> const_label;
    UnifiedVectorFormat label_uf;
    if (label_vec != nullptr) {
      if (label_vec->vector_type() == VectorType::CONSTANT) {
        label_vec->ToUnifiedFormat(1u, &label_uf);
        const_label = ExtractOptLabelFromUnified(label_uf, 0u);
        if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema,
                                         const_label);
            !st.ok()) {
          return st;
        }
      } else {
        has_const_label = false;
        label_vec->ToUnifiedFormat(count, &label_uf);
      }
    }

    UnifiedVectorFormat src_uf;
    UnifiedVectorFormat dst_uf;
    src_ids.ToUnifiedFormat(count, &src_uf);
    dst_ids.ToUnifiedFormat(count, &dst_uf);
    const bool src_type_ok =
        IsCompatibleNodeKeyType(src_uf.type, pinned->schema.key_kind);
    const bool dst_type_ok =
        IsCompatibleNodeKeyType(dst_uf.type, pinned->schema.key_kind);

    // Construct ONE scoped `OperatorMemoryPool` & `GraphExecContext` for the
    // entire chunk (each `GraphReachable` call releases 100% of its traversal
    // reservation on return).
    OperatorMemoryPool scalar_pool = MakeScopedOperatorPool();
    GraphExecContext gctx =
        MakeGraphExecContext(ctx, &scalar_pool, /*materialize_path=*/false,
                             /*counters=*/nullptr);

    out->Reset(count);
    uint8_t* out_data = out->GetData<uint8_t>();
    ValidityMask& out_val = out->validity();

    for (size_t i = 0; i < count; ++i) {
      int32_t row_hops = const_hops;
      if (!has_const_hops) {
        auto hr = ExtractMaxHopsFromUnified(
            "graph_reachable", hops_uf, hops_uf.get_index(i), graph_max_hops_);
        if (!hr.ok()) {
          return hr.status();
        }
        row_hops = hr.value();
      }

      GraphDirection row_dir = const_dir;
      if (!has_const_dir) {
        if (Status st = ExtractDirectionFromUnified(
                "graph_reachable", dir_uf, dir_uf.get_index(i), &row_dir);
            !st.ok()) {
          return st;
        }
      }

      std::optional<std::string_view> row_label = const_label;
      if (!has_const_label) {
        row_label = ExtractOptLabelFromUnified(label_uf, label_uf.get_index(i));
        if (Status st =
                ValidateLabelArg(pinned->index_name, pinned->schema, row_label);
            !st.ok()) {
          return st;
        }
      }

      const uint32_t p_src = src_uf.get_index(i);
      const uint32_t p_dst = dst_uf.get_index(i);
      if (!src_uf.IsValid(p_src) || !dst_uf.IsValid(p_dst)) {
        out_val.SetInvalid(i);
        continue;
      }
      if (!src_type_ok || !dst_type_ok) {
        return NodeKeyTypeMismatchError(pinned->schema.key_kind);
      }

      const GraphNodeKeyView src_key =
          ReadNodeKeyViewFromUnified(src_uf, p_src, pinned->schema.key_kind);
      const GraphNodeKeyView dst_key =
          ReadNodeKeyViewFromUnified(dst_uf, p_dst, pinned->schema.key_kind);

      auto reach = GraphReachable(*pinned->view, src_key, dst_key, row_hops,
                                  row_dir, row_label, gctx);
      if (!reach.ok()) {
        return reach.status();
      }
      out_data[i] = static_cast<uint8_t>(reach.value() ? 1u : 0u);
    }
    return Status::Ok();
  }

  [[nodiscard]] Status EvalJaccardChunk(
      std::string_view raw_index_name, const Vector& node_a_vec,
      const Vector& node_b_vec, const Vector* dir_vec, const Vector* label_vec,
      size_t count, Vector* out, const FunctionContext& ctx) override {
    if (out == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph_jaccard: null output vector");
    }
    if (count == 0u) {
      out->Reset(0);
      return Status::Ok();
    }
    if (Status st = CheckCancelled(ctx); !st.ok()) {
      return st;
    }

    auto entry_res = AcquirePinnedEntryByName(raw_index_name, ctx);
    if (!entry_res.ok()) {
      return entry_res.status();
    }
    const auto& pinned = entry_res.value();
    const GraphReadView& view = *pinned->view;

    bool has_const_dir = true;
    GraphDirection const_dir = GraphDirection::OUT;
    UnifiedVectorFormat dir_uf;
    if (dir_vec != nullptr) {
      if (dir_vec->vector_type() == VectorType::CONSTANT) {
        dir_vec->ToUnifiedFormat(1u, &dir_uf);
        if (Status st = ExtractDirectionFromUnified("graph_jaccard", dir_uf, 0u,
                                                    &const_dir);
            !st.ok()) {
          return st;
        }
      } else {
        has_const_dir = false;
        dir_vec->ToUnifiedFormat(count, &dir_uf);
      }
    }

    bool has_const_label = true;
    std::optional<std::string_view> const_label;
    GraphLabelFilter const_filter;
    UnifiedVectorFormat label_uf;
    if (label_vec != nullptr) {
      if (label_vec->vector_type() == VectorType::CONSTANT) {
        label_vec->ToUnifiedFormat(1u, &label_uf);
        const_label = ExtractOptLabelFromUnified(label_uf, 0u);
        if (Status st = ValidateLabelArg(pinned->index_name, pinned->schema,
                                         const_label);
            !st.ok()) {
          return st;
        }
        const_filter = view.PrepareLabelFilter(const_label);
      } else {
        has_const_label = false;
        label_vec->ToUnifiedFormat(count, &label_uf);
      }
    } else {
      const_filter = view.PrepareLabelFilter(std::nullopt);
    }

    UnifiedVectorFormat a_uf;
    UnifiedVectorFormat b_uf;
    node_a_vec.ToUnifiedFormat(count, &a_uf);
    node_b_vec.ToUnifiedFormat(count, &b_uf);
    const bool a_type_ok =
        IsCompatibleNodeKeyType(a_uf.type, pinned->schema.key_kind);
    const bool b_type_ok =
        IsCompatibleNodeKeyType(b_uf.type, pinned->schema.key_kind);

    OperatorMemoryPool scalar_pool = MakeScopedOperatorPool();
    GraphExecContext gctx =
        MakeGraphExecContext(ctx, &scalar_pool, /*materialize_path=*/false,
                             /*counters=*/nullptr);

    out->Reset(count);
    double* out_data = out->GetData<double>();
    ValidityMask& out_val = out->validity();

    for (size_t i = 0; i < count; ++i) {
      GraphDirection row_dir = const_dir;
      if (!has_const_dir) {
        if (Status st = ExtractDirectionFromUnified(
                "graph_jaccard", dir_uf, dir_uf.get_index(i), &row_dir);
            !st.ok()) {
          return st;
        }
      }

      std::optional<std::string_view> row_label = const_label;
      if (!has_const_label) {
        row_label = ExtractOptLabelFromUnified(label_uf, label_uf.get_index(i));
        if (Status st =
                ValidateLabelArg(pinned->index_name, pinned->schema, row_label);
            !st.ok()) {
          return st;
        }
      }

      const uint32_t pa = a_uf.get_index(i);
      const uint32_t pb = b_uf.get_index(i);
      if (!a_uf.IsValid(pa) || !b_uf.IsValid(pb)) {
        out_val.SetInvalid(i);
        continue;
      }
      if (!a_type_ok || !b_type_ok) {
        return NodeKeyTypeMismatchError(pinned->schema.key_kind);
      }
      if (has_const_label && const_filter.matches_nothing()) {
        out_data[i] = 0.0;
        continue;
      }

      const GraphNodeKeyView key_a =
          ReadNodeKeyViewFromUnified(a_uf, pa, pinned->schema.key_kind);
      const GraphNodeKeyView key_b =
          ReadNodeKeyViewFromUnified(b_uf, pb, pinned->schema.key_kind);

      auto score = GraphJaccard(view, key_a, key_b, row_dir, row_label, gctx);
      if (!score.ok()) {
        return score.status();
      }
      out_data[i] = score.value();
    }
    return Status::Ok();
  }

  [[nodiscard]] GraphProviderCacheStats GetCacheStats()
      const noexcept override {
    return GraphProviderCacheStats{
        .cache_hits = cache_hits_.load(std::memory_order_relaxed),
        .cache_misses = cache_misses_.load(std::memory_order_relaxed),
        .ephemeral_fallbacks =
            ephemeral_fallbacks_.load(std::memory_order_relaxed),
    };
  }

 private:
  [[nodiscard]] const SessionActivity* EffectiveActivity(
      const FunctionContext& ctx) const noexcept {
    return (ctx.activity != nullptr) ? ctx.activity : activity_;
  }

  [[nodiscard]] Status CheckCancelled(
      const FunctionContext& ctx) const noexcept {
    const SessionActivity* act = EffectiveActivity(ctx);
    return (act != nullptr) ? act->CheckCancelled() : Status::Ok();
  }

  [[nodiscard]] static Status ValidateLabelArg(
      std::string_view index_name, const GraphSchemaConfig& schema,
      std::optional<std::string_view> label) {
    if (label.has_value() && !schema.has_labels) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "graph index \"{}\" does not have a label_col configured",
          index_name);
    }
    return Status::Ok();
  }

  [[nodiscard]] OperatorMemoryPool MakeScopedOperatorPool() const noexcept {
    if (query_memory_pool_ != nullptr) {
      return OperatorMemoryPool(query_memory_pool_, work_mem_bytes_,
                                /*is_spillable=*/false);
    }
    return OperatorMemoryPool(memory_pool_, work_mem_bytes_,
                              /*is_spillable=*/false, MemoryClass::STANDARD);
  }

  [[nodiscard]] GraphExecContext MakeGraphExecContext(
      const FunctionContext& ctx, OperatorMemoryPool* fallback_pool,
      bool materialize_path, GraphTraversalCounters* counters) const noexcept {
    GraphExecContext gctx;
    gctx.memory_pool =
        (ctx.operator_pool != nullptr) ? ctx.operator_pool : fallback_pool;
    gctx.budget = workload_budget_.get();
    gctx.cancel_flag = nullptr;
    gctx.activity = EffectiveActivity(ctx);
    gctx.max_hops_limit = graph_max_hops_;
    gctx.max_visited_nodes = graph_max_visited_nodes_;
    gctx.materialize_path = materialize_path;
    gctx.scheduler = scheduler_;
    gctx.max_parallel_workers = max_parallel_workers_;
    gctx.counters = counters;
    return gctx;
  }

  [[nodiscard]] CatalogView EffectiveCatalogView(
      const FunctionContext& ctx) const noexcept {
    if (ctx.catalog != nullptr) {
      return ctx.CatalogView();
    }
    const std::span<const std::string> sp =
        (search_path_ != nullptr) ? std::span<const std::string>(*search_path_)
                                  : CatalogReadContext::DefaultSearchPath();
    return CatalogView(catalog_, txn_, sp);
  }

  // Fast-path resolution for TVFs using bind-time `(table_id, index_id)`.
  [[nodiscard]] Result<std::shared_ptr<const PinnedGraphEntry>>
  AcquirePinnedEntryById(uint32_t table_id, uint32_t index_id,
                         std::string_view fallback_name,
                         const FunctionContext& ctx) {
    {
      std::lock_guard<std::mutex> lk(cache_mu_);
      const auto it = view_cache_.find(index_id);
      if (it != view_cache_.end() && it->second != nullptr) {
        cache_hits_.fetch_add(1u, std::memory_order_relaxed);
        return it->second;
      }
    }

    const CatalogView cat = EffectiveCatalogView(ctx);
    if (!static_cast<bool>(cat)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph query missing Catalog service");
    }

    auto tbl_res = cat.GetTableById(table_id);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "graph index \"{}\" does not exist", fallback_name);
    }
    const auto table = std::move(tbl_res).value();

    const IndexCatalogEntry* entry = nullptr;
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == index_id) {
        entry = &idx;
        break;
      }
    }
    if (entry == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "graph index \"{}\" does not exist", fallback_name);
    }
    if (!entry->IsGraph() || entry->SpecAs<GraphIndexSpec>() == nullptr) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "index \"{}\" is not a graph index",
                            entry->index_name);
    }

    return BuildAndCachePinnedEntry(table, *entry, /*raw_name_key=*/{}, ctx);
  }

  // Resolution for scalar calls (`graph_degree`, `graph_reachable`) keyed by
  // static `raw_index_name` (cached after first lookup in the statement).
  [[nodiscard]] Result<std::shared_ptr<const PinnedGraphEntry>>
  AcquirePinnedEntryByName(std::string_view raw_index_name,
                           const FunctionContext& ctx) {
    {
      std::lock_guard<std::mutex> lk(cache_mu_);
      const auto name_it = name_to_index_id_.find(raw_index_name);
      if (name_it != name_to_index_id_.end()) {
        const auto vit = view_cache_.find(name_it->second);
        if (vit != view_cache_.end() && vit->second != nullptr) {
          cache_hits_.fetch_add(1u, std::memory_order_relaxed);
          return vit->second;
        }
      }
    }

    const CatalogView cat = EffectiveCatalogView(ctx);
    if (!static_cast<bool>(cat)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph query missing Catalog service");
    }

    std::string schema_name;
    std::string idx_name;
    if (!ParseQualifiedIdentifier(raw_index_name, &schema_name, &idx_name)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid graph index name \"{}\"", raw_index_name);
    }

    auto resolved_res = cat.ResolveIndex(schema_name, idx_name);
    if (!resolved_res.ok()) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "graph index \"{}\" does not exist",
                            raw_index_name);
    }

    auto tbl_res = cat.GetTableById(resolved_res.value().table_id);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "graph index \"{}\" does not exist",
                            raw_index_name);
    }
    const auto table = std::move(tbl_res).value();

    const IndexCatalogEntry* entry = nullptr;
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == resolved_res.value().index_id) {
        entry = &idx;
        break;
      }
    }
    if (entry == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "graph index \"{}\" does not exist",
                            raw_index_name);
    }
    if (!entry->IsGraph() || entry->SpecAs<GraphIndexSpec>() == nullptr) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "index \"{}\" is not a graph index",
                            entry->index_name);
    }

    return BuildAndCachePinnedEntry(table, *entry, raw_index_name, ctx);
  }

  // Pins `(base, tombstones, delta)` (or builds an ephemeral MVCC segment when
  // `read_ts` predates compaction or an O(1) `TRUNCATE`), layers any O(W)
  // uncommitted RYOW mutations via `sidecar_scan::ScanUncommittedTableRows`,
  // and caches the immutable `PinnedGraphEntry` under `cache_mu_`.
  [[nodiscard]] Result<std::shared_ptr<const PinnedGraphEntry>>
  BuildAndCachePinnedEntry(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& entry, std::string_view raw_name_key,
      const FunctionContext& ctx) {
    Transaction* txn = (ctx.txn != nullptr) ? ctx.txn : txn_;
    if (txn == nullptr || mgr_ == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "graph query requires an active Transaction and GraphIndexManager");
    }

    // Single-flight per-`index_id` coordination under parallel scalar
    // evaluation: if multiple worker threads miss `view_cache_` concurrently on
    // the same `index_id`, only ONE leader performs sidecar catch-up /
    // ephemeral MVCC build / RYOW overlay scan while peers wait on `cache_cv_`
    // and share the resulting `PinnedGraphEntry` (preventing W-way redundant
    // `ephemeral_pool_` reservations and spurious `53200` OOM under tight
    // `work_mem`).
    {
      std::unique_lock<std::mutex> lk(cache_mu_);
      cache_cv_.wait(lk,
                     [&]() { return !building_ids_.contains(entry.index_id); });
      const auto vit = view_cache_.find(entry.index_id);
      if (vit != view_cache_.end() && vit->second != nullptr) {
        if (!raw_name_key.empty()) {
          name_to_index_id_[std::string(raw_name_key)] = entry.index_id;
        }
        cache_hits_.fetch_add(1u, std::memory_order_relaxed);
        return vit->second;
      }
      building_ids_.insert(entry.index_id);
    }

    // Release the single-flight slot and wake waiting peers on EVERY exit path
    // (success or error).
    struct InFlightReleaseGuard {
      std::mutex* mu = nullptr;
      std::condition_variable* cv = nullptr;
      ankerl::unordered_dense::set<uint32_t>* building = nullptr;
      uint32_t index_id = 0;

      ~InFlightReleaseGuard() {
        if (mu != nullptr) {
          {
            std::lock_guard<std::mutex> lk(*mu);
            building->erase(index_id);
          }
          cv->notify_all();
        }
      }
    } release_guard{&cache_mu_, &cache_cv_, &building_ids_, entry.index_id};

    const GraphIndexSpec* spec = entry.SpecAs<GraphIndexSpec>();
    if (spec == nullptr || entry.sidecar_artifact_id == 0) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "index \"{}\" is not a valid graph index",
                            entry.index_name);
    }

    auto dec_res = GraphEdgeRowDecoder::Create(*table, entry, *spec);
    if (!dec_res.ok()) {
      return dec_res.status();
    }
    const GraphEdgeRowDecoder decoder = std::move(dec_res).value();

    // Reuse `SidecarScanHelper::PrepareSidecarScanPrefix` for effective
    // `storage_id` resolution, historical `TRUNCATE` detection, and
    // `SERIALIZABLE` SSI prefix locking.
    auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
        *txn, *table, /*record_ssi_if_serializable=*/true);
    if (!prefix_res.ok()) {
      return prefix_res.status();
    }
    const sidecar_scan::SidecarTablePrefix& prefix = prefix_res.value();
    const uint64_t read_ts = txn->read_ts();

    std::shared_ptr<const GraphSegment> base_seg;
    std::shared_ptr<const GraphTombstoneMap> base_tombstones;
    std::shared_ptr<const GraphDeltaSnapshot> delta_snap;
    bool used_ephemeral = false;

    auto build_ephemeral = [&]() -> Status {
      auto cancel_check = [this, &ctx]() -> Status {
        return CheckCancelled(ctx);
      };
      auto eph = mgr_->BuildEphemeralSegmentAtSnapshot(
          *table, entry, read_ts, &ephemeral_pool_, cancel_check);
      if (!eph.ok()) {
        return eph.status();
      }
      base_seg = std::move(eph).value();
      base_tombstones.reset();
      delta_snap.reset();
      used_ephemeral = true;
      return Status::Ok();
    };

    if (prefix.is_historical_generation) {
      if (Status st = build_ephemeral(); !st.ok()) {
        return st;
      }
    } else {
      auto catchup_res =
          sidecar_scan::TryCatchUpSidecar<GraphIndexManager, GraphIndex>(
              mgr_, entry.index_id, entry.sidecar_artifact_id, read_ts,
              sync_wait_timeout_ms_, EffectiveActivity(ctx));
      if (!catchup_res.ok()) {
        return catchup_res.status();
      }

      std::shared_ptr<GraphIndex> gidx = std::move(catchup_res).value();
      if (gidx == nullptr) {
        // Distinguish a historical MVCC snapshot (or uncommitted same-txn
        // `TRUNCATE` / `ALTER TABLE` rewrite) whose `TableCatalogEntry` holds a
        // rotated `sidecar_artifact_id` for the SAME live `index_id` from a
        // dropped, un-reloadable `EVICTED`, or timed-out sidecar.
        auto cur = mgr_->GetIndex(entry.index_id);
        if (cur != nullptr && !cur->is_dropping() &&
            cur->artifact_id() != entry.sidecar_artifact_id) {
          if (Status st = build_ephemeral(); !st.ok()) {
            return st;
          }
        } else {
          return ClassifyUnavailableIndex(entry);
        }
      } else {
        auto pinned_handles = gidx->PinHandles(read_ts);
        if (!pinned_handles.has_value()) {
          if (!gidx->is_dropping() &&
              gidx->state() == SidecarResidencyState::READY &&
              read_ts < gidx->min_visible_snapshot_ts()) {
            if (Status st = build_ephemeral(); !st.ok()) {
              return st;
            }
          } else {
            return ClassifyUnavailableIndex(entry);
          }
        } else {
          base_seg = std::move(pinned_handles->base);
          base_tombstones = std::move(pinned_handles->tombstones);
          delta_snap = std::move(pinned_handles->delta);
        }
      }
    }

    // Build O(W) RYOW overlay (short-circuits in O(1) when the transaction has
    // zero uncommitted writes on `prefix.tbl_prefix`).
    std::shared_ptr<const GraphRyowOverlay> ryow_ptr;
    TrackedReservation ryow_res(&ephemeral_pool_);

    auto has_writes_res = txn->HasWritesInPrefix(prefix.tbl_prefix);
    if (!has_writes_res.ok()) {
      return has_writes_res.status();
    }
    if (has_writes_res.value()) {
      auto overlay = std::make_shared<GraphRyowOverlay>(
          decoder.schema(), base_seg.get(), delta_snap.get());

      struct PkSuppressSink {
        GraphRyowOverlay* target = nullptr;
        void insert(const std::string& pk) const { target->SuppressPk(pk); }
      } pk_sink{overlay.get()};

      Status scan_st = sidecar_scan::ScanUncommittedTableRows(
          *txn, *table, prefix.tbl_prefix, prefix.tbl_upper,
          decoder.full_schema(), decoder.projected_col_indices(), &pk_sink,
          [&](std::string&& pk, std::vector<Value>&& row_vals) -> Status {
            auto edge_res = decoder.DecodeProjectedValues(row_vals);
            if (!edge_res.ok()) {
              return edge_res.status();
            }
            if (!edge_res.value().has_value()) {
              // Endpoint updated to NULL: old edge already suppressed by
              // `pk_sink.insert(pk)`.
              return Status::Ok();
            }
            const DecodedGraphEdge& edge = *edge_res.value();
            std::optional<std::string_view> lbl_view;
            if (edge.label.has_value()) {
              lbl_view = std::string_view(*edge.label);
            }
            return overlay->AddUncommittedEdge(pk, edge.src.AsView(),
                                               edge.dst.AsView(), edge.weight,
                                               lbl_view);
          });
      if (!scan_st.ok()) {
        return scan_st;
      }

      if (!overlay->empty()) {
        const uint64_t ryow_bytes = overlay->EstimatedMemoryBytes();
        if (Status mem_st = ryow_res.TryAdd(ryow_bytes); !mem_st.ok()) {
          return mem_st;
        }
        ryow_ptr = std::move(overlay);
      }
    }

    auto built = std::make_shared<PinnedGraphEntry>();
    built->index_id = entry.index_id;
    built->artifact_id = entry.sidecar_artifact_id;
    built->index_name = entry.index_name;
    built->schema = decoder.schema();
    built->used_ephemeral_fallback = used_ephemeral;
    built->ephemeral_bytes =
        ryow_res.reserved_bytes() + ((used_ephemeral && base_seg != nullptr)
                                         ? base_seg->EstimatedMemoryBytes()
                                         : uint64_t{0});
    built->ryow_reservation = std::move(ryow_res);
    built->view = std::make_shared<GraphReadView>(
        std::move(base_seg), std::move(base_tombstones), std::move(delta_snap),
        std::move(ryow_ptr), read_ts);

    // Publish into statement-scoped cache (deduplicating concurrent first-access
    // racers cleanly).
    {
      std::lock_guard<std::mutex> lk(cache_mu_);
      auto [it, inserted] = view_cache_.emplace(entry.index_id, built);
      if (!raw_name_key.empty()) {
        name_to_index_id_[std::string(raw_name_key)] = entry.index_id;
      }
      if (!inserted && it->second != nullptr) {
        cache_hits_.fetch_add(1u, std::memory_order_relaxed);
        return it->second;
      }
    }

    cache_misses_.fetch_add(1u, std::memory_order_relaxed);
    if (used_ephemeral) {
      ephemeral_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
    }
    return built;
  }

  // Maps a failed sidecar catch-up/pin into the exact SQLSTATE mandated by
  // Design Spec §5.5 (`53200` for un-reloadable EVICTED, `42704` for dropped,
  // `57014` for catch-up timeout or `RESYNCING`).
  [[nodiscard]] Status ClassifyUnavailableIndex(
      const IndexCatalogEntry& entry) const {
    auto cur = mgr_->GetIndex(entry.index_id);
    if (cur == nullptr || cur->is_dropping() ||
        cur->artifact_id() != entry.sidecar_artifact_id) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "graph index \"{}\" does not exist",
                            entry.index_name);
    }
    if (cur->state() == SidecarResidencyState::EVICTED) {
      return Status::Errorf(SqlState::OUT_OF_MEMORY,
                            "graph index \"{}\" could not be reloaded within "
                            "graph_index_memory_budget_bytes",
                            entry.index_name);
    }
    if (cur->state() == SidecarResidencyState::FAILED) {
      return Status::Errorf(SqlState::QUERY_CANCELED,
                            "graph index \"{}\" is unavailable (residency "
                            "state=FAILED); rebuild or drop the index",
                            entry.index_name);
    }
    return Status::Errorf(SqlState::QUERY_CANCELED,
                          "graph index \"{}\" catch-up timed out after {} ms",
                          entry.index_name, sync_wait_timeout_ms_);
  }

  GraphIndexManager* const mgr_ = nullptr;
  Catalog* const catalog_ = nullptr;
  RootMemoryPool* const memory_pool_ = nullptr;
  CooperativeScheduler* const scheduler_ = nullptr;
  SessionActivity* const activity_ = nullptr;
  Transaction* const txn_ = nullptr;
  std::shared_ptr<const std::vector<std::string>> search_path_;
  std::shared_ptr<QueryMemoryPool> query_memory_pool_;
  std::shared_ptr<QueryExecutionBudget> workload_budget_;

  uint64_t work_mem_bytes_ = kDefaultWorkMemBytes;
  uint32_t max_parallel_workers_ = 0;
  uint64_t sync_wait_timeout_ms_ = kDefaultGraphSyncWaitTimeoutMs;
  uint32_t graph_max_hops_ = kDefaultGraphMaxHops;
  uint64_t graph_max_visited_nodes_ = kDefaultGraphMaxVisitedNodes;

  // Declared strictly BEFORE `view_cache_` so every cached ephemeral
  // `GraphSegment` and `GraphRyowOverlay` reservation releases back to
  // `ephemeral_pool_` while the pool is still alive.
  OperatorMemoryPool ephemeral_pool_;

  mutable std::mutex cache_mu_;
  std::condition_variable cache_cv_;
  ankerl::unordered_dense::set<uint32_t> building_ids_;
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const PinnedGraphEntry>>
      view_cache_;
  ankerl::unordered_dense::map<std::string, uint32_t, TransparentStringHash,
                               std::equal_to<>>
      name_to_index_id_;

  std::atomic<uint64_t> cache_hits_{0};
  std::atomic<uint64_t> cache_misses_{0};
  std::atomic<uint64_t> ephemeral_fallbacks_{0};
};

}  // namespace

std::shared_ptr<GraphQueryProvider> MakeExecGraphQueryAdapter(
    const ExecContext& exec_ctx) {
  return std::make_shared<ExecGraphQueryAdapter>(exec_ctx);
}

}  // namespace rocksql
