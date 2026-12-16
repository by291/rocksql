#pragma once

// =============================================================================
// graph_index/graph_types.hpp — Core Native Graph IDs, Keys & Execution Context
// =============================================================================
//
// Defines the foundational value types shared across the entire `src/graph_index/`
// module without pulling in storage, catalog, execution, or parser headers:
//   - Dense internal IDs (`GraphVid`, `GraphEdgeId`, `GraphLabelId`)
//   - Two-layer external key wrappers (`GraphNodeKeyView`, `GraphNodeKey`) that
//     reuse RockSQL's native `PgUuid` and `Value` directly (zero duplicate UUID
//     definitions) and provide canonical SQL ordering (`CompareGraphNodeKeys`)
//   - Immutable `GraphSchemaConfig` shared across segments, deltas, and formats
//   - Cooperative, memory-governed `GraphExecContext` connecting graph
//     algorithms to `OperatorMemoryPool` and `QueryExecutionBudget`
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `runtime/` (zero storage/catalog/execution).
// =============================================================================

#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

class CooperativeScheduler;
class OperatorMemoryPool;
class QueryExecutionBudget;
class SessionActivity;

// Dense internal vertex identifier (`0 .. N-1` in base segments, monotonic
// `>= base_node_count` in delta/RYOW overlays). `UINT32_MAX` is reserved as
// the invalid/absent sentinel.
using GraphVid = uint32_t;
inline constexpr GraphVid kInvalidGraphVid =
    std::numeric_limits<uint32_t>::max();

// Logical edge identifier inside one `GraphSegment` (`0 .. num_edges - 1`).
using GraphEdgeId = uint32_t;

// Compact label identifier inside a `GraphLabelDict` (`0` = SQL NULL / no
// label; `1 .. num_labels` = distinct non-NULL UTF-8 edge labels).
using GraphLabelId = uint32_t;
inline constexpr GraphLabelId kNullGraphLabelId = 0u;

// -----------------------------------------------------------------------------
// External Node Keys (`GraphNodeKeyView` / `GraphNodeKey`)
// -----------------------------------------------------------------------------

// Non-owning view over an external graph node key (`INT64`, `UUID`, or `TEXT`).
// Cheap to pass by value (24 bytes) in dictionary lookups and comparators.
struct GraphNodeKeyView {
  std::variant<int64_t, PgUuid, std::string_view> value = int64_t{0};

  [[nodiscard]] static constexpr GraphNodeKeyView Int64(int64_t v) noexcept {
    return GraphNodeKeyView{v};
  }

  [[nodiscard]] static constexpr GraphNodeKeyView Uuid(PgUuid v) noexcept {
    return GraphNodeKeyView{v};
  }

  [[nodiscard]] static constexpr GraphNodeKeyView Text(
      std::string_view v) noexcept {
    return GraphNodeKeyView{v};
  }

  [[nodiscard]] constexpr GraphNodeKeyKind kind() const noexcept {
    switch (value.index()) {
      case 0:
        return GraphNodeKeyKind::INT64;
      case 1:
        return GraphNodeKeyKind::UUID;
      default:
        return GraphNodeKeyKind::TEXT;
    }
  }

  [[nodiscard]] constexpr int64_t as_int64() const {
    return std::get<int64_t>(value);
  }

  [[nodiscard]] constexpr PgUuid as_uuid() const {
    return std::get<PgUuid>(value);
  }

  [[nodiscard]] constexpr std::string_view as_text() const {
    return std::get<std::string_view>(value);
  }

  [[nodiscard]] bool operator==(const GraphNodeKeyView& other) const noexcept =
      default;
};

// Owning external graph node key used in edge inputs, delta records, and
// algorithm result rows.
struct GraphNodeKey {
  std::variant<int64_t, PgUuid, std::string> value = int64_t{0};

  [[nodiscard]] static GraphNodeKey Int64(int64_t v) noexcept {
    return GraphNodeKey{v};
  }

  [[nodiscard]] static GraphNodeKey Uuid(PgUuid v) noexcept {
    return GraphNodeKey{v};
  }

  [[nodiscard]] static GraphNodeKey Text(std::string v) noexcept {
    return GraphNodeKey{std::move(v)};
  }

  [[nodiscard]] static GraphNodeKey FromView(GraphNodeKeyView view) {
    switch (view.kind()) {
      case GraphNodeKeyKind::INT64:
        return Int64(view.as_int64());
      case GraphNodeKeyKind::UUID:
        return Uuid(view.as_uuid());
      case GraphNodeKeyKind::TEXT:
        return Text(std::string(view.as_text()));
    }
    return Int64(0);
  }

  [[nodiscard]] GraphNodeKeyKind kind() const noexcept {
    switch (value.index()) {
      case 0:
        return GraphNodeKeyKind::INT64;
      case 1:
        return GraphNodeKeyKind::UUID;
      default:
        return GraphNodeKeyKind::TEXT;
    }
  }

  [[nodiscard]] GraphNodeKeyView AsView() const noexcept {
    switch (value.index()) {
      case 0:
        return GraphNodeKeyView::Int64(std::get<int64_t>(value));
      case 1:
        return GraphNodeKeyView::Uuid(std::get<PgUuid>(value));
      default:
        return GraphNodeKeyView::Text(std::get<std::string>(value));
    }
  }

  [[nodiscard]] int64_t as_int64() const { return std::get<int64_t>(value); }
  [[nodiscard]] PgUuid as_uuid() const { return std::get<PgUuid>(value); }
  [[nodiscard]] const std::string& as_text() const {
    return std::get<std::string>(value);
  }

  [[nodiscard]] bool operator==(const GraphNodeKey& other) const noexcept =
      default;
};

// Canonical total order over external graph node keys (`-1`, `0`, `+1`):
//   - `INT64`: signed 64-bit integer order
//   - `UUID`:  unsigned big-endian 16-byte order (`ComparePgUuid`)
//   - `TEXT`:  bytewise unsigned UTF-8 lexicographical order
// Used by `GraphSegmentBuilder` to assign canonical ascending `vid`s and by
// graph algorithms (`neighbors`, `bfs`, `wcc`, `pagerank`, `common_neighbors`)
// to guarantee output determinism independent of internal `vid` compaction.
[[nodiscard]] inline int CompareGraphNodeKeys(GraphNodeKeyView a,
                                              GraphNodeKeyView b) noexcept {
  if (a.kind() != b.kind()) {
    return (static_cast<uint8_t>(a.kind()) < static_cast<uint8_t>(b.kind()))
               ? -1
               : 1;
  }

  switch (a.kind()) {
    case GraphNodeKeyKind::INT64: {
      const int64_t va = a.as_int64();
      const int64_t vb = b.as_int64();
      return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
    }
    case GraphNodeKeyKind::UUID:
      return ComparePgUuid(a.as_uuid(), b.as_uuid());
    case GraphNodeKeyKind::TEXT: {
      const int cmp = a.as_text().compare(b.as_text());
      return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
    }
  }

  return 0;
}

// Converts an external `GraphNodeKeyView` into its canonical SQL `Value`
// (`INT8`, `UUID`, or `TEXT`).
[[nodiscard]] inline Value GraphNodeKeyToSqlValue(GraphNodeKeyView key) {
  switch (key.kind()) {
    case GraphNodeKeyKind::INT64:
      return Value::MakeInt8(key.as_int64());
    case GraphNodeKeyKind::UUID:
      return Value::MakeUuid(key.as_uuid());
    case GraphNodeKeyKind::TEXT:
      return Value::MakeText(std::string(key.as_text()));
  }

  return Value::Null();
}

// Validates and converts a non-NULL SQL `Value` into a `GraphNodeKey` matching
// `expected_kind` (widening `INT4` -> `INT64` transparently). Rejects `NULL`
// and incompatible SQL types with `INVALID_PARAMETER_VALUE`.
[[nodiscard]] inline Result<GraphNodeKey> GraphNodeKeyFromSqlValue(
    const Value& val, GraphNodeKeyKind expected_kind) {
  if (val.IsNull()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph node key cannot be NULL");
  }

  switch (expected_kind) {
    case GraphNodeKeyKind::INT64:
      if (val.Type().id == TypeId::INT8) {
        return GraphNodeKey::Int64(val.GetInt8());
      }
      if (val.Type().id == TypeId::INT4) {
        return GraphNodeKey::Int64(static_cast<int64_t>(val.GetInt4()));
      }
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "expected integer node key for BIGINT graph index");

    case GraphNodeKeyKind::UUID:
      if (val.Type().id == TypeId::UUID) {
        return GraphNodeKey::Uuid(val.GetUuid());
      }
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "expected UUID node key for UUID graph index");

    case GraphNodeKeyKind::TEXT:
      if (val.Type().id == TypeId::TEXT) {
        return GraphNodeKey::Text(val.GetText());
      }
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "expected TEXT node key for TEXT graph index");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "unknown GraphNodeKeyKind");
}

// -----------------------------------------------------------------------------
// Schema Descriptor, Edge Input & Cooperative Algorithm Context
// -----------------------------------------------------------------------------

// Immutable structural descriptor shared by `GraphSegment`, `GraphDeltaStore`,
// `GraphReadView`, and `graph_format` binary headers/manifests.
struct GraphSchemaConfig {
  GraphNodeKeyKind key_kind = GraphNodeKeyKind::INT64;
  bool directed = true;
  bool has_weights = false;
  bool has_labels = false;

  [[nodiscard]] bool operator==(const GraphSchemaConfig&) const noexcept =
      default;
};

// Logical edge record fed into `GraphSegmentBuilder` during initial backfill,
// ephemeral MVCC fallback, or compaction.
struct GraphEdgeInput {
  std::string logical_pk;
  GraphNodeKey src;
  GraphNodeKey dst;
  double weight = 1.0;
  std::optional<std::string> label;
  uint64_t create_ts = 0;
  uint64_t delete_ts = std::numeric_limits<uint64_t>::max();
};

// Lightweight telemetry counters accumulated during graph traversal/analytics
// for `EXPLAIN (ANALYZE, BUFFERS)` (`TableFuncState::FormatTelemetry`).
struct GraphTraversalCounters {
  uint64_t visited_nodes = 0;
  uint64_t expanded_edges = 0;
  uint64_t csr_hits = 0;
  uint64_t delta_hits = 0;
  uint64_t ryow_edges = 0;
  uint32_t parallel_workers = 1;
};

// Per-call resource-governance, cancellation, column-pruning, and telemetry
// context passed into every graph algorithm in `graph_algorithms.hpp`.
struct GraphExecContext {
  // Non-owning operator memory pool (`PhysicalTableFuncSource::tracker_` or
  // test pool). When non-null, all scratch arrays reserve via
  // `TrackedReservation` and fail fast with `53200 OUT_OF_MEMORY` on breach.
  OperatorMemoryPool* memory_pool = nullptr;

  // Optional cooperative MLFQ execution budget (`OnBatchCheckpoint` called
  // periodically so heavy graph traversals yield to OLTP traffic).
  QueryExecutionBudget* budget = nullptr;

  // Optional session cancellation flag polled periodically (`57014`).
  const std::atomic<bool>* cancel_flag = nullptr;

  // Optional `SessionActivity` polled alongside `cancel_flag` so both
  // `pg_cancel_backend()` / `pg_terminate_backend()` and deadline-based
  // `statement_timeout` interrupt long traversals mid-algorithm with `57014`.
  const SessionActivity* activity = nullptr;

  // Hard ceiling from `graph.max_hops` GUC (default 32).
  uint32_t max_hops_limit = 32;

  // Safety ceiling from `graph.max_visited_nodes` GUC (default 1,000,000).
  uint64_t max_visited_nodes = 1'000'000;

  // Driven by `TableFuncInitContext::projected_columns`: when `false`,
  // `GraphBfs` skips constructing per-row `path` node vectors.
  bool materialize_path = true;

  // Optional unified MLFQ scheduler for multi-core clean-segment analytics
  // (`GraphPageRank`, `GraphWcc`). When null or `max_parallel_workers <= 1`,
  // algorithms run strictly single-threaded with zero dispatch overhead.
  CooperativeScheduler* scheduler = nullptr;

  // Intra-algorithm parallel worker ceiling (sourced from session
  // `max_parallel_workers_per_gather`, further clamped by
  // `scheduler->RecommendedParallelWorkers(...)` to protect `L0_OLTP`).
  uint32_t max_parallel_workers = 0;

  // Minimum forward CSR edge-entry count required before spawning parallel
  // workers (prevents thread-dispatch overhead on small graphs; overridable in
  // unit tests for deterministic multi-thread coverage on compact graphs).
  uint64_t parallel_min_edges = 100'000;

  // Optional output counters for `EXPLAIN (ANALYZE, BUFFERS)` telemetry.
  GraphTraversalCounters* counters = nullptr;
};

}  // namespace rocksql
