#pragma once

// =============================================================================
// function/graph_query_provider.hpp — Execution-Free Graph Query Seam
// =============================================================================
//
// Defines the pure-virtual bridge (`GraphQueryProvider`), bind metadata
// (`GraphTableFuncBindData`), and streaming cursor base (`GraphTableFuncState`)
// decoupling SQL graph built-ins in `src/function/builtins/graph.cpp`
// (`rocksql_core`) from `src/graph_index/` and `src/execution/`
// (`rocksql_execution`).
//
// Architecture & Extensibility:
//   - Zero `graph_index/`, `execution/`, `optimizer/`, `parser/`, `binder/`,
//     `ddl/`, `server/`, or `txn/txn.hpp` includes (strictly obeys Rule 2u).
//   - All 4 traversal TVFs (`graph_neighbors`, `graph_bfs`,
//     `graph_shortest_path`, `graph_dijkstra`) and future analytics TVFs
//     (`graph_pagerank`, `graph_wcc`, `graph_common_neighbors`) share one
//     `GraphTableFuncState::NextChunk(DataChunk*)` streaming thunk and one
//     `TableFuncState::FormatTelemetry()` hook inside `PhysicalTableFuncSource`.
//   - Concrete implementations (`ExecGraphQueryAdapter`) are statement-scoped
//     and thread-safe so `LATERAL` `DependentJoinOp` and parallel scalar
//     workers share one pinned `GraphReadView` + RYOW overlay per statement.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "function/table_function.hpp"

namespace rocksql {

class DataChunk;
class Vector;
struct FunctionContext;

// Immutable graph-index bind metadata produced by `src/function/builtins/graph.cpp`
// during `TableFunction::resolve` and threaded through `BoundTableFuncRef` ->
// `LogicalTableFunc` -> `PhysicalTableFuncNode` -> `PhysicalTableFuncSource`.
struct GraphTableFuncBindData final : public TableFuncBindData {
  uint32_t table_id = 0;
  uint32_t index_id = 0;
  uint64_t artifact_id = 0;

  std::string schema_name;
  std::string index_name;

  GraphNodeKeyKind key_kind = GraphNodeKeyKind::INT64;
  bool directed = true;
  bool has_weights = false;
  bool has_labels = false;
};

// Lightweight diagnostic counters surfaced by `GraphQueryProvider::GetCacheStats()`
// for verifying statement-scoped `LATERAL` view reuse and ephemeral MVCC
// fallback behavior without requiring `dynamic_cast`.
struct GraphProviderCacheStats {
  uint64_t cache_hits = 0;
  uint64_t cache_misses = 0;
  uint64_t ephemeral_fallbacks = 0;
};

// Polymorphic streaming cursor base returned by `GraphQueryProvider::Open*`
// methods. Every concrete graph TVF cursor inherits `GraphTableFuncState` so
// `src/function/builtins/graph.cpp` dispatches all graph TVFs through one
// shared `TableFuncScanFn` thunk.
struct GraphTableFuncState : public TableFuncState {
  ~GraphTableFuncState() override = default;

  // Populates the next batch (up to `kStandardVectorSize` rows) into `chunk`,
  // returning `true` when rows were emitted or `false` upon exhaustion.
  [[nodiscard]] virtual Result<bool> NextChunk(DataChunk* chunk) = 0;
};

// Pure-virtual runtime service exposed via `FunctionContext::graph_provider`
// and implemented by `ExecGraphQueryAdapter` in `src/execution/`.
class GraphQueryProvider {
 public:
  virtual ~GraphQueryProvider() = default;

  // --- Table-Valued Traversal Cursors ----------------------------------------

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>>
  OpenNeighbors(const GraphTableFuncBindData& bind, const Value& node_id,
                GraphDirection dir, std::optional<std::string_view> label,
                const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>> OpenBfs(
      const GraphTableFuncBindData& bind, const Value& start_id,
      int32_t max_hops, GraphDirection dir,
      std::optional<std::string_view> label, const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>>
  OpenShortestPath(const GraphTableFuncBindData& bind, const Value& src_id,
                   const Value& dst_id, int32_t max_hops, GraphDirection dir,
                   std::optional<std::string_view> label,
                   const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>>
  OpenDijkstra(const GraphTableFuncBindData& bind, const Value& src_id,
               const Value& dst_id, std::optional<double> max_weight,
               GraphDirection dir, std::optional<std::string_view> label,
               const FunctionContext& ctx) = 0;

  // --- Table-Valued Analytics Cursors ----------------------------------------

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>>
  OpenPageRank(const GraphTableFuncBindData& bind, double damping,
               int32_t max_iters, double tolerance, bool weighted,
               const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>> OpenWcc(
      const GraphTableFuncBindData& bind, const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Result<std::unique_ptr<GraphTableFuncState>>
  OpenCommonNeighbors(const GraphTableFuncBindData& bind, const Value& node_a,
                      const Value& node_b, GraphDirection dir,
                      std::optional<std::string_view> label,
                      const FunctionContext& ctx) = 0;

  // --- Scalar Traversal & Analytics Queries ----------------------------------

  // Returns exact live degree of `node_id` (`std::nullopt` when `node_id` is
  // SQL `NULL`, `0` when `node_id` is non-NULL but absent from all live edges).
  [[nodiscard]] virtual Result<std::optional<int64_t>> EvalDegree(
      std::string_view raw_index_name, const Value& node_id, GraphDirection dir,
      std::optional<std::string_view> label, const FunctionContext& ctx) = 0;

  // Returns whether `dst_id` is reachable from `src_id` within `max_hops`
  // (`std::nullopt` when either endpoint is SQL `NULL`).
  [[nodiscard]] virtual Result<std::optional<bool>> EvalReachable(
      std::string_view raw_index_name, const Value& src_id, const Value& dst_id,
      int32_t max_hops, GraphDirection dir,
      std::optional<std::string_view> label, const FunctionContext& ctx) = 0;

  // Returns exact distinct-neighbor Jaccard similarity in `[0.0, 1.0]`
  // (`std::nullopt` when either endpoint is SQL `NULL`; `0.0` when either
  // non-NULL node is absent or has zero matching neighbors).
  [[nodiscard]] virtual Result<std::optional<double>> EvalJaccard(
      std::string_view raw_index_name, const Value& node_a, const Value& node_b,
      GraphDirection dir, std::optional<std::string_view> label,
      const FunctionContext& ctx) = 0;

  // --- Vectorized Chunk Scalar Evaluators ------------------------------------
  //
  // Evaluate `count` rows in one call so statement-scoped index pinning,
  // constant `dir`/`label`/`max_hops` validation, `GraphLabelFilter`
  // preparation, and scoped `OperatorMemoryPool` setup occur strictly ONCE per
  // chunk instead of per row, reading `UnifiedVectorFormat` inputs and writing
  // directly into `out`'s typed flat storage without `Value` boxing.
  //
  // Optional argument pointers (`dir_vec`, `label_vec`, `max_hops_vec`) may be
  // `nullptr` when omitted at the SQL call site.

  [[nodiscard]] virtual Status EvalDegreeChunk(std::string_view raw_index_name,
                                               const Vector& node_ids,
                                               const Vector* dir_vec,
                                               const Vector* label_vec,
                                               size_t count, Vector* out,
                                               const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Status EvalReachableChunk(
      std::string_view raw_index_name, const Vector& src_ids,
      const Vector& dst_ids, const Vector* max_hops_vec, const Vector* dir_vec,
      const Vector* label_vec, size_t count, Vector* out,
      const FunctionContext& ctx) = 0;

  [[nodiscard]] virtual Status EvalJaccardChunk(
      std::string_view raw_index_name, const Vector& node_a_vec,
      const Vector& node_b_vec, const Vector* dir_vec, const Vector* label_vec,
      size_t count, Vector* out, const FunctionContext& ctx) = 0;

  // --- Observability ---------------------------------------------------------

  [[nodiscard]] virtual GraphProviderCacheStats GetCacheStats() const noexcept {
    return {};
  }
};

// Returns `true` iff `name` (canonical lowercase SQL function name) is one of
// the 10 built-in native CSR/CSC graph table or scalar functions (6 core
// traversal functions + 4 analytics functions).
//
// Single canonical predicate shared across `optimizer` (`PointPlanner`),
// `execution` (`PipelineBuilder`), and `server` (`MdlExtractor`,
// `PlanCacheManager`, `IsLockFreeAdminSelect`) so every layer stays in strict
// lockstep with zero duplicate name lists.
[[nodiscard]] inline constexpr bool IsGraphQueryBuiltinName(
    std::string_view name) noexcept {
  return name == "graph_neighbors" || name == "graph_bfs" ||
         name == "graph_shortest_path" || name == "graph_dijkstra" ||
         name == "graph_pagerank" || name == "graph_wcc" ||
         name == "graph_common_neighbors" || name == "graph_degree" ||
         name == "graph_reachable" || name == "graph_jaccard";
}

}  // namespace rocksql
