#pragma once

// =============================================================================
// execution/operators/vector_index_scan.hpp — Multi-Version HNSW Top-K Scan
// =============================================================================
//
// Declares `PhysicalVectorIndexScan`, the vectorized leaf `PhysicalSource`
// executing `PhysicalVectorIndexScanNode`:
//   - Evaluates the query vector expression once and validates dimension
//     (`22000 data_exception` on mismatch) and zero-norm / NULL edge cases.
//   - Registers SSI range locks when running under `SERIALIZABLE` isolation.
//   - Performs bounded `VectorIndexManager::WaitForVisibleTs` catch-up so
//     committed writes visible at `txn->read_ts()` are reflected in the graph
//     or delta store before searching.
//   - Overlays uncommitted Read-Your-Own-Writes (`TxnWriteBuffer`) mutations
//     in `O(W)` time (0 cost when the transaction has no writes on the table).
//   - Executes stateful iterative filtered HNSW search (`off`, `relaxed_order`,
//     or `strict_order`), batched `Transaction::MultiGet` MVCC verification,
//     residual SQL filter evaluation, and exact SIMD distance reranking.
//   - Enforces nullable-column plan invariance: if `!col_is_not_null` and
//     fewer than `limit + offset` non-NULL rows match, transparently falls back
//     to exact scan + bounded TopN so `NULL`-vector rows are preserved
//     (`NULLS LAST`) identically to `SeqScan + TopN`.
//   - Transparently falls back to exact scan + bounded TopN whenever the index
//     is missing, evicted, resyncing, or catch-up times out.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

class Transaction;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

class PhysicalVectorIndexScan final : public PhysicalSource {
 public:
  PhysicalVectorIndexScan(
      std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
      uint32_t indexed_col_idx, VectorDistanceMetric metric, uint16_t dim,
      std::unique_ptr<PhysicalExpr> query_vec_expr, uint64_t limit,
      uint64_t offset, std::vector<uint32_t> projected_col_indices,
      bool emit_distance_col, std::unique_ptr<PhysicalExpr> residual_filter,
      bool col_is_not_null, const Transaction* txn, const ExecContext* exec_ctx,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* plan_node = nullptr);

  ~PhysicalVectorIndexScan() noexcept override = default;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] size_t PreferredBatchCapacity() const noexcept override;

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

  void Close() noexcept override;

 private:
  struct ResultRow {
    std::vector<Value> projected_vals;
    bool metric_is_null = false;
    double metric = 0.0;
    std::string logical_pk;
  };

  // Strict weak ordering matching PostgreSQL `ORDER BY dist ASC NULLS LAST`
  // (`finite < NaN < NULL`, deterministic `logical_pk` tie-breaker).
  [[nodiscard]] static bool ResultRowLess(const ResultRow& a,
                                          const ResultRow& b) noexcept;

  [[nodiscard]] Result<double> ComputeExactDistance(
      std::span<const float> row_vec, std::span<const float> query_vec) const;

  [[nodiscard]] Status ExecuteSearch();

  // Scans the table prefix via `txn_->ScanPrefix`, applies `residual_filter`,
  // and keeps a bounded `limit + offset` TopN heap matching exact SQL order.
  [[nodiscard]] Status ExecuteExactFallback(bool query_is_null,
                                            std::span<const float> query_vec);

  // Verifies a batch of candidate `logical_pk`s via `txn_->MultiGet`, applies
  // `residual_filter`, computes exact SIMD distance, and appends surviving
  // `ResultRow`s into `*accepted`.
  [[nodiscard]] Status VerifyCandidateBatch(
      std::string_view tbl_prefix, const std::vector<std::string>& batch_pks,
      std::span<const float> query_vec, std::vector<ResultRow>* accepted);

  void FlushTelemetry() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  IndexCatalogEntry index_;
  uint32_t indexed_col_idx_ = 0;
  VectorDistanceMetric metric_ = VectorDistanceMetric::L2;
  uint16_t dim_ = 0;
  std::unique_ptr<PhysicalExpr> query_vec_expr_;
  uint64_t limit_ = 0;
  uint64_t offset_ = 0;
  std::vector<uint32_t> projected_col_indices_;
  bool emit_distance_col_ = false;
  // Declared BEFORE `filter_exec_` so `filter_exec_` destructs first.
  std::unique_ptr<PhysicalExpr> residual_filter_;
  bool col_is_not_null_ = false;

  const Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;

  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<LogicalType> output_types_;
  std::unique_ptr<ExpressionExecutor> filter_exec_;

  bool executed_ = false;
  bool telemetry_flushed_ = false;
  std::vector<ResultRow> results_;
  size_t emit_pos_ = 0;

  // Per-execution telemetry counters reported to `EXPLAIN (ANALYZE, BUFFERS)`.
  uint64_t hnsw_visited_ = 0;
  uint64_t delta_scanned_ = 0;
  uint64_t mvcc_filtered_ = 0;
  uint64_t filter_rejected_ = 0;
  bool fallback_exact_ = false;
};

}  // namespace rocksql
