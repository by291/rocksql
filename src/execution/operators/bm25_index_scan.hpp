#pragma once

// =============================================================================
// execution/operators/bm25_index_scan.hpp — Multi-Version BM25F WAND/Filter Scan
// =============================================================================
//
// Declares `PhysicalBm25IndexScan`, the vectorized leaf `PhysicalSource`
// executing `PhysicalBm25IndexScanNode`:
//   - Evaluates the query expression once and parses it using the index's
//     configured `TextTokenizerKind` (`standard`, `english`, `simple`, or
//     `jieba`).
//   - Registers SSI range locks when running under `SERIALIZABLE` isolation.
//   - Performs bounded `TextIndexManager::WaitForVisibleTs` catch-up (triggering
//     single-flight cold-index reload when `EVICTED`).
//   - Overlays uncommitted Read-Your-Own-Writes (`TxnWriteBuffer`) mutations in
//     `O(W)` time and computes exact point-in-time `EffectiveBm25Stats`
//     `(N, avgdl, term_idfs)` across `Bm25Segment + TextDeltaStore + RYOW`.
//   - Executes Block-Max WAND Top-K search (`ordered_by_score == true`) with
//     live `UpdateMinScoreThreshold` pruning after batched `MultiGet` MVCC and
//     residual filter verification, OR unordered filter streaming
//     (`ordered_by_score == false`, including zero-column `COUNT(*)` fast path).
//   - Preserves `!require_match` plan invariance: when `ordered_by_score` runs
//     without a matching `WHERE` filter and fewer than `limit + offset` rows
//     match (or query is NULL / has no positive terms), falls back to exact scan
//     to pad remaining slots with non-matching rows identically to `SeqScan +
//     TopN`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/text_query.hpp"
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

class PhysicalBm25IndexScan final : public PhysicalSource {
 public:
  PhysicalBm25IndexScan(std::shared_ptr<const TableCatalogEntry> table,
                        IndexCatalogEntry index,
                        std::vector<uint32_t> indexed_col_indices,
                        std::unique_ptr<PhysicalExpr> query_expr,
                        bool ordered_by_score, bool require_match,
                        uint64_t limit, uint64_t offset,
                        std::vector<uint32_t> projected_col_indices,
                        bool emit_score_col,
                        std::unique_ptr<PhysicalExpr> residual_filter,
                        const Transaction* txn, const ExecContext* exec_ctx,
                        detail::PipelineTelemetryTable* telemetry = nullptr,
                        const PhysicalPlanNode* plan_node = nullptr);

  ~PhysicalBm25IndexScan() noexcept override = default;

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
    bool score_is_null = false;
    double score = 0.0;
    std::string logical_pk;
  };

  // Strict weak ordering matching PostgreSQL `ORDER BY score DESC NULLS LAST`
  // (`higher finite score first`, `non-NULL before NULL`, deterministic
  // ascending `logical_pk` tie-breaker).
  [[nodiscard]] static bool ResultRowBetter(const ResultRow& a,
                                            const ResultRow& b) noexcept;

  [[nodiscard]] Status ExecuteSearch();

  // Scans the table prefix via `txn_->ScanPrefix`, applies `residual_filter_`,
  // computes exact corpus-IDF BM25F scores over all live rows, and preserves
  // exact `require_match_` and `ordered_by_score_` SQL semantics.
  [[nodiscard]] Status ExecuteExactFallback(
      bool query_is_null, const text_query::ParsedBm25Query& parsed_query);

  // Verifies a batch of `(logical_pk, score)` candidates via `txn_->MultiGet`,
  // applies `residual_filter_`, and appends surviving rows into `*accepted`.
  [[nodiscard]] Status VerifyCandidateBatch(
      std::string_view tbl_prefix,
      const std::vector<std::pair<std::string, double>>& batch,
      std::vector<ResultRow>* accepted);

  void FlushTelemetry() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  IndexCatalogEntry index_;
  std::vector<uint32_t> indexed_col_indices_;
  std::unique_ptr<PhysicalExpr> query_expr_;
  bool ordered_by_score_ = true;
  bool require_match_ = true;
  uint64_t limit_ = 0;
  uint64_t offset_ = 0;
  std::vector<uint32_t> projected_col_indices_;
  bool emit_score_col_ = false;
  // Declared BEFORE `filter_exec_` so `filter_exec_` destructs first.
  std::unique_ptr<PhysicalExpr> residual_filter_;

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
  uint64_t blocks_visited_ = 0;
  uint64_t blocks_skipped_ = 0;
  uint64_t docs_scored_ = 0;
  uint64_t delta_scanned_ = 0;
  uint64_t mvcc_filtered_ = 0;
  uint64_t filter_rejected_ = 0;
  bool fallback_exact_ = false;
};

}  // namespace rocksql
