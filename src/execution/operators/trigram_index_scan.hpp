#pragma once

// =============================================================================
// execution/operators/trigram_index_scan.hpp — MVCC Trigram Inverted Index Scan
// =============================================================================
//
// Declares `PhysicalTrigramIndexScan`, the vectorized leaf `PhysicalSource`
// executing `PhysicalTrigramIndexScanNode` (`USING trigram`):
//   - `PATTERN_FILTER`: evaluates constant or parameterized (`$1`) `LIKE`,
//     `ILIKE`, `~`, and `~*` predicates via rarest-first Leapfrog/Galloping
//     `TrigramDnfCursor` + `TextDeltaStore` + RYOW, then verifies every live
//     candidate row against the exact `residual_filter_` (`MatchLike` /
//     `CompiledPosixRegex`). Pre-validates regex patterns via
//     `CompiledPosixRegex::Compile`, falling back to exact scan on invalid
//     regexes so `2201B` maintains 100% empty-table / all-NULL parity.
//   - `SIMILARITY_FILTER` & `SIMILARITY_TOPK`: evaluates exact Jaccard
//     `similarity(col, query)` via WAND / T-occurrence `TrigramSimilarityCursor`
//     + `TextDeltaStore` + RYOW with live Top-K threshold pruning and exact
//     zero-similarity / `NULL` padding fallback when `!require_match_`.
//   - Registers `SERIALIZABLE` SSI range locks and performs bounded
//     `TextIndexManager::WaitForVisibleTs` catch-up (with single-flight cold
//     reload on `EVICTED`), transparently falling back to `txn_->ScanPrefix`
//     whenever an index is unavailable or out of snapshot range.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/trigram_query.hpp"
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

class PhysicalTrigramIndexScan final : public PhysicalSource {
 public:
  PhysicalTrigramIndexScan(
      std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
      uint32_t indexed_col_idx, TrigramScanMode mode,
      std::vector<std::vector<TrigramPatternAtom>> pattern_dnf,
      std::unique_ptr<PhysicalExpr> query_expr,
      std::unique_ptr<PhysicalExpr> threshold_expr, bool threshold_inclusive,
      bool require_match, uint64_t limit, uint64_t offset,
      std::vector<uint32_t> projected_col_indices, bool emit_similarity_col,
      std::unique_ptr<PhysicalExpr> residual_filter, const Transaction* txn,
      const ExecContext* exec_ctx,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* plan_node = nullptr);

  ~PhysicalTrigramIndexScan() noexcept override = default;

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
    bool sim_is_null = false;
    double similarity = 0.0;
    std::string logical_pk;
  };

  // Strict weak ordering matching PostgreSQL `ORDER BY similarity DESC NULLS
  // LAST` (`non-NULL before NULL`, higher similarity first, deterministic
  // ascending `logical_pk` tie-breaker).
  [[nodiscard]] static bool ResultRowBetter(const ResultRow& a,
                                            const ResultRow& b) noexcept;

  [[nodiscard]] Status ExecuteSearch();
  [[nodiscard]] Status ExecutePatternSearch();
  [[nodiscard]] Status ExecuteSimilaritySearch();

  // Exact `txn_->ScanPrefix` fallback for `PATTERN_FILTER` mode.
  [[nodiscard]] Status ExecuteExactFallbackPattern();

  // Exact `txn_->ScanPrefix` fallback for `SIMILARITY_FILTER` /
  // `SIMILARITY_TOPK` modes.
  [[nodiscard]] Status ExecuteExactFallbackSimilarity(
      bool query_is_null, std::string_view query_text,
      std::optional<double> min_threshold, bool threshold_inclusive);

  // Verifies a batch of `(logical_pk, similarity)` candidates via
  // `txn_->MultiGet`, applies `residual_filter_`, and appends surviving rows
  // into `*accepted`.
  [[nodiscard]] Status VerifyCandidateBatch(
      std::string_view tbl_prefix,
      const std::vector<std::pair<std::string, double>>& batch,
      std::vector<ResultRow>* accepted);

  void FlushTelemetry() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  IndexCatalogEntry index_;
  uint32_t indexed_col_idx_ = 0;
  TrigramScanMode mode_ = TrigramScanMode::PATTERN_FILTER;
  std::vector<std::vector<TrigramPatternAtom>> pattern_dnf_;
  std::unique_ptr<PhysicalExpr> query_expr_;
  std::unique_ptr<PhysicalExpr> threshold_expr_;
  bool threshold_inclusive_ = true;
  bool require_match_ = true;
  uint64_t limit_ = 0;
  uint64_t offset_ = 0;
  std::vector<uint32_t> projected_col_indices_;
  bool emit_similarity_col_ = false;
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
