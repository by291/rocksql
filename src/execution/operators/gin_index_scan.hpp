#pragma once

// =============================================================================
// execution/operators/gin_index_scan.hpp — Streaming Inline GIN Index Scan
// =============================================================================
//
// Declares `PhysicalGinIndexScan`, the streaming leaf `PhysicalSource`
// executing `PhysicalGinIndexScanNode` (`USING gin` in RocksDB `cf_index`):
//   - Evaluates `gin_expr_` (including dynamic `$1` parameters) once on first
//     `GetData()`, compiles it into a simplified `jsonb::GinQueryNode` tree,
//     and dispatches cleanly across:
//       * `EMPTY_MATCH`: 0-row short-circuit.
//       * `FULL_SCAN_REQUIRED`: transparent streaming `cf_data` scan through
//         `residual_filter_` (guarantees 100% parity when `$1 = '{}'::jsonb`
//         or an `OR` exceeds the 64-cursor budget).
//       * `TERM` / `AND` / `OR`: streaming `GinPkCursor` tree (`TermCursor` +
//         Leapfrog/Zig-Zag `AndCursor` + deduplicated min-heap `OrCursor`) in
//         O(M) memory without buffering posting lists.
//   - Each `TermCursor` opens `txn_->ScanRange(term_prefix, term_upper, ...)`
//     which acquires the full SSI `SIRead` range lock over `[term_prefix,
//     term_upper)` — including empty posting lists — before performing O(log N)
//     monotonic `TxnIterator::Seek()` jumps strictly inside the locked range.
//   - Fetches candidate base rows in batches of `kGinBatchSize = 1024` via
//     `txn_->MultiGet()`, decodes only `fetch_col_indices_`, runs vectorized
//     `residual_filter_` exact recheck, and projects `projected_col_indices_`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_gin.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

class Transaction;
class TxnIterator;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

class PhysicalGinIndexScan final : public PhysicalSource {
 public:
  // Streaming cursor interface yielding strictly ascending encoded PK suffixes
  // from a GIN posting list (`TermCursor`) or boolean composition (`AndCursor`
  // / `OrCursor`).
  class GinPkCursor {
   public:
    virtual ~GinPkCursor() = default;

    [[nodiscard]] virtual Status Open() = 0;
    [[nodiscard]] virtual Status Next() = 0;
    [[nodiscard]] virtual Status Seek(std::string_view target_pk) = 0;
    [[nodiscard]] virtual bool Valid() const noexcept = 0;
    [[nodiscard]] virtual std::string_view CurrentPk() const noexcept = 0;
  };

  static constexpr size_t kGinBatchSize = 1024;

  PhysicalGinIndexScan(std::shared_ptr<const TableCatalogEntry> table,
                       IndexCatalogEntry index, GinScanExpr gin_expr,
                       std::vector<uint32_t> projected_col_indices,
                       std::vector<uint32_t> fetch_col_indices,
                       std::unique_ptr<PhysicalExpr> residual_filter,
                       const Transaction* txn, const ExecContext* exec_ctx,
                       detail::PipelineTelemetryTable* telemetry = nullptr,
                       const PhysicalPlanNode* plan_node = nullptr,
                       std::vector<uint8_t> skip_detoast_columns = {});

  ~PhysicalGinIndexScan() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] size_t PreferredBatchCapacity() const noexcept override {
    return kGinBatchSize;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

  void Close() noexcept override;

 private:
  [[nodiscard]] Status InitializeOnce();
  [[nodiscard]] Result<jsonb::GinQueryNode> EvalGinScanExpr(
      const GinScanExpr& expr, GinOpClassKind opclass,
      const DataChunk& empty_one_row);
  [[nodiscard]] std::unique_ptr<GinPkCursor> BuildCursorTree(
      const jsonb::GinQueryNode& node, uint32_t read_sid);

  // Pulls up to `kGinBatchSize` candidate rows (from `root_cursor_` or
  // `fallback_iter_`), applies vectorized `residual_filter_`, and populates
  // `*chunk` with surviving projected rows.
  [[nodiscard]] Result<SourceResult> PullCursorBatch(DataChunk* chunk);
  [[nodiscard]] Result<SourceResult> PullFallbackBatch(DataChunk* chunk);
  [[nodiscard]] Status FilterAndProjectBatch(
      const std::vector<std::string_view>& live_payloads, DataChunk* out);

  void FlushTelemetry() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  IndexCatalogEntry index_;
  GinScanExpr gin_expr_;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<uint32_t> fetch_col_indices_;
  std::unique_ptr<PhysicalExpr> residual_filter_;

  const Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;

  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> output_types_;
  uint32_t read_sid_ = 0;

  bool initialized_ = false;
  bool exhausted_ = false;
  bool fallback_exact_ = false;
  bool telemetry_flushed_ = false;

  std::unique_ptr<GinPkCursor> root_cursor_;
  std::unique_ptr<TxnIterator> fallback_iter_;

  // Reusable per-batch buffers to keep steady-state heap allocations minimal.
  DataChunk eval_batch_chunk_;
  std::vector<std::string> multiget_keys_;
  std::vector<std::string> fallback_payload_buf_;

  // Telemetry counters flushed once on exhaustion / `Close()`.
  uint64_t gin_seeks_ = 0;
  uint64_t gin_postings_ = 0;
  uint64_t gin_candidates_ = 0;
  uint64_t gin_recheck_filtered_ = 0;
  std::vector<uint8_t> skip_detoast_columns_;
  uint64_t toast_fetches_ = 0;
  uint64_t toast_bytes_read_ = 0;
};

}  // namespace rocksql
