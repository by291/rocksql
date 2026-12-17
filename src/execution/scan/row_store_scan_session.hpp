#pragma once

// =============================================================================
// execution/scan/row_store_scan_session.hpp — RocksDB Row-Store TableScanSession
// =============================================================================
//
// Implements the format-agnostic vectorized `TableScanSession` contract over
// the authoritative transactional RocksDB row store (`TxnIterator`):
//   - Sequential MVCC scans (`txn->ScanRange`) with dynamic MLFQ cache-bypass
//     demotion (`fill_cache = false` reopening at the next unread key).
//   - Parallel Mode A (`DynamicRangeQueue` work-stealing over balanced
//     interior-bisected SST split keys, `txn->ScanRangeNoSsi`).
//   - Parallel Mode B (mutex-guarded shared `TxnIterator` handing raw payloads
//     to lock-free parallel worker decode).
//   - Leading-PK Min/Max Runtime Filter key-range narrowing and instant 0-seek
//     disjoint range short-circuiting.
//   - Upgraded two-stage late materialization: Stage-1 evaluates pushed
//     predicates inline BEFORE copying raw wide row bytes into `RawRowArena`,
//     so rejected rows never decode or copy unprojected/deferred wide payload
//     columns; Stage-2 decodes deferred late columns strictly for survivors.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/perf_profiler.hpp"
#include "execution/scan/range_split.hpp"
#include "execution/scan/table_scan_session.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/scan_options.hpp"

namespace rocksql {

class TxnIterator;

// Execution-layer options configuring `RowStoreScanSession` beyond the
// storage-agnostic `TableScanRequest` contract.
struct RowStoreScanOptions {
  const ExecContext* exec_ctx = nullptr;
  // Optional non-owning complex residual `PhysicalExpr` evaluated after pushed
  // predicates and Runtime Filters (must outlive the scan session).
  const PhysicalExpr* residual_filter = nullptr;
  // Additional projected output slots referenced by composite Runtime Filters
  // so two-stage late materialization decodes them in Stage 1.
  std::vector<uint32_t> extra_early_output_slots;
  // Optional per-table-column skip-detoast mask (`size() == table->columns.size()`)
  // used on `UPDATE` target scans so unmodified external TOAST columns perform
  // zero `cf_blob` reads.
  std::vector<uint8_t> skip_detoast_columns;

  ScanReadOptions initial_read_opts = kOltpScanReadOptions;
  bool has_read_opts_override = false;
  bool allow_dynamic_wait = true;
  bool is_parallel_request = false;
  uint32_t requested_workers = 1;
  double estimated_rows = 0.0;

  bool collect_perf = false;
  bool time_filter = false;
};

// Aggregated RocksDB profiling and disjoint scan-vs-filter metrics recorded by
// `RowStoreScanSession` for `EXPLAIN (ANALYZE, BUFFERS)` reporting.
struct RowStoreSessionMetrics {
  uint64_t scan_rows = 0;
  double scan_ms = 0.0;
  uint64_t filter_rows = 0;
  double filter_ms = 0.0;
  RocksPerfAccum perf_accum;
  uint64_t toast_fetches = 0;
  uint64_t toast_bytes_read = 0;
};

// RocksDB transactional row-store implementation of `TableScanSession`.
class RowStoreScanSession final : public TableScanSession {
 public:
  // Descriptor for one raw row payload stored inside `RawRowArena`.
  struct RawRowSpan {
    size_t offset = 0;
    size_t length = 0;
  };

  // Reusable contiguous byte arena replacing per-row `std::vector<std::string>`
  // allocations in sequential Path A and parallel Mode A/B scans. Backed by
  // `TrackedByteBuffer` (`NON_SPILLABLE`) and capped to retain at most 256 KiB
  // across chunks while keeping copied row payloads 100% safe against
  // `TxnIterator::Value()` invalidation across `Next()` (including `BACKWARD`
  // and spilled iterators).
  struct RawRowArena {
    static constexpr size_t kMaxRetainedBytes = 256u * 1024u;
    static constexpr size_t kSmallBufferBytes = 64u * 1024u;

    explicit RawRowArena(OperatorMemoryPool* pool = nullptr) noexcept
        : bytes(pool), spans_res(pool) {}
    ~RawRowArena() noexcept { Release(); }

    RawRowArena(const RawRowArena&) = delete;
    RawRowArena& operator=(const RawRowArena&) = delete;
    RawRowArena(RawRowArena&&) = default;
    RawRowArena& operator=(RawRowArena&&) = default;

    TrackedByteBuffer bytes;
    std::vector<RawRowSpan> spans;
    TrackedReservation spans_res;

    void Clear() noexcept {
      if (!bytes.empty()) {
        Status st = bytes.Resize(0u);
        (void)st;
      }
      if (bytes.capacity() > kMaxRetainedBytes) {
        bytes.ShrinkToFit(kMaxRetainedBytes);
      }
      spans.clear();
    }

    void Release() noexcept {
      std::vector<RawRowSpan>().swap(spans);
      spans_res.Reset();
      bytes.Reset();
    }

    [[nodiscard]] Status ReserveRows(size_t max_rows) {
      if (max_rows > spans.capacity()) {
        const uint64_t need =
            static_cast<uint64_t>(max_rows) * sizeof(RawRowSpan);
        if (need > spans_res.reserved_bytes()) {
          const uint64_t delta = need - spans_res.reserved_bytes();
          if (Status st = spans_res.TryAdd(delta); !st.ok()) {
            // Keep small <= 64 KiB scan row-span tables resilient even when
            // concurrent SpillStream scratch buffers transiently exhaust the
            // OLAP cap, while strictly accounting every byte on the pool.
            if (need <= kSmallBufferBytes) {
              spans_res.ForceAdd(delta);
            } else {
              return st;
            }
          }
        }
        spans.reserve(max_rows);
      }
      return Status::Ok();
    }

    [[nodiscard]] Status Append(std::string_view sv) {
      const size_t off = bytes.size();
      const size_t need = off + sv.size();
      if (need > bytes.capacity()) {
        const size_t doubled = bytes.capacity() * 2u;
        const size_t grow =
            std::max<size_t>(need, std::max<size_t>(4096u, doubled));
        Status st = bytes.Reserve(grow, /*force=*/false);
        if (!st.ok() && grow > need) {
          st = bytes.Reserve(need, /*force=*/false);
        }
        if (!st.ok() && need <= kSmallBufferBytes) {
          st = bytes.Reserve(need, /*force=*/true);
        }
        if (!st.ok()) {
          return st;
        }
      }
      if (spans.size() == spans.capacity()) {
        const size_t next_cap = std::max<size_t>(64u, spans.capacity() * 2u);
        if (Status st = ReserveRows(next_cap); !st.ok()) {
          return st;
        }
      }
      if (!sv.empty()) {
        // Resize before memcpy because `TrackedByteBuffer::Resize` zeroes the
        // newly exposed `[old_size, need)` tail.
        Status st = bytes.Resize(need);
        (void)st;
        std::memcpy(bytes.data() + off, sv.data(), sv.size());
      }
      spans.push_back(RawRowSpan{off, sv.size()});
      return Status::Ok();
    }

    [[nodiscard]] size_t size() const noexcept { return spans.size(); }
    [[nodiscard]] bool empty() const noexcept { return spans.empty(); }

    [[nodiscard]] std::string_view Row(size_t i) const noexcept {
      const RawRowSpan s = spans[i];
      if (s.length == 0u || bytes.data() == nullptr) {
        return std::string_view{};
      }
      return std::string_view(
          reinterpret_cast<const char*>(bytes.data() + s.offset), s.length);
    }
  };

  explicit RowStoreScanSession(RowStoreScanOptions opts = {}) noexcept;
  ~RowStoreScanSession() noexcept override;

  RowStoreScanSession(const RowStoreScanSession&) = delete;
  RowStoreScanSession& operator=(const RowStoreScanSession&) = delete;
  RowStoreScanSession(RowStoreScanSession&&) = delete;
  RowStoreScanSession& operator=(RowStoreScanSession&&) = delete;

  [[nodiscard]] Status Open(const TableScanRequest& req) override;

  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return !preserve_order_;
  }

  [[nodiscard]] size_t RecommendedWorkers(
      size_t max_workers) const noexcept override;

  [[nodiscard]] Status OpenWorker(size_t worker_id,
                                  size_t num_workers) override;

  [[nodiscard]] Status NextChunk(size_t worker_id, DataChunk* out) override;

  void CloseWorker(size_t worker_id) noexcept override;

  [[nodiscard]] TableScanTelemetry Telemetry() const override;

  void Close() noexcept override;

  [[nodiscard]] bool IsShortCircuited() const noexcept {
    return short_circuited_;
  }

  // Inspection helpers for Mode A vs Mode B parallel morsel testing.
  [[nodiscard]] bool UsingRangeMorsels() const noexcept {
    return mode_ == Mode::PARALLEL_MODE_A;
  }

  [[nodiscard]] size_t PendingRangeCount() const noexcept {
    return (mode_ == Mode::PARALLEL_MODE_A) ? range_queue_.PendingSize() : 0u;
  }

  // Returns aggregated RocksDB perf counters and disjoint scan/filter metrics
  // across closed and active workers.
  [[nodiscard]] RowStoreSessionMetrics Metrics() const;

 private:
  enum class Mode : uint8_t {
    SERIAL = 0,
    PARALLEL_MODE_A = 1,
    PARALLEL_MODE_B = 2,
  };

  struct FetchedBatch {
    size_t row_count = 0;
    size_t rows_rejected_inline = 0;
    bool early_already_decoded = false;
    bool exhausted = false;
  };

  // Binds one `PushedColumnPredicate` to its decoded evaluation slot (either a
  // projected output slot in `out` or an extra Stage-1 scratch slot).
  struct BoundPushedPred {
    size_t pred_idx = 0;
    uint32_t slot_idx = 0;
    bool in_extra_scratch = false;
  };

  struct WorkerState {
    explicit WorkerState(const ExecContext* exec_ctx,
                         const PhysicalExpr* residual_filter);
    ~WorkerState() noexcept;

    bool opened = false;
    size_t worker_id = 0;

    // Declared before `raw_arena` so tracked memory releases before pool teardown.
    OperatorMemoryPool tracker;
    RawRowArena raw_arena;
    ExpressionExecutor filter_exec;
    SelectionVector filter_sel;
    DataChunk extra_stage1_chunk;

    // Mode A worker-local range iterator state.
    std::unique_ptr<TxnIterator> range_iter;
    std::string local_end;
    uint64_t rows_in_range = 0;
    bool range_active = false;
    bool range_iter_fill_cache = false;

    // Cooperative workload budget checkpoint state.
    int64_t budget_last_clock_ns = 0;
    uint32_t budget_chunk_counter = 0;

    // Worker-local telemetry & RocksDB perf accumulators (merged on close).
    TableScanTelemetry telemetry{};
    RowStoreSessionMetrics metrics{};
  };

  [[nodiscard]] Status CheckCancelled() const;
  void BuildLateMatPlan();
  [[nodiscard]] Status EnsureSerialIterOpen();
  [[nodiscard]] Result<FetchedBatch> FetchSerialBatch(WorkerState* w,
                                                      DataChunk* dst,
                                                      size_t cap);
  [[nodiscard]] Status EnsureModeARangeValid(WorkerState* w);
  [[nodiscard]] Result<FetchedBatch> FetchModeABatch(WorkerState* w,
                                                     DataChunk* dst,
                                                     size_t cap);
  [[nodiscard]] Result<FetchedBatch> FetchModeBBatch(WorkerState* w,
                                                     size_t cap);
  [[nodiscard]] bool EvalInlinePushedPreds(const DataChunk& dst,
                                           const DataChunk& extra_chunk,
                                           size_t row_pos) const;
  [[nodiscard]] Result<bool> ExecuteTwoStageBatch(WorkerState* w,
                                                  const FetchedBatch& batch,
                                                  DataChunk* chunk,
                                                  double* call_filter_ms);
  [[nodiscard]] Result<bool> FinishSingleStageChunk(WorkerState* w,
                                                    const FetchedBatch& batch,
                                                    DataChunk* chunk,
                                                    double* call_filter_ms);
  void ReleaseWorkerResources(WorkerState* w) noexcept;
  void MergeWorkerStatsLocked(const WorkerState& w) noexcept;

  RowStoreScanOptions opts_;
  bool opened_ = false;
  bool short_circuited_ = false;
  Mode mode_ = Mode::SERIAL;

  std::shared_ptr<const TableCatalogEntry> table_;
  const Transaction* txn_ = nullptr;
  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> output_types_;
  std::vector<PushedColumnPredicate> pushed_predicates_;
  std::vector<PushedRuntimeFilter> pushed_rfs_;
  bool preserve_order_ = false;
  size_t max_batch_rows_ = kStandardVectorSize;
  std::shared_ptr<QueryExecutionBudget> workload_budget_;
  const SessionActivity* activity_ = nullptr;
  const std::atomic<bool>* cancel_flag_ = nullptr;

  ScanReadOptions read_opts_ = kOltpScanReadOptions;
  std::string narrowed_start_;
  std::string narrowed_end_;

  // Two-stage late materialization plan built once in `Open()`.
  std::vector<ProjectedColumnTarget> early_targets_;
  std::vector<ProjectedColumnTarget> late_targets_;
  std::vector<ProjectedColumnTarget> extra_stage1_targets_;
  std::vector<LogicalType> extra_stage1_types_;
  std::vector<BoundPushedPred> bound_pushed_preds_;
  bool use_two_stage_ = false;
  bool use_inline_pushed_filter_ = false;
  bool batch_decode_single_stage_ = false;

  // Serial iterator (opened lazily on first serial `NextChunk` or in `Open`).
  std::unique_ptr<TxnIterator> serial_iter_;
  bool serial_iter_opened_ = false;

  // Parallel Mode A work-stealing range queue.
  DynamicRangeQueue range_queue_;

  // Parallel Mode B shared iterator.
  std::mutex iter_mu_;
  std::unique_ptr<TxnIterator> shared_iter_;
  bool iter_exhausted_ = false;

  // Per-worker state and merged telemetry/metrics.
  mutable std::mutex workers_mu_;
  std::vector<std::unique_ptr<WorkerState>> workers_;
  TableScanTelemetry closed_telemetry_{};
  RowStoreSessionMetrics closed_metrics_{};
};

}  // namespace rocksql
