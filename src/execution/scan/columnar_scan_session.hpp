#pragma once

// =============================================================================
// execution/scan/columnar_scan_session.hpp — Vectorized PAX Columnar TableScanSession
// =============================================================================
//
// Implements the format-agnostic `TableScanSession` contract over a live
// `ColumnarReplica` managed by `ColumnarManager`:
//   1. Mandatory `SERIALIZABLE` SSI range-lock registration
//      (`RecordStorageTableMapping` + `RecordSsiReadRange`) strictly BEFORE
//      fallback or ZoneMap pruning.
//   2. Bounded catch-up wait (`catchup_timeout_ms`, default `100 ms`) for
//      `replica->visible_ts() >= read_ts`; signals `NeedsRowStoreFallback()`
//      cleanly on missing/dropping/resyncing/lagging replicas.
//   3. Halloween-safe, spill-aware same-transaction RYOW overlay via
//      `Transaction::HasCommittedDataWrites()` + `NewCommittedDataIterator()`
//      (capped at `65,536` entries; falls back cleanly to RowStore if exceeded).
//   4. Lock-free parallel RowGroup morsel dispatch (`next_morsel_idx_`) across
//      pinned immutable `ReplicaSnapshot` segments + `DeltaStore` morsel +
//      optional RYOW morsel.
//   5. RowGroup ZoneMap & RuntimeFilter pruning, 4K Mini-Block Late
//      Materialization (compact Stage-1 predicate/RF decode skipping wide
//      payload columns whenever `sel_count == 0`), and zero-column `COUNT(*)`
//      emission without decoding user columns.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "columnar/columnar_manager.hpp"
#include "columnar/columnar_replica.hpp"
#include "columnar/delta_store.hpp"
#include "columnar/pax_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/scan/table_scan_session.hpp"

namespace rocksql {

class ColumnarManager;
class TxnIterator;

class ColumnarScanSession final : public TableScanSession {
 public:
  // Maximum uncommitted same-transaction table mutations materialized into
  // `ryow_overlay_` before transparently falling back to `RowStoreScanSession`.
  static constexpr size_t kMaxRyowOverlayEntries = 65536;

  // Default in-memory `S_patch + RYOW` overlay ceiling on cold tiered scans
  // before switching cleanly to O(1)-RAM streaming patch fallback.
  static constexpr uint64_t kDefaultMaxInMemoryPatchBytes =
      16ULL * 1024ULL * 1024ULL;

  explicit ColumnarScanSession(ColumnarManager* manager) noexcept;
  ~ColumnarScanSession() noexcept override;

  ColumnarScanSession(const ColumnarScanSession&) = delete;
  ColumnarScanSession& operator=(const ColumnarScanSession&) = delete;
  ColumnarScanSession(ColumnarScanSession&&) = delete;
  ColumnarScanSession& operator=(ColumnarScanSession&&) = delete;

  [[nodiscard]] Status Open(const TableScanRequest& req) override;

  [[nodiscard]] bool NeedsRowStoreFallback() const noexcept override {
    return needs_row_store_fallback_;
  }

  // Diagnostic accessor returning `true` when `OpenTieredCold()` engaged its
  // O(1)-RAM streaming `S_patch` fallback path.
  [[nodiscard]] bool IsStreamingPatchFallback() const noexcept {
    return spilled_patch_mode_;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] size_t RecommendedWorkers(
      size_t max_workers) const noexcept override;

  [[nodiscard]] Status OpenWorker(size_t worker_id,
                                  size_t num_workers) override;

  [[nodiscard]] Status NextChunk(size_t worker_id, DataChunk* out) override;

  void CloseWorker(size_t worker_id) noexcept override;

  [[nodiscard]] TableScanTelemetry Telemetry() const override;

  void Close() noexcept override;

 private:
  struct RyowEntry {
    bool is_delete = false;
    std::string raw_value;
  };

  struct RyowLiveRow {
    std::string logical_pk;
    std::string raw_value;
  };

  enum class MorselKind : uint8_t {
    ROW_GROUP = 0,
    DELTA_STORE = 1,
    RYOW_OVERLAY = 2,
    PATCH_OVERLAY = 3,
    STAGE_SCAN = 4,
  };

  struct Morsel {
    MorselKind kind = MorselKind::ROW_GROUP;
    uint32_t seg_idx = 0;
    uint32_t rg_idx = 0;
  };

  // Groups all pushed predicates and single-column Runtime Filters targeting
  // one physical column so Stage 1 decodes each filter column at most once per
  // 4K Mini-Block.
  struct Stage1ColGroup {
    uint32_t col_idx = 0;
    uint32_t col_id = 0;
    uint32_t output_slot = std::numeric_limits<uint32_t>::max();
    bool use_single_col_rf_chunk = false;
    std::vector<uint32_t> pred_indices;
    std::vector<uint32_t> rf_indices;
  };

  struct WorkerState {
    bool opened = false;
    bool has_active_morsel = false;
    Morsel active_morsel{};

    // Progress within a `ROW_GROUP` morsel.
    uint32_t next_mb_idx = 0;
    uint32_t mb_count = 0;

    // Buffered surviving Mini-Block output awaiting `<= max_batch_rows_`
    // chunk emission.
    DataChunk mb_chunk;
    size_t mb_chunk_offset = 0;
    bool mb_chunk_ready = false;

    // Pending zero-column (`SELECT COUNT(*)`) surviving rows for the current
    // Mini-Block.
    uint32_t pending_zero_col_rows = 0;

    // Progress within `DELTA_STORE`, `RYOW_OVERLAY`, or `PATCH_OVERLAY` morsels.
    size_t row_cursor = 0;

    // Streaming `S_patch` cursor and scratch key buffer used exclusively when
    // `spilled_patch_mode_ == true`.
    std::unique_ptr<TxnIterator> streaming_patch_iter;
    bool streaming_patch_started = false;
    std::vector<std::string> streaming_probe_keys;
    std::vector<std::string> streaming_raw_rows;

    // Reusable per-worker scratch buffers (zero steady-state allocations).
    PaxDecodeScratch decode_scratch;
    std::vector<uint64_t> commit_ts_buf;
    SelectionVector mb_sel;
    SelectionVector comp_sel;
    SelectionVector slice_sel;
    Vector pk_vec{LogicalType{TypeId::BYTEA}, kMiniBlockRows};
    std::vector<Vector> stage1_vecs;
    std::vector<SelectionVector> stage1_out_maps;
    std::vector<DataChunk> stage1_single_col_rf_chunks;
    DataChunk rf_chunk;
    DataChunk delta_needed_chunk;
    DataChunk delta_out_chunk;
    std::vector<DataChunk> delta_single_col_rf_chunks;

    // Cooperative workload budget checkpoint counters.
    int64_t last_clock_ns = 0;
    uint32_t chunk_counter = 0;

    TableScanTelemetry telemetry{};
  };

  [[nodiscard]] Status OpenLedger(const TableScanRequest& req);
  [[nodiscard]] Status OpenAppendOnly(const TableScanRequest& req,
                                      uint32_t snap_sid,
                                      std::string_view table_prefix,
                                      std::string_view table_prefix_end);
  [[nodiscard]] Status OpenTieredCold(const TableScanRequest& req,
                                      std::string_view table_prefix,
                                      std::string_view table_prefix_end);
  [[nodiscard]] Status CheckCancelled() const;
  void BuildColumnPlans();
  void ReleasePatchMemory() noexcept;
  [[nodiscard]] Status AdvanceRowGroupMiniBlock(WorkerState* w);
  [[nodiscard]] Status EmitFromDeltaOrRyowMorsel(WorkerState* w, bool is_ryow,
                                                 bool is_patch_overlay,
                                                 DataChunk* out);
  [[nodiscard]] Status EmitFromStreamingPatchMorsel(WorkerState* w,
                                                    DataChunk* out);
  [[nodiscard]] Status EmitFromStageScanMorsel(WorkerState* w, DataChunk* out);
  [[nodiscard]] Status FilterAndEmitDecodedRowBatch(
      WorkerState* w, std::span<const std::string_view> raw_batch, bool is_ryow,
      bool is_patch_overlay, bool is_stage_scan, DataChunk* out);
  void EmitChunkSliceFromMb(WorkerState* w, DataChunk* out);
  void MergeTelemetryLocked(const TableScanTelemetry& src) noexcept;

  ColumnarManager* manager_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  bool opened_ = false;
  bool needs_row_store_fallback_ = false;

  std::shared_ptr<const TableCatalogEntry> table_;
  const Transaction* txn_ = nullptr;
  uint64_t read_ts_ = 0;
  size_t max_batch_rows_ = kStandardVectorSize;
  std::shared_ptr<QueryExecutionBudget> workload_budget_;
  const SessionActivity* activity_ = nullptr;
  const std::atomic<bool>* cancel_flag_ = nullptr;

  std::vector<uint32_t> projected_col_indices_;
  std::vector<LogicalType> full_schema_;
  std::vector<LogicalType> output_types_;
  std::vector<PushedColumnPredicate> pushed_predicates_;
  std::vector<PushedRuntimeFilter> pushed_rfs_;
  std::vector<PushedSpatialPredicate> pushed_spatial_predicates_;
  bool any_rf_always_false_ = false;

  // Stage-1 Mini-Block Late Materialization plan.
  std::vector<Stage1ColGroup> stage1_groups_;
  std::vector<int32_t> out_slot_to_stage1_group_;
  std::vector<uint32_t> composite_rf_indices_;

  // Union of columns needed to decode & filter `DeltaStore` / `RYOW` raw rows.
  std::vector<uint32_t> delta_needed_col_indices_;
  std::vector<LogicalType> delta_needed_types_;
  ankerl::unordered_dense::map<uint32_t, uint32_t> col_idx_to_delta_slot_;
  std::vector<uint32_t> output_slot_to_delta_slot_;

  // Pinned immutable replica snapshot, MVCC delta snapshot, and RYOW overlay
  // (used in `REPLICA` mode), or pinned authoritative `PaxSegmentLedger`
  // segments (used in `ledger_mode_ == true` / `tiered_cold_mode_ == true`).
  bool ledger_mode_ = false;
  bool append_only_mode_ = false;
  bool has_snap_stage_rows_ = false;
  bool tiered_cold_mode_ = false;
  bool has_patch_overlay_ = false;
  bool spilled_patch_mode_ = false;
  std::string patch_prefix_;
  std::string patch_prefix_end_;
  std::vector<std::string> extra_stage_ryow_rows_;
  uint64_t patch_reserved_bytes_ = 0;
  ankerl::unordered_dense::set<std::string, TransparentStringHash,
                               std::equal_to<>>
      patch_suppressed_pks_;
  std::shared_ptr<const ReplicaSnapshot> snapshot_;
  std::vector<PinnedLedgerSegment> pinned_ledger_segments_;
  DeltaSnapshot delta_snapshot_;
  ankerl::unordered_dense::map<std::string, RyowEntry, TransparentStringHash,
                               std::equal_to<>>
      ryow_overlay_;
  std::vector<RyowLiveRow> ryow_live_rows_;

  // Lock-free parallel morsel dispatch queue.
  std::vector<Morsel> morsels_;
  std::atomic<size_t> next_morsel_idx_{0};

  // Per-worker states sized on first `OpenWorker` (guarded by `workers_mu_`
  // during open/close/telemetry inspection; hot `NextChunk` indexes directly).
  mutable std::mutex workers_mu_;
  std::vector<std::unique_ptr<WorkerState>> workers_;
  TableScanTelemetry closed_telemetry_{};
};

}  // namespace rocksql
