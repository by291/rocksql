#pragma once

// =============================================================================
// columnar/columnar_manager.hpp — Per-Database PAX Columnar Replica Manager
// =============================================================================
//
// Owns and coordinates all live per-table native PAX columnar replicas within
// a `Database` instance:
//   - Replica registry (`table_id -> std::shared_ptr<ColumnarReplica>`)
//   - Cooperative `ReplicaSyncWorker` scheduled on `CooperativeScheduler` at
//     `WorkloadTier::L1_INTERACTIVE` (zero dedicated thread pool, zero OLTP
//     commit-path blocking) consuming `TxnManager::change_stream()`
//   - Bounded `WaitForVisibleTs` catch-up with `ScopedBlockingWait` and
//     cancellation checks
//   - Post-commit activation (`OnReplicaCommitted` with Dekker fence,
//     `ActivatePrebuiltReplica` for online `ALTER TABLE` backfill),
//     `OnReplicaDisabledOrDropped`, and `ReclaimRetiredReplicaDir`
//   - Zero-WAL startup recovery (`RecoverOnOpen`) using `manifest.pb` +
//     RocksDB UDT `ForEachRawDataDeltaInRange` tail replay or full rebuild
//   - Cooperative `L2_OLAP` background compaction (`CompactEligibleReplicas`)
//     physically purging deleted rows strictly where `delete_ts <= safe_gc_ts`
//   - `MinDurableAppliedTs()` for MVCC GC watermark coordination and
//     `GetTelemetryRows()` for `pg_catalog.rocksql_columnar_replicas`.
//
// Layer Boundary Invariant:
//   Depends strictly on `common/`, `runtime/`, `storage/storage_access.hpp`,
//   `txn/change_stream.hpp`, and `catalog/` (zero `execution/`, `planner/`,
//   `optimizer/`, `ddl/`, `server/`, `storage/rocks_engine.hpp`, or
//   `<rocksdb/...>`).
// =============================================================================

#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "columnar/columnar_replica.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "runtime/sidecar_sync_driver.hpp"
#include "sidecar/artifact_io_gate.hpp"
#include "sidecar/sidecar_engine.hpp"
#include "storage/scan_predicate.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class Catalog;
class CooperativeScheduler;
class RootMemoryPool;
class SessionActivity;
class StorageAccess;
class Transaction;
class TxnManager;

// One pinned authoritative PAX segment returned by
// `ColumnarManager::PinLedgerSegments()`, either committed in
// `PaxSegmentLedger` or uncommitted same-transaction RYOW.
struct PinnedLedgerSegment {
  PaxLedgerEntry entry;
  std::shared_ptr<PaxSegmentReader> reader;
  bool is_uncommitted_ryow = false;
};

// Outcome of `ColumnarManager::LookupColdRowByPk()` probing RYOW + `S_patch`
// followed by visible authoritative cold `.pax` segments.
enum class ColdPkLookupStatus : uint8_t {
  NOT_FOUND = 0,            // Absent from both S_patch and cold .pax segments
  FOUND_IN_PATCH = 1,       // Live row found in RYOW or S_patch
  TOMBSTONED_IN_PATCH = 2,  // Explicitly masked by kColdPatchTombstone
  FOUND_IN_COLD_PAX = 3,    // Live row found in a visible cold .pax segment
};

// Result returned by `ColumnarManager::LookupColdRowByPk()`.
struct ColdPkLookupResult {
  ColdPkLookupStatus status = ColdPkLookupStatus::NOT_FOUND;
  std::string raw_row_value;          // Populated when FOUND_IN_PATCH
  std::vector<Value> decoded_needed;  // Populated when needed_col_indices non-empty
  uint64_t commit_ts = 0;             // Row commit_ts (for SSI / diagnostics)
};

// Tuning and cancellation options for building authoritative cold `.pax`
// segments during online `HOT -> COLD` sealing and cold patch re-compaction.
struct ColdSegmentBuildOptions {
  // Split into a new immutable `.pax` segment once a segment reaches either
  // row or estimated uncompressed-byte target (defaults: 4M rows / 256 MiB).
  uint64_t target_segment_rows = 4ULL * 1024ULL * 1024ULL;
  uint64_t target_segment_bytes = 256ULL * 1024ULL * 1024ULL;

  // Optional in-memory `S_patch` key-set ceiling during cold re-compaction
  // before degrading to O(1)-RAM storage-iterator suppression probes.
  uint64_t max_in_memory_patch_bytes = 16ULL * 1024ULL * 1024ULL;

  std::function<Status()> cancel_check;
  const std::atomic<bool>* stop_flag = nullptr;
};

// Metadata for one freshly fsync'd and atomically renamed cold `.pax` segment
// produced by `BuildColdSegmentsFromRowStore()` or
// `BuildColdSegmentsFromColdMerged()`.
struct BuiltColdSegment {
  uint64_t segment_id = 0;
  std::string pax_filename;
  std::string full_path;
  PaxSegmentMeta meta;
};

// Runtime tuning thresholds for `ColumnarManager`.
struct ColumnarManagerConfig {
  // Auto-flush `DeltaStore` to a new immutable `.pax` segment once tracked
  // heap usage reaches this byte ceiling (default `16 MiB`).
  uint64_t delta_flush_bytes = 16ULL * 1024ULL * 1024ULL;

  // Trigger background compaction once a replica accumulates at least this
  // many `.pax` segments (default `8`).
  uint32_t compaction_min_segments = 8;

  // Trigger background compaction once reclaimable deleted rows
  // (`delete_ts <= safe_gc_ts`) reach this fraction of total segment rows
  // (default `20%`).
  double compaction_delete_ratio_threshold = 0.20;

  // Enable Stage 3B lossless time-series PAX codecs (`DELTA_OF_DELTA`, `ALP`,
  // `CHIMP128`) across all foreground and background PAX writers.
  bool enable_ts_codecs = true;
};

// Opaque streaming writer handle for Stage 2C `APPEND_ONLY` Direct-to-PAX
// ingestion (`PhysicalInsert` / `AppendOnlyWriteBuffer`). Hides
// `PaxSegmentWriter` and `PaxClusteringSorter` behind a PIMPL boundary so
// `src/execution/` never includes internal PAX writer headers (Rule 3c).
class AppendOnlySegmentStream {
 public:
  struct Impl;

  explicit AppendOnlySegmentStream(std::unique_ptr<Impl> impl) noexcept;
  ~AppendOnlySegmentStream() noexcept;

  AppendOnlySegmentStream(const AppendOnlySegmentStream&) = delete;
  AppendOnlySegmentStream& operator=(const AppendOnlySegmentStream&) = delete;
  AppendOnlySegmentStream(AppendOnlySegmentStream&&) noexcept;
  AppendOnlySegmentStream& operator=(AppendOnlySegmentStream&&) noexcept;

  // Appends one full table-width row (including hidden `_rowid`) with its
  // ascending MemComparable PK bytes (`KeyCodec::EncodeValueAsc(_rowid)`).
  [[nodiscard]] Status AppendRow(std::string_view rowid_pk_bytes,
                                 std::span<const Value> full_row);

  // Flushes any buffered sort runs and active segment writer, fsyncs every
  // created `.pax` file and the artifact directory, and transfers ownership of
  // the finished `BuiltColdSegment` descriptors to the caller.
  [[nodiscard]] Result<std::vector<BuiltColdSegment>> FinishAll();

  // Aborts any active writer and unlinks all segments created by this stream.
  void AbortAndUnlinkAll() noexcept;

  [[nodiscard]] uint64_t rows_appended() const noexcept;

 private:
  std::unique_ptr<Impl> impl_;
};

class ColumnarManager final : public SidecarEngine {
 public:
  ColumnarManager(StorageAccess* storage, TxnManager* txn_mgr, Catalog* catalog,
                  RootMemoryPool* memory_pool, CooperativeScheduler* scheduler,
                  ColumnarManagerConfig config = {});

  ~ColumnarManager() noexcept override;

  ColumnarManager(const ColumnarManager&) = delete;
  ColumnarManager& operator=(const ColumnarManager&) = delete;
  ColumnarManager(ColumnarManager&&) = delete;
  ColumnarManager& operator=(ColumnarManager&&) = delete;

  // --- SidecarEngine Interface ----------------------------------------------

  [[nodiscard]] SidecarKind kind() const noexcept override {
    return SidecarKind::COLUMNAR_REPLICA;
  }

  // --- Directory Paths ------------------------------------------------------

  // Returns `<data_dir>/columnar`.
  [[nodiscard]] std::string ColumnarRootDir() const;

  // Returns `<data_dir>/columnar/r_<replica_id>`.
  [[nodiscard]] std::string ReplicaDirPath(uint64_t replica_id) const;

  // Returns `<data_dir>/columnar/r_<artifact_id>` as a `std::filesystem::path`.
  [[nodiscard]] std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const override;

  // --- Startup Recovery & Shutdown ------------------------------------------

  // Performs Zero-WAL startup recovery:
  //   1. Removes stray `.tmp*` files and unowned `r_<id>` directories under
  //      `<data_dir>/columnar/`.
  //   2. For every table with `HasReadyColumnarReplica()`: subscribes
  //      `ChangeStream` strictly BEFORE sampling `recovered_ts`, validates
  //      `manifest.pb` + `.pax`/`.del` checksums, replays `(applied_ts,
  //      recovered_ts]` via `ForEachRawDataDeltaInRange` when `applied_ts + 1
  //      >= FullHistoryTsLow()`, or rebuilds cleanly from live RocksDB
  //      snapshot at `recovered_ts` otherwise.
  [[nodiscard]] Status RecoverOnOpen() override;

  // Halts new cooperative sync/compaction scheduling, waits for any in-flight
  // background tasks, unsubscribes all live replicas, and releases pinned
  // segment/delta handles cleanly. Idempotent.
  void Stop() noexcept override;

  // --- Replica Registry & Lifecycle Hooks -----------------------------------

  // Returns the currently active `ColumnarReplica` for `table_id`, or nullptr.
  [[nodiscard]] std::shared_ptr<ColumnarReplica> GetReplica(
      uint32_t table_id) const;

  // Returns the number of currently registered live replicas.
  [[nodiscard]] size_t ActiveCount() const noexcept override {
    return active_replica_count_.load(std::memory_order_acquire);
  }

  // Returns the shared per-artifact writer-vs-reclaim gate coordinating
  // replica/cold-ledger disk writes against deferred directory reclamation.
  [[nodiscard]] const std::shared_ptr<ArtifactIoGate>& artifact_io_gate()
      const noexcept {
    return artifact_io_gate_;
  }

  [[nodiscard]] size_t ActiveReplicaCount() const noexcept {
    return ActiveCount();
  }

  // Coalesces and applies all post-commit `COLUMNAR_REPLICA` DDL transitions
  // from one committed transaction strictly AFTER `ReleaseOrHandoffLeader()`.
  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                         uint64_t commit_ts) override;

  // Invoked strictly AFTER `ReleaseOrHandoffLeader()` when a table with a
  // `READY` columnar replica commits (`CREATE TABLE ... WITH (...)`,
  // `TRUNCATE`, or full-table rewrite). Subscribes `ChangeStream` first,
  // snapshots RocksDB `cf_data` at `sub.attached_visible_ts()` (Dekker fence),
  // writes `.pax` + atomic `manifest.pb`, and activates the replica.
  [[nodiscard]] Status OnReplicaCommitted(
      const std::shared_ptr<const TableCatalogEntry>& table);

  // Pre-builds immutable `.pax` segments and atomic `manifest.pb` (`applied_ts
  // = snapshot_ts`) into `<data_dir>/columnar/r_<replica_id>/` from a
  // committed RocksDB snapshot at `snapshot_ts` for online non-blocking
  // `ALTER TABLE SET (columnar_mode = 'replica')` backfill. Uses
  // `kOlapScanReadOptions`, tracks `COLUMNAR_CACHE` memory, yields
  // cooperatively on `scheduler_`, honors `cancel_check`, and removes the
  // partial staging directory on any error or cancellation.
  [[nodiscard]] Status PrebuildReplicaSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table_with_spec,
      uint64_t replica_id, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = nullptr);

  // Activates a replica whose initial `.pax` segments and `manifest.pb`
  // (`applied_ts = backfill_read_ts`) were already written by online non-
  // blocking `ALTER TABLE SET (columnar_mode = 'replica')` backfill, draining
  // `(backfill_read_ts, commit_ts]` from `pre_backfill_sub` (falling back to
  // `ForEachRawDataDeltaInRange` if `pre_backfill_sub` hit `RESYNC_REQUIRED`).
  [[nodiscard]] Status ActivatePrebuiltReplica(
      const std::shared_ptr<const TableCatalogEntry>& table,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts);

  // Dispatches post-commit activation for a prebuilt columnar replica, falling
  // back to `OnReplicaCommitted()` on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr) override;

  // Detaches and unsubscribes a disabled or dropped replica without unlinking
  // its on-disk directory (which is deferred to `ReclaimRetiredReplicaDir`
  // via `DeferredDropQueue` once `oldest_active_read_ts >= drop_ts`).
  void OnReplicaDisabledOrDropped(uint32_t table_id, uint64_t old_replica_id);

  // Physically removes `<data_dir>/columnar/r_<replica_id>/` once
  // `DeferredDropQueue::Reclaim` confirms all older snapshots have finished.
  void ReclaimRetiredArtifact(uint64_t replica_id) noexcept override;

  void ReclaimRetiredReplicaDir(uint64_t replica_id) noexcept {
    ReclaimRetiredArtifact(replica_id);
  }

  // --- Cooperative Async Sync, Catch-Up & Flush -----------------------------

  // Coalesced, non-blocking wake-up scheduling a cooperative `L1_INTERACTIVE`
  // `ReplicaSyncWorker` pass on `CooperativeScheduler`. Zero-overhead no-op
  // when no replicas are active or manager is stopping.
  void WakeSync() noexcept override;

  // Synchronously polls `ChangeStream` and updates every active replica.
  [[nodiscard]] Status SyncAllNow();

  // Synchronously polls `ChangeStream` and updates one table's replica.
  [[nodiscard]] Status SyncTableNow(uint32_t table_id);

  // Wakes `ReplicaSyncWorker` and waits up to `timeout_ms` (under
  // `ScopedBlockingWait` + cancellation checks) for `table_id`'s replica
  // (`expected_replica_id`) to reach `visible_ts() >= target_ts`. Returns
  // `true` if caught up, `false` if missing/dropping/resyncing/timed-out, or
  // error `Status` on query cancellation.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint32_t table_id, uint64_t expected_replica_id, uint64_t target_ts,
      uint64_t timeout_ms, const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // Syncs and durably flushes `DeltaStore` + dirty `.del` maps + `manifest.pb`
  // for every active replica (used by `VACUUM`, shutdown, and tests).
  [[nodiscard]] Status FlushAll() override;

  [[nodiscard]] Status FlushAllReplicas() { return FlushAll(); }

  // Syncs and durably flushes one table's replica.
  [[nodiscard]] Status FlushReplica(uint32_t table_id);

  // --- Background Compactor -------------------------------------------------

  // Returns true iff at least one active replica meets compaction thresholds
  // at `safe_gc_ts`.
  [[nodiscard]] bool HasCompactionEligibleReplicas(uint64_t safe_gc_ts) const;

  // Compacts all eligible replicas (merging segments and physically purging
  // rows strictly where `delete_ts <= safe_gc_ts`). When `schedule_async` is
  // true and a `CooperativeScheduler` is attached, schedules one coalesced
  // `L2_OLAP` background task instead of blocking the caller.
  [[nodiscard]] Status CompactEligible(uint64_t safe_gc_ts,
                                       bool schedule_async = false) override;

  [[nodiscard]] Status CompactEligibleReplicas(uint64_t safe_gc_ts,
                                               bool schedule_async = false) {
    return CompactEligible(safe_gc_ts, schedule_async);
  }

  // Compacts one specific table's replica (`force = true` bypasses segment
  // count and delete-ratio thresholds).
  [[nodiscard]] Status CompactReplica(
      uint32_t table_id, uint64_t safe_gc_ts, bool force = false,
      const std::function<void()>& after_phase2_hook_for_test = nullptr);

  // --- Authoritative PAX Segment Ledger Reader Cache -----------------------

  // Opens (or fetches from the thread-safe reader cache) the immutable
  // `PaxSegmentReader` for committed ledger segment `(artifact_id,
  // segment_id)`. File open + footer validation runs strictly OUTSIDE
  // `ledger_readers_mu_`.
  [[nodiscard]] Result<std::shared_ptr<PaxSegmentReader>> OpenOrGetLedgerReader(
      uint64_t artifact_id, uint64_t segment_id, std::string_view pax_filename);

  // Pins all authoritative PAX segments for `artifact_id` visible at `read_ts`
  // (committed `PaxSegmentLedger` entries + optional same-transaction RYOW
  // uncommitted `REGISTER_SEGMENT` files, excluding any same-transaction
  // uncommitted `RETIRE_SEGMENT` IDs). Evaluates pre-open segment-level bounds
  // pruning via `CanPruneSortedSegmentByLedgerBounds` BEFORE touching disk.
  // Fails closed with `SqlState::DATA_CORRUPTED` if any visible segment file
  // is missing or corrupt.
  [[nodiscard]] Result<std::vector<PinnedLedgerSegment>> PinLedgerSegments(
      uint64_t artifact_id, uint64_t read_ts, const Transaction* txn = nullptr,
      std::span<const PushedColumnPredicate> pushed_predicates = {},
      std::span<const PushedRuntimeFilter> pushed_rfs = {},
      uint64_t* segments_pruned_out = nullptr);

  // Evicts a retired ledger segment's cached `PaxSegmentReader` from
  // `ledger_readers_` (invoked during MVCC GC reclamation before unlinking).
  void EvictLedgerReader(uint64_t artifact_id, uint64_t segment_id) noexcept;

  // Evicts every cached `PaxSegmentReader` owned by `artifact_id` from
  // `ledger_readers_` (invoked during `ReclaimRetiredArtifact` before
  // unlinking `<data_dir>/columnar/r_<artifact_id>/`).
  void EvictLedgerReadersForArtifact(uint64_t artifact_id) noexcept;

  // --- Tiered Cold Point Lookup & Authoritative Cold Segment Builders -------

  // Unified cold-partition PK lookup shared by `PointExecutor`,
  // `PhysicalIndexScan` PK point-lookup mode, `PhysicalInsert` (uniqueness &
  // `ON CONFLICT`), `PhysicalUpdate`, `PhysicalDelete`, `PhysicalLockRows`,
  // and `FkEnforcer`:
  //   1. Registers `(read_sid -> table.table_id)` SSI mapping and probes RYOW
  //      + `S_patch` (`Transaction::Get` or `GetIncludingStatement` when
  //      `include_statement == true`).
  //   2. Short-circuits on `RowCodec::IsColdPatchTombstone()`
  //      (`TOMBSTONED_IN_PATCH`).
  //   3. On patch miss, pins visible cold `.pax` segments at `read_ts` and
  //      probes each via `PaxSegmentReader::LookupRowByPk()` (segment PK
  //      ZoneMap -> lazy Blocked PK Bloom Filter -> RowGroup ZoneMap ->
  //      Mini-Block probe -> single-row column decode).
  [[nodiscard]] Result<ColdPkLookupResult> LookupColdRowByPk(
      const TableCatalogEntry& table, const Transaction* txn, uint64_t read_ts,
      std::string_view raw_pk_bytes,
      std::span<const uint32_t> needed_col_indices = {},
      bool include_statement = false,
      ScanReadOptions read_opts = kOltpScanReadOptions);

  // Builds immutable, fsync'd, atomically renamed cold `.pax` segments inside
  // `<data_dir>/columnar/r_<artifact_id>/` by streaming `0x01[source_storage_id]`
  // at MVCC snapshot `snapshot_ts` (inlining any `cf_blob` TOAST cells).
  // Streams directly in native PK ascending order when `columnar_order_by` is
  // unset, or clusters via `PaxClusteringSorter` when set. Unlinks all newly
  // written segment files on error or cancellation.
  [[nodiscard]] Result<std::vector<BuiltColdSegment>>
  BuildColdSegmentsFromRowStore(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint32_t source_storage_id, uint64_t artifact_id, uint64_t snapshot_ts,
      uint64_t* next_segment_id_io, const ColdSegmentBuildOptions& opts = {});

  // Builds merged cold `.pax` segments for cold patch re-compaction (`VACUUM;`
  // / automatic `S_patch` compaction) by merging all visible ledger segments
  // at `snapshot_ts` with `0x01[patch_storage_id]` at `snapshot_ts` (suppressing
  // tombstoned and overwritten PKs, inlining `S_patch` TOAST blobs, and
  // degrading cleanly to O(1)-RAM storage probes if `S_patch` exceeds
  // `opts.max_in_memory_patch_bytes`). Unlinks all newly written segment files
  // on error or cancellation.
  [[nodiscard]] Result<std::vector<BuiltColdSegment>>
  BuildColdSegmentsFromColdMerged(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint32_t patch_storage_id, uint64_t artifact_id, uint64_t snapshot_ts,
      uint64_t* next_segment_id_io, const ColdSegmentBuildOptions& opts = {});

  // Opens a streaming Direct-to-PAX writer handle for Stage 2C `APPEND_ONLY`
  // bulk ingestion (`PhysicalInsert` / `CopyExecutor`). Automatically clusters
  // by `columnar_order_by` when configured, splits segments at target row/byte
  // ceilings, and cleans up all staged files on error or abort.
  [[nodiscard]] Result<std::unique_ptr<AppendOnlySegmentStream>>
  OpenAppendOnlySegmentStream(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t artifact_id, RootMemoryPool* memory_pool = nullptr,
      const ColdSegmentBuildOptions& opts = {});

  // Builds compacted `.pax` segments for Stage 2C `APPEND_ONLY` `L2_OLAP`
  // multi-segment compaction by streaming ONLY `source_segment_ids` visible at
  // `snapshot_ts` into fresh sorted/PK-ordered `.pax` files (`uses_ledger_
  // commit_ts = true`). Returns `40001 SERIALIZATION_FAILURE` if any requested
  // source segment is no longer active at `snapshot_ts`. Unlinks all newly
  // written segment files on error or cancellation.
  [[nodiscard]] Result<std::vector<BuiltColdSegment>>
  BuildCompactedSegmentsFromSegmentIds(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t artifact_id, std::span<const uint64_t> source_segment_ids,
      uint64_t snapshot_ts, uint64_t* next_segment_id_io = nullptr,
      const ColdSegmentBuildOptions& opts = {});

  // --- Watermark & Telemetry ------------------------------------------------

  // Returns the minimum durable `applied_ts` across all non-`DROPPING`
  // replicas (including `BACKFILLING` and `READY`/`resyncing_`), or
  // `UINT64_MAX` when no active replicas exist.
  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept override;

  // Returns deterministic `table_id`-sorted rows backing
  // `pg_catalog.rocksql_columnar_replicas`.
  [[nodiscard]] std::vector<ColumnarReplicaTelemetryRow> GetTelemetryRows()
      const;

  // Aggregates per-`(table, column, encoding)` Mini-Block telemetry from active
  // `.pax` segment footers (`REPLICA`, `TIERED` cold, `APPEND_ONLY`) visible at
  // `visible_ts` for `pg_catalog.rocksql_pax_encoding_stats` (zero data-page
  // I/O).
  void CollectPaxEncodingStats(const TableCatalogEntry& table,
                               uint64_t visible_ts,
                               std::vector<PaxEncodingTelemetryRow>* out);

  // Updates the live process-wide toggle controlling Stage 3B time-series PAX
  // codecs (`rocksql.pax_enable_ts_codecs`, `GLOBAL_ADMIN`).
  void SetEnableTsCodecs(bool enabled) noexcept {
    enable_ts_codecs_.store(enabled, std::memory_order_relaxed);
  }
  [[nodiscard]] bool enable_ts_codecs() const noexcept {
    return enable_ts_codecs_.load(std::memory_order_relaxed);
  }

 private:
  struct OpenedReplicaState {
    ColumnarManifest manifest;
    std::vector<std::shared_ptr<LiveSegment>> segments;
  };

  [[nodiscard]] std::vector<std::shared_ptr<ColumnarReplica>>
  SnapshotAllReplicas() const;
  [[nodiscard]] Status SyncOneReplica(
      const std::shared_ptr<ColumnarReplica>& replica);
  void RegisterReplica(std::shared_ptr<ColumnarReplica> replica);
  void RecordRetiredReplicaIdLocked(uint64_t replica_id);
  [[nodiscard]] Result<OpenedReplicaState> TryLoadAndValidateReplicaDir(
      const std::string& replica_dir,
      const std::shared_ptr<const TableCatalogEntry>& table) const;
  [[nodiscard]] Status ReplayDeltaTailIntoReplica(
      const std::shared_ptr<ColumnarReplica>& replica,
      const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
      uint64_t max_ts) const;

  StorageAccess* storage_ = nullptr;
  TxnManager* txn_mgr_ = nullptr;
  Catalog* catalog_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  CooperativeScheduler* scheduler_ = nullptr;
  ColumnarManagerConfig config_{};
  std::atomic<bool> enable_ts_codecs_{true};
  std::shared_ptr<ArtifactIoGate> artifact_io_gate_ =
      std::make_shared<ArtifactIoGate>();

  mutable std::shared_mutex registry_mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<ColumnarReplica>>
      replicas_by_table_;
  // Bounded FIFO-tracked set of replica IDs retired by
  // `OnReplicaDisabledOrDropped` / `ReclaimRetiredArtifact` so a racing
  // post-MDL `RegisterReplica` for an already-retired replica ID is rejected
  // cleanly instead of installing a zombie replica.
  static constexpr size_t kMaxTrackedRetiredReplicaIds = 4096;
  ankerl::unordered_dense::set<uint64_t> retired_replica_ids_;
  std::deque<uint64_t> retired_replica_order_;
  // Table IDs permanently dropped via `SidecarDdlAction::DROP_TABLE` so late
  // post-commit registrations cannot resurrect a zombie replica. Never
  // populated on `DISABLE_OR_DROP_REPLICA` or `TRUNCATE` (which reuse
  // `table_id`). Cleared on `Stop()`.
  ankerl::unordered_dense::set<uint32_t> dropped_table_ids_;
  std::atomic<size_t> active_replica_count_{0};

  struct LedgerReaderKey {
    uint64_t artifact_id = 0;
    uint64_t segment_id = 0;

    bool operator==(const LedgerReaderKey&) const = default;
  };

  struct LedgerReaderKeyHash {
    using is_avalanching = void;

    [[nodiscard]] size_t operator()(const LedgerReaderKey& k) const noexcept {
      const uint64_t h1 = ankerl::unordered_dense::hash<uint64_t>{}(k.artifact_id);
      const uint64_t h2 = ankerl::unordered_dense::hash<uint64_t>{}(k.segment_id);
      return static_cast<size_t>(h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) +
                                       (h1 >> 2)));
    }
  };

  mutable std::shared_mutex ledger_readers_mu_;
  ankerl::unordered_dense::map<LedgerReaderKey,
                               std::shared_ptr<PaxSegmentReader>,
                               LedgerReaderKeyHash>
      ledger_readers_;

  // Declared last so background sync/compaction workers always drain before
  // any manager registry or service pointers tear down.
  SidecarSyncDriver sync_driver_;
};

}  // namespace rocksql
