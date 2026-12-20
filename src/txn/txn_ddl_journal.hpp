#pragma once

// =============================================================================
// txn/txn_ddl_journal.hpp — Lightweight Transactional DDL Side-Effect Journal
// =============================================================================
//
// Replaces the legacy 28-map `TxnCatalogOverlay` and `CatalogCommitPlan` with
// an append-only, zero-catalog-dependency journal owned directly by
// `Transaction`.
//
// While all transactional catalog definitions (`table`, `schema`, `view`,
// `type`, `seq_def`) live natively as `0x03`-prefixed MVCC entries inside
// `TxnWriteBuffer` (inheriting its savepoints, undo log, and spilling), four
// non-`cf_meta` DDL side effects still require transactional coordination
// across savepoints and atomic commit:
//   1. `deferred_drops`: `cf_data` / `cf_index` key ranges belonging to dropped
//      pre-existing objects, persisted to `cf_sys["gc_drop:<id>"]` at COMMIT
//      with `drop_ts = effective_commit_ts` so older snapshots remain readable.
//   2. `dropped_data_prefixes`: table/index IDs dropped within this transaction
//      (both same-txn created and pre-existing committed tables that had
//      earlier DML writes in this txn) so `TxnManager` filters orphaned
//      `0x01`/`0x02` buffered rows before WAL staging.
//   3. `table_write_effects`: `TRUNCATE` / destructive `ALTER TABLE` rewrite
//      flags driving `TableWriteTsTracker`, `cf_sys["stats:<tid>"]` deletion,
//      and `AUTO-ANALYZE` suppression.
//   4. `staged_seq_runtimes`: coalesced per-savepoint sequence runtime states
//      for uncommitted sequences created or `ALTER SEQUENCE [RESTART]`ed inside
//      this transaction.
//
// Additionally, `staged_rowid_next` tracks monotonic `_rowid` counters for
// uncommitted keyless tables created in this transaction. Matching PostgreSQL
// sequence durability semantics, `_rowid` advances are NOT rewound across
// `ROLLBACK TO SAVEPOINT`; instead, `CatalogStore` flushes `cf_sys["seq:rowid:
// <tid>"]` on COMMIT strictly for `table_id`s that survived in `cf_meta`.
//
// Layer Boundary Invariant:
//   `src/txn/` has ZERO dependencies on `src/catalog/`. All journal entries are
//   plain POD/value types using numeric object IDs and binary key ranges.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/index_enums.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn_pax_write_buffer.hpp"

namespace rocksql {

class TxnDdlJournal {
 public:
  // Deferred `cf_data` / `cf_index` key ranges and/or retired sidecar artifact
  // IDs to persist into `cf_sys["gc_drop:<id>"]` at commit.
  struct DeferredDropOp {
    std::vector<std::pair<std::string, std::string>> ranges;
    uint32_t dropped_committed_table_id = 0;
    std::vector<RetiredSidecarArtifact> retired_sidecars;
  };

  // Prefix filter marking a table (`TABLE`: matches `0x01[tid]`, `0x02[tid]`,
  // and `0x04[tid]`), a single secondary index (`INDEX`: matches
  // `0x02[tid][iid]`), or a dropped TOAST blob column (`BLOB_COLUMN`: matches
  // `0x04[tid][col_id]`) whose buffered writes in this transaction must be
  // skipped at commit.
  enum class DroppedPrefixKind : uint8_t {
    TABLE = 0,
    INDEX = 1,
    BLOB_COLUMN = 2,
  };

  struct DroppedDataPrefix {
    uint32_t table_id = 0;
    uint32_t sub_id = 0;  // index_id for INDEX; col_id for BLOB_COLUMN
    DroppedPrefixKind kind = DroppedPrefixKind::TABLE;
  };

  // Per-table write/stats side effect staged by `TRUNCATE`, `DROP TABLE`, or
  // row-rewriting `ALTER TABLE`.
  struct TableWriteEffect {
    uint32_t table_id = 0;
    bool clear_stats = false;
    bool mark_rewritten = false;
  };

  // Per-table catalog epoch mutation classification staged alongside `0x03`
  // table upserts (or standalone parent topology updates) so commit-time epoch
  // bumping cleanly separates:
  //   - `schema_mutated`: schema/index/FK/TRUNCATE/TIERED swap -> bumps
  //     `schema_epoch` (aborts stale snapshot writers via `40001`).
  //   - `replica_mutated`: online reloptions -> bumps `replica_epoch` only.
  //   - `topology_mutated`: parent partition list add/drop/attach/detach ->
  //     bumps `topology_epoch` only (invalidates PlanCache without `40001`).
  //   - `storage_gen_mutated`: `APPEND_ONLY` `S_stage` flush swap -> bumps
  //     `storage_gen_epoch` only (transparent to snapshot writers).
  //   - `cagg_mutated`: `CREATE`/`DROP MATERIALIZED VIEW` dependent on this
  //     source table -> bumps in-memory `cagg_epoch` only (invalidates cached
  //     `DELETE` plans on `source_table` without mutating `source_table`'s
  //     `cf_meta` or `schema_epoch`).
  struct TableEpochMutation {
    uint32_t table_id = 0;
    bool schema_mutated = false;
    bool replica_mutated = false;
    bool topology_mutated = false;
    bool storage_gen_mutated = false;
    bool cagg_mutated = false;
  };

  // Staged runtime state for an uncommitted sequence created in this
  // transaction or an existing sequence altered in this transaction.
  struct StagedSeqRuntime {
    uint32_t seq_id = 0;
    int64_t last_val = 0;
    bool is_called = false;
    bool is_reset = false;
    bool altered_committed_without_restart = false;
  };

  TxnDdlJournal() = default;

  // Returns true iff no rollbackable DDL side effects and no staged `_rowid`
  // counters are recorded.
  [[nodiscard]] bool Empty() const noexcept {
    return deferred_drops_.empty() && dropped_data_prefixes_.empty() &&
           table_write_effects_.empty() && table_epoch_mutations_.empty() &&
           truncated_table_ids_.empty() && staged_seq_runtimes_.empty() &&
           sidecar_ops_.empty() && pax_segment_ops_.empty() &&
           sys_deletes_.empty() && sys_puts_.empty() &&
           dropped_matview_ids_.empty() && staged_rowid_next_.empty();
  }

  // --- Recording Mutators --------------------------------------------------

  void RecordDeferredDrop(
      std::vector<std::pair<std::string, std::string>> ranges,
      uint32_t dropped_committed_table_id = 0,
      std::vector<RetiredSidecarArtifact> retired_sidecars = {}) {
    if (ranges.empty() && dropped_committed_table_id == 0 &&
        retired_sidecars.empty()) {
      return;
    }
    deferred_drops_.push_back(DeferredDropOp{
        std::move(ranges),
        dropped_committed_table_id,
        std::move(retired_sidecars),
    });
  }

  void RecordDeferredSidecarDrop(SidecarKind kind, uint64_t artifact_id) {
    if (artifact_id == 0) {
      return;
    }
    RecordDeferredDrop({}, /*dropped_committed_table_id=*/0,
                       {RetiredSidecarArtifact{kind, artifact_id}});
  }

  void RecordDroppedTableDataPrefix(uint32_t table_id) {
    if (table_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().dropped_prefixes_len;
    for (size_t i = dropped_data_prefixes_.size(); i > floor; --i) {
      const DroppedDataPrefix& cur = dropped_data_prefixes_[i - 1];
      if (cur.kind == DroppedPrefixKind::TABLE && cur.table_id == table_id) {
        return;
      }
    }
    dropped_data_prefixes_.push_back(
        DroppedDataPrefix{table_id, /*sub_id=*/0, DroppedPrefixKind::TABLE});
  }

  void RecordDroppedIndexDataPrefix(uint32_t table_id, uint32_t index_id) {
    if (table_id == 0 || index_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().dropped_prefixes_len;
    for (size_t i = dropped_data_prefixes_.size(); i > floor; --i) {
      const DroppedDataPrefix& cur = dropped_data_prefixes_[i - 1];
      if (cur.kind == DroppedPrefixKind::INDEX && cur.table_id == table_id &&
          cur.sub_id == index_id) {
        return;
      }
    }
    dropped_data_prefixes_.push_back(
        DroppedDataPrefix{table_id, index_id, DroppedPrefixKind::INDEX});
  }

  void RecordDroppedBlobColumnPrefix(uint32_t storage_id, uint32_t col_id) {
    if (storage_id == 0 || col_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().dropped_prefixes_len;
    for (size_t i = dropped_data_prefixes_.size(); i > floor; --i) {
      const DroppedDataPrefix& cur = dropped_data_prefixes_[i - 1];
      if (cur.kind == DroppedPrefixKind::BLOB_COLUMN &&
          cur.table_id == storage_id && cur.sub_id == col_id) {
        return;
      }
    }
    dropped_data_prefixes_.push_back(DroppedDataPrefix{
        storage_id, col_id, DroppedPrefixKind::BLOB_COLUMN});
  }

  void RecordTableWriteEffect(uint32_t table_id, bool clear_stats,
                              bool mark_rewritten) {
    if (table_id == 0 || (!clear_stats && !mark_rewritten)) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().table_effects_len;
    for (size_t i = table_write_effects_.size(); i > floor; --i) {
      TableWriteEffect& cur = table_write_effects_[i - 1];
      if (cur.table_id == table_id) {
        cur.clear_stats = cur.clear_stats || clear_stats;
        cur.mark_rewritten = cur.mark_rewritten || mark_rewritten;
        return;
      }
    }
    table_write_effects_.push_back(
        TableWriteEffect{table_id, clear_stats, mark_rewritten});
  }

  // Records whether an in-transaction table mutation changed schema metadata
  // (`schema_mutated`), columnar replica options (`replica_mutated`), parent
  // partition topology (`topology_mutated`), and/or `APPEND_ONLY` staging
  // generation (`storage_gen_mutated`). Coalesced above the active savepoint
  // watermark so `ROLLBACK TO SAVEPOINT` unwinds cleanly.
  void RecordTableEpochMutation(uint32_t table_id, bool schema_mutated,
                                bool replica_mutated,
                                bool topology_mutated = false,
                                bool storage_gen_mutated = false,
                                bool cagg_mutated = false) {
    if (table_id == 0 || (!schema_mutated && !replica_mutated &&
                          !topology_mutated && !storage_gen_mutated &&
                          !cagg_mutated)) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().table_epoch_mutations_len;
    for (size_t i = table_epoch_mutations_.size(); i > floor; --i) {
      TableEpochMutation& cur = table_epoch_mutations_[i - 1];
      if (cur.table_id == table_id) {
        cur.schema_mutated = cur.schema_mutated || schema_mutated;
        cur.replica_mutated = cur.replica_mutated || replica_mutated;
        cur.topology_mutated = cur.topology_mutated || topology_mutated;
        cur.storage_gen_mutated =
            cur.storage_gen_mutated || storage_gen_mutated;
        cur.cagg_mutated = cur.cagg_mutated || cagg_mutated;
        return;
      }
    }
    table_epoch_mutations_.push_back(TableEpochMutation{
        table_id, schema_mutated, replica_mutated, topology_mutated,
        storage_gen_mutated, cagg_mutated});
  }

  // Records logical `table_id` as truncated within this transaction (coalesced
  // above the active savepoint watermark so `ROLLBACK TO SAVEPOINT` unwinds it
  // cleanly). Used at commit time to treat `TRUNCATE` as a whole-table write
  // in `SsiManager` and emit `ChangeOp::TRUNCATE` onto `ChangeStream`.
  void RecordTruncatedTable(uint32_t table_id) {
    if (table_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().truncated_tables_len;
    for (size_t i = truncated_table_ids_.size(); i > floor; --i) {
      if (truncated_table_ids_[i - 1] == table_id) {
        return;
      }
    }
    truncated_table_ids_.push_back(table_id);
  }

  // Records or updates staged sequence runtime state for `seq_id`, coalescing
  // in-place above the active savepoint watermark so repeated `nextval()` calls
  // on an uncommitted sequence consume O(1) memory while remaining fully
  // rollbackable across `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`.
  void RecordSeqRuntime(uint32_t seq_id, int64_t last_val, bool is_called,
                        bool is_reset,
                        bool altered_committed_without_restart = false) {
    if (seq_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().seq_runtimes_len;
    for (size_t i = staged_seq_runtimes_.size(); i > floor; --i) {
      StagedSeqRuntime& cur = staged_seq_runtimes_[i - 1];
      if (cur.seq_id == seq_id) {
        cur.last_val = last_val;
        cur.is_called = is_called;
        cur.is_reset = cur.is_reset || is_reset;
        // Direct assignment (not `||`) so a subsequent `ALTER SEQUENCE ...
        // RESTART` or staged `nextval`/`setval` clears an earlier
        // `altered_committed_without_restart = true` marker within the same
        // savepoint frame.
        cur.altered_committed_without_restart =
            altered_committed_without_restart;
        return;
      }
    }
    staged_seq_runtimes_.push_back(StagedSeqRuntime{
        seq_id,
        last_val,
        is_called,
        is_reset,
        altered_committed_without_restart,
    });
  }

  // Records a savepoint-rollbackable post-commit sidecar lifecycle transition
  // (for `COLUMNAR_REPLICA`, `VECTOR_INDEX`, or `TEXT_INDEX`), delivered
  // strictly AFTER `ReleaseOrHandoffLeader()` on durable COMMIT.
  void RecordSidecarOp(SidecarDdlOp op) {
    if (op.table_id == 0 && op.index_id == 0) {
      return;
    }
    if (op.kind == SidecarKind::COLUMNAR_REPLICA && op.new_artifact_id == 0 &&
        op.old_artifact_id == 0) {
      return;
    }
    sidecar_ops_.push_back(op);
  }

  // Allocates and advances the staged monotonic `_rowid` counter for an
  // uncommitted keyless table created in this transaction. Not rewound by
  // `ROLLBACK TO SAVEPOINT`; filtered to surviving `table_id`s on COMMIT.
  [[nodiscard]] int64_t AllocateStagedRowId(uint32_t table_id) {
    for (auto& [tid, next_val] : staged_rowid_next_) {
      if (tid == table_id) {
        const int64_t allocated = next_val;
        ++next_val;
        return allocated;
      }
    }
    staged_rowid_next_.emplace_back(table_id, 2);
    return 1;
  }

  // --- Inspection Helpers --------------------------------------------------

  [[nodiscard]] bool IsKeyDropped(std::string_view logical_key) const noexcept {
    if (dropped_data_prefixes_.empty() || logical_key.size() < 5) {
      return false;
    }

    const uint8_t tag = static_cast<uint8_t>(logical_key[0]);
    if (tag != KeyCodec::kTablePrefix && tag != KeyCodec::kIndexPrefix &&
        tag != KeyCodec::kBlobPrefix) {
      return false;
    }

    const uint32_t tid =
        (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[1])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[3])) << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(logical_key[4]));

    if (tag == KeyCodec::kTablePrefix) {
      for (const DroppedDataPrefix& p : dropped_data_prefixes_) {
        if (p.kind == DroppedPrefixKind::TABLE && p.table_id == tid) {
          return true;
        }
      }
      return false;
    }

    // Both `0x02` (`[0x02][tid 4B BE][iid 4B BE]...`) and `0x04`
    // (`[0x04][storage_id 4B BE][col_id 4B BE]...`) carry a 4-byte sub-ID at
    // bytes `[5..8]`.
    const bool has_sub = (logical_key.size() >= 9);
    const uint32_t sub =
        has_sub ? ((static_cast<uint32_t>(static_cast<uint8_t>(logical_key[5]))
                    << 24) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[6]))
                    << 16) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[7]))
                    << 8) |
                   static_cast<uint32_t>(static_cast<uint8_t>(logical_key[8])))
                : 0u;

    if (tag == KeyCodec::kBlobPrefix) {
      for (const DroppedDataPrefix& p : dropped_data_prefixes_) {
        if (p.kind == DroppedPrefixKind::TABLE && p.table_id == tid) {
          return true;
        }
        if (has_sub && p.kind == DroppedPrefixKind::BLOB_COLUMN &&
            p.table_id == tid && p.sub_id == sub) {
          return true;
        }
      }
      return false;
    }

    for (const DroppedDataPrefix& p : dropped_data_prefixes_) {
      if (p.kind == DroppedPrefixKind::TABLE && p.table_id == tid) {
        return true;
      }
      if (has_sub && p.kind == DroppedPrefixKind::INDEX && p.table_id == tid &&
          p.sub_id == sub) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool HasClearedStatsForTable(uint32_t table_id) const noexcept {
    for (const TableWriteEffect& eff : table_write_effects_) {
      if (eff.table_id == table_id && eff.clear_stats) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] std::optional<StagedSeqRuntime> FindLatestSeqRuntime(
      uint32_t seq_id) const noexcept {
    for (const auto& staged_seq_runtime :
         std::views::reverse(staged_seq_runtimes_)) {
      if (staged_seq_runtime.seq_id == seq_id) {
        return staged_seq_runtime;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] const std::vector<DeferredDropOp>& deferred_drops()
      const noexcept {
    return deferred_drops_;
  }

  [[nodiscard]] const std::vector<DroppedDataPrefix>& dropped_data_prefixes()
      const noexcept {
    return dropped_data_prefixes_;
  }

  [[nodiscard]] const std::vector<TableWriteEffect>& table_write_effects()
      const noexcept {
    return table_write_effects_;
  }

  [[nodiscard]] const std::vector<TableEpochMutation>& table_epoch_mutations()
      const noexcept {
    return table_epoch_mutations_;
  }

  [[nodiscard]] const std::vector<uint32_t>& truncated_table_ids()
      const noexcept {
    return truncated_table_ids_;
  }

  [[nodiscard]] const std::vector<StagedSeqRuntime>& staged_seq_runtimes()
      const noexcept {
    return staged_seq_runtimes_;
  }

  [[nodiscard]] const std::vector<SidecarDdlOp>& sidecar_ops() const noexcept {
    return sidecar_ops_;
  }

  // Records a structural barrier PAX ledger op (`HOT <-> COLD` seal/thaw,
  // `COLD` patch re-compaction, `S_stage` flush, or `L2_OLAP` compaction).
  void RecordPaxSegmentOp(StagedPaxSegmentOp op) {
    pax_segment_ops_.push_back(std::move(op));
  }

  [[nodiscard]] const std::vector<StagedPaxSegmentOp>& pax_segment_ops()
      const noexcept {
    return pax_segment_ops_;
  }

  // Records a non-UDT `cf_sys` key deletion to be staged atomically inside
  // `CatalogStore::ValidateStageAndCommitDdl()` (e.g., clearing a Phase-1 thaw
  // staging marker `thaw_staging:<S_hot>` in the same batch as `cf_meta`).
  void RecordSysDelete(std::string key) {
    if (!key.empty()) {
      sys_deletes_.push_back(std::move(key));
    }
  }

  [[nodiscard]] const std::vector<std::string>& sys_deletes() const noexcept {
    return sys_deletes_;
  }

  // Records a non-UDT `cf_sys` key put to be staged atomically inside
  // `CatalogStore::ValidateStageAndCommitDdl()` (e.g., persisting monotonic
  // `ttl_dropped_upper:<parent_tid>` in the exact batch as a TTL partition
  // drop).
  void RecordSysPut(std::string key, std::string value) {
    if (!key.empty()) {
      sys_puts_.emplace_back(std::move(key), std::move(value));
    }
  }

  [[nodiscard]] const std::vector<std::pair<std::string, std::string>>&
  sys_puts() const noexcept {
    return sys_puts_;
  }

  // Records a Continuous Aggregate `matview_id` dropped inside this
  // transaction so `ExecuteBarrierDdlCommit` skips staging any same-txn
  // `cagg_dirty:<mv_id>:*` entries for it.
  void RecordDroppedMatviewId(uint32_t matview_id) {
    if (matview_id != 0) {
      dropped_matview_ids_.push_back(matview_id);
    }
  }

  [[nodiscard]] const std::vector<uint32_t>& dropped_matview_ids()
      const noexcept {
    return dropped_matview_ids_;
  }

  [[nodiscard]] const std::vector<std::pair<uint32_t, int64_t>>&
  staged_rowid_next() const noexcept {
    return staged_rowid_next_;
  }

  // --- Savepoint Synchronization (Called Automatically by Transaction) -----

  void PushSavepoint() {
    savepoints_.push_back(Watermark{
        deferred_drops_.size(),
        dropped_data_prefixes_.size(),
        table_write_effects_.size(),
        table_epoch_mutations_.size(),
        truncated_table_ids_.size(),
        staged_seq_runtimes_.size(),
        sidecar_ops_.size(),
        pax_segment_ops_.size(),
        sys_deletes_.size(),
        sys_puts_.size(),
        dropped_matview_ids_.size(),
    });
  }

  void RollbackToSavepoint(
      size_t sp_idx,
      std::vector<std::string>* orphan_pax_paths_out = nullptr) {
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    const Watermark wm = savepoints_[sp_idx];
    if (orphan_pax_paths_out != nullptr &&
        wm.pax_segment_ops_len < pax_segment_ops_.size()) {
      for (size_t i = wm.pax_segment_ops_len; i < pax_segment_ops_.size();
           ++i) {
        if (pax_segment_ops_[i].op == PaxLedgerOpKind::REGISTER_SEGMENT &&
            !pax_segment_ops_[i].staging_file_path.empty()) {
          orphan_pax_paths_out->push_back(
              pax_segment_ops_[i].staging_file_path);
        }
      }
    }
    deferred_drops_.resize(wm.deferred_drops_len);
    dropped_data_prefixes_.resize(wm.dropped_prefixes_len);
    table_write_effects_.resize(wm.table_effects_len);
    table_epoch_mutations_.resize(wm.table_epoch_mutations_len);
    truncated_table_ids_.resize(wm.truncated_tables_len);
    staged_seq_runtimes_.resize(wm.seq_runtimes_len);
    sidecar_ops_.resize(wm.sidecar_ops_len);
    pax_segment_ops_.resize(wm.pax_segment_ops_len);
    sys_deletes_.resize(wm.sys_deletes_len);
    sys_puts_.resize(wm.sys_puts_len);
    dropped_matview_ids_.resize(wm.dropped_matview_ids_len);
    // Keep `savepoints_[sp_idx]` active per PostgreSQL semantics, discarding
    // inner savepoints created after it.
    savepoints_.resize(sp_idx + 1);
  }

  void ReleaseSavepoint(size_t sp_idx) noexcept {
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    savepoints_.resize(sp_idx);
  }

  // Collects `staging_file_path` of every uncommitted barrier
  // `REGISTER_SEGMENT` op before discarding the journal on abort.
  void CollectUncommittedPaxOrphanPaths(
      std::vector<std::string>* orphan_pax_paths_out) const {
    if (orphan_pax_paths_out == nullptr) {
      return;
    }
    for (const StagedPaxSegmentOp& op : pax_segment_ops_) {
      if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT &&
          !op.staging_file_path.empty()) {
        orphan_pax_paths_out->push_back(op.staging_file_path);
      }
    }
  }

  void Clear() noexcept {
    deferred_drops_.clear();
    dropped_data_prefixes_.clear();
    table_write_effects_.clear();
    table_epoch_mutations_.clear();
    truncated_table_ids_.clear();
    staged_seq_runtimes_.clear();
    sidecar_ops_.clear();
    pax_segment_ops_.clear();
    sys_deletes_.clear();
    sys_puts_.clear();
    dropped_matview_ids_.clear();
    staged_rowid_next_.clear();
    savepoints_.clear();
  }

 private:
  struct Watermark {
    size_t deferred_drops_len = 0;
    size_t dropped_prefixes_len = 0;
    size_t table_effects_len = 0;
    size_t table_epoch_mutations_len = 0;
    size_t truncated_tables_len = 0;
    size_t seq_runtimes_len = 0;
    size_t sidecar_ops_len = 0;
    size_t pax_segment_ops_len = 0;
    size_t sys_deletes_len = 0;
    size_t sys_puts_len = 0;
    size_t dropped_matview_ids_len = 0;
  };

  std::vector<DeferredDropOp> deferred_drops_;
  std::vector<DroppedDataPrefix> dropped_data_prefixes_;
  std::vector<TableWriteEffect> table_write_effects_;
  std::vector<TableEpochMutation> table_epoch_mutations_;
  std::vector<uint32_t> truncated_table_ids_;
  std::vector<StagedSeqRuntime> staged_seq_runtimes_;
  std::vector<SidecarDdlOp> sidecar_ops_;
  std::vector<StagedPaxSegmentOp> pax_segment_ops_;
  std::vector<std::string> sys_deletes_;
  std::vector<std::pair<std::string, std::string>> sys_puts_;
  std::vector<uint32_t> dropped_matview_ids_;
  std::vector<std::pair<uint32_t, int64_t>> staged_rowid_next_;
  std::vector<Watermark> savepoints_;
};

}  // namespace rocksql
