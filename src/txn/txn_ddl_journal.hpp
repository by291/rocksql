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

#include "storage/key_codec.hpp"

namespace rocksql {

class TxnDdlJournal {
 public:
  // Deferred `cf_data` / `cf_index` key ranges and/or retired columnar replica
  // / vector artifact IDs to persist into `cf_sys["gc_drop:<id>"]` at commit.
  struct DeferredDropOp {
    std::vector<std::pair<std::string, std::string>> ranges;
    uint32_t dropped_committed_table_id = 0;
    std::vector<uint64_t> columnar_replica_ids;
    std::vector<uint64_t> vector_artifact_ids;
    std::vector<uint64_t> text_artifact_ids;
  };

  // Prefix filter marking a table (`is_index == false`) or single secondary
  // index (`is_index == true`) whose buffered `0x01`/`0x02` writes in this
  // transaction must be skipped at commit.
  struct DroppedDataPrefix {
    uint32_t table_id = 0;
    uint32_t index_id = 0;
    bool is_index = false;
  };

  // Per-table write/stats side effect staged by `TRUNCATE`, `DROP TABLE`, or
  // row-rewriting `ALTER TABLE`.
  struct TableWriteEffect {
    uint32_t table_id = 0;
    bool clear_stats = false;
    bool mark_rewritten = false;
  };

  // Per-table catalog epoch mutation classification staged alongside `0x03`
  // table upserts so commit-time epoch bumping distinguishes pure columnar
  // replica option updates (`!schema_mutated && replica_mutated`, bumping ONLY
  // `TableEpochPair::replica_epoch`) from schema-level DDL (`schema_mutated`,
  // bumping `schema_epoch` and, when `replica_mutated`, also `replica_epoch`).
  struct TableEpochMutation {
    uint32_t table_id = 0;
    bool schema_mutated = false;
    bool replica_mutated = false;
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

  // Post-commit columnar replica lifecycle event staged by DDL (`CREATE TABLE
  // ... WITH (columnar_replica = on)`, `ALTER TABLE SET/RESET`, full-table
  // rewrites, `TRUNCATE`, `DROP TABLE`). Unwound automatically across
  // `ROLLBACK TO SAVEPOINT` and delivered strictly AFTER
  // `ReleaseOrHandoffLeader()` on transaction COMMIT (never on ROLLBACK).
  struct ColumnarReplicaDdlOp {
    uint32_t table_id = 0;
    uint64_t new_replica_id = 0;
    uint64_t old_replica_id = 0;
    bool prebuilt_already_activated = false;
  };

  // Post-commit HNSW vector index lifecycle event staged by DDL (`DROP INDEX`,
  // `DROP TABLE`, `TRUNCATE TABLE`, or `ALTER TABLE` touching an HNSW index).
  // Unwound automatically across `ROLLBACK TO SAVEPOINT` and delivered strictly
  // AFTER `ReleaseOrHandoffLeader()` on durable COMMIT.
  struct VectorIndexDdlOp {
    uint32_t table_id = 0;
    uint32_t dropped_index_id = 0;
    bool is_drop_table = false;
    bool refresh_table_indexes = false;
    bool preserves_existing_index = false;
    bool rotates_all_indexes = false;
  };

  // Post-commit BM25 full-text index lifecycle event staged by DDL (`DROP
  // INDEX`, `DROP TABLE`, `TRUNCATE TABLE`, or `ALTER TABLE` touching a BM25
  // index). Unwound automatically across `ROLLBACK TO SAVEPOINT` and delivered
  // strictly AFTER `ReleaseOrHandoffLeader()` on durable COMMIT.
  struct TextIndexDdlOp {
    uint32_t table_id = 0;
    uint32_t dropped_index_id = 0;
    bool is_drop_table = false;
    bool refresh_table_indexes = false;
    bool preserves_existing_index = false;
    bool rotates_all_indexes = false;
  };

  TxnDdlJournal() = default;

  // Returns true iff no rollbackable DDL side effects and no staged `_rowid`
  // counters are recorded.
  [[nodiscard]] bool Empty() const noexcept {
    return deferred_drops_.empty() && dropped_data_prefixes_.empty() &&
           table_write_effects_.empty() && table_epoch_mutations_.empty() &&
           truncated_table_ids_.empty() && staged_seq_runtimes_.empty() &&
           columnar_replica_ops_.empty() && vector_index_ops_.empty() &&
           text_index_ops_.empty() && staged_rowid_next_.empty();
  }

  // --- Recording Mutators --------------------------------------------------

  void RecordDeferredDrop(
      std::vector<std::pair<std::string, std::string>> ranges,
      uint32_t dropped_committed_table_id = 0,
      std::vector<uint64_t> columnar_replica_ids = {},
      std::vector<uint64_t> vector_artifact_ids = {},
      std::vector<uint64_t> text_artifact_ids = {}) {
    if (ranges.empty() && dropped_committed_table_id == 0 &&
        columnar_replica_ids.empty() && vector_artifact_ids.empty() &&
        text_artifact_ids.empty()) {
      return;
    }
    deferred_drops_.push_back(DeferredDropOp{
        std::move(ranges),
        dropped_committed_table_id,
        std::move(columnar_replica_ids),
        std::move(vector_artifact_ids),
        std::move(text_artifact_ids),
    });
  }

  void RecordDeferredColumnarDrop(uint64_t replica_id) {
    if (replica_id == 0) {
      return;
    }
    RecordDeferredDrop({}, /*dropped_committed_table_id=*/0, {replica_id});
  }

  void RecordDroppedTableDataPrefix(uint32_t table_id) {
    if (table_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().dropped_prefixes_len;
    for (size_t i = dropped_data_prefixes_.size(); i > floor; --i) {
      const DroppedDataPrefix& cur = dropped_data_prefixes_[i - 1];
      if (!cur.is_index && cur.table_id == table_id) {
        return;
      }
    }
    dropped_data_prefixes_.push_back(
        DroppedDataPrefix{table_id, /*index_id=*/0, /*is_index=*/false});
  }

  void RecordDroppedIndexDataPrefix(uint32_t table_id, uint32_t index_id) {
    if (table_id == 0 || index_id == 0) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().dropped_prefixes_len;
    for (size_t i = dropped_data_prefixes_.size(); i > floor; --i) {
      const DroppedDataPrefix& cur = dropped_data_prefixes_[i - 1];
      if (cur.is_index && cur.table_id == table_id &&
          cur.index_id == index_id) {
        return;
      }
    }
    dropped_data_prefixes_.push_back(
        DroppedDataPrefix{table_id, index_id, /*is_index=*/true});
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
  // (`schema_mutated`) and/or columnar replica metadata (`replica_mutated`).
  // Coalesced above the active savepoint watermark so `ROLLBACK TO SAVEPOINT`
  // unwinds speculative schema/replica mutations cleanly.
  void RecordTableEpochMutation(uint32_t table_id, bool schema_mutated,
                                bool replica_mutated) {
    if (table_id == 0 || (!schema_mutated && !replica_mutated)) {
      return;
    }
    const size_t floor =
        savepoints_.empty() ? 0 : savepoints_.back().table_epoch_mutations_len;
    for (size_t i = table_epoch_mutations_.size(); i > floor; --i) {
      TableEpochMutation& cur = table_epoch_mutations_[i - 1];
      if (cur.table_id == table_id) {
        cur.schema_mutated = cur.schema_mutated || schema_mutated;
        cur.replica_mutated = cur.replica_mutated || replica_mutated;
        return;
      }
    }
    table_epoch_mutations_.push_back(
        TableEpochMutation{table_id, schema_mutated, replica_mutated});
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

  // Records a savepoint-rollbackable post-commit columnar replica lifecycle
  // transition for `table_id`.
  void RecordColumnarReplicaOp(uint32_t table_id, uint64_t new_replica_id,
                               uint64_t old_replica_id,
                               bool prebuilt_already_activated = false) {
    if (table_id == 0 || (new_replica_id == 0 && old_replica_id == 0)) {
      return;
    }
    columnar_replica_ops_.push_back(ColumnarReplicaDdlOp{
        table_id,
        new_replica_id,
        old_replica_id,
        prebuilt_already_activated,
    });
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
    if (tag != KeyCodec::kTablePrefix && tag != KeyCodec::kIndexPrefix) {
      return false;
    }

    const uint32_t tid =
        (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[1])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[3])) << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(logical_key[4]));

    if (tag == KeyCodec::kTablePrefix) {
      for (const DroppedDataPrefix& p : dropped_data_prefixes_) {
        if (!p.is_index && p.table_id == tid) {
          return true;
        }
      }
      return false;
    }

    // `0x02` secondary index key: `[0x02][tid 4B BE][iid 4B BE]...`
    const bool has_iid = (logical_key.size() >= 9);
    const uint32_t iid =
        has_iid ? ((static_cast<uint32_t>(static_cast<uint8_t>(logical_key[5]))
                    << 24) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[6]))
                    << 16) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[7]))
                    << 8) |
                   static_cast<uint32_t>(static_cast<uint8_t>(logical_key[8])))
                : 0u;

    for (const DroppedDataPrefix& p : dropped_data_prefixes_) {
      if (!p.is_index && p.table_id == tid) {
        return true;
      }
      if (has_iid && p.is_index && p.table_id == tid && p.index_id == iid) {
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

  void RecordVectorIndexOp(uint32_t table_id, uint32_t dropped_index_id = 0,
                           bool is_drop_table = false,
                           bool refresh_table_indexes = false,
                           bool preserves_existing_index = false,
                           bool rotates_all_indexes = false) {
    if (table_id == 0 && dropped_index_id == 0) {
      return;
    }
    vector_index_ops_.push_back(VectorIndexDdlOp{
        table_id,
        dropped_index_id,
        is_drop_table,
        refresh_table_indexes,
        preserves_existing_index,
        rotates_all_indexes,
    });
  }

  void RecordTextIndexOp(uint32_t table_id, uint32_t dropped_index_id = 0,
                         bool is_drop_table = false,
                         bool refresh_table_indexes = false,
                         bool preserves_existing_index = false,
                         bool rotates_all_indexes = false) {
    if (table_id == 0 && dropped_index_id == 0) {
      return;
    }
    text_index_ops_.push_back(TextIndexDdlOp{
        table_id,
        dropped_index_id,
        is_drop_table,
        refresh_table_indexes,
        preserves_existing_index,
        rotates_all_indexes,
    });
  }

  [[nodiscard]] const std::vector<ColumnarReplicaDdlOp>& columnar_replica_ops()
      const noexcept {
    return columnar_replica_ops_;
  }

  [[nodiscard]] const std::vector<VectorIndexDdlOp>& vector_index_ops()
      const noexcept {
    return vector_index_ops_;
  }

  [[nodiscard]] const std::vector<TextIndexDdlOp>& text_index_ops()
      const noexcept {
    return text_index_ops_;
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
        columnar_replica_ops_.size(),
        vector_index_ops_.size(),
        text_index_ops_.size(),
    });
  }

  void RollbackToSavepoint(size_t sp_idx) noexcept {
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    const Watermark wm = savepoints_[sp_idx];
    deferred_drops_.resize(wm.deferred_drops_len);
    dropped_data_prefixes_.resize(wm.dropped_prefixes_len);
    table_write_effects_.resize(wm.table_effects_len);
    table_epoch_mutations_.resize(wm.table_epoch_mutations_len);
    truncated_table_ids_.resize(wm.truncated_tables_len);
    staged_seq_runtimes_.resize(wm.seq_runtimes_len);
    columnar_replica_ops_.resize(wm.columnar_replica_ops_len);
    vector_index_ops_.resize(wm.vector_index_ops_len);
    text_index_ops_.resize(wm.text_index_ops_len);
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

  void Clear() noexcept {
    deferred_drops_.clear();
    dropped_data_prefixes_.clear();
    table_write_effects_.clear();
    table_epoch_mutations_.clear();
    truncated_table_ids_.clear();
    staged_seq_runtimes_.clear();
    columnar_replica_ops_.clear();
    vector_index_ops_.clear();
    text_index_ops_.clear();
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
    size_t columnar_replica_ops_len = 0;
    size_t vector_index_ops_len = 0;
    size_t text_index_ops_len = 0;
  };

  std::vector<DeferredDropOp> deferred_drops_;
  std::vector<DroppedDataPrefix> dropped_data_prefixes_;
  std::vector<TableWriteEffect> table_write_effects_;
  std::vector<TableEpochMutation> table_epoch_mutations_;
  std::vector<uint32_t> truncated_table_ids_;
  std::vector<StagedSeqRuntime> staged_seq_runtimes_;
  std::vector<ColumnarReplicaDdlOp> columnar_replica_ops_;
  std::vector<VectorIndexDdlOp> vector_index_ops_;
  std::vector<TextIndexDdlOp> text_index_ops_;
  std::vector<std::pair<uint32_t, int64_t>> staged_rowid_next_;
  std::vector<Watermark> savepoints_;
};

}  // namespace rocksql
