#pragma once

// =============================================================================
// catalog/catalog.hpp — Persistent JSON Catalog & Chunked Sequence Allocator
// =============================================================================
//
// Manages RockSQL table/index schemas and persistent monotonic ID sequences in
// RocksDB's `cf_meta` column family, backed by an in-memory cache for fast
// lookups during binding and planning.
//
// Persistence Layout (`cf_meta`):
//   - `"table:<table_id>"`       -> JSON representation of `TableCatalogEntry`
//                                   (including attached `indexes` array)
//   - `"stats:<table_id>"`       -> JSON representation of `TableStats`
//                                   (row_count + per-column null_frac/ndv/
//                                   PG-text min_val & max_val)
//   - `"seq:next_table_id"`      -> decimal string of next unassigned `table_id`
//   - `"seq:next_index_id"`      -> decimal string of next unassigned `index_id`
//   - `"seq:rowid:<table_id>"`   -> decimal string of persisted `_rowid` high-
//                                   water mark (advanced in chunks of 64)
//
// Concurrency & Lock Hierarchy:
//   Locks across `Catalog`, `LockManager`, and `TxnManager` prevent deadlocks
//   and DDL/DML races:
//     1. Table/Index MDL (`LockManager`, acquired by `Session` strictly BEFORE
//        binding/executing): Coordinates DDL vs DML/SELECT at per-table and
//        per-index-name granularity (`RELATION` / `OBJECT`). `Catalog` methods
//        NEVER acquire MDL locks internally.
//     2. `cache_mu_` (`std::shared_mutex`): Protects the in-memory table/index
//        and optimizer stats maps (`tables_by_name_`, `tables_by_id_`,
//        `indexes_by_name_`, `stats_by_table_id_`), `next_table_id_`,
//        `next_index_id_`, per-transaction `txn_overlays_`, and
//        `pending_drops_`.
//     3. `TxnManager` Active Leader Role (`commit_queue_mu_`): Acquired by
//        `CreateIndex` / `DropTable` / `DropIndex` (via
//        `TxnManager::CommitExternalBatch`) while holding `cache_mu_`, and by
//        `TxnManager::Commit()` when flushing transactional DDL + DML
//        mutations in one single atomic RocksDB `WriteBatch`.
//        Strict Lock Order:
//          `LockManager::State::mu` (leaf, acquired/released outside `Catalog`)
//          `cache_mu_` -> `[Active Leader Role]` -> `meta_seq_persist_mu_` (leaf)
//          `cache_mu_` -> `seq_mu_` (leaf)
//        Consequently, `TxnManager::Commit()` MUST call
//        `PrepareTxnOverlayCommit()` BEFORE entering the commit pipeline and
//        `ApplyTxnOverlayCommit()` strictly AFTER releasing leadership so
//        `cache_mu_` is NEVER acquired inside `[Active Leader Role]`.
//     4. `seq_mu_` (`std::mutex`): Protects `_rowid` chunk allocation state
//        (`rowid_seqs_` and `ov->staged_rowid_next`), allowing concurrent DML
//        transactions to allocate unique `_rowid`s safely.
//     5. `meta_seq_persist_mu_` (`std::mutex`): Leaf mutex serializing
//        `(ComputeMonotonicNext*IdToPersist + batch.Put + engine_->WriteBatch)`
//        between `Catalog::CreateTable` (holding `cache_mu_`) and
//        `TxnManager::ExecuteBarrierDdlCommit` (holding Active Leader) so
//        `cf_meta["seq:next_table_id"]` and `cf_meta["seq:next_index_id"]` can
//        never regress on disk under out-of-order concurrent DDL commits.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "txn/txn_commit_participant.hpp"

namespace rocksdb {
class WriteBatch;
}  // namespace rocksdb

namespace rocksql {

class LockManager;
class RocksEngine;
class SessionRegistry;
class SsiManager;
class Transaction;
class TxnManager;

// RAII thread-local catalog view selector.
//
// Why `ScopedCatalogTxnView` exists:
//   With concurrent per-transaction `TxnCatalogOverlay` entries in
//   `Catalog::txn_overlays_`, a thread executing queries or binding DDL inside
//   an explicit transaction must observe ONLY its own uncommitted schema
//   overlay (plus committed global metadata), while viewer `0` (and other
//   concurrent transactions) observe zero uncommitted DDL from any other
//   transaction. Nesting restores the prior thread-local viewer ID cleanly on
//   scope exit.
class ScopedCatalogTxnView {
 public:
  explicit ScopedCatalogTxnView(uint64_t txn_id) noexcept;
  ~ScopedCatalogTxnView();

  ScopedCatalogTxnView(const ScopedCatalogTxnView&) = delete;
  ScopedCatalogTxnView& operator=(const ScopedCatalogTxnView&) = delete;
  ScopedCatalogTxnView(ScopedCatalogTxnView&&) = delete;
  ScopedCatalogTxnView& operator=(ScopedCatalogTxnView&&) = delete;

  // Returns the calling thread's active viewer transaction ID (`0` = committed
  // global metadata only).
  [[nodiscard]] static uint64_t CurrentTxnId() noexcept;

 private:
  uint64_t prev_txn_id_ = 0;
};

// RAII thread-local session `search_path` selector.
//
// Mirrors `ScopedCatalogTxnView`: `Session` installs the active session's
// `search_path` around MDL extraction, binding, planning, and execution, while
// `Binder` temporarily pushes `view.created_search_path` while expanding a
// view's stored query so callers changing `search_path` never silently re-bind
// views onto different tables.
class ScopedSearchPath {
 public:
  explicit ScopedSearchPath(std::vector<std::string> path);
  ~ScopedSearchPath();

  ScopedSearchPath(const ScopedSearchPath&) = delete;
  ScopedSearchPath& operator=(const ScopedSearchPath&) = delete;
  ScopedSearchPath(ScopedSearchPath&&) = delete;
  ScopedSearchPath& operator=(ScopedSearchPath&&) = delete;

  // Returns the calling thread's active `search_path` entries (defaults to
  // `{"$user", "public"}` when no `ScopedSearchPath` is installed).
  [[nodiscard]] static const std::vector<std::string>& Current() noexcept;

  // Returns the canonical PostgreSQL default `search_path` (`"$user", public`).
  [[nodiscard]] static const std::vector<std::string>& DefaultPath() noexcept;

 private:
  std::vector<std::string> prev_path_;
  bool had_prev_ = false;
};

// Prepared RocksDB mutations, deferred drop ranges, and drop-filter sets
// extracted from `Catalog`'s per-transaction overlay for atomic inclusion in
// `TxnManager::Commit()`'s single WAL `WriteBatch`.
struct CatalogCommitPlan {
  bool has_ddl_changes = false;

  // All `table_id`s dropped or savepoint-rolled-back in this transaction (both
  // pre-existing dropped tables AND created-then-dropped or rolled-back
  // tables) so `TxnManager::Commit()` filters out their stale buffered
  // `cf_data` writes from `TxnWriteBuffer`.
  std::unordered_set<uint32_t> dropped_table_ids;

  // Pre-existing committed `table_id`s dropped in this transaction (used to
  // enqueue deferred physical drop ranges and notify `SsiManager` of
  // table-level conflicts).
  std::unordered_set<uint32_t> dropped_committed_table_ids;

  // All dropped or rolled-back `(table_id, index_id)` pairs encoded as
  // `(uint64_t{table_id} << 32) | index_id` so `TxnManager::Commit()` filters
  // out stale buffered `cf_data` index writes from `TxnWriteBuffer`.
  std::unordered_set<uint64_t> dropped_index_keys;

  // Surviving `(table_id, index_id)` keys created inside this transaction whose
  // `created_commit_ts` must be stamped with `effective_commit_ts` inside
  // `TxnManager::ExecuteBarrierDdlCommit`.
  std::unordered_set<uint64_t> created_index_keys;

  // Surviving per-table newly added CHECK names, FK IDs, and SET NOT NULL col
  // IDs requiring commit-timestamp stamping on `ALTER TABLE` commit so older
  // `REPEATABLE READ` snapshots do not observe post-snapshot constraints.
  std::unordered_map<uint32_t, std::unordered_set<std::string>>
      created_check_names;
  std::unordered_map<uint32_t, std::unordered_set<uint32_t>> created_fk_ids;
  std::unordered_map<uint32_t, std::unordered_set<uint32_t>>
      set_not_null_col_ids;

  // Surviving `table_id`s that underwent a destructive row-layout rewrite
  // (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`) inside
  // this transaction whose `min_compatible_read_ts` must be stamped with
  // `effective_commit_ts` inside `TxnManager::ExecuteBarrierDdlCommit`.
  std::unordered_set<uint32_t> rewritten_table_ids;

  // Surviving `table_id`s whose optimizer statistics were cleared inside this
  // transaction (e.g., `TRUNCATE` or row-rewriting `ALTER TABLE`) so
  // `ExecuteBarrierDdlCommit` skips counting their tombstones as pending
  // `AUTO-ANALYZE` mutations.
  std::unordered_set<uint32_t> cleared_stats_table_ids;

  // Surviving table snapshots requiring commit-timestamp stamping (either one
  // or more newly created indexes in `created_index_keys`, or membership in
  // `rewritten_table_ids`). Serialized into `table:<tid>` inside
  // `ExecuteBarrierDdlCommit` once `effective_commit_ts` is allocated.
  std::vector<std::shared_ptr<const TableCatalogEntry>> tables_to_stamp;

  // Half-open `cf_data` `[start, end)` ranges for pre-existing committed tables
  // or indexes dropped in this transaction. Persisted atomically into
  // `cf_meta["gc_drop:<20-digit-id>"]` with `drop_ts = commit_ts` rather than
  // issuing synchronous `WriteBatch::DeleteRange` during DDL commit.
  std::vector<std::pair<std::string, std::string>> deferred_drop_ranges;

  // Minimum monotonic `seq:next_table_id` / `seq:next_index_id` /
  // `seq:next_seq_id` / `seq:next_schema_id` / `seq:next_view_id` required on
  // disk if this transaction created surviving objects (`0` if none).
  uint32_t min_next_table_id = 0;
  uint32_t min_next_index_id = 0;
  uint32_t min_next_seq_id = 0;
  uint32_t min_next_schema_id = 0;
  uint32_t min_next_view_id = 0;
  uint32_t min_next_type_id = 0;
  uint32_t min_next_stat_id = 0;

  // `cf_meta` puts (`table:<id>`, `seq:rowid:<id>`, `seq_def:<id>`,
  // `seq_val:<id>`) and deletes (`table:<id>`, `stats:<id>`, `seq:rowid:<id>`,
  // `seq_def:<id>`, `seq_val:<id>`). Monotonic `seq:next_*_id`, stamped
  // `table:<id>` records in `tables_with_created_indexes`, and `gc_drop:<id>`
  // are appended atomically inside `TxnManager::ExecuteBarrierDdlCommit`.
  std::vector<std::pair<std::string, std::string>> meta_puts;
  std::vector<std::string> meta_deletes;
};

class Catalog : public TxnCommitParticipant {
 public:
  // `TxnCommitParticipant` interface implemented so `TxnManager` coordinates
  // transactional DDL barrier commits without including `catalog/` headers.
  [[nodiscard]] bool HasActiveOverlay(uint64_t txn_id) const override;
  [[nodiscard]] Result<std::unique_ptr<TxnCommitPlan>> PrepareCommit(
      uint64_t txn_id) override;
  [[nodiscard]] Status StageAndWriteBatch(
      TxnCommitPlan* plan, uint64_t effective_commit_ts,
      rocksdb::WriteBatch* batch,
      const std::function<Status()>& write_batch_fn) override;
  void ApplyCommit(uint64_t txn_id, const TxnCommitPlan* plan,
                   uint64_t effective_commit_ts) override;
  void ReleasePreparedBarriers(uint64_t txn_id) override;

  // `_rowid` high-water marks are persisted to `cf_meta` in batches of 64 so
  // 63 of 64 inserts allocate in memory without touching RocksDB, while crashes
  // or restarts strictly resume past the last persisted high-water mark.
  static constexpr int64_t kRowIdChunkSize = 64;

  // Minimum chunk span persisted ahead of in-memory `NextVal` calls for user
  // `SEQUENCE` objects (effective chunk = `max(cache_size, 32)`).
  static constexpr int64_t kMinSeqChunkSteps = 32;

  static constexpr const char* kTableKeyPrefix = "table:";
  static constexpr const char* kStatsKeyPrefix = "stats:";
  static constexpr const char* kSeqDefKeyPrefix = "seq_def:";
  static constexpr const char* kSeqValKeyPrefix = "seq_val:";
  static constexpr const char* kSchemaKeyPrefix = "schema:";
  static constexpr const char* kViewKeyPrefix = "view:";
  static constexpr const char* kTypeKeyPrefix = "type:";
  static constexpr const char* kSchemasInitializedKey =
      "meta:schemas_initialized";
  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kNextIndexIdKey = "seq:next_index_id";
  static constexpr const char* kNextSeqIdKey = "seq:next_seq_id";
  static constexpr const char* kNextSchemaIdKey = "seq:next_schema_id";
  static constexpr const char* kNextViewIdKey = "seq:next_view_id";
  static constexpr const char* kNextTypeIdKey = "seq:next_type_id";
  static constexpr const char* kNextStatIdKey = "seq:next_stat_id";
  static constexpr const char* kRowIdSeqKeyPrefix = "seq:rowid:";
  static constexpr const char* kGcDropKeyPrefix = "gc_drop:";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kPgCatalogSchema = "pg_catalog";
  static constexpr const char* kCurrentUserSchema = "rocksql";
  static constexpr const char* kHiddenRowIdColumnName = "_rowid";
  static constexpr uint32_t kPublicSchemaId = 1;
  static constexpr uint32_t kFirstUserTypeId = 20000;

  ~Catalog();

  Catalog(const Catalog&) = delete;
  Catalog& operator=(const Catalog&) = delete;
  Catalog(Catalog&&) = delete;
  Catalog& operator=(Catalog&&) = delete;

  // Loads all persisted tables, index definitions, sequence high-water marks,
  // and optimizer table statistics from `engine`'s `cf_meta` column family
  // into the in-memory cache.
  [[nodiscard]] static Result<std::unique_ptr<Catalog>> Load(
      RocksEngine* engine, bool sync_wal = true);

  // Attaches `Database::session_registry_` for live `pg_catalog.pg_stat_activity`
  // inspection. Standalone catalog instances keep this `nullptr`.
  void SetSessionRegistry(SessionRegistry* registry) noexcept {
    session_registry_ = registry;
  }

  [[nodiscard]] SessionRegistry* session_registry() const noexcept {
    return session_registry_;
  }

  // Attaches `TxnManager::lock_manager()` for live `pg_catalog.pg_locks`
  // inspection. Standalone catalog instances keep this `nullptr`.
  void SetLockManager(LockManager* lock_manager) noexcept {
    lock_manager_ = lock_manager;
  }

  [[nodiscard]] LockManager* lock_manager() const noexcept {
    return lock_manager_;
  }

  // Attaches `TxnManager::ssi_manager()` for live `pg_catalog.pg_locks`
  // `SIReadLock` inspection. Standalone catalog instances keep this `nullptr`.
  void SetSsiManager(SsiManager* ssi_manager) noexcept {
    ssi_manager_ = ssi_manager;
  }

  [[nodiscard]] SsiManager* ssi_manager() const noexcept {
    return ssi_manager_;
  }

  // Validates `req`, assigns a fresh `table_id`, forces `NOT NULL` on explicit
  // PK columns (or appends hidden `_rowid INT8 NOT NULL` if `pk_column_names`
  // is empty), and persists both the table JSON and updated `seq:next_table_id`
  // in a single atomic `WriteBatch`.
  //
  // Returns `42P07` (`DUPLICATE_TABLE`) if the table exists and `!if_not_exists`;
  // if `if_not_exists` is true and the table already exists, returns the
  // existing `TableCatalogEntry` without mutating storage.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> CreateTable(
      const CreateTableRequest& req);

  // Atomically removes `"table:<id>"`, `"seq:rowid:<id>"`, and `"stats:<id>"`
  // from `cf_meta` and enqueues a persistent deferred physical drop entry
  // `cf_meta["gc_drop:<20-digit-id>"]` carrying all table and secondary-index
  // `cf_data` ranges. When `txn_mgr != nullptr`, commits via
  // `txn_mgr->CommitExternalBatch` advancing `global_ts` as `drop_ts` so older
  // active snapshots satisfy `safe_gc_ts < drop_ts`; standalone callers without
  // a `TxnManager` pass `nullptr` (`drop_ts = 0`).
  //
  // Returns `42P01` (`UNDEFINED_TABLE`) if missing and `!if_exists`.
  [[nodiscard]] Status DropTable(std::string_view schema, std::string_view name,
                                 bool if_exists, TxnManager* txn_mgr = nullptr);

  // Validates `req`, verifies the target table exists (`42P01`) and index name
  // is unique in the target schema (`42710` unless `if_not_exists`), scans all
  // live committed rows at `txn_mgr->CurrentTimestamp()` to build index KV
  // entries (enforcing PostgreSQL `UNIQUE` non-NULL uniqueness `23505` while
  // permitting multiple NULLs), stamps `created_commit_ts = commit_ts`, and
  // commits all index KV entries + updated table JSON + monotonic
  // `seq:next_index_id` atomically via `txn_mgr->CommitExternalBatch`.
  [[nodiscard]] Result<IndexCatalogEntry> CreateIndex(
      const CreateIndexRequest& req, TxnManager* txn_mgr);

  // Atomically updates `"table:<table_id>"` JSON in `cf_meta` without the
  // dropped index and enqueues a persistent deferred physical drop entry
  // `cf_meta["gc_drop:<20-digit-id>"]` for `[EncodeIndexPrefix(tid, iid), ...)`.
  // When `txn_mgr != nullptr`, advances `global_ts` as `drop_ts` atomically.
  // Preserves `seq:next_index_id` so dropped index IDs are never reused.
  //
  // Returns `42704` (`UNDEFINED_OBJECT`) if missing and `!if_exists`.
  // Returns `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`) if the index backs a
  // `CREATE TABLE ... UNIQUE` constraint (`is_constraint == true`).
  [[nodiscard]] Status DropIndex(std::string_view schema,
                                 std::string_view index_name, bool if_exists,
                                 TxnManager* txn_mgr = nullptr);

  // --- Sequence DDL & Non-Transactional Runtime Operations ------------------

  // Validates `req`, assigns a fresh `seq_id`, verifies relation-namespace
  // uniqueness (`42P07` unless `if_not_exists`) and optional `OWNED BY` target,
  // and persists `seq_def:<id>`, `seq_val:<id>`, and monotonic `seq:next_seq_id`
  // atomically in `cf_meta`.
  [[nodiscard]] Result<SequenceCatalogEntry> CreateSequence(
      const CreateSequenceRequest& req);

  // Applies `req` to an existing committed sequence, validating bounds/type/
  // ownership (`22023`, `2BP01` on identity sequence ownership reassignment)
  // and persisting updated `seq_def:<id>` and (if restarted) `seq_val:<id>`.
  [[nodiscard]] Status AlterSequence(const AlterSequenceRequest& req);

  // Removes a standalone sequence from `cf_meta` (`seq_def:<id>`, `seq_val:<id>`)
  // and in-memory maps. Rejects sequences owned by a table column with `2BP01`.
  [[nodiscard]] Status DropSequence(std::string_view schema,
                                    std::string_view seq_name, bool if_exists);

  // --- Deferred Physical Drop Queue & Monotonic ID Helpers ------------------

  // Formats `cf_meta` key `"gc_drop:<20-digit-zero-padded-drop_id>"`.
  [[nodiscard]] static std::string GcDropMetaKey(uint64_t drop_id);

  // Serializes `table` into `table:<tid>` JSON while stamping `created_commit_ts
  // = commit_ts` on newly created indexes/checks/FKs, `not_null_commit_ts =
  // commit_ts` on newly `SET NOT NULL` columns, and `min_compatible_read_ts =
  // commit_ts` on row-rewritten tables. Pure-memory helper requiring zero locks.
  [[nodiscard]] static Result<std::string> BuildTableMetaJsonForCommit(
      const TableCatalogEntry& table, const CatalogCommitPlan& plan,
      uint64_t commit_ts);

  // Allocates the next strictly monotonic deferred-drop record ID.
  [[nodiscard]] uint64_t AllocateDeferredDropId() noexcept;

  // Lock-free CAS high-water-mark helpers ensuring out-of-order concurrent DDL
  // commits never regress persisted `seq:next_*_id` counters on disk.
  [[nodiscard]] uint32_t ComputeMonotonicNextTableIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextIndexIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextSeqIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextSchemaIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextViewIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextTypeIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextStatIdToPersist(
      uint32_t min_val) noexcept;

  // Leaf mutex serializing `(ComputeMonotonicNext*IdToPersist + batch.Put +
  // engine_->WriteBatch)` across `Catalog::CreateTable` and
  // `TxnManager::ExecuteBarrierDdlCommit`.
  [[nodiscard]] std::unique_lock<std::mutex> AcquireMetaSeqPersistLock() const {
    return std::unique_lock<std::mutex>(meta_seq_persist_mu_);
  }

  // Reclaims all persisted deferred drops with `drop_ts <= safe_gc_ts`:
  // snapshots eligible entries under shared `cache_mu_`, UNLOCKS `cache_mu_`
  // BEFORE issuing one atomic `WriteBatch` containing `DeleteRange(cf_data)`
  // + `Delete(cf_meta, "gc_drop:<id>")`, then erases reclaimed IDs under
  // unique `cache_mu_`. Returns the count of reclaimed entries.
  [[nodiscard]] Result<size_t> ReclaimDeferredDrops(uint64_t safe_gc_ts);

  // Returns the number of queued deferred physical drop entries in memory.
  [[nodiscard]] size_t PendingDeferredDropCount() const;

  // Returns true iff at least one queued deferred drop satisfies
  // `drop_ts <= safe_gc_ts` (pure in-memory check under shared `cache_mu_`).
  [[nodiscard]] bool HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const;

  // --- Transactional DDL Staging (`TxnCatalogOverlay`) ----------------------
  //
  // All `*InTxn` methods stage metadata mutations purely in memory inside
  // `txn_overlays_[txn_id]` (writing ZERO bytes to `cf_meta` or `cf_data`
  // before `COMMIT`) while remaining immediately visible ONLY to callers
  // wrapped in `ScopedCatalogTxnView(txn_id)` (and to `*InTxn` calls for
  // `txn_id` itself).

  // Validates `req`, assigns a fresh global monotonic `table_id`, and stages
  // the new table in `txn_overlays_[txn_id]` without touching RocksDB.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
  CreateTableInTxn(const CreateTableRequest& req, uint64_t txn_id,
                   size_t savepoint_depth);

  // Marks `(schema, name)` dropped inside `txn_overlays_[txn_id]` (together
  // with all attached indexes) without touching RocksDB until `COMMIT`.
  [[nodiscard]] Status DropTableInTxn(std::string_view schema,
                                      std::string_view name, bool if_exists,
                                      uint64_t txn_id, size_t savepoint_depth);

  // Validates `req`, checks `REPEATABLE READ` / `SERIALIZABLE` concurrent-DML
  // safety on pre-existing tables (`40001` if any `commit_ts > txn->read_ts()`
  // exists in `cf_data`), backfills index entries outside `cache_mu_` via
  // `txn->ScanPrefix()`, calls `txn->CommitStatement()`, and publishes the
  // index (with `created_commit_ts = 0` for RYOW) into
  // `txn_overlays_[txn_id]`.
  [[nodiscard]] Result<IndexCatalogEntry> CreateIndexInTxn(
      const CreateIndexRequest& req, Transaction* txn, size_t savepoint_depth);

  // Stages removal of `(schema, index_name)` from its owning table in
  // `txn_overlays_[txn_id]` without touching RocksDB until `COMMIT`.
  // Rejects `is_constraint == true` unique constraint indexes with `2BP01`.
  [[nodiscard]] Status DropIndexInTxn(std::string_view schema,
                                      std::string_view index_name,
                                      bool if_exists, uint64_t txn_id,
                                      size_t savepoint_depth);

  // Transactional sequence DDL staging: stages sequence creation, metadata +
  // `RESTART` modification, or deletion in `txn_overlays_[txn_id]` so `ROLLBACK`
  // and `ROLLBACK TO SAVEPOINT` unwind both schema metadata and staged counter
  // resets cleanly.
  [[nodiscard]] Result<SequenceCatalogEntry> CreateSequenceInTxn(
      const CreateSequenceRequest& req, uint64_t txn_id,
      size_t savepoint_depth);
  [[nodiscard]] Status AlterSequenceInTxn(const AlterSequenceRequest& req,
                                          uint64_t txn_id,
                                          size_t savepoint_depth);
  [[nodiscard]] Status DropSequenceInTxn(std::string_view schema,
                                         std::string_view seq_name,
                                         bool if_exists, uint64_t txn_id,
                                         size_t savepoint_depth);

  // Stages an updated `TableCatalogEntry` snapshot (e.g., `ALTER TABLE`, FK
  // `CASCADE` stripping on child tables) inside `txn_overlays_[txn_id]`,
  // updating table-name overrides, index-name overrides, dropped/created index
  // tracking, `rewritten_table_ids`, and `cleared_stats_table_ids` atomically.
  [[nodiscard]] Status StageTableMutationInTxn(
      uint64_t txn_id, size_t savepoint_depth,
      std::shared_ptr<const TableCatalogEntry> updated,
      const TableOverlayMutationFlags& flags);

  // Allocates a fresh global monotonic `index_id` for a transactional DDL
  // index creation or rebuild (`ALTER TABLE`), updating `min_next_index_id`.
  [[nodiscard]] Result<uint32_t> AllocateIndexIdInTxn(uint64_t txn_id,
                                                      size_t savepoint_depth);

  // Removes a column-owned sequence inside `txn_overlays_[txn_id]` (bypassing
  // standalone `2BP01` checks for `ALTER TABLE DROP COLUMN` cascade drops).
  [[nodiscard]] Status DropOwnedSequenceInTxn(uint32_t seq_id, uint64_t txn_id,
                                              size_t savepoint_depth);

  // Marks `stats:<table_id>` for deletion on commit (used by `TRUNCATE` and
  // row-rewriting `ALTER TABLE`).
  [[nodiscard]] Status ClearTableStatsInTxn(uint32_t table_id, uint64_t txn_id,
                                            size_t savepoint_depth);

  // --- Transactional Extended Statistics DDL Staging (`TxnCatalogOverlay`) ---

  // Creates a multi-column extended statistics definition on `req.table_id`
  // inside `txn_overlays_[txn_id]`. Validates schema existence (`3F000`),
  // schema-unique `(schema_name, stat_name)` (`42710` unless `if_not_exists`),
  // column count (`2..8`), and persistent `col_id` membership. Returns the
  // assigned (or existing under `if_not_exists`) monotonic `stat_id`.
  [[nodiscard]] Result<uint32_t> CreateExtendedStatInTxn(
      const CreateExtendedStatRequest& req, uint64_t txn_id,
      size_t savepoint_depth);

  // Drops `(schema_name, stat_name)` extended statistics object inside
  // `txn_overlays_[txn_id]`. Returns `42704` (`UNDEFINED_OBJECT`) if absent
  // and `!if_exists`. On commit, `ApplyTxnOverlayCommit` prunes any orphaned
  // `ExtendedStatData` in-memory and advances `stats_versions_[table_id]`.
  [[nodiscard]] Status DropExtendedStatInTxn(std::string_view schema_name,
                                             std::string_view stat_name,
                                             bool if_exists, uint64_t txn_id,
                                             size_t savepoint_depth);

  // Looks up an extended statistics object by explicit `(schema_name,
  // stat_name)` (empty `schema_name` defaults to `"public"`). Overlay-aware.
  [[nodiscard]] Result<ResolvedExtendedStat> GetExtendedStat(
      std::string_view schema_name, std::string_view stat_name) const;

  // Resolves an extended statistics object by optional `schema_name` and
  // `stat_name` (honoring `search_path` when `schema_name` is empty).
  // Overlay-aware; returns `42704` if not found.
  [[nodiscard]] Result<ResolvedExtendedStat> ResolveExtendedStat(
      std::string_view schema_name, std::string_view stat_name) const;

  // Returns all visible extended statistics objects sorted deterministically
  // by `stat_id`. Overlay-aware (used by `pg_statistic_ext` & `pg_stats_ext`).
  [[nodiscard]] std::vector<ResolvedExtendedStat> ListExtendedStats() const;

  // Returns all visible tables (in ANY schema) owning at least one
  // `ExtendedStatDef` whose `schema_name == norm_schema` (used by `DROP SCHEMA`
  // and `ALTER SCHEMA` for cross-schema extended statistics lifecycle).
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesWithExtendedStatsInSchema(std::string_view schema_name) const;

  // Generates a deterministic collision-free anonymous extended statistics name
  // (`<table>_<c1>_<c2>[_...]_stat`, suffixing `_1`, `_2`, ... truncated cleanly
  // to `<= 63` bytes) against all currently visible extended statistics in
  // `schema_name`. Overlay-aware; used identically by `AcquireClosureMdl` and
  // `BindCreateStatistics`.
  [[nodiscard]] std::string SynthesizeAnonymousStatName(
      std::string_view schema_name, std::string_view table_name,
      const std::vector<std::string>& col_names) const;

  // --- Transactional Schema & View DDL Staging (`TxnCatalogOverlay`) --------

  // Creates a user schema inside `txn_overlays_[txn_id]`. Rejects reserved
  // `pg_*` names (`42939`) and duplicates (`42P06` unless `if_not_exists`).
  [[nodiscard]] Result<SchemaCatalogEntry> CreateSchemaInTxn(
      std::string_view schema_name, bool if_not_exists, uint64_t txn_id,
      size_t savepoint_depth);

  // Drops an empty user schema inside `txn_overlays_[txn_id]`. Rejects
  // `pg_catalog`/`pg_*` (`0A000`), missing schemas (`3F000` unless `if_exists`),
  // and non-empty schemas (`2BP01` — callers handling `CASCADE` drop contained
  // objects first).
  [[nodiscard]] Status DropSchemaInTxn(std::string_view schema_name,
                                       bool if_exists, uint64_t txn_id,
                                       size_t savepoint_depth);

  // Atomically renames user schema `old_name` to `new_name` inside
  // `txn_overlays_[txn_id]`, updating `schema_name` across all tables, indexes,
  // sequences, and views in `old_name` AND rewriting `SERIAL` `default_expr_sql`
  // on moved tables. Rejects `pg_catalog`/`pg_*` (`0A000`/`42939`), missing
  // source (`3F000`), duplicate destination (`42P06`), or any view depending on
  // objects in `old_name` (`2BP01`).
  [[nodiscard]] Status RenameSchemaInTxn(std::string_view old_name,
                                         std::string_view new_name,
                                         uint64_t txn_id,
                                         size_t savepoint_depth);

  // Creates or replaces a read-only `VIEW` inside `txn_overlays_[txn_id]`.
  // Enforces target schema existence (`3F000`), shared relation-namespace
  // uniqueness (`42P07` / `42809` when `OR REPLACE` targets a non-view),
  // PostgreSQL `OR REPLACE` column-compatibility rules (`42P16`), and acyclic
  // view dependency graphs (`42P16`).
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> CreateViewInTxn(
      const CreateViewRequest& req, uint64_t txn_id, size_t savepoint_depth);

  // Drops `(schema, name)` view inside `txn_overlays_[txn_id]`. Returns `42809`
  // if a table/sequence occupies `(schema, name)`, `42P01` if absent and
  // `!if_exists`, and `2BP01` if another surviving view still depends on it.
  [[nodiscard]] Status DropViewInTxn(std::string_view schema,
                                     std::string_view name, bool if_exists,
                                     uint64_t txn_id, size_t savepoint_depth);

  // Renames view `(schema, old_name)` to `new_name` inside
  // `txn_overlays_[txn_id]`. Rejects wrong object type (`42809`), missing view
  // (`42P01`), dependent views (`2BP01`), and namespace collisions (`42P07`).
  [[nodiscard]] Status RenameViewInTxn(std::string_view schema,
                                       std::string_view old_name,
                                       std::string_view new_name,
                                       uint64_t txn_id,
                                       size_t savepoint_depth);

  // --- Transactional Composite Type DDL (`CREATE TYPE` / `DROP TYPE`) ------

  // Creates a user-defined composite (`STRUCT`) type inside
  // `txn_overlays_[txn_id]`. Validates target schema existence (`3F000`),
  // non-empty unique field names (`42601`/`42701`), max nesting depth
  // (`54001`), and namespace uniqueness (`42710`).
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  CreateCompositeTypeInTxn(const CreateCompositeTypeRequest& req,
                           uint64_t txn_id, size_t savepoint_depth);

  // Drops composite type `(schema, type_name)` inside `txn_overlays_[txn_id]`.
  // Missing without `if_exists` returns `42704`. Under `cascade == false`
  // (`RESTRICT`), rejects (`2BP01`) if any live table column, table
  // `DEFAULT`/`CHECK`, view, or other composite type references `type_id`.
  // Under `cascade == true`, drops dependent views and dependent composite
  // types in reverse dependency order, still rejecting (`2BP01`) if any live
  // base table column or `DEFAULT`/`CHECK` references the type.
  [[nodiscard]] Status DropCompositeTypeInTxn(std::string_view schema,
                                              std::string_view type_name,
                                              bool if_exists, bool cascade,
                                              uint64_t txn_id,
                                              size_t savepoint_depth);

  // Checks RocksDB `cf_data` for any committed MVCC entry in `table_id`'s key
  // range with `commit_ts > txn.read_ts()` (mirroring `CreateIndexInTxn`'s
  // `REPEATABLE READ` / `SERIALIZABLE` concurrent-write guard). Returns `false`
  // immediately for tables created within `txn` itself or under `READ COMMITTED`.
  [[nodiscard]] Result<bool> HasPostSnapshotCommittedWrites(
      uint32_t table_id, const Transaction& txn) const;

  // Returns all visible `(child_table, fk_def)` pairs whose `ref_table_id ==
  // parent_table_id` (including self-referencing FKs), sorted deterministically
  // by `(child.table_id, fk.fk_id)`.
  [[nodiscard]] std::vector<
      std::pair<std::shared_ptr<const TableCatalogEntry>, ForeignKeyConstraintDef>>
  ListReferencingForeignKeys(uint32_t parent_table_id) const;

  // Returns true iff `table` has an explicit PRIMARY KEY or a UNIQUE index
  // (excluding optional `excluded_index_id` and `exclude_pk`) whose column set
  // equals `ref_col_ids` (order-insensitive, matching PostgreSQL FK rules).
  [[nodiscard]] static bool HasCoveringUniqueKey(
      const TableCatalogEntry& table,
      const std::vector<uint32_t>& ref_col_ids,
      uint32_t excluded_index_id = 0, bool exclude_pk = false) noexcept;

  // Rejects reads/writes from snapshots strictly older than `table`'s last
  // destructive row-layout rewrite (`txn.read_ts() < table.min_compatible_read_ts`)
  // with `40001 SERIALIZATION_FAILURE` so older `REPEATABLE READ` snapshots
  // never attempt to decode old row bytes against a newer column schema.
  [[nodiscard]] static Status CheckTableSnapshotCompatible(
      const TableCatalogEntry& table, const Transaction& txn);

  // Synchronizes `txn_overlays_[txn_id]` savepoint snapshots 1:1 with
  // `Transaction`'s savepoint stack (`SAVEPOINT`, `ROLLBACK TO`, `RELEASE`).
  void OnTxnSavepoint(uint64_t txn_id);
  void OnTxnRollbackToSavepoint(uint64_t txn_id, size_t sp_idx);
  void OnTxnReleaseSavepoint(uint64_t txn_id, size_t sp_idx);

  // Returns true iff `txn_overlays_` currently holds an overlay for `txn_id`.
  [[nodiscard]] bool HasActiveTxnOverlay(uint64_t txn_id) const;

  // Extracts deferred drop ranges, `cf_meta` puts/deletes, created-index
  // tables, monotonic ID watermarks, and dropped object filter sets for
  // `txn_id`'s overlay, freezing any committed `_rowid`/`SEQUENCE` runtime
  // slots touched by `DROP TABLE`, `DROP SEQUENCE`, or `ALTER SEQUENCE` until
  // `ApplyTxnOverlayCommit()` or `ReleasePreparedOverlayBarriers()` runs.
  // Must be called by `TxnManager::Commit()` strictly BEFORE entering the
  // commit pipeline.
  [[nodiscard]] Result<CatalogCommitPlan> PrepareTxnOverlayCommit(
      uint64_t txn_id);

  // Releases any per-slot `pending_ddl_barriers` acquired during
  // `PrepareTxnOverlayCommit(txn_id)`. Idempotent no-op once
  // `ApplyTxnOverlayCommit(txn_id)` has promoted and erased the overlay, and
  // guarantees `AllocateRowId`/`NextVal`/`SetVal` waiters always wake up if
  // `TxnManager::Commit()` aborts or fails before `ApplyTxnOverlayCommit`.
  void ReleasePreparedOverlayBarriers(uint64_t txn_id) noexcept;

  // Promotes surviving `txn_overlays_[txn_id]` mutations into `Catalog`'s
  // global in-memory maps (stamping `created_commit_ts = commit_ts` on newly
  // created indexes), registers any `committed_drop` into `pending_drops_`, and
  // advances `rowid_seqs_` strictly AFTER `TxnManager::Commit()`'s `WriteBatch`
  // succeeds and leadership is released.
  void ApplyTxnOverlayCommit(
      uint64_t txn_id, uint64_t commit_ts = 0,
      std::optional<DeferredDropEntry> committed_drop = std::nullopt);

  // Discards `txn_overlays_[txn_id]` on transaction rollback/abort while
  // preserving monotonic in-process `next_table_id_` / `next_index_id_` so
  // aborted IDs are never reused in-process (zero `cf_meta` writes).
  void AbortTxnOverlay(uint64_t txn_id);

  // Looks up a table by `(schema, name)`. Empty `schema` defaults to `"public"`.
  // Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTable(
      std::string_view schema, std::string_view name) const;

  // Looks up a table by its numeric `table_id`.
  // Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(
      uint32_t table_id) const;

  // Returns all cataloged tables sorted deterministically by `table_id`.
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTables() const;

  // Validates `stats` against the target table (`42P01` if absent), persists
  // its JSON representation under `cf_meta["stats:<table_id>"]` via
  // `WriteBatch`, updates the in-memory `stats_by_table_id_` cache under
  // `cache_mu_`, and advances the table's `AUTO-ANALYZE` analyzed baseline
  // (`analyzed_at_mods`, defaulting to current committed modifications).
  //
  // When `force_bump_version` is true (explicit user SQL `ANALYZE`),
  // `stats_versions_[tid]` always advances so prepared statements replan.
  // When `force_bump_version` is false (`AUTO-ANALYZE`), `stats_by_table_id_`
  // is still updated in place while `stats_versions_[tid]` advances ONLY if
  // row count (`>= 20%` or `0`-crossing) or column distributions changed
  // materially (Phase 6.2 H5.4).
  [[nodiscard]] Status UpdateTableStats(
      const TableStats& stats,
      std::optional<uint64_t> analyzed_at_mods = std::nullopt,
      bool force_bump_version = true);

  // Returns persisted optimizer statistics for `table_id`, or `std::nullopt`
  // if `ANALYZE` has not been run on that table.
  [[nodiscard]] std::optional<TableStats> GetTableStats(
      uint32_t table_id) const;

  // --- Committed Table Mutation Tracking (`AUTO-ANALYZE`) ------------------

  // Increments per-table committed row-modification counters strictly after
  // durable WAL commit publication (never called for rolled-back transactions).
  void RecordCommittedTableMutations(
      const std::unordered_map<uint32_t, uint64_t>& counts);

  // Snapshots a table's current monotonic committed modification count BEFORE
  // `AnalyzeSingleTable` starts scanning so concurrent commits during analysis
  // are never lost when `UpdateTableStats` advances the analyzed baseline.
  [[nodiscard]] uint64_t SnapshotTableModificationCount(
      uint32_t table_id) const noexcept;

  // Returns pending committed modifications since the last `ANALYZE` for
  // `table_id` (useful for observability and deterministic tests).
  [[nodiscard]] uint64_t GetTablePendingModifications(
      uint32_t table_id) const noexcept;

  // Resets a table's pending modification baseline to 0 (e.g., on `TRUNCATE`).
  void ResetTableMutations(uint32_t table_id) noexcept;

  // Removes a dropped table's modification counter entry.
  void EraseTableMutations(uint32_t table_id) noexcept;

  // Returns sorted `table_id`s whose pending committed modifications since
  // their last `ANALYZE` satisfy `changes >= threshold + floor(scale_factor *
  // baseline_rows)`. Never nests `mutation_mu_` and `cache_mu_`.
  [[nodiscard]] std::vector<uint32_t> GetTablesDueForAutoAnalyze(
      uint64_t threshold, double scale_factor) const;

  // Monotonically increasing committed DDL epoch bumped on every schema,
  // table, index, view, or sequence catalog mutation. Used by session
  // `PreparedStatement` plan caches for O(1) DDL invalidation checks.
  [[nodiscard]] uint64_t ddl_epoch() const noexcept {
    return ddl_epoch_.load(std::memory_order_acquire);
  }

  // Returns the monotonic optimizer statistics version for `table_id` (0 if
  // never analyzed or dropped). Bumped whenever `ANALYZE` persists new stats
  // or a transactional DDL clears/replaces `table_id`'s stats.
  [[nodiscard]] uint64_t GetTableStatsVersion(uint32_t table_id) const noexcept;

  // Looks up an index by `(schema, index_name)`. Empty `schema` defaults to
  // `"public"`. Returns `42704` (`UNDEFINED_OBJECT`) if not found.
  [[nodiscard]] Result<IndexCatalogEntry> GetIndex(
      std::string_view schema, std::string_view index_name) const;

  // Looks up a sequence by `(schema, seq_name)` (empty `schema` defaults to
  // `"public"`). Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<SequenceCatalogEntry> GetSequence(
      std::string_view schema, std::string_view seq_name) const;

  // Looks up a sequence by its numeric `seq_id`. Returns `42P01` if not found.
  [[nodiscard]] Result<SequenceCatalogEntry> GetSequenceById(
      uint32_t seq_id) const;

  // Returns all visible sequences sorted deterministically by `seq_id`.
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequences() const;

  // Returns all visible sequences currently owned by `table_id` (sorted by
  // `seq_id`), used by `DROP TABLE` MDL peeking and `pg_get_serial_sequence`.
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListOwnedSequences(
      uint32_t table_id) const;

  // Returns true iff `(schema, name)` is already taken in the shared schema
  // relation namespace (tables, views, sequences, secondary/unique indexes, or
  // any table's explicit PK `EffectivePkName()`), respecting the calling
  // thread's active `ScopedCatalogTxnView`.
  [[nodiscard]] bool RelationNameExists(std::string_view schema,
                                        std::string_view name) const;

  // --- Schema, View & `search_path` Resolution Lookups ----------------------

  // Expands the calling thread's `ScopedSearchPath::Current()` (`"$user"` ->
  // `"rocksql"`), filters out non-existent schemas (preserving `"pg_catalog"`
  // if listed), and deduplicates preserving first occurrence. When
  // `prepend_implicit_pg_catalog` is true and `"pg_catalog"` is not already
  // listed, prepends `"pg_catalog"` (matching PostgreSQL `current_schemas(true)`).
  [[nodiscard]] std::vector<std::string> ResolveEffectiveSearchPath(
      bool prepend_implicit_pg_catalog = false) const;

  // Resolves the target schema for creating a new object (`CREATE TABLE`,
  // `CREATE VIEW`, `CREATE SEQUENCE`, `CTAS`). Validates explicit schema
  // existence (`3F000`, rejecting `pg_catalog` with `0A000`), or selects the
  // first existing user schema on `ScopedSearchPath::Current()` (`3F000` if
  // none exists).
  [[nodiscard]] Result<std::string> ResolveCreationSchema(
      std::string_view explicit_schema) const;

  // Resolves `(explicit_schema, name)` across tables, views, sequences, and
  // virtual `pg_catalog` tables using `ScopedSearchPath::Current()` when
  // `explicit_schema` is empty. When `explicit_schema` is non-empty and does
  // not exist (other than `"pg_catalog"`), returns `3F000`.
  [[nodiscard]] Result<ResolvedRelation> ResolveRelation(
      std::string_view explicit_schema, std::string_view name) const;

  // `search_path`-aware typed lookups (respecting `ScopedCatalogTxnView`).
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> ResolveTable(
      std::string_view explicit_schema, std::string_view name) const;
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> ResolveView(
      std::string_view explicit_schema, std::string_view name) const;
  [[nodiscard]] Result<SequenceCatalogEntry> ResolveSequence(
      std::string_view explicit_schema, std::string_view name) const;
  [[nodiscard]] Result<IndexCatalogEntry> ResolveIndex(
      std::string_view explicit_schema, std::string_view index_name) const;

  // Direct schema & view metadata lookups (viewer-aware).
  [[nodiscard]] Result<SchemaCatalogEntry> GetSchema(
      std::string_view schema_name) const;
  [[nodiscard]] bool SchemaExists(std::string_view schema_name) const;

  // Returns the PostgreSQL OID for `schema_name` (`"pg_catalog" -> 11`,
  // `"public" -> 2200`, user schemas -> `300'000'000 + schema_id`), or
  // `std::nullopt` if `schema_name` does not exist.
  [[nodiscard]] std::optional<int64_t> GetSchemaOid(
      std::string_view schema_name) const;

  // Returns all visible user schemas sorted deterministically by `schema_id`.
  [[nodiscard]] std::vector<SchemaCatalogEntry> ListSchemas() const;

  // Looks up a view by exact `(schema, name)` (empty `schema` defaults to
  // `"public"`). Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetView(
      std::string_view schema, std::string_view name) const;

  // Looks up a view by its numeric `view_id`. Returns `42P01` if not found.
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetViewById(
      uint32_t view_id) const;

  // Returns all visible views sorted deterministically by `view_id`.
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViews() const;

  // Per-schema object listings sorted deterministically by object ID.
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsInSchema(std::string_view schema) const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesInSchema(std::string_view schema) const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequencesInSchema(
      std::string_view schema) const;

  // View dependency lookup helpers (direct dependents, sorted by `view_id`).
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTable(uint32_t table_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTableColumn(uint32_t table_id, uint32_t col_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfView(uint32_t view_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsDependingOnSchema(std::string_view schema) const;

  // Composite type lookups (`search_path`-aware and direct OID / listings).
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  ResolveCompositeType(std::string_view explicit_schema,
                       std::string_view type_name) const;
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeType(std::string_view schema, std::string_view type_name) const;
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeTypeByOid(uint32_t type_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypes() const;
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypesInSchema(std::string_view schema) const;

  // Advances sequence `seq_id` atomically and returns the next value:
  //   - For committed sequences not created/altered in the active transaction's
  //     overlay, advances committed `SequenceRuntimeState` non-transactionally
  //     (chunked high-water persistence to `cf_meta["seq_val:<seq_id>"]`).
  //   - For uncommitted created/altered sequences inside the calling
  //     transaction's overlay (`ScopedCatalogTxnView`), advances the overlay's
  //     staged runtime state (flushed to `cf_meta` on commit).
  //   - Returns `2200H` (`SEQUENCE_GENERATOR_LIMIT_EXCEEDED`) if exhausted and
  //     `!cycle`, or `42P01` if the sequence does not exist.
  [[nodiscard]] Result<int64_t> NextVal(uint32_t seq_id);

  // Sets sequence `seq_id`'s runtime value to `val` with `is_called` flag
  // (`22003` if `val` falls outside `[min_value, max_value]`). Flushes
  // `cf_meta["seq_val:<seq_id>"]` immediately for committed sequences so
  // explicit resets survive crashes cleanly.
  [[nodiscard]] Status SetVal(uint32_t seq_id, int64_t val,
                              bool is_called = true);

  // Allocates the next strictly monotonic `_rowid` for `table_id`, persisting a
  // new 64-ID high-water mark chunk to `cf_meta["seq:rowid:<table_id>"]`
  // whenever the in-memory chunk is exhausted.
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id);

 private:
  struct SchemaObjectKey {
    std::string schema;
    std::string name;
  };

  struct SchemaObjectView {
    std::string_view schema;
    std::string_view name;
  };

  // Transparent comparator enables zero-allocation `std::string_view` lookups
  // in `tables_by_name_` and `indexes_by_name_`.
  struct SchemaObjectLess {
    using is_transparent = void;

    bool operator()(const SchemaObjectKey& a,
                    const SchemaObjectKey& b) const noexcept {
      return std::tie(a.schema, a.name) < std::tie(b.schema, b.name);
    }
    bool operator()(const SchemaObjectKey& a,
                    SchemaObjectView b) const noexcept {
      return std::tie(a.schema, a.name) < std::tie(b.schema, b.name);
    }
    bool operator()(SchemaObjectView a,
                    const SchemaObjectKey& b) const noexcept {
      return std::tie(a.schema, a.name) < std::tie(b.schema, b.name);
    }
  };

  struct IndexLocation {
    uint32_t table_id = 0;
    uint32_t index_id = 0;
  };

  struct ExtStatLocation {
    uint32_t table_id = 0;
    uint32_t stat_id = 0;
  };

  // Per-table heap-stable `_rowid` allocator slot guarded strictly by `mu`.
  // Strict lock hierarchy: `cache_mu_ -> seq_mu_ -> slot->mu` (`AllocateRowId`
  // releases BOTH `cache_mu_` and `seq_mu_` before locking `slot->mu` so
  // 64-ID chunk WAL rollover never blocks metadata readers or other tables).
  // `pending_ddl_barriers` + `ddl_cv` freeze `AllocateRowId` across
  // transactional `DROP TABLE` `PrepareTxnOverlayCommit -> Commit -> Apply`.
  struct RowIdSequenceSlot {
    std::mutex mu;
    std::condition_variable ddl_cv;
    uint32_t pending_ddl_barriers = 0;
    bool dropped = false;
    int64_t next_id = 1;
    int64_t persisted_hwm = 0;

    RowIdSequenceSlot() = default;
    RowIdSequenceSlot(int64_t next, int64_t hwm) noexcept
        : next_id(next), persisted_hwm(hwm) {}
  };

  // Runtime state for one `SequenceCatalogEntry`.
  // Invariant: `min_value <= cur_val <= max_value`. When `!is_called`, the
  // next `NextVal()` returns `cur_val` directly and flips `is_called = true`;
  // when `is_called`, `NextVal()` steps by `increment` (wrapping if `cycle` or
  // failing `2200H`), persisting chunked `persisted_hwm` ahead in `cf_meta`.
  struct SequenceRuntimeState {
    int64_t cur_val = 1;
    bool is_called = false;
    int64_t persisted_hwm = 1;
    bool persisted_is_called = false;
  };

  // Per-sequence heap-stable runtime slot guarded strictly by `mu`. Holds
  // authoritative `def` (`min_value`, `max_value`, `increment`, `cycle`) and
  // `dropped` flag alongside `rt` so lock-free-catalog `NextVal`/`SetVal`
  // never operates on a stale metadata copy across concurrent `AlterSequence`
  // or `DropSequence`. `pending_ddl_barriers` + `ddl_cv` freeze `NextVal` /
  // `SetVal` across transactional `ALTER/DROP SEQUENCE` prepare -> apply.
  struct SequenceRuntimeSlot {
    std::mutex mu;
    std::condition_variable ddl_cv;
    uint32_t pending_ddl_barriers = 0;
    bool dropped = false;
    SequenceCatalogEntry def;
    SequenceRuntimeState rt;

    SequenceRuntimeSlot(SequenceCatalogEntry d, SequenceRuntimeState r)
        : def(std::move(d)), rt(r) {}
  };

  // Committed reverse foreign-key index entry (`parent_table_id ->` sorted
  // `(child_table_id, fk_id)`). Eliminates O(all tables) `ListTables()` scans
  // on every OLTP `UPDATE`/`DELETE`.
  struct ReverseFkEntry {
    uint32_t child_table_id = 0;
    ForeignKeyConstraintDef fk;
  };

  // Delta-based transactional DDL overlay owned by a single transaction
  // (`txn_overlays_[txn_id]`). Separating rollbackable `OverlayState` from
  // non-rollbackable ever-created trackers ensures `ROLLBACK TO SAVEPOINT`
  // cleanly unwinds visible schema changes (including transactional
  // `CREATE/ALTER/DROP SEQUENCE` and staged `RESTART` runtime values) while
  // global monotonic ID allocation guarantees concurrent DDL transactions never
  // collide on `table_id`, `index_id`, or `seq_id`.
  struct TxnCatalogOverlay {
    struct OverlayState {
      std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
          upserted_tables;
      std::unordered_set<uint32_t> deleted_table_ids;
      std::map<SchemaObjectKey, std::optional<uint32_t>, SchemaObjectLess>
          name_overrides;
      std::map<SchemaObjectKey, std::optional<IndexLocation>, SchemaObjectLess>
          index_name_overrides;
      std::map<SchemaObjectKey, std::optional<ExtStatLocation>, SchemaObjectLess>
          ext_stat_name_overrides;
      std::unordered_set<uint32_t> created_table_ids;
      std::unordered_set<uint64_t> created_index_keys;
      std::unordered_set<uint64_t> dropped_index_keys;
      std::unordered_set<uint32_t> rewritten_table_ids;
      std::unordered_set<uint32_t> cleared_stats_table_ids;
      std::unordered_map<uint32_t, std::unordered_set<std::string>>
          created_check_names;
      std::unordered_map<uint32_t, std::unordered_set<uint32_t>> created_fk_ids;
      std::unordered_map<uint32_t, std::unordered_set<uint32_t>>
          set_not_null_col_ids;

      // Rollbackable sequence metadata & staged runtime state (covers both
      // `CREATE SEQUENCE` and `ALTER SEQUENCE [RESTART]` inside `IN_TXN`).
      std::unordered_map<uint32_t, SequenceCatalogEntry> upserted_sequences;
      std::unordered_set<uint32_t> deleted_seq_ids;
      std::map<SchemaObjectKey, std::optional<uint32_t>, SchemaObjectLess>
          seq_name_overrides;
      std::unordered_set<uint32_t> created_seq_ids;
      std::unordered_map<uint32_t, SequenceRuntimeState> staged_seq_runtime;

      // Rollbackable schema metadata mutations (`CREATE/DROP/ALTER SCHEMA`).
      std::unordered_map<uint32_t, SchemaCatalogEntry> upserted_schemas;
      std::unordered_set<uint32_t> deleted_schema_ids;
      std::map<std::string, std::optional<uint32_t>, std::less<>>
          schema_name_overrides;
      std::unordered_set<uint32_t> created_schema_ids;

      // Rollbackable view metadata mutations (`CREATE [OR REPLACE]/DROP/ALTER VIEW`).
      std::unordered_map<uint32_t, std::shared_ptr<const ViewCatalogEntry>>
          upserted_views;
      std::unordered_set<uint32_t> deleted_view_ids;
      std::map<SchemaObjectKey, std::optional<uint32_t>, SchemaObjectLess>
          view_name_overrides;
      std::unordered_set<uint32_t> created_view_ids;

      // Rollbackable composite type mutations (`CREATE/DROP TYPE`, `ALTER SCHEMA`).
      std::unordered_map<uint32_t, std::shared_ptr<const CompositeTypeEntry>>
          upserted_types;
      std::unordered_set<uint32_t> deleted_type_ids;
      std::map<SchemaObjectKey, std::optional<uint32_t>, SchemaObjectLess>
          type_name_overrides;
      std::unordered_set<uint32_t> created_type_ids;
    };

    uint64_t txn_id = 0;
    OverlayState state;

    // Minimum monotonic ID watermarks (`next_table_id_`, `next_index_id_`,
    // `next_seq_id_`, `next_schema_id_`, `next_view_id_`, `next_type_id_`)
    // observed when this transaction allocated object IDs, plus non-rollbackable
    // `_rowid` and ever-created trackers surviving `ROLLBACK TO SAVEPOINT`.
    uint32_t min_next_table_id = 0;
    uint32_t min_next_index_id = 0;
    uint32_t min_next_seq_id = 0;
    uint32_t min_next_schema_id = 0;
    uint32_t min_next_view_id = 0;
    uint32_t min_next_type_id = 0;
    uint32_t min_next_stat_id = 0;
    std::unordered_map<uint32_t, int64_t> staged_rowid_next;
    std::unordered_set<uint32_t> all_ever_created_table_ids;
    std::unordered_set<uint64_t> all_ever_created_index_keys;
    std::vector<OverlayState> savepoint_states;

    // Committed `_rowid` / `SEQUENCE` slots frozen by
    // `PrepareTxnOverlayCommit()` (`pending_ddl_barriers++`) until
    // `ApplyTxnOverlayCommit()` or `ReleasePreparedOverlayBarriers()` drains
    // and wakes waiters. Guarded by `seq_mu_`.
    std::vector<std::shared_ptr<RowIdSequenceSlot>> frozen_rowid_slots;
    std::vector<std::shared_ptr<SequenceRuntimeSlot>> frozen_seq_slots;
  };

  Catalog(RocksEngine* engine, bool sync_wal) noexcept;

  [[nodiscard]] static constexpr uint64_t EncodeIndexKeyId(
      uint32_t table_id, uint32_t index_id) noexcept {
    return (static_cast<uint64_t>(table_id) << 32) | index_id;
  }

  [[nodiscard]] const TxnCatalogOverlay* FindOverlayLocked(
      uint64_t txn_id) const noexcept;
  [[nodiscard]] TxnCatalogOverlay* FindMutableOverlayLocked(
      uint64_t txn_id) noexcept;

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry>
  ResolveTableByIdLocked(uint32_t table_id,
                         const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry>
  ResolveTableByNameLocked(std::string_view norm_schema, std::string_view name,
                           const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] Result<std::optional<IndexCatalogEntry>> ResolveIndexLocked(
      std::string_view norm_schema, std::string_view index_name,
      const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::optional<ResolvedExtendedStat> ResolveExtStatLocked(
      std::string_view norm_schema, std::string_view stat_name,
      const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::optional<SequenceCatalogEntry> ResolveSequenceByIdLocked(
      uint32_t seq_id, const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::optional<SequenceCatalogEntry> ResolveSequenceByNameLocked(
      std::string_view norm_schema, std::string_view seq_name,
      const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::optional<SchemaCatalogEntry> ResolveSchemaByIdLocked(
      uint32_t schema_id, const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::optional<SchemaCatalogEntry> ResolveSchemaByNameLocked(
      std::string_view schema_name, const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::shared_ptr<const ViewCatalogEntry> ResolveViewByIdLocked(
      uint32_t view_id, const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::shared_ptr<const ViewCatalogEntry> ResolveViewByNameLocked(
      std::string_view norm_schema, std::string_view view_name,
      const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::shared_ptr<const CompositeTypeEntry>
  ResolveCompositeTypeByIdLocked(uint32_t type_id,
                                 const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::shared_ptr<const CompositeTypeEntry>
  ResolveCompositeTypeByNameLocked(std::string_view norm_schema,
                                   std::string_view type_name,
                                   const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListAllCompositeTypesLocked(const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::vector<std::string> ResolveEffectiveSearchPathLocked(
      bool prepend_implicit_pg_catalog, const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListAllViewsLocked(const TxnCatalogOverlay* overlay) const;

  // Returns true iff `(norm_schema, name)` is currently occupied by ANY
  // relation-namespace object (table, index, or sequence) in `overlay` / global
  // catalog.
  [[nodiscard]] bool RelationNameExistsLocked(
      std::string_view norm_schema, std::string_view name,
      const TxnCatalogOverlay* overlay) const;

  // Returns true iff `seq` backs a `GENERATED ... AS IDENTITY` column on its
  // owning table (used to block `ALTER SEQUENCE ... OWNED BY` with `2BP01`).
  [[nodiscard]] bool IsIdentitySequenceLocked(
      const SequenceCatalogEntry& seq, const TxnCatalogOverlay* overlay) const;

  // Generates a collision-free auto-generated object name (`base`, `base1`,
  // `base2`, ...) across existing catalog objects AND `extra_reserved`.
  [[nodiscard]] std::string AllocateUniqueRelationNameLocked(
      std::string_view norm_schema, std::string_view base,
      const TxnCatalogOverlay* overlay,
      const std::unordered_set<std::string>& extra_reserved) const;

  // Attaches `CREATE TABLE` `unique_constraints` (as `is_constraint = true`
  // unique indexes) and `auto_sequences` (`SERIAL` / `IDENTITY`) onto
  // `new_entry`, populating `out_sequences` without mutating global caches.
  [[nodiscard]] Status PrepareCreateTableExtrasLocked(
      const CreateTableRequest& req, TableCatalogEntry* new_entry,
      const TxnCatalogOverlay* overlay, uint32_t* next_idx_cursor,
      uint32_t* next_seq_cursor,
      std::vector<SequenceCatalogEntry>* out_sequences) const;

  [[nodiscard]] Result<TxnCatalogOverlay*> EnsureTxnOverlayLocked(
      uint64_t txn_id, size_t savepoint_depth);

  // Atomically persists non-transactional `cf_meta` drop mutations together
  // with `cf_meta["gc_drop:<20-digit-id>"]` (via `txn_mgr->CommitExternalBatch`
  // advancing `global_ts` as `drop_ts` when `txn_mgr != nullptr`, or direct
  // `engine_->WriteBatch` with `drop_ts = 0` when `txn_mgr == nullptr`).
  // Must be called with unique `cache_mu_` held.
  [[nodiscard]] Status PersistDeferredDropBatchLocked(
      TxnManager* txn_mgr,
      std::vector<std::pair<std::string, std::string>> delete_ranges,
      const std::function<void(rocksdb::WriteBatch*)>& add_meta_mutations,
      DeferredDropEntry* out_drop);

  // Reverse foreign-key index maintenance helpers (caller holds unique
  // `cache_mu_`). Keeps `referencing_fks_by_target_id_` deterministically
  // sorted by `(child_table_id, fk_id)` across all committed table mutations.
  void IndexTableForeignKeysLocked(const TableCatalogEntry& table);
  void UnindexTableForeignKeysLocked(const TableCatalogEntry& table);
  void RebuildReverseFkIndexLocked();

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  SessionRegistry* session_registry_ = nullptr;
  LockManager* lock_manager_ = nullptr;
  SsiManager* ssi_manager_ = nullptr;

  // Protects `tables_by_name_`, `tables_by_id_`, `indexes_by_name_`,
  // `sequences_by_name_`, `sequences_by_id_`, `schemas_by_name_`,
  // `schemas_by_id_`, `views_by_name_`, `views_by_id_`, `stats_by_table_id_`,
  // `next_*_id_`, `txn_overlays_`, and `pending_drops_`.
  mutable std::shared_mutex cache_mu_;
  std::map<SchemaObjectKey, std::shared_ptr<const TableCatalogEntry>,
           SchemaObjectLess>
      tables_by_name_;
  std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
      tables_by_id_;
  std::unordered_map<uint32_t, std::vector<ReverseFkEntry>>
      referencing_fks_by_target_id_;
  std::map<SchemaObjectKey, IndexLocation, SchemaObjectLess> indexes_by_name_;
  std::map<SchemaObjectKey, ExtStatLocation, SchemaObjectLess>
      ext_stats_by_name_;
  std::map<SchemaObjectKey, uint32_t, SchemaObjectLess> sequences_by_name_;
  std::unordered_map<uint32_t, SequenceCatalogEntry> sequences_by_id_;
  std::map<std::string, uint32_t, std::less<>> schemas_by_name_;
  std::unordered_map<uint32_t, SchemaCatalogEntry> schemas_by_id_;
  std::map<SchemaObjectKey, std::shared_ptr<const ViewCatalogEntry>,
           SchemaObjectLess>
      views_by_name_;
  std::unordered_map<uint32_t, std::shared_ptr<const ViewCatalogEntry>>
      views_by_id_;
  std::map<SchemaObjectKey, std::shared_ptr<const CompositeTypeEntry>,
           SchemaObjectLess>
      types_by_name_;
  std::unordered_map<uint32_t, std::shared_ptr<const CompositeTypeEntry>>
      types_by_id_;
  std::unordered_map<uint32_t, TableStats> stats_by_table_id_;
  // Baseline snapshot at which `stats_versions_[tid]` was last bumped (Phase
  // 6.2 H5.4). Comparing incremental `AUTO-ANALYZE` runs against this baseline
  // prevents unbounded cumulative drift (e.g. repeated +12% growth below the
  // 20% single-step threshold) from leaving cached plans stale indefinitely.
  std::unordered_map<uint32_t, TableStats> versioned_stats_by_table_id_;
  std::unordered_map<uint32_t, uint64_t> stats_versions_;
  uint64_t next_stats_version_ = 1;
  std::atomic<uint64_t> ddl_epoch_{1};
  bool schemas_initialized_on_disk_ = false;
  uint32_t next_table_id_ = 1;
  uint32_t next_index_id_ = 1;
  uint32_t next_seq_id_ = 1;
  uint32_t next_schema_id_ = 2;
  uint32_t next_view_id_ = 1;
  uint32_t next_type_id_ = kFirstUserTypeId;
  uint32_t next_stat_id_ = 1;
  std::unordered_map<uint64_t, std::unique_ptr<TxnCatalogOverlay>>
      txn_overlays_;
  std::map<uint64_t, DeferredDropEntry> pending_drops_;

  // Atomic high-water marks tracking the maximum `seq:next_*_id` committed or
  // queued for disk persistence so concurrent out-of-order DDL commits never
  // regress persisted ID counters.
  std::atomic<uint32_t> persisted_next_table_id_{1};
  std::atomic<uint32_t> persisted_next_index_id_{1};
  std::atomic<uint32_t> persisted_next_seq_id_{1};
  std::atomic<uint32_t> persisted_next_schema_id_{2};
  std::atomic<uint32_t> persisted_next_view_id_{1};
  std::atomic<uint32_t> persisted_next_type_id_{kFirstUserTypeId};
  std::atomic<uint32_t> persisted_next_stat_id_{1};
  std::atomic<uint64_t> next_gc_drop_id_{1};

  // Serializes `Catalog::UpdateTableStats` WAL writes strictly ABOVE
  // `cache_mu_` (`stats_persist_mu_ -> cache_mu_`) so slow `ANALYZE` /
  // `AUTO-ANALYZE` fsyncs run without holding `cache_mu_`.
  mutable std::mutex stats_persist_mu_;

  // Leaf mutex serializing `(ComputeMonotonicNext*IdToPersist + batch.Put +
  // engine_->WriteBatch)` across `CreateTable`, `CreateSequence`, and
  // `ExecuteBarrierDdlCommit`.
  mutable std::mutex meta_seq_persist_mu_;

  // Protects map lookups/insertions/erasures on `rowid_seqs_`, `seq_runtime_`,
  // and overlay staged runtime states. Strict lock hierarchy:
  // `cache_mu_ -> seq_mu_ -> slot->mu` (`AllocateRowId`/`NextVal`/`SetVal`
  // release `cache_mu_` and `seq_mu_` before acquiring `slot->mu`).
  mutable std::mutex seq_mu_;
  std::unordered_map<uint32_t, std::shared_ptr<RowIdSequenceSlot>> rowid_seqs_;
  std::unordered_map<uint32_t, std::shared_ptr<SequenceRuntimeSlot>>
      seq_runtime_;

  // Dedicated leaf mutex protecting per-table committed modification counters
  // for `AUTO-ANALYZE`. NEVER acquired while holding `cache_mu_` or any
  // `TxnManager` / `LockManager` mutex.
  struct TableMutationCounter {
    uint64_t total_modifications = 0;
    uint64_t analyzed_at_modifications = 0;
  };
  mutable std::mutex mutation_mu_;
  std::unordered_map<uint32_t, TableMutationCounter> mutation_counters_;
};

}  // namespace rocksql
