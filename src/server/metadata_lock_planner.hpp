#pragma once

// =============================================================================
// server/metadata_lock_planner.hpp — Statement & Closure MDL Acquisition Engine
// =============================================================================
//
// Encapsulates RockSQL's per-statement Metadata Lock (MDL) acquisition protocol
// previously embedded in `Session`:
//   - Pre-bind AST target extraction (`mdl_extractor.hpp`),
//   - Catalog-driven transitive closure expansion across schemas, tables,
//     views, indexes, sequences, composite types, FK graphs, and extended stats,
//   - Bounded peek-sort-lock-verify loops (`AcquireClosureMdl`, max 8 retries)
//     preserving the global lock order `SCHEMA < TABLE < INDEX < SEQUENCE <
//     TYPE < STATISTIC` and `EXCLUSIVE > SHARE`,
//   - Post-bind DML sequence MDL (`AcquirePostBindDmlSequenceMdl`), and
//   - RAII `ScopedLockOwnerGuard` for pre-`Begin` and transient MDL owners.
// =============================================================================

#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/mdl_extractor.hpp"

namespace rocksql {

struct BoundStatement;
class Catalog;
class LockManager;
class SessionActivity;
struct TableCatalogEntry;

namespace ast {
struct DropIndexStmt;
struct DropTableStmt;
struct Statement;
}  // namespace ast

// Per-call session execution attributes supplied to `MetadataLockPlanner`
// (decoupling MDL acquisition completely from `Session`).
struct MdlExecContext {
  SessionActivity* activity = nullptr;
  uint32_t session_pid = 0;
  uint64_t lock_timeout_ms = 0;
  // Explicit viewer context `(Catalog*, Transaction*, search_path)` used for
  // all catalog lookups during MDL closure extraction (empty defaults to
  // committed metadata + `CatalogReadContext::DefaultSearchPath()`).
  CatalogView catalog_view;
};

// RAII guard owning a pre-allocated or temporary `LockManager` owner ID.
//
// `IDLE` statements acquire table/index MDL locks BEFORE `TxnManager::Begin`
// (so `read_ts_` observes all committed DDL on target tables), or acquire
// transient MDL locks for `ANALYZE`, plain `EXPLAIN`, and `Parse`. Wrapping
// `owner_id` guarantees any error or early return before `Transaction`
// adoption releases all acquired MDL locks immediately, while `Disarm()`
// transfers ownership atomically to `Transaction` once `Begin` adopts
// `owner_id`.
class ScopedLockOwnerGuard {
 public:
  ScopedLockOwnerGuard(LockManager* lock_manager, uint64_t owner_id) noexcept
      : lock_manager_(lock_manager), owner_id_(owner_id) {}
  ~ScopedLockOwnerGuard();

  ScopedLockOwnerGuard(const ScopedLockOwnerGuard&) = delete;
  ScopedLockOwnerGuard& operator=(const ScopedLockOwnerGuard&) = delete;
  ScopedLockOwnerGuard(ScopedLockOwnerGuard&&) = delete;
  ScopedLockOwnerGuard& operator=(ScopedLockOwnerGuard&&) = delete;

  void Disarm() noexcept { owner_id_ = 0; }
  [[nodiscard]] uint64_t owner_id() const noexcept { return owner_id_; }

 private:
  LockManager* lock_manager_ = nullptr;
  uint64_t owner_id_ = 0;
};

// Stateless-per-call MDL planner bound to one database's `Catalog` and
// `LockManager`.
class MetadataLockPlanner {
 public:
  MetadataLockPlanner(Catalog* catalog, LockManager* lock_manager) noexcept
      : catalog_(catalog), lock_manager_(lock_manager) {}

  // Encodes the canonical `LockManager` key for one MDL target (used both on
  // uncached acquisition and when pre-populating `CachedStmtMdl::encoded_keys`).
  [[nodiscard]] static std::string EncodeMdlTargetKey(
      const MdlLockTarget& target);

  // Acquires an already-canonicalized list of MDL targets under `owner_id`,
  // rolling back to the pre-call undo mark on any failure. When
  // `preencoded_keys` is supplied and matches `targets.size()`, avoids
  // formatting/allocating MDL key strings on the hot path.
  [[nodiscard]] Status AcquireMdlTargets(
      uint64_t owner_id, const std::vector<MdlLockTarget>& targets,
      const MdlExecContext& ctx,
      const std::vector<std::string>* preencoded_keys = nullptr) const;

  // Bounded peek-sort-lock-verify loop acquiring the full transitive MDL
  // closure computed by `compute_targets`. When `out_verified_ddl_epoch` is
  // non-null, writes `cat_view.ddl_epoch()` sampled strictly BEFORE the
  // post-lock `verify` pass so callers can detect any concurrent DDL that
  // committed during or after verification before snapshot acquisition.
  [[nodiscard]] Status AcquireClosureMdl(
      uint64_t owner_id,
      const std::function<std::vector<MdlLockTarget>(const CatalogView&)>&
          compute_targets,
      std::string_view op_name, const MdlExecContext& ctx,
      std::vector<MdlLockTarget>* out_locked = nullptr,
      uint64_t* out_verified_ddl_epoch = nullptr) const;

  // Acquires all required MDL locks for any parsed SQL statement `stmt`.
  [[nodiscard]] Status AcquireStatementMdl(
      uint64_t owner_id, const ast::Statement& stmt, const MdlExecContext& ctx,
      bool force_share = false,
      std::vector<MdlLockTarget>* out_locked = nullptr,
      uint64_t* out_verified_ddl_epoch = nullptr) const;

  // Acquires canonical `SHARE` sequence MDL (`TABLE < SEQUENCE`) for `IDENTITY`
  // and `DEFAULT nextval(...)` sequences referenced by DML target tables and
  // FK `SET DEFAULT` cascade targets.
  [[nodiscard]] Status AcquirePostBindDmlSequenceMdl(
      uint64_t owner_id, const BoundStatement& bound, const MdlExecContext& ctx,
      std::vector<MdlLockTarget>* out_seq_targets = nullptr) const;

  // Acquires canonical `SHARE` sequence MDL (`TABLE < SEQUENCE`) for `IDENTITY`
  // and `DEFAULT nextval(...)` sequences referenced directly by `table`
  // (used by `COPY FROM` after resolving the target table).
  [[nodiscard]] Status AcquirePostBindTableSequenceMdl(
      uint64_t owner_id, const TableCatalogEntry& table,
      const MdlExecContext& ctx,
      std::vector<MdlLockTarget>* out_seq_targets = nullptr) const;

 private:
  [[nodiscard]] Status AcquireDropIndexMdl(
      uint64_t owner_id, const ast::DropIndexStmt& stmt,
      const MdlExecContext& ctx,
      uint64_t* out_verified_ddl_epoch = nullptr) const;
  [[nodiscard]] Status AcquireDropTableMdl(
      uint64_t owner_id, const ast::DropTableStmt& stmt,
      const MdlExecContext& ctx,
      uint64_t* out_verified_ddl_epoch = nullptr) const;
  [[nodiscard]] Status AcquireSequenceMdl(
      uint64_t owner_id, const ast::Statement& stmt, const MdlExecContext& ctx,
      uint64_t* out_verified_ddl_epoch = nullptr) const;

  Catalog* catalog_ = nullptr;
  LockManager* lock_manager_ = nullptr;
};

}  // namespace rocksql
