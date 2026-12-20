#pragma once

// =============================================================================
// execution/fk_enforcer.hpp — Runtime Foreign Key Enforcement & Cascade Engine
// =============================================================================
//
// Enforces immediate PostgreSQL `MATCH SIMPLE` referential integrity across all
// DML sinks (`PhysicalInsert` including `ON CONFLICT DO UPDATE`, `PhysicalUpdate`,
// and `PhysicalDelete`):
//
//   1. Child -> Parent Verification:
//      - Skips `NULL`-containing keys (`MATCH SIMPLE`).
//      - Performs lossless cross-type conversion (`TryConvertForFkLookup`) so
//        `FLOAT8(1.5) -> INT4(2)` or non-midnight `TIMESTAMP -> DATE` fails
//        `23503` rather than falsely matching via rounding/truncation.
//      - Probes parent via PK / UNIQUE index fast paths using
//        `Transaction::GetIncludingStatement` (handling multi-row self-FK
//        `INSERT` and PK shifts).
//      - Acquires `RowLockMode::SHARE` on the matched parent PK and runs
//        post-lock freshness verification (`GetLatestCommittedRow`), closing
//        Snapshot Isolation write-skew (`40001` under `RR`/`SER`, `23503`
//        under `RC`).
//
//   2. Parent -> Child Referential Actions (all 5 actions):
//      - `RESTRICT`: immediate violation (`23503`) if any child references the
//        old parent key (even if another row shifts into the old key).
//      - `NO ACTION`: deferred until end-of-statement after all cascades and
//        PK shifts complete (`23503` if old key no longer exists and any child
//        still references it).
//      - `CASCADE` / `SET NULL` / `SET DEFAULT`: BFS wave execution with:
//          * Snapshot-before-mutate per FK wave (prevents `id = id + 1`
//            double-cascading and supports child `UNIQUE`/PK key shifts).
//          * Full child `NOT NULL` (`23502`), `CHECK` (`23514`), `UNIQUE`/PK
//            (`23505`), numeric cast overflow (`22003`), and index maintenance.
//          * Cycle termination via global `(table_id, pk_key)` delete set.
//          * Depth guard `kMaxFkCascadeDepth = 64` (`54001`).
//          * Post-snapshot committed child detection
//            (`ForEachPrefixIncludingLatest`) raising `40001` under
//            `REPEATABLE READ`/`SERIALIZABLE`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

class Catalog;
struct ExecContext;
class Transaction;

class FkEnforcer {
 public:
  // Maximum cascade hop depth before raising SQLSTATE `54001`
  // (`STATEMENT_TOO_COMPLEX`).
  static constexpr size_t kMaxFkCascadeDepth = 64;

  // Losslessly converts `src_val` to `target_type` for cross-type FK equality
  // lookups (`INT4 <-> INT8`, `FLOAT8 <-> INT4`, `TIMESTAMP <-> DATE`, etc.).
  // Returns `std::nullopt` when the cast fails or loses precision/information
  // (i.e. `src_val != converted` in `CommonSuperType`).
  [[nodiscard]] static Result<std::optional<Value>> TryConvertForFkLookup(
      const Value& src_val, const LogicalType& target_type,
      const ExecContext* exec_ctx);

  FkEnforcer(Transaction* txn, Catalog* catalog, const ExecContext* exec_ctx,
             std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs =
                 nullptr);
  ~FkEnforcer() noexcept;

  // Records a newly inserted or updated child row for end-of-statement parent
  // existence + `SHARE` row lock verification.
  [[nodiscard]] Status RecordChildRow(
      std::shared_ptr<const TableCatalogEntry> child_table,
      std::vector<Value> row_values);

  // Records a deleted parent row for referential action enforcement
  // (`NO ACTION` / `RESTRICT` / `CASCADE` / `SET NULL` / `SET DEFAULT`).
  [[nodiscard]] Status RecordParentDelete(
      std::shared_ptr<const TableCatalogEntry> parent_table,
      std::vector<Value> old_row_values);

  // Records an updated parent row (`old_row_values -> new_row_values`) for
  // `ON UPDATE` referential action enforcement on referencing child tables.
  [[nodiscard]] Status RecordParentUpdate(
      std::shared_ptr<const TableCatalogEntry> parent_table,
      std::vector<Value> old_row_values, std::vector<Value> new_row_values);

  // Executes all pending parent cascades (BFS waves), deferred `NO ACTION`
  // checks, and child->parent existence + `SHARE` lock verifications.
  // Must be invoked by DML sinks in `Finalize()` before marking `RETURNING`
  // finalized.
  [[nodiscard]] Status FinalizeAndVerify();

 private:
  struct ChildCheckItem {
    std::shared_ptr<const TableCatalogEntry> child_table;
    std::string child_pk_key;
    std::vector<Value> row_values;
  };

  struct ParentEvent {
    bool is_delete = false;
    std::shared_ptr<const TableCatalogEntry> parent_table;
    std::vector<Value> old_row;
    std::vector<Value> new_row;
  };

  struct NoActionCheckItem {
    std::shared_ptr<const TableCatalogEntry> parent_table;
    std::shared_ptr<const TableCatalogEntry> child_table;
    ForeignKeyConstraintDef fk;
    std::vector<Value> old_parent_key_vals;
  };

  struct MatchedChildRow {
    std::string pk_key;
    std::vector<Value> row_values;
    std::vector<Value> expected_child_vals;
    bool from_post_snapshot_commit = false;
    uint64_t commit_ts = 0;
  };

  // Finds all currently live rows in `child_table` (across `stmt_`,
  // `committed_`, and RocksDB latest published versions) whose `fk.col_ids`
  // match `parent_key_vals` losslessly, billing matched rows onto `match_res`.
  [[nodiscard]] Result<std::vector<MatchedChildRow>> FindMatchingChildRows(
      const TableCatalogEntry& child_table, const ForeignKeyConstraintDef& fk,
      const std::vector<Value>& parent_key_vals,
      TrackedReservation* match_res = nullptr);

  // Locates a live parent row matching `(fk.ref_col_ids == probe_vals)` using
  // `Transaction::GetIncludingStatement` (PK / UNIQUE index fast path) or
  // fallback prefix scan, returning its logical PK key or `std::nullopt`.
  [[nodiscard]] Result<std::optional<std::string>>
  FindParentRowPkIncludingStatement(const TableCatalogEntry& parent_table,
                                    const std::vector<uint32_t>& ref_col_ids,
                                    const std::vector<Value>& probe_vals);

  // Verifies one child row's outgoing FKs and acquires `RowLockMode::SHARE`
  // on each matched parent PK with post-lock freshness verification.
  [[nodiscard]] Status VerifyChildRowOutgoingFks(
      const TableCatalogEntry& child_table, const std::string& child_pk_key);

  // Executes a two-phase wave update (`ON DELETE/UPDATE SET NULL / SET DEFAULT`
  // or `ON UPDATE CASCADE`) on a batch of matched child rows, maintaining all
  // child constraints (`NOT NULL`, `CHECK`, PK/`UNIQUE`), indexes, outgoing FKs,
  // and grandchild parent update events.
  struct ChildWaveUpdateSpec {
    MatchedChildRow match;
    std::vector<Value> new_parent_key_vals;  // Only populated for `CASCADE`.
  };

  [[nodiscard]] Status ApplyChildWaveUpdate(
      const std::shared_ptr<const TableCatalogEntry>& child_table,
      const ForeignKeyConstraintDef& fk, ForeignKeyAction action,
      const std::vector<ChildWaveUpdateSpec>& specs,
      std::vector<ParentEvent>* next_wave, TrackedReservation* next_wave_res);

  [[nodiscard]] Status ApplyChildWaveDelete(
      const std::shared_ptr<const TableCatalogEntry>& child_table,
      const ForeignKeyConstraintDef& fk,
      const std::vector<MatchedChildRow>& matches,
      std::vector<ParentEvent>* next_wave, TrackedReservation* next_wave_res);

  // --- Stage 2B Cold Tiered Child FK Helpers (`fk_enforcer_cold.cpp`) -------

  enum class ColdChildPostLockOutcome : uint8_t {
    KEEP_ORIGINAL = 0,
    SKIP_ROW = 1,
    REFRESHED = 2,
  };

  struct ColdChildPostLockResult {
    ColdChildPostLockOutcome outcome = ColdChildPostLockOutcome::KEEP_ORIGINAL;
    std::vector<Value> eff_row;
    std::string old_raw_row;
    uint64_t commit_ts = 0;
  };

  // Scans a `COLD` tiered child partition (`ColumnarScanSession::OpenTieredCold`
  // merged with `S_patch` statement-local + post-snapshot committed writes) to
  // find all child rows matching `parent_key_vals`.
  [[nodiscard]] Result<std::vector<MatchedChildRow>> FindMatchingColdChildRows(
      const TableCatalogEntry& child_table, const ForeignKeyConstraintDef& fk,
      const std::vector<Value>& parent_key_vals,
      TrackedReservation* match_res = nullptr);

  // Post-lock MVCC / EPQ verification for a locked cold-partition child row
  // (distinguishing an unpatched cold `.pax` row absent from `S_patch` from a
  // concurrent `kColdPatchTombstone` delete or `S_patch` update).
  [[nodiscard]] Result<ColdChildPostLockResult> VerifyColdChildPostLock(
      const TableCatalogEntry& child_table, const ForeignKeyConstraintDef& fk,
      const MatchedChildRow& match, std::span<const LogicalType> full_types,
      std::span<const uint32_t> all_indices, bool for_delete);

  // Verifies destination PK uniqueness on a `COLD` tiered child partition
  // during `ON UPDATE CASCADE` / `SET DEFAULT` when a child PK changes.
  [[nodiscard]] Status CheckColdChildDestPkUnique(
      const TableCatalogEntry& child_table, const std::string& key,
      const std::string& constraint_name);

  void ResetTrackedState() noexcept;

  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;

  // Declared BEFORE tracked state containers so `*_res_` and `tracker_`
  // outlive all vectors/sets during normal unwind or early error return.
  OperatorMemoryPool tracker_;
  TrackedReservation child_checks_res_;
  TrackedReservation parent_events_res_;
  TrackedReservation deferred_no_action_res_;
  TrackedReservation deleted_tokens_res_;

  std::vector<ChildCheckItem> child_checks_;
  std::vector<ParentEvent> parent_events_;
  std::vector<NoActionCheckItem> deferred_no_action_;

  // Global cycle-termination set tracking `(table_id << 32) | hash` via exact
  // encoded `(table_id, pk_key)` strings already deleted during this statement.
  std::unordered_set<std::string> deleted_row_tokens_;
};

}  // namespace rocksql
