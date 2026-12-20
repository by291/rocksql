#pragma once

// =============================================================================
// catalog/catalog_types.hpp — Persistent Table, Column & Index Catalog Types
// =============================================================================
//
// Defines the immutable-friendly metadata records managed by `Catalog`:
//   - `ColumnDef`: Per-column identifier, name, logical SQL type, and
//     nullability constraint.
//   - `IndexColumnDef`: Ordered key-column reference (`col_idx`, `is_desc`)
//     for a secondary or unique index.
//   - `IndexCatalogEntry`: Persistent secondary/unique index metadata.
//   - `TableCatalogEntry`: Persistent table schema (including explicit primary
//     key column indices or synthesized hidden `_rowid` INT8 column, plus
//     attached secondary/unique indexes).
//   - `ColumnStats` & `TableStats`: Persistent table/column optimizer
//     statistics collected by `ANALYZE` and cached in `Catalog`.
//   - `CreateTableRequest`: Validated DDL input passed to `Catalog::CreateTable`.
//   - `CreateIndexRequest`: Validated DDL input passed to `Catalog::CreateIndex`.
//
// Aggregate initialization (e.g., `ColumnDef{0, "id", {TypeId::INT4}, false}`,
// `IndexColumnDef{1, false}`, `CreateIndexRequest{"public", ...}`) is
// intentionally preserved across all structs by avoiding user-declared
// constructors.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/index_enums.hpp"
#include "common/base/sql_enums.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/cagg_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"

namespace rocksql {

// Pre-extracted static sequence reference from a column `DEFAULT` expression
// (e.g., `nextval('my_seq')`, `currval('s')`, or `SERIAL` synthesized default).
// Persisted on `ColumnDef` so DML MDL acquisition resolves sequences directly
// by `seq_id` (tracking `ALTER SCHEMA RENAME` automatically) with fallback to
// `(schema_name, seq_name)` if a non-owned sequence was dropped and recreated,
// eliminating runtime `Parser::Parse` from `Session::AcquireDmlSequenceMdl`.
struct DefaultSequenceRef {
  uint32_t seq_id = 0;
  std::string schema_name;
  std::string seq_name;

  bool operator==(const DefaultSequenceRef&) const = default;
};

// Describes a single column in a table's ordered column list.
struct ColumnDef {
  uint32_t col_id = 0;
  std::string name;
  LogicalType type;
  bool nullable = true;

  // Canonical SQL expression text persisted for explicit `DEFAULT <expr>` or
  // `SERIAL`'s synthesized `nextval('public.<seq>')`. Mutually exclusive with
  // `identity != IdentityKind::NONE`.
  std::optional<std::string> default_expr_sql;

  // Identity column mode (`NONE`, `ALWAYS`, or `BY_DEFAULT`) and the backing
  // owned sequence's `seq_id` (`0` when `identity == IdentityKind::NONE`).
  IdentityKind identity = IdentityKind::NONE;
  uint32_t identity_seq_id = 0;

  // Commit timestamp at which `ALTER TABLE ... ALTER COLUMN SET NOT NULL`
  // made this column non-nullable. `0` for `CREATE TABLE` columns (visible to
  // all snapshots) or while staged uncommitted inside the altering txn's
  // write buffer (RYOW). Older snapshots (`snapshot_read_ts < not_null_commit_ts`)
  // MUST treat this column as nullable for optimizer constraint reasoning.
  uint64_t not_null_commit_ts = 0;

  // Transient in-buffer flag instructing `TxnManager` / `CatalogStore` to stamp
  // `not_null_commit_ts = effective_commit_ts` at `COMMIT` (cleared before
  // persisting to disk). Lives inside the `0x03` payload so `SAVEPOINT`
  // rollbacks automatically unwind pending stamps with zero extra undo state.
  bool pending_not_null_commit_ts_stamp = false;

  // Pre-extracted static sequence references from `default_expr_sql`.
  std::vector<DefaultSequenceRef> default_seq_refs;

  // Frozen constant/STABLE default value captured at O(1) metadata-only
  // `ALTER TABLE ADD COLUMN` time (distinct from `default_expr_sql`).
  // Materialized when decoding historical rows written before this column
  // existed; unaffected by subsequent `ALTER COLUMN SET/DROP DEFAULT`, and
  // cleared whenever a full-table rewrite brings all rows to the latest
  // `schema_version`.
  std::optional<Value> missing_default_value;

  // Generated column definition (`GENERATED ALWAYS AS (<expr>) STORED`).
  // Mutually exclusive with `default_expr_sql` and `identity != NONE`.
  // `generated_ref_col_ids` stores sorted, deduplicated base column `col_id`s
  // referenced by `generated_expr_sql` for `UPDATE` dirty propagation and
  // `ALTER TABLE DROP COLUMN` dependency checks.
  GeneratedKind generated_kind = GeneratedKind::NONE;
  std::optional<std::string> generated_expr_sql;
  std::vector<uint32_t> generated_ref_col_ids;

  [[nodiscard]] bool IsGenerated() const noexcept {
    return generated_kind != GeneratedKind::NONE;
  }

  [[nodiscard]] bool IsGeneratedStored() const noexcept {
    return generated_kind == GeneratedKind::STORED;
  }

  ColumnDef() = default;
  ColumnDef(uint32_t id, std::string col_name, LogicalType col_type,
            bool is_nullable = true,
            std::optional<std::string> default_sql = std::nullopt,
            IdentityKind id_kind = IdentityKind::NONE, uint32_t id_seq_id = 0,
            uint64_t nn_commit_ts = 0,
            std::vector<DefaultSequenceRef> def_seq_refs = {},
            std::optional<Value> missing_default = std::nullopt)
      : col_id(id),
        name(std::move(col_name)),
        type(std::move(col_type)),
        nullable(is_nullable),
        default_expr_sql(std::move(default_sql)),
        identity(id_kind),
        identity_seq_id(id_seq_id),
        not_null_commit_ts(nn_commit_ts),
        default_seq_refs(std::move(def_seq_refs)),
        missing_default_value(std::move(missing_default)) {}

  bool operator==(const ColumnDef&) const = default;
};

// Describes one named table- or column-level `CHECK (<expr>)` constraint
// persisted on a `TableCatalogEntry`.
struct CheckConstraintDef {
  std::string name;
  std::string expr_sql;

  // Commit timestamp at which `ALTER TABLE ... ADD CHECK` (or `ADD COLUMN ...
  // CHECK`) made this constraint durably visible. `0` for `CREATE TABLE`
  // constraints or while staged uncommitted in the altering txn's overlay.
  // Older snapshots (`snapshot_read_ts < created_commit_ts`) MUST ignore this
  // constraint for optimizer contradiction pruning.
  uint64_t created_commit_ts = 0;
  bool pending_commit_ts_stamp = false;
  // True iff this CHECK constraint was inherited from a partitioned parent
  // table (blocks direct `ALTER TABLE child DROP CONSTRAINT`; cleared on
  // `DETACH PARTITION`).
  bool is_inherited = false;

  bool operator==(const CheckConstraintDef&) const = default;
};

// Describes one `FOREIGN KEY (...) REFERENCES parent(...)` constraint persisted
// on the referencing (child) `TableCatalogEntry`.
//
// Storing persistent `col_ids`, `ref_table_id`, and `ref_col_ids` (rather than
// positional column indices or relation names) guarantees that renaming a
// parent table/column or dropping an unrelated parent column never requires
// rewriting referencing child table metadata.
struct ForeignKeyConstraintDef {
  uint32_t fk_id = 0;             // Monotonic per-table ID (>= 1)
  std::string name;               // Unified per-table constraint name
  std::vector<uint32_t> col_ids;  // Child `ColumnDef::col_id`s
  uint32_t ref_table_id = 0;      // Parent `table_id` (self-FK allowed)
  std::vector<uint32_t>
      ref_col_ids;  // Parent `ColumnDef::col_id`s (same arity)
  ForeignKeyAction on_delete = ForeignKeyAction::NO_ACTION;
  ForeignKeyAction on_update = ForeignKeyAction::NO_ACTION;

  // Commit timestamp at which `ALTER TABLE ... ADD FOREIGN KEY` (or `ADD
  // COLUMN ... REFERENCES`) made this FK durably visible. `0` for `CREATE
  // TABLE` FKs or while staged uncommitted in the altering txn's overlay.
  // Older snapshots (`snapshot_read_ts < created_commit_ts`) MUST ignore this
  // FK for optimizer join elimination.
  uint64_t created_commit_ts = 0;
  bool pending_commit_ts_stamp = false;
  // True iff this outgoing FK was inherited from a partitioned parent table
  // (blocks direct `ALTER TABLE child DROP CONSTRAINT`; cleared on `DETACH`).
  bool is_inherited = false;

  bool operator==(const ForeignKeyConstraintDef&) const = default;
};

// Unresolved `FOREIGN KEY` specification passed via `CreateTableRequest` and
// resolved to `ForeignKeyConstraintDef` during `Catalog::CreateTable[InTxn]`.
struct CreateTableForeignKeySpec {
  std::string constraint_name;
  std::vector<std::string> col_names;
  std::string ref_schema;
  std::string ref_table;
  std::vector<std::string> ref_col_names;
  ForeignKeyAction on_delete = ForeignKeyAction::NO_ACTION;
  ForeignKeyAction on_update = ForeignKeyAction::NO_ACTION;
  bool is_inherited = false;
};

// Flags describing catalog side effects staged alongside a transactional table
// mutation (`Catalog::StageTableMutationInTxn`), such as `ALTER TABLE`.
struct TableOverlayMutationFlags {
  // True when base table rows were rewritten into a new positional column or
  // PK layout (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`),
  // instructing commit to stamp `min_compatible_read_ts = effective_commit_ts`.
  bool row_layout_rewritten = false;

  // True when optimizer statistics (`stats:<table_id>`) should be invalidated.
  bool clear_stats = false;

  // Newly allocated `index_id`s attached to the mutated table that require
  // `created_commit_ts` stamping on commit and rollback tracking.
  std::vector<uint32_t> newly_created_index_ids;

  // Pre-existing or same-txn `index_id`s removed or replaced during the
  // mutation (pre-existing ones enqueue deferred drop ranges; same-txn ones
  // are filtered from `TxnWriteBuffer` on commit).
  std::vector<uint32_t> replaced_or_dropped_index_ids;

  // Toast-eligible column `col_id`s removed by O(1) metadata-only `ALTER TABLE
  // DROP COLUMN` (committed tables enqueue `[0x04][storage_id][col_id]` into
  // `DeferredDropQueue`; same-txn uncommitted `0x04` writes are filtered).
  std::vector<uint32_t> dropped_blob_col_ids;

  // Newly added `CHECK` constraint names, `FOREIGN KEY` IDs, and `SET NOT NULL`
  // column IDs requiring `created_commit_ts` / `not_null_commit_ts` stamping on
  // commit so older `REPEATABLE READ` snapshots do not observe post-snapshot
  // constraints during query optimization.
  std::vector<std::string> newly_added_check_names;
  std::vector<uint32_t> newly_added_fk_ids;
  std::vector<uint32_t> newly_set_not_null_col_ids;
  std::vector<uint32_t> dropped_not_null_col_ids;

  // True when this mutation modifies strictly columnar-replica metadata
  // (e.g., `ALTER TABLE SET/RESET (columnar_replica ...)`), instructing commit
  // to bump ONLY `TableEpochPair::replica_epoch` and leave `schema_epoch`
  // untouched so concurrent `REPEATABLE READ` / `SERIALIZABLE` OLTP writers do
  // not abort with `40001` and table statistics remain visible.
  bool replica_only = false;

  // True when this mutation swaps strictly the physical `storage_id` +
  // `storage_history` of an `APPEND_ONLY` staging generation (`S_stage_old ->
  // S_stage_new` during `FlushStagingToPax`), instructing commit to bump ONLY
  // `storage_gen_epoch` and leave `schema_epoch` untouched so concurrent
  // `REPEATABLE READ` / `SERIALIZABLE` writers never abort with `40001`.
  bool storage_gen_only = false;

  // Committed sidecar artifact IDs (`COLUMNAR_REPLICA`, `VECTOR_INDEX`,
  // `TEXT_INDEX`) retired by this table mutation (e.g., disabling a replica,
  // `ALTER TABLE DROP COLUMN`, or full-table rewrite), staged into
  // `DeferredDropQueue` at commit for snapshot-safe on-disk cleanup.
  std::vector<RetiredSidecarArtifact> retired_sidecars;

  // True when an online non-blocking backfill (`ALTER TABLE SET
  // (columnar_replica = on)`) already pre-built the new replica directory and
  // will invoke `ColumnarManager::ActivatePrebuiltReplica` directly after the
  // autocommit DDL transaction commits (suppressing duplicate post-commit
  // `OnReplicaCommitted` rebuild).
  bool prebuilt_columnar_replica_activated = false;
};

struct TableCatalogEntry;

// Describes one key element inside an index's ordered key definition.
// Either references a plain base-table column (`!is_expression`, using
// `col_idx`) or evaluates an immutable SQL expression (`is_expression`, using
// canonical `expr_sql`, resolved `expr_type`, and sorted `referenced_col_ids`).
struct IndexColumnDef {
  uint32_t col_idx = 0;
  bool is_desc = false;

  // Expression-key metadata (populated strictly when `is_expression == true`).
  bool is_expression = false;
  std::string expr_sql;
  LogicalType expr_type{TypeId::SQL_NULL};
  std::vector<uint32_t> referenced_col_ids;

  IndexColumnDef() = default;
  IndexColumnDef(uint32_t idx, bool desc) noexcept
      : col_idx(idx), is_desc(desc) {}

  [[nodiscard]] bool IsPlainColumn() const noexcept { return !is_expression; }
  [[nodiscard]] bool IsExpression() const noexcept { return is_expression; }

  // Returns the encoded key's resolved `LogicalType` (either `expr_type` for
  // expression keys or `tbl.columns[col_idx].type` for plain column keys).
  // Defined inline immediately after `TableCatalogEntry`.
  [[nodiscard]] const LogicalType& KeyType(
      const TableCatalogEntry& tbl) const noexcept;

  bool operator==(const IndexColumnDef&) const = default;
};

// Abstract immutable base for access-method-specific persistent index options
// (e.g., HNSW graph parameters, BM25F tokenizer/weights, Trigram gram size).
//
// Design & Open-Closed Invariant:
//   - Common index lifecycle fields (`access_method`, `sidecar_artifact_id`)
//     belong directly on `IndexCatalogEntry` and `CreateIndexRequest`.
//   - Concrete AM option structs live in `catalog/index_am.hpp` so adding
//     future access methods (`GIN`, `IVFFlat`, `BRIN`, etc.) never modifies
//     `catalog_types.hpp` or grows `sizeof(IndexCatalogEntry)`.
//   - Downcasting always checks `method() == T::kAccessMethod` followed by
//     `static_cast<const T*>` (strictly zero `dynamic_cast`).
struct IndexAmSpec {
  virtual ~IndexAmSpec() = default;

  [[nodiscard]] virtual IndexAccessMethod method() const noexcept = 0;
  [[nodiscard]] virtual bool Equals(
      const IndexAmSpec& other) const noexcept = 0;

  // Returns true if this AM spec references non-key payload column `col_id`
  // (e.g., `weight_col_id` / `label_col_id` on a graph index, or future
  // `INCLUDE` columns). Used by `ALTER TABLE DROP COLUMN` (`RESTRICT`/`CASCADE`)
  // without AM-specific downcasts.
  [[nodiscard]] virtual bool ReferencesExtraColumnId(
      uint32_t /*col_id*/) const noexcept {
    return false;
  }

  // Returns a cloned spec with any stored column name for `col_id` updated to
  // `new_name`, or `nullptr` if this spec does not record a column name for
  // `col_id`. Enables O(1) metadata-only `ALTER TABLE RENAME COLUMN` without
  // AM-specific downcasts.
  [[nodiscard]] virtual std::shared_ptr<const IndexAmSpec> WithRenamedColumn(
      uint32_t /*col_id*/, std::string_view /*new_name*/) const {
    return nullptr;
  }
};

// Persistent catalog metadata for one secondary or unique index on a table.
//
// Open-Closed Architecture:
//   - Common lifecycle fields (`access_method`, `sidecar_artifact_id`) live
//     directly on `IndexCatalogEntry`, decoupling DDL/alter/truncate/drop
//     artifact management from per-AM option structures.
//   - AM-specific persistent options live behind the immutable `am_spec`
//     handle (`nullptr` for B-Tree), accessed via zero-`dynamic_cast`
//     `SpecAs<T>()` (concrete subclasses live in `catalog/index_am.hpp`).
struct IndexCatalogEntry {
  uint32_t index_id = 0;
  uint32_t table_id = 0;
  std::string schema_name;
  std::string index_name;
  bool is_unique = false;
  std::vector<IndexColumnDef> key_columns;
  // Commit timestamp at which this index's backfill entries became durably
  // visible in `cf_data`. Older snapshots (`snapshot_read_ts <
  // created_commit_ts`) skip scanning this index and fall back to `SeqScan` so
  // they never observe post-snapshot backfill entries. `0` for legacy metadata
  // or while staged uncommitted inside the creating transaction's own overlay
  // (allowing RYOW index scans by the creator).
  uint64_t created_commit_ts = 0;
  // True iff this unique index was created to back a `CREATE TABLE ... UNIQUE`
  // constraint (so `pg_constraint` exposes it with `contype = 'u'` and direct
  // `DROP INDEX` is rejected with `2BP01`). Standalone `CREATE UNIQUE INDEX`
  // keeps this `false`.
  bool is_constraint = false;
  bool pending_commit_ts_stamp = false;
  IndexAccessMethod access_method = IndexAccessMethod::BTREE;
  uint64_t sidecar_artifact_id = 0;
  std::shared_ptr<const IndexAmSpec> am_spec;

  // Optional partial-index `WHERE <predicate>` clause (canonical SQL text +
  // sorted deduplicated base column `col_id`s referenced by the predicate).
  // Rows for which the predicate evaluates to FALSE or NULL are omitted from
  // the index (and excluded from partial UNIQUE enforcement).
  std::optional<std::string> predicate_sql;
  std::vector<uint32_t> predicate_ref_col_ids;

  // Non-zero on concrete child partition indexes cloned or linked from a
  // partitioned parent table's logical index (`parent_idx.index_id`). Blocks
  // direct `DROP INDEX` (`2BP01`) and drives cascading `DROP INDEX` / `DETACH`.
  uint32_t parent_index_id = 0;

  IndexCatalogEntry() = default;
  IndexCatalogEntry(uint32_t iid, uint32_t tid, std::string schema,
                    std::string name, bool unique,
                    std::vector<IndexColumnDef> keys, uint64_t created_ts = 0,
                    bool constraint = false,
                    IndexAccessMethod am = IndexAccessMethod::BTREE,
                    uint64_t artifact_id = 0,
                    std::shared_ptr<const IndexAmSpec> spec = nullptr)
      : index_id(iid),
        table_id(tid),
        schema_name(std::move(schema)),
        index_name(std::move(name)),
        is_unique(unique),
        key_columns(std::move(keys)),
        created_commit_ts(created_ts),
        is_constraint(constraint),
        access_method(am),
        sidecar_artifact_id(artifact_id),
        am_spec(std::move(spec)) {}

  // Type-safe, zero-`dynamic_cast` accessor for concrete AM option structs
  // deriving from `IndexAmSpec` (defined in `catalog/index_am.hpp`).
  template <typename T>
  [[nodiscard]] const T* SpecAs() const noexcept {
    static_assert(std::is_base_of_v<IndexAmSpec, T>,
                  "T must derive from IndexAmSpec");
    if (access_method != T::kAccessMethod || am_spec == nullptr ||
        am_spec->method() != T::kAccessMethod) {
      return nullptr;
    }
    return static_cast<const T*>(am_spec.get());
  }

  [[nodiscard]] bool IsBtree() const noexcept {
    return access_method == IndexAccessMethod::BTREE;
  }

  [[nodiscard]] bool IsHnsw() const noexcept {
    return access_method == IndexAccessMethod::HNSW && am_spec != nullptr &&
           am_spec->method() == IndexAccessMethod::HNSW;
  }

  [[nodiscard]] bool IsBm25() const noexcept {
    return access_method == IndexAccessMethod::BM25 && am_spec != nullptr &&
           am_spec->method() == IndexAccessMethod::BM25;
  }

  [[nodiscard]] bool IsTrigram() const noexcept {
    return access_method == IndexAccessMethod::TRIGRAM && am_spec != nullptr &&
           am_spec->method() == IndexAccessMethod::TRIGRAM;
  }

  [[nodiscard]] bool IsTextInverted() const noexcept {
    return IsBm25() || IsTrigram();
  }

  [[nodiscard]] bool IsGraph() const noexcept {
    return access_method == IndexAccessMethod::GRAPH && am_spec != nullptr &&
           am_spec->method() == IndexAccessMethod::GRAPH;
  }

  [[nodiscard]] bool IsGin() const noexcept {
    return access_method == IndexAccessMethod::GIN && am_spec != nullptr &&
           am_spec->method() == IndexAccessMethod::GIN;
  }

  [[nodiscard]] bool IsGist() const noexcept {
    return access_method == IndexAccessMethod::GIST && am_spec != nullptr &&
           am_spec->method() == IndexAccessMethod::GIST;
  }

  // Defined out-of-line in `catalog/index_am.cpp` via `GetIndexAmDescriptor`
  // so `catalog_types.hpp` remains permanently closed when future AMs are
  // registered.
  [[nodiscard]] std::optional<SidecarKind> SidecarKindOpt() const noexcept;

  [[nodiscard]] bool IsSidecarIndex() const noexcept {
    return SidecarKindOpt().has_value();
  }

  // Returns true for synchronous transactional `cf_index` access methods
  // (`BTREE`, and `GIN` in Part 2B) maintained inline inside DML/DDL txns.
  [[nodiscard]] bool IsInlineIndex() const noexcept {
    return !IsSidecarIndex();
  }

  // Returns true iff at least one key element is a computed SQL expression.
  [[nodiscard]] bool HasExpressions() const noexcept {
    for (const IndexColumnDef& kc : key_columns) {
      if (kc.is_expression) {
        return true;
      }
    }
    return false;
  }

  // Returns true iff this index has a partial-index `WHERE` predicate.
  [[nodiscard]] bool HasPredicate() const noexcept {
    return predicate_sql.has_value();
  }

  // Returns true iff this is a full-table, plain-column B-Tree index eligible
  // for legacy single-table invariants (`UniqueKey`, `PointPlan`, `INLJ`,
  // `OrderedAgg`, FK parent/child probing, and columnar fast-path encoding).
  [[nodiscard]] bool IsPlainBtree() const noexcept {
    return IsBtree() && !HasExpressions() && !HasPredicate();
  }

  // Returns the sorted, deduplicated union of all base column `col_id`s
  // referenced by plain key columns, expression keys, and partial predicate.
  // Defined inline immediately after `TableCatalogEntry`.
  [[nodiscard]] std::vector<uint32_t> AllReferencedColumnIds(
      const TableCatalogEntry& tbl) const;

  [[nodiscard]] uint64_t SidecarArtifactId() const noexcept {
    return sidecar_artifact_id;
  }

  void SetSidecarArtifactId(uint64_t id) noexcept { sidecar_artifact_id = id; }

  [[nodiscard]] uint64_t TextArtifactId() const noexcept {
    return IsTextInverted() ? sidecar_artifact_id : 0;
  }

  [[nodiscard]] bool operator==(const IndexCatalogEntry& other) const noexcept {
    const bool specs_equal = (am_spec == other.am_spec) ||
                             (am_spec != nullptr && other.am_spec != nullptr &&
                              am_spec->method() == other.am_spec->method() &&
                              am_spec->Equals(*other.am_spec));
    return index_id == other.index_id && table_id == other.table_id &&
           schema_name == other.schema_name && index_name == other.index_name &&
           is_unique == other.is_unique && key_columns == other.key_columns &&
           created_commit_ts == other.created_commit_ts &&
           is_constraint == other.is_constraint &&
           pending_commit_ts_stamp == other.pending_commit_ts_stamp &&
           access_method == other.access_method &&
           sidecar_artifact_id == other.sidecar_artifact_id &&
           predicate_sql == other.predicate_sql &&
           predicate_ref_col_ids == other.predicate_ref_col_ids &&
           parent_index_id == other.parent_index_id && specs_equal;
  }
};

// Hard limits and thresholds for PostgreSQL-compatible extended multi-column
// statistics (`CREATE STATISTICS`).
inline constexpr size_t kMaxExtendedStatColumns = 8;
inline constexpr size_t kMaxMultiColMcvEntries = 100;
inline constexpr size_t kMaxDependencyDeterminantCols = 4;
inline constexpr size_t kMaxDependencyEntries = 256;
inline constexpr double kMinDependencyDegree = 0.01;

// Bitmask of collected multi-column statistic kinds requested on an
// `ExtendedStatDef`.
enum ExtendedStatKind : uint8_t {
  kExtStatNone = 0,
  kExtStatNdistinct = 1 << 0,
  kExtStatDependencies = 1 << 1,
  kExtStatMcv = 1 << 2,
  kExtStatAll = kExtStatNdistinct | kExtStatDependencies | kExtStatMcv,
};

// Persistent definition of one multi-column extended statistics object
// (`CREATE STATISTICS [schema.]stat_name [(kinds)] ON c1, c2 ... FROM tbl`).
struct ExtendedStatDef {
  uint32_t stat_id = 0;
  std::string schema_name = "public";
  std::string stat_name;

  // Sorted ascending persistent `ColumnDef::col_id` values (`2..8` columns).
  std::vector<uint32_t> col_ids;
  uint8_t kinds = kExtStatAll;

  bool operator==(const ExtendedStatDef&) const = default;
};

// Input parameters for `Catalog::CreateExtendedStatInTxn`.
struct CreateExtendedStatRequest {
  std::string schema_name = "public";
  std::string stat_name;
  uint32_t table_id = 0;
  std::vector<uint32_t> col_ids;
  uint8_t kinds = kExtStatAll;
  bool if_not_exists = false;
  bool require_schema_exists = false;
};

// Lookup result pairing an `ExtendedStatDef` with its owning `table_id`.
struct ResolvedExtendedStat {
  uint32_t table_id = 0;
  ExtendedStatDef def;

  bool operator==(const ResolvedExtendedStat&) const = default;
};

// Persistent catalog metadata for a first-class PostgreSQL-compatible SEQUENCE
// object (standalone, `SERIAL`-backed, or `GENERATED AS IDENTITY`-backed).
struct SequenceCatalogEntry {
  uint32_t seq_id = 0;
  std::string schema_name = "public";
  std::string seq_name;
  LogicalType data_type{TypeId::INT8};  // INT4 or INT8
  int64_t increment = 1;
  int64_t min_value = 1;
  int64_t max_value = 9223372036854775807LL;
  int64_t start_value = 1;
  int64_t cache_size = 1;
  bool cycle = false;

  // Ownership link to `(table_id, col_id)` when owned by a table column
  // (`SERIAL`, `IDENTITY`, or `OWNED BY tbl.col`); both `0` when standalone.
  uint32_t owned_by_table_id = 0;
  uint32_t owned_by_col_id = 0;

  bool operator==(const SequenceCatalogEntry&) const = default;
};

// Input parameters for `Catalog::CreateSequence` / `CreateSequenceInTxn`.
struct CreateSequenceRequest {
  std::string schema_name = "public";
  std::string seq_name;
  bool if_not_exists = false;
  LogicalType data_type{TypeId::INT8};  // INT4 or INT8
  int64_t increment = 1;
  std::optional<int64_t> min_value;
  std::optional<int64_t> max_value;
  std::optional<int64_t> start_value;
  int64_t cache_size = 1;
  bool cycle = false;

  // Optional `OWNED BY tbl.col` target (resolved during `CreateSequence`).
  std::string owned_by_schema;
  std::string owned_by_table;
  std::string owned_by_col;

  // When true (set by SQL `Binder`), standalone `Catalog::CreateSequence`
  // strictly enforces that `schema_name` exists under `cache_mu_` (`3F000`).
  bool require_schema_exists = false;
};

// Input parameters for `Catalog::AlterSequence` / `AlterSequenceInTxn`.
struct AlterSequenceRequest {
  std::string schema_name = "public";
  std::string seq_name;
  bool if_exists = false;
  std::optional<LogicalType> data_type;
  std::optional<int64_t> increment;
  std::optional<int64_t> min_value;
  bool no_min_value = false;
  std::optional<int64_t> max_value;
  bool no_max_value = false;
  std::optional<int64_t> start_value;
  bool has_restart = false;
  std::optional<int64_t> restart_value;
  std::optional<int64_t> cache_size;
  std::optional<bool> cycle;
  bool has_owned_by = false;
  bool owned_by_none = false;
  std::string owned_by_schema;
  std::string owned_by_table;
  std::string owned_by_col;
};

// Specification for one `CREATE TABLE ... UNIQUE` constraint materialized
// atomically alongside table creation.
struct CreateTableUniqueSpec {
  // Explicit `CONSTRAINT <name>`, or empty for PostgreSQL auto-naming
  // (`<table>_<c1>[_<c2>...]_key` with collision-avoiding numeric suffix).
  std::string constraint_name;
  std::vector<std::string> col_names;
};

// Specification for one `SERIAL` or `GENERATED ... AS IDENTITY` auto-created
// sequence materialized atomically alongside table creation.
struct CreateTableAutoSeqSpec {
  uint32_t col_idx = 0;
  bool is_identity = false;
  CreateSequenceRequest seq_options;
};

// Maximum historical physical layouts retained in
// `TableCatalogEntry::schema_history` across O(1) metadata-only `ADD/DROP
// COLUMN` evolutions. On the 257th evolution without an intervening rewrite or
// `TRUNCATE`, `ALTER TABLE` falls back to a full-table streaming rewrite to
// keep persisted table metadata and row-decode lookup tables strictly bounded.
inline constexpr size_t kMaxSchemaHistoryVersions = 256;

// Persisted historical physical column-slot layout recorded prior to an O(1)
// metadata-only `ALTER TABLE ADD/DROP COLUMN`. Maps each physical slot `0..N-1`
// inside rows tagged with `schema_version` back to its monotonic
// `ColumnDef::col_id`.
struct SchemaVersionEntry {
  uint16_t schema_version = 1;
  std::vector<uint32_t> physical_col_ids;

  bool operator==(const SchemaVersionEntry&) const = default;
};

// Lifecycle state of an optional per-table native PAX columnar replica.
enum class ColumnarReplicaState : uint8_t {
  BACKFILLING = 0,
  READY = 1,
  DROPPING = 2,
};

// Outer block compression mode for native PAX columnar segments.
enum class ColumnarCompression : uint8_t {
  ZSTD = 0,
  LZ4 = 1,
  NONE = 2,
};

// Persisted configuration and lifecycle state for a table's optional native
// PAX columnar replica. When absent (`std::nullopt`), the table uses its
// primary transactional RocksDB row store (`cf_data` / `cf_index`) exclusively.
struct ColumnarReplicaSpec {
  uint64_t replica_id = 0;
  ColumnarReplicaState state = ColumnarReplicaState::BACKFILLING;
  uint32_t row_group_target_rows = 65536;
  ColumnarCompression compression = ColumnarCompression::ZSTD;
  bool auto_managed = false;

  // Optional clustering sort key (`columnar_order_by`, Stage 2A) expressed as
  // persistent `ColumnDef::col_id`s with parallel `DESC` flags.
  std::vector<uint32_t> order_by_col_ids;
  std::vector<bool> order_by_desc;

  // For `TIERED` tables (Stage 2B): when true, `HOT` partitions also maintain
  // a live asynchronous PAX replica alongside RocksDB `cf_data`.
  bool hot_replica = false;

  bool operator==(const ColumnarReplicaSpec&) const = default;
};

// Maximum number of columns permitted in a `columnar_order_by` clustering key.
inline constexpr size_t kMaxColumnarOrderByColumns = 32;

// Returns true iff `id` is a 1D MemComparable scalar type supported by PAX
// clustering sort keys (`columnar_order_by`) and 1D ZoneMap segment bounds.
// Rejects spatial, vector, semi-structured, and composite types (`GEOMETRY`,
// `VECTOR`, `JSONB`, `JSONPATH`, `ARRAY`, `STRUCT`).
[[nodiscard]] constexpr bool IsColumnarOrderByType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::TEXT:
    case TypeId::BYTEA:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] inline bool IsColumnarOrderByType(
    const LogicalType& type) noexcept {
  return IsColumnarOrderByType(type.id);
}

// One endpoint datum inside a `RANGE` or `LIST` partition bound.
// Stores canonical ascending MemComparable bytes (`KeyCodec::EncodeValueAsc`)
// for fast O(log P)/O(1) comparison alongside the optional typed `Value` used
// for `pg_catalog` rendering and Stage 1C interval arithmetic.
struct PartitionBoundDatum {
  PartitionBoundKind kind = PartitionBoundKind::VALUE;
  std::string encoded_asc_key;
  std::optional<Value> typed_value;

  [[nodiscard]] bool operator==(const PartitionBoundDatum& o) const {
    if (kind != o.kind || encoded_asc_key != o.encoded_asc_key) {
      return false;
    }
    if (typed_value.has_value() != o.typed_value.has_value()) {
      return false;
    }
    if (!typed_value.has_value()) {
      return true;
    }
    return typed_value->Type() == o.typed_value->Type() &&
           *typed_value == *o.typed_value;
  }
};

// Partitioning strategy and persistent partition key `col_id` list persisted on
// a partitioned parent table (`TableCatalogEntry::is_partitioned == true`).
struct PartitionSpec {
  PartitionStrategy strategy = PartitionStrategy::NONE;
  std::vector<uint32_t> key_col_ids;

  bool operator==(const PartitionSpec&) const = default;
};

// Complete persistent bound specification for one child partition
// (`TableCatalogEntry::parent_table_id != 0`).
struct PartitionBoundSpec {
  bool is_default = false;

  // `RANGE`: inclusive lower bounds and exclusive upper bounds (same arity as
  // parent's `partition_spec.key_col_ids`).
  std::vector<PartitionBoundDatum> range_lower;
  std::vector<PartitionBoundDatum> range_upper;

  // `LIST`: distinct non-NULL values sorted ascending by `encoded_asc_key`,
  // plus explicit `NULL` membership flag.
  std::vector<PartitionBoundDatum> list_values;
  bool list_has_null = false;

  // `HASH`: `modulus > 0` and `0 <= remainder < modulus`.
  uint32_t hash_modulus = 0;
  uint32_t hash_remainder = 0;

  bool operator==(const PartitionBoundSpec&) const = default;
};

// Time-interval or integer-step configuration value used by automatic `RANGE`
// partitioning (`partition_interval`), TTL drop (`retention`), and hot-to-cold
// tiering (`columnar_tier_after`).
struct PartitionIntervalValue {
  bool is_set = false;
  bool is_time_interval = false;
  PgInterval time_interval{};
  int64_t int64_step = 0;

  bool operator==(const PartitionIntervalValue&) const = default;
};

// Declarative automated partition lifecycle policy persisted on a partitioned
// parent table (populated in Stage 1C / 2B; proto wire format locked in 1A).
struct PartitionLifecyclePolicy {
  PartitionIntervalValue partition_interval;
  PartitionIntervalValue retention;
  PartitionIntervalValue tier_after;
  uint32_t auto_create_lookahead = 2;

  bool operator==(const PartitionLifecyclePolicy&) const = default;
};

// Durable authoritative PAX segment ledger entry persisted in `cf_sys` under
// `pax_seg:<20-digit artifact_id>:<20-digit segment_id>` (Stage 2A).
//
// MVCC visibility for a snapshot at `read_ts`:
//   `created_commit_ts <= read_ts &&
//    (retired_commit_ts == 0 || retired_commit_ts > read_ts)`.
struct PaxLedgerEntry {
  uint64_t artifact_id = 0;
  uint64_t segment_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  std::string pax_filename;
  uint64_t row_count = 0;
  uint64_t file_size_bytes = 0;
  uint64_t created_commit_ts = 0;
  uint64_t retired_commit_ts = 0;
  bool is_sorted = false;
  bool uses_ledger_commit_ts = false;
  uint32_t order_by_col_id = 0;
  std::string min_order_key;
  std::string max_order_key;
  uint32_t schema_version = 1;

  bool operator==(const PaxLedgerEntry&) const = default;
};

// Persisted physical storage generation superseded by an O(1) `TRUNCATE TABLE`
// `storage_id` swap. Older MVCC snapshots with `read_ts < replaced_commit_ts`
// continue reading `storage_id` while `DeferredDropQueue` defers physical
// reclamation until all older snapshots complete.
struct StorageGenerationEntry {
  uint32_t storage_id =
      0;  // Physical prefix active before `replaced_commit_ts`
  uint64_t replaced_commit_ts =
      0;  // Commit timestamp of the replacing TRUNCATE
  bool pending_commit_ts_stamp =
      false;  // Stamped to `effective_commit_ts` at COMMIT

  bool operator==(const StorageGenerationEntry&) const = default;
};

// Immutable catalog snapshot for one table, shared via `std::shared_ptr<const>`
// so concurrent readers (`Binder`, `Planner`, `SeqScan`) can hold references
// safely across statements without copying column or index metadata.
struct TableCatalogEntry {
  uint32_t table_id = 0;
  std::string schema_name;
  std::string table_name;
  uint16_t schema_version = 1;

  // Monotonic per-table allocators for `ColumnDef::col_id` (0-based for
  // legacy compatibility) and `ForeignKeyConstraintDef::fk_id` (1-based).
  uint32_t next_col_id = 0;
  uint32_t next_fk_id = 1;

  // Highest `commit_ts` at which this table underwent a destructive row-layout
  // rewrite (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`).
  // Any older snapshot (`txn.read_ts() < min_compatible_read_ts`) fails cleanly
  // with `40001 SERIALIZATION_FAILURE` instead of decoding mismatched row bytes.
  uint64_t min_compatible_read_ts = 0;
  bool pending_min_compatible_read_ts_stamp = false;

  // Explicit or frozen primary key constraint/index name. Empty means legacy
  // default `table_name + "_pkey"` (frozen on `ALTER TABLE ... RENAME TO` so
  // renaming a table preserves its existing PK name, matching PostgreSQL).
  std::string pk_constraint_name;

  std::vector<ColumnDef> columns;
  // Ordered 0-based indices into `columns` forming the table's primary key.
  // When the table has no user-declared PRIMARY KEY, `has_hidden_rowid` is true
  // and `pk_col_indices` contains the single index of the appended `_rowid`
  // (`INT8 NOT NULL`) column.
  std::vector<uint32_t> pk_col_indices;
  bool has_hidden_rowid = false;
  std::vector<IndexCatalogEntry> indexes;
  std::vector<CheckConstraintDef> check_constraints;
  std::vector<ForeignKeyConstraintDef> foreign_keys;

  // Multi-column extended statistics definitions (`CREATE STATISTICS`) owned by
  // this table. Each entry holds a globally unique monotonic `stat_id`, a
  // schema-unique `(schema_name, stat_name)`, sorted persistent `col_ids`, and
  // the requested `ExtendedStatKind` bitmask.
  std::vector<ExtendedStatDef> extended_stats;

  // Historical physical layouts (sorted ascending by `schema_version`) retained
  // across O(1) metadata-only `ALTER TABLE ADD/DROP COLUMN` operations so rows
  // written under older versions decode transparently without rewriting
  // `cf_data`. Cleared on any full-table rewrite.
  std::vector<SchemaVersionEntry> schema_history;

  // Optional per-table native PAX columnar replica coexisting alongside this
  // table's authoritative RocksDB row store (`cf_data` / `cf_index`). When
  // `std::nullopt`, the table has no columnar replica.
  std::optional<ColumnarReplicaSpec> columnar_replica = std::nullopt;

  // Per-table TOAST storage options controlling inline compression and
  // out-of-line `cf_blob` externalization for `JSONB`, `TEXT`, and `BYTEA`.
  ToastStorageOptions toast_options;

  // Declarative partitioning & three-mode columnar storage metadata (Stage 1A).
  bool is_partitioned = false;
  uint32_t parent_table_id = 0;
  std::optional<PartitionSpec> partition_spec = std::nullopt;
  std::optional<PartitionBoundSpec> partition_bound = std::nullopt;
  std::optional<PartitionLifecyclePolicy> partition_policy = std::nullopt;
  ColumnarStorageMode columnar_mode = ColumnarStorageMode::NONE;
  PartitionStorageTier storage_tier = PartitionStorageTier::HOT;
  uint64_t pax_ledger_artifact_id = 0;
  bool auto_created_partition = false;

  // True iff this table (or auto-created child partition) is a hidden internal
  // backing store owned by a Continuous Aggregate inside `pg_rocksql_internal`.
  // Direct user DDL/DML/SELECT is rejected with `42501` and user-facing
  // `pg_class`/`pg_tables` omit it.
  bool is_internal_backing = false;

  // Derived, non-persisted partition check descriptors populated on child
  // partitions during `CatalogSnapshot::RebuildDerivedIndexes()` so direct
  // child `INSERT`/`UPDATE`/`COPY` enforces `partition_bound` in O(1) without
  // re-querying the parent table.
  PartitionStrategy self_partition_strategy = PartitionStrategy::NONE;
  std::vector<uint32_t> self_partition_key_col_indices;

  // Current active physical storage prefix (`relfilenode`) for `cf_data`
  // (`0x01`) and `cf_index` (`0x02`) KV keys. Zero denotes the legacy/initial
  // identity mapping (`effective_storage_id() == table_id`). Replaced atomically
  // by O(1) `TRUNCATE TABLE` while logical `table_id` remains immutable.
  uint32_t storage_id = 0;

  // Ordered generation log of committed physical `storage_id`s replaced by
  // prior `TRUNCATE TABLE` commits (oldest to newest). Allows older MVCC
  // snapshots (`read_ts < replaced_commit_ts`) to continue scanning their
  // pre-truncate storage generation while `DeferredDropQueue` protects it from
  // GC. Entries with `replaced_commit_ts <= FullHistoryTsLow()` are pruned on
  // subsequent truncates.
  std::vector<StorageGenerationEntry> storage_history;

  // Derived, non-persisted zero-allocation lookup table built deterministically
  // from `(columns, schema_history)` by `RefreshEvolutionLayouts()`. Sorted
  // ascending by `RowVersionLayout::schema_version`.
  std::vector<RowVersionLayout> evolution_layouts;

  // Current active physical storage prefix used by writes, DDL, and snapshots
  // at or after the most recent committed `TRUNCATE`.
  [[nodiscard]] uint32_t effective_storage_id() const noexcept {
    return storage_id != 0 ? storage_id : table_id;
  }

  // MVCC-accurate physical storage prefix for any reader snapshot `read_ts`.
  // Zero-cost fast path when `storage_history.empty()` (never truncated).
  // Uncommitted same-transaction entries (`pending_commit_ts_stamp == true`)
  // are skipped so the truncating transaction immediately observes its new
  // empty `storage_id` (RYOW).
  [[nodiscard]] uint32_t effective_storage_id_for_read_ts(
      uint64_t read_ts) const noexcept {
    for (const StorageGenerationEntry& gen : storage_history) {
      if (!gen.pending_commit_ts_stamp && gen.replaced_commit_ts > read_ts) {
        return gen.storage_id;
      }
    }
    return effective_storage_id();
  }

  // Returns true iff this table is a logical partitioned parent table
  // (`PARTITION BY ...`) carrying zero physical `cf_data` rows of its own.
  [[nodiscard]] bool IsPartitionedParent() const noexcept {
    return is_partitioned;
  }

  // Returns true iff this table is a concrete child partition attached to a
  // partitioned parent table.
  [[nodiscard]] bool IsPartitionChild() const noexcept {
    return parent_table_id != 0;
  }

  // Returns the effective columnar storage mode, normalizing legacy tables
  // persisted before `columnar_mode` existed (`columnar_replica` set ->
  // `REPLICA`).
  [[nodiscard]] ColumnarStorageMode EffectiveColumnarMode() const noexcept {
    if (columnar_mode != ColumnarStorageMode::NONE) {
      return columnar_mode;
    }
    return columnar_replica.has_value() ? ColumnarStorageMode::REPLICA
                                        : ColumnarStorageMode::NONE;
  }

  // Returns true iff this table has an active, query-eligible native PAX
  // columnar replica (`state == ColumnarReplicaState::READY`). Logical
  // partitioned parents never host a physical replica.
  [[nodiscard]] bool HasReadyColumnarReplica() const noexcept {
    return !is_partitioned && columnar_replica.has_value() &&
           columnar_replica->replica_id != 0 &&
           columnar_replica->state == ColumnarReplicaState::READY;
  }

  // Returns true iff this concrete partition is currently sealed in the
  // authoritative `TIERED` `COLD` tier (cold `.pax` segments + `S_patch`).
  [[nodiscard]] bool IsTieredCold() const noexcept {
    return !is_partitioned &&
           EffectiveColumnarMode() == ColumnarStorageMode::TIERED &&
           storage_tier == PartitionStorageTier::COLD;
  }

  // Returns true iff this concrete table/partition uses pure authoritative
  // `APPEND_ONLY` (`USING pax`) storage.
  [[nodiscard]] bool IsAppendOnly() const noexcept {
    return !is_partitioned &&
           EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY;
  }

  // Returns true iff this concrete table/partition stores its authoritative
  // base data in PAX Segment Ledger `.pax` segments (`TIERED` `COLD` or
  // `APPEND_ONLY`).
  [[nodiscard]] bool IsAuthoritativePax() const noexcept {
    return IsTieredCold() || IsAppendOnly();
  }

  // Returns true iff at least one column in this table has a TOAST-eligible
  // varlen type (`JSONB`, `TEXT`, or `BYTEA`).
  [[nodiscard]] bool HasToastEligibleColumn() const noexcept {
    for (const ColumnDef& col : columns) {
      if (IsToastEligibleType(col.type.id)) {
        return true;
      }
    }
    return false;
  }

  // Compares all canonical persistent fields (deliberately excluding derived
  // `evolution_layouts` cache).
  [[nodiscard]] bool operator==(const TableCatalogEntry& o) const {
    return table_id == o.table_id && schema_name == o.schema_name &&
           table_name == o.table_name && schema_version == o.schema_version &&
           next_col_id == o.next_col_id && next_fk_id == o.next_fk_id &&
           min_compatible_read_ts == o.min_compatible_read_ts &&
           pending_min_compatible_read_ts_stamp ==
               o.pending_min_compatible_read_ts_stamp &&
           pk_constraint_name == o.pk_constraint_name && columns == o.columns &&
           pk_col_indices == o.pk_col_indices &&
           has_hidden_rowid == o.has_hidden_rowid && indexes == o.indexes &&
           check_constraints == o.check_constraints &&
           foreign_keys == o.foreign_keys &&
           extended_stats == o.extended_stats &&
           schema_history == o.schema_history &&
           columnar_replica == o.columnar_replica &&
           toast_options == o.toast_options && storage_id == o.storage_id &&
           storage_history == o.storage_history &&
           is_partitioned == o.is_partitioned &&
           parent_table_id == o.parent_table_id &&
           partition_spec == o.partition_spec &&
           partition_bound == o.partition_bound &&
           partition_policy == o.partition_policy &&
           columnar_mode == o.columnar_mode && storage_tier == o.storage_tier &&
           pax_ledger_artifact_id == o.pax_ledger_artifact_id &&
           auto_created_partition == o.auto_created_partition &&
           is_internal_backing == o.is_internal_backing;
  }

  // Deterministically rebuilds `evolution_layouts` from `(columns,
  // schema_history)` so runtime row decoding performs O(log V) lookup with zero
  // per-row heap allocations.
  void RefreshEvolutionLayouts() {
    evolution_layouts.clear();
    if (schema_history.empty()) {
      return;
    }

    evolution_layouts.reserve(schema_history.size());
    ankerl::unordered_dense::map<uint32_t, uint32_t> col_id_to_phys_slot;
    for (const SchemaVersionEntry& hist : schema_history) {
      RowVersionLayout layout;
      layout.schema_version = hist.schema_version;
      layout.physical_col_count =
          static_cast<uint16_t>(hist.physical_col_ids.size());
      layout.logical_to_physical.reserve(columns.size());

      // Build one O(C) lookup map per historical version so resolving all
      // current logical columns runs in O(V * C) instead of O(V * C^2).
      col_id_to_phys_slot.clear();
      col_id_to_phys_slot.reserve(hist.physical_col_ids.size());
      for (uint32_t p = 0;
           p < static_cast<uint32_t>(hist.physical_col_ids.size()); ++p) {
        col_id_to_phys_slot.emplace(hist.physical_col_ids[p], p);
      }

      for (const ColumnDef& col : columns) {
        uint32_t phys_slot = EvolvedColumnBinding::kAbsentSlot;
        if (const auto it = col_id_to_phys_slot.find(col.col_id);
            it != col_id_to_phys_slot.end()) {
          phys_slot = it->second;
        }

        EvolvedColumnBinding binding;
        binding.physical_slot = phys_slot;
        binding.type = col.type;
        if (phys_slot == EvolvedColumnBinding::kAbsentSlot) {
          binding.default_value = col.missing_default_value.has_value()
                                      ? *col.missing_default_value
                                      : Value::Null(col.type);
        }
        layout.logical_to_physical.push_back(std::move(binding));
      }

      evolution_layouts.push_back(std::move(layout));
    }

    // Sort `evolution_layouts` ascending by `schema_version` so binary search
    // in `FindEvolutionLayout()` is guaranteed valid.
    for (size_t i = 1; i < evolution_layouts.size(); ++i) {
      RowVersionLayout key = std::move(evolution_layouts[i]);
      size_t j = i;
      while (j > 0 &&
             evolution_layouts[j - 1].schema_version > key.schema_version) {
        evolution_layouts[j] = std::move(evolution_layouts[j - 1]);
        --j;
      }
      evolution_layouts[j] = std::move(key);
    }
  }

  // Looks up the pre-built `RowVersionLayout` for historical `row_ver` in
  // O(log V) with zero allocations. Returns `nullptr` if `row_ver` is unknown.
  [[nodiscard]] const RowVersionLayout* FindEvolutionLayout(
      uint16_t row_ver) const noexcept {
    size_t lo = 0;
    size_t hi = evolution_layouts.size();
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const uint16_t mid_ver = evolution_layouts[mid].schema_version;
      if (mid_ver == row_ver) {
        return &evolution_layouts[mid];
      }
      if (mid_ver < row_ver) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return nullptr;
  }

  // Looks up the 0-based column index for `col_name` (exact case-sensitive
  // PostgreSQL-normalized identifier match), or `std::nullopt` if absent.
  [[nodiscard]] std::optional<uint32_t> FindColumnIndex(
      std::string_view col_name) const noexcept {
    for (uint32_t i = 0; i < static_cast<uint32_t>(columns.size()); ++i) {
      if (columns[i].name == col_name) {
        return i;
      }
    }
    return std::nullopt;
  }

  // Looks up the 0-based column index for persistent `col_id`, or
  // `std::nullopt` if the column does not exist.
  [[nodiscard]] std::optional<uint32_t> FindColumnIndexById(
      uint32_t col_id) const noexcept {
    for (uint32_t i = 0; i < static_cast<uint32_t>(columns.size()); ++i) {
      if (columns[i].col_id == col_id) {
        return i;
      }
    }
    return std::nullopt;
  }

  // Returns the authoritative primary-key constraint/index name for tables
  // with an explicit PRIMARY KEY, or empty string for keyless `_rowid` tables.
  [[nodiscard]] std::string EffectivePkName() const {
    if (has_hidden_rowid || pk_col_indices.empty()) {
      return {};
    }
    return pk_constraint_name.empty() ? (table_name + "_pkey")
                                      : pk_constraint_name;
  }
};

// Inline definitions of `IndexColumnDef::KeyType` and
// `IndexCatalogEntry::AllReferencedColumnIds` now that `TableCatalogEntry` is
// complete.
inline const LogicalType& IndexColumnDef::KeyType(
    const TableCatalogEntry& tbl) const noexcept {
  if (is_expression) {
    return expr_type;
  }
  return tbl.columns[col_idx].type;
}

inline std::vector<uint32_t> IndexCatalogEntry::AllReferencedColumnIds(
    const TableCatalogEntry& tbl) const {
  std::vector<uint32_t> ids;
  ids.reserve(key_columns.size() + predicate_ref_col_ids.size());

  for (const IndexColumnDef& kc : key_columns) {
    if (kc.is_expression) {
      ids.insert(ids.end(), kc.referenced_col_ids.begin(),
                 kc.referenced_col_ids.end());
    } else if (kc.col_idx < tbl.columns.size()) {
      ids.push_back(tbl.columns[kc.col_idx].col_id);
    }
  }

  ids.insert(ids.end(), predicate_ref_col_ids.begin(),
             predicate_ref_col_ids.end());

  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

// Input parameters for `Catalog::CreateTable`.
struct CreateTableRequest {
  std::string schema_name = "public";
  std::string table_name;
  std::vector<ColumnDef> columns;
  std::vector<std::string> pk_column_names;
  bool if_not_exists = false;
  std::vector<CheckConstraintDef> check_constraints;
  std::vector<CreateTableUniqueSpec> unique_constraints;
  std::vector<CreateTableAutoSeqSpec> auto_sequences;
  std::string pk_constraint_name;
  std::vector<CreateTableForeignKeySpec> foreign_keys;

  // Optional native PAX columnar replica specification requested via
  // `CREATE TABLE ... WITH (columnar_replica = on [, ...])`. `replica_id` is
  // allocated monotonically inside `CatalogStore::CreateTableInTxn`.
  std::optional<ColumnarReplicaSpec> columnar_replica;

  // Per-table TOAST storage options configured via `WITH (toast_threshold = ...,
  // toast_compression = ...)`.
  ToastStorageOptions toast_options;

  // Declarative partitioning & storage-mode metadata (Stage 1A).
  bool is_partitioned = false;
  uint32_t parent_table_id = 0;
  std::optional<PartitionSpec> partition_spec;
  std::optional<PartitionBoundSpec> partition_bound;
  std::optional<PartitionLifecyclePolicy> partition_policy;
  ColumnarStorageMode columnar_mode = ColumnarStorageMode::NONE;
  PartitionStorageTier storage_tier = PartitionStorageTier::HOT;
  bool auto_created_partition = false;
  bool is_internal_backing = false;

  // When true (set for `CREATE TABLE ... PARTITION OF`), `CreateTableInTxn`
  // preserves the caller-supplied `ColumnDef::col_id` values and initializes
  // `next_col_id = max(initial_next_col_id, max_col_id + 1)` so child
  // partitions match their parent's exact column IDs even after parent schema
  // evolution.
  bool preserve_column_ids = false;
  uint32_t initial_next_col_id = 0;

  // When true (set by SQL `Binder`), standalone `Catalog::CreateTable`
  // strictly enforces that `schema_name` exists under `cache_mu_` (`3F000`).
  bool require_schema_exists = false;

  CreateTableRequest() = default;
  CreateTableRequest(std::string schema, std::string tbl,
                     std::vector<ColumnDef> cols,
                     std::vector<std::string> pk_cols = {},
                     bool if_not_exists_flag = false,
                     std::vector<CheckConstraintDef> checks = {},
                     std::vector<CreateTableUniqueSpec> uniques = {},
                     std::vector<CreateTableAutoSeqSpec> auto_seqs = {},
                     std::string pk_name = {},
                     std::vector<CreateTableForeignKeySpec> fks = {})
      : schema_name(std::move(schema)),
        table_name(std::move(tbl)),
        columns(std::move(cols)),
        pk_column_names(std::move(pk_cols)),
        if_not_exists(if_not_exists_flag),
        check_constraints(std::move(checks)),
        unique_constraints(std::move(uniques)),
        auto_sequences(std::move(auto_seqs)),
        pk_constraint_name(std::move(pk_name)),
        foreign_keys(std::move(fks)) {}
};

// Input parameters for `Catalog::CreateIndex`.
struct CreateIndexRequest {
  std::string schema_name = "public";
  std::string index_name;
  std::string table_name;
  bool is_unique = false;
  bool if_not_exists = false;
  std::vector<IndexColumnDef> key_columns;
  IndexAccessMethod access_method = IndexAccessMethod::BTREE;
  uint64_t sidecar_artifact_id = 0;
  std::shared_ptr<const IndexAmSpec> am_spec;
  std::optional<std::string> predicate_sql;
  std::vector<uint32_t> predicate_ref_col_ids;
  uint32_t parent_index_id = 0;

  [[nodiscard]] bool HasExpressions() const noexcept {
    for (const IndexColumnDef& kc : key_columns) {
      if (kc.is_expression) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool HasPredicate() const noexcept {
    return predicate_sql.has_value();
  }

  template <typename T>
  [[nodiscard]] const T* SpecAs() const noexcept {
    static_assert(std::is_base_of_v<IndexAmSpec, T>,
                  "T must derive from IndexAmSpec");
    if (access_method != T::kAccessMethod || am_spec == nullptr ||
        am_spec->method() != T::kAccessMethod) {
      return nullptr;
    }
    return static_cast<const T*>(am_spec.get());
  }

  // Defined out-of-line in `catalog/index_am.cpp` via `GetIndexAmDescriptor`
  // so future non-sidecar AMs (`HASH`, `BRIN`, etc.) are classified accurately.
  [[nodiscard]] bool IsSidecarIndex() const noexcept;
};

// Reservation returned by `Catalog::AllocateIndexIdForBackfill` for non-plain
// synchronous inline indexes (expression, partial `WHERE`, and future `GIN`)
// whose `cf_index` backfill runs in `src/ddl/index_backfill.cpp` strictly
// before persisting metadata via `Catalog::CommitIndexMetadataInTxn`.
struct BackfillIndexReservation {
  bool already_exists = false;
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
};

// Maximum per-column sample rows retained via reservoir sampling during
// `ANALYZE` for MCV and equi-depth histogram construction.
inline constexpr size_t kAnalyzeSampleRows = 30000;

// Maximum Most-Common-Value entries persisted per column in `ColumnStats::mcv`.
inline constexpr size_t kMaxMcvEntries = 100;

// Maximum equi-depth histogram buckets persisted per column (`<= 101` bounds).
inline constexpr size_t kMaxHistogramBuckets = 100;

// Maximum variable-length byte payload sampled into MCV / histogram summaries
// so oversized blobs never bloat `cf_meta["stats:<table_id>"]`.
inline constexpr size_t kMaxStatStringBytes = 1024;

// Upper sanity bound for persisted `ColumnStats::avg_width` (16 MiB).
inline constexpr int32_t kMaxColumnAvgWidthBytes = 1 << 24;

// Most-Common-Value summary entry stored in `ColumnStats::mcv`.
// `freq` is the estimated fraction of ALL table rows (including NULLs) equal
// to `value`, so `0.0 < freq <= 1.0` and `sum(mcv.freq) <= 1.0 - null_frac`.
struct McvEntry {
  Value value;
  double freq = 0.0;

  bool operator==(const McvEntry&) const = default;
};

// One top-level `BinaryExists` (`?`) key frequency entry in `JsonbColumnStats`.
struct JsonbKeyFreq {
  std::string key;
  double freq = 0.0;

  bool operator==(const JsonbKeyFreq&) const = default;
};

// One all-depth `jsonb_path_ops` 64-bit leaf-hash frequency entry in
// `JsonbColumnStats`.
struct JsonbPathValFreq {
  uint64_t path_hash = 0;
  double freq = 0.0;

  bool operator==(const JsonbPathValFreq&) const = default;
};

// Compact structural JSONB statistics (~<= 6 KiB) collected off-snapshot during
// `ANALYZE` / `AUTO-ANALYZE` to estimate `@>`, `<@`, `?`, `?|`, `?&`, and
// unindexed `doc->>'k' = 'v'` / `doc['k'] = '"v"'` selectivities.
struct JsonbColumnStats {
  uint64_t sampled_docs = 0;
  double avg_keys_per_doc = 0.0;
  double default_unseen_key_freq = 0.01;
  double default_unseen_path_val_freq = 0.005;
  std::vector<JsonbKeyFreq> top_keys;          // Up to 128, sorted by `key`
  std::vector<JsonbPathValFreq> top_path_vals; // Up to 128, sorted by `path_hash`

  bool operator==(const JsonbColumnStats&) const = default;
};

// Default and maximum per-axis 2D histogram grid dimensions for `GEOMETRY`.
inline constexpr uint32_t kDefaultSpatialGridNx = 16;
inline constexpr uint32_t kDefaultSpatialGridNy = 16;
inline constexpr uint32_t kMaxSpatialGridDim = 32;

// Compact 2D spatial grid histogram statistics (~1 KiB for 16x16) collected
// during `ANALYZE` / `AUTO-ANALYZE` for `TypeId::GEOMETRY` columns.
struct SpatialColumnStats {
  uint64_t sampled_non_empty = 0;
  uint64_t sampled_empty = 0;
  BBox2D grid_extent{};      // Outlier-clamped (1%..99%) extent spanned by grid
  BBox2D observed_extent{};  // Raw union extent of all sampled non-empty rows
  uint32_t grid_nx = 0;
  uint32_t grid_ny = 0;
  std::vector<float> cell_counts;  // Row-major `[iy * grid_nx + ix]`
  double avg_bbox_width = 0.0;
  double avg_bbox_height = 0.0;
  int32_t uniform_srid = 0;

  bool operator==(const SpatialColumnStats&) const = default;
};

// Per-column optimizer statistics collected by `ANALYZE` and persisted under
// `cf_meta["stats:<table_id>"]`.
struct ColumnStats {
  uint32_t col_id = 0;
  double null_frac = 0.0;
  uint64_t ndv = 0;
  std::optional<Value> min_val;
  std::optional<Value> max_val;

  // Top Most Common Values sorted by descending `freq`, tie-broken by
  // canonical ascending `KeyCodec::EncodeValueAsc` byte order.
  std::vector<McvEntry> mcv;

  // Equi-depth quantile boundaries over non-NULL, non-MCV values sorted in
  // canonical ascending `KeyCodec::EncodeValueAsc` byte order (`B + 1` bounds
  // for `B` buckets, `2 <= size <= kMaxHistogramBuckets + 1`, or empty).
  std::vector<Value> histogram_bounds;

  // Average non-NULL byte width collected by `ANALYZE` (PostgreSQL `stawidth`),
  // measuring full payload length even for wide varlens `> 1024B`. `0` means
  // unpopulated and falls back to `CostModel::DefaultTypeWidthBytes`.
  int32_t avg_width = 0;

  // Optional structural JSONB statistics populated by `ANALYZE` on
  // `TypeId::JSONB` columns (`std::nullopt` for non-JSONB or unanalyzed cols).
  std::optional<JsonbColumnStats> jsonb_stats;

  // Optional 2D spatial grid histogram statistics populated by `ANALYZE` on
  // `TypeId::GEOMETRY` columns (`std::nullopt` for non-geometry or unanalyzed
  // cols).
  std::optional<SpatialColumnStats> spatial_stats;

  // Non-persisted canonical `KeyCodec::EncodeValueAsc` byte caches aligned 1:1
  // with `mcv`, `histogram_bounds`, `min_val`, and `max_val`. Populated once
  // by `BuildEncodedCaches()` on deserialization / analysis so selectivity and
  // PSP bucket classification compare and binary-search directly without
  // re-encoding summary boundaries per query. Excluded from `operator==`.
  std::vector<std::string> encoded_mcv_keys;
  std::vector<std::string> encoded_histogram_bounds;
  std::optional<std::string> encoded_min_key = std::nullopt;
  std::optional<std::string> encoded_max_key = std::nullopt;

  // Populates the derived canonical byte-order caches from `mcv`,
  // `histogram_bounds`, `min_val`, and `max_val`.
  void BuildEncodedCaches() {
    encoded_mcv_keys.clear();
    encoded_mcv_keys.reserve(mcv.size());
    for (const McvEntry& entry : mcv) {
      std::string enc;
      KeyCodec::EncodeValueAsc(entry.value, &enc);
      encoded_mcv_keys.push_back(std::move(enc));
    }

    encoded_histogram_bounds.clear();
    encoded_histogram_bounds.reserve(histogram_bounds.size());
    for (const Value& bound : histogram_bounds) {
      std::string enc;
      KeyCodec::EncodeValueAsc(bound, &enc);
      encoded_histogram_bounds.push_back(std::move(enc));
    }

    if (min_val.has_value() && !min_val->IsNull()) {
      std::string enc;
      KeyCodec::EncodeValueAsc(*min_val, &enc);
      encoded_min_key = std::move(enc);
    } else {
      encoded_min_key.reset();
    }

    if (max_val.has_value() && !max_val->IsNull()) {
      std::string enc;
      KeyCodec::EncodeValueAsc(*max_val, &enc);
      encoded_max_key = std::move(enc);
    } else {
      encoded_max_key.reset();
    }
  }

  // Compares persisted statistical fields only; derived encoded byte caches
  // are intentionally excluded so equality reflects semantic statistics state.
  bool operator==(const ColumnStats& o) const {
    return col_id == o.col_id && null_frac == o.null_frac && ndv == o.ndv &&
           min_val == o.min_val && max_val == o.max_val && mcv == o.mcv &&
           histogram_bounds == o.histogram_bounds && avg_width == o.avg_width &&
           jsonb_stats == o.jsonb_stats && spatial_stats == o.spatial_stats;
  }
};

// One multi-column distinct-value count entry (`ndistinct`) for a subset `S`
// (`|S| >= 2`) of an `ExtendedStatDef`'s columns.
struct NdistinctEntry {
  std::vector<uint32_t> col_ids;
  uint64_t ndv = 0;

  bool operator==(const NdistinctEntry&) const = default;
};

// One functional-dependency strength entry (`dependencies`): `det_col_ids =>
// dep_col_id` with strength `degree` in `(0.0, 1.0]`.
struct DependencyEntry {
  std::vector<uint32_t> det_col_ids;
  uint32_t dep_col_id = 0;
  double degree = 0.0;

  bool operator==(const DependencyEntry&) const = default;
};

// One multi-column Most-Common-Value tuple (`mcv`) aligned 1-to-1 with
// `ExtendedStatData::col_ids` (preserving SQL NULLs).
struct MultiColMcvEntry {
  std::vector<Value> values;
  double freq = 0.0;
  double base_freq = 0.0;

  bool operator==(const MultiColMcvEntry&) const = default;
};

// Collected multi-column statistics payload for one `ExtendedStatDef`,
// persisted alongside per-column `ColumnStats` in `cf_meta["stats:<tid>"]`.
struct ExtendedStatData {
  uint32_t stat_id = 0;
  std::vector<uint32_t> col_ids;
  std::vector<NdistinctEntry> ndistinct;
  std::vector<DependencyEntry> dependencies;
  std::vector<MultiColMcvEntry> mcv;

  bool operator==(const ExtendedStatData&) const = default;
};

// Per-index optimizer statistics collected by `ANALYZE` for expression and
// partial indexes, persisted alongside `ColumnStats` in `cf_sys["stats:<tid>"]`.
//
// Each entry in `expr_key_stats` reuses `ColumnStats` (MCV, equi-depth
// histogram, NDV, null_frac, avg_width, and pre-encoded byte caches), storing
// the 0-based `key_pos` inside `IndexCatalogEntry::key_columns` in `col_id`.
struct IndexStats {
  uint32_t index_id = 0;
  uint64_t indexed_row_count = 0;
  double indexed_frac = 1.0;
  std::vector<ColumnStats> expr_key_stats;

  void BuildEncodedCaches() {
    for (ColumnStats& cs : expr_key_stats) {
      cs.BuildEncodedCaches();
    }
  }

  [[nodiscard]] const ColumnStats* FindExprKeyStats(
      uint32_t key_pos) const noexcept {
    for (const ColumnStats& cs : expr_key_stats) {
      if (cs.col_id == key_pos) {
        return &cs;
      }
    }
    return nullptr;
  }

  bool operator==(const IndexStats&) const = default;
};

// Persistent table- and column-level optimizer statistics for one relation.
struct TableStats {
  uint32_t table_id = 0;
  uint64_t row_count = 0;
  std::vector<ColumnStats> column_stats;
  std::vector<ExtendedStatData> extended_stats;
  std::vector<IndexStats> index_stats;

  // Non-persisted O(1) lookup index mapping `ColumnStats::col_id -> index in
  // column_stats`. Populated by `BuildEncodedCaches()` and excluded from
  // `operator==`.
  ankerl::unordered_dense::map<uint32_t, size_t> col_id_to_idx;

  // Populates `col_id_to_idx` and every column's / expression-key's pre-encoded
  // canonical key caches deterministically.
  void BuildEncodedCaches() {
    col_id_to_idx.clear();
    col_id_to_idx.reserve(column_stats.size());
    for (size_t i = 0; i < column_stats.size(); ++i) {
      column_stats[i].BuildEncodedCaches();
      col_id_to_idx[column_stats[i].col_id] = i;
    }

    for (IndexStats& is : index_stats) {
      is.BuildEncodedCaches();
    }
  }

  // O(1) lookup of `ColumnStats` by `col_id` using `col_id_to_idx`, falling
  // back to a linear scan for hand-constructed stats that skipped
  // `BuildEncodedCaches()`.
  [[nodiscard]] const ColumnStats* FindColumnStats(
      uint32_t col_id) const noexcept {
    if (!col_id_to_idx.empty()) {
      const auto it = col_id_to_idx.find(col_id);
      if (it != col_id_to_idx.end() && it->second < column_stats.size() &&
          column_stats[it->second].col_id == col_id) {
        return &column_stats[it->second];
      }
      if (col_id_to_idx.size() == column_stats.size()) {
        return nullptr;
      }
    }

    for (const ColumnStats& cs : column_stats) {
      if (cs.col_id == col_id) {
        return &cs;
      }
    }
    return nullptr;
  }

  // Looks up collected `IndexStats` by `index_id` (returns `nullptr` if none).
  [[nodiscard]] const IndexStats* FindIndexStats(
      uint32_t index_id) const noexcept {
    for (const IndexStats& is : index_stats) {
      if (is.index_id == index_id) {
        return &is;
      }
    }
    return nullptr;
  }

  // Looks up expression-key `ColumnStats` for `(index_id, key_pos)` where
  // `key_pos` is the 0-based position inside `IndexCatalogEntry::key_columns`.
  [[nodiscard]] const ColumnStats* FindIndexExprKeyStats(
      uint32_t index_id, uint32_t key_pos) const noexcept {
    const IndexStats* is = FindIndexStats(index_id);
    return (is != nullptr) ? is->FindExprKeyStats(key_pos) : nullptr;
  }

  // Compares persisted statistical fields only; derived `col_id_to_idx` is
  // intentionally excluded.
  bool operator==(const TableStats& o) const {
    return table_id == o.table_id && row_count == o.row_count &&
           column_stats == o.column_stats &&
           extended_stats == o.extended_stats &&
           index_stats == o.index_stats;
  }
};

// Zero-copy view combining a table's immutable persisted `TableStats` snapshot
// with online post-`ANALYZE` incremental row deltas and leading-PK bounds.
struct LiveTableStatsView {
  std::shared_ptr<const TableStats> base;
  int64_t live_row_delta = 0;
  std::optional<std::string> live_min_pk_key;
  std::optional<std::string> live_max_pk_key;

  // Returns `max(0, base->row_count + live_row_delta)` with overflow/underflow
  // protection, or `0` when `base == nullptr`.
  [[nodiscard]] uint64_t EffectiveRowCount() const noexcept {
    if (!base) {
      return 0;
    }
    if (live_row_delta >= 0) {
      const uint64_t add = static_cast<uint64_t>(live_row_delta);
      return (base->row_count <= std::numeric_limits<uint64_t>::max() - add)
                 ? (base->row_count + add)
                 : std::numeric_limits<uint64_t>::max();
    }
    const uint64_t sub =
        static_cast<uint64_t>(-(live_row_delta + 1)) + uint64_t{1};
    return (base->row_count > sub) ? (base->row_count - sub) : uint64_t{0};
  }
};

// Persistent deferred physical drop record (`cf_sys["gc_drop:<20-digit-id>"]`).
//
// Why deferred physical drops exist:
//   Logical `DropTable` / `DropIndex` removes catalog metadata atomically and
//   persists the half-open `cf_data` / `cf_index` key ranges here together with
//   a monotonic `drop_ts` (advancing `global_ts` when a `TxnManager` is
//   attached). Physical `WriteBatch::DeleteRange` + targeted compaction are
//   deferred until `OldestActiveReadTs() >= drop_ts`, ensuring older active
//   snapshots never read across deleted ranges beneath their read timestamp
//   while still surviving crashes cleanly via `Catalog::Load()`.
struct DeferredDropEntry {
  uint64_t drop_id = 0;
  uint64_t drop_ts = 0;
  std::vector<std::pair<std::string, std::string>> data_delete_ranges;
  std::vector<RetiredSidecarArtifact> retired_sidecars;

  bool operator==(const DeferredDropEntry&) const = default;
};

// Result returned by `DeferredDropQueue::Reclaim` and
// `Catalog::ReclaimDeferredDrops`, capturing the count of reclaimed
// deferred-drop records, all half-open `[start, end)` key ranges committed
// via `DeleteRangeUdt`, and all reclaimed sidecar artifacts whose directory
// cleanup callbacks ran post-commit.
struct ReclaimedDropResult {
  size_t reclaimed_entries = 0;
  std::vector<std::pair<std::string, std::string>> ranges;
  std::vector<RetiredSidecarArtifact> retired_sidecars;

  bool operator==(const ReclaimedDropResult&) const = default;
};

// Persistent catalog metadata for a user-visible SQL schema (`cf_meta["schema:<id>"]`).
// Built-in `"public"` uses fixed `schema_id = 1` (PG OID `2200`); user-created
// schemas allocate monotonic IDs starting at `2` (PG OID `300'000'000 + id`).
struct SchemaCatalogEntry {
  uint32_t schema_id = 0;
  std::string schema_name;

  bool operator==(const SchemaCatalogEntry&) const = default;
};

// Resolved output column descriptor persisted on a `ViewCatalogEntry`.
struct ViewColumnDef {
  std::string name;
  LogicalType type;

  bool operator==(const ViewColumnDef&) const = default;
};

// Persistent catalog metadata for a read-only SQL `VIEW` (`cf_meta["view:<id>"]`).
//
// Stores the canonically deparsed SELECT SQL text (`query_sql`), the session
// `search_path` captured at creation/replacement time (`created_search_path`),
// and direct dependency IDs (`dep_table_ids`, `dep_view_ids`, `dep_table_cols`)
// so `DROP` / `ALTER TABLE` enforce PostgreSQL `RESTRICT` / `CASCADE` semantics
// and callers switching `search_path` never silently re-bind a view onto
// different tables.
struct ViewCatalogEntry {
  uint32_t view_id = 0;
  std::string schema_name = "public";
  std::string view_name;
  std::string query_sql;
  std::vector<ViewColumnDef> columns;
  std::vector<std::string> created_search_path;
  std::vector<uint32_t> dep_table_ids;
  std::vector<uint32_t> dep_view_ids;
  std::vector<std::pair<uint32_t, uint32_t>> dep_table_cols;
  std::vector<uint32_t> dep_type_ids;
  std::vector<uint32_t> dep_matview_ids;

  bool operator==(const ViewCatalogEntry&) const = default;
};

// Validated input passed to `Catalog::CreateViewInTxn` after binding and
// dependency extraction in `Binder::BindCreateView`.
struct CreateViewRequest {
  std::string schema_name;
  std::string view_name;
  bool or_replace = false;
  std::string query_sql;
  std::vector<ViewColumnDef> columns;
  std::vector<std::string> created_search_path;
  std::vector<uint32_t> dep_table_ids;
  std::vector<uint32_t> dep_view_ids;
  std::vector<std::pair<uint32_t, uint32_t>> dep_table_cols;
  std::vector<uint32_t> dep_type_ids;
  std::vector<uint32_t> dep_matview_ids;
};

// Reserved internal schema name hosting hidden Continuous Aggregate backing
// `TIERED` partitioned tables (`__cagg_<matview_id>`). Created lazily inside
// the first `CREATE MATERIALIZED VIEW` transaction via `AllocateSchemaId()`.
inline constexpr std::string_view kInternalSchemaName = "pg_rocksql_internal";

// Persistent catalog metadata for an Incremental Continuous Aggregate
// (`CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)`, `pg_class`
// `relkind = 'm'`), stored in `cf_meta` under `KeyCodec::kMetaMatviewKind`.
struct MaterializedViewCatalogEntry {
  uint32_t matview_id = 0;
  uint32_t schema_id = 0;
  std::string schema_name = "public";
  std::string view_name;

  // Canonically deparsed defining `SELECT` query and resolved base source
  // relation (standalone or partitioned parent table).
  std::string query_sql;
  uint32_t source_table_id = 0;
  std::string source_schema_name;
  std::string source_table_name;
  std::vector<uint32_t> dep_source_col_ids;

  // Hidden internal keyless `TIERED` range-partitioned backing table in
  // `pg_rocksql_internal` (`__cagg_<matview_id>`).
  uint32_t backing_table_id = 0;
  std::string backing_table_name;

  // Output column definitions (matching the backing table's user columns).
  std::vector<ViewColumnDef> columns;
  CaggBucketSpec bucket_spec;
  ContinuousAggPolicy policy;

  // Incremental materialization state (`bucket < materialized_watermark` is
  // durably materialized in `backing_table`).
  bool is_populated = false;
  bool has_materialized_watermark = false;
  int64_t materialized_watermark = 0;
  uint64_t last_refresh_commit_ts = 0;
  int64_t last_refresh_wall_us = 0;

  // 0-based ordinals of non-bucket `GROUP BY` columns used to build the
  // backing table's `columnar_order_by = 'bucket[, group_keys...]'`.
  std::vector<uint32_t> group_key_col_indices;

  bool operator==(const MaterializedViewCatalogEntry&) const = default;
};

// Validated input passed to `Catalog::CreateMaterializedViewInTxn`.
struct CreateMaterializedViewRequest {
  std::string schema_name;
  std::string view_name;
  bool if_not_exists = false;
  std::string query_sql;
  uint32_t source_table_id = 0;
  std::string source_schema_name;
  std::string source_table_name;
  std::vector<uint32_t> dep_source_col_ids;
  std::vector<ViewColumnDef> columns;
  CaggBucketSpec bucket_spec;
  ContinuousAggPolicy policy;
  std::vector<uint32_t> group_key_col_indices;
};

// Per-materialized-view 2-epoch state separating structural/reloption changes
// (`schema_epoch`) from periodic incremental watermark advances
// (`watermark_epoch`).
struct MatviewEpochState {
  uint64_t schema_epoch = 1;
  uint64_t watermark_epoch = 1;

  bool operator==(const MatviewEpochState&) const = default;
};

// Online reloption patch passed to `Catalog::AlterMaterializedViewInTxn`.
struct AlterMaterializedViewRequest {
  std::string schema_name;
  std::string view_name;
  bool if_exists = false;
  std::optional<bool> set_realtime;
  std::optional<int64_t> set_refresh_interval_ms;
  std::optional<int64_t> set_refresh_lag_units;
  bool update_columnar_tier_after = false;
  bool has_columnar_tier_after = false;
  int32_t tier_after_months = 0;
  int32_t tier_after_days = 0;
  int64_t tier_after_micros = 0;
  bool update_retention = false;
  bool has_retention = false;
  int32_t retention_months = 0;
  int32_t retention_days = 0;
  int64_t retention_micros = 0;
};

// Persistent catalog metadata for a user-defined composite (`STRUCT`) type
// created via `CREATE TYPE [schema.]name AS (field1 type1, ...)` and stored
// under `cf_meta["type:<type_id>"]`.
//
// `type_id` is allocated monotonically starting at `Catalog::kFirstUserTypeId`
// (`20000`) so user composite OIDs never collide with built-in PostgreSQL
// `pg_type.oid` entries (`<= 10000`).
struct CompositeTypeEntry {
  uint32_t type_id = 0;
  std::string schema_name = "public";
  std::string type_name;
  std::vector<StructField> fields;

  // Returns the canonical `LogicalType::Struct(...)` corresponding to this
  // persisted composite type.
  [[nodiscard]] LogicalType ToLogicalType() const {
    return LogicalType::Struct(fields, type_name, type_id);
  }

  bool operator==(const CompositeTypeEntry&) const = default;
};

// Validated input passed to `Catalog::CreateCompositeTypeInTxn`.
struct CreateCompositeTypeRequest {
  std::string schema_name;
  std::string type_name;
  std::vector<StructField> fields;
};

// Outcome kind for unified `search_path`-aware relation resolution via
// `Catalog::ResolveRelation`.
enum class ResolvedRelationKind : uint8_t {
  NONE = 0,
  TABLE = 1,
  VIEW = 2,
  SEQUENCE = 3,
  VIRTUAL_PG_CATALOG = 4,
  MATVIEW = 5,
};

// Result of `Catalog::ResolveRelation`, carrying the resolved schema name and
// typed catalog entry (if any) in one atomic `cache_mu_` lookup.
struct ResolvedRelation {
  ResolvedRelationKind kind = ResolvedRelationKind::NONE;
  std::string schema_name;
  std::shared_ptr<const TableCatalogEntry> table;
  std::shared_ptr<const ViewCatalogEntry> view;
  std::optional<SequenceCatalogEntry> sequence;
  std::shared_ptr<const MaterializedViewCatalogEntry> matview;
};

}  // namespace rocksql
