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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/ddl_types.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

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

  ColumnDef() = default;
  ColumnDef(uint32_t id, std::string col_name, LogicalType col_type,
            bool is_nullable = true,
            std::optional<std::string> default_sql = std::nullopt,
            IdentityKind id_kind = IdentityKind::NONE, uint32_t id_seq_id = 0,
            uint64_t nn_commit_ts = 0,
            std::vector<DefaultSequenceRef> def_seq_refs = {})
      : col_id(id),
        name(std::move(col_name)),
        type(col_type),
        nullable(is_nullable),
        default_expr_sql(std::move(default_sql)),
        identity(id_kind),
        identity_seq_id(id_seq_id),
        not_null_commit_ts(nn_commit_ts),
        default_seq_refs(std::move(def_seq_refs)) {}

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
  uint32_t fk_id = 0;                 // Monotonic per-table ID (>= 1)
  std::string name;                   // Unified per-table constraint name
  std::vector<uint32_t> col_ids;      // Child `ColumnDef::col_id`s
  uint32_t ref_table_id = 0;          // Parent `table_id` (self-FK allowed)
  std::vector<uint32_t> ref_col_ids;  // Parent `ColumnDef::col_id`s (same arity)
  ForeignKeyAction on_delete = ForeignKeyAction::NO_ACTION;
  ForeignKeyAction on_update = ForeignKeyAction::NO_ACTION;

  // Commit timestamp at which `ALTER TABLE ... ADD FOREIGN KEY` (or `ADD
  // COLUMN ... REFERENCES`) made this FK durably visible. `0` for `CREATE
  // TABLE` FKs or while staged uncommitted in the altering txn's overlay.
  // Older snapshots (`snapshot_read_ts < created_commit_ts`) MUST ignore this
  // FK for optimizer join elimination.
  uint64_t created_commit_ts = 0;
  bool pending_commit_ts_stamp = false;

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

  // Newly added `CHECK` constraint names, `FOREIGN KEY` IDs, and `SET NOT NULL`
  // column IDs requiring `created_commit_ts` / `not_null_commit_ts` stamping on
  // commit so older `REPEATABLE READ` snapshots do not observe post-snapshot
  // constraints during query optimization.
  std::vector<std::string> newly_added_check_names;
  std::vector<uint32_t> newly_added_fk_ids;
  std::vector<uint32_t> newly_set_not_null_col_ids;
  std::vector<uint32_t> dropped_not_null_col_ids;
};

// Describes one key column inside an index's ordered key definition.
struct IndexColumnDef {
  uint32_t col_idx = 0;
  bool is_desc = false;

  bool operator==(const IndexColumnDef&) const = default;
};

// Persistent catalog metadata for one secondary or unique index on a table.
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

  IndexCatalogEntry() = default;
  IndexCatalogEntry(uint32_t iid, uint32_t tid, std::string schema,
                    std::string name, bool unique,
                    std::vector<IndexColumnDef> keys,
                    uint64_t created_ts = 0, bool constraint = false)
      : index_id(iid),
        table_id(tid),
        schema_name(std::move(schema)),
        index_name(std::move(name)),
        is_unique(unique),
        key_columns(std::move(keys)),
        created_commit_ts(created_ts),
        is_constraint(constraint) {}

  bool operator==(const IndexCatalogEntry&) const = default;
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
  std::vector<ExtendedStatDef> extended_stats = {};

  bool operator==(const TableCatalogEntry&) const = default;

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
  std::vector<McvEntry> mcv = {};

  // Equi-depth quantile boundaries over non-NULL, non-MCV values sorted in
  // canonical ascending `KeyCodec::EncodeValueAsc` byte order (`B + 1` bounds
  // for `B` buckets, `2 <= size <= kMaxHistogramBuckets + 1`, or empty).
  std::vector<Value> histogram_bounds = {};

  // Average non-NULL byte width collected by `ANALYZE` (PostgreSQL `stawidth`),
  // measuring full payload length even for wide varlens `> 1024B`. `0` means
  // unpopulated (e.g., pre-Phase-4.3b persisted stats) and falls back to
  // `CostModel::DefaultTypeWidthBytes`.
  int32_t avg_width = 0;

  bool operator==(const ColumnStats&) const = default;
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

// Persistent table- and column-level optimizer statistics for one relation.
struct TableStats {
  uint32_t table_id = 0;
  uint64_t row_count = 0;
  std::vector<ColumnStats> column_stats = {};
  std::vector<ExtendedStatData> extended_stats = {};

  bool operator==(const TableStats&) const = default;
};

// Persistent deferred physical drop record (`cf_meta["gc_drop:<20-digit-id>"]`).
//
// Why deferred physical drops exist:
//   Logical `DropTable` / `DropIndex` removes catalog metadata atomically and
//   persists the half-open `cf_data` key ranges here together with a monotonic
//   `drop_ts` (advancing `global_ts` when a `TxnManager` is attached). Physical
//   `WriteBatch::DeleteRange` + `CompactData()` are deferred until
//   `OldestActiveReadTs() >= drop_ts`, ensuring older active snapshots never
//   read across deleted ranges beneath their read timestamp while still
//   surviving crashes cleanly via `Catalog::Load()`.
struct DeferredDropEntry {
  uint64_t drop_id = 0;
  uint64_t drop_ts = 0;
  std::vector<std::pair<std::string, std::string>> data_delete_ranges;

  bool operator==(const DeferredDropEntry&) const = default;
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
};

// Result of `Catalog::ResolveRelation`, carrying the resolved schema name and
// typed catalog entry (if any) in one atomic `cache_mu_` lookup.
struct ResolvedRelation {
  ResolvedRelationKind kind = ResolvedRelationKind::NONE;
  std::string schema_name;
  std::shared_ptr<const TableCatalogEntry> table;
  std::shared_ptr<const ViewCatalogEntry> view;
  std::optional<SequenceCatalogEntry> sequence;
};

}  // namespace rocksql
