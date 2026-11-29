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
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

// Describes a single column in a table's ordered column list.
struct ColumnDef {
  uint32_t col_id = 0;
  std::string name;
  LogicalType type;
  bool nullable = true;

  bool operator==(const ColumnDef&) const = default;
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

  bool operator==(const IndexCatalogEntry&) const = default;
};

// Immutable catalog snapshot for one table, shared via `std::shared_ptr<const>`
// so concurrent readers (`Binder`, `Planner`, `SeqScan`) can hold references
// safely across statements without copying column or index metadata.
struct TableCatalogEntry {
  uint32_t table_id = 0;
  std::string schema_name;
  std::string table_name;
  uint16_t schema_version = 1;
  std::vector<ColumnDef> columns;
  // Ordered 0-based indices into `columns` forming the table's primary key.
  // When the table has no user-declared PRIMARY KEY, `has_hidden_rowid` is true
  // and `pk_col_indices` contains the single index of the appended `_rowid`
  // (`INT8 NOT NULL`) column.
  std::vector<uint32_t> pk_col_indices;
  bool has_hidden_rowid = false;
  std::vector<IndexCatalogEntry> indexes;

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
};

// Input parameters for `Catalog::CreateTable`.
struct CreateTableRequest {
  std::string schema_name = "public";
  std::string table_name;
  std::vector<ColumnDef> columns;
  std::vector<std::string> pk_column_names;
  bool if_not_exists = false;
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

// Per-column optimizer statistics collected by `ANALYZE` and persisted under
// `cf_meta["stats:<table_id>"]`.
struct ColumnStats {
  uint32_t col_id = 0;
  double null_frac = 0.0;
  uint64_t ndv = 0;
  std::optional<Value> min_val;
  std::optional<Value> max_val;

  bool operator==(const ColumnStats&) const = default;
};

// Persistent table- and column-level optimizer statistics for one relation.
struct TableStats {
  uint32_t table_id = 0;
  uint64_t row_count = 0;
  std::vector<ColumnStats> column_stats;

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

}  // namespace rocksql
